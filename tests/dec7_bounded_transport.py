"""Narrow bounded, single-use model transport wrapper for the isolated replay.

No production service, customer flag, credential or real rate is involved.
The host supplies explicit budget inputs, a pinned wire request model and an
optional configured response model (defaulting to the pinned model when the
wire and configured ids are the same). The input token upper bound is never
free-floating: it is bound either to an approved digest of
the exact immutable request (``system``, ``user``, ``payload`` and ``model``)
or to a trusted host counter invoked on the exact canonical request before
dispatch. A changed prompt, model or limit cannot reuse another request's
approval. The wrapper:

- validates the configuration and every request before dispatch;
- checks the approved request digest (or invokes the trusted counter) and
  reserves a conservative integer-unit cost in an exclusive append-only run
  record before calling the inner transport;
- refuses reuse or restart against the existing run record;
- calls the inner transport exactly once with no retry;
- validates the returned model equals the configured model exactly, single
  choice, ``finish_reason == "stop"``,
  message content, usage and exact integer-unit actual cost before returning
  the response to the writer; a non-stop ``finish_reason`` is recorded on the
  ambiguous run-record event; and
- marks dispatch failures or invalid responses ambiguous so no retry can occur.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, Mapping

RECORD_SCHEMA = "dec7-bounded-transport-record/1"
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_ROUTE_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_FAMILY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_REQUEST_KEYS = frozenset({"system", "user", "payload", "model"})
_PAYLOAD_KEYS = frozenset({"temperature", "max_tokens", "response_format"})


class BoundedTransportError(RuntimeError):
    """A fail-closed refusal with a stable machine-readable code."""

    def __init__(
        self,
        code: str,
        detail: str = "",
        *,
        finish_reason: Any = None,
        has_finish_reason: bool = False,
    ) -> None:
        self.code = code
        self.detail = detail
        if has_finish_reason:
            self.finish_reason = finish_reason
        super().__init__(f"{code}: {detail}" if detail else code)


class ReplayAggregateBudget:
    """An immutable aggregate ceiling preallocated across replay stages.

    A replay that makes more than one bounded model call must not hand every
    call its own full ceiling. Each single-use transport preallocates its stage
    ceiling here at construction (before any dispatch), and the stage ceilings
    together may not exceed one host-approved aggregate ceiling. Preallocation
    is exclusive per stage and cannot be raised or repeated.
    """

    def __init__(self, *, approved_ceiling_units: int) -> None:
        self.approved_ceiling_units = _require_positive_int(
            "approved_ceiling_units", approved_ceiling_units
        )
        self._allocations: dict[str, int] = {}

    @property
    def allocations(self) -> dict[str, int]:
        return dict(self._allocations)

    @property
    def allocated_units(self) -> int:
        return sum(self._allocations.values())

    @property
    def remaining_units(self) -> int:
        return self.approved_ceiling_units - self.allocated_units

    def preallocate(self, stage: str, units: int) -> int:
        if type(stage) is not str or not stage.strip():
            raise BoundedTransportError(
                "invalid_budget_config", "budget stage must be a nonblank string"
            )
        stage = stage.strip()
        units = _require_positive_int("stage_ceiling_units", units)
        if stage in self._allocations:
            raise BoundedTransportError(
                "budget_stage_duplicate",
                f"budget stage {stage!r} is already preallocated",
            )
        if self.allocated_units + units > self.approved_ceiling_units:
            raise BoundedTransportError(
                "aggregate_budget_insufficient",
                "preallocated stage ceilings exceed the aggregate approved ceiling",
            )
        self._allocations[stage] = units
        return units

    def snapshot(self) -> dict[str, Any]:
        return {
            "approved_ceiling_units": self.approved_ceiling_units,
            "allocations": dict(self._allocations),
            "allocated_units": self.allocated_units,
            "remaining_units": self.remaining_units,
        }


def _require_positive_int(name: str, value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise BoundedTransportError(
            "invalid_budget_config",
            f"{name} must be a positive integer",
        )
    return value


def _require_nonnegative_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 0:
        raise BoundedTransportError(
            "invalid_budget_config",
            f"{name} must be a nonnegative integer",
        )
    return value


def canonical_request(request: Mapping[str, Any]) -> str:
    """Canonical immutable text of the exact request sent to the model."""
    return json.dumps(
        request,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def request_digest(request: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(
        canonical_request(request).encode("utf-8")
    ).hexdigest()


def read_record_events(path: str | Path) -> list[dict[str, Any]]:
    """Read the append-only events from a run record (for review/tests)."""
    events: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if isinstance(item, dict):
                events.append(item)
    return events


class BoundedSingleUseTransport:
    """One authorized, metered, budgeted model call; never a reusable client.

    ``authorized``/``metered`` remain markers for the writer's opt-in gate, but
    budget and single-use enforcement live here, not in those booleans.
    """

    authorized = True
    metered = True

    def __init__(
        self,
        *,
        inner: Callable[[dict[str, Any]], dict[str, Any]],
        run_record_path: str | Path,
        pinned_model: str,
        configured_model: str | None = None,
        pinned_route: str | None = None,
        pinned_family: str | None = None,
        request_input_token_upper_bound: int | None = None,
        approved_request_digest: str | None = None,
        input_token_counter: Callable[[str], int] | None = None,
        max_output_tokens: int,
        input_rate_units_per_token: int,
        output_rate_units_per_token: int,
        approved_ceiling_units: int,
        aggregate_budget: ReplayAggregateBudget | None = None,
        budget_stage: str | None = None,
        max_calls: int = 1,
    ) -> None:
        if not callable(inner):
            raise BoundedTransportError(
                "invalid_budget_config", "inner transport must be callable"
            )
        if not isinstance(pinned_model, str) or _MODEL_RE.fullmatch(pinned_model) is None:
            raise BoundedTransportError(
                "invalid_budget_config", "pinned_model must be an explicit model id"
            )
        if configured_model is None:
            configured_model = pinned_model
        if (
            not isinstance(configured_model, str)
            or _MODEL_RE.fullmatch(configured_model) is None
        ):
            raise BoundedTransportError(
                "invalid_budget_config",
                "configured_model must be an explicit model id",
            )
        if pinned_route is not None and (
            not isinstance(pinned_route, str)
            or _ROUTE_RE.fullmatch(pinned_route) is None
        ):
            raise BoundedTransportError(
                "invalid_budget_config",
                "pinned_route must be a lowercase route id when supplied",
            )
        if pinned_family is not None and (
            not isinstance(pinned_family, str)
            or _FAMILY_RE.fullmatch(pinned_family) is None
        ):
            raise BoundedTransportError(
                "invalid_budget_config",
                "pinned_family must be an approved model family when supplied",
            )
        if not isinstance(run_record_path, (str, os.PathLike)) or not str(
            run_record_path
        ).strip():
            raise BoundedTransportError(
                "invalid_budget_config", "run_record_path is required"
            )
        self.inner = inner
        self.record_path = Path(run_record_path)
        if not self.record_path.parent.is_dir() or self.record_path.is_dir():
            raise BoundedTransportError(
                "run_record_unavailable",
                "run record parent directory must exist and the record path "
                "must not be a directory",
            )
        self.pinned_model = pinned_model
        self.configured_model = configured_model
        self.pinned_route = pinned_route
        self.pinned_family = pinned_family
        self.max_output_tokens = _require_positive_int(
            "max_output_tokens", max_output_tokens
        )
        self.input_rate_units_per_token = _require_nonnegative_int(
            "input_rate_units_per_token", input_rate_units_per_token
        )
        self.output_rate_units_per_token = _require_nonnegative_int(
            "output_rate_units_per_token", output_rate_units_per_token
        )
        self.approved_ceiling_units = _require_positive_int(
            "approved_ceiling_units", approved_ceiling_units
        )
        self.max_calls = _require_positive_int("max_calls", max_calls)
        if aggregate_budget is not None and not isinstance(
            aggregate_budget, ReplayAggregateBudget
        ):
            raise BoundedTransportError(
                "invalid_budget_config",
                "aggregate_budget must be a ReplayAggregateBudget",
            )
        self.aggregate_budget = aggregate_budget
        self.budget_stage = budget_stage.strip() if budget_stage is not None else None
        fixed_requested = (
            request_input_token_upper_bound is not None
            or approved_request_digest is not None
        )
        if input_token_counter is not None:
            if fixed_requested:
                raise BoundedTransportError(
                    "invalid_budget_config",
                    "use either approved_request_digest with "
                    "request_input_token_upper_bound or input_token_counter, not both",
                )
            if not callable(input_token_counter):
                raise BoundedTransportError(
                    "invalid_budget_config", "input_token_counter must be callable"
                )
            self.input_token_counter: Callable[[str], int] | None = input_token_counter
            self.approved_request_digest: str | None = None
            self.request_input_token_upper_bound: int | None = None
            self.bound_source = "trusted_request_input_counter"
            self.reserved_units: int | None = None
        else:
            if (
                approved_request_digest is None
                or request_input_token_upper_bound is None
            ):
                raise BoundedTransportError(
                    "invalid_budget_config",
                    "require approved_request_digest and "
                    "request_input_token_upper_bound, or an input_token_counter",
                )
            if (
                not isinstance(approved_request_digest, str)
                or _DIGEST_RE.fullmatch(approved_request_digest) is None
            ):
                raise BoundedTransportError(
                    "invalid_budget_config",
                    "approved_request_digest must be sha256:<64 lowercase hex>",
                )
            bound = _require_positive_int(
                "request_input_token_upper_bound", request_input_token_upper_bound
            )
            self.input_token_counter = None
            self.approved_request_digest = approved_request_digest
            self.request_input_token_upper_bound = bound
            self.bound_source = "approved_request_digest"
            self.reserved_units = (
                bound * self.input_rate_units_per_token
                + self.max_output_tokens * self.output_rate_units_per_token
            )
            if self.reserved_units > self.approved_ceiling_units:
                raise BoundedTransportError(
                    "budget_insufficient",
                    "conservative reservation exceeds the approved ceiling",
                )
        if (aggregate_budget is None) != (budget_stage is None):
            raise BoundedTransportError(
                "invalid_budget_config",
                "aggregate_budget and budget_stage must be supplied together",
            )
        if aggregate_budget is not None:
            assert budget_stage is not None
            aggregate_budget.preallocate(budget_stage, self.approved_ceiling_units)
        self.call_count = 0
        self.request: dict[str, Any] | None = None
        self.response: dict[str, Any] | None = None
        self.usage: dict[str, Any] | None = None
        self.actual_units: int | None = None
        self.total_actual_units = 0
        self.last_request_digest = ""
        self._used = False
        self._blocked = False

    @property
    def used(self) -> bool:
        return self._used

    # -- pre-dispatch validation -----------------------------------------
    def _validate_request(self, request: Any) -> dict[str, Any]:
        if type(request) is not dict or set(request) != _REQUEST_KEYS:
            raise BoundedTransportError(
                "invalid_request", "request must have exact system/user/payload/model keys"
            )
        if request.get("model") != self.pinned_model:
            raise BoundedTransportError(
                "model_mismatch", "request model does not match the pinned model"
            )
        for key in ("system", "user"):
            value = request.get(key)
            if type(value) is not str or not value.strip():
                raise BoundedTransportError(
                    "invalid_request", f"{key} must be nonblank text"
                )
        payload = request.get("payload")
        if type(payload) is not dict or set(payload) != _PAYLOAD_KEYS:
            raise BoundedTransportError(
                "invalid_request", "request payload shape is not the writer default payload"
            )
        temperature = payload.get("temperature")
        if (
            type(temperature) is bool
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
        ):
            raise BoundedTransportError(
                "invalid_request", "payload temperature must be a finite number"
            )
        max_tokens = payload.get("max_tokens")
        if type(max_tokens) is not int or max_tokens <= 0:
            raise BoundedTransportError(
                "invalid_request", "payload max_tokens must be a positive integer"
            )
        if max_tokens > self.max_output_tokens:
            raise BoundedTransportError(
                "max_output_exceeded",
                "request max_tokens exceeds the approved max_output_tokens",
            )
        if payload.get("response_format") != {"type": "json_object"}:
            raise BoundedTransportError(
                "invalid_request", "payload response_format must request json_object"
            )
        return payload

    # -- exclusive append-only run record --------------------------------
    def _record_base(self, request: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema": RECORD_SCHEMA,
            "pinned_model": self.pinned_model,
            "request_digest": request_digest(request),
            "approved_request_digest": self.approved_request_digest,
            "input_bound_source": self.bound_source,
            "request_input_token_upper_bound": self.request_input_token_upper_bound,
            "max_output_tokens": self.max_output_tokens,
            "input_rate_units_per_token": self.input_rate_units_per_token,
            "output_rate_units_per_token": self.output_rate_units_per_token,
            "approved_ceiling_units": self.approved_ceiling_units,
            "reserved_units": self.reserved_units,
        }
        if self.pinned_route is not None:
            base["pinned_route"] = self.pinned_route
        if self.pinned_family is not None:
            base["pinned_family"] = self.pinned_family
        if self.aggregate_budget is not None:
            base["budget_stage"] = self.budget_stage
            base["aggregate_ceiling_units"] = (
                self.aggregate_budget.approved_ceiling_units
            )
            base["stage_ceiling_units"] = self.approved_ceiling_units
        return base

    def _append_record(self, event: Mapping[str, Any]) -> None:
        line = json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n"
        try:
            with self.record_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise BoundedTransportError(
                "run_record_update_failed", "cannot update the exclusive run record"
            ) from exc

    def _reserve(self, request: Mapping[str, Any]) -> None:
        event = dict(self._record_base(request))
        event["state"] = "reserved"
        if self.call_count > 0:
            self._append_record(event)
            return
        line = json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n"
        try:
            fd = os.open(
                self.record_path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except FileExistsError as exc:
            raise BoundedTransportError(
                "run_record_exists",
                "exclusive run record already exists; retry or restart refused",
            ) from exc
        except OSError as exc:
            raise BoundedTransportError(
                "run_record_unavailable",
                "exclusive run record cannot be created before dispatch",
            ) from exc
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        except OSError as exc:
            raise BoundedTransportError(
                "run_record_unavailable",
                "reservation could not be persisted before dispatch",
            ) from exc
        finally:
            os.close(fd)

    def _ambiguous(
        self,
        code: str,
        *,
        finish_reason: Any = None,
        has_finish_reason: bool = False,
    ) -> None:
        event = dict(self._record_base(self.request or {}))
        event.update({"state": "ambiguous", "reason": code})
        if has_finish_reason:
            if isinstance(finish_reason, (str, int, float, bool)) or finish_reason is None:
                event["finish_reason"] = finish_reason
            else:
                event["finish_reason"] = str(finish_reason)
        try:
            self._append_record(event)
        except BoundedTransportError:
            # The reserved record already blocks any retry/restart.
            pass

    # -- response validation ---------------------------------------------
    def _validate_response(self, response: Any) -> tuple[dict[str, Any], int]:
        if type(response) is not dict:
            raise BoundedTransportError(
                "missing_response", "transport returned no completion object"
            )
        if response.get("model") != self.configured_model:
            raise BoundedTransportError(
                "response_model_mismatch",
                "response model does not match the configured model",
            )
        choices = response.get("choices")
        if type(choices) is not list or len(choices) != 1:
            raise BoundedTransportError(
                "choice_count_invalid", "response must contain exactly one choice"
            )
        choice = choices[0]
        if type(choice) is not dict:
            raise BoundedTransportError("invalid_response", "choice must be an object")
        finish_reason = choice.get("finish_reason")
        if finish_reason != "stop":
            raise BoundedTransportError(
                "finish_reason_not_stop",
                "response is truncated or did not finish with stop",
                finish_reason=finish_reason,
                has_finish_reason=True,
            )
        message = choice.get("message")
        if type(message) is not dict:
            raise BoundedTransportError("missing_message", "choice has no message object")
        content = message.get("content")
        if type(content) is not str or not content.strip():
            raise BoundedTransportError(
                "missing_content", "choice has no nonblank message content"
            )
        usage = response.get("usage")
        if type(usage) is not dict:
            raise BoundedTransportError("missing_usage", "response has no usage object")
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if type(prompt_tokens) is not int or prompt_tokens <= 0:
            raise BoundedTransportError(
                "missing_usage", "usage.prompt_tokens must be a positive integer"
            )
        if type(completion_tokens) is not int or completion_tokens <= 0:
            raise BoundedTransportError(
                "missing_usage", "usage.completion_tokens must be a positive integer"
            )
        if prompt_tokens > self.request_input_token_upper_bound:
            raise BoundedTransportError(
                "input_usage_exceeds_bound",
                "response prompt_tokens exceeds the trusted input upper bound",
            )
        if completion_tokens > self.max_output_tokens:
            raise BoundedTransportError(
                "output_usage_exceeds_bound",
                "response completion_tokens exceeds max_output_tokens",
            )
        if "total_tokens" in usage:
            total = usage.get("total_tokens")
            if type(total) is not int or total != prompt_tokens + completion_tokens:
                raise BoundedTransportError(
                    "total_usage_mismatch",
                    "usage.total_tokens does not equal prompt + completion tokens",
                )
        actual_units = (
            prompt_tokens * self.input_rate_units_per_token
            + completion_tokens * self.output_rate_units_per_token
        )
        if actual_units < 0 or actual_units > self.reserved_units:
            raise BoundedTransportError(
                "actual_cost_exceeds_reservation",
                "actual cost exceeds the conservative reservation",
            )
        if actual_units > self.approved_ceiling_units or (
            self.total_actual_units + actual_units > self.approved_ceiling_units
        ):
            raise BoundedTransportError(
                "actual_cost_exceeds_ceiling",
                "actual cost exceeds the approved ceiling",
            )
        return usage, actual_units

    # -- single dispatch --------------------------------------------------
    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._blocked or self.call_count >= self.max_calls or (
            self._used and self.call_count == 0
        ):
            raise BoundedTransportError(
                "already_used", "bounded transport has already been used"
            )
        self._used = True
        snapshot = copy.deepcopy(request)
        try:
            self._validate_request(snapshot)
            canonical = canonical_request(snapshot)
            digest = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if self.approved_request_digest is not None:
                if digest != self.approved_request_digest:
                    raise BoundedTransportError(
                        "request_digest_mismatch",
                        "exact request (system/user/payload/model) does not match "
                        "the approved request digest",
                    )
                bound = self.request_input_token_upper_bound
                assert bound is not None
                if (
                    self.reserved_units + self.total_actual_units
                    > self.approved_ceiling_units
                ):
                    raise BoundedTransportError(
                        "budget_insufficient",
                        "conservative reservation exceeds the approved ceiling",
                    )
            else:
                assert self.input_token_counter is not None
                try:
                    counted = self.input_token_counter(canonical)
                except Exception as exc:  # noqa: BLE001 - trusted counter outage
                    raise BoundedTransportError(
                        "input_counter_failed",
                        "trusted request input token counter failed",
                    ) from exc
                if type(counted) is not int or counted <= 0:
                    raise BoundedTransportError(
                        "input_counter_invalid",
                        "trusted request input token counter must return a positive integer",
                    )
                bound = counted
                self.request_input_token_upper_bound = bound
                reserved = (
                    bound * self.input_rate_units_per_token
                    + self.max_output_tokens * self.output_rate_units_per_token
                )
                self.reserved_units = reserved
                if (
                    reserved + self.total_actual_units > self.approved_ceiling_units
                ):
                    raise BoundedTransportError(
                        "budget_insufficient",
                        "conservative reservation exceeds the approved ceiling",
                    )
            self.request = snapshot
            self.last_request_digest = digest
            self._reserve(snapshot)
        except Exception:
            self._blocked = True
            raise
        self.call_count += 1
        try:
            raw_response = self.inner(copy.deepcopy(snapshot))
        except Exception as exc:  # noqa: BLE001 - charge status is ambiguous
            self._blocked = True
            self._ambiguous("transport_error")
            raise BoundedTransportError(
                "transport_error",
                "model transport failed; charge status ambiguous; no retry",
            ) from exc
        try:
            usage, actual_units = self._validate_response(raw_response)
        except BoundedTransportError as exc:
            self._blocked = True
            recorded = hasattr(exc, "finish_reason")
            self._ambiguous(
                exc.code,
                finish_reason=getattr(exc, "finish_reason", None),
                has_finish_reason=recorded,
            )
            raise
        event = dict(self._record_base(snapshot))
        event.update(
            {
                "state": "settled",
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "total_tokens": usage.get(
                    "total_tokens",
                    usage["prompt_tokens"] + usage["completion_tokens"],
                ),
                "actual_units": actual_units,
            }
        )
        try:
            self._append_record(event)
        except BoundedTransportError as exc:
            self._blocked = True
            raise BoundedTransportError(
                "ambiguous_charge",
                "response received but settlement record could not be written",
            ) from exc
        self.total_actual_units += actual_units
        self.response = copy.deepcopy(raw_response)
        self.usage = copy.deepcopy(usage)
        self.actual_units = actual_units
        return copy.deepcopy(raw_response)


__all__ = [
    "BoundedSingleUseTransport",
    "BoundedTransportError",
    "RECORD_SCHEMA",
    "ReplayAggregateBudget",
    "canonical_request",
    "read_record_events",
    "request_digest",
]
