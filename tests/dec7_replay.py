"""Isolated, publication-disabled preflight/replay for Susi's Dec 7 article.

The harness lives in the test tree and changes no production behaviour. It
wires the real commissioning adapter/HTTP contract, writer and independent
review boundaries around an explicitly supplied, disposable input bundle. It
never reads the service database or artifact directory, never reads host
credentials, never calls a model in preflight, and never publishes.

When the real market-investigation inputs are absent—or when a stage has no
supported model transport—it fails closed and returns a machine-readable
report naming the exact missing inputs and blockers. Deterministic writers,
synthetic fixtures and test review transports are not accepted as article
outputs. Model replay requires the bounded single-use transport wrapper in
``tests.dec7_bounded_transport`` (pinned model, conservative budget reservation
in an exclusive run record, single dispatch, validated response and cost).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import hashlib
import json
import re
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from tests.dec7_bounded_transport import (
    BoundedSingleUseTransport,
    ReplayAggregateBudget,
    read_record_events,
)

ROOT = Path(__file__).resolve().parents[1]
DESCRIPTOR_PATH = ROOT / "tests" / "fixtures" / "dec7_replay" / "article.json"
PREFLIGHT_SCHEMA = "dec7-replay-preflight/1"
ALLOWED_WRITER_MODES = frozenset({"openai", "openai-compatible"})
PUBLICATION_APPROVALS = frozenset({"owner", "none"})
ASSESSMENT_INPUT_NAMES = frozenset(
    {
        "brief",
        "legacy_response",
        "companion_response",
        "trusted_lookup",
        "trusted_clock",
    }
)
DRAFTING_INPUT_NAMES = frozenset({"review_pin", "required_points"})
NO_DRAFT_DISPOSITIONS = frozenset({"skip", "needs_reporting"})
ASSESSMENT_BLOCKER_CODES = frozenset(
    {
        "invalid_descriptor",
        "disposable_scope_required",
        "invalid_disposable_scope",
        "customer_tenant_forbidden",
        "customer_domain_forbidden",
        "publication_not_disabled",
        "unsafe_work_dir",
        "invalid_input_json",
        "invalid_brief",
        "invalid_legacy_response",
        "invalid_companion_response",
        "invalid_lookup",
        "invalid_trusted_clock",
        "execution_scope_mismatch",
        "reference_voice_mismatch",
        "reference_target_forbidden",
        "brief_policy_mismatch",
        "unsupported_deliverable",
        "unsupported_locale_set",
        "missing_manifest_hash_pin",
        "commissioning_hold",
        "reporting_packet_hold",
        "invalid_commission_decision",
        "manifest_hash_mismatch",
        "commission_post_refused",
        "commission_inputs_refused",
        "trusted_context_unavailable",
        "trusted_context_not_found",
        "run_identity_mismatch",
        "api_contract_mismatch",
    }
)

# Paths outside a disposable work directory that this harness must never touch.
_FORBIDDEN_WORK_PATHS = (
    ROOT / "var",
    Path("/srv"),
    Path("/REAIupdate"),
    Path("/SOCIAL"),
)


class NetworkDenied(RuntimeError):
    """An offline preflight attempted network access."""


class PaidModelCallDenied(RuntimeError):
    """An offline preflight attempted a model/provider call."""


class ReplayBlocked(RuntimeError):
    """The replay cannot proceed without clearing preflight blockers."""


class PublicationDisabledError(RuntimeError):
    """A publish/write attempted to reach a destination in this replay."""


def _issue(
    code: str,
    stage: str,
    detail: str,
    refs: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "code": code,
        "stage": stage,
        "detail": detail,
        "refs": list(refs),
    }


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _read_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_no_duplicate_keys,
    )


def _parse_aware(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


@contextlib.contextmanager
def offline_guard() -> Iterator[None]:
    """Deny sockets/DNS and every supported model call during preflight."""
    from editorial.providers import llm

    saved_socket = (
        socket.socket.connect,
        socket.socket.connect_ex,
        socket.create_connection,
        socket.getaddrinfo,
    )
    saved_llm = (llm.chat, llm.chain, llm.gateway_chat_completion)

    def deny_network(*_args: Any, **_kwargs: Any) -> Any:
        raise NetworkDenied("outbound network is disabled in the Dec 7 replay harness")

    def deny_paid(*_args: Any, **_kwargs: Any) -> Any:
        raise PaidModelCallDenied(
            "paid/model calls are disabled in the Dec 7 replay preflight"
        )

    socket.socket.connect = deny_network  # type: ignore[method-assign]
    socket.socket.connect_ex = deny_network  # type: ignore[method-assign]
    socket.create_connection = deny_network
    socket.getaddrinfo = deny_network
    llm.chat = deny_paid  # type: ignore[assignment]
    llm.chain = deny_paid  # type: ignore[assignment]
    llm.gateway_chat_completion = deny_paid  # type: ignore[assignment]
    try:
        yield
    finally:
        (
            socket.socket.connect,
            socket.socket.connect_ex,
            socket.create_connection,
            socket.getaddrinfo,
        ) = saved_socket
        llm.chat, llm.chain, llm.gateway_chat_completion = saved_llm


def load_descriptor() -> dict[str, Any]:
    document = _read_json(DESCRIPTOR_PATH)
    if not isinstance(document, dict):
        raise ValueError("descriptor must be a JSON object")
    return document


def required_input_specs(descriptor: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = descriptor.get("required_inputs")
    if not isinstance(raw, list):
        raise ValueError("descriptor required_inputs must be a list")
    specs: list[dict[str, Any]] = []
    for row in raw:
        if not isinstance(row, dict):
            raise ValueError("descriptor required input must be an object")
        specs.append(dict(row))
    return specs


def check_work_dir(work_dir: Any) -> dict[str, Any] | None:
    if work_dir is None:
        return None
    resolved = Path(work_dir).resolve()
    for forbidden in _FORBIDDEN_WORK_PATHS:
        if _within(resolved, forbidden.resolve()):
            return _issue(
                "unsafe_work_dir",
                "isolation",
                "the replay work directory must not be inside a service data path",
                ("work_dir",),
            )
    return None


def check_publication_disabled(descriptor: Mapping[str, Any]) -> list[dict[str, Any]]:
    blockers: list[dict[str, Any]] = []
    publication = descriptor.get("publication")
    if not isinstance(publication, Mapping):
        return [_issue("invalid_descriptor", "publication", "missing publication block")]
    if publication.get("disabled") is not True:
        blockers.append(
            _issue(
                "publication_not_disabled",
                "publication",
                "descriptor publication.disabled must be true for this replay",
            )
        )
    policy = publication.get("policy")
    if not isinstance(policy, Mapping):
        blockers.append(
            _issue("invalid_descriptor", "publication", "missing publication.policy")
        )
        return blockers
    if policy.get("publish") is not False:
        blockers.append(
            _issue(
                "publication_not_disabled",
                "publication",
                "policy.publish must be false; this replay must not publish",
            )
        )
    if policy.get("approval") not in PUBLICATION_APPROVALS:
        blockers.append(
            _issue(
                "publication_not_disabled",
                "publication",
                "policy.approval must be owner or none; auto is not publication-disabled",
            )
        )
    if policy.get("on_unverified") != "hold":
        blockers.append(
            _issue(
                "publication_not_disabled",
                "publication",
                "policy.on_unverified must be hold",
            )
        )
    return blockers


def check_writer_boundary(writer_mode: Any) -> dict[str, Any] | None:
    if writer_mode in ALLOWED_WRITER_MODES:
        return None
    return _issue(
        "fake_or_unsupported_writer",
        "writer",
        f"writer mode {writer_mode!r} is not an allowed real model writer; "
        f"allowed modes are {sorted(ALLOWED_WRITER_MODES)}; FakeWriter, "
        "WriterOutput and deterministic payload doubles are forbidden outputs",
        ("writers",),
    )


def require_replay_model_transport(transport: Any) -> BoundedSingleUseTransport:
    """Replay needs the bounded single-use wrapper, not authorized/metered booleans.

    The host must supply an unused wrapper with an explicit pinned model, an
    input-token upper bound bound to an approved exact request digest or a
    trusted counter invoked pre-dispatch on that exact request, output bound,
    integer rate units and positive approved ceiling. An existing run record
    means a prior or interrupted attempt; restart/retry is refused before any
    store or dispatch.
    """
    if transport is None:
        raise ReplayBlocked(
            "model transport is unavailable: supply a BoundedSingleUseTransport "
            "with an explicit pinned model, approved request input bound and "
            "approved budget ceiling"
        )
    if not isinstance(transport, BoundedSingleUseTransport):
        raise ReplayBlocked(
            "model transport is unavailable: authorized/metered booleans do not "
            "enforce a budget; isolated replay requires the bounded single-use "
            "transport wrapper with a pinned model, pre-dispatch reservation "
            "and response cost validation"
        )
    if transport.used or transport.call_count != 0:
        raise ReplayBlocked(
            "model transport is unavailable: bounded single-use transport was "
            "already used"
        )
    if transport.record_path.exists():
        raise ReplayBlocked(
            "model transport is unavailable: exclusive run record already exists; "
            "retry or restart is refused"
        )
    return transport


def _approved_gateway_rates(
    *,
    rate_card: Any,
    route: str,
    wire_model: str,
) -> tuple[int, int]:
    """Return approved input/output rate units for this exact route/model.

    The rate card is explicitly scoped: ``route -> wire_model -> {rate fields}``.
    A missing route/model entry or malformed/negative rate is rejected with a
    generic replay error before any transport reservation exists.
    """
    if not isinstance(rate_card, Mapping):
        raise ReplayBlocked("gateway rate approval rejected")
    by_route = rate_card.get(route)
    if not isinstance(by_route, Mapping):
        raise ReplayBlocked("gateway rate approval rejected")
    entry = by_route.get(wire_model)
    if not isinstance(entry, Mapping):
        raise ReplayBlocked("gateway rate approval rejected")
    input_rate = entry.get("input_rate_units_per_token")
    output_rate = entry.get("output_rate_units_per_token")
    if (
        type(input_rate) is not int
        or type(output_rate) is not int
        or input_rate < 0
        or output_rate < 0
    ):
        raise ReplayBlocked("gateway rate approval rejected")
    return input_rate, output_rate


def _approved_gateway_model_family(
    metadata: Mapping[str, Any],
    *,
    route: str,
    wire_model: str,
) -> str:
    """Resolve one exact route/wire model to its host-approved family.

    The metadata is an independent trusted host input keyed by the exact
    selected route and full prefixed wire model, never derived from the review
    pin. A missing entry, malformed value or unknown family is rejected before
    reservation/record creation and before any writer call.
    """
    from editorial.providers import extraction as _extraction

    if not isinstance(metadata, Mapping):
        raise ReplayBlocked("gateway model metadata rejected")
    by_route = metadata.get(route)
    if not isinstance(by_route, Mapping):
        raise ReplayBlocked("gateway model metadata rejected")
    entry = by_route.get(wire_model)
    family = entry.get("family") if isinstance(entry, Mapping) else entry
    if (
        not isinstance(family, str)
        or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", family) is None
        or family.casefold() in _extraction._UNKNOWN_FAMILIES
    ):
        raise ReplayBlocked("gateway model metadata rejected")
    return family


def build_bounded_gateway_transport(
    *,
    run_record_path: str | Path,
    available_routes: Any,
    gateway_url: str,
    gateway_token: str,
    gateway_stream: Callable[..., Any],
    approved_rate_card: Mapping[str, Any],
    approved_model_metadata: Mapping[str, Any] | None = None,
    gateway_timeout: float = 1800.0,
    input_token_counter: Callable[[str], int] | None = None,
    approved_request_digest: str | None = None,
    request_input_token_upper_bound: int | None = None,
    max_output_tokens: int,
    input_rate_units_per_token: int,
    output_rate_units_per_token: int,
    approved_ceiling_units: int,
    requested_model: str | None = None,
    aggregate_budget: ReplayAggregateBudget | None = None,
    budget_stage: str | None = None,
    max_calls: int = 1,
) -> BoundedSingleUseTransport:
    """Bind one bounded replay call to the existing Editorial gateway path.

    Route availability and every gateway dependency are injected explicitly:
    no ambient gateway/chain/key-file lookup, no direct provider key and no
    provider/model environment override. The URL and route set are restricted
    to the canonical replay gateway and fixed OpenCode -> CommandCode ->
    OpenRouter order. The first available route is chosen before the bounded
    transport is constructed/reserved. ``requested_model`` optionally names an
    explicit host-pinned logical model for that route (for the independent
    checker pin); ``None`` keeps the static chain model used by the writer. Its
    exact prefixed wire model (``gateway_model(route, model)``) must have an
    explicitly approved rate-card entry matching the supplied integer rates
    before reservation. The request carries that exact prefixed wire model,
    while the response ``model`` must equal the configured unprefixed logical
    model (``base_model``) exactly; any other response model is rejected as
    ``response_model_mismatch`` without prefix stripping or fuzzy matching.
    Optional ``approved_model_metadata`` binds that exact
    selected route and full wire model to a host-approved family string
    independently of any caller pin; the resolved family is recorded with the
    transport/run record and required for reviewed replay. That
    route/model/rate/family approval is pinned in the run record for this one
    request. Optional ``aggregate_budget`` and ``budget_stage`` preallocate this
    transport's stage ceiling under one shared aggregate ceiling before
    dispatch. The inner call invokes ``llm.gateway_chat_completion`` once with
    strict single-choice/index validation; failures return through the bounded
    wrapper as ambiguous, with no retry, fallback route or gateway-detail
    error leakage.
    """
    from editorial.providers import llm

    if not callable(gateway_stream):
        raise ReplayBlocked("gateway dependencies invalid")
    if not isinstance(gateway_url, str) or not gateway_url.strip():
        raise ReplayBlocked("gateway dependencies invalid")
    if not isinstance(gateway_token, str) or not gateway_token.strip():
        raise ReplayBlocked("gateway dependencies invalid")
    if (
        isinstance(gateway_timeout, bool)
        or not isinstance(gateway_timeout, (int, float))
        or gateway_timeout <= 0
    ):
        raise ReplayBlocked("gateway dependencies invalid")
    try:
        provider = llm.select_gateway_provider(
            available=available_routes,
            gateway_url=gateway_url,
            gateway_token=gateway_token,
        )
    except Exception:  # noqa: BLE001 - generic fail-closed before reservation
        raise ReplayBlocked("gateway route unavailable") from None
    route = provider.name
    base_model = provider.model if requested_model is None else requested_model
    if (
        not isinstance(base_model, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", base_model) is None
    ):
        raise ReplayBlocked("gateway model pin invalid")
    pinned_model = llm.gateway_model(route, base_model)
    configured_model = base_model
    model_family = (
        _approved_gateway_model_family(
            approved_model_metadata,
            route=route,
            wire_model=pinned_model,
        )
        if approved_model_metadata is not None
        else None
    )
    card_input, card_output = _approved_gateway_rates(
        rate_card=approved_rate_card,
        route=route,
        wire_model=pinned_model,
    )
    if (
        type(input_rate_units_per_token) is not int
        or type(output_rate_units_per_token) is not int
        or card_input != input_rate_units_per_token
        or card_output != output_rate_units_per_token
    ):
        raise ReplayBlocked("gateway rate approval rejected")

    def inner(request: Mapping[str, Any]) -> dict[str, Any]:
        if request.get("model") != pinned_model:
            raise ReplayBlocked("gateway request failed")
        payload = dict(request["payload"])
        payload["messages"] = [
            {"role": "system", "content": request["system"]},
            {"role": "user", "content": request["user"]},
        ]
        try:
            result = llm.gateway_chat_completion(
                base_url=provider.base_url,
                token=provider.api_key,
                model=pinned_model,
                body=payload,
                timeout=float(gateway_timeout),
                session=route == "opencode",
                stream=gateway_stream,
                require_single_choice=True,
                include_usage=True,
            )
        except Exception:  # noqa: BLE001 - generic replay failure, no detail leak
            raise ReplayBlocked("gateway request failed") from None
        if result.status_code != 200:
            raise ReplayBlocked("gateway request failed")
        try:
            data = result.json()
        except ValueError:
            raise ReplayBlocked("gateway request failed") from None
        if not isinstance(data, dict):
            raise ReplayBlocked("gateway request failed")
        return data

    return BoundedSingleUseTransport(
        inner=inner,
        run_record_path=run_record_path,
        pinned_model=pinned_model,
        configured_model=configured_model,
        pinned_route=route,
        pinned_family=model_family,
        input_token_counter=input_token_counter,
        approved_request_digest=approved_request_digest,
        request_input_token_upper_bound=request_input_token_upper_bound,
        max_output_tokens=max_output_tokens,
        input_rate_units_per_token=input_rate_units_per_token,
        output_rate_units_per_token=output_rate_units_per_token,
        approved_ceiling_units=approved_ceiling_units,
        aggregate_budget=aggregate_budget,
        budget_stage=budget_stage,
        max_calls=max_calls,
    )


_EXTRACTION_SYSTEM_PROMPT = (
    "You are the independent claim extraction checker for "
    "editorial.providers.extraction.\n"
    "The user message is one exact extraction/1 request JSON object. Use only "
    "that JSON request; do not use prior conversation, writer context, "
    "baseline, author notes or outside knowledge.\n"
    "Return only one JSON object with exactly these keys: "
    '{"version":"extraction/1","digest":"<request digest>","surfaces":'
    '[{"path":"<request surface path>","segments":'
    '[{"classification":"assertive","text":"<exact surface text>",'
    '"assertions":[{"text":"<exact literal inside the segment>"}]},'
    '{"classification":"nonassertive","text":"<exact surface text>",'
    '"reason":"<why the segment states no claim>"},'
    '{"classification":"recommendation","text":"<exact surface text>",'
    '"assertions":[{"text":"<exact literal inside the segment>"}]}]}]}'
    "\nAnswer every request surface path exactly once, in request order. Use "
    "only the classification values assertive, nonassertive and recommendation. "
    "Advice or recommendations framed as recommendations carry classification "
    "recommendation; its assertions list only factual assertions embedded in "
    "the advice and may be empty. Segments must "
    "be ordered as they appear in the surface; their exact text is matched "
    "sequentially and must cover every non-whitespace part of the surface, so "
    "any gap between segments may contain only whitespace. An assertive "
    "segment carries at least one assertion object with only the text key, "
    "and each assertion text must be an exact literal inside its segment. A "
    "nonassertive segment carries a nonblank reason. A recommendation segment "
    "carries an assertions list (possibly empty) of only embedded factual "
    "assertions, and may carry a nonblank reason. Do not return "
    "offsets, start, end, literal, kind, type or any other key; code computes segment "
    "positions from the exact text. Do not add approval, truth or publication "
    "verdicts."
)
_CLAIM_REVIEW_SYSTEM_PROMPT = (
    "You are the independent claim review checker for "
    "editorial.providers.claim_review.\n"
    "The user message is one exact claim-review/1 request JSON object. Use "
    "only that JSON request; do not use prior conversation, writer context, "
    "baseline, author notes or outside knowledge.\n"
    "Return only one JSON object with exactly these keys: "
    '{"version":"claim-review/1","digest":"<request digest>","assertions":'
    '[{"id":"<request assertion id>",'
    '"verdict":"supported|contradicted|unresolved","reason":"<reason>",'
    '"scope":{"status":"<status>","reason":"<reason>"},'
    '"certainty":{"status":"<status>","reason":"<reason>"},'
    '"inference":{"status":"<status>","reason":"<reason>"},'
    '"citations":[{"source_id":"<source id>","passage_id":"<passage id>",'
    '"literal":"<exact literal in that passage>"}]}],'
    '"required_points":[{"id":"<request point id>",'
    '"verdict":"present|omitted","reason":"<reason>",'
    '"citations":[{"source_id":"<source id>","passage_id":"<passage id>",'
    '"literal":"<exact literal in that passage>"}],'
    '"copy_spans":[{"path":"<finished surface path>",'
    '"literal":"<exact literal in that surface>"}]}]}'
    "\nReturn exactly one assertion review for every request assertion id and "
    "exactly one required point review for every request required point id, "
    "with no unknown keys or ids. Scope status is one of matches, narrower, "
    "broader, different, not_applicable. Certainty status is one of matches, "
    "stronger_than_source, weaker_than_source, different, not_applicable. "
    "Inference status is one of directly_stated, supported_inference, "
    "unsupported_inference, not_applicable. A supported or contradicted "
    "assertion review and a present required point need at least one citation. "
    "A present required point also needs at least one copy span; an omitted "
    "required point returns an empty copy_spans list. Citations and copy spans carry exact "
    "literals copied from the named passage or finished surface. Do not return "
    "start, end, offsets or any other key: code locates each literal and "
    "computes its position. Omit calculation and its span fields unless you "
    "are checking explicit arithmetic in the assertion; never return a partial "
    "calculation object.\n"
    "Review only the listed request assertions. Recommendation or advice text "
    "is not itself a factual assertion; review a recommendation only through "
    "any factual assertion embedded in it and listed in the request.\n"
    "When checking explicit arithmetic, include calculation with exactly one "
    'of these full shapes: {"operation":"compare","operator":"gt|gte|lt|lte|eq|ne",'
    '"left":<operand>,"right":<operand>} and assertion-review keys left_span, '
    'relation_span and right_span; {"operation":"difference","minuend":<operand>,'
    '"subtrahend":<operand>,"result":"<exact decimal string>","precision":0} and '
    'assertion-review key result_span; or {"operation":"percentage_change",'
    '"from":<operand>,"to":<operand>,"basis":"from|to",'
    '"result":"<exact decimal string>","precision":0} and assertion-review key '
    "result_span. An <operand> is exactly "
    '{"value":"<exact decimal string>","currency":"<three-letter ISO currency>",'
    '"grounding":<grounding>} or '
    '{"value":"<exact decimal string>","unit":"<unit>",'
    '"grounding":<grounding>} or '
    '{"range":{"min":"<exact decimal string>","max":"<exact decimal string>",'
    '"min_grounding":<grounding>,"max_grounding":<grounding>},'
    '"currency":"<three-letter ISO currency>"} (or "unit":"<unit>" instead of '
    "currency). A <grounding> is exactly "
    '{"source_id":"<source id>","passage_id":"<passage id>",'
    '"span":"<exact literal in that passage>"}. Difference and '
    "percentage_change require exact operands; compare operands may be exact "
    "values or closed ranges. Grounding spans must lie inside the "
    "cited source literals at numeric token boundaries. Each span object has "
    "only the key literal and its value is an exact literal within the "
    "assertion text.\n"
    "For a required point with attribution_required true, judge it present "
    "only when the finished copy states the claim with in-text attribution to "
    "the named origin or publisher and never as the writer's own assertion; "
    "for a republication, naming the origin (for example, an agency or official "
    "who said it) is enough. Otherwise return omitted. Attribution established earlier in the same "
    "paragraph counts when the claim or passage explicitly refers back to it "
    "(for example, \"the same report\"); attribution only in another paragraph "
    "does not count. Do not add approval, truth or publication verdicts."
)
_REVIEW_REQUEST_KEYS = frozenset(
    {
        "version",
        "digest",
        "locale",
        "deliverable",
        "surfaces",
        "assertions",
        "required_points",
        "sources",
    }
)


def _validate_review_adapter_request(request: Any) -> dict[str, Any]:
    """Check the provider request shape before spending a model call.

    The extraction and claim-review providers own all protocol and evidence
    criteria. This adapter only refuses a malformed/extra-key request envelope
    so it never dispatches a prompt containing anything beyond the exact
    typed request built by those providers.
    """
    from editorial.providers.extraction import ExtractionError

    if type(request) is not dict:
        raise ExtractionError("invalid_request", "provider request must be an object")
    if set(request) != _REVIEW_REQUEST_KEYS:
        raise ExtractionError(
            "invalid_request",
            "claim-review/1 request must have exactly its provider keys",
        )
    if request.get("version") != "claim-review/1":
        raise ExtractionError("invalid_request", "review request version is not supported")
    for key in ("digest", "locale", "deliverable"):
        if type(request.get(key)) is not str or not request[key]:
            raise ExtractionError("invalid_request", f"review request {key} is missing")
    for key in ("surfaces", "assertions", "required_points", "sources"):
        if type(request.get(key)) is not list:
            raise ExtractionError("invalid_request", f"review request {key} must be a list")
    return request


class BoundedReviewRequestAdapter:
    """Fresh-context adapter from a provider request to a bounded gateway call.

    The extraction and claim-review providers build their own exact typed
    request. This replay-only adapter wraps that exact JSON as the sole user
    content of a new bounded model request, with a stage-specific system
    prompt. No writer prompt, previous message, baseline, author notes or
    writer claims enter the context. The bounded transport's route and pinned
    wire model must bind to the explicit pin's checker model; the returned
    envelope records that resolved checker identity and a complete finish.
    """

    def __init__(
        self,
        transport: Any,
        *,
        stage: str,
        pin: Mapping[str, Any],
        temperature: float = 0.0,
    ) -> None:
        from editorial.providers import extraction as _extraction
        from editorial.providers import llm

        if stage not in {"extraction", "review", "document_set_coverage"}:
            raise ReplayBlocked("review adapter stage invalid")
        validated_transport = require_replay_model_transport(transport)
        try:
            pinned = _extraction._validate_pin(pin)
        except _extraction.ExtractionError as exc:
            raise ReplayBlocked(f"invalid_review_pin: {exc.code}") from None
        checker_model = pinned["checker"]["model"]
        if validated_transport.pinned_route is not None:
            approved_family = getattr(
                validated_transport, "pinned_family", None
            )
            if not isinstance(approved_family, str) or not approved_family:
                raise ReplayBlocked(
                    "gateway model metadata family is required for the review adapter"
                )
            if (
                pinned["checker"]["family"].strip().casefold()
                != approved_family.casefold()
            ):
                raise ReplayBlocked(
                    "review pin checker family does not match approved model metadata"
                )
            try:
                expected_wire = llm.gateway_model(
                    validated_transport.pinned_route, checker_model
                )
            except Exception:  # noqa: BLE001 - fail closed before dispatch
                raise ReplayBlocked(
                    "review transport does not match the pinned checker model"
                ) from None
            if expected_wire != validated_transport.pinned_model:
                raise ReplayBlocked(
                    "review transport does not match the pinned checker model"
                )
        elif _extraction._model_tail(
            validated_transport.pinned_model
        ) != _extraction._model_tail(checker_model):
            raise ReplayBlocked(
                "review transport does not match the pinned checker model"
            )
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or temperature != temperature
            or temperature in (float("inf"), float("-inf"))
        ):
            raise ReplayBlocked("review adapter temperature invalid")
        self.transport = validated_transport
        self.stage = stage
        self.pin = pinned
        self.temperature = float(temperature)
        self.last_provider_request: dict[str, Any] | None = None
        self.last_model_request: dict[str, Any] | None = None
        self.last_envelope: dict[str, Any] | None = None

    @property
    def last_model_response(self) -> dict[str, Any] | None:
        response = getattr(self.transport, "response", None)
        return copy.deepcopy(response) if isinstance(response, Mapping) else None

    @property
    def last_usage(self) -> dict[str, Any] | None:
        usage = getattr(self.transport, "usage", None)
        return copy.deepcopy(usage) if isinstance(usage, Mapping) else None

    @property
    def last_finish_reason(self) -> str | None:
        response = getattr(self.transport, "response", None)
        if isinstance(response, Mapping):
            choices = response.get("choices")
            if (
                isinstance(choices, list)
                and choices
                and isinstance(choices[0], Mapping)
            ):
                finish = choices[0].get("finish_reason")
                if isinstance(finish, str) and finish:
                    return finish
        envelope = self.last_envelope
        if isinstance(envelope, Mapping):
            routing = envelope.get("routing")
            if isinstance(routing, Mapping):
                finish = routing.get("finish")
                if isinstance(finish, str) and finish:
                    return finish
        return None

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        from editorial.providers import extraction as _extraction
        from editorial.providers.extraction import ExtractionError

        provider_request = copy.deepcopy(request)
        if self.stage == "extraction":
            _extraction._validate_request(provider_request)
            system = _EXTRACTION_SYSTEM_PROMPT
        elif self.stage == "document_set_coverage":
            from editorial.providers import document_set_coverage

            document_set_coverage.validate_document_set_coverage_request(provider_request)
            system = document_set_coverage.SYSTEM_PROMPT
        else:
            _validate_review_adapter_request(provider_request)
            system = _CLAIM_REVIEW_SYSTEM_PROMPT
        try:
            user = json.dumps(
                provider_request,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError):
            raise ExtractionError(
                "invalid_request", "provider request is not canonical JSON"
            ) from None
        if json.loads(user) != provider_request:
            raise ExtractionError(
                "invalid_request", "provider request did not round-trip exactly"
            )
        model_request = {
            "system": system,
            "user": user,
            "payload": {
                "temperature": self.temperature,
                "max_tokens": self.transport.max_output_tokens,
                "response_format": {"type": "json_object"},
            },
            "model": self.transport.pinned_model,
        }
        self.last_provider_request = provider_request
        self.last_model_request = copy.deepcopy(model_request)
        response = self.transport(copy.deepcopy(model_request))
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ExtractionError(
                "invalid_transport_response",
                "bounded transport returned no message content",
            ) from None
        if type(content) is not str or not content.strip():
            raise ExtractionError(
                "invalid_transport_response",
                "bounded transport returned blank message content",
            )
        envelope = {
            "raw": content,
            "routing": {
                "checker": dict(self.pin["checker"]),
                "finish": "complete",
            },
        }
        self.last_envelope = copy.deepcopy(envelope)
        return envelope


def build_bounded_extraction_adapter(
    transport: Any, *, pin: Mapping[str, Any], temperature: float = 0.0
) -> BoundedReviewRequestAdapter:
    return BoundedReviewRequestAdapter(
        transport, stage="extraction", pin=pin, temperature=temperature
    )


def build_bounded_claim_review_adapter(
    transport: Any, *, pin: Mapping[str, Any], temperature: float = 0.0
) -> BoundedReviewRequestAdapter:
    return BoundedReviewRequestAdapter(
        transport, stage="review", pin=pin, temperature=temperature
    )


def build_bounded_document_set_coverage_adapter(
    transport: Any, *, pin: Mapping[str, Any], temperature: float = 0.0
) -> BoundedReviewRequestAdapter:
    return BoundedReviewRequestAdapter(
        transport,
        stage="document_set_coverage",
        pin=pin,
        temperature=temperature,
    )


def validate_review_replay_prerequisites(
    *,
    pin: Any,
    required_points: Any,
    writer_transport: Any,
    extraction_transport: Any,
    review_transport: Any,
    aggregate_budget: Any = None,
    approved_model_metadata: Any = None,
) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, Any]]:
    """Validate explicit review inputs and three shared-budget transports.

    No model call, run record, work directory or store is created here. The
    writer, extraction and review transports must each be unused bounded
    single-use wrappers with distinct run records, and all three stage
    ceilings must already be preallocated under one aggregate ceiling that
    includes the writer. Gateway-backed transports additionally require
    ``approved_model_metadata`` keyed by exact selected route and full wire
    model to family, independent of the supplied pin; forged families and
    wrong namespaces are rejected before any writer call. Non-gateway
    synthetic transports retain the existing tail-only binding.
    """
    from editorial.providers import claim_review
    from editorial.providers import llm
    from editorial.providers.extraction import ExtractionError, _model_tail, _validate_pin

    transports = {
        "writer": require_replay_model_transport(writer_transport),
        "extraction": require_replay_model_transport(extraction_transport),
        "review": require_replay_model_transport(review_transport),
    }
    if len({id(item) for item in transports.values()}) != 3:
        raise ReplayBlocked(
            "writer, extraction and review require separate single-use transports"
        )
    record_paths = {
        stage: Path(item.record_path).resolve()
        for stage, item in transports.items()
    }
    if len(set(record_paths.values())) != 3:
        raise ReplayBlocked(
            "writer, extraction and review transports need distinct run records"
        )
    try:
        normalized_pin = _validate_pin(pin)
    except ExtractionError as exc:
        raise ReplayBlocked(f"invalid_review_pin: {exc.code}") from None
    gateway_backed = any(
        item.pinned_route is not None for item in transports.values()
    )
    if gateway_backed:
        if not all(
            item.pinned_route is not None for item in transports.values()
        ):
            raise ReplayBlocked(
                "reviewed replay requires gateway-backed writer, extraction and "
                "review transports together"
            )
        if not isinstance(approved_model_metadata, Mapping):
            raise ReplayBlocked(
                "approved model metadata is required for gateway-backed reviewed replay"
            )
        approved_families: dict[str, str] = {}
        for stage, item in transports.items():
            if (
                not isinstance(getattr(item, "pinned_family", None), str)
                or not item.pinned_family
            ):
                raise ReplayBlocked(
                    "approved model family metadata is required for gateway-backed "
                    "reviewed replay"
                )
            approved_family = _approved_gateway_model_family(
                approved_model_metadata,
                route=item.pinned_route,
                wire_model=item.pinned_model,
            )
            if item.pinned_family.casefold() != approved_family.casefold():
                raise ReplayBlocked(
                    f"transport family does not match approved model metadata for {stage}"
                )
            approved_families[stage] = approved_family
        writer_expected = llm.gateway_model(
            transports["writer"].pinned_route,
            normalized_pin["writer"]["model"],
        )
        if writer_expected != transports["writer"].pinned_model:
            raise ReplayBlocked(
                "review pin writer model does not match the bounded writer transport"
            )
        if (
            normalized_pin["writer"]["family"].strip().casefold()
            != approved_families["writer"].casefold()
        ):
            raise ReplayBlocked(
                "review pin writer family does not match approved model metadata"
            )
        for stage in ("extraction", "review"):
            item = transports[stage]
            expected = llm.gateway_model(
                item.pinned_route, normalized_pin["checker"]["model"]
            )
            if expected != item.pinned_model:
                raise ReplayBlocked(
                    f"review pin checker model does not match the bounded {stage} transport"
                )
            if (
                normalized_pin["checker"]["family"].strip().casefold()
                != approved_families[stage].casefold()
            ):
                raise ReplayBlocked(
                    f"review pin checker family does not match approved model metadata for {stage}"
                )
    elif _model_tail(normalized_pin["writer"]["model"]) != _model_tail(
        transports["writer"].pinned_model
    ):
        # Non-gateway synthetic transports keep the existing tail-only binding.
        raise ReplayBlocked(
            "review pin writer model does not match the bounded writer transport"
        )
    if not isinstance(required_points, (list, tuple)) or not required_points:
        raise ReplayBlocked("invalid_required_points: required points are required")
    try:
        normalized_points = claim_review._validate_required_points(required_points)
    except ExtractionError as exc:
        raise ReplayBlocked(f"invalid_required_points: {exc.code}") from None
    budget_objects = [
        item.aggregate_budget for item in transports.values()
    ]
    if any(item is None for item in budget_objects):
        raise ReplayBlocked(
            "aggregate preallocated ceiling is required for writer, extraction "
            "and review"
        )
    budget = budget_objects[0]
    if any(item is not budget for item in budget_objects[1:]):
        raise ReplayBlocked(
            "writer, extraction and review transports must share one aggregate "
            "preallocated ceiling"
        )
    if aggregate_budget is not None and aggregate_budget is not budget:
        raise ReplayBlocked(
            "supplied aggregate budget does not match the transports"
        )
    for stage, item in transports.items():
        if item.budget_stage != stage:
            raise ReplayBlocked(
                "aggregate budget stages must be writer, extraction and review"
            )
    snapshot = budget.snapshot()
    stage_names = set(transports)
    extra_stages = set(snapshot["allocations"]) - stage_names
    if extra_stages - {"document_set_coverage"} or not stage_names.issubset(
        set(snapshot["allocations"])
    ):
        raise ReplayBlocked(
            "aggregate ceiling must preallocate writer, extraction and review"
        )
    for stage, item in transports.items():
        if snapshot["allocations"][stage] != item.approved_ceiling_units:
            raise ReplayBlocked("stage ceiling allocation does not match transport")
    if snapshot["allocated_units"] > snapshot["approved_ceiling_units"]:
        raise ReplayBlocked("preallocated stage ceilings exceed aggregate ceiling")
    return normalized_pin, normalized_points, snapshot


def model_call_paths() -> dict[str, Any]:
    """The exact supported call paths in this checkout, for the report."""
    from editorial.providers import llm

    return {
        "commissioning": {
            "adapter": "editorial.providers.research_commissioning.build_research_commissioning_input",
            "packet": "editorial.providers.reporting_packet.build_reporting_packet",
            "http_contract": "POST /v1/research-assessments (opt-in router; not mounted by create_app)",
            "trusted_context": "editorial.research_assessment_resolver.create_platform_context_resolver(lookup=..., clock=...) over research-assessment-lookup/1",
            "service_wiring": "Orchestrator.commissioning_provider is injected only; build_service/create_app pass none",
            "network_or_model_calls": False,
        },
        "writer": {
            "factory": "editorial.providers.writer.OpenAIWriter",
            "normal_path": "build_writer(settings) resolves shared LLM_KEYS_FILE/gateway/explicit key providers -> llm.chat with retries",
            "replay_path": "OpenAIWriter(model=<pinned>, providers=[], model_transport=BoundedSingleUseTransport(...)) one injected single call: real prompts + parsing, normal defaults temperature=0.4, request max_tokens from the injected bounded transport's max_output_tokens (default 24000)/response_format=json_object, no ambient config, fallback or retry; build_bounded_gateway_transport binds the inner call to llm.gateway_chat_completion via the canonical https://gateway.ai.cloudflare.com/v1/<account>/weareheadless URL, explicit injected route availability (fixed OpenCode -> CommandCode -> OpenRouter order), approved route+wire-model rate card checked before reservation, injected stream, replay-only stream_options.include_usage=true, strict replay single-choice/index SSE validation, no ambient/direct keys or provider override",
            "transport_requirement": "BoundedSingleUseTransport only: explicit pinned_model (no default), optional pinned_route recorded with it, input bound bound to an approved_request_digest of the exact canonical {system,user,payload,model} request or to a trusted input_token_counter invoked on that exact canonical request before dispatch, max_output_tokens, validated nonnegative integer rate units, positive approved_ceiling_units; conservative pre-dispatch reservation in an exclusive run record; verifies response model equals the configured unprefixed logical model while the request uses the pinned wire model, single choice, finish_reason=stop (a non-stop finish_reason is recorded on the ambiguous run-record event), message content, usage, total_tokens and actual integer-unit cost before draft acceptance; changed prompt/model/limits cannot reuse an approved binding; authorized/metered booleans alone are refused",
            "forbidden_outputs": ["FakeWriter", "WriterOutput", "FeeReplayWriter", "custom _call doubles"],
        },
        "independent_review": {
            "deterministic_check": "editorial.providers.verify.verify",
            "wired_quotation_judge": "Orchestrator._verify_and_judge -> editorial.providers.judge.judge_artifact -> llm.chat (legacy path only; _run_commissioned stops at held pending review)",
            "claim_review": "editorial.providers.claim_review.review_artifact / editorial.providers.quality_report.build_quality_report require injected extraction_transport and review_transport callables",
            "replay_adapter": "tests.dec7_replay.BoundedReviewRequestAdapter: serialises only the exact provider-built extraction/1 or claim-review/1 request into a fresh bounded context and calls BoundedSingleUseTransport built with build_bounded_gateway_transport(requested_model=pin.checker.model, approved_model_metadata=...) over llm.gateway_chat_completion; exact selected route/wire model family comes from trusted host-approved model metadata (never the pin); separate single-use reservations and aggregate preallocated ceiling cover writer, extraction and review; replay only, mocked SSE tests only",
            "production_model_transport": None,
            "interface_gaps": [
                "no production model-backed extraction/review prompt, transport implementation or API route exists in this checkout",
                "llm.PROVIDERS statically maps only DeepSeek-family models on the fixed OpenCode -> CommandCode -> OpenRouter chain, while the independent pin requires a distinct checker model and family; a replay host must supply an explicit checker model, exact route/wire-model family metadata and route/rate approval, and no live route proof exists",
                "no real gateway rate-card values, aggregate monetary cap enforcement or production ledger/report persistence exists; preflight stays blocked",
                "no production transition from a held draft pending review to verification/publication is wired; replay leaves the draft untouched and held",
            ],
            "status": "replay-only adapter exists in tests; no production model transport, real rate proof or publication wiring exists; deterministic/test review transports and fixtures are never classified as real",
        },
        "research_discovery": {
            "path": "editorial.providers.research.DeepSeekDiscovery -> _post_json to DeepSeek tools/search and tools/fetch (or gateway /deepseek/v1/tools/*)",
            "credential": "DEEPSEEK_API_KEY or gateway",
            "used_by_commissioned_replay": False,
        },
        "evidence_provider": {
            "path": "editorial.providers.evidence.EvidenceClient.from_settings -> GET /v1/manifests/{hash}?tenantId=",
            "credential": "EVIDENCE_PROVIDER_URL + EVIDENCE_PROVIDER_TOKEN",
            "used_by_commissioned_replay": False,
        },
    }


def cost_limits(descriptor_policy: Mapping[str, Any]) -> dict[str, Any]:
    from editorial.providers import judge, llm, research, translate, writer

    timeout = float(llm.DEFAULT_TIMEOUT_SECONDS)
    wall = llm.call_wall_seconds(timeout)
    return {
        "monetary": {
            "policy_max_cost_usd": descriptor_policy.get("max_cost_usd", 0.75),
            "policy_max_cost_usd_default": 0.75,
            "enforced": False,
            "evidence": [
                "src/editorial/models.py:248 defines Policy.max_cost_usd",
                "no consumer reads max_cost_usd anywhere in src/editorial (grep)",
                "docs/decisions.md:333 states 'Per-call cost accounting (policy has max_cost_usd, not yet enforced)'",
                "src/editorial/providers/research_commissioning.py validates legacy cost.costUsd <= 10000 and pins it at manifest pins.research[].costUsd, never against max_cost_usd",
            ],
        },
        "wall_clock": {
            "policy_deadline_seconds_per_locale": descriptor_policy.get(
                "deadline_seconds", 18000
            ),
            "total_deadline_formula": "max(1, deadline_seconds) * max(1, locales), floored at llm.call_wall_seconds(llm_timeout_seconds) * locales",
            "enforced": True,
            "evidence": [
                "src/editorial/models.py:252-262 Policy.deadline_seconds/total_deadline_seconds",
                "src/editorial/orchestrator.py:977-1000 Orchestrator.run monotonic deadline",
                "src/editorial/store.py:831-874 worker lease derived from post deadline",
            ],
        },
        "model_call_bounds": {
            "llm_timeout_seconds_default": timeout,
            "call_wall_seconds_default": wall,
            "call_wall_seconds_formula": "3 providers * (3 retries * timeout + 7s backoff) = 16221s",
            "writer_max_tokens": writer.WRITER_MAX_TOKENS,
            "judge_max_tokens": judge.JUDGE_MAX_TOKENS,
            "translator_max_tokens": translate.TRANSLATOR_MAX_TOKENS,
            "research_discovery_max_tokens": research.DISCOVERY_MAX_TOKENS,
            "max_tokens_ceiling": llm.MAX_TOKENS_CEILING,
            "evidence": [
                "src/editorial/providers/llm.py:309-349 defaults and call_wall_seconds",
                "src/editorial/providers/llm.py:563-566 MAX_TOKENS_CEILING",
            ],
        },
        "conclusion": (
            "No enforced monetary spend cap exists in production service code in "
            "this checkout. Policy max_cost_usd is declarative only. The isolated "
            "replay harness adds an explicit bounded single-use wrapper that "
            "reserves a conservative integer-unit cost against a host-approved "
            "ceiling before dispatch and validates usage/actual cost afterwards; "
            "production enforcement remains a gap. Enforced production bounds are "
            "wall-clock deadline, provider timeout/retry ceiling, and per-request "
            "max_tokens."
        ),
    }


REFERENCE_ARTICLE_KEYS = ("url", "slug", "domain", "voice", "path")
EXECUTION_SCOPE_KEYS = ("tenant", "site_id", "domain")


def _reference_customer_tenant(reference: Mapping[str, Any]) -> str:
    """The customer tenant label implied by the reference article's domain."""
    domain = str(reference.get("domain") or "").strip().lower().rstrip(".")
    labels = [label for label in domain.split(".") if label]
    return labels[-2] if len(labels) >= 2 else ""


def normalized_execution_scope(scope: Any) -> dict[str, str] | None:
    if not isinstance(scope, Mapping) or set(scope) != set(EXECUTION_SCOPE_KEYS):
        return None
    values: dict[str, str] = {}
    for key in EXECUTION_SCOPE_KEYS:
        value = scope.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
        values[key] = value.strip()
    values["domain"] = values["domain"].lower()
    return values


def validate_execution_scope(
    scope: Any, reference: Any
) -> list[dict[str, Any]]:
    """Require an explicit disposable execution scope, never the customer tenant."""
    if not isinstance(reference, Mapping):
        reference = {}
    if scope is None:
        return [
            _issue(
                "disposable_scope_required",
                "scope",
                "explicit disposable execution_scope {tenant, site_id, domain} "
                "is required; the fixture carries reference article metadata only",
                ("execution_scope",),
            )
        ]
    normalized = normalized_execution_scope(scope)
    if normalized is None:
        return [
            _issue(
                "invalid_disposable_scope",
                "scope",
                "execution_scope must be exactly {tenant, site_id, domain} with "
                "nonblank strings",
                ("execution_scope",),
            )
        ]
    blockers: list[dict[str, Any]] = []
    reference_tenant = _reference_customer_tenant(reference)
    reference_domain = str(reference.get("domain") or "").strip().lower()
    if reference_tenant and normalized["tenant"].lower() == reference_tenant:
        blockers.append(
            _issue(
                "customer_tenant_forbidden",
                "scope",
                "rehearsal must never use the reference article's customer tenant; "
                "supply a disposable tenant instead",
                ("execution_scope.tenant",),
            )
        )
    elif reference_domain and normalized["tenant"].lower() == reference_domain:
        blockers.append(
            _issue(
                "customer_tenant_forbidden",
                "scope",
                "rehearsal must never use the reference article's customer tenant; "
                "supply a disposable tenant instead",
                ("execution_scope.tenant",),
            )
        )
    domain = normalized["domain"]
    if reference_domain and (
        domain == reference_domain or domain.endswith("." + reference_domain)
    ):
        blockers.append(
            _issue(
                "customer_domain_forbidden",
                "scope",
                "execution_scope.domain must be disposable, not the reference "
                "article domain or one of its subdomains",
                ("execution_scope.domain",),
            )
        )
    return blockers


def _validate_descriptor(descriptor: Mapping[str, Any]) -> list[dict[str, Any]]:
    blockers: list[dict[str, Any]] = []
    if descriptor.get("schema") != "editorial-publication-disabled-replay/1":
        blockers.append(
            _issue(
                "invalid_descriptor",
                "descriptor",
                "unexpected replay descriptor schema",
            )
        )
    reference = descriptor.get("reference_article")
    if not isinstance(reference, Mapping):
        blockers.append(
            _issue("invalid_descriptor", "descriptor", "missing reference_article")
        )
    else:
        for key in REFERENCE_ARTICLE_KEYS:
            if not isinstance(reference.get(key), str) or not reference.get(key, "").strip():
                blockers.append(
                    _issue(
                        "invalid_descriptor",
                        "descriptor",
                        f"reference_article.{key} must be nonblank",
                    )
                )
        if "tenant" in reference or "site_id" in reference:
            blockers.append(
                _issue(
                    "invalid_descriptor",
                    "descriptor",
                    "reference_article must carry reference metadata only; "
                    "execution identity belongs in explicit execution_scope",
                )
            )
        if isinstance(reference.get("url"), str):
            from urllib.parse import urlparse

            parsed = urlparse(reference["url"])
            if (
                parsed.scheme != "https"
                or parsed.netloc != reference.get("domain")
            ):
                blockers.append(
                    _issue(
                        "invalid_descriptor",
                        "descriptor",
                        "reference_article.url must be https on reference_article.domain",
                    )
                )
            if parsed.path != reference.get("path"):
                blockers.append(
                    _issue(
                        "invalid_descriptor",
                        "descriptor",
                        "reference_article.url path does not match reference_article.path",
                    )
                )
    try:
        specs = required_input_specs(descriptor)
    except Exception as exc:  # noqa: BLE001
        blockers.append(
            _issue("invalid_descriptor", "descriptor", f"required_inputs: {exc}")
        )
    else:
        names = [row.get("name") for row in specs]
        files = [row.get("file") for row in specs]
        if len(names) != len(set(names)) or len(files) != len(set(files)):
            blockers.append(
                _issue(
                    "invalid_descriptor",
                    "descriptor",
                    "required_inputs names and files must be unique",
                )
            )
    return blockers


def _targets_reference_article(target: Any, reference: Mapping[str, Any]) -> bool:
    from urllib.parse import urlparse

    ref_url = str(reference.get("url") or "").strip().rstrip("/")
    ref_path = str(reference.get("path") or "").strip().rstrip("/")
    ref_slug = str(reference.get("slug") or "").strip()
    url = str(getattr(target, "url", "") or "").strip().rstrip("/")
    if url and ref_url and url == ref_url:
        return True
    if url:
        parsed = urlparse(url)
        path = (parsed.path or "").rstrip("/")
        if ref_path and path == ref_path:
            return True
        if (
            ref_slug
            and parsed.netloc == reference.get("domain")
            and ref_slug in [part for part in path.split("/") if part]
        ):
            return True
    external_id = str(getattr(target, "external_id", "") or "").strip()
    if external_id and external_id in {ref_slug, ref_path.lstrip("/"), ref_url}:
        return True
    return False


def validate_brief_data(
    raw: Any,
    descriptor: Mapping[str, Any],
    execution_scope: Mapping[str, Any] | None = None,
) -> tuple[Any | None, list[dict[str, Any]]]:
    from pydantic import ValidationError

    from editorial.models import Brief

    blockers: list[dict[str, Any]] = []
    try:
        brief = Brief.model_validate(raw)
    except (ValidationError, ValueError) as exc:
        return None, [
            _issue(
                "invalid_brief",
                "brief",
                f"Brief schema validation failed: {type(exc).__name__}",
                ("brief",),
            )
        ]
    reference = descriptor.get("reference_article", {})
    if not isinstance(reference, Mapping):
        reference = {}
    scope = normalized_execution_scope(execution_scope)
    if scope is not None:
        if brief.tenant != scope["tenant"]:
            blockers.append(
                _issue(
                    "execution_scope_mismatch",
                    "brief",
                    "brief.tenant does not match the explicit disposable execution scope",
                    ("brief.tenant", "execution_scope.tenant"),
                )
            )
        if brief.destination.site_id != scope["site_id"]:
            blockers.append(
                _issue(
                    "execution_scope_mismatch",
                    "brief",
                    "brief.destination.site_id does not match the explicit "
                    "disposable execution scope",
                    ("brief.destination.site_id", "execution_scope.site_id"),
                )
            )
        if brief.destination.domain.strip().lower() != scope["domain"]:
            blockers.append(
                _issue(
                    "execution_scope_mismatch",
                    "brief",
                    "brief.destination.domain does not match the explicit "
                    "disposable execution scope",
                    ("brief.destination.domain", "execution_scope.domain"),
                )
            )
    if brief.voice != reference.get("voice"):
        blockers.append(
            _issue(
                "reference_voice_mismatch",
                "brief",
                "brief.voice does not match the reference article voice (Susi)",
                ("brief.voice",),
            )
        )
    if _targets_reference_article(brief.target, reference):
        blockers.append(
            _issue(
                "reference_target_forbidden",
                "brief",
                "brief.target refers to the reference Dec 7 article, which stays "
                "excluded; a prior coverage target must be supplied independently",
                ("brief.target",),
            )
        )
    if brief.policy.publish is not False:
        blockers.append(
            _issue(
                "publication_not_disabled",
                "brief",
                "the real brief asks publish=true; this replay is publication-disabled",
                ("brief.policy.publish",),
            )
        )
    if brief.policy.approval not in PUBLICATION_APPROVALS:
        blockers.append(
            _issue(
                "publication_not_disabled",
                "brief",
                "brief.policy.approval must be owner or none",
                ("brief.policy.approval",),
            )
        )
    if brief.policy.on_unverified != "hold":
        blockers.append(
            _issue(
                "brief_policy_mismatch",
                "brief",
                "brief.policy.on_unverified must be hold",
                ("brief.policy.on_unverified",),
            )
        )
    if brief.artifact_kind != "article":
        blockers.append(
            _issue(
                "unsupported_deliverable",
                "brief",
                f"replay supports article only, got {brief.artifact_kind!r}",
                ("brief.deliverable",),
            )
        )
    if len(brief.locales) != 1:
        blockers.append(
            _issue(
                "unsupported_locale_set",
                "brief",
                "commissioning slice accepts one locale; real brief has "
                f"{len(brief.locales)}",
                ("brief.locales",),
            )
        )
    if not brief.evidence.manifest_hash:
        blockers.append(
            _issue(
                "missing_manifest_hash_pin",
                "brief",
                "brief.evidence.manifest_hash is required to bind the commissioned manifest",
                ("brief.evidence.manifest_hash",),
            )
        )
    return brief, blockers


def validate_legacy_response(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, Mapping) or set(raw) != {"status", "body"}:
        return [
            _issue(
                "invalid_legacy_response",
                "commissioning",
                "legacy_response must be exactly {status, body}",
                ("legacy_response",),
            )
        ]
    if raw.get("status") != 200 or not isinstance(raw.get("body"), Mapping):
        return [
            _issue(
                "invalid_legacy_response",
                "commissioning",
                "legacy_response must be HTTP 200 with a research-run/1 body",
                ("legacy_response",),
            )
        ]
    if raw["body"].get("schemaVersion") != "research-run/1":
        return [
            _issue(
                "invalid_legacy_response",
                "commissioning",
                "legacy_response.body.schemaVersion must be research-run/1",
                ("legacy_response",),
            )
        ]
    return []


def validate_companion_response(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, Mapping) or set(raw) != {"status", "body"}:
        return [
            _issue(
                "invalid_companion_response",
                "commissioning",
                "companion_response must be exactly {status, body}",
                ("companion_response",),
            )
        ]
    status = raw.get("status")
    body = raw.get("body")
    if status == 200:
        if not isinstance(body, Mapping) or body.get("schemaVersion") != "market-intelligence/1":
            return [
                _issue(
                    "invalid_companion_response",
                    "commissioning",
                    "companion_response HTTP 200 requires market-intelligence/1 body",
                    ("companion_response",),
                )
            ]
        return []
    if status == 404:
        if not isinstance(body, Mapping) or body.get("schemaVersion") != "error/1":
            return [
                _issue(
                    "invalid_companion_response",
                    "commissioning",
                    "companion_response HTTP 404 requires error/1 body",
                    ("companion_response",),
                )
            ]
        return []
    return [
        _issue(
            "invalid_companion_response",
            "commissioning",
            "companion_response status must be 200 or 404",
            ("companion_response",),
        )
    ]


def validate_lookup_basic(
    raw: Any, execution_scope: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    if not isinstance(raw, Mapping):
        return [_issue("invalid_lookup", "commissioning", "lookup must be an object")]
    if raw.get("schemaVersion") != "research-assessment-lookup/1":
        return [
            _issue(
                "invalid_lookup",
                "commissioning",
                "lookup.schemaVersion must be research-assessment-lookup/1",
                ("lookup",),
            )
        ]
    blockers: list[dict[str, Any]] = []
    scope = normalized_execution_scope(execution_scope)
    if scope is not None:
        if raw.get("tenantId") != scope["tenant"]:
            blockers.append(
                _issue(
                    "execution_scope_mismatch",
                    "commissioning",
                    "lookup.tenantId does not match the explicit disposable execution scope",
                    ("lookup.tenantId", "execution_scope.tenant"),
                )
            )
        if raw.get("siteId") != scope["site_id"]:
            blockers.append(
                _issue(
                    "execution_scope_mismatch",
                    "commissioning",
                    "lookup.siteId does not match the explicit disposable execution scope",
                    ("lookup.siteId", "execution_scope.site_id"),
                )
            )
    if not isinstance(raw.get("runId"), str) or not raw["runId"].strip():
        blockers.append(
            _issue("invalid_lookup", "commissioning", "lookup.runId is required")
        )
    if not isinstance(raw.get("assignments"), list):
        blockers.append(
            _issue("invalid_lookup", "commissioning", "lookup.assignments must be a list")
        )
    return blockers


def validate_clock(raw: Any) -> tuple[datetime | None, list[dict[str, Any]]]:
    if not isinstance(raw, Mapping) or set(raw) != {"as_of"}:
        return None, [
            _issue(
                "invalid_trusted_clock",
                "commissioning",
                'trusted_clock must be exactly {"as_of": "aware ISO timestamp"}',
                ("trusted_clock",),
            )
        ]
    parsed = _parse_aware(raw.get("as_of"))
    if parsed is None:
        return None, [
            _issue(
                "invalid_trusted_clock",
                "commissioning",
                "trusted_clock.as_of must be an aware ISO-8601 timestamp",
                ("trusted_clock",),
            )
        ]
    return parsed, []


def validate_review_pin_data(raw: Any) -> list[dict[str, Any]]:
    from editorial.providers import extraction
    from editorial.providers.extraction import ExtractionError

    try:
        extraction._validate_pin(raw)
    except ExtractionError as exc:
        return [
            _issue(
                "invalid_review_pin",
                "independent_review",
                f"review_pin rejected: {exc.code}",
                ("review_pin",),
            )
        ]
    return []


def validate_required_points_data(raw: Any) -> list[dict[str, Any]]:
    from editorial.providers import claim_review
    from editorial.providers.extraction import ExtractionError

    try:
        claim_review._validate_required_points(raw)
    except ExtractionError as exc:
        return [
            _issue(
                "invalid_required_points",
                "independent_review",
                f"required_points rejected: {exc.code}",
                ("required_points",),
            )
        ]
    return []


def _probe_commissioning(
    raw_inputs: Mapping[str, Any],
    brief: Any,
    descriptor: Mapping[str, Any],
    execution_scope: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Call the real trusted resolver, commissioning adapter and packet builder."""
    from editorial import commissioning
    from editorial.models import Post, PostState
    from editorial.providers.reporting_packet import build_reporting_packet
    from editorial.providers.research_commissioning import (
        STATUS_CONSIDERATION,
        build_research_commissioning_input,
    )
    from editorial.research_assessment_resolver import (
        create_platform_context_resolver,
    )

    blockers: list[dict[str, Any]] = []
    result_payload: dict[str, Any] = {
        "blockers": blockers,
        "summary": None,
        "context": None,
        "inputs": None,
        "packet": None,
        "post": None,
        "assessment": None,
        "drafting": None,
    }
    reference = descriptor.get("reference_article", {})
    if not isinstance(reference, Mapping):
        reference = {}
    scope_blockers = validate_execution_scope(execution_scope, reference)
    blockers.extend(scope_blockers)
    scope = normalized_execution_scope(execution_scope)
    if blockers or scope is None:
        return result_payload
    if (
        brief.tenant != scope["tenant"]
        or brief.destination.site_id != scope["site_id"]
        or brief.destination.domain.strip().lower() != scope["domain"]
    ):
        blockers.append(
            _issue(
                "execution_scope_mismatch",
                "commissioning",
                "brief tenant/destination does not match the explicit disposable "
                "execution scope",
                ("brief", "execution_scope"),
            )
        )
        return result_payload
    if brief.voice != reference.get("voice"):
        blockers.append(
            _issue(
                "reference_voice_mismatch",
                "commissioning",
                "brief.voice does not match the reference article voice (Susi)",
                ("brief.voice",),
            )
        )
        return result_payload
    if _targets_reference_article(brief.target, reference):
        blockers.append(
            _issue(
                "reference_target_forbidden",
                "commissioning",
                "brief.target refers to the reference Dec 7 article, which stays "
                "excluded; a prior coverage target must be supplied independently",
                ("brief.target",),
            )
        )
        return result_payload
    legacy = raw_inputs["legacy_response"]
    companion = raw_inputs["companion_response"]
    lookup = raw_inputs["trusted_lookup"]
    if not isinstance(lookup, Mapping):
        return result_payload
    if (
        lookup.get("tenantId") != scope["tenant"]
        or lookup.get("siteId") != scope["site_id"]
    ):
        blockers.append(
            _issue(
                "execution_scope_mismatch",
                "commissioning",
                "trusted lookup tenantId/siteId does not match the explicit "
                "disposable execution scope",
                ("lookup", "execution_scope"),
            )
        )
        return result_payload
    clock_dt, clock_blockers = validate_clock(raw_inputs["trusted_clock"])
    blockers.extend(clock_blockers)
    if clock_dt is None:
        return result_payload
    tenant = scope["tenant"]
    run_id = str(lookup.get("runId") or "")
    legacy_body = legacy.get("body") if isinstance(legacy, Mapping) else {}
    if not isinstance(legacy_body, Mapping):
        return result_payload
    if legacy_body.get("runId") != run_id:
        blockers.append(
            _issue(
                "run_identity_mismatch",
                "commissioning",
                "legacy_response.body.runId does not equal trusted lookup.runId",
                ("legacy_response.body.runId", "lookup.runId"),
            )
        )
        return result_payload

    async def lookup_fn(candidate_tenant: str, candidate_run: str) -> Any:
        if candidate_tenant == tenant and candidate_run == run_id:
            return copy.deepcopy(dict(lookup))
        return None

    resolver = create_platform_context_resolver(
        lookup=lookup_fn,
        clock=lambda: clock_dt,
    )
    try:
        context = asyncio.run(resolver(tenant, run_id))
    except Exception as exc:  # noqa: BLE001 - fail closed without provider detail
        blockers.append(
            _issue(
                "trusted_context_unavailable",
                "commissioning",
                "the real trusted lookup resolver refused the lookup: "
                f"{type(exc).__name__}",
                ("lookup",),
            )
        )
        return result_payload
    if context is None:
        blockers.append(
            _issue(
                "trusted_context_not_found",
                "commissioning",
                "trusted lookup resolved no assignment for this tenant/run",
                ("lookup",),
            )
        )
        return result_payload
    if (
        context.scope.tenant != scope["tenant"]
        or context.scope.site != scope["site_id"]
    ):
        blockers.append(
            _issue(
                "execution_scope_mismatch",
                "commissioning",
                "resolved context tenant/site does not match the explicit "
                "disposable execution scope",
                ("context.scope", "execution_scope"),
            )
        )
        return result_payload
    result = build_research_commissioning_input(
        legacy,
        companion,
        tenant=context.scope.tenant,
        site_id=context.scope.site,
        run_id=run_id,
        profile_revision=context.profile_revision,
        profile_hash=context.profile_hash,
        assignment_id=context.assignment_id,
        purpose=context.purpose,
        topic_identity=context.topic_identity,
        profile_id=context.profile_id,
        context_expiry=context.context_expiry,
        as_of=clock_dt,
        expected_companion_digest=context.expected_companion_digest,
        expected_question=context.expected_question,
        change_led=context.change_led,
        coverage=context.coverage,
        coverage_snapshot_id=context.coverage_snapshot_id,
        explicit_target_canonical_id=context.explicit_target_canonical_id,
        explicit_target_revision=context.explicit_target_revision,
        manifest_id=context.manifest_id,
    )
    if result.status != STATUS_CONSIDERATION or result.inputs is None:
        blockers.append(
            _issue(
                "commissioning_hold",
                "commissioning",
                f"adapter returned status={result.status!r} reason={result.reason!r}",
                result.missing_refs,
            )
        )
        return result_payload

    inputs = result.inputs
    packet = build_reporting_packet(
        inputs.manifest,
        expected=inputs.expected,
        request=inputs.request,
        provenance=inputs.provenance,
    )
    if packet.hold is not None:
        blockers.append(
            _issue(
                "reporting_packet_hold",
                "commissioning",
                f"real reporting packet held: {packet.hold.reason}",
                packet.hold.missing_refs,
            )
        )
        return result_payload
    if packet.decision is None:
        blockers.append(
            _issue(
                "invalid_commission_decision",
                "commissioning",
                "real reporting packet returned no commission decision",
            )
        )
        return result_payload
    decision = packet.decision
    disposition = decision.disposition
    if disposition not in {"new", "update_existing", "skip", "needs_reporting"}:
        blockers.append(
            _issue(
                "invalid_commission_decision",
                "commissioning",
                f"real reporting packet returned unknown disposition {disposition!r}",
                ("commission",),
            )
        )
        return result_payload

    if brief.evidence.manifest_hash != inputs.manifest["hash"]:
        blockers.append(
            _issue(
                "manifest_hash_mismatch",
                "commissioning",
                "brief.evidence.manifest_hash does not match the manifest computed "
                "from the captured real research responses",
                ("brief.evidence.manifest_hash",),
            )
        )
    post = Post(
        id=context.assignment_id,
        tenant=brief.tenant,
        state=PostState.QUEUED,
        brief=brief,
    )
    post_problem = commissioning.validate_commission_post(post)
    if post_problem is not None:
        blockers.append(
            _issue(
                "commission_post_refused",
                "commissioning",
                f"real commissioning validation refused the post: {post_problem[0]}",
                post_problem[1],
            )
        )
    inputs_problem = commissioning.validate_commission_inputs(post, inputs)
    if inputs_problem is not None:
        blockers.append(
            _issue(
                "commission_inputs_refused",
                "commissioning",
                f"real commission input validation refused: {inputs_problem[0]}",
                inputs_problem[1],
            )
        )
    if blockers:
        return result_payload

    terminal = disposition in {"skip", "needs_reporting"}
    target: dict[str, str] | None = None
    drafting_blockers: list[dict[str, Any]] = []
    if not terminal:
        target, target_problem = commissioning.resolve_commission_target(
            decision, inputs.request
        )
        if target_problem is not None:
            if disposition == "update_existing" and target_problem in {
                "unresolved_target",
                "stale_target",
            }:
                drafting_blockers.append(
                    _issue(
                        "update_target_required",
                        "drafting",
                        "assessment verdict is update_existing but no usable prior "
                        f"scoped update target was supplied ({target_problem})",
                        ("decision.target", "coverage"),
                    )
                )
            elif target_problem == "target_conflict":
                drafting_blockers.append(
                    _issue(
                        "target_conflict",
                        "drafting",
                        "brief/request target conflicts with the real commission "
                        "decision target",
                        ("brief.target", "decision.target"),
                    )
                )
            else:
                drafting_blockers.append(
                    _issue(
                        "invalid_commission_target",
                        "drafting",
                        f"commission target could not be resolved: {target_problem}",
                        ("decision.target",),
                    )
                )
        elif commissioning.commission_target_conflict(
            post, inputs.request, decision, target
        ):
            if disposition == "update_existing" and brief.target.mode == "new":
                drafting_blockers.append(
                    _issue(
                        "update_target_required",
                        "drafting",
                        "assessment verdict is update_existing; supply the prior "
                        "scoped update target rather than a new-story target",
                        ("brief.target", "decision.target"),
                    )
                )
            else:
                drafting_blockers.append(
                    _issue(
                        "target_conflict",
                        "drafting",
                        "brief target conflicts with the real commission decision target",
                        ("brief.target", "decision.target"),
                    )
                )
    target_info = (
        {
            "canonical_id": target["canonical_id"],
            "revision": target["revision"],
        }
        if target is not None
        else None
    )
    if (
        not terminal
        and inputs.analysis is not None
        and inputs.analysis.overflow_fields
    ):
        drafting_blockers.append(
            _issue(
                "bounded_analysis_overflow",
                "drafting",
                "bounded research analysis cannot preserve mandatory contrary "
                "evidence or unknowns whole; draft held before any writer call",
                tuple(
                    f"analysis.{name}"
                    for name in inputs.analysis.overflow_fields
                ),
            )
        )
    assessment = {
        "disposition": disposition,
        "reason": decision.reason,
        "missing_refs": list(decision.missing_refs),
        "target": target_info,
        "terminal": terminal,
    }
    drafting = {
        "required": not terminal,
        "ready": not terminal and not drafting_blockers,
        "outcome": "no_draft" if terminal else "draft",
        "target": target_info,
        "blockers": drafting_blockers,
    }
    result_payload.update(
        {
            "context": context,
            "inputs": inputs,
            "packet": packet,
            "post": post,
            "assessment": assessment,
            "drafting": drafting,
            "summary": {
                "adapter_status": result.status,
                "adapter_reason": result.reason,
                "manifest_hash": inputs.manifest["hash"],
                "packet_digest": packet.packet_digest,
                "disposition": disposition,
                "decision_reason": decision.reason,
                "target": target_info,
                "terminal": terminal,
                "sources": len(packet.sources),
                "passages": len(packet.selected_passage_ids),
                "findings": len(result.material.findings) if result.material else 0,
            },
        }
    )
    return result_payload


def _probe_api_contract(
    raw_inputs: Mapping[str, Any],
    descriptor: Mapping[str, Any],
    probe: Mapping[str, Any],
) -> dict[str, Any]:
    """Exercise the opt-in POST /v1/research-assessments wire contract in-process."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from editorial.config import Settings, Token
    from editorial.providers.reporting_packet import canonical_json
    from editorial.research_assessment_api import (
        RESPONSE_SCHEMA,
        create_research_assessment_router,
    )
    from editorial.research_assessment_resolver import (
        create_platform_context_resolver,
    )

    blockers: list[dict[str, Any]] = []
    lookup = raw_inputs["trusted_lookup"]
    clock_dt, _ = validate_clock(raw_inputs["trusted_clock"])
    assert clock_dt is not None
    tenant = str(lookup.get("tenantId") or "")
    run_id = str(lookup.get("runId") or "")

    async def lookup_fn(candidate_tenant: str, candidate_run: str) -> Any:
        if candidate_tenant == tenant and candidate_run == run_id:
            return copy.deepcopy(dict(lookup))
        return None

    resolver = create_platform_context_resolver(
        lookup=lookup_fn,
        clock=lambda: clock_dt,
    )
    disposable_token = "dec7-replay-contract-only-token"
    settings = Settings(
        writer="openai",
        adapters=set(),
        tokens={
            disposable_token: Token(
                token=disposable_token,
                tenant=tenant,
                scopes={"read", "write"},
            )
        },
    )
    app = FastAPI()
    app.state.settings = settings
    app.include_router(
        create_research_assessment_router(
            context_resolver=resolver,
            clock=lambda: clock_dt,
        )
    )
    companion = raw_inputs["companion_response"]
    legacy = raw_inputs["legacy_response"]
    envelope_digest = (
        "sha256:"
        + hashlib.sha256(
            canonical_json(companion["body"]).encode("utf-8")
        ).hexdigest()
        if companion.get("status") == 200
        else None
    )
    body = {
        "schemaVersion": "research-assessment/1",
        "tenantId": tenant,
        "runId": run_id,
        "handoff": {
            "schemaVersion": "platform-market-intelligence-handoff/1",
            "legacyResponse": copy.deepcopy(legacy),
            "companionResponse": copy.deepcopy(companion),
            "envelopeDigest": envelope_digest,
        },
    }
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=body,
            headers={"authorization": f"Bearer {disposable_token}"},
        )
    expected_decision = probe["packet"].decision.disposition
    expected_reason = probe["packet"].decision.reason
    summary: dict[str, Any] = {
        "status_code": response.status_code,
        "decision": None,
        "reason": None,
        "expected_decision": expected_decision,
        "expected_reason": expected_reason,
    }
    if response.status_code != 200:
        blockers.append(
            _issue(
                "api_contract_mismatch",
                "api_contract",
                f"POST /v1/research-assessments returned {response.status_code}",
                ("api",),
            )
        )
        return {"blockers": blockers, "summary": summary}
    try:
        parsed = response.json()
    except ValueError:
        parsed = {}
    summary["decision"] = parsed.get("decision") if isinstance(parsed, dict) else None
    summary["reason"] = parsed.get("reason") if isinstance(parsed, dict) else None
    expected_keys = {
        "schemaVersion",
        "tenantId",
        "runId",
        "decision",
        "reason",
    }
    if (
        not isinstance(parsed, dict)
        or set(parsed) != expected_keys
        or parsed.get("schemaVersion") != RESPONSE_SCHEMA
        or parsed.get("tenantId") != tenant
        or parsed.get("runId") != run_id
        or parsed.get("decision") != expected_decision
        or parsed.get("reason") != expected_reason
    ):
        blockers.append(
            _issue(
                "api_contract_mismatch",
                "api_contract",
                "POST /v1/research-assessments response did not match the "
                "existing minimal decision contract",
                ("api",),
            )
        )
    return {"blockers": blockers, "summary": summary}


def preflight(
    inputs_dir: str | Path | None = None,
    *,
    work_dir: str | Path | None = None,
    writer_mode: Any = None,
    execution_scope: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the offline preflight and return a JSON-serialisable report.

    Requires an explicit disposable execution scope; the fixture holds only
    reference article metadata. Assessment verdict and drafting readiness are
    separate: a real skip/needs_reporting verdict is a valid no-draft outcome
    without writer or review inputs, while update_existing requires a prior
    scoped update target and never drafts a new story. No storage, model,
    research, writer, review transport or adapter is invoked.
    """
    directory = (
        Path(inputs_dir)
        if inputs_dir is not None
        else DESCRIPTOR_PATH.parent / "inputs"
    )
    report: dict[str, Any] = {
        "schema": PREFLIGHT_SCHEMA,
        "status": "blocked",
        "reference_article": {},
        "execution_scope": dict(execution_scope)
        if isinstance(execution_scope, Mapping)
        else None,
        "publication_disabled": False,
        "inputs_dir": str(directory),
        "missing_inputs": [],
        "input_checks": [],
        "blockers": [],
        "assessment": None,
        "drafting": {
            "required": None,
            "ready": False,
            "outcome": "unknown",
            "target": None,
            "blockers": [],
        },
        "readiness": {
            "disposable_scope_ok": False,
            "real_inputs_present": False,
            "commissioning_contract_ok": False,
            "api_contract_ok": False,
            "drafting_required": None,
            "drafting_ready": False,
            "writer_path_supported": False,
            "independent_review_transport_supported": False,
            "paid_execution_allowed": False,
        },
        "isolation": {
            "disposable_only": True,
            "service_db_accessed": False,
            "service_files_accessed": False,
            "network_called": False,
            "model_called": False,
            "adapter_published": False,
            "work_dir": str(work_dir) if work_dir is not None else None,
        },
        "outputs": {
            "article_generated": False,
            "artifact_written": False,
            "published": False,
            "adapter_calls": 0,
            "model_calls": 0,
        },
        "model_call_paths": model_call_paths(),
        "cost_limits": {},
        "commissioning": None,
        "api_contract": None,
        "guards": {
            "offline_guard": "socket.connect/connect_ex/create_connection/getaddrinfo and llm.chat/chain/gateway disabled",
            "fake_writer_rejected": True,
            "fake_review_transports_rejected": True,
            "publication_routes_never_invoked": True,
        },
    }
    with offline_guard():
        try:
            descriptor = load_descriptor()
        except Exception as exc:  # noqa: BLE001
            report["blockers"].append(
                _issue(
                    "invalid_descriptor",
                    "descriptor",
                    f"cannot load replay descriptor: {type(exc).__name__}",
                )
            )
            return report
        reference = (
            descriptor.get("reference_article")
            if isinstance(descriptor.get("reference_article"), dict)
            else {}
        )
        report["reference_article"] = dict(reference)
        report["cost_limits"] = cost_limits(
            (descriptor.get("publication") or {}).get("policy") or {}
        )
        report["blockers"].extend(_validate_descriptor(descriptor))
        scope_blockers = validate_execution_scope(execution_scope, reference)
        report["blockers"].extend(scope_blockers)
        report["readiness"]["disposable_scope_ok"] = not scope_blockers
        scope = (
            normalized_execution_scope(execution_scope)
            if not scope_blockers
            else None
        )
        pub_blockers = check_publication_disabled(descriptor)
        report["blockers"].extend(pub_blockers)
        report["publication_disabled"] = not pub_blockers and not any(
            item.get("code") == "invalid_descriptor" for item in report["blockers"]
        )
        if work_dir is not None:
            work_issue = check_work_dir(work_dir)
            if work_issue is not None:
                report["blockers"].append(work_issue)
        runtime = (
            descriptor.get("runtime")
            if isinstance(descriptor.get("runtime"), dict)
            else {}
        )
        effective_writer_mode = (
            writer_mode if writer_mode is not None else runtime.get("writer")
        )

        specs = []
        try:
            specs = required_input_specs(descriptor)
        except Exception:
            specs = []
        raw_inputs: dict[str, Any] = {}
        deferred_review_issues: dict[str, list[dict[str, Any]]] = {}
        for spec in specs:
            name = str(spec.get("name") or "")
            filename = str(spec.get("file") or "")
            path = directory / filename
            entry = {
                "name": name,
                "file": filename,
                "stage": spec.get("stage", ""),
                "contract": spec.get("contract", ""),
                "present": False,
                "valid": False,
                "required": True,
            }
            report["input_checks"].append(entry)
            if not path.is_file():
                report["missing_inputs"].append(
                    {
                        "name": name,
                        "file": filename,
                        "stage": spec.get("stage", ""),
                        "contract": spec.get("contract", ""),
                        "reason": "missing_file",
                    }
                )
                continue
            try:
                parsed = _read_json(path)
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"unreadable JSON: {type(exc).__name__}"
                issue = _issue(
                    "invalid_input_json",
                    str(spec.get("stage") or "input"),
                    f"{filename} is not valid JSON: {type(exc).__name__}",
                    (filename,),
                )
                if name in DRAFTING_INPUT_NAMES:
                    deferred_review_issues[name] = [issue]
                else:
                    report["blockers"].append(issue)
                continue
            raw_inputs[name] = parsed
            entry["present"] = True
            if name == "brief":
                parsed_brief, issues = validate_brief_data(
                    parsed, descriptor, scope
                )
                if parsed_brief is not None:
                    raw_inputs["brief_model"] = parsed_brief
                report["blockers"].extend(issues)
                entry["valid"] = not issues
            elif name == "legacy_response":
                issues = validate_legacy_response(parsed)
                report["blockers"].extend(issues)
                entry["valid"] = not issues
            elif name == "companion_response":
                issues = validate_companion_response(parsed)
                report["blockers"].extend(issues)
                entry["valid"] = not issues
            elif name == "trusted_lookup":
                issues = validate_lookup_basic(parsed, scope)
                report["blockers"].extend(issues)
                entry["valid"] = not issues
            elif name == "trusted_clock":
                _, issues = validate_clock(parsed)
                report["blockers"].extend(issues)
                entry["valid"] = not issues
            elif name in DRAFTING_INPUT_NAMES:
                pass  # validated only when drafting is required
            else:
                entry["valid"] = True

        missing_names = {row["name"] for row in report["missing_inputs"]}
        assessment_missing = missing_names & ASSESSMENT_INPUT_NAMES
        report["readiness"]["real_inputs_present"] = not assessment_missing
        assessment_blockers = [
            item
            for item in report["blockers"]
            if item.get("code") in ASSESSMENT_BLOCKER_CODES
        ]
        assessment_ready = (
            not assessment_missing
            and not assessment_blockers
            and scope is not None
            and raw_inputs.get("brief_model") is not None
        )
        probe: dict[str, Any] | None = None
        if assessment_ready:
            probe = _probe_commissioning(
                raw_inputs, raw_inputs["brief_model"], descriptor, execution_scope
            )
            report["blockers"].extend(probe["blockers"])
            report["commissioning"] = probe["summary"]
            report["assessment"] = probe.get("assessment")
            if probe.get("drafting") is not None:
                report["drafting"] = probe["drafting"]
            if probe["summary"] is not None and not probe["blockers"]:
                report["readiness"]["commissioning_contract_ok"] = True
                api_probe = _probe_api_contract(raw_inputs, descriptor, probe)
                report["blockers"].extend(api_probe["blockers"])
                report["api_contract"] = api_probe["summary"]
                report["readiness"]["api_contract_ok"] = not api_probe["blockers"]

        assessment = report["assessment"] or {}
        no_draft = (
            report["readiness"]["commissioning_contract_ok"]
            and report["readiness"]["api_contract_ok"]
            and assessment.get("terminal") is True
            and assessment.get("disposition") in NO_DRAFT_DISPOSITIONS
            and report["drafting"].get("required") is False
            and not report["blockers"]
            and not assessment_missing
        )
        if no_draft:
            report["missing_inputs"] = [
                row
                for row in report["missing_inputs"]
                if row["name"] not in DRAFTING_INPUT_NAMES
            ]
            for entry in report["input_checks"]:
                if entry["name"] in DRAFTING_INPUT_NAMES:
                    entry["required"] = False
            report["readiness"]["writer_path_supported"] = (
                check_writer_boundary(effective_writer_mode) is None
            )
            report["readiness"]["drafting_required"] = False
            report["readiness"]["drafting_ready"] = False
            report["status"] = (
                "no_draft"
                if not report["missing_inputs"] and not report["blockers"]
                else "blocked"
            )
            return report

        for name in DRAFTING_INPUT_NAMES:
            entry = next(
                (row for row in report["input_checks"] if row["name"] == name),
                None,
            )
            if name in deferred_review_issues:
                issues = deferred_review_issues[name]
            elif entry is None or not entry.get("present"):
                continue
            elif name == "review_pin":
                issues = validate_review_pin_data(raw_inputs[name])
            else:
                issues = validate_required_points_data(raw_inputs[name])
            report["blockers"].extend(issues)
            if entry is not None:
                entry["valid"] = not issues

        writer_issue = check_writer_boundary(effective_writer_mode)
        if writer_issue is not None:
            report["blockers"].append(writer_issue)
        else:
            report["readiness"]["writer_path_supported"] = True

        # Concrete checkout-level blockers, relevant when drafting is required.
        report["blockers"].append(
            _issue(
                "independent_review_model_transport_missing",
                "independent_review",
                "claim_review.review_artifact and quality_report.build_quality_report "
                "require injected extraction_transport and review_transport callables. "
                "This checkout has only a replay-only bounded gateway adapter in the "
                "test harness; no production model transport prompt, API route, distinct "
                "checker-family route mapping, real rate-card proof or held-to-review "
                "service transition exists. Deterministic/test transports and fixtures "
                "are rejected as real outputs.",
                (
                    "claim_review.py:1336",
                    "quality_report.py:395",
                    "tests/dec7_replay.py:model_call_paths",
                ),
            )
        )
        report["blockers"].append(
            _issue(
                "max_cost_usd_not_enforced",
                "cost",
                "Brief.policy.max_cost_usd (default 0.75) is declared but never read "
                "or enforced; only wall-clock deadlines, timeout/retry ceilings and "
                "max_tokens caps are enforced. A paid replay cannot be bounded by a "
                "monetary cap in this checkout without an external cap.",
                ("src/editorial/models.py:248", "docs/decisions.md:333"),
            )
        )
        report["blockers"].append(
            _issue(
                "commissioning_provider_not_wired_in_service",
                "commissioning",
                "build_service/create_app do not inject a CommissioningProvider and do "
                "not mount POST /v1/research-assessments; a host must inject the real "
                "provider or mount the opt-in router explicitly (as this harness does).",
                ("src/editorial/service.py:500", "src/editorial/api.py:162"),
            )
        )

        if probe is not None and probe.get("drafting") is not None:
            drafting = probe["drafting"]
            report["readiness"]["drafting_required"] = bool(drafting.get("required"))
            report["readiness"]["drafting_ready"] = bool(drafting.get("ready"))
            if drafting.get("required") and not drafting.get("ready"):
                report["blockers"].extend(drafting.get("blockers") or [])
        report["status"] = (
            "blocked"
            if report["missing_inputs"] or report["blockers"]
            else "ready"
        )
    return report

def _bounded_transport_summary(transport: BoundedSingleUseTransport) -> dict[str, Any]:
    record_path = Path(transport.record_path)
    events = read_record_events(record_path) if record_path.is_file() else []
    budget = transport.aggregate_budget
    return {
        "stage": transport.budget_stage,
        "calls": transport.call_count,
        "used": transport.used,
        "pinned_route": transport.pinned_route,
        "pinned_model": transport.pinned_model,
        "pinned_family": getattr(transport, "pinned_family", None),
        "request": copy.deepcopy(transport.request),
        "response": copy.deepcopy(transport.response),
        "request_digest": transport.last_request_digest,
        "approved_request_digest": transport.approved_request_digest,
        "input_bound_source": transport.bound_source,
        "request_input_token_upper_bound": transport.request_input_token_upper_bound,
        "usage": copy.deepcopy(transport.usage),
        "actual_units": transport.actual_units,
        "reserved_units": transport.reserved_units,
        "input_rate_units_per_token": transport.input_rate_units_per_token,
        "output_rate_units_per_token": transport.output_rate_units_per_token,
        "approved_ceiling_units": transport.approved_ceiling_units,
        "aggregate_ceiling_units": (
            budget.approved_ceiling_units if budget is not None else None
        ),
        "record_path": str(record_path),
        "record_events": events,
        "model": transport.pinned_model,
    }


def run_isolated_commissioned_draft(
    probe: Mapping[str, Any],
    work_dir: str | Path,
    *,
    model_transport: Any = None,
    extraction_transport: Any = None,
    review_transport: Any = None,
    review_pin: Any = None,
    required_points: Any = None,
    aggregate_budget: Any = None,
    approved_model_metadata: Any = None,
    voice_source: str | Path | None = None,
) -> dict[str, Any]:
    """Run the real commissioned Orchestrator for an assessed probe.

    A terminal assessment verdict (``skip`` or ``needs_reporting``) is a valid
    no-draft outcome: no model transport, writer call or review inputs are
    needed. Actionable verdicts (``new`` or a resolved ``update_existing``
    target) require the host's bounded writer transport exactly once and leave
    the draft held pending independent review when no review configuration is
    supplied.

    When explicit review inputs (``review_pin``, ``required_points``) and
    separate bounded ``extraction_transport``/``review_transport`` are supplied,
    the real Orchestrator commissioning path itself runs extraction, claim
    review and any configured writer correction rounds through fresh-context
    bounded gateway adapters. The harness only reports the persisted pipeline
    outcome, rounds and report; it never runs a review after the pipeline. All
    three transports must share one aggregate preallocated budget ceiling that
    includes the writer. Gateway-backed reviewed replay must also receive
    ``approved_model_metadata`` mapping each exact route/wire model to its
    host-approved family, independent of the supplied pin; wrong namespaces and
    forged families fail before the writer. No production transition or
    publication occurs.
    """
    from editorial.config import Settings
    from editorial.models import Post, PostState
    from editorial.orchestrator import Orchestrator
    from editorial.prompts import Prompts
    from editorial.providers.quality_report import QualityBindings
    from editorial.providers.writer import OpenAIWriter
    from editorial.store import Store

    probe_blockers = list(probe.get("blockers") or [])
    if probe_blockers:
        first = probe_blockers[0]
        raise ReplayBlocked(
            f"{first.get('code', 'replay_blocked')}: {first.get('detail', '')}".strip()
        )
    assessment = dict(probe.get("assessment") or {})
    drafting = dict(probe.get("drafting") or {})
    no_draft = (
        drafting.get("required") is False
        and assessment.get("terminal") is True
        and assessment.get("disposition") in {"skip", "needs_reporting"}
    )
    if not no_draft and drafting.get("required") is True and not drafting.get("ready"):
        first = (drafting.get("blockers") or [{}])[0]
        raise ReplayBlocked(
            f"{first.get('code', 'drafting_not_ready')}: "
            f"{first.get('detail', 'commissioning probe is not drafting-ready')}"
        )
    review_requested = any(
        value is not None
        for value in (
            extraction_transport,
            review_transport,
            review_pin,
            required_points,
        )
    )
    normalized_pin: dict[str, Any] | None = None
    normalized_points: list[dict[str, str]] | None = None
    budget_snapshot: dict[str, Any] | None = None
    extraction_adapter: BoundedReviewRequestAdapter | None = None
    review_adapter: BoundedReviewRequestAdapter | None = None
    if no_draft:
        transport = None
        review_enabled = False
    else:
        transport = require_replay_model_transport(model_transport)
        review_enabled = review_requested
        if review_enabled:
            (
                normalized_pin,
                normalized_points,
                budget_snapshot,
            ) = validate_review_replay_prerequisites(
                pin=review_pin,
                required_points=required_points,
                writer_transport=transport,
                extraction_transport=extraction_transport,
                review_transport=review_transport,
                aggregate_budget=aggregate_budget,
                approved_model_metadata=approved_model_metadata,
            )
            # Bind the checker route/model before any writer call and reuse
            # these exact adapters inside the Orchestrator's review stage.
            extraction_adapter = build_bounded_extraction_adapter(
                extraction_transport, pin=normalized_pin
            )
            review_adapter = build_bounded_claim_review_adapter(
                review_transport, pin=normalized_pin
            )
    work_issue = check_work_dir(work_dir)
    if work_issue is not None:
        raise ReplayBlocked(work_issue["detail"])
    inputs = probe.get("inputs")
    context = probe.get("context")
    brief = getattr(probe.get("post"), "brief", None)
    if inputs is None or context is None or brief is None:
        raise ReplayBlocked("commissioning probe is not ready")
    base = Path(work_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    voice_dir = base / "voices"
    voice_dir.mkdir(parents=True, exist_ok=True)
    if voice_source is not None:
        supplied_voice = Path(voice_source)
        if not supplied_voice.is_file():
            raise ReplayBlocked("supplied voice profile source is missing")
        (voice_dir / f"{brief.voice}.json").write_bytes(supplied_voice.read_bytes())
    else:
        source_voice = ROOT / "voices" / f"{brief.voice}.json"
        if source_voice.is_file():
            (voice_dir / source_voice.name).write_text(
                source_voice.read_text(encoding="utf-8"), encoding="utf-8"
            )
    settings = Settings(
        db_path=str(base / "editorial.db"),
        artifact_dir=str(base / "artifacts"),
        voice_dir=str(voice_dir),
        candidate_file=str(base / "candidates.json"),
        prompt_dir=str(base / "prompts"),
        writer="openai-compatible",
        adapters=set(),
        allow_anon=False,
        tokens={},
    )
    settings.ensure_dirs()

    class _NoDraftWriter:
        """Guards a no-draft run: the real writer must never be constructed or called."""

        name = "no-draft"

        def write(self, **_kwargs: Any) -> Any:
            raise ReplayBlocked("no-draft assessment must not invoke the writer")

    if transport is None:
        writer: Any = _NoDraftWriter()
    else:
        writer = OpenAIWriter(
            model=transport.pinned_model,
            providers=[],
            prompts=Prompts(settings.prompt_dir),
            model_transport=transport,
        )

    class _PublicationDisabled:
        id = "publication-disabled"

        def get(self, adapter_id: str) -> Any:
            return self

        def capabilities(self) -> list[dict[str, Any]]:
            return [{"id": self.id, "available": False, "writes": "disabled"}]

        def publish(self, **_kwargs: Any) -> Any:
            raise PublicationDisabledError(
                "publication is disabled in this replay"
            )

    class _CapturedProvider:
        def packet_inputs(self, post: Post) -> Any:
            if post.id != inputs.assignment_id:
                raise ValueError("assignment mismatch")
            return inputs

    class _NoTranslation:
        def translate(self, **_kwargs: Any) -> Any:
            raise ReplayBlocked("translation is not part of this single-call replay")

    store = Store(settings.db_path)
    try:
        post = Post(
            id=context.assignment_id,
            tenant=brief.tenant,
            state=PostState.QUEUED,
            brief=brief,
        )
        store.create_post(
            post,
            idempotency_key=brief.idempotency_key,
            payload_hash="",
        )
        review_dependencies: dict[str, Any] = {}
        if review_enabled:
            review_dependencies = {
                "review_pin": normalized_pin,
                "required_points": normalized_points,
                "extraction_transport": extraction_adapter,
                "review_transport": review_adapter,
            }
        orchestrator = Orchestrator(
            store=store,
            settings=settings,
            writer=writer,
            adapters=_PublicationDisabled(),  # type: ignore[arg-type]
            commissioning_provider=_CapturedProvider(),
            translator=_NoTranslation(),  # type: ignore[arg-type]
            **review_dependencies,
        )
        result = orchestrator.run(post.id)
        if result.state != PostState.HELD:
            detail = f" ({result.error})" if result.error else ""
            raise ReplayBlocked(
                f"publication-disabled replay ended in unexpected state "
                f"{result.state.value}{detail}"
            )
        if result.receipts:
            raise PublicationDisabledError("receipts appeared in publication-disabled replay")
        refusal = result.refusal or {}
        if no_draft:
            if refusal.get("decision") != assessment.get("disposition"):
                raise ReplayBlocked(
                    "no-draft assessment outcome does not match the refusal decision"
                )
            if refusal.get("reason") != assessment.get("reason"):
                raise ReplayBlocked(
                    "no-draft assessment reason does not match the refusal reason"
                )
            if result.artifacts:
                raise ReplayBlocked(
                    "no-draft assessment produced a draft artifact"
                )
            return {
                "post_id": result.id,
                "state": result.state.value,
                "outcome": result.outcome,
                "refusal_reason": refusal.get("reason", ""),
                "refusal_decision": refusal.get("decision", ""),
                "artifact_revision": None,
                "artifact_status": None,
                "published": False,
                "receipts": len(result.receipts),
                "assessment": assessment,
                "drafting": drafting,
                "model_call": None,
                "model_calls": 0,
            }
        artifact = result.artifacts.get(brief.locales[0])
        if artifact is None:
            if refusal.get("reason") in {"plan_declined", "invalid_plan"}:
                evidence = (
                    result.evidence_source
                    if isinstance(result.evidence_source, Mapping)
                    else {}
                )
                held_plan = copy.deepcopy(
                    refusal.get("plan") or evidence.get("plan")
                )
                return {
                    "post_id": result.id,
                    "state": result.state.value,
                    "outcome": result.outcome,
                    "refusal_reason": refusal.get("reason", ""),
                    "refusal_decision": refusal.get("decision", ""),
                    "artifact_revision": None,
                    "artifact_status": None,
                    "plan": held_plan,
                    "plan_raw_responses": copy.deepcopy(
                        evidence.get("plan_raw_responses") or []
                    ),
                    "plan_parsed": copy.deepcopy(evidence.get("plan_parsed")),
                    "plan_attempts": copy.deepcopy(
                        evidence.get("plan_attempts") or []
                    ),
                    "published": False,
                    "receipts": len(result.receipts),
                    "assessment": assessment,
                    "drafting": drafting,
                    "model_call": None,
                    "model_calls": transport.call_count,
                }
            raise ReplayBlocked("commissioned draft produced no artifact")
        if review_enabled:
            if artifact.status not in {"reviewed", "needs_reporting", "failed"}:
                raise ReplayBlocked(
                    "reviewed commissioned draft ended without a pipeline "
                    f"review outcome ({artifact.status})"
                )
        elif artifact.status != "held":
            raise ReplayBlocked("commissioned draft was not left held pending review")
        if (
            transport.call_count < 1
            or transport.request is None
            or transport.response is None
            or transport.usage is None
            or transport.actual_units is None
        ):
            raise ReplayBlocked(
                "bounded model transport did not settle a validated writer call"
            )
        events = read_record_events(transport.record_path)
        states = [event.get("state") for event in events]
        if not states or len(states) % 2 != 0:
            raise ReplayBlocked(
                f"run record has incomplete reservation/settlement pairs: {states}"
            )
        if states[1::2] != ["settled"] * (len(states) // 2) or states[0::2] != [
            "reserved"
        ] * (len(states) // 2):
            raise ReplayBlocked(
                f"run record is not a series of reservations and settlements: {states}"
            )
        if not review_enabled and events[-1].get("actual_units") != transport.actual_units:
            raise ReplayBlocked("settled run record actual cost does not match")
        result_payload: dict[str, Any] = {
            "post_id": result.id,
            "state": result.state.value,
            "outcome": result.outcome,
            "refusal_reason": refusal.get("reason", ""),
            "refusal_decision": refusal.get("decision", ""),
            "artifact_revision": artifact.revision,
            "artifact_status": artifact.status,
            "artifact_coverage": {
                "disposition": artifact.coverage.disposition,
                "existing_post_id": artifact.coverage.existing_post_id,
            },
            "plan": copy.deepcopy(artifact.editorial.get("plan")),
            "plan_raw_responses": copy.deepcopy(
                artifact.editorial.get("plan_raw_responses")
                or (
                    result.evidence_source.get("plan_raw_responses")
                    if isinstance(result.evidence_source, Mapping)
                    else None
                )
                or []
            ),
            "plan_parsed": copy.deepcopy(
                artifact.editorial.get("plan_parsed")
                or (
                    result.evidence_source.get("plan_parsed")
                    if isinstance(result.evidence_source, Mapping)
                    else None
                )
            ),
            "plan_attempts": copy.deepcopy(
                artifact.editorial.get("plan_attempts")
                or (
                    result.evidence_source.get("plan_attempts")
                    if isinstance(result.evidence_source, Mapping)
                    else None
                )
                or []
            ),
            "published": False,
            "receipts": len(result.receipts),
            "assessment": assessment,
            "drafting": drafting,
            "model_calls": transport.call_count,
            "model_call": {
                "calls": transport.call_count,
                "pinned_route": transport.pinned_route,
                "pinned_model": transport.pinned_model,
                "request": transport.request,
                "response": transport.response,
                "request_digest": transport.last_request_digest,
                "approved_request_digest": transport.approved_request_digest,
                "input_bound_source": transport.bound_source,
                "request_input_token_upper_bound": transport.request_input_token_upper_bound,
                "usage": transport.usage,
                "actual_units": transport.actual_units,
                "reserved_units": transport.reserved_units,
                "input_rate_units_per_token": transport.input_rate_units_per_token,
                "output_rate_units_per_token": transport.output_rate_units_per_token,
                "approved_ceiling_units": transport.approved_ceiling_units,
                "record_path": str(transport.record_path),
                "record_events": events,
                "model": writer.last_model,
            },
        }
        if review_enabled:
            assert normalized_pin is not None
            assert normalized_points is not None
            assert budget_snapshot is not None
            review_state = artifact.editorial.get("review")
            if not isinstance(review_state, Mapping):
                raise ReplayBlocked(
                    "pipeline review did not persist its round report on the artifact"
                )
            report = review_state.get("report")
            validation = review_state.get("report_validation")
            rounds = list(review_state.get("rounds") or [])
            issues = list(review_state.get("issues") or [])
            result_payload["aggregate_budget"] = budget_snapshot
            result_payload["independent_review"] = {
                "pin": normalized_pin,
                "required_points": copy.deepcopy(
                    review_state.get("required_points") or normalized_points
                ),
                "review_input_digest": review_state.get("review_input_digest"),
                "report": copy.deepcopy(report),
                "report_validation": copy.deepcopy(validation),
                "report_valid": (
                    isinstance(validation, Mapping)
                    and validation.get("valid") is True
                ),
                "status": review_state.get("status"),
                "artifact_status": artifact.status,
                "blockers": (
                    list(report.get("blockers") or [])
                    if isinstance(report, Mapping)
                    else []
                ),
                "rounds": copy.deepcopy(rounds),
                "issues": copy.deepcopy(issues),
                "style_warnings": copy.deepcopy(
                    review_state.get("style_warnings") or []
                ),
                "max_rounds": review_state.get("max_rounds"),
                "corrections": review_state.get("corrections"),
                "reviewed_in_pipeline": True,
                "writer": _bounded_transport_summary(transport),
                "extraction": _bounded_transport_summary(extraction_transport),
                "review": _bounded_transport_summary(review_transport),
                "published": False,
            }
            result_payload["model_calls"] = (
                transport.call_count
                + extraction_transport.call_count
                + review_transport.call_count
            )
        return result_payload
    finally:
        store.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Isolated publication-disabled preflight for Susi's Dec 7 article"
    )
    parser.add_argument(
        "--inputs",
        default=None,
        help="directory containing the real input bundle (default: tests/fixtures/dec7_replay/inputs)",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="optional disposable work directory (checked not to be a service path)",
    )
    parser.add_argument(
        "--tenant",
        default=None,
        help="explicit disposable tenant for rehearsal (never the reference customer tenant)",
    )
    parser.add_argument(
        "--site-id",
        default=None,
        help="explicit disposable site id aligned across brief and trusted lookup",
    )
    parser.add_argument(
        "--domain",
        default=None,
        help="explicit disposable execution domain aligned with the brief destination",
    )
    args = parser.parse_args(argv)
    execution_scope = (
        {
            "tenant": args.tenant,
            "site_id": args.site_id,
            "domain": args.domain,
        }
        if any(
            value is not None
            for value in (args.tenant, args.site_id, args.domain)
        )
        else None
    )
    report = preflight(
        args.inputs,
        work_dir=args.work_dir,
        execution_scope=execution_scope,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=False))
    return 0 if report["status"] in {"ready", "no_draft"} else 2


if __name__ == "__main__":
    raise SystemExit(main())


def is_plan_request(request: Mapping[str, Any]) -> bool:
    """Whether one bounded writer-family request is the Editorial plan stage."""
    return "Plan the piece before it is written." in str(request.get("user") or "")


def plan_payload_from_request(
    request: Mapping[str, Any],
    *,
    keep_by_finding: Mapping[str, str] | None = None,
    keep: str | None = None,
    target_words: int | None = None,
    excluded: Sequence[Mapping[str, str]] = (),
) -> dict[str, Any]:
    """Build a valid strict plan response from the facts in a plan request."""
    text = str(request.get("user") or "")
    marker = "evidence for a claim):\n"
    start = text.index(marker) + len(marker)
    payload, _end = json.JSONDecoder().raw_decode(text[start:])
    findings = list(payload.get("findings") or [])
    excluded_ids = {
        str(item.get("finding_id") or "") for item in excluded
    }
    included = [
        row for row in findings if row.get("finding_id") not in excluded_ids
    ]
    if not included:
        return {"decline": "No validated finding serves this reader."}
    low = int(payload.get("minimum_words") or 1)
    high = int(payload.get("maximum_words") or low)
    words = int(target_words) if target_words is not None else max(low, min(high, (low + high) // 2))
    share, extra = divmod(int(words), len(included))
    budgets = [
        max(1, share + (1 if index < extra else 0))
        for index in range(len(included))
    ]
    sections = []
    for index, row in enumerate(included):
        fid = str(row["finding_id"])
        description = (
            (keep_by_finding or {}).get(fid)
            or keep
            or str(row.get("statement") or "")
        )
        sections.append(
            {
                "purpose": f"Present {fid}",
                "reader_decision": str(
                    (payload.get("reader") or {}).get("decision")
                    or "Decide what this finding changes for the reader"
                ),
                "finding_ids": [fid],
                "keep": description,
                "illustrative_finding_id": fid,
                "word_budget": budgets[index],
            }
        )
    return {
        "thesis": str(
            payload.get("angle")
            or payload.get("question")
            or "What the findings establish for the reader."
        ),
        "patterns": [
            {
                "rule": str(row.get("what_changed") or row.get("statement") or "Finding"),
                "finding_ids": [str(row["finding_id"])],
            }
            for row in included
        ],
        "sections": sections,
        "excluded": copy.deepcopy(list(excluded)),
        "target_words": words,
    }
