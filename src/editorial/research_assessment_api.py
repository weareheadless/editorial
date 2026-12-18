"""Opt-in authenticated HTTP assessment for a Platform research handoff.

This is an isolated wire bridge over the offline
:func:`editorial.providers.research_commissioning.build_research_commissioning_input`
function and the existing pure commissioning packet decision. It is NOT
registered by :func:`editorial.api.create_app`; a caller (tests today, a host
adapter later) must mount the router explicitly and inject the trusted context
resolver and trusted server clock.

The route is deliberately pure:

- it reads no post/job, calls no model or research provider, writes no database
  row, event or artifact, and never approves or publishes anything;
- authentication and the ``write`` scope are the existing
  :mod:`editorial.api` bearer/assertion checks, and the requested tenant must
  be nameable by the authenticated caller;
- the caller supplies only ``schemaVersion``, ``tenantId``, ``runId`` and the
  existing Platform ``platform-market-intelligence-handoff/1`` object;
- trusted context (expected companion digest, scope, profile, expiry,
  change-led intent and assignment context) comes only from the injected
  resolver keyed by the authenticated tenant and run; assessment time comes
  only from the injected server clock. Caller self-attested identity, time,
  scope or digest fields are rejected by the strict request schema.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from .api import _require
from .providers.commission import CoverageSnapshot, Scope
from .providers.reporting_packet import build_reporting_packet
from .providers.research_commissioning import (
    STATUS_CONSIDERATION,
    STATUS_SKIP,
    build_research_commissioning_input,
)
from .service import Caller

REQUEST_SCHEMA = "research-assessment/1"
RESPONSE_SCHEMA = "research-assessment-result/1"
HANDOFF_SCHEMA = "platform-market-intelligence-handoff/1"
ROUTE_PATH = "/v1/research-assessments"

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")
_SHA256 = re.compile(r"sha256:[0-9a-f]{64}")

# Static request shape used to sanitize validation locations. Attacker-chosen
# extra keys must never be reflected back in an error response, so only these
# known paths are emitted and any unknown segment becomes ``unknown``.
_STATIC_REQUEST_SHAPE: dict[str, Any] = {
    "schemaVersion": None,
    "tenantId": None,
    "runId": None,
    "handoff": {
        "schemaVersion": None,
        "legacyResponse": {"status": None, "body": None},
        "companionResponse": {"status": None, "body": None},
        "envelopeDigest": None,
    },
}


@dataclass(frozen=True)
class TrustedResearchAssessmentContext:
    """Trusted server-side context resolved for one authenticated tenant + run.

    No field is accepted from the HTTP request body. The resolver is keyed by
    the authenticated tenant and run and must supply the Platform-validated
    expected companion digest, scope, profile, expiry, change-led intent and
    Editorial assignment context independently of the handoff body.
    """

    expected_companion_digest: str | None
    scope: Scope
    profile_id: str
    profile_revision: int
    profile_hash: str
    context_expiry: datetime
    change_led: bool
    assignment_id: str
    purpose: str
    topic_identity: str
    coverage: CoverageSnapshot | None = None
    coverage_snapshot_id: str = ""
    expected_question: str | None = None
    explicit_target_canonical_id: str = ""
    explicit_target_revision: str = ""
    manifest_id: str = ""
    # Optional trusted coverage observation timestamp. When the opt-in resolver
    # accepts fresh coverage it also binds context_expiry to no later than the
    # coverage expiresAt, so the endpoint clock cannot authorize after expiry or
    # before this observed timestamp.
    coverage_observed_at: datetime | None = None


class _ProviderResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    status: int
    body: Any


class _Handoff(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schemaVersion: Literal["platform-market-intelligence-handoff/1"]
    legacyResponse: _ProviderResponse
    companionResponse: _ProviderResponse
    envelopeDigest: str | None

    @model_validator(mode="after")
    def _check_contract(self) -> "_Handoff":
        if self.legacyResponse.status != 200:
            raise ValueError("legacyResponse.status")
        if self.companionResponse.status not in {200, 404}:
            raise ValueError("companionResponse.status")
        if self.companionResponse.status == 200:
            if not isinstance(self.envelopeDigest, str) or _SHA256.fullmatch(
                self.envelopeDigest
            ) is None:
                raise ValueError("envelopeDigest")
        elif self.envelopeDigest is not None:
            raise ValueError("envelopeDigest")
        return self


class _AssessmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schemaVersion: Literal["research-assessment/1"]
    tenantId: str
    runId: str
    handoff: _Handoff

    @field_validator("tenantId", "runId")
    @classmethod
    def _identifier(cls, value: str) -> str:
        if (
            not isinstance(value, str)
            or not 1 <= len(value) <= 120
            or _IDENTIFIER.fullmatch(value) is None
        ):
            raise ValueError("identifier")
        return value


def _safe_validation_refs(exc: ValidationError) -> tuple[str, ...]:
    refs: set[str] = set()
    for error in exc.errors():
        location = error.get("loc", ())
        shape: Any = _STATIC_REQUEST_SHAPE
        safe_parts: list[str] = []
        for part in location:
            if part == "__root__":
                continue
            if isinstance(shape, dict) and isinstance(part, str) and part in shape:
                safe_parts.append(part)
                shape = shape[part]
            else:
                safe_parts.append("unknown")
                shape = None
        refs.add(".".join(safe_parts) if safe_parts else "request")
    return tuple(sorted(refs)[:20])


def _error_response(error: str, status_code: int, refs: tuple[str, ...] = ()) -> JSONResponse:
    payload: dict[str, Any] = {"error": error}
    if refs:
        payload["refs"] = list(refs)
    return JSONResponse(payload, status_code=status_code)


def _assessment_response(
    *, tenant: str, run_id: str, decision: str, reason: str
) -> JSONResponse:
    return JSONResponse(
        {
            "schemaVersion": RESPONSE_SCHEMA,
            "tenantId": tenant,
            "runId": run_id,
            "decision": decision,
            "reason": reason,
        }
    )


async def _resolve_value(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _decision_from_result(result: Any) -> tuple[str, str]:
    """Map adapter outcome through the real existing commissioning decision."""

    if result.status == STATUS_SKIP:
        return "skip", str(result.reason)
    if result.status != STATUS_CONSIDERATION or result.inputs is None:
        return "hold", str(result.reason)
    inputs = result.inputs
    try:
        packet = build_reporting_packet(
            inputs.manifest,
            expected=inputs.expected,
            request=inputs.request,
            provenance=inputs.provenance,
        )
    except Exception:  # noqa: BLE001 - fail closed without leaking provider detail
        return "hold", "commission_decision_unavailable"
    if packet.hold is not None:
        return "hold", packet.hold.reason
    if packet.decision is None:
        return "hold", "invalid_commission_decision"
    return packet.decision.disposition, packet.decision.reason


def create_research_assessment_router(
    *,
    context_resolver: Callable[
        [str, str],
        TrustedResearchAssessmentContext | None | Awaitable[TrustedResearchAssessmentContext | None],
    ],
    clock: Callable[[], datetime | Awaitable[datetime]],
) -> APIRouter:
    """Build the opt-in ``POST /v1/research-assessments`` router.

    ``context_resolver(tenant, run_id)`` is called only with the authenticated
    tenant and requested run id after tenant scoping. ``clock()`` supplies the
    trusted assessment ``as_of`` time. Neither is registered globally; the
    host must mount this router and provide both dependencies.
    """

    if not callable(context_resolver):
        raise TypeError("context_resolver must be callable")
    if not callable(clock):
        raise TypeError("clock must be callable")

    router = APIRouter()

    @router.post(ROUTE_PATH)
    async def assess_research(
        request: Request,
        caller: Caller = Depends(_require("write")),
    ) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001 - malformed JSON fails closed
            return _error_response("invalid_request", 422, ("request",))
        try:
            assessment = _AssessmentRequest.model_validate(payload)
        except ValidationError as exc:
            return _error_response("invalid_request", 422, _safe_validation_refs(exc))

        # Reuse the existing write-token/tenant scope boundary.
        if not caller.may_name(assessment.tenantId):
            return _error_response("token is scoped to another tenant", 403)

        try:
            context = await _resolve_value(
                context_resolver(assessment.tenantId, assessment.runId)
            )
        except Exception:  # noqa: BLE001 - trusted resolver outage is generic
            return _error_response("assessment context unavailable", 503)
        if context is None:
            return _error_response("assessment context not found", 404)
        if not isinstance(context, TrustedResearchAssessmentContext):
            return _error_response("assessment context unavailable", 503)
        if not isinstance(context.change_led, bool):
            return _error_response("assessment context unavailable", 503)
        if (
            not isinstance(context.scope, Scope)
            or not isinstance(context.scope.tenant, str)
            or context.scope.tenant != assessment.tenantId
        ):
            return _error_response("assessment scope mismatch", 403)
        if not isinstance(context.scope.site, str) or not context.scope.site.strip():
            return _error_response("assessment context unavailable", 503)

        try:
            clock_value = await _resolve_value(clock())
        except Exception:  # noqa: BLE001 - trusted clock outage is generic
            return _error_response("assessment clock unavailable", 503)
        if not isinstance(clock_value, datetime) or clock_value.tzinfo is None:
            return _error_response("assessment clock unavailable", 503)
        if context.coverage_observed_at is not None:
            if (
                not isinstance(context.coverage_observed_at, datetime)
                or context.coverage_observed_at.tzinfo is None
            ):
                return _error_response("assessment context unavailable", 503)
            if (
                context.coverage is not None
                and clock_value < context.coverage_observed_at
            ):
                return _assessment_response(
                    tenant=assessment.tenantId,
                    run_id=assessment.runId,
                    decision="hold",
                    reason="coverage_not_yet_valid",
                )

        handoff = assessment.handoff
        # The handoff digest is caller-supplied; never trust it over the
        # independently resolved expected digest. A disagreement is a safe
        # assessment hold, not an acceptance.
        if (
            handoff.companionResponse.status == 200
            and handoff.envelopeDigest is not None
            and context.expected_companion_digest is not None
            and handoff.envelopeDigest != context.expected_companion_digest
        ):
            return _assessment_response(
                tenant=assessment.tenantId,
                run_id=assessment.runId,
                decision="hold",
                reason="envelope_digest_mismatch",
            )

        result = build_research_commissioning_input(
            {
                "status": handoff.legacyResponse.status,
                "body": handoff.legacyResponse.body,
            },
            {
                "status": handoff.companionResponse.status,
                "body": handoff.companionResponse.body,
            },
            tenant=assessment.tenantId,
            site_id=context.scope.site,
            run_id=assessment.runId,
            profile_revision=context.profile_revision,
            profile_hash=context.profile_hash,
            assignment_id=context.assignment_id,
            purpose=context.purpose,
            topic_identity=context.topic_identity,
            profile_id=context.profile_id,
            context_expiry=context.context_expiry,
            as_of=clock_value,
            expected_companion_digest=context.expected_companion_digest,
            coverage=context.coverage,
            coverage_snapshot_id=context.coverage_snapshot_id,
            expected_question=context.expected_question,
            change_led=context.change_led,
            explicit_target_canonical_id=context.explicit_target_canonical_id,
            explicit_target_revision=context.explicit_target_revision,
            manifest_id=context.manifest_id,
        )
        decision, reason = _decision_from_result(result)
        return _assessment_response(
            tenant=assessment.tenantId,
            run_id=assessment.runId,
            decision=decision,
            reason=reason,
        )

    return router


__all__ = [
    "HANDOFF_SCHEMA",
    "REQUEST_SCHEMA",
    "RESPONSE_SCHEMA",
    "ROUTE_PATH",
    "TrustedResearchAssessmentContext",
    "create_research_assessment_router",
]
