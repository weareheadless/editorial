"""Opt-in trusted context resolver for the research assessment HTTP route.

This module is deliberately isolated from ``editorial.api.create_app`` and from
every network client: the host injects an async Platform service lookup and a
trusted server clock, and mounts the assessment router explicitly. Editorial
performs no Platform call, credential lookup, storage write or second ledger.

The injected lookup receives only the authenticated tenant id and requested run
id. It must return either ``None`` (no assignment for that tenant/run) or one
strict ``research-assessment-lookup/1`` JSON object. A response resolves to a
:class:`~editorial.research_assessment_api.TrustedResearchAssessmentContext`
only when:

- its immutable tenant/run identity matches the lookup arguments and it names a
  valid site and profile revision/hash/id;
- exactly one assignment is marked eligible (zero -> no match, multiple ->
  generic unavailable; never latest/first);
- assignment id, exact expected question, boolean change-led intent, topic,
  expiry, and companion status/digest are complete and well formed (a null
  companion digest is allowed only with explicit status ``missing``);
- any coverage snapshot has identity, revision, matching scope, a valid
  observedAt/expiresAt window around the injected server clock, and any supplied
  target pins match the same validated coverage target.

Accepted fresh coverage also binds the returned context expiry to no later than
coverage `expiresAt` and carries the optional coverage `observedAt` timestamp,
so the endpoint clock cannot later authorize after coverage expiry or before
coverage observation.

Stale/future coverage is not passed as trusted coverage; absent, stale or
incomplete coverage remains unknown to universal commissioning policy and cannot
authorize new/update/coverage-skip decisions. Malformed, ambiguous, identity-
mismatched or lookup-outage conditions raise a generic unavailable error, which
the router maps to ``503`` without detail.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from .providers.commission import CoverageItem, CoverageSnapshot, FactAssertion, Scope
from .providers.reporting_packet import DELIVERABLE_KINDS
from .research_assessment_api import TrustedResearchAssessmentContext

LOOKUP_SCHEMA = "research-assessment-lookup/1"

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")
_SHA256 = re.compile(r"sha256:[0-9a-f]{64}")


class ResearchAssessmentContextUnavailable(Exception):
    """Generic trusted lookup unavailable; never carries untrusted detail."""


async def _resolve_value(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _identifier(value: str) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 120
        or _IDENTIFIER.fullmatch(value) is None
    ):
        raise ValueError("identifier")
    return value


def _nonblank(value: str, *, max_len: int = 2000) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= max_len or not value.strip():
        raise ValueError("nonblank")
    return value


def _sha256(value: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError("sha256")
    return value


def _aware_timestamp(value: Any) -> datetime:
    parsed = _parse_time(value)
    if parsed is None:
        raise ValueError("timestamp")
    return parsed


class _LookupProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str
    revision: int
    hash: str

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return _identifier(value)

    @field_validator("revision")
    @classmethod
    def _check_revision(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("revision")
        return value

    @field_validator("hash")
    @classmethod
    def _check_hash(cls, value: str) -> str:
        return _sha256(value)


class _LookupScope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    tenantId: str
    siteId: str

    @field_validator("tenantId", "siteId")
    @classmethod
    def _check_identifier(cls, value: str) -> str:
        return _identifier(value)


class _LookupFact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    key: str
    value: str
    scope: str = ""
    qualification: str = ""

    @field_validator("key")
    @classmethod
    def _check_key(cls, value: str) -> str:
        return _nonblank(value, max_len=500)

    @field_validator("value")
    @classmethod
    def _check_value(cls, value: str) -> str:
        return _nonblank(value, max_len=4000)

    @field_validator("scope", "qualification")
    @classmethod
    def _check_optional_text(cls, value: str) -> str:
        if not isinstance(value, str) or len(value) > 4000:
            raise ValueError("text")
        return value


class _LookupCoverageItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    canonicalId: str
    revision: str
    topicIdentity: str
    facts: list[_LookupFact]
    aliases: list[str] = []
    locales: list[str] = []
    adapters: list[str] = []

    @field_validator("canonicalId")
    @classmethod
    def _check_canonical_id(cls, value: str) -> str:
        return _nonblank(value, max_len=500)

    @field_validator("revision")
    @classmethod
    def _check_revision(cls, value: str) -> str:
        return _nonblank(value, max_len=500)

    @field_validator("topicIdentity")
    @classmethod
    def _check_topic(cls, value: str) -> str:
        return _nonblank(value, max_len=2000)


class _LookupCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    snapshotId: str
    revision: str
    scope: _LookupScope
    complete: bool
    observedAt: datetime
    expiresAt: datetime
    items: list[_LookupCoverageItem]

    @field_validator("snapshotId")
    @classmethod
    def _check_snapshot_id(cls, value: str) -> str:
        return _nonblank(value, max_len=500)

    @field_validator("revision")
    @classmethod
    def _check_revision(cls, value: str) -> str:
        return _nonblank(value, max_len=500)

    @field_validator("observedAt", "expiresAt", mode="before")
    @classmethod
    def _check_timestamp(cls, value: Any) -> datetime:
        return _aware_timestamp(value)

    @model_validator(mode="after")
    def _check_window(self) -> "_LookupCoverage":
        if self.observedAt >= self.expiresAt:
            raise ValueError("coverage window")
        return self


class _LookupTarget(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    canonicalId: str
    revision: str

    @field_validator("canonicalId")
    @classmethod
    def _check_canonical_id(cls, value: str) -> str:
        return _nonblank(value, max_len=500)

    @field_validator("revision")
    @classmethod
    def _check_revision(cls, value: str) -> str:
        return _nonblank(value, max_len=500)


class _LookupCompanion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["present", "missing"]
    digest: str | None

    @model_validator(mode="after")
    def _check_contract(self) -> "_LookupCompanion":
        if self.status == "present":
            if self.digest is None or _SHA256.fullmatch(self.digest) is None:
                raise ValueError("companion digest")
        elif self.digest is not None:
            raise ValueError("companion digest")
        return self


class _LookupAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    assignmentId: str
    eligible: bool
    purpose: str
    question: str
    changeLed: bool
    topicIdentity: str
    companion: _LookupCompanion
    contextExpiry: datetime
    target: _LookupTarget | None = None
    manifestId: str = ""
    coverage: _LookupCoverage | None = None

    @field_validator("assignmentId")
    @classmethod
    def _check_assignment_id(cls, value: str) -> str:
        return _identifier(value)

    @field_validator("purpose")
    @classmethod
    def _check_purpose(cls, value: str) -> str:
        if not isinstance(value, str) or value not in DELIVERABLE_KINDS:
            raise ValueError("purpose")
        return value

    @field_validator("question")
    @classmethod
    def _check_question(cls, value: str) -> str:
        return _nonblank(value, max_len=2000)

    @field_validator("topicIdentity")
    @classmethod
    def _check_topic(cls, value: str) -> str:
        return _nonblank(value, max_len=2000)

    @field_validator("contextExpiry", mode="before")
    @classmethod
    def _check_expiry(cls, value: Any) -> datetime:
        return _aware_timestamp(value)

    @field_validator("manifestId")
    @classmethod
    def _check_manifest_id(cls, value: str) -> str:
        if value == "":
            return value
        return _identifier(value)


class _LookupResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schemaVersion: Literal["research-assessment-lookup/1"]
    tenantId: str
    runId: str
    siteId: str
    profile: _LookupProfile
    assignments: list[_LookupAssignment]

    @field_validator("tenantId", "runId", "siteId")
    @classmethod
    def _check_identifier(cls, value: str) -> str:
        return _identifier(value)


def _coverage_snapshot(
    raw: _LookupCoverage, *, scope: Scope
) -> CoverageSnapshot:
    if raw.scope.tenantId != scope.tenant or raw.scope.siteId != scope.site:
        raise ResearchAssessmentContextUnavailable()
    items = tuple(
        CoverageItem(
            canonical_id=item.canonicalId,
            revision=item.revision,
            topic_identity=item.topicIdentity,
            facts=tuple(
                FactAssertion(
                    key=fact.key,
                    value=fact.value,
                    scope=fact.scope,
                    qualification=fact.qualification,
                )
                for fact in item.facts
            ),
            aliases=tuple(item.aliases),
            locales=tuple(item.locales),
            adapters=tuple(item.adapters),
        )
        for item in raw.items
    )
    return CoverageSnapshot(
        snapshot_id=raw.snapshotId,
        revision=raw.revision,
        scope=scope,
        items=items,
        complete=raw.complete,
    )


def _target_pins(
    assignment: _LookupAssignment, coverage: CoverageSnapshot
) -> tuple[str, str]:
    target = assignment.target
    if target is None:
        return "", ""
    matches = [
        item for item in coverage.items if item.canonical_id == target.canonicalId
    ]
    if len(matches) != 1:
        raise ResearchAssessmentContextUnavailable()
    item = matches[0]
    if (
        item.topic_identity != assignment.topicIdentity
        or item.revision != target.revision
    ):
        raise ResearchAssessmentContextUnavailable()
    return target.canonicalId, target.revision


def create_platform_context_resolver(
    *,
    lookup: Callable[[str, str], Any],
    clock: Callable[[], datetime | Awaitable[datetime]],
) -> Callable[[str, str], Awaitable[TrustedResearchAssessmentContext | None]]:
    """Build an opt-in resolver over an injected async Platform lookup.

    ``lookup(tenant_id, run_id)`` is the only source of trusted context; it is
    called with the authenticated tenant and requested run id, never with
    request clock, handoff body or other request fields. ``clock()`` supplies
    the trusted server time used to validate coverage freshness. The returned
    callable is intended for ``create_research_assessment_router`` and is not
    registered globally.
    """

    if not callable(lookup):
        raise TypeError("lookup must be callable")
    if not callable(clock):
        raise TypeError("clock must be callable")

    async def resolve(
        tenant: str, run_id: str
    ) -> TrustedResearchAssessmentContext | None:
        if not isinstance(tenant, str) or not isinstance(run_id, str):
            raise ResearchAssessmentContextUnavailable()
        try:
            raw = await _resolve_value(lookup(tenant, run_id))
        except Exception as exc:  # noqa: BLE001 - lookup outage is generic
            raise ResearchAssessmentContextUnavailable() from exc
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ResearchAssessmentContextUnavailable()
        try:
            response = _LookupResponse.model_validate(raw)
        except ValidationError as exc:
            raise ResearchAssessmentContextUnavailable() from exc
        if response.tenantId != tenant or response.runId != run_id:
            raise ResearchAssessmentContextUnavailable()

        try:
            now_value = await _resolve_value(clock())
        except Exception as exc:  # noqa: BLE001 - trusted clock outage is generic
            raise ResearchAssessmentContextUnavailable() from exc
        if not isinstance(now_value, datetime) or now_value.tzinfo is None:
            raise ResearchAssessmentContextUnavailable()
        now = now_value.astimezone(timezone.utc)

        eligible = [
            assignment
            for assignment in response.assignments
            if assignment.eligible is True
        ]
        if not eligible:
            return None
        if len(eligible) != 1:
            raise ResearchAssessmentContextUnavailable()
        assignment = eligible[0]

        scope = Scope(response.tenantId, response.siteId)
        context_expiry = assignment.contextExpiry
        coverage: CoverageSnapshot | None = None
        coverage_snapshot_id = ""
        coverage_observed_at: datetime | None = None
        target_id = ""
        target_revision = ""
        if assignment.coverage is not None:
            snapshot = _coverage_snapshot(assignment.coverage, scope=scope)
            target_id, target_revision = _target_pins(assignment, snapshot)
            if (
                assignment.coverage.observedAt <= now
                < assignment.coverage.expiresAt
            ):
                coverage = snapshot
                coverage_snapshot_id = assignment.coverage.snapshotId
                coverage_observed_at = assignment.coverage.observedAt
                if assignment.coverage.expiresAt < context_expiry:
                    context_expiry = assignment.coverage.expiresAt
            else:
                # Stale/future coverage cannot authorize an actionable result;
                # leave coverage unknown for universal policy to fail closed.
                coverage = None
                coverage_snapshot_id = ""
                coverage_observed_at = None
                target_id = ""
                target_revision = ""
        elif assignment.target is not None:
            raise ResearchAssessmentContextUnavailable()

        return TrustedResearchAssessmentContext(
            expected_companion_digest=assignment.companion.digest,
            scope=scope,
            profile_id=response.profile.id,
            profile_revision=response.profile.revision,
            profile_hash=response.profile.hash,
            context_expiry=context_expiry,
            change_led=assignment.changeLed,
            assignment_id=assignment.assignmentId,
            purpose=assignment.purpose,
            topic_identity=assignment.topicIdentity,
            coverage=coverage,
            coverage_snapshot_id=coverage_snapshot_id,
            expected_question=assignment.question,
            explicit_target_canonical_id=target_id,
            explicit_target_revision=target_revision,
            manifest_id=assignment.manifestId,
            coverage_observed_at=coverage_observed_at,
        )

    return resolve


__all__ = [
    "LOOKUP_SCHEMA",
    "ResearchAssessmentContextUnavailable",
    "create_platform_context_resolver",
]
