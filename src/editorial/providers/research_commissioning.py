"""Offline adapter: authenticated provider research GET pair -> commissioning input.

This module is deliberately isolated and pure:

- it performs no network I/O, credential lookup, model call, store write,
  adapter publish or writer call;
- it is not imported by :mod:`editorial.orchestrator` or any service face;
- it accepts the two already-authenticated provider GET response bodies for
  one research run -- the default legacy ``research-run/1`` document and the
  optional ``market-intelligence/1`` companion -- and validates their exact
  pairing before exposing anything to Editorial's existing commissioning:

  * tenant/site/run/profile/revision, exact market purpose and assignment
    question/purpose;
  * the provider canonical ``research-run/1`` digest carried by the companion
    and the independently pinned companion envelope digest required for
    actionable consideration/skip;
  * report citation refs bound one-to-one to ``readSources`` and to the exact
    retained legacy source (source id, URL, full-document content hash, exact
    excerpt text, excerpt digest and, when present, verified code-point
    selection, URL-derived source identity and complete-document hash equality);
  * exact statement/source multiset correspondence between report findings and
    legacy finding observations, stable finding ids and exact read-ref binding;
  * no-change outcomes against affirmative legacy/report findings.

The provider ``findingId`` hashes confidence, audience segments and source ids
as well as the statement, so refreshed evidence can change it while the
statement is unchanged. For commissioning fact comparison only, the adapter
uses a versioned stable Editorial comparison key derived from the exact UTF-8
statement within the already validated tenant/site/topic scope (no
normalization, case folding, whitespace collapsing or fuzzy matching). Original
provider finding ids stay on ``ResearchMaterial`` findings and
``ResearchProvenance.finding_ids``. Existing aligned legacy ``mkt_find:<24hex>``
keys are preserved, and an unambiguous prior legacy assertion in the same
validated coverage target with identical exact statement, empty scope and empty
qualification may be selected as the comparison key; unrelated arbitrary keys
never match. Coverage snapshots are read only and never mutated or rewritten.

The adapter builds the same raw ``ReportingPacketInputs`` shape the existing
``commissioning.validate_commission_inputs`` /
``reporting_packet.build_reporting_packet`` path already consumes, with an
optional bounded ``BoundedResearchAnalysis`` carrying only validated non-fact
material (affected audience, implications, counterevidence, unresolved
questions/conflicts, confidence and baseline) through that trusted path. For
consideration it requires caller-supplied context pins: a real business
``profile_id`` and an authoritative context expiry plus trusted ``as_of``
(holding when missing, stale/expired or future-dated). It never invents an
owner profile or a validity horizon. The locally derived manifest id is an
explicitly scoped evidence snapshot id, not a provider authority. It does not
edit, decide approval for, or bypass existing commissioning; findings are
consideration material only and never trigger a write.

Source trust mapping is explicit: only provider ``sourceQuality`` of
``official`` or ``primary`` may map to a primary provenance record; missing,
secondary, untrusted, search-grounding and unverified rows are ineligible.
The provider contract supplies no independently attested provenance root, so
URLs/source ids/publishers are never promoted into independent roots. An
optional separate provider ``evidence-provenance-attachment/1`` document may
be supplied with its independent canonical digest pin, exact verified local
corpus, and optional independently pinned ``evidence-attestation-set/1``.
Only a trusted attestation whose action is exactly ``controlling_authority``
for the exact claim/statement/read-source/quote/span can supply the fact's
``controlling_authority``; every other action or unknown authority contributes
no authority and cannot create independent roots. Missing or invalid evidence
pins/support hold closed.

Provider outcomes stay distinct:

- ``findings`` -> ``consideration`` with inputs and citeable findings;
- missing companion (404 NOT_FOUND), ``needs_research`` / stopped or any
  malformed, mixed or foreign pair -> ``hold`` with no inputs;
- ``no_material_change`` -> ``skip`` for a change-led commission.

Only ``report.findings[].statement`` observations tied to validated citations
are facts. ``whatChanged`` summaries, business implications/advice, confidence,
unresolved questions/conflicts and counterevidence stay separate non-fact
material and are never written into manifest passages, provenance records,
required facts or observations.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from ..models import (
    PASSAGE_CHAR_LIMIT,
    PASSAGE_COUNT_LIMIT,
    PASSAGE_TOTAL_CHAR_LIMIT,
)
from .commission import (
    DISPOSITION_SKIP,
    MIN_INDEPENDENT_ROOTS,
    OWNERSHIP_EXTERNAL,
    Authority,
    CommissionRequest,
    CoverageItem,
    CoverageSnapshot,
    FactAssertion,
    RequiredFact,
    Scope,
)
from .provider_evidence import (
    CONTROLLING_AUTHORITY_ACTION,
    ProviderEvidenceCorpus,
    ProviderEvidenceError,
    VerifiedProviderEvidence,
    verify_provider_evidence_attachment,
)
from .reporting_packet import (
    DELIVERABLE_KINDS,
    ELIGIBILITY_INELIGIBLE,
    ELIGIBILITY_PRIMARY,
    ManifestExpectation,
    ProvenanceRecord,
    ProvenanceRegistry,
    ReportingPacketInputs,
    bounded_analysis_problem,
    build_bounded_analysis,
    build_reporting_packet,
    canonical_json,
    hash_manifest,
)
from .search_demand import parse_search_demand

LEGACY_SCHEMA = "research-run/1"
COMPANION_SCHEMA = "market-intelligence/1"
ERROR_SCHEMA = "error/1"

STATUS_CONSIDERATION = "consideration"
STATUS_HOLD = "hold"
STATUS_SKIP = "skip"

OUTCOME_FINDINGS = "findings"
OUTCOME_NO_MATERIAL_CHANGE = "no_material_change"
OUTCOME_NEEDS_RESEARCH = "needs_research"

_RESEARCH_PURPOSES = DELIVERABLE_KINDS | {"market"}
_RESEARCH_STATUSES = frozenset(
    {"queued", "running", "completed", "completed_with_gaps", "failed", "cancelled"}
)
_ACTIONABLE_LEGACY_STATUSES = frozenset({"completed", "completed_with_gaps"})
_SOURCE_KINDS = frozenset({"search", "fetch", "crawl"})
_SOURCE_QUALITIES = frozenset(
    {"official", "primary", "secondary", "untrusted", "search grounding", "unverified"}
)
# Only an explicit verified quality tier may supply primary observations.
# Missing/unknown/secondary/untrusted/search-grounding/unverified sources are
# recorded as ineligible instead of being promoted to primary evidence.
_VERIFIED_PRIMARY_QUALITIES = frozenset({"official", "primary"})
# research-run/1 carries no independently attested provenance-root identity:
# url, sourceId, publisher and the numeric search authority tier are not
# independent attestations (two syndicated URLs cannot prove two origins).
# Until the provider contract supplies an explicit attested root, every
# mapped observation shares this truthful non-attestation root and therefore
# cannot satisfy an independent-provenance gate from URLs alone.
_UNATTESTED_PROVENANCE_ROOT = "unattested_provider_provenance_root"
_OUTCOMES = frozenset({OUTCOME_FINDINGS, OUTCOME_NO_MATERIAL_CHANGE, OUTCOME_NEEDS_RESEARCH})
_CONFIDENCES = frozenset({"high", "medium", "low"})
_STOP_REASONS = frozenset({"budget_exhausted", "max_rounds", "no_progress", "blocked"})
_TRUNCATION_GAPS = frozenset({"excerpt_truncated", "passages_truncated"})
_EXCERPT_CHAR_LIMIT = 2000

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_LOCALE = re.compile(r"^[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
_LEGACY_FINDING_KEY = re.compile(r"mkt_find:[0-9a-f]{24}")

EDITORIAL_COMPARISON_KEY_VERSION = "editorial-fact/1"
_EDITORIAL_COMPARISON_KEY_PREFIX = "editorial_fact:v1:"

_LEGACY_KEYS = frozenset(
    {
        "schemaVersion",
        "kind",
        "runId",
        "tenantId",
        "siteId",
        "purpose",
        "question",
        "status",
        "startedAt",
        "finishedAt",
        "providers",
        "sources",
        "findings",
        "gaps",
        "coverage",
        "cost",
        "error",
    }
)
_PROVIDER_KEYS = frozenset({"name", "version", "calls", "model"})
_SOURCE_REQUIRED_KEYS = frozenset(
    {
        "sourceId",
        "kind",
        "url",
        "title",
        "publisher",
        "publishedAt",
        "fetchedAt",
        "contentHash",
        "language",
        "query",
        "excerpt",
    }
)
_SOURCE_OPTIONAL_KEYS = frozenset({"sourceType", "sourceQuality", "authority"})
_LEGACY_FINDING_KEYS = frozenset({"findingId", "statement", "sourceIds", "observedAt"})
_GAP_KEYS = frozenset({"field", "why"})
_COVERAGE_KEYS = frozenset(
    {"queries", "sourcesConsidered", "sourcesKept", "truncated"}
)
_COST_KEYS = frozenset({"costUsd", "providerCalls", "wallSeconds"})
_ERROR_KEYS = frozenset({"code", "message", "retryable"})

_ENVELOPE_KEYS = frozenset(
    {
        "schemaVersion",
        "kind",
        "researchResultDigest",
        "assignment",
        "investigation",
        "report",
        "readSources",
    }
)
_ENVELOPE_OPTIONAL_KEYS = frozenset({"searchDemand", "standingMarket"})
_ASSIGNMENT_KEYS = frozenset(
    {"identity", "question", "purpose", "profile", "scope", "queryConstraints", "time"}
)
_IDENTITY_KEYS = frozenset({"tenantId", "siteId", "runId"})
_PROFILE_KEYS = frozenset({"revision", "hash"})
_ASSIGNMENT_SCOPE_KEYS = frozenset({"market", "geography"})
_QUERY_CONSTRAINT_KEYS = frozenset(
    {"market", "city", "neighborhoods", "topics", "languages"}
)
_ASSIGNMENT_TIME_KEYS = frozenset({"from", "to", "asOf"})
_INVESTIGATION_KEYS = frozenset(
    {"id", "status", "outcome", "stopReason", "rounds", "unresolvedQuestions"}
)
_REPORT_KEYS = frozenset(
    {
        "outcome",
        "findings",
        "whatChanged",
        "affectedSegments",
        "comparisonBaseline",
        "businessImplications",
        "confidence",
        "counterevidence",
        "unresolvedConflicts",
        "unresolvedQuestions",
        "sourceRefs",
    }
)
_REPORT_FINDING_KEYS = frozenset(
    {"findingId", "statement", "whatChanged", "affectedSegments", "confidence", "sourceRefs"}
)
_REPORT_FINDING_OPTIONAL_KEYS = frozenset({"support"})
_SUPPORT_KEYS = frozenset(
    {
        "ref",
        "sourceId",
        "url",
        "contentHash",
        "quote",
        "quoteDigest",
        "start",
        "end",
        "origin",
        "role",
    }
)
_SUPPORT_ROLES = frozenset({"issuer", "original_reporting", "republication"})
_SUPPORT_USABLE_ROLES = frozenset({"original_reporting", "republication"})
_SUPPORT_PRIMARY_ROLES = frozenset({"issuer", "original_reporting"})
_READ_SOURCE_REQUIRED_KEYS = frozenset(
    {"ref", "sourceId", "url", "contentHash", "excerptDigest"}
)
_READ_SOURCE_OPTIONAL_KEYS = frozenset({"selection"})
_SELECTION_KEYS = frozenset({"kind", "unit", "start", "end"})


class _Fail(Exception):
    def __init__(self, reason: str, refs: Sequence[str] = ()) -> None:
        self.reason = reason
        self.refs = tuple(sorted(set(refs)))
        super().__init__(reason)


def _fail(reason: str, *refs: str) -> None:
    raise _Fail(reason, refs)


def _blank(value: Any) -> bool:
    return not isinstance(value, str) or not value.strip()


def _identifier(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 120
        and _IDENTIFIER.match(value) is not None
    )


def _sha256_value(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.match(value) is not None


def _locale_value(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 2 <= len(value) <= 35
        and _LOCALE.match(value) is not None
    )


def _int_value(value: Any, low: int, high: int | None = None) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= low
        and (high is None or value <= high)
    )


def _number_value(value: Any, low: float, high: float) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and low <= value <= high
    )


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


def _format_time(value: datetime) -> str:
    return (
        value.astimezone(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _coerce_time(
    value: Any,
    *,
    ref: str,
    missing_reason: str,
    invalid_reason: str,
) -> tuple[datetime, str]:
    if value is None or (isinstance(value, str) and not value.strip()):
        _fail(missing_reason, ref)
    if isinstance(value, datetime):
        aware = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        utc = aware.astimezone(timezone.utc)
        return utc, _format_time(utc)
    if isinstance(value, str):
        parsed = _parse_time(value)
        if parsed is None:
            _fail(invalid_reason, ref)
        return parsed, value
    _fail(invalid_reason, ref)


def _strict_object(
    value: Any,
    *,
    keys: frozenset[str],
    required: frozenset[str] | None = None,
    optional: frozenset[str] | None = None,
    reason: str,
    ref: str,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(reason, ref)
    actual = set(value.keys())
    if optional is None:
        if actual != set(keys):
            _fail(reason, ref)
    else:
        needed = set(required or frozenset())
        if not needed.issubset(actual) or not actual.issubset(set(keys)):
            _fail(reason, ref)
    if any(not isinstance(key, str) for key in value.keys()):
        _fail(reason, ref)
    return value


def _text(value: Any, *, max_len: int, reason: str, ref: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= max_len:
        _fail(reason, ref)
    return value


def _nullable_text(value: Any, *, max_len: int, reason: str, ref: str) -> None:
    if value is not None and (not isinstance(value, str) or len(value) > max_len):
        _fail(reason, ref)


def _timestamp(value: Any, *, reason: str, ref: str, nullable: bool = False) -> None:
    if nullable and value is None:
        return
    if _parse_time(value) is None:
        _fail(reason, ref)


def _text_list(
    value: Any,
    *,
    max_items: int,
    max_len: int,
    reason: str,
    ref: str,
) -> list[str]:
    if not isinstance(value, list) or len(value) > max_items:
        _fail(reason, ref)
    for index, item in enumerate(value):
        _text(item, max_len=max_len, reason=reason, ref=f"{ref}[{index}]")
    return value


def _identifier_list(
    value: Any,
    *,
    max_items: int,
    min_items: int,
    reason: str,
    ref: str,
) -> list[str]:
    if (
        not isinstance(value, list)
        or not min_items <= len(value) <= max_items
        or any(not _identifier(item) for item in value)
    ):
        _fail(reason, ref)
    return value


def _canonical_digest(value: Any) -> str:
    try:
        encoded = canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise _Fail("invalid_response", ("body",)) from exc
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _text_digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _deepseek_source_id(url: str) -> str:
    return "deepseek:" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def _stable_finding_id(
    *,
    statement: str,
    what_changed: str,
    affected_segments: Sequence[str],
    confidence: str,
    source_ids: Sequence[str],
    support: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    document: dict[str, Any] = {
        "statement": statement,
        "whatChanged": what_changed,
        "affectedSegments": list(affected_segments),
        "confidence": confidence,
        "sourceIds": sorted(set(source_ids)),
    }
    if support is not None:
        document["support"] = [
            {
                field: row[field]
                for field in (
                    "ref",
                    "sourceId",
                    "url",
                    "contentHash",
                    "quote",
                    "quoteDigest",
                    "start",
                    "end",
                    "origin",
                    "role",
                )
            }
            for row in support
        ]
    body = canonical_json(document)
    return "mkt_find:" + hashlib.sha256(body.encode("utf-8")).hexdigest()[:24]


def editorial_comparison_key(
    *,
    tenant: str,
    site_id: str,
    topic_identity: str,
    statement: str,
) -> str:
    """Versioned Editorial fact key from exact statement within scoped topic.

    The provider ``findingId`` also hashes confidence, audience segments and
    source ids, so a metadata refresh can change it without changing the
    statement. This Editorial comparison key depends only on the exact UTF-8
    statement and the already validated tenant/site/topic scope: no
    normalization, case folding, whitespace collapsing or fuzzy matching.
    Original provider finding ids stay on material and provenance results; this
    key is only used for commissioning fact comparison.
    """

    if not all(
        isinstance(value, str)
        for value in (tenant, site_id, topic_identity, statement)
    ):
        raise TypeError("comparison key inputs must be strings")
    body = canonical_json(
        {
            "version": EDITORIAL_COMPARISON_KEY_VERSION,
            "tenant": tenant,
            "siteId": site_id,
            "topicIdentity": topic_identity,
            "statement": statement,
        }
    )
    return _EDITORIAL_COMPARISON_KEY_PREFIX + hashlib.sha256(
        body.encode("utf-8")
    ).hexdigest()


def _legacy_finding_key(value: Any) -> bool:
    return (
        isinstance(value, str)
        and _LEGACY_FINDING_KEY.fullmatch(value) is not None
    )


def _validated_target_coverage_item(
    coverage: CoverageSnapshot | None,
    *,
    scope: Scope,
    topic_identity: str,
    explicit_target_canonical_id: str,
    explicit_target_revision: str,
    resolved_coverage_snapshot_id: str,
) -> CoverageItem | None:
    """Resolve only the exact coverage target the universal policy would use.

    Returns ``None`` for absent, incomplete, out-of-scope, snapshot-mismatched,
    explicit-target-invalid or ambiguous-topic coverage. In those cases the
    adapter falls back to the stable Editorial key and leaves policy fail-closed
    checks untouched. The snapshot and its items are only read, never mutated.
    """

    if not isinstance(coverage, CoverageSnapshot):
        return None
    if coverage.complete is not True:
        return None
    if coverage.scope != scope:
        return None
    if _blank(coverage.snapshot_id) or _blank(coverage.revision):
        return None
    if coverage.snapshot_id != resolved_coverage_snapshot_id:
        return None
    items = getattr(coverage, "items", None)
    if not isinstance(items, (tuple, list)):
        return None
    if explicit_target_canonical_id:
        target = next(
            (
                item
                for item in items
                if isinstance(item, CoverageItem)
                and item.canonical_id == explicit_target_canonical_id
            ),
            None,
        )
        if target is None or target.topic_identity != topic_identity:
            return None
        if not explicit_target_revision or target.revision != explicit_target_revision:
            return None
        return target
    if explicit_target_revision:
        return None
    matches = [
        item
        for item in items
        if isinstance(item, CoverageItem) and item.topic_identity == topic_identity
    ]
    if len(matches) != 1:
        return None
    return matches[0]


def _comparison_key_for_finding(
    finding: ResearchFinding,
    *,
    coverage: CoverageSnapshot | None,
    scope: Scope,
    topic_identity: str,
    explicit_target_canonical_id: str,
    explicit_target_revision: str,
    resolved_coverage_snapshot_id: str,
) -> str:
    """Choose the commissioning comparison key for one finding fact.

    Preference order:
    1. exact aligned legacy key (the current provider finding id) when present
       in the validated target, preserving existing same-key comparison;
    2. one unambiguous prior legacy ``mkt_find:<24hex>`` assertion in that same
       target with identical exact statement, empty scope and empty
       qualification;
    3. otherwise the stable Editorial comparison key.
    """

    stable_key = editorial_comparison_key(
        tenant=scope.tenant,
        site_id=scope.site,
        topic_identity=topic_identity,
        statement=finding.statement,
    )
    target = _validated_target_coverage_item(
        coverage,
        scope=scope,
        topic_identity=topic_identity,
        explicit_target_canonical_id=explicit_target_canonical_id,
        explicit_target_revision=explicit_target_revision,
        resolved_coverage_snapshot_id=resolved_coverage_snapshot_id,
    )
    if target is None:
        return stable_key
    target_facts = getattr(target, "facts", None)
    if not isinstance(target_facts, (tuple, list)):
        return stable_key
    valid_facts = [
        fact for fact in target_facts if isinstance(fact, FactAssertion)
    ]
    if _legacy_finding_key(finding.finding_id) and any(
        fact.key == finding.finding_id for fact in valid_facts
    ):
        return finding.finding_id
    equivalent = [
        fact
        for fact in valid_facts
        if _legacy_finding_key(fact.key)
        and fact.value == finding.statement
        and fact.scope == ""
        and fact.qualification == ""
    ]
    if len(equivalent) == 1:
        return equivalent[0].key
    return stable_key


@dataclass(frozen=True)
class _ActionableContext:
    profile_id: str
    created_raw: str
    created_dt: datetime
    expires_raw: str
    assessment: datetime


def _validate_actionable_context(
    legacy: Mapping[str, Any],
    *,
    profile_id: Any,
    context_expiry: Any,
    as_of: Any,
) -> _ActionableContext:
    """Shared caller-context guard for consideration and terminal skip."""

    if _blank(profile_id):
        _fail("missing_profile_id", "profile_id")
    if not _identifier(profile_id):
        _fail("invalid_profile_id", "profile_id")
    finished_at = legacy["finishedAt"]
    started_at = legacy["startedAt"]
    created_raw = finished_at if finished_at is not None else started_at
    created_dt = _parse_time(created_raw)
    if created_raw is None or created_dt is None:
        _fail("manifest_created_at", "legacy.finishedAt")
    assert created_dt is not None
    expiry_dt, expires_raw = _coerce_time(
        context_expiry,
        ref="context_expiry",
        missing_reason="missing_context_expiry",
        invalid_reason="invalid_context_expiry",
    )
    assessment, _ = _coerce_time(
        as_of,
        ref="as_of",
        missing_reason="missing_trusted_as_of",
        invalid_reason="invalid_trusted_as_of",
    )
    if expiry_dt <= created_dt:
        _fail("invalid_context_expiry", "context_expiry")
    if assessment >= expiry_dt:
        _fail("context_expired", "context_expiry")
    if created_dt > assessment:
        _fail("future_dated_evidence", "legacy.finishedAt")
    if started_at is not None:
        started_dt = _parse_time(started_at)
        if started_dt is not None and started_dt > assessment:
            _fail("future_dated_evidence", "legacy.startedAt")
    for index, finding in enumerate(legacy["findings"]):
        observed_dt = _parse_time(finding["observedAt"])
        if observed_dt is not None and observed_dt > assessment:
            _fail("future_dated_evidence", f"legacy.findings[{index}].observedAt")
    for index, source in enumerate(legacy["sources"]):
        for key in ("fetchedAt", "publishedAt"):
            value = source[key]
            if value is None:
                continue
            stamp = _parse_time(value)
            if stamp is not None and stamp > assessment:
                _fail("future_dated_evidence", f"legacy.sources[{index}].{key}")
    return _ActionableContext(
        profile_id=profile_id,
        created_raw=created_raw,
        created_dt=created_dt,
        expires_raw=expires_raw,
        assessment=assessment,
    )


@dataclass(frozen=True)
class CitationBinding:
    """One validated report citation bound to its exact retained legacy source."""

    ref: str
    passage_id: str
    source_id: str
    url: str
    content_hash: str
    excerpt_digest: str
    excerpt: str
    quote_start: int
    quote_end: int
    selection_kind: str = ""
    selection_start: int = 0
    selection_end: int = 0


@dataclass(frozen=True)
class FindingSupport:
    """One validated research-reported supporting quote and source judgment."""

    ref: str
    source_id: str
    url: str
    content_hash: str
    quote: str
    quote_digest: str
    start: int
    end: int
    origin: str
    role: str


@dataclass(frozen=True)
class ExcludedFinding:
    """A validated provider finding dropped from the story by the evidence gate."""

    finding_id: str
    issue: str

    @property
    def reason(self) -> str:
        return self.issue

    def to_dict(self) -> dict[str, str]:
        return {"finding_id": self.finding_id, "issue": self.issue}


@dataclass(frozen=True)
class ResearchFinding:
    """A citeable finding statement with its exact citation bindings."""

    finding_id: str
    legacy_finding_id: str
    statement: str
    what_changed: str
    affected_segments: tuple[str, ...]
    confidence: str
    source_refs: tuple[str, ...]
    source_ids: tuple[str, ...]
    observed_at: str
    citations: tuple[CitationBinding, ...]
    support: tuple[FindingSupport, ...] = ()
    attribution_required: bool = False
    attribution: str = ""


@dataclass(frozen=True)
class ResearchGap:
    field: str
    why: str


@dataclass(frozen=True)
class ResearchMaterial:
    """Report material with facts and non-fact advice/uncertainty separated."""

    outcome: str
    findings: tuple[ResearchFinding, ...]
    citations: tuple[CitationBinding, ...]
    implications: tuple[str, ...]
    uncertainty: tuple[str, ...]
    unresolved_questions: tuple[str, ...]
    unresolved_conflicts: tuple[str, ...]
    counterevidence: tuple[str, ...]
    confidence: str
    comparison_baseline: str | None
    what_changed: tuple[str, ...]
    affected_segments: tuple[str, ...]
    gaps: tuple[ResearchGap, ...]
    excluded_findings: tuple[ExcludedFinding, ...] = ()
    search_demand: Any = None


@dataclass(frozen=True)
class ResearchProvenance:
    tenant: str
    site_id: str | None
    run_id: str
    profile_revision: int
    profile_hash: str
    legacy_digest: str
    companion_digest: str
    assignment_question: str
    assignment_purpose: str
    investigation_id: str
    investigation_status: str
    legacy_status: str
    finding_ids: tuple[str, ...]


@dataclass(frozen=True)
class ResearchCommissioningResult:
    """Isolated adapter result: consideration inputs, explicit hold or skip."""

    status: str
    reason: str
    missing_refs: tuple[str, ...] = ()
    inputs: ReportingPacketInputs | None = None
    provenance: ResearchProvenance | None = None
    material: ResearchMaterial | None = None
    disposition: str = ""
    terminal: bool = False
    retryable: bool = False

    @property
    def held(self) -> bool:
        return self.status == STATUS_HOLD

    @property
    def consideration(self) -> bool:
        return self.status == STATUS_CONSIDERATION

    @property
    def skipped(self) -> bool:
        return self.status == STATUS_SKIP

    @property
    def facts(self) -> tuple[ResearchFinding, ...]:
        return self.material.findings if self.material is not None else ()

    @property
    def implications(self) -> tuple[str, ...]:
        return self.material.implications if self.material is not None else ()

    @property
    def uncertainty(self) -> tuple[str, ...]:
        return self.material.uncertainty if self.material is not None else ()

    @property
    def unresolved_questions(self) -> tuple[str, ...]:
        return (
            self.material.unresolved_questions if self.material is not None else ()
        )

    @property
    def counterevidence(self) -> tuple[str, ...]:
        return self.material.counterevidence if self.material is not None else ()

    @property
    def citations(self) -> tuple[CitationBinding, ...]:
        return self.material.citations if self.material is not None else ()

    @property
    def excluded_findings(self) -> tuple[ExcludedFinding, ...]:
        return (
            self.material.excluded_findings if self.material is not None else ()
        )

    @property
    def search_demand(self) -> Any:
        return self.material.search_demand if self.material is not None else None


# -- validation of provider response contracts --------------------------------


def _validate_legacy(body: Any) -> Mapping[str, Any]:
    doc = _strict_object(
        body, keys=_LEGACY_KEYS, reason="legacy_invalid", ref="legacy.body"
    )
    if doc["schemaVersion"] != LEGACY_SCHEMA or doc["kind"] != "research_result":
        _fail("legacy_invalid", "legacy.body.schemaVersion")
    for key in ("runId", "tenantId"):
        if not _identifier(doc[key]):
            _fail("legacy_invalid", f"legacy.{key}")
    if doc["siteId"] is not None and not _identifier(doc["siteId"]):
        _fail("legacy_invalid", "legacy.siteId")
    if doc["purpose"] not in _RESEARCH_PURPOSES:
        _fail("legacy_invalid", "legacy.purpose")
    if not isinstance(doc["question"], str) or not 8 <= len(doc["question"]) <= 2000:
        _fail("legacy_invalid", "legacy.question")
    if doc["status"] not in _RESEARCH_STATUSES:
        _fail("legacy_invalid", "legacy.status")
    _timestamp(doc["startedAt"], reason="legacy_invalid", ref="legacy.startedAt", nullable=True)
    _timestamp(doc["finishedAt"], reason="legacy_invalid", ref="legacy.finishedAt", nullable=True)

    providers = doc["providers"]
    if not isinstance(providers, list):
        _fail("legacy_invalid", "legacy.providers")
    for index, row in enumerate(providers):
        ref = f"legacy.providers[{index}]"
        item = _strict_object(
            row, keys=_PROVIDER_KEYS, reason="legacy_invalid", ref=ref
        )
        if not _identifier(item["name"]):
            _fail("legacy_invalid", f"{ref}.name")
        _nullable_text(item["version"], max_len=120, reason="legacy_invalid", ref=f"{ref}.version")
        if not _int_value(item["calls"], 0):
            _fail("legacy_invalid", f"{ref}.calls")
        _nullable_text(item["model"], max_len=120, reason="legacy_invalid", ref=f"{ref}.model")

    sources = doc["sources"]
    if not isinstance(sources, list):
        _fail("legacy_invalid", "legacy.sources")
    source_ids: set[str] = set()
    source_urls: set[str] = set()
    for index, row in enumerate(sources):
        ref = f"legacy.sources[{index}]"
        allowed = _SOURCE_REQUIRED_KEYS | _SOURCE_OPTIONAL_KEYS
        item = _strict_object(
            row,
            keys=allowed,
            required=_SOURCE_REQUIRED_KEYS,
            optional=_SOURCE_OPTIONAL_KEYS,
            reason="legacy_invalid",
            ref=ref,
        )
        if not _identifier(item["sourceId"]):
            _fail("legacy_invalid", f"{ref}.sourceId")
        if item["sourceId"] in source_ids:
            _fail("source_ambiguity", f"{ref}.sourceId")
        source_ids.add(item["sourceId"])
        if item["kind"] not in _SOURCE_KINDS:
            _fail("legacy_invalid", f"{ref}.kind")
        if not isinstance(item["url"], str) or len(item["url"]) > 2000:
            _fail("legacy_invalid", f"{ref}.url")
        if item["url"] in source_urls:
            _fail("source_ambiguity", f"{ref}.url")
        source_urls.add(item["url"])
        _nullable_text(item["title"], max_len=500, reason="legacy_invalid", ref=f"{ref}.title")
        _nullable_text(item["publisher"], max_len=200, reason="legacy_invalid", ref=f"{ref}.publisher")
        _timestamp(item["publishedAt"], reason="legacy_invalid", ref=f"{ref}.publishedAt", nullable=True)
        _timestamp(item["fetchedAt"], reason="legacy_invalid", ref=f"{ref}.fetchedAt")
        if not _sha256_value(item["contentHash"]):
            _fail("legacy_invalid", f"{ref}.contentHash")
        if item["language"] is not None and not _locale_value(item["language"]):
            _fail("legacy_invalid", f"{ref}.language")
        _nullable_text(item["query"], max_len=200, reason="legacy_invalid", ref=f"{ref}.query")
        if not isinstance(item["excerpt"], str) or len(item["excerpt"]) > 2000:
            _fail("legacy_invalid", f"{ref}.excerpt")
        if "sourceType" in item:
            value = item["sourceType"]
            if value is not None and (
                not isinstance(value, str) or not 1 <= len(value) <= 60
            ):
                _fail("legacy_invalid", f"{ref}.sourceType")
        if "sourceQuality" in item:
            value = item["sourceQuality"]
            if value is not None and value not in _SOURCE_QUALITIES:
                _fail("legacy_invalid", f"{ref}.sourceQuality")
        if "authority" in item:
            value = item["authority"]
            if value is not None and (
                not _int_value(value, 0, 10)
            ):
                _fail("legacy_invalid", f"{ref}.authority")

    findings = doc["findings"]
    if not isinstance(findings, list):
        _fail("legacy_invalid", "legacy.findings")
    for index, row in enumerate(findings):
        ref = f"legacy.findings[{index}]"
        item = _strict_object(
            row, keys=_LEGACY_FINDING_KEYS, reason="legacy_invalid", ref=ref
        )
        if not _identifier(item["findingId"]):
            _fail("legacy_invalid", f"{ref}.findingId")
        _text(item["statement"], max_len=2000, reason="legacy_invalid", ref=f"{ref}.statement")
        refs = _identifier_list(
            item["sourceIds"],
            max_items=1000,
            min_items=1,
            reason="legacy_invalid",
            ref=f"{ref}.sourceIds",
        )
        if any(source_id not in source_ids for source_id in refs):
            _fail("citation_binding_mismatch", f"{ref}.sourceIds")
        _timestamp(item["observedAt"], reason="legacy_invalid", ref=f"{ref}.observedAt")

    gaps = doc["gaps"]
    if not isinstance(gaps, list):
        _fail("legacy_invalid", "legacy.gaps")
    for index, row in enumerate(gaps):
        ref = f"legacy.gaps[{index}]"
        item = _strict_object(row, keys=_GAP_KEYS, reason="legacy_invalid", ref=ref)
        if not _identifier(item["field"]):
            _fail("legacy_invalid", f"{ref}.field")
        _text(item["why"], max_len=2000, reason="legacy_invalid", ref=f"{ref}.why")

    coverage = _strict_object(
        doc["coverage"], keys=_COVERAGE_KEYS, reason="legacy_invalid", ref="legacy.coverage"
    )
    for key in ("queries", "sourcesConsidered", "sourcesKept"):
        if not _int_value(coverage[key], 0):
            _fail("legacy_invalid", f"legacy.coverage.{key}")
    if not isinstance(coverage["truncated"], bool):
        _fail("legacy_invalid", "legacy.coverage.truncated")

    cost = _strict_object(
        doc["cost"], keys=_COST_KEYS, reason="legacy_invalid", ref="legacy.cost"
    )
    if not _number_value(cost["costUsd"], 0, 10_000):
        _fail("legacy_invalid", "legacy.cost.costUsd")
    if not _int_value(cost["providerCalls"], 0):
        _fail("legacy_invalid", "legacy.cost.providerCalls")
    if not _number_value(cost["wallSeconds"], 0, float("inf")):
        _fail("legacy_invalid", "legacy.cost.wallSeconds")

    if doc["error"] is not None:
        error = _strict_object(
            doc["error"], keys=_ERROR_KEYS, reason="legacy_invalid", ref="legacy.error"
        )
        if not _identifier(error["code"]):
            _fail("legacy_invalid", "legacy.error.code")
        _nullable_text(error["message"], max_len=2000, reason="legacy_invalid", ref="legacy.error.message")
        if not isinstance(error["retryable"], bool):
            _fail("legacy_invalid", "legacy.error.retryable")
    return doc


def _validate_assignment(raw: Any) -> Mapping[str, Any]:
    doc = _strict_object(
        raw, keys=_ASSIGNMENT_KEYS, reason="invalid_assignment", ref="assignment"
    )
    identity = _strict_object(
        doc["identity"], keys=_IDENTITY_KEYS, reason="invalid_assignment", ref="assignment.identity"
    )
    if not _identifier(identity["tenantId"]):
        _fail("invalid_assignment", "assignment.identity.tenantId")
    if identity["siteId"] is not None and not _identifier(identity["siteId"]):
        _fail("invalid_assignment", "assignment.identity.siteId")
    if not _identifier(identity["runId"]):
        _fail("invalid_assignment", "assignment.identity.runId")
    _text(doc["question"], max_len=2000, reason="invalid_assignment", ref="assignment.question")
    if doc["purpose"] not in _RESEARCH_PURPOSES:
        _fail("invalid_assignment", "assignment.purpose")
    profile = _strict_object(
        doc["profile"], keys=_PROFILE_KEYS, reason="invalid_assignment", ref="assignment.profile"
    )
    if not _int_value(profile["revision"], 1):
        _fail("invalid_assignment", "assignment.profile.revision")
    if not _sha256_value(profile["hash"]):
        _fail("invalid_assignment", "assignment.profile.hash")
    scope = _strict_object(
        doc["scope"],
        keys=_ASSIGNMENT_SCOPE_KEYS,
        reason="invalid_assignment",
        ref="assignment.scope",
    )
    for key in ("market", "geography"):
        _nullable_text(scope[key], max_len=2000, reason="invalid_assignment", ref=f"assignment.scope.{key}")
    query = _strict_object(
        doc["queryConstraints"],
        keys=_QUERY_CONSTRAINT_KEYS,
        reason="invalid_assignment",
        ref="assignment.queryConstraints",
    )
    for key in ("market", "city"):
        _nullable_text(
            query[key],
            max_len=2000,
            reason="invalid_assignment",
            ref=f"assignment.queryConstraints.{key}",
        )
    if not isinstance(query["neighborhoods"], list) or len(query["neighborhoods"]) > 12:
        _fail("invalid_assignment", "assignment.queryConstraints.neighborhoods")
    for index, item in enumerate(query["neighborhoods"]):
        _text(item, max_len=200, reason="invalid_assignment", ref=f"assignment.queryConstraints.neighborhoods[{index}]")
    if not isinstance(query["topics"], list) or len(query["topics"]) > 20:
        _fail("invalid_assignment", "assignment.queryConstraints.topics")
    for index, item in enumerate(query["topics"]):
        _text(item, max_len=200, reason="invalid_assignment", ref=f"assignment.queryConstraints.topics[{index}]")
    if not isinstance(query["languages"], list) or len(query["languages"]) > 4:
        _fail("invalid_assignment", "assignment.queryConstraints.languages")
    for index, item in enumerate(query["languages"]):
        if not _locale_value(item):
            _fail("invalid_assignment", f"assignment.queryConstraints.languages[{index}]")
    time = _strict_object(
        doc["time"], keys=_ASSIGNMENT_TIME_KEYS, reason="invalid_assignment", ref="assignment.time"
    )
    for key in ("from", "to", "asOf"):
        value = time[key]
        if value is not None:
            if not isinstance(value, str) or len(value) > 500:
                _fail("invalid_assignment", f"assignment.time.{key}")
            if _parse_time(value) is None:
                _fail("invalid_assignment", f"assignment.time.{key}")
    return doc


def _validate_support_shape(raw: Any, ref: str) -> None:
    if not isinstance(raw, list) or len(raw) > 20:
        _fail("support_invalid", ref)
    seen_ref_quotes: set[tuple[str, str]] = set()
    for index, row in enumerate(raw):
        row_ref = f"{ref}[{index}]"
        item = _strict_object(
            row,
            keys=_SUPPORT_KEYS,
            reason="support_invalid",
            ref=row_ref,
        )
        if not _identifier(item["ref"]):
            _fail("support_invalid", f"{row_ref}.ref")
        if not _identifier(item["sourceId"]):
            _fail("support_invalid", f"{row_ref}.sourceId")
        _text(item["url"], max_len=2000, reason="support_invalid", ref=f"{row_ref}.url")
        if not _sha256_value(item["contentHash"]):
            _fail("support_invalid", f"{row_ref}.contentHash")
        quote = _text(
            item["quote"], max_len=600, reason="support_invalid", ref=f"{row_ref}.quote"
        )
        if not quote.strip():
            _fail("support_invalid", f"{row_ref}.quote")
        if not _sha256_value(item["quoteDigest"]):
            _fail("support_invalid", f"{row_ref}.quoteDigest")
        if item["quoteDigest"] != _text_digest(quote):
            _fail("support_invalid", f"{row_ref}.quoteDigest")
        if not _int_value(item["start"], 0) or not _int_value(item["end"], 1):
            _fail("support_invalid", f"{row_ref}.span")
        if item["end"] <= item["start"]:
            _fail("support_invalid", f"{row_ref}.span")
        if item["end"] - item["start"] != len(quote):
            _fail("support_invalid", f"{row_ref}.span")
        if (item["ref"], item["quote"]) in seen_ref_quotes:
            _fail("support_invalid", f"{row_ref}.quote")
        seen_ref_quotes.add((item["ref"], item["quote"]))
        origin = _text(
            item["origin"], max_len=200, reason="support_invalid", ref=f"{row_ref}.origin"
        )
        if not origin.strip():
            _fail("support_invalid", f"{row_ref}.origin")
        if item["role"] not in _SUPPORT_ROLES:
            _fail("support_invalid", f"{row_ref}.role")


def _validate_finding_support_bindings(
    companion: Mapping[str, Any],
    by_ref: Mapping[str, CitationBinding],
) -> dict[str, tuple[FindingSupport, ...]]:
    report = companion["report"]
    if report is None:
        return {}
    bindings: dict[str, tuple[FindingSupport, ...]] = {}
    for index, finding in enumerate(report["findings"]):
        if "support" not in finding:
            continue
        raw_rows = finding["support"]
        ref_name = f"report.findings[{index}].support"
        source_refs = set(finding["sourceRefs"])
        row_refs = {row["ref"] for row in raw_rows}
        if row_refs != source_refs:
            _fail("support_binding_mismatch", ref_name)
        parsed: list[FindingSupport] = []
        for row_index, row in enumerate(raw_rows):
            cit_ref = f"{ref_name}[{row_index}]"
            citation = by_ref.get(row["ref"])
            if citation is None:
                _fail("support_binding_mismatch", f"{cit_ref}.ref")
            if (
                row["sourceId"] != citation.source_id
                or row["url"] != citation.url
                or row["contentHash"] != citation.content_hash
            ):
                _fail("support_binding_mismatch", cit_ref)
            # Provider support spans are full-document code-point offsets
            # verified by the provider against the retained full document.
            # Editorial additionally verifies the excerpt slice only when the
            # declared span lies wholly inside the companion's retained
            # excerpt (shifted by the selection start when present). Quotes
            # outside the bounded excerpt are accepted; their exact text is
            # carried into the writer/reviewer passage below.
            base = (
                citation.selection_start if citation.selection_kind else 0
            )
            rel_start = row["start"] - base
            rel_end = row["end"] - base
            if (
                0 <= rel_start
                and rel_end <= len(citation.excerpt)
                and citation.excerpt[rel_start:rel_end] != row["quote"]
            ):
                _fail("support_binding_mismatch", f"{cit_ref}.span")
            parsed.append(
                FindingSupport(
                    ref=row["ref"],
                    source_id=row["sourceId"],
                    url=row["url"],
                    content_hash=row["contentHash"],
                    quote=row["quote"],
                    quote_digest=row["quoteDigest"],
                    start=row["start"],
                    end=row["end"],
                    origin=row["origin"],
                    role=row["role"],
                )
            )
        bindings[finding["findingId"]] = tuple(parsed)
    return bindings


def _normalized_origin(origin: str) -> str:
    return " ".join(origin.casefold().split())


def _support_row_eligible(row: FindingSupport) -> bool:
    """Return whether one receipt can supply eligible evidence.

    Issuer and original-reporting rows are eligible. A republication row is
    eligible only when it carries a non-empty origin (the party whose statement
    is relayed), so it contributes a provenance root and, when it is the only
    root, an attribution-required finding instead of a missing_reporting
    exclusion.
    """
    if row.role in _SUPPORT_PRIMARY_ROLES:
        return True
    return row.role == "republication" and bool(_normalized_origin(row.origin))


def _support_origin_root(run_id: str, origin: str) -> str:
    return f"research_origin:{run_id}:{_normalized_origin(origin)}"


def _support_group_root(run_id: str, origins: Sequence[str]) -> str:
    ordered = sorted({_normalized_origin(origin) for origin in origins if origin})
    if len(ordered) == 1:
        return f"research_origin:{run_id}:{ordered[0]}"
    return f"research_origin:{run_id}:{'+'.join(ordered)}"


def _support_root_for_ref_factory(
    findings: Sequence[ResearchFinding], run_id: str
):
    """Build a global origin-group lookup for one report.

    Origins co-occurring in the same citation ref (or retained source) are
    unioned into one root group; groups transitively linked through shared
    refs/sources merge too. Root counting per finding then counts the number of
    these groups among its eligible refs, so one document can never yield two
    roots and the same source always carries one provenance root.
    """
    parent: dict[str, str] = {}

    def find(origin: str) -> str:
        root = origin
        while parent[root] != root:
            root = parent[root]
        while parent[origin] != origin:
            nxt = parent[origin]
            parent[origin] = root
            origin = nxt
        return root

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    grouped: dict[str, list[str]] = {}
    source_grouped: dict[str, list[str]] = {}
    for finding in findings:
        for row in finding.support:
            origin = _normalized_origin(row.origin)
            if not origin:
                continue
            parent.setdefault(origin, origin)
            grouped.setdefault(row.ref, []).append(origin)
            source_grouped.setdefault(row.source_id, []).append(origin)
    for group in list(grouped.values()) + list(source_grouped.values()):
        for other in group[1:]:
            union(group[0], other)
    components: dict[str, list[str]] = {}
    for origin in parent:
        components.setdefault(find(origin), []).append(origin)
    origin_roots = {
        origin: _support_group_root(run_id, members)
        for members in components.values()
        for origin in members
    }

    def root_for_ref(finding: ResearchFinding, ref: str) -> str:
        origins = [
            _normalized_origin(row.origin)
            for row in finding.support
            if row.ref == ref and row.origin
        ]
        roots = {origin_roots[origin] for origin in origins if origin in origin_roots}
        if len(roots) == 1:
            return next(iter(roots))
        if roots:
            return f"research_origin:{run_id}:{'+'.join(sorted(roots))}"
        return _UNATTESTED_PROVENANCE_ROOT

    return root_for_ref


def _support_attribution_text(
    rows: Sequence[FindingSupport],
    legacy_sources: Mapping[str, Mapping[str, Any]],
) -> str:
    groups: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in rows:
        origin = " ".join(str(row.origin).split())
        if not origin:
            continue
        root = _normalized_origin(origin)
        entry = groups.get(root)
        if entry is None:
            entry = {"origin": origin, "publishers": []}
            groups[root] = entry
            order.append(root)
        source = legacy_sources.get(row.source_id) or {}
        publisher = " ".join(str(source.get("publisher") or "").split())
        if publisher and publisher not in entry["publishers"]:
            entry["publishers"].append(publisher)
    parts: list[str] = []
    for root in order:
        entry = groups[root]
        origin = entry["origin"]
        origin_norm = _normalized_origin(origin)
        remaining = [
            publisher
            for publisher in entry["publishers"]
            if _normalized_origin(publisher) not in origin_norm
        ]
        if not remaining:
            parts.append(origin)
        else:
            parts.append(f"{' and '.join(remaining)} (origin: {origin})")
    return "; ".join(parts)


_PASSAGE_QUOTE_SEPARATOR = "\n\n"


def _support_quotes_for_ref(
    findings: Sequence[ResearchFinding], ref: str
) -> tuple[str, ...]:
    quotes: list[str] = []
    for finding in findings:
        for row in finding.support:
            if row.ref == ref and row.quote and row.quote not in quotes:
                quotes.append(row.quote)
    return tuple(quotes)


def _compose_passage_quote(
    excerpt: str, support_quotes: Sequence[str]
) -> tuple[str, int, tuple[str, ...]]:
    """Keep exact support quotes whole in the bounded writer/reviewer passage.

    Returns ``(quote_text, retained_excerpt_chars, leftover_support_quotes)``.
    The stored research-run/1 excerpt is retained whole (it remains bounded by
    the 2000-code-point excerpt contract); missing support quotes from the
    companion are appended whole while the combined passage stays within
    ``PASSAGE_CHAR_LIMIT``. Quotes that do not fit are carried by separate
    support-only passages handled by the caller. No excerpt or support quote
    is ever trimmed: a passage or quote over the bound fails closed with
    ``passage_overflow``.
    """
    if len(excerpt) > PASSAGE_CHAR_LIMIT:
        _fail("passage_overflow", "passage.quote")
    missing = tuple(
        quote for quote in support_quotes if quote and quote not in excerpt
    )
    if not missing:
        return excerpt, len(excerpt), ()
    separator = _PASSAGE_QUOTE_SEPARATOR
    combined = excerpt
    leftover: list[str] = []
    for quote in missing:
        if len(quote) > PASSAGE_CHAR_LIMIT:
            _fail("passage_overflow", "passage.support_quote")
        candidate = combined + separator + quote
        if len(candidate) <= PASSAGE_CHAR_LIMIT:
            combined = candidate
        else:
            leftover.append(quote)
    return combined, len(excerpt), tuple(leftover)


def _validate_companion(body: Any) -> Mapping[str, Any]:
    doc = _strict_object(
        body,
        keys=_ENVELOPE_KEYS | _ENVELOPE_OPTIONAL_KEYS,
        required=_ENVELOPE_KEYS,
        optional=_ENVELOPE_OPTIONAL_KEYS,
        reason="companion_invalid",
        ref="companion.body",
    )
    if doc["schemaVersion"] != COMPANION_SCHEMA or doc["kind"] != "market_intelligence":
        _fail("companion_invalid", "companion.schemaVersion")
    if not _sha256_value(doc["researchResultDigest"]):
        _fail("companion_invalid", "companion.researchResultDigest")
    _validate_assignment(doc["assignment"])

    investigation = _strict_object(
        doc["investigation"],
        keys=_INVESTIGATION_KEYS,
        reason="companion_invalid",
        ref="companion.investigation",
    )
    if not _identifier(investigation["id"]):
        _fail("companion_invalid", "investigation.id")
    if investigation["status"] not in {"report", "stopped"}:
        _fail("companion_invalid", "investigation.status")
    if investigation["outcome"] not in _OUTCOMES:
        _fail("companion_invalid", "investigation.outcome")
    if investigation["stopReason"] is not None and investigation["stopReason"] not in _STOP_REASONS:
        _fail("companion_invalid", "investigation.stopReason")
    if not _int_value(investigation["rounds"], 0, 1000):
        _fail("companion_invalid", "investigation.rounds")
    _text_list(
        investigation["unresolvedQuestions"],
        max_items=20,
        max_len=4000,
        reason="companion_invalid",
        ref="investigation.unresolvedQuestions",
    )

    report_raw = doc["report"]
    if report_raw is None:
        report = None
    else:
        report = _strict_object(
            report_raw, keys=_REPORT_KEYS, reason="companion_invalid", ref="companion.report"
        )
        if report["outcome"] not in _OUTCOMES:
            _fail("companion_invalid", "report.outcome")
        if not isinstance(report["findings"], list) or len(report["findings"]) > 20:
            _fail("companion_invalid", "report.findings")
        for index, row in enumerate(report["findings"]):
            ref = f"report.findings[{index}]"
            item = _strict_object(
                row,
                keys=_REPORT_FINDING_KEYS | _REPORT_FINDING_OPTIONAL_KEYS,
                required=_REPORT_FINDING_KEYS,
                optional=_REPORT_FINDING_OPTIONAL_KEYS,
                reason="companion_invalid",
                ref=ref,
            )
            if not _identifier(item["findingId"]):
                _fail("companion_invalid", f"{ref}.findingId")
            _text(item["statement"], max_len=4000, reason="companion_invalid", ref=f"{ref}.statement")
            _text(item["whatChanged"], max_len=4000, reason="companion_invalid", ref=f"{ref}.whatChanged")
            _text_list(
                item["affectedSegments"],
                max_items=20,
                max_len=4000,
                reason="companion_invalid",
                ref=f"{ref}.affectedSegments",
            )
            if item["confidence"] not in _CONFIDENCES:
                _fail("companion_invalid", f"{ref}.confidence")
            _identifier_list(
                item["sourceRefs"],
                max_items=20,
                min_items=0,
                reason="companion_invalid",
                ref=f"{ref}.sourceRefs",
            )
            if "support" in item:
                _validate_support_shape(item["support"], f"{ref}.support")
        for key in (
            "whatChanged",
            "affectedSegments",
            "businessImplications",
            "counterevidence",
            "unresolvedConflicts",
            "unresolvedQuestions",
        ):
            _text_list(
                report[key],
                max_items=20,
                max_len=4000,
                reason="companion_invalid",
                ref=f"report.{key}",
            )
        _nullable_text(
            report["comparisonBaseline"],
            max_len=4000,
            reason="companion_invalid",
            ref="report.comparisonBaseline",
        )
        if report["confidence"] not in _CONFIDENCES:
            _fail("companion_invalid", "report.confidence")
        _identifier_list(
            report["sourceRefs"],
            max_items=20,
            min_items=0,
            reason="companion_invalid",
            ref="report.sourceRefs",
        )

    bindings = doc["readSources"]
    if not isinstance(bindings, list) or len(bindings) > 100:
        _fail("companion_invalid", "readSources")
    for index, row in enumerate(bindings):
        ref = f"readSources[{index}]"
        allowed = _READ_SOURCE_REQUIRED_KEYS | _READ_SOURCE_OPTIONAL_KEYS
        item = _strict_object(
            row,
            keys=allowed,
            required=_READ_SOURCE_REQUIRED_KEYS,
            optional=_READ_SOURCE_OPTIONAL_KEYS,
            reason="companion_invalid",
            ref=ref,
        )
        if not _identifier(item["ref"]):
            _fail("companion_invalid", f"{ref}.ref")
        if not _identifier(item["sourceId"]):
            _fail("companion_invalid", f"{ref}.sourceId")
        if not isinstance(item["url"], str) or len(item["url"]) > 2000:
            _fail("companion_invalid", f"{ref}.url")
        if not _sha256_value(item["contentHash"]):
            _fail("companion_invalid", f"{ref}.contentHash")
        if not _sha256_value(item["excerptDigest"]):
            _fail("companion_invalid", f"{ref}.excerptDigest")
        if "selection" in item:
            sel = _strict_object(
                item["selection"],
                keys=_SELECTION_KEYS,
                reason="companion_invalid",
                ref=f"{ref}.selection",
            )
            if sel["kind"] not in {"complete_document", "selected_passage"}:
                _fail("companion_invalid", f"{ref}.selection.kind")
            if sel["unit"] != "unicode_code_point":
                _fail("companion_invalid", f"{ref}.selection.unit")
            if not _int_value(sel["start"], 0):
                _fail("companion_invalid", f"{ref}.selection.start")
            if not _int_value(sel["end"], 1):
                _fail("companion_invalid", f"{ref}.selection.end")
            if sel["end"] <= sel["start"]:
                _fail("companion_invalid", f"{ref}.selection.end")

    # Envelope internal consistency (provider assertEnvelopeInternal).
    if investigation["status"] == "stopped":
        if investigation["outcome"] != OUTCOME_NEEDS_RESEARCH:
            _fail("outcome_invalid", "investigation.outcome")
        if investigation["stopReason"] is None:
            _fail("outcome_invalid", "investigation.stopReason")
        if report is not None:
            _fail("outcome_invalid", "report")
        if bindings:
            _fail("outcome_invalid", "readSources")
    else:
        if investigation["stopReason"] is not None:
            _fail("outcome_invalid", "investigation.stopReason")
        if report is None:
            _fail("outcome_invalid", "report")
        if report["outcome"] != investigation["outcome"]:
            _fail("outcome_invalid", "report.outcome")
        if report["unresolvedQuestions"] != investigation["unresolvedQuestions"]:
            _fail("outcome_invalid", "report.unresolvedQuestions")
        if report["outcome"] == OUTCOME_FINDINGS:
            if not report["findings"] or not report["sourceRefs"]:
                _fail("outcome_invalid", "report.findings")
            if any(not finding["sourceRefs"] for finding in report["findings"]):
                _fail("outcome_invalid", "report.findings.sourceRefs")
            # Disclosed disagreements between sources are valid with findings;
            # each unresolved conflict is carried as mandatory bounded analysis.
        if report["outcome"] == OUTCOME_NO_MATERIAL_CHANGE:
            baseline = report["comparisonBaseline"]
            if not isinstance(baseline, str) or not baseline.strip():
                _fail("outcome_invalid", "report.comparisonBaseline")
            if report["findings"]:
                _fail("no_material_change_with_findings", "report.findings")
            if report["unresolvedConflicts"] or report["unresolvedQuestions"]:
                _fail("outcome_invalid", "report.unresolvedConflicts")

    return doc


def _validate_error(body: Any) -> Mapping[str, Any]:
    doc = _strict_object(
        body,
        keys=frozenset({"schemaVersion", "error"}),
        reason="companion_invalid",
        ref="companion.body",
    )
    if doc["schemaVersion"] != ERROR_SCHEMA:
        _fail("companion_invalid", "companion.schemaVersion")
    error = _strict_object(
        doc["error"], keys=_ERROR_KEYS, reason="companion_invalid", ref="companion.error"
    )
    if not _identifier(error["code"]):
        _fail("companion_invalid", "companion.error.code")
    _nullable_text(
        error["message"], max_len=2000, reason="companion_invalid", ref="companion.error.message"
    )
    if not isinstance(error["retryable"], bool):
        _fail("companion_invalid", "companion.error.retryable")
    return doc


# -- citation binding and material building -----------------------------------


def _validate_citations(
    legacy: Mapping[str, Any], companion: Mapping[str, Any]
) -> tuple[tuple[CitationBinding, ...], dict[str, CitationBinding]]:
    sources = {row["sourceId"]: row for row in legacy["sources"]}
    legacy_gaps = list(legacy["gaps"])
    report = companion["report"]
    bindings_raw = list(companion["readSources"])

    by_ref: dict[str, Mapping[str, Any]] = {}
    source_ids_bound: set[str] = set()
    for index, binding in enumerate(bindings_raw):
        ref = binding["ref"]
        if ref in by_ref:
            _fail("citation_binding_mismatch", f"readSources[{index}].ref")
        if binding["sourceId"] in source_ids_bound:
            _fail("citation_binding_mismatch", f"readSources[{index}].sourceId")
        by_ref[ref] = binding
        source_ids_bound.add(binding["sourceId"])

    cited_refs: list[str] = []
    if report is not None:
        seen_refs: set[str] = set()
        for ref in list(report["sourceRefs"]) + [
            ref
            for finding in report["findings"]
            for ref in finding["sourceRefs"]
        ]:
            if ref not in seen_refs:
                seen_refs.add(ref)
                cited_refs.append(ref)
        for ref in cited_refs:
            if ref not in by_ref:
                _fail("citation_binding_mismatch", f"report.ref:{ref}")
        if set(by_ref) != set(cited_refs) or len(by_ref) != len(cited_refs):
            _fail("citation_binding_mismatch", "readSources")
    elif bindings_raw:
        _fail("citation_binding_mismatch", "readSources")

    validated: dict[str, CitationBinding] = {}
    for index, binding in enumerate(bindings_raw):
        ref_name = f"readSources[{index}]"
        ref = binding["ref"]
        source = sources.get(binding["sourceId"])
        if source is None:
            _fail("source_binding_mismatch", f"{ref_name}.sourceId")
        if binding["url"] != source["url"]:
            _fail("source_binding_mismatch", f"{ref_name}.url")
        if binding["contentHash"] != source["contentHash"]:
            _fail("source_binding_mismatch", f"{ref_name}.contentHash")
        excerpt = source["excerpt"]
        if not isinstance(excerpt, str) or not excerpt.strip():
            _fail("source_binding_mismatch", f"{ref_name}.excerptDigest")
        if len(excerpt) >= _EXCERPT_CHAR_LIMIT:
            _fail("source_clipped", f"{ref_name}.excerptDigest")
        for gap in legacy_gaps:
            if gap["field"] == "excerpt_truncated" and source["sourceId"] in gap["why"]:
                _fail("source_clipped", f"gap:excerpt_truncated")
        expected_digest = _text_digest(excerpt)
        if binding["excerptDigest"] != expected_digest:
            _fail("source_binding_mismatch", f"{ref_name}.excerptDigest")
        selection = binding.get("selection")
        if selection is not None:
            if binding["sourceId"] != _deepseek_source_id(binding["url"]):
                _fail("source_binding_mismatch", f"{ref_name}.sourceId")
            code_points = len(excerpt)
            start = selection["start"]
            end = selection["end"]
            if end - start != code_points or (
                selection["kind"] == "complete_document" and start != 0
            ):
                _fail("source_binding_mismatch", f"{ref_name}.selection")
            if (
                selection["kind"] == "complete_document"
                and binding["contentHash"] != expected_digest
            ):
                _fail("complete_document_hash_mismatch", f"{ref_name}.contentHash")
        citation = CitationBinding(
            ref=ref,
            passage_id=ref,
            source_id=binding["sourceId"],
            url=binding["url"],
            content_hash=binding["contentHash"],
            excerpt_digest=binding["excerptDigest"],
            excerpt=excerpt,
            quote_start=0,
            quote_end=len(excerpt),
            selection_kind=selection["kind"] if selection else "",
            selection_start=selection["start"] if selection else 0,
            selection_end=selection["end"] if selection else 0,
        )
        validated[ref] = citation
    ordered = tuple(validated[binding["ref"]] for binding in bindings_raw)
    return ordered, validated


def _build_material(
    legacy: Mapping[str, Any],
    companion: Mapping[str, Any],
    citations: tuple[CitationBinding, ...],
    by_ref: Mapping[str, CitationBinding],
    *,
    include_facts: bool,
    support_bindings: Mapping[str, tuple[FindingSupport, ...]] | None = None,
) -> ResearchMaterial:
    investigation = companion["investigation"]
    report = companion["report"]
    if report is None:
        if legacy["findings"]:
            _fail("legacy_findings_mismatch", "legacy.findings")
        findings: tuple[ResearchFinding, ...] = ()
        unresolved_questions = tuple(investigation["unresolvedQuestions"])
        unresolved_conflicts: tuple[str, ...] = ()
        counterevidence: tuple[str, ...] = ()
        implications: tuple[str, ...] = ()
        what_changed: tuple[str, ...] = ()
        affected_segments: tuple[str, ...] = ()
        baseline = None
        confidence = ""
        outcome = investigation["outcome"]
    else:
        outcome = report["outcome"]
        unresolved_questions = tuple(report["unresolvedQuestions"])
        unresolved_conflicts = tuple(report["unresolvedConflicts"])
        counterevidence = tuple(report["counterevidence"])
        implications = tuple(report["businessImplications"])
        what_changed = tuple(report["whatChanged"])
        affected_segments = tuple(report["affectedSegments"])
        baseline = report["comparisonBaseline"]
        confidence = report["confidence"]
        legacy_by_key: dict[tuple[str, tuple[str, ...]], list[Mapping[str, Any]]] = {}
        for row in legacy["findings"]:
            key = (row["statement"], tuple(sorted(row["sourceIds"])))
            legacy_by_key.setdefault(key, []).append(row)
        legacy_multiset = Counter(
            (row["statement"], tuple(sorted(row["sourceIds"])))
            for row in legacy["findings"]
        )
        report_multiset = Counter()
        built: list[ResearchFinding] = []
        for index, finding in enumerate(report["findings"]):
            ref_name = f"report.findings[{index}]"
            refs = tuple(finding["sourceRefs"])
            if not refs:
                _fail("citation_binding_mismatch", f"{ref_name}.sourceRefs")
            mapped_source_ids = tuple(by_ref[ref].source_id for ref in refs)
            expected_id = _stable_finding_id(
                statement=finding["statement"],
                what_changed=finding["whatChanged"],
                affected_segments=finding["affectedSegments"],
                confidence=finding["confidence"],
                source_ids=mapped_source_ids,
                support=(
                    finding["support"] if "support" in finding else None
                ),
            )
            if finding["findingId"] != expected_id:
                _fail("finding_id_mismatch", f"{ref_name}.findingId")
            key = (finding["statement"], tuple(sorted(mapped_source_ids)))
            report_multiset[key] += 1
            legacy_matches = legacy_by_key.get(key, [])
            if not legacy_matches:
                _fail("legacy_findings_mismatch", f"{ref_name}.statement")
            legacy_finding = legacy_matches.pop(0)
            finding_citations = tuple(by_ref[ref] for ref in dict.fromkeys(refs))
            built.append(
                ResearchFinding(
                    finding_id=finding["findingId"],
                    legacy_finding_id=legacy_finding["findingId"],
                    statement=finding["statement"],
                    what_changed=finding["whatChanged"],
                    affected_segments=tuple(finding["affectedSegments"]),
                    confidence=finding["confidence"],
                    source_refs=refs,
                    source_ids=mapped_source_ids,
                    observed_at=legacy_finding["observedAt"],
                    citations=finding_citations,
                    support=(
                        (support_bindings or {}).get(finding["findingId"], ())
                    ),
                )
            )
        if report_multiset != legacy_multiset:
            _fail("legacy_findings_mismatch", "legacy.findings")
        findings = tuple(built) if include_facts else ()
    uncertainty = unresolved_questions + unresolved_conflicts
    gaps = tuple(
        ResearchGap(field=row["field"], why=row["why"]) for row in legacy["gaps"]
    )
    return ResearchMaterial(
        outcome=outcome,
        findings=findings,
        citations=citations,
        implications=implications,
        uncertainty=uncertainty,
        unresolved_questions=unresolved_questions,
        unresolved_conflicts=unresolved_conflicts,
        counterevidence=counterevidence,
        confidence=confidence,
        comparison_baseline=baseline,
        what_changed=what_changed,
        affected_segments=affected_segments,
        gaps=gaps,
        search_demand=parse_search_demand(companion.get("searchDemand")),
    )


# -- ReportingPacketInputs construction ---------------------------------------


def _filtered_support_material(
    material: ResearchMaterial,
    supported: Sequence[ResearchFinding],
    excluded: Sequence[ExcludedFinding],
    excluded_texts: Sequence[str],
) -> ResearchMaterial:
    used_refs = {
        citation.ref
        for finding in supported
        for citation in finding.citations
    }
    citations = tuple(
        citation for citation in material.citations if citation.ref in used_refs
    )
    needles = tuple(
        sorted(
            {
                value.strip()
                for value in excluded_texts
                if isinstance(value, str) and len(value.strip()) >= 8
            }
        )
    )

    def keep(values: Sequence[str]) -> tuple[str, ...]:
        if not needles:
            return tuple(values)
        return tuple(
            value
            for value in values
            if not any(needle in value for needle in needles)
        )

    unresolved_questions = keep(material.unresolved_questions)
    unresolved_conflicts = keep(material.unresolved_conflicts)
    return ResearchMaterial(
        outcome=material.outcome,
        findings=tuple(supported),
        citations=citations,
        implications=keep(material.implications),
        uncertainty=unresolved_questions + unresolved_conflicts,
        unresolved_questions=unresolved_questions,
        unresolved_conflicts=unresolved_conflicts,
        counterevidence=keep(material.counterevidence),
        confidence=material.confidence,
        comparison_baseline=material.comparison_baseline,
        what_changed=keep(material.what_changed),
        affected_segments=keep(material.affected_segments),
        gaps=material.gaps,
        excluded_findings=tuple(excluded),
        search_demand=material.search_demand,
    )


def _build_packet_inputs(
    legacy: Mapping[str, Any],
    companion: Mapping[str, Any],
    material: ResearchMaterial,
    *,
    assignment_id: str,
    purpose: str,
    topic_identity: str,
    coverage: CoverageSnapshot | None,
    coverage_snapshot_id: str,
    context: _ActionableContext,
    tenant: str,
    site_id: str | None,
    manifest_id: str,
    explicit_target_canonical_id: str,
    explicit_target_revision: str,
    companion_digest: str,
    evidence: VerifiedProviderEvidence | None = None,
) -> tuple[ReportingPacketInputs, ResearchMaterial]:
    assignment = companion["assignment"]
    scope = Scope(tenant=tenant, site=site_id or "")
    if not scope.site:
        _fail("invalid_scope", "site_id")
    if not _identifier(tenant):
        _fail("invalid_scope", "tenant")
    if not _identifier(assignment_id):
        _fail("invalid_assignment_id", "assignment_id")
    if _blank(topic_identity):
        _fail("invalid_topic_identity", "topic_identity")
    if not _int_value(profile_id_revision := assignment["profile"]["revision"], 1):
        _fail("profile_mismatch", "assignment.profile.revision")
    profile_hash = assignment["profile"]["hash"]
    if not _sha256_value(profile_hash):
        _fail("profile_mismatch", "assignment.profile.hash")

    query = assignment["queryConstraints"]
    assignment_scope = assignment["scope"]
    market = assignment_scope["market"]
    city = query["city"]
    topics = list(query["topics"])
    languages = list(query["languages"])
    if market is not None and len(market) > 200:
        _fail("manifest_scope", "assignment.scope.market")
    if city is not None and len(city) > 200:
        _fail("manifest_scope", "assignment.queryConstraints.city")
    if not 1 <= len(languages) <= 4:
        _fail("manifest_scope", "assignment.queryConstraints.languages")
    window_from = assignment["time"]["from"]
    window_to = assignment["time"]["to"]
    if (window_from is None) != (window_to is None):
        _fail("manifest_scope", "assignment.time")
    window = None
    if window_from is not None:
        if _parse_time(window_from) is None or _parse_time(window_to) is None:
            _fail("manifest_scope", "assignment.time")
        window = {"from": window_from, "to": window_to}

    finished_at = legacy["finishedAt"]
    created_raw = context.created_raw
    expires_raw = context.expires_raw
    assessment = context.assessment
    profile_id = context.profile_id
    if _blank(manifest_id):
        manifest_id = (
            "local_evidence_snapshot_"
            + hashlib.sha256(legacy["runId"].encode("utf-8")).hexdigest()[:16]
        )
    elif not _identifier(manifest_id):
        _fail("invalid_manifest_id", "manifest_id")

    for gap in legacy["gaps"]:
        if gap["field"] in _TRUNCATION_GAPS:
            _fail("evidence_truncated", f"gap:{gap['field']}")

    if coverage is not None and not isinstance(coverage, CoverageSnapshot):
        _fail("invalid_coverage", "coverage")
    resolved_coverage_snapshot_id = coverage_snapshot_id
    if not resolved_coverage_snapshot_id and coverage is not None:
        resolved_coverage_snapshot_id = coverage.snapshot_id

    # Comparison keys are adapter-local: original provider finding ids stay on
    # material and ResearchProvenance. The coverage snapshot itself is read
    # only, never rewritten or replaced.
    comparison_keys = {
        finding.finding_id: _comparison_key_for_finding(
            finding,
            coverage=coverage,
            scope=scope,
            topic_identity=topic_identity,
            explicit_target_canonical_id=explicit_target_canonical_id,
            explicit_target_revision=explicit_target_revision,
            resolved_coverage_snapshot_id=resolved_coverage_snapshot_id,
        )
        for finding in material.findings
    }

    support_active = any(finding.support for finding in material.findings)

    # An exact trusted attestation with action ``controlling_authority`` binds
    # one Authority to one finding. No other authority action, URL, publisher
    # or cross-claim attestation may supply or share authority.
    pinned_authority: dict[str, Authority | None] = {}
    if evidence is not None:
        for finding in material.findings:
            candidates: set[Authority] = set()
            claim = next(
                (
                    item
                    for item in evidence.claims
                    if item.claim_id == finding.finding_id
                ),
                None,
            )
            if claim is not None:
                if claim.statement != finding.statement:
                    _fail(
                        "evidence_claim_mismatch",
                        f"finding:{finding.finding_id}",
                    )
                for quote in claim.quotes:
                    if (
                        quote.authority_status == "attested"
                        and quote.authority_action == CONTROLLING_AUTHORITY_ACTION
                        and quote.attestation_id is not None
                        and quote.attestor_id is not None
                    ):
                        candidates.add(
                            Authority(
                                scope=quote.attestor_id,
                                identity=quote.attestation_id,
                            )
                        )
            if len(candidates) > 1:
                _fail(
                    "ambiguous_controlling_authority",
                    f"finding:{finding.finding_id}",
                )
            pinned_authority[finding.finding_id] = (
                next(iter(candidates)) if candidates else None
            )

    support_authority: dict[str, Authority | None] = {}
    support_finding_issue: dict[str, str] = {}
    if support_active:
        for finding in material.findings:
            issuer_origins = sorted(
                {
                    _normalized_origin(row.origin)
                    for row in finding.support
                    if row.role == "issuer"
                }
            )
            if len(issuer_origins) > 1:
                support_finding_issue[finding.finding_id] = (
                    "ambiguous_controlling_authority"
                )
                support_authority[finding.finding_id] = None
                continue
            support_authority[finding.finding_id] = (
                Authority(
                    scope=issuer_origins[0],
                    identity=finding.finding_id,
                )
                if issuer_origins
                else None
            )

    finding_authority: dict[str, Authority | None] = {}
    authority_by_fact_key: dict[str, Authority] = {}
    for finding in material.findings:
        pinned = pinned_authority.get(finding.finding_id)
        support_auth = support_authority.get(finding.finding_id)
        if finding.finding_id in support_finding_issue:
            finding_authority[finding.finding_id] = None
            continue
        if pinned is not None and support_auth is not None and pinned != support_auth:
            support_finding_issue[finding.finding_id] = (
                "ambiguous_controlling_authority"
            )
            finding_authority[finding.finding_id] = None
            continue
        authority = pinned if pinned is not None else support_auth
        finding_authority[finding.finding_id] = authority
        if authority is None:
            continue
        fact_key = comparison_keys[finding.finding_id]
        previous = authority_by_fact_key.get(fact_key)
        if previous is not None and previous != authority:
            _fail("ambiguous_controlling_authority", f"fact:{fact_key}")
        authority_by_fact_key[fact_key] = authority

    support_root_for_ref = _support_root_for_ref_factory(
        material.findings, legacy["runId"]
    )

    legacy_sources = {row["sourceId"]: row for row in legacy["sources"]}
    # (eligibility, root, authority) per finding/citation before any exclusion.
    record_plans: dict[tuple[str, str], tuple[str, str, Authority | None]] = {}
    for finding in material.findings:
        support_by_ref: dict[str, list[FindingSupport]] = {}
        for row in finding.support:
            support_by_ref.setdefault(row.ref, []).append(row)
        finding_auth = finding_authority.get(finding.finding_id)
        pinned = pinned_authority.get(finding.finding_id)
        for citation in finding.citations:
            source = legacy_sources[citation.source_id]
            base_eligibility = (
                ELIGIBILITY_PRIMARY
                if source.get("sourceQuality") in _VERIFIED_PRIMARY_QUALITIES
                else ELIGIBILITY_INELIGIBLE
            )
            exact_pinned = False
            if pinned is not None and evidence is not None:
                quote = evidence.quote_for(finding.finding_id, citation.ref)
                exact_pinned = (
                    quote is not None
                    and quote.claim_id == finding.finding_id
                    and quote.ref == citation.ref
                    and quote.source_id == citation.source_id
                    and quote.url == citation.url
                    and quote.content_hash == citation.content_hash
                    and quote.quote_start == citation.quote_start
                    and quote.quote_end == citation.quote_end
                    and quote.quote == citation.excerpt
                    and quote.quote_digest == citation.excerpt_digest
                    and quote.authority_status == "attested"
                    and quote.authority_action == CONTROLLING_AUTHORITY_ACTION
                    and quote.attestation_id == pinned.identity
                    and quote.attestor_id == pinned.scope
                )
            if support_active and finding.support:
                ref_rows = support_by_ref.get(citation.ref, ())
                root = support_root_for_ref(finding, citation.ref)
                if pinned is not None:
                    if exact_pinned:
                        record_plans[(finding.finding_id, citation.ref)] = (
                            ELIGIBILITY_PRIMARY,
                            root,
                            pinned,
                        )
                    else:
                        record_plans[(finding.finding_id, citation.ref)] = (
                            ELIGIBILITY_INELIGIBLE,
                            root,
                            None,
                        )
                else:
                    eligible = any(
                        _support_row_eligible(row) for row in ref_rows
                    )
                    record_plans[(finding.finding_id, citation.ref)] = (
                        ELIGIBILITY_PRIMARY if eligible else ELIGIBILITY_INELIGIBLE,
                        root,
                        finding_auth if eligible else None,
                    )
            else:
                if pinned is not None:
                    if exact_pinned:
                        record_plans[(finding.finding_id, citation.ref)] = (
                            ELIGIBILITY_PRIMARY,
                            _UNATTESTED_PROVENANCE_ROOT,
                            pinned,
                        )
                    else:
                        record_plans[(finding.finding_id, citation.ref)] = (
                            ELIGIBILITY_INELIGIBLE,
                            _UNATTESTED_PROVENANCE_ROOT,
                            None,
                        )
                else:
                    record_plans[(finding.finding_id, citation.ref)] = (
                        base_eligibility,
                        _UNATTESTED_PROVENANCE_ROOT,
                        None,
                    )

    supported_findings: list[ResearchFinding] = []
    excluded_findings: list[ExcludedFinding] = []
    excluded_texts: list[str] = []
    if support_active:
        for finding in material.findings:
            primary = [
                plan
                for citation in finding.citations
                for plan in (record_plans[(finding.finding_id, citation.ref)],)
                if plan[0] == ELIGIBILITY_PRIMARY
            ]
            required_authority = finding_authority.get(finding.finding_id)
            issue: str | None = support_finding_issue.get(finding.finding_id)
            attribution_required = False
            attribution = ""
            if issue is not None:
                pass
            elif not finding.support:
                issue = "missing_reporting"
            elif not primary:
                issue = "missing_reporting"
            elif required_authority is not None:
                if any(authority != required_authority for _e, _r, authority in primary):
                    issue = "incorrect_authority"
            else:
                roots = {root for _e, root, _a in primary}
                if len(roots) < MIN_INDEPENDENT_ROOTS:
                    primary_refs = {
                        citation.ref
                        for citation in finding.citations
                        if record_plans[(finding.finding_id, citation.ref)][0]
                        == ELIGIBILITY_PRIMARY
                    }
                    usable_rows = [
                        row
                        for row in finding.support
                        if row.ref in primary_refs
                        and row.role in _SUPPORT_USABLE_ROLES
                        and " ".join(str(row.origin).split())
                    ]
                    if len(roots) >= 1 and usable_rows:
                        attribution = _support_attribution_text(
                            usable_rows, legacy_sources
                        )
                        if attribution:
                            attribution_required = True
                        else:
                            issue = "insufficient_independent_provenance"
                    else:
                        issue = "insufficient_independent_provenance"
            if issue is not None:
                excluded_findings.append(
                    ExcludedFinding(finding_id=finding.finding_id, issue=issue)
                )
                excluded_texts.extend((finding.statement, finding.what_changed))
                excluded_texts.extend(finding.affected_segments)
            else:
                if attribution_required:
                    finding = replace(
                        finding,
                        attribution_required=True,
                        attribution=attribution,
                    )
                supported_findings.append(finding)
        active_material = _filtered_support_material(
            material,
            supported_findings,
            excluded_findings,
            excluded_texts,
        )
    else:
        active_material = material

    facts_by_ref: dict[str, list[tuple[ResearchFinding, FactAssertion]]] = {}
    for finding in active_material.findings:
        fact = FactAssertion(
            key=comparison_keys[finding.finding_id],
            value=finding.statement,
            scope="",
            qualification="",
        )
        for citation in finding.citations:
            facts_by_ref.setdefault(citation.ref, []).append((finding, fact))

    passages: list[dict[str, Any]] = []
    provenances: dict[str, tuple[ProvenanceRecord, ...]] = {}
    used_passage_ids = {
        citation.passage_id for citation in active_material.citations
    }
    total_passage_chars = 0
    for citation in active_material.citations:
        source = legacy_sources[citation.source_id]

        def passage_row(passage_id: str, quote_text: str) -> dict[str, Any]:
            return {
                "passageId": passage_id,
                "runId": legacy["runId"],
                "sourceId": citation.source_id,
                "kind": "research",
                "url": citation.url,
                "title": source["title"],
                "publisher": source["publisher"],
                "publishedAt": source["publishedAt"],
                "fetchedAt": source["fetchedAt"],
                "contentHash": citation.content_hash,
                "language": source["language"],
                "quote": quote_text,
                "internalUseOnly": False,
            }

        support_quotes = _support_quotes_for_ref(
            active_material.findings, citation.ref
        )
        passage_quote, excerpt_chars, leftover_quotes = _compose_passage_quote(
            citation.excerpt, support_quotes
        )

        def append_passage(passage_id: str, quote_text: str) -> None:
            nonlocal total_passage_chars
            if not 1 <= len(quote_text) <= PASSAGE_CHAR_LIMIT:
                _fail("passage_overflow", f"passage:{passage_id}.quote")
            if len(passages) >= PASSAGE_COUNT_LIMIT:
                _fail("passages_total_overflow", "manifest.passages")
            total_passage_chars += len(quote_text)
            if total_passage_chars > PASSAGE_TOTAL_CHAR_LIMIT:
                _fail("passages_total_overflow", "manifest.passages")
            passages.append(passage_row(passage_id, quote_text))

        append_passage(citation.passage_id, passage_quote)
        entries = facts_by_ref.get(citation.ref, [])
        records: list[ProvenanceRecord] = []
        quote_start = min(citation.quote_start, max(0, excerpt_chars - 1))
        quote_end = min(citation.quote_end, excerpt_chars)
        for finding, fact in entries:
            eligibility, root, authority = record_plans[
                (finding.finding_id, citation.ref)
            ]
            records.append(
                ProvenanceRecord(
                    authority=authority,
                    root=root,
                    eligibility=eligibility,
                    fact=fact,
                    quote_start=quote_start,
                    quote_end=quote_end,
                )
            )
        provenances[citation.passage_id] = tuple(records)

        for extra_index, leftover in enumerate(leftover_quotes, 1):
            suffix = extra_index
            extra_id = f"{citation.passage_id}:support:{suffix}"
            if len(extra_id) > 120:
                digest = hashlib.sha256(
                    f"{citation.passage_id}:{suffix}".encode("utf-8")
                ).hexdigest()[:16]
                extra_id = f"support_{digest}"
            while extra_id in used_passage_ids:
                suffix += 1
                digest = hashlib.sha256(
                    f"{citation.passage_id}:{suffix}".encode("utf-8")
                ).hexdigest()[:12]
                extra_id = f"support_{digest}"
            used_passage_ids.add(extra_id)
            extra_entries = [
                (finding, fact)
                for finding, fact in entries
                if any(
                    row.ref == citation.ref and row.quote == leftover
                    for row in finding.support
                )
            ]
            if not extra_entries:
                continue
            append_passage(extra_id, leftover)
            extra_records: list[ProvenanceRecord] = []
            for finding, fact in extra_entries:
                eligibility, root, authority = record_plans[
                    (finding.finding_id, citation.ref)
                ]
                extra_records.append(
                    ProvenanceRecord(
                        authority=authority,
                        root=root,
                        eligibility=eligibility,
                        fact=fact,
                        quote_start=0,
                        quote_end=len(leftover),
                    )
                )
            provenances[extra_id] = tuple(extra_records)

    manifest: dict[str, Any] = {
        "schemaVersion": "manifest/1",
        "id": manifest_id,
        "hash": "",
        "tenantId": tenant,
        "siteId": site_id,
        "purpose": purpose,
        "scope": {
            "market": market,
            "city": city,
            "topics": topics,
            "languages": languages,
            "window": window,
        },
        "pins": {
            "context": {
                "tenantId": tenant,
                "siteId": site_id,
                "profileId": profile_id,
                "profileRevision": profile_id_revision,
                "profileHash": profile_hash,
            },
            "knowledge": None,
            "crawl": [],
            "research": [
                {
                    "runId": legacy["runId"],
                    "purpose": legacy["purpose"],
                    "status": legacy["status"],
                    "finishedAt": finished_at,
                    "costUsd": legacy["cost"]["costUsd"],
                }
            ],
        },
        "business": {},
        "withdrawn": [],
        "passages": passages,
        "conflicts": [],
        "gaps": [
            {"field": gap["field"], "why": gap["why"]} for gap in legacy["gaps"]
        ],
        "createdAt": created_raw,
        "expiresAt": expires_raw,
    }
    manifest["hash"] = hash_manifest(manifest)

    affected_audience = tuple(active_material.affected_segments) + tuple(
        segment
        for finding in active_material.findings
        for segment in finding.affected_segments
    )
    what_changed_summary = tuple(active_material.what_changed) + tuple(
        finding.what_changed
        for finding in active_material.findings
        if finding.what_changed
    )
    analysis = build_bounded_analysis(
        tenant_id=tenant,
        site_id=site_id or "",
        manifest_hash=manifest["hash"],
        evidence_snapshot_id=manifest_id,
        companion_digest=companion_digest,
        affected_audience=affected_audience,
        what_changed_summary=what_changed_summary,
        implications=active_material.implications,
        counterevidence=active_material.counterevidence,
        unresolved_questions=active_material.unresolved_questions,
        unresolved_conflicts=active_material.unresolved_conflicts,
        confidence=active_material.confidence,
        comparison_baseline=active_material.comparison_baseline,
    )
    analysis_problem = bounded_analysis_problem(
        analysis,
        tenant_id=tenant,
        site_id=site_id or "",
        manifest_hash=manifest["hash"],
        evidence_snapshot_id=manifest_id,
        companion_digest=companion_digest,
    )
    if analysis_problem is not None:
        raise _Fail(analysis_problem[0], analysis_problem[1])

    required_facts = tuple(
        RequiredFact(
            key=comparison_keys[finding.finding_id],
            ownership=OWNERSHIP_EXTERNAL,
            scope="",
            controlling_authority=finding_authority.get(finding.finding_id),
            attribution_required=finding.attribution_required,
            attribution=finding.attribution,
        )
        for finding in active_material.findings
    )
    if not required_facts and not support_active:
        _fail("outcome_invalid", "report.findings")

    expected = ManifestExpectation(
        manifest_id=manifest_id,
        manifest_hash=manifest["hash"],
        tenant_id=tenant,
        site_id=site_id or "",
        purpose=purpose,
        created_at=created_raw,
        expires_at=expires_raw,
        selected_run_ids=(legacy["runId"],),
    )
    request = CommissionRequest(
        scope=scope,
        reader_question=assignment["question"],
        topic_identity=topic_identity,
        required_facts=required_facts,
        coverage=coverage,
        observations=(),
        evidence_snapshot_id=manifest_id,
        coverage_snapshot_id=resolved_coverage_snapshot_id,
        as_of=assessment,
        explicit_target_canonical_id=explicit_target_canonical_id,
        explicit_target_revision=explicit_target_revision,
    )
    provenance = ProvenanceRegistry(
        manifest_hash=manifest["hash"],
        scope=scope,
        records=provenances,
        complete=True,
    )
    inputs = ReportingPacketInputs(
        assignment_id=assignment_id,
        manifest=manifest,
        expected=expected,
        request=request,
        provenance=provenance,
        companion_digest=companion_digest,
        analysis=analysis,
        findings=tuple(active_material.findings),
        search_demand=active_material.search_demand,
    )

    # Let the existing pure commissioning packet builder prove compatibility
    # and fail closed on any structural problem before returning inputs.
    packet = build_reporting_packet(
        manifest,
        expected=expected,
        request=request,
        provenance=provenance,
    )
    if packet.hold is not None:
        raise _Fail(packet.hold.reason, packet.hold.missing_refs)
    return inputs, active_material


# -- public adapter ------------------------------------------------------------


def build_research_commissioning_input(
    legacy_response: Mapping[str, Any],
    companion_response: Mapping[str, Any],
    *,
    tenant: str,
    site_id: str | None,
    run_id: str,
    profile_revision: int,
    profile_hash: str,
    assignment_id: str,
    purpose: str,
    topic_identity: str,
    coverage: CoverageSnapshot | None = None,
    coverage_snapshot_id: str = "",
    as_of: datetime | str | None = None,
    context_expiry: datetime | str | None = None,
    expected_question: str | None = None,
    expected_companion_digest: str | None = None,
    change_led: bool = True,
    explicit_target_canonical_id: str = "",
    explicit_target_revision: str = "",
    manifest_id: str = "",
    profile_id: str = "",
    evidence_attachment: Mapping[str, Any] | None = None,
    expected_evidence_attachment_digest: str | None = None,
    evidence_attestations: Mapping[str, Any] | None = None,
    expected_evidence_attestations_digest: str | None = None,
    evidence_corpus: ProviderEvidenceCorpus | None = None,
) -> ResearchCommissioningResult:
    """Bind one authenticated legacy + companion GET pair to commissioning inputs.

    All validation is local and pure. Malformed, mixed or foreign responses
    return an explicit ``hold`` result with no inputs; no exception leaks
    untrusted detail and no writer, research or network call is made. Optional
    provider evidence is accepted only with its independent attachment digest
    pin, exact verified corpus (and separate attestation digest pin whenever
    attestations are present); every ambiguity fails closed.
    """

    def hold(
        reason: str,
        refs: Sequence[str] = (),
        *,
        terminal: bool = False,
        provenance: ResearchProvenance | None = None,
        material: ResearchMaterial | None = None,
    ) -> ResearchCommissioningResult:
        return ResearchCommissioningResult(
            status=STATUS_HOLD,
            reason=reason,
            missing_refs=tuple(sorted(set(refs))),
            provenance=provenance,
            material=material,
            terminal=terminal,
            retryable=False,
        )

    try:
        if not isinstance(legacy_response, Mapping) or not isinstance(
            companion_response, Mapping
        ):
            _fail("invalid_response_pair", "provider")
        if "status" not in legacy_response or "body" not in legacy_response:
            _fail("invalid_response_pair", "legacy")
        if "status" not in companion_response or "body" not in companion_response:
            _fail("invalid_response_pair", "companion")
        legacy_status = legacy_response["status"]
        companion_status = companion_response["status"]
        if not _int_value(legacy_status, 100, 599) or not _int_value(
            companion_status, 100, 599
        ):
            _fail("invalid_response_pair", "status")

        # Trusted caller expectations: identifiers, profile and assignment pins.
        if not _identifier(tenant):
            _fail("invalid_scope", "tenant")
        if site_id is not None and not _identifier(site_id):
            _fail("invalid_scope", "site_id")
        if not _identifier(run_id):
            _fail("identity_mismatch", "run_id")
        if not _int_value(profile_revision, 1):
            _fail("profile_mismatch", "profile_revision")
        if not _sha256_value(profile_hash):
            _fail("profile_mismatch", "profile_hash")
        if not _identifier(assignment_id):
            _fail("invalid_assignment_id", "assignment_id")
        if purpose not in DELIVERABLE_KINDS:
            _fail("unsupported_purpose", "purpose")
        if _blank(topic_identity):
            _fail("invalid_topic_identity", "topic_identity")
        if expected_question is not None and _blank(expected_question):
            _fail("assignment_mismatch", "expected_question")
        if not isinstance(change_led, bool):
            _fail("invalid_assignment", "change_led")
        if not isinstance(explicit_target_canonical_id, str) or not isinstance(
            explicit_target_revision, str
        ):
            _fail("invalid_request", "explicit_target")

        if legacy_status != 200:
            _fail("legacy_unavailable", "legacy.status")
        legacy = _validate_legacy(legacy_response["body"])
        if (
            legacy["tenantId"] != tenant
            or legacy["siteId"] != site_id
            or legacy["runId"] != run_id
        ):
            _fail("identity_mismatch", "legacy.identity")
        if legacy["purpose"] != "market":
            _fail("unsupported_research_purpose", "legacy.purpose")

        # Missing companion is an explicit hold, never a fallback to legacy.
        if companion_status == 404:
            error = _validate_error(companion_response["body"])
            if error["error"]["code"] != "NOT_FOUND" or error["error"]["retryable"]:
                _fail("companion_invalid", "companion.error")
            return hold("companion_missing", ("companion",))
        if companion_status != 200:
            _fail("companion_unavailable", "companion.status")

        companion = _validate_companion(companion_response["body"])
        assignment = companion["assignment"]
        identity = assignment["identity"]
        if (
            identity["tenantId"] != tenant
            or identity["siteId"] != site_id
            or identity["runId"] != run_id
        ):
            _fail("identity_mismatch", "assignment.identity")
        if (
            identity["tenantId"] != legacy["tenantId"]
            or identity["siteId"] != legacy["siteId"]
            or identity["runId"] != legacy["runId"]
        ):
            _fail("identity_mismatch", "assignment.identity")
        profile = assignment["profile"]
        if (
            profile["revision"] != profile_revision
            or profile["hash"] != profile_hash
        ):
            _fail("profile_mismatch", "assignment.profile")
        if assignment["question"] != legacy["question"]:
            _fail("assignment_mismatch", "assignment.question")
        if expected_question is not None and " ".join(
            assignment["question"].split()
        ) != " ".join(expected_question.split()):
            _fail("assignment_mismatch", "assignment.question")
        if assignment["purpose"] != legacy["purpose"]:
            _fail("assignment_mismatch", "assignment.purpose")
        if assignment["purpose"] != "market":
            _fail("unsupported_research_purpose", "assignment.purpose")

        investigation = companion["investigation"]
        report = companion["report"]
        outcome = investigation["outcome"]
        actionable = investigation["status"] == "report" and outcome in {
            OUTCOME_FINDINGS,
            OUTCOME_NO_MATERIAL_CHANGE,
        }
        if actionable and legacy["status"] not in _ACTIONABLE_LEGACY_STATUSES:
            _fail("legacy_failed", "legacy.status")
        if outcome == OUTCOME_NO_MATERIAL_CHANGE and legacy["findings"]:
            _fail("no_material_change_with_findings", "legacy.findings")

        legacy_digest = _canonical_digest(legacy_response["body"])
        if companion["researchResultDigest"] != legacy_digest:
            _fail("legacy_digest_mismatch", "companion.researchResultDigest")
        companion_digest = _canonical_digest(companion_response["body"])

        citations, by_ref = _validate_citations(legacy, companion)
        support_bindings = _validate_finding_support_bindings(companion, by_ref)

        provenance = ResearchProvenance(
            tenant=tenant,
            site_id=site_id,
            run_id=run_id,
            profile_revision=profile_revision,
            profile_hash=profile_hash,
            legacy_digest=legacy_digest,
            companion_digest=companion_digest,
            assignment_question=assignment["question"],
            assignment_purpose=assignment["purpose"],
            investigation_id=investigation["id"],
            investigation_status=investigation["status"],
            legacy_status=legacy["status"],
            finding_ids=tuple(
                finding["findingId"]
                for finding in (report["findings"] if report is not None else [])
            ),
        )

        # Validate finding identity/citation correspondence before exposing any
        # outcome mapping; non-fact material never carries facts on a hold.
        material = _build_material(
            legacy,
            companion,
            citations,
            by_ref,
            include_facts=False,
            support_bindings=support_bindings,
        )

        # Optional provider evidence handoff verification. Missing trust pins
        # or support fail closed rather than silently dropping the attachment
        # or fabricating authority.
        verified_evidence: VerifiedProviderEvidence | None = None
        evidence_args_supplied = any(
            value is not None
            for value in (
                expected_evidence_attachment_digest,
                evidence_attestations,
                expected_evidence_attestations_digest,
                evidence_corpus,
            )
        )
        if evidence_attachment is None:
            if evidence_args_supplied:
                return hold(
                    "missing_evidence_attachment",
                    ("evidence_attachment",),
                    provenance=provenance,
                    material=material,
                )
        else:
            if expected_evidence_attachment_digest is None or _blank(
                expected_evidence_attachment_digest
            ):
                return hold(
                    "missing_evidence_attachment_digest",
                    ("expected_evidence_attachment_digest",),
                    provenance=provenance,
                    material=material,
                )
            if not isinstance(expected_evidence_attachment_digest, str) or not _sha256_value(
                expected_evidence_attachment_digest
            ):
                return hold(
                    "attachment_digest_mismatch",
                    ("expected_evidence_attachment_digest",),
                    provenance=provenance,
                    material=material,
                )
            if evidence_corpus is None:
                return hold(
                    "missing_evidence_corpus",
                    ("evidence_corpus",),
                    provenance=provenance,
                    material=material,
                )
            try:
                verified_evidence = verify_provider_evidence_attachment(
                    attachment=evidence_attachment,
                    expected_attachment_digest=expected_evidence_attachment_digest,
                    legacy_body=legacy,
                    companion_body=companion,
                    corpus=evidence_corpus,
                    attestations=evidence_attestations,
                    expected_attestations_digest=expected_evidence_attestations_digest,
                )
            except ProviderEvidenceError as exc:
                return hold(
                    exc.code,
                    exc.refs,
                    provenance=provenance,
                    material=material,
                )
            except Exception:  # noqa: BLE001 - untrusted attachment shapes fail closed
                return hold(
                    "evidence_attachment_invalid",
                    ("evidence_attachment",),
                    provenance=provenance,
                    material=material,
                )

        expected_digest: str | None = None
        if expected_companion_digest is not None:
            if not isinstance(expected_companion_digest, str):
                _fail("envelope_digest_mismatch", "expected_companion_digest")
            expected_digest = expected_companion_digest.strip() or None
            if expected_digest is not None and not _sha256_value(expected_digest):
                _fail("envelope_digest_mismatch", "expected_companion_digest")
        actionable_skip = outcome == OUTCOME_NO_MATERIAL_CHANGE and change_led
        actionable_consideration = outcome == OUTCOME_FINDINGS and actionable
        if actionable_consideration or actionable_skip:
            if expected_digest is None:
                return hold(
                    "missing_envelope_digest",
                    ("expected_companion_digest",),
                    provenance=provenance,
                    material=material,
                )
            if companion_digest != expected_digest:
                return hold(
                    "envelope_digest_mismatch",
                    ("companion",),
                    provenance=provenance,
                    material=material,
                )
        elif expected_digest is not None and companion_digest != expected_digest:
            return hold(
                "envelope_digest_mismatch",
                ("companion",),
                provenance=provenance,
                material=material,
            )

        # Both actionable outcomes share the caller context guard before a
        # terminal skip or a consideration packet can be produced.
        actionable_context: _ActionableContext | None = None
        if actionable_consideration or actionable_skip:
            actionable_context = _validate_actionable_context(
                legacy,
                profile_id=profile_id,
                context_expiry=context_expiry,
                as_of=as_of,
            )

        # needs_research / stopped is an explicit hold; citations were validated.
        if investigation["status"] == "stopped" or outcome == OUTCOME_NEEDS_RESEARCH:
            return hold(
                "needs_research",
                ("investigation.outcome",),
                provenance=provenance,
                material=material,
            )

        if outcome == OUTCOME_NO_MATERIAL_CHANGE:
            if not change_led:
                return hold(
                    "no_material_change_not_change_led",
                    ("investigation.outcome",),
                    provenance=provenance,
                    material=material,
                )
            return ResearchCommissioningResult(
                status=STATUS_SKIP,
                reason="no_material_change",
                missing_refs=(),
                inputs=None,
                provenance=provenance,
                material=material,
                disposition=DISPOSITION_SKIP,
                terminal=True,
                retryable=False,
            )

        if outcome != OUTCOME_FINDINGS:
            _fail("outcome_invalid", "investigation.outcome")

        # Consideration uses the same validated context guard; build the
        # evidence-backed inputs and re-attach facts only on success.
        if actionable_context is None:
            _fail("missing_trusted_as_of", "as_of")
        consideration_material = _build_material(
            legacy,
            companion,
            citations,
            by_ref,
            include_facts=True,
            support_bindings=support_bindings,
        )
        inputs, active_material = _build_packet_inputs(
            legacy,
            companion,
            consideration_material,
            assignment_id=assignment_id,
            purpose=purpose,
            topic_identity=topic_identity,
            coverage=coverage,
            coverage_snapshot_id=coverage_snapshot_id,
            context=actionable_context,
            tenant=tenant,
            site_id=site_id,
            manifest_id=manifest_id,
            explicit_target_canonical_id=explicit_target_canonical_id,
            explicit_target_revision=explicit_target_revision,
            companion_digest=companion_digest,
            evidence=verified_evidence,
        )
        return ResearchCommissioningResult(
            status=STATUS_CONSIDERATION,
            reason="findings_for_consideration",
            missing_refs=(),
            inputs=inputs,
            provenance=provenance,
            material=active_material,
            terminal=False,
            retryable=False,
        )
    except _Fail as exc:
        return hold(exc.reason, exc.refs)
    except Exception:  # noqa: BLE001 - untrusted response shapes fail closed
        return hold("invalid_response_pair", ("provider",))


# Backwards-friendly short alias.
research_commissioning_input = build_research_commissioning_input


__all__ = [
    "COMPANION_SCHEMA",
    "ERROR_SCHEMA",
    "LEGACY_SCHEMA",
    "OUTCOME_FINDINGS",
    "OUTCOME_NEEDS_RESEARCH",
    "OUTCOME_NO_MATERIAL_CHANGE",
    "STATUS_CONSIDERATION",
    "STATUS_HOLD",
    "STATUS_SKIP",
    "CitationBinding",
    "EDITORIAL_COMPARISON_KEY_VERSION",
    "ResearchCommissioningResult",
    "ResearchFinding",
    "ResearchGap",
    "ResearchMaterial",
    "ResearchProvenance",
    "build_research_commissioning_input",
    "editorial_comparison_key",
    "research_commissioning_input",
]
