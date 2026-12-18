"""Isolated commissioning policy over immutable structured facts.

Pure and deterministic: no keyword matching, similarity score, prose analysis,
model call or customer-specific branch. Opaque ids (tenant, site, canonical
ids, revisions, topic identities, fact keys, source/authority ids) are compared
exactly; canonical text values preserve case (MW != mW).

Evidence rules:
- External facts with a ``controlling_authority`` need one fresh pinned primary
  observation whose scoped ``Authority`` equals the required authority exactly.
- Other external facts need fresh pinned primary observations from two distinct
  provenance roots (mirror URLs or distinct source ids do not add roots).
- Own facts accept owner observations only; owner sources are invalid for external
  facts. All eligible observations need passage refs and freshness.

Unknown coverage, contradictions, stale/missing reporting, ambiguous or invalid
explicit targets and scope/tenant mismatches fail closed to ``needs_reporting``.
Explicit targets must match both canonical topic identity and pinned revision;
they are never redirected.

Input extraction still has to supply: exact tenant/site scope; canonical
topic identity; required fact keys + ownership + optional controlling Authority;
canonical coverage items across adapters/locales with exact canonical ids,
revisions, topic identities and structured facts; pinned observations with
structured facts, source kind, source id, provenance root, source URL, optional
Authority, passage refs, freshness timestamps and evidence/coverage snapshot ids;
pinned as_of; optional explicit target id + pinned revision; and canonical
values (units/currency/date normalisation is upstream — only case-preserving
Unicode/whitespace canonicalisation happens here). Authentication of the
pinned records and authority identities is part of the upstream evidence trust
boundary, not something this pure policy can prove.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

MIN_INDEPENDENT_ROOTS = 2
DISPOSITION_NEW = "new"
DISPOSITION_UPDATE = "update_existing"
DISPOSITION_SKIP = "skip"
DISPOSITION_NEEDS_REPORTING = "needs_reporting"
OWNERSHIP_EXTERNAL = "external"
OWNERSHIP_OWN = "own"
SOURCE_PRIMARY = "primary"
SOURCE_OWNER = "owner"


@dataclass(frozen=True)
class Scope:
    tenant: str
    site: str


@dataclass(frozen=True)
class Authority:
    scope: str
    identity: str


@dataclass(frozen=True)
class FactAssertion:
    key: str
    value: str
    scope: str = ""
    qualification: str = ""


@dataclass(frozen=True)
class RequiredFact:
    key: str
    ownership: str = OWNERSHIP_EXTERNAL
    scope: str = ""
    controlling_authority: Authority | None = None
    attribution_required: bool = False
    attribution: str = ""


@dataclass(frozen=True)
class CoverageItem:
    canonical_id: str
    revision: str
    topic_identity: str
    facts: tuple[FactAssertion, ...]
    aliases: tuple[str, ...] = ()
    locales: tuple[str, ...] = ()
    adapters: tuple[str, ...] = ()


DOCUMENT_SET_JUDGMENTS = frozenset(
    {"covered", "materially_new", "uncertain", "conflicting"}
)


@dataclass(frozen=True)
class DocumentSetScope:
    """Explicit supplied-document-set scope; never site-history completeness."""

    tenant: str
    site: str
    topic_identity: str
    document_set_id: str


@dataclass(frozen=True)
class DocumentSetDocumentBinding:
    document_id: str
    sha256: str


@dataclass(frozen=True)
class DocumentSetJudgment:
    fact_key: str
    document_id: str
    document_sha256: str
    judgment: str
    reason: str
    prior_excerpts: tuple[str, ...] = ()
    actionable_difference: str = ""


@dataclass(frozen=True)
class DocumentSetAssessment:
    """Explicitly bound scoped assessment of required facts vs supplied documents."""

    scope: DocumentSetScope
    input_digest: str
    coverage_snapshot_id: str
    coverage_snapshot_revision: str
    prior_documents: tuple[DocumentSetDocumentBinding, ...]
    judgments: tuple[DocumentSetJudgment, ...]
    exhaustive: bool = False


@dataclass(frozen=True)
class CoverageSnapshot:
    snapshot_id: str
    revision: str
    scope: Scope
    items: tuple[CoverageItem, ...]
    complete: bool = False
    document_set_assessment: DocumentSetAssessment | None = None


@dataclass(frozen=True)
class ReportingObservation:
    observation_id: str
    scope: Scope
    fact: FactAssertion
    source_kind: str
    source_id: str
    passage_refs: tuple[str, ...]
    observed_at: datetime
    fresh_until: datetime
    evidence_snapshot_id: str
    coverage_snapshot_id: str
    provenance_root: str = ""
    source_url: str = ""
    authority: Authority | None = None


@dataclass(frozen=True)
class CommissionRequest:
    scope: Scope
    reader_question: str
    topic_identity: str
    required_facts: tuple[RequiredFact, ...]
    coverage: CoverageSnapshot | None
    observations: tuple[ReportingObservation, ...]
    evidence_snapshot_id: str
    coverage_snapshot_id: str
    as_of: datetime
    explicit_target_canonical_id: str = ""
    explicit_target_revision: str = ""


@dataclass(frozen=True)
class UpdateTarget:
    canonical_id: str
    revision: str


@dataclass(frozen=True)
class CommissionDecision:
    disposition: str
    reason: str
    missing_refs: tuple[str, ...]
    input_digest: str
    target: UpdateTarget | None = None

    @property
    def target_id(self) -> str:
        return self.target.canonical_id if self.target else ""

    @property
    def target_revision(self) -> str:
        return self.target.revision if self.target else ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "disposition": self.disposition,
            "reason": self.reason,
            "missing_refs": list(self.missing_refs),
            "input_digest": self.input_digest,
            "target": (
                {"canonical_id": self.target.canonical_id, "revision": self.target.revision}
                if self.target
                else None
            ),
        }


def _blank(value: Any) -> bool:
    return not isinstance(value, str) or not value.strip()


def _text(value: Any) -> str:
    """Canonical value text: NFKC + whitespace collapse, case preserved."""
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split())


def _fact(fact: FactAssertion) -> tuple[str, str, str, str]:
    # Key and scope are exact opaque ids; values/qualifications preserve case.
    return fact.key, _text(fact.value), fact.scope, _text(fact.qualification)


def _valid_authority(authority: Authority | None) -> bool:
    return authority is None or (
        not _blank(authority.scope) and not _blank(authority.identity)
    )


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _canonical(value: Any) -> Any:
    if isinstance(value, Enum):
        return _canonical(value.value)
    if isinstance(value, datetime):
        return _aware(value).isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        encoded: dict[str, Any] = {}
        for field in fields(value):
            item = getattr(value, field.name)
            # Preserve pre-existing digests when the optional document-set
            # assessment binding or attribution fields are absent/default.
            if field.name == "document_set_assessment" and item is None:
                continue
            if isinstance(value, RequiredFact) and field.name in {
                "attribution_required",
                "attribution",
            }:
                if item in (False, ""):
                    continue
            encoded[field.name] = _canonical(item)
        return encoded
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _canonical(value[key]) for key in sorted(value)}
    return value


def input_digest(request: CommissionRequest) -> str:
    encoded = json.dumps(
        _canonical(request), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _fail(digest: str, reason: str, refs: tuple[str, ...] = ()) -> CommissionDecision:
    return CommissionDecision(
        DISPOSITION_NEEDS_REPORTING,
        reason,
        tuple(sorted(set(refs))),
        digest,
    )


def _fresh(observation: ReportingObservation, as_of: datetime) -> bool:
    return _aware(observation.observed_at) <= _aware(as_of) < _aware(observation.fresh_until)


def _scope_reason(left: Scope, right: Scope) -> str:
    return "cross_tenant_input" if left.tenant != right.tenant else "scope_mismatch"


@dataclass(frozen=True)
class _Coverage:
    canonical_id: str
    revision: str
    topic_identity: str
    facts: tuple[tuple[str, str, str, str], ...]


_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")


def _document_set_assessment_problem(
    request: CommissionRequest,
    coverage: CoverageSnapshot,
    required: dict[str, RequiredFact],
) -> tuple[str, tuple[str, ...]] | None:
    """Validate an explicitly bound supplied-document-set assessment.

    This authorizes only the bounded document-set coverage gate; it never sets
    or implies site-history completeness. Every required fact must have one
    judgment per supplied document, with scoped identity, exact input digest,
    snapshot/revision binding, and required verified-evidence fields.
    """
    assessment = coverage.document_set_assessment
    if not isinstance(assessment, DocumentSetAssessment):
        return "unknown_coverage", ("coverage.complete",)
    scope = assessment.scope
    if not isinstance(scope, DocumentSetScope):
        return "document_set_assessment_mismatch", ("document_set.scope",)
    scope_refs: list[str] = []
    if not isinstance(scope.tenant, str) or not scope.tenant.strip() or scope.tenant != request.scope.tenant:
        scope_refs.append("document_set.scope.tenant")
    if not isinstance(scope.site, str) or not scope.site.strip() or scope.site != request.scope.site:
        scope_refs.append("document_set.scope.site")
    if not isinstance(scope.topic_identity, str) or not scope.topic_identity.strip() or scope.topic_identity != request.topic_identity:
        scope_refs.append("document_set.scope.topic_identity")
    if not isinstance(scope.document_set_id, str) or not scope.document_set_id.strip():
        scope_refs.append("document_set.scope.document_set_id")
    if scope_refs:
        return "document_set_assessment_mismatch", tuple(sorted(scope_refs))
    if not isinstance(assessment.input_digest, str) or not _SHA256.match(assessment.input_digest):
        return "document_set_assessment_mismatch", ("document_set.input_digest",)
    if (
        assessment.coverage_snapshot_id != coverage.snapshot_id
        or assessment.coverage_snapshot_revision != coverage.revision
    ):
        return "document_set_assessment_mismatch", (
            "document_set.coverage_snapshot_id",
            "document_set.coverage_snapshot_revision",
        )
    if assessment.exhaustive is not True:
        return "document_set_assessment_incomplete", ("document_set.exhaustive",)

    documents = assessment.prior_documents
    if not isinstance(documents, tuple) or not documents:
        return "document_set_assessment_incomplete", ("document_set.prior_documents",)
    docs_by_id: dict[str, str] = {}
    for index, document in enumerate(documents):
        if not isinstance(document, DocumentSetDocumentBinding):
            return "document_set_assessment_mismatch", (f"document_set.prior_documents[{index}]",)
        if (
            not isinstance(document.document_id, str)
            or not document.document_id.strip()
            or not isinstance(document.sha256, str)
            or not _SHA256.match(document.sha256)
        ):
            return "document_set_assessment_mismatch", (f"document_set.prior_documents[{index}]",)
        if document.document_id in docs_by_id:
            return "document_set_assessment_mismatch", (f"document_set.prior_documents[{index}]",)
        docs_by_id[document.document_id] = document.sha256

    required_keys = set(required)
    expected_pairs = {
        (fact_key, document_id, sha)
        for fact_key in required_keys
        for document_id, sha in docs_by_id.items()
    }
    judgments = assessment.judgments
    if not isinstance(judgments, tuple):
        return "document_set_assessment_mismatch", ("document_set.judgments",)
    seen_pairs: set[tuple[str, str, str]] = set()
    inconclusive: set[str] = set()
    for index, judgment in enumerate(judgments):
        ref = f"document_set.judgments[{index}]"
        if not isinstance(judgment, DocumentSetJudgment):
            return "document_set_assessment_mismatch", (ref,)
        if (
            not isinstance(judgment.fact_key, str)
            or judgment.fact_key not in required_keys
            or judgment.judgment not in DOCUMENT_SET_JUDGMENTS
            or not isinstance(judgment.document_id, str)
            or judgment.document_id not in docs_by_id
            or judgment.document_sha256 != docs_by_id.get(judgment.document_id)
            or not isinstance(judgment.reason, str)
            or not judgment.reason.strip()
        ):
            return "document_set_assessment_mismatch", (f"{ref}",)
        pair = (judgment.fact_key, judgment.document_id, judgment.document_sha256)
        if pair in seen_pairs:
            return "document_set_assessment_mismatch", (f"{ref}",)
        seen_pairs.add(pair)
        excerpts = judgment.prior_excerpts
        if not isinstance(excerpts, tuple) or any(
            not isinstance(item, str) or not item.strip() for item in excerpts
        ):
            return "document_set_assessment_mismatch", (f"{ref}.prior_excerpts",)
        if judgment.judgment in {"covered", "conflicting"} and not excerpts:
            return "document_set_assessment_mismatch", (f"{ref}.prior_excerpts",)
        if not isinstance(judgment.actionable_difference, str):
            return "document_set_assessment_mismatch", (f"{ref}.actionable_difference",)
        if judgment.judgment == "materially_new":
            if not judgment.actionable_difference.strip():
                return "document_set_assessment_mismatch", (f"{ref}.actionable_difference",)
        elif judgment.actionable_difference.strip():
            return "document_set_assessment_mismatch", (f"{ref}.actionable_difference",)
        if judgment.judgment in {"uncertain", "conflicting"}:
            inconclusive.add(f"fact:{judgment.fact_key}")
    if seen_pairs != expected_pairs:
        return "document_set_assessment_incomplete", ("document_set.judgments",)
    if inconclusive:
        return "document_set_assessment_inconclusive", tuple(sorted(inconclusive))
    return None


def decide_commission(request: CommissionRequest) -> CommissionDecision:
    digest = input_digest(request)
    scope = request.scope
    if _blank(scope.tenant) or _blank(scope.site):
        refs = tuple(
            ref
            for ref, value in (("scope.tenant", scope.tenant), ("scope.site", scope.site))
            if _blank(value)
        )
        return _fail(digest, "invalid_scope", refs)

    coverage = request.coverage
    if coverage is not None:
        if _blank(coverage.scope.tenant) or _blank(coverage.scope.site):
            return _fail(digest, "invalid_scope", ("coverage.scope",))
        if coverage.scope != scope:
            return _fail(digest, _scope_reason(coverage.scope, scope), ("coverage.scope",))

    seen_observation_ids: set[str] = set()
    root_by_source: dict[str, str] = {}
    for index, observation in enumerate(request.observations):
        if _blank(observation.observation_id):
            return _fail(digest, "invalid_identity", (f"observation[{index}].observation_id",))
        oid = observation.observation_id
        if _blank(observation.scope.tenant) or _blank(observation.scope.site):
            return _fail(digest, "invalid_scope", (f"observation:{oid}.scope",))
        if observation.scope != scope:
            return _fail(
                digest, _scope_reason(observation.scope, scope), (f"observation:{oid}.scope",)
            )
        if _blank(observation.source_id):
            return _fail(digest, "missing_source_identity", (f"observation:{oid}.source_id",))
        if _blank(observation.provenance_root):
            return _fail(
                digest,
                "missing_provenance_root",
                (f"observation:{oid}.provenance_root",),
            )
        if (
            _blank(observation.fact.key)
            or _blank(observation.fact.value)
            or (observation.fact.scope != "" and _blank(observation.fact.scope))
        ):
            return _fail(digest, "invalid_fact", (f"observation:{oid}.fact",))
        if not _valid_authority(observation.authority):
            return _fail(digest, "invalid_authority", (f"observation:{oid}.authority",))
        if not observation.passage_refs or any(
            _blank(ref) for ref in observation.passage_refs
        ):
            return _fail(digest, "missing_passage_refs", (f"observation:{oid}",))
        if oid in seen_observation_ids:
            return _fail(digest, "duplicate_observation_id", (oid,))
        seen_observation_ids.add(oid)
        previous_root = root_by_source.get(observation.source_id)
        if previous_root is not None and previous_root != observation.provenance_root:
            return _fail(
                digest,
                "inconsistent_provenance_root",
                (f"source:{observation.source_id}",),
            )
        root_by_source[observation.source_id] = observation.provenance_root

    if coverage is None:
        return _fail(digest, "unknown_coverage", ("coverage",))
    if not coverage.complete and not isinstance(
        coverage.document_set_assessment, DocumentSetAssessment
    ):
        return _fail(digest, "unknown_coverage", ("coverage.complete",))
    if (
        _blank(coverage.snapshot_id)
        or _blank(coverage.revision)
        or _blank(request.evidence_snapshot_id)
        or _blank(request.coverage_snapshot_id)
    ):
        refs = tuple(
            ref
            for ref, value in (
                ("coverage.snapshot_id", coverage.snapshot_id),
                ("coverage.revision", coverage.revision),
                ("evidence_snapshot_id", request.evidence_snapshot_id),
                ("coverage_snapshot_id", request.coverage_snapshot_id),
            )
            if _blank(value)
        )
        return _fail(digest, "unknown_coverage", refs)
    if coverage.snapshot_id != request.coverage_snapshot_id:
        return _fail(digest, "snapshot_mismatch", ("coverage_snapshot_id",))
    mismatched = tuple(
        f"observation:{o.observation_id}.snapshot"
        for o in request.observations
        if o.evidence_snapshot_id != request.evidence_snapshot_id
        or o.coverage_snapshot_id != request.coverage_snapshot_id
    )
    if mismatched:
        return _fail(digest, "snapshot_mismatch", mismatched)

    if _blank(request.reader_question) or _blank(request.topic_identity):
        refs = tuple(
            ref
            for ref, value in (
                ("reader_question", request.reader_question),
                ("topic_identity", request.topic_identity),
            )
            if _blank(value)
        )
        return _fail(digest, "missing_topic_identity", refs)
    if not request.required_facts:
        return _fail(digest, "missing_required_facts", ("required_facts",))

    required: dict[str, RequiredFact] = {}
    for required_index, req in enumerate(request.required_facts):
        if _blank(req.key):
            return _fail(
                digest, "invalid_identity", (f"required_facts[{required_index}].key",)
            )
        if req.ownership not in {OWNERSHIP_EXTERNAL, OWNERSHIP_OWN}:
            return _fail(digest, "invalid_required_fact_ownership", (f"fact:{req.key}",))
        if req.scope != "" and _blank(req.scope):
            return _fail(digest, "invalid_scope", (f"fact:{req.key}",))
        if not _valid_authority(req.controlling_authority):
            return _fail(digest, "invalid_authority", (f"fact:{req.key}",))
        if type(req.attribution_required) is not bool:
            return _fail(digest, "invalid_attribution", (f"fact:{req.key}",))
        if not isinstance(req.attribution, str):
            return _fail(digest, "invalid_attribution", (f"fact:{req.key}",))
        if req.attribution_required:
            if (
                req.ownership != OWNERSHIP_EXTERNAL
                or req.controlling_authority is not None
                or _blank(req.attribution)
            ):
                return _fail(digest, "invalid_attribution", (f"fact:{req.key}",))
        elif req.attribution != "":
            return _fail(digest, "invalid_attribution", (f"fact:{req.key}",))
        old = required.get(req.key)
        if old is not None and old != req:
            return _fail(digest, "contradictory_requirements", (f"fact:{req.key}",))
        required[req.key] = req

    if not coverage.complete:
        problem = _document_set_assessment_problem(request, coverage, required)
        if problem is not None:
            reason, refs = problem
            return _fail(digest, reason, refs)

    items: dict[str, _Coverage] = {}
    for row in coverage.items:
        if (
            _blank(row.canonical_id)
            or _blank(row.revision)
            or _blank(row.topic_identity)
        ):
            return _fail(digest, "invalid_identity", ("coverage.item",))
        for fact in row.facts:
            if (
                _blank(fact.key)
                or _blank(fact.value)
                or (fact.scope != "" and _blank(fact.scope))
            ):
                return _fail(digest, "invalid_fact", (f"coverage:{row.canonical_id}",))
        entry = _Coverage(
            row.canonical_id,
            row.revision,
            row.topic_identity,
            tuple(sorted(_fact(f) for f in row.facts)),
        )
        previous = items.get(row.canonical_id)
        if previous is not None and previous != entry:
            return _fail(digest, "contradictory_coverage", (f"coverage:{row.canonical_id}",))
        items[row.canonical_id] = entry

    target: _Coverage | None = None
    if request.explicit_target_canonical_id:
        target = items.get(request.explicit_target_canonical_id)
        if target is None:
            return _fail(digest, "unknown_target", (request.explicit_target_canonical_id,))
        if target.topic_identity != request.topic_identity:
            return _fail(digest, "target_topic_mismatch", (f"target:{target.canonical_id}",))
        if not request.explicit_target_revision or target.revision != request.explicit_target_revision:
            return _fail(digest, "target_revision_mismatch", (f"target:{target.canonical_id}",))
    elif request.explicit_target_revision:
        return _fail(digest, "unknown_target", ("explicit_target_revision",))
    else:
        matches = [item for item in items.values() if item.topic_identity == request.topic_identity]
        if len(matches) > 1:
            return _fail(
                digest,
                "ambiguous_target",
                tuple(f"coverage:{m.canonical_id}" for m in matches),
            )
        target = matches[0] if matches else None

    target_facts: dict[str, list[tuple[str, str, str, str]]] = {}
    if target is not None:
        for fact in target.facts:
            target_facts.setdefault(fact[0], []).append(fact)
        conflicts = [key for key, rows in target_facts.items() if len(set(rows)) > 1]
        if conflicts:
            return _fail(digest, "contradictory_coverage", tuple(f"fact:{k}" for k in conflicts))

    obs_by_key: dict[str, list[ReportingObservation]] = {}
    for observation in request.observations:
        obs_by_key.setdefault(observation.fact.key, []).append(observation)

    issues: list[tuple[int, str, tuple[str, ...]]] = []
    authoritative: dict[str, tuple[str, str, str, str]] = {}
    for key in sorted(required):
        req = required[key]
        observations = obs_by_key.get(key, [])
        if not observations:
            issues.append((10, "missing_reporting", (f"fact:{key}",)))
            continue
        stale = tuple(
            f"observation:{o.observation_id}"
            for o in observations
            if not _fresh(o, request.as_of)
        )
        if stale:
            issues.append((20, "stale_reporting", stale))
            continue
        expected_kind = SOURCE_PRIMARY if req.ownership == OWNERSHIP_EXTERNAL else SOURCE_OWNER
        ineligible = tuple(
            f"observation:{o.observation_id}"
            for o in observations
            if o.source_kind != expected_kind
        )
        if ineligible:
            issues.append((30, "ineligible_source", ineligible))
            continue
        wrong_scope = tuple(
            f"observation:{o.observation_id}"
            for o in observations
            if o.fact.scope != req.scope
        )
        if wrong_scope:
            issues.append((34, "fact_scope_mismatch", wrong_scope))
            continue
        if req.ownership == OWNERSHIP_EXTERNAL and req.controlling_authority is not None:
            wrong_authority = tuple(
                f"observation:{o.observation_id}"
                for o in observations
                if o.authority != req.controlling_authority
            )
            if wrong_authority:
                issues.append((35, "incorrect_authority", wrong_authority))
                continue
        facts = {_fact(o.fact) for o in observations}
        if len(facts) > 1:
            issues.append(
                (
                    50,
                    "contradictory_reporting",
                    tuple(sorted(f"observation:{o.observation_id}" for o in observations)),
                )
            )
            continue
        if req.ownership == OWNERSHIP_EXTERNAL and req.controlling_authority is None:
            roots = {o.provenance_root for o in observations}
            minimum_roots = 1 if req.attribution_required else MIN_INDEPENDENT_ROOTS
            if len(roots) < minimum_roots:
                issues.append((60, "insufficient_independent_provenance", (f"fact:{key}",)))
                continue
        authoritative[key] = next(iter(facts))

    if issues:
        issues.sort(key=lambda row: (row[0], row[1], row[2]))
        refs = tuple(ref for _priority, _reason, refs in issues for ref in refs)
        return _fail(digest, issues[0][1], refs)

    if target is None:
        return CommissionDecision(DISPOSITION_NEW, "new_topic_uncovered", (), digest)

    missing = [key for key in sorted(required) if not target_facts.get(key)]
    changed = [
        key
        for key in sorted(required)
        if target_facts.get(key) and target_facts[key][0] != authoritative[key]
    ]
    if missing or changed:
        reason = "update_existing_missing_facts" if missing else "update_existing_fact_differs"
        refs = tuple(f"fact:{key}" for key in sorted(missing + changed))
        return CommissionDecision(
            DISPOSITION_UPDATE,
            reason,
            refs,
            digest,
            UpdateTarget(target.canonical_id, target.revision),
        )
    return CommissionDecision(DISPOSITION_SKIP, "skip_coverage_current", (), digest)


decide = decide_commission

__all__ = [
    "CommissionDecision",
    "CommissionRequest",
    "Authority",
    "CoverageItem",
    "CoverageSnapshot",
    "DOCUMENT_SET_JUDGMENTS",
    "DocumentSetAssessment",
    "DocumentSetDocumentBinding",
    "DocumentSetJudgment",
    "DocumentSetScope",
    "FactAssertion",
    "MIN_INDEPENDENT_ROOTS",
    "OWNERSHIP_EXTERNAL",
    "OWNERSHIP_OWN",
    "ReportingObservation",
    "RequiredFact",
    "Scope",
    "SOURCE_OWNER",
    "SOURCE_PRIMARY",
    "UpdateTarget",
    "decide",
    "decide_commission",
    "input_digest",
]
