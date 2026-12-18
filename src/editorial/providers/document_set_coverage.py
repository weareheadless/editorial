"""Bounded supplied-document-set coverage assessment for commissioning.

This module is an opt-in, isolated provider over an explicitly supplied
document set. It is not imported by the production HTTP service, scheduler or
pipeline. It exists so a host or isolated evaluation may compare every required
commissioning finding against every supplied prior document body with one
bounded checker call, without claiming site-history completeness.

The assessment is pure except for the caller-injected single transport:

- the request carries an explicit separate document-set scope (tenant, site,
  topic and document-set id), exact required findings and the exact supplied
  prior document bodies with their SHA-256 identities, under one exact input
  digest;
- the transport receives that exact typed request; routing/checker metadata
  and completion are checked against the caller's trusted pin;
- the response is parsed strictly and exhaustively: exactly one judgment for
  every ``(required finding, prior document)`` pair, with judgment in
  ``covered``, ``materially_new``, ``uncertain`` or ``conflicting``;
- every supplied prior excerpt is deterministically verified as a literal
  substring of that exact supplied prior document body (after the repository's
  whitespace/typographic normalisation), never trusted from model prose;
- only a complete, exhaustive response can be bound into a
  ``CoverageSnapshot`` through :func:`bind_document_set_coverage`. The binding
  keeps ``complete=False`` (it is never site-history completeness) and carries
  the exact scope, input digest, document hashes and structured judgments.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import replace
from typing import Any, Callable, Mapping, Sequence

from . import extraction as _extraction
from .commission import (
    DOCUMENT_SET_JUDGMENTS,
    CoverageSnapshot,
    DocumentSetAssessment,
    DocumentSetDocumentBinding,
    DocumentSetJudgment,
    DocumentSetScope,
    FactAssertion,
    Scope,
)
from .extraction import ExtractionError
from .verify import normalize as normalize_text

REQUEST_VERSION = "document-set-coverage/1"
RESULT_VERSION = "document-set-coverage-result/1"
SCOPE_KIND = "supplied_document_set"

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_REQUEST_KEYS = frozenset(
    {"version", "digest", "scope", "required_findings", "prior_documents"}
)
_SCOPE_KEYS = frozenset(
    {"kind", "tenant_id", "site_id", "topic_identity", "document_set_id"}
)
_FINDING_KEYS = frozenset({"id", "statement"})
_DOCUMENT_KEYS = frozenset({"id", "canonical_id", "revision", "sha256", "text"})
_RESPONSE_KEYS = frozenset({"version", "digest", "assessments"})
_ASSESSMENT_KEYS = frozenset(
    {
        "finding_id",
        "document_id",
        "judgment",
        "reason",
        "prior_excerpts",
        "actionable_difference",
    }
)
_RESULT_KEYS = frozenset(
    {
        "version",
        "request_version",
        "digest",
        "scope",
        "identity",
        "complete",
        "blockers",
        "assessments",
    }
)

SYSTEM_PROMPT = """You are the supplied-document coverage checker for editorial commissioning.
The user message is one exact document-set-coverage/1 request JSON object. Use only that JSON request; do not use prior conversation, outside knowledge, or any article draft.

Assess every required finding against every supplied prior document body exhaustively. Return exactly one assessment for every (finding_id, document_id) pair and no others.

Judgment values:
- covered: the prior document states the same fact, change or action as the required finding (a paraphrase is covered). Include at least one exact literal excerpt from that prior document proving it.
- materially_new: the prior document does not cover the finding and the finding states an actionable difference. Give a concise actionable_difference explaining what changes for the reader/decision. prior_excerpts may be empty.
- uncertain: the supplied document does not let you decide whether it covers the finding. Do not guess.
- conflicting: the prior document states something that conflicts with the finding. Include at least one exact literal excerpt from that prior document showing the conflict.

Every prior_excerpts item must be copied literally from that document's text (whitespace may be normalized); never invent or paraphrase an excerpt. reason is required for every assessment. actionable_difference must be nonblank only for materially_new and empty otherwise.

Return only one JSON object with exactly these keys:
{"version":"document-set-coverage/1","digest":"...","assessments":[{"finding_id":"...","document_id":"...","judgment":"covered|materially_new|uncertain|conflicting","reason":"...","prior_excerpts":["..."],"actionable_difference":""}]}"""


class DocumentSetCoverageError(ExtractionError):
    """Request, response, transport or binding violated the bounded protocol."""


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _text_sha256(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _nonblank(value: Any, path: str, label: str, *, max_len: int = 2000) -> str:
    if type(value) is not str:
        raise DocumentSetCoverageError("wrong_type", f"{label} must be a string", path)
    if not value.strip() or len(value) > max_len:
        raise DocumentSetCoverageError("invalid_text", f"{label} is blank or too long", path)
    return value


def _exact(
    value: Any, keys: frozenset[str], path: str, label: str
) -> dict[str, Any]:
    if type(value) is not dict:
        raise DocumentSetCoverageError("wrong_type", f"{label} must be an object", path)
    actual = set(value)
    if actual - keys:
        raise DocumentSetCoverageError("extra_key", f"{label} has unexpected keys", path)
    if keys - actual:
        raise DocumentSetCoverageError("missing_key", f"{label} is missing keys", path)
    return value


def _identifier(value: Any, path: str, label: str) -> str:
    if (
        type(value) is not str
        or not 1 <= len(value) <= 500
        or not value.strip()
        or any(ch.isspace() for ch in value)
    ):
        raise DocumentSetCoverageError("invalid_identifier", f"{label} is invalid", path)
    return value


def _load_json(raw: Any) -> Any:
    if type(raw) is not str:
        raise DocumentSetCoverageError("wrong_type", "raw response must be a string")
    if not raw.strip():
        raise DocumentSetCoverageError("malformed_json", "raw response is empty")

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise DocumentSetCoverageError(
                    "duplicate_key", "response contains a duplicate key"
                )
            result[key] = item
        return result

    try:
        return json.loads(raw, object_pairs_hook=no_duplicates)
    except DocumentSetCoverageError:
        raise
    except json.JSONDecodeError:
        raise DocumentSetCoverageError(
            "malformed_json", "raw response is not valid complete JSON"
        ) from None


def _validate_scope(raw: Any) -> dict[str, str]:
    _exact(raw, _SCOPE_KEYS, "/request/scope", "scope")
    if raw["kind"] != SCOPE_KIND:
        raise DocumentSetCoverageError(
            "invalid_scope", "scope.kind must be supplied_document_set", "/request/scope"
        )
    return {
        "kind": SCOPE_KIND,
        "tenant_id": _identifier(raw["tenant_id"], "/request/scope", "scope.tenant_id"),
        "site_id": _identifier(raw["site_id"], "/request/scope", "scope.site_id"),
        "topic_identity": _nonblank(
            raw["topic_identity"], "/request/scope", "scope.topic_identity"
        ),
        "document_set_id": _nonblank(
            raw["document_set_id"], "/request/scope", "scope.document_set_id"
        ),
    }


def _validate_required_findings(raw: Any) -> list[dict[str, str]]:
    if type(raw) is not list or not raw:
        raise DocumentSetCoverageError(
            "invalid_request",
            "required_findings must be a nonempty list",
            "/request/required_findings",
        )
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        path = f"/request/required_findings[{index}]"
        _exact(item, _FINDING_KEYS, path, "required finding")
        identifier = _nonblank(item["id"], path, "required finding.id")
        statement = _nonblank(item["statement"], path, "required finding.statement", max_len=4000)
        if identifier in seen:
            raise DocumentSetCoverageError(
                "duplicate_finding", "required finding id is duplicated", path
            )
        seen.add(identifier)
        result.append({"id": identifier, "statement": statement})
    return sorted(result, key=lambda row: row["id"])


def _validate_prior_documents(raw: Any) -> list[dict[str, str]]:
    if type(raw) is not list or not raw:
        raise DocumentSetCoverageError(
            "invalid_request",
            "prior_documents must be a nonempty list",
            "/request/prior_documents",
        )
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        path = f"/request/prior_documents[{index}]"
        _exact(item, _DOCUMENT_KEYS, path, "prior document")
        identifier = _nonblank(item["id"], path, "prior document.id")
        canonical_id = _nonblank(item["canonical_id"], path, "prior document.canonical_id")
        revision = _nonblank(item["revision"], path, "prior document.revision")
        sha256 = _nonblank(item["sha256"], path, "prior document.sha256")
        if not _SHA256.match(sha256):
            raise DocumentSetCoverageError(
                "invalid_document_hash", "prior document.sha256 is invalid", path
            )
        text = item["text"]
        if type(text) is not str or not text.strip():
            raise DocumentSetCoverageError(
                "invalid_document_text", "prior document text is empty", path
            )
        if _text_sha256(text) != sha256:
            raise DocumentSetCoverageError(
                "document_hash_mismatch",
                "prior document.sha256 does not match exact text",
                path,
            )
        if identifier in seen:
            raise DocumentSetCoverageError(
                "duplicate_document", "prior document id is duplicated", path
            )
        seen.add(identifier)
        result.append(
            {
                "id": identifier,
                "canonical_id": canonical_id,
                "revision": revision,
                "sha256": sha256,
                "text": text,
            }
        )
    return sorted(result, key=lambda row: row["id"])


def _request_digest(payload: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()


def build_document_set_coverage_request(
    *,
    tenant_id: str,
    site_id: str,
    topic_identity: str,
    document_set_id: str,
    required_findings: Sequence[Mapping[str, Any]],
    prior_documents: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build one exact generic supplied-document coverage request."""
    scope = _validate_scope(
        {
            "kind": SCOPE_KIND,
            "tenant_id": tenant_id,
            "site_id": site_id,
            "topic_identity": topic_identity,
            "document_set_id": document_set_id,
        }
    )
    findings = _validate_required_findings(list(required_findings))
    documents = _validate_prior_documents(list(prior_documents))
    payload = {
        "version": REQUEST_VERSION,
        "scope": scope,
        "required_findings": findings,
        "prior_documents": documents,
    }
    return {"version": REQUEST_VERSION, "digest": _request_digest(payload), **payload}


def validate_document_set_coverage_request(request: Any) -> dict[str, Any]:
    _exact(request, _REQUEST_KEYS, "/request", "request")
    if request["version"] != REQUEST_VERSION:
        raise DocumentSetCoverageError(
            "invalid_version", "request version is not supported", "/request"
        )
    digest = _nonblank(request["digest"], "/request", "request.digest")
    scope = _validate_scope(request["scope"])
    findings = _validate_required_findings(request["required_findings"])
    documents = _validate_prior_documents(request["prior_documents"])
    payload = {
        "version": REQUEST_VERSION,
        "scope": scope,
        "required_findings": findings,
        "prior_documents": documents,
    }
    if _request_digest(payload) != digest:
        raise DocumentSetCoverageError(
            "stale_digest", "request digest does not match exact inputs", "/request/digest"
        )
    return {
        "version": REQUEST_VERSION,
        "digest": digest,
        "scope": scope,
        "required_findings": findings,
        "prior_documents": documents,
    }


def _validate_assessment_rows(
    rows: Any, request: Mapping[str, Any]
) -> list[dict[str, Any]]:
    if type(rows) is not list:
        raise DocumentSetCoverageError(
            "wrong_type", "assessments must be a list", "/response/assessments"
        )
    findings = {row["id"]: row for row in request["required_findings"]}
    documents = {row["id"]: row for row in request["prior_documents"]}
    expected_pairs = {
        (finding_id, document_id)
        for finding_id in findings
        for document_id in documents
    }
    normalized_documents = {
        document_id: normalize_text(row["text"])
        for document_id, row in documents.items()
    }
    parsed: dict[tuple[str, str], dict[str, Any]] = {}
    for index, raw in enumerate(rows):
        path = f"/response/assessments[{index}]"
        _exact(raw, _ASSESSMENT_KEYS, path, "assessment")
        finding_id = _nonblank(raw["finding_id"], path, "assessment.finding_id")
        document_id = _nonblank(raw["document_id"], path, "assessment.document_id")
        if finding_id not in findings:
            raise DocumentSetCoverageError(
                "unknown_finding", "assessment names an unknown finding", path
            )
        if document_id not in documents:
            raise DocumentSetCoverageError(
                "unknown_document", "assessment names an unknown prior document", path
            )
        pair = (finding_id, document_id)
        if pair in parsed:
            raise DocumentSetCoverageError(
                "duplicate_assessment", "assessment pair is duplicated", path
            )
        judgment = _nonblank(raw["judgment"], path, "assessment.judgment")
        if judgment not in DOCUMENT_SET_JUDGMENTS:
            raise DocumentSetCoverageError(
                "invalid_judgment", "assessment.judgment is not supported", path
            )
        reason = _nonblank(raw["reason"], path, "assessment.reason")
        excerpts_raw = raw["prior_excerpts"]
        if type(excerpts_raw) is not list:
            raise DocumentSetCoverageError(
                "wrong_type", "assessment.prior_excerpts must be a list", path
            )
        excerpts: list[str] = []
        for excerpt_index, excerpt in enumerate(excerpts_raw):
            excerpt_path = f"{path}.prior_excerpts[{excerpt_index}]"
            text = _nonblank(excerpt, excerpt_path, "prior excerpt", max_len=4000)
            normalized_excerpt = normalize_text(text)
            if not normalized_excerpt or normalized_excerpt not in normalized_documents[document_id]:
                raise DocumentSetCoverageError(
                    "excerpt_not_found",
                    "prior excerpt is not an exact literal in that supplied prior document",
                    excerpt_path,
                )
            excerpts.append(text)
        if judgment in {"covered", "conflicting"} and not excerpts:
            raise DocumentSetCoverageError(
                "missing_prior_excerpt",
                f"{judgment} assessment requires a verified exact prior excerpt",
                f"{path}.prior_excerpts",
            )
        actionable = raw["actionable_difference"]
        if type(actionable) is not str or len(actionable) > 4000:
            raise DocumentSetCoverageError(
                "wrong_type", "assessment.actionable_difference must be a string", path
            )
        if judgment == "materially_new":
            if not actionable.strip():
                raise DocumentSetCoverageError(
                    "missing_actionable_difference",
                    "materially_new assessment requires actionable_difference",
                    f"{path}.actionable_difference",
                )
        elif actionable.strip():
            raise DocumentSetCoverageError(
                "unexpected_actionable_difference",
                "only materially_new assessment may carry actionable_difference",
                f"{path}.actionable_difference",
            )
        parsed[pair] = {
            "finding_id": finding_id,
            "document_id": document_id,
            "judgment": judgment,
            "reason": reason,
            "prior_excerpts": excerpts,
            "actionable_difference": actionable,
        }
    if set(parsed) != expected_pairs:
        raise DocumentSetCoverageError(
            "incomplete_assessment",
            "response did not assess every required finding against every supplied prior document",
            "/response/assessments",
        )
    ordered: list[dict[str, Any]] = []
    for finding in request["required_findings"]:
        for document in request["prior_documents"]:
            ordered.append(parsed[(finding["id"], document["id"])])
    return ordered


def parse_document_set_coverage_response(
    raw: Any,
    request: Any,
    *,
    pin: Any,
    routing: Any,
) -> dict[str, Any]:
    """Parse one raw model answer against the exact request, pin and routing."""
    normalized_request = validate_document_set_coverage_request(request)
    pinned = _extraction._validate_pin(pin)
    checked_routing = _extraction._validate_routing(routing, pinned)
    response = _load_json(raw)
    _exact(response, _RESPONSE_KEYS, "/response", "response")
    if response["version"] != REQUEST_VERSION:
        raise DocumentSetCoverageError(
            "invalid_version", "response version does not match request", "/response"
        )
    digest = _nonblank(response["digest"], "/response", "response.digest")
    if digest != normalized_request["digest"]:
        raise DocumentSetCoverageError(
            "stale_digest", "response digest does not match request digest", "/response"
        )
    assessments = _validate_assessment_rows(
        response["assessments"], normalized_request
    )
    return {
        "version": RESULT_VERSION,
        "request_version": REQUEST_VERSION,
        "digest": normalized_request["digest"],
        "scope": copy.deepcopy(normalized_request["scope"]),
        "identity": {"checker": dict(checked_routing["checker"])},
        "complete": True,
        "blockers": [],
        "assessments": assessments,
    }


def _incomplete_result(
    request: Any, pinned: dict[str, Any] | None, blockers: list[dict[str, Any]]
) -> dict[str, Any]:
    scope = None
    digest = None
    if isinstance(request, Mapping):
        digest = request.get("digest")
        raw_scope = request.get("scope")
        if isinstance(raw_scope, Mapping):
            scope = copy.deepcopy(dict(raw_scope))
    return {
        "version": RESULT_VERSION,
        "request_version": REQUEST_VERSION,
        "digest": digest,
        "scope": scope,
        "identity": {
            "writer": dict(pinned["writer"]),
            "checker": dict(pinned["checker"]),
        }
        if pinned is not None
        else {"writer": None, "checker": None},
        "complete": False,
        "blockers": blockers,
        "assessments": [],
    }


def _blocker(exc: ExtractionError) -> dict[str, Any]:
    return {
        "code": getattr(exc, "code", "invalid"),
        "path": getattr(exc, "path", None),
        "detail": getattr(exc, "detail", str(exc))[:300],
    }


def assess_document_set_coverage(
    request: Any,
    transport: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    pin: Any,
) -> dict[str, Any]:
    """Run one injected bounded checker call; fail closed when incomplete."""
    try:
        normalized_request = validate_document_set_coverage_request(request)
    except ExtractionError as exc:
        return _incomplete_result(request, None, [_blocker(exc)])
    try:
        pinned = _extraction._validate_pin(pin)
    except ExtractionError as exc:
        return _incomplete_result(normalized_request, None, [_blocker(exc)])
    try:
        if not callable(transport):
            raise DocumentSetCoverageError(
                "invalid_transport", "transport must be callable"
            )
        envelope = transport(copy.deepcopy(normalized_request))
        if type(envelope) is not dict or set(envelope) != {"raw", "routing"}:
            raise DocumentSetCoverageError(
                "invalid_transport_response",
                "transport envelope must have exactly raw and routing",
            )
        routing = _extraction._validate_routing(envelope["routing"], pinned)
        return parse_document_set_coverage_response(
            envelope["raw"],
            normalized_request,
            pin=pinned,
            routing=routing,
        )
    except ExtractionError as exc:
        return _incomplete_result(normalized_request, pinned, [_blocker(exc)])
    except Exception:  # noqa: BLE001 - transport details never leaked
        return _incomplete_result(
            normalized_request,
            pinned,
            [{"code": "transport_error", "path": None, "detail": "transport failed"}],
        )


def bind_document_set_coverage(
    coverage: CoverageSnapshot,
    *,
    request: Any,
    result: Any,
    target_canonical_id: str | None = None,
) -> CoverageSnapshot:
    """Bind a complete assessment into a CoverageSnapshot without site completeness.

    ``coverage.complete`` is never changed or set to true. The returned snapshot
    carries an explicit scoped assessment and updates only the tested target
    coverage item: findings judged ``covered`` receive the finding assertion;
    findings judged ``materially_new`` do not, so genuine
    :func:`editorial.providers.commission.decide_commission` yields
    ``update_existing``. Uncertain/conflicting judgments remain in the binding
    and genuine policy returns ``needs_reporting``.
    """
    if not isinstance(coverage, CoverageSnapshot):
        raise DocumentSetCoverageError(
            "invalid_coverage", "bind_document_set_coverage expects CoverageSnapshot"
        )
    if coverage.complete is not False:
        raise DocumentSetCoverageError(
            "site_completeness_forbidden",
            "document-set assessment must keep complete site coverage false",
        )
    normalized_request = validate_document_set_coverage_request(request)
    if (
        type(result) is not dict
        or set(result) != _RESULT_KEYS
        or result.get("version") != RESULT_VERSION
        or result.get("request_version") != REQUEST_VERSION
        or result.get("complete") is not True
        or result.get("blockers") != []
        or result.get("digest") != normalized_request["digest"]
        or result.get("scope") != normalized_request["scope"]
    ):
        codes = result.get("blockers") if isinstance(result, Mapping) else None
        raise DocumentSetCoverageError(
            "incomplete_assessment",
            f"document-set coverage result is not complete: {codes}",
        )
    rows = _validate_assessment_rows(result.get("assessments"), normalized_request)
    request_scope = normalized_request["scope"]
    expected_scope = Scope(request_scope["tenant_id"], request_scope["site_id"])
    if coverage.scope != expected_scope:
        raise DocumentSetCoverageError(
            "scope_mismatch", "coverage scope does not match assessment scope"
        )
    documents = normalized_request["prior_documents"]
    findings = normalized_request["required_findings"]
    finding_by_id = {row["id"]: row for row in findings}
    finding_order = [row["id"] for row in findings]
    binding = DocumentSetAssessment(
        scope=DocumentSetScope(
            tenant=request_scope["tenant_id"],
            site=request_scope["site_id"],
            topic_identity=request_scope["topic_identity"],
            document_set_id=request_scope["document_set_id"],
        ),
        input_digest=normalized_request["digest"],
        coverage_snapshot_id=coverage.snapshot_id,
        coverage_snapshot_revision=coverage.revision,
        prior_documents=tuple(
            DocumentSetDocumentBinding(row["id"], row["sha256"]) for row in documents
        ),
        judgments=tuple(
            DocumentSetJudgment(
                fact_key=row["finding_id"],
                document_id=row["document_id"],
                document_sha256=next(
                    document["sha256"]
                    for document in documents
                    if document["id"] == row["document_id"]
                ),
                judgment=row["judgment"],
                reason=row["reason"],
                prior_excerpts=tuple(row["prior_excerpts"]),
                actionable_difference=row["actionable_difference"],
            )
            for row in rows
        ),
        exhaustive=True,
    )

    matches = [
        item
        for item in coverage.items
        if item.topic_identity == request_scope["topic_identity"]
    ]
    if target_canonical_id is not None:
        matches = [item for item in matches if item.canonical_id == target_canonical_id]
    if len(matches) != 1:
        raise DocumentSetCoverageError(
            "target_not_unique",
            "assessment must bind to exactly one scoped target coverage item",
        )
    target = matches[0]
    covered_keys: set[str] = set()
    for finding_id in finding_order:
        rows_for_finding = [row for row in rows if row["finding_id"] == finding_id]
        if any(row["judgment"] == "covered" for row in rows_for_finding):
            covered_keys.add(finding_id)
    assessed_keys = set(finding_order)
    new_facts = [
        fact
        for fact in target.facts
        if fact.key not in assessed_keys
    ]
    for finding_id in finding_order:
        if finding_id in covered_keys:
            new_facts.append(
                FactAssertion(
                    key=finding_id,
                    value=finding_by_id[finding_id]["statement"],
                    scope="",
                    qualification="",
                )
            )
    new_facts.sort(key=lambda fact: (fact.key, fact.value, fact.scope, fact.qualification))
    updated_item = replace(target, facts=tuple(new_facts))
    updated_items = tuple(
        updated_item if item.canonical_id == target.canonical_id else item
        for item in coverage.items
    )
    return replace(
        coverage,
        complete=False,
        items=updated_items,
        document_set_assessment=binding,
    )


__all__ = [
    "DocumentSetCoverageError",
    "REQUEST_VERSION",
    "RESULT_VERSION",
    "SCOPE_KIND",
    "SYSTEM_PROMPT",
    "assess_document_set_coverage",
    "bind_document_set_coverage",
    "build_document_set_coverage_request",
    "parse_document_set_coverage_response",
    "validate_document_set_coverage_request",
]
