"""Offline factual stage of ``quality/1`` for one original article.

This module is a compact boundary over the real extraction and claim-review
providers. It always calls :func:`editorial.providers.claim_review.review_artifact`
internally with injected transports; callers cannot supply a clearance, truth
or approval flag. It binds one report to explicit trusted commission/packet/
manifest identity, tenant/post, exact locale, artifact id/revision, the
reader-visible surfaces digest, retained source and excerpt digests, required
points, checker routing and the review input digest. The report hash is the
SHA-256 of canonical JSON over the whole report including verdicts, allowlisted
reason codes and evidence references.

Outcomes are limited to the factual stage:

- ``facts_complete``: nonempty required points, all assertions supported, all
  required points present. A separate editorial review is still pending; this
  status is never approval or reviewability.
- ``needs_edit``: a contradicted assertion or an omitted required point needs a
  copy edit even when the review protocol completed.
- ``needs_reporting``: an unresolved assertion or absent factual assertions need
  reporting/evidence work.
- ``failed``: invalid inputs/bindings or an extraction/review transport or
  protocol failure.

The report persists no source passage text, model raw output, structured
calculation payload, literals or transport details. Reasons are server-owned
allowlisted codes derived only from the verdict, never model prose. Evidence is
linked by assertion surface path/start/end and source ids/offsets only.

Trust model: a report's own ``report_hash`` is not self-authenticating.
Validation requires a mandatory ``expected_report_hash`` supplied independently
from the trusted write-side ledger (for example the hash recorded when the
report was first stored) and compares it before accepting the report. It then
recomputes every current binding from the supplied artifact, retained sources,
required points and pin, and rechecks derived status/blockers, allowlisted
assertion spans and evidence offsets. A coherently rewritten report with a
fresh self-hash therefore fails unless the independent expected hash also
matches; storing or signing that ledger is outside this offline module.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from ..models import Artifact, Source, compute_excerpt_digest
from ..quality_surfaces import inventory_artifact
from . import claim_review
from . import extraction as _extraction
from .extraction import ExtractionError

SCHEMA_VERSION = "quality/1"
STAGE = "factual"

STATUS_FACTS_COMPLETE = "facts_complete"
STATUS_NEEDS_REPORTING = "needs_reporting"
STATUS_NEEDS_EDIT = "needs_edit"
STATUS_FAILED = "failed"
_STATUSES = frozenset(
    {STATUS_FACTS_COMPLETE, STATUS_NEEDS_REPORTING, STATUS_NEEDS_EDIT, STATUS_FAILED}
)
_ASSERTION_REASON_CODES = {
    "supported": "assertion_supported",
    "contradicted": "assertion_contradicted",
    "unresolved": "assertion_unresolved",
}
_POINT_REASON_CODES = {
    "present": "required_point_present",
    "omitted": "required_point_omitted",
}
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_CODE = re.compile(r"^[a-z][a-z0-9_]*$")

_TOP_KEYS = frozenset(
    {"schemaVersion", "stage", "status", "bindings", "verdicts", "blockers", "report_hash"}
)
_BINDING_KEYS = frozenset(
    {
        "commission_digest",
        "packet_digest",
        "manifest_id",
        "manifest_hash",
        "tenant",
        "post",
        "locale",
        "artifact_id",
        "artifact_revision",
        "surfaces_digest",
        "sources",
        "required_points",
        "checker_routing",
        "review_input_digest",
    }
)
_SOURCE_KEYS = frozenset({"id", "sha256", "excerpt_digest"})
_POINT_KEYS = frozenset(
    {"id", "description", "attribution_required", "attribution"}
)
_CHECKER_KEYS = frozenset({"model", "family"})
_VERDICT_KEYS = frozenset({"assertions", "required_points"})
_ASSERTION_VERDICT_KEYS = frozenset(
    {"id", "verdict", "reason", "path", "start", "end", "evidence"}
)
_POINT_VERDICT_KEYS = frozenset(
    {"id", "verdict", "reason", "evidence", "copy"}
)
_SOURCE_REF_KEYS = frozenset({"source_id", "passage_id", "start", "end"})
_COPY_REF_KEYS = frozenset({"path", "start", "end"})
_ASSERTION_VERDICTS = frozenset({"supported", "contradicted", "unresolved"})
_POINT_VERDICTS = frozenset({"present", "omitted"})


@dataclass(frozen=True)
class QualityBindings:
    """Explicit trusted bindings for one factual quality report."""

    commission_digest: str
    packet_digest: str
    manifest_id: str
    manifest_hash: str
    tenant: str
    post_id: str
    locale: str
    artifact_id: str
    artifact_revision: int


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_report_hash(report: Mapping[str, Any]) -> str:
    """SHA-256 of canonical JSON over the report without ``report_hash``."""
    payload = {key: value for key, value in report.items() if key != "report_hash"}
    return "sha256:" + hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()


def _source_bindings(sources: Any) -> list[dict[str, str]]:
    claim_review._freeze_sources(sources)
    entries: list[dict[str, str]] = []
    for source in sources:
        if not isinstance(source.sha256, str) or not _SHA256.match(source.sha256):
            raise ExtractionError(
                "invalid_source_hash",
                "retained source needs a sha256: upstream digest",
            )
        computed = compute_excerpt_digest(
            list(source.passage_ids), list(source.passages), source.text
        )
        declared = source.excerpt_digest
        if declared and declared != computed:
            raise ExtractionError(
                "source_excerpt_mismatch",
                "supplied excerpt_digest does not match retained passages",
            )
        entries.append(
            {"id": source.id, "sha256": source.sha256, "excerpt_digest": computed}
        )
    return entries


def _normalize_bindings(bindings: Any) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not isinstance(bindings, QualityBindings):
        return (
            {
                "commission_digest": "",
                "packet_digest": "",
                "manifest_id": "",
                "manifest_hash": "",
                "tenant": "",
                "post": "",
                "locale": "",
                "artifact_id": "",
                "artifact_revision": 0,
            },
            ["invalid_bindings"],
        )
    values: dict[str, Any] = {}
    for field in (
        "commission_digest",
        "packet_digest",
        "manifest_id",
        "manifest_hash",
        "tenant",
        "post_id",
        "locale",
        "artifact_id",
    ):
        value = getattr(bindings, field)
        if type(value) is not str or not value.strip():
            errors.append("invalid_bindings")
            value = value if type(value) is str else ""
        values[field] = value
    for field in ("commission_digest", "packet_digest", "manifest_hash"):
        value = values.get(field, "")
        if value and not _SHA256.match(value):
            errors.append("invalid_bindings")
    revision = bindings.artifact_revision
    if type(revision) is not int or revision < 0:
        errors.append("invalid_bindings")
        revision = 0
    return (
        {
            "commission_digest": values.get("commission_digest", ""),
            "packet_digest": values.get("packet_digest", ""),
            "manifest_id": values.get("manifest_id", ""),
            "manifest_hash": values.get("manifest_hash", ""),
            "tenant": values.get("tenant", ""),
            "post": values.get("post_id", ""),
            "locale": values.get("locale", ""),
            "artifact_id": values.get("artifact_id", ""),
            "artifact_revision": revision,
        },
        errors,
    )


def _compute_bindings(
    artifact: Any,
    sources: Any,
    bindings: Any,
    required_points: Any,
    pin: Any,
) -> tuple[dict[str, Any], list[str]]:
    trusted, errors = _normalize_bindings(bindings)

    surfaces_digest: str | None = None
    if not isinstance(artifact, Artifact):
        errors.append("invalid_artifact")
    else:
        if artifact.deliverable != "article":
            errors.append("not_article")
        if artifact.role != "original" or artifact.parent_hash:
            errors.append("not_original")
        if artifact.id != trusted["artifact_id"]:
            errors.append("artifact_mismatch")
        if artifact.revision != trusted["artifact_revision"]:
            errors.append("artifact_mismatch")
        if artifact.locale != trusted["locale"]:
            errors.append("locale_mismatch")
        if artifact.post_id and artifact.post_id != trusted["post"]:
            errors.append("post_mismatch")
        try:
            surfaces_digest = inventory_artifact(artifact)["digest"]
        except Exception:
            errors.append("invalid_surfaces")

    normalized_points: list[dict[str, str]] = []
    required_valid = False
    if isinstance(required_points, (list, tuple)):
        try:
            normalized_points = claim_review._validate_required_points(required_points)
            required_valid = True
        except ExtractionError as exc:
            errors.append(exc.code)
    else:
        errors.append("invalid_required_points")
    if required_valid and not normalized_points:
        errors.append("missing_required_points")

    source_entries: list[dict[str, str]] = []
    try:
        source_entries = _source_bindings(sources)
    except ExtractionError as exc:
        errors.append(exc.code)
    except Exception:
        errors.append("invalid_sources")

    checker_routing: dict[str, str] | None = None
    try:
        pinned = _extraction._validate_pin(pin)
        checker_routing = dict(pinned["checker"])
    except ExtractionError as exc:
        errors.append(exc.code)
    except Exception:
        errors.append("invalid_pin")

    computed = {
        "commission_digest": trusted["commission_digest"],
        "packet_digest": trusted["packet_digest"],
        "manifest_id": trusted["manifest_id"],
        "manifest_hash": trusted["manifest_hash"],
        "tenant": trusted["tenant"],
        "post": trusted["post"],
        "locale": trusted["locale"],
        "artifact_id": trusted["artifact_id"],
        "artifact_revision": trusted["artifact_revision"],
        "surfaces_digest": surfaces_digest,
        "sources": source_entries,
        "required_points": normalized_points,
        "checker_routing": checker_routing,
        "review_input_digest": None,
    }
    return computed, sorted(set(errors))


def _safe_blockers(review_result: Any) -> list[str]:
    codes: set[str] = set()
    if isinstance(review_result, dict):
        raw = review_result.get("blockers")
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    code = item.get("code")
                    if isinstance(code, str) and _CODE.match(code):
                        codes.add(code)
    if not codes:
        codes.add("review_failed")
    return sorted(codes)


def _evidence_refs(value: Any) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                refs.append(
                    {
                        "source_id": item.get("source_id"),
                        "passage_id": item.get("passage_id"),
                        "start": item.get("start"),
                        "end": item.get("end"),
                    }
                )
    return refs


def _copy_refs(value: Any) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                refs.append(
                    {
                        "path": item.get("path"),
                        "start": item.get("start"),
                        "end": item.get("end"),
                    }
                )
    return refs


def _derive_outcome(
    assertions: list[dict[str, Any]], points: list[dict[str, Any]]
) -> tuple[str, list[str]]:
    edit: list[str] = []
    if any(item["verdict"] == "contradicted" for item in assertions):
        edit.append("assertion_contradicted")
    if any(item["verdict"] == "omitted" for item in points):
        edit.append("required_point_omitted")
    if edit:
        return STATUS_NEEDS_EDIT, edit
    reporting: list[str] = []
    if not assertions:
        reporting.append("missing_assertions")
    if any(item["verdict"] == "unresolved" for item in assertions):
        reporting.append("assertion_unresolved")
    if reporting:
        return STATUS_NEEDS_REPORTING, reporting
    return STATUS_FACTS_COMPLETE, []


def _make_report(
    *,
    status: str,
    bindings: dict[str, Any],
    assertions: list[dict[str, Any]],
    points: list[dict[str, Any]],
    blockers: list[str],
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schemaVersion": SCHEMA_VERSION,
        "stage": STAGE,
        "status": status,
        "bindings": bindings,
        "verdicts": {"assertions": assertions, "required_points": points},
        "blockers": list(blockers),
    }
    report["report_hash"] = canonical_report_hash(report)
    return report


def evaluate_quality_report(
    artifact: Artifact,
    sources: Sequence[Source],
    *,
    bindings: QualityBindings,
    required_points: Sequence[dict[str, Any]],
    pin: dict[str, Any],
    extraction_transport: Callable[[dict[str, Any]], dict[str, Any]],
    review_transport: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Run the factual quality stage and return the report plus review detail.

    The report remains the compact, allowlisted protocol object returned by
    :func:`build_quality_report`. The additional in-memory review result and
    exact review request give the pipeline stage (not the persisted report)
    the reviewer's reason and cited literals needed to phrase a correction.
    """
    binding_data, errors = _compute_bindings(
        artifact, sources, bindings, required_points, pin
    )
    if errors:
        return {
            "report": _make_report(
                status=STATUS_FAILED,
                bindings=binding_data,
                assertions=[],
                points=[],
                blockers=errors,
            ),
            "review_result": None,
            "review_request": None,
        }

    captured_request: dict[str, Any] = {}

    def capturing_review_transport(request: dict[str, Any]) -> dict[str, Any]:
        captured_request["value"] = copy.deepcopy(request)
        return review_transport(request)

    effective_review_transport = (
        capturing_review_transport if callable(review_transport) else review_transport
    )
    try:
        review_result = claim_review.review_artifact(
            artifact,
            sources,
            pin=pin,
            extraction_transport=extraction_transport,
            review_transport=effective_review_transport,
            required_points=binding_data["required_points"],
        )
    except Exception:
        return {
            "report": _make_report(
                status=STATUS_FAILED,
                bindings=binding_data,
                assertions=[],
                points=[],
                blockers=["review_error"],
            ),
            "review_result": None,
            "review_request": None,
        }

    digest = review_result.get("digest") if isinstance(review_result, dict) else None
    if isinstance(digest, str) and digest:
        binding_data["review_input_digest"] = digest
    if (
        not isinstance(review_result, dict)
        or review_result.get("complete") is not True
        or review_result.get("blockers")
    ):
        return {
            "report": _make_report(
                status=STATUS_FAILED,
                bindings=binding_data,
                assertions=[],
                points=[],
                blockers=_safe_blockers(review_result),
            ),
            "review_result": copy.deepcopy(review_result),
            "review_request": copy.deepcopy(captured_request.get("value")),
        }

    assertions: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    try:
        request = captured_request.get("value")
        if not isinstance(request, dict):
            raise ValueError("missing captured review request")
        assertion_meta: dict[str, dict[str, Any]] = {}
        for item in request.get("assertions", []):
            assertion_meta[item["id"]] = {
                "path": item["path"],
                "start": item["start"],
                "end": item["end"],
            }
        for item in review_result.get("assertion_reviews", []):
            meta = assertion_meta.get(item["id"], {})
            assertions.append(
                {
                    "id": item["id"],
                    "verdict": item["verdict"],
                    "reason": _ASSERTION_REASON_CODES[item["verdict"]],
                    "path": item.get("path", meta.get("path")),
                    "start": item.get("start", meta.get("start")),
                    "end": item.get("end", meta.get("end")),
                    "evidence": _evidence_refs(item.get("citations")),
                }
            )
        for item in review_result.get("required_point_reviews", []):
            verdict = item["verdict"]
            points.append(
                {
                    "id": item["id"],
                    "verdict": verdict,
                    "reason": _POINT_REASON_CODES[verdict],
                    "evidence": _evidence_refs(item.get("citations")),
                    "copy": (
                        _copy_refs(item.get("copy_spans"))
                        if verdict == "present"
                        else []
                    ),
                }
            )
    except Exception:
        return {
            "report": _make_report(
                status=STATUS_FAILED,
                bindings=binding_data,
                assertions=[],
                points=[],
                blockers=["invalid_review_result"],
            ),
            "review_result": copy.deepcopy(review_result),
            "review_request": copy.deepcopy(captured_request.get("value")),
        }

    status, blockers = _derive_outcome(assertions, points)
    return {
        "report": _make_report(
            status=status,
            bindings=binding_data,
            assertions=assertions,
            points=points,
            blockers=blockers,
        ),
        "review_result": copy.deepcopy(review_result),
        "review_request": copy.deepcopy(captured_request.get("value")),
    }


def build_quality_report(
    artifact: Artifact,
    sources: Sequence[Source],
    *,
    bindings: QualityBindings,
    required_points: Sequence[dict[str, Any]],
    pin: dict[str, Any],
    extraction_transport: Callable[[dict[str, Any]], dict[str, Any]],
    review_transport: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Run the factual quality stage offline through the real claim review."""
    return evaluate_quality_report(
        artifact,
        sources,
        bindings=bindings,
        required_points=required_points,
        pin=pin,
        extraction_transport=extraction_transport,
        review_transport=review_transport,
    )["report"]


# -- validation ---------------------------------------------------------------


def _invalid(reason: str, field: str | None = None) -> dict[str, Any]:
    return {"valid": False, "reason": reason, "field": field}


def _is_string(value: Any) -> bool:
    return type(value) is str


def _is_int(value: Any) -> bool:
    return type(value) is int


def _shape_error(report: Any) -> tuple[str, str] | None:
    if not isinstance(report, dict) or set(report) != _TOP_KEYS:
        return "invalid_report_shape", "report"
    if (
        report["schemaVersion"] != SCHEMA_VERSION
        or report["stage"] != STAGE
        or report["status"] not in _STATUSES
        or not _is_string(report["report_hash"])
    ):
        return "invalid_report_shape", "report"
    bindings = report["bindings"]
    if not isinstance(bindings, dict) or set(bindings) != _BINDING_KEYS:
        return "invalid_report_shape", "bindings"
    for field in (
        "commission_digest",
        "packet_digest",
        "manifest_id",
        "manifest_hash",
        "tenant",
        "post",
        "locale",
        "artifact_id",
    ):
        if not _is_string(bindings[field]):
            return "invalid_report_shape", f"bindings.{field}"
    if not _is_int(bindings["artifact_revision"]):
        return "invalid_report_shape", "bindings.artifact_revision"
    if bindings["surfaces_digest"] is not None and not _is_string(
        bindings["surfaces_digest"]
    ):
        return "invalid_report_shape", "bindings.surfaces_digest"
    if not isinstance(bindings["sources"], list):
        return "invalid_report_shape", "bindings.sources"
    for entry in bindings["sources"]:
        if (
            not isinstance(entry, dict)
            or set(entry) != _SOURCE_KEYS
            or not all(_is_string(entry[key]) for key in _SOURCE_KEYS)
        ):
            return "invalid_report_shape", "bindings.sources"
    if not isinstance(bindings["required_points"], list):
        return "invalid_report_shape", "bindings.required_points"
    for entry in bindings["required_points"]:
        if not isinstance(entry, dict):
            return "invalid_report_shape", "bindings.required_points"
        try:
            normalized_entry = claim_review._validate_required_points([entry])
        except Exception:
            return "invalid_report_shape", "bindings.required_points"
        if normalized_entry != [entry]:
            return "invalid_report_shape", "bindings.required_points"
    routing = bindings["checker_routing"]
    if routing is not None and (
        not isinstance(routing, dict)
        or set(routing) != _CHECKER_KEYS
        or not all(_is_string(routing[key]) for key in _CHECKER_KEYS)
    ):
        return "invalid_report_shape", "bindings.checker_routing"
    if bindings["review_input_digest"] is not None and not _is_string(
        bindings["review_input_digest"]
    ):
        return "invalid_report_shape", "bindings.review_input_digest"

    if not isinstance(report["blockers"], list):
        return "invalid_report_shape", "blockers"
    for code in report["blockers"]:
        if not _is_string(code) or not _CODE.match(code):
            return "invalid_report_shape", "blockers"
    verdicts = report["verdicts"]
    if not isinstance(verdicts, dict) or set(verdicts) != _VERDICT_KEYS:
        return "invalid_report_shape", "verdicts"
    if not isinstance(verdicts["assertions"], list) or not isinstance(
        verdicts["required_points"], list
    ):
        return "invalid_report_shape", "verdicts"

    seen_assertions: set[str] = set()
    for index, entry in enumerate(verdicts["assertions"]):
        field = f"verdicts.assertions[{index}]"
        if not isinstance(entry, dict) or set(entry) != _ASSERTION_VERDICT_KEYS:
            return "invalid_report_shape", field
        if (
            not _is_string(entry["id"])
            or not entry["id"].strip()
            or entry["id"] in seen_assertions
            or entry["verdict"] not in _ASSERTION_VERDICTS
            or entry["reason"] != _ASSERTION_REASON_CODES.get(entry["verdict"])
            or not _is_string(entry["path"])
            or not entry["path"].strip()
            or not _is_int(entry["start"])
            or not _is_int(entry["end"])
            or not (0 <= entry["start"] < entry["end"])
            or not isinstance(entry["evidence"], list)
        ):
            return "invalid_report_shape", field
        seen_assertions.add(entry["id"])
        for ref in entry["evidence"]:
            if not _valid_source_ref(ref):
                return "invalid_report_shape", f"{field}.evidence"

    seen_points: set[str] = set()
    for index, entry in enumerate(verdicts["required_points"]):
        field = f"verdicts.required_points[{index}]"
        if not isinstance(entry, dict) or set(entry) != _POINT_VERDICT_KEYS:
            return "invalid_report_shape", field
        if (
            not _is_string(entry["id"])
            or not entry["id"].strip()
            or entry["id"] in seen_points
            or entry["verdict"] not in _POINT_VERDICTS
            or entry["reason"] != _POINT_REASON_CODES.get(entry["verdict"])
            or not isinstance(entry["evidence"], list)
            or not isinstance(entry["copy"], list)
        ):
            return "invalid_report_shape", field
        seen_points.add(entry["id"])
        for ref in entry["evidence"]:
            if not _valid_source_ref(ref):
                return "invalid_report_shape", f"{field}.evidence"
        for ref in entry["copy"]:
            if not _valid_copy_ref(ref):
                return "invalid_report_shape", f"{field}.copy"
    return None


def _valid_source_ref(ref: Any) -> bool:
    return (
        isinstance(ref, dict)
        and set(ref) == _SOURCE_REF_KEYS
        and _is_string(ref["source_id"])
        and bool(ref["source_id"].strip())
        and _is_string(ref["passage_id"])
        and bool(ref["passage_id"].strip())
        and _is_int(ref["start"])
        and _is_int(ref["end"])
        and 0 <= ref["start"] < ref["end"]
    )


def _valid_copy_ref(ref: Any) -> bool:
    return (
        isinstance(ref, dict)
        and set(ref) == _COPY_REF_KEYS
        and _is_string(ref["path"])
        and bool(ref["path"].strip())
        and _is_int(ref["start"])
        and _is_int(ref["end"])
        and 0 <= ref["start"] < ref["end"]
    )


def _evidence_error(
    report: dict[str, Any], artifact: Artifact, sources: Sequence[Source]
) -> str | None:
    passage_index = {
        source.id: dict(zip(source.passage_ids, source.passages)) for source in sources
    }
    surface_texts = {
        surface["path"]: _extraction._surface_text(surface)
        for surface in inventory_artifact(artifact)["surfaces"]
    }
    for entry in report["verdicts"]["assertions"]:
        assertion_text = surface_texts.get(entry["path"])
        if assertion_text is None or entry["end"] > len(assertion_text):
            return "invalid_assertion_span"
        if entry["verdict"] in {"supported", "contradicted"} and not entry["evidence"]:
            return "missing_evidence"
        for ref in entry["evidence"]:
            text = passage_index.get(ref["source_id"], {}).get(ref["passage_id"])
            if text is None or ref["end"] > len(text):
                return "invalid_evidence_ref"
    for entry in report["verdicts"]["required_points"]:
        if entry["verdict"] == "present":
            if not entry["evidence"] or not entry["copy"]:
                return "missing_evidence"
        elif entry["copy"]:
            return "inconsistent_copy_span"
        for ref in entry["evidence"]:
            text = passage_index.get(ref["source_id"], {}).get(ref["passage_id"])
            if text is None or ref["end"] > len(text):
                return "invalid_evidence_ref"
        for ref in entry["copy"]:
            text = surface_texts.get(ref["path"])
            if text is None or ref["end"] > len(text):
                return "invalid_evidence_ref"
    return None


def validate_quality_report(
    report: Any,
    artifact: Artifact,
    sources: Sequence[Source],
    *,
    bindings: QualityBindings,
    required_points: Sequence[dict[str, Any]],
    pin: dict[str, Any],
    expected_report_hash: str,
    review_input_digest: str | None = None,
) -> dict[str, Any]:
    """Validate against current bindings and the trusted ledger report hash.

    ``expected_report_hash`` must come from the trusted write-side ledger, not
    from any field of the supplied report. A self-rehashed coherent rewrite
    therefore fails before bindings or verdicts are considered.
    """
    problem = _shape_error(report)
    if problem is not None:
        return _invalid(*problem)
    if not _is_string(expected_report_hash) or not _SHA256.match(
        expected_report_hash
    ):
        return _invalid("invalid_expected_report_hash", "expected_report_hash")
    computed_hash = canonical_report_hash(report)
    if report["report_hash"] != computed_hash:
        return _invalid("invalid_report_hash", "report_hash")
    if not hmac.compare_digest(computed_hash, expected_report_hash):
        return _invalid("report_hash_mismatch", "report_hash")

    current, errors = _compute_bindings(
        artifact, sources, bindings, required_points, pin
    )
    if errors:
        return _invalid("invalid_current_bindings", errors[0])

    stored = report["bindings"]
    for field in (
        "commission_digest",
        "packet_digest",
        "manifest_id",
        "manifest_hash",
        "tenant",
        "post",
        "locale",
        "artifact_id",
        "artifact_revision",
    ):
        if stored[field] != current[field]:
            return _invalid("stale_binding", f"bindings.{field}")
    if stored["surfaces_digest"] != current["surfaces_digest"]:
        return _invalid("stale_surfaces_digest", "bindings.surfaces_digest")
    if stored["sources"] != current["sources"]:
        return _invalid("stale_sources", "bindings.sources")
    if stored["required_points"] != current["required_points"]:
        return _invalid("stale_required_points", "bindings.required_points")
    if stored["checker_routing"] != current["checker_routing"]:
        return _invalid("stale_checker_routing", "bindings.checker_routing")
    if review_input_digest is not None and stored["review_input_digest"] != review_input_digest:
        return _invalid("stale_review_input_digest", "bindings.review_input_digest")

    status = report["status"]
    assertion_reviews = report["verdicts"]["assertions"]
    point_reviews = report["verdicts"]["required_points"]
    if status == STATUS_FAILED:
        if not report["blockers"]:
            return _invalid("inconsistent_report_blockers", "blockers")
        if assertion_reviews or point_reviews:
            return _invalid("inconsistent_report_status", "verdicts")
        return {"valid": True, "reason": None, "field": None}

    if not _SHA256.match(str(stored["review_input_digest"] or "")):
        return _invalid("invalid_report_shape", "bindings.review_input_digest")
    required_ids = [point["id"] for point in stored["required_points"]]
    if [point["id"] for point in point_reviews] != required_ids:
        return _invalid("inconsistent_required_points", "verdicts.required_points")
    expected_status, expected_blockers = _derive_outcome(
        assertion_reviews, point_reviews
    )
    if status != expected_status:
        return _invalid("inconsistent_report_status", "status")
    if report["blockers"] != expected_blockers:
        return _invalid("inconsistent_report_blockers", "blockers")
    evidence_problem = _evidence_error(report, artifact, sources)
    if evidence_problem is not None:
        return _invalid(evidence_problem, "verdicts")
    return {"valid": True, "reason": None, "field": None}


__all__ = [
    "SCHEMA_VERSION",
    "STAGE",
    "STATUS_FAILED",
    "STATUS_FACTS_COMPLETE",
    "STATUS_NEEDS_EDIT",
    "STATUS_NEEDS_REPORTING",
    "QualityBindings",
    "build_quality_report",
    "canonical_report_hash",
    "evaluate_quality_report",
    "validate_quality_report",
]
