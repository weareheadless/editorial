"""Independent extraction + claim review-and-revise as a pipeline stage.

The stage is transport-injected like extraction and claim review themselves:
the caller supplies the exact checker pin and bounded extraction/review
transports. Nothing here calls a network or a model directly.

One round extracts and reviews the whole current draft. When the review passes,
the outcome is ``reviewed``. When it finds an unresolved or contradicted
assertion, an omitted required point, or a required point whose attribution is
missing, the flagged sentences are sent back to the writer as one correction
issue per exact sentence (deduplicated across identical surface paths). Fresh
extraction and review then run on the whole revised draft. After the configured
correction rounds a still-failing draft is held as ``needs_reporting`` with the
remaining issues. An envelope/protocol/transport failure is ``failed`` and is
never sent to the writer as a correction.

Every round records the exact provider request/response digests, usage,
finish reason and verdict counts; no raw model output or passage text is put
into those records.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Callable, Mapping, Sequence

from ..models import Artifact, Source
from ..quality_surfaces import inventory_artifact
from . import claim_review
from . import extraction as _extraction
from . import quality_report

ALLOWED_FIXES = (
    "correct to evidence",
    "add attribution",
    "narrow to source",
    "delete",
)
_OUTCOME_REVIEWED = "reviewed"
_OUTCOME_NEEDS_REPORTING = "needs_reporting"
_OUTCOME_FAILED = "failed"


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(
        _canonical_json(value).encode("utf-8")
    ).hexdigest()


def _response_digest(envelope: Any) -> str:
    if isinstance(envelope, Mapping) and isinstance(envelope.get("raw"), str):
        return "sha256:" + hashlib.sha256(
            envelope["raw"].encode("utf-8")
        ).hexdigest()
    return _digest(envelope)


def _transport_metrics(transport: Any, envelope: Any) -> tuple[Any, str | None]:
    response = None
    for attr in ("last_model_response", "last_response", "response"):
        candidate = getattr(transport, attr, None)
        if isinstance(candidate, Mapping):
            response = candidate
            break
    usage = None
    for attr in ("last_usage", "usage"):
        candidate = getattr(transport, attr, None)
        if isinstance(candidate, Mapping):
            usage = copy.deepcopy(candidate)
            break
    if usage is None and response is not None and isinstance(response.get("usage"), Mapping):
        usage = copy.deepcopy(response["usage"])
    finish: Any = None
    for attr in ("last_finish_reason", "finish_reason"):
        candidate = getattr(transport, attr, None)
        if isinstance(candidate, str) and candidate:
            finish = candidate
            break
    if finish is None and response is not None:
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            candidate = choices[0].get("finish_reason")
            if isinstance(candidate, str) and candidate:
                finish = candidate
    if finish is None and isinstance(envelope, Mapping):
        routing = envelope.get("routing")
        if isinstance(routing, Mapping) and isinstance(routing.get("finish"), str):
            finish = routing.get("finish")
    return usage, finish


def _call_record(
    stage: str,
    request: dict[str, Any],
    transport: Any,
    envelope: Any,
) -> dict[str, Any]:
    usage, finish = _transport_metrics(transport, envelope)
    return {
        "stage": stage,
        "request_digest": _digest(request),
        "response_digest": _response_digest(envelope),
        "usage": usage,
        "finish_reason": finish,
    }


def _failed_call_record(stage: str, request: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage": stage,
        "request_digest": _digest(request),
        "response_digest": None,
        "usage": None,
        "finish_reason": None,
    }


def writer_call_record(
    writer: Any,
    *,
    issues: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Digest/usage/finish record of one correction writer call."""
    request = getattr(writer, "last_request", None)
    response = getattr(writer, "last_response", None)
    usage, finish = _transport_metrics(writer, None)
    if response is None:
        for attr in ("last_model_response", "response"):
            candidate = getattr(writer, attr, None)
            if isinstance(candidate, Mapping):
                response = candidate
                usage, finish = _transport_metrics(writer, None)
                break
    return {
        "stage": "correction",
        "request_digest": _digest(request) if isinstance(request, Mapping) else None,
        "response_digest": (
            _digest(response) if isinstance(response, Mapping) else None
        ),
        "usage": usage,
        "finish_reason": finish,
        "issue_count": len(issues),
        "model": getattr(writer, "last_model", None),
    }


def _verdict_counts(report: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    verdicts = report.get("verdicts") if isinstance(report, Mapping) else {}
    assertions = list(verdicts.get("assertions") or [])
    points = list(verdicts.get("required_points") or [])
    return {
        "assertions": {
            verdict: sum(1 for item in assertions if item.get("verdict") == verdict)
            for verdict in ("supported", "contradicted", "unresolved")
        },
        "required_points": {
            verdict: sum(1 for item in points if item.get("verdict") == verdict)
            for verdict in ("present", "omitted")
        },
    }


def _sentence_around(text: str, start: int, end: int) -> str:
    left = max(0, min(start, len(text)))
    right = max(left, min(end, len(text)))
    while left > 0 and text[left - 1] not in ".!?\n":
        left -= 1
    if right > 0 and text[right - 1] in ".!?":
        return text[left:right].strip()
    while right < len(text) and text[right] not in ".!?\n":
        right += 1
    if right < len(text) and text[right] in ".!?":
        right += 1
    return text[left:right].strip()


def _unique(values: Sequence[Any]) -> list[Any]:
    seen: set[Any] = set()
    result: list[Any] = []
    for value in values:
        key = (
            tuple(sorted(value.items()))
            if isinstance(value, Mapping)
            else value
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


def _length_issues(
    artifact: Artifact,
    *,
    target_words: int | None,
    required_points: Sequence[Mapping[str, Any]],
    thesis: str = "",
) -> list[dict[str, Any]]:
    if target_words is None or type(target_words) is not int or target_words <= 0:
        return []
    words = int(artifact.word_count())
    low = target_words * 0.9
    high = target_words * 1.1
    if low <= words <= high:
        return []
    kind = "length_over" if words > high else "length_under"
    reason = (
        f"draft is {words} words against a target of {target_words} words "
        f"(10% tolerance)"
    )
    return [
        {
            "kind": kind,
            "id": kind,
            "ids": [kind],
            "sentence": "",
            "path": None,
            "paths": [],
            "reason": reason,
            "reasons": [reason],
            "word_count": words,
            "target_words": target_words,
            "tolerance": 0.1,
            "thesis": thesis,
            "required_points": [
                str(point.get("description") or point.get("id") or "")
                for point in required_points
            ],
            "cited_passage_literal": "",
            "cited_passage_literals": [],
            "citations": [],
            "allowed_fixes": ["rewrite to target length"],
        }
    ]


class ReviewStage:
    """One configured independent review-and-revise stage."""

    def __init__(
        self,
        *,
        pin: Mapping[str, Any],
        required_points: Sequence[Mapping[str, Any]],
        extraction_transport: Callable[[dict[str, Any]], dict[str, Any]],
        review_transport: Callable[[dict[str, Any]], dict[str, Any]],
        target_words: int | None = None,
    ) -> None:
        try:
            self.pin = _extraction._validate_pin(copy.deepcopy(dict(pin)))
        except _extraction.ExtractionError:
            raise
        self.required_points = claim_review._validate_required_points(
            copy.deepcopy(list(required_points))
        )
        if target_words is not None and (
            type(target_words) is not int or target_words <= 0
        ):
            raise claim_review.ClaimReviewError(
                "invalid_target_words", "target_words must be a positive integer"
            )
        self.target_words = target_words
        if not callable(extraction_transport):
            raise claim_review.ClaimReviewError(
                "invalid_transport", "extraction transport must be callable"
            )
        if not callable(review_transport):
            raise claim_review.ClaimReviewError(
                "invalid_transport", "review transport must be callable"
            )
        self.extraction_transport = extraction_transport
        self.review_transport = review_transport

    def evaluate_round(
        self,
        artifact: Artifact,
        sources: Sequence[Source],
        bindings: quality_report.QualityBindings,
        *,
        required_points: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        calls: dict[str, list[dict[str, Any]]] = {"extraction": [], "review": []}
        effective_points = (
            self.required_points
            if required_points is None
            else claim_review._validate_required_points(
                copy.deepcopy(list(required_points))
            )
        )

        def wrap(
            stage: str,
            inner: Callable[[dict[str, Any]], dict[str, Any]],
        ) -> Callable[[dict[str, Any]], dict[str, Any]]:
            def transport(request: dict[str, Any]) -> dict[str, Any]:
                snapshot = copy.deepcopy(request)
                try:
                    envelope = inner(request)
                except Exception:
                    calls[stage].append(_failed_call_record(stage, snapshot))
                    raise
                calls[stage].append(_call_record(stage, snapshot, inner, envelope))
                return envelope

            return transport

        evaluated = quality_report.evaluate_quality_report(
            artifact,
            list(sources),
            bindings=bindings,
            required_points=effective_points,
            pin=self.pin,
            extraction_transport=wrap("extraction", self.extraction_transport),
            review_transport=wrap("review", self.review_transport),
        )
        report = evaluated["report"]
        review_result = evaluated["review_result"]
        review_request = evaluated["review_request"]
        expected_hash = quality_report.canonical_report_hash(copy.deepcopy(report))
        captured_digest = (
            review_request.get("digest")
            if isinstance(review_request, Mapping)
            and isinstance(review_request.get("digest"), str)
            else None
        )
        validation = quality_report.validate_quality_report(
            copy.deepcopy(report),
            copy.deepcopy(artifact),
            [copy.deepcopy(source) for source in sources],
            bindings=bindings,
            required_points=effective_points,
            pin=self.pin,
            expected_report_hash=expected_hash,
            review_input_digest=(
                captured_digest if report.get("status") != quality_report.STATUS_FAILED else None
            ),
        )
        return {
            "report": report,
            "review_result": review_result,
            "review_request": review_request,
            "report_validation": validation,
            "extraction_calls": calls["extraction"],
            "review_calls": calls["review"],
        }

    def issues_from_round(
        self,
        *,
        artifact: Artifact,
        report: Mapping[str, Any],
        review_result: Any,
        review_request: Any,
        required_points: Sequence[Mapping[str, Any]] | None = None,
        target_words: int | None = None,
        thesis: str = "",
    ) -> list[dict[str, Any]]:
        if not isinstance(review_result, Mapping) or not isinstance(
            review_request, Mapping
        ):
            return []
        effective_points = (
            self.required_points
            if required_points is None
            else claim_review._validate_required_points(
                copy.deepcopy(list(required_points))
            )
        )
        raw_assertions = {
            item["id"]: item
            for item in review_result.get("assertion_reviews", [])
            if isinstance(item, Mapping) and isinstance(item.get("id"), str)
        }
        request_assertions = {
            item["id"]: item
            for item in review_request.get("assertions", [])
            if isinstance(item, Mapping) and isinstance(item.get("id"), str)
        }
        try:
            surface_texts = {
                surface["path"]: _extraction._surface_text(surface)
                for surface in inventory_artifact(artifact)["surfaces"]
            }
        except Exception:
            surface_texts = {}

        issues: list[dict[str, Any]] = []
        assertion_groups: dict[str, dict[str, Any]] = {}
        verdicts = report.get("verdicts") if isinstance(report, Mapping) else {}
        for entry in verdicts.get("assertions") or []:
            if entry.get("verdict") == "supported":
                continue
            raw = raw_assertions.get(entry.get("id"), {})
            request_item = request_assertions.get(entry.get("id"), {})
            surface_text = surface_texts.get(entry.get("path"), "")
            anchor = str(raw.get("text") or request_item.get("text") or "")
            sentence = ""
            if surface_text and anchor:
                span_start = max(0, min(int(entry.get("start", 0)), len(surface_text)))
                span_end = max(
                    span_start,
                    min(int(entry.get("end", len(surface_text))), len(surface_text)),
                )
                segment = surface_text[span_start:span_end]
                position = segment.find(anchor)
                if position >= 0:
                    anchor_start = span_start + position
                    sentence = _sentence_around(
                        surface_text,
                        anchor_start,
                        anchor_start + len(anchor),
                    )
            if not sentence and anchor:
                sentence = anchor
            if not sentence and surface_text:
                sentence = _sentence_around(
                    surface_text,
                    int(entry.get("start", 0)),
                    int(entry.get("end", 0)),
                )
            sentence = str(sentence)
            reason = str(raw.get("reason") or entry.get("reason") or "")
            literals = [
                str(citation.get("literal"))
                for citation in raw.get("citations", [])
                if isinstance(citation, Mapping)
                and isinstance(citation.get("literal"), str)
            ]
            citations = [
                {
                    "source_id": citation.get("source_id"),
                    "passage_id": citation.get("passage_id"),
                    "literal": citation.get("literal"),
                }
                for citation in raw.get("citations", [])
                if isinstance(citation, Mapping)
            ]
            kind = (
                "assertion_unresolved"
                if entry.get("verdict") == "unresolved"
                else "assertion_contradicted"
            )
            group = assertion_groups.get(sentence)
            if group is None:
                group = {
                    "kind": kind,
                    "id": entry.get("id"),
                    "ids": [],
                    "sentence": sentence,
                    "path": entry.get("path"),
                    "paths": [],
                    "reason": reason,
                    "reasons": [],
                    "cited_passage_literal": literals[0] if literals else "",
                    "cited_passage_literals": [],
                    "citations": [],
                    "allowed_fixes": list(ALLOWED_FIXES),
                }
                assertion_groups[sentence] = group
                issues.append(group)
            if entry.get("id") not in group["ids"]:
                group["ids"].append(entry.get("id"))
            if entry.get("path") and entry.get("path") not in group["paths"]:
                group["paths"].append(entry.get("path"))
            if reason and reason not in group["reasons"]:
                group["reasons"].append(reason)
            for literal in literals:
                if literal not in group["cited_passage_literals"]:
                    group["cited_passage_literals"].append(literal)
            group["citations"] = _unique(group["citations"] + citations)
            if not group["cited_passage_literal"] and literals:
                group["cited_passage_literal"] = literals[0]

        raw_points = {
            item["id"]: item
            for item in review_result.get("required_point_reviews", [])
            if isinstance(item, Mapping) and isinstance(item.get("id"), str)
        }
        points_by_id = {item["id"]: item for item in effective_points}
        for entry in verdicts.get("required_points") or []:
            if entry.get("verdict") != "omitted":
                continue
            raw = raw_points.get(entry.get("id"), {})
            point = points_by_id.get(entry.get("id"), {})
            description = str(point.get("description") or entry.get("id") or "")
            sentence = description
            copy_spans = raw.get("copy_spans") or []
            if isinstance(copy_spans, list):
                for span in copy_spans:
                    if not isinstance(span, Mapping):
                        continue
                    text = surface_texts.get(span.get("path"), "")
                    candidate = _sentence_around(
                        text,
                        int(span.get("start", 0)),
                        int(span.get("end", 0)),
                    )
                    if candidate:
                        sentence = candidate
                        break
            literals = [
                str(citation.get("literal"))
                for citation in raw.get("citations", [])
                if isinstance(citation, Mapping)
                and isinstance(citation.get("literal"), str)
            ]
            attribution_missing = raw.get("attribution_missing") is True
            issues.append(
                {
                    "kind": (
                        "missing_attribution"
                        if attribution_missing
                        else "required_point_missing"
                    ),
                    "id": entry.get("id"),
                    "ids": [entry.get("id")],
                    "required_point_id": entry.get("id"),
                    "required_point_description": description,
                    "sentence": sentence,
                    "path": entry.get("paths", [None])[0] if entry.get("paths") else None,
                    "paths": list(entry.get("paths") or []),
                    "reason": str(raw.get("reason") or entry.get("reason") or ""),
                    "reasons": [str(raw.get("reason") or entry.get("reason") or "")],
                    "cited_passage_literal": literals[0] if literals else "",
                    "cited_passage_literals": _unique(literals),
                    "citations": [
                        {
                            "source_id": citation.get("source_id"),
                            "passage_id": citation.get("passage_id"),
                            "literal": citation.get("literal"),
                        }
                        for citation in raw.get("citations", [])
                        if isinstance(citation, Mapping)
                    ],
                    "attribution_required": point.get("attribution_required") is True,
                    "allowed_fixes": list(ALLOWED_FIXES),
                }
            )
        issues.extend(
            _length_issues(
                artifact,
                target_words=target_words,
                required_points=effective_points,
                thesis=thesis,
            )
        )
        return issues

    @staticmethod
    def format_issue(issue: Mapping[str, Any]) -> str:
        lines: list[str] = []
        kind = issue.get("kind")
        if kind in {"length_over", "length_under"}:
            target = issue.get("target_words")
            words = issue.get("word_count")
            thesis = str(issue.get("thesis") or "").strip()
            required = [
                str(item)
                for item in (issue.get("required_points") or [])
                if str(item).strip()
            ]
            if kind == "length_over":
                instruction = (
                    f"Length correction: the draft is {words} words against a "
                    f"target of {target} words (10% tolerance). "
                    f"Write cut to {target} words: keep the thesis and every "
                    "required point, compress lists into compact references, "
                    "and drop the least decision-relevant detail. Do not add "
                    "new facts."
                )
            else:
                instruction = (
                    f"Length correction: the draft is {words} words against a "
                    f"target of {target} words (10% tolerance). "
                    f"Write to about {target} words: keep the thesis and every "
                    "required point, develop decision-relevant specifics "
                    "already in the reporting, and do not add unsupported "
                    "facts or padding."
                )
            lines.append(instruction)
            if thesis:
                lines.append("Plan thesis: " + thesis)
            if required:
                lines.append("Required points to keep: " + " | ".join(required))
            lines.append(
                f"Reviewer reason: {issue.get('reason') or ''}"
            )
            return "\n".join(lines)
        if kind in {"required_point_missing", "missing_attribution"}:
            lines.append(
                "Missing required point: "
                + str(issue.get("required_point_description") or issue.get("id") or "")
            )
            if issue.get("sentence"):
                lines.append("Flagged sentence: " + str(issue["sentence"]))
        else:
            lines.append("Flagged sentence: " + str(issue.get("sentence") or ""))
        lines.append("Reviewer reason: " + str(issue.get("reason") or ""))
        literals = issue.get("cited_passage_literals") or []
        if literals:
            lines.append("Cited passage literal: " + " | ".join(str(item) for item in literals))
        else:
            lines.append("Cited passage literal: (none)")
        lines.append(
            "Allowed fixes: " + ", ".join(str(item) for item in ALLOWED_FIXES)
        )
        return "\n".join(lines)

    def run(
        self,
        *,
        artifact: Artifact,
        sources: Sequence[Source],
        bindings_factory: Callable[[Artifact], quality_report.QualityBindings],
        max_rounds: int,
        write_correction: Callable[
            [Artifact, list[dict[str, Any]]],
            tuple[Artifact, dict[str, Any]] | Artifact,
        ],
        required_points: Sequence[Mapping[str, Any]] | None = None,
        target_words: int | None = None,
        thesis: str = "",
    ) -> dict[str, Any]:
        rounds_limit = max(0, int(max_rounds))
        effective_points = (
            self.required_points
            if required_points is None
            else claim_review._validate_required_points(
                copy.deepcopy(list(required_points))
            )
        )
        effective_target = self.target_words if target_words is None else target_words
        if effective_target is not None and (
            type(effective_target) is not int or effective_target <= 0
        ):
            raise claim_review.ClaimReviewError(
                "invalid_target_words", "target_words must be a positive integer"
            )
        current = artifact
        rounds: list[dict[str, Any]] = []
        final_report: dict[str, Any] | None = None
        final_validation: dict[str, Any] | None = None
        final_review: Any = None
        final_request: Any = None
        final_issues: list[dict[str, Any]] = []

        for round_index in range(rounds_limit + 1):
            evaluated = self.evaluate_round(
                current,
                sources,
                bindings_factory(current),
                required_points=effective_points,
            )
            report = evaluated["report"]
            validation = evaluated["report_validation"]
            review_result = evaluated["review_result"]
            review_request = evaluated["review_request"]
            counts = _verdict_counts(report)
            calls = evaluated["extraction_calls"]
            rev_calls = evaluated["review_calls"]
            extraction_call = (
                calls[0] if len(calls) == 1 else (calls or None)
            )
            review_call = (
                rev_calls[0] if len(rev_calls) == 1 else (rev_calls or None)
            )
            round_record: dict[str, Any] = {
                "round": round_index,
                "status": report.get("status"),
                "verdict_counts": counts,
                "blockers": list(report.get("blockers") or []),
                "extraction": extraction_call,
                "review": review_call,
            }
            final_report, final_validation = report, validation
            final_review, final_request = review_result, review_request
            if (
                report.get("status") == quality_report.STATUS_FAILED
                or validation.get("valid") is not True
            ):
                round_record["outcome"] = _OUTCOME_FAILED
                rounds.append(round_record)
                return {
                    "status": _OUTCOME_FAILED,
                    "artifact": current,
                    "report": report,
                    "report_validation": validation,
                    "rounds": rounds,
                    "issues": [],
                    "review_result": review_result,
                    "review_request": review_request,
                }
            issues = self.issues_from_round(
                artifact=current,
                report=report,
                review_result=review_result,
                review_request=review_request,
                required_points=effective_points,
                target_words=effective_target,
                thesis=thesis,
            )
            final_issues = issues
            round_record["issue_count"] = len(issues)
            if report.get("status") == quality_report.STATUS_FACTS_COMPLETE and not issues:
                round_record["outcome"] = _OUTCOME_REVIEWED
                rounds.append(round_record)
                return {
                    "status": _OUTCOME_REVIEWED,
                    "artifact": current,
                    "report": report,
                    "report_validation": validation,
                    "rounds": rounds,
                    "issues": [],
                    "review_result": review_result,
                    "review_request": review_request,
                }
            if not issues or round_index >= rounds_limit:
                round_record["outcome"] = _OUTCOME_NEEDS_REPORTING
                rounds.append(round_record)
                return {
                    "status": _OUTCOME_NEEDS_REPORTING,
                    "artifact": current,
                    "report": report,
                    "report_validation": validation,
                    "rounds": rounds,
                    "issues": issues,
                    "review_result": review_result,
                    "review_request": review_request,
                }
            try:
                corrected = write_correction(current, issues)
            except Exception as exc:
                round_record["outcome"] = _OUTCOME_FAILED
                round_record["correction"] = {
                    "stage": "correction",
                    "request_digest": None,
                    "response_digest": None,
                    "usage": None,
                    "finish_reason": None,
                    "issue_count": len(issues),
                    "error": "correction_failed",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
                rounds.append(round_record)
                return {
                    "status": _OUTCOME_FAILED,
                    "artifact": current,
                    "report": report,
                    "report_validation": validation,
                    "rounds": rounds,
                    "issues": issues,
                    "review_result": review_result,
                    "review_request": review_request,
                }
            if isinstance(corrected, tuple):
                next_artifact, correction_record = corrected
            else:
                next_artifact, correction_record = corrected, {
                    "stage": "correction",
                    "request_digest": None,
                    "response_digest": None,
                    "usage": None,
                    "finish_reason": None,
                    "issue_count": len(issues),
                }
            round_record["outcome"] = "corrected"
            round_record["correction"] = correction_record
            rounds.append(round_record)
            current = next_artifact

        return {
            "status": _OUTCOME_NEEDS_REPORTING,
            "artifact": current,
            "report": final_report,
            "report_validation": final_validation,
            "rounds": rounds,
            "issues": final_issues,
            "review_result": final_review,
            "review_request": final_request,
        }


__all__ = [
    "ALLOWED_FIXES",
    "ReviewStage",
    "writer_call_record",
]
