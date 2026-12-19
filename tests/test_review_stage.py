"""Pipeline stage: independent extraction, claim review and writer revision."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from editorial import deliverables
from editorial.models import Artifact, Brief, Source
from editorial.providers import extraction, quality_report, review_stage
from editorial.providers.review_stage import ReviewStage
from editorial.providers.voice import Voice
from editorial.providers.writer import OpenAIWriter
from editorial.quality_surfaces import inventory_artifact

PIN = {
    "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
    "checker": {"model": "glm-5.3-flash", "family": "zhipu"},
}
BODY = "The pool may reopen in June."
SOURCE_TEXT = BODY
POINTS = [{"id": "caveat", "description": "State when the pool may reopen."}]
SOURCE_HASH = "sha256:" + "a" * 64


def _surface_text(surface: dict) -> str:
    value = surface["value"]
    if surface["type"] == "string":
        return value
    if surface["type"] == "number":
        return json.dumps(value, ensure_ascii=False)
    if surface["type"] == "boolean":
        return "true" if value else "false"
    if surface["type"] == "null":
        return "null"
    raise AssertionError(surface["type"])


def _sources() -> list[Source]:
    return [
        Source(
            id="src_council",
            url="https://example.test/council",
            title="Council Gazette",
            text=SOURCE_TEXT,
            passages=[SOURCE_TEXT],
            passage_ids=["p_council"],
            sha256=SOURCE_HASH,
        )
    ]


def _artifact(*, body: str = BODY) -> Artifact:
    artifact = Artifact(
        id="art_review_en_r1",
        post_id="post_review",
        locale="en",
        revision=1,
        deliverable="article",
        title="Pool reopening update",
        dek="What the council said.",
        slug="pool-reopening-update",
        body_markdown=body,
        excerpt="What the council said.",
        meta_title="Pool reopening",
        meta_description="What the council said about reopening.",
        primary_keyword="pool",
        tags=["pool"],
        sources=_sources(),
    )
    artifact.document = deliverables.document_for(artifact)
    return artifact


def _bindings(artifact: Artifact) -> quality_report.QualityBindings:
    return quality_report.QualityBindings(
        commission_digest="sha256:" + "1" * 64,
        packet_digest="sha256:" + "2" * 64,
        manifest_id="manifest_1",
        manifest_hash="sha256:" + "3" * 64,
        tenant="tenant_review",
        post_id=artifact.post_id or "post_review",
        locale=artifact.locale,
        artifact_id=artifact.id,
        artifact_revision=artifact.revision,
    )


def _routing() -> dict:
    return {"checker": dict(PIN["checker"]), "finish": "complete"}


def _extraction_envelope(request: dict) -> dict:
    surfaces = []
    for surface in request["surfaces"]:
        text = _surface_text(surface)
        if surface["path"].endswith("body_markdown"):
            segments = [
                {
                    "classification": "assertive",
                    "text": text,
                    "assertions": [{"text": text}],
                }
            ]
        else:
            segments = [
                {
                    "classification": "nonassertive",
                    "text": text,
                    "reason": "label",
                }
            ]
        surfaces.append({"path": surface["path"], "segments": segments})
    response = {
        "version": request["version"],
        "digest": request["digest"],
        "surfaces": surfaces,
    }
    return {
        "raw": json.dumps(response, ensure_ascii=False),
        "routing": _routing(),
    }


class _Transport:
    def __init__(self, factory):
        self.factory = factory
        self.calls: list[dict] = []
        self.usage = None
        self.finish_reason = None

    def __call__(self, request: dict) -> dict:
        request = copy.deepcopy(request)
        self.calls.append(request)
        return self.factory(request, len(self.calls) - 1)


def _cite_literal(request: dict) -> list[dict]:
    source = request["sources"][0]
    passage = source["passages"][0]
    literal = passage["text"][: max(1, min(len(passage["text"]), 30))]
    return [
        {
            "source_id": source["id"],
            "passage_id": passage["passage_id"],
            "literal": literal,
        }
    ]


def _assertion_review(request: dict, assertion_id: str, verdict: str, reason: str) -> dict:
    citations = _cite_literal(request)
    if verdict == "unresolved":
        citations = []
    return {
        "id": assertion_id,
        "verdict": verdict,
        "reason": reason,
        "scope": {"status": "not_applicable", "reason": "Test review."},
        "certainty": {"status": "not_applicable", "reason": "Test review."},
        "inference": {"status": "not_applicable", "reason": "Test review."},
        "citations": citations,
    }


def _point_present(request: dict, body: str | None = None) -> dict:
    body = body or BODY
    text_surface = next(
        surface
        for surface in request["surfaces"]
        if surface["type"] == "string" and surface["value"] == body
    )
    return {
        "verdict": "present",
        "reason": "The draft states the required point.",
        "citations": _cite_literal(request),
        "copy_spans": [
            {
                "path": text_surface["path"],
                "literal": body,
            }
        ],
    }


def _review_envelope(request: dict, *, verdict: str, reason: str, point: dict | None = None) -> dict:
    assertions = [
        _assertion_review(request, assertion["id"], verdict, reason)
        for assertion in request["assertions"]
    ]
    points = []
    for required in request["required_points"]:
        spec = (point or _point_present(request)).copy()
        points.append({"id": required["id"], **spec})
    response = {
        "version": request["version"],
        "digest": request["digest"],
        "assertions": assertions,
        "required_points": points,
    }
    return {
        "raw": json.dumps(response, ensure_ascii=False),
        "routing": _routing(),
    }


def _revise(artifact: Artifact) -> Artifact:
    revised = artifact.model_copy(deep=True)
    revised.revision = artifact.revision + 1
    revised.id = f"{artifact.id.rsplit('_r', 1)[0]}_r{revised.revision}"
    revised.document = deliverables.document_for(revised)
    return revised


def test_review_stage_passes_after_one_writer_correction_round():
    artifact = _artifact()
    extraction = _Transport(lambda request, index: _extraction_envelope(request))
    review = _Transport(
        lambda request, index: _review_envelope(
            request,
            verdict=(
                "unresolved"
                if index == 0
                else "supported"
            ),
            reason=(
                "The reviewed passage does not state the date."
                if index == 0
                else "The cited passage directly states this."
            ),
        )
    )
    # Expose transport metrics as a real adapter does.
    extraction.usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    extraction.finish_reason = "stop"
    review.usage = {"prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18}
    review.finish_reason = "stop"

    corrections: list[dict] = []

    def write_correction(previous: Artifact, issues: list[dict]) -> tuple[Artifact, dict]:
        corrections.append({"artifact": previous, "issues": copy.deepcopy(issues)})
        revised = _revise(previous)
        return revised, {
            "stage": "correction",
            "request_digest": "sha256:" + "4" * 64,
            "response_digest": "sha256:" + "5" * 64,
            "usage": {"prompt_tokens": 21, "completion_tokens": 9, "total_tokens": 30},
            "finish_reason": "stop",
            "issue_count": len(issues),
        }

    stage = ReviewStage(
        pin=PIN,
        required_points=POINTS,
        extraction_transport=extraction,
        review_transport=review,
    )
    result = stage.run(
        artifact=artifact,
        sources=_sources(),
        bindings_factory=_bindings,
        max_rounds=2,
        write_correction=write_correction,
    )

    assert result["status"] == "reviewed"
    assert result["artifact"].revision == 2
    assert result["issues"] == []
    assert len(corrections) == 1
    correction_issues = corrections[0]["issues"]
    assert len(correction_issues) == 1
    issue = correction_issues[0]
    assert issue["sentence"] == BODY
    assert issue["reason"] == "The reviewed passage does not state the date."
    assert issue["allowed_fixes"] == list(review_stage.ALLOWED_FIXES)
    assert len(result["rounds"]) == 2
    assert result["rounds"][0]["outcome"] == "corrected"
    assert result["rounds"][1]["outcome"] == "reviewed"
    assert result["rounds"][0]["extraction"]["usage"] == extraction.usage
    assert result["rounds"][0]["extraction"]["finish_reason"] == "stop"
    assert result["rounds"][0]["review"]["usage"] == review.usage
    assert result["rounds"][0]["review"]["finish_reason"] == "stop"
    assert result["rounds"][0]["verdict_counts"]["assertions"]["unresolved"] == 2
    assert result["rounds"][0]["correction"]["issue_count"] == 1
    assert result["rounds"][0]["correction"]["usage"]["total_tokens"] == 30
    assert len(extraction.calls) == 2
    assert len(review.calls) == 2
    for round_record in result["rounds"]:
        assert round_record["extraction"]["request_digest"].startswith("sha256:")
        assert round_record["extraction"]["response_digest"].startswith("sha256:")
        assert round_record["review"]["request_digest"].startswith("sha256:")
        assert round_record["review"]["response_digest"].startswith("sha256:")


def test_review_stage_holds_needs_reporting_after_max_correction_rounds():
    artifact = _artifact()
    extraction = _Transport(lambda request, index: _extraction_envelope(request))
    review = _Transport(
        lambda request, index: _review_envelope(
            request,
            verdict="unresolved",
            reason="Still not established by the cited passage.",
        )
    )
    corrections = 0

    def write_correction(previous: Artifact, issues: list[dict]) -> Artifact:
        nonlocal corrections
        corrections += 1
        return _revise(previous)

    stage = ReviewStage(
        pin=PIN,
        required_points=POINTS,
        extraction_transport=extraction,
        review_transport=review,
    )
    result = stage.run(
        artifact=artifact,
        sources=_sources(),
        bindings_factory=_bindings,
        max_rounds=2,
        write_correction=write_correction,
    )

    assert result["status"] == "needs_reporting"
    assert corrections == 2
    assert len(extraction.calls) == 3
    assert len(review.calls) == 3
    assert len(result["rounds"]) == 3
    assert [row["outcome"] for row in result["rounds"]] == [
        "corrected",
        "corrected",
        "needs_reporting",
    ]
    assert result["artifact"].revision == 3
    assert len(result["issues"]) == 1
    assert result["issues"][0]["sentence"] == BODY
    assert result["issues"][0]["reason"] == "Still not established by the cited passage."


def test_review_stage_envelope_failure_is_failed_and_never_revised():
    artifact = _artifact()
    extraction = _Transport(
        lambda request, index: {
            "raw": "{broken",
            "routing": _routing(),
        }
    )
    review = _Transport(
        lambda request, index: _review_envelope(
            request, verdict="supported", reason="unused"
        )
    )
    called = False

    def write_correction(previous: Artifact, issues: list[dict]) -> Artifact:
        nonlocal called
        called = True
        return _revise(previous)

    stage = ReviewStage(
        pin=PIN,
        required_points=POINTS,
        extraction_transport=extraction,
        review_transport=review,
    )
    result = stage.run(
        artifact=artifact,
        sources=_sources(),
        bindings_factory=_bindings,
        max_rounds=2,
        write_correction=write_correction,
    )

    assert result["status"] == "failed"
    assert called is False
    assert len(review.calls) == 0
    assert len(result["rounds"]) == 1
    assert result["rounds"][0]["outcome"] == "failed"
    assert "malformed_json" in result["rounds"][0]["blockers"]
    assert result["artifact"].revision == 1


def test_review_stage_missing_attribution_triggers_writer_correction():
    sources = _sources()
    artifact = _artifact()
    point = {
        "id": "caveat",
        "description": "State when the pool may reopen.",
        "attribution_required": True,
        "attribution": "Council Gazette",
    }
    extraction = _Transport(lambda request, index: _extraction_envelope(request))
    review = _Transport(
        lambda request, index: _review_envelope(
            request,
            verdict="supported",
            reason="The cited passage directly states this.",
            point=_point_present(request),
        )
    )
    seen: list[dict] = []

    def write_correction(previous: Artifact, issues: list[dict]) -> Artifact:
        seen.append(copy.deepcopy(issues))
        return _revise(previous)

    stage = ReviewStage(
        pin=PIN,
        required_points=[point],
        extraction_transport=extraction,
        review_transport=review,
    )
    result = stage.run(
        artifact=artifact,
        sources=sources,
        bindings_factory=_bindings,
        max_rounds=1,
        write_correction=write_correction,
    )

    assert result["status"] == "needs_reporting"
    assert len(seen) == 1
    issue = seen[0][0]
    assert issue["kind"] == "missing_attribution"
    assert issue["attribution_required"] is True
    assert issue["required_point_description"] == point["description"]
    assert "missing attribution" in issue["reason"]
    assert issue["allowed_fixes"] == list(review_stage.ALLOWED_FIXES)


def test_saved_run4c_editorial_b_review_round_has_exactly_two_deduped_sentences():
    fixture = json.loads(
        (
            Path(__file__).resolve().parent
            / "fixtures"
            / "run4c_editorial_b_review.json"
        ).read_text(encoding="utf-8")
    )
    artifact = Artifact.model_validate(fixture["artifact"])
    artifact.document = deliverables.document_for(artifact)
    sources = [source.model_copy(deep=True) for source in artifact.sources]
    saved_extraction = fixture["extraction_response_content"]
    saved_extraction_json = json.loads(saved_extraction)
    assert inventory_artifact(artifact)["digest"] == saved_extraction_json["digest"]

    def extraction_transport(request: dict) -> dict:
        return {
            "raw": saved_extraction,
            "routing": {
                "checker": dict(fixture["pin"]["checker"]),
                "finish": "complete",
            },
        }

    def review_transport(request: dict) -> dict:
        # Feed the saved run response verbatim, still bound to the pre-dedupe
        # request digest and its 126 assertions. The strict review parser must
        # validate it against the reconstructed legacy request and map only
        # the canonical verdicts onto this deduped request.
        return {
            "raw": fixture["review_response_content"],
            "routing": {
                "checker": dict(fixture["pin"]["checker"]),
                "finish": "complete",
            },
        }

    def bindings_for(current: Artifact) -> quality_report.QualityBindings:
        saved = fixture["saved_bindings"]
        return quality_report.QualityBindings(
            commission_digest=saved["commission_digest"],
            packet_digest=saved["packet_digest"],
            manifest_id=saved["manifest_id"],
            manifest_hash=saved["manifest_hash"],
            tenant=saved["tenant"],
            post_id=current.post_id or saved["post"],
            locale=current.locale,
            artifact_id=current.id,
            artifact_revision=current.revision,
        )

    corrections: list[list[dict]] = []

    def write_correction(previous: Artifact, issues: list[dict]) -> Artifact:
        corrections.append(copy.deepcopy(issues))
        revised = previous.model_copy(deep=True)
        revised.revision += 1
        revised.id = f"{previous.id.rsplit('_r', 1)[0]}_r{revised.revision}"
        revised.document = deliverables.document_for(revised)
        return revised

    stage = ReviewStage(
        pin=fixture["pin"],
        required_points=fixture["required_points"],
        extraction_transport=extraction_transport,
        review_transport=review_transport,
    )
    result = stage.run(
        artifact=artifact,
        sources=sources,
        bindings_factory=bindings_for,
        max_rounds=1,
        write_correction=write_correction,
    )

    assert result["status"] == "needs_reporting"
    assert len(corrections) == 1
    # The correction carries the round's fact issues and, in the same pass, any
    # deterministic style issues the lint finds in this saved draft.
    style_issues = [
        issue for issue in corrections[0] if issue.get("style") is True
    ]
    issues = [issue for issue in corrections[0] if not issue.get("style")]
    assert len(issues) == 2
    assert style_issues
    assert all(issue["kind"].startswith("prose_") for issue in style_issues)
    sentences = [issue["sentence"] for issue in issues]
    assert sentences == [
        "La Jornada reported that the state environmental prosecutor, the PPA of Quintana Roo, closed Aldea Mayab on December 3, 2026.",
        "A buyer who checks Gran Ciudad Mujeres, Privada El Diamante, Aldea Calakmul, La Ceiba, Privadas Tolteca or Privadas Azteca against those lists will find them there, which is a different starting position from a buyer who relies on the sales office.",
    ]
    for issue in issues:
        assert issue["paths"] == ["/body_markdown", "/document/body_markdown"]
        assert len(issue["ids"]) == 2
        assert issue["reason"]
        assert issue["cited_passage_literal"]
        assert issue["allowed_fixes"] == [
            "correct to evidence",
            "add attribution",
            "narrow to source",
            "delete",
        ]
    assert "does not state a December 3, 2026 date" in issues[0]["reason"]
    assert "Privadas Tolteca and Privadas Azteca" in issues[1]["reason"]
    assert "Privadas Tolteca y Azteca" in " | ".join(
        issues[1]["cited_passage_literals"]
    )
    # The reported verdicts map back to both identical surface paths.
    report = result["report"]
    assert report["status"] == "needs_reporting"
    assert len(result["issues"]) == 2
    assert len(result["rounds"]) == 2
    assert result["rounds"][0]["outcome"] == "corrected"
    assert result["rounds"][1]["outcome"] == "needs_reporting"
    assert result["rounds"][0]["verdict_counts"]["assertions"]["unresolved"] == 4


def test_review_stage_records_correction_exception_type_and_message():
    artifact = _artifact()
    extraction = _Transport(lambda request, index: _extraction_envelope(request))
    review = _Transport(
        lambda request, index: _review_envelope(
            request,
            verdict="unresolved",
            reason="The reviewed passage does not state the date.",
        )
    )

    def write_correction(previous: Artifact, issues: list[dict]) -> Artifact:
        raise RuntimeError("writer transport rejected the correction")

    stage = ReviewStage(
        pin=PIN,
        required_points=POINTS,
        extraction_transport=extraction,
        review_transport=review,
    )
    result = stage.run(
        artifact=artifact,
        sources=_sources(),
        bindings_factory=_bindings,
        max_rounds=2,
        write_correction=write_correction,
    )

    assert result["status"] == "failed"
    assert result["artifact"].revision == 1
    assert len(result["rounds"]) == 1
    round_record = result["rounds"][0]
    assert round_record["outcome"] == "failed"
    assert round_record["correction"] == {
        "stage": "correction",
        "request_digest": None,
        "response_digest": None,
        "usage": None,
        "finish_reason": None,
        "issue_count": 1,
        "error": "correction_failed",
        "error_type": "RuntimeError",
        "error_message": "writer transport rejected the correction",
    }


def test_saved_run5_review_reaches_writer_correction_and_ends_needs_reporting():
    fixture = json.loads(
        (
            Path(__file__).resolve().parent
            / "fixtures"
            / "run5_editorial_review.json"
        ).read_text(encoding="utf-8")
    )
    artifact = Artifact.model_validate(fixture["artifact"])
    artifact.document = deliverables.document_for(artifact)
    sources = [source.model_copy(deep=True) for source in artifact.sources]
    for source in sources:
        source.text = "\n\n".join(source.passages)
    pin = fixture["pin"]
    routing = {"checker": dict(pin["checker"]), "finish": "complete"}
    extraction_calls: list[dict] = []
    review_calls: list[dict] = []

    def extraction_transport(request: dict) -> dict:
        extraction_calls.append(copy.deepcopy(request))
        return {
            "raw": fixture["extraction_response_content"],
            "routing": copy.deepcopy(routing),
        }

    def review_transport(request: dict) -> dict:
        review_calls.append(copy.deepcopy(request))
        return {
            "raw": fixture["review_response_content"],
            "routing": copy.deepcopy(routing),
        }

    class WriterTransport:
        authorized = True
        metered = True
        max_output_tokens = 96000

        def __init__(self) -> None:
            self.calls: list[dict] = []

        def __call__(self, request: dict) -> dict:
            self.calls.append(copy.deepcopy(request))
            return copy.deepcopy(fixture["writer_response"])

    writer_transport = WriterTransport()
    writer = OpenAIWriter(
        model="custom-opencode-go/deepseek-v4.1-flash",
        providers=[],
        model_transport=writer_transport,
    )
    brief = Brief.model_validate(
        {
            "tenant": fixture["bindings"]["tenant"],
            "mode": "brief",
            "locales": ["en"],
            "topic": {"question": "What changed in the enforcement record?"},
            "policy": {"fact_check_rounds": 1},
        }
    )
    voice = Voice(
        id="susi",
        name="Susi MacDonald",
        guidance="Write clearly.",
        banned=[],
        locale_guidance={},
        identity="You are Susi MacDonald.",
    )
    seen_issues: list[list[dict]] = []

    def write_correction(previous: Artifact, issues: list[dict]):
        seen_issues.append(copy.deepcopy(issues))
        formatted = [ReviewStage.format_issue(issue) for issue in issues]
        revised = writer.write(
            brief=brief,
            voice=voice,
            locale="en",
            sources=[source.model_copy(deep=True) for source in sources],
            previous=previous,
            issues=formatted,
        )
        revised.revision = previous.revision + 1
        revised.id = f"art_{previous.post_id}_en_r{revised.revision}"
        revised.post_id = previous.post_id
        revised.deliverable = "article"
        revised.role = "original"
        revised.parent_hash = ""
        revised.coverage = previous.coverage.model_copy(deep=True)
        editorial = copy.deepcopy(previous.editorial)
        editorial.update(copy.deepcopy(revised.editorial))
        revised.editorial = editorial
        revised.status = "held"
        revised.document = deliverables.document_for(revised)
        return revised, review_stage.writer_call_record(writer, issues=issues)

    def bindings_for(current: Artifact) -> quality_report.QualityBindings:
        saved = fixture["bindings"]
        return quality_report.QualityBindings(
            commission_digest=saved["commission_digest"],
            packet_digest=saved["packet_digest"],
            manifest_id=saved["manifest_id"],
            manifest_hash=saved["manifest_hash"],
            tenant=saved["tenant"],
            post_id=current.post_id or saved["post"],
            locale=current.locale,
            artifact_id=current.id,
            artifact_revision=current.revision,
        )

    stage = ReviewStage(
        pin=pin,
        required_points=fixture["required_points"],
        extraction_transport=extraction_transport,
        review_transport=review_transport,
    )
    result = stage.run(
        artifact=artifact,
        sources=sources,
        bindings_factory=bindings_for,
        max_rounds=1,
        write_correction=write_correction,
    )

    assert result["status"] == "needs_reporting"
    assert [row["outcome"] for row in result["rounds"]] == [
        "corrected",
        "needs_reporting",
    ]
    assert result["rounds"][0]["verdict_counts"]["assertions"] == {
        "supported": 146,
        "contradicted": 0,
        "unresolved": 0,
    }
    assert result["rounds"][0]["issue_count"] == 1
    correction = result["rounds"][0]["correction"]
    assert correction["stage"] == "correction"
    assert result["rounds"][0]["style_warning_count"] > 0
    assert correction["issue_count"] == 1 + result["rounds"][0]["style_warning_count"]
    assert correction["request_digest"].startswith("sha256:")
    assert correction["response_digest"].startswith("sha256:")
    assert "error_type" not in correction
    assert "error_message" not in correction
    assert len(seen_issues) == 1
    fact_issues = [issue for issue in seen_issues[0] if not issue.get("style")]
    style_issues = [issue for issue in seen_issues[0] if issue.get("style")]
    assert len(fact_issues) == 1
    assert fact_issues[0]["kind"] in {
        "required_point_missing",
        "missing_attribution",
    }
    assert style_issues
    assert all(issue["kind"].startswith("prose_") for issue in style_issues)
    assert all(
        ReviewStage.format_issue(issue).startswith("Style correction: ")
        for issue in style_issues
    )
    assert len(writer_transport.calls) == 1
    writer_request = writer_transport.calls[0]
    assert "Flagged sentence:" in writer_request["user"]
    assert "Your previous document:" in writer_request["user"]
    assert len(extraction_calls) == 2
    assert len(review_calls) == 2


def _body_from_request(request: dict) -> str:
    return next(
        surface["value"]
        for surface in request["surfaces"]
        if surface["path"] == "/body_markdown"
    )


def _with_body(artifact: Artifact, body: str) -> Artifact:
    revised = artifact.model_copy(deep=True)
    revised.revision += 1
    revised.id = f"{artifact.id.rsplit('_r', 1)[0]}_r{revised.revision}"
    revised.body_markdown = body
    revised.document = deliverables.document_for(revised)
    return revised


def test_length_over_is_a_review_issue_and_correction_requests_a_cut():
    long_body = " ".join(["The pool may reopen in June."] * 20)
    assert len(long_body.split()) == 120
    artifact = _artifact(body=long_body)
    extraction = _Transport(lambda request, index: _extraction_envelope(request))

    def review_factory(request: dict, index: int) -> dict:
        return _review_envelope(
            request,
            verdict="supported",
            reason="The cited passage states the point.",
            point=_point_present(request, body=_body_from_request(request)),
        )

    review = _Transport(review_factory)
    corrections: list[dict] = []

    def write_correction(previous: Artifact, issues: list[dict]) -> tuple[Artifact, dict]:
        corrections.append({"artifact": previous, "issues": copy.deepcopy(issues)})
        shorter = " ".join(["The pool may reopen in June."] * 3)
        revised = _with_body(previous, shorter)
        return revised, {
            "stage": "correction",
            "request_digest": "sha256:" + "6" * 64,
            "response_digest": "sha256:" + "7" * 64,
            "usage": {"total_tokens": 10},
            "finish_reason": "stop",
            "issue_count": len(issues),
        }

    stage = ReviewStage(
        pin=PIN,
        required_points=POINTS,
        extraction_transport=extraction,
        review_transport=review,
    )
    result = stage.run(
        artifact=artifact,
        sources=_sources(),
        bindings_factory=_bindings,
        max_rounds=1,
        write_correction=write_correction,
        target_words=20,
        thesis="Pool reopening depends on inspection.",
    )

    assert result["status"] == "reviewed"
    assert len(corrections) == 1
    issues = [issue for issue in corrections[0]["issues"] if not issue.get("style")]
    assert len(issues) == 1
    issue = issues[0]
    assert issue["kind"] == "length_over"
    assert issue["word_count"] == 120
    assert issue["target_words"] == 20
    assert issue["tolerance"] == 0.15
    assert issue["thesis"] == "Pool reopening depends on inspection."
    assert issue["required_points"] == ["State when the pool may reopen."]
    assert "120 words against a target of 20 words (15% tolerance)" in issue["reason"]
    formatted = ReviewStage.format_issue(issue)
    assert "Write cut to 20 words" in formatted
    assert "keep the thesis and every required point" in formatted
    assert "compress lists into compact references" in formatted
    assert "drop the least decision-relevant detail" in formatted
    assert "Plan thesis: Pool reopening depends on inspection." in formatted
    assert "Required points to keep: State when the pool may reopen." in formatted
    assert result["rounds"][0]["outcome"] == "corrected"
    assert result["rounds"][1]["outcome"] == "reviewed"


def test_length_under_is_a_review_issue_without_a_correction_round():
    artifact = _artifact()
    extraction = _Transport(lambda request, index: _extraction_envelope(request))
    review = _Transport(
        lambda request, index: _review_envelope(
            request,
            verdict="supported",
            reason="The cited passage states the point.",
            point=_point_present(request),
        )
    )
    stage = ReviewStage(
        pin=PIN,
        required_points=POINTS,
        extraction_transport=extraction,
        review_transport=review,
    )
    result = stage.run(
        artifact=artifact,
        sources=_sources(),
        bindings_factory=_bindings,
        max_rounds=0,
        write_correction=lambda previous, issues: _revise(previous),
        target_words=100,
        thesis="Pool reopening depends on inspection.",
    )

    assert result["status"] == "reviewed"
    assert result["issues"] == []
    assert len(result["style_warnings"]) == 1
    issue = result["style_warnings"][0]
    assert issue["kind"] == "length_under"
    assert issue["word_count"] == 6
    assert issue["target_words"] == 100
    formatted = ReviewStage.format_issue(issue)
    assert "Write to about 100 words" in formatted
    assert "keep the thesis and every required point" in formatted
    assert "do not add unsupported facts or padding" in formatted


def test_origin_attribution_satisfies_required_point_attribution():
    body = "Council Press Office says the pool may reopen in June."
    artifact = _artifact(body=body)
    point = {
        "id": "caveat",
        "description": "State when the pool may reopen.",
        "attribution_required": True,
        "attribution": "Council Gazette (origin: Council Press Office)",
    }
    extraction = _Transport(lambda request, index: _extraction_envelope(request))
    review = _Transport(
        lambda request, index: _review_envelope(
            request,
            verdict="supported",
            reason="The cited passage states the point.",
            point=_point_present(request, body=_body_from_request(request)),
        )
    )
    corrections: list[list[dict]] = []

    def write_correction(previous: Artifact, issues: list[dict]) -> Artifact:
        corrections.append(copy.deepcopy(issues))
        return _revise(previous)

    stage = ReviewStage(
        pin=PIN,
        required_points=[point],
        extraction_transport=extraction,
        review_transport=review,
    )
    result = stage.run(
        artifact=artifact,
        sources=_sources(),
        bindings_factory=_bindings,
        max_rounds=1,
        write_correction=write_correction,
    )

    assert result["status"] == "reviewed"
    assert result["issues"] == []
    assert corrections == []
    assert len(result["rounds"]) == 1
    assert result["rounds"][0]["verdict_counts"]["required_points"]["present"] == 1


def test_per_run_required_points_from_plan_override_stage_defaults():
    artifact = _artifact()
    extraction = _Transport(lambda request, index: _extraction_envelope(request))
    review = _Transport(
        lambda request, index: _review_envelope(
            request,
            verdict="supported",
            reason="The cited passage states the point.",
            point=_point_present(request),
        )
    )
    stage = ReviewStage(
        pin=PIN,
        required_points=POINTS,
        extraction_transport=extraction,
        review_transport=review,
    )
    plan_points = [
        {
            "id": "plan_point",
            "description": "Keep the May opening month and the inspection condition.",
        }
    ]
    result = stage.run(
        artifact=artifact,
        sources=_sources(),
        bindings_factory=_bindings,
        max_rounds=0,
        write_correction=lambda previous, issues: _revise(previous),
        required_points=plan_points,
        target_words=6,
        thesis="Pool reopening depends on inspection.",
    )
    assert result["status"] == "reviewed"
    assert len(review.calls) == 1
    assert review.calls[0]["required_points"] == plan_points
    assert review.calls[0]["required_points"] != POINTS


def test_saved_run6_draft_reports_repeated_phrase_publisher_openings_and_name_list():
    fixture = json.loads(
        (
            Path(__file__).resolve().parent / "fixtures" / "run6_draft_en.json"
        ).read_text(encoding="utf-8")
    )
    draft = fixture["drafts"][0]
    assert draft["status"] == "held"
    sources = [
        Source(id=f"src_run6_{index}", publisher=publisher)
        for index, publisher in enumerate(fixture["publishers"])
    ]
    artifact = _artifact(body=draft["body_markdown"]).model_copy(
        update={"id": draft["id"], "sources": sources}
    )

    issues = review_stage.prose_lint_issues(artifact, sources=sources, findings=[])

    kinds = [issue["kind"] for issue in issues]
    assert "prose_repeated_phrase" in kinds
    assert "prose_publisher_opening" in kinds
    assert "prose_name_list" in kinds
    repeated = [
        issue["reason"] for issue in issues if issue["kind"] == "prose_repeated_phrase"
    ]
    assert any("in the material i reviewed" in reason for reason in repeated)
    openings = next(
        issue for issue in issues if issue["kind"] == "prose_publisher_opening"
    )
    assert "sentences open with a publisher name" in openings["reason"]
    assert "La Jornada" in openings["reason"]
    assert "PorEsto!" in openings["reason"]
    name_lists = [
        issue["reason"] for issue in issues if issue["kind"] == "prose_name_list"
    ]
    assert any("21 proper names" in reason for reason in name_lists)
    for issue in issues:
        assert issue["style"] is True
        assert issue["paths"] == ["/body_markdown"]
        assert issue["cited_passage_literals"] == []
        assert issue["citations"] == []


def test_facts_complete_draft_with_only_style_issues_is_reviewed_with_warnings():
    body = " ".join(["The pool may reopen in June."] * 4)
    artifact = _artifact(body=body)
    extraction = _Transport(lambda request, index: _extraction_envelope(request))
    review = _Transport(
        lambda request, index: _review_envelope(
            request,
            verdict="supported",
            reason="The cited passage states the point.",
            point=_point_present(request, body=body),
        )
    )
    stage = ReviewStage(
        pin=PIN,
        required_points=POINTS,
        extraction_transport=extraction,
        review_transport=review,
    )
    result = stage.run(
        artifact=artifact,
        sources=_sources(),
        bindings_factory=_bindings,
        max_rounds=0,
        write_correction=lambda previous, issues: _revise(previous),
    )

    assert result["status"] == "reviewed"
    assert result["issues"] == []
    warnings = result["style_warnings"]
    assert warnings
    assert {warning["kind"] for warning in warnings} == {"prose_repeated_phrase"}
    assert any("the pool may reopen in june" in warning["reason"] for warning in warnings)
    assert result["rounds"][-1]["outcome"] == "reviewed"
    assert result["rounds"][-1]["style_warnings"] == len(warnings)


def test_prose_lint_flags_a_paragraph_over_the_word_limit():
    words = [f"term{index}x" for index in range(180)]
    body = " ".join(words[:90]) + ". " + " ".join(words[90:]) + "."
    issues = review_stage.prose_lint_issues(_artifact(body=body))
    kinds = [issue["kind"] for issue in issues]
    assert kinds == ["prose_long_paragraph"]
    assert "180 words" in issues[0]["reason"]
    assert issues[0]["sentence"].startswith("term0x")


def test_prose_lint_leaves_a_quiet_draft_alone():
    body = (
        "The pool may reopen in June, the state water agency said.\n\n"
        "Residents should confirm the notice before paying a fee.\n\n"
        "The agency added that inspections continue through July."
    )
    assert review_stage.prose_lint_issues(_artifact(body=body)) == []


def test_saved_run7_regressions_fall_back_to_the_fact_complete_revision():
    fixture = json.loads(
        (
            Path(__file__).resolve().parent
            / "fixtures"
            / "run7_editorial_review.json"
        ).read_text(encoding="utf-8")
    )
    bodies = fixture["bodies"]
    pin = fixture["pin"]
    points = [copy.deepcopy(point) for point in fixture["required_points"]]
    sources = [Source.model_validate(item) for item in fixture["sources"]]
    artifact = Artifact.model_validate(fixture["artifact"])
    artifact.sources = sources
    artifact.document = deliverables.document_for(artifact)
    style_line = (
        "do not remove, add or alter any factual content or attribution; "
        "only rephrase, merge, split or cut repetition"
    )

    def body_of(request: dict) -> str:
        return next(
            surface["value"]
            for surface in request["surfaces"]
            if surface["type"] == "string"
            and surface["path"].endswith("body_markdown")
        )

    # The corrected draft dropped every publisher opening, so each point that
    # requires attribution is now omitted.
    omitted = {
        point["id"]
        for point in points
        if point.get("attribution_required") is True
        and (point.get("attribution") or "").split("(")[0].strip().casefold()
        not in bodies["r2"].casefold()
    }
    assert len(omitted) == 9

    extraction_bodies: list[str] = []

    def extraction_transport(request: dict) -> dict:
        body = body_of(request)
        extraction_bodies.append(body)
        if body == bodies["r3"]:
            raise extraction.ExtractionError(
                "unchecked_span",
                "extractor could not place a trailing span",
                "/body_markdown",
            )
        return _extraction_envelope(request)

    review_bodies: list[str] = []

    def review_transport(request: dict) -> dict:
        body = body_of(request)
        review_bodies.append(body)
        assertions = [
            _assertion_review(
                request,
                assertion["id"],
                "supported",
                "The cited passage states this.",
            )
            for assertion in request["assertions"]
        ]
        reviewed = []
        for point in request["required_points"]:
            if body == bodies["r2"] and point["id"] in omitted:
                reviewed.append(
                    {
                        "id": point["id"],
                        "verdict": "omitted",
                        "reason": "The corrected draft no longer names the source.",
                        "citations": [],
                        "copy_spans": [],
                    }
                )
                continue
            reviewed.append(
                {"id": point["id"], **_point_present(request, body=body)}
            )
        response = {
            "version": request["version"],
            "digest": request["digest"],
            "assertions": assertions,
            "required_points": reviewed,
        }
        return {
            "raw": json.dumps(response, ensure_ascii=False),
            "routing": _routing(),
        }

    correction_bodies = [bodies["r2"], bodies["r3"]]
    corrections: list[dict] = []

    def write_correction(previous: Artifact, issues: list[dict]):
        corrections.append(
            {"artifact": previous, "issues": copy.deepcopy(issues)}
        )
        revised = _revise(previous)
        revised.body_markdown = correction_bodies[len(corrections) - 1]
        revised.document = deliverables.document_for(revised)
        return revised, {
            "stage": "correction",
            "request_digest": "sha256:" + "4" * 64,
            "response_digest": "sha256:" + "5" * 64,
            "usage": {"prompt_tokens": 21, "completion_tokens": 9, "total_tokens": 30},
            "finish_reason": "stop",
            "issue_count": len(issues),
        }

    def bindings_for(current: Artifact) -> quality_report.QualityBindings:
        return _bindings(current)

    stage = ReviewStage(
        pin=pin,
        required_points=points,
        extraction_transport=extraction_transport,
        review_transport=review_transport,
    )
    result = stage.run(
        artifact=artifact,
        sources=sources,
        bindings_factory=bindings_for,
        max_rounds=2,
        write_correction=write_correction,
        target_words=fixture["target_words"],
        thesis=fixture["thesis"],
    )

    # The fact-complete first revision is the artifact that ships.
    assert result["status"] == "reviewed"
    assert result["artifact"].id == artifact.id
    assert result["artifact"].revision == 1
    assert result["artifact"].body_markdown == bodies["r1"]
    assert result["issues"] == []
    assert result["report"]["status"] == "facts_complete"
    warning_kinds = [warning["kind"] for warning in result["style_warnings"]]
    assert "length_under" in warning_kinds
    assert "prose_publisher_opening" in warning_kinds
    assert "prose_name_list" in warning_kinds

    rounds = result["rounds"]
    assert [row["outcome"] for row in rounds] == [
        "corrected",
        "discarded",
        "discarded",
    ]
    assert rounds[0]["status"] == "facts_complete"
    assert rounds[0]["issue_count"] == 1
    assert rounds[0]["style_warning_count"] == 6
    assert rounds[1]["status"] == "needs_edit"
    assert rounds[1]["discarded_reason"] == "review_regression"
    assert rounds[1]["retry"] is True
    assert (
        rounds[1]["verdict_counts"]["required_points"]["omitted"] == len(omitted)
    )
    assert rounds[1]["review"]["response_digest"].startswith("sha256:")
    assert rounds[2]["status"] == "failed"
    assert rounds[2]["blockers"] == ["unchecked_span"]
    assert rounds[2]["discarded_reason"] == "review_failed"
    assert rounds[2]["review"] is None
    assert len(rounds[2]["extraction"]) == 2
    assert all(
        call["response_digest"] is None for call in rounds[2]["extraction"]
    )

    # r1, r2, then both r3 attempts: the extraction failure was retried once.
    assert extraction_bodies == [
        bodies["r1"],
        bodies["r2"],
        bodies["r3"],
        bodies["r3"],
    ]
    assert review_bodies == [bodies["r1"], bodies["r2"]]

    # The style round and its retry were both issued from the fact-complete
    # revision, and both carried the no-factual-change instruction.
    assert len(corrections) == 2
    assert [item["artifact"].id for item in corrections] == [
        artifact.id,
        artifact.id,
    ]
    assert len(corrections[0]["issues"]) == 6
    for correction in corrections:
        for issue in correction["issues"]:
            assert issue["style_only"] is True
            assert issue["kind"].startswith("prose_")
            formatted = ReviewStage.format_issue(issue)
            assert formatted.startswith("Style correction: ")
            assert style_line in formatted
