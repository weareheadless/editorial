"""Independent claim review boundary: protocol, citations, omissions, arithmetic."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from editorial import deliverables
from editorial.models import Artifact, Claim, Source
from editorial.providers import claim_review
from editorial.providers.claim_review import review_artifact
from editorial.quality_surfaces import inventory_artifact

PIN = {
    "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
    "checker": {"model": "gemini-3.5-flash-lite", "family": "google"},
}
OTHER_PIN = {
    "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
    "checker": {"model": "claude-3-haiku", "family": "anthropic"},
}

COUNCIL_PASSAGE = (
    "The pool may reopen in June, pending inspection. "
    "The fee is £12 per visit."
)
BODY = COUNCIL_PASSAGE
CALC_BODY = (
    "The permit costs MXN 27,000 and the fee is MXN 21,650. "
    "The difference is MXN 5,000."
)
CALC_BODY_CORRECT = (
    "The permit costs MXN 27,000 and the fee is MXN 21,650. "
    "The difference is MXN 5,350."
)
DEFAULT_ASSERTIVE = {
    "/title": [("fact", "The pool may reopen in June")],
    "/body_markdown": [
        ("fact", "The pool may reopen in June, pending inspection."),
        ("fact", "The fee is £12 per visit."),
    ],
}
REQUIRED_POINTS = [
    {
        "id": "caveat",
        "description": "State that reopening is pending inspection.",
    }
]


def _routing_for(pin: dict) -> dict:
    checker = pin.get("checker") if isinstance(pin, dict) else None
    if not isinstance(checker, dict):
        checker = PIN["checker"]
    return {"checker": dict(checker), "finish": "complete"}


def _text(surface: dict) -> str:
    value = surface["value"]
    if surface["type"] == "string":
        return value
    if surface["type"] == "number":
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if surface["type"] == "boolean":
        return "true" if value else "false"
    if surface["type"] == "null":
        return "null"
    raise AssertionError(surface["type"])


def _extraction_response(request: dict, assertive: dict) -> dict:
    surfaces = []
    for surface in request["surfaces"]:
        path = surface["path"]
        text = _text(surface)
        if path in assertive:
            spec = assertive[path]
            if isinstance(spec, str):
                spec = [("fact", spec)]
            elif isinstance(spec, tuple):
                spec = [spec]
            assertions = [{"text": literal} for _kind, literal in spec]
            segments = [
                {
                    "classification": "assertive",
                    "text": text,
                    "assertions": assertions,
                }
            ]
        else:
            segments = [
                {
                    "classification": "nonassertive",
                    "text": text,
                    "reason": "label or navigation",
                }
            ]
        surfaces.append({"path": path, "segments": segments})
    return {
        "version": request["version"],
        "digest": request["digest"],
        "surfaces": surfaces,
    }


def _transport(factory, *, routing: dict, calls: list) -> callable:
    def transport(request: dict) -> dict:
        calls.append(copy.deepcopy(request))
        response = factory(request) if callable(factory) else factory
        raw = response if isinstance(response, str) else json.dumps(response, ensure_ascii=False)
        return {"raw": raw, "routing": copy.deepcopy(routing)}

    return transport


def _article(**overrides) -> Artifact:
    values = {
        "locale": "en",
        "deliverable": "article",
        "title": "The pool may reopen in June",
        "dek": "What to know.",
        "slug": "pool-reopening",
        "body_markdown": BODY,
        "excerpt": "An excerpt.",
        "meta_title": "Meta title",
        "meta_description": "Meta description.",
        "tags": ["tag"],
    }
    values.update(overrides)
    return Artifact(**values)


def _council_sources() -> list[Source]:
    return [
        Source(
            id="src_council",
            url="https://example.test/council",
            text=COUNCIL_PASSAGE,
            passages=[COUNCIL_PASSAGE],
            passage_ids=["p_council"],
        )
    ]


def _calc_sources() -> list[Source]:
    return [
        Source(
            id="src_decree",
            passages=["The permit to constitute a trust is MXN 27,000."],
            passage_ids=["p_decree"],
        ),
        Source(
            id="src_sre",
            passages=["The SRE fee is MXN 21,650."],
            passage_ids=["p_fee"],
        ),
    ]


def _texts(sources) -> dict[str, dict[str, str]]:
    return {
        source.id: dict(zip(source.passage_ids, source.passages))
        for source in sources
    }


def _cite(
    sources,
    source_id: str,
    passage_id: str,
    needle: str,
    occurrence: int = 0,
) -> dict:
    text = _texts(sources)[source_id][passage_id]
    assert needle in text, (needle, text)
    return {
        "source_id": source_id,
        "passage_id": passage_id,
        "literal": needle,
    }


def _assertion_review(
    verdict: str = "supported",
    *,
    citations=(),
    reason: str = "The cited passage directly states this.",
    scope=("matches", "Claim scope matches the cited passage."),
    certainty=("matches", "Claim certainty matches the cited passage."),
    inference=("directly_stated", "The claim is stated in the cited passage."),
    calculation=None,
    result_span=None,
    left_span=None,
    right_span=None,
    relation_span=None,
) -> dict:
    review = {
        "verdict": verdict,
        "reason": reason,
        "scope": {"status": scope[0], "reason": scope[1]},
        "certainty": {"status": certainty[0], "reason": certainty[1]},
        "inference": {"status": inference[0], "reason": inference[1]},
        "citations": list(citations),
    }
    if calculation is not None:
        review["calculation"] = calculation
    if result_span is not None:
        review["result_span"] = result_span
    if left_span is not None:
        review["left_span"] = left_span
    if right_span is not None:
        review["right_span"] = right_span
    if relation_span is not None:
        review["relation_span"] = relation_span
    return review


def _point_review(
    verdict: str = "present",
    *,
    citations=(),
    copy_spans=(),
    reason: str = "The required point is stated in the draft.",
) -> dict:
    return {
        "verdict": verdict,
        "reason": reason,
        "citations": list(citations),
        "copy_spans": list(copy_spans),
    }


def _span_in_text(text: str, needle: str) -> dict:
    assert needle in text, (needle, text)
    return {"literal": needle}


def _surface_text(request: dict, path: str) -> str:
    surface = next(surface for surface in request["surfaces"] if surface["path"] == path)
    return _text(surface)


def _copy_span(request: dict, path: str, needle: str) -> dict:
    return {"path": path, **_span_in_text(_surface_text(request, path), needle)}


def _review_response(
    request: dict,
    assertion_specs: dict,
    point_specs: dict | None = None,
) -> dict:
    point_specs = point_specs or {}
    raw_assertions = []
    for assertion in request["assertions"]:
        spec = assertion_specs.get(assertion["id"])
        if spec is None:
            spec = assertion_specs[assertion["text"]]
        raw_assertions.append({"id": assertion["id"], **copy.deepcopy(spec)})
    raw_points = []
    for point in request["required_points"]:
        raw_points.append({"id": point["id"], **copy.deepcopy(point_specs[point["id"]])})
    return {
        "version": request["version"],
        "digest": request["digest"],
        "assertions": raw_assertions,
        "required_points": raw_points,
    }


def _positive_assertion_specs(sources) -> dict:
    return {
        "The pool may reopen in June": _assertion_review(
            citations=[_cite(sources, "src_council", "p_council", "The pool may reopen in June")]
        ),
        "The pool may reopen in June, pending inspection.": _assertion_review(
            citations=[
                _cite(
                    sources,
                    "src_council",
                    "p_council",
                    "The pool may reopen in June, pending inspection.",
                )
            ]
        ),
        "The fee is £12 per visit.": _assertion_review(
            citations=[_cite(sources, "src_council", "p_council", "The fee is £12 per visit.")]
        ),
    }


def _positive_response(request: dict, sources) -> dict:
    point_specs = {}
    for point in request["required_points"]:
        point_specs[point["id"]] = _point_review(
            citations=[_cite(sources, "src_council", "p_council", "pending inspection")],
            copy_spans=[_copy_span(request, "/body_markdown", "pending inspection")],
        )
    return _review_response(
        request,
        _positive_assertion_specs(sources),
        point_specs,
    )


def _run(
    artifact: Artifact,
    sources,
    *,
    review_factory,
    required_points=REQUIRED_POINTS,
    extraction_assertive=None,
    extraction_factory=None,
    pin=PIN,
    review_routing=None,
    extraction_routing=None,
):
    ext_calls: list = []
    rev_calls: list = []
    if extraction_factory is None:
        assertive = DEFAULT_ASSERTIVE if extraction_assertive is None else extraction_assertive
        extraction_factory = lambda request: _extraction_response(request, assertive)
    ext_transport = _transport(
        extraction_factory,
        routing=_routing_for(pin) if extraction_routing is None else extraction_routing,
        calls=ext_calls,
    )
    rev_transport = _transport(
        review_factory,
        routing=_routing_for(pin) if review_routing is None else review_routing,
        calls=rev_calls,
    )
    result = review_artifact(
        artifact,
        sources,
        pin=pin,
        extraction_transport=ext_transport,
        review_transport=rev_transport,
        required_points=required_points,
    )
    return result, ext_calls, rev_calls


def _result_from_mutation(sources, mutate):
    def factory(request):
        response = _positive_response(request, sources)
        mutate(response)
        return response

    return _run(_article(), sources, review_factory=factory)[0]


def _assert_incomplete(result: dict, code: str) -> None:
    assert result["complete"] is False
    assert result["blockers"]
    assert result["blockers"][0]["code"] == code
    assert result["assertion_reviews"] == []
    assert result["required_point_reviews"] == []


def _assert_localized_unresolved(
    result: dict,
    code: str,
    *,
    index: int = 0,
    part: str = "calculation",
) -> dict:
    assert result["complete"] is True
    assert result["blockers"] == []
    review = result["assertion_reviews"][index]
    assert review["verdict"] == "unresolved"
    assert review["local_error"]["part"] == part
    assert review["local_error"]["code"] == code
    assert code in review["reason"]
    return review


def test_genuine_positive_review_and_compact_request_without_writer_claims():
    artifact = _article(
        claims=[
            Claim(
                text="CLAIM_MARKER never enters review",
                quote="QUOTE_MARKER",
                source_id="src_council",
            )
        ],
        evidence={"note": "EVIDENCE_MARKER"},
        sources=[
            Source(
                id="artifact_src",
                passages=["ARTIFACT_SOURCE_MARKER"],
                passage_ids=["ap"],
            )
        ],
        editorial={"model": "PROVENANCE_MARKER"},
    )
    sources = _council_sources()
    result, ext_calls, rev_calls = _run(
        artifact,
        sources,
        review_factory=lambda request: _positive_response(request, sources),
    )

    assert result["complete"] is True
    assert result["blockers"] == []
    assert result["version"] == "claim-review-result/1"
    assert result["request_version"] == "claim-review/1"
    assert result["locale"] == "en"
    assert result["deliverable"] == "article"
    assert result["digest"].startswith("sha256:")
    assert result["identity"] == {
        "writer": PIN["writer"],
        "checker": PIN["checker"],
    }
    assert len(ext_calls) == 1 and len(rev_calls) == 1

    request = rev_calls[0]
    assert set(request) == {
        "version",
        "digest",
        "locale",
        "deliverable",
        "surfaces",
        "assertions",
        "required_points",
        "sources",
    }
    assert request["version"] == "claim-review/1"
    assert request["digest"] == result["digest"]
    assert request["locale"] == "en"
    assert request["deliverable"] == "article"
    assert request["required_points"] == REQUIRED_POINTS
    assert request["sources"] == [
        {
            "id": "src_council",
            "passages": [
                {"passage_id": "p_council", "text": COUNCIL_PASSAGE}
            ],
        }
    ]

    body_surface = next(
        surface for surface in request["surfaces"] if surface["path"] == "/body_markdown"
    )
    assert body_surface["value"] == BODY
    assert set(body_surface) <= {"path", "type", "value", "slot"}
    assert all("segments" not in surface for surface in request["surfaces"])

    assert [item["id"] for item in request["assertions"]] == [
        f"a{index}" for index in range(len(request["assertions"]))
    ]
    assert all(
        set(item) == {"id", "path", "start", "end", "text"}
        for item in request["assertions"]
    )
    assert {item["text"] for item in request["assertions"]} == {
        "The pool may reopen in June",
        "The pool may reopen in June, pending inspection.",
        "The fee is £12 per visit.",
    }

    payload = json.dumps(request, ensure_ascii=False)
    for marker in (
        "CLAIM_MARKER",
        "QUOTE_MARKER",
        "EVIDENCE_MARKER",
        "ARTIFACT_SOURCE_MARKER",
        "PROVENANCE_MARKER",
    ):
        assert marker not in payload
    for forbidden in ("claims", "evidence", "routing", "model", "provenance", "pin"):
        assert forbidden not in request

    assert [item["id"] for item in result["assertion_reviews"]] == [
        item["id"] for item in request["assertions"]
    ]
    assert all(item["verdict"] == "supported" for item in result["assertion_reviews"])
    assert result["required_point_reviews"][0]["id"] == "caveat"
    assert result["required_point_reviews"][0]["verdict"] == "present"
    citation = result["required_point_reviews"][0]["citations"][0]
    citation_start = COUNCIL_PASSAGE.index("pending inspection")
    assert citation == {
        "source_id": "src_council",
        "passage_id": "p_council",
        "start": citation_start,
        "end": citation_start + len("pending inspection"),
        "literal": "pending inspection",
    }
    copy_span = result["required_point_reviews"][0]["copy_spans"][0]
    copy_start = BODY.index("pending inspection")
    assert copy_span == {
        "path": "/body_markdown",
        "start": copy_start,
        "end": copy_start + len("pending inspection"),
        "literal": "pending inspection",
    }
    first_review = result["assertion_reviews"][0]
    first_needle = "The pool may reopen in June"
    first_start = COUNCIL_PASSAGE.index(first_needle)
    assert first_review["citations"][0]["start"] == first_start
    assert first_review["citations"][0]["end"] == first_start + len(first_needle)
    for forbidden in (
        "approved",
        "approval",
        "reviewable",
        "reviewability",
        "truth",
        "verified",
        "verdict",
    ):
        assert forbidden not in result


def test_request_digest_binds_pin_required_points_sources_and_surfaces():
    sources = _council_sources()
    baseline, _, base_calls = _run(
        _article(),
        sources,
        review_factory=lambda request: _positive_response(request, sources),
    )
    assert baseline["complete"] is True
    base_digest = base_calls[0]["digest"]

    other_pin_result, _, other_pin_calls = _run(
        _article(),
        sources,
        review_factory=lambda request: _positive_response(request, sources),
        pin=OTHER_PIN,
    )
    assert other_pin_result["complete"] is True
    assert other_pin_calls[0]["digest"] != base_digest

    no_point_result, _, no_point_calls = _run(
        _article(),
        sources,
        review_factory=lambda request: _positive_response(request, sources),
        required_points=[],
    )
    assert no_point_result["complete"] is True
    assert no_point_calls[0]["digest"] != base_digest

    changed_sources = [
        Source(
            id="src_council",
            passages=[COUNCIL_PASSAGE + " Extra retained context."],
            passage_ids=["p_council"],
        )
    ]
    changed_source_result, _, changed_source_calls = _run(
        _article(),
        changed_sources,
        review_factory=lambda request: _positive_response(request, changed_sources),
    )
    assert changed_source_result["complete"] is True
    assert changed_source_calls[0]["digest"] != base_digest

    changed_artifact_result, _, changed_artifact_calls = _run(
        _article(dek="A different dek changes the finish surface."),
        sources,
        review_factory=lambda request: _positive_response(request, sources),
    )
    assert changed_artifact_result["complete"] is True
    assert changed_artifact_calls[0]["digest"] != base_digest

    digests = {
        base_digest,
        other_pin_calls[0]["digest"],
        no_point_calls[0]["digest"],
        changed_source_calls[0]["digest"],
        changed_artifact_calls[0]["digest"],
    }
    assert len(digests) == 5
    assert all(digest.startswith("sha256:") for digest in digests)


def test_stale_digest_is_rejected_and_no_reviews_are_returned():
    sources = _council_sources()

    def factory(request):
        response = _positive_response(request, sources)
        response["digest"] = "sha256:" + "0" * 64
        return response

    result, _, rev_calls = _run(_article(), sources, review_factory=factory)
    assert len(rev_calls) == 1
    _assert_incomplete(result, "stale_digest")


def test_missing_caveat_is_explicit_material_omission_not_approval():
    sources = _council_sources()

    def factory(request):
        point_specs = {
            point["id"]: _point_review(
                "omitted",
                citations=[_cite(sources, "src_council", "p_council", "pending inspection")],
                copy_spans=[],
                reason="The draft does not state that reopening is pending inspection.",
            )
            for point in request["required_points"]
        }
        return _review_response(
            request, _positive_assertion_specs(sources), point_specs
        )

    result, _, _ = _run(_article(), sources, review_factory=factory)
    assert result["complete"] is True
    assert result["blockers"] == []
    review = result["required_point_reviews"][0]
    assert review["id"] == "caveat"
    assert review["verdict"] == "omitted"
    assert review["reason"]
    assert review["copy_spans"] == []
    assert len(review["citations"]) == 1
    assert review["citations"][0]["literal"] == "pending inspection"
    for forbidden in ("approved", "approval", "reviewable", "truth", "verified", "verdict"):
        assert forbidden not in result


def test_unsupported_certainty_and_unresolved_are_reasoned_verdicts():
    assertion_text = "The pool will reopen in June."
    artifact = _article(
        title="Pool reopening",
        dek="Dek literal.",
        slug="pool-reopening",
        body_markdown=assertion_text,
        excerpt="Excerpt literal.",
        meta_title="Meta title",
        meta_description="Meta description.",
    )
    sources = [
        Source(
            id="src_council",
            passages=["The pool may reopen in June, pending inspection."],
            passage_ids=["p_council"],
        )
    ]
    citation = _cite(sources, "src_council", "p_council", "The pool may reopen in June")
    assertive = {"/body_markdown": [("fact", assertion_text)]}

    contradicted_spec = _assertion_review(
        "contradicted",
        citations=[citation],
        reason="The source states the pool may reopen; the draft says it will.",
        certainty=(
            "stronger_than_source",
            "The draft upgrades may to will without source support.",
        ),
    )
    result, _, _ = _run(
        artifact,
        sources,
        extraction_assertive=assertive,
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {assertion_text: contradicted_spec}
        ),
    )
    assert result["complete"] is True
    assert result["blockers"] == []
    review = result["assertion_reviews"][0]
    assert review["verdict"] == "contradicted"
    assert review["certainty"]["status"] == "stronger_than_source"
    assert review["reason"]

    overconfident_supported = _assertion_review(
        "supported",
        citations=[citation],
        certainty=(
            "stronger_than_source",
            "The draft upgrades may to will.",
        ),
    )
    result, _, _ = _run(
        artifact,
        sources,
        extraction_assertive=assertive,
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {assertion_text: overconfident_supported}
        ),
    )
    _assert_incomplete(result, "inconsistent_review")

    unresolved_spec = _assertion_review(
        "unresolved",
        citations=[],
        reason="The source names June, not July, and does not settle the draft's month.",
        scope=("different", "The draft's month does not match the cited month."),
        certainty=("matches", "The uncertainty in the source matches the draft."),
        inference=("supported_inference", "The month is a reading of the source."),
    )
    july_artifact = _article(
        title="Pool reopening",
        dek="Dek literal.",
        slug="pool-reopening",
        body_markdown="The pool may reopen in July.",
        excerpt="Excerpt literal.",
        meta_title="Meta title",
        meta_description="Meta description.",
    )
    result, _, _ = _run(
        july_artifact,
        sources,
        extraction_assertive={"/body_markdown": [("fact", "The pool may reopen in July.")]},
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {"The pool may reopen in July.": unresolved_spec}
        ),
    )
    assert result["complete"] is True
    assert result["blockers"] == []
    review = result["assertion_reviews"][0]
    assert review["verdict"] == "unresolved"
    assert review["scope"]["status"] == "different"
    assert review["citations"] == []


def test_bad_citation_offsets_literal_sources_and_missing_evidence_fail_closed():
    sources = _council_sources()

    def mutate_literal(response):
        response["assertions"][1]["citations"][0]["literal"] = "Not the cited quote."

    def mutate_offsets(response):
        response["assertions"][1]["citations"][0]["end"] = 10_000

    def mutate_empty_literal(response):
        response["assertions"][1]["citations"][0]["literal"] = ""

    def mutate_unknown_source(response):
        response["assertions"][1]["citations"][0]["source_id"] = "missing_source"

    def mutate_unknown_passage(response):
        response["assertions"][1]["citations"][0]["passage_id"] = "missing_passage"

    def mutate_supported_missing_citation(response):
        response["assertions"][1]["citations"] = []

    def mutate_present_missing_citation(response):
        response["required_points"][0]["citations"] = []

    def mutate_contradicted_missing_citation(response):
        response["assertions"][1]["verdict"] = "contradicted"
        response["assertions"][1]["citations"] = []

    def mutate_empty_review(response):
        response["assertions"] = []

    def mutate_empty_reason(response):
        response["assertions"][1]["reason"] = "   "

    cases = [
        ("literal_mismatch", mutate_literal),
        ("extra_key", mutate_offsets),
        ("empty_literal", mutate_empty_literal),
        ("unknown_source", mutate_unknown_source),
        ("unknown_passage", mutate_unknown_passage),
        ("missing_evidence", mutate_supported_missing_citation),
        ("missing_evidence", mutate_contradicted_missing_citation),
    ]
    for expected, mutate in cases:
        result = _result_from_mutation(sources, mutate)
        assert result["complete"] is True
        assert result["blockers"] == []
        assert [item["id"] for item in result["assertion_reviews"]] == ["a0", "a1", "a2"]
        review = _assert_localized_unresolved(
            result, expected, index=1, part="citation"
        )
        assert review["citations"] == []
        assert [item["verdict"] for item in result["assertion_reviews"] if item["id"] != "a1"] == [
            "supported",
            "supported",
        ]
        assert [item["verdict"] for item in result["required_point_reviews"]] == [
            "present"
        ]

    fatal_cases = [
        ("missing_evidence", mutate_present_missing_citation),
        ("missing_assertion", mutate_empty_review),
        ("invalid_reason", mutate_empty_reason),
    ]
    for expected, mutate in fatal_cases:
        result = _result_from_mutation(sources, mutate)
        _assert_incomplete(result, expected)


def test_ambiguous_or_malformed_sources_and_required_points_fail_before_transport():
    sources = _council_sources()

    def run(sources_arg, points=REQUIRED_POINTS, pin=PIN):
        ext_calls: list = []
        rev_calls: list = []
        ext_transport = _transport(
            lambda request: _extraction_response(request, DEFAULT_ASSERTIVE),
            routing=_routing_for(pin) if isinstance(pin, dict) else _routing_for(PIN),
            calls=ext_calls,
        )
        rev_transport = _transport(
            lambda request: _positive_response(request, sources),
            routing=_routing_for(pin) if isinstance(pin, dict) else _routing_for(PIN),
            calls=rev_calls,
        )
        result = review_artifact(
            _article(),
            sources_arg,
            pin=pin,
            extraction_transport=ext_transport,
            review_transport=rev_transport,
            required_points=points,
        )
        return result, ext_calls, rev_calls

    result, ext_calls, rev_calls = run([])
    _assert_incomplete(result, "missing_sources")
    assert ext_calls == [] and rev_calls == []

    duplicated_sources = [
        Source(id="dup", passages=["one"], passage_ids=["p1"]),
        Source(id="dup", passages=["two"], passage_ids=["p2"]),
    ]
    result, ext_calls, rev_calls = run(duplicated_sources)
    _assert_incomplete(result, "ambiguous_source")
    assert ext_calls == [] and rev_calls == []

    duplicate_passages = [
        Source(id="s1", passages=["one", "two"], passage_ids=["p", "p"])
    ]
    result, ext_calls, rev_calls = run(duplicate_passages)
    _assert_incomplete(result, "ambiguous_passage")
    assert ext_calls == [] and rev_calls == []

    mismatched_passages = [
        Source(id="s1", passages=["one", "two"], passage_ids=["p"])
    ]
    result, ext_calls, rev_calls = run(mismatched_passages)
    _assert_incomplete(result, "passage_ids_mismatch")
    assert ext_calls == [] and rev_calls == []

    duplicate_points = [
        {"id": "caveat", "description": "First."},
        {"id": "caveat", "description": "Second."},
    ]
    result, ext_calls, rev_calls = run(sources, points=duplicate_points)
    _assert_incomplete(result, "duplicate_required_point")
    assert ext_calls == [] and rev_calls == []

    empty_point = [{"id": "caveat", "description": "   "}]
    result, ext_calls, rev_calls = run(sources, points=empty_point)
    _assert_incomplete(result, "invalid_required_point")
    assert ext_calls == [] and rev_calls == []

    bad_shape_point = [{"id": "caveat", "description": "x", "extra": "y"}]
    result, ext_calls, rev_calls = run(sources, points=bad_shape_point)
    _assert_incomplete(result, "extra_key")
    assert ext_calls == [] and rev_calls == []

    same_family_pin = {
        "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
        "checker": {"model": "deepseek-v4-pro", "family": "deepseek"},
    }
    result, ext_calls, rev_calls = run(sources, pin=same_family_pin)
    _assert_incomplete(result, "same_family")
    assert ext_calls == [] and rev_calls == []


def _difference_review_calc(result: str) -> dict:
    return {
        "operation": "difference",
        "minuend": {
            "value": "27000",
            "currency": "MXN",
            "grounding": {
                "source_id": "src_decree",
                "passage_id": "p_decree",
                "span": "MXN 27,000",
            },
        },
        "subtrahend": {
            "value": "21650",
            "currency": "MXN",
            "grounding": {
                "source_id": "src_sre",
                "passage_id": "p_fee",
                "span": "MXN 21,650",
            },
        },
        "result": result,
        "precision": 0,
    }


def test_saved_run4c_review_response_localizes_a21_a79_and_keeps_rest():
    fixture = json.loads(
        (
            Path(__file__).resolve().parent
            / "fixtures"
            / "run4c_review_regression.json"
        ).read_text(encoding="utf-8")
    )
    request = fixture["request"]
    raw_content = fixture["response_content"]
    wire_sources = [
        {
            "id": source["id"],
            "passages": [
                {"passage_id": passage["passage_id"], "text": passage["text"]}
                for passage in source["passages"]
            ],
        }
        for source in request["sources"]
    ]
    reviews, points = claim_review._parse_response(
        raw_content,
        request,
        passage_index=claim_review._passage_index(wire_sources),
        frozen_sources=claim_review._calculation_sources(wire_sources),
    )
    raw = json.loads(raw_content)
    raw_assertions = raw["assertions"]
    assert len(reviews) == len(raw_assertions) == 116
    assert [item["id"] for item in reviews] == [
        item["id"] for item in raw_assertions
    ]
    assert [item["id"] for item in points] == [
        item["id"] for item in raw["required_points"]
    ]
    assert [item["verdict"] for item in points] == [
        item["verdict"] for item in raw["required_points"]
    ]

    for raw_assertion, review in zip(raw_assertions, reviews):
        assert review["id"] == raw_assertion["id"]
        assert len(review["citations"]) == len(raw_assertion["citations"])
        assert [citation["literal"] for citation in review["citations"]] == [
            citation["literal"] for citation in raw_assertion["citations"]
        ]
        if review["id"] in {"a21", "a79"}:
            assert review["verdict"] == "unresolved"
            assert raw_assertion["verdict"] == "unresolved"
            assert review["reason"] == (
                raw_assertion["reason"]
                + " [local unresolved: malformed calculation "
                + "(invalid_calculation: calculation input is invalid)]"
            )
            assert review["local_error"] == {
                "part": "calculation",
                "code": "invalid_calculation",
                "detail": "calculation input is invalid",
            }
            assert review["scope"] == raw_assertion["scope"]
            assert review["certainty"] == raw_assertion["certainty"]
            assert review["inference"] == raw_assertion["inference"]
            assert "calculation" not in review
            assert "calculation_check" not in review
            assert "result_span" not in review
        else:
            assert review["verdict"] == raw_assertion["verdict"]
            assert review["reason"] == raw_assertion["reason"]
            assert review["scope"] == raw_assertion["scope"]
            assert review["certainty"] == raw_assertion["certainty"]
            assert review["inference"] == raw_assertion["inference"]
            assert "local_error" not in review
            if "calculation" in raw_assertion:
                assert review["calculation"] == raw_assertion["calculation"]
                assert "calculation_check" in review
            else:
                assert "calculation" not in review


def test_malformed_unresolved_calculation_is_local_without_other_assertions():
    sources = _council_sources()
    assertion_text = "The pool may reopen in June"
    malformed = _assertion_review(
        "unresolved",
        reason="The date is not stated and the elapsed arithmetic is wrong.",
        citations=[_cite(sources, "src_council", "p_council", assertion_text)],
        calculation={"result_span": {"literal": "roughly four years"}},
    )
    valid = _assertion_review(
        "supported",
        citations=[_cite(sources, "src_council", "p_council", assertion_text)],
    )

    def factory(request):
        specs = {}
        for assertion in request["assertions"]:
            if assertion["text"] == assertion_text:
                specs[assertion["text"]] = malformed
            else:
                specs[assertion["text"]] = valid
        return _review_response(
            request,
            specs,
            {
                point["id"]: _point_review(
                    "present",
                    citations=[_cite(sources, "src_council", "p_council", "pending inspection")],
                    copy_spans=[_copy_span(request, "/body_markdown", "pending inspection")],
                )
                for point in request["required_points"]
            },
        )
        return response_payload

    result, _, _ = _run(_article(), sources, review_factory=factory)
    assert result["complete"] is True
    assert result["blockers"] == []
    sized = [
        review
        for review in result["assertion_reviews"]
        if review.get("local_error")
        == {
            "part": "calculation",
            "code": "invalid_calculation",
            "detail": "calculation input is invalid",
        }
    ]
    assert len(sized) == 1
    localized = sized[0]
    assert localized["verdict"] == "unresolved"
    assert "elapsed arithmetic is wrong" in localized["reason"]
    assert "invalid_calculation" in localized["reason"]
    others = [
        review for review in result["assertion_reviews"] if review is not localized
    ]
    assert others and all(review["verdict"] == "supported" for review in others)
    assert result["required_point_reviews"][0]["verdict"] == "present"


def test_calculation_result_span_blocks_reviewer_substitution_and_positive_passes():
    sources = _calc_sources()
    decree_cite = _cite(sources, "src_decree", "p_decree", "MXN 27,000")
    fee_cite = _cite(sources, "src_sre", "p_fee", "MXN 21,650")
    artifact = _article(
        title="Fee difference",
        body_markdown=CALC_BODY,
        dek="Dek literal.",
        slug="fee-difference",
        excerpt="Excerpt literal.",
        meta_title="Meta title",
        meta_description="Meta description.",
    )
    assertive = {"/body_markdown": [("calculation", "The difference is MXN 5,000.")]}
    assertion_text = "The difference is MXN 5,000."
    span_5000 = _span_in_text(CALC_BODY, "MXN 5,000")

    # Negative regression: prose still says MXN 5,000, but the reviewer
    # silently substitutes the correct arithmetic 5350 and calls it supported.
    substituted = _assertion_review(
        "supported",
        citations=[decree_cite, fee_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=_difference_review_calc("5350"),
        result_span=span_5000,
    )
    result, _, _ = _run(
        artifact,
        sources,
        extraction_assertive=assertive,
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {assertion_text: substituted}
        ),
    )
    _assert_localized_unresolved(result, "calculation_result_mismatch")

    forged_span = {"literal": "MXN 5,350"}
    substituted_forged = _assertion_review(
        "supported",
        citations=[decree_cite, fee_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=_difference_review_calc("5350"),
        result_span=forged_span,
    )
    result, _, _ = _run(
        artifact,
        sources,
        extraction_assertive=assertive,
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {assertion_text: substituted_forged}
        ),
    )
    _assert_localized_unresolved(result, "prose_span_mismatch")

    outside = {"literal": CALC_BODY}
    outside_review = _assertion_review(
        "supported",
        citations=[decree_cite, fee_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=_difference_review_calc("5000"),
        result_span=outside,
    )
    result, _, _ = _run(
        artifact,
        sources,
        extraction_assertive=assertive,
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {assertion_text: outside_review}
        ),
    )
    _assert_localized_unresolved(result, "prose_span_outside_assertion")

    negative_body = (
        "The permit costs MXN 27,000 and the fee is MXN 21,650. "
        "The difference is -MXN 5,350."
    )
    negative_assertion = "The difference is -MXN 5,350."
    negative_artifact = _article(
        title="Fee difference",
        body_markdown=negative_body,
        dek="Dek literal.",
        slug="fee-difference",
        excerpt="Excerpt literal.",
        meta_title="Meta title",
        meta_description="Meta description.",
    )
    sign_mismatch = _assertion_review(
        "supported",
        citations=[decree_cite, fee_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=_difference_review_calc("5350"),
        result_span=_span_in_text(negative_body, "-MXN 5,350"),
    )
    result, _, _ = _run(
        negative_artifact,
        sources,
        extraction_assertive={
            "/body_markdown": [("calculation", negative_assertion)]
        },
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {negative_assertion: sign_mismatch}
        ),
    )
    _assert_localized_unresolved(result, "calculation_result_mismatch")

    unit_body = "The difference is 5,350."
    unit_artifact = _article(
        title="Fee difference",
        body_markdown=unit_body,
        dek="Dek literal.",
        slug="fee-difference",
        excerpt="Excerpt literal.",
        meta_title="Meta title",
        meta_description="Meta description.",
    )
    unit_mismatch = _assertion_review(
        "supported",
        citations=[decree_cite, fee_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=_difference_review_calc("5350"),
        result_span=_span_in_text(unit_body, "5,350"),
    )
    result, _, _ = _run(
        unit_artifact,
        sources,
        extraction_assertive={
            "/body_markdown": [("calculation", unit_body)]
        },
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {unit_body: unit_mismatch}
        ),
    )
    _assert_localized_unresolved(result, "calculation_result_mismatch")

    prefix_body = (
        "The permit costs MXN 27,000 and the fee is MXN 21,650. "
        "The difference is MXN 5,350,000."
    )
    prefix_assertion = "The difference is MXN 5,350,000."
    prefix_artifact = _article(
        title="Fee difference",
        body_markdown=prefix_body,
        dek="Dek literal.",
        slug="fee-difference",
        excerpt="Excerpt literal.",
        meta_title="Meta title",
        meta_description="Meta description.",
    )
    prefix_span = {"literal": "MXN 5,350"}
    prefix_review = _assertion_review(
        "supported",
        citations=[decree_cite, fee_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=_difference_review_calc("5350"),
        result_span=prefix_span,
    )
    result, _, _ = _run(
        prefix_artifact,
        sources,
        extraction_assertive={
            "/body_markdown": [("calculation", prefix_assertion)]
        },
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {prefix_assertion: prefix_review}
        ),
    )
    _assert_localized_unresolved(result, "calculation_result_boundary")

    clipped_sign_review = _assertion_review(
        "supported",
        citations=[fee_cite, decree_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=_difference_review_calc("5350"),
        result_span=_span_in_text(negative_body, "MXN 5,350"),
    )
    result, _, _ = _run(
        negative_artifact,
        sources,
        extraction_assertive={
            "/body_markdown": [("calculation", negative_assertion)]
        },
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {negative_assertion: clipped_sign_review}
        ),
    )
    _assert_localized_unresolved(result, "calculation_result_boundary")

    reversed_calc = _difference_review_calc("-5350")
    reversed_calc["minuend"], reversed_calc["subtrahend"] = (
        reversed_calc["subtrahend"],
        reversed_calc["minuend"],
    )
    negative_supported = _assertion_review(
        "supported",
        citations=[decree_cite, fee_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=reversed_calc,
        result_span=_span_in_text(negative_body, "-MXN 5,350"),
    )
    result, _, _ = _run(
        negative_artifact,
        sources,
        extraction_assertive={
            "/body_markdown": [("calculation", negative_assertion)]
        },
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {negative_assertion: negative_supported}
        ),
    )
    assert result["complete"] is True
    assert result["blockers"] == []
    assert result["assertion_reviews"][0]["verdict"] == "supported"
    assert result["assertion_reviews"][0]["calculation_check"]["actual"] == "-5350"

    overconfident = _assertion_review(
        "supported",
        citations=[decree_cite, fee_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=_difference_review_calc("5000"),
        result_span=span_5000,
    )
    result, _, _ = _run(
        artifact,
        sources,
        extraction_assertive=assertive,
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {assertion_text: overconfident}
        ),
    )
    _assert_localized_unresolved(result, "calculation_inconsistent")

    missing_result_span = _assertion_review(
        "supported",
        citations=[decree_cite, fee_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=_difference_review_calc("5350"),
    )
    result, _, _ = _run(
        artifact,
        sources,
        extraction_assertive=assertive,
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {assertion_text: missing_result_span}
        ),
    )
    _assert_localized_unresolved(result, "missing_key")

    correct_artifact = _article(
        title="Fee difference",
        body_markdown=CALC_BODY_CORRECT,
        dek="Dek literal.",
        slug="fee-difference",
        excerpt="Excerpt literal.",
        meta_title="Meta title",
        meta_description="Meta description.",
    )
    correct_assertion = "The difference is MXN 5,350."
    correct = _assertion_review(
        "supported",
        citations=[decree_cite, fee_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=_difference_review_calc("5350"),
        result_span=_span_in_text(CALC_BODY_CORRECT, "MXN 5,350"),
    )
    result, _, _ = _run(
        correct_artifact,
        sources,
        extraction_assertive={
            "/body_markdown": [("calculation", correct_assertion)]
        },
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {correct_assertion: correct}
        ),
    )
    assert result["complete"] is True
    assert result["blockers"] == []
    review = result["assertion_reviews"][0]
    assert review["verdict"] == "supported"
    assert review["result_span"]["literal"] == "MXN 5,350"
    assert review["calculation_check"] == {
        "status": "numerically_consistent",
        "reason": "calculation_matches",
        "actual": "5350",
        "expected": "5350",
    }

    citation_mismatch = _assertion_review(
        "supported",
        citations=[decree_cite],
        inference=("supported_inference", "The difference follows from the operands."),
        calculation=_difference_review_calc("5350"),
        result_span=_span_in_text(CALC_BODY_CORRECT, "MXN 5,350"),
    )
    result, _, _ = _run(
        correct_artifact,
        sources,
        extraction_assertive={
            "/body_markdown": [("calculation", correct_assertion)]
        },
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {correct_assertion: citation_mismatch}
        ),
    )
    _assert_localized_unresolved(result, "calculation_citation_mismatch")

    bad_calculation = _difference_review_calc("5350")
    bad_calculation["operation"] = "unknown"
    result, _, _ = _run(
        artifact,
        sources,
        extraction_assertive=assertive,
        required_points=[],
        review_factory=lambda request: _review_response(
            request,
            {
                assertion_text: _assertion_review(
                    "supported",
                    citations=[decree_cite, fee_cite],
                    inference=("supported_inference", "The difference follows from the operands."),
                    calculation=bad_calculation,
                )
            },
        ),
    )
    _assert_localized_unresolved(result, "invalid_calculation")

    extra_calculation = _difference_review_calc("5350")
    extra_calculation["extra"] = "unknown"
    result, _, _ = _run(
        correct_artifact,
        sources,
        extraction_assertive={
            "/body_markdown": [("calculation", correct_assertion)]
        },
        required_points=[],
        review_factory=lambda request: _review_response(
            request,
            {
                correct_assertion: _assertion_review(
                    "supported",
                    citations=[decree_cite, fee_cite],
                    inference=("supported_inference", "The difference follows from the operands."),
                    calculation=extra_calculation,
                    result_span=_span_in_text(CALC_BODY_CORRECT, "MXN 5,350"),
                )
            },
        ),
    )
    _assert_localized_unresolved(result, "extra_key")


def _compare_sources() -> list[Source]:
    text = "The permit costs US$1,421. The annual bank charge is US$500 to US$800."
    return [Source(id="src_rates", passages=[text], passage_ids=["p_rates"])]


def _compare_calc(operator: str) -> dict:
    grounding = {
        "source_id": "src_rates",
        "passage_id": "p_rates",
    }
    return {
        "operation": "compare",
        "operator": operator,
        "left": {
            "value": "1421",
            "currency": "USD",
            "grounding": {**grounding, "span": "US$1,421"},
        },
        "right": {
            "range": {
                "min": "500",
                "max": "800",
                "min_grounding": {**grounding, "span": "US$500"},
                "max_grounding": {**grounding, "span": "US$800"},
            },
            "currency": "USD",
        },
    }


def _compare_review(
    sentence: str,
    *,
    operator: str,
    relation: str,
    verdict: str = "supported",
    citations=None,
    relation_literal: str | None = None,
) -> dict:
    sources = _compare_sources()
    if citations is None:
        citations = [
            _cite(sources, "src_rates", "p_rates", "US$1,421"),
            _cite(sources, "src_rates", "p_rates", "US$500 to US$800"),
        ]
    relation_span = _span_in_text(sentence, relation)
    if relation_literal is not None:
        relation_span = {**relation_span, "literal": relation_literal}
    return _assertion_review(
        verdict,
        citations=citations,
        inference=("supported_inference", "The comparison follows from the prose operands."),
        calculation=_compare_calc(operator),
        left_span=_span_in_text(sentence, "US$1,421"),
        right_span=_span_in_text(sentence, "US$500 to US$800"),
        relation_span=relation_span,
    )


def test_directional_comparison_binds_prose_relation_and_operands_not_reviewer():
    sources = _compare_sources()
    larger = (
        "The permit costs US$1,421, which is larger than "
        "the annual bank charge of US$500 to US$800."
    )
    smaller = (
        "The permit costs US$1,421, which is smaller than "
        "the annual bank charge of US$500 to US$800."
    )
    cheaper = (
        "The permit costs US$1,421, which is cheaper than "
        "the annual bank charge of US$500 to US$800."
    )

    def run_review(sentence: str, review: dict, *, required_points=None):
        artifact = _article(
            title="Fee comparison",
            body_markdown=sentence,
            dek="Dek literal.",
            slug="fee-comparison",
            excerpt="Excerpt literal.",
            meta_title="Meta title",
            meta_description="Meta description.",
        )
        return _run(
            artifact,
            sources,
            extraction_assertive={
                "/body_markdown": [("calculation", sentence)]
            },
            required_points=[] if required_points is None else required_points,
            review_factory=lambda request: _review_response(
                request, {sentence: review}
            ),
        )[0]

    # Real 1421 is larger than the 500–800 range; prose and reviewer agree.
    result = run_review(
        larger,
        _compare_review(larger, operator="gt", relation="larger than"),
    )
    assert result["complete"] is True
    assert result["blockers"] == []
    review = result["assertion_reviews"][0]
    assert review["verdict"] == "supported"
    assert review["calculation_check"]["status"] == "numerically_consistent"
    assert review["left_span"]["literal"] == "US$1,421"
    assert review["right_span"]["literal"] == "US$500 to US$800"
    assert review["relation_span"]["literal"] == "larger than"

    # Prose says smaller than; a truthful lt comparison is arithmetically false.
    result = run_review(
        smaller,
        _compare_review(smaller, operator="lt", relation="smaller than"),
    )
    _assert_localized_unresolved(result, "calculation_inconsistent")

    # Reviewer silently corrects only the operator to gt and claims support.
    result = run_review(
        smaller,
        _compare_review(smaller, operator="gt", relation="smaller than"),
    )
    _assert_localized_unresolved(result, "calculation_relation_mismatch")

    # Reviewer tries to rewrite the prose relation span to match its correction.
    result = run_review(
        smaller,
        _compare_review(
            smaller,
            operator="gt",
            relation="smaller than",
            relation_literal="larger than",
        ),
    )
    _assert_localized_unresolved(result, "prose_span_mismatch")

    # Same source/passage pair is not enough: grounding spans must lie inside
    # the actual citation literal.
    result = run_review(
        larger,
        _compare_review(
            larger,
            operator="gt",
            relation="larger than",
            citations=[_cite(sources, "src_rates", "p_rates", "US$1,421")],
        ),
    )
    _assert_localized_unresolved(result, "calculation_citation_mismatch")

    # Unsupported prose relation phrase cannot be supported, but can be left
    # explicitly unresolved with exact spans.
    result = run_review(
        cheaper,
        _compare_review(cheaper, operator="lt", relation="cheaper than"),
    )
    _assert_localized_unresolved(result, "calculation_relation_unsupported")
    result = run_review(
        cheaper,
        _compare_review(
            cheaper, operator="lt", relation="cheaper than", verdict="unresolved"
        ),
    )
    assert result["complete"] is True
    assert result["blockers"] == []
    assert result["assertion_reviews"][0]["verdict"] == "unresolved"

    # Swapping operands and prose spans around "smaller than" makes a false
    # lt comparison arithmetically true; ordered prose spans prevent it.
    swapped_calc = _compare_calc("lt")
    swapped_calc["left"], swapped_calc["right"] = (
        swapped_calc["right"],
        swapped_calc["left"],
    )
    swapped_review = _assertion_review(
        "supported",
        citations=[
            _cite(sources, "src_rates", "p_rates", "US$1,421"),
            _cite(sources, "src_rates", "p_rates", "US$500 to US$800"),
        ],
        inference=("supported_inference", "The comparison follows from the prose operands."),
        calculation=swapped_calc,
        left_span=_span_in_text(smaller, "US$500 to US$800"),
        right_span=_span_in_text(smaller, "US$1,421"),
        relation_span=_span_in_text(smaller, "smaller than"),
    )
    result = run_review(smaller, swapped_review)
    _assert_localized_unresolved(result, "calculation_span_order")

    # "larger than" inside "not larger than" cannot be quoted as support.
    negated = (
        "The permit costs US$1,421, which is not larger than "
        "the annual bank charge of US$500 to US$800."
    )
    result = run_review(
        negated,
        _compare_review(negated, operator="gt", relation="larger than"),
    )
    _assert_localized_unresolved(result, "calculation_relation_context")
    result = run_review(
        negated,
        _compare_review(
            negated, operator="gt", relation="larger than", verdict="unresolved"
        ),
    )
    assert result["complete"] is True
    assert result["assertion_reviews"][0]["verdict"] == "unresolved"

    clipped_comparator = (
        "The permit costs US$1,421, which is larger than or equal to "
        "the annual bank charge of US$500 to US$800."
    )
    result = run_review(
        clipped_comparator,
        _compare_review(
            clipped_comparator, operator="gt", relation="larger than"
        ),
    )
    _assert_localized_unresolved(result, "calculation_relation_context")

    ambiguous = (
        "The permit costs US$1,421, which is more than about "
        "US$500 to US$800."
    )
    result = run_review(
        ambiguous,
        _compare_review(ambiguous, operator="gt", relation="more than"),
    )
    _assert_localized_unresolved(result, "calculation_relation_context")

    # The grounding span is anchored in the retained passage, but the
    # citation points at a clipped numeric prefix inside it.
    clipped_text = (
        "The permit costs US$1,421,000 today. The permit costs US$1,421. "
        "The annual bank charge is US$500 to US$800."
    )
    clipped_sources = [
        Source(
            id="src_rates",
            passages=[clipped_text],
            passage_ids=["p_rates"],
        )
    ]
    clipped_review = _assertion_review(
        "supported",
        citations=[
            _cite(clipped_sources, "src_rates", "p_rates", "US$1,421", occurrence=0),
            _cite(clipped_sources, "src_rates", "p_rates", "US$500 to US$800"),
        ],
        inference=("supported_inference", "The comparison follows from the prose operands."),
        calculation=_compare_calc("gt"),
        left_span=_span_in_text(larger, "US$1,421"),
        right_span=_span_in_text(larger, "US$500 to US$800"),
        relation_span=_span_in_text(larger, "larger than"),
    )
    clipped_artifact = _article(
        title="Fee comparison",
        body_markdown=larger,
        dek="Dek literal.",
        slug="fee-comparison",
        excerpt="Excerpt literal.",
        meta_title="Meta title",
        meta_description="Meta description.",
    )
    result, _, _ = _run(
        clipped_artifact,
        clipped_sources,
        extraction_assertive={"/body_markdown": [("calculation", larger)]},
        required_points=[],
        review_factory=lambda request: _review_response(
            request, {larger: clipped_review}
        ),
    )
    _assert_localized_unresolved(result, "calculation_citation_mismatch")


def test_strict_response_protocol_rejections():
    sources = _council_sources()

    mutations = []

    def add(name, expected, mutate):
        mutations.append((name, expected, mutate))

    add("extra top key", "extra_key", lambda r: r.update({"answers": []}))
    add(
        "extra assertion key",
        "extra_key",
        lambda r: r["assertions"][1].update({"truth": "supported"}),
    )
    add(
        "extra point key",
        "extra_key",
        lambda r: r["required_points"][0].update({"approval": True}),
    )
    add("wrong version", "invalid_version", lambda r: r.update({"version": "claim-review/0"}))
    add(
        "non-string reason",
        "wrong_type",
        lambda r: r["assertions"][1].update({"reason": 7}),
    )
    add(
        "invalid assertion verdict",
        "invalid_verdict",
        lambda r: r["assertions"][1].update({"verdict": "maybe"}),
    )
    add(
        "invalid required point verdict",
        "invalid_verdict",
        lambda r: r["required_points"][0].update({"verdict": "approved"}),
    )
    add(
        "missing dimension key",
        "missing_key",
        lambda r: r["assertions"][1]["scope"].pop("reason"),
    )
    add(
        "empty dimension reason",
        "invalid_reason",
        lambda r: r["assertions"][1]["certainty"].update({"reason": "  "}),
    )
    add(
        "invalid dimension status",
        "invalid_dimension",
        lambda r: r["assertions"][1]["inference"].update({"status": "rumour"}),
    )
    add(
        "unknown assertion id",
        "unknown_assertion",
        lambda r: r["assertions"][0].update({"id": "a999"}),
    )
    add(
        "duplicate assertion id",
        "duplicate_assertion",
        lambda r: r["assertions"][1].update({"id": r["assertions"][0]["id"]}),
    )
    add("missing assertion", "missing_assertion", lambda r: r["assertions"].pop())
    add(
        "unknown required point",
        "unknown_required_point",
        lambda r: r["required_points"][0].update({"id": "p999"}),
    )
    add(
        "duplicate required point",
        "duplicate_required_point",
        lambda r: r["required_points"].append(copy.deepcopy(r["required_points"][0])),
    )
    add(
        "missing required point",
        "missing_required_point",
        lambda r: r["required_points"].clear(),
    )
    add(
        "present missing copy span",
        "missing_copy_span",
        lambda r: r["required_points"][0].update({"copy_spans": []}),
    )
    add(
        "copy span literal mismatch",
        "copy_span_mismatch",
        lambda r: r["required_points"][0]["copy_spans"][0].update(
            {"literal": "not in the finished copy"}
        ),
    )
    add(
        "copy span unknown surface",
        "unknown_surface",
        lambda r: r["required_points"][0]["copy_spans"][0].update(
            {"path": "/not/a/surface"}
        ),
    )
    add(
        "copy span offset rejected",
        "extra_key",
        lambda r: r["required_points"][0]["copy_spans"][0].update(
            {"end": 10_000}
        ),
    )
    add(
        "omitted point with copy span",
        "inconsistent_review",
        lambda r: r["required_points"][0].update({"verdict": "omitted"}),
    )
    add(
        "wrong assertions type",
        "wrong_type",
        lambda r: r.update({"assertions": {}}),
    )
    add(
        "wrong required points type",
        "wrong_type",
        lambda r: r.update({"required_points": {}}),
    )
    for name, expected, mutate in mutations:
        result = _result_from_mutation(sources, mutate)
        assert result["complete"] is False, name
        assert result["blockers"][0]["code"] == expected, (name, result["blockers"])
        assert result["assertion_reviews"] == []
        assert result["required_point_reviews"] == []

    localized_citation_mutations = [
        (
            "citation offset rejected",
            "extra_key",
            lambda r: r["assertions"][1]["citations"][0].update({"start": 0}),
        ),
        (
            "bool citation offset rejected",
            "extra_key",
            lambda r: r["assertions"][1]["citations"][0].update({"end": True}),
        ),
        (
            "wrong citation literal type",
            "wrong_type",
            lambda r: r["assertions"][1]["citations"][0].update({"literal": 12}),
        ),
    ]
    for name, expected, mutate in localized_citation_mutations:
        result = _result_from_mutation(sources, mutate)
        assert result["complete"] is True, name
        assert result["blockers"] == []
        _assert_localized_unresolved(result, expected, index=1, part="citation")
        assert [item["verdict"] for item in result["assertion_reviews"] if item["id"] != "a1"] == [
            "supported",
            "supported",
        ]
        assert [item["verdict"] for item in result["required_point_reviews"]] == [
            "present"
        ]


def test_malformed_duplicate_truncated_and_sentinel_safe_errors():
    sources = _council_sources()

    def run_raw(raw_factory):
        def factory(request):
            return raw_factory(request)

        return _run(_article(), sources, review_factory=factory)[0]

    result = run_raw(lambda _req: "{not json")
    _assert_incomplete(result, "malformed_json")

    result = run_raw(
        lambda req: '{"version":"claim-review/1","digest":"'
        + req["digest"]
        + '","assertions":['
    )
    _assert_incomplete(result, "truncated_json")

    result = run_raw(
        lambda req: '{"version":"claim-review/1","digest":"'
        + req["digest"]
        + '","digest":"'
        + req["digest"]
        + '","assertions":[],"required_points":[]}'
    )
    _assert_incomplete(result, "duplicate_key")

    sentinel = "sk-credential-like-sentinel-9f3a"

    def broken_transport(_request):
        raise RuntimeError(f"offline failure {sentinel}")

    rev_calls: list = []
    result = review_artifact(
        _article(),
        sources,
        pin=PIN,
        extraction_transport=_transport(
            lambda request: _extraction_response(request, DEFAULT_ASSERTIVE),
            routing=_routing_for(PIN),
            calls=rev_calls,
        ),
        review_transport=broken_transport,
        required_points=REQUIRED_POINTS,
    )
    _assert_incomplete(result, "transport_error")
    assert sentinel not in json.dumps(result)

    def sentinel_extra_key(request):
        response = _positive_response(request, sources)
        response[sentinel] = "value"
        return response

    result, _, _ = _run(_article(), sources, review_factory=sentinel_extra_key)
    _assert_incomplete(result, "extra_key")
    assert sentinel not in json.dumps(result)

    def sentinel_unknown_id(request):
        response = _positive_response(request, sources)
        response["assertions"][0]["id"] = sentinel
        return response

    result, _, _ = _run(_article(), sources, review_factory=sentinel_unknown_id)
    _assert_incomplete(result, "unknown_assertion")
    assert sentinel not in json.dumps(result)


def test_routing_finish_checker_and_envelope_are_pinned_and_complete():
    sources = _council_sources()
    factory = lambda request: _positive_response(request, sources)

    token_limit = {
        "checker": copy.deepcopy(PIN["checker"]),
        "finish": "token_limit",
    }
    result, _, _ = _run(
        _article(), sources, review_factory=factory, review_routing=token_limit
    )
    _assert_incomplete(result, "token_limit")

    incomplete = {
        "checker": copy.deepcopy(PIN["checker"]),
        "finish": "stopped",
    }
    result, _, _ = _run(
        _article(), sources, review_factory=factory, review_routing=incomplete
    )
    _assert_incomplete(result, "incomplete_transport")

    checker_mismatch = {
        "checker": {"model": "gemini-latest", "family": "google"},
        "finish": "complete",
    }
    result, _, _ = _run(
        _article(), sources, review_factory=factory, review_routing=checker_mismatch
    )
    _assert_incomplete(result, "checker_mismatch")

    routing_with_writer = {
        "checker": copy.deepcopy(PIN["checker"]),
        "finish": "complete",
        "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
    }
    result, _, _ = _run(
        _article(), sources, review_factory=factory, review_routing=routing_with_writer
    )
    _assert_incomplete(result, "extra_key")

    def envelope_with_writer(request):
        raw = json.dumps(_positive_response(request, sources), ensure_ascii=False)
        return {
            "raw": raw,
            "routing": _routing_for(PIN),
            "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
        }

    result, _, _ = _run(_article(), sources, review_factory=envelope_with_writer)
    _assert_incomplete(result, "extra_key")

    rev_calls: list = []
    result = review_artifact(
        _article(),
        sources,
        pin=PIN,
        extraction_transport=_transport(
            lambda request: _extraction_response(request, DEFAULT_ASSERTIVE),
            routing=_routing_for(PIN),
            calls=rev_calls,
        ),
        review_transport=None,  # type: ignore[arg-type]
        required_points=REQUIRED_POINTS,
    )
    _assert_incomplete(result, "invalid_transport")


def test_incomplete_extraction_blocks_before_review_transport():
    sources = _council_sources()

    def extraction_factory(request):
        response = _extraction_response(request, DEFAULT_ASSERTIVE)
        response["surfaces"] = [
            surface for surface in response["surfaces"] if surface["path"] != "/title"
        ]
        return response

    result, ext_calls, rev_calls = _run(
        _article(),
        sources,
        review_factory=lambda request: _positive_response(request, sources),
        extraction_factory=extraction_factory,
    )
    assert len(ext_calls) == 1
    assert rev_calls == []
    _assert_incomplete(result, "missing_surface")

    token_limit_extraction = {
        "checker": copy.deepcopy(PIN["checker"]),
        "finish": "token_limit",
    }
    result, ext_calls, rev_calls = _run(
        _article(),
        sources,
        review_factory=lambda request: _positive_response(request, sources),
        extraction_routing=token_limit_extraction,
    )
    assert len(ext_calls) == 1
    assert rev_calls == []
    _assert_incomplete(result, "token_limit")


def test_attribution_required_point_fails_review_without_in_text_attribution():
    sources = _council_sources()
    points = [
        {
            "id": "caveat",
            "description": "The pool may reopen in June, pending inspection.",
            "attribution_required": True,
            "attribution": "Council Gazette (citing the Parks Office)",
        }
    ]
    result, _ext_calls, rev_calls = _run(
        _article(),
        sources,
        review_factory=lambda request: _positive_response(request, sources),
        required_points=points,
    )
    assert rev_calls[0]["required_points"] == points
    # Missing in-text attribution is a correction trigger, not an envelope
    # failure: the review stays complete and marks the point omitted with the
    # explicit attribution_missing marker.
    assert result["complete"] is True
    assert result["blockers"] == []
    (point_review,) = result["required_point_reviews"]
    assert point_review["verdict"] == "omitted"
    assert point_review.get("attribution_missing") is True
    assert "missing attribution" in point_review["reason"]


def test_attribution_required_point_passes_when_copy_attributes_the_claim():
    sources = _council_sources()
    points = [
        {
            "id": "caveat",
            "description": "The pool may reopen in June, pending inspection.",
            "attribution_required": True,
            "attribution": "Council Gazette (citing the Parks Office)",
        }
    ]
    artifact = _article(
        body_markdown=(
            "According to the Council Gazette, citing the Parks Office, "
            + BODY
        )
    )
    result, _ext_calls, _rev_calls = _run(
        artifact,
        sources,
        review_factory=lambda request: _positive_response(request, sources),
        required_points=points,
    )
    assert result["complete"] is True
    assert result["blockers"] == []
    assert result["required_point_reviews"][0]["verdict"] == "present"


def test_attribution_required_point_passes_when_same_paragraph_attributes_earlier():
    sources = _council_sources()
    points = [
        {
            "id": "caveat",
            "description": "The pool may reopen in June.",
            "attribution_required": True,
            "attribution": "Council Gazette (citing the Parks Office)",
        }
    ]
    artifact = _article(
        body_markdown=(
            "The Council Gazette, citing the Parks Office, reported this. "
            "The fee is £12 per visit. The same report says the following. "
            "The pool may reopen in June, pending inspection."
        )
    )
    result, _ext_calls, _rev_calls = _run(
        artifact,
        sources,
        review_factory=lambda request: _positive_response(request, sources),
        required_points=points,
    )
    assert result["complete"] is True
    assert result["blockers"] == []
    assert result["required_point_reviews"][0]["verdict"] == "present"


def test_attribution_required_point_rejects_reference_in_another_paragraph():
    sources = _council_sources()
    points = [
        {
            "id": "caveat",
            "description": "The pool may reopen in June.",
            "attribution_required": True,
            "attribution": "Council Gazette (citing the Parks Office)",
        }
    ]
    artifact = _article(
        body_markdown=(
            "The Council Gazette, citing the Parks Office, reported this. "
            "The fee is £12 per visit. The same report says the following.\n\n"
            "The pool may reopen in June, pending inspection."
        )
    )
    result, _ext_calls, _rev_calls = _run(
        artifact,
        sources,
        review_factory=lambda request: _positive_response(request, sources),
        required_points=points,
    )
    assert result["complete"] is True
    assert result["blockers"] == []
    point_review = result["required_point_reviews"][0]
    assert point_review["verdict"] == "omitted"
    assert point_review.get("attribution_missing") is True


@pytest.mark.parametrize(
    ("point", "code"),
    [
        (
            {
                "id": "caveat",
                "description": "The pool may reopen in June.",
                "attribution_required": True,
            },
            "missing_key",
        ),
        (
            {
                "id": "caveat",
                "description": "The pool may reopen in June.",
                "attribution_required": True,
                "attribution": "   ",
            },
            "invalid_required_point",
        ),
        (
            {
                "id": "caveat",
                "description": "The pool may reopen in June.",
                "attribution_required": False,
                "attribution": "Council Gazette",
            },
            "invalid_required_point",
        ),
        (
            {
                "id": "caveat",
                "description": "The pool may reopen in June.",
                "attribution_required": "yes",
                "attribution": "Council Gazette",
            },
            "invalid_required_point",
        ),
    ],
)
def test_attribution_required_point_shape_is_validated_before_transport(point, code):
    sources = _council_sources()
    result, ext_calls, rev_calls = _run(
        _article(),
        sources,
        review_factory=lambda request: _positive_response(request, sources),
        required_points=[point],
    )
    assert ext_calls == [] and rev_calls == []
    _assert_incomplete(result, code)


def test_source_passage_bounds_fail_closed_before_any_transport():
    from editorial.models import PASSAGE_CHAR_LIMIT

    at_boundary = "x" * PASSAGE_CHAR_LIMIT
    source = Source(
        id="src_boundary",
        passages=[at_boundary],
        passage_ids=["p_boundary"],
    )
    frozen = claim_review._freeze_sources([source])
    assert frozen[0]["passages"][0]["text"] == at_boundary

    too_long = Source(
        id="src_too_long",
        passages=["x" * (PASSAGE_CHAR_LIMIT + 1)],
        passage_ids=["p_too_long"],
    )
    result, ext_calls, rev_calls = _run(
        _article(),
        [too_long],
        review_factory=lambda request: None,
    )
    assert ext_calls == [] and rev_calls == []
    _assert_incomplete(result, "passage_overflow")

    too_much = Source(
        id="src_too_much",
        passages=["x" * PASSAGE_CHAR_LIMIT] * 21,
        passage_ids=[f"p_{index}" for index in range(21)],
    )
    result, ext_calls, rev_calls = _run(
        _article(),
        [too_much],
        review_factory=lambda request: None,
    )
    assert ext_calls == [] and rev_calls == []
    _assert_incomplete(result, "passages_total_overflow")


def test_saved_run5_review_repairs_a10_a24_and_maps_deduplicated_surfaces():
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

    result = review_artifact(
        artifact,
        sources,
        pin=pin,
        extraction_transport=extraction_transport,
        review_transport=review_transport,
        required_points=fixture["required_points"],
    )

    assert result["complete"] is True
    assert result["blockers"] == []
    inventory = inventory_artifact(artifact)
    assert len(inventory["surfaces"]) == 34
    assert len(extraction_calls) == 1
    assert len(extraction_calls[0]["surfaces"]) == 17
    assert len(review_calls) == 1
    assert len(review_calls[0]["surfaces"]) == 17
    assert len(review_calls[0]["assertions"]) == 73

    reviews = result["assertion_reviews"]
    assert len(reviews) == 146
    assert len({item["id"] for item in reviews}) == 146
    assert {item["verdict"] for item in reviews} == {"supported"}
    path_counts = {}
    for item in reviews:
        path_counts[item["path"]] = path_counts.get(item["path"], 0) + 1
    assert path_counts["/body_markdown"] == 66
    assert path_counts["/document/body_markdown"] == 66
    assert sum(
        count
        for path, count in path_counts.items()
        if path in {"/body_markdown", "/document/body_markdown"}
    ) == 132
    repaired_ids = {
        item["id"] for item in reviews if item.get("literal_repaired") is True
    }
    assert repaired_ids == {"a10", "a24", "a83", "a97"}

    wire_passages = {
        source["id"]: {
            passage["passage_id"]: passage["text"]
            for passage in source["passages"]
        }
        for source in review_calls[0]["sources"]
    }
    by_id = {item["id"]: item for item in reviews}
    for item_id in ("a10", "a24"):
        review = by_id[item_id]
        assert review["verdict"] == "supported"
        assert review["literal_repaired"] is True
        repaired = [
            citation
            for citation in review["citations"]
            if citation.get("literal_repaired") is True
        ]
        assert len(repaired) == 1
        for citation in review["citations"]:
            passage = wire_passages[citation["source_id"]][citation["passage_id"]]
            assert passage[citation["start"]:citation["end"]] == citation["literal"]
    a10_literal = next(
        citation["literal"]
        for citation in by_id["a10"]["citations"]
        if citation.get("literal_repaired") is True
    )
    assert a10_literal.startswith("El gobierno de la entidad solicitó")
    assert "el gobierno" not in a10_literal
    a24_literal = next(
        citation["literal"]
        for citation in by_id["a24"]["citations"]
        if citation.get("literal_repaired") is True
    )
    assert a24_literal.startswith("omitiendo la existencia de dicha negativa")
    assert "omitindo" not in a24_literal


def test_citation_case_whitespace_repair_is_recorded_and_long_mismatch_stays_local():
    sources = _council_sources()

    def mutate_case_whitespace(response):
        response["assertions"][1]["citations"][0]["literal"] = (
            "the pool may reopen in june,\n  pending inspection."
        )
        response["required_points"][0]["citations"][0]["literal"] = (
            "Pending   Inspection"
        )

    repaired = _result_from_mutation(sources, mutate_case_whitespace)
    assert repaired["complete"] is True
    assert repaired["blockers"] == []
    assertion = repaired["assertion_reviews"][1]
    assert assertion["verdict"] == "supported"
    assert assertion["literal_repaired"] is True
    citation = assertion["citations"][0]
    assert citation["literal"] == "The pool may reopen in June, pending inspection."
    assert citation["literal_repaired"] is True
    assert citation["start"] == COUNCIL_PASSAGE.index(citation["literal"])
    assert citation["end"] == citation["start"] + len(citation["literal"])
    point = repaired["required_point_reviews"][0]
    assert point["literal_repaired"] is True
    assert point["citations"][0]["literal"] == "pending inspection"
    assert point["citations"][0]["literal_repaired"] is True
    assert point["citations"][0]["start"] == COUNCIL_PASSAGE.index(
        "pending inspection"
    )

    def mutate_long_mismatch(response):
        response["assertions"][1]["citations"][0]["literal"] = (
            "An unrelated reviewer transcript with almost no overlap."
        )

    mismatched = _result_from_mutation(sources, mutate_long_mismatch)
    review = _assert_localized_unresolved(
        mismatched, "literal_mismatch", index=1, part="citation"
    )
    assert "literal_repaired" not in review
    assert review["citations"] == []


def _recommendation_extraction_factory(body_segments, body_text):
    def factory(request: dict) -> dict:
        surfaces = []
        for surface in request["surfaces"]:
            path = surface["path"]
            text = _text(surface)
            if path == "/body_markdown":
                assert text == body_text
                segments = body_segments
            elif path == "/title":
                segments = [
                    {
                        "classification": "nonassertive",
                        "text": text,
                        "reason": "headline label",
                    }
                ]
            else:
                segments = [
                    {
                        "classification": "nonassertive",
                        "text": text,
                        "reason": "label or navigation",
                    }
                ]
            surfaces.append({"path": path, "segments": segments})
        return {
            "version": request["version"],
            "digest": request["digest"],
            "surfaces": surfaces,
        }

    return factory


def test_recommendation_advice_without_factual_assertions_is_not_reviewed():
    body = COUNCIL_PASSAGE + " Book early to secure a place."
    artifact = _article(body_markdown=body)
    sources = _council_sources()
    extraction_factory = _recommendation_extraction_factory(
        [
            {
                "classification": "assertive",
                "text": COUNCIL_PASSAGE,
                "assertions": [
                    {"text": "The pool may reopen in June, pending inspection."},
                    {"text": "The fee is £12 per visit."},
                ],
            },
            {
                "classification": "recommendation",
                "text": "Book early to secure a place.",
                "assertions": [],
            },
        ],
        body,
    )
    result, _ext_calls, rev_calls = _run(
        artifact,
        sources,
        review_factory=lambda request: _positive_response(request, sources),
        extraction_factory=extraction_factory,
    )
    assert result["complete"] is True
    assert result["blockers"] == []
    reviewed_texts = [
        review["text"] for review in result["assertion_reviews"]
    ]
    assert reviewed_texts == [
        "The pool may reopen in June, pending inspection.",
        "The fee is £12 per visit.",
    ]
    assert not any("Book early" in text for text in reviewed_texts)
    reviewed_request_texts = [
        assertion["text"] for assertion in rev_calls[0]["assertions"]
    ]
    assert reviewed_request_texts == reviewed_texts


def test_embedded_factual_assertion_in_recommendation_is_reviewed_and_flagged():
    body = "The fee is £12 per visit. Book early to secure a place."
    artifact = _article(
        title="Fee note",
        body_markdown=body,
        dek="What to know.",
        excerpt="An excerpt.",
        meta_title="Meta title",
        meta_description="Meta description.",
    )
    sources = _council_sources()
    extraction_factory = _recommendation_extraction_factory(
        [
            {
                "classification": "recommendation",
                "text": body,
                "assertions": [{"text": "The fee is £12 per visit."}],
                "reason": "recommendation carrying one factual premise",
            }
        ],
        body,
    )

    def review_factory(request: dict) -> dict:
        specs = {
            assertion["text"]: _assertion_review(
                verdict="unresolved",
                citations=[],
                reason="The advice premise is not established by the cited passage.",
            )
            for assertion in request["assertions"]
        }
        return _review_response(request, specs, {})

    result, _ext_calls, _rev_calls = _run(
        artifact,
        sources,
        review_factory=review_factory,
        extraction_factory=extraction_factory,
        required_points=[],
    )
    assert result["complete"] is True
    assert [row["text"] for row in result["assertion_reviews"]] == [
        "The fee is £12 per visit."
    ]
    review = result["assertion_reviews"][0]
    assert review["verdict"] == "unresolved"
    assert review["reason"] == (
        "The advice premise is not established by the cited passage."
    )
