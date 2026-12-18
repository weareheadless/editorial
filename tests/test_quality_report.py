"""Offline factual quality/1 report over real extraction and claim review."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from editorial.models import Artifact, Source, compute_excerpt_digest
from editorial.providers.quality_report import (
    QualityBindings,
    build_quality_report,
    canonical_report_hash,
    validate_quality_report,
)
from editorial.quality_surfaces import inventory_artifact

PIN = {
    "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
    "checker": {"model": "gemini-3.5-flash-lite", "family": "google"},
}
BODY = (
    "The pool may reopen in June, pending inspection. "
    "The fee is £12 per visit."
)
SOURCE_SECRET = " SECRET_SOURCE_MARKER_NOT_FOR_REPORT"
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


def _digest(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode("utf-8")).hexdigest()


def _bindings(**overrides) -> QualityBindings:
    values = {
        "commission_digest": _digest("commission"),
        "packet_digest": _digest("packet"),
        "manifest_id": "manifest_demo",
        "manifest_hash": _digest("manifest"),
        "tenant": "tenant_demo",
        "post_id": "post_demo",
        "locale": "en",
        "artifact_id": "art_demo",
        "artifact_revision": 3,
    }
    values.update(overrides)
    return QualityBindings(**values)


def _routing_for(pin: dict) -> dict:
    return {"checker": dict(pin["checker"]), "finish": "complete"}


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
            if isinstance(spec, tuple):
                spec = [spec]
            assertions = [{"kind": kind, "text": literal} for kind, literal in spec]
            segments = [
                {
                    "start": 0,
                    "end": len(text),
                    "literal": text,
                    "classification": "assertive",
                    "assertions": assertions,
                }
            ]
        else:
            segments = [
                {
                    "start": 0,
                    "end": len(text),
                    "literal": text,
                    "classification": "nonassertive",
                    "reason": "label or navigation",
                }
            ]
        surfaces.append({"path": path, "segments": segments})
    return {
        "version": request["version"],
        "digest": request["digest"],
        "surfaces": surfaces,
    }


def _transport(factory, *, routing: dict, calls: list):
    def transport(request: dict) -> dict:
        calls.append(copy.deepcopy(request))
        response = factory(request) if callable(factory) else factory
        raw = response if isinstance(response, str) else json.dumps(response, ensure_ascii=False)
        return {"raw": raw, "routing": copy.deepcopy(routing)}

    return transport


def _article(**overrides) -> Artifact:
    values = {
        "id": "art_demo",
        "post_id": "post_demo",
        "locale": "en",
        "revision": 3,
        "deliverable": "article",
        "role": "original",
        "title": "The pool may reopen in June",
        "dek": "Dek literal.",
        "slug": "pool-reopening",
        "body_markdown": BODY,
        "excerpt": "Excerpt literal.",
        "meta_title": "Meta title",
        "meta_description": "Meta description.",
        "tags": ["tag"],
    }
    values.update(overrides)
    return Artifact(**values)


def _sources() -> list[Source]:
    passage = BODY + SOURCE_SECRET
    return [
        Source(
            id="src_council",
            sha256=_digest("src_council"),
            text=passage,
            passages=[passage],
            passage_ids=["p_council"],
        )
    ]


def _passage_text(sources, source_id: str, passage_id: str) -> str:
    for source in sources:
        if source.id == source_id:
            return dict(zip(source.passage_ids, source.passages))[passage_id]
    raise AssertionError(source_id)


def _cite(sources, source_id: str, passage_id: str, needle: str) -> dict:
    text = _passage_text(sources, source_id, passage_id)
    start = text.index(needle)
    return {
        "source_id": source_id,
        "passage_id": passage_id,
        "start": start,
        "end": start + len(needle),
        "literal": needle,
    }


def _span(text: str, needle: str) -> dict:
    start = text.index(needle)
    return {"start": start, "end": start + len(needle), "literal": needle}


def _copy_span(request: dict, path: str, needle: str) -> dict:
    surface = next(surface for surface in request["surfaces"] if surface["path"] == path)
    return {"path": path, **_span(_text(surface), needle)}


def _assertion_review(
    verdict: str = "supported",
    *,
    citations=(),
    reason: str = "The cited passage directly states this.",
) -> dict:
    return {
        "verdict": verdict,
        "reason": reason,
        "scope": {"status": "matches", "reason": "Claim scope matches the passage."},
        "certainty": {"status": "matches", "reason": "Certainty matches the passage."},
        "inference": {
            "status": "directly_stated",
            "reason": "The claim is stated in the passage.",
        },
        "citations": list(citations),
    }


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


def _review_response(request: dict, assertion_specs: dict, point_specs: dict) -> dict:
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


def _positive_point_specs(request: dict, sources) -> dict:
    return {
        point["id"]: _point_review(
            citations=[_cite(sources, "src_council", "p_council", "pending inspection")],
            copy_spans=[_copy_span(request, "/body_markdown", "pending inspection")],
        )
        for point in request["required_points"]
    }


def _positive_response(request: dict, sources) -> dict:
    return _review_response(
        request,
        _positive_assertion_specs(sources),
        _positive_point_specs(request, sources),
    )


def _run(
    artifact: Artifact,
    sources,
    *,
    review_factory,
    bindings: QualityBindings | None = None,
    required_points=REQUIRED_POINTS,
    extraction_factory=None,
    pin=PIN,
):
    ext_calls: list = []
    rev_calls: list = []
    if extraction_factory is None:
        extraction_factory = lambda request: _extraction_response(
            request, DEFAULT_ASSERTIVE
        )
    ext_transport = _transport(
        extraction_factory, routing=_routing_for(pin), calls=ext_calls
    )
    rev_transport = _transport(
        review_factory, routing=_routing_for(pin), calls=rev_calls
    )
    report = build_quality_report(
        artifact,
        sources,
        bindings=_bindings() if bindings is None else bindings,
        required_points=required_points,
        pin=pin,
        extraction_transport=ext_transport,
        review_transport=rev_transport,
    )
    return report, ext_calls, rev_calls


_NO_EXPECTED = object()


def _validate(
    report,
    artifact,
    sources,
    *,
    expected=_NO_EXPECTED,
    bindings=None,
    required_points=REQUIRED_POINTS,
    pin=PIN,
    review_input_digest=None,
):
    return validate_quality_report(
        report,
        artifact,
        sources,
        bindings=_bindings() if bindings is None else bindings,
        required_points=required_points,
        pin=pin,
        expected_report_hash=(
            report["report_hash"] if expected is _NO_EXPECTED else expected
        ),
        review_input_digest=review_input_digest,
    )


def _poison_reasons(value, poison: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "reason" and isinstance(child, str):
                value[key] = poison
            else:
                _poison_reasons(child, poison)
    elif isinstance(value, list):
        for child in value:
            _poison_reasons(child, poison)


def _assert_no_forbidden(value) -> None:
    forbidden = {
        "approved",
        "approval",
        "reviewable",
        "reviewability",
        "truth",
        "verified",
        "literal",
        "text",
        "passages",
        "source_text",
        "calculation",
    }
    if isinstance(value, dict):
        for key, child in value.items():
            assert key not in forbidden, key
            _assert_no_forbidden(child)
    elif isinstance(value, list):
        for child in value:
            _assert_no_forbidden(child)


def test_supported_control_is_facts_complete_bound_and_compact():
    sources = _sources()
    artifact = _article()

    def factory(request):
        return _positive_response(request, sources)

    report, ext_calls, rev_calls = _run(artifact, sources, review_factory=factory)

    assert len(ext_calls) == 1 and len(rev_calls) == 1
    assert report["schemaVersion"] == "quality/1"
    assert report["stage"] == "factual"
    assert report["status"] == "facts_complete"
    assert report["blockers"] == []
    assert report["report_hash"] == canonical_report_hash(report)

    bindings = report["bindings"]
    expected_bindings = _bindings()
    assert bindings["commission_digest"] == expected_bindings.commission_digest
    assert bindings["packet_digest"] == expected_bindings.packet_digest
    assert bindings["manifest_id"] == expected_bindings.manifest_id
    assert bindings["manifest_hash"] == expected_bindings.manifest_hash
    assert bindings["tenant"] == expected_bindings.tenant
    assert bindings["post"] == expected_bindings.post_id
    assert bindings["locale"] == expected_bindings.locale
    assert bindings["artifact_id"] == expected_bindings.artifact_id
    assert bindings["artifact_revision"] == expected_bindings.artifact_revision
    assert bindings["surfaces_digest"] == inventory_artifact(artifact)["digest"]
    source = sources[0]
    assert bindings["sources"] == [
        {
            "id": source.id,
            "sha256": source.sha256,
            "excerpt_digest": compute_excerpt_digest(
                list(source.passage_ids), list(source.passages), source.text
            ),
        }
    ]
    assert bindings["required_points"] == REQUIRED_POINTS
    assert bindings["checker_routing"] == PIN["checker"]
    assert bindings["review_input_digest"] == rev_calls[0]["digest"]

    assertions = report["verdicts"]["assertions"]
    assert len(assertions) == 3
    assert all(item["verdict"] == "supported" for item in assertions)
    assert all(item["reason"] == "assertion_supported" for item in assertions)
    request_assertions = rev_calls[0]["assertions"]
    assert [
        (item["path"], item["start"], item["end"]) for item in assertions
    ] == [
        (item["path"], item["start"], item["end"]) for item in request_assertions
    ]
    assert assertions[0]["path"] == "/title"
    assert assertions[0]["evidence"]
    assert set(assertions[0]["evidence"][0]) == {
        "source_id",
        "passage_id",
        "start",
        "end",
    }
    point = report["verdicts"]["required_points"][0]
    assert point["id"] == "caveat"
    assert point["verdict"] == "present"
    assert point["reason"] == "required_point_present"
    assert point["evidence"]
    span = _span(BODY, "pending inspection")
    assert point["copy"] == [
        {
            "path": "/body_markdown",
            "start": span["start"],
            "end": span["end"],
        }
    ]

    payload = json.dumps(report, ensure_ascii=False)
    assert "SECRET_SOURCE_MARKER" not in payload
    assert BODY not in payload
    _assert_no_forbidden(report)

    validation = _validate(
        report,
        artifact,
        sources,
        review_input_digest=rev_calls[0]["digest"],
    )
    assert validation == {"valid": True, "reason": None, "field": None}


def test_model_reasons_are_replaced_by_allowlisted_codes_without_leaks():
    sources = _sources()
    artifact = _article()
    quoted_secret = f"Quoted source: {BODY} {SOURCE_SECRET} sk-secret-model-reason-99"

    def poisoned(request):
        response = _positive_response(request, sources)
        _poison_reasons(response, quoted_secret)
        return response

    report, _, _ = _run(artifact, sources, review_factory=poisoned)
    assert report["status"] == "facts_complete"
    assertions = report["verdicts"]["assertions"]
    assert [item["reason"] for item in assertions] == [
        "assertion_supported"
    ] * len(assertions)
    assert report["verdicts"]["required_points"][0]["reason"] == "required_point_present"
    payload = json.dumps(report, ensure_ascii=False)
    assert quoted_secret not in payload
    assert "sk-secret-model-reason-99" not in payload
    assert SOURCE_SECRET not in payload
    assert BODY not in payload
    assert _validate(report, artifact, sources)["valid"] is True


def test_contradicted_assertion_needs_edit_even_when_review_complete():
    sources = _sources()
    artifact = _article()

    def factory(request):
        response = _positive_response(request, sources)
        response["assertions"][1]["verdict"] = "contradicted"
        return response

    report, _, _ = _run(artifact, sources, review_factory=factory)
    assert report["status"] == "needs_edit"
    assert report["blockers"] == ["assertion_contradicted"]
    contradicted = [
        item
        for item in report["verdicts"]["assertions"]
        if item["verdict"] == "contradicted"
    ]
    assert len(contradicted) == 1
    assert contradicted[0]["evidence"]
    validation = _validate(report, artifact, sources)
    assert validation["valid"] is True


def test_omitted_qualification_needs_edit_despite_complete_review():
    sources = _sources()
    artifact = _article()

    def factory(request):
        assertion_specs = _positive_assertion_specs(sources)
        point_specs = {
            point["id"]: _point_review(
                "omitted",
                citations=[_cite(sources, "src_council", "p_council", "pending inspection")],
                copy_spans=[],
                reason="The draft omits that reopening is pending inspection.",
            )
            for point in request["required_points"]
        }
        return _review_response(request, assertion_specs, point_specs)

    report, _, _ = _run(artifact, sources, review_factory=factory)
    assert report["status"] == "needs_edit"
    assert report["blockers"] == ["required_point_omitted"]
    point = report["verdicts"]["required_points"][0]
    assert point["verdict"] == "omitted"
    assert point["copy"] == []
    assert point["evidence"]
    validation = _validate(report, artifact, sources)
    assert validation["valid"] is True


def test_unresolved_and_missing_assertions_are_needs_reporting():
    sources = _sources()
    artifact = _article()

    def unresolved_factory(request):
        response = _positive_response(request, sources)
        response["assertions"][1]["verdict"] = "unresolved"
        response["assertions"][1]["reason"] = "The source does not settle this."
        return response

    report, _, _ = _run(artifact, sources, review_factory=unresolved_factory)
    assert report["status"] == "needs_reporting"
    assert report["blockers"] == ["assertion_unresolved"]
    validation = _validate(report, artifact, sources)
    assert validation["valid"] is True

    def no_assertions_review(request):
        return _review_response(
            request,
            {},
            _positive_point_specs(request, sources),
        )

    report, _, _ = _run(
        artifact,
        sources,
        review_factory=no_assertions_review,
        extraction_factory=lambda request: _extraction_response(request, {}),
    )
    assert report["status"] == "needs_reporting"
    assert report["blockers"] == ["missing_assertions"]
    assert report["verdicts"]["assertions"] == []
    validation = _validate(report, artifact, sources)
    assert validation["valid"] is True


def test_changed_typed_title_and_content_keep_legacy_fingerprint_but_stale_surfaces():
    typed_body = "The pool may reopen in June, pending inspection."
    typed_doc = {
        "schemaVersion": "deliverable/1",
        "kind": "article",
        "locale": "en",
        "title": "Typed title v1",
        "slug": "typed-pool",
        "body_markdown": typed_body,
        "sources": [],
        "claims": [],
    }
    artifact = Artifact(
        id="art_demo",
        post_id="post_demo",
        locale="en",
        revision=3,
        deliverable="article",
        role="original",
        document=typed_doc,
    )
    sources = [
        Source(
            id="src_council",
            sha256=_digest("src_council"),
            text=typed_body,
            passages=[typed_body],
            passage_ids=["p_council"],
        )
    ]

    def review_factory(request):
        return _review_response(
            request,
            {
                typed_body: _assertion_review(
                    citations=[_cite(sources, "src_council", "p_council", typed_body)]
                )
            },
            _positive_point_specs_for_typed(request, sources, typed_body),
        )

    report, _, _ = _run(
        artifact,
        sources,
        review_factory=review_factory,
        extraction_factory=lambda request: _extraction_response(
            request, {"/document/body_markdown": [("fact", typed_body)]}
        ),
    )
    assert report["status"] == "facts_complete"
    original_fingerprint = artifact.fingerprint()
    mutated = artifact.model_copy(deep=True)
    mutated.document["title"] = "Typed title v2"
    mutated.document["body_markdown"] = "Typed content v2."
    assert mutated.fingerprint() == original_fingerprint
    assert inventory_artifact(mutated)["digest"] != inventory_artifact(artifact)["digest"]
    validation = _validate(report, mutated, sources)
    assert validation["valid"] is False
    assert validation["reason"] == "stale_surfaces_digest"
    assert validation["field"] == "bindings.surfaces_digest"


def _positive_point_specs_for_typed(request, sources, typed_body):
    body_surface = next(
        surface
        for surface in request["surfaces"]
        if surface["path"] == "/document/body_markdown"
    )
    copy = {
        "path": "/document/body_markdown",
        **_span(_text(body_surface), "pending inspection"),
    }
    return {
        point["id"]: _point_review(
            citations=[_cite(sources, "src_council", "p_council", "pending inspection")],
            copy_spans=[copy],
        )
        for point in request["required_points"]
    }


def test_stale_retained_passage_invalidates_report():
    sources = _sources()
    artifact = _article()
    report, _, _ = _run(
        artifact, sources, review_factory=lambda request: _positive_response(request, sources)
    )
    assert _validate(report, artifact, sources)["valid"] is True

    changed = copy.deepcopy(sources)
    changed[0].passages[0] = changed[0].passages[0].replace(
        "pending inspection", "pending review"
    )
    validation = _validate(report, artifact, changed)
    assert validation["valid"] is False
    assert validation["reason"] == "stale_sources"
    assert validation["field"] == "bindings.sources"


def test_checker_outage_failed_status_and_no_secret_persistence():
    sources = _sources()
    artifact = _article()
    sentinel = "sk-secret-checker-outage-sentinel-77"
    rev_calls: list = []

    def broken(request):
        rev_calls.append(copy.deepcopy(request))
        raise RuntimeError(f"checker outage with {sentinel}")

    ext_calls: list = []
    report = build_quality_report(
        artifact,
        sources,
        bindings=_bindings(),
        required_points=REQUIRED_POINTS,
        pin=PIN,
        extraction_transport=_transport(
            lambda request: _extraction_response(request, DEFAULT_ASSERTIVE),
            routing=_routing_for(PIN),
            calls=ext_calls,
        ),
        review_transport=broken,
    )
    assert len(ext_calls) == 1 and len(rev_calls) == 1
    assert report["status"] == "failed"
    assert report["blockers"] == ["transport_error"]
    assert report["verdicts"] == {"assertions": [], "required_points": []}
    payload = json.dumps(report, ensure_ascii=False)
    assert sentinel not in payload
    assert "SECRET_SOURCE_MARKER" not in payload
    assert report["report_hash"] == canonical_report_hash(report)
    assert _validate(report, artifact, sources)["valid"] is True
    _assert_no_forbidden(report)


def test_nonempty_required_points_and_single_original_article_are_required():
    sources = _sources()
    artifact = _article()
    report, ext_calls, rev_calls = _run(
        artifact,
        sources,
        review_factory=lambda request: _positive_response(request, sources),
        required_points=[],
    )
    assert report["status"] == "failed"
    assert "missing_required_points" in report["blockers"]
    assert ext_calls == [] and rev_calls == []

    localisation = artifact.model_copy(deep=True)
    localisation.role = "localisation"
    localisation.parent_hash = "sha256:" + "a" * 64
    report, ext_calls, rev_calls = _run(
        localisation,
        sources,
        review_factory=lambda request: _positive_response(request, sources),
    )
    assert report["status"] == "failed"
    assert "not_original" in report["blockers"]
    assert ext_calls == [] and rev_calls == []


def test_coherent_forgery_flipping_contradicted_to_supported_is_rejected():
    sources = _sources()
    artifact = _article()

    def contradicted_factory(request):
        response = _positive_response(request, sources)
        response["assertions"][1]["verdict"] = "contradicted"
        response["assertions"][1]["reason"] = "SECRET model reason"
        return response

    report, _, _ = _run(artifact, sources, review_factory=contradicted_factory)
    assert report["status"] == "needs_edit"
    original_hash = report["report_hash"]

    forged = copy.deepcopy(report)
    forged["verdicts"]["assertions"][1]["verdict"] = "supported"
    forged["verdicts"]["assertions"][1]["reason"] = "assertion_supported"
    forged["status"] = "facts_complete"
    forged["blockers"] = []
    forged["report_hash"] = canonical_report_hash(forged)
    validation = _validate(forged, artifact, sources, expected=original_hash)
    assert validation == {
        "valid": False,
        "reason": "report_hash_mismatch",
        "field": "report_hash",
    }


def test_coherent_forgery_removing_bad_assertion_is_rejected():
    sources = _sources()
    artifact = _article()

    def contradicted_factory(request):
        response = _positive_response(request, sources)
        response["assertions"][1]["verdict"] = "contradicted"
        return response

    report, _, _ = _run(artifact, sources, review_factory=contradicted_factory)
    original_hash = report["report_hash"]
    forged = copy.deepcopy(report)
    forged["verdicts"]["assertions"] = [
        item
        for item in forged["verdicts"]["assertions"]
        if item["verdict"] != "contradicted"
    ]
    forged["status"] = "facts_complete"
    forged["blockers"] = []
    forged["report_hash"] = canonical_report_hash(forged)
    validation = _validate(forged, artifact, sources, expected=original_hash)
    assert validation["valid"] is False
    assert validation["reason"] == "report_hash_mismatch"
    assert validation["field"] == "report_hash"


def test_expected_report_hash_is_mandatory():
    sources = _sources()
    artifact = _article()
    report, _, _ = _run(
        artifact, sources, review_factory=lambda request: _positive_response(request, sources)
    )
    with pytest.raises(TypeError):
        validate_quality_report(
            report,
            artifact,
            sources,
            bindings=_bindings(),
            required_points=REQUIRED_POINTS,
            pin=PIN,
        )
    validation = _validate(report, artifact, sources, expected=None)
    assert validation["valid"] is False
    assert validation["reason"] == "invalid_expected_report_hash"


def test_rehashed_binding_is_still_rejected_by_recomputed_bindings():
    sources = _sources()
    artifact = _article()
    report, _, _ = _run(
        artifact, sources, review_factory=lambda request: _positive_response(request, sources)
    )
    rehashed_binding = copy.deepcopy(report)
    rehashed_binding["bindings"]["manifest_hash"] = _digest("other-manifest")
    rehashed_binding["report_hash"] = canonical_report_hash(rehashed_binding)
    validation = _validate(
        rehashed_binding,
        artifact,
        sources,
        expected=rehashed_binding["report_hash"],
    )
    assert validation["valid"] is False
    assert validation["reason"] == "stale_binding"
    assert validation["field"] == "bindings.manifest_hash"


def test_stale_summary_with_valid_self_hash_is_still_stale():
    sources = _sources()
    artifact = _article()
    report, _, _ = _run(
        artifact, sources, review_factory=lambda request: _positive_response(request, sources)
    )
    external_summary = copy.deepcopy(report)
    external_summary["report_hash"] = canonical_report_hash(external_summary)
    mutated = artifact.model_copy(deep=True)
    mutated.title = "A changed legacy title"
    mutated.dek = "Changed typed/dek content."
    validation = _validate(external_summary, mutated, sources)
    assert validation["valid"] is False
    assert validation["reason"] == "stale_surfaces_digest"


def test_missing_pin_fails_closed_without_transport_calls():
    sources = _sources()
    artifact = _article()
    calls: list = []

    def transport(request):
        calls.append(request)
        raise AssertionError("transport must not be called without a pin")

    report = build_quality_report(
        artifact,
        sources,
        bindings=_bindings(),
        required_points=REQUIRED_POINTS,
        pin={},
        extraction_transport=transport,
        review_transport=transport,
    )
    assert calls == []
    assert report["status"] == "failed"
    assert report["blockers"] == ["missing_key"]
    assert report["bindings"]["checker_routing"] is None

    validation = _validate(report, artifact, sources, pin={})
    assert validation["valid"] is False
    assert validation["reason"] == "invalid_current_bindings"
    assert validation["field"] == "missing_key"
    validation = _validate(report, artifact, sources, pin=PIN)
    assert validation["valid"] is False
    assert validation["reason"] == "stale_checker_routing"

    healthy, _, _ = _run(
        artifact, sources, review_factory=lambda request: _positive_response(request, sources)
    )
    forged = copy.deepcopy(healthy)
    forged["bindings"]["checker_routing"] = None
    forged["report_hash"] = canonical_report_hash(forged)
    validation = _validate(
        forged, artifact, sources, expected=forged["report_hash"]
    )
    assert validation["valid"] is False
    assert validation["reason"] == "stale_checker_routing"
    assert validation["field"] == "bindings.checker_routing"


def test_retained_sources_need_upstream_hash_and_matching_excerpt_digest():
    sources = _sources()
    artifact = _article()
    declared = copy.deepcopy(sources)
    declared[0].excerpt_digest = compute_excerpt_digest(
        list(declared[0].passage_ids), list(declared[0].passages), declared[0].text
    )
    valid_report, _, _ = _run(
        artifact,
        declared,
        review_factory=lambda request: _positive_response(request, declared),
    )
    assert valid_report["status"] == "facts_complete"
    assert _validate(valid_report, artifact, declared)["valid"] is True

    bad_excerpt = copy.deepcopy(declared)
    bad_excerpt[0].excerpt_digest = "excerpt/1:sha256:" + "0" * 64
    report, ext_calls, rev_calls = _run(
        artifact,
        bad_excerpt,
        review_factory=lambda request: _positive_response(request, bad_excerpt),
    )
    assert report["status"] == "failed"
    assert "source_excerpt_mismatch" in report["blockers"]
    assert ext_calls == [] and rev_calls == []
    validation = _validate(valid_report, artifact, bad_excerpt)
    assert validation["valid"] is False
    assert validation["reason"] == "invalid_current_bindings"
    assert validation["field"] == "source_excerpt_mismatch"

    for bad_sha in ("", "md5:abc", "sha256:xyz"):
        bad_hash = copy.deepcopy(sources)
        bad_hash[0].sha256 = bad_sha
        report, ext_calls, rev_calls = _run(
            artifact,
            bad_hash,
            review_factory=lambda request: _positive_response(request, bad_hash),
        )
        assert report["status"] == "failed"
        assert "invalid_source_hash" in report["blockers"]
        assert ext_calls == [] and rev_calls == []


def test_assertion_surface_span_is_bound_to_current_surfaces():
    sources = _sources()
    artifact = _article()
    report, _, rev_calls = _run(
        artifact, sources, review_factory=lambda request: _positive_response(request, sources)
    )
    assertions = report["verdicts"]["assertions"]
    assert [(item["path"], item["start"], item["end"]) for item in assertions] == [
        (item["path"], item["start"], item["end"])
        for item in rev_calls[0]["assertions"]
    ]
    forged = copy.deepcopy(report)
    forged["verdicts"]["assertions"][0]["path"] = "/missing_surface"
    forged["report_hash"] = canonical_report_hash(forged)
    validation = _validate(
        forged, artifact, sources, expected=forged["report_hash"]
    )
    assert validation["valid"] is False
    assert validation["reason"] == "invalid_assertion_span"

    forged = copy.deepcopy(report)
    forged["verdicts"]["assertions"][0]["end"] = 10_000
    forged["report_hash"] = canonical_report_hash(forged)
    validation = _validate(
        forged, artifact, sources, expected=forged["report_hash"]
    )
    assert validation["valid"] is False
    assert validation["reason"] == "invalid_assertion_span"
