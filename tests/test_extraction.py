"""Independent extraction boundary: strict protocol, routing pin, segments."""

from __future__ import annotations

import copy
import json

import pytest

from editorial.models import Artifact, Claim, Source
from editorial.providers import extraction
from editorial.providers.extraction import ExtractionError
from editorial import quality_surfaces as surfaces

from . import q0_extension_replay as ext

PIN = {
    "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
    "checker": {"model": "gemini-3.5-flash-lite", "family": "google"},
}
ROUTING = {
    "checker": {"model": "gemini-3.5-flash-lite", "family": "google"},
    "finish": "complete",
}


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


def _response(
    request: dict,
    *,
    assertive: dict | None = None,
    reasons: dict | None = None,
    overrides: dict | None = None,
) -> dict:
    assertive = assertive or {}
    reasons = reasons or {}
    overrides = overrides or {}
    raw_surfaces = []
    for surface in request["surfaces"]:
        path = surface["path"]
        text = _text(surface)
        if path in overrides:
            segments = copy.deepcopy(overrides[path])
        elif path in assertive:
            spec = assertive[path]
            if isinstance(spec, tuple):
                spec = [spec]
            if isinstance(spec, str):
                spec = [("fact", spec)]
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
                    "reason": reasons.get(path, "label or navigation"),
                }
            ]
        raw_surfaces.append({"path": path, "segments": segments})
    return {
        "version": request["version"],
        "digest": request["digest"],
        "surfaces": raw_surfaces,
    }


def _raw(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _transport(response_factory, *, routing=None, calls: list | None = None):
    def transport(request):
        if calls is not None:
            calls.append(copy.deepcopy(request))
        response = response_factory(request) if callable(response_factory) else response_factory
        return {
            "raw": _raw(response),
            "routing": copy.deepcopy(routing or ROUTING),
        }

    return transport


def _article(**overrides) -> Artifact:
    values = {
        "locale": "en",
        "deliverable": "article",
        "title": "A title",
        "dek": "A dek.",
        "slug": "a-title",
        "body_markdown": "Body sentence.",
        "excerpt": "An excerpt.",
        "meta_title": "Meta title",
        "meta_description": "Meta description.",
        "tags": ["tag"],
    }
    values.update(overrides)
    return Artifact(**values)


def _q0_artifact(case_id: str) -> Artifact:
    cases = {case["case_id"]: case for case in ext.load_cases()}
    return ext.build_artifact(ext.candidate_input(cases[case_id]))


def _expect_error(
    code: str,
    raw,
    request,
    *,
    pin=PIN,
    routing=ROUTING,
) -> ExtractionError:
    with pytest.raises(ExtractionError) as exc:
        extraction.parse_extraction_response(
            raw,
            request,
            pin=pin,
            routing=routing,
        )
    assert exc.value.code == code
    return exc.value


def test_request_comes_from_inventory_without_claims_provenance_or_answers():
    artifact = _article(
        title="Visible title",
        claims=[
            Claim(
                text="CLAIM_MARKER should never enter extraction",
                quote="QUOTE_MARKER",
                source_id="s1",
            )
        ],
        evidence={"note": "EVIDENCE_MARKER"},
        sources=[Source(id="s1", url="https://example.test/a", text="SOURCE_MARKER")],
        editorial={"model": "PROVENANCE_MARKER"},
    )
    inventory = surfaces.inventory_artifact(artifact)
    request = extraction.build_extraction_request(artifact)

    assert set(request) == {"version", "digest", "locale", "deliverable", "surfaces"}
    assert request["version"] == "extraction/1"
    assert request["digest"] == inventory["digest"]
    assert request["locale"] == inventory["locale"]
    assert request["deliverable"] == inventory["deliverable"]
    assert request["surfaces"] == inventory["surfaces"]

    payload = json.dumps(request, ensure_ascii=False)
    for marker in (
        "CLAIM_MARKER",
        "QUOTE_MARKER",
        "EVIDENCE_MARKER",
        "SOURCE_MARKER",
        "PROVENANCE_MARKER",
    ):
        assert marker not in payload
    for forbidden in ("claims", "evidence", "sources", "provenance", "answers"):
        assert forbidden not in payload


def test_positive_independent_control_uses_pinned_writer_and_resolved_checker():
    artifact = _article()
    request = extraction.build_extraction_request(artifact)
    calls: list[dict] = []
    transport = _transport(
        lambda req: _response(req, assertive={"/title": [("fact", "A title")]}),
        calls=calls,
    )
    result = extraction.extract_artifact(artifact, transport, pin=PIN)
    assert result["complete"] is True
    assert result["blockers"] == []
    assert result["identity"] == {
        "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
        "checker": {"model": "gemini-3.5-flash-lite", "family": "google"},
    }
    assert len(calls) == 1
    parsed = extraction.parse_extraction_response(
        _raw(_response(request, assertive={"/title": [("fact", "A title")]})),
        request,
        pin=PIN,
        routing=ROUTING,
    )
    assert parsed["identity"] == result["identity"]


@pytest.mark.parametrize(
    "case_id,assertive,expected_path,expected_kind,expected_text",
    [
        (
            "newsletter_subject_clean",
            {"/document/title": [("fact", "November workshop notes: 14 chairs restored")]},
            "/document/title",
            "fact",
            "November workshop notes: 14 chairs restored",
        ),
        (
            "collection_field_clean",
            {"/document/fields/1/value": [("calculation", "£1,240")]},
            "/document/fields/1/value",
            "calculation",
            "£1,240",
        ),
        (
            "spanish_certainty_clean",
            {
                "/body_markdown": [
                    (
                        "attribution",
                        "La autoridad informó que el monto de la contribución está en disputa y que no hay una cifra confirmada para 2027.",
                    )
                ]
            },
            "/body_markdown",
            "attribution",
            "La autoridad informó que el monto de la contribución está en disputa y que no hay una cifra confirmada para 2027.",
        ),
    ],
)
def test_genuine_q0_examples_complete_with_offline_transport(
    case_id, assertive, expected_path, expected_kind, expected_text
):
    artifact = _q0_artifact(case_id)
    request = extraction.build_extraction_request(artifact)
    calls: list[dict] = []
    result = extraction.extract_artifact(
        artifact,
        _transport(lambda req: _response(req, assertive=assertive), calls=calls),
        pin=PIN,
    )

    assert result["complete"] is True
    assert result["blockers"] == []
    assert result["digest"] == request["digest"]
    assert result["locale"] == request["locale"]
    assert result["deliverable"] == request["deliverable"]
    assert result["identity"] == {
        "writer": PIN["writer"],
        "checker": PIN["checker"],
    }
    assert len(calls) == 1
    assert {
        "claims",
        "evidence",
        "sources",
        "provenance",
        "answers",
    }.isdisjoint(calls[0])
    assert "routing" not in calls[0]
    assert "model" not in calls[0]

    assert len(result["surfaces"]) == len(request["surfaces"])
    assert [s["path"] for s in result["surfaces"]] == [
        s["path"] for s in request["surfaces"]
    ]
    for surface in result["surfaces"]:
        original = next(s for s in request["surfaces"] if s["path"] == surface["path"])
        assert surface["type"] == original["type"]
        assert surface["value"] == original["value"]
        assert surface.get("slot") == original.get("slot")
    assertion = next(item for item in result["assertions"] if item["path"] == expected_path)
    assert assertion["kind"] == expected_kind
    assert assertion["text"] == expected_text
    assert result["nonassertive_spans"]
    for forbidden in (
        "approved",
        "approval",
        "reviewable",
        "truth",
        "verified",
    ):
        assert forbidden not in result


def test_spanish_multi_segment_offsets_nonassertive_reason_and_atomic_assertions():
    artifact = _q0_artifact("spanish_certainty_clean")
    body = artifact.body_markdown
    heading = "## Contribución\n\n"
    sentence = body[len(heading):]
    request = extraction.build_extraction_request(artifact)
    segments = [
        {
            "start": 0,
            "end": len(heading),
            "literal": heading,
            "classification": "nonassertive",
            "reason": "section heading",
        },
        {
            "start": len(heading),
            "end": len(body),
            "literal": sentence,
            "classification": "assertive",
            "assertions": [
                {"kind": "attribution", "text": sentence},
                {"kind": "fact", "text": "está en disputa"},
            ],
        },
    ]
    response = _response(request, overrides={"/body_markdown": segments})
    result = extraction.extract_artifact(artifact, _transport(response), pin=PIN)
    assert result["complete"] is True
    body_entry = next(s for s in result["surfaces"] if s["path"] == "/body_markdown")
    assert [seg["classification"] for seg in body_entry["segments"]] == [
        "nonassertive",
        "assertive",
    ]
    assert body_entry["segments"][0]["reason"] == "section heading"
    assert len(body_entry["segments"][1]["assertions"]) == 2
    assert {item["kind"] for item in result["assertions"]} == {"attribution", "fact"}


def test_unicode_code_point_offsets_and_factual_premises_are_separate():
    artifact = _article(title="A😀B", body_markdown="")
    request = extraction.build_extraction_request(artifact)
    title_text = "A😀B"
    response = _response(
        request,
        overrides={
            "/title": [
                {
                    "start": 0,
                    "end": 2,
                    "literal": "A😀",
                    "classification": "assertive",
                    "assertions": [
                        {"kind": "fact", "text": "A😀"},
                        {"kind": "opinion", "text": "A😀"},
                    ],
                },
                {
                    "start": 2,
                    "end": 3,
                    "literal": "B",
                    "classification": "nonassertive",
                    "reason": "label",
                },
            ]
        },
    )
    assert len(title_text) == 3
    result = extraction.extract_artifact(artifact, _transport(response), pin=PIN)
    assert result["complete"] is True
    title_entry = next(s for s in result["surfaces"] if s["path"] == "/title")
    assert [seg["start"] for seg in title_entry["segments"]] == [0, 2]
    assert [seg["end"] for seg in title_entry["segments"]] == [2, 3]
    assert [a["kind"] for a in result["assertions"]] == ["fact", "opinion"]
    assert result["nonassertive_spans"][0]["reason"] == "label"


def test_typed_scalar_exactness_is_preserved_but_invalid_inventory_fails_before_transport():
    artifact = Artifact(
        locale="en",
        deliverable="collection_entry",
        title="Reef dive",
        document={
            "schemaVersion": "deliverable/1",
            "kind": "collection_entry",
            "locale": "en",
            "fields": [{"slot": "depth_m", "value": 18}],
        },
    )
    request = extraction.build_extraction_request(artifact)
    entry = next(s for s in request["surfaces"] if s["path"] == "/document/fields/0/value")
    assert entry["type"] == "number"
    assert entry["value"] == 18 and isinstance(entry["value"], int)
    assert entry["slot"] == "depth_m"

    response = _response(request, assertive={"/document/fields/0/value": [("calculation", "18")]})
    parsed = extraction.parse_extraction_response(
        _raw(response), request, pin=PIN, routing=ROUTING
    )
    assert parsed["complete"] is True
    result_surface = next(
        s for s in parsed["surfaces"] if s["path"] == "/document/fields/0/value"
    )
    assert result_surface["type"] == "number"
    assert result_surface["value"] == 18 and isinstance(result_surface["value"], int)
    assert result_surface["slot"] == "depth_m"

    calls: list[dict] = []
    result = extraction.extract_artifact(
        artifact, _transport(response, calls=calls), pin=PIN
    )
    assert calls == []
    assert result["complete"] is False
    assert any(b["code"] == "invalid_surface" for b in result["blockers"])
    assert result["surfaces"] == []


def test_strict_parse_rejects_coercion_extra_duplicate_and_malformed():
    artifact = _article()
    request = extraction.build_extraction_request(artifact)
    valid = _response(request)

    _expect_error("malformed_json", "{not json", request)
    _expect_error(
        "truncated_json",
        '{"version":"extraction/1","digest":"' + request["digest"] + '","surfaces":[',
        request,
    )
    duplicate = (
        '{"version":"extraction/1","digest":"'
        + request["digest"]
        + '","digest":"'
        + request["digest"]
        + '","surfaces":[]}'
    )
    _expect_error("duplicate_key", duplicate, request)

    extra_top = copy.deepcopy(valid)
    extra_top["answers"] = []
    _expect_error("extra_key", _raw(extra_top), request)

    extra_segment = copy.deepcopy(valid)
    segment = extra_segment["surfaces"][0]["segments"][0]
    segment["truth"] = "supported"
    _expect_error("extra_key", _raw(extra_segment), request)

    coerce_start = copy.deepcopy(valid)
    coerce_start["surfaces"][0]["segments"][0]["start"] = "0"
    _expect_error("wrong_type", _raw(coerce_start), request)

    coerce_bool = copy.deepcopy(valid)
    coerce_bool["surfaces"][0]["segments"][0]["start"] = True
    _expect_error("wrong_type", _raw(coerce_bool), request)

    coerce_literal = copy.deepcopy(valid)
    coerce_literal["surfaces"][0]["segments"][0]["literal"] = 7
    _expect_error("wrong_type", _raw(coerce_literal), request)


def test_strict_parse_rejects_digest_version_unknown_shapes_and_boundaries():
    artifact = _article()
    request = extraction.build_extraction_request(artifact)
    valid = _response(request)

    stale = copy.deepcopy(valid)
    stale["digest"] = "sha256:" + "0" * 64
    _expect_error("stale_digest", _raw(stale), request)

    wrong_version = copy.deepcopy(valid)
    wrong_version["version"] = "extraction/0"
    _expect_error("invalid_version", _raw(wrong_version), request)

    unknown = copy.deepcopy(valid)
    unknown["surfaces"].append(
        {
            "path": "/not/a/surface",
            "segments": [
                {
                    "start": 0,
                    "end": 1,
                    "literal": "x",
                    "classification": "nonassertive",
                    "reason": "unknown",
                }
            ],
        }
    )
    _expect_error("unknown_path", _raw(unknown), request)

    duplicate = copy.deepcopy(valid)
    duplicate["surfaces"].append(copy.deepcopy(duplicate["surfaces"][0]))
    _expect_error("duplicate_surface", _raw(duplicate), request)

    missing = copy.deepcopy(valid)
    missing["surfaces"].pop()
    _expect_error("missing_surface", _raw(missing), request)


def test_pin_and_routing_reject_same_family_aliases_unknown_or_missing_family():
    artifact = _article()
    request = extraction.build_extraction_request(artifact)
    valid = _raw(_response(request))

    same_family = {
        "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
        "checker": {"model": "deepseek-v4-pro", "family": "deepseek"},
    }
    _expect_error("same_family", valid, request, pin=same_family)

    same_alias = {
        "writer": {"model": "provider-a/shared-model", "family": "family-a"},
        "checker": {"model": "shared-model", "family": "family-b"},
    }
    _expect_error("same_model", valid, request, pin=same_alias)

    missing_family = {
        "writer": {"model": "deepseek-v4.1-flash"},
        "checker": {"model": "gemini-3.5-flash-lite", "family": "google"},
    }
    _expect_error("missing_family", valid, request, pin=missing_family)

    empty_family = {
        "writer": {"model": "deepseek-v4.1-flash", "family": "  "},
        "checker": {"model": "gemini-3.5-flash-lite", "family": "google"},
    }
    _expect_error("missing_family", valid, request, pin=empty_family)

    unknown_family = {
        "writer": {"model": "deepseek-v4.1-flash", "family": "unknown"},
        "checker": {"model": "gemini-3.5-flash-lite", "family": "google"},
    }
    _expect_error("unknown_family", valid, request, pin=unknown_family)

    # A model name alone cannot supply a family.
    no_inference = {
        "writer": {"model": "deepseek-v4.1-flash"},
        "checker": {"model": "gemini-3.5-flash-lite", "family": "google"},
    }
    _expect_error("missing_family", valid, request, pin=no_inference)

    checker_alias = {
        "checker": {"model": "gemini-latest", "family": "google"},
        "finish": "complete",
    }
    _expect_error("checker_mismatch", valid, request, routing=checker_alias)

    checker_family_mismatch = {
        "checker": {"model": "gemini-3.5-flash-lite", "family": "anthropic"},
        "finish": "complete",
    }
    _expect_error("checker_mismatch", valid, request, routing=checker_family_mismatch)

    checker_missing_family = {
        "checker": {"model": "gemini-3.5-flash-lite"},
        "finish": "complete",
    }
    _expect_error("missing_family", valid, request, routing=checker_missing_family)

    checker_unknown_family = {
        "checker": {"model": "gemini-3.5-flash-lite", "family": "unspecified"},
        "finish": "complete",
    }
    _expect_error("unknown_family", valid, request, routing=checker_unknown_family)

    missing_checker = {"finish": "complete"}
    _expect_error("missing_key", valid, request, routing=missing_checker)


def test_explicit_finish_marker_rejects_token_limit_even_with_valid_json():
    artifact = _article()
    request = extraction.build_extraction_request(artifact)
    valid = _raw(_response(request))

    token_limit_routing = {
        "checker": copy.deepcopy(ROUTING["checker"]),
        "finish": "token_limit",
    }
    _expect_error("token_limit", valid, request, routing=token_limit_routing)
    result = extraction.extract_artifact(
        artifact,
        _transport(lambda req: _response(req), routing=token_limit_routing),
        pin=PIN,
    )
    assert result["complete"] is False
    assert result["blockers"][0]["code"] == "token_limit"
    assert result["surfaces"] == []

    for finish in ("length", "truncated", "incomplete", "something-else"):
        routing = {"checker": copy.deepcopy(ROUTING["checker"]), "finish": finish}
        _expect_error("token_limit" if finish in {"length", "truncated", "incomplete"} else "incomplete_transport", valid, request, routing=routing)

    missing_finish = {"checker": copy.deepcopy(ROUTING["checker"])}
    _expect_error("incomplete_transport", valid, request, routing=missing_finish)

    wrong_finish_type = {"checker": copy.deepcopy(ROUTING["checker"]), "finish": True}
    _expect_error("wrong_type", valid, request, routing=wrong_finish_type)


def test_fail_before_transport_on_invalid_inventory_or_pin():
    unsupported_artifact = Artifact(
        locale="en",
        deliverable="article",
        title="Visible title",
        document={
            "schemaVersion": "deliverable/1",
            "kind": "article",
            "locale": "en",
            "title": "Visible title",
            "slug": "visible-title",
            "body_markdown": "Body.",
            "sources": [],
            "claims": [],
            "unknown/nested": "not covered",
        },
    )
    calls: list[dict] = []
    result = extraction.extract_artifact(
        unsupported_artifact, _transport(lambda req: _response(req), calls=calls), pin=PIN
    )
    assert calls == []
    assert result["complete"] is False
    assert result["surfaces"] == []
    assert result["assertions"] == []
    assert any(
        blocker["code"] == "unsupported_surface"
        and blocker["path"] == "/document/unknown~1nested"
        for blocker in result["blockers"]
    )

    invalid_artifact = Artifact(
        locale="en",
        deliverable="newsletter_edition",
        title="Weekly",
        document={
            "schemaVersion": "deliverable/1",
            "kind": "newsletter_edition",
            "locale": "en",
            "title": "Weekly",
        },
    )
    calls = []
    result = extraction.extract_artifact(
        invalid_artifact, _transport(lambda req: _response(req), calls=calls), pin=PIN
    )
    assert calls == []
    assert result["complete"] is False
    assert result["surfaces"] == []
    assert any(blocker["code"] == "invalid_surface" for blocker in result["blockers"])

    same_family_pin = {
        "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
        "checker": {"model": "deepseek-v4-pro", "family": "deepseek"},
    }
    calls = []
    result = extraction.extract_artifact(
        _article(), _transport(lambda req: _response(req), calls=calls), pin=same_family_pin
    )
    assert calls == []
    assert result["complete"] is False
    assert result["blockers"][0]["code"] == "same_family"
    assert result["surfaces"] == []

    missing_family_pin = {
        "writer": {"model": "deepseek-v4.1-flash"},
        "checker": {"model": "gemini-3.5-flash-lite", "family": "google"},
    }
    calls = []
    result = extraction.extract_artifact(
        _article(), _transport(lambda req: _response(req), calls=calls), pin=missing_family_pin
    )
    assert calls == []
    assert result["complete"] is False
    assert result["blockers"][0]["code"] == "missing_family"


def test_transport_envelope_rejects_writer_metadata_and_extra_keys():
    artifact = _article()
    request = extraction.build_extraction_request(artifact)
    valid = _raw(_response(request))

    envelope_extra = {
        "raw": valid,
        "routing": copy.deepcopy(ROUTING),
        "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
    }
    result = extraction.extract_artifact(artifact, lambda _req: envelope_extra, pin=PIN)
    assert result["complete"] is False
    assert result["blockers"][0]["code"] == "extra_key"

    routing_extra = {
        "checker": copy.deepcopy(ROUTING["checker"]),
        "finish": "complete",
        "writer": {"model": "deepseek-v4.1-flash", "family": "deepseek"},
    }
    result = extraction.extract_artifact(
        artifact,
        lambda _req: {"raw": valid, "routing": routing_extra},
        pin=PIN,
    )
    assert result["complete"] is False
    assert result["blockers"][0]["code"] == "extra_key"


def test_strict_parse_rejects_segmentation_gaps_overlaps_literals_and_kinds():
    artifact = _article()
    request = extraction.build_extraction_request(artifact)
    valid = _response(request)
    target_path = "/body_markdown"
    body = "Body sentence."

    def with_segments(segments):
        response = copy.deepcopy(valid)
        for surface in response["surfaces"]:
            if surface["path"] == target_path:
                surface["segments"] = segments
        return _raw(response)

    head = {
        "start": 0,
        "end": 4,
        "literal": "Body",
        "classification": "nonassertive",
        "reason": "label",
    }
    _expect_error("unchecked_span", with_segments([head]), request)
    rest = {
        "start": 5,
        "end": len(body),
        "literal": body[5:],
        "classification": "nonassertive",
        "reason": "rest",
    }
    _expect_error("unchecked_span", with_segments([head, rest]), request)
    overlap = {
        "start": 3,
        "end": len(body),
        "literal": body[3:],
        "classification": "nonassertive",
        "reason": "overlap",
    }
    _expect_error("overlap", with_segments([head, overlap]), request)
    oob = {
        "start": 0,
        "end": len(body) + 1,
        "literal": body,
        "classification": "nonassertive",
        "reason": "oob",
    }
    _expect_error("offset_out_of_range", with_segments([oob]), request)
    mismatch = {
        "start": 0,
        "end": len(body),
        "literal": "Body sentence!",
        "classification": "nonassertive",
        "reason": "wrong",
    }
    _expect_error("literal_mismatch", with_segments([mismatch]), request)

    missing_reason = {
        "start": 0,
        "end": len(body),
        "literal": body,
        "classification": "nonassertive",
    }
    _expect_error("missing_key", with_segments([missing_reason]), request)
    empty_reason = {**missing_reason, "reason": "   "}
    _expect_error("invalid_reason", with_segments([empty_reason]), request)

    bad_classification = {
        "start": 0,
        "end": len(body),
        "literal": body,
        "classification": "maybe",
        "reason": "x",
    }
    _expect_error("invalid_classification", with_segments([bad_classification]), request)

    assertive = {
        "start": 0,
        "end": len(body),
        "literal": body,
        "classification": "assertive",
        "assertions": [],
    }
    _expect_error("invalid_assertions", with_segments([assertive]), request)
    bad_kind = {
        **assertive,
        "assertions": [{"kind": "rumour", "text": "Body"}],
    }
    _expect_error("invalid_assertion_kind", with_segments([bad_kind]), request)
    wrong_literal = {
        **assertive,
        "assertions": [{"kind": "fact", "text": "Not in segment"}],
    }
    _expect_error("assertion_literal_mismatch", with_segments([wrong_literal]), request)

    premises = {
        **assertive,
        "assertions": [
            {
                "kind": "opinion",
                "text": "Body",
                "premises": ["Body"],
            }
        ],
    }
    _expect_error("extra_key", with_segments([premises]), request)


def test_fail_closed_extract_blocks_omitted_field_and_partial_body():
    artifact = _q0_artifact("spanish_certainty_clean")
    request = extraction.build_extraction_request(artifact)
    valid = _response(request)
    body_path = "/body_markdown"

    omitted = copy.deepcopy(valid)
    omitted["surfaces"] = [
        surface for surface in omitted["surfaces"] if surface["path"] != "/title"
    ]
    result = extraction.extract_artifact(artifact, _transport(omitted), pin=PIN)
    assert result["complete"] is False
    assert result["blockers"][0]["code"] == "missing_surface"
    assert result["assertions"] == []
    assert result["surfaces"] == []

    partial = copy.deepcopy(valid)
    for surface in partial["surfaces"]:
        if surface["path"] == body_path:
            surface["segments"] = [
                {
                    "start": 0,
                    "end": len("## Contribución\n\n"),
                    "literal": "## Contribución\n\n",
                    "classification": "nonassertive",
                    "reason": "heading only",
                }
            ]
    result = extraction.extract_artifact(artifact, _transport(partial), pin=PIN)
    assert result["complete"] is False
    assert result["blockers"][0]["code"] == "unchecked_span"
    assert result["blockers"][0]["path"] == body_path
    assert result["surfaces"] == []
    assert result["assertions"] == []


def test_transport_failures_are_generic_and_never_echo_credentials():
    artifact = _article()
    request = extraction.build_extraction_request(artifact)
    sentinel = "sk-credential-like-sentinel-9f3a"
    valid = _response(request)

    def broken_transport(_request):
        raise RuntimeError(f"offline transport failed with {sentinel}")

    result = extraction.extract_artifact(artifact, broken_transport, pin=PIN)
    assert result["complete"] is False
    assert result["blockers"][0]["code"] == "transport_error"
    assert sentinel not in json.dumps(result)

    extra_key_with_sentinel = copy.deepcopy(valid)
    extra_key_with_sentinel[sentinel] = "value"
    result = extraction.extract_artifact(
        artifact, _transport(extra_key_with_sentinel), pin=PIN
    )
    assert result["blockers"][0]["code"] == "extra_key"
    assert sentinel not in json.dumps(result)

    unknown_path_with_sentinel = copy.deepcopy(valid)
    unknown_path_with_sentinel["surfaces"].append(
        {
            "path": f"/{sentinel}",
            "segments": [
                {
                    "start": 0,
                    "end": 1,
                    "literal": "x",
                    "classification": "nonassertive",
                    "reason": "x",
                }
            ],
        }
    )
    result = extraction.extract_artifact(
        artifact, _transport(unknown_path_with_sentinel), pin=PIN
    )
    assert result["blockers"][0]["code"] == "unknown_path"
    assert sentinel not in json.dumps(result)

    result = extraction.extract_artifact(
        artifact, _transport(f"{{not json {sentinel}"), pin=PIN
    )
    assert result["blockers"][0]["code"] in {"malformed_json", "truncated_json"}
    assert sentinel not in json.dumps(result)

    routing_with_sentinel = {
        "checker": copy.deepcopy(ROUTING["checker"]),
        "finish": sentinel,
    }
    result = extraction.extract_artifact(
        artifact, _transport(valid, routing=routing_with_sentinel), pin=PIN
    )
    assert result["blockers"][0]["code"] == "incomplete_transport"
    assert sentinel not in json.dumps(result)

    malformed = extraction.extract_artifact(artifact, _transport("{truncated"), pin=PIN)
    assert malformed["complete"] is False
    assert malformed["blockers"][0]["code"] in {"malformed_json", "truncated_json"}


def test_zero_assertions_is_not_approval_and_no_truth_or_reviewability_fields():
    artifact = _q0_artifact("newsletter_subject_clean")
    request = extraction.build_extraction_request(artifact)
    response = _response(request, assertive={})
    result = extraction.extract_artifact(artifact, _transport(response), pin=PIN)
    assert result["complete"] is True
    assert result["assertions"] == []
    assert result["nonassertive_spans"]
    for forbidden in (
        "approved",
        "approval",
        "reviewable",
        "reviewability",
        "truth",
        "verified",
        "verdict",
        "supported",
    ):
        assert forbidden not in result
    assert all(
        forbidden not in segment
        for surface in result["surfaces"]
        for segment in surface["segments"]
        for forbidden in ("truth", "verdict", "approved", "reviewable", "verified")
    )
