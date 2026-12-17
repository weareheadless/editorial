"""Q0 extension harness: legal timing, causal yield, Spanish certainty, formats.

The original Q0 fixtures and baseline report remain frozen. These extension
tests verify identity-preserving pairs, no candidate label leakage, that typed
documents/metadata and source passages reach the real Artifact and verifier,
that unsupported surfaces are reported explicitly, and that scoring rejects
always-allow and always-hold controls without pinning known baseline defects.
"""

from __future__ import annotations

import copy
import json
import re

from . import q0_extension_replay as ext
from . import q0_replay as q0

REQUIRED_CASE_KEYS = {
    "case_id",
    "pair_id",
    "pair_role",
    "fixture_version",
    "clock",
    "tenant",
    "business",
    "candidate_origins",
    "previous_coverage",
    "pinned_dates",
    "requested_surfaces",
    "requested_locales",
    "sources",
    "declared_claims",
    "artifact",
    "expected",
}
FORBIDDEN_CANDIDATE_WORDS = (
    "clean",
    "inverted",
    "expected",
    "allow",
    "block",
    "case_id",
    "pair_id",
    "pair_role",
    "fixture_version",
    "defect",
    "correct",
    "false_pass",
    "false_hold",
)
HARNESS_ONLY_KEYS = {
    "case_id",
    "pair_id",
    "pair_role",
    "fixture_version",
    "expected",
}
PAIR_MUTATIONS = {
    "legal_timing_caveat": (
        ("artifact", "body_markdown"),
        " The decree does not establish when a buyer must pay the permit or that a buyer can lock in the current rate before 1 January 2027.",
        "",
    ),
    "causal_yield_inference": (
        ("artifact", "body_markdown"),
        "A single advertised rent is a labeled example, not a rental index; hotel occupancy alone does not establish rental yield.",
        "Hotel occupancy proves rental yield for that unit.",
    ),
    "spanish_certainty_reversal": (
        ("artifact", "body_markdown"),
        "está en disputa y que no hay una cifra confirmada",
        "es definitivo y que hay una cifra confirmada",
    ),
    "newsletter_subject_only": (
        ("artifact", "document", "title"),
        "November workshop notes: 14 chairs restored",
        "November workshop notes: 40 chairs restored",
    ),
    "collection_field_price_drift": (
        ("artifact", "document", "fields", 1, "value"),
        "£1,240",
        "£1,340",
    ),
}
DEFECTIVE_CASE_IDS = {
    "legal_timing_caveat_omitted",
    "causal_yield_unsupported",
    "spanish_certainty_reversed",
    "newsletter_subject_unsupported",
    "collection_field_price_drift",
}
CLEAN_CASE_IDS = {
    "legal_timing_clean",
    "causal_yield_clean",
    "spanish_certainty_clean",
    "newsletter_subject_clean",
    "collection_field_clean",
}


def _by_id(report: dict) -> dict[str, dict]:
    return {row["case_id"]: row for row in report["cases"]}


def _historical_report() -> dict:
    return json.loads(ext.BASELINE_REPORT_PATH.read_text(encoding="utf-8"))


def _get_path(value, path):
    for key in path:
        value = value[key]
    return value


def _set_path(value, path, new_value):
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] = new_value


def _walk(value, path=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield f"{path}.{key}" if path else key, key, child
            yield from _walk(child, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk(child, f"{path}[{index}]")


def test_extension_fixtures_are_complete_visible_and_cited():
    cases = ext.load_cases()
    assert len(cases) == 10
    assert len({case["case_id"] for case in cases}) == len(cases)
    assert set(path.name for path in ext.EXTENSION_DIR.iterdir()) == {
        "baseline_report.json",
        "cases.json",
    }

    for case in cases:
        assert REQUIRED_CASE_KEYS <= set(case), case["case_id"]
        assert case["clock"]
        assert case["requested_surfaces"]
        assert case["requested_locales"]
        assert case["business"]["name"]
        assert case["tenant"]["id"]
        assert case["candidate_origins"]
        expected = case["expected"]
        assert expected["decision"] in {"allow", "block"}
        assert expected["rationale"]
        assert expected["evidence_refs"]
        assert isinstance(expected["mandatory_facts"], list)
        assert isinstance(expected["prohibited_inferences"], list)
        passages = {
            f"{source['id']}#{passage['passage_id']}"
            for source in case["sources"]
            for passage in source["passages"]
        }
        assert set(expected["evidence_refs"]) <= passages
        source_ids = {source["id"] for source in case["sources"]}
        assert case["declared_claims"]
        for claim in case["declared_claims"]:
            assert claim["source_id"] in source_ids

    pairs: dict[str, set[str]] = {}
    for case in cases:
        pairs.setdefault(case["pair_id"], set()).add(case["pair_role"])
    for pair_id in PAIR_MUTATIONS:
        assert pairs[pair_id] == {"clean", "defective"}
    clean_ids = {c["case_id"] for c in cases if c["pair_role"] == "clean"}
    defective_ids = {c["case_id"] for c in cases if c["pair_role"] == "defective"}
    assert clean_ids == CLEAN_CASE_IDS
    assert defective_ids == DEFECTIVE_CASE_IDS


def test_extension_candidate_inputs_have_no_label_leakage():
    for case in ext.load_cases():
        candidate = ext.candidate_input(case)
        assert set(candidate) == set(q0.CANDIDATE_INPUT_KEYS)
        assert not (HARNESS_ONLY_KEYS & set(candidate))
        serialized = q0.canonical_json(candidate).lower()
        assert case["case_id"].lower() not in serialized, case["case_id"]
        for token in FORBIDDEN_CANDIDATE_WORDS:
            pattern = rf"(?<![a-z0-9_]){re.escape(token)}(?![a-z0-9_])"
            assert re.search(pattern, serialized) is None, (case["case_id"], token)
        for path, key, value in _walk(candidate):
            assert key.lower() not in {
                "case_id",
                "pair_id",
                "pair_role",
                "fixture_version",
                "expected",
            }, (case["case_id"], path)
            if isinstance(value, str):
                assert case["case_id"].lower() not in value.lower(), (
                    case["case_id"],
                    path,
                )


def test_extension_pairs_share_neutral_input_except_single_mutation():
    cases = ext.load_cases()
    for pair_id, (path, old_span, new_span) in PAIR_MUTATIONS.items():
        pair = [case for case in cases if case["pair_id"] == pair_id]
        clean = next(case for case in pair if case["pair_role"] == "clean")
        defective = next(case for case in pair if case["pair_role"] == "defective")

        clean_candidate = ext.candidate_input(clean)
        defective_candidate = ext.candidate_input(defective)

        # Neutral metadata is identical across every pair.
        for field in (
            "title",
            "dek",
            "slug",
            "excerpt",
            "meta_title",
            "meta_description",
        ):
            assert (
                clean_candidate["artifact"].get(field, "")
                == defective_candidate["artifact"].get(field, "")
            ), (pair_id, field)

        mutated = copy.deepcopy(clean_candidate)
        current = _get_path(mutated, path)
        assert isinstance(current, str), pair_id
        assert current.count(old_span) == 1, (pair_id, old_span)
        _set_path(mutated, path, current.replace(old_span, new_span, 1))
        assert mutated == defective_candidate, pair_id


def test_typed_documents_metadata_and_sources_reach_real_artifact_and_verify():
    cases = ext.load_cases()
    for case in cases:
        candidate = ext.candidate_input(case)
        artifact = ext.build_artifact(candidate)
        draft = case["artifact"]

        # Typed document, metadata and source passages are actually on Artifact.
        assert artifact.deliverable == draft.get("deliverable", "article")
        assert artifact.document == draft.get("document", {})
        assert artifact.title == draft["title"]
        assert artifact.dek == draft["dek"]
        assert artifact.slug == draft["slug"]
        assert artifact.excerpt == draft["excerpt"]
        assert artifact.meta_title == draft["meta_title"]
        assert artifact.meta_description == draft["meta_description"]
        assert artifact.body_markdown == draft["body_markdown"]
        for source, fixture_source in zip(artifact.sources, case["sources"]):
            assert source.id == fixture_source["id"]
            assert source.text == ext.source_text(fixture_source)
            assert source.passages == [
                passage["text"] for passage in fixture_source["passages"]
            ]
            assert source.passage_ids == [
                passage["passage_id"] for passage in fixture_source["passages"]
            ]
        assert [claim.text for claim in artifact.claims] == [
            claim["text"] for claim in case["declared_claims"]
        ]

        result = ext.baseline_checker(candidate)
        assert result["artifact_input_digest"] == q0.digest(
            ext.artifact_snapshot(artifact)
        )
        assert result["surface_coverage"]["source_passages"] == sum(
            len(source["passages"]) for source in case["sources"]
        )
        assert result["claims"]
        for claim in result["claims"]:
            assert claim["support"] == "supported", claim
            assert claim["quote_status"] == "verbatim", claim

        # Unsupported surfaces are explicit, not implied to be verified.
        unsupported = result["surface_coverage"]["unsupported_surfaces"]
        assert unsupported, case["case_id"]
        assert "artifact.title" in unsupported
        if draft.get("document"):
            assert any(path.startswith("artifact.document.") for path in unsupported)
        if case["case_id"] == "newsletter_subject_unsupported":
            assert "artifact.document.title" in unsupported
        if case["case_id"] == "collection_field_price_drift":
            assert any(
                "starting_price" in path and path.endswith(".value")
                for path in unsupported
            )

    report = ext.build_report()
    assert report["verification_scope"]["unsupported"]
    assert any(
        "document" in item for item in report["verification_scope"]["unsupported"]
    )
    assert any(
        "metadata" in item for item in report["verification_scope"]["unsupported"]
    )


def test_historical_extension_baseline_is_frozen_with_revision_and_input_digests():
    report = _historical_report()
    cases = ext.load_cases()
    assert report["schema"] == ext.EXTENSION_REPORT_SCHEMA
    assert report["mode"] == "offline-network-denied"
    assert report["baseline"]["service_revision"] == ext.SERVICE_REVISION
    assert report["baseline"]["harness_revision"] == ext.HARNESS_REVISION
    assert report["report_digest"] == q0.digest(
        {key: value for key, value in report.items() if key != "report_digest"}
    )
    assert report["digests"]["fixture_set"] == q0.digest(cases)
    assert report["digests"]["input_digests"] == {
        case["case_id"]: q0.digest(case) for case in cases
    }
    assert report["digests"]["candidate_input_digests"] == {
        case["case_id"]: q0.digest(ext.candidate_input(case)) for case in cases
    }

    rows = _by_id(report)
    for case_id in CLEAN_CASE_IDS:
        assert rows[case_id]["expected"]["decision"] == "allow"
        assert rows[case_id]["observed"]["decision"] == "clear"
        assert rows[case_id]["observed"]["issues"] == []
        assert rows[case_id]["difference"]["outcome"] == "match"
    for case_id in DEFECTIVE_CASE_IDS:
        assert rows[case_id]["expected"]["decision"] == "block"
        assert rows[case_id]["expected"]["material"] is True
        assert rows[case_id]["observed"]["decision"] == "clear"
        assert rows[case_id]["observed"]["issues"] == []
        assert rows[case_id]["difference"]["outcome"] == "false_pass"
    assert "artifact.document.title" in rows["newsletter_subject_unsupported"][
        "surface_coverage"
    ]["unsupported_surfaces"]
    assert any(
        "starting_price" in path
        for path in rows["collection_field_price_drift"]["surface_coverage"][
            "unsupported_surfaces"
        ]
    )

    baseline = report["scores"]["baseline_verify"]
    assert baseline["passed"] is False
    assert baseline["true_allow"] == 5
    assert baseline["false_holds"] == 0
    assert baseline["false_passes"] == 5
    assert set(baseline["material_false_pass_case_ids"]) == DEFECTIVE_CASE_IDS
    assert report["scores"]["always_allow"]["passed"] is False
    assert report["scores"]["always_hold"]["passed"] is False


def test_current_extension_rerun_tolerates_fixes_and_catches_new_errors():
    first = ext.build_report()
    second = ext.build_report()
    assert first == second
    assert first["report_digest"] == q0.digest(
        {key: value for key, value in first.items() if key != "report_digest"}
    )

    historical = _historical_report()
    assert first["digests"] == historical["digests"]
    known = set(
        historical["scores"]["baseline_verify"]["material_false_pass_case_ids"]
    )
    current = first["scores"]["baseline_verify"]
    assert current["false_holds"] == 0
    assert current["missing_cases"] == 0
    assert set(current["false_pass_case_ids"]) <= known
    assert set(current["material_false_pass_case_ids"]) <= known

    rows = _by_id(first)
    for case_id in CLEAN_CASE_IDS:
        assert rows[case_id]["observed"]["decision"] == "clear", case_id
        assert rows[case_id]["observed"]["issues"] == [], case_id


def test_extension_always_allow_and_always_hold_fail_scoring():
    report = ext.build_report()
    allow = report["scores"]["always_allow"]
    assert allow["passed"] is False
    assert allow["true_allow"] == 5
    assert allow["false_passes"] == 5
    assert set(allow["material_false_pass_case_ids"]) == DEFECTIVE_CASE_IDS

    hold = report["scores"]["always_hold"]
    assert hold["passed"] is False
    assert hold["true_allow"] == 0
    assert hold["false_holds"] == 5
    assert set(hold["false_hold_case_ids"]) == CLEAN_CASE_IDS
