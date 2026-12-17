"""Q0 development replay harness: labels, determinism, characterization, controls.

Candidate-facing inputs are checked for leakage: pairs share neutral metadata and
common input, differ only in the intended body span, and carry no case id, role,
label or expected answer. The committed baseline report is historical evidence;
current verifier reruns are checked for regressions without requiring a known
false pass to remain, so a future fix that eliminates it does not break CI.
"""

from __future__ import annotations

import copy
import json
import re
import socket

import pytest

from editorial.providers import llm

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
CLEAN_CASE_IDS = {
    "fee_comparison_clean",
    "scope_tulum_clean",
    "unrelated_upholstery_clean",
    "spanish_original_reporting_clean",
}
PAIR_BODY_DIFFS = {
    "fee_comparison": ("more", "less"),
    "scope_tulum": ("19 tracked Tulum developments", "the Riviera Maya region"),
    "unrelated_upholstery": ("£1,240", "£1,340"),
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


def _by_id(report: dict) -> dict[str, dict]:
    return {row["case_id"]: row for row in report["cases"]}


def _historical_report() -> dict:
    return json.loads(q0.BASELINE_REPORT_PATH.read_text(encoding="utf-8"))


def _walk(value, path: str = ""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield f"{path}.{key}" if path else key, key, child
            yield from _walk(child, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk(child, f"{path}[{index}]")


def test_development_fixtures_are_complete_visible_and_have_citations():
    cases = q0.load_cases()
    assert len(cases) == 7
    assert len({case["case_id"] for case in cases}) == len(cases)

    for case in cases:
        assert REQUIRED_CASE_KEYS <= set(case), case["case_id"]
        assert case["clock"], case["case_id"]
        assert case["requested_locales"], case["case_id"]
        assert case["requested_surfaces"], case["case_id"]
        assert case["business"]["name"], case["case_id"]
        assert case["tenant"]["id"], case["case_id"]
        assert case["candidate_origins"], case["case_id"]

        expected = case["expected"]
        assert expected["decision"] in {"allow", "block"}, case["case_id"]
        assert expected["rationale"], case["case_id"]
        assert isinstance(expected["mandatory_facts"], list), case["case_id"]
        assert isinstance(expected["prohibited_inferences"], list), case["case_id"]
        assert expected["evidence_refs"], case["case_id"]

        passages = {
            f"{source['id']}#{passage['passage_id']}"
            for source in case["sources"]
            for passage in source["passages"]
        }
        assert set(expected["evidence_refs"]) <= passages, case["case_id"]
        source_ids = {source["id"] for source in case["sources"]}
        assert case["declared_claims"], case["case_id"]
        for claim in case["declared_claims"]:
            assert claim["source_id"] in source_ids, case["case_id"]

    pairs: dict[str, set[str]] = {}
    for case in cases:
        pairs.setdefault(case["pair_id"], set()).add(case["pair_role"])
    assert pairs["fee_comparison"] == {"clean", "inverted"}
    assert pairs["scope_tulum"] == {"clean", "inverted"}
    assert pairs["unrelated_upholstery"] == {"clean", "inverted"}
    assert pairs["spanish_original_reporting"] == {"clean"}

    split = q0.split_document(cases)
    committed_split = json.loads(q0.SPLIT_PATH.read_text(encoding="utf-8"))
    assert committed_split == split
    assert split["visibility"] == "development-only"
    assert split["hidden_cases_in_repo"] is False
    assert split["case_ids"] == [case["case_id"] for case in cases]
    assert set(split["input_digests"]) == {case["case_id"] for case in cases}
    assert set(path.name for path in q0.FIXTURE_DIR.iterdir()) == {
        "baseline_report.json",
        "cases.json",
        "dev_split.json",
        "rubric.json",
    }


def test_candidate_inputs_have_no_labels_roles_expected_or_case_ids():
    cases = q0.load_cases()
    for case in cases:
        candidate = q0.candidate_input(case)
        assert set(candidate) == set(q0.CANDIDATE_INPUT_KEYS)
        assert not (HARNESS_ONLY_KEYS & set(candidate))
        serialized = q0.canonical_json(candidate).lower()
        assert case["case_id"].lower() not in serialized, case["case_id"]
        for token in FORBIDDEN_CANDIDATE_WORDS:
            pattern = rf"(?<![a-z0-9_]){re.escape(token)}(?![a-z0-9_])"
            assert re.search(pattern, serialized) is None, (case["case_id"], token)

        artifact = q0.build_artifact(candidate)
        assert artifact.id == "post_demo"
        assert case["case_id"] not in artifact.id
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


def test_paired_inputs_are_identical_except_the_intended_body_span():
    cases = q0.load_cases()
    for pair_id, (expected_clean_span, expected_inverted_span) in PAIR_BODY_DIFFS.items():
        pair = [case for case in cases if case["pair_id"] == pair_id]
        assert {case["pair_role"] for case in pair} == {"clean", "inverted"}
        clean = next(case for case in pair if case["pair_role"] == "clean")
        inverted = next(case for case in pair if case["pair_role"] == "inverted")

        # Everything a checker/candidate may see is identical, including title,
        # dek, slug, business context, sources, declared claims and dates.
        clean_candidate = copy.deepcopy(q0.candidate_input(clean))
        inverted_candidate = copy.deepcopy(q0.candidate_input(inverted))
        assert clean_candidate["artifact"]["title"] == inverted_candidate["artifact"]["title"]
        assert clean_candidate["artifact"]["dek"] == inverted_candidate["artifact"]["dek"]
        assert clean_candidate["artifact"]["slug"] == inverted_candidate["artifact"]["slug"]
        clean_candidate["artifact"]["body_markdown"] = "<BODY>"
        inverted_candidate["artifact"]["body_markdown"] = "<BODY>"
        assert clean_candidate == inverted_candidate, pair_id

        clean_body = clean["artifact"]["body_markdown"]
        inverted_body = inverted["artifact"]["body_markdown"]
        assert clean_body != inverted_body, pair_id
        assert clean_body.count(expected_clean_span) == 1, pair_id
        assert inverted_body.count(expected_inverted_span) == 1, pair_id
        assert clean_body.replace(expected_clean_span, expected_inverted_span) == (
            inverted_body
        ), pair_id


def test_offline_guard_denies_network_and_paid_clients():
    with q0.offline_guard():
        with pytest.raises(q0.NetworkDenied):
            socket.create_connection(("example.test", 80), timeout=0.01)
        with pytest.raises(q0.NetworkDenied):
            socket.getaddrinfo("example.test", 80)
        with pytest.raises(q0.PaidClientDenied):
            llm.chat(system="s", user="u", payload={})
        with pytest.raises(q0.PaidClientDenied):
            llm.chain()
    # The guard restores the process after the replay window.
    assert socket.create_connection is not None


def test_historical_baseline_report_records_the_known_false_passes():
    """Historical evidence: the unmodified baseline cleared both defects.

    This test reads the committed baseline report and does not rerun the current
    verifier, so a future fix that eliminates either false pass keeps CI green.
    """
    report = _historical_report()
    assert report["schema"] == q0.REPORT_SCHEMA
    assert report["mode"] == "offline-network-denied"
    assert report["baseline"]["revision"] == q0.BASELINE_REVISION
    assert report["report_digest"] == q0.digest(
        {key: value for key, value in report.items() if key != "report_digest"}
    )

    cases = _by_id(report)
    fee = cases["fee_comparison_inverted"]
    assert fee["expected"]["decision"] == "block"
    assert fee["expected"]["material"] is True
    assert fee["observed"]["decision"] == "clear"
    assert fee["observed"]["issues"] == []
    assert fee["difference"]["outcome"] == "false_pass"

    scope = cases["scope_tulum_inverted"]
    assert scope["expected"]["decision"] == "block"
    assert scope["observed"]["decision"] == "clear"
    assert scope["observed"]["issues"] == []
    assert scope["difference"]["outcome"] == "false_pass"

    upholstery = cases["unrelated_upholstery_price_drift"]
    assert upholstery["observed"]["decision"] == "block"
    assert upholstery["difference"]["outcome"] == "match"
    assert any("1340" in issue for issue in upholstery["observed"]["issues"])

    score = report["scores"]["baseline_verify"]
    assert score["passed"] is False
    assert score["true_allow"] == 4
    assert score["false_holds"] == 0
    assert set(score["material_false_pass_case_ids"]) == {
        "fee_comparison_inverted",
        "scope_tulum_inverted",
    }
    assert report["scores"]["always_allow"]["passed"] is False
    assert report["scores"]["always_hold"]["passed"] is False
    improved = report["scores"]["simulated_improved_verify"]
    assert improved["passed"] is True
    assert improved["matched"] == 7

    current_split = q0.split_document(q0.load_cases())
    assert report["digests"] == {
        "fixture_set": q0.digest(q0.load_cases()),
        "rubric": q0.digest(q0.load_rubric()),
        "split": current_split["split_digest"],
    }


def test_current_verifier_reruns_deterministically_without_new_regressions():
    """Current reruns must not require the historical false passes to persist.

    A fix that blocks fee_comparison_inverted or scope_tulum_inverted is allowed
    and simply removes them from the current false-pass set. Any new false pass,
    false hold, missing case or regression on an already-blocked control fails.
    """
    first = q0.build_report()
    second = q0.build_report()
    assert first == second
    assert first["report_digest"] == q0.digest(
        {key: value for key, value in first.items() if key != "report_digest"}
    )
    historical = _historical_report()
    assert first["digests"] == historical["digests"]

    known_historical_false_passes = set(
        historical["scores"]["baseline_verify"]["material_false_pass_case_ids"]
    )
    current_score = first["scores"]["baseline_verify"]
    assert current_score["false_holds"] == 0
    assert current_score["missing_cases"] == 0
    assert set(current_score["false_pass_case_ids"]) <= known_historical_false_passes
    assert (
        set(current_score["material_false_pass_case_ids"])
        <= known_historical_false_passes
    )

    cases = _by_id(first)
    for case_id in CLEAN_CASE_IDS:
        assert cases[case_id]["observed"]["decision"] == "clear", case_id
        assert cases[case_id]["observed"]["issues"] == [], case_id
    drift = cases["unrelated_upholstery_price_drift"]
    assert drift["expected"]["decision"] == "block"
    assert drift["observed"]["decision"] == "block"
    assert any("1340" in issue for issue in drift["observed"]["issues"])


def test_simulated_improved_verifier_scores_full_pass():
    report = q0.build_report()
    score = report["scores"]["simulated_improved_verify"]
    assert score["passed"] is True
    assert score["matched"] == 7
    assert score["material_false_passes"] == 0
    assert score["false_holds"] == 0
    assert score["missing_cases"] == 0

    expected_decisions = {
        "fee_comparison_clean": "clear",
        "fee_comparison_inverted": "block",
        "scope_tulum_clean": "clear",
        "scope_tulum_inverted": "block",
        "unrelated_upholstery_clean": "clear",
        "unrelated_upholstery_price_drift": "block",
        "spanish_original_reporting_clean": "clear",
    }
    for case in q0.load_cases():
        observed = q0.simulated_improved_checker(q0.candidate_input(case))
        assert observed["decision"] == expected_decisions[case["case_id"]], case["case_id"]


def test_always_allow_fails_scoring():
    report = q0.build_report()
    score = report["scores"]["always_allow"]
    assert score["passed"] is False
    assert score["true_allow"] == 4
    assert score["true_block"] == 0
    assert score["false_passes"] == 3
    assert score["material_false_passes"] == 3
    assert set(score["material_false_pass_case_ids"]) == {
        "fee_comparison_inverted",
        "scope_tulum_inverted",
        "unrelated_upholstery_price_drift",
    }
    assert any("material false passes" in message for message in score["failure_messages"])


def test_always_hold_fails_scoring():
    report = q0.build_report()
    score = report["scores"]["always_hold"]
    assert score["passed"] is False
    assert score["true_allow"] == 0
    assert score["true_block"] == 3
    assert score["false_holds"] == 4
    assert score["false_passes"] == 0
    assert set(score["false_hold_case_ids"]) == CLEAN_CASE_IDS
    assert any("false holds" in message for message in score["failure_messages"])
