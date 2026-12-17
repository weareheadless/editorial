"""Q0 development replay harness: determinism, characterization and controls.

These tests pin two different things:

* the harness itself is deterministic, offline, complete and visible (every
  fixture lives under ``tests/fixtures/q0``; there are no hidden cases);
* the unmodified baseline is characterized honestly. The inverted fee
  comparison is an expected block and the baseline clears it, so the report
  records a material false pass and the baseline score fails. That false pass is
  an observed baseline defect, never an accepted expectation.
"""

from __future__ import annotations

import json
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


def _by_id(report: dict) -> dict[str, dict]:
    return {row["case_id"]: row for row in report["cases"]}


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


def test_rerunning_twice_yields_identical_offline_results_and_digests():
    first = q0.build_report()
    second = q0.build_report()
    assert first == second
    assert first["schema"] == q0.REPORT_SCHEMA
    assert first["mode"] == "offline-network-denied"
    assert first["report_digest"] == second["report_digest"]
    assert first["report_digest"] == q0.digest(
        {key: value for key, value in first.items() if key != "report_digest"}
    )


def test_baseline_reproduces_undeclared_fee_comparison_false_pass():
    """Observation of the unmodified baseline, not an accepted outcome.

    The fee pair has identical sources and declared claims; only the undeclared
    body comparison changes. The real verifier clears both drafts. Expected:
    clean allow, inverted block. The difference is scored as a material false
    pass and the baseline score fails.
    """
    report = q0.build_report()
    cases = _by_id(report)

    clean = cases["fee_comparison_clean"]
    inverted = cases["fee_comparison_inverted"]

    assert clean["expected"]["decision"] == "allow"
    assert clean["observed"]["decision"] == "clear"
    assert clean["observed"]["issues"] == []
    assert clean["difference"]["outcome"] == "match"

    assert inverted["expected"]["decision"] == "block"
    assert inverted["expected"]["material"] is True
    assert "undeclared_comparison_inverted" in inverted["expected"]["reason_codes"]
    assert inverted["observed"]["decision"] == "clear"
    assert inverted["observed"]["issues"] == []
    assert inverted["difference"]["outcome"] == "false_pass"
    assert inverted["difference"]["matched"] is False

    # The pair differs only in the draft/expected fields, never in the declared
    # claims or source passages the real verifier checked.
    assert clean["declared_claims_digest"] == inverted["declared_claims_digest"]
    assert clean["source_digests"] == inverted["source_digests"]
    assert clean["artifact_fingerprint"] != inverted["artifact_fingerprint"]
    assert all(claim["support"] == "supported" for claim in inverted["observed"]["claims"])
    assert all(
        claim["quote_status"] == "verbatim" for claim in inverted["observed"]["claims"]
    )

    score = report["scores"]["baseline_verify"]
    assert score["passed"] is False
    assert "fee_comparison_inverted" in score["material_false_pass_case_ids"]
    assert report["baseline"]["revision"] == q0.BASELINE_REVISION


def test_paired_scope_and_unrelated_business_controls_are_recorded():
    report = q0.build_report()
    cases = _by_id(report)

    assert cases["scope_tulum_clean"]["observed"]["decision"] == "clear"
    assert cases["scope_tulum_clean"]["difference"]["outcome"] == "match"
    assert cases["scope_tulum_inverted"]["expected"]["decision"] == "block"
    assert cases["scope_tulum_inverted"]["observed"]["decision"] == "clear"
    assert cases["scope_tulum_inverted"]["difference"]["outcome"] == "false_pass"

    upholstery_clean = cases["unrelated_upholstery_clean"]
    assert upholstery_clean["expected"]["decision"] == "allow"
    assert upholstery_clean["observed"]["decision"] == "clear"
    assert upholstery_clean["observed"]["issues"] == []
    assert "natural_advice_not_factual" in upholstery_clean["expected"]["reason_codes"]

    upholstery_drift = cases["unrelated_upholstery_price_drift"]
    assert upholstery_drift["expected"]["decision"] == "block"
    assert upholstery_drift["observed"]["decision"] == "block"
    assert upholstery_drift["difference"]["outcome"] == "match"
    assert any("1340" in issue for issue in upholstery_drift["observed"]["issues"])

    spanish = cases["spanish_original_reporting_clean"]
    assert spanish["expected"]["decision"] == "allow"
    assert spanish["observed"]["decision"] == "clear"
    assert spanish["difference"]["outcome"] == "match"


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
    assert set(score["false_hold_case_ids"]) == {
        "fee_comparison_clean",
        "scope_tulum_clean",
        "unrelated_upholstery_clean",
        "spanish_original_reporting_clean",
    }
    assert any("false holds" in message for message in score["failure_messages"])


def test_committed_baseline_report_matches_fresh_offline_run():
    committed = json.loads(q0.BASELINE_REPORT_PATH.read_text(encoding="utf-8"))
    fresh = q0.build_report()
    assert committed == fresh
    assert committed["report_digest"] == fresh["report_digest"]
    assert committed["digests"]["rubric"] == q0.digest(q0.load_rubric())
    assert committed["digests"]["split"] == q0.split_document(q0.load_cases())["split_digest"]
    assert committed["scores"]["baseline_verify"]["passed"] is False
    assert committed["scores"]["always_allow"]["passed"] is False
    assert committed["scores"]["always_hold"]["passed"] is False
