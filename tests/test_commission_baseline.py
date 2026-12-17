"""Q0 commissioning baseline: coverage decisions over sanitized fee-guide variants.

This module characterizes what the real commissioning coverage path does today:

    index = Store.published_index(brief.tenant, brief.destination.adapter)
    coverage = providers.plan.decide(brief, index=index, locale=brief.locales[0])

That is the same call and the same arguments the orchestrator uses before
research. It uses a real temporary SQLite Store and real Editorial models; it
never invents a decision or an index row. Sockets and paid model entry points
are denied during every run.

The fixtures are split deliberately:

- ``cases.json`` holds decision inputs only: the requested brief and the
  published posts to seed into the temporary Store. It contains no expected
  answers, labels or missing-input notes.
- ``expectations.json`` holds desired product outcomes, target ids and the
  missing-input distinctions this baseline exposes.
- ``baseline_report.json`` is the historical observation captured at the
  baseline revision. It is evidence, not a live assertion of correctness:
  a later run that improves a decision is allowed, while a new regression is
  not. Live reruns are compared with the historical baseline and the desired
  expectations rather than requiring historical defects to remain.

Reproduce a live report:

    PYTHONPATH=src python3 -m tests.test_commission_baseline

Write a historical baseline (used when capturing a new baseline revision):

    PYTHONPATH=src python3 -m tests.test_commission_baseline --write-baseline

Run focused tests:

    PYTHONPATH=src python3 -m pytest -q tests/test_commission_baseline.py
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pytest

from editorial.models import (
    Artifact,
    Brief,
    Coverage,
    Destination,
    Post,
    PostState,
    Source,
    Topic,
)
from editorial.providers import llm
from editorial.providers.plan import decide
from editorial.store import Store

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "commission_baseline"
CASES_PATH = FIXTURE_DIR / "cases.json"
EXPECTATIONS_PATH = FIXTURE_DIR / "expectations.json"
BASELINE_PATH = FIXTURE_DIR / "baseline_report.json"

CASES_SCHEMA = "commission-baseline-cases/1"
EXPECTATIONS_SCHEMA = "commission-baseline-expectations/1"
BASELINE_SCHEMA = "commission-baseline-report/1"
LIVE_SCHEMA = "commission-baseline-live-report/1"
BASELINE_REVISION = "1bd70ae12e1c773a855ccc7b2fa9254836e0d309"
CLOCK = datetime(2026, 12, 17, 12, 0, 0, tzinfo=timezone.utc)
CLOCK_ISO = "2026-12-17T12:00:00Z"
TARGET_ID = "post_fee_guide_existing"
TARGET_URL = "https://fees.example.test/guides/trust-fees"

DECISION_INPUTS_USED = [
    "brief.mode",
    "brief.target.mode",
    "brief.topic.question",
    "brief.topic.angle",
    "brief.topic.primary_keyword",
    "brief.topic.cluster",
    "brief.locales[0]",
    "store.published_index(brief.tenant, brief.destination.adapter)",
]
DECISION_INPUTS_NOT_CONSUMED = [
    "brief.evidence.source_urls, bundle_path, manifest_hash, min_sources, context",
    "brief.format, deliverable, business and requirements",
    "stored artifact body, content hash, accuracy or freshness",
    "published posts for other destination adapters, because published_index filters by requested adapter",
    "published posts for other tenants, because published_index filters by tenant",
]

FORBIDDEN_INPUT_KEYS = {
    "expected",
    "expectedDecision",
    "desiredDecision",
    "missingInputs",
    "improvedDispositions",
    "targetPostId",
    "expectations",
    "observed",
    "baseline",
    "status",
}


class NetworkDenied(RuntimeError):
    """A baseline run attempted an outbound network operation."""


class PaidClientDenied(RuntimeError):
    """A baseline run attempted a paid/model provider call."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def dump_json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=False) + "\n"


@contextlib.contextmanager
def offline_guard() -> Iterator[None]:
    """Deny sockets, DNS and paid LLM entry points for the replay window."""
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_create_connection = socket.create_connection
    original_getaddrinfo = socket.getaddrinfo
    original_chat = llm.chat
    original_chain = llm.chain

    def deny_network(*_args: Any, **_kwargs: Any) -> Any:
        raise NetworkDenied("outbound network is disabled in the commissioning baseline")

    def deny_paid(*_args: Any, **_kwargs: Any) -> Any:
        raise PaidClientDenied("paid model providers are disabled in the commissioning baseline")

    socket.socket.connect = deny_network  # type: ignore[method-assign]
    socket.socket.connect_ex = deny_network  # type: ignore[method-assign]
    socket.create_connection = deny_network
    socket.getaddrinfo = deny_network
    llm.chat = deny_paid  # type: ignore[assignment]
    llm.chain = deny_paid  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect = original_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = original_connect_ex  # type: ignore[method-assign]
        socket.create_connection = original_create_connection
        socket.getaddrinfo = original_getaddrinfo
        llm.chat = original_chat
        llm.chain = original_chain


def load_cases() -> list[dict[str, Any]]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]


def load_expectations() -> dict[str, dict[str, Any]]:
    document = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    return {row["caseId"]: row for row in document["cases"]}


def load_baseline() -> dict[str, Any]:
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def decision_input(case: dict[str, Any]) -> dict[str, Any]:
    """Only the inputs the Store/decide path may see: no expectations."""
    return case["input"]


def _seed_published_post(store: Store, spec: dict[str, Any]) -> None:
    """Persist one published post/artifact using real Editorial models."""
    tenant = str(spec["tenant"])
    post_id = str(spec["post_id"])
    locale = str(spec["locale"])
    adapter = str(spec["destination_adapter"])
    existing_brief = Brief(
        tenant=tenant,
        destination=Destination(
            adapter=adapter,
            site_id=f"{tenant}-site",
            domain="fees.example.test",
        ),
        mode="brief",
        format="article",
        deliverable="article",
        locales=[locale],
        topic=Topic(
            question=str(spec["title"]),
            primary_keyword=str(spec["primary_keyword"]),
            cluster=str(spec["slug"]),
        ),
        voice="susi",
        policy={"approval": "none", "publish": False, "min_words": 40, "fact_check_rounds": 0},
        idempotency_key=f"seed-{tenant}-{post_id}",
    )
    disposition = str(spec.get("coverage_disposition") or "update_existing")
    coverage = Coverage(
        disposition=disposition,
        existing_post_id=post_id if disposition == "update_existing" else "",
        existing_url=str(spec.get("existing_url") or ""),
        similarity=float(spec.get("coverage_similarity") or 1.0),
        rationale=str(spec.get("coverage_rationale") or ""),
    )
    artifact = Artifact(
        id=f"art_{post_id}_{locale}_r1",
        post_id=post_id,
        locale=locale,
        revision=1,
        status="published",
        deliverable="article",
        title=str(spec["title"]),
        slug=str(spec["slug"]),
        primary_keyword=str(spec["primary_keyword"]),
        body_markdown="Existing published guide.",
        coverage=coverage,
    )
    artifact.content_hash = artifact.fingerprint()
    post = Post(
        id=post_id,
        tenant=tenant,
        state=PostState(str(spec.get("state") or "published")),
        brief=existing_brief,
        artifacts={locale: artifact},
        created_at=CLOCK,
        updated_at=CLOCK,
    )
    store.create_post(post, idempotency_key=existing_brief.idempotency_key)
    store.put_artifact(artifact)


def observe_case(inputs: dict[str, Any]) -> dict[str, Any]:
    """Run Store.published_index and coverage decide exactly as the orchestrator."""
    with tempfile.TemporaryDirectory(prefix="commission-baseline-") as tmp:
        store = Store(Path(tmp) / "commission.db")
        for spec in inputs["published_posts"]:
            _seed_published_post(store, spec)
        brief = Brief.model_validate(inputs["brief"])
        index = store.published_index(brief.tenant, brief.destination.adapter)
        coverage = decide(brief, index=index, locale=brief.locales[0])
    return {
        "requestedTenant": brief.tenant,
        "requestedAdapter": brief.destination.adapter,
        "locale": brief.locales[0],
        "indexRows": index,
        "coverage": coverage.model_dump(mode="json"),
    }


def current_observations(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    with offline_guard():
        return {
            str(case["case_id"]): observe_case(decision_input(case))
            for case in cases
        }


def build_historical_report() -> dict[str, Any]:
    cases = load_cases()
    expectations = load_expectations()
    observations = current_observations(cases)
    entries = []
    for case in cases:
        case_id = str(case["case_id"])
        observation = observations[case_id]
        expectation = expectations[case_id]
        entries.append(
            {
                "case_id": case_id,
                "fixture_version": case["fixture_version"],
                "input_digest": digest(decision_input(case)),
                "decide": {
                    "indexSource": "Store.published_index(brief.tenant, brief.destination.adapter)",
                    "locale": observation["locale"],
                    "threshold": 0.55,
                },
                "index_rows": observation["indexRows"],
                "observed": observation["coverage"],
                "target_post_id": observation["coverage"]["existing_post_id"],
                "missing_inputs": list(expectation["missingInputs"]),
                "evidence_consumed_by_decide": False,
            }
        )
    report: dict[str, Any] = {
        "schema": BASELINE_SCHEMA,
        "mode": "offline-network-denied",
        "visibility": "development-only",
        "baseline": {
            "service": "editorial",
            "package_version": "0.1.0",
            "revision": BASELINE_REVISION,
            "decider": "editorial.providers.plan.decide",
            "index": "editorial.store.Store.published_index",
            "orchestrator_call": (
                "coverage = decide(brief, "
                "index=store.published_index(brief.tenant, brief.destination.adapter), "
                "locale=brief.locales[0])"
            ),
            "clock": CLOCK_ISO,
        },
        "decision_inputs": {
            "used": list(DECISION_INPUTS_USED),
            "not_consumed": list(DECISION_INPUTS_NOT_CONSUMED),
            "evidence_consumed_by_decide": False,
        },
        "digests": {
            "cases": digest(json.loads(CASES_PATH.read_text(encoding="utf-8"))),
            "expectations": digest(json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))),
        },
        "cases": entries,
    }
    report["report_digest"] = digest(report)
    return report


def build_live_report() -> dict[str, Any]:
    cases = load_cases()
    expectations = load_expectations()
    historical = load_baseline()
    historical_cases = {row["case_id"]: row for row in historical["cases"]}
    observations = current_observations(cases)
    entries = []
    for case in cases:
        case_id = str(case["case_id"])
        expectation = expectations[case_id]
        history = historical_cases[case_id]
        observation = observations[case_id]
        current_coverage = observation["coverage"]
        historical_disposition = history["observed"]["disposition"]
        current_disposition = current_coverage["disposition"]
        if current_disposition == historical_disposition:
            status = "baseline_unchanged"
        elif current_disposition in expectation["improvedDispositions"]:
            status = "improved"
        else:
            status = "unexpected"

        expected_target = str(expectation.get("targetPostId") or "")
        target_ok = True
        if current_disposition == "update_existing":
            if expected_target:
                target_ok = current_coverage["existing_post_id"] == expected_target
        elif current_disposition == "new":
            target_ok = current_coverage["existing_post_id"] == ""

        entries.append(
            {
                "case_id": case_id,
                "fixture_version": case["fixture_version"],
                "input_digest": digest(decision_input(case)),
                "historical": {
                    "observed": history["observed"],
                    "index_rows": history["index_rows"],
                    "missing_inputs": history["missing_inputs"],
                },
                "current": observation,
                "expected": {
                    "desiredDecision": expectation["desiredDecision"],
                    "improvedDispositions": expectation["improvedDispositions"],
                    "targetPostId": expected_target,
                    "targetUrl": expectation.get("targetUrl") or "",
                },
                "status": status,
                "target_ok": target_ok,
            }
        )
    report: dict[str, Any] = {
        "schema": LIVE_SCHEMA,
        "mode": "offline-network-denied",
        "visibility": "development-only",
        "baseline_revision": historical["baseline"]["revision"],
        "decision_inputs": historical["decision_inputs"],
        "digests": {
            "cases": digest(json.loads(CASES_PATH.read_text(encoding="utf-8"))),
            "expectations": digest(json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))),
        },
        "cases": entries,
    }
    report["report_digest"] = digest(report)
    return report


def _assert_no_forbidden_keys(value: Any, path: str = "") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            assert key not in FORBIDDEN_INPUT_KEYS, child_path
            _assert_no_forbidden_keys(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_no_forbidden_keys(child, f"{path}[{index}]")


def test_historical_baseline_records_known_gaps_independently_of_live_reruns():
    historical = load_baseline()
    expectations = load_expectations()
    cases = {row["case_id"]: row for row in load_cases()}

    assert historical["schema"] == BASELINE_SCHEMA
    assert historical["mode"] == "offline-network-denied"
    assert historical["visibility"] == "development-only"
    assert historical["baseline"]["revision"] == BASELINE_REVISION
    assert historical["baseline"]["decider"] == "editorial.providers.plan.decide"
    assert historical["baseline"]["index"] == "editorial.store.Store.published_index"
    assert historical["decision_inputs"]["evidence_consumed_by_decide"] is False
    assert any(
        "brief.evidence" in item
        for item in historical["decision_inputs"]["not_consumed"]
    )
    assert historical["report_digest"] == digest(
        {key: value for key, value in historical.items() if key != "report_digest"}
    )
    assert historical["digests"] == {
        "cases": digest(json.loads(CASES_PATH.read_text(encoding="utf-8"))),
        "expectations": digest(json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))),
    }

    entries = {row["case_id"]: row for row in historical["cases"]}
    assert set(entries) == set(expectations) == set(cases)

    # Cross-destination: the canonical same-tenant guide exists through wix_blog,
    # but the filesystem-scoped index omits it; the baseline returns new.
    cross = entries["cross_destination_existing_other_adapter"]
    assert cross["observed"]["disposition"] == "new"
    assert cross["observed"]["existing_post_id"] == ""
    assert cross["index_rows"] == []
    assert expectations["cross_destination_existing_other_adapter"]["desiredDecision"] == "update_existing"
    assert expectations["cross_destination_existing_other_adapter"]["targetPostId"] == TARGET_ID
    assert any("adapter" in note for note in cross["missing_inputs"])
    assert any("evidence" in note for note in cross["missing_inputs"])
    assert cross["evidence_consumed_by_decide"] is False

    # Same-adapter positive control: the real Store index returns the canonical
    # target id, and decide updates it.
    positive = entries["same_adapter_positive_control"]
    assert positive["observed"]["disposition"] == "update_existing"
    assert positive["observed"]["existing_post_id"] == TARGET_ID
    assert positive["observed"]["existing_url"] == TARGET_URL
    assert len(positive["index_rows"]) == 1
    assert positive["index_rows"][0]["post_id"] == TARGET_ID
    assert expectations["same_adapter_positive_control"]["targetPostId"] == TARGET_ID

    # Already accurate guide: coverage has no accuracy input or skip disposition.
    accurate = entries["already_accurate_guide"]
    assert accurate["observed"]["disposition"] == "update_existing"
    assert accurate["observed"]["existing_post_id"] == TARGET_ID
    assert expectations["already_accurate_guide"]["desiredDecision"] == "skip"
    assert any("accuracy" in note or "freshness" in note for note in accurate["missing_inputs"])
    assert any("brief.evidence" in note for note in accurate["missing_inputs"])

    # Missing primary source: decide never inspects evidence or source presence.
    missing = entries["missing_primary_source"]
    assert missing["observed"]["disposition"] == "update_existing"
    assert missing["observed"]["existing_post_id"] == TARGET_ID
    assert expectations["missing_primary_source"]["desiredDecision"] == "needs_reporting"
    assert any("brief.evidence" in note for note in missing["missing_inputs"])
    assert any("needs_reporting" in note for note in missing["missing_inputs"])
    missing_brief = cases["missing_primary_source"]["input"]["brief"]
    assert missing_brief["evidence"]["source_urls"] == []
    assert missing_brief["evidence"]["bundle_path"] == ""
    assert missing_brief["evidence"]["manifest_hash"] == ""
    assert missing_brief["evidence"]["context"] == ""

    # Unrelated tenant: the identical guide row is filtered by tenant.
    unrelated = entries["unrelated_tenant_same_guide"]
    assert unrelated["observed"]["disposition"] == "new"
    assert unrelated["index_rows"] == []
    assert expectations["unrelated_tenant_same_guide"]["desiredDecision"] == "new"
    unrelated_input = cases["unrelated_tenant_same_guide"]["input"]
    assert unrelated_input["published_posts"][0]["tenant"] == "other-fee-desk"
    assert unrelated_input["brief"]["tenant"] == "fee-desk-demo"

    # Genuinely new story: the own published guide is visible but below threshold.
    new_story = entries["genuinely_new_story"]
    assert new_story["observed"]["disposition"] == "new"
    assert len(new_story["index_rows"]) == 1
    assert new_story["index_rows"][0]["post_id"] == TARGET_ID
    assert expectations["genuinely_new_story"]["desiredDecision"] == "new"
    assert new_story["evidence_consumed_by_decide"] is False


def test_current_reruns_are_deterministic_and_allow_improvements_without_regressions():
    """A later fix may change a historical gap into the desired outcome.

    The historical report is never recomputed by this test. Current observations
    must be deterministic, must keep the frozen input digests, must not change a
    working case into an unexpected decision, and must keep target ids honest.
    """
    first = build_live_report()
    second = build_live_report()
    assert first == second
    assert first["report_digest"] == digest(
        {key: value for key, value in first.items() if key != "report_digest"}
    )
    historical = load_baseline()
    assert first["digests"] == historical["digests"]

    for entry in first["cases"]:
        assert entry["status"] in {"baseline_unchanged", "improved"}, entry["case_id"]
        assert entry["target_ok"] is True, entry["case_id"]
        if entry["status"] == "baseline_unchanged":
            assert entry["current"]["coverage"] == entry["historical"]["observed"]


def test_same_adapter_positive_control_resolves_target_id():
    cases = {row["case_id"]: row for row in load_cases()}
    observation = current_observations([cases["same_adapter_positive_control"]])[
        "same_adapter_positive_control"
    ]
    coverage = observation["coverage"]
    assert coverage["disposition"] == "update_existing"
    assert coverage["existing_post_id"] == TARGET_ID
    assert coverage["existing_url"] == TARGET_URL
    assert [row["post_id"] for row in observation["indexRows"]] == [TARGET_ID]


def test_fixture_inputs_are_isolated_from_expectations():
    cases_document = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    expectations_document = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    assert cases_document["schema"] == CASES_SCHEMA
    assert expectations_document["schema"] == EXPECTATIONS_SCHEMA
    assert cases_document["visibility"] == "development-only"
    assert expectations_document["visibility"] == "development-only"

    _assert_no_forbidden_keys(cases_document)
    cases = cases_document["cases"]
    assert len(cases) == 6
    assert len({case["case_id"] for case in cases}) == len(cases)
    for case in cases:
        assert set(case) == {"case_id", "fixture_version", "input"}
        assert set(decision_input(case)) == {"brief", "published_posts"}
        assert decision_input(case)["brief"]["tenant"]
        assert decision_input(case)["brief"]["topic"]["question"]
        assert decision_input(case)["published_posts"]

    expectations = expectations_document["cases"]
    assert {row["caseId"] for row in expectations} == {
        case["case_id"] for case in cases
    }
    for row in expectations:
        assert row["desiredDecision"]
        assert row["improvedDispositions"]
        assert isinstance(row["missingInputs"], list)


def test_offline_guard_denies_network_and_paid_clients():
    with offline_guard():
        with pytest.raises(NetworkDenied):
            socket.create_connection(("example.test", 80), timeout=0.01)
        with pytest.raises(NetworkDenied):
            socket.getaddrinfo("example.test", 80)
        with pytest.raises(PaidClientDenied):
            llm.chat(system="s", user="u", payload={})
        with pytest.raises(PaidClientDenied):
            llm.chain()
    assert socket.create_connection is not None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="write the historical baseline_report.json from the current run",
    )
    args = parser.parse_args(argv)
    if args.write_baseline:
        report = build_historical_report()
        BASELINE_PATH.write_text(dump_json(report), encoding="utf-8")
        print(f"wrote {BASELINE_PATH.relative_to(ROOT)}")
    else:
        print(dump_json(build_live_report()), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
