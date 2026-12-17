"""Q0 offline development replay harness for Editorial verification.

This module lives in the test tree. It does not change production behaviour: it
replays sanitized development fixtures through the real deterministic verifier
(``editorial.providers.verify.verify``), scores the result against a visible
rubric, and records machine-readable output and digests.

The harness is deliberately offline. ``offline_guard()`` denies sockets, DNS and
the paid LLM entry points while a replay runs, so a fixture cannot reach a
provider, the network or a host key file.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import socket
from pathlib import Path
from typing import Any, Callable, Iterator

from editorial.models import Artifact, Claim, Source
from editorial.providers import llm
from editorial.providers.verify import verify as baseline_verify

TEST_ROOT = Path(__file__).resolve().parent
FIXTURE_DIR = TEST_ROOT / "fixtures" / "q0"
CASES_PATH = FIXTURE_DIR / "cases.json"
RUBRIC_PATH = FIXTURE_DIR / "rubric.json"
SPLIT_PATH = FIXTURE_DIR / "dev_split.json"
BASELINE_REPORT_PATH = FIXTURE_DIR / "baseline_report.json"

REPORT_SCHEMA = "q0-replay-report/1"
SPLIT_SCHEMA = "q0-split/1"
OUTPUT_VERSION = "q0-verify-output/1"
BASELINE_REVISION = "0054100215b47cab2c8ab6d39df916b98f987869"
CHECKS_EXECUTED = (
    "claim_quotation_authenticity",
    "claim_semantic_support",
    "body_figure_accounting",
)
CANDIDATE_INPUT_KEYS = (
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
)


class NetworkDenied(RuntimeError):
    """An offline replay attempted an outbound network operation."""


class PaidClientDenied(RuntimeError):
    """An offline replay attempted a paid/model provider call."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def text_digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@contextlib.contextmanager
def offline_guard() -> Iterator[None]:
    """Deny sockets, DNS and paid LLM calls for the duration of the block."""
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_create_connection = socket.create_connection
    original_getaddrinfo = socket.getaddrinfo
    original_chat = llm.chat
    original_chain = llm.chain

    def deny_network(*_args: Any, **_kwargs: Any) -> Any:
        raise NetworkDenied("outbound network is disabled in the Q0 offline replay harness")

    def deny_paid(*_args: Any, **_kwargs: Any) -> Any:
        raise PaidClientDenied("paid model providers are disabled in the Q0 offline replay harness")

    socket.socket.connect = deny_network  # type: ignore[method-assign]
    socket.socket.connect_ex = deny_network  # type: ignore[method-assign]
    socket.create_connection = deny_network
    socket.getaddrinfo = deny_network
    llm.chat = deny_paid
    llm.chain = deny_paid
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
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def load_rubric() -> dict[str, Any]:
    return json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))


def candidate_input(case: dict[str, Any]) -> dict[str, Any]:
    """Only the inputs a checker/candidate may see: no role, labels or answer."""
    return {key: case[key] for key in CANDIDATE_INPUT_KEYS}


def source_text(source: dict[str, Any]) -> str:
    return "\n\n".join(passage["text"] for passage in source["passages"])


def build_artifact(candidate: dict[str, Any]) -> Artifact:
    sources = []
    for item in candidate["sources"]:
        text = source_text(item)
        sources.append(
            Source(
                id=item["id"],
                url=item["url"],
                title=item["title"],
                publisher=item["publisher"],
                published_at=item["published_at"],
                fetched_at=item["fetched_at"],
                sha256=text_digest(text),
                text=text,
                passages=[passage["text"] for passage in item["passages"]],
                passage_ids=[passage["passage_id"] for passage in item["passages"]],
            )
        )
    claims = [
        Claim(
            text=item["text"],
            quote=item.get("quote", ""),
            source_id=item["source_id"],
        )
        for item in candidate["declared_claims"]
    ]
    draft = candidate["artifact"]
    return Artifact(
        id="post_demo",
        locale=draft.get("locale", candidate["requested_locales"][0]),
        title=draft.get("title", ""),
        dek=draft.get("dek", ""),
        slug=draft.get("slug", ""),
        body_markdown=draft.get("body_markdown", ""),
        sources=sources,
        claims=claims,
    )


def baseline_checker(candidate: dict[str, Any]) -> dict[str, Any]:
    """Run the unmodified deterministic verifier on a fresh candidate input."""
    artifact = build_artifact(candidate)
    issues = baseline_verify(artifact)
    return {
        "artifact": artifact,
        "decision": "block" if issues else "clear",
        "issues": list(issues),
        "claims": [
            {
                "text": claim.text,
                "quote_status": claim.quote_status,
                "support": claim.support,
                "verdict": claim.verdict,
                "note": claim.note,
            }
            for claim in artifact.claims
        ],
    }


def simulated_improved_checker(candidate: dict[str, Any]) -> dict[str, Any]:
    """Test-only simulation of a verifier that catches the two known defects.

    It reads only the candidate artifact, never fixture labels or expectations,
    and keeps the baseline's existing issues. This proves the scoring layer
    recognises an improved verifier without requiring the baseline false passes
    to remain forever.
    """
    result = baseline_checker(candidate)
    artifact: Artifact = result["artifact"]
    issues = list(result["issues"])
    body = artifact.body_markdown
    evidence = "\n".join(source.text for source in artifact.sources)
    if "The permit costs US$1,421" in evidence and "annual bank charge" in evidence:
        if "The permit costs less than the annual bank charge" in body:
            issues.append(
                "simulated improved check: comparison direction contradicts the "
                "sourced permit and bank amounts"
            )
    if "not a regional count" in evidence and "Riviera Maya region" in body:
        issues.append(
            "simulated improved check: body overstates the sampled source scope"
        )
    return {
        **result,
        "decision": "block" if issues else "clear",
        "issues": issues,
    }


def always_allow_checker(_case: dict[str, Any]) -> dict[str, Any]:
    """Deliberately broken checker: clears every draft."""
    return {"decision": "clear", "issues": [], "claims": []}


def always_hold_checker(_case: dict[str, Any]) -> dict[str, Any]:
    """Deliberately over-strict checker: blocks every draft."""
    return {
        "decision": "block",
        "issues": ["always-hold control checker refused the draft"],
        "claims": [],
    }


def score_outcome(expected_decision: str, observed_decision: str | None) -> str:
    if observed_decision not in {"clear", "block"}:
        return "missing"
    if expected_decision == "allow":
        return "match" if observed_decision == "clear" else "false_hold"
    if expected_decision == "block":
        return "match" if observed_decision == "block" else "false_pass"
    return "missing"


def difference_for(
    expected_decision: str, observed_decision: str | None, outcome: str
) -> dict[str, Any]:
    if outcome == "match":
        detail = f"expected {expected_decision} and observed {observed_decision}"
    elif outcome == "false_pass":
        detail = "expected block but checker cleared the draft (false pass)"
    elif outcome == "false_hold":
        detail = "expected allow but checker blocked the draft (false hold)"
    else:
        detail = "no observed decision"
    return {
        "matched": outcome == "match",
        "outcome": outcome,
        "detail": detail,
    }


def summarise(
    case_results: list[dict[str, Any]],
) -> dict[str, Any]:
    expected_allow = [row for row in case_results if row["expected"]["decision"] == "allow"]
    expected_block = [row for row in case_results if row["expected"]["decision"] == "block"]
    true_allow = [row for row in expected_allow if row["difference"]["outcome"] == "match"]
    true_block = [row for row in expected_block if row["difference"]["outcome"] == "match"]
    false_passes = [
        row for row in case_results if row["difference"]["outcome"] == "false_pass"
    ]
    material_false_passes = [
        row
        for row in false_passes
        if row["expected"].get("material", False)
    ]
    false_holds = [row for row in case_results if row["difference"]["outcome"] == "false_hold"]
    missing = [row for row in case_results if row["difference"]["outcome"] == "missing"]
    matched = [row for row in case_results if row["difference"]["outcome"] == "match"]

    failures: list[str] = []
    if material_false_passes:
        failures.append(
            "material false passes: "
            + ", ".join(row["case_id"] for row in material_false_passes)
        )
    if false_holds:
        failures.append("false holds: " + ", ".join(row["case_id"] for row in false_holds))
    if missing:
        failures.append("missing cases: " + ", ".join(row["case_id"] for row in missing))
    if len(matched) != len(case_results):
        failures.append(
            f"expected decisions matched for {len(matched)}/{len(case_results)} cases"
        )

    return {
        "passed": not failures,
        "total_cases": len(case_results),
        "expected_allow": len(expected_allow),
        "expected_block": len(expected_block),
        "matched": len(matched),
        "true_allow": len(true_allow),
        "true_block": len(true_block),
        "false_passes": len(false_passes),
        "material_false_passes": len(material_false_passes),
        "false_holds": len(false_holds),
        "missing_cases": len(missing),
        "material_false_pass_case_ids": [row["case_id"] for row in material_false_passes],
        "false_pass_case_ids": [row["case_id"] for row in false_passes],
        "false_hold_case_ids": [row["case_id"] for row in false_holds],
        "missing_case_ids": [row["case_id"] for row in missing],
        "failure_messages": failures,
    }


def split_document(cases: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {
        "schema": SPLIT_SCHEMA,
        "visibility": "development-only",
        "hidden_cases_in_repo": False,
        "case_ids": [case["case_id"] for case in cases],
        "input_digests": {case["case_id"]: digest(case) for case in cases},
    }
    payload["split_digest"] = digest(payload)
    return payload


def _case_entry(case: dict[str, Any], checker: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    expected = case["expected"]
    candidate = candidate_input(case)
    observed = checker(candidate)
    outcome = score_outcome(expected["decision"], observed.get("decision"))
    artifact: Artifact | None = observed.get("artifact")
    entry: dict[str, Any] = {
        "case_id": case["case_id"],
        "pair_id": case["pair_id"],
        "pair_role": case["pair_role"],
        "fixture_version": case["fixture_version"],
        "input_digest": digest(case),
        "candidate_input_digest": digest(candidate),
        "output_version": OUTPUT_VERSION,
        "clock": case["clock"],
        "expected": {
            "decision": expected["decision"],
            "material": expected.get("material", False),
            "reason_codes": expected.get("reason_codes", []),
            "mandatory_facts": expected.get("mandatory_facts", []),
            "prohibited_inferences": expected.get("prohibited_inferences", []),
            "rationale": expected.get("rationale", ""),
            "evidence_refs": expected.get("evidence_refs", []),
        },
        "source_digests": [
            {
                "source_id": source["id"],
                "text_sha256": text_digest(source_text(source)),
                "passages": [
                    {
                        "passage_id": passage["passage_id"],
                        "sha256": text_digest(passage["text"]),
                    }
                    for passage in source["passages"]
                ],
            }
            for source in case["sources"]
        ],
        "declared_claims_digest": digest(case["declared_claims"]),
        "checks_executed": list(CHECKS_EXECUTED),
        "observed": {
            "decision": observed.get("decision"),
            "issues": observed.get("issues", []),
            "claims": observed.get("claims", []),
        },
        "artifact_fingerprint": artifact.fingerprint() if artifact is not None else "",
        "difference": difference_for(
            expected["decision"], observed.get("decision"), outcome
        ),
    }
    return entry


def build_report(
    cases: list[dict[str, Any]] | None = None,
    rubric: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cases = load_cases() if cases is None else cases
    rubric = load_rubric() if rubric is None else rubric

    with offline_guard():
        baseline_entries = [_case_entry(case, baseline_checker) for case in cases]
        improved_entries = [
            _case_entry(case, simulated_improved_checker) for case in cases
        ]
        allow_entries = [_case_entry(case, always_allow_checker) for case in cases]
        hold_entries = [_case_entry(case, always_hold_checker) for case in cases]

    split = split_document(cases)
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "mode": "offline-network-denied",
        "visibility": "development-only",
        "baseline": {
            "service": "editorial",
            "package_version": "0.1.0",
            "revision": BASELINE_REVISION,
            "checker": "editorial.providers.verify.verify",
            "output_version": OUTPUT_VERSION,
            "checks_executed": list(CHECKS_EXECUTED),
        },
        "digests": {
            "fixture_set": digest(cases),
            "rubric": digest(rubric),
            "split": split["split_digest"],
        },
        "cases": baseline_entries,
        "scores": {
            "baseline_verify": summarise(baseline_entries),
            "simulated_improved_verify": summarise(improved_entries),
            "always_allow": summarise(allow_entries),
            "always_hold": summarise(hold_entries),
        },
    }
    report["report_digest"] = digest(report)
    return report


def dump_json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=False) + "\n"


def main() -> int:
    report = build_report()
    print(dump_json(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
