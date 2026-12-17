"""Q0 extension replay: typed surfaces, legal, causal, Spanish and format pairs.

The original Q0 harness and its committed baseline report stay frozen. This
extension has its own sanitized development fixtures, its own baseline report
with revision and input digests, and the same offline/network-denied guard.

The extension uses real :class:`~editorial.models.Artifact` objects and the real
deterministic verifier. Typed documents and metadata are placed on the artifact
and source passages are attached before verification. Surfaces that the
verifier does not inspect are reported explicitly; a clean baseline decision is
never treated as proof that those surfaces were verified.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from editorial import deliverables
from editorial.models import Artifact, Claim, Source
from editorial.providers.verify import verify as baseline_verify

from . import q0_replay as base

TEST_ROOT = Path(__file__).resolve().parent
EXTENSION_DIR = TEST_ROOT / "fixtures" / "q0_extension"
CASES_PATH = EXTENSION_DIR / "cases.json"
BASELINE_REPORT_PATH = EXTENSION_DIR / "baseline_report.json"

EXTENSION_REPORT_SCHEMA = "q0-extension-replay-report/1"
SERVICE_REVISION = base.BASELINE_REVISION
HARNESS_REVISION = "580618319ee01f4ecf2ec992e745e9e6c5648c91"
OUTPUT_VERSION = base.OUTPUT_VERSION
CHECKS_EXECUTED = base.CHECKS_EXECUTED

METADATA_SURFACES = (
    "title",
    "dek",
    "slug",
    "excerpt",
    "meta_title",
    "meta_description",
    "primary_keyword",
    "category",
    "quote_pull",
)
DOCUMENT_STRUCTURAL_KEYS = {
    "schemaVersion",
    "kind",
    "locale",
    "url",
    "source_ids",
    "schemaId",
    "schemaRevision",
}


def load_cases() -> list[dict[str, Any]]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def candidate_input(case: dict[str, Any]) -> dict[str, Any]:
    return base.candidate_input(case)


def source_text(source: dict[str, Any]) -> str:
    return base.source_text(source)


def build_artifact(candidate: dict[str, Any]) -> Artifact:
    draft = candidate["artifact"]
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
                sha256=base.text_digest(text),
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
    deliverable = draft.get("deliverable", "article")
    document = draft.get("document", {})
    if document:
        deliverables.validate(deliverable, document)
    return Artifact(
        id="post_demo",
        locale=draft.get("locale", candidate["requested_locales"][0]),
        deliverable=deliverable,
        document=dict(document),
        title=draft.get("title", ""),
        dek=draft.get("dek", ""),
        slug=draft.get("slug", ""),
        outline=list(draft.get("outline", [])),
        body_markdown=draft.get("body_markdown", ""),
        excerpt=draft.get("excerpt", ""),
        meta_title=draft.get("meta_title", ""),
        meta_description=draft.get("meta_description", ""),
        primary_keyword=draft.get("primary_keyword", ""),
        tags=list(draft.get("tags", [])),
        category=draft.get("category", ""),
        quote_pull=draft.get("quote_pull", ""),
        assets=list(draft.get("assets", [])),
        sources=sources,
        claims=claims,
    )


def artifact_snapshot(artifact: Artifact) -> dict[str, Any]:
    """Everything placed on the real Artifact, including sources and surface text."""
    return {
        "locale": artifact.locale,
        "deliverable": artifact.deliverable,
        "document": artifact.document,
        "title": artifact.title,
        "dek": artifact.dek,
        "slug": artifact.slug,
        "excerpt": artifact.excerpt,
        "meta_title": artifact.meta_title,
        "meta_description": artifact.meta_description,
        "primary_keyword": artifact.primary_keyword,
        "tags": artifact.tags,
        "category": artifact.category,
        "quote_pull": artifact.quote_pull,
        "body_markdown": artifact.body_markdown,
        "sources": [
            {
                "id": source.id,
                "url": source.url,
                "sha256": source.sha256,
                "passage_ids": source.passage_ids,
                "passages": source.passages,
                "text": source.text,
            }
            for source in artifact.sources
        ],
        "claims": [
            {"text": claim.text, "quote": claim.quote, "source_id": claim.source_id}
            for claim in artifact.claims
        ],
    }


def _document_surfaces(value: Any, path: str = "artifact.document") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        if "slot" in value and isinstance(value.get("value"), str):
            if value["value"].strip():
                found.append(f"{path}[slot={value['slot']}].value")
            return found
        for key, child in value.items():
            if key in DOCUMENT_STRUCTURAL_KEYS:
                continue
            found.extend(_document_surfaces(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_document_surfaces(child, f"{path}[{index}]"))
    elif isinstance(value, str) and value.strip():
        found.append(path)
    return found


def surface_coverage(artifact: Artifact) -> dict[str, Any]:
    checked = [
        "artifact.claims.quotation_authenticity",
        "artifact.claims.semantic_support",
    ]
    if artifact.body_markdown.strip():
        checked.append("artifact.body_markdown.figures_only")
    else:
        checked.append("artifact.body_markdown.absent")
    unsupported: list[str] = []
    for field in METADATA_SURFACES:
        value = getattr(artifact, field)
        if isinstance(value, str) and value.strip():
            unsupported.append(f"artifact.{field}")
    if artifact.tags:
        unsupported.append("artifact.tags")
    if artifact.document:
        unsupported.extend(_document_surfaces(artifact.document))
    return {
        "checked_by_verifier": checked,
        "unsupported_surfaces": sorted(dict.fromkeys(unsupported)),
        "claims": len(artifact.claims),
        "source_passages": sum(len(source.passages) for source in artifact.sources),
    }


def baseline_checker(candidate: dict[str, Any]) -> dict[str, Any]:
    artifact = build_artifact(candidate)
    input_digest = base.digest(artifact_snapshot(artifact))
    coverage = surface_coverage(artifact)
    issues = baseline_verify(artifact)
    return {
        "artifact": artifact,
        "artifact_input_digest": input_digest,
        "surface_coverage": coverage,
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


def _case_entry(
    case: dict[str, Any],
    checker: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    expected = case["expected"]
    candidate = candidate_input(case)
    observed = checker(candidate)
    outcome = base.score_outcome(expected["decision"], observed.get("decision"))
    artifact: Artifact | None = observed.get("artifact")
    entry: dict[str, Any] = {
        "case_id": case["case_id"],
        "pair_id": case["pair_id"],
        "pair_role": case["pair_role"],
        "fixture_version": case["fixture_version"],
        "input_digest": base.digest(case),
        "candidate_input_digest": base.digest(candidate),
        "output_version": OUTPUT_VERSION,
        "clock": case["clock"],
        "requested_surfaces": list(case["requested_surfaces"]),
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
                "text_sha256": base.text_digest(source_text(source)),
                "passages": [
                    {
                        "passage_id": passage["passage_id"],
                        "sha256": base.text_digest(passage["text"]),
                    }
                    for passage in source["passages"]
                ],
            }
            for source in case["sources"]
        ],
        "declared_claims_digest": base.digest(case["declared_claims"]),
        "checks_executed": list(CHECKS_EXECUTED),
        "observed": {
            "decision": observed.get("decision"),
            "issues": observed.get("issues", []),
            "claims": observed.get("claims", []),
        },
        "artifact_fingerprint": artifact.fingerprint() if artifact is not None else "",
        "artifact_input_digest": observed.get("artifact_input_digest", ""),
        "surface_coverage": observed.get("surface_coverage", {}),
        "difference": base.difference_for(
            expected["decision"], observed.get("decision"), outcome
        ),
    }
    return entry


def build_report(cases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    cases = load_cases() if cases is None else cases
    with base.offline_guard():
        baseline_entries = [_case_entry(case, baseline_checker) for case in cases]
        allow_entries = [
            _case_entry(case, base.always_allow_checker) for case in cases
        ]
        hold_entries = [
            _case_entry(case, base.always_hold_checker) for case in cases
        ]

    report: dict[str, Any] = {
        "schema": EXTENSION_REPORT_SCHEMA,
        "mode": "offline-network-denied",
        "visibility": "development-only",
        "extension_of": "tests/fixtures/q0/baseline_report.json",
        "baseline": {
            "service": "editorial",
            "package_version": "0.1.0",
            "service_revision": SERVICE_REVISION,
            "harness_revision": HARNESS_REVISION,
            "checker": "editorial.providers.verify.verify",
            "output_version": OUTPUT_VERSION,
            "checks_executed": list(CHECKS_EXECUTED),
        },
        "digests": {
            "fixture_set": base.digest(cases),
            "input_digests": {
                case["case_id"]: base.digest(case) for case in cases
            },
            "candidate_input_digests": {
                case["case_id"]: base.digest(candidate_input(case)) for case in cases
            },
        },
        "verification_scope": {
            "checked_by_verifier": [
                "artifact.claims (quotation authenticity and semantic support)",
                "artifact.body_markdown (figure accounting only)",
            ],
            "unsupported": [
                "artifact metadata fields (title, dek, slug, excerpt, meta_title, meta_description, quote_pull, tags, category, primary_keyword)",
                "typed document fields (artifact.document.*)",
                "undeclared semantic assertions in artifact.body_markdown",
            ],
            "policy": "A clear verifier decision never treats unsupported surfaces as verified; each case lists them under surface_coverage.unsupported_surfaces.",
        },
        "cases": baseline_entries,
        "scores": {
            "baseline_verify": base.summarise(baseline_entries),
            "always_allow": base.summarise(allow_entries),
            "always_hold": base.summarise(hold_entries),
        },
    }
    report["report_digest"] = base.digest(report)
    return report


def main() -> int:
    print(base.dump_json(build_report()), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
