"""Reusable offline synthetic fee-regression replay helper.

This module lives in the test tree and changes no production behaviour. It runs
the real :class:`editorial.orchestrator.Orchestrator` commissioning path over a
dedicated, clearly labelled synthetic ``manifest/1`` fixture and returns the
stored post, open Store, deterministic call counters and required-point
definitions for downstream ledger integration.

The fixture is deliberately separate from the older ``reporting_packet`` fee
fixtures: it carries all four fee-regression operands (MXN 27,000 effective
1 January 2027, prior MXN 21,650, and explicitly hypothetical US$1,421 versus
US$500 to US$800 annual charge) with a controlling authority for the current
permit fee and independent provenance roots for the other external facts. The
US dollar amounts are labelled illustrations only, never a currency conversion
or live attribution.

No network, paid model or real destination is called: the writer is the real
openai-compatible writer with a deterministic offline completion, the adapter
only records calls, and the commissioning provider returns local fixture
inputs. Callers that want SQLite reopen or ledger assertions keep ownership of
``result.store`` and must close it when finished.
"""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from editorial.adapters import Registry
from editorial.adapters.base import receipt
from editorial.config import Settings
from editorial.models import Brief, Post, PostState
from editorial.orchestrator import Orchestrator
from editorial.providers.commission import (
    OWNERSHIP_EXTERNAL,
    Authority,
    CommissionRequest,
    CoverageItem,
    CoverageSnapshot,
    FactAssertion,
    RequiredFact,
    Scope,
)
from editorial.providers.reporting_packet import (
    ELIGIBILITY_PRIMARY,
    ManifestExpectation,
    ProvenanceRecord,
    ProvenanceRegistry,
    ReportingPacketInputs,
    hash_manifest,
)
from editorial.providers.writer import OpenAIWriter
from editorial.store import Store

TEST_ROOT = Path(__file__).resolve().parent
FIXTURE_DIR = TEST_ROOT / "fixtures" / "fee_regression"
MANIFEST_PATH = FIXTURE_DIR / "manifest.json"
ARTICLES_PATH = FIXTURE_DIR / "articles.json"

MANIFEST: dict[str, Any] = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
ARTICLES_FIXTURE: dict[str, Any] = json.loads(
    ARTICLES_PATH.read_text(encoding="utf-8")
)

TENANT = "tenant_synthetic_fee_regression"
SITE = "site_synthetic_fee_regression"
DOMAIN = "synthetic-fee-regression.invalid"
SCOPE = Scope(tenant=TENANT, site=SITE)
TOPIC = "synthetic-trust-fees:mx-qroo:2027"
QUESTION = "Which synthetic trust permit fee takes effect on 1 January 2027?"
ANGLE = (
    "A labelled synthetic regression case for the trust permit fee update "
    "and the hypothetical comparison direction."
)
GUIDE_ID = "guide_synthetic_fee_regression"
GUIDE_REVISION = "r1"
COVERAGE_SNAPSHOT_ID = "cov_synthetic_fee_regression_1"
CONTROLLING = Authority(
    "synthetic-mx-qroo", "synthetic-enacted-fee-schedule-2027-01-01"
)
AS_OF = datetime(2026, 12, 17, 13, 0, tzinfo=timezone.utc)
VARIANTS = ("larger", "smaller", "missing_primary", "already_current")

EXPECTED_SOURCE_IDS = (
    "src_synthetic_decree",
    "src_synthetic_prior_table",
    "src_synthetic_prior_notice",
    "src_synthetic_illustration_a",
    "src_synthetic_illustration_b",
)
PASSAGE_ID_BY_SOURCE = {
    row["sourceId"]: row["passageId"] for row in MANIFEST["passages"]
}
EXPECTED_PASSAGE_IDS = tuple(
    PASSAGE_ID_BY_SOURCE[source_id] for source_id in EXPECTED_SOURCE_IDS
)

TRUST_CURRENT = FactAssertion(
    "trust_permit_fee", "MXN 27,000", "synthetic-mx-qroo", "from 2027-01-01"
)
TRUST_OLD = FactAssertion(
    "trust_permit_fee", "MXN 21,650", "synthetic-mx-qroo", "2026 schedule"
)
TRUST_PRIOR = FactAssertion(
    "trust_permit_fee_prior", "MXN 21,650", "synthetic-mx-qroo", "2026 schedule"
)
ILLUSTRATIVE_PERMIT_USD = FactAssertion(
    "illustrative_permit_cost_usd",
    "US$1,421",
    "synthetic-hypothetical",
    "hypothetical illustration only; not a currency conversion or live quote",
)
ILLUSTRATIVE_ANNUAL_USD = FactAssertion(
    "illustrative_annual_charge_usd",
    "US$500 to US$800",
    "synthetic-hypothetical",
    "hypothetical illustration only; not a currency conversion or live quote",
)
OLD_COVERAGE_FACTS = (
    TRUST_OLD,
    TRUST_PRIOR,
    ILLUSTRATIVE_PERMIT_USD,
    ILLUSTRATIVE_ANNUAL_USD,
)
CURRENT_COVERAGE_FACTS = (
    TRUST_CURRENT,
    TRUST_PRIOR,
    ILLUSTRATIVE_PERMIT_USD,
    ILLUSTRATIVE_ANNUAL_USD,
)


def point_definitions() -> list[dict[str, str]]:
    """Return a fresh copy of the fixture's required-point definitions."""
    return copy.deepcopy(ARTICLES_FIXTURE["required_points"])


def article_payload(variant: str = "larger") -> dict[str, Any]:
    """Return a fresh copy of a paired finished-article payload."""
    if variant not in {"larger", "smaller"}:
        raise ValueError(f"article variant must be 'larger' or 'smaller': {variant!r}")
    return copy.deepcopy(ARTICLES_FIXTURE["articles"][variant])


def manifest_document(variant: str = "larger") -> dict[str, Any]:
    """Return the fixture manifest with its variant-specific identity/hash."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown fee replay variant: {variant!r}")
    document = copy.deepcopy(MANIFEST)
    if variant == "missing_primary":
        document["passages"] = [
            row
            for row in document["passages"]
            if row["sourceId"] != "src_synthetic_decree"
        ]
        document["hash"] = hash_manifest(document)
    return document


def required_facts() -> tuple[RequiredFact, ...]:
    return (
        RequiredFact(
            "trust_permit_fee",
            OWNERSHIP_EXTERNAL,
            scope="synthetic-mx-qroo",
            controlling_authority=CONTROLLING,
        ),
        RequiredFact(
            "trust_permit_fee_prior",
            OWNERSHIP_EXTERNAL,
            scope="synthetic-mx-qroo",
        ),
        RequiredFact(
            "illustrative_permit_cost_usd",
            OWNERSHIP_EXTERNAL,
            scope="synthetic-hypothetical",
        ),
        RequiredFact(
            "illustrative_annual_charge_usd",
            OWNERSHIP_EXTERNAL,
            scope="synthetic-hypothetical",
        ),
    )


def coverage(
    facts: tuple[FactAssertion, ...] = OLD_COVERAGE_FACTS,
    *,
    revision: str = GUIDE_REVISION,
) -> CoverageSnapshot:
    return CoverageSnapshot(
        snapshot_id=COVERAGE_SNAPSHOT_ID,
        revision="cov_rev_synthetic_1",
        scope=SCOPE,
        items=(
            CoverageItem(
                canonical_id=GUIDE_ID,
                revision=revision,
                topic_identity=TOPIC,
                facts=facts,
                aliases=("Synthetic fee regression guide",),
                locales=("en",),
                adapters=("counting",),
            ),
        ),
        complete=True,
    )


def _provenance_record(
    row: dict[str, Any],
    text: str,
    fact: FactAssertion,
    *,
    authority: Authority | None = None,
    root: str,
) -> ProvenanceRecord:
    quote = row["quote"]
    start = quote.index(text)
    return ProvenanceRecord(
        authority=authority,
        root=root,
        eligibility=ELIGIBILITY_PRIMARY,
        fact=fact,
        quote_start=start,
        quote_end=start + len(text),
    )


def provenance_records(
    document: dict[str, Any],
) -> dict[str, tuple[ProvenanceRecord, ...]]:
    rows = {row["sourceId"]: row for row in document["passages"]}
    records: dict[str, tuple[ProvenanceRecord, ...]] = {}
    if "src_synthetic_decree" in rows:
        row = rows["src_synthetic_decree"]
        records[row["passageId"]] = (
            _provenance_record(
                row,
                "MXN 27,000",
                TRUST_CURRENT,
                authority=CONTROLLING,
                root="synthetic-decree-root",
            ),
        )
    if "src_synthetic_prior_table" in rows:
        row = rows["src_synthetic_prior_table"]
        records[row["passageId"]] = (
            _provenance_record(
                row,
                "MXN 21,650",
                TRUST_PRIOR,
                root="synthetic-prior-root-table",
            ),
        )
    if "src_synthetic_prior_notice" in rows:
        row = rows["src_synthetic_prior_notice"]
        records[row["passageId"]] = (
            _provenance_record(
                row,
                "MXN 21,650",
                TRUST_PRIOR,
                root="synthetic-prior-root-notice",
            ),
        )
    for source_id, root in (
        ("src_synthetic_illustration_a", "synthetic-illustration-root-a"),
        ("src_synthetic_illustration_b", "synthetic-illustration-root-b"),
    ):
        if source_id not in rows:
            continue
        row = rows[source_id]
        records[row["passageId"]] = (
            _provenance_record(
                row,
                "US$1,421",
                ILLUSTRATIVE_PERMIT_USD,
                root=root,
            ),
            _provenance_record(
                row,
                "US$500 to US$800",
                ILLUSTRATIVE_ANNUAL_USD,
                root=root,
            ),
        )
    return records


def manifest_expectation(document: dict[str, Any]) -> ManifestExpectation:
    return ManifestExpectation(
        manifest_id=document["id"],
        manifest_hash=document["hash"],
        tenant_id=document["tenantId"],
        site_id=document["siteId"],
        purpose=document["purpose"],
        created_at=document["createdAt"],
        expires_at=document["expiresAt"],
        selected_run_ids=tuple(row["runId"] for row in document["pins"]["research"]),
    )


def provenance_registry(document: dict[str, Any]) -> ProvenanceRegistry:
    return ProvenanceRegistry(
        manifest_hash=document["hash"],
        scope=SCOPE,
        records=provenance_records(document),
        complete=True,
    )


def packet_inputs(
    variant: str = "larger",
    *,
    assignment_id: str,
    revision: str = GUIDE_REVISION,
    facts: tuple[FactAssertion, ...] | None = None,
) -> ReportingPacketInputs:
    """Build provider inputs for one variant without touching the network."""
    if not isinstance(assignment_id, str) or not assignment_id.strip():
        raise ValueError("assignment_id is required")
    document = manifest_document(variant)
    if facts is None:
        facts = (
            CURRENT_COVERAGE_FACTS
            if variant == "already_current"
            else OLD_COVERAGE_FACTS
        )
    request = CommissionRequest(
        scope=SCOPE,
        reader_question=QUESTION,
        topic_identity=TOPIC,
        required_facts=required_facts(),
        coverage=coverage(facts, revision=revision),
        observations=(),
        evidence_snapshot_id=document["id"],
        coverage_snapshot_id=COVERAGE_SNAPSHOT_ID,
        as_of=AS_OF,
    )
    return ReportingPacketInputs(
        assignment_id=assignment_id,
        manifest=document,
        expected=manifest_expectation(document),
        request=request,
        provenance=provenance_registry(document),
    )


# Lower-level alias for callers that prefer the "build_" verb.
build_packet_inputs = packet_inputs


class FeeReplayProvider:
    """Deterministic commissioning provider for one fixture variant."""

    def __init__(self, variant: str = "larger") -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown fee replay variant: {variant!r}")
        self.variant = variant
        self.calls: list[str] = []

    def packet_inputs(self, post: Post) -> ReportingPacketInputs:
        self.calls.append(post.id)
        return packet_inputs(self.variant, assignment_id=post.id)


class FeeReplayWriter(OpenAIWriter):
    """Real writer parsing over a deterministic offline article completion."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__()
        self.payload = copy.deepcopy(payload)
        self.calls: list[str] = []
        self.user_prompts: list[str] = []

    def _call(self, system: str, user: str) -> dict[str, Any]:
        self.user_prompts.append(user)
        return copy.deepcopy(self.payload)

    def write(self, *, brief, voice, locale, sources, **kwargs):
        self.calls.append(locale)
        return super().write(
            brief=brief,
            voice=voice,
            locale=locale,
            sources=sources,
            **kwargs,
        )


class FeeReplayAdapter:
    """Call-recording adapter double; held drafts must never reach it."""

    id = "counting"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "available": True, "writes": "test"}

    def publish(self, *, post, artifact, destination):
        self.calls.append(artifact.locale)
        return receipt(
            post=post,
            artifact=artifact,
            adapter=self.id,
            external_id=f"synthetic-{artifact.locale}-{post.id}",
            url=f"https://{DOMAIN}/{artifact.locale}",
            verified=True,
        )


def replay_brief(
    *,
    manifest_hash: str,
    question: str = QUESTION,
    topic_identity_pin: str | None = TOPIC,
) -> Brief:
    data = {
        "tenant": TENANT,
        "destination": {
            "adapter": "counting",
            "site_id": SITE,
            "domain": DOMAIN,
        },
        "mode": "brief",
        "format": "article",
        "deliverable": "article",
        "locales": ["en"],
        "business": {
            "name": "SYNTHETIC FEE REGRESSION FIXTURE - NOT A REAL BUSINESS",
            "domain": DOMAIN,
            "audience": "offline regression tests",
            "topics": ["synthetic trust permit fee regression"],
            "services": ["synthetic fixture data only"],
            "location": "SYNTHETIC LOCATION - NOT A REAL PLACE",
            "locale": "en",
        },
        "topic": {
            "question": question,
            "angle": ANGLE,
            "primary_keyword": "synthetic trust permit fee regression",
            "cluster": "synthetic-fee-regression",
        },
        "voice": "default",
        "evidence": {"manifest_hash": manifest_hash, "min_sources": 1},
        "target": {"mode": "auto"},
        "policy": {
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
        "metadata": (
            {"topic_identity": topic_identity_pin, "fixture": "synthetic-fee-regression/1"}
            if topic_identity_pin is not None
            else {"fixture": "synthetic-fee-regression/1"}
        ),
        "idempotency_key": f"synthetic-fee-regression-{uuid.uuid4().hex[:8]}",
    }
    return Brief.model_validate(data)


@dataclass
class FeeReplayResult:
    """Everything a caller needs to inspect or hand to the quality ledger."""

    variant: str
    post: Post
    store: Store
    db_path: str
    settings: Settings
    provider_calls: list[str] = field(default_factory=list)
    writer_calls: list[str] = field(default_factory=list)
    adapter_calls: list[str] = field(default_factory=list)
    points: list[dict[str, str]] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)
    manifest_hash: str = ""
    result: Post | None = None
    article_variant: str = ""

    @property
    def artifact(self):
        return self.post.artifacts.get("en")

    @property
    def call_counts(self) -> dict[str, int]:
        return {
            "provider": len(self.provider_calls),
            "writer": len(self.writer_calls),
            "adapter": len(self.adapter_calls),
        }

    @property
    def calls(self) -> dict[str, int]:
        return self.call_counts

    @property
    def required_points(self) -> list[dict[str, str]]:
        return copy.deepcopy(self.points)

    def as_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "post": self.post,
            "store": self.store,
            "provider_calls": list(self.provider_calls),
            "writer_calls": list(self.writer_calls),
            "adapter_calls": list(self.adapter_calls),
            "call_counts": self.call_counts,
            "points": self.required_points,
            "manifest": copy.deepcopy(self.manifest),
            "manifest_hash": self.manifest_hash,
            "result": self.result,
        }


def run_fee_replay(
    tmp_path: str | Path,
    *,
    variant: str = "larger",
) -> FeeReplayResult:
    """Run one synthetic fixture variant through the real Orchestrator.

    ``tmp_path`` is a directory for the isolated SQLite database and artifact
    paths. The returned Store stays open so a caller can assess the held draft
    or inspect persisted rows; close it when finished. The writer/adapter/
    provider doubles record every call in the result.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown fee replay variant: {variant!r}")
    base = Path(tmp_path)
    base.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        db_path=str(base / "fee_replay.db"),
        artifact_dir=str(base / "artifacts"),
        voice_dir=str(TEST_ROOT.parent / "voices"),
        candidate_file=str(base / "candidates.json"),
        prompt_dir=str(base / "prompts"),
        writer="fake",
        adapters={"counting"},
        allow_anon=False,
        tokens={},
    )
    settings.ensure_dirs()
    store = Store(settings.db_path)
    try:
        registry = Registry(artifact_dir=settings.artifact_dir, enabled={"counting"})
        adapter = FeeReplayAdapter()
        registry._adapters["counting"] = adapter  # type: ignore[attr-defined]
        article_variant = variant if variant in {"larger", "smaller"} else "larger"
        writer = FeeReplayWriter(article_payload(article_variant))
        provider = FeeReplayProvider(variant)
        document = manifest_document(variant)
        brief = replay_brief(manifest_hash=document["hash"])
        post = Post(
            id=f"post_fee_replay_{uuid.uuid4().hex[:12]}",
            tenant=TENANT,
            state=PostState.QUEUED,
            brief=brief,
        )
        store.create_post(post, idempotency_key=brief.idempotency_key)
        store.enqueue(f"job_{uuid.uuid4().hex[:8]}", post.id)
        orchestrator = Orchestrator(
            store=store,
            settings=settings,
            writer=writer,
            adapters=registry,
            commissioning_provider=provider,
        )
        result = orchestrator.run(post.id)
        stored = store.get_post(post.id)
        if stored is None:
            raise AssertionError("fee replay post was not persisted")
        return FeeReplayResult(
            variant=variant,
            post=stored,
            store=store,
            db_path=settings.db_path,
            settings=settings,
            provider_calls=provider.calls,
            writer_calls=writer.calls,
            adapter_calls=adapter.calls,
            points=point_definitions(),
            manifest=document,
            manifest_hash=document["hash"],
            result=result,
            article_variant=variant if variant in {"larger", "smaller"} else "",
        )
    except Exception:
        store.close()
        raise


__all__ = [
    "ARTICLES_FIXTURE",
    "AS_OF",
    "CONTROLLING",
    "COVERAGE_SNAPSHOT_ID",
    "CURRENT_COVERAGE_FACTS",
    "DOMAIN",
    "EXPECTED_PASSAGE_IDS",
    "EXPECTED_SOURCE_IDS",
    "FeeReplayAdapter",
    "FeeReplayProvider",
    "FeeReplayResult",
    "FeeReplayWriter",
    "FIXTURE_DIR",
    "GUIDE_ID",
    "GUIDE_REVISION",
    "ILLUSTRATIVE_ANNUAL_USD",
    "ILLUSTRATIVE_PERMIT_USD",
    "MANIFEST",
    "MANIFEST_PATH",
    "ARTICLES_PATH",
    "OLD_COVERAGE_FACTS",
    "PASSAGE_ID_BY_SOURCE",
    "QUESTION",
    "SCOPE",
    "SITE",
    "TENANT",
    "TOPIC",
    "TRUST_CURRENT",
    "TRUST_OLD",
    "TRUST_PRIOR",
    "VARIANTS",
    "article_payload",
    "build_packet_inputs",
    "coverage",
    "manifest_document",
    "manifest_expectation",
    "packet_inputs",
    "point_definitions",
    "provenance_records",
    "provenance_registry",
    "replay_brief",
    "required_facts",
    "run_fee_replay",
]
