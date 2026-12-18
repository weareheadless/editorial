"""Offline Q3 integration: trusted commissioning provider into Orchestrator.run.

Uses the real provider-serialized fee ``manifest/1`` fixtures: the guide fixture
stays draft-only and the provider-valid article-purpose fixture proves the
article path through the real typed writer. A real SQLite Store (including
reopen) and deterministic doubles keep this offline; no network, paid model or
live destination is called.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import pytest

from editorial import deliverables
from editorial import orchestrator as orchestrator_module
from editorial import state
from editorial.adapters.base import receipt
from editorial.models import Artifact, PostState
from editorial.orchestrator import Orchestrator
from editorial.quality_surfaces import inventory_artifact
from editorial.providers.commission import (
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
    build_bounded_analysis,
    hash_manifest,
)
from editorial.providers.writer import FakeWriter
from editorial.store import Store

from .conftest import make_brief, new_post

FIXTURE_PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "reporting_packet"
    / "fee_manifest.json"
)
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
FIXTURE_HASH = "sha256:9977a60c9e573ab3938f05422cd1a4dfc21f973a4bf594ce649f713f26e092d1"
ARTICLE_FIXTURE_PATH = FIXTURE_PATH.with_name("fee_article_manifest.json")
ARTICLE_FIXTURE = json.loads(ARTICLE_FIXTURE_PATH.read_text(encoding="utf-8"))
ARTICLE_FIXTURE_HASH = (
    "sha256:010a9f8829f063ca49ff79619bd6f905af7228a11f9d04609f787dd0a83dc205"
)
TENANT = "fee-desk-demo"
SITE = "fees.example.test"
SCOPE = Scope(tenant=TENANT, site=SITE)
TOPIC = "trust-fees:mx-qroo:2027"
GUIDE_ID = "guide_trust_fees"
GUIDE_REVISION = "r7"
COVERAGE_SNAPSHOT_ID = "cov_snapshot_1"
CONTROLLING = Authority("mx-qroo", "enacted-fee-schedule-2027-01-01")
AS_OF = datetime(2026, 12, 17, 13, 0, tzinfo=timezone.utc)

TRUST_CURRENT = FactAssertion(
    "trust_permit_fee", "MXN 27,000", "mx-qroo", "from 2027-01-01"
)
FILING_CURRENT = FactAssertion(
    "filing_fee", "MXN 13,000", "mx-qroo", "from 2027-01-01"
)
TRUST_OLD = FactAssertion(
    "trust_permit_fee", "MXN 21,650", "mx-qroo", "2026 schedule"
)
FILING_OLD = FactAssertion(
    "filing_fee", "MXN 10,000", "mx-qroo", "2026 schedule"
)
OLD_FACTS = (TRUST_OLD, FILING_OLD)
CURRENT_FACTS = (TRUST_CURRENT, FILING_CURRENT)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    def deny(*_args, **_kwargs):
        raise AssertionError("network is disabled in commissioning tests")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


class Killed(BaseException):
    """A process death, not a handled failure."""


class CountingWriter(FakeWriter):
    def __init__(
        self,
        *,
        kill: bool = False,
        return_locale: str | None = None,
        source_transform=None,
        mutate_sources: bool = False,
    ):
        self.calls: list[str] = []
        self.briefs = []
        self.kill = kill
        self.return_locale = return_locale
        self.source_transform = source_transform
        self.mutate_sources = mutate_sources

    def write(self, *, brief, voice, locale, sources, **kwargs):
        self.calls.append(locale)
        self.briefs.append(brief)
        if self.kill:
            self.kill = False
            raise Killed()
        output_sources = list(sources)
        if self.source_transform is not None:
            output_sources = list(self.source_transform(list(sources)))
        body = "## Reporting\n\n" + " ".join(
            source.passages[0] for source in sources if source.passages
        ) + " The update restates the pinned reporting without adding a new claim."
        artifact = Artifact(
            locale=self.return_locale or locale,
            title=f"{brief.topic.question[:80]}",
            dek=brief.topic.angle[:300],
            slug="trust-permit-fee-update",
            body_markdown=body,
            excerpt=brief.topic.angle[:300],
            meta_title=brief.topic.question[:120],
            meta_description=brief.topic.angle[:240],
            primary_keyword=brief.topic.primary_keyword,
            sources=output_sources,
            claims=[],
        )
        if self.mutate_sources:
            output_sources[0].id = "src_mutated_in_place"
            output_sources[0].passages.append("mutated passage")
            artifact.sources = output_sources
        return artifact


class CountingAdapter:
    id = "counting"

    def __init__(self):
        self.calls: list[str] = []

    def describe(self):
        return {"id": self.id, "available": True, "writes": "test"}

    def publish(self, *, post, artifact, destination):
        self.calls.append(artifact.locale)
        return receipt(
            post=post,
            artifact=artifact,
            adapter=self.id,
            external_id=f"{artifact.locale}-external",
            url=f"https://example.test/{artifact.locale}",
            verified=True,
        )


def passage_by_source(document: dict) -> dict[str, dict]:
    return {row["sourceId"]: row for row in document["passages"]}


def record_for(
    row: dict,
    text: str,
    fact: FactAssertion,
    *,
    authority: Authority | None = None,
    root: str = "root",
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


def records_for(
    document: dict, *, root_suffix: str = ""
) -> dict[str, tuple[ProvenanceRecord, ...]]:
    rows = passage_by_source(document)
    records: dict[str, tuple[ProvenanceRecord, ...]] = {}
    if "src_gazette" in rows:
        records[rows["src_gazette"]["passageId"]] = (
            record_for(
                rows["src_gazette"],
                "MXN 27,000",
                TRUST_CURRENT,
                authority=CONTROLLING,
                root="gazette-root" + root_suffix,
            ),
        )
    if "src_sre" in rows:
        records[rows["src_sre"]["passageId"]] = (
            record_for(
                rows["src_sre"],
                "MXN 13,000",
                FILING_CURRENT,
                root="sre-root" + root_suffix,
            ),
        )
    if "src_finance" in rows:
        records[rows["src_finance"]["passageId"]] = (
            record_for(
                rows["src_finance"],
                "MXN 13,000",
                FILING_CURRENT,
                root="finance-root" + root_suffix,
            ),
        )
    return records


def coverage(facts: tuple[FactAssertion, ...], *, revision: str = GUIDE_REVISION):
    return CoverageSnapshot(
        snapshot_id=COVERAGE_SNAPSHOT_ID,
        revision="cov_rev_7",
        scope=SCOPE,
        items=(
            CoverageItem(
                canonical_id=GUIDE_ID,
                revision=revision,
                topic_identity=TOPIC,
                facts=facts,
                aliases=("Trust fees: what buyers pay", "Tarifas del fideicomiso"),
                locales=("en",),
                adapters=("counting",),
            ),
        ),
        complete=True,
    )


def required_facts() -> tuple[RequiredFact, ...]:
    return (
        RequiredFact(
            "trust_permit_fee",
            "external",
            scope="mx-qroo",
            controlling_authority=CONTROLLING,
        ),
        RequiredFact("filing_fee", "external", scope="mx-qroo"),
    )


def packet_inputs(
    document: dict,
    *,
    assignment_id: str,
    facts: tuple[FactAssertion, ...] = OLD_FACTS,
    revision: str = GUIDE_REVISION,
    as_of: datetime = AS_OF,
    root_suffix: str = "",
) -> ReportingPacketInputs:
    expected = ManifestExpectation(
        manifest_id=document["id"],
        manifest_hash=document["hash"],
        tenant_id=document["tenantId"],
        site_id=document["siteId"],
        purpose=document["purpose"],
        created_at=document["createdAt"],
        expires_at=document["expiresAt"],
        selected_run_ids=tuple(
            row["runId"] for row in document["pins"]["research"]
        ),
    )
    request = CommissionRequest(
        scope=SCOPE,
        reader_question="Which trust permit fees change on 1 January 2027?",
        topic_identity=TOPIC,
        required_facts=required_facts(),
        coverage=coverage(facts, revision=revision),
        observations=(),
        evidence_snapshot_id=document["id"],
        coverage_snapshot_id=COVERAGE_SNAPSHOT_ID,
        as_of=as_of,
    )
    provenance = ProvenanceRegistry(
        manifest_hash=document["hash"],
        scope=SCOPE,
        records=records_for(document, root_suffix=root_suffix),
        complete=True,
    )
    return ReportingPacketInputs(
        assignment_id=assignment_id,
        manifest=document,
        expected=expected,
        request=request,
        provenance=provenance,
    )


class FeeProvider:
    def __init__(self, builder=None):
        self.builder = builder
        self.calls: list[str] = []

    def packet_inputs(self, post):
        self.calls.append(post.id)
        if self.builder is not None:
            return self.builder(post)
        return packet_inputs(copy.deepcopy(FIXTURE), assignment_id=post.id)

    @classmethod
    def fixed(cls, document: dict | None = None, **overrides):
        doc = copy.deepcopy(FIXTURE) if document is None else document

        def build(post):
            return packet_inputs(
                copy.deepcopy(doc), assignment_id=post.id, **overrides
            )

        return cls(build)


def article_manifest() -> dict:
    """Provider-valid article-purpose fee manifest fixture copy.

    Derived from the provider-serialized fee manifest with assignment/run
    purpose ``article`` and rehashed with the provider canonical rule.
    """
    return copy.deepcopy(ARTICLE_FIXTURE)


def missing_primary_document() -> dict:
    document = copy.deepcopy(FIXTURE)
    document["passages"] = [
        row for row in document["passages"] if row["sourceId"] != "src_gazette"
    ]
    document["hash"] = hash_manifest(document)
    return document


def brief(
    *,
    manifest_hash: str = FIXTURE_HASH,
    deliverable: str = "guide",
    question: str = "Which trust permit fees change on 1 January 2027?",
    topic_identity_pin: str | None = TOPIC,
    **overrides,
):
    data = {
        "tenant": TENANT,
        "destination": {
            "adapter": "counting",
            "site_id": SITE,
            "domain": "fees.example.test",
        },
        "deliverable": deliverable,
        "target": {"mode": "auto"},
        "metadata": (
            {"topic_identity": topic_identity_pin}
            if topic_identity_pin is not None
            else {}
        ),
        "topic": {
            "question": question,
            "angle": "The guide needs the current decree and two independent notices.",
            "primary_keyword": "trust permit fee 2027",
            "cluster": "trust-fees",
        },
        "evidence": {"manifest_hash": manifest_hash, "min_sources": 1},
        "policy": {
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    }
    data.update(overrides)
    return make_brief(**data)


def article_brief(**overrides):
    return brief(
        manifest_hash=ARTICLE_FIXTURE_HASH,
        deliverable="article",
        **overrides,
    )


def pipeline(
    settings,
    store,
    registry,
    *,
    provider=None,
    writer=None,
    adapter=None,
    candidate_source=None,
    translator=None,
):
    if adapter is not None:
        registry._adapters["counting"] = adapter
    return Orchestrator(
        store=store,
        settings=settings,
        writer=writer or CountingWriter(),
        adapters=registry,
        commissioning_provider=provider,
        candidate_source=candidate_source,
        translator=translator,
    )


def commission_events(store: Store, post_id: str) -> list[dict]:
    return [
        event["data"]
        for event in store.events(post_id)
        if event["type"] == "commission.decided"
        and event["data"].get("schema") == "commission/1"
    ]


def no_fallback(monkeypatch):
    def deny(*_args, **_kwargs):
        raise AssertionError("legacy adapter-only decide or research path was used")

    monkeypatch.setattr(orchestrator_module, "decide", deny)
    monkeypatch.setattr(orchestrator_module.research_provider, "gather", deny)


def test_update_writes_once_holds_for_review_and_survives_sqlite_reopen(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    adapter = CountingAdapter()
    writer = CountingWriter()
    provider = FeeProvider.fixed()
    post = new_post(store, brief())

    result = pipeline(
        settings,
        store,
        registry,
        provider=provider,
        writer=writer,
        adapter=adapter,
    ).run(post.id)

    assert provider.calls == [post.id]
    assert writer.calls == ["en"]
    assert adapter.calls == []
    assert result.state == PostState.HELD
    assert result.outcome == "held"
    assert result.artifacts["en"].status == "held"
    assert result.refusal["decision"] == "hold"
    assert result.refusal["reason"] == "commission_review_required"
    assert result.refusal["retryable"] is False
    assert result.approval == {}
    assert result.receipts == []
    assert result.artifacts["en"].coverage.disposition == "update_existing"
    assert result.artifacts["en"].coverage.existing_post_id == GUIDE_ID
    commission = result.artifacts["en"].editorial["commission"]
    assert commission["disposition"] == "update_existing"
    assert commission["target"] == {
        "canonical_id": GUIDE_ID,
        "revision": GUIDE_REVISION,
    }
    assert commission["review"] == "pending_independent_review"
    assert [source.id for source in result.sources] == [
        "src_finance",
        "src_gazette",
        "src_sre",
    ]
    assert result.evidence_source["hash"] == FIXTURE_HASH
    assert result.evidence_source["id"] == FIXTURE["id"]
    assert result.evidence_source["purpose"] == "guide"
    assert not any(
        event["type"] in {"artifact.verified", "published", "approved"}
        for event in store.events(post.id)
    )
    events = commission_events(store, post.id)
    assert len(events) == 1
    event = events[0]
    assert event["disposition"] == "update_existing"
    assert event["reason"] == "update_existing_fact_differs"
    assert event["target"] == {
        "canonical_id": GUIDE_ID,
        "revision": GUIDE_REVISION,
    }
    assert event["target_id"] == GUIDE_ID
    assert event["target_revision"] == GUIDE_REVISION
    assert event["packet_digest"].startswith("sha256:")
    assert event["input_digest"].startswith("sha256:")
    assert event["assignment_id"] == post.id
    safe_event = json.dumps(event)
    assert result.artifacts["en"].body_markdown not in safe_event
    assert "Official notice:" not in safe_event

    # Reopen the actual SQLite file and prove the held draft, safe decision and
    # retained selected excerpts survived without another writer/provider call.
    store.close()
    reopened = Store(settings.db_path)
    try:
        loaded = reopened.get_post(post.id)
        assert loaded is not None
        assert loaded.state == PostState.HELD
        assert loaded.artifacts["en"].status == "held"
        assert loaded.artifacts["en"].editorial["commission"]["target"] == {
            "canonical_id": GUIDE_ID,
            "revision": GUIDE_REVISION,
        }
        assert commission_events(reopened, post.id)[0]["packet_digest"] == event[
            "packet_digest"
        ]
        assert reopened.check_retained_evidence(list(loaded.sources)) == []
        assert reopened.check_retained_evidence(list(loaded.artifacts["en"].sources)) == []
        reopened.rehydrate(loaded.artifacts["en"])
        assert loaded.artifacts["en"].sources[1].passage_ids == [
            passage_by_source(FIXTURE)["src_gazette"]["passageId"]
        ]
    finally:
        reopened.close()


def test_skip_is_terminal_nonretryable_and_makes_zero_paid_or_adapter_calls(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    adapter = CountingAdapter()
    writer = CountingWriter()
    provider = FeeProvider.fixed(facts=CURRENT_FACTS)
    post = new_post(store, brief())
    pipe = pipeline(
        settings,
        store,
        registry,
        provider=provider,
        writer=writer,
        adapter=adapter,
    )

    result = pipe.run(post.id)

    assert provider.calls == [post.id]
    assert writer.calls == []
    assert adapter.calls == []
    assert result.state == PostState.HELD
    assert result.artifacts == {}
    assert result.sources == []
    assert result.refusal["decision"] == "skip"
    assert result.refusal["reason"] == "skip_coverage_current"
    assert result.refusal["retryable"] is False
    assert result.refusal["terminal"] is True
    events = commission_events(store, post.id)
    assert len(events) == 1
    assert events[0]["disposition"] == "skip"
    assert events[0]["reason"] == "skip_coverage_current"
    assert events[0]["target"] is None
    assert events[0]["terminal"] is True
    with pytest.raises(state.TransitionError):
        pipe.retry(post.id)


def test_missing_primary_is_separately_observable_needs_reporting_without_writer(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    adapter = CountingAdapter()
    writer = CountingWriter()
    document = missing_primary_document()
    provider = FeeProvider.fixed(document)
    post = new_post(store, brief(manifest_hash=document["hash"]))

    result = pipeline(
        settings,
        store,
        registry,
        provider=provider,
        writer=writer,
        adapter=adapter,
    ).run(post.id)

    assert writer.calls == []
    assert adapter.calls == []
    assert result.state == PostState.HELD
    assert result.artifacts == {}
    assert result.refusal["decision"] == "needs_reporting"
    assert result.refusal["decision"] != "skip"
    assert result.refusal["reason"] == "missing_reporting"
    assert "fact:trust_permit_fee" in result.refusal["missing_refs"]
    assert result.refusal["retryable"] is False
    assert result.refusal["terminal"] is True
    event = commission_events(store, post.id)[0]
    assert event["disposition"] == "needs_reporting"
    assert event["reason"] == "missing_reporting"
    assert event["missing_refs"] == ["fact:trust_permit_fee"]
    assert event["target"] is None
    with pytest.raises(state.TransitionError):
        pipeline(
            settings,
            store,
            registry,
            provider=provider,
            writer=writer,
            adapter=adapter,
        ).retry(post.id)


def test_stale_pin_or_expired_manifest_holds_before_writer(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    adapter = CountingAdapter()
    writer = CountingWriter()

    # A quote mutated under the old hash cannot reuse the old pin.
    mutated = copy.deepcopy(FIXTURE)
    mutated["passages"][0]["quote"] += " Extra."
    post = new_post(store, brief())
    result = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider.fixed(mutated),
        writer=writer,
        adapter=adapter,
    ).run(post.id)
    assert writer.calls == []
    assert adapter.calls == []
    assert result.state == PostState.HELD
    assert result.artifacts == {}
    assert result.refusal["reason"] == "manifest_hash_mismatch"
    assert commission_events(store, post.id) == []

    # Expired assessment time is an explicit hold, not a stale policy decision.
    expired_provider = FeeProvider.fixed(
        as_of=datetime(2027, 1, 17, 0, 0, tzinfo=timezone.utc)
    )
    expired_post = new_post(store, brief())
    expired = pipeline(
        settings,
        store,
        registry,
        provider=expired_provider,
        writer=writer,
        adapter=adapter,
    ).run(expired_post.id)
    assert writer.calls == []
    assert adapter.calls == []
    assert expired.state == PostState.HELD
    assert expired.artifacts == {}
    assert expired.refusal["reason"] == "manifest_expired"
    assert commission_events(store, expired_post.id) == []


def test_bounded_analysis_overflow_holds_before_writer_and_no_draft_decisions_stay_independent(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    companion_digest = "sha256:" + "b" * 64

    def analysis_overflow(raw):
        return build_bounded_analysis(
            tenant_id=TENANT,
            site_id=SITE,
            manifest_hash=raw.manifest["hash"],
            evidence_snapshot_id=raw.expected.manifest_id,
            companion_digest=companion_digest,
            counterevidence=(
                "COUNTER_START_" + "x" * 500 + " NEGATION_AT_END_NOT_PARTIAL",
            ),
            unresolved_questions=tuple(
                f"QUESTION_{index}_" + "q" * 400 for index in range(6)
            ),
            unresolved_conflicts=tuple(
                f"CONFLICT_{index}_" + "c" * 300 for index in range(4)
            ),
        )

    def with_overflow(raw):
        analysis = analysis_overflow(raw)
        assert analysis.overflow_fields == (
            "counterevidence",
            "unresolved_conflicts",
            "unresolved_questions",
        )
        assert analysis.counterevidence == ()
        assert analysis.unresolved_questions == ()
        assert analysis.unresolved_conflicts == ()
        return dataclasses.replace(
            raw, companion_digest=companion_digest, analysis=analysis
        )

    # Actionable commission holds before writer with explicit reason.
    actionable_writer = CountingWriter()
    actionable_adapter = CountingAdapter()
    actionable_post = new_post(store, brief())
    actionable = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider(
            lambda post: with_overflow(
                packet_inputs(copy.deepcopy(FIXTURE), assignment_id=post.id)
            )
        ),
        writer=actionable_writer,
        adapter=actionable_adapter,
    ).run(actionable_post.id)
    assert actionable_writer.calls == []
    assert actionable_adapter.calls == []
    assert actionable.state == PostState.HELD
    assert actionable.artifacts == {}
    assert actionable.refusal["decision"] == "hold"
    assert actionable.refusal["reason"] == "bounded_analysis_overflow"
    assert actionable.refusal["missing_refs"] == [
        "analysis.counterevidence",
        "analysis.unresolved_conflicts",
        "analysis.unresolved_questions",
    ]

    # A real terminal skip decision stays a skip and ignores analysis overflow.
    skip_writer = CountingWriter()
    skip_post = new_post(store, brief())
    skipped = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider(
            lambda post: with_overflow(
                packet_inputs(
                    copy.deepcopy(FIXTURE),
                    assignment_id=post.id,
                    facts=CURRENT_FACTS,
                )
            )
        ),
        writer=skip_writer,
    ).run(skip_post.id)
    assert skip_writer.calls == []
    assert skipped.state == PostState.HELD
    assert skipped.artifacts == {}
    assert skipped.refusal["decision"] == "skip"
    assert skipped.refusal["reason"] == "skip_coverage_current"

    # A real terminal needs_reporting decision stays needs_reporting too.
    needs_writer = CountingWriter()
    document = missing_primary_document()
    needs_post = new_post(store, brief(manifest_hash=document["hash"]))
    needs = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider(
            lambda post: with_overflow(
                packet_inputs(
                    copy.deepcopy(document),
                    assignment_id=post.id,
                )
            )
        ),
        writer=needs_writer,
    ).run(needs_post.id)
    assert needs_writer.calls == []
    assert needs.state == PostState.HELD
    assert needs.artifacts == {}
    assert needs.refusal["decision"] == "needs_reporting"
    assert needs.refusal["reason"] == "missing_reporting"


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [        (
            lambda raw: dataclasses.replace(raw, assignment_id="post_other"),
            "assignment_mismatch",
        ),
        (
            lambda raw: dataclasses.replace(
                raw,
                expected=dataclasses.replace(
                    raw.expected, tenant_id="other-fee-desk"
                ),
            ),
            "cross_tenant_input",
        ),
        (
            lambda raw: dataclasses.replace(
                raw,
                request=dataclasses.replace(
                    raw.request, scope=Scope(tenant=TENANT, site="other.test")
                ),
            ),
            "scope_mismatch",
        ),
        (
            lambda raw: dataclasses.replace(
                raw,
                expected=dataclasses.replace(
                    raw.expected, manifest_id="m_other"
                ),
            ),
            "manifest_identity_mismatch",
        ),
        (
            lambda raw: dataclasses.replace(
                raw,
                expected=dataclasses.replace(
                    raw.expected, purpose="article"
                ),
            ),
            "manifest_identity_mismatch",
        ),
    ],
)
def test_post_tenant_manifest_identity_purpose_and_assignment_are_checked(
    settings, store, registry, monkeypatch, mutate, reason
):
    no_fallback(monkeypatch)
    adapter = CountingAdapter()
    writer = CountingWriter()

    def build(post):
        return mutate(packet_inputs(copy.deepcopy(FIXTURE), assignment_id=post.id))

    post = new_post(store, brief())
    result = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider(build),
        writer=writer,
        adapter=adapter,
    ).run(post.id)

    assert writer.calls == []
    assert adapter.calls == []
    assert result.state == PostState.HELD
    assert result.artifacts == {}
    assert result.refusal["reason"] == reason
    assert commission_events(store, post.id) == []


def test_article_commission_real_writer_prompt_and_typed_deliverable(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    from editorial.providers.writer import OpenAIWriter

    assert (
        ARTICLE_FIXTURE["hash"]
        == ARTICLE_FIXTURE_HASH
        == hash_manifest(ARTICLE_FIXTURE)
    )
    assert ARTICLE_FIXTURE["purpose"] == "article"
    assert article_manifest()["id"] == "m_fee_2027_article_0001"
    writer = OpenAIWriter()
    captured: list[str] = []
    payload = {
        "title": "Trust permit fees rise for 2027 filings",
        "slug": "trust-permit-fees-2027",
        "dek": "The decree sets the trust permit fee at MXN 27,000 and the filing fee at MXN 13,000 from 1 January 2027.",
        "excerpt": "The decree sets the trust permit fee at MXN 27,000 and the filing fee at MXN 13,000 from 1 January 2027.",
        "body_markdown": (
            "## What changes from 1 January 2027\n\n"
            "From 1 January 2027 the trust permit fee is MXN 27,000 per act, according to the pinned decree. "
            "The filing fee rises to MXN 13,000 from 2027, according to two independent notices.\n\n"
            "## What the existing page must say\n\n"
            "The update replaces the prior amounts with those pinned figures and adds no unsupported conclusion."
        ),
        "meta_title": "Trust permit fees for 2027",
        "meta_description": "The trust permit fee is MXN 27,000 and the filing fee is MXN 13,000 from 2027.",
        "claims": [
            {
                "text": "The trust permit fee is MXN 27,000 per act from 1 January 2027.",
                "quote": "From 1 January 2027 the trust permit fee is MXN 27,000 per act.",
                "source_id": "src_gazette",
            },
            {
                "text": "The filing fee rises to MXN 13,000 from 2027.",
                "quote": "The filing fee rises to MXN 13,000 from 2027.",
                "source_id": "src_sre",
            },
        ],
    }

    def fake_call(system: str, user: str):
        captured.append(user)
        return payload

    writer._call = fake_call  # type: ignore[assignment]
    post = new_post(store, article_brief())
    result = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider.fixed(article_manifest()),
        writer=writer,
        adapter=CountingAdapter(),
    ).run(post.id)

    assert len(captured) == 1
    prompt = captured[0]
    assert "Trusted assignment context:" in prompt
    assert "assigned_question: Which trust permit fees change on 1 January 2027?" in prompt
    assert f"target_id: {GUIDE_ID}" in prompt
    assert f"target_revision: {GUIDE_REVISION}" in prompt
    assert f"topic_identity: {TOPIC}" in prompt
    assert result.state == PostState.HELD
    assert result.outcome == "held"
    artifact = result.artifacts["en"]
    assert artifact.status == "held"
    assert artifact.deliverable == "article"
    assert artifact.locale == "en"
    assert artifact.role == "original"
    assert artifact.parent_hash == ""
    assert artifact.document["kind"] == "article"
    deliverables.validate("article", artifact.document)
    inventory = inventory_artifact(artifact)
    assert inventory["coverage"]["valid"] is True
    assert inventory["coverage"]["complete"] is True
    assert all(source.sha256.startswith("sha256:") for source in artifact.sources)
    assert all(
        source.excerpt_digest.startswith("excerpt/1:sha256:")
        for source in artifact.sources
    )
    assert artifact.editorial["commission"]["target"] == {
        "canonical_id": GUIDE_ID,
        "revision": GUIDE_REVISION,
    }
    assert artifact.editorial["commission"]["packet_digest"].startswith("sha256:")
    assert result.evidence_source["purpose"] == "article"


def test_wrong_question_topic_purpose_locales_and_explicit_target_conflicts(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)

    def run(doc=None, **brief_overrides):
        writer = CountingWriter()
        adapter = CountingAdapter()
        provider = FeeProvider.fixed(doc) if doc is not None else FeeProvider.fixed()
        post = new_post(store, brief(**brief_overrides))
        result = pipeline(
            settings,
            store,
            registry,
            provider=provider,
            writer=writer,
            adapter=adapter,
        ).run(post.id)
        assert writer.calls == []
        assert adapter.calls == []
        assert result.state == PostState.HELD
        assert result.artifacts == {}
        return result, provider

    question = run(question="What is the weather tomorrow?")
    assert question[0].refusal["reason"] == "assignment_mismatch"
    assert len(question[1].calls) == 1

    topic = run(topic_identity_pin="other-topic")
    assert topic[0].refusal["reason"] == "assignment_mismatch"
    assert len(topic[1].calls) == 1

    locales = run(locales=["en", "es"])
    assert locales[0].refusal["reason"] == "unsupported_locale_set"
    assert locales[1].calls == []

    deliverable = run(deliverable="newsletter_edition")
    assert deliverable[0].refusal["reason"] == "unsupported_deliverable"
    assert deliverable[1].calls == []

    wrong_purpose = copy.deepcopy(FIXTURE)
    wrong_purpose["purpose"] = "article"
    wrong_purpose["hash"] = hash_manifest(wrong_purpose)
    purpose = run(wrong_purpose, manifest_hash=wrong_purpose["hash"])
    assert purpose[0].refusal["reason"] == "manifest_identity_mismatch"

    explicit_new = run(target={"mode": "new"})
    assert explicit_new[0].refusal["reason"] == "target_conflict"
    explicit_other = run(
        target={
            "mode": "update",
            "external_id": "guide_other",
            "url": "https://fees.example.test/other",
        }
    )
    assert explicit_other[0].refusal["reason"] == "target_conflict"

    def request_conflict(post):
        raw = packet_inputs(copy.deepcopy(FIXTURE), assignment_id=post.id)
        return dataclasses.replace(
            raw,
            request=dataclasses.replace(
                raw.request, explicit_target_canonical_id="guide_other"
            ),
        )

    conflict_writer = CountingWriter()
    conflict_post = new_post(
        store,
        brief(
            target={
                "mode": "update",
                "external_id": GUIDE_ID,
                "url": "https://fees.example.test/trust-fees",
            }
        ),
    )
    conflict = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider(request_conflict),
        writer=conflict_writer,
        adapter=CountingAdapter(),
    ).run(conflict_post.id)
    assert conflict_writer.calls == []
    assert conflict.state == PostState.HELD
    assert conflict.refusal["reason"] == "target_conflict"


def test_writer_result_identity_is_validated_and_unbound_drafts_rejected(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    from editorial.providers.reporting_packet import build_reporting_packet

    wrong_locale_writer = CountingWriter(return_locale="es")
    wrong_locale_post = new_post(store, brief())
    wrong_locale = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider.fixed(),
        writer=wrong_locale_writer,
        adapter=CountingAdapter(),
    ).run(wrong_locale_post.id)
    assert wrong_locale_writer.calls == ["en"]
    assert wrong_locale.state == PostState.HELD
    assert wrong_locale.artifacts == {}
    assert wrong_locale.refusal["reason"] == "writer_locale_mismatch"

    changed_source_writer = CountingWriter(source_transform=lambda rows: rows[:1])
    changed_source_post = new_post(store, brief())
    changed_source = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider.fixed(),
        writer=changed_source_writer,
        adapter=CountingAdapter(),
    ).run(changed_source_post.id)
    assert changed_source_writer.calls == ["en"]
    assert changed_source.state == PostState.HELD
    assert changed_source.artifacts == {}
    assert changed_source.refusal["reason"] == "writer_source_mismatch"

    # A pre-existing draft not bound to this commission is never adopted.
    unbound_post = new_post(store, brief())
    raw = packet_inputs(copy.deepcopy(FIXTURE), assignment_id=unbound_post.id)
    packet = build_reporting_packet(
        raw.manifest,
        expected=raw.expected,
        request=raw.request,
        provenance=raw.provenance,
    )
    unbound_post.state = PostState.DRAFTING
    unbound_post.sources = [
        source.model_copy(update={"text": ""}) for source in packet.sources
    ]
    store.put_sources(list(packet.sources))
    store.update_post(unbound_post)
    store.put_artifact(
        Artifact(
            id="art_unbound_en_r1",
            post_id=unbound_post.id,
            locale="en",
            title="A legacy unbound draft",
            body_markdown="A pre-existing draft with no commission binding.",
            sources=list(packet.sources),
        )
    )
    unbound_writer = CountingWriter()
    unbound = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider.fixed(),
        writer=unbound_writer,
        adapter=CountingAdapter(),
    ).run(unbound_post.id)
    assert unbound_writer.calls == []
    assert unbound.state == PostState.HELD
    assert unbound.refusal["reason"] == "artifact_unbound"


def test_writer_in_place_source_mutation_is_rejected_and_not_persisted(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    writer = CountingWriter(mutate_sources=True)
    post = new_post(store, article_brief())
    result = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider.fixed(article_manifest()),
        writer=writer,
        adapter=CountingAdapter(),
    ).run(post.id)

    assert writer.calls == ["en"]
    assert result.state == PostState.HELD
    assert result.artifacts == {}
    assert result.refusal["reason"] == "writer_source_mismatch"
    assert result.refusal["retryable"] is False
    loaded = store.get_post(post.id)
    assert loaded is not None
    assert [source.id for source in loaded.sources] == [
        "src_finance",
        "src_gazette",
        "src_sre",
    ]
    assert all("mutated passage" not in source.passages for source in loaded.sources)
    assert len(commission_events(store, post.id)) == 1


def test_commissioned_work_never_invokes_picker(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    from editorial.providers.candidates import CandidateSource

    class ExplodingCandidates(CandidateSource):
        name = "exploding"

        def __init__(self):
            self.calls: list[str] = []

        def candidates(self, tenant: str, limit: int = 10):
            self.calls.append(tenant)
            raise AssertionError("picker ran for commissioned work")

    candidates = ExplodingCandidates()
    post = new_post(store, article_brief(mode="pick"))
    result = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider.fixed(article_manifest()),
        writer=CountingWriter(),
        adapter=CountingAdapter(),
        candidate_source=candidates,
    ).run(post.id)

    assert candidates.calls == []
    assert result.state == PostState.HELD
    assert result.refusal["reason"] == "commission_review_required"
    assert result.artifacts["en"].deliverable == "article"
    assert not any(
        event["type"] == "candidate.chosen" for event in store.events(post.id)
    )


def test_stored_commission_kind_or_mode_change_cannot_bypass_guard(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    from editorial.models import SocialBrief, SocialCopy, SocialImage
    from editorial.providers.candidates import CandidateSource

    class ExplodingCandidates(CandidateSource):
        name = "exploding"

        def __init__(self):
            self.calls: list[str] = []

        def candidates(self, tenant: str, limit: int = 10):
            self.calls.append(tenant)
            raise AssertionError("picker ran for stored commissioned work")

    class ExplodingTranslator:
        def __init__(self):
            self.calls: list[str] = []

        def translate(self, **kwargs):
            self.calls.append("translate")
            raise AssertionError("translator ran for stored commissioned work")

    def crash(template):
        post = new_post(store, template)
        with pytest.raises(Killed):
            pipeline(
                settings,
                store,
                registry,
                provider=FeeProvider.fixed(article_manifest()),
                writer=CountingWriter(kill=True),
                adapter=CountingAdapter(),
            ).run(post.id)
        assert len(commission_events(store, post.id)) == 1
        return post

    def rewrite_brief(post_id, mutate):
        stored = store.get_post(post_id)
        assert stored is not None
        mutate(stored.brief)
        with store._lock, store._conn:
            store._conn.execute(
                "UPDATE posts SET brief = ? WHERE id = ?",
                (stored.brief.model_dump_json(), post_id),
            )

    # A stored commission whose brief was edited into a translation and pick
    # must not take translation localisation or the picker.
    translation_post = crash(article_brief())

    def make_translation(brief):
        brief.deliverable = "translation"
        brief.parent_artifact_hash = "sha256:" + "a" * 64
        brief.locales = ["es"]
        brief.mode = "pick"

    rewrite_brief(translation_post.id, make_translation)
    candidates = ExplodingCandidates()
    translator = ExplodingTranslator()
    writer = CountingWriter()
    provider = FeeProvider.fixed(article_manifest())
    translation_result = pipeline(
        settings,
        store,
        registry,
        provider=provider,
        writer=writer,
        adapter=CountingAdapter(),
        candidate_source=candidates,
        translator=translator,
    ).run(translation_post.id)
    assert candidates.calls == []
    assert translator.calls == []
    assert provider.calls == []
    assert writer.calls == []
    assert translation_result.state == PostState.HELD
    assert translation_result.artifacts == {}
    assert translation_result.refusal["reason"] == "unsupported_deliverable"
    assert len(commission_events(store, translation_post.id)) == 1

    # A stored commission whose brief was edited into supplied social copy must
    # not take the social verification route.
    social_post = crash(article_brief())

    def make_social(brief):
        brief.format = "social"
        brief.deliverable = "social_copy"
        brief.locales = ["en"]
        brief.mode = "pick"
        brief.policy.publish = False
        brief.social = SocialBrief(
            channel="facebook_page",
            representation="own_service",
            image=SocialImage(asset_id="photo-1", provenance="own_photo"),
            copy_by_locale={
                "en": SocialCopy(
                    kicker="TULUM",
                    headline="Headline enough.",
                    caption="A caption that stands on its own and says what the post is about.",
                )
            },
        )

    rewrite_brief(social_post.id, make_social)
    social_writer = CountingWriter()
    social_provider = FeeProvider.fixed(article_manifest())
    social_candidates = ExplodingCandidates()
    social_translator = ExplodingTranslator()
    social_result = pipeline(
        settings,
        store,
        registry,
        provider=social_provider,
        writer=social_writer,
        adapter=CountingAdapter(),
        candidate_source=social_candidates,
        translator=social_translator,
    ).run(social_post.id)
    assert social_provider.calls == []
    assert social_writer.calls == []
    assert social_candidates.calls == []
    assert social_translator.calls == []
    assert social_result.state == PostState.HELD
    assert social_result.artifacts == {}
    assert social_result.refusal["reason"] == "unsupported_deliverable"
    assert len(commission_events(store, social_post.id)) == 1

    # The same stored commission with only mode=pick still runs commissioning,
    # retries the unfinished writer stage and never consults the picker.
    mode_post = crash(article_brief())
    rewrite_brief(mode_post.id, lambda brief: setattr(brief, "mode", "pick"))
    mode_writer = CountingWriter()
    mode_provider = FeeProvider.fixed(article_manifest())
    mode_candidates = ExplodingCandidates()
    mode_result = pipeline(
        settings,
        store,
        registry,
        provider=mode_provider,
        writer=mode_writer,
        adapter=CountingAdapter(),
        candidate_source=mode_candidates,
    ).run(mode_post.id)
    assert mode_candidates.calls == []
    assert mode_provider.calls == [mode_post.id]
    assert mode_writer.calls == ["en"]
    assert mode_result.state == PostState.HELD
    assert mode_result.refusal["reason"] == "commission_review_required"
    assert mode_result.artifacts["en"].deliverable == "article"
    assert len(commission_events(store, mode_post.id)) == 1


def test_unrelated_jobs_keep_legacy_routing_with_provider_injected(
    settings, store, registry
):
    from editorial.models import Candidate
    from editorial.providers.candidates import CandidateSource

    class OneCandidate(CandidateSource):
        name = "one"

        def __init__(self):
            self.calls: list[str] = []

        def candidates(self, tenant: str, limit: int = 10):
            self.calls.append(tenant)
            return [
                Candidate(
                    id="cand_legacy_1",
                    tenant=tenant,
                    question="What changed in Tulum condo prices in 2026?",
                    angle="A legacy picked brief.",
                    primary_keyword="tulum condo prices 2026",
                    cluster="tulum-prices",
                )
            ]

    # A picked brief without a pinned manifest is not commissioned work.
    candidates = OneCandidate()
    provider = FeeProvider.fixed(article_manifest())
    legacy_brief = make_brief(
        mode="pick",
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 40,
            "fact_check_rounds": 0,
            "on_unverified": "hold",
        },
    )
    pick_post = new_post(store, legacy_brief)
    pick_result = pipeline(
        settings,
        store,
        registry,
        provider=provider,
        writer=FakeWriter(),
        candidate_source=candidates,
    ).run(pick_post.id)
    assert candidates.calls == [legacy_brief.tenant]
    assert provider.calls == []
    assert pick_result.state == PostState.READY
    assert commission_events(store, pick_post.id) == []

    # Supplied social copy without a pinned manifest keeps its legacy route.
    social_provider = FeeProvider.fixed(article_manifest())
    social_writer = CountingWriter()
    social_brief = make_brief(
        tenant=TENANT,
        format="social",
        deliverable="social_copy",
        locales=["en"],
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
        social={
            "channel": "facebook_page",
            "representation": "own_service",
            "image": {"asset_id": "photo-1", "provenance": "own_photo"},
            "copy_by_locale": {
                "en": {
                    "kicker": "TULUM",
                    "headline": "Headline enough.",
                    "subline": "",
                    "caption": "A caption that stands on its own and says what the post is about.",
                }
            },
        },
    )
    social_post = new_post(store, social_brief)
    social_result = pipeline(
        settings,
        store,
        registry,
        provider=social_provider,
        writer=social_writer,
        adapter=CountingAdapter(),
    ).run(social_post.id)
    assert social_provider.calls == []
    assert social_writer.calls == []
    assert social_result.state == PostState.READY
    assert social_result.artifacts["en"].deliverable == "social_copy"
    assert commission_events(store, social_post.id) == []

    # A translation without a pinned manifest still reaches localisation.
    translation_provider = FeeProvider.fixed(article_manifest())
    translation_writer = CountingWriter()
    translation_brief = make_brief(
        tenant=TENANT,
        deliverable="translation",
        parent_artifact_hash="sha256:" + "e" * 64,
        locales=["es"],
        evidence={"min_sources": 1},
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
        topic={
            "question": "¿Qué cambia?",
            "angle": "Una actualización.",
            "primary_keyword": "tarifas",
        },
    )
    translation_post = new_post(store, translation_brief)
    translation_result = pipeline(
        settings,
        store,
        registry,
        provider=translation_provider,
        writer=translation_writer,
        adapter=CountingAdapter(),
    ).run(translation_post.id)
    assert translation_provider.calls == []
    assert translation_writer.calls == []
    assert translation_result.state == PostState.HELD
    assert "nothing to localise" in translation_result.error
    assert commission_events(store, translation_post.id) == []


def test_crash_after_first_artifact_save_reopens_without_second_writer_or_save(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    writer = CountingWriter()
    first = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider.fixed(),
        writer=writer,
        adapter=CountingAdapter(),
    )
    real_hold = first._hold

    def die_at_post_hold(post, reason, **kwargs):
        if post.artifacts:
            raise Killed()
        return real_hold(post, reason, **kwargs)

    monkeypatch.setattr(first, "_hold", die_at_post_hold)
    post = new_post(store, brief())
    with pytest.raises(Killed):
        first.run(post.id)
    assert writer.calls == ["en"]
    interrupted = store.get_post(post.id)
    assert interrupted is not None
    assert interrupted.state == PostState.DRAFTING
    saved = interrupted.artifacts["en"]
    assert saved.status == "held"
    assert saved.editorial["commission"]["target"] == {
        "canonical_id": GUIDE_ID,
        "revision": GUIDE_REVISION,
    }
    assert saved.editorial["hold"] == {
        "reason": "independent_review_required",
        "review": "pending_independent_review",
    }
    assert len(commission_events(store, post.id)) == 1
    store.close()

    reopened = Store(settings.db_path)
    try:
        def deny_artifact_save(*_args, **_kwargs):
            raise AssertionError("resumed bound draft must not be saved again")

        reopened.put_artifact = deny_artifact_save  # type: ignore[assignment]
        second_writer = CountingWriter()
        second_adapter = CountingAdapter()
        resumed = pipeline(
            settings,
            reopened,
            registry,
            provider=FeeProvider.fixed(),
            writer=second_writer,
            adapter=second_adapter,
        ).run(post.id)
        assert second_writer.calls == []
        assert second_adapter.calls == []
        assert resumed.state == PostState.HELD
        assert resumed.refusal["reason"] == "commission_review_required"
        assert resumed.artifacts["en"].id == saved.id
        assert resumed.artifacts["en"].editorial["commission"]["packet_digest"] == (
            saved.editorial["commission"]["packet_digest"]
        )
        assert len(commission_events(reopened, post.id)) == 1
    finally:
        reopened.close()


def test_changed_packet_on_restart_fails_closed_without_second_writer(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    writer = CountingWriter(kill=True)
    adapter = CountingAdapter()
    first = pipeline(
        settings,
        store,
        registry,
        provider=FeeProvider.fixed(),
        writer=writer,
        adapter=adapter,
    )
    post = new_post(store, brief())
    with pytest.raises(Killed):
        first.run(post.id)
    assert writer.calls == ["en"]
    interrupted = store.get_post(post.id)
    assert interrupted.state == PostState.DRAFTING
    assert len(commission_events(store, post.id)) == 1
    assert len(interrupted.sources) == 3
    store.close()

    # A changed target revision on restart is stale, not a new silent story.
    reopened = Store(settings.db_path)
    try:
        second_writer = CountingWriter()
        second_adapter = CountingAdapter()
        resumed = pipeline(
            settings,
            reopened,
            registry,
            provider=FeeProvider.fixed(revision="r8"),
            writer=second_writer,
            adapter=second_adapter,
        ).run(post.id)
        assert second_writer.calls == []
        assert second_adapter.calls == []
        assert resumed.state == PostState.HELD
        assert resumed.artifacts == {}
        assert resumed.refusal["reason"] == "stale_target"
        assert resumed.refusal["retryable"] is False
        assert len(commission_events(reopened, post.id)) == 1

        # A changed packet with the same target fails closed as changed too.
        third_post = new_post(reopened, brief())
        third_writer = CountingWriter(kill=True)
        with pytest.raises(Killed):
            pipeline(
                settings,
                reopened,
                registry,
                provider=FeeProvider.fixed(),
                writer=third_writer,
                adapter=CountingAdapter(),
            ).run(third_post.id)
        second_writer = CountingWriter()
        changed = pipeline(
            settings,
            reopened,
            registry,
            provider=FeeProvider.fixed(root_suffix="-changed"),
            writer=second_writer,
            adapter=CountingAdapter(),
        ).run(third_post.id)
        assert second_writer.calls == []
        assert changed.state == PostState.HELD
        assert changed.artifacts == {}
        assert changed.refusal["reason"] == "commission_changed"
        assert changed.refusal["reason"] != "commission_review_required"
    finally:
        reopened.close()


def test_missing_provider_or_mismatching_sources_on_restart_fails_closed(
    settings, store, registry, monkeypatch
):
    no_fallback(monkeypatch)
    post = new_post(store, brief())
    writer = CountingWriter(kill=True)
    with pytest.raises(Killed):
        pipeline(
            settings,
            store,
            registry,
            provider=FeeProvider.fixed(),
            writer=writer,
            adapter=CountingAdapter(),
        ).run(post.id)
    assert len(commission_events(store, post.id)) == 1
    store.close()

    reopened = Store(settings.db_path)
    try:
        # Removing the injected provider after a commission was recorded must
        # fail closed rather than fall back to the legacy manifest path.
        without_provider = Orchestrator(
            store=reopened,
            settings=settings,
            writer=CountingWriter(),
            adapters=registry,
        )
        missing = without_provider.run(post.id)
        assert missing.state == PostState.HELD
        assert missing.artifacts == {}
        assert missing.refusal["reason"] == "commission_provider_missing"
        assert missing.refusal["retryable"] is False

        # A stored source list that differs from the newly selected packet is
        # refused before any writer call.
        altered_post = new_post(reopened, brief())
        altered_writer = CountingWriter(kill=True)
        with pytest.raises(Killed):
            pipeline(
                settings,
                reopened,
                registry,
                provider=FeeProvider.fixed(),
                writer=altered_writer,
                adapter=CountingAdapter(),
            ).run(altered_post.id)
        stored = reopened.get_post(altered_post.id)
        assert stored is not None
        stored.sources = stored.sources[:2]
        reopened.update_post(stored)
        second_writer = CountingWriter()
        result = pipeline(
            settings,
            reopened,
            registry,
            provider=FeeProvider.fixed(),
            writer=second_writer,
            adapter=CountingAdapter(),
        ).run(altered_post.id)
        assert second_writer.calls == []
        assert result.state == PostState.HELD
        assert result.artifacts == {}
        assert result.refusal["reason"] == "stored_sources_mismatch"
    finally:
        reopened.close()
