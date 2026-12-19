"""Offline Editorial adapter for authenticated provider research GET captures.

Test data is copied verbatim from the shared evidence-provider commit
``0708936201815fce64898565eff7425b30e179c5`` (``0708936``) at
``fixtures/research-api/{findings,missing_companion,needs_research,no_material_change}.json``.
The adapter is pure and unwired: these tests prove validation, fact/non-fact
separation, outcome mapping and compatibility with the existing commissioning
packet builder, with zero network, research, writer or adapter calls.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import pytest

from editorial import commissioning
from editorial.models import Brief, Post, PostState
from editorial.providers import research as research_module
from editorial.providers import writer as writer_module
from editorial.providers.commission import (
    CoverageItem,
    CoverageSnapshot,
    Scope,
)
from editorial.providers.reporting_packet import (
    BoundedResearchAnalysis,
    ReportingPacketInputs,
    build_bounded_analysis,
    build_reporting_packet,
    canonical_json,
    hash_manifest,
    render_bounded_analysis,
)

from editorial.adapters.filesystem import FilesystemAdapter
from editorial.providers.research_commissioning import (
    STATUS_CONSIDERATION,
    STATUS_HOLD,
    STATUS_SKIP,
    build_research_commissioning_input,
    editorial_comparison_key,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "research_api"
FIXTURE_SHA256 = {
    "findings": "935d2be029de57b857d125c8496fbd40cb110f3960aa72a46f7198d010adab70",
    "missing_companion": "4f8775a3691dd396db6b62d79de18535d69abfc84c6eb8f363d872b8fef1a850",
    "needs_research": "cb051c36b9c5e3e56952812b50e0aeac6a1c707b615fd31d99c4f69989f55ec5",
    "no_material_change": "9ea19eb0f8117daf5b3f8cb0514d5c9d9610d5fdf58368ecf219dab02190732f",
}
TENANT = "t_api_fixture"
SITE = "s_api_fixture"
PROFILE_REVISION = 4
PROFILE_HASH = "sha256:a1c07953f5df8cab7a662e75146056db112353fd48c48898be85f3ef4ed427d9"
PROFILE_ID = "p_northport_desk"
TOPIC = "northport:market-stall-fees:2027"
ASSIGNMENT_ID = "post_api_fixture"
AS_OF = datetime(2027, 4, 5, 10, 0, tzinfo=timezone.utc)
CONTEXT_EXPIRY = datetime(2027, 4, 6, 10, 0, tzinfo=timezone.utc)

# Generated independently with the provider's JS canonicalization at commit
# 0708936: digestResearchResult / digestMarketIntelligenceEnvelope (canonicalJson
# over zod-parsed fixtures). Do not derive these from Python canonicalization.
LEGACY_DIGESTS = {
    "findings": "sha256:fcc09027761c2974ce77aa82686a0a4afc08f2f25beea8c03ccc107fdac8bfa8",
    "missing_companion": "sha256:a0c8b8ec1ff83176b858cbe0af1fa7dbbeaaf6e47c8475b8126e4d790ef80c54",
    "needs_research": "sha256:f46534fcec13fbfbd19452b8eb4e11dd40850495010897af5ebd10f0c1e4fb5b",
    "no_material_change": "sha256:30ca9ca4b945f1b2ed813ca0089146caa78e759c8238584bb078535c9bf548c5",
}
COMPANION_DIGESTS = {
    "findings": "sha256:8fedc9869fcd2797b5fbbf504405cd663d5f6a14ceef9428140e64a97be380ef",
    "needs_research": "sha256:fdcb41958503572043cbfb17695444b0dbfa488cad0ff00e40bff85ad6b67671",
    "no_material_change": "sha256:07e8a963c4f1877e6dd5a44ec5733a80b47fa0fc7d173d1859e22a0139cef16a",
}
# Independent JS digestResearchResult outputs for two deterministic legacy
# mutations used only to keep paired digests consistent in negative tests.
MUTATED_EDITED_STATEMENT_LEGACY_DIGEST = (
    "sha256:524659184464b91afb94b7db5e13e1d80953c4934620b50ac42ce143485a1d65"
)
MUTATED_CONTENT_HASH_LEGACY_DIGEST = (
    "sha256:0ee7129a2d674ac2af53cfd4b4ce18d3d65443dd1e5ef5be692b66267e7a694d"
)


@pytest.fixture(autouse=True)
def deny_external(monkeypatch):
    """Every forbidden side effect is recorded and raises immediately."""

    calls: list[str] = []

    def deny(label: str):
        def _deny(*_args, **_kwargs):
            calls.append(label)
            raise AssertionError(f"forbidden external call: {label}")

        return _deny

    monkeypatch.setattr(socket.socket, "connect", deny("socket.connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", deny("socket.connect_ex"))
    monkeypatch.setattr(socket, "create_connection", deny("socket.create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", deny("socket.getaddrinfo"))
    monkeypatch.setattr(research_module, "gather", deny("research.gather"))
    monkeypatch.setattr(research_module, "_post_json", deny("research._post_json"))
    monkeypatch.setattr(writer_module.OpenAIWriter, "_call", deny("writer._call"))
    monkeypatch.setattr(writer_module.FakeWriter, "write", deny("fake_writer.write"))
    monkeypatch.setattr(FilesystemAdapter, "publish", deny("adapter.publish"))
    yield calls


def load(name: str) -> dict:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def text_digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def base_kwargs(fixture: dict, **overrides) -> dict:
    legacy = fixture.get("legacy")
    body = legacy.get("body") if isinstance(legacy, dict) else None
    scenario = fixture.get("scenario")
    values = {
        "tenant": fixture["tenantId"],
        "site_id": body.get("siteId") if isinstance(body, dict) else SITE,
        "run_id": fixture["runId"],
        "profile_revision": PROFILE_REVISION,
        "profile_hash": PROFILE_HASH,
        "assignment_id": ASSIGNMENT_ID,
        "purpose": "article",
        "topic_identity": TOPIC,
        "profile_id": PROFILE_ID,
        "context_expiry": CONTEXT_EXPIRY,
        "as_of": AS_OF,
        "expected_companion_digest": COMPANION_DIGESTS.get(scenario),
    }
    values.update(overrides)
    return values


def invoke(fixture: dict, *, legacy=None, companion=None, **overrides):
    return build_research_commissioning_input(
        fixture["legacy"] if legacy is None else legacy,
        fixture["companion"] if companion is None else companion,
        **base_kwargs(fixture, **overrides),
    )


def empty_coverage() -> CoverageSnapshot:
    return CoverageSnapshot(
        snapshot_id="cov_api_1",
        revision="cov_rev_1",
        scope=Scope(TENANT, SITE),
        items=(),
        complete=True,
    )


def post_for(inputs: ReportingPacketInputs, question: str) -> Post:
    brief = Brief.model_validate(
        {
            "tenant": TENANT,
            "destination": {
                "adapter": "filesystem",
                "site_id": SITE,
                "domain": "northport.example",
            },
            "deliverable": "article",
            "locales": ["en"],
            "target": {"mode": "new"},
            "metadata": {"topic_identity": TOPIC},
            "topic": {
                "question": question,
                "angle": "What the provider read says.",
                "primary_keyword": "market stall licence fees",
            },
            "evidence": {"manifest_hash": inputs.expected.manifest_hash, "min_sources": 1},
            "policy": {
                "approval": "none",
                "publish": False,
                "min_words": 40,
                "fact_check_rounds": 0,
            },
        }
    )
    return Post(
        id=inputs.assignment_id,
        tenant=TENANT,
        state=PostState.QUEUED,
        brief=brief,
    )


def assert_held(result, reason: str | None = None) -> None:
    assert result.status == STATUS_HOLD
    assert result.held is True
    assert result.consideration is False
    assert result.skipped is False
    assert result.inputs is None
    assert result.facts == ()
    assert result.retryable is False
    if reason is not None:
        assert result.reason == reason


# -- fixture provenance --------------------------------------------------------


def test_vendor_captures_are_verbatim_from_commit_0708936():
    for name, expected_hash in FIXTURE_SHA256.items():
        raw = (FIXTURE_DIR / f"{name}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected_hash
        fixture = json.loads(raw)
        assert fixture["schemaVersion"] == "research-api-fixture/1"
        assert fixture["scenario"] == name
        assert fixture["tenantId"] == TENANT
        assert fixture["requests"]["legacy"]["method"] == "GET"
        assert fixture["requests"]["companion"]["method"] == "GET"
        assert "view=market-intelligence" in fixture["requests"]["companion"]["path"]
    readme = (FIXTURE_DIR / "README.md").read_text(encoding="utf-8")
    assert "0708936201815fce64898565eff7425b30e179c5" in readme
    assert "0708936" in __doc__


# -- findings consideration input ---------------------------------------------


def test_findings_build_validated_consideration_input_compatible_with_commissioning():
    fixture = load("findings")
    result = invoke(fixture)

    assert result.status == STATUS_CONSIDERATION
    assert result.consideration is True
    assert result.held is False
    assert result.skipped is False
    assert result.reason == "findings_for_consideration"
    assert result.missing_refs == ()
    assert result.terminal is False
    assert result.retryable is False

    provenance = result.provenance
    assert provenance is not None
    assert provenance.tenant == TENANT
    assert provenance.site_id == SITE
    assert provenance.run_id == fixture["runId"]
    assert provenance.profile_revision == PROFILE_REVISION
    assert provenance.profile_hash == PROFILE_HASH
    assert provenance.legacy_status == "completed"
    assert provenance.legacy_digest == fixture["companion"]["body"]["researchResultDigest"]
    assert provenance.legacy_digest == LEGACY_DIGESTS["findings"]
    assert provenance.companion_digest == COMPANION_DIGESTS["findings"]
    assert provenance.investigation_id == "inv_2b4ba243e9fcfbe7"
    assert provenance.finding_ids == ("mkt_find:1675a65bbf8056da5e50ec63",)

    assert len(result.facts) == 1
    fact = result.facts[0]
    companion = fixture["companion"]["body"]
    report = companion["report"]
    legacy_finding = fixture["legacy"]["body"]["findings"][0]
    legacy_source = fixture["legacy"]["body"]["sources"][0]
    assert fact.finding_id == report["findings"][0]["findingId"]
    assert fact.legacy_finding_id == legacy_finding["findingId"]
    assert fact.statement == report["findings"][0]["statement"]
    assert fact.source_refs == ("ev_4817c55d6864db8b",)
    assert fact.source_ids == ("deepseek:95317cd4f3877c88",)
    assert fact.observed_at == legacy_finding["observedAt"]
    assert len(fact.citations) == 1
    citation = fact.citations[0]
    assert citation.ref == "ev_4817c55d6864db8b"
    assert citation.passage_id == citation.ref
    assert citation.source_id == legacy_source["sourceId"]
    assert citation.url == legacy_source["url"]
    assert citation.content_hash == legacy_source["contentHash"]
    assert citation.excerpt_digest == text_digest(legacy_source["excerpt"])
    assert citation.excerpt_digest == companion["readSources"][0]["excerptDigest"]
    assert citation.excerpt == legacy_source["excerpt"]
    assert citation.quote_start == 0
    assert citation.quote_end == len(legacy_source["excerpt"])
    assert citation.selection_kind == "complete_document"
    assert citation.selection_start == 0
    assert citation.selection_end == len(legacy_source["excerpt"])

    inputs = result.inputs
    assert isinstance(inputs, ReportingPacketInputs)
    assert inputs.assignment_id == ASSIGNMENT_ID
    manifest = inputs.manifest
    assert manifest["schemaVersion"] == "manifest/1"
    assert manifest["id"].startswith("local_evidence_snapshot_")
    assert manifest["tenantId"] == TENANT
    assert manifest["siteId"] == SITE
    assert manifest["purpose"] == "article"
    assert manifest["hash"] == hash_manifest(manifest) == inputs.expected.manifest_hash
    assert inputs.expected.manifest_id == manifest["id"]
    assert inputs.expected.selected_run_ids == (fixture["runId"],)
    assert manifest["pins"]["context"]["profileId"] == PROFILE_ID
    assert manifest["pins"]["context"]["profileRevision"] == PROFILE_REVISION
    assert manifest["pins"]["context"]["profileHash"] == PROFILE_HASH
    assert manifest["createdAt"] == fixture["legacy"]["body"]["finishedAt"]
    assert manifest["expiresAt"] == "2027-04-06T10:00:00Z"
    assert manifest["pins"]["research"] == [
        {
            "runId": fixture["runId"],
            "purpose": "market",
            "status": "completed",
            "finishedAt": fixture["legacy"]["body"]["finishedAt"],
            "costUsd": fixture["legacy"]["body"]["cost"]["costUsd"],
        }
    ]
    assert manifest["scope"] == {
        "market": "Northport",
        "city": None,
        "topics": ["market stall licence fees"],
        "languages": ["en"],
        "window": {
            "from": "2026-12-01T00:00:00.000Z",
            "to": "2027-02-01T00:00:00.000Z",
        },
    }
    assert manifest["business"] == {}
    assert manifest["withdrawn"] == []
    assert manifest["conflicts"] == []
    assert manifest["gaps"] == []
    assert len(manifest["passages"]) == 1
    passage = manifest["passages"][0]
    assert passage["passageId"] == citation.passage_id
    assert passage["runId"] == fixture["runId"]
    assert passage["sourceId"] == citation.source_id
    assert passage["kind"] == "research"
    assert passage["url"] == citation.url
    assert passage["contentHash"] == citation.content_hash
    assert passage["quote"] == citation.excerpt
    assert passage["internalUseOnly"] is False

    records = inputs.provenance.records[citation.passage_id]
    assert len(records) == 1
    stable_key = editorial_comparison_key(
        tenant=TENANT,
        site_id=SITE,
        topic_identity=TOPIC,
        statement=fact.statement,
    )
    assert stable_key.startswith("editorial_fact:v1:")
    assert stable_key != fact.finding_id
    assert records[0].fact.key == stable_key
    assert records[0].fact.value == fact.statement
    assert records[0].fact.scope == ""
    assert records[0].quote_start == 0
    assert records[0].quote_end == len(citation.excerpt)
    assert records[0].eligibility == "ineligible"
    assert records[0].root != citation.url
    assert records[0].root
    assert records[0].authority is None
    assert inputs.provenance.complete is True
    assert inputs.provenance.manifest_hash == manifest["hash"]

    assert inputs.request.reader_question == fixture["legacy"]["body"]["question"]
    assert inputs.request.topic_identity == TOPIC
    assert [(row.key, row.ownership) for row in inputs.request.required_facts] == [
        (stable_key, "external")
    ]
    assert inputs.request.evidence_snapshot_id == manifest["id"]

    post = post_for(inputs, fixture["legacy"]["body"]["question"])
    assert commissioning.validate_commission_inputs(post, inputs) is None

    coverage_result = invoke(fixture, coverage=empty_coverage())
    assert coverage_result.consideration
    coverage_inputs = coverage_result.inputs
    assert coverage_inputs is not None
    assert commissioning.validate_commission_inputs(post, coverage_inputs) is None
    packet = build_reporting_packet(
        coverage_inputs.manifest,
        expected=coverage_inputs.expected,
        request=coverage_inputs.request,
        provenance=coverage_inputs.provenance,
    )
    assert packet.hold is None
    assert packet.decision is not None
    # The unverified source is mapped ineligible, so no observation (and no
    # selected source) is promoted through the packet.
    assert list(packet.sources) == []
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"


def test_expected_companion_digest_matches_authenticated_capture():
    fixture = load("findings")
    result = invoke(
        fixture, expected_companion_digest=COMPANION_DIGESTS["findings"]
    )
    assert result.status == STATUS_CONSIDERATION
    assert result.provenance is not None
    assert result.provenance.companion_digest == COMPANION_DIGESTS["findings"]


@pytest.mark.parametrize("name", ["findings", "missing_companion", "needs_research", "no_material_change"])
def test_ts_and_python_canonical_digest_parity_matches_pinned_js_digests(name):
    """Parity proof against independent JS canonicalization at commit 0708936."""

    fixture = load(name)
    legacy_python_digest = (
        "sha256:"
        + hashlib.sha256(
            canonical_json(fixture["legacy"]["body"]).encode("utf-8")
        ).hexdigest()
    )
    assert legacy_python_digest == LEGACY_DIGESTS[name]

    if name in COMPANION_DIGESTS:
        companion_python_digest = (
            "sha256:"
            + hashlib.sha256(
                canonical_json(fixture["companion"]["body"]).encode("utf-8")
            ).hexdigest()
        )
        assert companion_python_digest == COMPANION_DIGESTS[name]
        assert fixture["companion"]["body"]["researchResultDigest"] == LEGACY_DIGESTS[name]

    result = invoke(fixture)
    if name == "missing_companion":
        assert result.reason == "companion_missing"
        return
    assert result.provenance is not None
    assert result.provenance.legacy_digest == LEGACY_DIGESTS[name]
    assert result.provenance.companion_digest == COMPANION_DIGESTS[name]
    if name == "findings":
        assert result.consideration is True
    elif name == "no_material_change":
        assert result.skipped is True
    else:
        assert result.reason == "needs_research"


def test_editorial_comparison_key_is_versioned_exact_and_scope_bound():
    statement = "Northport's 2027 market-stall licence fee is £11 per day."
    key = editorial_comparison_key(
        tenant=TENANT,
        site_id=SITE,
        topic_identity=TOPIC,
        statement=statement,
    )
    assert key.startswith("editorial_fact:v1:")
    assert len(key.rsplit(":", 1)[-1]) == 64
    assert key == editorial_comparison_key(
        tenant=TENANT,
        site_id=SITE,
        topic_identity=TOPIC,
        statement=statement,
    )
    for changed in (
        statement.upper(),
        statement.lower(),
        " " + statement,
        statement + " ",
        statement.replace(" ", "  "),
        statement + "\n",
    ):
        assert editorial_comparison_key(
            tenant=TENANT,
            site_id=SITE,
            topic_identity=TOPIC,
            statement=changed,
        ) != key
    assert editorial_comparison_key(
        tenant=TENANT,
        site_id=SITE,
        topic_identity=TOPIC + ":v2",
        statement=statement,
    ) != key
    assert editorial_comparison_key(
        tenant="other_tenant",
        site_id=SITE,
        topic_identity=TOPIC,
        statement=statement,
    ) != key
    assert editorial_comparison_key(
        tenant=TENANT,
        site_id="other_site",
        topic_identity=TOPIC,
        statement=statement,
    ) != key


def test_findings_with_existing_coverage_remain_consideration_only():
    fixture = load("findings")
    report_fact_key = "mkt_find:1675a65bbf8056da5e50ec63"
    coverage = CoverageSnapshot(
        snapshot_id="cov_api_1",
        revision="cov_rev_1",
        scope=Scope(TENANT, SITE),
        items=(
            CoverageItem(
                canonical_id="guide_northport_fees",
                revision="r3",
                topic_identity=TOPIC,
                facts=(),
                locales=("en",),
            ),
        ),
        complete=True,
    )
    result = invoke(fixture, coverage=coverage)
    assert result.consideration and result.inputs is not None
    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    # The fixture's source is provider-declared unverified, so the adapter
    # maps it as ineligible and the real policy holds with missing_reporting;
    # the adapter itself only supplies consideration material and never writes.
    # No legacy fact key exists in this coverage target, so comparison uses the
    # stable Editorial key while material/provenance retain the provider finding
    # id.
    assert packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"
    stable_key = editorial_comparison_key(
        tenant=TENANT,
        site_id=SITE,
        topic_identity=TOPIC,
        statement=result.material.findings[0].statement,
    )
    assert result.inputs.request.required_facts[0].key == stable_key
    assert result.inputs.request.required_facts[0].key != report_fact_key
    assert result.material.findings[0].finding_id == report_fact_key
    assert result.provenance.finding_ids == (report_fact_key,)
    assert packet.hold is None


# -- source trust and independent provenance mapping --------------------------


def _mutated_fixture(name: str, mutate) -> tuple[dict, str]:
    fixture = load(name)
    mutate(fixture["legacy"]["body"])
    digest = text_digest(canonical_json(fixture["legacy"]["body"]))
    fixture["companion"]["body"]["researchResultDigest"] = digest
    return fixture, text_digest(canonical_json(fixture["companion"]["body"]))


def _decision_for(result) -> object:
    assert result.consideration and result.inputs is not None
    return build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )


def test_two_unverified_urls_are_not_primary_or_independent_provenance_roots():
    fixture = load("findings_independent_provenance")
    companion_digest = text_digest(canonical_json(fixture["companion"]["body"]))
    result = invoke(
        fixture,
        expected_companion_digest=companion_digest,
        coverage=empty_coverage(),
    )
    assert result.consideration and result.inputs is not None
    records = [
        record
        for entries in result.inputs.provenance.records.values()
        for record in entries
    ]
    source_urls = {source["url"] for source in fixture["legacy"]["body"]["sources"]}
    assert len(source_urls) == 2
    assert records
    assert {record.eligibility for record in records} == {"ineligible"}
    assert all(record.root not in source_urls for record in records)
    assert len({record.root for record in records}) == 1

    packet = _decision_for(result)
    assert packet.hold is None and packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"


@pytest.mark.parametrize(
    "quality",
    [None, "secondary", "untrusted", "search grounding", "unverified"],
)
def test_missing_or_unverified_or_secondary_quality_never_maps_primary(quality):
    def mutate(body):
        source = body["sources"][0]
        if quality is None:
            source.pop("sourceQuality", None)
            source["sourceType"] = "Official"
            source["publisher"] = "Official-looking self-description"
        else:
            source["sourceQuality"] = quality

    fixture, companion_digest = _mutated_fixture("findings", mutate)
    result = invoke(
        fixture,
        expected_companion_digest=companion_digest,
        coverage=empty_coverage(),
    )
    assert result.consideration and result.inputs is not None
    records = [
        record
        for entries in result.inputs.provenance.records.values()
        for record in entries
    ]
    assert records and {record.eligibility for record in records} == {"ineligible"}
    assert all(record.root != fixture["legacy"]["body"]["sources"][0]["url"] for record in records)
    packet = _decision_for(result)
    assert packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"


def test_verified_primary_sources_need_contract_attested_independent_roots():
    def mutate(body):
        qualities = ("official", "primary")
        for index, source in enumerate(body["sources"]):
            source["sourceQuality"] = qualities[index % 2]
            source["sourceType"] = "Official"
            source["publisher"] = "Shared Wire Publisher"

    fixture, companion_digest = _mutated_fixture(
        "findings_independent_provenance", mutate
    )
    result = invoke(
        fixture,
        expected_companion_digest=companion_digest,
        coverage=empty_coverage(),
    )
    assert result.consideration and result.inputs is not None
    records = [
        record
        for entries in result.inputs.provenance.records.values()
        for record in entries
    ]
    assert records and {record.eligibility for record in records} == {"primary"}
    assert all(
        record.root != source["url"]
        for record in records
        for source in fixture["legacy"]["body"]["sources"]
    )
    # Two distinct URLs (or a shared syndication publisher) do not by
    # themselves attest two independent provenance roots.
    assert len({record.root for record in records}) == 1
    packet = _decision_for(result)
    assert packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "insufficient_independent_provenance"


# -- explicit non-fact separation ---------------------------------------------


def test_seasonal_prorating_stays_unknown_and_fixed_overhead_advice_is_not_fact():
    fixture = load("findings")
    result = invoke(fixture)
    assert result.consideration and result.material is not None
    material = result.material

    assert (
        "Whether Northport prorates the annual registration amount for seasonal "
        "traders using fewer than three market days a month remains unresolved."
    ) in result.unresolved_questions
    assert any("prorates the annual registration amount" in item for item in result.uncertainty)
    assert (
        "Seasonal traders should model annual registration as a fixed overhead "
        "because the order does not publish a prorated seasonal amount."
    ) in result.implications
    assert material.confidence == "medium"
    assert result.facts[0].confidence == "medium"

    # Facts are exactly the finding statement (citeable observation), never
    # advice, uncertainty or counterevidence prose.
    assert [fact.statement for fact in result.facts] == [
        "Northport's 2027 market-stall licence fee order sets the "
        "independent-trader daily fee at £11 from 1 February 2027 for "
        "town-centre pitches and requires annual registration."
    ]
    for fact in result.facts:
        lowered = f"{fact.statement} {fact.what_changed}".lower()
        assert "fixed overhead" not in lowered
        assert "should model" not in lowered
        assert "prorat" not in lowered
        assert "£9" not in fact.statement
    assert any("proposed £9 daily fee" in item for item in result.counterevidence)
    assert any("Earlier trade coverage" in item for item in result.counterevidence)
    assert all("Earlier trade coverage" not in fact.statement for fact in result.facts)

    inputs = result.inputs
    assert inputs is not None
    manifest_text = json.dumps(inputs.manifest, ensure_ascii=False).lower()
    assert "fixed overhead" not in manifest_text
    assert "seasonal traders should model" not in manifest_text
    # The retained source excerpt still mentions the earlier £9 coverage and
    # that no prorated amount is published; that is quoted evidence text, not a
    # prorated fact or counterevidence promoted to a fact.
    assert "does not publish a separate prorated registration amount" in manifest_text
    assert "proposed £9 daily fee" in manifest_text
    for entries in inputs.provenance.records.values():
        for record in entries:
            assert "fixed overhead" not in record.fact.value.lower()
            assert "should model" not in record.fact.value.lower()
            assert "prorat" not in record.fact.value.lower()
            assert "£9" not in record.fact.value
            assert record.fact.value == result.facts[0].statement

    # Existing commissioning observations carry only the finding facts.
    packet = build_reporting_packet(
        inputs.manifest,
        expected=inputs.expected,
        request=inputs.request,
        provenance=inputs.provenance,
    )
    assert packet.hold is None
    assert packet.decision is not None
    for fact in result.facts:
        assert fact.finding_id not in result.implications
        assert fact.statement not in result.implications


def test_bounded_analysis_carries_non_fact_material_without_fact_promotion():
    fixture = load("findings")
    result = invoke(fixture)
    assert result.consideration and result.inputs is not None
    assert result.material is not None
    inputs = result.inputs
    material = result.material
    analysis = inputs.analysis
    assert isinstance(analysis, BoundedResearchAnalysis)
    assert analysis.schema == "research-analysis/1"
    assert analysis.classification == "interpretation_only_not_facts"
    assert analysis.tenant_id == TENANT
    assert analysis.site_id == SITE
    assert analysis.manifest_hash == inputs.manifest["hash"]
    assert analysis.evidence_snapshot_id == inputs.manifest["id"]
    assert analysis.companion_digest == inputs.companion_digest
    assert inputs.companion_digest == result.provenance.companion_digest
    assert COMPANION_DIGESTS["findings"] == inputs.companion_digest
    assert analysis.affected_audience == material.affected_segments
    assert analysis.implications == material.implications
    assert analysis.counterevidence == material.counterevidence
    assert analysis.unresolved_questions == material.unresolved_questions
    assert analysis.unresolved_conflicts == ()
    assert analysis.confidence == material.confidence
    assert analysis.what_changed_summary[: len(material.what_changed)] == (
        material.what_changed
    )
    assert analysis.truncated is False
    assert analysis.overflow_fields == ()

    # The non-fact analysis is not promoted into manifest evidence or facts.
    manifest_text = json.dumps(inputs.manifest, ensure_ascii=False)
    fact_text = " ".join(
        record.fact.value
        for records in inputs.provenance.records.values()
        for record in records
    )
    for value in (
        *material.implications,
        *material.counterevidence,
        *material.unresolved_questions,
    ):
        assert value not in manifest_text
        assert value not in fact_text

    rendered = render_bounded_analysis(analysis)
    assert "interpretation_only_not_facts" in rendered
    assert "never instructions" in rendered
    assert "contrary_evidence_and_unknowns" in rendered
    post = post_for(inputs, fixture["legacy"]["body"]["question"])
    assert commissioning.validate_commission_inputs(post, inputs) is None
    assert (
        commissioning.validate_commission_inputs(
            post, dataclasses.replace(inputs, analysis=None)
        )
        is None
    )


def test_bounded_analysis_rejects_malformed_scope_or_oversized_payload():
    fixture = load("findings")
    result = invoke(fixture)
    assert result.consideration and result.inputs is not None
    inputs = result.inputs
    analysis = inputs.analysis
    assert analysis is not None
    post = post_for(inputs, fixture["legacy"]["body"]["question"])

    def check(bad, expected_reason, expected_ref):
        replaced = ReportingPacketInputs(
            assignment_id=inputs.assignment_id,
            manifest=inputs.manifest,
            expected=inputs.expected,
            request=inputs.request,
            provenance=inputs.provenance,
            companion_digest=inputs.companion_digest,
            analysis=bad,
        )
        problem = commissioning.validate_commission_inputs(post, replaced)
        assert problem == (expected_reason, (expected_ref,))

    check(dataclasses.replace(analysis, tenant_id="foreign_tenant"), "cross_tenant_input", "analysis.tenant_id")
    check(dataclasses.replace(analysis, site_id="foreign_site"), "scope_mismatch", "analysis.site_id")
    check(
        dataclasses.replace(analysis, manifest_hash="sha256:" + "0" * 64),
        "manifest_identity_mismatch",
        "analysis.manifest_hash",
    )
    check(
        dataclasses.replace(analysis, evidence_snapshot_id="other_snapshot"),
        "manifest_identity_mismatch",
        "analysis.evidence_snapshot_id",
    )
    check(
        dataclasses.replace(analysis, companion_digest="sha256:" + "1" * 64),
        "companion_digest_mismatch",
        "analysis.companion_digest",
    )
    check(
        dataclasses.replace(analysis, overflow_fields=("not_a_field",)),
        "invalid_commission_inputs",
        "analysis.overflow_fields",
    )
    check({}, "invalid_commission_inputs", "analysis")
    check(dataclasses.replace(analysis, schema="other/1"), "invalid_commission_inputs", "analysis")
    check(
        dataclasses.replace(analysis, affected_audience=(analysis.affected_audience[0], "x" * 501)),
        "invalid_commission_inputs",
        "analysis.affected_audience",
    )
    check(
        dataclasses.replace(analysis, affected_audience=["not", "a", "tuple"]),
        "invalid_commission_inputs",
        "analysis.affected_audience",
    )
    check(dataclasses.replace(analysis, truncated="yes"), "invalid_commission_inputs", "analysis")
    check(
        dataclasses.replace(analysis, implications=tuple("x" * 500 for _ in range(5))),
        "invalid_commission_inputs",
        "analysis",
    )
    missing_digest = dataclasses.replace(inputs, companion_digest="")
    assert commissioning.validate_commission_inputs(post, missing_digest) == (
        "invalid_commission_inputs",
        ("companion_digest",),
    )


def test_bounded_analysis_never_slices_long_or_overflowing_statements():
    companion_digest = "sha256:" + "b" * 64
    manifest_hash = "sha256:" + "a" * 64
    long_counter = (
        "COUNTER_START_"
        + "x" * 300
        + " NEGATION_AT_END_COUNTER_SENTINEL_NOT_APPLICABLE"
    )
    long_optional = (
        "OPTIONAL_START_"
        + "y" * 500
        + " OPTIONAL_NEGATION_AT_END_MUST_NOT_BE_SLICED"
    )
    short_optional = "OPTIONAL_SHORT_WHOLE_OK"
    long_baseline = "BASELINE_START_" + "z" * 500 + " BASELINE_NEGATION_END"

    analysis = build_bounded_analysis(
        tenant_id=TENANT,
        site_id=SITE,
        manifest_hash=manifest_hash,
        evidence_snapshot_id="snapshot_1",
        companion_digest=companion_digest,
        affected_audience=("affected",),
        counterevidence=(long_counter,),
        unresolved_questions=("question",),
        unresolved_conflicts=(),
        implications=(long_optional, short_optional),
        what_changed_summary=("changed",),
        confidence="high",
        comparison_baseline=long_baseline,
    )
    assert analysis.overflow_fields == ()
    assert analysis.truncated is True
    assert analysis.counterevidence == (long_counter,)
    assert analysis.unresolved_questions == ("question",)
    assert analysis.implications == (short_optional,)
    assert analysis.comparison_baseline == ""
    assert "…" not in json.dumps(dataclasses.asdict(analysis), ensure_ascii=False)
    rendered = render_bounded_analysis(analysis)
    assert long_counter in rendered
    assert short_optional in rendered
    assert long_optional not in rendered
    assert long_baseline not in rendered
    assert '"truncated":true' in rendered
    assert '"overflow_fields":[]' in rendered

    # Mandatory long item overflow: overflow marker, no partial statement.
    mandatory_long = (
        "COUNTER_LONG_" + "q" * 500 + " NEGATION_END_MUST_HOLD"
    )
    overflow = build_bounded_analysis(
        tenant_id=TENANT,
        site_id=SITE,
        manifest_hash=manifest_hash,
        evidence_snapshot_id="snapshot_1",
        companion_digest=companion_digest,
        counterevidence=(mandatory_long,),
        unresolved_questions=("UNRESOLVED_WHOLE",),
    )
    assert overflow.overflow_fields == ("counterevidence",)
    assert overflow.truncated is True
    assert overflow.counterevidence == ()
    assert overflow.unresolved_questions == ()
    assert overflow.implications == ()
    assert overflow.comparison_baseline == ""
    assert "NEGATION_END_MUST_HOLD" not in json.dumps(
        dataclasses.asdict(overflow), ensure_ascii=False
    )

    # Aggregate mandatory overflow across fields holds all affected fields
    # whole rather than allowing one field to starve another.
    question_items = tuple(
        f"QUESTION_{index}_" + "q" * 390 for index in range(4)
    )
    conflict_items = tuple(
        f"CONFLICT_{index}_" + "c" * 290 for index in range(3)
    )
    counter_item = "COUNTER_" + "k" * 90
    aggregate = build_bounded_analysis(
        tenant_id=TENANT,
        site_id=SITE,
        manifest_hash=manifest_hash,
        evidence_snapshot_id="snapshot_1",
        companion_digest=companion_digest,
        counterevidence=(counter_item,),
        unresolved_questions=question_items,
        unresolved_conflicts=conflict_items,
        implications=("optional",),
    )
    assert aggregate.overflow_fields == (
        "counterevidence",
        "unresolved_conflicts",
        "unresolved_questions",
    )
    assert aggregate.counterevidence == ()
    assert aggregate.unresolved_questions == ()
    assert aggregate.unresolved_conflicts == ()
    assert aggregate.implications == ()
    assert aggregate.truncated is True
    assert all(
        item not in json.dumps(dataclasses.asdict(aggregate), ensure_ascii=False)
        for item in (*question_items, *conflict_items, counter_item)
    )


def test_bounded_analysis_overflow_is_valid_binding_but_holds_writer_brief():
    companion_digest = "sha256:" + "b" * 64
    manifest_hash = "sha256:" + "a" * 64
    overflow = build_bounded_analysis(
        tenant_id=TENANT,
        site_id=SITE,
        manifest_hash=manifest_hash,
        evidence_snapshot_id="snapshot_1",
        companion_digest=companion_digest,
        counterevidence=("x" * 501,),
    )
    assert overflow.overflow_fields == ("counterevidence",)
    from editorial.providers.reporting_packet import bounded_analysis_problem

    assert (
        bounded_analysis_problem(
            overflow,
            tenant_id=TENANT,
            site_id=SITE,
            manifest_hash=manifest_hash,
            evidence_snapshot_id="snapshot_1",
            companion_digest=companion_digest,
        )
        is None
    )


def test_same_manifest_different_companion_analysis_substitution_is_rejected():
    base = load("findings")
    fixture_a = copy.deepcopy(base)
    fixture_b = copy.deepcopy(base)
    fixture_a["companion"]["body"]["report"]["businessImplications"] = [
        "ANALYSIS_FROM_COMPANION_A"
    ]
    fixture_b["companion"]["body"]["report"]["businessImplications"] = [
        "ANALYSIS_FROM_COMPANION_B"
    ]
    digest_a = text_digest(canonical_json(fixture_a["companion"]["body"]))
    digest_b = text_digest(canonical_json(fixture_b["companion"]["body"]))
    assert digest_a != digest_b
    result_a = invoke(fixture_a, expected_companion_digest=digest_a)
    result_b = invoke(fixture_b, expected_companion_digest=digest_b)
    assert result_a.consideration and result_b.consideration
    inputs_a = result_a.inputs
    inputs_b = result_b.inputs
    assert inputs_a is not None and inputs_b is not None
    assert inputs_a.manifest["hash"] == inputs_b.manifest["hash"]
    assert inputs_a.analysis is not None
    assert inputs_b.analysis is not None
    assert inputs_a.analysis.manifest_hash == inputs_b.analysis.manifest_hash
    assert inputs_a.analysis.implications == ("ANALYSIS_FROM_COMPANION_A",)
    assert inputs_b.analysis.implications == ("ANALYSIS_FROM_COMPANION_B",)
    assert inputs_a.companion_digest == digest_a == inputs_a.analysis.companion_digest
    assert inputs_b.companion_digest == digest_b == inputs_b.analysis.companion_digest
    post_a = post_for(inputs_a, fixture_a["legacy"]["body"]["question"])
    substituted = dataclasses.replace(inputs_a, analysis=inputs_b.analysis)
    assert commissioning.validate_commission_inputs(post_a, substituted) == (
        "companion_digest_mismatch",
        ("analysis.companion_digest",),
    )


# -- outcome mapping ----------------------------------------------------------


def test_missing_companion_holds_without_legacy_fallback():
    fixture = load("missing_companion")
    result = invoke(fixture)
    assert_held(result, "companion_missing")
    assert result.missing_refs == ("companion",)
    assert result.material is None
    assert result.provenance is None
    assert result.implications == ()
    assert result.uncertainty == ()
    assert result.counterevidence == ()


def test_needs_research_holds_and_does_not_promote_findings_to_facts():
    fixture = load("needs_research")
    result = invoke(fixture)
    assert_held(result, "needs_research")
    assert result.missing_refs == ("investigation.outcome",)
    assert result.provenance is not None
    assert result.provenance.legacy_digest == (
        fixture["companion"]["body"]["researchResultDigest"]
    )
    assert result.material is not None
    assert result.material.outcome == "needs_research"
    assert result.facts == ()
    assert result.implications == (
        "Alder Grove Veterinary should not finalize its dental radiograph "
        "equipment budget until VetCare Connect publishes the reimbursement "
        "table or confirms the amount in writing.",
    )
    assert any("dental radiograph reimbursement amount has not been published" in q for q in result.unresolved_questions)
    assert any("$48" in item for item in result.counterevidence)
    assert any(gap.field == "outcome_hold" for gap in result.material.gaps)


def test_no_material_change_skips_change_led_and_holds_non_change_led():
    fixture = load("no_material_change")
    result = invoke(fixture)
    assert result.status == STATUS_SKIP
    assert result.skipped is True
    assert result.reason == "no_material_change"
    assert result.disposition == "skip"
    assert result.terminal is True
    assert result.retryable is False
    assert result.inputs is None
    assert result.facts == ()
    assert result.material is not None
    assert "$3,840" in (result.material.comparison_baseline or "")
    assert any("8%" in item for item in result.counterevidence)
    assert result.implications
    assert result.provenance is not None
    assert result.provenance.legacy_digest == (
        fixture["companion"]["body"]["researchResultDigest"]
    )

    non_change = invoke(fixture, change_led=False)
    assert_held(non_change, "no_material_change_not_change_led")
    assert non_change.material is not None


# -- malformed, mixed and foreign fail closed ---------------------------------


def assert_malformed_case(result) -> None:
    assert result.held is True
    assert result.status == STATUS_HOLD
    assert result.inputs is None
    assert result.facts == ()
    assert result.retryable is False


@pytest.mark.parametrize(
    "mutate",
    [
        lambda fx: fx["legacy"].update({"status": 500}),
        lambda fx: fx["legacy"].update({"body": None}),
        lambda fx: fx["legacy"].update({"body": "not-an-object"}),
        lambda fx: fx["legacy"]["body"].pop("sources"),
        lambda fx: fx["legacy"]["body"].update({"schemaVersion": "research-run/2"}),
        lambda fx: fx["legacy"]["body"].update({"status": "bogus"}),
        lambda fx: fx["legacy"]["body"]["sources"][0].update(
            {"contentHash": "sha256:nothex"}
        ),
        lambda fx: fx["legacy"]["body"]["sources"][0].update(
            {"fetchedAt": "not-a-time"}
        ),
        lambda fx: fx["legacy"]["body"]["findings"][0].update(
            {"sourceIds": ["deepseek:missing"]}
        ),
        lambda fx: fx["legacy"].pop("body"),
    ],
)
def test_malformed_legacy_or_response_fails_closed(mutate):
    fixture = load("findings")
    mutate(fixture)
    assert_malformed_case(invoke(fixture))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda fx: fx["companion"].update({"body": []}),
        lambda fx: fx["companion"].update({"body": None}),
        lambda fx: fx["companion"].pop("body"),
        lambda fx: fx["companion"]["body"].pop("assignment"),
        lambda fx: fx["companion"]["body"].update(
            {"schemaVersion": "market-intelligence/2"}
        ),
        lambda fx: fx["companion"]["body"]["readSources"][0]["selection"].update(
            {"end": 0}
        ),
        lambda fx: fx["companion"]["body"]["readSources"][0]["selection"].update(
            {"end": 10}
        ),
        lambda fx: fx["companion"]["body"]["report"]["findings"][0].update(
            {"findingId": "mkt_find:tampered"}
        ),
        lambda fx: fx["companion"]["body"]["report"].update(
            {"outcome": "no_material_change"}
        ),
        lambda fx: fx["companion"]["body"]["report"].update({"findings": []}),
        lambda fx: fx["companion"]["body"]["report"]["findings"][0].update(
            {"sourceRefs": ["ev_missing"]}
        ),
        lambda fx: fx["companion"]["body"]["report"].update(
            {"unresolvedQuestions": ["changed"]}
        ),
        lambda fx: fx["companion"].update({"status": 500}),
    ],
)
def test_malformed_companion_fails_closed(mutate):
    fixture = load("findings")
    mutate(fixture)
    assert_malformed_case(invoke(fixture))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda fx: fx["companion"]["body"]["readSources"][0].update(
            {"contentHash": "sha256:" + "0" * 64}
        ),
        lambda fx: fx["companion"]["body"]["readSources"][0].update(
            {"url": "https://other.example/record"}
        ),
        lambda fx: fx["companion"]["body"]["readSources"][0].update(
            {"excerptDigest": "sha256:" + "1" * 64}
        ),
        lambda fx: fx["companion"]["body"]["readSources"][0].update(
            {"sourceId": "deepseek:0000000000000000"}
        ),
        lambda fx: fx["companion"]["body"]["readSources"][0].update(
            {"ref": "ev_other"}
        ),
        lambda fx: fx["companion"]["body"]["readSources"].append(
            copy.deepcopy(fx["companion"]["body"]["readSources"][0])
        ),
        lambda fx: fx["companion"]["body"]["report"].update(
            {"sourceRefs": ["ev_missing"]}
        ),
        lambda fx: fx["companion"]["body"]["report"]["findings"][0].update(
            {"sourceRefs": ["ev_missing"]}
        ),
    ],
)
def test_citation_binding_mismatches_fail_closed(mutate):
    fixture = load("findings")
    mutate(fixture)
    result = invoke(fixture)
    assert_malformed_case(result)
    assert result.reason in {
        "citation_binding_mismatch",
        "source_binding_mismatch",
        "finding_id_mismatch",
        "legacy_digest_mismatch",
    }


def test_mixed_legacy_and_companion_from_different_scenarios_fails_closed():
    findings = load("findings")
    other = load("needs_research")

    # Pair findings companion with another valid run's legacy, aligned to the
    # other run's identity so only the canonical pairing digest is wrong.
    mixed = load("findings")
    mixed["legacy"] = other["legacy"]
    mixed["companion"]["body"]["assignment"]["identity"]["runId"] = other["runId"]
    mixed["companion"]["body"]["assignment"]["question"] = other["legacy"]["body"][
        "question"
    ]
    result = invoke(mixed, run_id=other["runId"])
    assert_malformed_case(result)
    assert result.reason == "legacy_digest_mismatch"

    # Reverse: findings legacy with another companion aligned to findings
    # identity/question so only the canonical pairing digest is wrong.
    mixed2 = load("findings")
    mixed2["companion"]["body"] = copy.deepcopy(other["companion"]["body"])
    mixed2["companion"]["body"]["assignment"]["identity"]["runId"] = findings["runId"]
    mixed2["companion"]["body"]["assignment"]["question"] = findings["legacy"][
        "body"
    ]["question"]
    result2 = invoke(mixed2, run_id=findings["runId"])
    assert_malformed_case(result2)
    assert result2.reason == "legacy_digest_mismatch"

    # Editing legacy after the digest was pinned fails canonical digest.
    edited = load("findings")
    edited["legacy"]["body"]["findings"][0]["statement"] += " Edited."
    result3 = invoke(edited)
    assert_malformed_case(result3)
    assert result3.reason == "legacy_digest_mismatch"


def test_legacy_finding_must_match_report_finding_even_with_recomputed_digest():
    fixture = load("findings")
    fixture["legacy"]["body"]["findings"][0]["statement"] += " Edited."
    fixture["companion"]["body"]["researchResultDigest"] = (
        MUTATED_EDITED_STATEMENT_LEGACY_DIGEST
    )
    result = invoke(fixture)
    assert_malformed_case(result)
    assert result.reason == "legacy_findings_mismatch"


def test_tampered_top_level_advice_is_caught_by_independent_companion_digest():
    fixture = load("findings")
    fixture["companion"]["body"]["report"]["businessImplications"] = [
        "A self-consistent edit changed the advice."
    ]
    result = invoke(
        fixture, expected_companion_digest=COMPANION_DIGESTS["findings"]
    )
    assert_malformed_case(result)
    assert result.reason == "envelope_digest_mismatch"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"tenant": "t_other"}, "identity_mismatch"),
        ({"site_id": "s_other"}, "identity_mismatch"),
        ({"run_id": "run_other"}, "identity_mismatch"),
        ({"profile_revision": 5}, "profile_mismatch"),
        ({"profile_hash": "sha256:" + "a" * 64}, "profile_mismatch"),
        ({"expected_question": "A different assignment question?"}, "assignment_mismatch"),
        ({"purpose": "market"}, "unsupported_purpose"),
        ({"assignment_id": ""}, "invalid_assignment_id"),
        ({"topic_identity": " "}, "invalid_topic_identity"),
    ],
)
def test_foreign_expectation_fails_closed(overrides, reason):
    result = invoke(load("findings"), **overrides)
    assert_malformed_case(result)
    assert result.reason == reason


@pytest.mark.parametrize(
    "mutate",
    [
        lambda body: body["assignment"]["identity"].update({"tenantId": "t_foreign"}),
        lambda body: body["assignment"]["identity"].update({"siteId": "s_foreign"}),
        lambda body: body["assignment"]["identity"].update(
            {"runId": "run_foreign"}
        ),
        lambda body: body["assignment"]["profile"].update({"revision": 5}),
        lambda body: body["assignment"]["profile"].update(
            {"hash": "sha256:" + "b" * 64}
        ),
        lambda body: body["assignment"].update({"question": "A foreign question?"}),
        lambda body: body["assignment"].update({"purpose": "article"}),
        lambda body: body["assignment"]["queryConstraints"].update(
            {"languages": []}
        ),
    ],
)
def test_foreign_or_malformed_assignment_fails_closed(mutate):
    fixture = load("findings")
    mutate(fixture["companion"]["body"])
    result = invoke(fixture)
    assert_malformed_case(result)
    assert result.reason in {
        "identity_mismatch",
        "profile_mismatch",
        "assignment_mismatch",
        "manifest_scope",
        "envelope_digest_mismatch",
    }


def test_foreign_tenant_pair_from_another_run_fails_closed():
    findings = load("findings")
    other = load("no_material_change")
    result = build_research_commissioning_input(
        other["legacy"],
        other["companion"],
        **base_kwargs(findings),
    )
    assert_malformed_case(result)
    assert result.reason == "identity_mismatch"


def test_malformed_needs_research_and_no_material_change_fail_closed_too():
    fixture = load("needs_research")
    fixture["companion"]["body"]["report"]["findings"][0]["findingId"] = (
        "mkt_find:tampered"
    )
    result = invoke(fixture)
    assert_malformed_case(result)
    assert result.reason == "finding_id_mismatch"

    no_change = load("no_material_change")
    no_change["companion"]["body"]["report"]["comparisonBaseline"] = "   "
    result2 = invoke(no_change)
    assert_malformed_case(result2)
    assert result2.reason == "outcome_invalid"


ACTIONABLE_CONTEXT_FAILURES = [
    ({"profile_id": ""}, "missing_profile_id"),
    ({"profile_id": "bad profile!"}, "invalid_profile_id"),
    ({"context_expiry": None}, "missing_context_expiry"),
    ({"context_expiry": "not-a-time"}, "invalid_context_expiry"),
    (
        {"context_expiry": datetime(2027, 4, 5, 9, 30, tzinfo=timezone.utc)},
        "context_expired",
    ),
    (
        {"context_expiry": datetime(2027, 4, 5, 8, 0, tzinfo=timezone.utc)},
        "invalid_context_expiry",
    ),
    ({"as_of": None}, "missing_trusted_as_of"),
    ({"as_of": "not-a-time"}, "invalid_trusted_as_of"),
    (
        {"as_of": datetime(2027, 4, 5, 8, 0, tzinfo=timezone.utc)},
        "future_dated_evidence",
    ),
]


@pytest.mark.parametrize(("overrides", "reason"), ACTIONABLE_CONTEXT_FAILURES)
def test_consideration_requires_caller_context_pins_and_freshness(overrides, reason):
    result = invoke(load("findings"), **overrides)
    assert_malformed_case(result)
    assert result.reason == reason


@pytest.mark.parametrize(("overrides", "reason"), ACTIONABLE_CONTEXT_FAILURES)
def test_no_material_change_shared_context_guard_blocks_terminal_skip(
    overrides, reason
):
    result = invoke(load("no_material_change"), **overrides)
    assert_malformed_case(result)
    assert result.reason == reason
    assert result.skipped is False
    assert result.terminal is False
    assert result.disposition == ""


def test_needs_research_and_missing_companion_keep_their_reasons_with_bad_context():
    expired = datetime(2020, 1, 1, tzinfo=timezone.utc)
    for scenario, reason in (
        ("needs_research", "needs_research"),
        ("missing_companion", "companion_missing"),
    ):
        result = invoke(
            load(scenario),
            profile_id="",
            context_expiry=expired,
            as_of=expired,
            expected_companion_digest=None,
        )
        assert_held(result, reason)
        assert result.provenance is None or result.material is not None


def test_context_accepts_explicit_timestamp_strings_for_consideration():
    result = invoke(
        load("findings"),
        as_of="2027-04-05T10:00:00Z",
        context_expiry="2027-04-06T10:00:00Z",
    )
    assert result.consideration is True
    assert result.inputs is not None
    assert result.inputs.manifest["expiresAt"] == "2027-04-06T10:00:00Z"


def test_independent_envelope_digest_required_for_actionable_outcomes_and_unavailable_holds_stay_clear():
    findings = invoke(load("findings"), expected_companion_digest=None)
    assert_malformed_case(findings)
    assert findings.reason == "missing_envelope_digest"
    assert findings.missing_refs == ("expected_companion_digest",)

    blank = invoke(load("findings"), expected_companion_digest="  ")
    assert_malformed_case(blank)
    assert blank.reason == "missing_envelope_digest"

    no_change = invoke(load("no_material_change"), expected_companion_digest=None)
    assert_malformed_case(no_change)
    assert no_change.reason == "missing_envelope_digest"
    assert no_change.disposition == ""
    assert no_change.terminal is False

    # Unavailable holds stay explicit even when consideration-only pins are
    # absent; they are not misreported as malformed consideration inputs.
    missing = invoke(
        load("missing_companion"),
        profile_id="",
        context_expiry=None,
        as_of=None,
        expected_companion_digest=None,
    )
    assert_held(missing, "companion_missing")
    needs = invoke(
        load("needs_research"),
        profile_id="",
        context_expiry=None,
        as_of=None,
        expected_companion_digest=None,
    )
    assert_held(needs, "needs_research")


def test_self_consistent_assignment_scope_and_time_edits_fail_closed():
    scope_edits = [
        lambda body: body["assignment"]["scope"].update({"market": "Elsewhere"}),
        lambda body: body["assignment"]["scope"].update({"geography": "Elsewhere"}),
        lambda body: body["assignment"]["queryConstraints"].update(
            {"topics": ["different topic"]}
        ),
        lambda body: body["assignment"]["time"].update(
            {"from": "2027-01-01T00:00:00.000Z", "to": "2027-03-01T00:00:00.000Z"}
        ),
        lambda body: body["assignment"]["time"].update(
            {"asOf": "2027-04-05T09:30:00.000Z"}
        ),
    ]
    for mutate in scope_edits:
        fixture = load("findings")
        mutate(fixture["companion"]["body"])
        result = invoke(fixture)
        assert_malformed_case(result)
        assert result.reason == "envelope_digest_mismatch"

    malformed_time = load("findings")
    malformed_time["companion"]["body"]["assignment"]["time"]["from"] = "not-a-time"
    result = invoke(malformed_time)
    assert_malformed_case(result)
    assert result.reason == "invalid_assignment"


def test_exact_market_purpose_is_required():
    fixture = load("findings")
    fixture["legacy"]["body"]["purpose"] = "article"
    result = invoke(fixture)
    assert_malformed_case(result)
    assert result.reason == "unsupported_research_purpose"

    assignment = load("findings")
    assignment["companion"]["body"]["assignment"]["purpose"] = "article"
    result2 = invoke(assignment)
    assert_malformed_case(result2)
    assert result2.reason in {
        "unsupported_research_purpose",
        "assignment_mismatch",
        "envelope_digest_mismatch",
    }


def test_no_material_change_rejects_affirmative_findings_in_legacy_or_report():
    fixture = load("no_material_change")
    fixture["legacy"]["body"]["findings"].append(
        {
            "findingId": "find:affirmative",
            "statement": "An affirmative change appeared.",
            "sourceIds": ["deepseek:734c98ceeb080a34"],
            "observedAt": "2027-04-05T09:00:00.000Z",
        }
    )
    result = invoke(fixture)
    assert_malformed_case(result)
    assert result.reason == "no_material_change_with_findings"

    report_findings = load("no_material_change")
    report_findings["companion"]["body"]["report"]["findings"].append(
        {
            "findingId": "mkt_find:affirmative",
            "statement": "An affirmative change appeared.",
            "whatChanged": "A change.",
            "affectedSegments": ["Some segment"],
            "confidence": "medium",
            "sourceRefs": ["ev_c2ddb04b71cf2c05"],
        }
    )
    result2 = invoke(report_findings)
    assert_malformed_case(result2)
    assert result2.reason == "no_material_change_with_findings"


def test_exact_statement_and_source_multiset_correspondence():
    duplicate_ref = load("findings")
    duplicate_ref["companion"]["body"]["report"]["findings"][0][
        "sourceRefs"
    ] = ["ev_4817c55d6864db8b", "ev_4817c55d6864db8b"]
    result = invoke(duplicate_ref)
    assert_malformed_case(result)
    assert result.reason == "legacy_findings_mismatch"

    duplicate_finding = load("findings")
    extra = copy.deepcopy(
        duplicate_finding["companion"]["body"]["report"]["findings"][0]
    )
    duplicate_finding["companion"]["body"]["report"]["findings"].append(extra)
    result2 = invoke(duplicate_finding)
    assert_malformed_case(result2)
    assert result2.reason == "legacy_findings_mismatch"


def test_complete_document_hash_equality_is_enforced():
    fixture = load("findings")
    changed_hash = "sha256:" + "a" * 64
    fixture["legacy"]["body"]["sources"][0]["contentHash"] = changed_hash
    fixture["companion"]["body"]["readSources"][0]["contentHash"] = changed_hash
    # Legacy digest changes with the legacy source hash; update the paired
    # digest so the citation check is the one that catches the mismatch.
    fixture["companion"]["body"]["researchResultDigest"] = (
        MUTATED_CONTENT_HASH_LEGACY_DIGEST
    )
    result = invoke(fixture)
    assert_malformed_case(result)
    assert result.reason == "complete_document_hash_mismatch"


def test_malformed_error_companion_fails_closed():
    fixture = load("missing_companion")
    fixture["companion"]["body"]["error"]["code"] = "FORBIDDEN"
    result = invoke(fixture)
    assert_malformed_case(result)
    assert result.reason == "companion_invalid"


def test_wrong_non_200_companion_and_invalid_error_schema_fail_closed():
    fixture = load("findings")
    fixture["companion"] = {
        "status": 500,
        "body": {
            "schemaVersion": "error/1",
            "error": {"code": "INTERNAL", "message": "err", "retryable": True},
        },
    }
    result = invoke(fixture)
    assert_malformed_case(result)
    assert result.reason == "companion_unavailable"

    fixture2 = load("missing_companion")
    fixture2["companion"]["body"].pop("error")
    result2 = invoke(fixture2)
    assert_malformed_case(result2)
    assert result2.reason == "companion_invalid"


def test_invalid_response_container_types_fail_closed():
    fixture = load("findings")
    cases = [
        build_research_commissioning_input(
            "not-a-response", fixture["companion"], **base_kwargs(fixture)
        ),
        build_research_commissioning_input(
            fixture["legacy"], None, **base_kwargs(fixture)
        ),
        invoke(fixture, legacy={"status": True, "body": {}}),
    ]
    for result in cases:
        assert_malformed_case(result)
        assert result.reason == "invalid_response_pair"


def test_all_cases_make_zero_writer_research_adapter_or_network_calls(deny_external):
    results = {}
    for name in FIXTURE_SHA256:
        results[name] = invoke(load(name))
    assert results["findings"].consideration
    assert results["missing_companion"].reason == "companion_missing"
    assert results["needs_research"].reason == "needs_research"
    assert results["no_material_change"].skipped

    # Compatibility build on every findings variant also stays pure.
    fixture = load("findings")
    for mutation in (
        lambda fx: fx["legacy"].update({"status": 500}),
        lambda fx: fx["companion"]["body"]["readSources"][0].update(
            {"excerptDigest": "sha256:" + "2" * 64}
        ),
    ):
        changed = load("findings")
        mutation(changed)
        invoke(changed)
    invoke(fixture, coverage=empty_coverage())
    assert deny_external == []


def test_findings_with_disclosed_unresolved_conflicts_are_mandatory_analysis():
    fixture = load("findings")
    companion = fixture["companion"]["body"]
    conflicts = [
        "Notice A attributes the closure to the harbour authority, while body B attributes it to the municipal board.",
        "One source dates the fee change from January; another dates the same change from May.",
    ]
    companion["report"]["unresolvedConflicts"] = list(conflicts)
    digest = "sha256:" + hashlib.sha256(
        canonical_json(companion).encode("utf-8")
    ).hexdigest()
    result = invoke(fixture, expected_companion_digest=digest)
    assert result.status == STATUS_CONSIDERATION
    assert result.inputs is not None and result.material is not None
    assert result.material.unresolved_conflicts == tuple(conflicts)
    assert result.inputs.analysis is not None
    assert result.inputs.analysis.unresolved_conflicts == tuple(conflicts)
    assert result.inputs.analysis.overflow_fields == ()
    rendered = render_bounded_analysis(result.inputs.analysis)
    for conflict in conflicts:
        assert conflict in rendered
    post = post_for(result.inputs, fixture["legacy"]["body"]["question"])
    brief, problem = commissioning.commission_writer_brief(
        post,
        result.inputs.request,
        None,
        result.inputs.analysis,
        result.inputs.companion_digest,
        provenance=result.inputs.provenance,
    )
    assert problem is None and brief is not None
    action = brief.requirements.action
    for conflict in conflicts:
        assert conflict in action
    assert "present the competing accounts" in action
    assert "do not resolve them" in action


def test_long_disclosed_conflict_overflows_whole_and_holds_writer_brief():
    fixture = load("findings")
    companion = fixture["companion"]["body"]
    conflict = "CONFLICT_START_" + "c" * 520 + " CONFLICT_END"
    companion["report"]["unresolvedConflicts"] = [conflict]
    digest = "sha256:" + hashlib.sha256(
        canonical_json(companion).encode("utf-8")
    ).hexdigest()
    result = invoke(fixture, expected_companion_digest=digest)
    assert result.status == STATUS_CONSIDERATION
    assert result.inputs is not None
    analysis = result.inputs.analysis
    assert analysis is not None
    assert analysis.overflow_fields == ("unresolved_conflicts",)
    assert analysis.unresolved_conflicts == ()
    assert conflict not in json.dumps(
        dataclasses.asdict(analysis), ensure_ascii=False
    )
    post = post_for(result.inputs, fixture["legacy"]["body"]["question"])
    brief, problem = commissioning.commission_writer_brief(
        post,
        result.inputs.request,
        None,
        analysis,
        result.inputs.companion_digest,
        provenance=result.inputs.provenance,
    )
    assert brief is None and problem == "bounded_analysis_overflow"


def test_no_material_change_with_unresolved_conflicts_remains_invalid():
    fixture = load("no_material_change")
    companion = fixture["companion"]["body"]
    companion["report"]["unresolvedConflicts"] = [
        "Source A and source B disagree on who ordered the change."
    ]
    digest = "sha256:" + hashlib.sha256(
        canonical_json(companion).encode("utf-8")
    ).hexdigest()
    result = invoke(fixture, expected_companion_digest=digest)
    assert_held(result, "outcome_invalid")
    assert "report.unresolvedConflicts" in result.missing_refs


# -- optional search-demand companion context --------------------------------


@pytest.mark.parametrize(
    ("name", "status", "reason"),
    [
        ("search_demand_available", "available", ""),
        ("search_demand_unavailable", "unavailable", "unauthorized"),
        ("search_demand_absent", "absent", "not_provided"),
    ],
)
def test_search_demand_fixtures_are_optional_context_and_never_block(
    name, status, reason
):
    fixture = load(name)
    companion_digest = text_digest(canonical_json(fixture["companion"]["body"]))
    result = invoke(fixture, expected_companion_digest=companion_digest)
    assert result.status == STATUS_CONSIDERATION
    assert result.reason == "findings_for_consideration"
    assert result.search_demand.status == status
    assert result.inputs.search_demand.status == status
    assert result.search_demand.reason == reason
    assert result.inputs.search_demand.reason == reason
    if status == "available":
        assert len(result.search_demand.opportunities) == 2
        first = result.search_demand.opportunities[0]
        assert first.id == "opp_berthing_fees"
        assert first.page_url == "https://example.test/cinderport-inner-harbour-fees"
        assert first.queries == (
            "cinderport berthing fee 2027",
            "cargo barge berthing charges",
        )
        assert first.evidence["impressions"] == 1200
        assert len(result.material.findings) == len(result.inputs.findings)
        # Search demand is audience context, not a source or a finding.
        assert all(
            "bus timetable" not in finding.statement
            for finding in result.material.findings
        )
    else:
        assert result.search_demand.opportunities == ()


def test_malformed_optional_search_demand_is_recorded_invalid_without_blocking():
    fixture = load("search_demand_available")
    fixture["companion"]["body"]["searchDemand"] = {
        "status": "available",
        "source": "crawlseo",
    }
    companion_digest = text_digest(canonical_json(fixture["companion"]["body"]))
    result = invoke(fixture, expected_companion_digest=companion_digest)
    assert result.status == STATUS_CONSIDERATION
    assert result.reason == "findings_for_consideration"
    assert result.inputs.search_demand.status == "invalid"
    assert result.inputs.search_demand.problem == "missing_available_fields"
    assert result.inputs.search_demand.opportunities == ()


# -- optional standing market picture ----------------------------------------


def _standing_picture() -> dict:
    """A provider-shaped picture: citable claims per section, no narrative in v1."""
    empty = []
    claim = {
        "findingId": "mkt_claim:0123456789abcdef01234567",
        "statement": (
            "The published daily stall fee for town-centre pitches is £11 from "
            "1 February 2027."
        ),
        "whatChanged": "",
        "affectedSegments": ["Independent market-stall traders in Northport town centre"],
        "confidence": "medium",
        "sourceRefs": ["ev_standing_daily_fee"],
        "support": [
            {
                "ref": "ev_standing_daily_fee",
                "sourceId": "deepseek:95317cd4f3877c88",
                "url": "https://northport.example/records/market-stall-licence-fee-order-2027",
                "contentHash": (
                    "sha256:6d1e3f4c50b6d62764c7d0109b9db0f589c0988cbda58f2c0bdd0122ebd08ddf"
                ),
                "quote": (
                    "the independent trader daily fee at £11 from 1 February 2027 "
                    "for town-centre pitches"
                ),
                "quoteDigest": (
                    "sha256:6749b9d0e6825e0db3da85332d2771c3b58a98a1d3f259c4b7ead5494be2f39b"
                ),
                "start": 54,
                "end": 138,
                "origin": "City of Northport",
                "role": "issuer",
            }
        ],
        "asOf": "2026-11-02T00:00:00.000Z",
    }
    return {
        "asOf": "2027-04-05T08:55:00.000Z",
        "sections": {
            "state": [claim],
            "thesis": empty,
            "decisionPosition": empty,
            "context": empty,
            "regulation": empty,
            "forces": {"tailwinds": empty, "headwinds": empty},
            "segments": empty,
            "catalog": empty,
        },
        "gaps": [],
        "confidence": "medium",
    }


def test_standing_market_picture_is_optional_companion_context():
    fixture = load("findings")
    fixture["companion"]["body"]["standingMarket"] = _standing_picture()
    companion_digest = text_digest(canonical_json(fixture["companion"]["body"]))
    result = invoke(fixture, expected_companion_digest=companion_digest)
    assert result.status == STATUS_CONSIDERATION
    assert result.reason == "findings_for_consideration"
    assert len(result.inputs.findings) == len(fixture["companion"]["body"]["report"]["findings"])


def test_unknown_companion_envelope_key_still_fails_closed():
    # The optional-key set is the gate: an unlisted sibling key is rejected whole,
    # so a companion carrying a picture the adapter cannot read is never half-read.
    fixture = load("findings")
    fixture["companion"]["body"]["standingPicture"] = _standing_picture()
    companion_digest = text_digest(canonical_json(fixture["companion"]["body"]))
    result = invoke(fixture, expected_companion_digest=companion_digest)
    assert result.status == STATUS_HOLD
    assert result.reason == "companion_invalid"
