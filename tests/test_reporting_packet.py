"""Offline fee milestone for the bounded Q2 -> Q3 reporting packet bridge.

The valid provider fixture was serialized by the real quality-provider
``composeManifest`` and validated there with the ``manifest/1`` Zod contract and
``hashManifest``. These tests have no runtime dependency on that repository.
"""

from __future__ import annotations

import copy
import hashlib
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import pytest

from editorial.models import Source
from editorial.providers.commission import (
    SOURCE_PRIMARY,
    Authority,
    CommissionRequest,
    CoverageItem,
    CoverageSnapshot,
    FactAssertion,
    ReportingObservation,
    RequiredFact,
    Scope,
    OWNERSHIP_EXTERNAL,
    OWNERSHIP_OWN,
)
from editorial.providers.evidence import sources_from_manifest
from editorial.providers.reporting_packet import (
    ELIGIBILITY_OWNER,
    ELIGIBILITY_PRIMARY,
    ManifestExpectation,
    ProvenanceRecord,
    ProvenanceRegistry,
    build_reporting_packet,
    canonical_json,
    hash_manifest,
    observation_id_for,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "reporting_packet" / "fee_manifest.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
FIXTURE_HASH = "sha256:9977a60c9e573ab3938f05422cd1a4dfc21f973a4bf594ce649f713f26e092d1"

TENANT = "fee-desk-demo"
OTHER_TENANT = "other-fee-desk"
SITE = "fees.example.test"
RUN_ID = "run_fee_2027"
FETCHED_DT = datetime(2026, 12, 17, 11, 0, tzinfo=timezone.utc)
EXPIRES_DT = datetime(2027, 1, 16, 9, 0, tzinfo=timezone.utc)
AS_OF = datetime(2026, 12, 17, 13, 0, tzinfo=timezone.utc)
SCOPE = Scope(tenant=TENANT, site=SITE)
TOPIC = "trust-fees:mx-qroo:2027"
GUIDE_ID = "guide_trust_fees"
GUIDE_REVISION = "r7"
COVERAGE_SNAPSHOT_ID = "cov_snapshot_1"
CONTROLLING = Authority("mx-qroo", "enacted-fee-schedule-2027-01-01")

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

GAZETTE_QUOTE = "From 1 January 2027 the trust permit fee is MXN 27,000 per act."
SRE_QUOTE = "The filing fee rises to MXN 13,000 from 2027."
FINANCE_QUOTE = "Official notice: the filing fee is MXN 13,000."
COUNTER_QUOTE = "A later notice lists the filing fee as MXN 14,000."


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    def deny(*_args, **_kwargs):
        raise AssertionError("network is disabled in reporting packet tests")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


def copy_fixture() -> dict:
    return copy.deepcopy(FIXTURE)


def resign(document: dict) -> dict:
    document["hash"] = hash_manifest(document)
    return document


def passage_by_source(document: dict) -> dict[str, dict]:
    return {row["sourceId"]: row for row in document["passages"]}


def passage_id(document: dict, source_id: str) -> str:
    return passage_by_source(document)[source_id]["passageId"]


def offsets(quote: str, text: str) -> tuple[int, int]:
    start = quote.index(text)
    return start, start + len(text)


def record_for_passage(
    row: dict,
    text: str,
    fact: FactAssertion,
    *,
    authority: Authority | None = None,
    root: str = "root_primary",
    eligibility: str = ELIGIBILITY_PRIMARY,
) -> ProvenanceRecord:
    start, end = offsets(row["quote"], text)
    return ProvenanceRecord(
        authority=authority,
        root=root,
        eligibility=eligibility,
        fact=fact,
        quote_start=start,
        quote_end=end,
    )


def default_records(document: dict) -> dict[str, tuple[ProvenanceRecord, ...]]:
    rows = passage_by_source(document)
    records: dict[str, tuple[ProvenanceRecord, ...]] = {}
    if "src_gazette" in rows:
        records[rows["src_gazette"]["passageId"]] = (
            record_for_passage(
                rows["src_gazette"],
                "MXN 27,000",
                TRUST_CURRENT,
                authority=CONTROLLING,
                root="gazette-root",
            ),
        )
    if "src_sre" in rows:
        records[rows["src_sre"]["passageId"]] = (
            record_for_passage(
                rows["src_sre"], "MXN 13,000", FILING_CURRENT, root="sre-root"
            ),
        )
    if "src_finance" in rows:
        records[rows["src_finance"]["passageId"]] = (
            record_for_passage(
                rows["src_finance"], "MXN 13,000", FILING_CURRENT, root="finance-root"
            ),
        )
    return records


def put_record(
    records: dict[str, tuple[ProvenanceRecord, ...]],
    passage_id: str,
    record: ProvenanceRecord,
) -> None:
    records[passage_id] = (record,)


def make_registry(
    document: dict,
    records: dict[str, tuple[ProvenanceRecord, ...]],
    *,
    complete: bool = True,
    scope: Scope = SCOPE,
    manifest_hash: str | None = None,
) -> ProvenanceRegistry:
    return ProvenanceRegistry(
        manifest_hash=document["hash"] if manifest_hash is None else manifest_hash,
        scope=scope,
        records=records,
        complete=complete,
    )


def default_registry(document: dict | None = None, *, complete: bool = True) -> ProvenanceRegistry:
    doc = FIXTURE if document is None else document
    return make_registry(doc, default_records(doc), complete=complete)


def expectation(document: dict | None = None, **overrides) -> ManifestExpectation:
    doc = FIXTURE if document is None else document
    values = {
        "manifest_id": doc["id"],
        "manifest_hash": doc["hash"],
        "tenant_id": doc["tenantId"],
        "site_id": doc["siteId"],
        "purpose": doc["purpose"],
        "created_at": doc["createdAt"],
        "expires_at": doc["expiresAt"],
        "selected_run_ids": tuple(ref["runId"] for ref in doc["pins"]["research"]),
    }
    values.update(overrides)
    return ManifestExpectation(**values)


def coverage_snapshot(
    facts: tuple[FactAssertion, ...] = OLD_FACTS,
    *,
    complete: bool = True,
) -> CoverageSnapshot:
    return CoverageSnapshot(
        snapshot_id=COVERAGE_SNAPSHOT_ID,
        revision="cov_rev_7",
        scope=SCOPE,
        items=(
            CoverageItem(
                canonical_id=GUIDE_ID,
                revision=GUIDE_REVISION,
                topic_identity=TOPIC,
                facts=facts,
                aliases=("Trust fees: what buyers pay", "Tarifas del fideicomiso"),
                locales=("en", "es-419"),
                adapters=("wix_blog",),
            ),
        ),
        complete=complete,
    )


def default_required() -> tuple[RequiredFact, ...]:
    return (
        RequiredFact(
            "trust_permit_fee",
            OWNERSHIP_EXTERNAL,
            scope="mx-qroo",
            controlling_authority=CONTROLLING,
        ),
        RequiredFact("filing_fee", OWNERSHIP_EXTERNAL, scope="mx-qroo"),
    )


def single_trust_required() -> tuple[RequiredFact, ...]:
    return (
        RequiredFact(
            "trust_permit_fee",
            OWNERSHIP_EXTERNAL,
            scope="mx-qroo",
            controlling_authority=CONTROLLING,
        ),
    )


def request(
    *,
    observations: tuple[ReportingObservation, ...] = (),
    coverage: CoverageSnapshot | None = None,
    required: tuple[RequiredFact, ...] | None = None,
    scope: Scope = SCOPE,
    as_of: datetime = AS_OF,
    evidence_snapshot_id: str = FIXTURE["id"],
) -> CommissionRequest:
    return CommissionRequest(
        scope=scope,
        reader_question="Which trust permit fees change on 1 January 2027?",
        topic_identity=TOPIC,
        required_facts=default_required() if required is None else required,
        coverage=coverage_snapshot() if coverage is None else coverage,
        observations=observations,
        evidence_snapshot_id=evidence_snapshot_id,
        coverage_snapshot_id=COVERAGE_SNAPSHOT_ID,
        as_of=as_of,
    )


def build(
    document: dict | None = None,
    *,
    request_object: CommissionRequest | None = None,
    registry: ProvenanceRegistry | None = None,
    expected: ManifestExpectation | None = None,
):
    doc = copy_fixture() if document is None else document
    return build_reporting_packet(
        doc,
        expected=expectation(doc) if expected is None else expected,
        request=request() if request_object is None else request_object,
        provenance=default_registry(doc) if registry is None else registry,
    )


def passage_row(
    source_id: str,
    quote: str,
    *,
    passage_id_value: str,
    run_id: str | None = RUN_ID,
    kind: str = "research",
    internal: bool = False,
) -> dict:
    return {
        "passageId": passage_id_value,
        "runId": run_id,
        "sourceId": source_id,
        "kind": kind,
        "url": f"https://evidence.example.test/{source_id}",
        "title": f"Fee notice {source_id}",
        "publisher": "Official fee desk",
        "publishedAt": "2026-12-15T00:00:00Z",
        "fetchedAt": "2026-12-17T11:00:00Z",
        "contentHash": "sha256:" + hashlib.sha256(source_id.encode()).hexdigest(),
        "language": "en",
        "quote": quote,
        "internalUseOnly": internal,
    }


def test_provider_fixture_is_valid_and_hash_matches_provider_rules():
    assert canonical_json({"z": 1, "a": {"y": 2, "b": 3}}) == '{"a":{"b":3,"y":2},"z":1}'
    assert canonical_json([{"b": 1, "a": 2}]) == '[{"a":2,"b":1}]'
    assert hash_manifest(FIXTURE) == FIXTURE["hash"] == FIXTURE_HASH

    # Reordered object keys do not change the canonical digest.
    reordered = {
        key: FIXTURE[key]
        for key in reversed(list(FIXTURE.keys()))
    }
    assert hash_manifest(reordered) == FIXTURE_HASH

    packet = build(request_object=request(coverage=coverage_snapshot(OLD_FACTS)))
    assert packet.hold is None
    assert packet.decision is not None
    assert packet.decision.disposition == "update_existing"


def test_fee_milestone_update_selects_compact_pinned_sources():
    packet = build()

    assert packet.hold is None
    assert packet.decision is not None
    decision = packet.decision
    assert decision.disposition == "update_existing"
    assert decision.reason == "update_existing_fact_differs"
    assert decision.target_id == GUIDE_ID
    assert decision.target_revision == GUIDE_REVISION
    assert decision.missing_refs == ("fact:filing_fee", "fact:trust_permit_fee")
    assert packet.packet_digest.startswith("sha256:")
    assert len(packet.packet_digest) == 7 + 64

    expected_ids = (
        passage_id(FIXTURE, "src_finance"),
        passage_id(FIXTURE, "src_gazette"),
        passage_id(FIXTURE, "src_sre"),
    )
    assert packet.selected_passage_ids == expected_ids
    assert [source.id for source in packet.sources] == [
        "src_finance",
        "src_gazette",
        "src_sre",
    ]
    assert all(isinstance(source, Source) for source in packet.sources)
    gazette = next(source for source in packet.sources if source.id == "src_gazette")
    assert gazette.passage_ids == [passage_id(FIXTURE, "src_gazette")]
    assert gazette.passages == [GAZETTE_QUOTE]
    assert gazette.text == GAZETTE_QUOTE
    assert gazette.url == "https://evidence.example.test/src_gazette"
    assert gazette.sha256 == "sha256:" + hashlib.sha256(b"src_gazette").hexdigest()
    assert gazette.excerpt_digest.startswith("excerpt/1:sha256:")

    selected = copy_fixture()
    selected["passages"] = [
        row
        for row in selected["passages"]
        if row["passageId"] in packet.selected_passage_ids
    ]
    adapter_sources, summary = sources_from_manifest(selected)
    assert summary["skipped_passages"] == 0
    assert summary["internal_withheld"] == 0
    assert [source.model_dump() for source in adapter_sources] == [
        source.model_dump() for source in packet.sources
    ]
    assert [source.text for source in adapter_sources] == [
        source.text for source in packet.sources
    ]


def test_fee_milestone_skip_and_coverage_vs_reporting_distinction():
    update_packet = build(request_object=request(coverage=coverage_snapshot(OLD_FACTS)))
    skip_packet = build(request_object=request(coverage=coverage_snapshot(CURRENT_FACTS)))

    assert update_packet.decision is not None
    assert skip_packet.decision is not None
    assert update_packet.decision.disposition == "update_existing"
    assert skip_packet.decision.disposition == "skip"
    assert skip_packet.decision.reason == "skip_coverage_current"
    assert skip_packet.decision.target_id == ""
    assert update_packet.decision.input_digest != skip_packet.decision.input_digest
    assert update_packet.packet_digest != skip_packet.packet_digest
    assert [source.id for source in update_packet.sources] == [
        source.id for source in skip_packet.sources
    ]


def test_fee_milestone_missing_primary_goes_to_policy_needs_reporting():
    document = copy_fixture()
    removed_id = passage_id(document, "src_gazette")
    document["passages"] = [
        row for row in document["passages"] if row["sourceId"] != "src_gazette"
    ]
    resign(document)
    records = default_records(document)
    assert removed_id not in records

    packet = build(
        document,
        registry=make_registry(document, records),
    )

    assert packet.hold is None
    assert packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"
    assert packet.decision.missing_refs == ("fact:trust_permit_fee",)
    assert [source.id for source in packet.sources] == ["src_finance", "src_sre"]


def test_fee_milestone_contradicted_includes_registered_counterevidence():
    document = copy_fixture()
    document["passages"].append(
        passage_row("src_counter", COUNTER_QUOTE, passage_id_value="pass_counter")
    )
    resign(document)
    records = default_records(document)
    counter = next(row for row in document["passages"] if row["sourceId"] == "src_counter")
    put_record(
        records,
        counter["passageId"],
        record_for_passage(
            counter,
            "MXN 14,000",
            FactAssertion("filing_fee", "MXN 14,000", "mx-qroo", "from 2027-01-01"),
            root="counter-root",
        ),
    )

    packet = build(
        document,
        registry=make_registry(document, records),
    )

    assert packet.hold is None
    assert packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "contradictory_reporting"
    refs = packet.decision.missing_refs
    assert any(ref.startswith(f"observation:{counter['passageId']}:") for ref in refs)
    assert any(ref.startswith(f"observation:{passage_id(document, 'src_sre')}:") for ref in refs)
    assert any(ref.startswith(f"observation:{passage_id(document, 'src_finance')}:") for ref in refs)
    assert "src_counter" in [source.id for source in packet.sources]
    assert counter["passageId"] in packet.selected_passage_ids


def test_supplied_observations_cannot_omit_counterevidence_or_rewrite_binding():
    document = copy_fixture()
    document["passages"].append(
        passage_row("src_counter", COUNTER_QUOTE, passage_id_value="pass_counter")
    )
    resign(document)
    records = default_records(document)
    rows = passage_by_source(document)
    counter_row = rows["src_counter"]
    put_record(
        records,
        counter_row["passageId"],
        record_for_passage(
            counter_row,
            "MXN 14,000",
            FactAssertion("filing_fee", "MXN 14,000", "mx-qroo", "from 2027-01-01"),
            root="counter-root",
        ),
    )
    packet_registry = make_registry(document, records)

    def obs(row: dict, record: ProvenanceRecord) -> ReportingObservation:
        return ReportingObservation(
            observation_id=observation_id_for(row["passageId"], record),
            scope=SCOPE,
            fact=record.fact,
            source_kind=SOURCE_PRIMARY,
            source_id=row["sourceId"],
            passage_refs=(row["passageId"],),
            observed_at=FETCHED_DT,
            fresh_until=EXPIRES_DT,
            evidence_snapshot_id=FIXTURE["id"],
            coverage_snapshot_id=COVERAGE_SNAPSHOT_ID,
            provenance_root=record.root,
            source_url=row["url"],
            authority=record.authority,
        )

    gazette_record = records[rows["src_gazette"]["passageId"]][0]
    sre_record = records[rows["src_sre"]["passageId"]][0]
    finance_record = records[rows["src_finance"]["passageId"]][0]
    counter_record = records[counter_row["passageId"]][0]
    base_obs = (
        obs(rows["src_gazette"], gazette_record),
        obs(rows["src_sre"], sre_record),
        obs(rows["src_finance"], finance_record),
    )
    omitted = build(
        document,
        request_object=request(observations=base_obs),
        registry=packet_registry,
    )
    assert omitted.hold is not None
    assert omitted.hold.reason == "counterevidence_omitted"
    assert omitted.hold.missing_refs == (
        f"observation:{observation_id_for(counter_row['passageId'], counter_record)}",
    )

    exact = build(
        document,
        request_object=request(
            observations=base_obs + (obs(counter_row, counter_record),)
        ),
        registry=packet_registry,
    )
    derived = build(document, registry=packet_registry)
    assert exact.hold is None
    assert exact.decision == derived.decision
    assert exact.packet_digest == derived.packet_digest

    rewritten_record = records[rows["src_sre"]["passageId"]][0]
    rewritten = build(
        document,
        request_object=request(
            observations=(
                base_obs[0],
                ReportingObservation(
                    observation_id=observation_id_for(
                        rows["src_sre"]["passageId"], rewritten_record
                    ),
                    scope=SCOPE,
                    fact=TRUST_CURRENT,
                    source_kind=SOURCE_PRIMARY,
                    source_id=rows["src_sre"]["sourceId"],
                    passage_refs=(rows["src_sre"]["passageId"],),
                    observed_at=FETCHED_DT,
                    fresh_until=EXPIRES_DT,
                    evidence_snapshot_id=FIXTURE["id"],
                    coverage_snapshot_id=COVERAGE_SNAPSHOT_ID,
                    provenance_root=rewritten_record.root,
                    source_url=rows["src_sre"]["url"],
                    authority=None,
                ),
            )
        ),
        registry=packet_registry,
    )
    assert rewritten.hold is not None
    assert rewritten.hold.reason in {"observation_mismatch", "counterevidence_omitted"}


def test_manifest_time_window_rejects_future_created_and_expired_manifest():
    # fetchedAt is 11:00, earlier than assessment 11:30, but createdAt is 12:00.
    early_as_of = datetime(2026, 12, 17, 11, 30, tzinfo=timezone.utc)
    packet = build(request_object=request(as_of=early_as_of))
    assert packet.hold is not None
    assert packet.hold.reason == "manifest_not_yet_valid"
    assert packet.hold.missing_refs == ("manifest.createdAt",)
    assert packet.sources == ()
    assert packet.decision is None

    stale_as_of = datetime(2027, 1, 17, 0, 0, tzinfo=timezone.utc)
    packet = build(request_object=request(as_of=stale_as_of))
    assert packet.hold is not None
    assert packet.hold.reason == "manifest_expired"
    assert packet.hold.missing_refs == ("manifest.expiresAt",)
    assert packet.sources == ()
    assert packet.decision is None

    # A future createdAt with a valid later expiry also fails closed.
    future = copy_fixture()
    future["createdAt"] = "2026-12-18T12:00:00Z"
    future["expiresAt"] = "2027-01-17T12:00:00Z"
    resign(future)
    packet = build(future)
    assert packet.hold is not None
    assert packet.hold.reason == "manifest_not_yet_valid"
    assert packet.hold.missing_refs == ("manifest.createdAt",)


def test_fee_milestone_wrong_tenant_and_pins_context_identity_hold():
    document = copy_fixture()
    document["tenantId"] = OTHER_TENANT
    document["pins"]["context"]["tenantId"] = OTHER_TENANT
    resign(document)
    packet = build(document, expected=expectation())
    assert packet.hold is not None
    assert packet.hold.reason == "cross_tenant_input"
    assert "manifest.tenantId" in packet.hold.missing_refs
    assert packet.sources == () and packet.decision is None

    other_request = request(scope=Scope(tenant=OTHER_TENANT, site=SITE))
    packet = build(request_object=other_request)
    assert packet.hold is not None
    assert packet.hold.reason == "cross_tenant_input"

    bad_context_tenant = copy_fixture()
    bad_context_tenant["pins"]["context"]["tenantId"] = OTHER_TENANT
    resign(bad_context_tenant)
    packet = build(bad_context_tenant)
    assert packet.hold is not None
    assert packet.hold.reason == "cross_tenant_input"
    assert packet.hold.missing_refs == ("pins.context.tenantId",)

    bad_context_site = copy_fixture()
    bad_context_site["pins"]["context"]["siteId"] = "other.example.test"
    resign(bad_context_site)
    packet = build(bad_context_site)
    assert packet.hold is not None
    assert packet.hold.reason == "manifest_identity_mismatch"
    assert packet.hold.missing_refs == ("pins.context.siteId",)


def test_fee_milestone_invented_passage_holds_in_registry_and_observations():
    records = default_records(FIXTURE)
    invented_record = ProvenanceRecord(
        authority=CONTROLLING,
        root="invented-root",
        eligibility=ELIGIBILITY_PRIMARY,
        fact=FactAssertion("trust_permit_fee", "MXN 99,000", "mx-qroo", "from 2027-01-01"),
        quote_start=0,
        quote_end=10,
    )
    records["pass_invented"] = (invented_record,)
    packet = build(registry=make_registry(FIXTURE, records))
    assert packet.hold is not None
    assert packet.hold.reason == "invented_passage"
    assert packet.hold.missing_refs == ("passage:pass_invented",)

    supplied = request(
        observations=(
            ReportingObservation(
                observation_id="invented",
                scope=SCOPE,
                fact=TRUST_CURRENT,
                source_kind=SOURCE_PRIMARY,
                source_id="src_invented",
                passage_refs=("pass_invented",),
                observed_at=FETCHED_DT,
                fresh_until=EXPIRES_DT,
                evidence_snapshot_id=FIXTURE_HASH,
                coverage_snapshot_id=COVERAGE_SNAPSHOT_ID,
                provenance_root="invented-root",
                source_url="https://evidence.example.test/src_invented",
                authority=CONTROLLING,
            ),
        )
    )
    observation_packet = build(request_object=supplied)
    assert observation_packet.hold is not None
    assert observation_packet.hold.reason == "invented_passage"
    assert observation_packet.hold.missing_refs == ("passage:pass_invented",)


def test_fee_milestone_199_own_pages_plus_controlling_source_stays_compact():
    document = copy_fixture()
    records = default_records(document)
    own_quote = "Own page repeats the current trust permit fee MXN 27,000."
    for index in range(199):
        source_id = f"own_src_{index:03d}"
        row = passage_row(
            source_id,
            own_quote,
            passage_id_value=f"own_page_{index:03d}",
            run_id=None,
            kind="crawl",
        )
        document["passages"].append(row)
        # Explicitly screened irrelevant: no invented fact record is required.
        records[row["passageId"]] = ()
    resign(document)
    registry = make_registry(document, records)

    packet = build(
        document,
        request_object=request(
            coverage=coverage_snapshot((TRUST_OLD,)),
            required=single_trust_required(),
        ),
        registry=registry,
    )

    assert packet.hold is None
    assert packet.decision is not None
    assert packet.decision.disposition == "update_existing"
    assert packet.decision.reason == "update_existing_fact_differs"
    assert packet.selected_passage_ids == (passage_id(document, "src_gazette"),)
    assert [source.id for source in packet.sources] == ["src_gazette"]
    assert packet.sources[0].text == GAZETTE_QUOTE


def test_crawl_and_owner_records_are_never_external_primary_proof():
    # A crawl passage may not be external proof even if the registry says primary.
    document = copy_fixture()
    document["passages"] = [
        row for row in document["passages"] if row["sourceId"] != "src_gazette"
    ]
    crawl_row = passage_row(
        "src_gazette",
        GAZETTE_QUOTE,
        passage_id_value="crawl_gazette",
        run_id=None,
        kind="crawl",
    )
    document["passages"].append(crawl_row)
    resign(document)
    records = default_records(document)
    put_record(
        records,
        crawl_row["passageId"],
        record_for_passage(
            crawl_row,
            "MXN 27,000",
            TRUST_CURRENT,
            authority=CONTROLLING,
            root="gazette-root",
            eligibility=ELIGIBILITY_PRIMARY,
        ),
    )
    packet = build(
        document,
        request_object=request(required=single_trust_required()),
        registry=make_registry(document, records),
    )
    assert packet.hold is None
    assert packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"
    assert packet.sources == ()

    # Owner eligibility cannot be promoted to external proof.
    records = default_records(FIXTURE)
    gazette_id = passage_id(FIXTURE, "src_gazette")
    put_record(
        records,
        gazette_id,
        record_for_passage(
            passage_by_source(FIXTURE)["src_gazette"],
            "MXN 27,000",
            TRUST_CURRENT,
            authority=CONTROLLING,
            root="gazette-root",
            eligibility=ELIGIBILITY_OWNER,
        ),
    )
    packet = build(
        request_object=request(required=single_trust_required()),
        registry=make_registry(FIXTURE, records),
    )
    assert packet.hold is None
    assert packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"
    assert packet.sources == ()

    # Crawl owner evidence is allowed for an own required fact.
    own_fact = FactAssertion("own_consultation_fee", "USD 120", "site", "standard")
    own_document = copy_fixture()
    own_quote = "Our consultation fee is USD 120 for a standard review."
    own_row = passage_row(
        "src_owner",
        own_quote,
        passage_id_value="crawl_owner",
        run_id=None,
        kind="crawl",
    )
    own_document["passages"] = [own_row]
    own_document["pins"]["research"] = []
    resign(own_document)
    own_registry = make_registry(
        own_document,
        {
            own_row["passageId"]: (
                record_for_passage(
                    own_row,
                    "USD 120",
                    own_fact,
                    root="owner-root",
                    eligibility=ELIGIBILITY_OWNER,
                ),
            )
        },
    )
    own_packet = build(
        own_document,
        request_object=request(
            required=(RequiredFact("own_consultation_fee", OWNERSHIP_OWN, scope="site"),),
            coverage=coverage_snapshot((own_fact,)),
            evidence_snapshot_id=own_document["hash"],
        ),
        registry=own_registry,
    )
    assert own_packet.hold is None
    assert own_packet.decision is not None
    assert own_packet.decision.disposition == "skip"
    assert [source.id for source in own_packet.sources] == ["src_owner"]


def test_withdrawn_and_conflicted_owner_fields_are_blocked_including_crawl():
    # withdrawn is a list of business fields only, never passage ids.
    bad = copy_fixture()
    bad["withdrawn"] = [passage_id(bad, "src_gazette")]
    resign(bad)
    packet = build(bad)
    assert packet.hold is not None
    assert packet.hold.reason == "manifest_invalid"
    assert packet.hold.missing_refs == ("manifest.withdrawn",)

    # A withdrawn field cannot also be resolved in business.
    bad = copy_fixture()
    bad["business"]["differentiators"] = copy.deepcopy(
        bad["business"]["businessName"]
    )
    bad["business"]["differentiators"]["value"] = "Old differentiator"
    resign(bad)
    packet = build(bad)
    assert packet.hold is not None
    assert packet.hold.reason == "withdrawn_field_resurrection"
    assert packet.hold.missing_refs == ("business.differentiators",)

    # A crawl passage claiming a withdrawn business field is blocked.
    document = copy_fixture()
    crawl_row = passage_row(
        "src_crawl",
        "We offer a withdrawn differentiator.",
        passage_id_value="crawl_differentiators",
        run_id=None,
        kind="crawl",
    )
    document["passages"].append(crawl_row)
    resign(document)
    records = default_records(document)
    put_record(
        records,
        crawl_row["passageId"],
        record_for_passage(
            crawl_row,
            "withdrawn",
            FactAssertion("differentiators", "Old differentiator", "site", ""),
            root="crawl-root",
            eligibility=ELIGIBILITY_OWNER,
        ),
    )
    packet = build(
        document,
        registry=make_registry(document, records),
    )
    assert packet.hold is not None
    assert packet.hold.reason == "withdrawn_field_resurrection"
    assert packet.hold.missing_refs == (f"passage:{crawl_row['passageId']}",)

    # A conflicted business field cannot be resolved in business.
    bad = copy_fixture()
    bad["conflicts"] = [
        {
            "field": "services",
            "statements": [
                {"sourceId": "msg_a", "value": "A", "status": "owner_confirmed"},
                {"sourceId": "msg_b", "value": "B", "status": "owner_confirmed"},
            ],
        }
    ]
    resign(bad)
    packet = build(bad)
    assert packet.hold is not None
    assert packet.hold.reason == "conflicted_field_resurrection"
    assert packet.hold.missing_refs == ("business.services",)

    # Nor may a crawl passage resurrect a conflicted owner field.
    document = copy_fixture()
    del document["business"]["services"]
    document["conflicts"] = [
        {
            "field": "services",
            "statements": [
                {"sourceId": "msg_a", "value": "A", "status": "owner_confirmed"},
                {"sourceId": "msg_b", "value": "B", "status": "owner_confirmed"},
            ],
        }
    ]
    crawl_row = passage_row(
        "src_crawl",
        "We offer a conflicted service list.",
        passage_id_value="crawl_services",
        run_id=None,
        kind="crawl",
    )
    document["passages"].append(crawl_row)
    resign(document)
    records = default_records(document)
    put_record(
        records,
        crawl_row["passageId"],
        record_for_passage(
            crawl_row,
            "conflicted",
            FactAssertion("services", "A", "site", ""),
            root="crawl-root",
            eligibility=ELIGIBILITY_OWNER,
        ),
    )
    packet = build(
        document,
        registry=make_registry(document, records),
    )
    assert packet.hold is not None
    assert packet.hold.reason == "conflicted_field_resurrection"
    assert packet.hold.missing_refs == (f"passage:{crawl_row['passageId']}",)


def test_manifest_contract_rejection_and_hash_recomputation():
    # A mutated quote with the old hash must hold.
    mutated = copy_fixture()
    mutated["passages"][0]["quote"] = mutated["passages"][0]["quote"] + "!"
    packet = build(mutated, expected=expectation(mutated))
    assert packet.hold is not None
    assert packet.hold.reason == "manifest_hash_mismatch"
    assert packet.hold.missing_refs == ("manifest.hash",)
    assert packet.sources == ()

    # Unknown contract fields and invalid enums are rejected.
    bad = copy_fixture()
    bad["extra"] = True
    resign(bad)
    packet = build(bad)
    assert packet.hold is not None
    assert packet.hold.reason == "manifest_invalid"
    assert packet.hold.missing_refs == ("manifest",)

    bad = copy_fixture()
    bad["passages"][0]["kind"] = "owner"
    resign(bad)
    packet = build(bad)
    assert packet.hold is not None
    assert packet.hold.reason == "manifest_invalid"
    assert packet.hold.missing_refs == ("manifest.passages[0].kind",)

    # Exact identity: expected fields must match the manifest.
    for mutate, ref in (
        (lambda doc: doc.update(id="m_other"), "manifest.id"),
        (
            lambda doc: doc.update(hash="sha256:" + "b" * 64),
            "manifest.hash",
        ),
        (lambda doc: doc.update(siteId="other.example.test"), "manifest.siteId"),
        (lambda doc: doc.update(purpose="article"), "manifest.purpose"),
        (
            lambda doc: doc.update(createdAt="2026-12-17T12:00:01Z"),
            "manifest.createdAt",
        ),
    ):
        doc = copy_fixture()
        mutate(doc)
        packet = build(doc, expected=expectation())
        assert packet.hold is not None
        assert packet.hold.reason == "manifest_identity_mismatch", ref
        assert ref in packet.hold.missing_refs


def test_pins_research_and_passage_run_ids_match_expected_runs():
    packet = build(expected=expectation(selected_run_ids=("run_other",)))
    assert packet.hold is not None
    assert packet.hold.reason == "run_selection_mismatch"

    # Passage citing a run not pinned by the manifest.
    document = copy_fixture()
    document["passages"][0]["runId"] = "run_unselected"
    resign(document)
    packet = build(document)
    assert packet.hold is not None
    assert packet.hold.reason == "run_selection_mismatch"
    assert "run:run_unselected" in packet.hold.missing_refs

    # A pinned run with no passage cannot claim evidence the manifest lacks.
    document = copy_fixture()
    document["pins"]["research"].append(
        {
            "runId": "run_extra",
            "purpose": "guide",
            "status": "completed",
            "finishedAt": "2026-12-17T11:15:00Z",
            "costUsd": 0.1,
        }
    )
    resign(document)
    packet = build(document)
    assert packet.hold is not None
    assert packet.hold.reason == "run_selection_mismatch"
    assert packet.hold.missing_refs == ("run:run_extra",)


def test_truncation_gaps_fail_closed():
    for field in ("excerpt_truncated", "passages_truncated"):
        document = copy_fixture()
        document["gaps"] = [{"field": field, "why": "evidence was clipped"}]
        resign(document)
        packet = build(document)
        assert packet.hold is not None
        assert packet.hold.reason == field
        assert packet.hold.missing_refs == (f"gap:{field}",)
        assert packet.sources == ()
        assert packet.decision is None

    document = copy_fixture()
    document["gaps"] = [
        {"field": "excerpt_truncated", "why": "clip"},
        {"field": "passages_truncated", "why": "cap"},
    ]
    resign(document)
    packet = build(document)
    assert packet.hold is not None
    assert packet.hold.reason == "excerpt_truncated"
    assert packet.hold.missing_refs == (
        "gap:excerpt_truncated",
        "gap:passages_truncated",
    )


def test_registry_completeness_is_explicit_and_covers_every_passage():
    packet = build(registry=default_registry(FIXTURE, complete=False))
    assert packet.hold is not None
    assert packet.hold.reason == "registry_incomplete"
    assert packet.hold.missing_refs == ("provenance.complete",)

    records = default_records(FIXTURE)
    missing_id = passage_id(FIXTURE, "src_gazette")
    del records[missing_id]
    packet = build(registry=make_registry(FIXTURE, records))
    assert packet.hold is not None
    assert packet.hold.reason == "registry_incomplete"
    assert packet.hold.missing_refs == (f"passage:{missing_id}",)

    packet = build(registry=default_records(FIXTURE))  # raw mapping is not a registry
    assert packet.hold is not None
    assert packet.hold.reason == "invalid_provenance"


def test_internal_use_exclusion_and_excluded_counterevidence_fail_closed():
    document = copy_fixture()
    gazette_id = passage_id(document, "src_gazette")
    for row in document["passages"]:
        if row["passageId"] == gazette_id:
            row["internalUseOnly"] = True
    resign(document)
    packet = build(document)
    assert packet.hold is None
    assert packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"
    assert "src_gazette" not in [source.id for source in packet.sources]

    document = copy_fixture()
    counter_row = passage_row(
        "src_counter",
        COUNTER_QUOTE,
        passage_id_value="pass_counter",
        internal=True,
    )
    document["passages"].append(counter_row)
    resign(document)
    records = default_records(document)
    put_record(
        records,
        counter_row["passageId"],
        record_for_passage(
            counter_row,
            "MXN 14,000",
            FactAssertion("filing_fee", "MXN 14,000", "mx-qroo", "from 2027-01-01"),
            root="counter-root",
        ),
    )
    packet = build(
        document,
        registry=make_registry(document, records),
    )
    assert packet.hold is not None
    assert packet.hold.reason == "counterevidence_excluded"
    assert packet.hold.missing_refs == (f"passage:{counter_row['passageId']}",)
    assert packet.sources == ()


def test_one_passage_can_bind_multiple_facts_with_one_source_excerpt():
    document = copy_fixture()
    records = default_records(document)
    gazette = passage_by_source(document)["src_gazette"]
    gazette_id = gazette["passageId"]
    effective = FactAssertion("trust_fee_effective_date", "2027-01-01", "mx-qroo", "")
    records[gazette_id] = records[gazette_id] + (
        record_for_passage(
            gazette,
            "1 January 2027",
            effective,
            authority=CONTROLLING,
            root="gazette-root",
        ),
    )
    registry = make_registry(document, records)
    required = default_required() + (
        RequiredFact(
            "trust_fee_effective_date",
            OWNERSHIP_EXTERNAL,
            scope="mx-qroo",
            controlling_authority=CONTROLLING,
        ),
    )
    coverage = coverage_snapshot((TRUST_CURRENT, FILING_CURRENT, effective))

    packet = build(
        document,
        request_object=request(required=required, coverage=coverage),
        registry=registry,
    )

    assert packet.hold is None
    assert packet.decision is not None
    assert packet.decision.disposition == "skip"
    gazette_sources = [source for source in packet.sources if source.id == "src_gazette"]
    assert len(gazette_sources) == 1
    assert gazette_sources[0].passage_ids == [gazette_id]
    assert gazette_sources[0].passages == [GAZETTE_QUOTE]
    assert packet.selected_passage_ids.count(gazette_id) == 1
    assert len(packet.selected_passage_ids) == len(set(packet.selected_passage_ids))


def test_conflicting_amounts_on_one_passage_get_distinct_observation_ids():
    document = copy_fixture()
    records = default_records(document)
    gazette = passage_by_source(document)["src_gazette"]
    gazette_id = gazette["passageId"]
    records[gazette_id] = records[gazette_id] + (
        record_for_passage(
            gazette,
            "MXN 27,000",
            FactAssertion(
                "trust_permit_fee", "MXN 31,000", "mx-qroo", "from 2027-01-01"
            ),
            authority=CONTROLLING,
            root="gazette-root",
        ),
    )
    registry = make_registry(document, records)

    first = build(registry=registry)
    second = build(registry=registry)

    assert first.hold is None and second.hold is None
    assert first.decision is not None and second.decision is not None
    assert first.decision.disposition == "needs_reporting"
    assert first.decision.reason == "contradictory_reporting"
    observation_refs = [
        ref for ref in first.decision.missing_refs if ref.startswith("observation:")
    ]
    assert len(observation_refs) == 2
    assert len(set(observation_refs)) == 2
    assert all(ref.startswith(f"observation:{gazette_id}:") for ref in observation_refs)
    assert first.decision.missing_refs == second.decision.missing_refs
    assert len([s for s in first.sources if s.id == "src_gazette"]) == 1
    assert first.selected_passage_ids.count(gazette_id) == 1


def test_registry_binding_rejects_stale_hash_and_wrong_scope():
    old_registry = default_registry(FIXTURE)
    altered = copy_fixture()
    altered["passages"][0]["quote"] += " Extra."
    resign(altered)

    packet = build(altered, registry=old_registry)
    assert packet.hold is not None
    assert packet.hold.reason == "registry_hash_mismatch"
    assert packet.hold.missing_refs == ("provenance.manifest_hash",)
    assert packet.sources == () and packet.decision is None

    wrong_tenant = make_registry(
        FIXTURE,
        default_records(FIXTURE),
        scope=Scope(tenant=OTHER_TENANT, site=SITE),
    )
    packet = build(registry=wrong_tenant)
    assert packet.hold is not None
    assert packet.hold.reason == "cross_tenant_input"
    assert packet.hold.missing_refs == ("provenance.scope",)

    wrong_site = make_registry(
        FIXTURE,
        default_records(FIXTURE),
        scope=Scope(tenant=TENANT, site="other.example.test"),
    )
    packet = build(registry=wrong_site)
    assert packet.hold is not None
    assert packet.hold.reason == "scope_mismatch"
    assert packet.hold.missing_refs == ("provenance.scope",)


def test_quote_slices_digest_and_snapshot_identity():
    baseline = build()
    assert baseline.packet_digest == build().packet_digest

    beyond = default_records(FIXTURE)
    gazette_id = passage_id(FIXTURE, "src_gazette")
    original = beyond[gazette_id][0]
    beyond[gazette_id] = (
        ProvenanceRecord(
            authority=original.authority,
            root=original.root,
            eligibility=original.eligibility,
            fact=original.fact,
            quote_start=0,
            quote_end=len(GAZETTE_QUOTE) + 1,
        ),
    )
    packet = build(registry=make_registry(FIXTURE, beyond))
    assert packet.hold is not None
    assert packet.hold.reason == "invalid_quote_slice"
    assert packet.hold.missing_refs == (f"passage:{gazette_id}.quote_offsets",)

    # Whitespace-only slice is invalid.
    document = copy_fixture()
    row = passage_by_source(document)["src_gazette"]
    row["quote"] = "Fee:   MXN 27,000."
    resign(document)
    records = default_records(document)
    put_record(
        records,
        row["passageId"],
        ProvenanceRecord(
            authority=CONTROLLING,
            root="gazette-root",
            eligibility=ELIGIBILITY_PRIMARY,
            fact=TRUST_CURRENT,
            quote_start=5,
            quote_end=7,
        ),
    )
    packet = build(
        document,
        expected=expectation(document),
        registry=make_registry(document, records),
    )
    assert packet.hold is not None
    assert packet.hold.reason == "invalid_quote_slice"

    # Changing actual content (and re-pinning its provider hash) changes digest.
    changed_document = copy_fixture()
    changed_document["passages"][0]["quote"] += " Extra."
    resign(changed_document)
    changed_records = default_records(changed_document)
    changed_packet = build(
        changed_document,
        registry=make_registry(changed_document, changed_records),
    )
    assert changed_packet.hold is None
    assert changed_packet.packet_digest != baseline.packet_digest

    changed_fact = default_records(FIXTURE)
    original = changed_fact[gazette_id][0]
    changed_fact[gazette_id] = (
        ProvenanceRecord(
            authority=original.authority,
            root=original.root,
            eligibility=original.eligibility,
            fact=FactAssertion(
                "trust_permit_fee", "MXN 27,001", "mx-qroo", "from 2027-01-01"
            ),
            quote_start=original.quote_start,
            quote_end=original.quote_end,
        ),
    )
    packet = build(registry=make_registry(FIXTURE, changed_fact))
    assert packet.packet_digest != baseline.packet_digest

    wrong_snapshot = build(
        request_object=request(evidence_snapshot_id="sha256:" + "c" * 64)
    )
    assert wrong_snapshot.hold is not None
    assert wrong_snapshot.hold.reason == "snapshot_mismatch"
    assert wrong_snapshot.hold.missing_refs == ("evidence_snapshot_id",)

    # Manifest id is also an exact evidence snapshot identity.
    by_id = build(
        request_object=request(evidence_snapshot_id=FIXTURE["id"])
    )
    assert by_id.hold is None
    assert by_id.decision is not None


def test_manifest_passage_quote_bound_is_12000_and_fails_closed():
    from editorial.models import (
        PASSAGE_CHAR_LIMIT,
        PASSAGE_TOTAL_CHAR_LIMIT,
    )

    document = copy_fixture()
    row = passage_by_source(document)["src_gazette"]
    original = row["quote"]
    row["quote"] = original + " " + "x" * (
        PASSAGE_CHAR_LIMIT - len(original) - 1
    )
    assert len(row["quote"]) == PASSAGE_CHAR_LIMIT
    resign(document)
    packet = build(
        document,
        registry=make_registry(document, default_records(document)),
    )
    assert packet.hold is None and packet.decision is not None
    gazette = next(source for source in packet.sources if source.id == "src_gazette")
    assert gazette.passages == [row["quote"]]

    over = copy_fixture()
    over_row = passage_by_source(over)["src_gazette"]
    over_row["quote"] = original + " " + "y" * (
        PASSAGE_CHAR_LIMIT - len(original)
    )
    assert len(over_row["quote"]) == PASSAGE_CHAR_LIMIT + 1
    resign(over)
    packet = build(over)
    assert packet.hold is not None
    assert packet.hold.reason == "passage_overflow"
    assert packet.hold.missing_refs == (
        f"manifest.passages[{over['passages'].index(over_row)}].quote",
    )

    empty = copy_fixture()
    empty_row = passage_by_source(empty)["src_gazette"]
    empty_row["quote"] = ""
    resign(empty)
    packet = build(empty, registry=make_registry(empty, {}))
    assert packet.hold is not None
    assert packet.hold.reason == "manifest_invalid"
    assert packet.hold.missing_refs == (
        f"manifest.passages[{empty['passages'].index(empty_row)}].quote",
    )

    total = copy_fixture()
    added = PASSAGE_TOTAL_CHAR_LIMIT // PASSAGE_CHAR_LIMIT + 1
    for index in range(added):
        total["passages"].append(
            passage_row(
                f"src_pad_{index}",
                "z" * PASSAGE_CHAR_LIMIT,
                passage_id_value=f"passage_pad_{index}",
            )
        )
    resign(total)
    packet = build(total)
    assert packet.hold is not None
    assert packet.hold.reason == "passages_total_overflow"
    assert packet.hold.missing_refs == ("manifest.passages",)
