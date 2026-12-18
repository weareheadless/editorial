"""Offline tests for the provider evidence handoff and pinned reconstruction mode.

The attachment documents under ``tests/fixtures/provider_evidence`` are actual
outputs of the sibling provider's TypeScript offline attach command at commit
``0a7a7d7``. Python re-verifies them against independent digest pins, the exact
corpus and the actual legacy/companion pair; no live call, credential, model or
provider code change is involved.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from editorial.providers import research_commissioning as rc
from editorial.providers.commission import (
    Authority,
    CoverageItem,
    CoverageSnapshot,
    FactAssertion,
    Scope,
)
from editorial.providers.provider_evidence import (
    ProviderEvidenceCorpus,
    ProviderEvidenceDocument,
    ProviderEvidenceError,
    _canonical_digest,
    load_provider_evidence_corpus,
    verify_provider_evidence_attachment,
)
from editorial.providers.reporting_packet import build_reporting_packet, canonical_json

from tests import document_set_comparison as dsc
from tests.test_document_set_comparison import (
    _config,
    _profile_file,
    _sha as _file_sha,
    _write_paired,
)

ROOT = Path(__file__).resolve().parents[1]
PROVIDER_FIXTURE_DIR = ROOT / "tests" / "fixtures" / "provider_evidence"
RESEARCH_FIXTURE_DIR = ROOT / "tests" / "fixtures" / "research_api"
PAIR_FIXTURE = RESEARCH_FIXTURE_DIR / "findings_independent_provenance.json"
PAIR_FIXTURE_SHA256 = "0e5dcefc7e6edf4b2892128a4084904998a0f052b03b69db4d85f44efd4766ab"
CORPUS_MANIFEST_SHA256 = "745d48018144bc80c1c9ef1efc6163d65deb2501f171d1e20d0b71b7ded9e9c0"
UNKNOWN_ATTACHMENT_PIN = "sha256:becc13bf4216a61de679e538a2c5178de0d8500867636be98d5ed2e9aac2ab20"
CONTROL_ATTESTATION_PIN = "sha256:613624302ca68fae536b9788487538173dfb8dc95f36e26cc25d2539e35c508f"
CONTROL_ATTACHMENT_PIN = "sha256:d33e30e9da430a8009b4bbc056576c1af50c946802c31eb14b020ca2ac4e6a6f"
UNSUPPORTED_ATTESTATION_PIN = "sha256:8f003428fa2b2c1f40bf47f7f50b862d7c63a4ca2c8e8b411b679764b39238fe"
UNSUPPORTED_ATTACHMENT_PIN = "sha256:ab8d652fac167290a4300e81af946d25b23ed3862e45eecdc80f8e3f83a6121a"
PREFLIGHT_PAIR_SHA256 = "6e57ddacd3dbd77d4c250a10fd70e7c501bf8ed9edb100759f6771b6b80378c0"
PREFLIGHT_UNKNOWN_ATTACHMENT_PIN = "sha256:cea0a9ea07e4c672612f37fde1a51fc97c14ffba472ddb0212286c463a4126d8"
PREFLIGHT_CONTROL_ATTESTATION_PIN = "sha256:52a59a1a02ff6e0d18f7440e43871dd3a6c45326525853541df2f008484e6f40"
PREFLIGHT_CONTROL_ATTACHMENT_PIN = "sha256:954961d775a1a6e7d9c2ec015eb7d86d3c59f1811dc194e62fc1ff54ab401f52"
PREFLIGHT_UNSUPPORTED_ATTESTATION_PIN = "sha256:131d10271172c80b93124d1237f546e01dfa45ca192f8b306cc4b02bff8341a5"
PREFLIGHT_UNSUPPORTED_ATTACHMENT_PIN = "sha256:272a0bf56bfec1e58ead128db09e6c6acbcbec5f53d94960691a15f730334dfe"
TENANT = "t_api_fixture"
SITE = "s_api_fixture"
TOPIC = "cinderport:inner-harbour-berthing-fees:2027"
FINDING_ID = "mkt_find:0f70465864574202efa1b132"
STATEMENT = (
    "Cinderport's 2027 inner harbour commercial berthing fee for visiting cargo "
    "barges rises from £48 to £56 per metre per day from 1 May 2027, and the "
    "separate £12 weekly waste-handling charge is withdrawn from the same date."
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pair_and_digests() -> tuple[dict, str]:
    assert _sha256_file(PAIR_FIXTURE) == PAIR_FIXTURE_SHA256
    fixture = _load_json(PAIR_FIXTURE)
    companion_digest = _canonical_digest(fixture["companion"]["body"])
    return fixture, companion_digest


def _corpus() -> ProviderEvidenceCorpus:
    return load_provider_evidence_corpus(
        PROVIDER_FIXTURE_DIR / "corpus",
        expected_manifest_sha256=CORPUS_MANIFEST_SHA256,
    )


def _adapter_kwargs(fixture: dict, companion_digest: str, **overrides) -> dict:
    values = {
        "tenant": TENANT,
        "site_id": SITE,
        "run_id": fixture["runId"],
        "profile_revision": 4,
        "profile_hash": fixture["companion"]["body"]["assignment"]["profile"]["hash"],
        "assignment_id": "post_provider_evidence",
        "purpose": "article",
        "topic_identity": TOPIC,
        "profile_id": "p_cinderport_desk",
        "context_expiry": datetime(2027, 4, 6, 10, 0, tzinfo=timezone.utc),
        "as_of": datetime(2027, 4, 5, 10, 0, tzinfo=timezone.utc),
        "expected_companion_digest": companion_digest,
    }
    values.update(overrides)
    return values


def _empty_coverage() -> CoverageSnapshot:
    return CoverageSnapshot(
        snapshot_id="cov_provider_evidence",
        revision="cov_r1",
        scope=Scope(TENANT, SITE),
        items=(),
        complete=True,
    )


def _records(result):
    assert result.status == "consideration" and result.inputs is not None
    return [
        record
        for entries in result.inputs.provenance.records.values()
        for record in entries
    ]


def _decision(result):
    assert result.status == "consideration" and result.inputs is not None
    inputs = result.inputs
    return build_reporting_packet(
        inputs.manifest,
        expected=inputs.expected,
        request=inputs.request,
        provenance=inputs.provenance,
    )


def test_ts_produced_fixture_unknown_attachment_verifies_without_fabricated_trust():
    fixture, digest = _pair_and_digests()
    attachment = _load_json(PROVIDER_FIXTURE_DIR / "attachment_unknown.json")
    assert _canonical_digest(attachment) == UNKNOWN_ATTACHMENT_PIN
    verified = verify_provider_evidence_attachment(
        attachment=attachment,
        expected_attachment_digest=UNKNOWN_ATTACHMENT_PIN,
        legacy_body=fixture["legacy"]["body"],
        companion_body=fixture["companion"]["body"],
        corpus=_corpus(),
    )
    assert verified.attestation_set_digest is None
    assert verified.attested_quote_count == 0
    assert verified.controlling_authority_quote_count == 0
    assert verified.quote_count == 2
    assert {quote.authority_status for claim in verified.claims for quote in claim.quotes} == {
        "unknown"
    }

    result = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture, digest, coverage=_empty_coverage()),
        evidence_attachment=attachment,
        expected_evidence_attachment_digest=UNKNOWN_ATTACHMENT_PIN,
        evidence_corpus=_corpus(),
    )
    records = _records(result)
    assert [(record.eligibility, record.authority) for record in records] == [
        ("ineligible", None),
        ("ineligible", None),
    ]
    assert result.inputs.request.required_facts[0].controlling_authority is None
    packet = _decision(result)
    assert packet.hold is None and packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"


def test_ts_produced_controlling_authority_attachment_satisfies_only_exact_claim_quote():
    fixture, digest = _pair_and_digests()
    attachment = _load_json(
        PROVIDER_FIXTURE_DIR / "attachment_controlling_authority.json"
    )
    attestations = _load_json(
        PROVIDER_FIXTURE_DIR / "attestations_controlling_authority.json"
    )
    assert _canonical_digest(attachment) == CONTROL_ATTACHMENT_PIN
    assert _canonical_digest(attestations) == CONTROL_ATTESTATION_PIN

    verified = verify_provider_evidence_attachment(
        attachment=attachment,
        expected_attachment_digest=CONTROL_ATTACHMENT_PIN,
        legacy_body=fixture["legacy"]["body"],
        companion_body=fixture["companion"]["body"],
        corpus=_corpus(),
        attestations=attestations,
        expected_attestations_digest=CONTROL_ATTESTATION_PIN,
    )
    assert verified.attestation_set_digest == CONTROL_ATTESTATION_PIN
    assert verified.attested_quote_count == 1
    assert verified.controlling_authority_quote_count == 1
    claim = verified.claims[0]
    assert claim.claim_id == FINDING_ID
    assert claim.quotes[0].authority_status == "attested"
    assert claim.quotes[0].authority_action == "controlling_authority"
    assert claim.quotes[1].authority_status == "unknown"

    result = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture, digest, coverage=_empty_coverage()),
        evidence_attachment=attachment,
        expected_evidence_attachment_digest=CONTROL_ATTACHMENT_PIN,
        evidence_attestations=attestations,
        expected_evidence_attestations_digest=CONTROL_ATTESTATION_PIN,
        evidence_corpus=_corpus(),
    )
    records = _records(result)
    expected_authority = Authority(scope="operator_review", identity="att_saved_pair_1")
    assert [(record.eligibility, record.authority) for record in records] == [
        ("primary", expected_authority),
        ("ineligible", None),
    ]
    assert result.inputs.request.required_facts[0].controlling_authority == expected_authority
    packet = _decision(result)
    assert packet.hold is None and packet.decision is not None
    assert packet.decision.disposition == "new"
    assert packet.decision.reason == "new_topic_uncovered"

    # Real commissioning decisions still run unchanged once the exact authority
    # is present: matching prior fact => skip; differing prior fact => update.
    key = result.inputs.request.required_facts[0].key
    matching_coverage = CoverageSnapshot(
        snapshot_id="cov_provider_evidence",
        revision="cov_r1",
        scope=Scope(TENANT, SITE),
        items=(
            CoverageItem(
                canonical_id="prior_provider_evidence",
                revision="r1",
                topic_identity=TOPIC,
                facts=(
                    FactAssertion(key=key, value=STATEMENT, scope="", qualification=""),
                ),
            ),
        ),
        complete=True,
    )
    result_match = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture, digest),
        coverage=matching_coverage,
        evidence_attachment=attachment,
        expected_evidence_attachment_digest=CONTROL_ATTACHMENT_PIN,
        evidence_attestations=attestations,
        expected_evidence_attestations_digest=CONTROL_ATTESTATION_PIN,
        evidence_corpus=_corpus(),
        explicit_target_canonical_id="prior_provider_evidence",
        explicit_target_revision="r1",
    )
    packet_match = _decision(result_match)
    assert packet_match.decision is not None
    assert packet_match.decision.disposition == "skip"
    assert packet_match.decision.reason == "skip_coverage_current"

    differing_coverage = CoverageSnapshot(
        snapshot_id="cov_provider_evidence",
        revision="cov_r1",
        scope=Scope(TENANT, SITE),
        items=(
            CoverageItem(
                canonical_id="prior_provider_evidence",
                revision="r1",
                topic_identity=TOPIC,
                facts=(
                    FactAssertion(
                        key=key,
                        value="Prior fee was £48 per metre per day.",
                        scope="",
                        qualification="",
                    ),
                ),
            ),
        ),
        complete=True,
    )
    result_diff = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture, digest),
        coverage=differing_coverage,
        evidence_attachment=attachment,
        expected_evidence_attachment_digest=CONTROL_ATTACHMENT_PIN,
        evidence_attestations=attestations,
        expected_evidence_attestations_digest=CONTROL_ATTESTATION_PIN,
        evidence_corpus=_corpus(),
        explicit_target_canonical_id="prior_provider_evidence",
        explicit_target_revision="r1",
    )
    packet_diff = _decision(result_diff)
    assert packet_diff.decision is not None
    assert packet_diff.decision.disposition == "update_existing"
    assert packet_diff.decision.reason == "update_existing_fact_differs"


def test_unsupported_authority_action_and_other_quotes_never_supply_authority():
    fixture, digest = _pair_and_digests()
    attachment = _load_json(PROVIDER_FIXTURE_DIR / "attachment_unsupported_action.json")
    attestations = _load_json(
        PROVIDER_FIXTURE_DIR / "attestations_unsupported_action.json"
    )
    assert _canonical_digest(attachment) == UNSUPPORTED_ATTACHMENT_PIN
    assert _canonical_digest(attestations) == UNSUPPORTED_ATTESTATION_PIN
    verified = verify_provider_evidence_attachment(
        attachment=attachment,
        expected_attachment_digest=UNSUPPORTED_ATTACHMENT_PIN,
        legacy_body=fixture["legacy"]["body"],
        companion_body=fixture["companion"]["body"],
        corpus=_corpus(),
        attestations=attestations,
        expected_attestations_digest=UNSUPPORTED_ATTESTATION_PIN,
    )
    assert verified.attested_quote_count == 1
    assert verified.controlling_authority_quote_count == 0
    assert verified.claims[0].quotes[0].authority_action == "direct_statement"

    result = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture, digest, coverage=_empty_coverage()),
        evidence_attachment=attachment,
        expected_evidence_attachment_digest=UNSUPPORTED_ATTACHMENT_PIN,
        evidence_attestations=attestations,
        expected_evidence_attestations_digest=UNSUPPORTED_ATTESTATION_PIN,
        evidence_corpus=_corpus(),
    )
    records = _records(result)
    assert all(record.authority is None for record in records)
    assert all(record.eligibility == "ineligible" for record in records)
    assert result.inputs.request.required_facts[0].controlling_authority is None
    packet = _decision(result)
    assert packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"


def test_changed_statement_or_quote_is_rejected_and_no_trust_is_fabricated():
    fixture, digest = _pair_and_digests()
    attachment = _load_json(PROVIDER_FIXTURE_DIR / "attachment_unknown.json")

    changed = copy.deepcopy(attachment)
    changed["claims"][0]["statement"] = STATEMENT + " Changed."
    res_changed = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture, digest, coverage=_empty_coverage()),
        evidence_attachment=changed,
        expected_evidence_attachment_digest=_canonical_digest(changed),
        evidence_corpus=_corpus(),
    )
    assert res_changed.status == "hold"
    assert res_changed.reason == "attachment_mismatch"
    assert res_changed.inputs is None
    assert res_changed.facts == ()

    changed_pair = copy.deepcopy(fixture)
    changed_statement = STATEMENT + " Changed in pair."
    changed_pair["legacy"]["body"]["findings"][0]["statement"] = changed_statement
    finding = changed_pair["companion"]["body"]["report"]["findings"][0]
    finding["statement"] = changed_statement
    finding["findingId"] = rc._stable_finding_id(
        statement=changed_statement,
        what_changed=finding["whatChanged"],
        affected_segments=finding["affectedSegments"],
        confidence=finding["confidence"],
        source_ids=[
            "deepseek:01f19a0f222c4e85",
            "deepseek:a99a4617826953ed",
        ],
    )
    new_legacy_digest = _canonical_digest(changed_pair["legacy"]["body"])
    changed_pair["companion"]["body"]["researchResultDigest"] = new_legacy_digest
    new_companion_digest = _canonical_digest(changed_pair["companion"]["body"])
    res_pair = rc.build_research_commissioning_input(
        changed_pair["legacy"],
        changed_pair["companion"],
        **_adapter_kwargs(
            changed_pair, new_companion_digest, coverage=_empty_coverage()
        ),
        evidence_attachment=attachment,
        expected_evidence_attachment_digest=UNKNOWN_ATTACHMENT_PIN,
        evidence_corpus=_corpus(),
    )
    assert res_pair.status == "hold"
    assert res_pair.reason == "attachment_mismatch"
    assert res_pair.inputs is None

    mutated_quote = copy.deepcopy(attachment)
    mutated_quote["claims"][0]["quotes"][0]["url"] = (
        "https://cinderportlicensing.example/registers/commercial-berthing-tariff-2027"
    )
    res_quote = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture, digest, coverage=_empty_coverage()),
        evidence_attachment=mutated_quote,
        expected_evidence_attachment_digest=_canonical_digest(mutated_quote),
        evidence_corpus=_corpus(),
    )
    assert res_quote.status == "hold"
    assert res_quote.reason == "attachment_mismatch"
    assert res_quote.inputs is None


def test_changed_span_or_attestation_is_rejected_even_with_a_new_pin():
    fixture, digest = _pair_and_digests()
    attachment = _load_json(PROVIDER_FIXTURE_DIR / "attachment_unknown.json")

    span_changed = copy.deepcopy(attachment)
    span_changed["claims"][0]["quotes"][0]["span"]["start"] = 1
    span_changed["claims"][0]["quotes"][0]["span"]["end"] = 478
    res_span = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture, digest, coverage=_empty_coverage()),
        evidence_attachment=span_changed,
        expected_evidence_attachment_digest=_canonical_digest(span_changed),
        evidence_corpus=_corpus(),
    )
    assert res_span.status == "hold"
    assert res_span.reason == "attachment_mismatch"
    assert res_span.inputs is None
    assert res_span.facts == ()

    control_attachment = _load_json(
        PROVIDER_FIXTURE_DIR / "attachment_controlling_authority.json"
    )
    attestations = _load_json(
        PROVIDER_FIXTURE_DIR / "attestations_controlling_authority.json"
    )
    scope_changed = copy.deepcopy(attestations)
    scope_changed["attestations"][0]["start"] = 1
    scope_changed["attestations"][0]["end"] = 530
    res_scope = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture, digest, coverage=_empty_coverage()),
        evidence_attachment=control_attachment,
        expected_evidence_attachment_digest=CONTROL_ATTACHMENT_PIN,
        evidence_attestations=scope_changed,
        expected_evidence_attestations_digest=_canonical_digest(scope_changed),
        evidence_corpus=_corpus(),
    )
    assert res_scope.status == "hold"
    assert res_scope.reason == "attestation_scope_mismatch"
    assert res_scope.inputs is None
    assert res_scope.facts == ()


def test_missing_pins_attestations_and_corpus_fail_closed():
    fixture, digest = _pair_and_digests()
    attachment = _load_json(PROVIDER_FIXTURE_DIR / "attachment_unknown.json")
    control_attachment = _load_json(
        PROVIDER_FIXTURE_DIR / "attachment_controlling_authority.json"
    )
    attestations = _load_json(
        PROVIDER_FIXTURE_DIR / "attestations_controlling_authority.json"
    )
    base = _adapter_kwargs(fixture, digest, coverage=_empty_coverage())

    missing_pin = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **base,
        evidence_attachment=attachment,
        evidence_corpus=_corpus(),
    )
    assert missing_pin.status == "hold"
    assert missing_pin.reason == "missing_evidence_attachment_digest"
    assert missing_pin.inputs is None

    missing_corpus = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **base,
        evidence_attachment=attachment,
        expected_evidence_attachment_digest=UNKNOWN_ATTACHMENT_PIN,
    )
    assert missing_corpus.status == "hold"
    assert missing_corpus.reason == "missing_evidence_corpus"
    assert missing_corpus.inputs is None

    wrong_pin = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **base,
        evidence_attachment=attachment,
        expected_evidence_attachment_digest="sha256:" + "0" * 64,
        evidence_corpus=_corpus(),
    )
    assert wrong_pin.status == "hold"
    assert wrong_pin.reason == "attachment_digest_mismatch"

    missing_attachment = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **base,
        expected_evidence_attachment_digest=UNKNOWN_ATTACHMENT_PIN,
        evidence_corpus=_corpus(),
    )
    assert missing_attachment.status == "hold"
    assert missing_attachment.reason == "missing_evidence_attachment"

    attested_without_pinned_set = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **base,
        evidence_attachment=control_attachment,
        expected_evidence_attachment_digest=CONTROL_ATTACHMENT_PIN,
        evidence_corpus=_corpus(),
    )
    assert attested_without_pinned_set.status == "hold"
    assert attested_without_pinned_set.reason == "missing_attestation_digest"

    wrong_attestation_pin = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **base,
        evidence_attachment=control_attachment,
        expected_evidence_attachment_digest=CONTROL_ATTACHMENT_PIN,
        evidence_attestations=attestations,
        expected_evidence_attestations_digest="sha256:" + "1" * 64,
        evidence_corpus=_corpus(),
    )
    assert wrong_attestation_pin.status == "hold"
    assert wrong_attestation_pin.reason == "attestation_pin_mismatch"


def test_corpus_manifest_pin_and_quote_body_are_verified():
    fixture, _ = _pair_and_digests()
    attachment = _load_json(PROVIDER_FIXTURE_DIR / "attachment_unknown.json")
    with pytest.raises(ProviderEvidenceError) as exc:
        load_provider_evidence_corpus(
            PROVIDER_FIXTURE_DIR / "corpus",
            expected_manifest_sha256="sha256:" + "0" * 64,
        )
    assert exc.value.code == "corpus_manifest_mismatch"

    corpus = _corpus()
    tampered_doc = corpus.documents[0]
    tampered_corpus = ProviderEvidenceCorpus(
        manifest_sha256=corpus.manifest_sha256,
        documents=(
            ProviderEvidenceDocument(
                id=tampered_doc.id,
                url=tampered_doc.url,
                source_id=tampered_doc.source_id,
                content_hash=tampered_doc.content_hash,
                body=tampered_doc.body + " tampered",
            ),
            *corpus.documents[1:],
        ),
    )
    with pytest.raises(ProviderEvidenceError) as tampered_exc:
        verify_provider_evidence_attachment(
            attachment=attachment,
            expected_attachment_digest=UNKNOWN_ATTACHMENT_PIN,
            legacy_body=fixture["legacy"]["body"],
            companion_body=fixture["companion"]["body"],
            corpus=tampered_corpus,
        )
    assert tampered_exc.value.code == "source_mismatch"


# -- pinned reconstructed public-document mode -------------------------------


def _write_provider_compatible_corpus(
    tmp_path: Path,
    fixture: dict,
    *,
    second_excluded_unknown: bool = False,
) -> dict:
    corpus_dir = tmp_path / "corpus"
    for name in (
        "raw",
        "meta",
        "extracted",
        "provenance",
    ):
        (corpus_dir / name).mkdir(parents=True, exist_ok=True)
    manifest = _load_json(PROVIDER_FIXTURE_DIR / "corpus" / "manifest.json")
    # Copy raw/meta/extracted files from the committed valid corpus first.
    for source in manifest["sources"]:
        for sub in ("raw", "meta", "extracted"):
            rel = source.get("fetch" if sub != "extracted" else "extracted_body", {})
            key = "raw_path" if sub == "raw" else ("headers_path" if sub == "meta" else "path")
            if isinstance(rel.get(key), str):
                src_file = PROVIDER_FIXTURE_DIR / "corpus" / rel[key]
                dst = corpus_dir / rel[key]
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src_file.read_bytes())
    reconstructed_path = None
    reconstructed_pin = None
    if second_excluded_unknown:
        extra = next(source for source in manifest["sources"] if source["id"] == "doc_2")
        extra["usable"] = False
        extra["exclusion_reason"] = "modified_time_unknown"
        meta = extra["source_metadata"]
        meta["modified_at_utc"] = None
        meta["modified_time_status"] = "unknown"
        meta["modified_time_note"] = "No modified time; revision unknown."
        extra["temporal_check"] = {
            "cutoff_utc": manifest["cutoff_utc"],
            "published_vs_cutoff": "before",
            "modified_vs_cutoff": None,
            "status": "excluded_ambiguous_time_modified_unknown",
        }
        manifest["summary"] = {
            "selected_urls": 2,
            "http_200": 2,
            "extracted_bodies": 2,
            "usable": 1,
            "usable_ids": ["doc_1"],
            "excluded_ids": ["doc_2"],
            "excluded_ambiguous_time": 1,
        }
        manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        manifest_path = corpus_dir / "manifest.json"
        manifest_path.write_bytes(manifest_bytes)
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        # Pinned saved metadata JSON for the reconstructed document.
        saved_path = extra["fetch"]["raw_path"]
        saved_sha = extra["fetch"]["raw_sha256"]
        headers = json.loads(
            (PROVIDER_FIXTURE_DIR / "corpus" / extra["fetch"]["headers_path"]).read_text(
                encoding="utf-8"
            )
        )
        retrieved = extra["fetch"]["fetched_at_utc"]
        metadata_path = corpus_dir / "provenance" / "recheck_doc_2.json"
        metadata = {
            "url": extra["cited_url"],
            "retrieved": retrieved,
            "http_status": 200,
            "sha256": saved_sha,
            "article_matches": True,
            "headers": headers,
        }
        metadata_bytes = (json.dumps(metadata, indent=2) + "\n").encode("utf-8")
        metadata_path.write_bytes(metadata_bytes)
        metadata_sha = hashlib.sha256(metadata_bytes).hexdigest()
        extracted_entry = extra["extracted_body"]
        extracted_bytes = (corpus_dir / extracted_entry["path"]).read_bytes()
        extracted_text = extracted_bytes.decode("utf-8")
        reconstructed = {
            "schemaVersion": "reconstructed-public-documents/1",
            "kind": "reconstructed_public_documents",
            "mode": "reconstructed_public_document",
            "createdAtUtc": manifest["created_at_utc"],
            "cutoffUtc": manifest["cutoff_utc"],
            "strictHistoricalManifest": {
                "path": "manifest.json",
                "sha256": manifest_sha,
                "eligibleIds": ["doc_1"],
                "excludedIds": ["doc_2"],
                "note": "doc_2 stays strictly excluded for unknown modification time.",
            },
            "documents": [
                {
                    "schemaVersion": "reconstructed-public-document/1",
                    "kind": "reconstructed_public_document",
                    "mode": "reconstructed_public_document",
                    "documentId": "doc_2",
                    "url": extra["cited_url"],
                    "documentProvenance": {
                        "origin": "Synthetic reconstructed fixture for expanded comparison only.",
                        "savedBytesPath": saved_path,
                        "savedMetadataPath": "provenance/recheck_doc_2.json",
                        "savedMetadataSha256": metadata_sha,
                        "originalCaptureFiles": [],
                        "articleMatchesOriginalCapture": True,
                    },
                    "savedBytes": {
                        "path": saved_path,
                        "bytes": len((corpus_dir / saved_path).read_bytes()),
                        "sha256": saved_sha,
                        "independentlyPinned": True,
                        "pin": {
                            "path": "provenance/recheck_doc_2.json",
                            "sha256": metadata_sha,
                            "fields": {
                                "url": extra["cited_url"],
                                "retrieved": retrieved,
                                "http_status": 200,
                                "sha256": saved_sha,
                                "headers": headers,
                                "article_matches": True,
                            },
                            "matchesSavedBytesSha256": True,
                        },
                    },
                    "publication": {
                        "recordedAtUtc": extra["source_metadata"]["published_at_utc"],
                        "sources": [
                            {
                                "source": "synthetic manifest publication stamp",
                                "raw": "2027-01-15T00:00:00Z",
                                "utc": extra["source_metadata"]["published_at_utc"],
                            }
                        ],
                        "beforeCutoff": True,
                        "cutoffUtc": manifest["cutoff_utc"],
                        "note": "Recorded publication is before cutoff in this explicit fixture.",
                    },
                    "retrieval": {
                        "actualRetrievedAtUtc": retrieved,
                        "httpStatus": 200,
                        "headers": headers,
                        "headersPath": extra["fetch"]["headers_path"],
                        "contentType": extra["fetch"].get("content_type"),
                        "finalUrl": None,
                        "source": "provenance/recheck_doc_2.json",
                    },
                    "revision": {
                        "status": "unknown",
                        "modifiedAtUtc": None,
                        "modifiedTimeSources": [],
                        "label": "REVISION UNKNOWN — synthetic fixture has no modified timestamp.",
                    },
                    "extractedBody": {
                        "path": extracted_entry["path"],
                        "sha256": extracted_entry["sha256"],
                        "bytes": len(extracted_bytes),
                        "chars": len(extracted_text),
                        "paragraphs": 1,
                        "derivation": "synthetic fixture body",
                        "container": "body",
                        "excludedBlocks": [],
                        "topicTermsFound": {},
                        "matchesOriginalCaptureArticleText": True,
                    },
                    "eligibility": {
                        "strictHistoricalGate": "excluded",
                        "strictHistoricalReason": "modified_time_unknown",
                        "expandedComparisonMode": "reconstructed_public_document",
                        "explicitOptInRequired": True,
                    },
                    "authority": None,
                    "authorityNote": "No authority asserted; synthetic expanded-comparison fixture only.",
                }
            ],
            "limitations": [
                "Expanded comparison only; strict historical mode keeps the unknown-revision document excluded."
            ],
        }
        reconstructed_bytes = (json.dumps(reconstructed, indent=2) + "\n").encode("utf-8")
        reconstructed_path = corpus_dir / "reconstructed-public-documents.json"
        reconstructed_path.write_bytes(reconstructed_bytes)
        reconstructed_pin = hashlib.sha256(reconstructed_bytes).hexdigest()
        # Checksums file for document_set_comparison.validate_corpus.
        lines = [f"{manifest_sha}  ./manifest.json"]
        for path in sorted(corpus_dir.rglob("*")):
            if path.is_file() and path.name not in {"manifest.json", "checksums.sha256"}:
                rel = path.relative_to(corpus_dir).as_posix()
                lines.append(
                    f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{rel}"
                )
        (corpus_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        # Recompute checksums for copied provider-compatible files.
        manifest_path = corpus_dir / "manifest.json"
        manifest_path.write_bytes(
            (PROVIDER_FIXTURE_DIR / "corpus" / "manifest.json").read_bytes()
        )
        manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        lines = [f"{manifest_sha}  ./manifest.json"]
        for path in sorted(corpus_dir.rglob("*")):
            if path.is_file() and path.name != "checksums.sha256":
                rel = path.relative_to(corpus_dir).as_posix()
                lines.append(
                    f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{rel}"
                )
        (corpus_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "dir": corpus_dir,
        "manifest_sha256": hashlib.sha256((corpus_dir / "manifest.json").read_bytes()).hexdigest(),
        "reconstructed_path": reconstructed_path,
        "reconstructed_pin": reconstructed_pin,
    }


def test_reconstructed_public_documents_only_in_explicit_pinned_expanded_mode(tmp_path):
    fixture, _ = _pair_and_digests()
    setup = _write_provider_compatible_corpus(tmp_path, fixture, second_excluded_unknown=True)
    corpus_dir = setup["dir"]
    manifest_sha = setup["manifest_sha256"]
    reconstructed_path = setup["reconstructed_path"]
    reconstructed_pin = setup["reconstructed_pin"]
    assert reconstructed_path is not None and reconstructed_pin is not None

    strict_corpus = load_provider_evidence_corpus(
        corpus_dir, expected_manifest_sha256=manifest_sha
    )
    assert [doc.id for doc in strict_corpus.documents] == ["doc_1"]
    assert strict_corpus.mode == "strict_historical"
    assert strict_corpus.reconstructed_documents == ()

    # Strict mode refuses to activate the reconstructed document pin.
    with pytest.raises(ProviderEvidenceError) as strict_exc:
        load_provider_evidence_corpus(
            corpus_dir,
            expected_manifest_sha256=manifest_sha,
            reconstructed_documents_path=reconstructed_path,
            expected_reconstructed_documents_sha256=reconstructed_pin,
            allow_reconstructed_public_documents=False,
        )
    assert strict_exc.value.code == "reconstructed_mode_required"

    wrong_pin_exc = pytest.raises(ProviderEvidenceError)
    with wrong_pin_exc as mismatch:
        load_provider_evidence_corpus(
            corpus_dir,
            expected_manifest_sha256=manifest_sha,
            reconstructed_documents_path=reconstructed_path,
            expected_reconstructed_documents_sha256="sha256:" + "0" * 64,
            allow_reconstructed_public_documents=True,
        )
    assert mismatch.value.code == "reconstructed_documents_pin_mismatch"

    expanded_corpus = load_provider_evidence_corpus(
        corpus_dir,
        expected_manifest_sha256=manifest_sha,
        reconstructed_documents_path=reconstructed_path,
        expected_reconstructed_documents_sha256=reconstructed_pin,
        allow_reconstructed_public_documents=True,
    )
    assert [doc.id for doc in expanded_corpus.documents] == ["doc_1", "doc_2"]
    assert expanded_corpus.mode == "expanded_reconstructed_public_documents"
    assert expanded_corpus.reconstructed_public_documents_sha256 == "sha256:" + reconstructed_pin
    assert len(expanded_corpus.reconstructed_documents) == 1
    proof = expanded_corpus.reconstructed_documents[0]
    assert proof.document_id == "doc_2"
    assert proof.revision_status == "unknown"
    assert proof.revision_modified_at_utc is None
    assert "unknown" in proof.revision_label.lower()
    assert proof.publication_recorded_at_utc < "2030-01-01T00:00:00Z"
    assert proof.retrieval_http_status == 200

    # Original TS attachment references both sources. Strict corpus cannot
    # verify the quote bound to the strictly excluded document; expanded
    # pinned mode can, still with all authorities unknown.
    attachment = _load_json(PROVIDER_FIXTURE_DIR / "attachment_unknown.json")
    with pytest.raises(ProviderEvidenceError) as strict_verify:
        verify_provider_evidence_attachment(
            attachment=attachment,
            expected_attachment_digest=UNKNOWN_ATTACHMENT_PIN,
            legacy_body=fixture["legacy"]["body"],
            companion_body=fixture["companion"]["body"],
            corpus=strict_corpus,
        )
    assert strict_verify.value.code == "source_mismatch"
    verified = verify_provider_evidence_attachment(
        attachment=attachment,
        expected_attachment_digest=UNKNOWN_ATTACHMENT_PIN,
        legacy_body=fixture["legacy"]["body"],
        companion_body=fixture["companion"]["body"],
        corpus=expanded_corpus,
    )
    assert verified.attested_quote_count == 0
    assert verified.quote_count == 2
    assert all(
        quote.authority_status == "unknown"
        for claim in verified.claims
        for quote in claim.quotes
    )

    # Harness corpus validation: strict excludes s-equivalent doc_2; explicit
    # pinned expanded mode reclassifies it while keeping strict ids recorded.
    from tests.document_set_comparison import (
        validate_capture_corpus_binding,
        validate_corpus,
    )

    strict_summary, strict_blockers = validate_corpus(
        corpus_dir, expected_manifest_sha256=manifest_sha
    )
    assert strict_blockers == []
    assert strict_summary["usable_ids"] == ["doc_1"]
    assert strict_summary["excluded_ids"] == ["doc_2"]
    assert strict_summary["limitations"]["reconstructed_document_count"] == 0

    expanded_summary, expanded_blockers = validate_corpus(
        corpus_dir,
        expected_manifest_sha256=manifest_sha,
        reconstructed_documents_path=reconstructed_path,
        expected_reconstructed_documents_sha256=reconstructed_pin,
        allow_reconstructed_public_documents=True,
    )
    assert expanded_blockers == []
    assert expanded_summary["usable_ids"] == ["doc_1", "doc_2"]
    assert expanded_summary["strict_usable_ids"] == ["doc_1"]
    assert expanded_summary["strict_excluded_ids"] == ["doc_2"]
    assert expanded_summary["excluded_ids"] == []
    assert expanded_summary["limitations"]["usable_document_count"] == 2
    assert expanded_summary["limitations"]["strict_usable_document_count"] == 1
    assert expanded_summary["limitations"]["reconstructed_document_count"] == 1
    assert expanded_summary["reconstructed_documents"]["documents"][0]["revision_status"] == "unknown"
    assert expanded_summary["reconstructed_documents"]["documents"][0]["publication_before_cutoff"] is True

    config_minimal = {
        "referenceArticle": {"url": "https://reference.example.test/post/baseline"},
        "priorDocument": {"canonicalUrl": "https://prior.example.test/post/prior"},
    }
    legacy = {"body": fixture["legacy"]["body"]}
    companion = {"body": fixture["companion"]["body"]}
    _strict_binding, strict_binding_blockers = validate_capture_corpus_binding(
        legacy, companion, strict_summary, config_minimal
    )
    assert strict_binding_blockers
    expanded_binding, expanded_binding_blockers = validate_capture_corpus_binding(
        legacy, companion, expanded_summary, config_minimal
    )
    assert expanded_binding_blockers == []
    assert sorted(expanded_binding["usable_documents_cited"]) == ["doc_1", "doc_2"]


def test_reconstructed_document_rejects_post_cutoff_or_known_modification_or_body_drift(tmp_path):
    fixture, _ = _pair_and_digests()
    setup = _write_provider_compatible_corpus(tmp_path, fixture, second_excluded_unknown=True)
    corpus_dir = setup["dir"]
    manifest_sha = setup["manifest_sha256"]
    reconstructed_path = setup["reconstructed_path"]
    assert reconstructed_path is not None

    def write_mutated(mutate) -> str:
        doc = _load_json(reconstructed_path)
        mutate(doc)
        data = (json.dumps(doc, indent=2) + "\n").encode("utf-8")
        index = len(list(corpus_dir.glob("reconstructed-mut-*.json")))
        path = corpus_dir / f"reconstructed-mut-{index}.json"
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def expect_invalid(path: str, pin: str) -> None:
        with pytest.raises(ProviderEvidenceError) as exc:
            load_provider_evidence_corpus(
                corpus_dir,
                expected_manifest_sha256=manifest_sha,
                reconstructed_documents_path=path,
                expected_reconstructed_documents_sha256=pin,
                allow_reconstructed_public_documents=True,
            )
        assert exc.value.code == "reconstructed_documents_invalid"

    pin_after = write_mutated(
        lambda doc: doc["documents"][0]["publication"].update(
            {
                "recordedAtUtc": "2030-01-02T00:00:00Z",
                "sources": [
                    {
                        "source": "synthetic",
                        "raw": "2030-01-02T00:00:00Z",
                        "utc": "2030-01-02T00:00:00Z",
                    }
                ],
            }
        )
    )
    expect_invalid(str(corpus_dir / "reconstructed-mut-0.json"), pin_after)

    def known_modification(doc):
        doc["documents"][0]["revision"]["status"] = "known"
        doc["documents"][0]["revision"]["modifiedAtUtc"] = "2029-12-31T00:00:00Z"
        doc["documents"][0]["revision"]["label"] = "Known modification"

    pin_known = write_mutated(known_modification)
    expect_invalid(str(corpus_dir / "reconstructed-mut-1.json"), pin_known)

    def body_drift(doc):
        doc["documents"][0]["extractedBody"]["sha256"] = "0" * 64

    pin_body = write_mutated(body_drift)
    expect_invalid(str(corpus_dir / "reconstructed-mut-2.json"), pin_body)

    def retrieval_drift(doc):
        doc["documents"][0]["retrieval"]["httpStatus"] = 403

    pin_retrieval = write_mutated(retrieval_drift)
    expect_invalid(str(corpus_dir / "reconstructed-mut-3.json"), pin_retrieval)


def test_reconstructed_document_eligibility_checks_actual_body_retrieval_and_unknown_labels(tmp_path):
    fixture, _ = _pair_and_digests()
    setup = _write_provider_compatible_corpus(tmp_path, fixture, second_excluded_unknown=True)
    corpus_dir = setup["dir"]
    manifest_sha = setup["manifest_sha256"]
    reconstructed_path = setup["reconstructed_path"]
    assert reconstructed_path is not None
    data = _load_json(reconstructed_path)
    doc = data["documents"][0]
    assert doc["authority"] is None
    assert doc["revision"]["status"] == "unknown"
    assert doc["revision"]["modifiedAtUtc"] is None
    assert "unknown" in doc["revision"]["label"].lower()
    assert doc["publication"]["recordedAtUtc"] < doc["publication"]["cutoffUtc"]
    assert doc["retrieval"]["httpStatus"] == 200
    assert doc["savedBytes"]["independentlyPinned"] is True
    assert doc["savedBytes"]["pin"]["matchesSavedBytesSha256"] is True


# -- document-set comparison harness integration ------------------------------


def _preflight_config(tmp_path: Path, *, corpus_dir: Path, manifest_sha: str):
    profile = _profile_file(tmp_path)
    fixture = _load_json(PROVIDER_FIXTURE_DIR / "paired_preflight.json")
    assert _sha256_file(PROVIDER_FIXTURE_DIR / "paired_preflight.json") == PREFLIGHT_PAIR_SHA256
    paired_path = _write_paired(tmp_path, fixture)
    config, prior = _config(
        tmp_path,
        profile=profile,
        manifest_sha=manifest_sha,
    )
    config["corpus"]["cutoffUtc"] = "2030-01-01T00:00:00Z"
    return config, prior, paired_path, fixture


def test_document_set_preflight_consumes_ts_attachment_and_keeps_unknown_truthful(tmp_path):
    corpus_dir = PROVIDER_FIXTURE_DIR / "corpus"
    manifest_sha = _sha256_file(corpus_dir / "manifest.json")
    config, prior, paired_path, _fixture = _preflight_config(
        tmp_path, corpus_dir=corpus_dir, manifest_sha=manifest_sha
    )
    (tmp_path / "attachment.json").write_bytes(
        (PROVIDER_FIXTURE_DIR / "preflight_attachment_unknown.json").read_bytes()
    )
    config["providerEvidence"] = {
        "attachmentPath": "attachment.json",
        "expectedAttachmentSha256": PREFLIGHT_UNKNOWN_ATTACHMENT_PIN,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus_dir,
        prior_document=prior,
        paired_path=paired_path,
    )
    assert report["status"] == "no_draft", report["blockers"]
    assert report["blockers"] == []
    assert report["readiness"]["commissioning_contract_ok"] is True
    evidence = report["provider_evidence"]
    assert evidence["configured"] is True and evidence["verified"] is True
    assert evidence["comparison_mode"] == "strict_historical"
    assert evidence["attachment_sha256"] == PREFLIGHT_UNKNOWN_ATTACHMENT_PIN
    assert evidence["quotes"] == 2
    assert evidence["attested_quotes"] == 0
    assert evidence["controlling_authority_quotes"] == 0
    assert evidence["unknown_quotes"] == 2
    assert evidence["reconstructed_document_ids"] == []
    assert report["capture_corpus_binding"]["usable_documents_cited"] == [
        "doc_1",
        "doc_2",
    ]
    assessment = report["assessment"]
    assert assessment["decision_source"] == "editorial.providers.commission.decide_commission"
    assert assessment["decision_override"] is False
    assert assessment["disposition"] == "needs_reporting"
    assert assessment["reason"] == "unknown_coverage"


def test_document_set_preflight_control_attachment_records_exact_authority(tmp_path):
    corpus_dir = PROVIDER_FIXTURE_DIR / "corpus"
    manifest_sha = _sha256_file(corpus_dir / "manifest.json")
    config, prior, paired_path, _fixture = _preflight_config(
        tmp_path, corpus_dir=corpus_dir, manifest_sha=manifest_sha
    )
    for name in (
        "preflight_attachment_controlling_authority.json",
        "preflight_attestations_controlling.json",
    ):
        (tmp_path / name).write_bytes((PROVIDER_FIXTURE_DIR / name).read_bytes())
    config["providerEvidence"] = {
        "attachmentPath": "preflight_attachment_controlling_authority.json",
        "expectedAttachmentSha256": PREFLIGHT_CONTROL_ATTACHMENT_PIN,
        "attestationsPath": "preflight_attestations_controlling.json",
        "expectedAttestationsSha256": PREFLIGHT_CONTROL_ATTESTATION_PIN,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus_dir,
        prior_document=prior,
        paired_path=paired_path,
    )
    assert report["status"] == "no_draft", report["blockers"]
    assert report["blockers"] == []
    evidence = report["provider_evidence"]
    assert evidence["verified"] is True
    assert evidence["attachment_sha256"] == PREFLIGHT_CONTROL_ATTACHMENT_PIN
    assert evidence["attestation_set_sha256"] == PREFLIGHT_CONTROL_ATTESTATION_PIN
    assert evidence["attested_quotes"] == 1
    assert evidence["controlling_authority_quotes"] == 1
    assert evidence["unknown_quotes"] == 1
    assert report["assessment"]["decision_source"] == "editorial.providers.commission.decide_commission"


def test_document_set_preflight_expanded_reconstruction_only_when_pinned_and_explicit(tmp_path):
    corpus_parent = tmp_path / "expanded"
    corpus_parent.mkdir()
    setup = _write_provider_compatible_corpus(
        corpus_parent, {}, second_excluded_unknown=True
    )
    corpus_dir = setup["dir"]
    manifest_sha = setup["manifest_sha256"]
    config, prior, paired_path, fixture = _preflight_config(
        corpus_parent, corpus_dir=corpus_dir, manifest_sha=manifest_sha
    )
    (corpus_parent / "attachment.json").write_bytes(
        (PROVIDER_FIXTURE_DIR / "preflight_attachment_unknown.json").read_bytes()
    )
    config["providerEvidence"] = {
        "attachmentPath": "attachment.json",
        "expectedAttachmentSha256": PREFLIGHT_UNKNOWN_ATTACHMENT_PIN,
    }
    config_path = corpus_parent / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    # Strict mode: doc_2 stays excluded, so the quote bound to it fails closed.
    strict_report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus_dir,
        prior_document=prior,
        paired_path=paired_path,
    )
    assert strict_report["status"] == "blocked"
    assert [blocker["code"] for blocker in strict_report["blockers"]] == [
        "provider_evidence_invalid"
    ]
    assert strict_report["provider_evidence"]["verified"] is False
    assert strict_report["provider_evidence"]["error_code"] == "source_mismatch"
    assert strict_report["corpus"]["comparison_mode"] == "strict_historical"
    assert strict_report["corpus"]["usable_ids"] == ["doc_1"]
    assert strict_report["corpus"]["excluded_ids"] == ["doc_2"]
    assert strict_report["limitations"]["reconstructed_document_count"] == 0

    # Explicitly opting in with the separately pinned reconstructed document
    # file allows doc_2 only in expanded comparison, still with authority
    # unknown and strict eligibility recorded unchanged.
    config["reconstructedPublicDocuments"] = {
        "path": "corpus/reconstructed-public-documents.json",
        "expectedSha256": setup["reconstructed_pin"],
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    expanded_report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus_dir,
        prior_document=prior,
        paired_path=paired_path,
    )
    assert expanded_report["status"] == "no_draft", expanded_report["blockers"]
    assert expanded_report["blockers"] == []
    corpus = expanded_report["corpus"]
    assert corpus["comparison_mode"] == "expanded_reconstructed_public_documents"
    assert corpus["strict_usable_ids"] == ["doc_1"]
    assert corpus["strict_excluded_ids"] == ["doc_2"]
    assert corpus["usable_ids"] == ["doc_1", "doc_2"]
    assert corpus["excluded_ids"] == []
    reconstruction = expanded_report["reconstructed_public_documents"]
    assert reconstruction["mode"] == "expanded_reconstructed_public_documents"
    assert reconstruction["strict_historical_gate_unchanged"] is True
    assert reconstruction["file_sha256"] == "sha256:" + setup["reconstructed_pin"]
    assert reconstruction["documents"][0]["document_id"] == "doc_2"
    assert reconstruction["documents"][0]["revision_status"] == "unknown"
    assert reconstruction["documents"][0]["revision_modified_at_utc"] is None
    assert reconstruction["documents"][0]["revision_unknown_labeled"] is True
    assert reconstruction["documents"][0]["publication_before_cutoff"] is True
    assert reconstruction["documents"][0]["retrieval_http_status"] == 200
    assert reconstruction["documents"][0]["eligible_only_in_expanded_comparison"] is True
    limitations = expanded_report["limitations"]
    assert limitations["strict_usable_document_count"] == 1
    assert limitations["usable_document_count"] == 2
    assert limitations["reconstructed_document_count"] == 1
    assert limitations["excluded_document_count"] == 0
    assert limitations["site_history_complete"] is False
    assert limitations["corpus_exhaustive"] is False
    evidence = expanded_report["provider_evidence"]
    assert evidence["verified"] is True
    assert evidence["comparison_mode"] == "expanded_reconstructed_public_documents"
    assert evidence["reconstructed_document_ids"] == ["doc_2"]
    assert evidence["unknown_quotes"] == 2
    assert evidence["attested_quotes"] == 0
    assert expanded_report["assessment"]["decision_source"] == "editorial.providers.commission.decide_commission"


def test_document_set_config_rejects_incomplete_provider_evidence_and_reconstruction_config(tmp_path):
    corpus_dir = PROVIDER_FIXTURE_DIR / "corpus"
    manifest_sha = _sha256_file(corpus_dir / "manifest.json")
    config, _prior, _paired, _fixture = _preflight_config(
        tmp_path, corpus_dir=corpus_dir, manifest_sha=manifest_sha
    )
    config["providerEvidence"] = {
        "attachmentPath": "attachment.json",
    }
    config["reconstructedPublicDocuments"] = {
        "path": "reconstructed-public-documents.json",
    }
    _validated, blockers = dsc.validate_config(config)
    codes = [blocker["code"] for blocker in blockers]
    assert codes.count("invalid_config") >= 2
    refs = [ref for blocker in blockers for ref in blocker.get("refs", [])]
    assert any("providerEvidence" in str(ref) for ref in refs)
    assert any("reconstructedPublicDocuments" in str(ref) for ref in refs)
