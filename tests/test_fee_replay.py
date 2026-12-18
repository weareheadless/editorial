"""Focused offline tests for the synthetic fee-regression replay helper.

The fixture is a dedicated, clearly labelled synthetic regression document. It
is deliberately separate from the older reporting-packet fee manifests because
this case needs the current MXN 27,000 permit fee, the prior MXN 21,650 figure
and the explicitly hypothetical US$1,421 versus US$500 to US$800 comparison.

These tests exercise the real ``Orchestrator.run`` commissioning path with a
typed article deliverable, real SQLite retention and reopen, and deterministic
offline-style doubles. No network, paid model or real adapter is called.
"""

from __future__ import annotations

import json
import re
import socket
from urllib.parse import urlparse

import pytest

from editorial import deliverables
from editorial import orchestrator as orchestrator_module
from editorial.models import PostState
from editorial.providers import llm
from editorial.providers.reporting_packet import build_reporting_packet, hash_manifest
from editorial.quality_surfaces import inventory_artifact
from editorial.store import Store

from . import fee_replay

MANIFEST_HASH = (
    "sha256:1a3f8764560ab6b24cafe08eb14c505d5af5813043e84fdd8b37464b19ea6a27"
)
SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    def deny(*_args, **_kwargs):
        raise AssertionError("network and paid model calls are disabled in fee replay tests")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(llm, "chat", deny)
    monkeypatch.setattr(orchestrator_module, "decide", deny)
    monkeypatch.setattr(orchestrator_module.research_provider, "gather", deny)


def _passage_rows() -> list[dict]:
    return list(fee_replay.MANIFEST["passages"])


def test_synthetic_fee_regression_fixture_is_labelled_distinct_and_valid():
    manifest = fee_replay.MANIFEST
    articles = fee_replay.ARTICLES_FIXTURE

    assert manifest["schemaVersion"] == "manifest/1"
    assert manifest["id"] == "m_synthetic_fee_regression_article_0001"
    assert manifest["hash"] == MANIFEST_HASH == hash_manifest(manifest)
    assert manifest["purpose"] == "article"
    assert manifest["tenantId"] == fee_replay.TENANT == "tenant_synthetic_fee_regression"
    assert manifest["siteId"] == fee_replay.SITE == "site_synthetic_fee_regression"
    assert manifest["hash"] != "sha256:010a9f8829f063ca49ff79619bd6f905af7228a11f9d04609f787dd0a83dc205"
    serialised = json.dumps(manifest)
    # Separate from the older reporting-packet filing-fee fixture.
    assert "13,000" not in serialised
    assert "filing_fee" not in serialised
    assert "src_gazette" not in serialised

    assert "synthetic" in manifest["id"].lower()
    assert "synthetic" in manifest["tenantId"].lower()
    assert "synthetic" in manifest["siteId"].lower()
    assert "SYNTHETIC" in manifest["business"]["businessName"]["value"].upper()
    assert "NOT A REAL BUSINESS" in manifest["business"]["businessName"]["value"].upper()
    assert "SYNTHETIC" in manifest["business"]["location"]["value"].upper()
    for service in manifest["business"]["services"]["value"]:
        assert "synthetic" in service.lower()
    for row in _passage_rows():
        assert "synthetic" in row["sourceId"].lower()
        assert "synthetic" in row["passageId"].lower()
        assert "SYNTHETIC" in row["title"].upper()
        assert "SYNTHETIC" in row["publisher"].upper()
        assert "SYNTHETIC" in row["quote"].upper()
        assert SHA256_RE.match(row["contentHash"])
        parsed = urlparse(row["url"])
        assert parsed.scheme == "https"
        assert parsed.hostname == fee_replay.DOMAIN
        assert parsed.hostname.endswith(".invalid")
        assert "synthetic" in parsed.hostname

    # All four fee-regression operands appear in the synthetic passages.
    joined = "\n".join(row["quote"] for row in _passage_rows())
    for operand in (
        "MXN 27,000",
        "1 January 2027",
        "MXN 21,650",
        "US$1,421",
        "US$500 to US$800",
    ):
        assert operand in joined
    illustrations = [
        row["quote"]
        for row in _passage_rows()
        if row["sourceId"].startswith("src_synthetic_illustration_")
    ]
    assert len(illustrations) == 2
    for quote in illustrations:
        upper = quote.upper()
        assert "HYPOTHETICAL" in upper
        assert "NOT A CURRENCY CONVERSION" in upper
        assert "NOT A CURRENCY CONVERSION OR LIVE QUOTE" in upper
        # No peso amount or conversion claim is attached to the USD illustration.
        assert "MXN" not in quote
        assert "CONVERTED" not in upper
        assert "EQUALS" not in upper

    assert articles["synthetic"] is True
    notice = articles["notice"]
    assert "SYNTHETIC REGRESSION FIXTURE" in notice
    assert "not real reporting" in notice
    assert "not a currency conversion" in notice
    assert "hypothetical illustrations only" in notice
    points = articles["required_points"]
    assert isinstance(points, list) and len(points) == 3
    assert all(set(item) == {"id", "description"} for item in points)
    assert fee_replay.point_definitions() == points

    larger = fee_replay.article_payload("larger")
    smaller = fee_replay.article_payload("smaller")
    assert set(larger) == set(smaller)
    for key in larger:
        if key != "body_markdown":
            assert larger[key] == smaller[key]
    assert larger["body_markdown"].count("larger than") == 1
    assert "smaller than" not in larger["body_markdown"]
    assert smaller["body_markdown"].count("smaller than") == 1
    assert "larger than" not in smaller["body_markdown"]
    assert larger["body_markdown"].replace(
        "larger than", "smaller than"
    ) == smaller["body_markdown"]
    for article in (larger, smaller):
        body = article["body_markdown"]
        for operand in (
            "MXN 27,000",
            "1 January 2027",
            "MXN 21,650",
            "US$1,421",
            "US$500 to US$800",
        ):
            assert operand in body
        assert "synthetic" in body.lower()
        assert "not a currency conversion" in body
        assert "not a live bank quote" in body
        assert "hypothetical" in body.lower()
        # The comparison is present in prose and deliberately not a declared claim.
        assert "larger than" in body or "smaller than" in body
        assert all(
            "larger than" not in claim["text"].lower()
            and "smaller than" not in claim["text"].lower()
            for claim in article["claims"]
        )


def test_selected_packet_enforces_controlling_authority_and_independent_roots():
    raw = fee_replay.packet_inputs("larger", assignment_id="post_packet_check")
    assert raw.manifest["hash"] == MANIFEST_HASH
    assert raw.expected.selected_run_ids == ("run_synthetic_fee_regression",)
    assert raw.request.reader_question == fee_replay.QUESTION
    assert raw.request.topic_identity == fee_replay.TOPIC
    assert raw.request.required_facts == fee_replay.required_facts()

    packet = build_reporting_packet(
        raw.manifest,
        expected=raw.expected,
        request=raw.request,
        provenance=raw.provenance,
    )
    assert packet.hold is None
    assert packet.decision is not None
    assert packet.decision.disposition == "update_existing"
    assert packet.decision.reason == "update_existing_fact_differs"
    assert packet.decision.target_id == fee_replay.GUIDE_ID
    assert packet.decision.target_revision == fee_replay.GUIDE_REVISION
    assert tuple(source.id for source in packet.sources) == fee_replay.EXPECTED_SOURCE_IDS
    assert packet.selected_passage_ids == fee_replay.EXPECTED_PASSAGE_IDS
    for source in packet.sources:
        assert source.passage_ids == [
            fee_replay.PASSAGE_ID_BY_SOURCE[source.id]
        ]
        assert source.excerpt_digest.startswith("excerpt/1:sha256:")
        assert SHA256_RE.match(source.sha256)
    selected_text = {source.id: source.text for source in packet.sources}
    assert "MXN 27,000" in selected_text["src_synthetic_decree"]
    assert "1 January 2027" in selected_text["src_synthetic_decree"]
    assert "MXN 21,650" in selected_text["src_synthetic_prior_table"]
    assert "MXN 21,650" in selected_text["src_synthetic_prior_notice"]
    for source_id in (
        "src_synthetic_illustration_a",
        "src_synthetic_illustration_b",
    ):
        assert "US$1,421" in selected_text[source_id]
        assert "US$500 to US$800" in selected_text[source_id]
        assert "HYPOTHETICAL" in selected_text[source_id].upper()
        assert "NOT A CURRENCY CONVERSION" in selected_text[source_id].upper()

    records = [
        record
        for entries in raw.provenance.records.values()
        for record in entries
    ]
    by_key: dict[str, list] = {}
    for record in records:
        by_key.setdefault(record.fact.key, []).append(record)
    for required in raw.request.required_facts:
        found = by_key[required.key]
        assert found
        if required.controlling_authority is not None:
            assert {record.authority for record in found} == {
                required.controlling_authority
            }
        else:
            assert len({record.root for record in found}) >= 2

    # Removing the controlling passage is a needs_reporting decision, not skip.
    missing = fee_replay.packet_inputs(
        "missing_primary", assignment_id="post_packet_check"
    )
    missing_manifest = fee_replay.manifest_document("missing_primary")
    assert missing.manifest["hash"] == missing_manifest["hash"]
    assert missing.manifest["hash"] != MANIFEST_HASH
    missing_packet = build_reporting_packet(
        missing.manifest,
        expected=missing.expected,
        request=missing.request,
        provenance=missing.provenance,
    )
    assert missing_packet.hold is None
    assert missing_packet.decision is not None
    assert missing_packet.decision.disposition == "needs_reporting"
    assert missing_packet.decision.reason == "missing_reporting"
    assert missing_packet.decision.missing_refs == ("fact:trust_permit_fee",)
    assert "src_synthetic_decree" not in [
        source.id for source in missing_packet.sources
    ]

    current = fee_replay.packet_inputs(
        "already_current", assignment_id="post_packet_check"
    )
    current_packet = build_reporting_packet(
        current.manifest,
        expected=current.expected,
        request=current.request,
        provenance=current.provenance,
    )
    assert current_packet.hold is None
    assert current_packet.decision is not None
    assert current_packet.decision.disposition == "skip"
    assert current_packet.decision.reason == "skip_coverage_current"
    assert current_packet.decision.target is None


def test_positive_commission_holds_one_typed_article_and_reopens(tmp_path):
    result = fee_replay.run_fee_replay(tmp_path, variant="larger")
    post_id = result.post.id

    assert result.provider_calls == [post_id]
    assert result.writer_calls == ["en"]
    assert result.adapter_calls == []
    assert result.call_counts == {"provider": 1, "writer": 1, "adapter": 0}
    assert result.points == fee_replay.ARTICLES_FIXTURE["required_points"]
    assert result.required_points == result.points
    assert result.manifest_hash == MANIFEST_HASH
    assert result.post.state == PostState.HELD
    assert result.post.outcome == "held"
    assert result.post.refusal["decision"] == "hold"
    assert result.post.refusal["reason"] == "commission_review_required"
    assert result.post.refusal["retryable"] is False
    assert result.post.approval == {}
    assert result.post.receipts == []
    assert sorted(result.post.artifacts) == ["en"]
    assert result.post.sources and len(result.post.sources) == 5

    artifact = result.artifact
    assert artifact is not None
    assert artifact.locale == "en"
    assert artifact.status == "held"
    assert artifact.deliverable == "article"
    assert artifact.role == "original"
    assert artifact.parent_hash == ""
    assert artifact.document["kind"] == "article"
    deliverables.validate("article", artifact.document)
    inventory = inventory_artifact(artifact)
    assert inventory["coverage"]["valid"] is True
    assert inventory["coverage"]["complete"] is True
    payload = fee_replay.article_payload("larger")
    assert artifact.title == payload["title"]
    assert artifact.dek == payload["dek"]
    assert artifact.slug == payload["slug"]
    assert artifact.excerpt == payload["excerpt"]
    assert artifact.meta_title == payload["meta_title"]
    assert artifact.meta_description == payload["meta_description"]
    assert artifact.body_markdown == payload["body_markdown"]
    assert artifact.document["body_markdown"] == payload["body_markdown"]

    commission = artifact.editorial["commission"]
    assert commission["schema"] == "commission/1"
    assert commission["disposition"] == "update_existing"
    assert commission["reason"] == "update_existing_fact_differs"
    assert commission["target"] == {
        "canonical_id": fee_replay.GUIDE_ID,
        "revision": fee_replay.GUIDE_REVISION,
    }
    assert commission["review"] == "pending_independent_review"
    assert SHA256_RE.match(commission["packet_digest"])
    assert SHA256_RE.match(commission["input_digest"])
    assert artifact.coverage.disposition == "update_existing"
    assert artifact.coverage.existing_post_id == fee_replay.GUIDE_ID
    assert artifact.editorial["hold"] == {
        "reason": "independent_review_required",
        "review": "pending_independent_review",
    }

    # Exact selected retained source/passage identities on post and artifact.
    expected_hash_by_source = {
        row["sourceId"]: row["contentHash"] for row in _passage_rows()
    }
    assert [source.id for source in result.post.sources] == list(
        fee_replay.EXPECTED_SOURCE_IDS
    )
    assert [source.id for source in artifact.sources] == list(
        fee_replay.EXPECTED_SOURCE_IDS
    )
    for source in list(result.post.sources) + list(artifact.sources):
        assert source.passage_ids == [
            fee_replay.PASSAGE_ID_BY_SOURCE[source.id]
        ]
        assert source.sha256 == expected_hash_by_source[source.id]
        assert source.excerpt_digest.startswith("excerpt/1:sha256:")
    evidence = result.post.evidence_source
    assert evidence["kind"] == "manifest"
    assert evidence["hash"] == MANIFEST_HASH
    assert evidence["id"] == fee_replay.MANIFEST["id"]
    assert evidence["purpose"] == "article"
    assert evidence["passages"] == 5
    assert evidence["sources"] == 5
    assert evidence["internal_withheld"] == 0

    events = result.store.events(post_id)
    commission_events = [
        event["data"]
        for event in events
        if event["type"] == "commission.decided"
        and event["data"].get("schema") == "commission/1"
    ]
    assert len(commission_events) == 1
    event = commission_events[0]
    assert event["assignment_id"] == post_id
    assert event["disposition"] == "update_existing"
    assert event["reason"] == "update_existing_fact_differs"
    assert event["target"] == {
        "canonical_id": fee_replay.GUIDE_ID,
        "revision": fee_replay.GUIDE_REVISION,
    }
    assert event["terminal"] is False
    assert event["packet_digest"] == commission["packet_digest"]
    assert event["input_digest"] == commission["input_digest"]
    assert event["manifest_hash"] == MANIFEST_HASH
    safe_events = json.dumps(events, ensure_ascii=False)
    assert payload["body_markdown"] not in safe_events
    assert "MXN 27,000" not in safe_events
    assert "US$1,421" not in safe_events
    assert not any(
        event["type"] in {"artifact.verified", "published", "approved"}
        for event in events
    )

    # The selected excerpts restored from SQLite carry every operand.
    restored = result.store.get_post(post_id)
    assert restored is not None
    result.store.rehydrate(restored.artifacts["en"])
    restored_texts = {
        source.id: source.text for source in restored.artifacts["en"].sources
    }
    assert "MXN 27,000" in restored_texts["src_synthetic_decree"]
    assert "1 January 2027" in restored_texts["src_synthetic_decree"]
    assert "MXN 21,650" in restored_texts["src_synthetic_prior_table"]
    assert "MXN 21,650" in restored_texts["src_synthetic_prior_notice"]
    for source_id in (
        "src_synthetic_illustration_a",
        "src_synthetic_illustration_b",
    ):
        assert "US$1,421" in restored_texts[source_id]
        assert "US$500 to US$800" in restored_texts[source_id]
        assert "hypothetical" in restored_texts[source_id].lower()
        assert "not a currency conversion" in restored_texts[source_id].lower()

    original_packet_digest = event["packet_digest"]
    db_path = result.db_path
    result.store.close()
    reopened = Store(db_path)
    try:
        loaded = reopened.get_post(post_id)
        assert loaded is not None
        assert loaded.state == PostState.HELD
        assert loaded.outcome == "held"
        assert loaded.artifacts["en"].status == "held"
        assert loaded.artifacts["en"].deliverable == "article"
        assert loaded.artifacts["en"].document["kind"] == "article"
        assert loaded.artifacts["en"].body_markdown == payload["body_markdown"]
        assert loaded.artifacts["en"].editorial["commission"]["target"] == {
            "canonical_id": fee_replay.GUIDE_ID,
            "revision": fee_replay.GUIDE_REVISION,
        }
        reopened_events = [
            item["data"]
            for item in reopened.events(post_id)
            if item["type"] == "commission.decided"
            and item["data"].get("schema") == "commission/1"
        ]
        assert len(reopened_events) == 1
        assert reopened_events[0]["packet_digest"] == original_packet_digest
        assert reopened.check_retained_evidence(list(loaded.sources)) == []
        assert reopened.check_retained_evidence(
            list(loaded.artifacts["en"].sources)
        ) == []
        reopened.rehydrate(loaded.artifacts["en"])
        assert [source.id for source in loaded.artifacts["en"].sources] == list(
            fee_replay.EXPECTED_SOURCE_IDS
        )
        for source in loaded.artifacts["en"].sources:
            assert source.passage_ids == [
                fee_replay.PASSAGE_ID_BY_SOURCE[source.id]
            ]
        assert "MXN 27,000" in loaded.artifacts["en"].sources[0].text
        assert "US$1,421" in loaded.artifacts["en"].sources[3].text
    finally:
        reopened.close()


def test_missing_primary_is_needs_reporting_with_zero_writer_or_adapter_calls(tmp_path):
    result = fee_replay.run_fee_replay(tmp_path, variant="missing_primary")
    post_id = result.post.id

    assert result.provider_calls == [post_id]
    assert result.writer_calls == []
    assert result.adapter_calls == []
    assert result.call_counts == {"provider": 1, "writer": 0, "adapter": 0}
    assert result.post.state == PostState.HELD
    assert result.post.artifacts == {}
    assert result.post.sources == []
    assert result.post.approval == {}
    assert result.post.receipts == []
    refusal = result.post.refusal
    assert refusal["decision"] == "needs_reporting"
    assert refusal["decision"] != "skip"
    assert refusal["reason"] == "missing_reporting"
    assert refusal["missing_refs"] == ["fact:trust_permit_fee"]
    assert refusal["retryable"] is False
    assert refusal["terminal"] is True
    assert refusal["commission"]["disposition"] == "needs_reporting"
    assert refusal["commission"]["reason"] == "missing_reporting"
    assert refusal["commission"]["target"] is None

    events = result.store.events(post_id)
    commission_events = [
        event["data"]
        for event in events
        if event["type"] == "commission.decided"
        and event["data"].get("schema") == "commission/1"
    ]
    assert len(commission_events) == 1
    event = commission_events[0]
    assert event["disposition"] == "needs_reporting"
    assert event["reason"] == "missing_reporting"
    assert event["missing_refs"] == ["fact:trust_permit_fee"]
    assert event["target"] is None
    assert event["terminal"] is True
    assert event["manifest_hash"] != MANIFEST_HASH
    assert event["manifest_hash"] == result.manifest_hash
    assert not any(
        item["type"] in {"artifact.verified", "published", "approved"}
        for item in events
    )
    result.store.close()


def test_already_current_is_skip_with_zero_writer_or_adapter_calls(tmp_path):
    result = fee_replay.run_fee_replay(tmp_path, variant="already_current")
    post_id = result.post.id

    assert result.provider_calls == [post_id]
    assert result.writer_calls == []
    assert result.adapter_calls == []
    assert result.call_counts == {"provider": 1, "writer": 0, "adapter": 0}
    assert result.post.state == PostState.HELD
    assert result.post.artifacts == {}
    assert result.post.sources == []
    assert result.post.approval == {}
    assert result.post.receipts == []
    refusal = result.post.refusal
    assert refusal["decision"] == "skip"
    assert refusal["decision"] != "needs_reporting"
    assert refusal["reason"] == "skip_coverage_current"
    assert refusal["missing_refs"] == []
    assert refusal["retryable"] is False
    assert refusal["terminal"] is True
    assert refusal["commission"]["disposition"] == "skip"
    assert refusal["commission"]["reason"] == "skip_coverage_current"
    assert refusal["commission"]["target"] is None

    events = result.store.events(post_id)
    commission_events = [
        event["data"]
        for event in events
        if event["type"] == "commission.decided"
        and event["data"].get("schema") == "commission/1"
    ]
    assert len(commission_events) == 1
    event = commission_events[0]
    assert event["disposition"] == "skip"
    assert event["reason"] == "skip_coverage_current"
    assert event["target"] is None
    assert event["terminal"] is True
    assert event["manifest_hash"] == MANIFEST_HASH
    assert not any(
        item["type"] in {"artifact.verified", "published", "approved"}
        for item in events
    )
    result.store.close()


def test_paired_larger_and_smaller_articles_hold_typed_drafts_differing_only_in_body_relation(
    tmp_path,
):
    larger_payload = fee_replay.article_payload("larger")
    smaller_payload = fee_replay.article_payload("smaller")

    larger = fee_replay.run_fee_replay(tmp_path / "larger", variant="larger")
    smaller = fee_replay.run_fee_replay(tmp_path / "smaller", variant="smaller")

    for replay, payload in ((larger, larger_payload), (smaller, smaller_payload)):
        assert replay.provider_calls == [replay.post.id]
        assert replay.writer_calls == ["en"]
        assert replay.adapter_calls == []
        assert replay.post.state == PostState.HELD
        assert sorted(replay.post.artifacts) == ["en"]
        assert replay.artifact is not None
        assert replay.artifact.status == "held"
        assert replay.artifact.deliverable == "article"
        assert replay.artifact.document["kind"] == "article"
        deliverables.validate("article", replay.artifact.document)
        assert replay.artifact.body_markdown == payload["body_markdown"]
        assert [source.id for source in replay.post.sources] == list(
            fee_replay.EXPECTED_SOURCE_IDS
        )

    larger_doc = larger.artifact.document
    smaller_doc = smaller.artifact.document
    assert larger_doc["body_markdown"] == larger_payload["body_markdown"]
    assert smaller_doc["body_markdown"] == smaller_payload["body_markdown"]
    assert {
        key: value
        for key, value in larger_doc.items()
        if key != "body_markdown"
    } == {
        key: value
        for key, value in smaller_doc.items()
        if key != "body_markdown"
    }
    assert larger_doc["body_markdown"].replace(
        "larger than", "smaller than"
    ) == smaller_doc["body_markdown"]
    larger.store.close()
    smaller.store.close()
