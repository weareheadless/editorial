"""The guide deliverable, and its Spanish localisation.

A guide is structure the Wix City Guides item renders: sections in the writer's
order, each paragraph naming the passage it rests on. The English artifact is an
original; the Spanish one is derived from it and names it by content hash. What
these tests hold fixed:

- every reference in a manifest-written guide resolves to a passage the manifest
  actually carried, and the passage id is visible in the artifact;
- a reference to a passage the manifest does not carry holds the post, is not
  dropped silently, and is not counted as support;
- the Spanish artifact is a localisation of the English one, with no research of
  its own, and it records what the parity check ran and covered;
- a Spanish edition missing an English figure is held as not in parity, never
  called verified;
- an English guide with no parent stays an original.

No network and no model: the provider's document is a fixture and the writer and
translator are deterministic.
"""

from __future__ import annotations

import copy

import pytest

from editorial.models import Brief, PostState
from editorial.providers.evidence import EvidenceClient
from editorial.providers.translate import FakeTranslator
from editorial.providers.writer import FakeWriter

from .conftest import make_brief, new_post
from .test_manifest_evidence import FixtureProvider, HASH, TENANT, orchestrator_with

# Four sources, one passage each, two sentences per passage: enough for the
# destination's four sections with two paragraphs apiece.
PASSAGES = [
    {
        "passageId": "p1",
        "sourceId": "src_beach",
        "url": "https://example.org/tulum/beach",
        "title": "The beach at sunrise",
        "quote": (
            "The sand is empty at sunrise and the public access closes at ten. "
            "Beach clubs take the shoreline for the rest of the day."
        ),
    },
    {
        "passageId": "p2",
        "sourceId": "src_food",
        "url": "https://example.org/tulum/food",
        "title": "When the town eats",
        "quote": (
            "Most kitchens serve lunch from two until four in the afternoon. "
            "The centre is quiet again by half past four."
        ),
    },
    {
        "passageId": "p3",
        "sourceId": "src_move",
        "url": "https://example.org/tulum/moving",
        "title": "Getting around",
        "quote": (
            "Renting a scooter costs 1,200 pesos a day in the low season. "
            "A taxi to the ruins is cheaper for a single trip."
        ),
    },
    {
        "passageId": "p4",
        "sourceId": "src_stay",
        "url": "https://example.org/tulum/staying",
        "title": "When to book",
        "quote": (
            "Rates fall 30 percent between May and June. The beachfront rooms go "
            "first in the high season."
        ),
    },
]


def manifest() -> dict:
    return {
        "schemaVersion": "manifest/1",
        "id": "m_disposable_guides",
        "hash": HASH,
        "tenantId": TENANT,
        "siteId": None,
        "purpose": "guide",
        "scope": {
            "market": None,
            "city": "Tulum",
            "topics": ["Riviera Maya travel"],
            "languages": ["en"],
            "window": None,
        },
        "pins": {
            "context": {
                "tenantId": TENANT,
                "siteId": None,
                "profileId": "p_0001",
                "profileRevision": 3,
                "profileHash": "sha256:" + "1" * 64,
            },
            "knowledge": None,
            "crawl": [],
            "research": [],
        },
        "business": {},
        "withdrawn": [],
        "passages": [
            {
                "passageId": row["passageId"],
                "runId": None,
                "sourceId": row["sourceId"],
                "kind": "crawl",
                "url": row["url"],
                "title": row["title"],
                "publisher": "example.org",
                "publishedAt": None,
                "fetchedAt": "2026-12-05T04:10:00Z",
                "contentHash": "sha256:" + row["passageId"] * 4,
                "language": "en",
                "quote": row["quote"],
                "internalUseOnly": False,
            }
            for row in PASSAGES
        ],
        "conflicts": [],
        "gaps": [],
        "createdAt": "2026-12-08T10:00:00.000Z",
        "expiresAt": "2027-01-07T10:00:00.000Z",
    }


def guide_brief(**overrides) -> Brief:
    overrides.setdefault("tenant", TENANT)
    overrides.setdefault(
        "evidence",
        {"manifest_hash": HASH, "min_sources": 1},
    )
    overrides.setdefault("deliverable", "guide")
    overrides.setdefault(
        "policy",
        {
            "approval": "none",
            "publish": False,
            "min_words": 40,
            "fact_check_rounds": 0,
            "on_unverified": "hold",
        },
    )
    overrides.setdefault(
        "topic",
        {
            "question": "What does a first visit to Tulum actually involve?",
            "angle": "The town is a timetable as much as a place.",
            "primary_keyword": "tulum city guide",
            "cluster": "tulum-guide",
        },
    )
    return make_brief(**overrides)


def write_english_guide(settings, store, registry, *, provider=None):
    pipeline = orchestrator_with(settings, store, registry, provider or FixtureProvider(manifest()))
    post = new_post(store, guide_brief())
    result = pipeline.run(post.id)
    assert result.state == PostState.READY, result.error
    return pipeline, result


def translation_brief(parent_hash: str, **overrides) -> Brief:
    overrides.setdefault("tenant", TENANT)
    overrides.setdefault("deliverable", "translation")
    overrides.setdefault("parent_artifact_hash", parent_hash)
    overrides.setdefault("locales", ["es"])
    # A translation has no evidence of its own: naming any would be a second,
    # independent account of what the piece may quote.
    overrides.setdefault("evidence", {"min_sources": 1})
    overrides.setdefault(
        "policy",
        {
            "approval": "none",
            "publish": False,
            "min_words": 40,
            "fact_check_rounds": 0,
            "on_unverified": "hold",
        },
    )
    overrides.setdefault(
        "topic",
        {
            "question": "¿Qué implica una primera visita a Tulum?",
            "primary_keyword": "guía de tulum",
        },
    )
    return make_brief(**overrides)


# -- a guide is structure over passages that were read ------------------------


def test_a_manifest_guide_records_a_passage_for_every_paragraph(
    settings, store, registry
):
    provider = FixtureProvider(manifest())
    pipeline, result = write_english_guide(settings, store, registry, provider=provider)

    artifact = result.artifacts["en"]
    assert artifact.deliverable == "guide"
    # The negative case, in the same artifact: nothing declares a parent.
    assert artifact.role == "original"
    assert artifact.parent_hash == ""
    assert artifact.document["kind"] == "guide"

    # Sections in the order the writer gave them, and the passage id visible on
    # the paragraph that rests on it.
    passage_ids = {row["passageId"] for row in manifest()["passages"]}
    assert len(artifact.document["sections"]) == 4
    for section in artifact.document["sections"]:
        assert len(section["paragraphs"]) >= 2
        for paragraph in section["paragraphs"]:
            assert paragraph["source_ids"], paragraph
            assert set(paragraph["source_ids"]) <= passage_ids, paragraph

    # The mapping from passage to source travels on the artifact, so a consumer
    # never has to reconstruct it.
    assert [source.passage_ids for source in artifact.sources] == [
        ["p1"], ["p2"], ["p3"], ["p4"],
    ]
    # ... and on the post, so a resumed run resolves against the same passages
    # rather than a source list that lost them.
    stored = store.get_post(result.id)
    assert stored is not None
    assert [source.passage_ids for source in stored.sources] == [
        ["p1"], ["p2"], ["p3"], ["p4"],
    ]

    # And the resolution is recorded as evidence, not implied.
    guide = artifact.evidence["guide"]
    assert guide["status"] == "resolved"
    assert guide["namespace"] == "manifest_passage"
    assert {row["passage_id"] for row in guide["references"]} == passage_ids
    assert {row["source_id"] for row in guide["references"]} == {
        row["sourceId"] for row in manifest()["passages"]
    }
    assert guide["unresolved"] == []

    # The manifest was read once, and the claims rest on the passages quoted.
    assert provider.reads == [(TENANT, HASH)]
    assert artifact.claims
    assert all(claim.support == "supported" for claim in artifact.claims)
    assert result.evidence["status"] == "supported"


class UnreadPassageWriter(FakeWriter):
    """Cites a passage id the pinned manifest does not carry."""

    def write(self, **kwargs):
        artifact = super().write(**kwargs)
        artifact.document["sections"][0]["paragraphs"][0]["source_ids"] = ["p_not_read"]
        return artifact


def test_a_guide_citing_a_passage_the_manifest_does_not_carry_is_held(
    settings, store, registry
):
    pipeline = orchestrator_with(settings, store, registry, FixtureProvider(manifest()))
    pipeline.writer = UnreadPassageWriter()
    post = new_post(
        store,
        guide_brief(
            policy={
                "approval": "none",
                "publish": True,
                "min_words": 40,
                "fact_check_rounds": 0,
                "on_unverified": "hold",
            }
        ),
    )

    result = pipeline.run(post.id)

    # It does not publish, and it says why.
    assert result.state == PostState.HELD
    assert result.state != PostState.PUBLISHED
    assert result.receipts == []
    assert "p_not_read" in result.error
    assert "not given" in result.error

    artifact = result.artifacts["en"]
    assert artifact.status == "held"
    assert artifact.content_hash == ""
    # The refused reference is recorded, not dropped, and it supports nothing.
    assert artifact.evidence["guide"]["status"] == "refused"
    assert "p_not_read" in artifact.evidence["guide"]["reason"]
    assert artifact.evidence["supported"] == 0
    assert artifact.evidence["status"] != "supported"
    assert result.outcome == "held"


class ThinGuideWriter(FakeWriter):
    """A guide that is a piece, not a landing page: two sections."""

    def write(self, **kwargs):
        artifact = super().write(**kwargs)
        artifact.document["sections"] = artifact.document["sections"][:2]
        return artifact


def test_a_guide_below_the_destination_floor_is_held(settings, store, registry):
    """A guide the item cannot take is refused here, not discovered by Wix.

    The frozen schema has no section count; the destination's contract does. A
    two-section document is not a landing page, so it is held with its reason and
    its draft kept — the same rule as a draft far below the word floor.
    """
    pipeline = orchestrator_with(settings, store, registry, FixtureProvider(manifest()))
    pipeline.writer = ThinGuideWriter()
    post = new_post(store, guide_brief())

    result = pipeline.run(post.id)

    assert result.state == PostState.HELD
    assert "at least 4" in result.error
    assert result.artifacts["en"].status == "held"


class SourceIdUnderManifestWriter(FakeWriter):
    """Cites a source id while the brief pinned a manifest."""

    def write(self, **kwargs):
        artifact = super().write(**kwargs)
        artifact.document["sections"][0]["paragraphs"][0]["source_ids"] = ["src_beach"]
        return artifact


def test_a_source_id_is_not_a_passage_reference_under_a_manifest(
    settings, store, registry
):
    """The reference namespace is the manifest's; a source id is not a passage."""
    pipeline = orchestrator_with(settings, store, registry, FixtureProvider(manifest()))
    pipeline.writer = SourceIdUnderManifestWriter()
    post = new_post(store, guide_brief())

    result = pipeline.run(post.id)

    assert result.state == PostState.HELD
    assert "src_beach" in result.error
    assert "passage" in result.error


class Killed(BaseException):
    """The process died here: not a failure the orchestrator classifies."""


def test_a_resumed_guide_is_resolved_again_against_the_manifest(
    settings, store, registry, monkeypatch
):
    """A stored draft must not become publishable by being resumed.

    The reference check runs on the draft *and* on the stored one, so a section
    edited between attempts — or a manifest that no longer carries the passage —
    holds the post instead of slipping through the resume path.
    """
    from editorial.providers import verify as real_verify

    pipeline = orchestrator_with(settings, store, registry, FixtureProvider(manifest()))
    post = new_post(store, guide_brief())
    calls = {"count": 0}
    original = real_verify.verify

    def dying(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise Killed()
        return original(*args, **kwargs)

    monkeypatch.setattr("editorial.orchestrator.verifier.verify", dying)
    with pytest.raises(Killed):
        pipeline.run(post.id)

    interrupted = store.get_post(post.id)
    assert interrupted.state == PostState.VERIFYING
    artifact = interrupted.artifacts["en"]
    artifact.document["sections"][0]["paragraphs"][0]["source_ids"] = ["p_gone"]
    store.put_artifact(artifact)

    resumed = pipeline.run(post.id)

    assert resumed.state == PostState.HELD
    assert "p_gone" in resumed.error
    assert resumed.artifacts["en"].status == "held"


# -- the Spanish is derived from the English, and proved against it -----------


def test_a_spanish_translation_names_its_parent_and_records_parity(
    settings, store, registry
):
    provider = FixtureProvider(manifest())
    pipeline, english_result = write_english_guide(
        settings, store, registry, provider=provider
    )
    english = english_result.artifacts["en"]

    post = new_post(store, translation_brief(english.content_hash))
    result = pipeline.run(post.id)

    assert result.state == PostState.READY, result.error
    spanish = result.artifacts["es"]
    assert spanish.role == "localisation"
    assert spanish.deliverable == "guide"
    assert spanish.parent_hash == english.content_hash
    # The typed document declares the same relationship, so a destination reads
    # it rather than inferring it from a locale list.
    assert spanish.document["kind"] == "translation"
    assert spanish.document["targetKind"] == "guide"
    assert spanish.document["parent"]["artifact_hash"] == english.content_hash
    assert spanish.document["parent"]["locale"] == "en"
    # The same passages behind the same paragraph positions: no new sources.
    assert [source.passage_ids for source in spanish.sources] == [
        source.passage_ids for source in english.sources
    ]
    assert [[p["source_ids"] for p in s["paragraphs"]] for s in spanish.document["document"]["sections"]] == [
        [p["source_ids"] for p in s["paragraphs"]] for s in english.document["sections"]
    ]

    parity = spanish.evidence["parity"]
    assert parity["status"] == "verified"
    assert parity["missing"]["figures"] == []
    # What ran, and what it covered — a list of checks, not a promise.
    assert any(check.startswith("figures:") for check in parity["checks"])
    assert any(check.startswith("claims:") for check in parity["checks"])
    assert parity["covered"]["sections"] == len(english.document["sections"])
    assert parity["covered"]["claims"] == len(english.claims)

    # The translation read nothing: the provider was not asked again, and the
    # English artifact is still the original at that hash.
    assert provider.reads == [(TENANT, HASH)]
    assert result.sources == []
    stored_english = store.artifact_by_hash(TENANT, english.content_hash)
    assert stored_english is not None
    assert stored_english.role == "original"
    stored_spanish = store.artifact_by_hash(TENANT, spanish.content_hash)
    assert stored_spanish is not None
    assert stored_spanish.role == "localisation"
    assert stored_spanish.parent_hash == english.content_hash
    assert result.delivery == {"state": "not_requested"}


class DroppingTranslator(FakeTranslator):
    """A localisation that leaves out a figure the English edition states."""

    def translate(self, *, parent, brief, locale):
        answer = super().translate(parent=parent, brief=brief, locale=locale)
        answer = copy.deepcopy(answer)
        for section in answer["sections"]:
            for paragraph in section["paragraphs"]:
                paragraph["text"] = paragraph["text"].replace("30 percent", "a lot")
        return answer


def test_a_translation_that_drops_an_english_figure_is_held_not_verified(
    settings, store, registry
):
    pipeline, english_result = write_english_guide(settings, store, registry)
    english = english_result.artifacts["en"]
    pipeline.translator = DroppingTranslator()

    post = new_post(store, translation_brief(english.content_hash))
    result = pipeline.run(post.id)

    assert result.state == PostState.HELD
    assert result.state != PostState.PUBLISHED
    spanish = result.artifacts["es"]
    assert spanish.status == "held"
    assert spanish.evidence["parity"]["status"] == "incomplete"
    missing = spanish.evidence["parity"]["missing"]
    assert {"value": 30.0, "percent": True} in missing["figures"]
    assert "30%" in result.error
    assert result.outcome == "held"
    # The gap is named in the evidence, not left for a reader to infer.
    assert any(row.get("check") == "parity" for row in result.evidence["needs_input"])


def test_a_translation_of_an_unknown_hash_is_held_with_the_reason(
    settings, store, registry
):
    pipeline = orchestrator_with(settings, store, registry, FixtureProvider(manifest()))
    post = new_post(store, translation_brief("sha256:" + "9" * 64))

    result = pipeline.run(post.id)

    assert result.state == PostState.HELD
    assert result.outcome == "needs_input"
    assert "no artifact with content hash" in result.error
    assert result.artifacts == {}


def test_a_translation_never_reads_evidence_for_itself(settings, store, registry):
    """A localisation brief that named its own URLs would be a second account."""
    pipeline, english_result = write_english_guide(settings, store, registry)
    english = english_result.artifacts["en"]

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        translation_brief(
            english.content_hash,
            evidence={"manifest_hash": HASH, "source_urls": ["https://example.org/x"]},
        )
