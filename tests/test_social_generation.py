"""A social brief is drafted by the same pipeline as an article.

Social copy used to arrive already written: ``format=social`` demanded
``copy_by_locale`` and the writer refused the kind outright. That made a social
artifact the only deliverable whose evidence, claims, hash and (with a pinned
manifest) provenance were supplied by its caller rather than produced by the
pipeline.

What these tests hold fixed:

- a locale the caller did not supply is written by the shared writer, and its
  document is the frozen ``social_copy`` shape;
- a locale the caller did supply is verified exactly as before, and the writer
  is never asked to write over it — the two may sit in one brief;
- a cover fact survives only when the URL it cites is a source this run read;
  the kept facts become the claims the existing loop assesses;
- a caption the surface cannot render is a failed draft, not an unverified post;
- a social brief that would be written needs a subject, refused at submission.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from editorial import deliverables
from editorial.models import (
    Brief,
    PostState,
    SocialBrief,
    SocialCopy,
    SocialImage,
    Source,
)
from editorial.orchestrator import Orchestrator
from editorial.providers import candidates as candidate_feed
from editorial.providers.evidence import EvidenceClient
from editorial.providers.voice import Voice
from editorial.providers.writer import FakeWriter, OpenAIWriter, WriterError

from .conftest import make_brief, new_post

SOURCE_URL = "https://example.org/demo/tulum-prices"
HASH = "sha256:" + "a" * 64


def _voice() -> Voice:
    return Voice(
        id="demo",
        name="demo",
        guidance="Plain words.",
        banned=[],
        locale_guidance={},
        identity="You write for a demo business.",
    )


def _source() -> Source:
    return Source(
        id="src_1",
        url="https://example.org/a",
        title="Example",
        text="A page of reporting states a fact that a summary can rest on.",
    )


def social_brief(**overrides) -> Brief:
    """A brief that asks for a social post, with the social surface declared."""
    social = {
        "channel": "facebook_page",
        "representation": "own_service",
        "image": {"asset_id": "photo-1", "provenance": "own_photo"},
    }
    social.update(overrides.pop("social", {}))
    overrides.setdefault("format", "social")
    overrides.setdefault(
        "policy",
        {"approval": "none", "publish": False, "min_words": 40, "fact_check_rounds": 0},
    )
    return make_brief(social=social, **overrides)


def supplied_copy(locale: str = "en") -> SocialCopy:
    return SocialCopy(
        kicker="TULUM",
        headline=f"Headline for {locale}.",
        subline="",
        caption="A caption that stands on its own and says what the post is about.",
    )


def supported_claim() -> dict:
    return {
        "text": "Average condo prices in Tulum fell 48 percent from their 2023 peak.",
        "source_url": SOURCE_URL,
        "verdict": "supported",
    }


class CountingWriter(FakeWriter):
    def __init__(self) -> None:
        self.calls = 0

    def write(self, **kwargs):
        self.calls += 1
        return super().write(**kwargs)


class RefusingWriter(FakeWriter):
    """A writer that must not be called at all."""

    def __init__(self) -> None:
        self.calls = 0

    def write(self, **kwargs):
        self.calls += 1
        raise AssertionError("the writer was asked to write supplied copy")


def pipeline(settings, store, registry, writer) -> Orchestrator:
    return Orchestrator(
        store=store,
        settings=settings,
        writer=writer,
        adapters=registry,
        candidate_source=candidate_feed.NoCandidates(),
    )


class FixtureProvider(EvidenceClient):
    """One pinned manifest, read from a dictionary and recorded."""

    def __init__(self, document: dict) -> None:
        super().__init__(base_url="https://evidence.example.test", token="provider-token")
        self._document = document
        self.reads: list[tuple[str, str]] = []

    def read(self, *, tenant: str, manifest_hash: str) -> dict:
        self.reads.append((tenant, manifest_hash))
        return self._document


# -- drafted from evidence ---------------------------------------------------


def test_a_social_brief_without_copy_is_drafted_and_verified(store, orchestrator):
    brief = social_brief()
    result = orchestrator.run(new_post(store, brief).id)

    assert result.state == PostState.READY
    artifact = result.artifacts["en"]
    assert artifact.deliverable == "social_copy"
    assert artifact.body_markdown == ""
    assert artifact.assets == []
    deliverables.validate("social_copy", artifact.document)
    assert artifact.document["kind"] == "social_copy"
    assert artifact.document["channel"] == "facebook_page"
    assert artifact.document["images"] == []
    # The post stands on a fact the writer took from a source it was given.
    assert artifact.social is not None
    assert artifact.social.facts
    assert artifact.document["facts"] == [
        fact.model_dump() for fact in artifact.social.facts
    ]
    assert [claim.text for claim in artifact.claims] == [
        fact["text"] for fact in artifact.document["facts"]
    ]
    assert all(claim.support == "supported" for claim in artifact.claims)
    assert artifact.status == "verified"
    assert artifact.content_hash.startswith("sha256:")
    assert result.evidence["status"] == "supported"


def test_a_drafted_social_post_pinned_to_a_manifest_records_the_composition(
    settings, store, registry
):
    manifest = {
        "hash": HASH,
        "id": "m_social_0001",
        "pins": {"context": {"profileRevision": 3}},
        "gaps": [],
        "passages": [
            {
                "passageId": "p1",
                "sourceId": "src_prices",
                "url": "https://example.org/tulum-prices",
                "title": "Tulum price correction",
                "publisher": "example.org",
                "fetchedAt": "2026-12-05T04:10:00Z",
                "contentHash": "sha256:" + "2" * 64,
                "quote": (
                    "Average condo prices in Tulum fell 48 percent from their 2023 "
                    "peak, according to the registry."
                ),
            }
        ],
    }
    provider = FixtureProvider(manifest)
    pipeline_ = Orchestrator(
        store=store,
        settings=settings,
        writer=FakeWriter(),
        adapters=registry,
        evidence=provider,
    )
    brief = social_brief(
        tenant="cust_social",
        evidence={"manifest_hash": HASH, "min_sources": 1},
    )

    result = pipeline_.run(new_post(store, brief).id)

    assert provider.reads == [("cust_social", HASH)]
    assert result.evidence_source["hash"] == HASH
    assert result.evidence_source["kind"] == "manifest"
    artifact = result.artifacts["en"]
    assert [source.id for source in artifact.sources] == ["src_prices"]
    assert artifact.claims[0].support == "supported"
    assert artifact.status == "verified"


def test_the_fake_writer_claims_nothing_when_it_has_no_source():
    artifact = FakeWriter().write(
        brief=social_brief(), voice=_voice(), locale="en", sources=[]
    )
    assert artifact.social is not None
    assert artifact.social.facts == []
    assert artifact.claims == []
    assert artifact.social.caption


# -- supplied copy is verified, never written ---------------------------------


def test_copy_supplied_for_every_locale_is_verified_only(settings, store, registry):
    brief = social_brief(
        social={
            "copy_by_locale": {"en": supplied_copy()},
            "claims": [supported_claim()],
        }
    )
    writer = RefusingWriter()
    result = pipeline(settings, store, registry, writer).run(new_post(store, brief).id)

    assert writer.calls == 0
    assert result.state == PostState.READY
    artifact = result.artifacts["en"]
    assert artifact.status == "verified"
    assert artifact.social is not None
    assert artifact.social.headline == "Headline for en."
    assert artifact.evidence["status"] == "supported"
    deliverables.validate("social_copy", artifact.document)


def test_a_mixed_brief_verifies_one_locale_and_writes_the_other(settings, store, registry):
    brief = social_brief(
        locales=["en", "es"],
        social={
            "copy_by_locale": {"en": supplied_copy()},
            "claims": [supported_claim()],
        },
    )
    writer = CountingWriter()
    result = pipeline(settings, store, registry, writer).run(new_post(store, brief).id)

    assert writer.calls == 1
    assert result.state == PostState.READY
    supplied = result.artifacts["en"]
    drafted = result.artifacts["es"]

    # The supplied locale is the commissioned copy, untouched.
    assert supplied.social is not None
    assert supplied.social.headline == "Headline for en."
    assert supplied.status == "verified"
    deliverables.validate("social_copy", supplied.document)

    # The other one is a draft, and it went through the shared checks.
    assert drafted.social is not None
    assert drafted.social.headline != "Headline for en."
    assert drafted.claims and all(claim.support == "supported" for claim in drafted.claims)
    assert drafted.status == "verified"
    assert drafted.document["locale"] == "es"
    deliverables.validate("social_copy", drafted.document)


# -- grounding is deterministic ----------------------------------------------


def test_a_fact_citing_an_unsupplied_url_is_dropped_and_kept_facts_become_claims():
    writer = OpenAIWriter()

    def fake_call(system: str, user: str) -> dict:
        return {
            "kicker": "TULUM",
            "headline": "The correction is real.",
            "subline": "And the rental case is not better.",
            "caption": "The correction is real, and the rental case is not better.",
            "facts": [
                {
                    "text": "A page of reporting states a fact.",
                    "source_url": "https://example.org/a",
                },
                {
                    "text": "A fact nobody supplied a page for.",
                    "source_url": "https://elsewhere.example/x",
                },
            ],
            "images": [],
        }

    writer._call = fake_call  # type: ignore[assignment]
    artifact = writer.write(
        brief=social_brief(
            format="article",
            deliverable="social_copy",
        ),
        voice=_voice(),
        locale="en",
        sources=[_source()],
    )

    assert artifact.social is not None
    assert [fact.text for fact in artifact.social.facts] == [
        "A page of reporting states a fact."
    ]
    assert artifact.social.facts[0].source_url == "https://example.org/a"
    assert [claim.text for claim in artifact.claims] == [
        "A page of reporting states a fact."
    ]
    assert [claim.source_id for claim in artifact.claims] == ["src_1"]
    deliverables.validate("social_copy", artifact.document)
    assert artifact.document["facts"] == [
        {"text": "A page of reporting states a fact.", "source_url": "https://example.org/a"}
    ]
    assert artifact.document["images"] == []


def test_a_caption_the_surface_cannot_render_is_a_failed_draft():
    writer = OpenAIWriter()

    def fake_call(system: str, user: str) -> dict:
        return {
            "kicker": "TULUM",
            "headline": "The correction is real.",
            "subline": "",
            # Only a link: the caption body is empty.
            "caption": "https://example.org/a",
            "facts": [],
            "images": [],
        }

    writer._call = fake_call  # type: ignore[assignment]
    with pytest.raises(WriterError, match="caption"):
        writer.write(
            brief=social_brief(format="article", deliverable="social_copy"),
            voice=_voice(),
            locale="en",
            sources=[_source()],
        )


# -- refused at submission ---------------------------------------------------


def test_a_social_brief_without_copy_needs_a_subject():
    with pytest.raises(ValidationError, match="subject"):
        Brief(
            tenant="demo",
            format="social",
            locales=["en"],
            social=SocialBrief(image=SocialImage(asset_id="a", provenance="own_photo")),
        )


def test_social_copy_is_never_published_by_editorial():
    with pytest.raises(ValidationError, match="never published"):
        social_brief(
            policy={"approval": "none", "publish": True, "min_words": 40}
        )
