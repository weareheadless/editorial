"""Typed deliverables: six frozen documents, one engine.

The article document is the existing artifact surface, unchanged in meaning, so
the weekly lane keeps consuming it. The rest are additive. A translation names
its parent artifact hash; a list of locale codes is never read as parentage.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from editorial import deliverables
from editorial.models import Artifact, Brief, Source
from editorial.providers.writer import FakeWriter
from editorial.social import build_artifact as build_social_artifact
from editorial.models import SocialBrief, SocialCopy, SocialImage

from .conftest import make_brief, new_post


def test_every_deliverable_has_a_frozen_schema():
    assert set(deliverables.KINDS) == set(deliverables.SCHEMAS)
    for kind in deliverables.KINDS:
        schema = deliverables.schema(kind)
        assert schema.get("required"), kind
        assert json.dumps(schema)  # it is data, not code


def test_the_article_document_keeps_its_contract():
    artifact = Artifact(
        locale="en",
        title="A title",
        dek="A dek",
        slug="a-title",
        body_markdown="## Heading\n\nBody.",
        excerpt="Excerpt",
        meta_title="Meta",
        meta_description="Description",
        primary_keyword="keyword",
        tags=["tag"],
        sources=[Source(id="s1", url="https://example.org", sha256="sha256:1")],
    )
    deliverables.apply(artifact)
    document = artifact.document
    for field in (
        "title",
        "dek",
        "slug",
        "body_markdown",
        "excerpt",
        "meta_title",
        "meta_description",
        "primary_keyword",
        "tags",
        "sources",
        "claims",
    ):
        assert field in document, field
    assert document["kind"] == "article"
    assert document["schemaVersion"] == deliverables.SCHEMA_VERSION


def test_a_fixture_guide_produces_english_and_spanish_with_a_shared_parent_hash():
    sections_en = [
        {
            "heading": "Where to start",
            "paragraphs": [
                {"text": "Begin with the beach at sunrise.", "source_ids": ["p1"]},
            ],
        }
    ]
    english = Artifact(
        locale="en",
        deliverable="guide",
        title="A guide to Tulum",
        body_markdown="## Where to start\n\nBegin with the beach at sunrise.",
        sources=[Source(id="p1", url="https://example.org/tulum", sha256="sha256:p1")],
        document={"sections": sections_en},
    )
    deliverables.apply(english)
    english.content_hash = english.fingerprint()
    assert english.document["kind"] == "guide"
    assert english.role == "original"

    spanish = Artifact(
        locale="es",
        deliverable="guide",
        role="localisation",
        parent_hash=english.content_hash,
        title="Una guía de Tulum",
        body_markdown="## Por dónde empezar\n\nEmpieza en la playa al amanecer.",
        sources=[Source(id="p1", url="https://example.org/tulum", sha256="sha256:p1")],
        document={
            "sections": [
                {
                    "heading": "Por dónde empezar",
                    "paragraphs": [
                        {"text": "Empieza en la playa al amanecer.", "source_ids": ["p1"]},
                    ],
                }
            ]
        },
    )
    spanish.editorial["parent_locale"] = "en"
    deliverables.apply(spanish)
    spanish.content_hash = spanish.fingerprint()

    translation = spanish.document
    assert translation["kind"] == "translation"
    assert translation["targetKind"] == "guide"
    assert translation["parent"]["artifact_hash"] == english.content_hash
    assert translation["parent"]["locale"] == "en"
    assert translation["document"]["kind"] == "guide"
    # One artifact hash each, and they are not the same hash.
    assert english.content_hash.startswith("sha256:")
    assert spanish.content_hash.startswith("sha256:")
    assert english.content_hash != spanish.content_hash
    deliverables.validate("translation", translation)


def test_a_translation_without_a_parent_hash_is_rejected():
    with pytest.raises(ValidationError, match="parent_artifact_hash"):
        Brief.model_validate(
            {
                "tenant": "demo",
                "mode": "brief",
                "locales": ["es"],
                "deliverable": "translation",
                "topic": {"question": "¿Qué cambió?"},
            }
        )


def test_a_translation_declares_one_locale_instead_of_inferring_two():
    with pytest.raises(ValidationError, match="exactly one locale"):
        Brief.model_validate(
            {
                "tenant": "demo",
                "mode": "brief",
                "locales": ["en", "es"],
                "deliverable": "translation",
                "parent_artifact_hash": "sha256:abc",
                "topic": {"question": "What changed?"},
            }
        )


def test_two_locales_are_two_originals_unless_parentage_is_declared(store, orchestrator):
    """The failure this prevents: reading `locales: [en, es]` as a translation."""
    post = new_post(store, make_brief(locales=["en", "es"]))
    result = orchestrator.run(post.id)
    assert set(result.artifacts) == {"en", "es"}
    for artifact in result.artifacts.values():
        assert artifact.role == "original"
        assert artifact.parent_hash == ""
        assert artifact.document["kind"] == "article"


def test_a_newsletter_edition_is_a_document_not_a_render():
    artifact = Artifact(
        locale="en",
        deliverable="newsletter_edition",
        title="This week",
        dek="Three things worth reading.",
        document={
            "items": [
                {
                    "title": "A piece",
                    "url": "https://example.org/a",
                    "summary": "What it says.",
                    "source_ids": ["p1"],
                }
            ]
        },
    )
    deliverables.apply(artifact)
    assert artifact.document["kind"] == "newsletter_edition"
    assert artifact.document["items"][0]["source_ids"] == ["p1"]


def test_site_copy_is_named_fields_for_the_webmaster():
    artifact = Artifact(
        locale="en",
        deliverable="site_copy",
        title="About us",
        document={"fields": [{"slot": "hero.heading", "value": "We repair chairs."}]},
    )
    deliverables.apply(artifact)
    assert artifact.document["kind"] == "site_copy"
    assert artifact.document["fields"][0]["slot"] == "hero.heading"


def test_social_copy_uses_the_same_social_surface():
    brief = Brief(
        tenant="demo",
        format="social",
        social=SocialBrief(
            copy_by_locale={"en": SocialCopy(headline="H", caption="C.")},
            image=SocialImage(asset_id="a", provenance="own_photo"),
            representation="own_service",
        ),
    )
    artifact = build_social_artifact(brief, "en", "post_social")
    artifacts = deliverables.apply(artifact)
    assert artifacts.document["kind"] == "social_copy"
    assert artifacts.document["locale"] == "en"
    assert artifacts.document["channel"] == "facebook_page"


def test_an_unknown_deliverable_is_refused():
    with pytest.raises(deliverables.DeliverableError):
        deliverables.validate("podcast", {"schemaVersion": "deliverable/1", "kind": "podcast"})
