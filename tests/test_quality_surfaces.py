"""``surfaces/1`` inventory: reader-visible values, paths, types and digest.

The inventory is an identity/coverage tool, not a semantic verifier. These tests
pin path stability, exact types, order, locale/deliverable binding, exclusion of
claims/evidence, Q0 extension mutation detection, typed-document traversal and
explicit unsupported/invalid coverage.
"""

from __future__ import annotations

import json

import pytest

from editorial import deliverables, quality_surfaces as surfaces
from editorial.models import (
    Artifact,
    Claim,
    SocialArtifact,
    SocialClaim,
    SocialFact,
    SocialImage,
    Source,
)

from . import q0_extension_replay as ext


def _article(**overrides) -> Artifact:
    values = {
        "locale": "en",
        "deliverable": "article",
        "title": "A reader title",
        "dek": "A reader dek.",
        "slug": "a-reader-title",
        "body_markdown": "## Heading\n\nBody paragraph with a [link](https://example.test/a).",
        "excerpt": "Reader excerpt.",
        "meta_title": "Meta title",
        "meta_description": "Meta description.",
        "primary_keyword": "reader keyword",
        "tags": ["first", "second"],
        "category": "Guides",
        "quote_pull": "Pull quote.",
    }
    values.update(overrides)
    return Artifact(**values)


def _by_path(inventory: dict) -> dict[str, dict]:
    return {entry["path"]: entry for entry in inventory["surfaces"]}


def test_q0_extension_subject_and_price_mutations_change_digest_and_path():
    cases = {case["case_id"]: case for case in ext.load_cases()}
    expectations = [
        (
            "newsletter_subject_clean",
            "newsletter_subject_unsupported",
            "/document/title",
            "November workshop notes: 14 chairs restored",
            "November workshop notes: 40 chairs restored",
            None,
        ),
        (
            "collection_field_clean",
            "collection_field_price_drift",
            "/document/fields/1/value",
            "£1,240",
            "£1,340",
            "starting_price",
        ),
    ]
    for clean_id, defective_id, path, clean_value, defective_value, slot in expectations:
        clean_artifact = ext.build_artifact(ext.candidate_input(cases[clean_id]))
        defective_artifact = ext.build_artifact(ext.candidate_input(cases[defective_id]))
        clean = surfaces.inventory_artifact(clean_artifact)
        defective = surfaces.inventory_artifact(defective_artifact)

        assert clean["locale"] == defective["locale"] == "en"
        assert clean["deliverable"] == defective["deliverable"]
        assert clean["digest"] != defective["digest"]
        assert surfaces.surfaces_digest(clean_artifact) == clean["digest"]

        clean_entry = _by_path(clean)[path]
        defective_entry = _by_path(defective)[path]
        assert clean_entry["type"] == "string"
        assert defective_entry["type"] == "string"
        assert clean_entry["value"] == clean_value
        assert defective_entry["value"] == defective_value
        if slot is not None:
            assert clean_entry["slot"] == defective_entry["slot"] == slot
        for artifact, digest in (
            (clean_artifact, clean["digest"]),
            (defective_artifact, defective["digest"]),
        ):
            roundtrip = Artifact.model_validate_json(artifact.model_dump_json())
            assert surfaces.inventory_artifact(roundtrip)["digest"] == digest

        # The pair's neutral metadata stays identical; only the typed surface
        # mutation moves the digest.
        for metadata_path in (
            "/title",
            "/dek",
            "/slug",
            "/meta_title",
            "/meta_description",
            "/document/intro"
            if path == "/document/title"
            else "/document/fields/0/value",
        ):
            assert _by_path(clean)[metadata_path] == _by_path(defective)[metadata_path]


def test_metadata_only_changes_move_digest_and_reach_their_paths():
    base = _article()
    base_inventory = surfaces.inventory_artifact(base)
    for field, new_value in (
        ("meta_title", "Another meta title"),
        ("meta_description", "Another description."),
        ("dek", "Another dek."),
        ("tags", ["first", "third"]),
    ):
        changed = _article(**{field: new_value})
        inventory = surfaces.inventory_artifact(changed)
        assert inventory["digest"] != base_inventory["digest"], field
        if field == "tags":
            assert _by_path(inventory)["/tags/1"]["value"] == "third"
        else:
            assert _by_path(inventory)[f"/{field}"]["value"] == new_value


def test_locale_and_deliverable_are_bound_into_the_digest():
    english = _article(locale="en")
    spanish = _article(locale="es")
    en_inventory = surfaces.inventory_artifact(english)
    es_inventory = surfaces.inventory_artifact(spanish)
    assert en_inventory["surfaces"] == es_inventory["surfaces"]
    assert en_inventory["locale"] == "en"
    assert es_inventory["locale"] == "es"
    assert en_inventory["digest"] != es_inventory["digest"]

    changed_locale = {**en_inventory, "locale": "es"}
    changed_deliverable = {**en_inventory, "deliverable": "guide"}
    assert surfaces.surfaces_digest(changed_locale) != en_inventory["digest"]
    assert surfaces.surfaces_digest(changed_deliverable) != en_inventory["digest"]
    assert surfaces.surfaces_digest(en_inventory) == en_inventory["digest"]


def test_order_is_preserved_for_legacy_lists_and_typed_documents():
    first = _article(tags=["a", "b", "c"])
    reordered = _article(tags=["c", "b", "a"])
    first_inv = surfaces.inventory_artifact(first)
    reordered_inv = surfaces.inventory_artifact(reordered)
    assert first_inv["digest"] != reordered_inv["digest"]
    assert [entry["path"] for entry in first_inv["surfaces"]] == [
        entry["path"] for entry in reordered_inv["surfaces"]
    ]
    first_by_path = _by_path(first_inv)
    reordered_by_path = _by_path(reordered_inv)
    assert first_by_path["/tags/0"]["value"] == "a"
    assert reordered_by_path["/tags/0"]["value"] == "c"

    def guide(order: list[str]) -> Artifact:
        sections = [
            {
                "heading": heading,
                "paragraphs": [{"text": f"Text for {heading}.", "source_ids": ["p1"]}],
            }
            for heading in order
        ]
        document = {
            "schemaVersion": "deliverable/1",
            "kind": "guide",
            "locale": "en",
            "title": "Guide",
            "sections": sections,
        }
        deliverables.validate("guide", document)
        return Artifact(
            locale="en",
            deliverable="guide",
            title="Guide",
            document=document,
        )

    forward = surfaces.inventory_artifact(guide(["One", "Two"]))
    backward = surfaces.inventory_artifact(guide(["Two", "One"]))
    assert forward["digest"] != backward["digest"]
    assert _by_path(forward)["/document/sections/0/heading"]["value"] == "One"
    assert _by_path(backward)["/document/sections/0/heading"]["value"] == "Two"


def test_non_text_numeric_typed_slots_preserve_exact_type_and_value():
    def collection(value):
        document = {
            "schemaVersion": "deliverable/1",
            "kind": "collection_entry",
            "locale": "en",
            "schemaId": "services",
            "schemaRevision": "1",
            "fields": [{"slot": "depth_m", "value": value}],
        }
        return Artifact(
            locale="en",
            deliverable="collection_entry",
            title="Reef dive",
            document=document,
        )

    integer_inv = surfaces.inventory_artifact(collection(18))
    other_integer_inv = surfaces.inventory_artifact(collection(19))
    string_inv = surfaces.inventory_artifact(collection("18"))
    float_inv = surfaces.inventory_artifact(collection(18.5))

    entry = _by_path(integer_inv)["/document/fields/0/value"]
    assert entry["type"] == "number"
    assert entry["value"] == 18 and isinstance(entry["value"], int)
    assert entry["slot"] == "depth_m"
    assert integer_inv["digest"] != other_integer_inv["digest"]
    assert integer_inv["digest"] != string_inv["digest"]
    assert _by_path(string_inv)["/document/fields/0/value"]["type"] == "string"
    float_entry = _by_path(float_inv)["/document/fields/0/value"]
    assert float_entry["type"] == "number"
    assert float_entry["value"] == 18.5
    # Numeric slot values violate the current frozen string-only schema; the
    # inventory still records the exact value and reports the invalid contract
    # coverage rather than coercing it.
    assert integer_inv["coverage"]["valid"] is False
    assert any(
        item["reason"] == "invalid_typed_document"
        for item in integer_inv["coverage"]["invalid"]
    )

    def site_copy(value):
        document = {
            "schemaVersion": "deliverable/1",
            "kind": "site_copy",
            "locale": "en",
            "title": "Site copy",
            "fields": [{"slot": "rooms", "value": value}],
        }
        return Artifact(
            locale="en", deliverable="site_copy", title="Site copy", document=document
        )

    site_inv = surfaces.inventory_artifact(site_copy(4))
    assert _by_path(site_inv)["/document/fields/0/value"]["type"] == "number"
    assert _by_path(site_inv)["/document/fields/0/value"]["value"] == 4


def test_asset_alt_caption_credit_and_links_are_inventoried():
    def artifact(alt: str = "Tulum coastline") -> Artifact:
        return _article(
            assets=[
                {
                    "id": "img_1",
                    "role": "cover",
                    "url": "https://images.example.test/cover.jpg",
                    "alt": alt,
                    "caption": "A caption under the cover.",
                    "credit": "Ana Ruiz",
                    "credit_url": "https://unsplash.test/@ana",
                    "photo_url": "https://unsplash.test/photos/1",
                }
            ]
        )

    inventory = surfaces.inventory_artifact(artifact())
    by_path = _by_path(inventory)
    for path, expected in (
        ("/assets/0/alt", "Tulum coastline"),
        ("/assets/0/caption", "A caption under the cover."),
        ("/assets/0/credit", "Ana Ruiz"),
        ("/assets/0/url", "https://images.example.test/cover.jpg"),
        ("/assets/0/credit_url", "https://unsplash.test/@ana"),
        ("/assets/0/photo_url", "https://unsplash.test/photos/1"),
    ):
        assert by_path[path]["value"] == expected
    changed = surfaces.inventory_artifact(artifact("Other alt"))
    assert changed["digest"] != inventory["digest"]


def test_social_visible_copy_is_inventoried_without_claims_or_research():
    social = SocialArtifact(
        channel="instagram",
        locale="en",
        kicker="KANAI",
        headline="49 homes. From $4.5 million.",
        subline="Sales opened this month.",
        caption="A branded residence is a different product.",
        page_url="https://example.test/kanai",
        facts=[SocialFact(text="49 homes", source_url="https://example.test/source")],
        image=SocialImage(
            asset_id="img", provenance="own_photo", credit="Photographer", alt="Tower"
        ),
        claims=[SocialClaim(text="CLAIM_ONLY", quote="QUOTE_ONLY", verdict="supported")],
    )
    artifact = _article(social=social)
    inventory = surfaces.inventory_artifact(artifact)
    by_path = _by_path(inventory)
    assert by_path["/social/kicker"]["value"] == "KANAI"
    assert by_path["/social/headline"]["value"] == "49 homes. From $4.5 million."
    assert by_path["/social/subline"]["value"] == "Sales opened this month."
    assert by_path["/social/caption"]["value"] == "A branded residence is a different product."
    assert by_path["/social/page_url"]["value"] == "https://example.test/kanai"
    assert by_path["/social/facts/0/text"]["value"] == "49 homes"
    assert by_path["/social/image/alt"]["value"] == "Tower"
    assert by_path["/social/image/credit"]["value"] == "Photographer"
    assert "CLAIM_ONLY" not in surfaces.canonical_surfaces_json(inventory)


def test_all_typed_deliverables_translation_and_source_ids_are_handled():
    guide_doc = {
        "schemaVersion": "deliverable/1",
        "kind": "guide",
        "locale": "es",
        "title": "Guía",
        "summary": "Resumen",
        "sections": [
            {
                "heading": "Empieza",
                "paragraphs": [{"text": "Texto.", "source_ids": ["p1"]}],
            }
        ],
    }
    translation_doc = {
        "schemaVersion": "deliverable/1",
        "kind": "translation",
        "locale": "es",
        "parent": {"artifact_hash": "sha256:parent-1", "locale": "en"},
        "targetKind": "guide",
        "document": guide_doc,
    }
    translation = Artifact(
        locale="es",
        deliverable="translation",
        role="localisation",
        parent_hash="sha256:parent-1",
        title="Guía",
        document=translation_doc,
    )
    inventory = surfaces.inventory_artifact(translation)
    by_path = _by_path(inventory)
    assert by_path["/document/document/title"]["value"] == "Guía"
    assert (
        by_path["/document/document/sections/0/paragraphs/0/text"]["value"] == "Texto."
    )
    assert all("source_ids" not in path for path in by_path)
    assert all("parent" not in path for path in by_path)
    assert inventory["coverage"]["valid"] is True

    newsletter_doc = {
        "schemaVersion": "deliverable/1",
        "kind": "newsletter_edition",
        "locale": "en",
        "title": "Weekly",
        "intro": "Intro.",
        "items": [
            {
                "title": "Item title",
                "url": "https://example.test/item",
                "summary": "Item summary.",
                "source_ids": ["p1"],
            }
        ],
    }
    deliverables.validate("newsletter_edition", newsletter_doc)
    newsletter = Artifact(
        locale="en",
        deliverable="newsletter_edition",
        title="Weekly",
        document=newsletter_doc,
    )
    newsletter_paths = _by_path(surfaces.inventory_artifact(newsletter))
    assert newsletter_paths["/document/items/0/title"]["value"] == "Item title"
    assert newsletter_paths["/document/items/0/url"]["value"] == "https://example.test/item"
    assert newsletter_paths["/document/items/0/summary"]["value"] == "Item summary."

    social_doc = {
        "schemaVersion": "deliverable/1",
        "kind": "social_copy",
        "locale": "en",
        "channel": "facebook_page",
        "kicker": "K",
        "headline": "H",
        "subline": "S",
        "caption": "C.",
        "page_url": "https://example.test/page",
        "facts": [{"text": "Fact", "source_url": "https://example.test/fact"}],
        "images": [],
    }
    deliverables.validate("social_copy", social_doc)
    social_artifact = Artifact(
        locale="en",
        deliverable="social_copy",
        title="H",
        document=social_doc,
    )
    social_paths = _by_path(surfaces.inventory_artifact(social_artifact))
    assert social_paths["/document/headline"]["value"] == "H"
    assert social_paths["/document/facts/0/text"]["value"] == "Fact"
    assert social_paths["/document/page_url"]["value"] == "https://example.test/page"


def test_malformed_and_unknown_shapes_have_explicit_coverage_and_escaped_paths():
    unknown = Artifact(
        locale="en",
        deliverable="podcast",
        title="Legacy title",
        document={"kind": "podcast", "title": "Unknown body"},
    )
    unknown_inv = surfaces.inventory_artifact(unknown)
    assert unknown_inv["coverage"]["valid"] is True
    assert unknown_inv["coverage"]["complete"] is False
    assert any(
        item["reason"] == "unknown_deliverable"
        and item["path"] == "/document"
        for item in unknown_inv["coverage"]["unsupported"]
    )
    assert "/title" in _by_path(unknown_inv)
    assert unknown_inv["digest"] == surfaces.inventory_artifact(unknown)["digest"]

    invalid = Artifact(
        locale="en",
        deliverable="newsletter_edition",
        title="Weekly",
        document={
            "schemaVersion": "deliverable/1",
            "kind": "newsletter_edition",
            "locale": "en",
            "title": "Weekly",
        },
    )
    invalid_inv = surfaces.inventory_artifact(invalid)
    assert invalid_inv["coverage"]["valid"] is False
    assert invalid_inv["coverage"]["complete"] is False
    assert any(
        item["reason"] == "invalid_typed_document"
        and item["path"] == "/document"
        for item in invalid_inv["coverage"]["invalid"]
    )

    article_doc = {
        "schemaVersion": "deliverable/1",
        "kind": "article",
        "locale": "en",
        "title": "Doc title",
        "slug": "doc-title",
        "body_markdown": "Doc body.",
        "sources": [],
        "claims": [],
        "campaign/note~x": "unknown visible?",
    }
    deliverables.validate("article", article_doc)
    unknown_field = Artifact(
        locale="en",
        deliverable="article",
        title="Doc title",
        document=article_doc,
    )
    unknown_field_inv = surfaces.inventory_artifact(unknown_field)
    assert unknown_field_inv["coverage"]["complete"] is False
    assert unknown_field_inv["coverage"]["valid"] is True
    assert any(
        item["reason"] == "unknown_document_field"
        and item["path"] == "/document/campaign~1note~0x"
        for item in unknown_field_inv["coverage"]["unsupported"]
    )
    assert "/document/campaign~1note~0x" not in _by_path(unknown_field_inv)

    bad_asset = _article(assets=[{"alt": "ok", "mystery/key": "v"}])
    bad_asset_inv = surfaces.inventory_artifact(bad_asset)
    assert bad_asset_inv["coverage"]["complete"] is False
    assert any(
        item["reason"] == "unknown_asset_field"
        and item["path"] == "/assets/0/mystery~1key"
        for item in bad_asset_inv["coverage"]["unsupported"]
    )

    non_object = Artifact(locale="en", deliverable="article")
    non_object.document = "not a dict"  # type: ignore[assignment]
    non_object_inv = surfaces.inventory_artifact(non_object)
    assert non_object_inv["coverage"]["valid"] is False
    assert any(
        item["reason"] == "invalid_typed_document"
        for item in non_object_inv["coverage"]["invalid"]
    )


def test_digest_is_stable_across_serialization_and_claims_or_evidence_changes():
    artifact = _article(
        body_markdown="Body sentence.",
        claims=[
            Claim(
                text="CLAIM_MARKER should not be hashed",
                quote="QUOTE_MARKER",
                source_id="s1",
                verdict="supported",
            )
        ],
        evidence={"needs_input": ["EVIDENCE_MARKER"]},
        sources=[Source(id="s1", url="https://example.test/a", text="SOURCE_MARKER")],
    )
    first = surfaces.inventory_artifact(artifact)
    payload = surfaces.canonical_surfaces_json(first)
    assert "CLAIM_MARKER" not in payload
    assert "QUOTE_MARKER" not in payload
    assert "EVIDENCE_MARKER" not in payload
    assert "SOURCE_MARKER" not in payload
    assert all("claims" not in path for path in _by_path(first))
    assert all("evidence" not in path for path in _by_path(first))
    assert all("sources" not in path for path in _by_path(first))

    roundtrip = Artifact.model_validate_json(artifact.model_dump_json())
    assert surfaces.inventory_artifact(roundtrip) == first

    changed_claims = _article(
        body_markdown="Body sentence.",
        claims=[
            Claim(
                text="CLAIM_MARKER changed",
                quote="QUOTE_MARKER changed",
                source_id="s2",
                verdict="unsupported",
            )
        ],
        evidence={"needs_input": ["EVIDENCE_MARKER changed"]},
        sources=[Source(id="s2", url="https://example.test/b", text="SOURCE_MARKER changed")],
    )
    assert surfaces.inventory_artifact(changed_claims)["digest"] == first["digest"]

    # Typed article document claims/sources are likewise excluded.
    doc = {
        "schemaVersion": "deliverable/1",
        "kind": "article",
        "locale": "en",
        "title": "Typed title",
        "slug": "typed-title",
        "body_markdown": "Typed body.",
        "sources": [{"id": "s1", "url": "https://example.test/a", "sha256": "sha256:1"}],
        "claims": [
            {
                "text": "TYPED_CLAIM_MARKER",
                "quote": "TYPED_QUOTE_MARKER",
                "source_id": "s1",
                "verdict": "supported",
                "support": "supported",
            }
        ],
    }
    typed = Artifact(
        locale="en", deliverable="article", title="Typed title", document=doc
    )
    typed_inv = surfaces.inventory_artifact(typed)
    typed_payload = surfaces.canonical_surfaces_json(typed_inv)
    assert "TYPED_CLAIM_MARKER" not in typed_payload
    assert "TYPED_QUOTE_MARKER" not in typed_payload
    assert "https://example.test/a" not in typed_payload
    changed_doc = json.loads(json.dumps(doc))
    changed_doc["claims"][0]["text"] = "TYPED_CLAIM_CHANGED"
    changed_doc["sources"][0]["url"] = "https://example.test/changed"
    changed_typed = Artifact(
        locale="en", deliverable="article", title="Typed title", document=changed_doc
    )
    assert surfaces.inventory_artifact(changed_typed)["digest"] == typed_inv["digest"]


def test_inventory_is_identity_only_not_a_semantic_verification_verdict():
    artifact = _article(body_markdown="False sentence.")
    inventory = surfaces.inventory_artifact(artifact)
    assert set(inventory) == {
        "schemaVersion",
        "locale",
        "deliverable",
        "surfaces",
        "coverage",
        "digest",
    }
    assert inventory["schemaVersion"] == "surfaces/1"
    assert "verified" not in inventory
    assert "supported" not in inventory
    assert surfaces.inventory_artifact(artifact) == inventory
    with pytest.raises(surfaces.SurfacesError):
        surfaces.inventory_artifact({"not": "an artifact"})  # type: ignore[arg-type]


def test_valid_real_article_newsletter_and_collection_have_complete_coverage():
    article = _article()
    deliverables.apply(article)
    cases = {case["case_id"]: case for case in ext.load_cases()}
    newsletter = ext.build_artifact(
        ext.candidate_input(cases["newsletter_subject_clean"])
    )
    collection = ext.build_artifact(
        ext.candidate_input(cases["collection_field_clean"])
    )

    for artifact in (article, newsletter, collection):
        inventory = surfaces.inventory_artifact(artifact)
        assert inventory["coverage"] == {
            "valid": True,
            "complete": True,
            "unsupported": [],
            "invalid": [],
        }, artifact.deliverable
        assert inventory["surfaces"]


def test_unknown_nested_field_cannot_silently_vanish():
    document = {
        "schemaVersion": "deliverable/1",
        "kind": "newsletter_edition",
        "locale": "en",
        "title": "Weekly",
        "intro": "Intro.",
        "items": [
            {
                "title": "Item title",
                "url": "https://example.test/item",
                "summary": "Item summary.",
                "source_ids": ["p1"],
                "nested/unknown~key": "must not be dropped silently",
            }
        ],
    }
    deliverables.validate("newsletter_edition", document)
    artifact = Artifact(
        locale="en",
        deliverable="newsletter_edition",
        title="Weekly",
        document=document,
    )
    inventory = surfaces.inventory_artifact(artifact)
    assert inventory["coverage"]["valid"] is True
    assert inventory["coverage"]["complete"] is False
    assert any(
        item["path"] == "/document/items/0/nested~1unknown~0key"
        and item["reason"] == "unknown_document_field"
        for item in inventory["coverage"]["unsupported"]
    )
    assert "/document/items/0/nested~1unknown~0key" not in _by_path(inventory)

    open_slot_doc = {
        "schemaVersion": "deliverable/1",
        "kind": "site_copy",
        "locale": "en",
        "title": "Site copy",
        "fields": [
            {
                "slot": "hero",
                "value": "Visible heading.",
                "unknown/extra": "must not vanish",
            }
        ],
    }
    deliverables.validate("site_copy", open_slot_doc)
    open_slot_inv = surfaces.inventory_artifact(
        Artifact(
            locale="en",
            deliverable="site_copy",
            title="Site copy",
            document=open_slot_doc,
        )
    )
    assert open_slot_inv["coverage"]["complete"] is False
    assert any(
        item["path"] == "/document/fields/0/unknown~1extra"
        and item["reason"] == "unknown_slot_field"
        for item in open_slot_inv["coverage"]["unsupported"]
    )
