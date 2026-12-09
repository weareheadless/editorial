"""A collection entry: one item of someone else's collection.

A site_copy document is a page's own copy. A collection entry is one row in a
CMS collection the destination defines, so the document is the destination's own
slots plus the schema they were read from — never a guide, a site page or an
article wearing a field names.

These tests pin the three things that make that claim true: the frozen schema is
closed, the brief refuses a field list it cannot answer, and the generation that
runs produces a document of its own kind (with the fake writer: no model call and
no network).
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from editorial import deliverables
from editorial.models import Artifact, Brief, PostState
from editorial.prompts import BY_NAME, Prompts
from editorial.providers.writer import FakeWriter, OpenAIWriter

from .conftest import make_brief, new_post

MINIMAL = {
    "schemaVersion": "deliverable/1",
    "kind": "collection_entry",
    "locale": "en",
    "fields": [{"slot": "summary", "value": "Guided reef dives leave at nine."}],
}

FULL = {
    "schemaVersion": "deliverable/1",
    "kind": "collection_entry",
    "locale": "es",
    "schemaId": "collection/dive-sites",
    "schemaRevision": "4",
    "title": "Playa del Carmen",
    "fields": [
        {"slot": "title", "value": "Playa del Carmen"},
        {"slot": "summary", "value": "Inmersiones guiadas desde la marina."},
        {"slot": "depth_m", "value": "18"},
    ],
}


def test_the_collection_entry_contract_is_frozen_and_closed():
    schema = deliverables.schema("collection_entry")
    assert schema["properties"]["kind"]["enum"] == ["collection_entry"]
    assert "fields" in schema["required"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["fields"]["minItems"] == 1
    assert "collection_entry" in deliverables.KINDS
    assert "writer.collection" in BY_NAME


def test_a_minimal_collection_entry_validates():
    deliverables.validate("collection_entry", MINIMAL)


def test_a_full_collection_entry_validates():
    deliverables.validate("collection_entry", FULL)


def test_a_collection_entry_rejects_a_property_the_collection_does_not_declare():
    with pytest.raises(deliverables.DeliverableError, match="unexpected field"):
        deliverables.validate(
            "collection_entry", {**MINIMAL, "body_markdown": "an article's surface"}
        )
    with pytest.raises(deliverables.DeliverableError, match="unexpected field"):
        deliverables.validate(
            "collection_entry",
            {**MINIMAL, "fields": [{"slot": "summary", "value": "x", "type": "markdown"}]},
        )


def test_a_collection_entry_needs_a_field():
    with pytest.raises(deliverables.DeliverableError, match="at least 1 item"):
        deliverables.validate("collection_entry", {**MINIMAL, "fields": []})


def test_a_collection_entry_needs_a_locale():
    document = {key: value for key, value in MINIMAL.items() if key != "locale"}
    with pytest.raises(deliverables.DeliverableError, match="missing required field 'locale'"):
        deliverables.validate("collection_entry", document)


def test_an_artifact_becomes_a_collection_entry_document_with_its_schema():
    artifact = Artifact(
        locale="en",
        deliverable="collection_entry",
        title="Playa del Carmen",
        document={
            "schemaId": "collection/dive-sites",
            "schemaRevision": "4",
            "fields": [{"slot": "summary", "value": "Guided reef dives leave at nine."}],
        },
    )
    deliverables.apply(artifact)
    document = artifact.document
    assert document["kind"] == "collection_entry"
    assert document["schemaId"] == "collection/dive-sites"
    assert document["schemaRevision"] == "4"
    # No article surface leaked into a closed collection document.
    assert "body_markdown" not in document
    assert "excerpt" not in document
    deliverables.validate("collection_entry", document)


def test_the_brief_accepts_a_collection_entry_that_names_its_slots():
    brief = Brief.model_validate(
        {
            "tenant": "demo",
            "format": "page_update",
            "deliverable": "collection_entry",
            "topic": {
                "question": "Which reef site suits a beginner diver?",
                "notes": "Collection slots: title, summary, reef_site.",
            },
            "target": {"mode": "update", "external_id": "entry_42"},
        }
    )
    assert brief.kind == "collection_entry"
    assert brief.artifact_kind == "collection_entry"


def test_the_brief_accepts_a_collection_entry_whose_slots_are_in_requirements():
    brief = Brief.model_validate(
        {
            "tenant": "demo",
            "deliverable": "collection_entry",
            "topic": {"question": "Which reef site suits a beginner diver?"},
            "requirements": {"action": "Fill the slots: title, summary, reef_site."},
        }
    )
    assert brief.kind == "collection_entry"


def test_the_brief_refuses_a_collection_entry_with_no_field_list():
    with pytest.raises(ValidationError, match="needs its field list"):
        Brief.model_validate(
            {
                "tenant": "demo",
                "deliverable": "collection_entry",
                "topic": {"question": "Which reef site suits a beginner diver?"},
            }
        )


def test_a_collection_entry_brief_still_needs_a_topic():
    with pytest.raises(ValidationError, match="mode=brief needs topic.question"):
        Brief.model_validate(
            {
                "tenant": "demo",
                "deliverable": "collection_entry",
                "topic": {"notes": "Collection slots: title, summary."},
            }
        )


def _voice():
    from editorial.providers.voice import Voice

    return Voice(
        id="demo",
        name="demo",
        guidance="Plain words.",
        banned=[],
        locale_guidance={},
        identity="You write for a demo business.",
    )


def _source():
    from editorial.models import Source

    return Source(
        id="src_1",
        url="https://example.org/a",
        title="Reef diving",
        text="The reef sites closest to the marina suit a beginner diver in calm water.",
    )


def test_the_writer_is_sent_the_collection_block_and_returns_its_document():
    capture: dict[str, str] = {}

    def fake_call(system: str, user: str) -> dict:
        capture["user"] = user
        return {
            "title": "Playa del Carmen",
            "fields": [{"slot": "summary", "value": "Guided reef dives leave at nine."}],
            "claims": [
                {
                    "text": "The reef sites closest to the marina suit a beginner diver.",
                    "source_id": "src_1",
                }
            ],
        }

    writer = OpenAIWriter()
    writer._call = fake_call  # type: ignore[assignment]
    brief = make_brief(
        deliverable="collection_entry",
        topic={
            "question": "Which reef site suits a beginner diver?",
            "notes": "Collection slots: title, summary.",
        },
    )
    artifact = writer.write(brief=brief, voice=_voice(), locale="en", sources=[_source()])

    assert "Return JSON: {title, fields: [{slot, value}]" in capture["user"]
    assert Prompts().render("writer.collection", locale="en") in capture["user"]
    assert artifact.document["fields"] == [
        {"slot": "summary", "value": "Guided reef dives leave at nine."}
    ]
    assert artifact.editorial["prompts"]["writer.collection"].startswith("sha256:")


def test_a_generation_with_a_collection_entry_produces_a_collection_entry_document(
    store, orchestrator
):
    assert isinstance(orchestrator.writer, FakeWriter)
    brief = make_brief(
        deliverable="collection_entry",
        format="page_update",
        target={"mode": "update", "external_id": "entry_42"},
        topic={
            "question": "Which reef site suits a beginner diver?",
            "notes": "Collection slots: title, summary, reef_site.",
        },
    )
    result = orchestrator.run(new_post(store, brief).id)

    assert result.state == PostState.PUBLISHED
    artifact = result.artifacts["en"]
    assert artifact.deliverable == "collection_entry"
    assert artifact.body_markdown == ""
    assert artifact.assets == []
    deliverables.validate("collection_entry", artifact.document)
    assert artifact.document["kind"] == "collection_entry"
    assert artifact.document["fields"]
    assert all(field["slot"] and field["value"] for field in artifact.document["fields"])


def test_the_brief_owns_the_schema_identity_and_closes_the_field_list():
    """A writer that fills a slot nobody declared is not copy, and a revision it
    repeats back is a guess: the collection the caller declared wins."""
    def fake_call(system: str, user: str) -> dict:
        return {
            "title": "Playa del Carmen",
            "schemaId": "collection/invented",
            "schemaRevision": "99",
            "fields": [
                {"slot": "summary", "value": "Guided reef dives leave at nine."},
                {"slot": "section.reef", "value": "An invented field."},
            ],
        }

    writer = OpenAIWriter()
    writer._call = fake_call  # type: ignore[assignment]
    brief = make_brief(
        deliverable="collection_entry",
        topic={"question": "Which reef site suits a beginner diver?"},
        destination={
            "collection": {
                "id": "collection/dive-sites",
                "revision": "7",
                "slots": [
                    {"slot": "title", "type": "TEXT", "required": True},
                    {"slot": "summary", "type": "TEXT", "required": False},
                ],
            }
        },
    )
    artifact = writer.write(brief=brief, voice=_voice(), locale="en", sources=[_source()])

    assert artifact.document["schemaId"] == "collection/dive-sites"
    assert artifact.document["schemaRevision"] == "7"
    assert artifact.document["fields"] == [
        {"slot": "summary", "value": "Guided reef dives leave at nine."}
    ]
    assert "section.reef" in artifact.editorial["dropped_slots"]
    artifact.deliverable = "collection_entry"
    deliverables.apply(artifact)
    assert artifact.document["kind"] == "collection_entry"
    deliverables.validate("collection_entry", artifact.document)


def test_the_fake_writer_fills_the_slots_the_brief_declares(store, orchestrator):
    brief = make_brief(
        deliverable="collection_entry",
        format="page_update",
        target={"mode": "update", "external_id": "entry_42"},
        topic={"question": "Which reef site suits a beginner diver?"},
        destination={
            "collection": {
                "id": "collection/dive-sites",
                "revision": "7",
                "slots": [
                    {"slot": "title", "type": "TEXT", "required": True},
                    {"slot": "summary", "type": "TEXT", "required": False},
                ],
            }
        },
    )
    result = orchestrator.run(new_post(store, brief).id)
    artifact = result.artifacts["en"]
    assert artifact.document["schemaId"] == "collection/dive-sites"
    assert artifact.document["schemaRevision"] == "7"
    assert {field["slot"] for field in artifact.document["fields"]} <= {"title", "summary"}
