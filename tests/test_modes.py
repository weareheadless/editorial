"""Modes: one pipeline, and only the parts that are genuinely different.

A deliverable kind is a mode. It picks one instruction block and one output
shape; research, sources, claims, holds and hashing are the same code. These
tests pin the two things that make that claim true rather than aspirational:

* every kind names its own block, and the writer sends that block — a mode that
  silently borrows the article instruction is the defect this replaces;
* a newsletter edition and a page's fields become their own validated document,
  with no body, no pictures and no article word floor.
"""
from __future__ import annotations

import pytest

from editorial import deliverables
from editorial.deliverables import MODES
from editorial.models import Claim, PostState
from editorial.prompts import BY_NAME, Prompts
from editorial.providers.writer import FakeWriter, OpenAIWriter, WriterError

from .conftest import make_brief, new_post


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
        title="Example",
        text="A page of reporting states a fact that a summary can rest on.",
    )


def test_every_mode_names_a_block_that_exists():
    for kind, shape in MODES.items():
        assert shape.prompt in BY_NAME, (kind, shape.prompt)
        assert shape.kind == kind
    # Social is a mode with its own instruction block, written by the same
    # writer as every other shape.
    assert MODES["social_copy"].prompt == "writer.social"


@pytest.mark.parametrize(
    "kind, marker",
    [
        ("article", "Return JSON: {title, dek, slug, body_markdown"),
        ("guide", "Return JSON: {title, dek, slug, excerpt, sections"),
        ("newsletter_edition", "Return JSON: {title, intro, items"),
        ("site_copy", "Return JSON: {title, excerpt, fields"),
    ],
)
def test_the_writer_sends_the_block_of_the_mode_it_was_asked_for(kind, marker):
    """The instruction block on the wire is the mode's, not the article's."""
    capture: dict = {}

    def fake_call(system: str, user: str):
        capture["user"] = user
        return _payload(kind)

    writer = OpenAIWriter()
    writer._call = fake_call  # type: ignore[assignment]
    brief = make_brief(
        deliverable=kind,
        policy={
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    writer.write(
        brief=brief,
        voice=_voice(),
        locale="en",
        sources=[_source()],
    )
    assert marker in capture["user"]
    assert Prompts().render(MODES[kind].prompt, locale="en") in capture["user"]
    assert brief.artifact_kind == kind


def test_a_newsletter_is_an_edition_not_an_article(store, orchestrator):
    brief = make_brief(deliverable="newsletter_edition")
    result = orchestrator.run(new_post(store, brief).id)

    assert result.state == PostState.PUBLISHED
    artifact = result.artifacts["en"]
    assert artifact.deliverable == "newsletter_edition"
    assert artifact.body_markdown == ""
    assert artifact.assets == []
    document = artifact.document
    deliverables.validate("newsletter_edition", document)
    assert document["intro"]
    assert document["items"]
    # An item carries the link of the source it rests on, not one it invented.
    assert all(item["url"].startswith("http") for item in document["items"])
    assert all(item["source_ids"] for item in document["items"])
    assert artifact.status == "published"


def test_page_copy_fills_fields_without_a_body(store, orchestrator):
    brief = make_brief(deliverable="site_copy")
    result = orchestrator.run(new_post(store, brief).id)

    assert result.state == PostState.PUBLISHED
    artifact = result.artifacts["en"]
    assert artifact.deliverable == "site_copy"
    assert artifact.body_markdown == ""
    deliverables.validate("site_copy", artifact.document)
    assert artifact.document["fields"]
    assert all(field["slot"] and field["value"] for field in artifact.document["fields"])
    assert artifact.status == "published"


def test_a_copy_mode_that_asserts_nothing_is_not_held(store, orchestrator):
    """A button label states no fact, so there is nothing to prove.

    The article rule — a draft that attributes nothing has not done its job —
    belongs to a mode that was asked to report. A copy mode with no claims
    records evidence `none`; it does not invent a pass and it does not hold.
    """

    class QuietPunctuation(FakeWriter):
        def write(self, **kwargs):
            artifact = super().write(**kwargs)
            artifact.claims = []
            artifact.document = {
                "fields": [{"slot": "button.cta", "value": "Book a viewing"}]
            }
            return artifact

    orchestrator.writer = QuietPunctuation()
    brief = make_brief(deliverable="site_copy")
    result = orchestrator.run(new_post(store, brief).id)

    assert result.state == PostState.PUBLISHED
    artifact = result.artifacts["en"]
    assert artifact.evidence["status"] == "none"
    assert artifact.status == "published"


def test_an_item_that_rests_on_no_supplied_source_is_refused():
    """The edition names its sources; a made-up one is a writer defect.

    The guard is in the parser, not in the document schema: the frozen schema
    says an item has source_ids, and only this code can say whether they are
    ids of sources that were actually supplied.
    """
    from editorial.providers.writer import _edition_from_payload

    with pytest.raises(WriterError, match="rests on no supplied source"):
        _edition_from_payload(
            {
                "title": "This morning: the market",
                "intro": "A short introduction to the edition that says what it is about.",
                "items": [
                    {
                        "title": "A thing that did not happen",
                        "summary": "A sentence long enough to look like an item, citing nobody.",
                        "source_ids": ["src_not_supplied"],
                    }
                ],
                "claims": [],
            },
            brief=make_brief(deliverable="newsletter_edition"),
            locale="en",
            sources=[_source()],
            model="test",
        )


def test_social_copy_is_written_by_the_same_writer():
    """A social brief is a mode with a writer, not a verification-only surface."""
    capture: dict = {}

    def fake_call(system: str, user: str):
        capture["user"] = user
        return {
            "kicker": "TULUM",
            "headline": "The correction is real.",
            "subline": "",
            "caption": "The correction is real, and the rental case is not better.",
            "facts": [
                {
                    "text": "A page of reporting states a fact.",
                    "source_url": "https://example.org/a",
                }
            ],
            "images": [],
        }

    writer = OpenAIWriter()
    writer._call = fake_call  # type: ignore[assignment]
    brief = make_brief(
        deliverable="social_copy",
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    artifact = writer.write(
        brief=brief,
        voice=_voice(),
        locale="en",
        sources=[_source()],
    )

    assert Prompts().render("writer.social", locale="en") in capture["user"]
    deliverables.validate("social_copy", artifact.document)
    assert artifact.social is not None
    assert artifact.social.channel == "facebook_page"
    assert artifact.social.facts[0].source_url == "https://example.org/a"
    assert [claim.source_id for claim in artifact.claims] == ["src_1"]


def _payload(kind: str) -> dict:
    """The smallest answer each mode's parser accepts."""
    claim = {"text": "A page of reporting states a fact.", "source_id": "src_1"}
    if kind == "article":
        return {
            "title": "A title about the market",
            "dek": "A standfirst",
            "slug": "a-title",
            "body_markdown": (
                "## One\n\nA paragraph long enough to look like prose, and it "
                "attributes its fact so the writer's own guard does not fire "
                "before the mode can be observed."
            ),
            "excerpt": "A standfirst.",
            "meta_title": "A title",
            "meta_description": "A description of what the piece establishes.",
            "claims": [claim],
            "images": [],
        }
    if kind == "guide":
        return {
            "title": "A guide to the market",
            "dek": "A standfirst",
            "slug": "a-guide",
            "excerpt": "A standfirst.",
            "sections": [
                {
                    "heading": "What changed",
                    "paragraphs": [
                        {"text": "A paragraph that rests on the passage given.", "source_ids": ["src_1"]}
                    ],
                },
                {
                    "heading": "What it means",
                    "paragraphs": [
                        {"text": "Another paragraph that rests on the passage.", "source_ids": ["src_1"]}
                    ],
                },
            ],
            "claims": [claim],
        }
    if kind == "newsletter_edition":
        return {
            "title": "This morning: the market",
            "intro": "A short introduction to the edition that says what it is about.",
            "items": [
                {
                    "title": "What changed",
                    "summary": "A sentence that states what the item establishes.",
                    "source_ids": ["src_1"],
                }
            ],
            "claims": [claim],
        }
    if kind == "site_copy":
        return {
            "title": "Tulum",
            "excerpt": "A standfirst for the page.",
            "fields": [{"slot": "hero.headline", "value": "A headline that fits"}],
            "claims": [claim],
        }
    raise AssertionError(kind)
