from __future__ import annotations

import copy
import json

from editorial.models import Artifact, Claim, PostState, Source
from editorial.providers.translate import FakeTranslator
from editorial.providers.writer import FakeWriter
from editorial import guides

from .conftest import make_brief, new_post


SUPPORTED = "The registry recorded that condo prices fell 12 percent in the quarter."
UNSUPPORTED = "Agents also reported a 90 percent surge in sales across the coast."
CLOSING = "Buyers should still check their own numbers before they commit to a deposit."


def _source(text: str = SUPPORTED + " " + CLOSING) -> Source:
    return Source(
        id="src_1",
        url="https://example.test/report",
        title="Registry",
        text=text,
        passages=[text],
        sha256="sha256:" + "a" * 64,
    )


def _draft(
    *,
    body: str,
    claims: list[Claim],
    sources: list[Source] | None = None,
) -> Artifact:
    sources = sources or [_source()]
    return Artifact(
        locale="en",
        title="A market reading",
        slug="a-market-reading",
        body_markdown=body,
        sources=sources,
        claims=claims,
        editorial={"model": "test", "writer": "test"},
    )


def _brief(**policy):
    base = {
        "approval": "none",
        "publish": False,
        "min_words": 20,
        "fact_check_rounds": 0,
        "on_unverified": "hold",
    }
    base.update(policy)
    return make_brief(policy=base)


class DraftWriter(FakeWriter):
    def __init__(self, artifact: Artifact):
        self.artifact = artifact
        self.calls = []

    def write(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("previous") is not None:
            return kwargs["previous"].model_copy(deep=True)
        return self.artifact.model_copy(deep=True)


def test_deterministic_omission_removes_exactly_unsupported_sentence_and_ready(
    store, orchestrator
):
    artifact = _draft(
        body=f"## Market\n\n{SUPPORTED}\n\n{UNSUPPORTED}\n\n{CLOSING}",
        claims=[
            Claim(text=SUPPORTED, source_id="src_1"),
            Claim(text=UNSUPPORTED, source_id="src_1"),
        ],
    )
    writer = DraftWriter(artifact)
    orchestrator.writer = writer
    post = new_post(store, _brief())
    result = orchestrator.run(post.id)

    assert result.state == PostState.READY, result.error
    assert len(writer.calls) == 1
    out = result.artifacts["en"]
    assert UNSUPPORTED not in out.body_markdown
    assert SUPPORTED in out.body_markdown
    assert CLOSING in out.body_markdown
    assert "\n\n\n" not in out.body_markdown
    by_text = {claim.text: claim for claim in out.claims}
    assert by_text[SUPPORTED].verdict == "supported"
    assert by_text[SUPPORTED].support == "supported"
    assert by_text[UNSUPPORTED].verdict == "removed"
    assert out.evidence["supported"] == 1
    assert out.evidence["unsupported"] == 0
    events = [
        event
        for event in store.events(post.id)
        if event["type"] == "correction.omitted"
    ]
    assert len(events) == 1
    data = events[0]["data"]
    assert data["locale"] == "en"
    assert data["removed"] == 1
    assert data["sentences"] == [UNSUPPORTED[:120]]


def test_omission_guard_holds_when_writer_introduces_a_new_claim(
    store, orchestrator
):
    unsupported_claim = "Agents saw a 90 percent surge in coastal sales."
    artifact = _draft(
        body=f"## Market\n\n{SUPPORTED}\n\n{CLOSING}",
        claims=[
            Claim(text=SUPPORTED, source_id="src_1"),
            Claim(text=unsupported_claim, source_id="src_1"),
        ],
    )

    class AddingWriter(FakeWriter):
        def __init__(self):
            self.calls = []

        def write(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("previous") is None:
                return artifact.model_copy(deep=True)
            out = kwargs["previous"].model_copy(deep=True)
            out.claims = [
                claim for claim in out.claims if claim.text != unsupported_claim
            ]
            out.claims.append(
                Claim(
                    text="A brand new 77 percent claim appears in the rewrite.",
                    source_id="src_1",
                )
            )
            return out

    writer = AddingWriter()
    orchestrator.writer = writer
    post = new_post(store, _brief())
    result = orchestrator.run(post.id)

    assert result.state == PostState.HELD
    assert "new claim" in result.error
    assert "omission" in result.error
    assert len(writer.calls) == 2
    assert writer.calls[1].get("omit_sentences") == [unsupported_claim]
    held = result.artifacts["en"]
    assert held.status == "held"
    assert "brand new" not in " ".join(c.text for c in held.claims)


def test_omission_holds_when_word_floor_is_breached(store, orchestrator):
    artifact = _draft(
        body=f"## Market\n\n{SUPPORTED}\n\n{UNSUPPORTED}",
        claims=[
            Claim(text=SUPPORTED, source_id="src_1"),
            Claim(text=UNSUPPORTED, source_id="src_1"),
        ],
    )
    writer = DraftWriter(artifact)
    orchestrator.writer = writer
    post = new_post(store, _brief(min_words=30))
    result = orchestrator.run(post.id)

    assert result.state == PostState.HELD
    assert "below" in result.error and "words" in result.error
    held = result.artifacts["en"]
    assert held.status == "held"
    assert UNSUPPORTED not in held.body_markdown


def test_translation_runs_the_omission_pass(store, orchestrator):
    english_text = (
        "The sand is empty at sunrise and the public access closes at ten. "
        "Beach clubs take the shoreline for the rest of the day."
    )
    sections = [
        {
            "heading": "Beach",
            "paragraphs": [
                {
                    "text": "The sand is empty at sunrise and the public access closes at ten.",
                    "source_ids": ["src_1"],
                },
                {
                    "text": "Beach clubs take the shoreline for the rest of the day.",
                    "source_ids": ["src_1"],
                },
            ],
        }
    ]
    parent_post = new_post(store, make_brief())
    source = Source(
        id="src_1",
        url="https://example.test/beach",
        title="Beach",
        text=english_text,
        passages=[english_text],
        sha256="sha256:" + "b" * 64,
    )
    store.put_sources([source])
    parent = Artifact(
        id="art_parent",
        post_id=parent_post.id,
        locale="en",
        deliverable="guide",
        role="original",
        title="Tulum guide",
        slug="tulum-guide",
        body_markdown=guides.body_from_sections(sections),
        document={"sections": copy.deepcopy(sections)},
        sources=[source],
        claims=[
            Claim(
                text="The sand is empty at sunrise and the public access closes at ten.",
                quote="The sand is empty at sunrise and the public access closes at ten.",
                source_id="src_1",
            )
        ],
    )
    parent.content_hash = parent.fingerprint()
    store.put_artifact(parent)

    spanish_unsupported = "El precio sube 99 por ciento en la costa."

    class UnsupportedTranslator(FakeTranslator):
        def translate(self, *, parent, brief, locale):
            answer = super().translate(parent=parent, brief=brief, locale=locale)
            answer = copy.deepcopy(answer)
            answer["sections"][0]["paragraphs"][0]["text"] = spanish_unsupported
            answer["claims"][0]["text"] = spanish_unsupported
            return answer

    orchestrator.translator = UnsupportedTranslator()
    brief = make_brief(
        locales=["es"],
        deliverable="translation",
        parent_artifact_hash=parent.content_hash,
        evidence={"min_sources": 1},
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 10,
            "fact_check_rounds": 0,
            "on_unverified": "hold",
        },
    )
    result = orchestrator.run(new_post(store, brief).id)

    assert result.state == PostState.READY, result.error
    spanish = result.artifacts["es"]
    assert spanish_unsupported not in spanish.body_markdown
    assert spanish.claims[0].verdict == "removed"
    assert spanish_unsupported not in json.dumps(spanish.document)
    inner = spanish.document["document"]["sections"][0]["paragraphs"]
    assert len(inner) == 1
    assert inner[0]["source_ids"] == ["src_1"]
    events = [
        event
        for event in store.events(result.id)
        if event["type"] == "correction.omitted"
    ]
    assert events and events[0]["data"]["locale"] == "es"
    assert events[0]["data"]["removed"] == 1
    assert events[0]["data"]["sentences"] == [spanish_unsupported[:120]]
