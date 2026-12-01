"""The writer's contract: prose it writes, evidence it must name.

There used to be a stage before the writer that copied 16 to 28 sentences out of
the sources and told the writer those were the only facts it might state. The
article could only be those sentences plus commentary, which is what the 2026-W49
piece was: an English article about Spanish reporting, made of Spanish.

The contract now is narrower in what it constrains and broader in what it allows:
the writer reads the sources and writes the piece, and for every fact it states
it returns the sentence that proves it. What it may not do is state a fact no
document establishes — and that is checked, not requested.
"""

from __future__ import annotations

import pytest

from editorial.models import Artifact, Brief, Claim, Coverage, Source
from editorial.providers.verify import verify
from editorial.providers.writer import (
    WriterError,
    _artifact_from_payload,
    _write_prompt,
    restrict_internal_links,
)

TEXT = (
    "Le kit contient un cercle nu et un cercle à jeton avec pieds en epoxy blanc. "
    "Le tissu est collé sur une feuille de PVC rigide appelée polyphane, puis fixé "
    "sur les cercles métalliques. Le montage annoncé prend moins d'une heure."
)
QUOTE = (
    "Le tissu est collé sur une feuille de PVC rigide appelée polyphane, puis fixé "
    "sur les cercles métalliques."
)


def source(source_id: str = "src_1") -> Source:
    return Source(id=source_id, url="https://example.org/kit", text=TEXT, passages=[TEXT])


def brief() -> Brief:
    return Brief.model_validate(
        {"tenant": "demo", "mode": "brief", "topic": {"question": "Comment monter le kit ?"}}
    )


def payload(**overrides) -> dict:
    data = {
        "title": "Monter le kit en moins d'une heure",
        "body_markdown": (
            "## Le geste\n\n"
            "Le tissu est collé sur une feuille de PVC rigide appelée polyphane, puis "
            "fixé sur les cercles métalliques. C'est ce collage qui tient l'ensemble."
        ),
        "claims": [{"text": "Le tissu est collé sur du polyphane.", "quote": QUOTE,
                    "source_id": "src_1"}],
    }
    data.update(overrides)
    return data


def build(data: dict, sources: list[Source] | None = None) -> Artifact:
    return _artifact_from_payload(
        data,
        brief=brief(),
        locale="fr",
        sources=sources or [source()],
        coverage=Coverage(),
        model="test",
    )


def test_the_writer_is_given_the_sources_rather_than_a_list_of_quotations():
    """The defect in one assertion.

    A writer handed 28 pre-extracted sentences writes around 28 sentences. A
    writer handed the documents writes from them, and quotes where a source's
    own words earn the place.
    """
    prompt = _write_prompt(
        brief=brief(), locale="fr", coverage=Coverage(), previous=None,
        issues=[], sources=[source()],
    )
    # The document is present, with enough of it to work from.
    assert "polyphane" in prompt
    assert "<source id=\"src_1\"" in prompt
    # And the instruction is the one that constrains facts, not prose.
    assert "return the sentence from a source that proves it" in prompt
    assert "a statement you cannot source is a statement you must" in prompt
    # The old extraction stage must not survive anywhere in the prompt.
    assert "Copy 16 to 28 sentences" not in prompt
    assert "the ONLY facts you may state" not in prompt


def test_the_prompt_names_no_quote_count_because_a_piece_decides_how_many_it_needs():
    prompt = _write_prompt(
        brief=brief(), locale="fr", coverage=Coverage(), previous=None,
        issues=[], sources=[source()],
    )
    assert "16 to 28" not in prompt


def test_a_claim_carries_the_source_sentence_that_proves_it():
    artifact = build(payload())
    assert artifact.claims[0].quote == QUOTE
    assert artifact.claims[0].source_id == "src_1"
    # And it verifies against the source text the run actually read.
    assert verify(artifact) == []


def test_a_quote_that_is_not_in_its_source_fails_verification():
    data = payload(claims=[{
        "text": "Le kit comprend aussi la colle.",
        "quote": "Le kit comprend aussi la colle et une notice illustrée.",
        "source_id": "src_1",
    }])
    artifact = build(data)
    assert verify(artifact) != []


def test_a_claim_from_a_source_that_was_not_read_fails_verification():
    data = payload(claims=[{"text": "Le tissu est collé.", "quote": QUOTE,
                            "source_id": "src_2"}])
    artifact = build(data)
    assert any("src_2" in issue for issue in verify(artifact))


def test_no_claims_at_all_is_a_writer_failure_not_an_editorial_hold():
    """The writer was given the sources and named none of them.

    That is a bad draft worth another attempt, not a judgement that the subject
    cannot be supported. Telling the owner the evidence was insufficient made a
    transient writer failure look like a decision about the piece.
    """
    with pytest.raises(WriterError) as failure:
        build(payload(claims=[]))
    assert "named no source" in str(failure.value)


def test_a_revision_is_asked_to_fix_the_named_issues_and_keep_the_rest():
    previous = Artifact(locale="fr", title="Un titre", body_markdown="x" * 200)
    prompt = _write_prompt(
        brief=brief(), locale="fr", coverage=Coverage(), previous=previous,
        issues=["Fix the opening."], sources=[source()],
    )
    assert "Fix the opening." in prompt
    assert "keep everything" in prompt


def test_only_the_callers_internal_paths_survive():
    body = (
        "Dans [notre atelier](/atelier-tapisserie-normandie) nous pratiquons ces gestes. "
        "Pour un projet, [demandez un devis](/devis). "
        "Le crin vient de [la source](https://example.org/crin)."
    )
    cleaned, removed = restrict_internal_links(body, ["/devis"])
    assert removed == ["/atelier-tapisserie-normandie"]
    assert "[notre atelier]" not in cleaned
    assert "notre atelier" in cleaned
    assert "(/devis)" in cleaned
    assert "(https://example.org/crin)" in cleaned


def test_a_draft_without_claims_fails_verification():
    artifact = Artifact(title="A title", body_markdown="Un texte sans preuve.", slug="a-title")
    assert verify(artifact) == ["the draft states no verifiable claim"]


def test_a_malformed_completion_is_retried_not_failed(monkeypatch):
    """A model that answers in prose is one bad completion, not a verdict."""
    import httpx

    from editorial.providers.writer import OpenAIWriter

    responses = [
        "I'm sorry, I can't produce that.",  # not JSON
        '{"title": "ok"}',
    ]

    class Response:
        status_code = 200
        request = httpx.Request("POST", "https://example.test")

        def __init__(self, content: str):
            self._content = content

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": self._content}}]}

    monkeypatch.setattr(httpx, "post", lambda *a, **k: Response(responses.pop(0)))
    writer = OpenAIWriter(base_url="https://example.test", api_key="key", model="model")

    assert writer._call("system", "user") == {"title": "ok"}
    assert not responses
