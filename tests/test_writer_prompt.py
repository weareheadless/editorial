"""What the writer is told, and what it is not.

The pipeline's job is to put the research in front of a writer and get a piece
back. Every instruction beyond that is a decision taken from the person doing the
writing, and the history of this file is the evidence: two earlier versions
legislated about quotation, in opposite directions, and produced a Spanish
transcript and then a mildly better Spanish transcript.

So these tests hold the same property from the other side: the prompt carries the
material, and almost nothing about how to use it.
"""

from __future__ import annotations

from editorial.models import Brief, Claim, Coverage, Source
from editorial.providers.voice import BUILTIN
from editorial.providers.writer import _system_prompt, _write_prompt


def brief(**overrides) -> Brief:
    data = {
        "tenant": "demo",
        "mode": "brief",
        "locales": ["en"],
        "topic": {
            "question": "What does the slowdown mean for a buyer in Tulum?",
            "primary_keyword": "riviera maya real estate",
        },
        "business": {
            "name": "Susi MacDonald",
            "audience": "buyers and investors considering the Riviera Maya",
            "location": "Tulum, Mexico",
        },
        "evidence": {"context": "The market is corrective and oversupplied. Air arrivals fell 45%."},
    }
    data.update(overrides)
    return Brief.model_validate(data)


def sources() -> list[Source]:
    text = (
        "Las ventas cayeron hasta 15 por ciento en el segmento residencial "
        "turístico durante 2026, según la asociación inmobiliaria."
    )
    return [Source(id="src_1", url="https://example.mx/a", title="Por Esto!",
                   text=text, passages=[text])]


def test_the_research_reaches_the_writer_as_material():
    prompt = _write_prompt(brief=brief(), locale="en", sources=sources())
    assert "The market is corrective and oversupplied" in prompt
    assert "Air arrivals fell 45%" in prompt
    assert "Las ventas cayeron hasta 15 por ciento" in prompt


def test_the_assignment_is_the_question_and_the_reader():
    prompt = _write_prompt(brief=brief(), locale="en", sources=sources())
    assert "What does the slowdown mean for a buyer in Tulum?" in prompt
    assert "buyers and investors considering the Riviera Maya" in prompt


def test_the_excerpt_is_a_standfirst_with_a_length():
    prompt = _write_prompt(brief=brief(), locale="en", sources=sources())
    assert "at most 300 characters" in prompt
    assert "standfirst" in prompt
    assert "ending on a full stop" in prompt


def test_it_is_told_which_language_it_is_writing_in():
    """The one thing that must be said, because the sources are in another."""
    english = _write_prompt(brief=brief(), locale="en", sources=sources())
    assert "Write it in en" in english
    assert "write what it establishes in your own en" in english


def test_the_prompt_carries_no_rules_about_how_to_write():
    """The property. Not "the wording is right" — that there is no rubric.

    Every one of these sentences existed in a previous version, and each was a
    decision taken from the writer.
    """
    prompt = _write_prompt(brief=brief(), locale="en", sources=sources()).lower()
    for rubric in (
        "write one argument, not a survey",
        "structure the body with markdown headings",
        "never use a bold line as a section heading",
        "target length",
        "quotations are evidence, not material",
        "do not paste a paragraph",
        "every factual sentence must be supported",
        "copy 16 to 28 sentences",
        "be explicit about what the reporting does not measure",
        "leave the reader with three things",
        "return the sentence from a source that proves it",
    ):
        assert rubric not in prompt, rubric


def test_it_is_asked_only_to_attribute_each_fact():
    prompt = _write_prompt(brief=brief(), locale="en", sources=sources())
    assert "text is a factual statement the article makes and source_id is" in prompt
    assert "a statement you cannot attribute is one you must not make" in prompt


def test_the_voice_is_context_and_carries_no_writing_rules():
    """The system prompt is who is speaking, not a style guide."""
    prompt = _system_prompt(BUILTIN, "en")
    assert "Write in en" in prompt
    for rule in (
        "never paraphrase a quote",
        "keep the words, translate the telling",
        "never use the third person",
        "you may only state facts supported by the verified quotes",
    ):
        assert rule not in prompt.lower(), rule


def test_a_revision_carries_the_rejected_facts_and_the_previous_draft():
    from editorial.models import Artifact

    previous = Artifact(locale="en", title="A title",
                        body_markdown="## A\n\nThe draft that was rejected.")
    prompt = _write_prompt(
        brief=brief(), locale="en", sources=sources(),
        previous=previous, issues=["Sales fell 62 percent: 62% is in no source."],
    )
    assert "62% is in no source" in prompt
    assert "The draft that was rejected" in prompt
