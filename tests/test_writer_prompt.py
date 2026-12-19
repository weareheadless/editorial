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

import pytest

from editorial.models import (
    PASSAGE_CHAR_LIMIT,
    Brief,
    Claim,
    Coverage,
    Source,
)
from editorial.prompts import PARTS, WRITER_GUIDANCE, Prompts
from editorial.providers.voice import BUILTIN
from editorial.providers.writer import (
    WriterError,
    _passage_catalogue,
    _sources_prompt,
    _system_prompt,
    _write_prompt,
)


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


def test_shared_writer_guidance_is_generic_and_reaches_every_writer_mode():
    guidance = WRITER_GUIDANCE.lower()
    for principle in (
        "most useful change for the reader's decision",
        "what the evidence does not show",
        "central practical conclusion early in one sentence",
        "group attribution within each paragraph",
        "name the source at least once in every paragraph",
        "refer back only within that paragraph",
        "the same report",
        "attribution-required fact",
        "date, scope or counting basis",
        "cannot be compared",
        "trend claim",
        "disclosed conflict",
        "who said what",
        "compatible details",
        "one source gives two figures that look inconsistent",
        "say how that source relates them, or flag that it does not",
        "do not silently pick one or average them",
        "two bodies acted separately",
        "say who did what and when",
        "do not imply a joint action",
        "change a decision or a check",
        "compact reference",
        "voice profile's perspective",
        "first person",
        "never state an inference as fact",
    ):
        assert principle in guidance, principle
    # No industry, subject, audience or geography vocabulary: the same text
    # must work for any business and voice profile.
    for forbidden in (
        "real estate",
        "property",
        "properties",
        "buyer",
        "buyers",
        "seller",
        "market",
        "price",
        "prices",
        "rental",
        "hotel",
        "tourism",
        "condo",
        "apartment",
        "land",
        "title",
        "deposit",
        "permit",
        "closure",
        "developer",
        "development",
        "upholstery",
        "restaurant",
        "quintana",
        "bacalar",
        "playa del carmen",
    ):
        assert forbidden not in guidance, forbidden
    for part in PARTS:
        if not part.name.startswith("writer."):
            continue
        rendered = Prompts().render(part.name, locale="en")
        assert WRITER_GUIDANCE in rendered, part.name
        assert rendered.index(WRITER_GUIDANCE) > rendered.index("Return JSON:"), part.name


def test_it_is_asked_only_to_attribute_each_fact():
    prompt = _write_prompt(brief=brief(), locale="en", sources=sources())
    assert "text is a factual statement the article makes and source_id is" in prompt
    assert "a factual statement you cannot attribute is one you must not make" in prompt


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


def _bounded_source(source_id: str, passage: str) -> Source:
    return Source(
        id=source_id,
        url=f"https://example.mx/{source_id}",
        title=f"Long source {source_id}",
        text=passage,
        passages=[passage],
        passage_ids=[f"p_{source_id}"],
    )


def test_a_12000_code_point_passage_reaches_the_writer_whole():
    prefix, suffix = "START_", "_TAIL"
    passage = prefix + "x" * (PASSAGE_CHAR_LIMIT - len(prefix) - len(suffix)) + suffix
    assert len(passage) == 12000
    source = _bounded_source("src_long", passage)
    prompt = _write_prompt(
        brief=brief(), locale="en", sources=[source]
    )
    assert passage in prompt
    assert suffix in prompt
    assert passage in _sources_prompt([source])
    assert passage in _passage_catalogue([source])


def test_passage_over_12000_fails_closed_with_named_error():
    passage = "x" * (PASSAGE_CHAR_LIMIT + 1)
    source = _bounded_source("src_too_long", passage)
    calls = [
        lambda: _write_prompt(brief=brief(), locale="en", sources=[source]),
        lambda: _sources_prompt([source]),
        lambda: _passage_catalogue([source]),
    ]
    for call in calls:
        with pytest.raises(WriterError, match="passage_overflow"):
            call()


def test_joined_source_passages_over_total_bound_fail_closed(monkeypatch):
    from editorial.providers import writer as writer_module

    monkeypatch.setattr(writer_module, "PASSAGE_TOTAL_CHAR_LIMIT", 12000)
    passage = "x" * 7000
    bounded = [
        _bounded_source("src_one", passage),
        _bounded_source("src_two", passage),
    ]
    calls = [
        lambda: _write_prompt(brief=brief(), locale="en", sources=bounded),
        lambda: _sources_prompt(bounded),
        lambda: _passage_catalogue(bounded),
    ]
    for call in calls:
        with pytest.raises(WriterError, match="passages_total_overflow"):
            call()


def test_reader_assignment_reaches_the_writer_prompt():
    prompt = _write_prompt(
        brief=brief(
            reader={
                "who": "first-time buyers",
                "place": "Playa del Carmen",
                "decision": "whether to verify permits before paying a deposit",
            }
        ),
        locale="en",
        sources=sources(),
    )
    assert "The reader is first-time buyers." in prompt
    assert "The reader is in Playa del Carmen." in prompt
    assert (
        "The decision this piece informs: whether to verify permits before paying a deposit."
        in prompt
    )


def test_writer_guidance_carries_plan_origin_and_recommendation_rules():
    assert (
        "Write to the editorial plan you are given: lead with its thesis for "
        "this reader, and use one illustrative case per pattern instead of "
        "listing every case."
    ) in WRITER_GUIDANCE
    assert "In-text attribution names the origin of a fact" in WRITER_GUIDANCE
    assert (
        "name the publisher only when the publisher is reporting its own "
        "account or when distinguishing accounts in a disclosed conflict"
    ) in WRITER_GUIDANCE
    assert (
        "a clearly labelled recommendation may draw on general knowledge, "
        "and any factual statement inside advice still needs attribution"
    ) in WRITER_GUIDANCE


def test_length_correction_block_keeps_the_plan_instruction():
    from editorial.providers.writer import _correction_block

    block = _correction_block(
        [
            "Length correction: the draft is 1200 words against a target of "
            "900 words (10% tolerance). Write cut to 900 words.",
            "Required points to keep: State the fee and start date.",
        ]
    )
    assert "target length and the flagged sentences" in block
    assert "Length correction: the draft is 1200 words" in block
    assert "Required points to keep" in block
    assert "do not add new facts" in block
