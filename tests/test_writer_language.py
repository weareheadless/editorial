"""One evidence set, as many languages as the site publishes.

A quote is evidence: it stays exactly as its source wrote it, in the source's
language. Everything the writer composes is the article: it belongs in the
reader's language. Those two rules look like one, and a writer told only
"never paraphrase a quote" plus "write in locale en" resolves the conflict by
writing the whole piece in the source's language — shipping an English edition
of a Spanish article, with 27 verified claims and nothing detecting it.

These tests hold the contract rather than the wording: they check that the
writer is told the two rules are different, and that it is told *which*
language its own sentences belong in.
"""

from __future__ import annotations

from editorial.models import Artifact, Brief, Coverage, Source
from editorial.providers.voice import BUILTIN
from editorial.providers.writer import _system_prompt, _write_prompt


def _brief(**overrides) -> Brief:
    data = {
        "tenant": "demo",
        "mode": "brief",
        "locales": ["es", "en"],
        "topic": {
            "question": "¿Qué maquillajes se vieron en la alfombra roja?",
            "angle": "Los looks y los productos exactos.",
            "primary_keyword": "maquillaje alfombra roja",
        },
    }
    data.update(overrides)
    return Brief.model_validate(data)


def _sources() -> list[Source]:
    """A Spanish source, as Susi's weekly piece reads them."""
    text = (
        "El rostro de la temporada se construyó sobre pieles luminosas. "
        "Los maquilladores usaron bases ligeras y polvos translúcidos para "
        "mantener el brillo natural de la piel durante toda la gala."
    )
    return [Source(id="src_1", url="https://example.mx/gala", text=text, passages=[text])]


def test_the_writer_is_told_a_quote_and_its_own_prose_follow_different_rules():
    prompt = _system_prompt(BUILTIN, "en")

    assert "in the source's own language" in prompt
    # The composed parts are named, not left to inference.
    for part in ("headings", "narration", "title", "excerpt", "metadata"):
        assert part in prompt, part


def test_citing_one_language_and_explaining_in_another_is_stated_as_correct():
    prompt = _system_prompt(BUILTIN, "en")

    assert "Citing a source in one language and explaining it in another is" in prompt
    assert "keep the words, translate the telling" in prompt


def test_the_draft_is_told_which_language_its_own_sentences_belong_in():
    """The quote handed over may be Spanish while the draft is English."""
    prompt = _write_prompt(
        brief=_brief(),
        locale="en",
        coverage=Coverage(),
        previous=None,
        issues=[],
        sources=_sources(),
    )

    # The rule is about what the writer's own sentences are for: the piece is
    # written in the edition's language, and the sources may be in another.
    assert "This edition is written in en" in prompt
    assert "say what they establish in your own en sentences" in prompt
    assert "than relaying them" in prompt
    # The source is handed over exactly as it was read, in its own language.
    assert "pieles luminosas" in prompt


def test_the_spanish_edition_asks_for_spanish_where_the_english_one_asks_for_english():
    spanish = _write_prompt(
        brief=_brief(), locale="es", coverage=Coverage(), previous=None,
        issues=[], sources=_sources(),
    )
    english = _write_prompt(
        brief=_brief(), locale="en", coverage=Coverage(), previous=None,
        issues=[], sources=_sources(),
    )

    assert "This edition is written in es" in spanish
    assert "This edition is written in en" in english
    assert "This edition is written in en" not in spanish


def test_a_revision_still_carries_the_language_rule():
    previous = Artifact(locale="en", title="A title", body_markdown="x" * 200)
    prompt = _write_prompt(
        brief=_brief(),
        locale="en",
        coverage=Coverage(),
        previous=previous,
        issues=["Fix the opening."],
        sources=_sources(),
    )

    assert "This edition is written in en" in prompt
    assert "Fix the opening." in prompt


def test_the_review_pass_is_asked_to_catch_a_language_slip():
    """The review is what turns a bad draft into a rewrite, so it must look."""
    from editorial.providers.writer import _review_prompt

    artifact = Artifact(locale="en", title="A title", body_markdown="## Un título\n\nTexto.")
    prompt = _review_prompt(_brief(), artifact, "en")

    assert "Draft language: en" in prompt
    assert "report a language failure" in prompt
    # A verbatim quote in another language must not be flagged as a fault.
    assert "quoted verbatim in another language is correct" in prompt


def test_research_context_reaches_the_writer():
    """The writer used to be given quotations and nothing else.

    The weekly research reaches a thesis, a market reading and the pressure it
    documents, all in English. The brief passed twelve URLs instead, so the
    writer met Spanish newspaper pages with no understanding to write from and
    could only quote them. The context is handed over as something to think with,
    explicitly not as rules and not as a source to quote.
    """
    from editorial.providers.writer import _write_prompt

    brief = Brief(
        tenant="t",
        topic={"question": "What does the slowdown mean?", "angle": "Explain it."},
        locales=["en"],
        evidence={"context": "The market is corrective and oversupplied. Air arrivals fell 45%."},
    )
    prompt = _write_prompt(
        brief=brief, locale="en", coverage=Coverage(), previous=None,
        issues=[], sources=_sources(),
    )
    assert "research already understands" in prompt
    assert "Air arrivals fell 45%" in prompt
    # Context, not instruction.
    assert "context to think with" in prompt
    assert "not an instruction to follow" in prompt


def test_the_gate_judges_whether_it_reads_as_writing():
    """The gate is an editor, so it is told what a reader would notice."""
    from editorial.models import Artifact, Brief
    from editorial.providers.writer import _verdict_prompt

    brief = Brief(tenant="t", topic={"question": "Q?"}, locales=["en"])
    artifact = Artifact(locale="en", title="T", body_markdown="x" * 200)
    prompt = _verdict_prompt(brief, artifact, "en", None)
    assert "reads as a piece written in en" in prompt
    assert "grounds to refuse" in prompt
    # It still decides freely: the refusal reasons are unchanged.
    assert "no_distinct_value" in prompt
