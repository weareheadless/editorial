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

from editorial.models import Artifact, Brief, Claim, Coverage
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


def _quote(text: str = "El rostro de la temporada se construyó sobre pieles luminosas.") -> Claim:
    return Claim(text=text, quote=text, source_id="src_1", verdict="supported")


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
        quotes=[_quote()],
    )

    assert "A quotation may be in another language than en" in prompt
    assert "make your own surrounding sentence carry its meaning in en" in prompt
    assert "Do not append a translation" in prompt
    assert "Quote sparingly" in prompt
    # The quote itself is still handed over exactly as the source wrote it.
    assert _quote().quote in prompt


def test_the_spanish_edition_asks_for_spanish_where_the_english_one_asks_for_english():
    quotes = [_quote()]
    spanish = _write_prompt(
        brief=_brief(), locale="es", coverage=Coverage(), previous=None, issues=[], quotes=quotes
    )
    english = _write_prompt(
        brief=_brief(), locale="en", coverage=Coverage(), previous=None, issues=[], quotes=quotes
    )

    assert "make your own surrounding sentence carry its meaning in es" in spanish
    # The rule is the archive's: quote verbatim, argue in the reader's language.
    # Glossing every quote inline produced eleven "..." - restatement pairs and
    # read as a language lesson, so that instruction is gone.
    assert "make your own surrounding sentence carry its meaning in en" in english
    assert "make your own surrounding sentence carry its meaning in en" not in spanish
    assert "Do not append a translation" in english


def test_a_revision_still_carries_the_language_rule():
    previous = Artifact(locale="en", title="A title", body_markdown="x" * 200)
    prompt = _write_prompt(
        brief=_brief(),
        locale="en",
        coverage=Coverage(),
        previous=previous,
        issues=["Fix the opening."],
        quotes=[_quote()],
    )

    assert "make your own surrounding sentence carry its meaning in en" in prompt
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


def test_the_prompt_forbids_glossing_every_quote():
    """The archive quotes sparingly and argues in prose.

    One instruction — "immediately followed by its translation" — produced eleven
    "…" — English restatement pairs in a single article, 52 quote marks against
    the archive's 16, and it read as a bilingual lesson rather than an analysis.
    The rule is the archive's: keep the source's words verbatim, and let the
    writer's own sentence carry the meaning.
    """
    prompt = _write_prompt(
        brief=_brief(), locale="en", coverage=Coverage(), previous=None,
        issues=[], quotes=[_quote()],
    )
    assert "Do not append a translation" in prompt
    assert "do not turn the piece into a bilingual gloss" in prompt
    assert "Quote sparingly" in prompt
    # The instruction that caused it must be gone.
    assert "immediately followed by its translation" not in prompt


def test_glossing_every_quote_is_measured_not_judged():
    """W49 glossed five Spanish quotations inline; no other post does it once.

    Density was the wrong measure — archived posts legitimately carry 3 quote
    marks per hundred words. The defect is the *pattern*: a quoted Spanish run
    followed immediately by its English restatement. One is a courtesy to the
    reader; two or more makes the piece a bilingual lesson.
    """
    from editorial.providers.writer import gloss_pairs, over_quoted

    archive = (
        'The reporting adds that demand did not keep pace: "la demanda no mantuvo '
        'ese ritmo, ya que los desarrollos se multiplicaron". That is an inventory '
        "fact rather than a price fact, and the distinction matters to anyone "
        "underwriting a presale on this coast right now. "
    ) * 4
    assert gloss_pairs(archive) == 0
    assert not over_quoted(archive)

    lesson = (
        '"La incertidumbre económica y el exceso de oferta frenaron las decisiones '
        'de compra, con una disminución de hasta 15 por ciento" — economic '
        "uncertainty froze decisions. "
        '"las unidades vendidas pasaron de 3 mil 487 en 2023 a mil 711 en 2025" — '
        "units sold fell. "
        '"Explicó que si antes predominaban los departamentos destinados a estancias '
        'prolongadas, actualmente existe mayor interés por casas amplias" — he '
        "explained the shift. "
    )
    assert gloss_pairs(lesson) >= 2
    assert over_quoted(lesson)


def test_a_single_gloss_is_allowed():
    from editorial.providers.writer import over_quoted

    one = (
        '"la demanda no mantuvo ese ritmo, ya que los desarrollos se multiplicaron '
        'durante tres años" — demand did not keep that pace. The rest of the piece '
        "argues in English, which is the archive's shape. "
    )
    assert not over_quoted(one)
