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

    assert "Quoted material is kept verbatim" in prompt
    assert "immediately followed by its translation in en" in prompt
    assert "Never leave a quotation in another language standing alone" in prompt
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

    assert "immediately followed by its translation in es" in spanish
    # The rule changed with the 2026-W49 failure: an English edition must carry
    # English readings of Spanish quotations, not bare Spanish sentences.
    assert "immediately followed by its translation in en" in english
    assert "immediately followed by its translation in en" not in spanish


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

    assert "immediately followed by its translation in en" in prompt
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
