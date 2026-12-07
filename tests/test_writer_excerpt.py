"""A standfirst ends on a sentence, not at a character count.

The Spanish weekly was published with an excerpt that stopped mid-sentence —
"... y obras a medio construir. Para un comprador, " — because the writer's
output was sliced at 400 characters. A reader saw a sentence that never ended.
The rule now lives in one function, and these are its cases.
"""

from __future__ import annotations

from editorial.models import Brief, Source
from editorial.providers.writer import _artifact_from_payload, trim_excerpt

# The published string. Its first 400 characters are the excerpt that shipped:
# they stop right after "Para un comprador, ". The last sentence end inside
# those 400 characters is the full stop after "a medio construir.".
PUBLISHED = (
    "El mercado de la Riviera Maya vive una corrección que casi nadie quiere nombrar. "
    "Las ventas cayeron, los permisos se acumulan y los compradores recorren esqueletos "
    "de concreto con la escritura en la mano. Los desarrolladores vendieron sobre planos "
    "y el efectivo se gastó antes de verter cemento. La costa está llena de grúas "
    "paradas, promesas de entrega y obras a medio construir. Para un comprador, "
    "el precio de la escritura no dice nada sobre lo que falta por construir, y la "
    "entrega sigue sin fecha."
)


def test_the_published_prefix_is_the_fixture():
    assert len(PUBLISHED[:400]) == 400
    assert PUBLISHED[:400].endswith("Para un comprador, ")


def test_within_the_limit_it_is_unchanged():
    text = "Una sola frase que cabe entera."
    assert trim_excerpt(text) == text
    assert trim_excerpt("x" * 400, 400) == "x" * 400


def test_over_the_limit_it_cuts_at_the_last_sentence_end():
    text = "Uno. Dos. Tres cuatro cinco seis siete."
    assert trim_excerpt(text, 10) == "Uno. Dos."


def test_a_question_and_an_exclamation_end_a_sentence():
    assert trim_excerpt("¿Comprar ahora? Depende del contrato y de la fecha.", 16) == "¿Comprar ahora?"
    assert trim_excerpt("¡El mercado cambió! Nadie firma todavía.", 19) == "¡El mercado cambió!"


def test_with_no_sentence_end_it_cuts_at_a_word_and_adds_nothing():
    text = "una cláusula larga sin punto final que sigue y sigue y sigue"
    cut = trim_excerpt(text, 30)
    assert cut == "una cláusula larga sin punto"
    assert not cut.endswith((".", "…", ",", ";", ":"))


def test_it_never_stops_on_a_comma_colon_or_conjunction():
    text = "el comprador pregunta por la escritura, el permiso, la fecha y el avance"
    cut = trim_excerpt(text, 58)
    assert not cut.endswith((",", ";", ":", " y", " el"))
    assert cut.startswith("el comprador")


def test_it_does_not_split_an_abbreviation():
    text = "El capital cruzó la frontera y se concentró en EE. UU. durante tres años, antes de volver."
    limit = text.index("EE.") + 3  # the window ends on the first dot of "EE. UU."
    cut = trim_excerpt(text, limit)
    assert not cut.endswith("EE.")
    assert not cut.endswith(".")
    assert "EE." not in cut


def test_it_keeps_an_abbreviation_whole_when_it_can():
    text = "El capital se concentró en EE. UU. durante tres años."
    assert trim_excerpt(text, len(text)) == text
    limit = text.index("UU.") + 4  # the window ends just after "UU. "
    assert trim_excerpt(text, limit) == "El capital se concentró en EE. UU."


def test_the_published_excerpt_ends_at_the_last_full_stop():
    cut = trim_excerpt(PUBLISHED)
    assert cut.endswith("a medio construir.")
    assert "Para un comprador" not in cut
    assert len(cut) <= 400


def test_the_writer_payload_uses_the_same_rule():
    source_text = "El mercado se enfrió y las ventas cayeron durante el año."
    data = {
        "title": "Qué compra un comprador en Tulum",
        "body_markdown": "## La costa\n\n" + (source_text + " ") * 3,
        "claims": [{"text": "Las ventas cayeron.", "source_id": "src_1"}],
        "excerpt": PUBLISHED,
    }
    artifact = _artifact_from_payload(
        data,
        brief=Brief.model_validate(
            {"tenant": "demo", "mode": "brief", "topic": {"question": "¿Qué pasa en Tulum?"}}
        ),
        locale="es",
        sources=[Source(id="src_1", url="https://example.mx/a", text=source_text,
                        passages=[source_text])],
        model="test",
    )
    assert artifact.excerpt.endswith("a medio construir.")
    assert "Para un comprador" not in artifact.excerpt
