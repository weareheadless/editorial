"""What the verifier is for: is this sentence in the evidence.

The pipeline's promise is that the analysis rests on facts rather than on the
writer's plausibility. That promise was not kept once: ``verify`` checked each
claim's quotation against its source and never looked at the article, so a
passage asserting "prices collapsed by 62 percent" passed a full verification run
untouched.

The contract now is smaller and harder to game. A claim is the statement the
article makes plus the document that establishes it, and ``verify`` asks whether
that document contains what the statement asserts. There is nothing to copy and
nothing to paraphrase, so the only way to pass is to be right.
"""

from __future__ import annotations

from editorial.models import Artifact, Claim, Source
from editorial.providers import figures
from editorial.providers.verify import verify

SPANISH = (
    "Las unidades vendidas pasaron de 3 mil 487 en 2023 a mil 711 en 2025. "
    "La incidencia económica y el exceso de oferta frenaron las decisiones de "
    "compra, con una disminución de hasta 15 por ciento en el segmento "
    "residencial turístico. El precio medio ronda los 47.000 pesos por metro "
    "cuadrado y la ocupación hotelera fue de 63,7 por ciento."
)


def source(text: str = SPANISH) -> Source:
    return Source(id="src_1", url="https://example.mx/report", text=text)


def artifact(body: str, claims: list[Claim], *, text: str = SPANISH) -> Artifact:
    return Artifact(
        locale="en",
        title="A market reading",
        slug="a-market-reading",
        body_markdown=body,
        sources=[source(text)],
        claims=claims,
    )


def claim(text: str, source_id: str = "src_1") -> Claim:
    return Claim(text=text, quote=SPANISH, source_id=source_id)


# -- a figure is proved by value, across languages ---------------------------

def test_a_figure_survives_being_written_in_another_language():
    """The property everything else depends on.

    "3,487 units" and "3 mil 487 unidades" are one figure. A check that compares
    characters rejects an English article for being in English, which is how a
    literal rule becomes a rule against translating.
    """
    assert figures.values("3,487 units") == figures.values("3 mil 487 unidades")
    assert figures.values("1,711 units") == figures.values("mil 711 unidades")
    assert figures.values("900,000 dollars") == figures.values("900 mil dólares")
    assert figures.values("48,5 por ciento") == figures.values("48.5 percent")
    assert figures.values("6,230 units") == figures.values("6.230 unidades")


def test_a_fact_stated_in_english_and_held_in_spanish_is_proved():
    body = (
        "## What the report establishes\n\n"
        "Units sold fell from 3,487 in 2023 to 1,711 in 2025. The average price "
        "is about 47,000 pesos per square metre and hotel occupancy was 63.7 percent."
    )
    data = artifact(body, [
        claim("Units sold fell from 3,487 in 2023 to 1,711 in 2025."),
        claim("The average price is about 47,000 pesos per square metre."),
        claim("Hotel occupancy was 63.7 percent."),
    ])
    assert verify(data) == []


def test_a_figure_that_nothing_read_states_fails_the_post():
    """The hole that mattered. This passed verification before, twice."""
    body = (
        "## What the report establishes\n\n"
        "Units sold fell from 3,487 in 2023 to 1,711 in 2025.\n\n"
        "Prices collapsed by 62 percent."
    )
    found = verify(artifact(body, [
        claim("Units sold fell from 3,487 in 2023 to 1,711 in 2025."),
        claim("Prices collapsed by 62 percent."),
    ]))
    assert any("62" in issue for issue in found), found


def test_a_small_figure_with_a_unit_is_still_a_figure():
    """A number under a thousand is a number when it counts something.

    "The build takes 3 hours and needs 4 people" passed every check because both
    figures were below the threshold that skips ordinary small integers in prose.
    """
    found = verify(artifact(
        "## The build\n\nThe build takes 3 hours and needs 4 people.",
        [claim("The build takes 3 hours and needs 4 people.")],
        text="Le montage annoncé prend moins d'une heure et se fait seul.",
    ))
    assert found, "an invented duration and crew size must not pass"


def test_a_year_is_a_date_not_a_figure():
    body = "## The year\n\nIn 2026 the corridor reversed, as the 2025 data had suggested."
    assert figures.unstated(body, "nothing numeric here") == []


# -- an identifier is not a figure -------------------------------------------

def test_an_identifier_is_not_a_figure():
    """The hold this came from: a citation marker read as 2,034,224,686.

    The Spanish body kept its inline source ids, and a ten-digit id read as a
    number is a figure no source states — so an honest article failed twice.
    """
    for text in (
        "See [src_2034224686] for the filing.",
        "The report is at https://x.test/2026/12/6/a-190 today.",
        "The receipt is sha256:abc.",
    ):
        assert figures.values(text) == set(), text
        assert figures.unstated(text, "no numbers here") == [], text


def test_a_real_figure_beside_an_identifier_is_still_read():
    text = (
        "Sales fell 15 percent [src_2034224686], per the filing at "
        "https://x.test/2026/12/6/a-190."
    )
    assert figures.values(text) == {15.0}


def test_identifiers_do_not_disturb_a_quantity_written_nearby():
    assert figures.values("1.595 unidades") == {1595.0}
    assert figures.values("mil 711 unidades") == {1711.0}


def test_the_research_context_counts_as_evidence_because_the_post_read_it():
    body = "## What we found\n\nAir arrivals fell 45 percent through August."
    assert figures.unstated(body, "international air arrivals are down 45.0%") == []
    assert figures.unstated(body, "no numbers at all") != []


# -- a claim must be about this article --------------------------------------

def test_a_claim_whose_figures_its_document_does_not_carry_fails():
    found = verify(artifact(
        "## The cause\n\nSupply built faster than demand.",
        [claim("Hotel occupancy rose to 88 percent after the new airport opened.")],
    ))
    assert any("88" in issue for issue in found), found


def test_a_claim_naming_a_source_that_was_not_read_fails():
    found = verify(artifact(
        "## The cause\n\nSales slowed in 2026.",
        [claim("Sales slowed in 2026.", source_id="src_9")],
    ))
    assert any("src_9" in issue for issue in found), found


def test_a_claim_with_no_readable_source_fails_rather_than_passing():
    data = artifact("## A\n\nSales slowed in 2026.", [claim("Sales slowed in 2026.")])
    data.sources[0].text = ""
    assert verify(data) != []


def test_a_draft_without_claims_fails_verification():
    empty = Artifact(title="A title", body_markdown="Un texte sans preuve.", slug="a-title")
    assert verify(empty) == ["the draft states no verifiable claim"]


def test_strip_removes_the_flagged_claim():
    from editorial.providers.verify import strip

    body = "## A\n\nUnits sold fell from 3,487 to 1,711.\n\nPrices collapsed by 62 percent."
    data = artifact(body, [
        claim("Units sold fell from 3,487 to 1,711."),
        claim("Prices collapsed by 62 percent."),
    ])
    verify(data)
    strip(data)
    assert "Prices collapsed" not in data.body_markdown
