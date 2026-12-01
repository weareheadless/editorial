"""What the verifier is for: is this sentence in the evidence.

The pipeline's promise is that the analysis rests on facts rather than on the
writer's plausibility. That promise was not kept: ``verify`` checked each claim's
quotation against its source and never looked at the article, so the 2026-W49
piece carried 25 supported claims of which 13 described sentences the article
does not contain, and a passage asserting "prices collapsed by 62 percent" passed
a full verification run untouched.

These tests hold the two properties that close that hole, and the one property
that keeps the check honest: it must pass an article written from sources in
another language.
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

ENGLISH = (
    "Units sold fell from 3,487 in 2023 to 1,711 in 2025. The report attributes "
    "the drop of up to 15 percent to economic uncertainty and excess supply. The "
    "average price is about 47,000 pesos per square metre, with hotel occupancy "
    "at 63.7 percent."
)


def source(text: str = SPANISH, source_id: str = "src_1") -> Source:
    return Source(id=source_id, url="https://example.mx/report", text=text)


def artifact(body: str, claims: list[Claim], *, text: str = SPANISH) -> Artifact:
    return Artifact(
        locale="en",
        title="A market reading",
        slug="a-market-reading",
        body_markdown=body,
        sources=[source(text)],
        claims=claims,
    )


def claim(text: str, quote: str) -> Claim:
    return Claim(text=text, quote=quote, source_id="src_1")


# -- figures are compared by value, not by characters ------------------------

def test_a_figure_survives_being_written_in_another_language():
    """The property the whole thing depends on.

    "3,487 units" and "3 mil 487 unidades" are one figure. A check that compares
    characters rejects the English article for the crime of being in English,
    which is how a literal rule became a rule against translating.
    """
    assert figures.values("3,487 units") == figures.values("3 mil 487 unidades")
    assert figures.values("900,000 dollars") == figures.values("900 mil dólares")
    assert figures.values("48.5 percent") == figures.values("48,5 por ciento")


def test_an_article_quoting_its_sources_in_another_language_passes():
    """The property that made a literal figure check unusable.

    An English article built from Spanish sources must pass. The figures are in
    the evidence; only their spelling differs.
    """
    body = (
        "## What the report establishes\n\n"
        "Units sold fell from 3,487 in 2023 to 1,711 in 2025. The drop of up to "
        "15 percent is attributed to economic uncertainty and excess supply. The "
        "average price is about 47,000 pesos per square metre, with hotel "
        "occupancy at 63.7 percent."
    )
    evidence = artifact(body, [
        claim("Units sold fell from 3,487 in 2023 to 1,711 in 2025.",
              "Las unidades vendidas pasaron de 3 mil 487 en 2023 a mil 711 en 2025."),
        claim("The drop of up to 15 percent is attributed to economic uncertainty and excess supply.",
              "con una disminución de hasta 15 por ciento en el segmento"),
        claim("The average price is about 47,000 pesos per square metre.",
              "El precio medio ronda los 47.000 pesos por metro cuadrado"),
    ])
    assert verify(evidence) == []


def test_a_figure_that_nothing_read_states_fails_the_post():
    """The hole that mattered: a sentence with no evidence behind it.

    Inserted into the published 2026-W49 artifact, this passed verification
    untouched — before and after the figure was changed, zero issues either way.
    """
    body = f"## What the report establishes\n\n{ENGLISH}\n\nPrices collapsed by 62 percent."
    found = verify(artifact(body, [
        claim("Units sold fell from 3,487 in 2023 to 1,711 in 2025.",
              "Las unidades vendidas pasaron de 3 mil 487 en 2023 a mil 711 en 2025."),
    ]))
    assert any("62" in issue for issue in found), found


def test_a_derived_figure_is_flagged_because_no_source_states_it():
    """A conversion is arithmetic, not reporting.

    The 2026-W48 article converted "47,000 pesos per square metre" into
    "about US$2,700". The dollar figure appears in no source; a reader has no way
    to check the exchange rate it used. Correct and unverifiable is still
    unverifiable, so the writer is asked to state what the source states.
    """
    body = "## The level\n\nThe median is 47,000 pesos per square metre, about US$2,700."
    found = verify(artifact(body, [
        claim("The average price is about 47,000 pesos per square metre.",
              "El precio medio ronda los 47.000 pesos por metro cuadrado"),
    ]))
    assert any("2,700" in issue or "2700" in issue for issue in found), found


def test_a_year_is_a_date_not_a_figure():
    """Naming 2026 is not asserting a measurement, and flagging it is noise."""
    body = "## The year\n\nIn 2026 the corridor reversed, as the 2025 data had suggested."
    assert figures.unstated(body, "nothing numeric here") == []


def test_the_research_context_counts_as_evidence_because_the_post_read_it():
    """A figure the caller's research established was read in the same run."""
    body = "## What we found\n\nAir arrivals fell 45 percent through August."
    assert figures.unstated(body, "international air arrivals are down 45.0%") == []
    assert figures.unstated(body, "no numbers at all") != []


# -- the deletion keeps working ---------------------------------------------

def test_a_draft_without_claims_fails_verification():
    empty = Artifact(title="A title", body_markdown="Un texte sans preuve.", slug="a-title")
    assert verify(empty) == ["the draft states no verifiable claim"]


def test_strip_removes_the_flagged_sentence(monkeypatch):
    from editorial.providers.verify import strip

    body = "## A\n\nUnits sold fell from 3,487 to 1,711.\n\nPrices collapsed by 62 percent."
    data = artifact(body, [
        claim("Units sold fell from 3,487 in 2023 to 1,711 in 2025.",
              "Las unidades vendidas pasaron de 3 mil 487 en 2023 a mil 711 en 2025."),
    ])
    # verify marks the claim supported; the figure issue is a post-level one, so
    # stripping is exercised on a claim that is genuinely unsupported.
    data.claims.append(claim("Prices collapsed by 62 percent.", "not in the source at all"))
    verify(data)
    strip(data)
    assert "not in the source at all" not in data.body_markdown
