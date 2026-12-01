"""Figures, compared by value rather than by characters.

A fact is only a fact if the source actually states it. The verifier has always
checked quotations literally, which is the right rule for a quotation and the
wrong rule for a number: the same quantity is written five ways.

    3,487 units      3.487 unidades      3 mil 487
    900,000 dollars  900 mil dólares     US$900,000
    48.5 percent     48,5 por ciento     48.5%

A character comparison sees five different strings. An English article written
from Spanish sources will therefore fail a literal check on every figure it
carries, which is what made a naive check unusable here — and what made the
tempting alternative, trusting the writer, so easy to reach for.

So figures are extracted as values and compared as values. Nothing here judges
whether a figure is *plausible*; it only asks whether the numbers the article
states are numbers that something it read also states.

What this does not do: distinguish "15 percent of sales" from "15 percent of
units". That is what the claim and its quotation are for.
"""

from __future__ import annotations

import re

# Multipliers, longest first so "mil millones" is not read as "mil".
SCALES: tuple[tuple[str, float], ...] = (
    ("mil millones", 1e9),
    ("millones", 1e6),
    ("millón", 1e6),
    ("millon", 1e6),
    ("billion", 1e9),
    ("million", 1e6),
    ("mil", 1e3),
    ("thousand", 1e3),
)

NUMBER = re.compile(
    r"(?P<currency>[$€£]|USD|MXN|EUR)?[\s\u00a0]?"
    r"(?P<number>\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
    r"(?:\s*(?P<scale>mil millones|millones|millón|millon|billion|million|mil|thousand)\b)?"
    # "3 mil 487": the group after a scale word continues the same figure.
    r"(?:\s*(?P<tail>\d{1,3})\b)?"
    r"(?:\s*(?P<percent>%|por ciento|percent))?",
    re.IGNORECASE,
)


def _decimal(raw: str) -> float:
    """Read one written number, deciding its decimal convention from its shape.

    3,487 and 3.487 are both 3487-ish; 3,487.5 and 3.487,5 are both thousands
    with a decimal. Grouping of exactly three digits is never a decimal part.
    """
    value = raw.strip()
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
        return float(value.replace(",", ""))
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", value):
        return float(value.replace(".", "").replace(",", "."))
    if re.fullmatch(r"\d+,\d+", value):
        return float(value.replace(",", "."))
    return float(value.replace(",", ""))


def figures(text: str) -> list[tuple[float, bool]]:
    """Every quantity in a text, as ``(value, is_percent)``.

    Years and bare small counts are not measurements and are skipped: an article
    naming 2026 or listing three questions has not asserted a figure, and
    treating those as numbers turns the check into noise nobody reads.
    """
    out: list[tuple[float, bool]] = []
    for match in NUMBER.finditer(text or ""):
        scale = (match.group("scale") or "").casefold()
        try:
            value = _decimal(match.group("number"))
        except ValueError:
            continue
        percent = bool(match.group("percent"))
        # "15 por ciento" is one figure, not a percentage of a scale.
        if percent and scale:
            continue
        if scale:
            for word, factor in SCALES:
                if scale == word:
                    value *= factor
                    break
            tail = match.group("tail")
            # "3 mil 487" is 3487; "900 mil" on its own stays 900000.
            if tail and scale in {"mil", "thousand"} and value < 1e9:
                value += int(tail)
        elif not percent and "." not in match.group("number") and value < 1000:
            continue
        if not percent and not scale and 1000 <= value <= 2100 and value.is_integer():
            # A year. It is a date, and dates are checked by reading, not here.
            continue
        out.append((round(value, 4), percent))
    return out


def values(text: str) -> set[float]:
    """The magnitudes a text states, ignoring whether each is a percentage."""
    return {value for value, _percent in figures(text)}


def unstated(article: str, evidence: str) -> list[tuple[float, bool]]:
    """Figures the article states that the evidence does not, in order.

    Compared by magnitude only. A percentage and a count of the same size are
    treated as the same magnitude here because this cannot tell them apart; the
    claim and its quotation carry that distinction, and this check exists to
    catch a number that appears nowhere at all.
    """
    known = values(evidence)
    seen: set[tuple[float, bool]] = set()
    missing: list[tuple[float, bool]] = []
    for figure in figures(article):
        if figure[0] in known or figure in seen:
            continue
        seen.add(figure)
        missing.append(figure)
    return missing
