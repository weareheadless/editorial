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
whether a figure is *plausible*; it only asks whether the numbers a sentence
states are numbers that the document it cites also states.

What this does not do: distinguish "15 percent of sales" from "15 percent of
units". That is what the claim and the source it names are for.

An identifier is not a figure. A source id, a content hash and a URL all carry
digits that are not a quantity, and read as a number they accuse an honest
sentence of stating something no source does.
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
    # "mil 711" is 1711: Spanish leads with the scale when the thousands group
    # is the whole number, and a rule that only reads "<digits> mil <tail>" turns
    # an honest sentence into an unsupported claim. This alternative must come
    # first so the scale is not read as a multiplier of the following digits.
    r"(?:(?P<leading>mil|thousand)\s+(?P<leading_tail>\d{1,3})\b)?"
    r"(?P<number>\d{1,3}(?:,\d{3})+(?:[.,]\d+)?|\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)?"
    r"(?:\s*(?P<scale>mil millones|millones|millón|millon|billion|million|mil|thousand)\b)?"
    # "3 mil 487": the group after a scale word continues the same figure.
    r"(?:\s*(?P<tail>\d{1,3})\b)?"
    r"(?:\s*(?P<percent>%|por ciento|percent))?",
    re.IGNORECASE,
)

# Things that are identifiers rather than quantities. `[src_2034224686]` is a
# citation marker, not two thousand million of anything; a URL's path numbers
# are an address; a hash is a hash. They are masked to spaces rather than cut
# out, so the words on either side do not run together.
IDENTIFIERS = re.compile(
    r"https?://[^\s<>()\[\]]+"  # a URL, with the numbers in its path
    r"|\bsha256:[0-9a-fA-F]+"  # a content hash
    r"|\bsrc_\w+"  # an internal source id
)


def _without_identifiers(text: str) -> str:
    """The text with ids, hashes and URLs blanked, everything else untouched."""
    return IDENTIFIERS.sub(lambda match: " " * len(match.group(0)), text)


def _decimal(raw: str) -> float:
    """Read one written number, deciding its decimal convention from its shape.

    3,487 and 3.487 are both 3487-ish; 3,487.5 and 3.487,5 are both thousands
    with a decimal. Grouping of exactly three digits is never a decimal part.
    """
    value = raw.strip()
    # A comma followed by exactly three digits is a thousands separator, but
    # only when it is a group: "6,230" is 6230 while "48,5" and "63,7" are
    # decimals. Both conventions appear in the same Spanish sources, so the
    # length of the group is what decides.
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
        return float(value.replace(",", ""))
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", value):
        return float(value.replace(".", "").replace(",", "."))
    if re.fullmatch(r"\d+,\d+", value):
        return float(value.replace(",", "."))
    return float(value.replace(",", ""))


def figures(text: str, *, years: bool = False) -> list[tuple[float, bool]]:
    """Every quantity in a text, as ``(value, is_percent)``.

    Years and bare small counts are not measurements and are skipped: an article
    naming 2026 or listing three questions has not asserted a figure, and
    treating those as numbers turns the check into noise nobody reads.

    ``years`` keeps them, for checking a single claim rather than a whole
    article: "sales slowed during 2026" is a statement the source can establish,
    and the year is the part of it that can be checked.
    """
    out: list[tuple[float, bool]] = []
    source_text = _without_identifiers(text or "")
    for match in NUMBER.finditer(source_text):
        leading = (match.group("leading") or "").casefold()
        if leading:
            # "mil 711" is one thousand seven hundred and eleven, not 711,000:
            # the written scale supplies the multiplier and the digits continue
            # the number, the same way "3 mil 487" does.
            try:
                value = 1e3 + float(match.group("leading_tail") or 0)
            except (TypeError, ValueError):
                continue
            percent = bool(match.group("percent"))
            out.append((round(value, 4), percent))
            continue
        raw = match.group("number")
        if not raw:
            continue
        scale = (match.group("scale") or "").casefold()
        try:
            value = _decimal(raw)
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
        elif not percent and "." not in raw and value < 1000:
            # A small bare number in running prose is usually not a measurement
            # — "three questions", "two sources". But it is a measurement when it
            # carries a unit, and this check exists to catch a figure that no
            # source states. So it is kept only when the words right after it are
            # a unit rather than an ordinary noun.
            following = source_text[match.end() : match.end() + 24].casefold()
            if not re.match(
                r"\s*(?:heures|horas|hours|jours|días|days|semaines|semanas|weeks|"
                r"mois|meses|months|ans|años|years|personnes|personas|people|"
                r"unités|unidades|units|chambres|habitaciones|rooms|étages|pisos|"
                r"floors|mètres|metros|metres|m2|m²|hectares?|km|kilom)",
                following,
            ):
                continue
        if not percent and not scale and 1000 <= value <= 2100 and value.is_integer() and "," not in raw and "." not in raw:
            # A bare four-digit number in that range is a year. "1,711" is not:
            # the separator says it is written as a quantity.
            if not years:
                continue
        out.append((round(value, 4), percent))
    return out


def values(text: str, *, years: bool = False) -> set[float]:
    """The magnitudes a text states, ignoring whether each is a percentage."""
    return {value for value, _percent in figures(text, years=years)}


def unstated(article: str, evidence: str) -> list[tuple[float, bool]]:
    """Figures the article states that the evidence does not, in order.

    Compared by magnitude only. A percentage and a count of the same size are
    treated as the same magnitude here because this cannot tell them apart; the
    claim and the document it cites carry that distinction, and this check exists
    to catch a number that appears nowhere at all.
    """
    known = values(evidence)
    missing: list[tuple[float, bool]] = []
    seen: set[tuple[float, bool]] = set()
    for figure in figures(article):
        if figure[0] in known or figure in seen:
            continue
        seen.add(figure)
        missing.append(figure)
    return missing
