"""Deterministic arithmetic over a structured, already-extracted assertion.

This module is isolated: nothing in the pipeline calls it yet. It does not read
prose, parse a sentence or infer what a source means. A caller supplies the
assertion already extracted into the shapes below, including the literal amount
spans that ground operands in actual :class:`~editorial.models.Source` passages.

The checker answers one narrow question: **is the asserted number or ordering
arithmetically consistent with the supplied operands?** It does not answer
whether the source sentence asserts that relationship. A
``numerically_consistent`` result is not semantic support; ``semantic_truth`` is
always ``None`` and the separate verifier still owns that judgement.

Assertion shapes (all numbers are exact decimal strings; floats are refused)::

    {
      "operation": "compare",
      "operator": "gt" | "gte" | "lt" | "lte" | "eq" | "ne",
      "left": OPERAND, "right": OPERAND,
    }
    {
      "operation": "difference",
      "minuend": OPERAND, "subtrahend": OPERAND,
      "result": "5350", "precision": 0,
    }
    {
      "operation": "percentage_change",
      "from": OPERAND, "to": OPERAND,
      "basis": "from" | "to",          # explicit denominator operand
      "result": "24.7", "precision": 1,
    }

An OPERAND is either exact or a closed range, and must carry exactly one
explicit unit marker: ``"currency": "USD"`` (three-letter ISO code) or
``"unit": "night"`` (non-monetary). Each bound needs a grounding::

    {
      "value": "1421", "currency": "USD",
      "grounding": {"source_id": "src_sre", "passage_id": "p_sre_2",
                    "span": "US$1,421"},
    }
    {
      "range": {
        "min": "500", "max": "800",
        "min_grounding": {"source_id": "src_sre", "passage_id": "p_sre_2",
                          "span": "US$500"},
        "max_grounding": {"source_id": "src_sre", "passage_id": "p_sre_2",
                          "span": "US$800"},
      },
      "currency": "USD",
    }

Every grounding is checked strictly. The span must occur at a token boundary
in the named passage, and must parse as one complete unambiguous literal in a
small explicit grammar:

* optional sign (``-`` or ``+``) before or after a currency marker;
* currency: ``US$`` or three uppercase ISO letters followed by whitespace;
* a number: plain digits/``.`` decimal, or comma grouping of exactly three
  digits per group after the first; ungrouped ``N.DDD`` is ambiguous and
  refused, as are comma decimals, missing signs and locale conventions;
* a non-monetary unit: whitespace then an alphabetic unit word.

The parsed Decimal and unit must equal the operand's declared value and
unit/currency for that bound. No locale is inferred; any other form is
``unresolved``. Source passages and passage_ids must be aligned in length.

Calculations require exact (non-range) operands. Arithmetic uses exact rational
values and integer rounding (``ROUND_HALF_UP``) so ambient Decimal context can
never round before the declared precision. Input length/scale is bounded.

Outcomes are closed: malformed input raises :class:`CalculationInputError`;
well-formed input that cannot be decided (wrong/missing ids or literals,
partial/ambiguous literals, mismatched values or units, overlapping ranges,
zero denominator, a range where an exact value is required) returns
``status="unresolved"`` with a stable reason code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Iterable, Literal, Mapping

from ..models import Source

__all__ = [
    "CalculationInputError",
    "CalculationResult",
    "check_calculation",
]

_MAX_DIGITS = 50
_MAX_SCALE = 12

_DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
_CURRENCY = re.compile(r"[A-Z]{3}")
_LITERAL = re.compile(
    r"^(?P<lead_sign>[+-])?"
    r"(?:(?P<usd>US\$[ \t]*)|(?P<code>[A-Z]{3})[ \t]+)?"
    r"(?P<mid_sign>[+-])?"
    r"(?:(?P<grouped>\d{1,3}(?:,\d{3})+)(?:\.(?P<gfrac>\d+))?|(?P<plain>\d+)(?:\.(?P<pfrac>\d+))?)"
    r"(?:[ \t]+(?P<unit>[A-Za-z][A-Za-z0-9_-]*))?$"
)
_OPERATORS = frozenset({"gt", "gte", "lt", "lte", "eq", "ne"})
_OPERATIONS = frozenset({"compare", "difference", "percentage_change"})
_BEFORE_BAD = frozenset(".,+-$€£%_")
_AFTER_BAD = frozenset("+-$€£%_")
_SIGN_LIKE = frozenset({"-", "+", "\u2212", "\ufe63"})


class CalculationInputError(ValueError):
    """The supplied assertion is not a well-formed structured assertion."""


@dataclass(frozen=True)
class CalculationResult:
    """Numeric-consistency outcome; never a semantic truth verdict."""

    operation: str
    status: Literal[
        "numerically_consistent",
        "numerically_inconsistent",
        "unresolved",
    ]
    reason: str
    actual: str | None = None
    expected: str | None = None
    detail: str = ""
    # Arithmetic cannot establish what the source sentence means.
    semantic_truth: None = None

    @property
    def consistent(self) -> bool:
        return self.status == "numerically_consistent"

    @property
    def unresolved(self) -> bool:
        return self.status == "unresolved"


class _Unresolved(Exception):
    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(reason)


@dataclass(frozen=True)
class _Bound:
    value: Decimal
    source_id: str
    passage_id: str
    span: str


@dataclass(frozen=True)
class _Grounding:
    source_id: str
    passage_id: str
    span: str


@dataclass(frozen=True)
class _Operand:
    low: _Bound
    high: _Bound
    exact: bool
    currency: str | None
    unit: str | None

    @property
    def bounds(self) -> tuple[_Bound, ...]:
        return (self.low,) if self.exact else (self.low, self.high)


@dataclass(frozen=True)
class _Literal:
    value: Decimal
    currency: str | None
    unit: str | None


def _bounded(value: Decimal, field: str) -> Decimal:
    digits = value.as_tuple().digits
    exponent = value.as_tuple().exponent
    scale = max(0, -exponent) if isinstance(exponent, int) else 0
    if len(digits) > _MAX_DIGITS:
        raise CalculationInputError(f"{field} exceeds {_MAX_DIGITS} digits")
    if scale > _MAX_SCALE:
        raise CalculationInputError(f"{field} exceeds {_MAX_SCALE} decimal places")
    return value


def _decimal(raw: Any, field: str) -> Decimal:
    if isinstance(raw, bool) or isinstance(raw, float):
        raise CalculationInputError(
            f"{field} must be an exact decimal string, not {type(raw).__name__}"
        )
    if isinstance(raw, int):
        raw = str(raw)
    if not isinstance(raw, str) or not _DECIMAL.fullmatch(raw):
        raise CalculationInputError(f"{field} is not an exact decimal string")
    unsigned = raw.lstrip("+-")
    integer, _, fraction = unsigned.partition(".")
    if len(integer) + len(fraction) > _MAX_DIGITS:
        raise CalculationInputError(f"{field} exceeds {_MAX_DIGITS} digits")
    if len(fraction) > _MAX_SCALE:
        raise CalculationInputError(f"{field} exceeds {_MAX_SCALE} decimal places")
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise CalculationInputError(f"{field} is not an exact decimal string") from exc
    if not value.is_finite():
        raise CalculationInputError(f"{field} must be finite")
    return _bounded(value, field)


def _grounding(raw: Any, field: str) -> _Grounding:
    if not isinstance(raw, Mapping):
        raise CalculationInputError(f"{field} must be an object")
    values = []
    for key in ("source_id", "passage_id", "span"):
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise CalculationInputError(f"{field}.{key} must be a non-empty string")
        values.append(value)
    return _Grounding(*values)


def _parse_literal(span: str) -> _Literal:
    match = _LITERAL.fullmatch(span)
    if match is None:
        raise _Unresolved("literal_unparsed", f"unsupported literal token {span!r}")
    lead_sign = match.group("lead_sign")
    mid_sign = match.group("mid_sign")
    if lead_sign and mid_sign:
        raise _Unresolved("literal_unparsed", f"repeated sign in {span!r}")
    sign = lead_sign or mid_sign or ""
    if match.group("grouped") is not None:
        integer = match.group("grouped").replace(",", "")
        fraction = match.group("gfrac") or ""
        raw_digits = integer + fraction
    else:
        integer = match.group("plain")
        fraction = match.group("pfrac") or ""
        if len(fraction) == 3:
            raise _Unresolved(
                "literal_unparsed",
                f"ambiguous decimal/grouping punctuation in {span!r}",
            )
        raw_digits = integer + fraction
    if len(raw_digits) > _MAX_DIGITS or len(fraction) > _MAX_SCALE:
        raise _Unresolved("literal_unparsed", f"literal exceeds decimal bounds: {span!r}")
    text = f"{'-' if sign == '-' else ''}{integer}"
    if fraction:
        text += f".{fraction}"
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise _Unresolved("literal_unparsed", f"unsupported literal token {span!r}") from exc
    currency = "USD" if match.group("usd") else match.group("code")
    unit = match.group("unit")
    if currency and unit:
        raise _Unresolved("literal_unparsed", f"literal mixes currency and unit: {span!r}")
    return _Literal(value, currency, unit)


def _anchored(passage: str, span: str) -> bool:
    start = 0
    while True:
        index = passage.find(span, start)
        if index < 0:
            return False
        start = index + 1
        before = passage[index - 1] if index > 0 else ""
        end = index + len(span)
        after = passage[end] if end < len(passage) else ""
        after2 = passage[end + 1] if end + 1 < len(passage) else ""
        if before and (before.isalnum() or before in _BEFORE_BAD):
            continue
        if after and (after.isalnum() or after in _AFTER_BAD):
            continue
        if after in {".", ","} and after2.isdigit():
            continue
        # A sign separated by spaces, a unicode minus, or accounting parentheses
        # around the token make the sign ambiguous even when the token itself
        # looks positive.
        left = index - 1
        while left >= 0 and passage[left] in " \t":
            left -= 1
        right = end
        while right < len(passage) and passage[right] in " \t":
            right += 1
        previous = passage[left] if left >= 0 else ""
        following = passage[right] if right < len(passage) else ""
        if previous in _SIGN_LIKE:
            continue
        if previous == "(" and following == ")":
            continue
        return True


def _units(raw: Mapping[str, Any], field: str) -> tuple[str | None, str | None]:
    currency = raw.get("currency")
    unit = raw.get("unit")
    if currency is not None and not isinstance(currency, str):
        raise CalculationInputError(f"{field}.currency must be a string")
    if unit is not None and not isinstance(unit, str):
        raise CalculationInputError(f"{field}.unit must be a string")
    currency = (currency or "").strip()
    unit = (unit or "").strip()
    if bool(currency) == bool(unit):
        raise _Unresolved(
            "ambiguous_units",
            f"{field} must name exactly one of currency or unit",
        )
    if currency:
        currency = currency.upper()
        if not _CURRENCY.fullmatch(currency):
            raise CalculationInputError(f"{field}.currency must be a three-letter code")
        return currency, None
    return None, unit


def _operand(raw: Any, field: str) -> _Operand:
    if not isinstance(raw, Mapping):
        raise CalculationInputError(f"{field} must be an object")
    currency, unit = _units(raw, field)
    has_value = "value" in raw
    has_range = "range" in raw
    if has_value == has_range:
        raise CalculationInputError(f"{field} must carry exactly one of value or range")
    if has_value:
        g = _grounding(raw.get("grounding"), f"{field}.grounding")
        bound = _Bound(_decimal(raw["value"], f"{field}.value"), g.source_id, g.passage_id, g.span)
        return _Operand(bound, bound, True, currency, unit)
    rng = raw["range"]
    if not isinstance(rng, Mapping):
        raise CalculationInputError(f"{field}.range must be an object")
    low = _decimal(rng.get("min"), f"{field}.range.min")
    high = _decimal(rng.get("max"), f"{field}.range.max")
    if low > high:
        raise CalculationInputError(f"{field}.range min is greater than max")
    g_low = _grounding(rng.get("min_grounding"), f"{field}.range.min_grounding")
    g_high = _grounding(rng.get("max_grounding"), f"{field}.range.max_grounding")
    return _Operand(
        _Bound(low, g_low.source_id, g_low.passage_id, g_low.span),
        _Bound(high, g_high.source_id, g_high.passage_id, g_high.span),
        False,
        currency,
        unit,
    )


def _check_grounding(
    bound: _Bound,
    currency: str | None,
    unit: str | None,
    sources: tuple[Source, ...],
    field: str,
) -> None:
    matching_sources = [s for s in sources if getattr(s, "id", None) == bound.source_id]
    if not matching_sources:
        raise _Unresolved("source_missing", f"{field} names unknown source_id {bound.source_id!r}")
    if len(matching_sources) > 1:
        raise _Unresolved("ambiguous_source", f"{field} source_id {bound.source_id!r} is duplicated")
    source = matching_sources[0]
    passages = list(getattr(source, "passages", None) or [])
    passage_ids = list(getattr(source, "passage_ids", None) or [])
    if len(passages) != len(passage_ids):
        raise _Unresolved(
            "passage_ids_mismatch",
            f"source {bound.source_id!r} has {len(passages)} passages and {len(passage_ids)} passage_ids",
        )
    pairs = list(zip(passage_ids, passages))
    hits = [i for i, (pid, _) in enumerate(pairs) if pid == bound.passage_id]
    if not hits:
        raise _Unresolved(
            "passage_missing",
            f"{field} names unknown passage_id {bound.passage_id!r} on {bound.source_id!r}",
        )
    if len(hits) > 1:
        raise _Unresolved(
            "ambiguous_passage",
            f"{field} passage_id {bound.passage_id!r} is duplicated on {bound.source_id!r}",
        )
    target = pairs[hits[0]][1]
    if bound.span not in target:
        for other in sources:
            for text in list(getattr(other, "passages", None) or []):
                if bound.span in text:
                    raise _Unresolved(
                        "literal_mismatch",
                        f"{field} span {bound.span!r} is not in the named passage",
                    )
        raise _Unresolved(
            "literal_absent",
            f"{field} span {bound.span!r} is absent from the named passage",
        )
    literal = _parse_literal(bound.span)
    if not _anchored(target, bound.span):
        raise _Unresolved(
            "literal_boundary",
            f"{field} span {bound.span!r} is not an anchored token in the passage",
        )
    if literal.value != bound.value:
        raise _Unresolved(
            "literal_value_mismatch",
            f"{field} declares {bound.value} but literal {bound.span!r} parses as {literal.value}",
        )
    declared = (currency, unit)
    parsed = (literal.currency, literal.unit)
    if parsed != declared:
        raise _Unresolved(
            "literal_unit_mismatch",
            f"{field} declares unit {declared} but literal {bound.span!r} parses as {parsed}",
        )


def _same_units(left: _Operand, right: _Operand) -> None:
    if (left.currency, left.unit) != (right.currency, right.unit):
        a = left.currency or left.unit
        b = right.currency or right.unit
        raise _Unresolved("unit_mismatch", f"operands use different units: {a!r} vs {b!r}")


def _check_operands(operands: tuple[tuple[str, _Operand], ...], sources: tuple[Source, ...]) -> None:
    for field, operand in operands:
        for bound in operand.bounds:
            _check_grounding(bound, operand.currency, operand.unit, sources, field)


def _fmt(value: Decimal) -> str:
    if value == 0:
        return "0"
    sign, digits, exponent = value.as_tuple()
    text = "".join(str(d) for d in digits)
    if exponent >= 0:
        text += "0" * exponent
    else:
        split = len(text) + exponent
        if split > 0:
            text = f"{text[:split]}.{text[split:]}"
        else:
            text = f"0.{'0' * -split}{text}"
        text = text.rstrip("0").rstrip(".")
    return f"-{text}" if sign else text


def _precision(raw: Any, field: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise CalculationInputError(f"{field} must be a non-negative integer")
    if raw > _MAX_SCALE:
        raise CalculationInputError(f"{field} exceeds {_MAX_SCALE}")
    return raw


def _round_half_up(value: Fraction, precision: int) -> Decimal:
    scaled = value * (10 ** precision)
    negative = scaled < 0
    numerator, denominator = abs(scaled.numerator), scaled.denominator
    quotient, remainder = divmod(numerator, denominator)
    if remainder * 2 >= denominator:
        quotient += 1
    if quotient == 0:
        return Decimal(0)
    digits = tuple(int(ch) for ch in str(quotient))
    return Decimal((1 if negative else 0, digits, -precision))


def _expected_at_precision(raw: Any, precision: int, field: str) -> Decimal:
    expected = _decimal(raw, field)
    if _round_half_up(Fraction(expected), precision) != expected:
        raise CalculationInputError(f"{field} has more precision than precision={precision}")
    return expected


def _compare(operator: str, left: _Operand, right: _Operand) -> bool | None:
    lmin, lmax = left.low.value, left.high.value
    rmin, rmax = right.low.value, right.high.value
    if operator == "gt":
        return True if lmin > rmax else False if lmax <= rmin else None
    if operator == "gte":
        return True if lmin >= rmax else False if lmax < rmin else None
    if operator == "lt":
        return True if lmax < rmin else False if lmin >= rmax else None
    if operator == "lte":
        return True if lmax <= rmin else False if lmin > rmax else None
    if operator == "eq":
        if lmin == lmax == rmin == rmax:
            return True
        return False if lmax < rmin or rmax < lmin else None
    # ne
    if lmax < rmin or rmax < lmin:
        return True
    return False if lmin == lmax == rmin == rmax else None


def check_calculation(assertion: Mapping[str, Any], sources: Iterable[Source]) -> CalculationResult:
    """Check one structured assertion, returning numeric consistency or unresolved."""
    if not isinstance(assertion, Mapping):
        raise CalculationInputError("assertion must be an object")
    operation = assertion.get("operation")
    if not isinstance(operation, str) or operation not in _OPERATIONS:
        raise CalculationInputError(f"unknown operation: {operation!r}")
    source_list = tuple(sources)
    try:
        return _run(assertion, operation, source_list)
    except _Unresolved as exc:
        return CalculationResult(operation, "unresolved", exc.reason, detail=exc.detail)


def _run(
    assertion: Mapping[str, Any],
    operation: str,
    sources: tuple[Source, ...],
) -> CalculationResult:
    if operation == "compare":
        operator = assertion.get("operator")
        if not isinstance(operator, str) or operator not in _OPERATORS:
            raise CalculationInputError(f"unknown comparator: {operator!r}")
        left = _operand(assertion.get("left"), "left")
        right = _operand(assertion.get("right"), "right")
        _same_units(left, right)
        _check_operands((("left", left), ("right", right)), sources)
        outcome = _compare(operator, left, right)
        if outcome is None:
            raise _Unresolved(
                "overlapping_ranges",
                "the closed ranges overlap or touch, so the ordering is indeterminate",
            )
        if outcome:
            return CalculationResult(operation, "numerically_consistent", "comparison_holds")
        return CalculationResult(
            operation,
            "numerically_inconsistent",
            "comparison_does_not_hold",
        )

    if operation == "difference":
        minuend = _operand(assertion.get("minuend"), "minuend")
        subtrahend = _operand(assertion.get("subtrahend"), "subtrahend")
        precision = _precision(assertion.get("precision"), "precision")
        expected = _expected_at_precision(assertion.get("result"), precision, "result")
        _same_units(minuend, subtrahend)
        _check_operands((("minuend", minuend), ("subtrahend", subtrahend)), sources)
        if not minuend.exact or not subtrahend.exact:
            raise _Unresolved("range_operand", "difference requires exact operands")
        actual = _round_half_up(
            Fraction(minuend.low.value) - Fraction(subtrahend.low.value), precision
        )
    else:
        start = _operand(assertion.get("from"), "from")
        end = _operand(assertion.get("to"), "to")
        basis = assertion.get("basis")
        if not isinstance(basis, str) or basis not in {"from", "to"}:
            raise CalculationInputError("basis must be 'from' or 'to'")
        precision = _precision(assertion.get("precision"), "precision")
        expected = _expected_at_precision(assertion.get("result"), precision, "result")
        _same_units(start, end)
        _check_operands((("from", start), ("to", end)), sources)
        if not start.exact or not end.exact:
            raise _Unresolved("range_operand", "percentage_change requires exact operands")
        denominator = start.low.value if basis == "from" else end.low.value
        if denominator == 0:
            raise _Unresolved("zero_denominator", f"percentage basis {basis!r} is zero")
        computed = (
            (Fraction(end.low.value) - Fraction(start.low.value))
            * 100
            / Fraction(denominator)
        )
        actual = _round_half_up(computed, precision)

    status = "numerically_consistent" if actual == expected else "numerically_inconsistent"
    reason = "calculation_matches" if actual == expected else "calculation_mismatch"
    return CalculationResult(
        operation, status, reason, actual=_fmt(actual), expected=_fmt(expected)
    )
