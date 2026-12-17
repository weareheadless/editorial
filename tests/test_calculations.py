from __future__ import annotations

import pytest

from editorial.models import Source
from editorial.providers.calculations import (
    CalculationInputError,
    check_calculation,
)


def _sources() -> tuple[Source, ...]:
    return (
        Source(
            id="src_decree",
            passages=[
                "Article 25 V(a) sets the permit to constitute a trust at MXN 27,000. "
                "Article 25 X sets a separate filing fee at MXN 13,000."
            ],
            passage_ids=["p_decree_1"],
        ),
        Source(
            id="src_sre",
            passages=[
                "The SRE fee table lists MXN 21,650 for issuance in 2026. The difference "
                "between the two amounts is MXN 5,350, about 24.7 percent.",
                "The permit to constitute a trust is MXN 27,000. The permit costs "
                "US$1,421. The annual bank charge is US$500 to US$800.",
                "Ranges run US$1,400 to US$2,000, US$700 to US$900, and "
                "US$1,000 to US$1,200.",
            ],
            passage_ids=["p_sre_1", "p_sre_2", "p_sre_3"],
        ),
    )


def _exact(
    value: str,
    span: str,
    *,
    source: str = "src_sre",
    passage: str = "p_sre_2",
    **units: str,
) -> dict:
    return {
        "value": value,
        **units,
        "grounding": {
            "source_id": source,
            "passage_id": passage,
            "span": span,
        },
    }


def _range(
    low: str,
    high: str,
    low_span: str,
    high_span: str,
    *,
    source: str = "src_sre",
    passage: str = "p_sre_2",
    **units: str,
) -> dict:
    return {
        "range": {
            "min": low,
            "max": high,
            "min_grounding": {
                "source_id": source,
                "passage_id": passage,
                "span": low_span,
            },
            "max_grounding": {
                "source_id": source,
                "passage_id": passage,
                "span": high_span,
            },
        },
        **units,
    }


def _permit_vs_charge(operator: str) -> dict:
    return {
        "operation": "compare",
        "operator": operator,
        "left": _exact("1421", "US$1,421", currency="USD"),
        "right": _range("500", "800", "US$500", "US$800", currency="USD"),
    }


def test_permit_above_range_both_directions():
    above = check_calculation(_permit_vs_charge("gt"), _sources())
    assert above.status == "numerically_consistent"
    assert above.reason == "comparison_holds"

    below = check_calculation(_permit_vs_charge("lt"), _sources())
    assert below.status == "numerically_inconsistent"
    assert below.reason == "comparison_does_not_hold"

    assert check_calculation(_permit_vs_charge("lte"), _sources()).status == "numerically_inconsistent"


def _mxn_operand(value: str, span: str, *, source: str, passage: str) -> dict:
    return _exact(value, span, source=source, passage=passage, currency="MXN")


def test_difference_and_percentage_change_with_explicit_basis():
    difference = {
        "operation": "difference",
        "minuend": _mxn_operand("27000", "MXN 27,000", source="src_decree", passage="p_decree_1"),
        "subtrahend": _mxn_operand("21650", "MXN 21,650", source="src_sre", passage="p_sre_1"),
        "result": "5350",
        "precision": 0,
    }
    ok = check_calculation(difference, _sources())
    assert (ok.status, ok.reason, ok.actual, ok.expected) == (
        "numerically_consistent",
        "calculation_matches",
        "5350",
        "5350",
    )
    assert check_calculation({**difference, "result": "5000"}, _sources()).status == (
        "numerically_inconsistent"
    )

    base = {
        "operation": "percentage_change",
        "from": _mxn_operand("21650", "MXN 21,650", source="src_sre", passage="p_sre_1"),
        "to": _mxn_operand("27000", "MXN 27,000", source="src_decree", passage="p_decree_1"),
        "result": "24.7",
        "precision": 1,
    }
    pct = check_calculation({**base, "basis": "from"}, _sources())
    assert (pct.status, pct.actual) == ("numerically_consistent", "24.7")

    # The basis is explicit: dividing by the other operand gives a different value.
    other_basis = check_calculation({**base, "basis": "to", "result": "19.8"}, _sources())
    assert (other_basis.status, other_basis.actual) == ("numerically_consistent", "19.8")
    wrong = check_calculation({**base, "basis": "to"}, _sources())
    assert (wrong.status, wrong.actual, wrong.expected) == (
        "numerically_inconsistent",
        "19.8",
        "24.7",
    )

    with pytest.raises(CalculationInputError):
        check_calculation(base, _sources())


def test_zero_denominator_is_unresolved():
    zero_source = Source(
        id="src_zero",
        passages=["A zero charge is MXN 0."],
        passage_ids=["p_zero"],
    )
    zero = _mxn_operand("0", "MXN 0", source="src_zero", passage="p_zero")
    nonzero = _mxn_operand("27000", "MXN 27,000", source="src_decree", passage="p_decree_1")
    for basis in ("from", "to"):
        from_operand, to_operand = (zero, nonzero) if basis == "from" else (nonzero, zero)
        result = check_calculation(
            {
                "operation": "percentage_change",
                "from": from_operand,
                "to": to_operand,
                "basis": basis,
                "result": "0",
                "precision": 0,
            },
            _sources() + (zero_source,),
        )
        assert (result.status, result.reason) == ("unresolved", "zero_denominator")


def _negative_sources() -> tuple[Source, ...]:
    return (
        Source(
            id="src_negative",
            passages=[
                "The balance moved from -150.50 points to -100.25 points. "
                "The low was -5 points and the high was -2 points."
            ],
            passage_ids=["p_negative"],
        ),
    )


def test_negative_values_compare_and_subtract():
    src = _negative_sources()
    low = _exact("-5", "-5 points", source="src_negative", passage="p_negative", unit="points")
    high = _exact("-2", "-2 points", source="src_negative", passage="p_negative", unit="points")
    assert (
        check_calculation(
            {"operation": "compare", "operator": "lt", "left": low, "right": high}, src
        ).status
        == "numerically_consistent"
    )
    assert (
        check_calculation(
            {"operation": "compare", "operator": "gt", "left": low, "right": high}, src
        ).status
        == "numerically_inconsistent"
    )

    difference = {
        "operation": "difference",
        "minuend": _exact(
            "-150.50", "-150.50 points", source="src_negative", passage="p_negative", unit="points"
        ),
        "subtrahend": _exact(
            "-100.25", "-100.25 points", source="src_negative", passage="p_negative", unit="points"
        ),
        "result": "-50.25",
        "precision": 2,
    }
    result = check_calculation(difference, src)
    assert (result.status, result.actual, result.expected) == (
        "numerically_consistent",
        "-50.25",
        "-50.25",
    )


def test_different_currency_units_and_overlapping_intervals_are_unresolved():
    # The same digits in another currency are not comparable.
    mixed = _permit_vs_charge("gt")
    mixed["right"] = _range(
        "500", "800", "US$500", "US$800", source="src_sre", passage="p_sre_2", currency="MXN"
    )
    assert check_calculation(mixed, _sources()).reason == "unit_mismatch"

    mixed_difference = {
        "operation": "difference",
        "minuend": _mxn_operand("27000", "MXN 27,000", source="src_decree", passage="p_decree_1"),
        "subtrahend": _exact("21650", "MXN 21,650", source="src_sre", passage="p_sre_1", currency="USD"),
        "result": "5350",
        "precision": 0,
    }
    assert check_calculation(mixed_difference, _sources()).reason == "unit_mismatch"

    # An unrelated range that overlaps the single value does not settle an ordering.
    overlap_single = {
        "operation": "compare",
        "operator": "gt",
        "left": _exact("1421", "US$1,421", currency="USD"),
        "right": _range("1400", "2000", "US$1,400", "US$2,000", passage="p_sre_3", currency="USD"),
    }
    assert check_calculation(overlap_single, _sources()).reason == "overlapping_ranges"

    # Two overlapping closed ranges are indeterminate for strict and weak orders.
    left_range = _range("500", "800", "US$500", "US$800", currency="USD")
    right_range = _range("700", "900", "US$700", "US$900", passage="p_sre_3", currency="USD")
    for operator in ("gt", "gte", "lt", "lte", "eq", "ne"):
        result = check_calculation(
            {"operation": "compare", "operator": operator, "left": left_range, "right": right_range},
            _sources(),
        )
        assert (result.status, result.reason) == ("unresolved", "overlapping_ranges")

    # Ranges that touch at a boundary are still indeterminate.
    touching = check_calculation(
        {"operation": "compare", "operator": "lt", "left": left_range, "right": right_range},
        _sources(),
    )
    assert (touching.status, touching.reason) == ("unresolved", "overlapping_ranges")

    # Disjoint ranges settle an ordering.
    disjoint_right = _range("1000", "1200", "US$1,000", "US$1,200", passage="p_sre_3", currency="USD")
    settled = check_calculation(
        {"operation": "compare", "operator": "lt", "left": left_range, "right": disjoint_right},
        _sources(),
    )
    assert settled.status == "numerically_consistent"

    # A calculation needs exact operands, not a range.
    range_difference = {
        "operation": "difference",
        "minuend": left_range,
        "subtrahend": _exact("500", "US$500", currency="USD"),
        "result": "500",
        "precision": 0,
    }
    assert check_calculation(range_difference, _sources()).reason == "range_operand"

    # Identical non-monetary units compare; a different unit does not.
    points = _exact("-5", "-5 points", source="src_negative", passage="p_negative", unit="points")
    nights = _exact("-2", "-2 points", source="src_negative", passage="p_negative", unit="nights")
    assert (
        check_calculation(
            {"operation": "compare", "operator": "lt", "left": points, "right": nights},
            _negative_sources(),
        ).reason
        == "unit_mismatch"
    )


def test_grounding_requires_ids_and_literals_in_actual_passages():
    bad_span = {
        "operation": "compare",
        "operator": "gt",
        "left": _exact("1421", "US$9,999", currency="USD"),
        "right": _range("500", "800", "US$500", "US$800", currency="USD"),
    }
    assert check_calculation(bad_span, _sources()).reason == "literal_absent"

    # The span exists under another passage, not the passage it was attached to.
    mismatched = _permit_vs_charge("gt")
    mismatched["left"]["grounding"]["passage_id"] = "p_sre_1"
    assert check_calculation(mismatched, _sources()).reason == "literal_mismatch"

    wrong_source = _permit_vs_charge("gt")
    wrong_source["left"]["grounding"]["source_id"] = "src_missing"
    assert check_calculation(wrong_source, _sources()).reason == "source_missing"

    wrong_passage = _permit_vs_charge("gt")
    wrong_passage["right"]["range"]["min_grounding"]["passage_id"] = "p_missing"
    assert check_calculation(wrong_passage, _sources()).reason == "passage_missing"

    duplicate = list(_sources()) + [
        Source(
            id="src_dup",
            passages=["US$1,421", "US$1,421"],
            passage_ids=["p_dup", "p_dup"],
        )
    ]
    dup_assertion = _permit_vs_charge("gt")
    dup_assertion["left"] = _exact(
        "1421", "US$1,421", source="src_dup", passage="p_dup", currency="USD"
    )
    assert check_calculation(dup_assertion, duplicate).reason == "ambiguous_passage"

    # Source.text is not the grounded passage list.
    text_only = (
        Source(
            id="src_text",
            text="US$1,421 US$500 US$800",
            passages=["No literal amounts here."],
            passage_ids=["p_text"],
        ),
    )
    text_assertion = _permit_vs_charge("gt")
    text_assertion["left"] = _exact(
        "1421", "US$1,421", source="src_text", passage="p_text", currency="USD"
    )
    assert check_calculation(text_assertion, text_only).reason == "literal_absent"


def test_ambiguous_units_fail_unresolved():
    no_units = _permit_vs_charge("gt")
    del no_units["left"]["currency"]
    assert check_calculation(no_units, _sources()).reason == "ambiguous_units"

    both = _permit_vs_charge("gt")
    both["left"]["unit"] = "points"
    assert check_calculation(both, _sources()).reason == "ambiguous_units"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda a: a.update(operation="evaluate"),
        lambda a: a.update(operator="approx"),
        lambda a: a["left"].update(value=1421.0),
        lambda a: a["left"].update(value=True),
        lambda a: a["left"].update(value="__import__('os').system('true')"),
        lambda a: a["left"].update(value="NaN"),
        lambda a: a["left"].update(value="1,421"),
        lambda a: a["left"].update(range={"min": "1", "max": "2"}),
        lambda a: a["right"]["range"].update(min="900"),
        lambda a: a["left"]["grounding"].update(span=""),
    ],
)
def test_malformed_assertions_raise(mutate):
    assertion = _permit_vs_charge("gt")
    mutate(assertion)
    with pytest.raises(CalculationInputError):
        check_calculation(assertion, _sources())


def test_calculation_input_validation():
    base = {
        "operation": "difference",
        "minuend": _mxn_operand("27000", "MXN 27,000", source="src_decree", passage="p_decree_1"),
        "subtrahend": _mxn_operand("21650", "MXN 21,650", source="src_sre", passage="p_sre_1"),
        "result": "5350",
        "precision": 0,
    }
    for change in (
        {"precision": -1},
        {"precision": True},
        {"precision": 1.0},
        {"result": "5350.1"},
        {"minuend": _range("800", "500", "US$500", "US$800", currency="MXN")},
    ):
        with pytest.raises(CalculationInputError):
            check_calculation({**base, **change}, _sources())
    with pytest.raises(CalculationInputError):
        check_calculation({"operation": "unknown"}, _sources())
    with pytest.raises(CalculationInputError):
        check_calculation(["not", "a", "mapping"], _sources())  # type: ignore[arg-type]

    # A result with more decimals than the declared precision is malformed.
    with pytest.raises(CalculationInputError):
        check_calculation({**base, "result": "5350.01", "precision": 1}, _sources())


def test_numeric_consistency_is_not_semantic_truth():
    unrelated = (
        Source(
            id="src_unrelated",
            passages=[
                "The unit price is US$1,421 tomorrow; a separate fee is US$500 to US$800."
            ],
            passage_ids=["p_unrelated"],
        ),
    )
    assertion = _permit_vs_charge("gt")
    assertion["left"] = _exact(
        "1421", "US$1,421", source="src_unrelated", passage="p_unrelated", currency="USD"
    )
    assertion["right"] = _range(
        "500",
        "800",
        "US$500",
        "US$800",
        source="src_unrelated",
        passage="p_unrelated",
        currency="USD",
    )
    result = check_calculation(assertion, unrelated)
    assert result.status == "numerically_consistent"
    assert result.semantic_truth is None


# --- strict grounding regression tests (red before the strict literal parser) ---

def _strict_source() -> tuple[Source, ...]:
    return (
        Source(
            id="src_strict",
            passages=[
                "The permit costs US$1,421. The annual bank charge is US$500 to US$800.",
                "The change was -5 points; the limit is 10 points.",
                "The fee is MXN 1.421 and the noted figure is about MXN 27,000. Also US$5000.",
            ],
            passage_ids=["p_costs", "p_points", "p_forms"],
        ),
    )


def _strict_operand(
    value: str,
    span: str,
    passage: str,
    *,
    source_id: str = "src_strict",
    currency: str | None = None,
    unit: str | None = None,
) -> dict:
    operand = {
        "value": value,
        "grounding": {"source_id": source_id, "passage_id": passage, "span": span},
    }
    if currency is not None:
        operand["currency"] = currency
    if unit is not None:
        operand["unit"] = unit
    return operand


def test_rejects_invented_value_behind_matching_span():
    assertion = {
        "operation": "compare",
        "operator": "lt",
        "left": _strict_operand("421", "US$1,421", "p_costs", currency="USD"),
        "right": {
            "range": {
                "min": "500",
                "max": "800",
                "min_grounding": {"source_id": "src_strict", "passage_id": "p_costs", "span": "US$500"},
                "max_grounding": {"source_id": "src_strict", "passage_id": "p_costs", "span": "US$800"},
            },
            "currency": "USD",
        },
    }
    result = check_calculation(assertion, _strict_source())
    assert (result.status, result.reason) == ("unresolved", "literal_value_mismatch")


def test_rejects_currency_swap_between_literal_and_declared_units():
    assertion = {
        "operation": "compare",
        "operator": "gt",
        "left": _strict_operand("1421", "US$1,421", "p_costs", currency="MXN"),
        "right": {
            "range": {
                "min": "500",
                "max": "800",
                "min_grounding": {"source_id": "src_strict", "passage_id": "p_costs", "span": "US$500"},
                "max_grounding": {"source_id": "src_strict", "passage_id": "p_costs", "span": "US$800"},
            },
            "currency": "MXN",
        },
    }
    result = check_calculation(assertion, _strict_source())
    assert (result.status, result.reason) == ("unresolved", "literal_unit_mismatch")


def test_rejects_stripped_sign_and_partial_substring():
    stripped = {
        "operation": "compare",
        "operator": "lt",
        "left": _strict_operand("5", "5 points", "p_points", unit="points"),
        "right": _strict_operand("10", "10 points", "p_points", unit="points"),
    }
    assert check_calculation(stripped, _strict_source()).status == "unresolved"

    partial = {
        "operation": "compare",
        "operator": "gt",
        "left": _strict_operand("421", "421", "p_costs", currency="USD"),
        "right": _strict_operand("500", "US$500", "p_costs", currency="USD"),
    }
    assert check_calculation(partial, _strict_source()).status == "unresolved"

    longer = {
        "operation": "compare",
        "operator": "lt",
        "left": _strict_operand("500", "US$500", "p_forms", currency="USD"),
        "right": _strict_operand("6000", "US$5000", "p_forms", currency="USD"),
    }
    assert check_calculation(longer, _strict_source()).status == "unresolved"


def test_rejects_ambiguous_punctuation_and_unrelated_text_spans():
    ambiguous = {
        "operation": "compare",
        "operator": "lt",
        "left": _strict_operand("1421", "MXN 1.421", "p_forms", currency="MXN"),
        "right": _strict_operand("27000", "MXN 27,000", "p_forms", currency="MXN"),
    }
    assert check_calculation(ambiguous, _strict_source()).status == "unresolved"

    prose = {
        "operation": "compare",
        "operator": "lt",
        "left": _strict_operand("27000", "about MXN 27,000", "p_forms", currency="MXN"),
        "right": _strict_operand("1421", "MXN 1.421", "p_forms", currency="MXN"),
    }
    assert check_calculation(prose, _strict_source()).status == "unresolved"


def test_rejects_mismatched_passage_id_lengths():
    source = Source(
        id="src_len",
        passages=["The permit costs US$1,421.", "The bank charge is US$500."],
        passage_ids=["p_only_one"],
    )
    assertion = {
        "operation": "compare",
        "operator": "gt",
        "left": _strict_operand("1421", "US$1,421", "p_only_one", source_id="src_len", currency="USD"),
        "right": _strict_operand("500", "US$500", "p_only_one", source_id="src_len", currency="USD"),
    }
    assert check_calculation(assertion, (source,)).reason == "passage_ids_mismatch"


def test_degenerate_range_validates_second_grounding():
    assertion = {
        "operation": "compare",
        "operator": "eq",
        "left": _strict_operand("500", "US$500", "p_costs", currency="USD"),
        "right": {
            "range": {
                "min": "500",
                "max": "500",
                "min_grounding": {"source_id": "src_strict", "passage_id": "p_costs", "span": "US$500"},
                "max_grounding": {"source_id": "src_strict", "passage_id": "p_costs", "span": "US$999"},
            },
            "currency": "USD",
        },
    }
    assert check_calculation(assertion, _strict_source()).status == "unresolved"


def _grouped(raw: str) -> str:
    first = len(raw) % 3 or 3
    parts = [raw[:first]] + [raw[i : i + 3] for i in range(first, len(raw), 3)]
    return ",".join(parts)


def test_decimal_length_scale_bounds_and_exact_large_difference():
    large = "12345678901234567890123456789012"
    expectation = "12345678901234567890123456789011.99"
    grouped = _grouped(large)
    source = Source(
        id="src_big",
        passages=[f"The principal is MXN {grouped} and the fee is MXN 0.01."],
        passage_ids=["p_big"],
    )
    # Length and scale are bounded on declared operands.
    with pytest.raises(CalculationInputError):
        check_calculation(
            {
                "operation": "compare",
                "operator": "gt",
                "left": _strict_operand("1" * (51), "US$500", "p_costs", currency="USD"),
                "right": _strict_operand("500", "US$500", "p_costs", currency="USD"),
            },
            _strict_source(),
        )
    with pytest.raises(CalculationInputError):
        check_calculation(
            {
                "operation": "compare",
                "operator": "gt",
                "left": _strict_operand(
                    "1." + "0" * 14 + "1", "US$500", "p_costs", currency="USD"
                ),
                "right": _strict_operand("500", "US$500", "p_costs", currency="USD"),
            },
            _strict_source(),
        )
    with pytest.raises(CalculationInputError):
        check_calculation(
            {
                "operation": "difference",
                "minuend": _strict_operand("1421", "US$1,421", "p_costs", currency="USD"),
                "subtrahend": _strict_operand("500", "US$500", "p_costs", currency="USD"),
                "result": "921",
                "precision": 13,
            },
            _strict_source(),
        )

    # Literal tokens are bounded independently of the declared operand.
    long_literal = "0" * 50 + "1"
    long_literal_source = Source(
        id="src_strict",
        passages=[f"The fee is MXN {long_literal}."],
        passage_ids=["p_long"],
    )
    assert (
        check_calculation(
            {
                "operation": "compare",
                "operator": "gt",
                "left": _strict_operand("1", f"MXN {long_literal}", "p_long", currency="MXN"),
                "right": _strict_operand("500", "MXN 500", "p_long", currency="MXN"),
            },
            (long_literal_source,),
        ).reason
        == "literal_unparsed"
    )

    # Two exact operands near 50 digits must not be rounded by ambient precision.
    difference = {
        "operation": "difference",
        "minuend": _strict_operand(
            large, f"MXN {grouped}", "p_big", source_id="src_big", currency="MXN"
        ),
        "subtrahend": _strict_operand(
            "0.01", "MXN 0.01", "p_big", source_id="src_big", currency="MXN"
        ),
        "result": expectation,
        "precision": 2,
    }
    result = check_calculation(difference, (source,))
    assert (result.status, result.actual, result.expected) == (
        "numerically_consistent",
        expectation,
        expectation,
    )


def _case_sources() -> tuple[Source, ...]:
    return (
        Source(
            id="src_units",
            passages=["The first load is 1 MW; the second is 2 mW; the third is 2 MW."],
            passage_ids=["p_units"],
        ),
        Source(
            id="src_sign",
            passages=[
                "The fee is US$500.",
                "The fee is \u2212 US$500.",
                "The fee is - US$500.",
                "The fee is (US$500).",
            ],
            passage_ids=["p_positive", "p_unicode", "p_spaced", "p_paren"],
        ),
    )


def test_measurement_unit_case_is_preserved():
    mixed_units = {
        "operation": "compare",
        "operator": "lt",
        "left": _strict_operand("1", "1 MW", "p_units", source_id="src_units", unit="MW"),
        "right": _strict_operand("2", "2 mW", "p_units", source_id="src_units", unit="mW"),
    }
    assert check_calculation(mixed_units, _case_sources()).reason == "unit_mismatch"

    same_units = {
        "operation": "compare",
        "operator": "lt",
        "left": _strict_operand("1", "1 MW", "p_units", source_id="src_units", unit="MW"),
        "right": _strict_operand("2", "2 MW", "p_units", source_id="src_units", unit="MW"),
    }
    assert check_calculation(same_units, _case_sources()).status == "numerically_consistent"

    swapped = {
        "operation": "compare",
        "operator": "lt",
        "left": _strict_operand("1", "1 MW", "p_units", source_id="src_units", unit="mW"),
        "right": _strict_operand("2", "2 mW", "p_units", source_id="src_units", unit="mW"),
    }
    assert check_calculation(swapped, _case_sources()).reason == "literal_unit_mismatch"


def test_spaced_unicode_minus_and_accounting_parentheses_are_ambiguous():
    sources = _case_sources()
    positive = {
        "operation": "compare",
        "operator": "eq",
        "left": _strict_operand("500", "US$500", "p_positive", source_id="src_sign", currency="USD"),
        "right": _strict_operand("500", "US$500", "p_positive", source_id="src_sign", currency="USD"),
    }
    assert check_calculation(positive, sources).status == "numerically_consistent"

    unicode_span = {
        "operation": "compare",
        "operator": "gt",
        "left": _strict_operand("500", "\u2212 US$500", "p_positive", source_id="src_sign", currency="USD"),
        "right": _strict_operand("500", "US$500", "p_positive", source_id="src_sign", currency="USD"),
    }
    assert check_calculation(unicode_span, sources).status == "unresolved"

    stripped_unicode = {
        "operation": "compare",
        "operator": "gt",
        "left": _strict_operand("500", "US$500", "p_unicode", source_id="src_sign", currency="USD"),
        "right": _strict_operand("500", "US$500", "p_positive", source_id="src_sign", currency="USD"),
    }
    assert check_calculation(stripped_unicode, sources).reason == "literal_boundary"

    stripped_spaced = {
        "operation": "compare",
        "operator": "gt",
        "left": _strict_operand("500", "US$500", "p_spaced", source_id="src_sign", currency="USD"),
        "right": _strict_operand("500", "US$500", "p_positive", source_id="src_sign", currency="USD"),
    }
    assert check_calculation(stripped_spaced, sources).reason == "literal_boundary"

    parenthesised = {
        "operation": "compare",
        "operator": "gt",
        "left": _strict_operand("500", "US$500", "p_paren", source_id="src_sign", currency="USD"),
        "right": _strict_operand("500", "US$500", "p_positive", source_id="src_sign", currency="USD"),
    }
    assert check_calculation(parenthesised, sources).reason == "literal_boundary"

    parenthesised_span = {
        "operation": "compare",
        "operator": "gt",
        "left": _strict_operand("-500", "(US$500)", "p_paren", source_id="src_sign", currency="USD"),
        "right": _strict_operand("500", "US$500", "p_positive", source_id="src_sign", currency="USD"),
    }
    assert check_calculation(parenthesised_span, sources).reason == "literal_unparsed"
