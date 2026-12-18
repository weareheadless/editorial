"""Unit tests for the evaluation-only blind copy judge.

Every test uses an injected fake transport or inspects pure prompt/parser/config
logic. No live model, gateway, credential or network call is made.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable, Mapping

import pytest

from tests import blind_copy_judge as bj
from tests.dec7_bounded_transport import BoundedSingleUseTransport

WIRE_MODEL = bj.DEFAULT_JUDGE_MODEL
CONFIGURED_MODEL = bj.DEFAULT_JUDGE_RESPONSE_MODEL
USAGE = {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200}


def _valid_verdict_dict(
    *,
    score_a: int = 8,
    score_b: int = 6,
    preference: str = "A",
) -> dict[str, Any]:
    return {
        "dimensions": {
            dimension: {
                "A": {"score": score_a, "reason": f"A {dimension} reason."},
                "B": {"score": score_b, "reason": f"B {dimension} reason."},
            }
            for dimension in bj.DIMENSIONS
        },
        "overall_preference": preference,
        "improvements": {
            "A": ["A fix one.", "A fix two.", "A fix three."],
            "B": ["B fix one.", "B fix two.", "B fix three."],
        },
    }


def _valid_verdict_json(**kwargs: Any) -> str:
    return json.dumps(_valid_verdict_dict(**kwargs), ensure_ascii=False)


def _display_verdict_json(
    assignment: Mapping[str, str],
    *,
    source_scores: Mapping[str, Mapping[str, int]],
    source_preference: str,
    source_improvements: Mapping[str, list[str]] | None = None,
) -> str:
    dimensions: dict[str, Any] = {}
    for dimension in bj.DIMENSIONS:
        sides: dict[str, Any] = {}
        for side in ("A", "B"):
            source = assignment[side]
            sides[side] = {
                "score": source_scores[source][dimension],
                "reason": f"{source} {dimension} reason.",
            }
        dimensions[dimension] = sides
    if source_preference == "tie":
        preference = "tie"
    else:
        preference = next(
            side for side in ("A", "B") if assignment[side] == source_preference
        )
    improvements = source_improvements or {
        "article_a": ["A1", "A2", "A3"],
        "article_b": ["B1", "B2", "B3"],
    }
    displayed_improvements = {
        side: list(improvements[assignment[side]]) for side in ("A", "B")
    }
    return json.dumps(
        {
            "dimensions": dimensions,
            "overall_preference": preference,
            "improvements": displayed_improvements,
        },
        ensure_ascii=False,
    )


def _completion(
    content: str,
    *,
    model: str = CONFIGURED_MODEL,
    finish_reason: str = "stop",
    usage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "model": model,
        "choices": [
            {"finish_reason": finish_reason, "message": {"content": content}}
        ],
        "usage": dict(USAGE if usage is None else usage),
    }


def _make_factory(
    response_for: Callable[[int, dict[str, Any]], dict[str, Any]],
    calls: list[tuple[int, dict[str, Any]]] | None = None,
) -> Callable[[int], Callable[[dict[str, Any]], dict[str, Any]]]:
    recorded = calls if calls is not None else []

    def factory(order_index: int) -> Callable[[dict[str, Any]], dict[str, Any]]:
        def transport(request: dict[str, Any]) -> dict[str, Any]:
            recorded.append((order_index, request))
            return response_for(order_index, request)

        return transport

    return factory


# -- blinding and input handling -------------------------------------------


def test_strip_blinding_metadata_removes_identifiers_and_source_footers() -> None:
    raw = (
        "\ufeff---\r\n"
        "run: 4\r\n"
        "writer: deepseek\r\n"
        "---\r\n"
        "# Internal title that must not reach the judge\r\n\r\n"
        "_Run 4, untouched first draft (DeepSeek writer)._\r\n"
        "Title: Another identifying title\r\n"
        "Opening paragraph with a concrete case and figures.\r\n\r\n"
        "## Section that stays\r\n"
        "Body paragraph stays too.\r\n\r\n"
        "---\r\n"
        "Sources: https://example.invalid/secret-source\r\n"
        "- https://example.invalid/second-source\r\n"
        "Editorial decision: update_existing\r\n"
        "Independent review: held\r\n"
    )
    cleaned = bj.strip_blinding_metadata(raw)
    assert cleaned == (
        "Opening paragraph with a concrete case and figures.\n\n"
        "## Section that stays\n"
        "Body paragraph stays too."
    )
    for leaked in (
        "run: 4",
        "writer: deepseek",
        "Internal title",
        "untouched first draft",
        "Another identifying title",
        "Sources:",
        "https://example.invalid",
        "Editorial decision",
        "Independent review",
    ):
        assert leaked not in cleaned


def test_strip_blinding_metadata_removes_setext_titles_comments_and_bare_urls() -> None:
    raw = (
        "Setext Title\n"
        "============\n\n"
        "Body <!-- hidden comment --> copy.\n\n"
        "https://example.invalid/standalone\n"
        "- https://example.invalid/bulleted\n"
    )
    cleaned = bj.strip_blinding_metadata(raw)
    assert "Setext Title" not in cleaned
    assert "hidden comment" not in cleaned
    assert "https://example.invalid" not in cleaned
    assert "Body  copy." in cleaned


@pytest.mark.parametrize("raw", ["", "   \n\n", "# Title only\n", "## Sources\nbody"])
def test_strip_blinding_metadata_rejects_empty_remainder(raw: str) -> None:
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.strip_blinding_metadata(raw)
    assert exc.value.code == "empty_article"


def test_strip_blinding_metadata_rejects_non_string() -> None:
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.strip_blinding_metadata(None)  # type: ignore[arg-type]
    assert exc.value.code == "invalid_article"


def test_display_assignments_are_deterministic_and_swap_both_orders() -> None:
    first = bj.display_assignments(20261218)
    second = bj.display_assignments(20261218)
    assert first == second
    order_1, order_2 = first
    assert set(order_1) == {"A", "B"}
    assert set(order_2) == {"A", "B"}
    assert set(order_1.values()) == {"article_a", "article_b"}
    assert order_2 == {"A": order_1["B"], "B": order_1["A"]}


@pytest.mark.parametrize("seed", [True, False, "1", 1.5, None])
def test_display_assignments_reject_non_integer_seed(seed: Any) -> None:
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.display_assignments(seed)
    assert exc.value.code == "invalid_seed"


def test_profile_loader_reads_json_and_prose_and_rejects_empty(tmp_path: Path) -> None:
    profile_json = tmp_path / "profile.json"
    profile_json.write_text('{"guidance": "plain prose rule"}', encoding="utf-8")
    assert bj.load_profile_text(profile_json) == '{"guidance": "plain prose rule"}'

    profile_prose = tmp_path / "profile.txt"
    profile_prose.write_text("  Write for careful readers.  \n", encoding="utf-8")
    assert bj.load_profile_text(profile_prose) == "Write for careful readers."

    for index, content in enumerate(["", "   \n", "null", '""', "[]", "{}"]):
        empty = tmp_path / f"empty-{index}.txt"
        empty.write_text(content, encoding="utf-8")
        with pytest.raises(bj.BlindJudgeError) as exc:
            bj.load_profile_text(empty)
        assert exc.value.code == "empty_profile"

    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.load_profile_text(tmp_path / "missing.txt")
    assert exc.value.code == "profile_unreadable"


def test_model_family_must_differ_from_writer() -> None:
    bj.validate_model_families("deepseek", "zhipu")
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.validate_model_families("deepseek", " DeepSeek ")
    assert exc.value.code == "same_model_family"


# -- prompt contract and strict parser ------------------------------------


def test_system_prompt_states_exact_schema_and_generic_rubric() -> None:
    system = bj.build_system_prompt()
    skeleton_text = bj._skeleton()
    skeleton = json.loads(skeleton_text)
    assert skeleton_text in system
    assert frozenset(skeleton) == bj._TOP_KEYS
    assert set(skeleton) == {"dimensions", "overall_preference", "improvements"}
    assert set(skeleton["dimensions"]) == set(bj.DIMENSIONS)
    for dimension in bj.DIMENSIONS:
        assert dimension in system
        assert frozenset(skeleton["dimensions"][dimension]) == bj._DIMENSION_AB_KEYS
        assert set(skeleton["dimensions"][dimension]) == {"A", "B"}
        for side in ("A", "B"):
            assert frozenset(skeleton["dimensions"][dimension][side]) == bj._SCORE_KEYS
            assert set(skeleton["dimensions"][dimension][side]) == {
                "score",
                "reason",
            }
    assert frozenset(skeleton["improvements"]) == bj._IMPROVEMENTS_KEYS
    assert set(skeleton["improvements"]) == {"A", "B"}
    for side in ("A", "B"):
        assert len(skeleton["improvements"][side]) == 3
    assert "1 (poor) to 10 (excellent)" in system
    assert "exactly one sentence" in system
    assert "overall_preference" in system
    assert "A|B|tie" in system
    assert "no wrapper key" in system
    assert "no extra keys" in system
    assert (
        "all three top-level keys dimensions, overall_preference and improvements"
        in system
    )
    assert (
        "Every dimension must contain both A and B, and each of A and B must "
        "contain score and reason." in system
    )
    lowered = system.casefold()
    for industry_word in (
        "real estate",
        "property",
        "investor",
        "mortgage",
        "market",
        "climate",
        "industry",
        "land buyer",
    ):
        assert industry_word not in lowered


def test_judge_request_default_max_tokens_is_configured_96000() -> None:
    assert bj.DEFAULT_MAX_OUTPUT_TOKENS == 96000
    request = bj.build_judge_request(
        article_a_text="Alpha body text.",
        article_b_text="Beta body text.",
        profile_text="Profile.",
        question="Which draft helps the audience decide?",
    )
    assert request["payload"]["max_tokens"] == 96000


def test_judge_request_payload_and_prompt_boundaries() -> None:
    request = bj.build_judge_request(
        article_a_text="Alpha body text.",
        article_b_text="Beta body text.",
        profile_text='{"guidance":"profile text"}',
        question="Which draft helps the audience decide?",
        wire_model=WIRE_MODEL,
        max_output_tokens=3210,
    )
    assert set(request) == {"system", "user", "payload", "model"}
    assert request["model"] == WIRE_MODEL
    assert request["payload"] == {
        "temperature": 0.0,
        "max_tokens": 3210,
        "response_format": {"type": "json_object"},
    }
    assert "Which draft helps the audience decide?" in request["user"]
    assert '{"guidance":"profile text"}' in request["user"]
    assert "<<<ARTICLE A START>>>\nAlpha body text.\n<<<ARTICLE A END>>>" in request["user"]
    assert "<<<ARTICLE B START>>>\nBeta body text.\n<<<ARTICLE B END>>>" in request["user"]

    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.build_judge_request(
            article_a_text="A",
            article_b_text="B",
            profile_text="P",
            question="Q",
            wire_model="",
        )
    assert exc.value.code == "invalid_judge_model"

    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.build_judge_request(
            article_a_text="A",
            article_b_text="B",
            profile_text="P",
            question="Q",
            max_output_tokens=0,
        )
    assert exc.value.code == "invalid_max_output_tokens"

    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.build_judge_request(
            article_a_text="A",
            article_b_text="B",
            profile_text="P",
            question="   ",
        )
    assert exc.value.code == "empty_question"


def test_parse_verdict_accepts_strict_response() -> None:
    expected = _valid_verdict_dict()
    parsed = bj.parse_verdict(json.dumps(expected))
    assert parsed == expected


def _mutated(mutator: Callable[[dict[str, Any]], None]) -> str:
    data = _valid_verdict_dict()
    mutator(data)
    return json.dumps(data)


def _first_dimension() -> str:
    return bj.DIMENSIONS[0]


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("not json", "malformed_json"),
        ("```json\n{}\n```", "malformed_json"),
        ('{"a":1,"a":2}', "duplicate_key"),
        (json.dumps([]), "wrong_type"),
        ("", "empty_response"),
        ("   ", "empty_response"),
        (
            '{"dimensions": {}, "overall_preference": "A", '
            '"improvements": {"A": ["1","2","3"], "B": ["1","2","3"]}, '
            '"extra": true}',
            "extra_key",
        ),
        ("null", "wrong_type"),
    ],
)
def test_parse_verdict_rejects_malformed_shapes(raw: str, code: str) -> None:
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.parse_verdict(raw)
    assert exc.value.code == code


@pytest.mark.parametrize(
    ("mutator", "code"),
    [
        (lambda d: d.pop("dimensions"), "missing_key"),
        (lambda d: d.pop("overall_preference"), "missing_key"),
        (lambda d: d.pop("improvements"), "missing_key"),
        (lambda d: d.__setitem__("extra", 1), "extra_key"),
        (lambda d: d["dimensions"].pop(_first_dimension()), "missing_key"),
        (
            lambda d: d["dimensions"].__setitem__("extra_dimension", {}),
            "extra_key",
        ),
        (
            lambda d: d["dimensions"][_first_dimension()].pop("B"),
            "missing_key",
        ),
        (
            lambda d: d["dimensions"][_first_dimension()].__setitem__("C", {}),
            "extra_key",
        ),
        (
            lambda d: d["dimensions"][_first_dimension()]["A"].pop("reason"),
            "missing_key",
        ),
        (
            lambda d: d["dimensions"][_first_dimension()]["A"].__setitem__(
                "extra", 1
            ),
            "extra_key",
        ),
        (
            lambda d: d["dimensions"][_first_dimension()]["A"].__setitem__(
                "score", 0
            ),
            "invalid_score",
        ),
        (
            lambda d: d["dimensions"][_first_dimension()]["A"].__setitem__(
                "score", 11
            ),
            "invalid_score",
        ),
        (
            lambda d: d["dimensions"][_first_dimension()]["A"].__setitem__(
                "score", 7.5
            ),
            "invalid_score",
        ),
        (
            lambda d: d["dimensions"][_first_dimension()]["A"].__setitem__(
                "score", True
            ),
            "invalid_score",
        ),
        (
            lambda d: d["dimensions"][_first_dimension()]["A"].__setitem__(
                "score", "8"
            ),
            "invalid_score",
        ),
        (
            lambda d: d["dimensions"][_first_dimension()]["A"].__setitem__(
                "reason", "  "
            ),
            "empty_text",
        ),
        (
            lambda d: d["dimensions"][_first_dimension()]["A"].__setitem__(
                "reason", 123
            ),
            "wrong_type",
        ),
        (lambda d: d.__setitem__("overall_preference", "C"), "invalid_preference"),
        (lambda d: d.__setitem__("overall_preference", "a"), "invalid_preference"),
        (lambda d: d.__setitem__("overall_preference", 1), "invalid_preference"),
        (lambda d: d["improvements"].pop("B"), "missing_key"),
        (lambda d: d["improvements"].__setitem__("extra", []), "extra_key"),
        (
            lambda d: d["improvements"].__setitem__("A", ["one", "two"]),
            "invalid_improvements",
        ),
        (
            lambda d: d["improvements"].__setitem__(
                "A", ["one", "two", "three", "four"]
            ),
            "invalid_improvements",
        ),
        (
            lambda d: d["improvements"].__setitem__("A", "not a list"),
            "invalid_improvements",
        ),
        (
            lambda d: d["improvements"].__setitem__("A", ["one", "", "three"]),
            "empty_text",
        ),
        (
            lambda d: d["improvements"].__setitem__("A", ["one", 2, "three"]),
            "wrong_type",
        ),
    ],
)
def test_parse_verdict_rejects_invalid_keys_scores_and_improvements(
    mutator: Callable[[dict[str, Any]], None], code: str
) -> None:
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.parse_verdict(_mutated(mutator))
    assert exc.value.code == code


def test_parse_verdict_key_errors_name_exact_missing_and_extra_keys() -> None:
    missing = _valid_verdict_dict()
    del missing["dimensions"][bj.DIMENSIONS[0]]["A"]["reason"]
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.parse_verdict(json.dumps(missing))
    assert exc.value.code == "missing_key"
    assert "dimensions.usefulness.A" in str(exc.value)
    assert "missing keys: reason" in str(exc.value)

    extra_and_missing = _valid_verdict_dict()
    del extra_and_missing["overall_preference"]
    extra_and_missing["unexpected"] = True
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.parse_verdict(json.dumps(extra_and_missing))
    assert exc.value.code == "extra_key"
    assert "response" in str(exc.value)
    assert "missing keys: overall_preference" in str(exc.value)
    assert "unexpected keys: unexpected" in str(exc.value)

    extra_nested = _valid_verdict_dict()
    extra_nested["improvements"]["extra"] = []
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.parse_verdict(json.dumps(extra_nested))
    assert exc.value.code == "extra_key"
    assert "improvements" in str(exc.value)
    assert "unexpected keys: extra" in str(exc.value)


def test_parse_verdict_rejects_non_finite_constants() -> None:
    raw = _valid_verdict_json().replace('"score": 8', '"score": NaN', 1)
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.parse_verdict(raw)
    assert exc.value.code == "invalid_json_constant"


# -- response envelope and both-order run ----------------------------------


@pytest.mark.parametrize(
    ("response", "code"),
    [
        (None, "invalid_transport_response"),
        (
            _completion(_valid_verdict_json(), model="wrong-model"),
            "response_model_mismatch",
        ),
        (
            {
                "model": CONFIGURED_MODEL,
                "choices": [],
                "usage": USAGE,
            },
            "invalid_choices",
        ),
        (
            {
                "model": CONFIGURED_MODEL,
                "choices": [None],
                "usage": USAGE,
            },
            "invalid_choices",
        ),
        (
            _completion(_valid_verdict_json(), finish_reason="length"),
            "finish_reason_not_stop",
        ),
        (
            _completion("   "),
            "empty_response",
        ),
        (
            {
                "model": CONFIGURED_MODEL,
                "choices": [{"finish_reason": "stop"}],
                "usage": USAGE,
            },
            "invalid_choices",
        ),
    ],
)
def test_extract_model_content_enforces_model_and_completion(
    response: Any, code: str
) -> None:
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj._extract_model_content(response, configured_model=CONFIGURED_MODEL)
    assert exc.value.code == code


def test_run_blind_judgment_both_orders_de_shuffles_and_reports_agreement() -> None:
    seed = 20261218
    order_1, order_2 = bj.display_assignments(seed)
    assignments = {1: order_1, 2: order_2}

    raw_a = (
        "# Raw A title TOKEN_A_TITLE\n\n"
        "Body ALPHA_COPY with a concrete case.\n\n"
        "_Run 4, untouched first draft (DeepSeek writer)._\n"
        "\n## Sources\n- https://example.invalid/alpha-secret\n"
    )
    raw_b = (
        "# Raw B title TOKEN_B_TITLE\n\n"
        "Body BETA_COPY with other figures.\n\n"
        "Sources: https://example.invalid/beta-secret\n"
    )
    profile = '{"guidance":"Write plainly for careful readers."}'
    question = "Which draft better helps the reader decide?"

    base_scores = {
        "article_a": {dimension: 8 for dimension in bj.DIMENSIONS},
        "article_b": {dimension: 6 for dimension in bj.DIMENSIONS},
    }
    order_2_scores = copy.deepcopy(base_scores)
    order_2_scores["article_a"]["relevance"] = 5
    order_2_scores["article_b"]["relevance"] = 7

    calls: list[tuple[int, dict[str, Any]]] = []

    def response_for(order_index: int, request: dict[str, Any]) -> dict[str, Any]:
        scores = base_scores if order_index == 1 else order_2_scores
        improvements = {
            "article_a": ["Add A detail.", "Check A figure.", "Tighten A ending."],
            "article_b": ["Add B detail.", "Check B figure.", "Tighten B ending."],
        }
        content = _display_verdict_json(
            assignments[order_index],
            source_scores=scores,
            source_preference="article_a",
            source_improvements=improvements,
        )
        return _completion(content)

    result = bj.run_blind_judgment(
        raw_a,
        raw_b,
        profile,
        question,
        transport_factory=_make_factory(response_for, calls),
        seed=seed,
        source_paths={"article_a": "a.md", "article_b": "b.md"},
    )

    assert [order for order, _ in calls] == [1, 2]
    for order_index, request in calls:
        assert request["model"] == WIRE_MODEL
        assert request["payload"]["temperature"] == 0.0
        assert request["payload"]["response_format"] == {"type": "json_object"}
        assert request["payload"]["max_tokens"] == bj.DEFAULT_MAX_OUTPUT_TOKENS
        assert "TOKEN_A_TITLE" not in request["user"]
        assert "TOKEN_B_TITLE" not in request["user"]
        assert "example.invalid" not in request["user"]
        assert "untouched first draft" not in request["user"]
        assert "ALPHA_COPY" in request["user"]
        assert "BETA_COPY" in request["user"]
        assert question in request["user"]
        assert profile in request["user"]
        assignment = assignments[order_index]
        assert (
            f"<<<ARTICLE A START>>>\n"
            f"{bj.strip_blinding_metadata(raw_a if assignment['A'] == 'article_a' else raw_b)}\n"
            f"<<<ARTICLE A END>>>"
        ) in request["user"]

    assert result["seed"] == seed
    assert result["display_orders"] == {
        "order_1": order_1,
        "order_2": order_2,
    }
    assert [item["order"] for item in result["raw_responses"]] == [1, 2]
    assert all(
        item["response_model"] == CONFIGURED_MODEL
        for item in result["raw_responses"]
    )
    assert all(
        json.loads(item["raw_response"])["overall_preference"] in {"A", "B"}
        for item in result["raw_responses"]
    )

    report = result["report"]
    assert report["seed"] == seed
    assert report["question"] == question
    assert report["display_orders"]["order_1"] == order_1
    assert report["display_orders"]["order_2"] == order_2
    assert report["articles"]["article_a"]["source_path"] == "a.md"
    assert report["articles"]["article_b"]["source_path"] == "b.md"
    assert report["articles"]["article_a"]["total_score"]["order_1"] == 64
    assert report["articles"]["article_a"]["total_score"]["order_2"] == 61
    assert report["articles"]["article_a"]["total_score"]["mean"] == 62.5
    assert report["articles"]["article_b"]["total_score"]["order_1"] == 48
    assert report["articles"]["article_b"]["total_score"]["order_2"] == 49
    assert report["articles"]["article_b"]["total_score"]["mean"] == 48.5
    assert report["articles"]["article_a"]["dimensions"]["relevance"]["order_1"] == {
        "score": 8,
        "reason": "article_a relevance reason.",
    }
    assert report["articles"]["article_a"]["dimensions"]["relevance"]["order_2"] == {
        "score": 5,
        "reason": "article_a relevance reason.",
    }
    assert report["articles"]["article_a"]["dimensions"]["relevance"]["mean"] == 6.5
    assert report["articles"]["article_a"]["improvements"]["order_1"] == [
        "Add A detail.",
        "Check A figure.",
        "Tighten A ending.",
    ]
    assert report["articles"]["article_b"]["improvements"]["order_2"] == [
        "Add B detail.",
        "Check B figure.",
        "Tighten B ending.",
    ]

    agreement = report["agreement"]
    assert agreement["overall_preference"] == {
        "order_1": "article_a",
        "order_2": "article_a",
        "agrees": True,
        "preferred": "article_a",
        "counts_as_preference": True,
    }
    assert agreement["dimensions"]["relevance"]["agrees"] is False
    assert agreement["dimensions"]["relevance"]["order_1_winner"] == "article_a"
    assert agreement["dimensions"]["relevance"]["order_2_winner"] == "article_b"
    assert agreement["dimensions"]["relevance"]["consistent_winner"] is None
    assert agreement["dimensions_agreed"] == len(bj.DIMENSIONS) - 1
    assert report["final_preference"] == "article_a"


@pytest.mark.parametrize(
    ("pref_1", "pref_2", "expected_final", "counts", "agrees"),
    [
        ("article_a", "article_a", "article_a", True, True),
        ("article_b", "article_b", "article_b", True, True),
        ("tie", "tie", "tie", False, True),
        ("article_a", "article_b", "inconclusive", False, False),
        ("article_a", "tie", "inconclusive", False, False),
    ],
)
def test_preference_counts_only_when_it_holds_in_both_orders(
    pref_1: str,
    pref_2: str,
    expected_final: str,
    counts: bool,
    agrees: bool,
) -> None:
    seed = 11
    order_1, order_2 = bj.display_assignments(seed)
    assignments = {1: order_1, 2: order_2}
    scores = {
        "article_a": {dimension: 7 for dimension in bj.DIMENSIONS},
        "article_b": {dimension: 7 for dimension in bj.DIMENSIONS},
    }
    prefs = {1: pref_1, 2: pref_2}

    def response_for(order_index: int, _request: dict[str, Any]) -> dict[str, Any]:
        return _completion(
            _display_verdict_json(
                assignments[order_index],
                source_scores=scores,
                source_preference=prefs[order_index],
            )
        )

    result = bj.run_blind_judgment(
        "Same body one.",
        "Same body two.",
        "Profile text.",
        "Question?",
        transport_factory=_make_factory(response_for),
        seed=seed,
    )
    agreement = result["report"]["agreement"]["overall_preference"]
    assert agreement["agrees"] is agrees
    assert agreement["order_1"] == pref_1
    assert agreement["order_2"] == pref_2
    assert agreement["counts_as_preference"] is counts
    assert agreement["preferred"] == (pref_1 if agrees else None)
    assert result["report"]["final_preference"] == expected_final
    assert all(
        item["agrees"]
        for item in result["report"]["agreement"]["dimensions"].values()
    )


def test_run_blind_judgment_rejects_response_model_mismatch_before_report() -> None:
    calls: list[tuple[int, dict[str, Any]]] = []

    def response_for(order_index: int, _request: dict[str, Any]) -> dict[str, Any]:
        if order_index == 1:
            return _completion(_valid_verdict_json())
        return _completion(_valid_verdict_json(), model="wrong-model")

    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.run_blind_judgment(
            "Article A body.",
            "Article B body.",
            "Profile.",
            "Question?",
            transport_factory=_make_factory(response_for, calls),
            seed=1,
        )
    assert exc.value.code == "response_model_mismatch"
    assert [order for order, _ in calls] == [1, 2]


def test_run_blind_judgment_rejects_invalid_second_verdict() -> None:
    def response_for(order_index: int, _request: dict[str, Any]) -> dict[str, Any]:
        if order_index == 1:
            return _completion(_valid_verdict_json())
        return _completion('{"dimensions": {}}')

    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.run_blind_judgment(
            "Article A body.",
            "Article B body.",
            "Profile.",
            "Question?",
            transport_factory=_make_factory(response_for),
            seed=1,
        )
    assert exc.value.code == "missing_key"


@pytest.mark.parametrize("fail_order", [1, 2])
def test_run_blind_judgment_captures_raw_responses_before_parse_failure(
    tmp_path: Path, fail_order: int
) -> None:
    raw_path = tmp_path / "judge.raw_responses.jsonl"
    order_1, order_2 = bj.display_assignments(1)
    assignments = {1: order_1, 2: order_2}
    bad_content = '{"dimensions": {}}'

    def response_for(order_index: int, _request: dict[str, Any]) -> dict[str, Any]:
        if order_index == fail_order:
            return _completion(bad_content)
        return _completion(_valid_verdict_json())

    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.run_blind_judgment(
            "Article A body.",
            "Article B body.",
            "Profile.",
            "Question?",
            transport_factory=_make_factory(response_for),
            seed=1,
            raw_capture_path=raw_path,
        )
    assert exc.value.code == "missing_key"
    assert "missing keys: improvements, overall_preference" in str(exc.value)

    lines = raw_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == fail_order
    for expected_order, line in zip(range(1, fail_order + 1), lines):
        record = json.loads(line)
        assert record["schema"] == bj.RAW_CAPTURE_SCHEMA
        assert record["seed"] == 1
        assert record["order"] == expected_order
        assert record["assignment"] == assignments[expected_order]
        expected_content = (
            bad_content if expected_order == fail_order else _valid_verdict_json()
        )
        assert record["response"] == _completion(expected_content)


def test_run_blind_judgment_raw_capture_matches_both_returned_responses(
    tmp_path: Path,
) -> None:
    raw_path = tmp_path / "judge.raw_responses.jsonl"
    result = bj.run_blind_judgment(
        "Article A body.",
        "Article B body.",
        "Profile.",
        "Question?",
        transport_factory=_make_factory(
            lambda _order_index, _request: _completion(_valid_verdict_json())
        ),
        seed=7,
        raw_capture_path=raw_path,
    )
    records = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [record["order"] for record in records] == [1, 2]
    assert all(record["schema"] == bj.RAW_CAPTURE_SCHEMA for record in records)
    for record, raw in zip(records, result["raw_responses"]):
        assert record["order"] == raw["order"]
        assert record["assignment"] == raw["assignment"]
        assert record["response"]["choices"][0]["message"]["content"] == raw[
            "raw_response"
        ]


def test_raw_capture_path_is_derived_for_json_and_directory_outputs(
    tmp_path: Path,
) -> None:
    assert bj._raw_capture_path(tmp_path / "judge.json") == (
        tmp_path / "judge.raw_responses.jsonl"
    )
    assert bj._raw_capture_path(tmp_path / "judge-output") == (
        tmp_path / "judge-output" / "raw_responses.jsonl"
    )


def test_run_blind_judgment_rejects_same_family_before_any_transport() -> None:
    calls: list[int] = []

    def factory(order_index: int) -> Callable[[dict[str, Any]], dict[str, Any]]:
        calls.append(order_index)

        def transport(_request: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError("transport must not be built")

        return transport

    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.run_blind_judgment(
            "Article A body.",
            "Article B body.",
            "Profile.",
            "Question?",
            transport_factory=factory,
            writer_family="deepseek",
            judge_family="DEEPSEEK",
        )
    assert exc.value.code == "same_model_family"
    assert calls == []


def test_run_blind_judgment_rejects_identical_blinded_articles() -> None:
    calls: list[int] = []

    def factory(order_index: int) -> Callable[[dict[str, Any]], dict[str, Any]]:
        calls.append(order_index)
        return lambda _request: _completion(_valid_verdict_json())

    with pytest.raises(bj.BlindJudgeError) as exc:
        bj.run_blind_judgment(
            "# Run 4 title\n\nSame body copy.\n\n"
            "Sources: https://example.invalid/one\n_Run 4 draft._\n",
            "# Run 5 title\n\nSame body copy.\n\n"
            "Sources: https://example.invalid/two\n_Run 5 draft._\n",
            "Profile.",
            "Question?",
            transport_factory=factory,
            seed=3,
        )
    assert exc.value.code == "identical_articles"
    assert calls == []


# -- output and CLI -------------------------------------------------------


def test_write_judge_output_saves_raw_responses_and_de_shuffled_report(
    tmp_path: Path,
) -> None:
    seed = 5
    order_1, order_2 = bj.display_assignments(seed)
    assignments = {1: order_1, 2: order_2}
    scores = {
        "article_a": {dimension: 9 for dimension in bj.DIMENSIONS},
        "article_b": {dimension: 4 for dimension in bj.DIMENSIONS},
    }

    def response_for(order_index: int, _request: dict[str, Any]) -> dict[str, Any]:
        return _completion(
            _display_verdict_json(
                assignments[order_index],
                source_scores=scores,
                source_preference="article_a",
            )
        )

    result = bj.run_blind_judgment(
        "Article A body.",
        "Article B body.",
        "Profile.",
        "Question?",
        transport_factory=_make_factory(response_for),
        seed=seed,
    )

    json_path = tmp_path / "judge.json"
    assert bj.write_judge_output(json_path, result) == json_path
    assert json.loads(json_path.read_text(encoding="utf-8")) == result

    out_dir = tmp_path / "judge-output"
    assert bj.write_judge_output(out_dir, result) == out_dir
    raw_saved = json.loads((out_dir / "raw_responses.json").read_text("utf-8"))
    report_saved = json.loads((out_dir / "report.json").read_text("utf-8"))
    assert raw_saved["schema"] == bj.RESULT_SCHEMA
    assert raw_saved["seed"] == seed
    assert raw_saved["display_orders"] == result["display_orders"]
    assert raw_saved["raw_responses"] == result["raw_responses"]
    assert report_saved == result["report"]
    assert report_saved["articles"]["article_a"]["dimensions"]["usefulness"][
        "order_1"
    ] == {"score": 9, "reason": "article_a usefulness reason."}
    assert report_saved["articles"]["article_b"]["dimensions"]["usefulness"][
        "order_2"
    ] == {"score": 4, "reason": "article_b usefulness reason."}


@pytest.mark.parametrize(
    ("route", "model", "response_model", "expected"),
    [
        ("opencode", bj.DEFAULT_JUDGE_MODEL, None, (WIRE_MODEL, CONFIGURED_MODEL)),
        ("opencode", CONFIGURED_MODEL, None, (WIRE_MODEL, CONFIGURED_MODEL)),
        (
            "opencode",
            bj.DEFAULT_JUDGE_MODEL,
            CONFIGURED_MODEL,
            (WIRE_MODEL, CONFIGURED_MODEL),
        ),
        (
            "opencode",
            CONFIGURED_MODEL,
            CONFIGURED_MODEL,
            (WIRE_MODEL, CONFIGURED_MODEL),
        ),
        (
            "opencode",
            "custom-opencode-go/other-model",
            "other-model",
            ("custom-opencode-go/other-model", "other-model"),
        ),
        (
            "commandcode",
            "glm-5.3-flash",
            None,
            ("custom-commandcode/glm-5.3-flash", "glm-5.3-flash"),
        ),
    ],
)
def test_resolve_cli_models_accepts_wire_or_logical_ids(
    route: str,
    model: str,
    response_model: str | None,
    expected: tuple[str, str],
) -> None:
    assert bj._resolve_cli_models(route, model, response_model) == expected


@pytest.mark.parametrize(
    ("route", "model", "response_model", "code"),
    [
        ("opencode", "custom-opencode-go/glm-5.3-flash", "other-model", "judge_model_mismatch"),
        ("opencode", "custom-opencode-go/other-model", "glm-5.3-flash", "judge_model_mismatch"),
        ("opencode", "openrouter/glm-5.3-flash", None, "judge_model_route_mismatch"),
        ("opencode", "", None, "invalid_judge_model"),
        ("", "glm-5.3-flash", None, "invalid_route"),
        ("unknown", "glm-5.3-flash", None, "invalid_route"),
        ("opencode", "glm-5.3-flash", "   ", "invalid_judge_model"),
    ],
)
def test_resolve_cli_models_rejects_mismatches(
    route: str,
    model: str,
    response_model: str | None,
    code: str,
) -> None:
    with pytest.raises(bj.BlindJudgeError) as exc:
        bj._resolve_cli_models(route, model, response_model)
    assert exc.value.code == code


def test_main_cli_success_uses_injected_fake_transport_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    article_a = tmp_path / "a.md"
    article_b = tmp_path / "b.md"
    profile = tmp_path / "profile.json"
    article_a.write_text("# Title A\n\nArticle A body.\n", encoding="utf-8")
    article_b.write_text("# Title B\n\nArticle B body.\n", encoding="utf-8")
    profile.write_text('{"guidance":"Speaker guidance."}', encoding="utf-8")
    seed = 9
    assignments = {1: bj.display_assignments(seed)[0], 2: bj.display_assignments(seed)[1]}
    scores = {
        "article_a": {dimension: 8 for dimension in bj.DIMENSIONS},
        "article_b": {dimension: 6 for dimension in bj.DIMENSIONS},
    }
    captured_config: dict[str, Any] = {}
    calls: list[tuple[int, dict[str, Any]]] = []

    def fake_build_live_transport_factory(**kwargs: Any) -> Callable[..., Any]:
        captured_config.update(kwargs)
        return _make_factory(
            lambda order_index, _request: _completion(
                _display_verdict_json(
                    assignments[order_index],
                    source_scores=scores,
                    source_preference="article_a",
                )
            ),
            calls,
        )

    monkeypatch.setattr(
        bj, "build_live_transport_factory", fake_build_live_transport_factory
    )
    monkeypatch.setenv(
        "AI_GATEWAY_URL", "https://gateway.ai.cloudflare.com/v1/acct/weareheadless"
    )
    monkeypatch.setenv("AI_GATEWAY_TOKEN", "test-token-not-real")
    output = tmp_path / "blind.json"
    rc = bj.main(
        [
            "--article-a",
            str(article_a),
            "--article-b",
            str(article_b),
            "--profile",
            str(profile),
            "--question",
            "Which article better informs the reader?",
            "--output",
            str(output),
            "--seed",
            str(seed),
            "--max-output-tokens",
            "4000",
            "--input-bound-tokens",
            "9000",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["status"] == "complete"
    assert captured["seed"] == seed
    assert captured["final_preference"] == "article_a"
    assert captured["preference_agreement"]["agrees"] is True
    assert captured_config["route"] == "opencode"
    assert captured_config["configured_model"] == CONFIGURED_MODEL
    assert captured_config["judge_family"] == "zhipu"
    assert captured_config["max_output_tokens"] == 4000
    assert captured_config["input_bound_tokens"] == 9000
    assert captured_config["gateway_url"] == (
        "https://gateway.ai.cloudflare.com/v1/acct/weareheadless"
    )
    assert captured_config["gateway_token"] == "test-token-not-real"
    assert [order for order, _ in calls] == [1, 2]
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["report"]["articles"]["article_a"]["source_path"] == str(article_a)
    assert saved["report"]["articles"]["article_b"]["source_path"] == str(article_b)


def test_main_cli_fails_closed_without_gateway_or_on_same_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    article_a = tmp_path / "a.md"
    article_b = tmp_path / "b.md"
    profile = tmp_path / "profile.json"
    article_a.write_text("Article A body.\n", encoding="utf-8")
    article_b.write_text("Article B body.\n", encoding="utf-8")
    profile.write_text('{"guidance":"Speaker guidance."}', encoding="utf-8")
    monkeypatch.delenv("AI_GATEWAY_URL", raising=False)
    monkeypatch.delenv("AI_GATEWAY_TOKEN", raising=False)
    output = tmp_path / "out.json"
    base_args = [
        "--article-a",
        str(article_a),
        "--article-b",
        str(article_b),
        "--profile",
        str(profile),
        "--question",
        "Question?",
        "--output",
        str(output),
    ]

    assert bj.main(base_args) == 2
    missing = json.loads(capsys.readouterr().out)
    assert missing["status"] == "failed"
    assert missing["code"] == "gateway_dependencies_missing"
    assert not output.exists()

    assert bj.main(base_args + ["--judge-family", "DeepSeek"]) == 2
    same_family = json.loads(capsys.readouterr().out)
    assert same_family["status"] == "failed"
    assert same_family["code"] == "same_model_family"
    assert not output.exists()

    assert bj.main(
        [
            "--article-a",
            str(tmp_path / "missing.md"),
            "--article-b",
            str(article_b),
            "--profile",
            str(profile),
            "--question",
            "Question?",
            "--output",
            str(output),
        ]
    ) == 2
    unreadable = json.loads(capsys.readouterr().out)
    assert unreadable["status"] == "failed"
    assert unreadable["code"] == "article_unreadable"


def test_live_transport_factory_binds_bounded_transport_without_network(
    tmp_path: Path,
) -> None:
    stream_calls: list[tuple[Any, ...]] = []

    def forbidden_stream(*args: Any, **kwargs: Any) -> Any:
        stream_calls.append((args, kwargs))
        raise AssertionError("network stream must not be invoked during construction")

    factory = bj.build_live_transport_factory(
        work_dir=tmp_path / "work",
        route="opencode",
        configured_model=CONFIGURED_MODEL,
        judge_family="zhipu",
        gateway_url="https://gateway.ai.cloudflare.com/v1/acct/weareheadless",
        gateway_token="test-token-not-real",
        max_output_tokens=1200,
        input_bound_tokens=5000,
        input_rate_units_per_token=150,
        output_rate_units_per_token=500,
        gateway_stream=forbidden_stream,
    )
    transport = factory(1)
    assert isinstance(transport, BoundedSingleUseTransport)
    assert transport.pinned_model == WIRE_MODEL
    assert transport.configured_model == CONFIGURED_MODEL
    assert transport.pinned_route == "opencode"
    assert transport.pinned_family == "zhipu"
    assert transport.max_output_tokens == 1200
    assert stream_calls == []
    assert not (tmp_path / "work" / "judge-order-1.jsonl").exists()


def test_live_transport_factory_wraps_invalid_gateway_config(tmp_path: Path) -> None:
    factory = bj.build_live_transport_factory(
        work_dir=tmp_path / "work",
        route="opencode",
        configured_model=CONFIGURED_MODEL,
        judge_family="zhipu",
        gateway_url="https://not-the-gateway.example/v1/acct/weareheadless",
        gateway_token="test-token-not-real",
        max_output_tokens=1200,
        input_bound_tokens=5000,
        input_rate_units_per_token=150,
        output_rate_units_per_token=500,
        gateway_stream=lambda *args, **kwargs: None,
    )
    with pytest.raises(bj.BlindJudgeError) as exc:
        factory(1)
    assert exc.value.code == "transport_config_invalid"
