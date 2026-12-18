"""Evaluation-only blind copy judge for two article drafts.

This tool is not production code and is never imported by the pipeline. It
sanitises two markdown drafts (removing document titles, run/draft labels and
source footers), shuffles them into displayed A/B slots with a recorded seed,
asks a configured judge model for a strict JSON rubric verdict in both orders
(A/B and B/A), and writes the raw responses plus a de-shuffled report.

The judge prompt uses only a generic rubric, the supplied audience/voice
profile, the question and the blinded article text. No filenames, run labels,
source footers or model/writer labels enter the prompt. Unit tests inject a
fake transport; no test makes a network or live model call.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import secrets
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

RESULT_SCHEMA = "blind-copy-judge-result/1"
REPORT_SCHEMA = "blind-copy-judge-report/1"
RAW_CAPTURE_SCHEMA = "blind-copy-judge-raw-response/1"
RUBRIC_VERSION = "generic-copy-rubric/1"

DEFAULT_ROUTE = "opencode"
DEFAULT_JUDGE_MODEL = "custom-opencode-go/glm-5.3-flash"
DEFAULT_JUDGE_RESPONSE_MODEL = "glm-5.3-flash"
DEFAULT_JUDGE_FAMILY = "zhipu"
DEFAULT_WRITER_FAMILY = "deepseek"
DEFAULT_MAX_OUTPUT_TOKENS = 96000
DEFAULT_INPUT_BOUND_TOKENS = 200000
DEFAULT_INPUT_RATE_UNITS_PER_TOKEN = 150
DEFAULT_OUTPUT_RATE_UNITS_PER_TOKEN = 500

DIMENSIONS: tuple[str, ...] = (
    "usefulness",
    "specificity",
    "clarity_and_structure",
    "opening_strength",
    "attribution",
    "caveat_placement",
    "voice_fit",
    "relevance",
)

DIMENSION_CRITERIA: dict[str, str] = {
    "usefulness": "usefulness to the stated audience's decisions",
    "specificity": "specificity: concrete cases, names and figures",
    "clarity_and_structure": "clarity and structure",
    "opening_strength": "strength of the opening",
    "attribution": "attribution handled smoothly",
    "caveat_placement": "caveats placed with the claims they limit",
    "voice_fit": "voice fit to the supplied profile",
    "relevance": "relevance: no material that does not serve the audience",
}

_TOP_KEYS = frozenset({"dimensions", "overall_preference", "improvements"})
_SCORE_KEYS = frozenset({"score", "reason"})
_DIMENSION_AB_KEYS = frozenset({"A", "B"})
_IMPROVEMENTS_KEYS = frozenset({"A", "B"})
_IMPROVEMENT_COUNT = 3
_PREFERENCES = frozenset({"A", "B", "tie"})

_SOURCES_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?[*_]{0,2}sources?[*_]{0,2}\s*:?\s*$", re.IGNORECASE
)
_SOURCES_INLINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?[*_]{0,2}sources?\s*:", re.IGNORECASE
)
_RUN_LABEL_LINE_RE = re.compile(
    r"^\s*(?:>\s*)?(?:[*_]{1,2})?\s*(?:"
    r"run\s*[0-9]+[a-z]?\b"
    r"|draft\s*[0-9]+[a-z]?\b"
    r"|untouched\s+first\s+draft\b"
    r"|editorial\s+decision\s*:"
    r"|independent\s+review\b"
    r"|(?:writer|judge|model)\s*:"
    r"|(?:generated|written)\s+by\b"
    r").*$",
    re.IGNORECASE,
)
_TITLE_LINE_RE = re.compile(r"^\s*(?:title|headline)\s*:", re.IGNORECASE)
_H1_RE = re.compile(r"^\s*#\s+")
_BARE_URL_LINE_RE = re.compile(r"^\s*(?:[-*]\s+)?https?://\S+\s*$", re.IGNORECASE)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_TRAILING_RULE_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")


class BlindJudgeError(ValueError):
    """A fail-closed validation or protocol error with a stable code."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


def _sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def strip_blinding_metadata(markdown: str) -> str:
    """Remove identifying titles/run labels/source footers from one article.

    H1 document titles are removed (not the article's H2/H3 section
    structure). A leading YAML frontmatter block, explicit title/label lines,
    run/draft/model metadata lines and a trailing Sources/References section or
    bare-URL footer are removed. The remaining prose and headings are kept.
    """
    if type(markdown) is not str:
        raise BlindJudgeError("invalid_article", "article must be text")
    text = markdown.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    text = _HTML_COMMENT_RE.sub("", text)
    lines = text.split("\n")

    # Leading YAML-style frontmatter is metadata, not article copy.
    first = 0
    while first < len(lines) and not lines[first].strip():
        first += 1
    if first < len(lines) and lines[first].strip() == "---":
        for index in range(first + 1, len(lines)):
            if lines[index].strip() == "---":
                lines = lines[index + 1 :]
                break

    # Setext H1 titles occupy two lines; drop both.
    filtered_lines: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if (
            line.strip()
            and index + 1 < len(lines)
            and re.fullmatch(r"\s*=+\s*", lines[index + 1])
        ):
            index += 2
            continue
        filtered_lines.append(line)
        index += 1
    lines = filtered_lines

    result: list[str] = []
    for line in lines:
        stripped = line.strip()
        if _H1_RE.match(line):
            continue
        if _SOURCES_HEADING_RE.match(stripped) or _SOURCES_INLINE_RE.match(stripped):
            # A source footer ends the article copy; later blocks are sources,
            # run labels or generation notes meant to be stripped.
            break
        if (
            _RUN_LABEL_LINE_RE.match(stripped)
            or _TITLE_LINE_RE.match(stripped)
            or _BARE_URL_LINE_RE.match(stripped)
        ):
            continue
        result.append(line)

    while result and (
        not result[-1].strip() or _TRAILING_RULE_RE.match(result[-1])
    ):
        result.pop()
    cleaned = "\n".join(result)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not cleaned:
        raise BlindJudgeError("empty_article", "article has no blinded copy left")
    return cleaned


def load_profile_text(path: str | Path) -> str:
    """Read and validate an audience/voice profile file (JSON or prose)."""
    try:
        raw = Path(path).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise BlindJudgeError("profile_unreadable", str(path)) from exc
    if not raw:
        raise BlindJudgeError("empty_profile", "profile is empty")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if parsed is None or parsed == "" or parsed == [] or parsed == {}:
        raise BlindJudgeError("empty_profile", "profile has no content")
    return raw


def validate_model_families(writer_family: str, judge_family: str) -> None:
    if not isinstance(writer_family, str) or not writer_family.strip():
        raise BlindJudgeError("invalid_writer_family", "writer family is empty")
    if not isinstance(judge_family, str) or not judge_family.strip():
        raise BlindJudgeError("invalid_judge_family", "judge family is empty")
    if writer_family.strip().casefold() == judge_family.strip().casefold():
        raise BlindJudgeError(
            "same_model_family",
            "judge family must differ from the writer family",
        )


def display_assignments(seed: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return the two A/B display assignments for a recorded seed."""
    if type(seed) is not int or isinstance(seed, bool):
        raise BlindJudgeError("invalid_seed", "seed must be an integer")
    order = ["article_a", "article_b"]
    random.Random(seed).shuffle(order)
    order_1 = {"A": order[0], "B": order[1]}
    order_2 = {"A": order[1], "B": order[0]}
    return order_1, order_2


def _skeleton() -> str:
    dimensions = {
        name: {
            "A": {"score": 1, "reason": "one-sentence reason"},
            "B": {"score": 1, "reason": "one-sentence reason"},
        }
        for name in DIMENSIONS
    }
    return json.dumps(
        {
            "dimensions": dimensions,
            "overall_preference": "A|B|tie",
            "improvements": {
                "A": ["improvement 1", "improvement 2", "improvement 3"],
                "B": ["improvement 1", "improvement 2", "improvement 3"],
            },
        },
        ensure_ascii=False,
    )


def build_system_prompt() -> str:
    lines = [
        "You are an independent blind copy judge. Compare two article drafts, A and B, against the stated question, audience and voice profile. Judge only the copy; do not guess which draft came from which writer or system.",
        "Score each dimension for both drafts from 1 (poor) to 10 (excellent), with one concrete sentence of reason (exactly one sentence) grounded in the copy.",
    ]
    for name in DIMENSIONS:
        lines.append(f"- {name}: {DIMENSION_CRITERIA[name]}.")
    lines.extend(
        [
            "Choose one overall_preference: A, B, or tie. Give exactly three distinct, specific improvements for each draft in improvements.A and improvements.B.",
            "Return only one JSON object with no wrapper key and exactly these keys and no extra keys: "
            + _skeleton(),
            "The object must contain all three top-level keys dimensions, overall_preference and improvements. Every dimension must contain both A and B, and each of A and B must contain score and reason.",
            "Scores must be integers from 1 to 10. Do not add markdown fences, commentary, scores outside the ranges, or any keys not shown.",
        ]
    )
    return "\n".join(lines)


def build_user_prompt(
    *,
    article_a_text: str,
    article_b_text: str,
    profile_text: str,
    question: str,
) -> str:
    return (
        "Question:\n"
        + question.strip()
        + "\n\nAudience and voice profile:\n"
        + profile_text.strip()
        + "\n\n<<<ARTICLE A START>>>\n"
        + article_a_text.strip()
        + "\n<<<ARTICLE A END>>>\n\n"
        + "<<<ARTICLE B START>>>\n"
        + article_b_text.strip()
        + "\n<<<ARTICLE B END>>>\n"
    )


def build_judge_request(
    *,
    article_a_text: str,
    article_b_text: str,
    profile_text: str,
    question: str,
    wire_model: str = DEFAULT_JUDGE_MODEL,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> dict[str, Any]:
    if not isinstance(wire_model, str) or not wire_model.strip():
        raise BlindJudgeError("invalid_judge_model", "judge model is empty")
    if (
        type(max_output_tokens) is not int
        or isinstance(max_output_tokens, bool)
        or max_output_tokens <= 0
    ):
        raise BlindJudgeError(
            "invalid_max_output_tokens", "max_output_tokens must be positive"
        )
    if not isinstance(question, str) or not question.strip():
        raise BlindJudgeError("empty_question", "question is empty")
    return {
        "system": build_system_prompt(),
        "user": build_user_prompt(
            article_a_text=article_a_text,
            article_b_text=article_b_text,
            profile_text=profile_text,
            question=question,
        ),
        "payload": {
            "temperature": 0.0,
            "max_tokens": max_output_tokens,
            "response_format": {"type": "json_object"},
        },
        "model": wire_model.strip(),
    }


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise BlindJudgeError("duplicate_key", "response contains a duplicate key")
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> Any:
    raise BlindJudgeError("invalid_json_constant", "JSON constants are not accepted")


def _exact(value: Any, expected: frozenset[str], label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise BlindJudgeError("wrong_type", f"{label} must be an object")
    keys = set(value)
    extra = sorted(keys - expected)
    missing = sorted(expected - keys)
    if extra or missing:
        parts = []
        if missing:
            parts.append("missing keys: " + ", ".join(missing))
        if extra:
            parts.append("unexpected keys: " + ", ".join(extra))
        code = "extra_key" if extra else "missing_key"
        raise BlindJudgeError(code, f"{label} has " + "; ".join(parts))
    return value


def _require_nonblank(value: Any, label: str) -> str:
    if type(value) is not str:
        raise BlindJudgeError("wrong_type", f"{label} must be a string")
    if not value.strip():
        raise BlindJudgeError("empty_text", f"{label} must be nonblank")
    return value


def parse_verdict(raw: Any) -> dict[str, Any]:
    """Strictly parse one model response: exact keys, scores 1-10, 3 improvements."""
    if type(raw) is not str:
        raise BlindJudgeError("wrong_type", "raw response must be a string")
    if not raw.strip():
        raise BlindJudgeError("empty_response", "raw response is empty")
    try:
        response = json.loads(
            raw,
            object_pairs_hook=_no_duplicates,
            parse_constant=_reject_json_constant,
        )
    except BlindJudgeError:
        raise
    except json.JSONDecodeError:
        raise BlindJudgeError("malformed_json", "raw response is not valid JSON") from None
    _exact(response, _TOP_KEYS, "response")
    dimensions = response["dimensions"]
    _exact(dimensions, frozenset(DIMENSIONS), "dimensions")
    parsed_dimensions: dict[str, dict[str, dict[str, Any]]] = {}
    for name in DIMENSIONS:
        sides = _exact(dimensions[name], _DIMENSION_AB_KEYS, f"dimensions.{name}")
        parsed_sides: dict[str, dict[str, Any]] = {}
        for side in ("A", "B"):
            item = _exact(sides[side], _SCORE_KEYS, f"dimensions.{name}.{side}")
            score = item["score"]
            if type(score) is not int or isinstance(score, bool):
                raise BlindJudgeError(
                    "invalid_score", f"dimensions.{name}.{side}.score must be an integer"
                )
            if score < 1 or score > 10:
                raise BlindJudgeError(
                    "invalid_score", f"dimensions.{name}.{side}.score must be 1-10"
                )
            reason = _require_nonblank(
                item["reason"], f"dimensions.{name}.{side}.reason"
            )
            parsed_sides[side] = {"score": score, "reason": reason}
        parsed_dimensions[name] = parsed_sides
    preference = response["overall_preference"]
    if type(preference) is not str or preference not in _PREFERENCES:
        raise BlindJudgeError(
            "invalid_preference", "overall_preference must be A, B or tie"
        )
    improvements = _exact(
        response["improvements"], _IMPROVEMENTS_KEYS, "improvements"
    )
    parsed_improvements: dict[str, list[str]] = {}
    for side in ("A", "B"):
        items = improvements[side]
        if type(items) is not list or len(items) != _IMPROVEMENT_COUNT:
            raise BlindJudgeError(
                "invalid_improvements",
                f"improvements.{side} must be a list of three items",
            )
        parsed_items = [
            _require_nonblank(item, f"improvements.{side}[{index}]")
            for index, item in enumerate(items)
        ]
        parsed_improvements[side] = parsed_items
    return {
        "dimensions": parsed_dimensions,
        "overall_preference": preference,
        "improvements": parsed_improvements,
    }


def _validate_max_output_tokens(value: int) -> int:
    if type(value) is not int or isinstance(value, bool) or value <= 0:
        raise BlindJudgeError(
            "invalid_max_output_tokens", "max_output_tokens must be a positive integer"
        )
    return value


def _extract_model_content(
    response: Any, *, configured_model: str
) -> tuple[str, str | None, dict[str, Any] | None]:
    if type(response) is not dict:
        raise BlindJudgeError(
            "invalid_transport_response", "transport must return a completion object"
        )
    if response.get("model") != configured_model:
        raise BlindJudgeError(
            "response_model_mismatch",
            "response model does not equal the configured judge model",
        )
    choices = response.get("choices")
    if type(choices) is not list or len(choices) != 1:
        raise BlindJudgeError(
            "invalid_choices", "response must contain exactly one completion choice"
        )
    choice = choices[0]
    if type(choice) is not dict:
        raise BlindJudgeError("invalid_choices", "completion choice must be an object")
    finish_reason = choice.get("finish_reason")
    if finish_reason != "stop":
        raise BlindJudgeError(
            "finish_reason_not_stop", "completion did not finish with stop"
        )
    message = choice.get("message")
    if type(message) is not dict:
        raise BlindJudgeError("invalid_choices", "completion choice has no message")
    content = message.get("content")
    if type(content) is not str or not content.strip():
        raise BlindJudgeError("empty_response", "completion has no content")
    usage = response.get("usage")
    return content, finish_reason, usage if isinstance(usage, dict) else None


def _display_to_source(value: str, assignment: Mapping[str, str]) -> str:
    if value == "tie":
        return "tie"
    return assignment[value]


def _winner(scores: Mapping[str, int], first: str, second: str) -> str:
    if scores[first] > scores[second]:
        return first
    if scores[second] > scores[first]:
        return second
    return "tie"


def _de_shuffle_verdict(verdict: Mapping[str, Any], assignment: Mapping[str, str]):
    scores: dict[str, dict[str, dict[str, Any]]] = {
        "article_a": {},
        "article_b": {},
    }
    for dimension in DIMENSIONS:
        for side in ("A", "B"):
            source = assignment[side]
            scores[source][dimension] = copy.deepcopy(
                verdict["dimensions"][dimension][side]
            )
    improvements = {
        assignment[side]: copy.deepcopy(verdict["improvements"][side])
        for side in ("A", "B")
    }
    preference = _display_to_source(
        verdict["overall_preference"], assignment
    )
    return scores, improvements, preference


def _build_report(
    *,
    seed: int,
    question: str,
    profile_text: str,
    cleaned_articles: Mapping[str, str],
    raw_articles: Mapping[str, str],
    display_orders: Mapping[str, Mapping[str, str]],
    verdicts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    de_shuffled: dict[int, dict[str, Any]] = {}
    for record in verdicts:
        order = record["order"]
        assignment = display_orders[f"order_{order}"]
        scores, improvements, preference = _de_shuffle_verdict(
            record["verdict"], assignment
        )
        de_shuffled[order] = {
            "scores": scores,
            "improvements": improvements,
            "preference": preference,
            "assignment": dict(assignment),
        }

    articles_report: dict[str, Any] = {}
    for source in ("article_a", "article_b"):
        dimensions_report: dict[str, Any] = {}
        for dimension in DIMENSIONS:
            first = de_shuffled[1]["scores"][source][dimension]
            second = de_shuffled[2]["scores"][source][dimension]
            dimensions_report[dimension] = {
                "order_1": first,
                "order_2": second,
                "mean": round((first["score"] + second["score"]) / 2, 2),
            }
        total_1 = sum(
            de_shuffled[1]["scores"][source][name]["score"]
            for name in DIMENSIONS
        )
        total_2 = sum(
            de_shuffled[2]["scores"][source][name]["score"]
            for name in DIMENSIONS
        )
        articles_report[source] = {
            "source_sha256": _sha256_text(raw_articles[source]),
            "blinded_sha256": _sha256_text(cleaned_articles[source]),
            "dimensions": dimensions_report,
            "total_score": {
                "order_1": total_1,
                "order_2": total_2,
                "mean": round((total_1 + total_2) / 2, 2),
            },
            "improvements": {
                "order_1": de_shuffled[1]["improvements"][source],
                "order_2": de_shuffled[2]["improvements"][source],
            },
        }

    dimension_agreement: dict[str, Any] = {}
    for dimension in DIMENSIONS:
        winner_1 = _winner(
            {
                "article_a": de_shuffled[1]["scores"]["article_a"][dimension]["score"],
                "article_b": de_shuffled[1]["scores"]["article_b"][dimension]["score"],
            },
            "article_a",
            "article_b",
        )
        winner_2 = _winner(
            {
                "article_a": de_shuffled[2]["scores"]["article_a"][dimension]["score"],
                "article_b": de_shuffled[2]["scores"]["article_b"][dimension]["score"],
            },
            "article_a",
            "article_b",
        )
        dimension_agreement[dimension] = {
            "order_1_winner": winner_1,
            "order_2_winner": winner_2,
            "agrees": winner_1 == winner_2,
            "consistent_winner": winner_1 if winner_1 == winner_2 else None,
        }

    preference_1 = de_shuffled[1]["preference"]
    preference_2 = de_shuffled[2]["preference"]
    preference_agrees = preference_1 == preference_2
    if preference_agrees and preference_1 in {"article_a", "article_b"}:
        final_preference = preference_1
    elif preference_agrees and preference_1 == "tie":
        final_preference = "tie"
    else:
        final_preference = "inconclusive"

    return {
        "schema": REPORT_SCHEMA,
        "rubric_version": RUBRIC_VERSION,
        "seed": seed,
        "question": question,
        "profile_sha256": _sha256_text(profile_text),
        "display_orders": {
            "order_1": dict(display_orders["order_1"]),
            "order_2": dict(display_orders["order_2"]),
        },
        "articles": articles_report,
        "agreement": {
            "overall_preference": {
                "order_1": preference_1,
                "order_2": preference_2,
                "agrees": preference_agrees,
                "preferred": preference_1 if preference_agrees else None,
                "counts_as_preference": (
                    preference_agrees
                    and preference_1 in {"article_a", "article_b"}
                ),
            },
            "dimensions": dimension_agreement,
            "dimensions_agreed": sum(
                1 for item in dimension_agreement.values() if item["agrees"]
            ),
        },
        "final_preference": final_preference,
    }


def run_blind_judgment(
    article_a: str,
    article_b: str,
    profile: str,
    question: str,
    *,
    transport_factory: Callable[[int], Callable[[dict[str, Any]], dict[str, Any]]],
    seed: int | None = None,
    wire_model: str = DEFAULT_JUDGE_MODEL,
    configured_model: str = DEFAULT_JUDGE_RESPONSE_MODEL,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    writer_family: str = DEFAULT_WRITER_FAMILY,
    judge_family: str = DEFAULT_JUDGE_FAMILY,
    source_paths: Mapping[str, str] | None = None,
    raw_capture_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run both blinded orders through injected single-use transports."""
    if not callable(transport_factory):
        raise BlindJudgeError(
            "invalid_transport", "transport_factory must be callable"
        )
    validate_model_families(writer_family, judge_family)
    if not isinstance(configured_model, str) or not configured_model.strip():
        raise BlindJudgeError("invalid_judge_model", "configured model is empty")
    _validate_max_output_tokens(max_output_tokens)
    if seed is None:
        seed = secrets.randbelow(2**32)
    if type(seed) is not int or isinstance(seed, bool):
        raise BlindJudgeError("invalid_seed", "seed must be an integer")
    if not isinstance(question, str) or not question.strip():
        raise BlindJudgeError("empty_question", "question is empty")
    profile_text = profile.strip() if isinstance(profile, str) else ""
    if not profile_text:
        raise BlindJudgeError("empty_profile", "profile is empty")

    raw_articles = {"article_a": article_a, "article_b": article_b}
    cleaned_articles = {
        "article_a": strip_blinding_metadata(article_a),
        "article_b": strip_blinding_metadata(article_b),
    }
    if cleaned_articles["article_a"] == cleaned_articles["article_b"]:
        raise BlindJudgeError(
            "identical_articles", "the two blinded articles are identical"
        )
    order_1, order_2 = display_assignments(seed)
    display_orders = {"order_1": order_1, "order_2": order_2}

    raw_records: list[dict[str, Any]] = []
    verdict_records: list[dict[str, Any]] = []
    for order_index, assignment in ((1, order_1), (2, order_2)):
        request = build_judge_request(
            article_a_text=cleaned_articles[assignment["A"]],
            article_b_text=cleaned_articles[assignment["B"]],
            profile_text=profile_text,
            question=question,
            wire_model=wire_model,
            max_output_tokens=max_output_tokens,
        )
        transport = transport_factory(order_index)
        if not callable(transport):
            raise BlindJudgeError(
                "invalid_transport", "transport_factory must return a callable"
            )
        response = transport(copy.deepcopy(request))
        if raw_capture_path is not None:
            _capture_raw_response(
                raw_capture_path,
                {
                    "schema": RAW_CAPTURE_SCHEMA,
                    "seed": seed,
                    "order": order_index,
                    "assignment": copy.deepcopy(assignment),
                    "response": response,
                },
            )
        content, finish_reason, usage = _extract_model_content(
            response, configured_model=configured_model
        )
        parsed = parse_verdict(content)
        raw_records.append(
            {
                "order": order_index,
                "assignment": copy.deepcopy(assignment),
                "raw_response": content,
                "response_model": response.get("model"),
                "finish_reason": finish_reason,
                "usage": usage,
            }
        )
        verdict_records.append(
            {
                "order": order_index,
                "assignment": copy.deepcopy(assignment),
                "verdict": parsed,
            }
        )

    report = _build_report(
        seed=seed,
        question=question,
        profile_text=profile_text,
        cleaned_articles=cleaned_articles,
        raw_articles=raw_articles,
        display_orders=display_orders,
        verdicts=verdict_records,
    )
    report["articles"]["article_a"]["source_path"] = (
        (source_paths or {}).get("article_a")
    )
    report["articles"]["article_b"]["source_path"] = (
        (source_paths or {}).get("article_b")
    )
    return {
        "schema": RESULT_SCHEMA,
        "seed": seed,
        "display_orders": {
            "order_1": dict(order_1),
            "order_2": dict(order_2),
        },
        "raw_responses": raw_records,
        "report": report,
    }


def _capture_raw_response(path: str | Path, record: Mapping[str, Any]) -> None:
    """Persist one raw judge response before any validation or parsing."""
    capture_path = Path(path)
    try:
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        line = (
            json.dumps(record, ensure_ascii=False, sort_keys=False, default=repr)
            + "\n"
        )
        with capture_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise BlindJudgeError(
            "raw_capture_failed", f"could not write raw response capture: {exc}"
        ) from None


def _raw_capture_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    if path.suffix.casefold() == ".json":
        return path.parent / (path.stem + ".raw_responses.jsonl")
    return path / "raw_responses.jsonl"


def write_judge_output(output_path: str | Path, result: Mapping[str, Any]) -> Path:
    """Write raw responses and de-shuffled report.

    A path ending in ``.json`` receives one JSON bundle containing both. Any
    other path is treated as a directory with separate raw/report files.
    """
    path = Path(output_path)
    if path.suffix.casefold() == ".json":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        return path
    path.mkdir(parents=True, exist_ok=True)
    raw_path = path / "raw_responses.json"
    report_path = path / "report.json"
    raw_path.write_text(
        json.dumps(
            {
                "schema": RESULT_SCHEMA,
                "seed": result.get("seed"),
                "display_orders": result.get("display_orders"),
                "raw_responses": result.get("raw_responses"),
            },
            indent=2,
            ensure_ascii=False,
            sort_keys=False,
        )
        + "\n",
        encoding="utf-8",
    )
    report_path.write_text(
        json.dumps(result.get("report"), indent=2, ensure_ascii=False, sort_keys=False)
        + "\n",
        encoding="utf-8",
    )
    return path


def _default_work_dir(output_path: Path) -> Path:
    if output_path.suffix.casefold() == ".json":
        return output_path.parent / (output_path.stem + ".work")
    return output_path / ".work"


def _resolve_cli_models(
    route: str, judge_model: str, response_model: str | None
) -> tuple[str, str]:
    from editorial.providers import llm

    if not isinstance(route, str) or not route.strip():
        raise BlindJudgeError("invalid_route", "route is empty")
    route = route.strip()
    if route not in llm.GATEWAY_MODEL_PREFIX:
        raise BlindJudgeError("invalid_route", f"route {route!r} is not a gateway route")
    if not isinstance(judge_model, str) or not judge_model.strip():
        raise BlindJudgeError("invalid_judge_model", "judge model is empty")
    model = judge_model.strip()
    route_prefix = llm.GATEWAY_MODEL_PREFIX[route]
    known_prefixes = {f"{prefix}/" for prefix in llm.GATEWAY_MODEL_PREFIX.values()}
    if "/" in model and not model.startswith(f"{route_prefix}/"):
        if any(model.startswith(prefix) for prefix in known_prefixes):
            raise BlindJudgeError(
                "judge_model_route_mismatch",
                "judge wire model uses a different gateway route prefix",
            )

    if response_model is not None:
        if not isinstance(response_model, str):
            raise BlindJudgeError(
                "invalid_judge_model", "configured response model must be text"
            )
        configured = response_model.strip()
        if not configured:
            raise BlindJudgeError(
                "invalid_judge_model", "configured response model is empty"
            )
        expected_wire = llm.gateway_model(route, configured)
        if model not in {expected_wire, configured}:
            raise BlindJudgeError(
                "judge_model_mismatch",
                "judge model does not match the route wire model for the configured response model",
            )
        return expected_wire, configured

    if model.startswith(f"{route_prefix}/"):
        configured = model[len(route_prefix) + 1 :]
    else:
        configured = model
    if not configured.strip():
        raise BlindJudgeError("invalid_judge_model", "configured model is empty")
    return llm.gateway_model(route, configured), configured


def build_live_transport_factory(
    *,
    work_dir: str | Path,
    route: str,
    configured_model: str,
    judge_family: str,
    gateway_url: str,
    gateway_token: str,
    max_output_tokens: int,
    input_bound_tokens: int,
    input_rate_units_per_token: int,
    output_rate_units_per_token: int,
    gateway_stream: Any = None,
) -> Callable[[int], Callable[[dict[str, Any]], dict[str, Any]]]:
    """Construct one bounded single-use gateway transport per blinded order."""
    from editorial.providers import llm
    from tests.dec7_replay import build_bounded_gateway_transport

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    wire_model = llm.gateway_model(route, configured_model)
    rate_card = {
        route: {
            wire_model: {
                "input_rate_units_per_token": input_rate_units_per_token,
                "output_rate_units_per_token": output_rate_units_per_token,
            }
        }
    }
    metadata = {route: {wire_model: {"family": judge_family}}}
    ceiling_units = (
        input_bound_tokens * input_rate_units_per_token
        + max_output_tokens * output_rate_units_per_token
    )

    def counter(_canonical: str) -> int:
        return input_bound_tokens

    def factory(order_index: int) -> Callable[[dict[str, Any]], dict[str, Any]]:
        try:
            return build_bounded_gateway_transport(
                run_record_path=work / f"judge-order-{order_index}.jsonl",
                available_routes=[route],
                gateway_url=gateway_url,
                gateway_token=gateway_token,
                gateway_stream=gateway_stream,
                approved_rate_card=rate_card,
                approved_model_metadata=metadata,
                input_token_counter=counter,
                max_output_tokens=max_output_tokens,
                input_rate_units_per_token=input_rate_units_per_token,
                output_rate_units_per_token=output_rate_units_per_token,
                approved_ceiling_units=ceiling_units,
                requested_model=configured_model,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed with safe detail
            code = getattr(exc, "code", None) or str(exc) or "transport_config_invalid"
            raise BlindJudgeError("transport_config_invalid", str(code)) from None

    return factory


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluation-only blind copy judge for two article markdown files. "
            "Runs both A/B orders through bounded single-use gateway transports, "
            "saves raw responses and the de-shuffled report."
        )
    )
    parser.add_argument("--article-a", required=True, help="first article markdown file")
    parser.add_argument("--article-b", required=True, help="second article markdown file")
    parser.add_argument("--profile", required=True, help="audience/voice profile file")
    parser.add_argument("--question", required=True, help="audience question the articles answer")
    parser.add_argument("--output", required=True, help="output JSON file or directory")
    parser.add_argument("--seed", type=int, default=None, help="recorded shuffle seed")
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"judge route wire/configured model id (default {DEFAULT_JUDGE_MODEL})",
    )
    parser.add_argument(
        "--judge-response-model",
        default=None,
        help=(
            "configured response model id the gateway must return exactly "
            f"(default derives {DEFAULT_JUDGE_RESPONSE_MODEL} from the default model)"
        ),
    )
    parser.add_argument("--writer-family", default=DEFAULT_WRITER_FAMILY)
    parser.add_argument("--judge-family", default=DEFAULT_JUDGE_FAMILY)
    parser.add_argument("--route", default=DEFAULT_ROUTE)
    parser.add_argument("--gateway-url", default=None)
    parser.add_argument("--gateway-token-env", default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument(
        "--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS
    )
    parser.add_argument(
        "--input-bound-tokens", type=int, default=DEFAULT_INPUT_BOUND_TOKENS
    )
    parser.add_argument(
        "--input-rate-units-per-token",
        type=int,
        default=DEFAULT_INPUT_RATE_UNITS_PER_TOKEN,
    )
    parser.add_argument(
        "--output-rate-units-per-token",
        type=int,
        default=DEFAULT_OUTPUT_RATE_UNITS_PER_TOKEN,
    )
    args = parser.parse_args(argv)

    raw_capture_path: Path | None = None
    try:
        validate_model_families(args.writer_family, args.judge_family)
        _validate_max_output_tokens(args.max_output_tokens)
        if type(args.input_bound_tokens) is not int or args.input_bound_tokens <= 0:
            raise BlindJudgeError(
                "invalid_input_bound", "input bound tokens must be positive"
            )
        if args.input_rate_units_per_token < 0 or args.output_rate_units_per_token < 0:
            raise BlindJudgeError("invalid_rates", "rates must be nonnegative")
        try:
            article_a = Path(args.article_a).read_text(encoding="utf-8")
            article_b = Path(args.article_b).read_text(encoding="utf-8")
        except OSError as exc:
            raise BlindJudgeError("article_unreadable", str(exc)) from None
        profile = load_profile_text(args.profile)
        wire_model, configured_model = _resolve_cli_models(
            args.route, args.judge_model, args.judge_response_model
        )

        gateway_url = args.gateway_url or os.environ.get("AI_GATEWAY_URL", "")
        token_env = args.gateway_token_env or "AI_GATEWAY_TOKEN"
        gateway_token = os.environ.get(token_env, "")
        if not gateway_url.strip() or not gateway_token.strip():
            raise BlindJudgeError(
                "gateway_dependencies_missing",
                "gateway URL/token are required via --gateway-url/--gateway-token-env or AI_GATEWAY_URL/AI_GATEWAY_TOKEN",
            )

        output_path = Path(args.output)
        raw_capture_path = _raw_capture_path(output_path)
        work_dir = (
            Path(args.work_dir)
            if args.work_dir is not None
            else _default_work_dir(output_path)
        )
        try:
            import httpx
        except Exception:  # pragma: no cover - environment dependency
            raise BlindJudgeError("gateway_dependency_missing", "httpx unavailable") from None
        transport_factory = build_live_transport_factory(
            work_dir=work_dir,
            route=args.route,
            configured_model=configured_model,
            judge_family=args.judge_family,
            gateway_url=gateway_url,
            gateway_token=gateway_token,
            max_output_tokens=args.max_output_tokens,
            input_bound_tokens=args.input_bound_tokens,
            input_rate_units_per_token=args.input_rate_units_per_token,
            output_rate_units_per_token=args.output_rate_units_per_token,
            gateway_stream=httpx.stream,
        )
        result = run_blind_judgment(
            article_a,
            article_b,
            profile,
            args.question,
            transport_factory=transport_factory,
            seed=args.seed,
            wire_model=wire_model,
            configured_model=configured_model,
            max_output_tokens=args.max_output_tokens,
            writer_family=args.writer_family,
            judge_family=args.judge_family,
            source_paths={
                "article_a": str(Path(args.article_a)),
                "article_b": str(Path(args.article_b)),
            },
            raw_capture_path=raw_capture_path,
        )
        written = write_judge_output(output_path, result)
    except (BlindJudgeError, ValueError) as exc:
        code = getattr(exc, "code", "invalid_input")
        failure = {"status": "failed", "code": code, "detail": str(exc)}
        if raw_capture_path is not None:
            failure["raw_capture"] = str(raw_capture_path)
        print(json.dumps(failure))
        return 2
    except OSError as exc:
        failure = {"status": "failed", "code": "output_unwritable", "detail": str(exc)}
        if raw_capture_path is not None:
            failure["raw_capture"] = str(raw_capture_path)
        print(json.dumps(failure))
        return 2
    print(
        json.dumps(
            {
                "status": "complete",
                "output": str(written),
                "raw_capture": str(raw_capture_path) if raw_capture_path else None,
                "seed": result["seed"],
                "final_preference": result["report"]["final_preference"],
                "preference_agreement": result["report"]["agreement"][
                    "overall_preference"
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
