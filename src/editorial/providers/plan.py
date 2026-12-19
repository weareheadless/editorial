"""Coverage: new post, update an existing one, or do not publish."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from ..models import Brief, Coverage

STOP = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "what", "which", "does", "how", "why", "when", "into", "its", "their",
    "2026", "2025", "new", "update", "market",
}


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", value.lower())
        if len(token) > 3 and token not in STOP
    }


def _score(topic: str, row: dict[str, Any]) -> float:
    haystack = " ".join(
        str(row.get(key) or "") for key in ("title", "slug", "primary_keyword")
    )
    if not haystack.strip():
        return 0.0
    keyword = str(row.get("primary_keyword") or "").strip().lower()
    if keyword and keyword in topic.lower():
        return 0.92
    topic_tokens, row_tokens = _tokens(topic), _tokens(haystack)
    if not topic_tokens or not row_tokens:
        return 0.0
    jaccard = len(topic_tokens & row_tokens) / len(topic_tokens | row_tokens)
    sequence = SequenceMatcher(None, topic.lower(), haystack.lower()).ratio()
    return round(max(jaccard * 1.35, sequence), 3)


def decide(
    brief: Brief,
    *,
    index: list[dict[str, Any]],
    locale: str,
    threshold: float = 0.55,
) -> Coverage:
    if brief.target.mode == "update":
        return Coverage(
            disposition="update_existing",
            existing_post_id=brief.target.external_id,
            existing_url=brief.target.url,
            similarity=1.0,
            rationale="The caller declared this an update and supplied the target.",
        )
    if brief.mode == "pick" and not (brief.topic.question or brief.topic.primary_keyword):
        return Coverage(
            disposition="no_publish",
            rationale="Nothing was supplied to write about; a candidate must be chosen first.",
        )
    topic = " ".join(
        item for item in (brief.topic.question, brief.topic.angle, brief.topic.primary_keyword, brief.topic.cluster) if item
    )
    best: dict[str, Any] | None = None
    best_score = 0.0
    for row in index:
        if str(row.get("locale") or "") not in {"", locale}:
            continue
        score = _score(topic, row)
        if score > best_score:
            best, best_score = row, score
    if best is not None and best_score >= threshold:
        return Coverage(
            disposition="update_existing",
            existing_post_id=str(best.get("post_id") or ""),
            existing_url=str(best.get("url") or ""),
            similarity=best_score,
            rationale=(
                f"Closest existing post scores {best_score:.2f}: "
                f"{best.get('title')!r}. Updating it keeps one URL per question."
            ),
        )
    return Coverage(
        disposition="new",
        similarity=best_score,
        rationale=(
            f"No existing post is close enough (best {best_score:.2f} < {threshold:.2f}); "
            "this is a new URL."
        ),
    )


# -- Editorial plan stage -----------------------------------------------------
#
# Between the commission decision and the writer, one writer-family call plans
# the piece from the validated findings: thesis, cross-cutting patterns,
# decision-bearing sections, excluded findings with reasons, and a target word
# count inside policy. The plan is data for the writer and the review stage; it
# is never evidence. Search-demand opportunities are audience context only.

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
import copy

from . import claim_review
from .search_demand import (
    SearchDemand,
    SearchMatch,
    coerce_search_demand,
    match_search_demand,
)


class PlanValidationError(ValueError):
    """A plan response violated the strict plan contract."""

    def __init__(
        self,
        code: str,
        detail: str = "",
        refs: Sequence[str] = (),
        *,
        raw_response: Any = None,
        parsed_plan: Any = None,
    ) -> None:
        self.code = code
        self.detail = detail
        self.refs = tuple(refs)
        self.raw_response = raw_response
        self.parsed_plan = parsed_plan
        super().__init__(f"{code}: {detail}" if detail else code)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "detail": self.detail,
            "refs": list(self.refs),
        }


_PLAN_KEYS = frozenset(
    {"thesis", "patterns", "sections", "excluded", "target_words"}
)
_PATTERN_KEYS = frozenset({"rule", "finding_ids"})
_SECTION_KEYS = frozenset(
    {
        "purpose",
        "reader_decision",
        "finding_ids",
        "keep",
        "illustrative_finding_id",
        "word_budget",
    }
)
_EXCLUDED_KEYS = frozenset({"finding_id", "reason"})
_PLACE_STOPWORDS = frozenset(
    """
    the and for with from into over under near around about across
    del de la las los el of in on at by to
    city town village area region wider greater metro metropolitan
    province county state municipality district part parts
    north south east west central downtown
    """.split()
)
_CONFLICT_STOP = frozenset(
    {
        "about", "after", "again", "against", "also", "among", "another", "around",
        "because", "been", "before", "being", "between", "both", "cannot", "could",
        "does", "doing", "during", "each", "either", "every", "from", "further",
        "have", "having", "here", "into", "just", "more", "most", "much", "must",
        "neither", "only", "other", "over", "same", "should", "some", "such",
        "than", "that", "their", "them", "then", "there", "these", "they", "this",
        "those", "through", "under", "until", "very", "what", "when", "where",
        "which", "while", "with", "would", "your", "accounts", "account", "sources",
        "reports", "reported", "states", "state", "says", "said", "describes",
        "different", "while",
    }
)


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PlanValidationError("duplicate_key", f"duplicate key {key!r}")
        result[key] = value
    return result


def _finding_rows(findings: Sequence[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in findings:
        if isinstance(item, Mapping):
            finding_id = str(item.get("finding_id") or item.get("id") or "").strip()
            statement = str(item.get("statement") or "").strip()
            what_changed = str(item.get("what_changed") or item.get("whatChanged") or "").strip()
            affected = item.get("affected_segments") or item.get("affectedSegments") or ()
            attribution_required = item.get("attribution_required") is True
            attribution = str(item.get("attribution") or "").strip()
            support = item.get("support") or ()
        else:
            finding_id = str(getattr(item, "finding_id", "") or "").strip()
            statement = str(getattr(item, "statement", "") or "").strip()
            what_changed = str(
                getattr(item, "what_changed", None)
                or getattr(item, "whatChanged", "")
                or ""
            ).strip()
            affected = getattr(item, "affected_segments", ()) or ()
            attribution_required = (
                getattr(item, "attribution_required", False) is True
            )
            attribution = str(getattr(item, "attribution", "") or "").strip()
            support = getattr(item, "support", ()) or ()
        if not finding_id:
            continue
        rows.append(
            {
                "finding_id": finding_id,
                "statement": statement,
                "what_changed": what_changed,
                "affected_segments": [str(value) for value in affected],
                "attribution_required": attribution_required,
                "attribution": attribution,
                "support_origins": [
                    str(getattr(row, "origin", "") or "").strip()
                    for row in support
                    if getattr(row, "origin", "")
                ],
            }
        )
    return rows


def _conflict_tokens(value: str) -> set[str]:
    return {
        token.casefold()
        for token in re.findall(r"[^\W_]+", value or "", flags=re.UNICODE)
        if len(token) >= 4 and token.casefold() not in _CONFLICT_STOP
    }


def associate_conflicts(
    findings: Sequence[Any], conflicts: Sequence[str]
) -> dict[str, list[str]]:
    """Map findings to disclosed conflicts through distinctive shared terms.

    There is no conflict id in the research contract, so the link is generic
    lexical overlap over distinctive names, figures and words. A finding that
    shares fewer than two distinctive terms is not linked.
    """
    rows = _finding_rows(findings)
    result: dict[str, list[str]] = {}
    normalized_conflicts = [" ".join(str(text).split()) for text in conflicts if str(text).strip()]
    for conflict in normalized_conflicts:
        conflict_tokens = _conflict_tokens(conflict)
        if not conflict_tokens:
            continue
        for row in rows:
            haystack = " ".join(
                [
                    row["statement"],
                    row["what_changed"],
                    row["attribution"],
                    *row["support_origins"],
                ]
            )
            overlap = conflict_tokens & _conflict_tokens(haystack)
            key_overlap = set()
            for token in overlap:
                if any(char.isdigit() for char in token) or len(token) >= 6:
                    key_overlap.add(token)
            if len(overlap) >= 4 or (len(overlap) >= 2 and key_overlap):
                result.setdefault(row["finding_id"], []).append(conflict)
    return result


def build_search_context(
    search_demand: Any,
    *,
    target_urls: Sequence[str] = (),
    assignment_terms: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate optional search demand and match opportunities to this piece.

    Absent, unavailable, not-mapped and malformed demand all produce a recorded
    status and empty match; none blocks the plan. Matched opportunities are
    audience demand context (angle, title, meta, questions to answer), never
    evidence for a fact.
    """
    if isinstance(search_demand, SearchDemand):
        demand = search_demand
    elif search_demand is None or isinstance(search_demand, Mapping):
        demand = coerce_search_demand(search_demand)
    else:
        demand = coerce_search_demand(search_demand)
    match = match_search_demand(
        demand,
        target_urls=target_urls,
        assignment_terms=assignment_terms,
    )
    queries: list[str] = []
    for opportunity in match.matched:
        for query in opportunity.query_terms():
            if query not in queries:
                queries.append(query)
        evidence_query = opportunity.evidence.get("query")
        if isinstance(evidence_query, str) and evidence_query.strip():
            if evidence_query.strip() not in queries:
                queries.append(evidence_query.strip())
    summary = demand.summary()
    summary.update(
        {
            "matched_opportunity_ids": match.opportunity_ids,
            "matched_count": len(match.matched),
            "match_reasons": dict(match.reasons),
            "queries": queries,
            "informing_opportunity_ids": match.opportunity_ids,
        }
    )
    return {
        "summary": summary,
        "matched_opportunities": [
            opportunity.to_dict() for opportunity in match.matched
        ],
        "matched_opportunity_ids": match.opportunity_ids,
        "informing_opportunity_ids": match.opportunity_ids,
        "queries": queries,
        "reasons": dict(match.reasons),
        "demand": demand,
        "match": match,
    }


def _search_terms_from_brief(brief: Brief) -> tuple[list[str], list[str]]:
    metadata = brief.metadata if isinstance(brief.metadata, Mapping) else {}
    target_urls = [
        value
        for value in (
            brief.target.url,
            metadata.get("prior_page_url"),
            metadata.get("target_url"),
        )
        if isinstance(value, str) and value.strip()
    ]
    reader = brief.reader
    assignment_terms = [
        brief.topic.question,
        brief.topic.angle,
        brief.topic.primary_keyword,
        brief.topic.cluster,
        brief.topic.notes,
        reader.who,
        reader.place,
        reader.decision,
        brief.business.audience,
        brief.business.location,
    ]
    return target_urls, [
        str(term) for term in assignment_terms if isinstance(term, str) and term.strip()
    ]


def build_plan_prompt(
    *,
    brief: Brief,
    findings: Sequence[Any],
    analysis: Any = None,
    search_context: Mapping[str, Any] | None = None,
    locale: str = "en",
) -> str:
    """The writer-family plan request: facts list, reader, conflicts, demand."""
    rows = _finding_rows(findings)
    conflicts = list(
        getattr(analysis, "unresolved_conflicts", ()) if analysis is not None else ()
    ) or []
    counterevidence = list(
        getattr(analysis, "counterevidence", ()) if analysis is not None else ()
    ) or []
    unresolved_questions = list(
        getattr(analysis, "unresolved_questions", ()) if analysis is not None else ()
    ) or []
    conflict_map = associate_conflicts(rows, conflicts)
    reader = brief.reader
    payload = {
        "locale": locale,
        "question": brief.topic.question,
        "angle": brief.topic.angle,
        "primary_keyword": brief.topic.primary_keyword,
        "cluster": brief.topic.cluster,
        "notes": brief.topic.notes,
        "reader": {
            "who": reader.who,
            "place": reader.place,
            "decision": reader.decision,
        },
        "audience": brief.business.audience,
        "location": brief.business.location,
        "assignment_context": brief.requirements.action,
        "minimum_words": brief.policy.min_words,
        "maximum_words": brief.policy.max_words,
        "findings": [
            {
                "finding_id": row["finding_id"],
                "statement": row["statement"],
                "what_changed": row["what_changed"],
                "affected_segments": row["affected_segments"],
                "attribution_required": row["attribution_required"],
                "conflicts": conflict_map.get(row["finding_id"], []),
            }
            for row in rows
        ],
        "disclosed_conflicts": conflicts,
        "counterevidence": counterevidence,
        "unresolved_questions": unresolved_questions,
    }
    search_summary = (
        search_context.get("summary")
        if isinstance(search_context, Mapping)
        else coerce_search_demand(None).summary()
    )
    matched_opportunities = (
        search_context.get("matched_opportunities")
        if isinstance(search_context, Mapping)
        else []
    )
    place = str(getattr(reader, "place", "") or "").strip()
    place_hint = f", including what changes for a reader in {place}" if place else ""
    parts = [
        "Plan the piece before it is written. Return only the strict JSON "
        "object described below, with no markdown fence or extra keys.",
        "Assignment and validated findings (the findings are the only material "
        "you may plan around; search demand below is audience context, never "
        "evidence for a claim):\n"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True),
        "Search-demand context (audience demand only, never a fact or source):\n"
        + json.dumps(
            {
                "search_demand": search_summary,
                "matched_opportunities": matched_opportunities,
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        "Required JSON object: either\n"
        '{"decline": "<why no finding serves this reader>"}\n'
        "when nothing in the findings serves this reader's decision, or exactly\n"
        '{"thesis": "<the sentence the reader should remember>", '
        '"patterns": [{"rule": "<cross-cutting rule the piece explains>", '
        '"finding_ids": ["<finding id>"]}], '
        '"sections": [{"purpose": "<section purpose>", '
        '"reader_decision": "<what decision or check this section changes>", '
        '"finding_ids": ["<finding id>"], '
        '"keep": "<the specific detail from the findings this section must keep>", '
        '"illustrative_finding_id": "<finding id in this section or null>", '
        '"word_budget": <integer words this section may use>}], '
        '"excluded": [{"finding_id": "<finding id>", "reason": "<why it is not used>"}], '
        '"target_words": <integer between minimum_words and maximum_words>}\n'
        "Rules: use known finding ids only; every finding must appear in a "
        "section or in excluded with a non-empty reason; a finding carrying a "
        "disclosed conflict keeps that conflict; target_words must stay within "
        "the policy range; one illustrative case per pattern rather than every "
        f"case; rank the findings by how much each one changes this reader's "
        f"decision{place_hint}, and open with the finding that matters most for "
        "that reader's place when one of the findings concerns it; give every "
        "section a word_budget and make the budgets sum to target_words within "
        "10%; exclude, or reduce to one clause, any detail that does not change "
        "this reader's decision, and record in excluded why it is not used; use "
        "matched search demand only for angle, title, meta and the questions to "
        "answer; never treat search demand as evidence.",
    ]
    return "\n\n".join(parts)


def build_plan_repair_prompt(
    *,
    previous_raw: str,
    errors: Sequence[Mapping[str, Any]],
) -> str:
    """Send the validation errors and previous response back for one repair."""
    normalized_errors = [
        {
            "code": str(error.get("code") or ""),
            "detail": str(error.get("detail") or ""),
            "refs": list(error.get("refs") or []),
        }
        for error in errors
        if isinstance(error, Mapping)
    ]
    return (
        "Your previous plan response did not validate against the plan rules "
        "above. Return only a corrected strict JSON plan object with the exact "
        "required keys and rules; do not explain.\n"
        "Validation errors:\n"
        + json.dumps(normalized_errors, ensure_ascii=False, sort_keys=True)
        + "\nPrevious raw plan response:\n"
        + str(previous_raw or "")
    )


def invalid_plan_diagnostics(
    attempts: Sequence[Mapping[str, Any]],
    *,
    errors: Sequence[Mapping[str, Any]] = (),
    search_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Readable diagnostic for a plan that still failed after repair."""
    attempts_list = [copy.deepcopy(dict(item)) for item in attempts]
    final = attempts_list[-1] if attempts_list else {}
    parsed = final.get("parsed_plan")
    diagnostic: dict[str, Any] = (
        copy.deepcopy(dict(parsed)) if isinstance(parsed, Mapping) else {}
    )
    final_errors = [
        copy.deepcopy(dict(item))
        for item in (errors or final.get("errors") or [])
        if isinstance(item, Mapping)
    ]
    diagnostic.update(
        {
            "status": "invalid",
            "declined": False,
            "errors": final_errors,
            "raw_responses": [
                copy.deepcopy(item.get("raw_response")) for item in attempts_list
            ],
            "parsed_plan": copy.deepcopy(parsed),
            "attempts": attempts_list,
            "included_finding_ids": [],
            "excluded_finding_ids": [],
            "conflict_finding_ids": [],
            "excluded_findings": [],
        }
    )
    if isinstance(search_context, Mapping):
        diagnostic.update(
            {
                "search_demand": copy.deepcopy(search_context.get("summary")),
                "matched_opportunity_ids": list(
                    search_context.get("matched_opportunity_ids") or []
                ),
                "informing_opportunity_ids": list(
                    search_context.get("informing_opportunity_ids") or []
                ),
                "search_queries": list(search_context.get("queries") or []),
                "matched_opportunities": copy.deepcopy(
                    list(search_context.get("matched_opportunities") or [])
                ),
            }
        )
    return diagnostic


def plan_request_preview(
    *,
    brief: Brief,
    findings: Sequence[Any],
    analysis: Any = None,
    search_demand: Any = None,
) -> dict[str, Any]:
    """Build the exact plan user prompt plus structured preview for dry checks."""
    target_urls, assignment_terms = _search_terms_from_brief(brief)
    search = build_search_context(
        search_demand,
        target_urls=target_urls,
        assignment_terms=assignment_terms,
    )
    prompt = build_plan_prompt(
        brief=brief,
        findings=findings,
        analysis=analysis,
        search_context=search,
        locale=brief.locales[0] if brief.locales else "en",
    )
    return {
        "user": prompt,
        "finding_ids": [row["finding_id"] for row in _finding_rows(findings)],
        "reader": {
            "who": brief.reader.who,
            "place": brief.reader.place,
            "decision": brief.reader.decision,
        },
        "matched_search_opportunity_ids": search["matched_opportunity_ids"],
        "informing_opportunity_ids": search["informing_opportunity_ids"],
        "search_queries": search["queries"],
        "search_demand": search["summary"],
    }


def _require_nonblank_string(data: Mapping[str, Any], key: str, code: str) -> str:
    value = data.get(key)
    if type(value) is not str or not value.strip():
        raise PlanValidationError(code, f"{key} must be a non-empty string", (key,))
    return value.strip()


def _require_finding_list(
    value: Any, known: set[str], *, key: str, allow_empty: bool = True
) -> list[str]:
    if type(value) is not list:
        raise PlanValidationError("invalid_finding_ids", f"{key} must be a list", (key,))
    if not allow_empty and not value:
        raise PlanValidationError(
            "empty_finding_ids", f"{key} must name at least one finding", (key,)
        )
    result: list[str] = []
    for index, item in enumerate(value):
        if type(item) is not str or not item.strip():
            raise PlanValidationError(
                "invalid_finding_id", f"{key}[{index}] must be a finding id", (key,)
            )
        finding_id = item.strip()
        if finding_id not in known:
            raise PlanValidationError(
                "unknown_finding_id",
                f"{key} names unknown finding {finding_id!r}",
                (finding_id,),
            )
        if finding_id in result:
            raise PlanValidationError(
                "duplicate_finding_id",
                f"{key} repeats finding {finding_id!r}",
                (finding_id,),
            )
        result.append(finding_id)
    return result


def _place_tokens(place: Any) -> list[str]:
    """Significant place words a finding must name for the lead-section rule."""
    text = str(place or "").casefold()
    tokens = [
        token
        for token in re.findall(r"[^\W_]+", text)
        if len(token) >= 4 and token not in _PLACE_STOPWORDS
    ]
    return list(dict.fromkeys(tokens))


def _finding_mentions_place(row: Mapping[str, Any], tokens: Sequence[str]) -> bool:
    if not tokens:
        return False
    text = " ".join(
        [
            str(row.get("statement") or ""),
            str(row.get("what_changed") or ""),
            " ".join(str(item) for item in (row.get("affected_segments") or ())),
        ]
    ).casefold()
    return any(
        re.search(rf"(?<!\w){re.escape(token)}(?!\w)", text) for token in tokens
    )


def validate_plan(
    raw: Any,
    *,
    findings: Sequence[Any],
    min_words: int,
    max_words: int,
    conflicts: Sequence[str] = (),
    search_context: Mapping[str, Any] | None = None,
    reader: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly validate a plan response and attach deterministic annotations.

    Accepted plans have exact keys and account for every known finding either
    in a section or in excluded with a reason. A decline response is exactly
    ``{"decline": "<reason>"}``. Search demand never becomes plan evidence.
    """
    if isinstance(raw, str):
        try:
            data = json.loads(raw, object_pairs_hook=_no_duplicates)
        except PlanValidationError:
            raise
        except Exception as exc:
            raise PlanValidationError("malformed_json", str(exc)) from None
    else:
        data = raw
    if not isinstance(data, Mapping):
        raise PlanValidationError("invalid_plan", "plan must be a JSON object")
    if set(data) == {"decline"}:
        reason = data.get("decline")
        if type(reason) is not str or not reason.strip():
            raise PlanValidationError(
                "invalid_decline", "decline must be a non-empty reason", ("decline",)
            )
        return {
            "status": "declined",
            "declined": True,
            "decline_reason": reason.strip(),
            "thesis": "",
            "patterns": [],
            "sections": [],
            "excluded": [],
            "target_words": 0,
            "excluded_findings": [],
            **(
                {
                    "search_demand": search_context.get("summary"),
                    "matched_opportunity_ids": search_context.get(
                        "matched_opportunity_ids", []
                    ),
                    "informing_opportunity_ids": search_context.get(
                        "informing_opportunity_ids", []
                    ),
                    "matched_opportunities": search_context.get(
                        "matched_opportunities", []
                    ),
                }
                if isinstance(search_context, Mapping)
                else {}
            ),
        }
    actual = set(data)
    if actual != _PLAN_KEYS:
        missing = sorted(_PLAN_KEYS - actual)
        extra = sorted(actual - _PLAN_KEYS)
        raise PlanValidationError(
            "invalid_plan_keys",
            f"plan keys mismatch: missing={missing} extra={extra}",
            tuple(missing + extra),
        )
    rows = _finding_rows(findings)
    known = {row["finding_id"] for row in rows}
    thesis = _require_nonblank_string(data, "thesis", "invalid_thesis")

    patterns_raw = data.get("patterns")
    if type(patterns_raw) is not list:
        raise PlanValidationError("invalid_patterns", "patterns must be a list", ("patterns",))
    patterns: list[dict[str, Any]] = []
    for index, item in enumerate(patterns_raw):
        if not isinstance(item, Mapping) or set(item) != _PATTERN_KEYS:
            raise PlanValidationError(
                "invalid_pattern",
                f"patterns[{index}] must have exactly rule and finding_ids",
                (f"patterns[{index}]",),
            )
        rule = _require_nonblank_string(
            item, "rule", "invalid_pattern_rule"
        )
        finding_ids = _require_finding_list(
            item.get("finding_ids"),
            known,
            key=f"patterns[{index}].finding_ids",
            allow_empty=False,
        )
        patterns.append({"rule": rule, "finding_ids": finding_ids})

    sections_raw = data.get("sections")
    if type(sections_raw) is not list or not sections_raw:
        raise PlanValidationError(
            "invalid_sections", "sections must be a non-empty list", ("sections",)
        )
    sections: list[dict[str, Any]] = []
    included_order: list[str] = []
    included_set: set[str] = set()
    for index, item in enumerate(sections_raw):
        ref = f"sections[{index}]"
        if not isinstance(item, Mapping) or set(item) != _SECTION_KEYS:
            raise PlanValidationError(
                "invalid_section",
                f"{ref} must have exactly purpose, reader_decision, finding_ids, keep, illustrative_finding_id, word_budget",
                (ref,),
            )
        purpose = _require_nonblank_string(item, "purpose", "invalid_section_purpose")
        reader_decision = _require_nonblank_string(
            item, "reader_decision", "invalid_reader_decision"
        )
        keep = _require_nonblank_string(item, "keep", "invalid_section_keep")
        word_budget = item.get("word_budget")
        if type(word_budget) is not int or word_budget <= 0:
            raise PlanValidationError(
                "invalid_section_word_budget",
                f"{ref}.word_budget must be a positive integer",
                (f"{ref}.word_budget",),
            )
        finding_ids = _require_finding_list(
            item.get("finding_ids"),
            known,
            key=f"{ref}.finding_ids",
            allow_empty=True,
        )
        for finding_id in finding_ids:
            if finding_id not in included_set:
                included_set.add(finding_id)
                included_order.append(finding_id)
        illustrative = item.get("illustrative_finding_id")
        if illustrative is not None:
            if type(illustrative) is not str or not illustrative.strip():
                raise PlanValidationError(
                    "invalid_illustrative_finding",
                    f"{ref}.illustrative_finding_id must be null or a finding id",
                    (f"{ref}.illustrative_finding_id",),
                )
            illustrative = illustrative.strip()
            if illustrative not in known:
                raise PlanValidationError(
                    "unknown_finding_id",
                    f"{ref}.illustrative_finding_id names unknown finding {illustrative!r}",
                    (illustrative,),
                )
            if illustrative not in finding_ids:
                raise PlanValidationError(
                    "illustrative_finding_outside_section",
                    f"{ref}.illustrative_finding_id must be one of its finding_ids",
                    (f"{ref}.illustrative_finding_id",),
                )
        sections.append(
            {
                "purpose": purpose,
                "reader_decision": reader_decision,
                "finding_ids": finding_ids,
                "keep": keep,
                "illustrative_finding_id": illustrative,
                "word_budget": word_budget,
            }
        )

    excluded_raw = data.get("excluded")
    if type(excluded_raw) is not list:
        raise PlanValidationError("invalid_excluded", "excluded must be a list", ("excluded",))
    excluded: list[dict[str, str]] = []
    excluded_ids: set[str] = set()
    for index, item in enumerate(excluded_raw):
        ref = f"excluded[{index}]"
        if not isinstance(item, Mapping) or set(item) != _EXCLUDED_KEYS:
            raise PlanValidationError(
                "invalid_excluded_entry",
                f"{ref} must have exactly finding_id and reason",
                (ref,),
            )
        finding_id = item.get("finding_id")
        if type(finding_id) is not str or not finding_id.strip():
            raise PlanValidationError(
                "invalid_finding_id", f"{ref}.finding_id must be a finding id", (ref,)
            )
        finding_id = finding_id.strip()
        if finding_id not in known:
            raise PlanValidationError(
                "unknown_finding_id",
                f"{ref} names unknown finding {finding_id!r}",
                (finding_id,),
            )
        if finding_id in included_set:
            raise PlanValidationError(
                "finding_both_included_and_excluded",
                f"finding {finding_id!r} is both included and excluded",
                (finding_id,),
            )
        if finding_id in excluded_ids:
            raise PlanValidationError(
                "duplicate_excluded_finding",
                f"finding {finding_id!r} is excluded more than once",
                (finding_id,),
            )
        reason = _require_nonblank_string(item, "reason", "missing_exclusion_reason")
        excluded_ids.add(finding_id)
        excluded.append({"finding_id": finding_id, "reason": reason})

    missing_ids = sorted(known - included_set - excluded_ids)
    if missing_ids:
        raise PlanValidationError(
            "missing_finding",
            "every finding must be included or excluded with a reason: "
            + ", ".join(missing_ids),
            tuple(missing_ids),
        )
    if known and not included_set:
        raise PlanValidationError(
            "no_included_findings",
            "a plan with findings must include at least one finding or decline",
            ("sections",),
        )

    target_words = data.get("target_words")
    if type(target_words) is not int:
        raise PlanValidationError(
            "invalid_target_words", "target_words must be an integer", ("target_words",)
        )
    if not (min_words <= target_words <= max_words):
        raise PlanValidationError(
            "target_words_out_of_range",
            f"target_words {target_words} is outside policy [{min_words}, {max_words}]",
            ("target_words",),
        )

    total_budget = sum(section["word_budget"] for section in sections)
    if total_budget * 10 < target_words * 9 or total_budget * 10 > target_words * 11:
        raise PlanValidationError(
            "section_budget_mismatch",
            f"section word_budget totals {total_budget} words, outside 10% of "
            f"target_words {target_words}; make the budgets sum to target_words",
            ("sections", "target_words"),
        )

    place = (
        reader.get("place")
        if isinstance(reader, Mapping)
        else getattr(reader, "place", "")
    )
    place_tokens = _place_tokens(place)
    if place_tokens:
        place_ids = [
            row["finding_id"]
            for row in rows
            if row["finding_id"] in included_set
            and _finding_mentions_place(row, place_tokens)
        ]
        lead_ids = set(sections[0]["finding_ids"])
        if place_ids and not lead_ids.intersection(place_ids):
            raise PlanValidationError(
                "lead_section_not_place_relevant",
                "the first section must use the finding most relevant to the "
                f"reader's place ({str(place).strip()}); findings that concern "
                "it: " + ", ".join(place_ids),
                tuple(place_ids),
            )

    conflict_map = associate_conflicts(rows, conflicts)
    conflicts_record: list[dict[str, Any]] = []
    seen_conflicts: dict[str, dict[str, Any]] = {}
    for finding_id in included_order:
        for conflict in conflict_map.get(finding_id, ()):
            if conflict not in seen_conflicts:
                entry = {
                    "conflict": conflict,
                    "finding_ids": [],
                    "preserved": True,
                }
                seen_conflicts[conflict] = entry
                conflicts_record.append(entry)
            if finding_id not in seen_conflicts[conflict]["finding_ids"]:
                seen_conflicts[conflict]["finding_ids"].append(finding_id)
    normalized_sections = []
    for section in sections:
        entry = copy.deepcopy(section)
        entry["conflicts"] = [
            conflict
            for finding_id in section["finding_ids"]
            for conflict in conflict_map.get(finding_id, ())
        ]
        entry["conflicts"] = list(dict.fromkeys(entry["conflicts"]))
        normalized_sections.append(entry)
    normalized = {
        "status": "accepted",
        "declined": False,
        "decline_reason": "",
        "thesis": thesis,
        "patterns": patterns,
        "sections": normalized_sections,
        "excluded": excluded,
        "excluded_findings": [
            {
                "finding_id": item["finding_id"],
                "issue": "plan_excluded",
                "reason": item["reason"],
            }
            for item in excluded
        ],
        "target_words": target_words,
        "included_finding_ids": included_order,
        "excluded_finding_ids": [item["finding_id"] for item in excluded],
        "conflict_finding_ids": sorted(conflict_map),
        "conflicts": conflicts_record,
    }
    if isinstance(search_context, Mapping):
        normalized.update(
            {
                "search_demand": search_context.get("summary"),
                "matched_opportunity_ids": search_context.get(
                    "matched_opportunity_ids", []
                ),
                "informing_opportunity_ids": search_context.get(
                    "informing_opportunity_ids", []
                ),
                "search_queries": search_context.get("queries", []),
                "matched_opportunities": search_context.get(
                    "matched_opportunities", []
                ),
            }
        )
    return normalized


def required_points_from_plan(
    plan: Mapping[str, Any], findings: Sequence[Any]
) -> list[dict[str, Any]]:
    """Derive reviewer required points from included plan findings.

    Each point is the section's specific ``keep`` instruction rather than the
    full finding statement, and carries attribution requirements from the
    finding. Findings excluded by the plan have no required point and are
    recorded separately for evaluation.
    """
    if plan.get("status") == "declined":
        return []
    by_id = {row["finding_id"]: row for row in _finding_rows(findings)}
    order: list[str] = []
    keeps: dict[str, list[str]] = {}
    for section in plan.get("sections") or []:
        keep = str(section.get("keep") or "").strip()
        for finding_id in section.get("finding_ids") or []:
            if finding_id not in by_id:
                continue
            if finding_id not in keeps:
                order.append(finding_id)
                keeps[finding_id] = []
            if keep and keep not in keeps[finding_id]:
                keeps[finding_id].append(keep)
    points: list[dict[str, Any]] = []
    for finding_id in order:
        merged = keeps[finding_id]
        if not merged:
            continue
        point: dict[str, Any] = {
            "id": finding_id,
            "description": "; ".join(merged),
        }
        row = by_id[finding_id]
        if row["attribution_required"] is True:
            point["attribution_required"] = True
            point["attribution"] = row["attribution"]
        points.append(point)
    return claim_review._validate_required_points(points)


def fallback_plan(
    *,
    brief: Brief,
    findings: Sequence[Any],
    conflicts: Sequence[str] = (),
    search_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic accepted plan for resume/no-finding compatibility.

    Used only when no validated findings exist to plan from, or a stored
    artifact from before the plan stage is resumed. Real findings always go
    through the writer-family plan call.
    """
    rows = _finding_rows(findings)
    low = int(brief.policy.min_words)
    high = int(brief.policy.max_words)
    target = max(low, min(high, (low + high) // 2))
    count = len(rows) or 1
    share = max(1, target // count)
    budgets = [share] * count
    budgets[-1] = max(1, target - share * (count - 1))
    conflict_map = associate_conflicts(rows, conflicts)
    sections = []
    patterns = []
    for index, row in enumerate(rows):
        fid = row["finding_id"]
        sections.append(
            {
                "purpose": f"Present finding {fid}",
                "reader_decision": brief.reader.decision
                or "Decide what this finding changes for the reader",
                "finding_ids": [fid],
                "keep": row["statement"],
                "illustrative_finding_id": fid,
                "word_budget": budgets[index],
                "conflicts": list(conflict_map.get(fid, ())),
            }
        )
        patterns.append({"rule": row["what_changed"] or row["statement"], "finding_ids": [fid]})
    plan = {
        "status": "accepted",
        "declined": False,
        "decline_reason": "",
        "thesis": brief.topic.angle
        or brief.topic.question
        or "What the research establishes for this reader.",
        "patterns": patterns,
        "sections": sections,
        "excluded": [],
        "excluded_findings": [],
        "target_words": target,
        "included_finding_ids": [row["finding_id"] for row in rows],
        "excluded_finding_ids": [],
        "conflict_finding_ids": sorted(conflict_map),
        "conflicts": [
            {"conflict": conflict, "finding_ids": [
                fid for fid, values in conflict_map.items() if conflict in values
            ], "preserved": True}
            for conflict in dict.fromkeys(
                text for values in conflict_map.values() for text in values
            )
        ],
        "fallback": True,
    }
    if isinstance(search_context, Mapping):
        plan.update(
            {
                "search_demand": search_context.get("summary"),
                "matched_opportunity_ids": search_context.get(
                    "matched_opportunity_ids", []
                ),
                "informing_opportunity_ids": search_context.get(
                    "informing_opportunity_ids", []
                ),
                "search_queries": search_context.get("queries", []),
                "matched_opportunities": search_context.get(
                    "matched_opportunities", []
                ),
            }
        )
    return plan


def plan_search_context_from_brief(
    brief: Brief,
    search_demand: Any,
    *,
    target_urls: Sequence[str] = (),
    assignment_terms: Sequence[str] = (),
) -> dict[str, Any]:
    brief_urls, brief_terms = _search_terms_from_brief(brief)
    merged_urls = list(dict.fromkeys([*brief_urls, *[str(url) for url in target_urls if str(url).strip()]]))
    merged_terms = list(dict.fromkeys([*brief_terms, *[str(term) for term in assignment_terms if str(term).strip()]]))
    return build_search_context(
        search_demand,
        target_urls=merged_urls,
        assignment_terms=merged_terms,
    )
