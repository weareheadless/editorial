"""Optional search-demand context carried by the research companion.

Search demand arrives from the research pipeline (``search -> crawlseo ->
editorial``) inside the ``market-intelligence/1`` companion body as an optional
``searchDemand`` field. It is audience-demand context for choosing angle, title,
meta and the questions to answer. It is never evidence for a factual claim and
never adds required facts or sources.

If the field is absent, unavailable or not mapped, the record says so and the
pipeline continues without it. Malformed optional search demand is recorded as
an invalid/unavailable context rather than blocking commissioning.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

SEARCH_DEMAND_STATUSES = frozenset({"available", "unavailable", "not_mapped"})

# Words too generic to tie an opportunity to an assignment by topic. This is
# vocabulary of demand matching, not of any subject or vertical.
_TOPIC_STOPWORDS = frozenset(
    {
        "about", "after", "again", "against", "also", "among", "and", "another",
        "are", "around", "because", "been", "before", "being", "between", "both",
        "but", "can", "cannot", "could", "did", "does", "doing", "during", "each",
        "either", "every", "for", "from", "further", "had", "has", "have",
        "having", "her", "here", "his", "how", "into", "its", "just", "more",
        "most", "much", "must", "neither", "not", "only", "other", "our", "out",
        "over", "per", "same", "she", "should", "some", "such", "than", "that",
        "their", "them", "then", "there", "these", "they", "this", "those",
        "through", "too", "under", "until", "very", "was", "what", "what's",
        "whats", "when", "where", "which", "while", "who", "why", "will", "with",
        "within", "without", "would", "yet", "you", "your", "yours",
        "risks", "change", "changed", "changes", "facing", "practical",
        "decisions", "evidence", "support", "anything", "things", "page",
        "content", "update", "new", "existing", "topic", "topics",
    }
)


@dataclass(frozen=True)
class SearchOpportunity:
    """One validated CrawlSEO/search-demand opportunity row."""

    id: str
    title: str = ""
    summary: str = ""
    type: str = ""
    status: str = ""
    page_url: str = ""
    new_page: bool | None = None
    action: str = ""
    success_measure: str = ""
    decision_ready: bool | None = None
    queries: tuple[str, ...] = ()
    evidence: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Provider-facing opportunity shape, preserving usable demand fields."""
        result = copy.deepcopy(self.raw)
        result.update(
            {
                "id": self.id,
                "title": self.title,
                "summary": self.summary,
                "type": self.type,
                "status": self.status,
                "pageUrl": self.page_url,
                "newPage": self.new_page,
                "action": self.action,
                "successMeasure": self.success_measure,
                "decisionReady": self.decision_ready,
            }
        )
        if self.queries:
            result["queries"] = list(self.queries)
        if self.evidence:
            result["evidence"] = copy.deepcopy(self.evidence)
        return result

    def query_terms(self) -> list[str]:
        terms = list(self.queries)
        if self.evidence.get("query"):
            terms.append(str(self.evidence["query"]))
        raw_queries = self.raw.get("queries")
        if isinstance(raw_queries, list):
            terms.extend(str(item) for item in raw_queries if isinstance(item, str))
        for key in ("query", "keyword", "searchQuery"):
            if isinstance(self.raw.get(key), str):
                terms.append(self.raw[key])
        return list(dict.fromkeys(term.strip() for term in terms if term.strip()))


@dataclass(frozen=True)
class SearchDemand:
    """Parsed optional search demand; never contains claim evidence."""

    status: str = "absent"
    source: str = ""
    project_id: str = ""
    site_id: str = ""
    read_at: str = ""
    reason: str = ""
    truncated: bool = False
    opportunities: tuple[SearchOpportunity, ...] = ()
    problem: str = ""

    @property
    def available(self) -> bool:
        return self.status == "available"

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "source": self.source,
            "projectId": self.project_id,
            "siteId": self.site_id,
            "readAt": self.read_at,
            "reason": self.reason,
            "truncated": self.truncated,
            "opportunity_count": len(self.opportunities),
            **({"problem": self.problem} if self.problem else {}),
        }


@dataclass(frozen=True)
class SearchMatch:
    """Opportunities matched to this assignment page or topic."""

    matched: tuple[SearchOpportunity, ...] = ()
    reasons: dict[str, str] = field(default_factory=dict)

    @property
    def opportunity_ids(self) -> list[str]:
        return [item.id for item in self.matched]


def _blank(value: Any) -> bool:
    return not isinstance(value, str) or not value.strip()


def _optional_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _optional_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _valid_number(value: Any, *, integer: bool = False) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if integer:
        return isinstance(value, int) and value >= 0
    return (
        isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


def _parse_evidence(raw: Any) -> tuple[dict[str, Any], bool]:
    if raw is None:
        return {}, True
    if not isinstance(raw, Mapping):
        return {}, False
    evidence: dict[str, Any] = copy.deepcopy(dict(raw))
    if "query" in evidence and not isinstance(evidence["query"], str):
        return {}, False
    if not _valid_number(evidence.get("impressions"), integer=True):
        return {}, False
    if not _valid_number(evidence.get("clicks"), integer=True):
        return {}, False
    if not _valid_number(evidence.get("position")):
        return {}, False
    if not _valid_number(evidence.get("windowDays"), integer=True):
        return {}, False
    return evidence, True


def _parse_opportunity(raw: Any) -> SearchOpportunity | None:
    if not isinstance(raw, Mapping):
        return None
    opportunity_id = raw.get("id")
    if _blank(opportunity_id):
        return None
    for key in (
        "title",
        "summary",
        "type",
        "status",
        "pageUrl",
        "action",
        "successMeasure",
    ):
        if key in raw and raw[key] is not None and not isinstance(raw[key], str):
            return None
    queries: list[str] = []
    if "queries" in raw and raw["queries"] is not None:
        if not isinstance(raw["queries"], list) or any(
            not isinstance(item, str) for item in raw["queries"]
        ):
            return None
        queries = [item.strip() for item in raw["queries"] if item.strip()]
    for bool_key in ("newPage", "decisionReady"):
        if (
            bool_key in raw
            and raw[bool_key] is not None
            and not isinstance(raw[bool_key], bool)
        ):
            return None
    evidence, evidence_ok = _parse_evidence(raw.get("evidence"))
    if not evidence_ok:
        return None
    return SearchOpportunity(
        id=opportunity_id.strip(),
        title=_optional_str(raw.get("title")),
        summary=_optional_str(raw.get("summary")),
        type=_optional_str(raw.get("type")),
        status=_optional_str(raw.get("status")),
        page_url=_optional_str(raw.get("pageUrl")),
        new_page=_optional_bool(raw.get("newPage")),
        action=_optional_str(raw.get("action")),
        success_measure=_optional_str(raw.get("successMeasure")),
        decision_ready=_optional_bool(raw.get("decisionReady")),
        queries=tuple(queries),
        evidence=evidence,
        raw=copy.deepcopy(dict(raw)),
    )


def invalid_search_demand(problem: str = "invalid") -> SearchDemand:
    return SearchDemand(
        status="invalid",
        reason="invalid_search_demand",
        problem=problem,
    )


def parse_search_demand(raw: Any) -> SearchDemand:
    """Validate optional ``searchDemand`` without ever making it evidence.

    Absent or ``None`` is recorded as ``absent``; unavailable/not_mapped is
    recorded with its reason and no opportunities. Only an available record can
    carry opportunities. Any malformed field becomes ``invalid`` and callers
    continue without search demand.
    """
    if raw is None:
        return SearchDemand(status="absent", reason="not_provided")
    if not isinstance(raw, Mapping):
        return invalid_search_demand("search_demand_must_be_object")
    status = raw.get("status")
    if status not in SEARCH_DEMAND_STATUSES:
        return invalid_search_demand("invalid_status")
    source = raw.get("source")
    if source is not None and not isinstance(source, str):
        return invalid_search_demand("invalid_source")
    project_id = raw.get("projectId")
    if project_id is not None and not isinstance(project_id, str):
        return invalid_search_demand("invalid_project_id")
    site_id = raw.get("siteId")
    if site_id is not None and not isinstance(site_id, str):
        return invalid_search_demand("invalid_site_id")
    read_at = raw.get("readAt")
    if read_at is not None and not isinstance(read_at, str):
        return invalid_search_demand("invalid_read_at")
    reason = raw.get("reason")
    if reason is not None and not isinstance(reason, str):
        return invalid_search_demand("invalid_reason")
    truncated = raw.get("truncated", False)
    if not isinstance(truncated, bool):
        return invalid_search_demand("invalid_truncated")
    if status != "available":
        return SearchDemand(
            status=status,
            source=_optional_str(source),
            project_id=_optional_str(project_id),
            site_id=_optional_str(site_id),
            read_at=_optional_str(read_at),
            reason=_optional_str(reason),
            truncated=truncated,
            opportunities=(),
        )
    if _blank(source) or _blank(project_id) or _blank(site_id) or _blank(read_at):
        return invalid_search_demand("missing_available_fields")
    opportunities_raw = raw.get("opportunities")
    if not isinstance(opportunities_raw, list):
        return invalid_search_demand("invalid_opportunities")
    opportunities: list[SearchOpportunity] = []
    seen: set[str] = set()
    for item in opportunities_raw:
        parsed = _parse_opportunity(item)
        if parsed is None or parsed.id in seen:
            return invalid_search_demand("invalid_opportunity")
        seen.add(parsed.id)
        opportunities.append(parsed)
    return SearchDemand(
        status=status,
        source=_optional_str(source),
        project_id=_optional_str(project_id),
        site_id=_optional_str(site_id),
        read_at=_optional_str(read_at),
        reason=_optional_str(reason),
        truncated=truncated,
        opportunities=tuple(opportunities),
    )


def coerce_search_demand(value: Any) -> SearchDemand:
    if isinstance(value, SearchDemand):
        return value
    return parse_search_demand(value)


def _normalize_url(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    if not parsed.scheme or not parsed.netloc:
        return raw.rstrip("/").casefold()
    path = parsed.path.rstrip("/") or "/"
    return f"{parsed.scheme.casefold()}://{parsed.netloc.casefold()}{path}"


def _tokens(value: str) -> set[str]:
    tokens: set[str] = set()
    for token in re.findall(r"[^\W_]+", (value or "").casefold(), flags=re.UNICODE):
        if len(token) >= 3 and token not in _TOPIC_STOPWORDS:
            tokens.add(token)
    return tokens


def match_search_demand(
    demand: Any,
    *,
    target_urls: Sequence[str] = (),
    assignment_terms: Sequence[str] = (),
) -> SearchMatch:
    """Match available opportunities to the target/prior page or the topic.

    Exact target/prior-page URL equality wins; otherwise an opportunity matches
    when its title, summary, action or named query shares distinctive topic
    tokens with the assignment. Unmatched opportunities are not used.
    """
    parsed = coerce_search_demand(demand)
    if not parsed.available:
        return SearchMatch()
    target_set = {
        normalized
        for normalized in (_normalize_url(url) for url in target_urls)
        if normalized
    }
    assignment_tokens = _tokens(" ".join(str(term) for term in assignment_terms if term))
    matched: list[SearchOpportunity] = []
    reasons: dict[str, str] = {}
    for item in parsed.opportunities:
        page = _normalize_url(item.page_url)
        if page and page in target_set:
            matched.append(item)
            reasons[item.id] = "target_or_prior_page"
            continue
        opportunity_text = " ".join(
            [
                item.title,
                item.summary,
                item.type,
                item.action,
                " ".join(item.query_terms()),
            ]
        )
        overlap = assignment_tokens & _tokens(opportunity_text)
        query_text = " ".join(item.query_terms()).casefold()
        literal_query_match = any(
            term.strip().casefold() and term.strip().casefold() in query_text
            for term in assignment_terms
            if isinstance(term, str) and len(term.strip()) >= 4
        )
        if len(overlap) >= 2 or (overlap and literal_query_match):
            matched.append(item)
            reasons[item.id] = "topic_match"
    return SearchMatch(matched=tuple(matched), reasons=reasons)


__all__ = [
    "SEARCH_DEMAND_STATUSES",
    "SearchDemand",
    "SearchMatch",
    "SearchOpportunity",
    "coerce_search_demand",
    "invalid_search_demand",
    "match_search_demand",
    "parse_search_demand",
]
