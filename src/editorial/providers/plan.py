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
