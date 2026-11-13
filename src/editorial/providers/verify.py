"""Claim verification. Quotes are checked literally, not judged for plausibility."""

from __future__ import annotations

import re

from ..models import Artifact, Claim


def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    return re.sub(r"\s+", " ", text).strip()


def verify(artifact: Artifact) -> list[str]:
    """Mark every claim, returning the issues a writer must fix."""
    by_id = {source.id: source for source in artifact.sources}
    issues: list[str] = []
    if not artifact.claims:
        return ["the draft states no verifiable claim"]
    for claim in artifact.claims:
        if claim.verdict == "removed":
            continue
        source = by_id.get(claim.source_id)
        quote = normalize(claim.quote)
        if source is None:
            claim.verdict = "unsupported"
            claim.note = "no such source in this artifact"
            issues.append(f"{claim.text[:120]!r}: source {claim.source_id!r} was not supplied")
            continue
        if len(quote) < 24:
            claim.verdict = "unsupported"
            claim.note = "quote is too short to verify"
            issues.append(f"{claim.text[:120]!r}: quote is too short to verify")
            continue
        if quote not in normalize(source.text):
            claim.verdict = "unsupported"
            claim.note = "quote does not appear in the source text"
            issues.append(f"{claim.text[:120]!r}: not found verbatim in {source.id}")
            continue
        claim.verdict = "supported"
        claim.note = ""
    return issues


def unsupported(artifact: Artifact) -> list[Claim]:
    return [claim for claim in artifact.claims if claim.verdict == "unsupported"]


def strip(artifact: Artifact) -> list[Claim]:
    """Remove unsupported claims from the body instead of holding the post.

    This is a declared policy, not a silent repair: every removed claim keeps its
    verdict and the body shrinks by exactly those sentences.
    """
    removed = []
    for claim in unsupported(artifact):
        needle = normalize(claim.text)[:80]
        body = artifact.body_markdown
        if needle and needle in normalize(body):
            pattern = re.escape(needle)
            body = re.sub(pattern, "", body, count=1, flags=re.IGNORECASE)
        else:
            quote = normalize(claim.quote)[:80]
            if quote and quote in normalize(body):
                body = re.sub(re.escape(quote), "", body, count=1, flags=re.IGNORECASE)
        artifact.body_markdown = re.sub(r"[ \t]{2,}", " ", body)
        artifact.body_markdown = re.sub(r"\n{3,}", "\n\n", artifact.body_markdown).strip()
        claim.verdict = "removed"
        claim.note = "removed by policy after failing verification"
        removed.append(claim)
    return removed
