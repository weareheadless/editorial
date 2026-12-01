"""Claim verification. Quotes are checked literally, not judged for plausibility.

The verifier's job is the chain from a figure the reader sees back to a document
the service actually read:

    article figure → claim quotation → source text read in this run

Every link is deterministic. No model grades its own facts, and nothing here
decides whether a piece is *good* — that is the editor-in-chief, later.

Two checks, for one reason.

**A quotation must appear literally in its source.** Unchanged, and it stays the
foundation: a writer cannot publish a plausible sentence whose source never said
it. Whitespace and quote-mark normalisation only.

**A figure must come from somewhere this post read.** This is the link that was
missing. The 2026-W49 article carried 25 claims, every one of them verified
against its source, and a passage inserted into it asserting "prices collapsed by
62 percent" passed a full verification run without a single issue — because
``verify`` checked the quotations and never looked at the article. A verification
that does not read the article it is verifying is not a fact-check.

Figures are compared by *value* (see ``providers/figures.py``): "3,487 units" and
"3 mil 487 unidades" are one figure written twice, so an article written in
English from Spanish sources is not rejected for the crime of being in English.
A figure is proven when a claim's quotation carries it — that quotation having
already been matched literally to its source — or when it appears in the evidence
the post read, including the research context the caller supplied.
"""

from __future__ import annotations

import re

from ..models import Artifact, Claim
from . import figures as figure_values


def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    return re.sub(r"\s+", " ", text).strip()


def verify(artifact: Artifact, *, context: str = "") -> list[str]:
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
    issues.extend(_figure_issues(artifact, context))
    return issues


def proven_figures(artifact: Artifact, context: str = "") -> set[float]:
    """Magnitudes this post can account for, from either link of the chain.

    A supported claim's quotation is one link, and it has already been matched
    literally to a source. The evidence corpus is the other: a figure the
    research established is not invented because the newspaper phrased it
    differently, and it is not invented because the article paraphrases it.
    """
    proven: set[float] = set()
    for claim in artifact.claims:
        if claim.verdict in {"supported", "pending"}:
            proven |= figure_values.values(normalize(claim.quote))
    parts = [source.text for source in artifact.sources if source.text]
    if context.strip():
        parts.append(context)
    if parts:
        proven |= figure_values.values("\n\n".join(parts))
    return proven


def _figure_issues(artifact: Artifact, context: str) -> list[str]:
    """A number the article states that this post cannot account for."""
    body = artifact.body_markdown
    if not body.strip():
        return []
    proven = proven_figures(artifact, context)
    if not proven:
        # Nothing numeric was read, so there is nothing to compare against. A
        # second complaint here would only obscure the first one.
        return []
    missing: list[tuple[float, bool]] = []
    seen: set[tuple[float, bool]] = set()
    for figure in figure_values.figures(normalize(body)):
        if figure[0] in proven or figure in seen:
            continue
        seen.add(figure)
        missing.append(figure)
    if not missing:
        return []
    shown = ", ".join(
        f"{value:g}{'%' if percent else ''}" for value, percent in missing[:6]
    )
    more = f" and {len(missing) - 6} more" if len(missing) > 6 else ""
    return [
        f"{len(missing)} figure(s) in the article appear in no quotation and in "
        f"nothing that was read: {shown}{more}. State what a source states; do "
        "not derive a figure from one."
    ]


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
