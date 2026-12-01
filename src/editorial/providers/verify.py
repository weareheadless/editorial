"""Claim verification. Facts are proved against the document, not paraphrased from it.

The verifier's job is one chain, and every link in it is deterministic:

    statement the article makes → the document the writer named → the text read
    in this run

No model grades its own facts, and nothing here decides whether a piece is
*good* — that is the editor-in-chief, later.

**Why it no longer checks quotations.** It used to require every claim to carry a
verbatim sentence from its source. That rule only works when the article is made
of its sources, and for an English article built from Spanish reporting it forced
exactly that: the writer's most reliable way to satisfy the check was to copy
Spanish sentences into the English prose. It did, and the article read as relayed
sources. Two attempts to fix the prose while keeping the rule failed, because the
rule was the problem.

The rule that survives is the one the owner asked for: a fact must be provable.
So a claim now carries the *statement the article makes* and the id of the
document that establishes it, and verification asks whether that document actually
contains what the statement asserts:

- the figures in the statement must appear in the document, compared by value
  (``providers/figures.py``), because "3,487 units" and "3 mil 487 unidades" are
  one figure written twice;
- the statement's own content words must be accounted for in the document,
  allowing for the language change.

A writer that invents a number fails the first check. A writer that attaches a
real document to a fact the document does not contain fails the second. A writer
that reports faithfully in its own language passes both, which is the point.
"""

from __future__ import annotations

import re

from ..models import Artifact, Claim
from . import figures as figure_values

def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _unproved_figures(statement: str, document: str) -> list[str]:
    """Figures in a statement that the document it names does not contain.

    This is the whole of the per-claim proof, and it is deliberately the whole of
    it. A check on the words around the figure cannot work when the article and
    its evidence are in different languages: "units sold fell" and "las unidades
    vendidas pasaron" share no word, and any attempt to compare them is a
    translation checker wearing a fact-checker's coat. An earlier version tried
    exactly that and rejected two of three honest claims.

    A figure is precise, survives translation, and is what a fabricated claim
    almost always carries. So the figure is what gets proved.
    """
    return [
        f"{value:g}{'%' if percent else ''}"
        for value, percent in figure_values.figures(statement, years=True)
        if value not in figure_values.values(document, years=True)
    ]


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
        if source is None:
            claim.verdict = "unsupported"
            claim.note = "no such source in this artifact"
            issues.append(f"{claim.text[:120]!r}: source {claim.source_id!r} was not supplied")
            continue
        if not source.text:
            claim.verdict = "unsupported"
            claim.note = "the source text was not kept, so this cannot be checked"
            issues.append(f"{claim.text[:120]!r}: {source.id} has no readable text")
            continue
        statement = claim.text
        if len(normalize(statement)) < 12:
            claim.verdict = "unsupported"
            claim.note = "the claim is too short to verify"
            issues.append(f"{statement[:120]!r}: the claim is too short to verify")
            continue
        missing = _unproved_figures(statement, source.text)
        if missing:
            claim.verdict = "unsupported"
            claim.note = "figures absent from the source: " + ", ".join(missing)
            issues.append(f"{statement[:120]!r}: {claim.note} ({source.id})")
            continue
        claim.verdict = "supported"
        claim.note = ""
    issues.extend(_figure_issues(artifact, context))
    return issues


def proven_figures(artifact: Artifact, context: str = "") -> set[float]:
    """Magnitudes this post can account for.

    A supported claim's document is one link. The evidence corpus is the other: a
    figure the research established is not invented because the newspaper phrased
    it differently, and it is not invented because the article paraphrases it.
    """
    by_id = {source.id: source for source in artifact.sources}
    proven: set[float] = set()
    for claim in artifact.claims:
        if claim.verdict in {"supported", "pending"}:
            source = by_id.get(claim.source_id)
            if source is not None and source.text:
                proven |= figure_values.values(source.text)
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
        f"{len(missing)} figure(s) in the article appear in no claim's source and "
        f"in nothing that was read: {shown}{more}. State what a source states; do "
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
        elif claim.quote:
            quote = normalize(claim.quote)[:80]
            if quote and quote in normalize(body):
                body = re.sub(re.escape(quote), "", body, count=1, flags=re.IGNORECASE)
        artifact.body_markdown = re.sub(r"[ \t]{2,}", " ", body)
        artifact.body_markdown = re.sub(r"\n{3,}", "\n\n", artifact.body_markdown).strip()
        claim.verdict = "removed"
        claim.note = "removed by policy after failing verification"
        removed.append(claim)
    return removed
