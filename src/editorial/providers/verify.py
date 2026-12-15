"""Claim verification: two questions, kept apart.

It used to ask one question — "does this document contain these numbers?" — and
report the answer as *supported*. That was neither quotation checking nor
semantic support, and the audit broke it with a genuine quotation that does not
state the linked claim: the quote was in the source, so the claim was "proved".

So a claim is now assessed twice:

    quotation authenticity   is the passage the writer supplied really in the
                             document it cites, read in this run?
    semantic support         does that document state the sentence?

Authenticity is deterministic and cheap: normalise whitespace, look for the
passage, allow a quotation to stop at the sentence where the reader's paragraph
did. Support is deterministic and deliberately modest: ``supported`` only when
the statement itself appears in the document. A number is a necessary check, not
a proof of meaning — "15 percent" in a page about units is not a page about
prices — so matching figures leave a claim ``unassessed``, never ``supported``.
That is also the honest verdict for an English sentence written from Spanish
reporting: the figures can be checked across languages, the meaning cannot.

An assertion is ``unsupported`` only when the check can say so: the document is
missing or unreadable, the figures it states are absent from the document, the
quotation the writer supplied is not in the document at all, the claim carries
no quotation and is not itself verbatim in the document, or the claim is too
short to be a claim. Deterministic verification does not grade meaning; an
independent judge (``providers.judge``) may later check strictly the
unassessed claims that carry an authentic quotation. No model grades its own
facts.

What this does not do is judge style, length, shape or topic. Those are advisory
and live where they always lived: the writer's instruction and the caller's
review.
"""

from __future__ import annotations

import re

from ..models import Artifact, Claim
from . import figures as figure_values

# From the contract: a quotation shorter than this is not evidence. It is also
# too short to be *disproved* as a quotation, so a short passage is recorded as
# unusable rather than as a fabrication.
MIN_QUOTE = 24


def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def quotation_status(quote: str, document: str) -> str:
    """Where the supplied passage is, relative to the document it cites.

    ``none``     nothing was supplied. Accepted only when the claim sentence is
                 itself literally in the document; otherwise it is unsupported.
    ``verbatim`` the passage is in the document (optionally stopping at the last
                 complete sentence, because a reader stores a page in paragraphs).
    ``absent``   the passage is not in the document, or is too short to be
                 evidence. A writer that supplies a fabricated quotation is not
                 supported by it.
    """
    passage = normalize(quote)
    if not passage:
        return "none"
    if len(passage) < MIN_QUOTE:
        return "absent"
    text = normalize(document)
    if passage in text:
        return "verbatim"
    cut = max(passage.rfind("."), passage.rfind("?"), passage.rfind("!"))
    if cut >= MIN_QUOTE and passage[: cut + 1] in text:
        return "verbatim"
    return "absent"


def _unproved_figures(statement: str, document: str) -> list[str]:
    """Figures in a statement that the document it names does not contain.

    A figure is precise, survives translation, and is what a fabricated claim
    almost always carries. So the figure is what gets checked across languages.
    It is a necessary condition, never a sufficient one.
    """
    return [
        f"{value:g}{'%' if percent else ''}"
        for value, percent in figure_values.figures(statement, years=True)
        if value not in figure_values.values(document, years=True)
    ]


def assess(claim: Claim, document: str) -> tuple[str, str, str]:
    """Return ``(quote_status, support, note)`` for one claim."""
    status = quotation_status(claim.quote, document)
    statement = normalize(claim.text)
    if len(statement) < 12:
        return status, "unsupported", "the claim is too short to verify"
    text = normalize(document)
    if status == "none" and statement not in text:
        return (
            status,
            "unsupported",
            "no quotation supplied; quote the passage that states this",
        )
    missing = _unproved_figures(claim.text, document)
    if missing:
        return status, "unsupported", "figures absent from the source: " + ", ".join(missing)
    if claim.quote and status == "absent":
        return (
            status,
            "unsupported",
            "the quotation supplied is not in the document it cites, so it cannot "
            "establish this claim",
        )
    if statement in text:
        return status, "supported", ""
    if status == "verbatim":
        return (
            status,
            "unassessed",
            "the quotation is authentic, but the document does not state this "
            "sentence in words this check can match (a paraphrase or a translation)",
        )
    return (
        status,
        "unassessed",
        "the figures this claim states are in the document, but the sentence is not; "
        "matching numbers are not proof of meaning",
    )


def verify(artifact: Artifact, *, context: str = "") -> list[str]:
    """Mark every claim, returning the issues that make the draft unsupported.

    ``unassessed`` claims are not issues. They are gaps: recorded per assertion
    and carried to the caller as needs-input, so an incomplete result stays
    visibly incomplete instead of being called a verified success or thrown away.
    """
    by_id = {source.id: source for source in artifact.sources}
    issues: list[str] = []
    if not artifact.claims:
        return ["the draft states no verifiable claim"]
    for claim in artifact.claims:
        if claim.verdict == "removed":
            continue
        source = by_id.get(claim.source_id)
        if source is None:
            claim.quote_status = "none"
            claim.support = "unsupported"
            claim.verdict = "unsupported"
            claim.note = "no such source in this artifact"
            issues.append(f"{claim.text[:120]!r}: source {claim.source_id!r} was not supplied")
            continue
        if not source.text:
            claim.quote_status = "none"
            claim.support = "unsupported"
            claim.verdict = "unsupported"
            claim.note = "the source text was not kept, so this cannot be checked"
            issues.append(f"{claim.text[:120]!r}: {source.id} has no readable text")
            continue
        status, support, note = assess(claim, source.text)
        claim.quote_status = status
        claim.support = support
        claim.verdict = support
        claim.note = note
        if support == "unsupported":
            issues.append(f"{claim.text[:120]!r}: {note} ({source.id})")
    issues.extend(_figure_issues(artifact, context))
    return issues


def gaps(artifact: Artifact) -> list[dict[str, str]]:
    """Assertions the check could not establish, as specific needs-input.

    This is what turns "verified" into something a reader can act on: the exact
    sentence, the document it cites, and what was and was not checked.
    """
    return [
        {
            "locale": artifact.locale,
            "assertion": claim.text[:300],
            "source_id": claim.source_id,
            "quote_status": claim.quote_status,
            "why": claim.note,
        }
        for claim in artifact.claims
        if claim.support == "unassessed" and claim.verdict != "removed"
    ]


def proven_figures(artifact: Artifact, context: str = "") -> set[float]:
    """Magnitudes this post can account for.

    A supported claim's document is one link. The evidence corpus is the other: a
    figure the research established is not invented because the newspaper phrased
    it differently, and it is not invented because the article paraphrases it.
    """
    by_id = {source.id: source for source in artifact.sources}
    proven: set[float] = set()
    for claim in artifact.claims:
        if claim.verdict in {"supported", "pending", "unassessed"}:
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
    return [claim for claim in artifact.claims if claim.support == "unsupported"]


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
