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
short to be a claim. Deterministic verification does not grade meaning; a
quotation judge (``providers.judge``) may later check strictly the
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
    return [
        claim
        for claim in artifact.claims
        if claim.support == "unsupported" and claim.verdict != "removed"
    ]


def claim_identity(claim: Claim) -> tuple[str, str]:
    """The identity a guard compares across an omission pass."""
    return normalize(claim.text), claim.source_id


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Sentence spans inside one paragraph, trimming surrounding whitespace."""
    from .writer import _is_sentence_end

    closers = "\"'”’»)]}"
    spans: list[tuple[int, int]] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char not in ".!?…":
            index += 1
            continue
        if index + 1 < length and text[index + 1] in ".!?…":
            index += 1
            continue
        cursor = index + 1
        while cursor < length and text[cursor] in closers:
            cursor += 1
        if cursor < length and not text[cursor].isspace():
            index += 1
            continue
        if not _is_sentence_end(text, index):
            index += 1
            continue
        left, right = start, cursor
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if right > left:
            spans.append((left, right))
        start = cursor
        while start < length and text[start].isspace():
            start += 1
        index = start
    left, right = start, length
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    if right > left:
        spans.append((left, right))
    return spans


def _sentence_matches(sentence: str, target: str) -> bool:
    if sentence == target:
        return True
    if sentence.rstrip(".!?… ") == target.rstrip(".!?… "):
        return True
    # A markdown citation or link may follow the claim sentence in the body.
    if sentence.startswith(target + " "):
        rest = sentence[len(target) + 1 :].strip()
        return bool(
            rest
            and re.fullmatch(
                r"(?:\[[^\]]*\]\([^)]*\)|\[[^\]]*\])(?:[\s.,;:]*"
                r"(?:\[[^\]]*\]\([^)]*\)|\[[^\]]*\]))*[\s.,;:]*",
                rest,
            )
        )
    return False


def _remove_from_text(
    text: str, targets: list[str]
) -> tuple[str, dict[int, str], list[tuple[int, int]]]:
    spans = sentence_spans(text)
    matched: dict[int, str] = {}
    removals: list[tuple[int, int]] = []
    for start, end in spans:
        sentence = text[start:end]
        normalized = normalize(sentence)
        hit = False
        for index, target in enumerate(targets):
            if _sentence_matches(normalized, target):
                matched.setdefault(index, sentence.strip())
                hit = True
        if hit:
            removals.append((start, end))
    if not removals:
        return text, matched, []
    result = text
    for start, end in sorted(removals, reverse=True):
        result = result[:start] + result[end:]
    result = re.sub(r"[ \t]{2,}", " ", result)
    result = re.sub(r"[ \t]+([.,;:!?])", r"\1", result)
    result = result.strip()
    return result, matched, removals


def remove_claim_sentences(
    artifact: Artifact, claims: list[Claim]
) -> list[str] | None:
    """Deterministically remove claim sentences from the body.

    Returns one removed sentence per claim, or ``None`` without changing the
    artifact when any claim cannot be located as a whole sentence. A paragraph
    left empty is dropped. Removed claims stay on the artifact with verdict
    ``removed`` so the check has a record of what was omitted.
    """
    if not claims:
        return []
    targets = [normalize(claim.text) for claim in claims]
    if any(not target for target in targets):
        return None
    body = artifact.body_markdown or ""
    blocks = re.split(r"(?:\r?\n)[ \t]*(?:\r?\n)+", body)
    matched_by_target: dict[int, str] = {}
    prepared: list[tuple[str, bool]] = []
    for block in blocks:
        stripped = block.strip()
        if not stripped:
            continue
        if re.match(r"^#{1,6}\s", stripped) or stripped.startswith("<!--"):
            prepared.append((stripped, True))
            continue
        stripped, matched, removals = _remove_from_text(stripped, targets)
        for index, sentence in matched.items():
            matched_by_target.setdefault(index, sentence)
        if removals and not stripped:
            continue
        prepared.append((stripped, False))
    missing = [index for index in range(len(targets)) if index not in matched_by_target]
    if missing:
        # A claim that is not a whole sentence in the body cannot be cut safely.
        return None
    # Keep headings even when a paragraph was all that remained under them.
    artifact.body_markdown = "\n\n".join(
        text for text, _is_heading in prepared if text
    )
    document = artifact.document if isinstance(artifact.document, dict) else None
    section_lists = []
    if isinstance(document, dict):
        if isinstance(document.get("sections"), list):
            section_lists.append(document["sections"])
        inner = document.get("document")
        if isinstance(inner, dict) and isinstance(inner.get("sections"), list):
            section_lists.append(inner["sections"])
    for sections in section_lists:
        for section in sections:
            if not isinstance(section, dict):
                continue
            paragraphs = section.get("paragraphs")
            if not isinstance(paragraphs, list):
                continue
            kept: list[dict] = []
            for paragraph in paragraphs:
                if not isinstance(paragraph, dict):
                    kept.append(paragraph)
                    continue
                updated, _, removals = _remove_from_text(
                    str(paragraph.get("text") or ""), targets
                )
                if removals and not updated:
                    continue
                if removals:
                    paragraph = dict(paragraph)
                    paragraph["text"] = updated
                kept.append(paragraph)
            section["paragraphs"] = kept
    for claim in claims:
        claim.verdict = "removed"
        claim.note = "removed by the final omission pass after failing verification"
    return [matched_by_target[index] for index in range(len(targets))]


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
