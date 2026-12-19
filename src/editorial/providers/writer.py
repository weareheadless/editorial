"""Writers. A writer may draft, but it may never claim a source it did not read."""

from __future__ import annotations

import copy
import json
import re
import time
from typing import Any, Mapping, Protocol, Sequence

import httpx

from ..deliverables import MODES, Mode, document_for, mode as deliverable_mode
from ..models import (
    PASSAGE_CHAR_LIMIT,
    PASSAGE_COUNT_LIMIT,
    PASSAGE_TOTAL_CHAR_LIMIT,
    Artifact,
    Brief,
    Claim,
    SocialArtifact,
    SocialFact,
    Source,
    slugify,
)
from ..prompts import Prompts
from ..social import _shape_issues
from . import llm
from .verify import normalize
from .voice import Voice

# The reasons a piece may be refused. `accepted` is not one: a decision to run
# is not a reason to stop. `evidence_insufficient` is the only one that another
# research pass could change; the rest are judgements about the piece itself.
REFUSAL_REASONS = frozenset(
    {
        "out_of_beat",
        "unsupported_by_business",
        "no_distinct_value",
        "no_thesis",
        "evidence_insufficient",
    }
)


# One full article or correction, JSON and reasoning tokens included (reasoning
# tokens count toward max_tokens); an uncapped request makes a metered provider
# reserve its entire context window and 402.
WRITER_MAX_TOKENS = 24000
# Per-provider timeout for a full article; a slow reasoning model may run for
# many minutes, so give it 30 minutes to answer.
DEFAULT_TIMEOUT_SECONDS = 1800.0


class WriterError(RuntimeError):
    pass


class WriterHold(WriterError):
    """The evidence could not support a piece. An editorial outcome."""


class Writer(Protocol):
    """One job: turn research into a piece, and name the source of every fact.

    There used to be three more methods here — a commission that judged the topic
    before any research existed, a review that could send a finished draft back,
    and a verdict that could refuse it after that. Between them a single article
    cost up to five model calls and faced four separate opinions, and none of
    them made an article better: the input did. They are gone.
    """

    name: str

    def plan(
        self,
        *,
        brief: Brief,
        voice: Voice,
        locale: str,
        findings: list[Any] | tuple[Any, ...] = (),
        analysis: Any = None,
        search_demand: Any = None,
        target_urls: Sequence[str] = (),
        assignment_terms: Sequence[str] = (),
        repair: Any = None,
    ) -> dict[str, Any]: ...

    def write(
        self,
        *,
        brief: Brief,
        voice: Voice,
        locale: str,
        sources: list[Source],
        previous: Artifact | None = None,
        issues: list[str] | None = None,
        omit_sentences: list[str] | None = None,
    ) -> Artifact: ...


def _system_prompt(voice: Voice, locale: str) -> str:
    """Who is writing, and for whom. Nothing about how.

    Every sentence in this function used to be a rule: never paraphrase a quote,
    keep the source's language inside quotation marks, never use the third person,
    never state a fact no quote supports, write in the reader's locale. Four of
    those five existed to resolve a conflict the pipeline itself had created by
    demanding verbatim quotations. The writer does not need to be told how to
    handle a quotation it was never asked to produce.

    What is left is the voice — the site's own words, its banned phrases, who it
    is speaking to — because that is context, and the writer cannot invent it.
    """
    banned = ("\nAvoid: " + "; ".join(voice.banned)) if voice.banned else ""
    identity = voice.identity or (
        f"You are {voice.name}, writing for its reader."
    )
    sample = ""
    if voice.sample:
        sample = (
            "\n\nThis is the site's own published writing. It is here so you can hear "
            "how the site sounds; it is not a source of facts:\n"
            f"<sample>\n{voice.sample[:2400]}\n</sample>"
        )
    return (
        f"{identity}\nYou write for {voice.name}.\n"
        f"{voice.for_locale(locale)}{banned}{sample}\n\n"
        f"Write in {locale}. Return only the JSON object requested."
    )


def _passage_body(source: Source, *, fallback_budget: int) -> str:
    """Whole retained passages for the writer, never a sliced support quote.

    Direct sources without passages keep their historical bounded fallback
    text. A manifest source carries its exact retained passages (which already
    include every kept finding's support quotes whole), so joining them must
    not trim them; an over-limit passage or aggregate fails closed.
    """
    if not source.passages:
        return source.text[:fallback_budget]
    for passage in source.passages:
        if len(passage) > PASSAGE_CHAR_LIMIT:
            raise WriterError(
                f"passage_overflow: source {source.id} passage exceeds "
                f"{PASSAGE_CHAR_LIMIT} code points"
            )
    return "\n\n".join(source.passages)


def _check_source_total(total: int, count: int) -> None:
    if count > PASSAGE_COUNT_LIMIT:
        raise WriterError(
            f"passages_total_overflow: source passages exceed "
            f"{PASSAGE_COUNT_LIMIT} entries"
        )
    if total > PASSAGE_TOTAL_CHAR_LIMIT:
        raise WriterError(
            f"passages_total_overflow: source passages exceed "
            f"{PASSAGE_TOTAL_CHAR_LIMIT} code points"
        )


def _sources_prompt(
    sources: list[Source], budget: int = PASSAGE_CHAR_LIMIT
) -> str:
    """The source texts themselves, for a writer that is going to read them.

    A writer given 28 pre-extracted sentences writes around 28 sentences: the
    article becomes a transcript with commentary, which is what 2026-W49 was. A
    writer given the documents writes from them, and says what they establish in
    its own language, quoting where a source's own words earn the place.

    Each source is trimmed to the passages the reader ranked as relevant rather
    than to its first N characters, so a long newspaper page does not spend its
    budget on navigation and a cookie banner. Retained passages are never
    sliced; exceeding the finite total bound raises instead.
    """
    parts: list[str] = []
    total = 0
    count = 0
    for source in sources:
        if not source.text:
            continue
        body = _passage_body(source, fallback_budget=budget)
        total += len(body)
        count += len(source.passages) if source.passages else 1
        _check_source_total(total, count)
        parts.append(
            f"<source id=\"{source.id}\" url=\"{source.url}\" "
            f"title=\"{source.title}\" published=\"{source.published_at}\">\n"
            f"{body}\n</source>"
        )
    return "\n\n".join(parts)


# What each shape actually asks of a writer. Shape is a commissioning decision
# about this subject, so this is keyed by the plan rather than declared once by
# the caller: `format: "article"` used to select the how-to instruction for every
# tenant in the fleet, which is why a local studio's piece arrived as eleven
# identical "Step N" sections.
def _assignment(brief: Brief) -> list[str]:
    """The commission and the reader: what the piece is about, and for whom.

    Shared by the article prompt and the guide prompt so the two cannot drift
    into two accounts of the same assignment.
    """
    business = brief.business
    parts = [f"Write the piece. {brief.topic.question}".strip()]
    if brief.topic.angle:
        parts.append(brief.topic.angle)
    if brief.reader.who:
        parts.append(f"The reader is {brief.reader.who}.")
    if brief.reader.place:
        parts.append(f"The reader is in {brief.reader.place}.")
    if brief.reader.decision:
        parts.append(f"The decision this piece informs: {brief.reader.decision}.")
    if business.audience:
        parts.append(f"It is for {business.audience}.")
    if business.location:
        parts.append(f"The site is in {business.location}.")
    if brief.topic.notes:
        parts.append(brief.topic.notes)
    if brief.requirements.action:
        parts.append(brief.requirements.action)
    collection = brief.destination.collection
    if collection is not None and collection.slots:
        # The destination's own slot list, stated once, in the place the writer
        # reads. This is the same contract the field list is closed against, so a
        # writer cannot be told one set of slots and judged by another.
        named = ", ".join(
            f"{slot.slot} ({slot.type}) {'required' if slot.required else 'optional'}"
            if slot.type
            else f"{slot.slot} ({'required' if slot.required else 'optional'})"
            for slot in collection.slots
        )
        where = collection.id or "the destination collection"
        revision = f", revision {collection.revision}" if collection.revision else ""
        parts.append(
            f"This entry is one item of {where}{revision}. Fill these fields, one "
            f"value each, and name no other slot: {named}."
        )
    if brief.requirements.why_now:
        parts.append(f"Why now: {brief.requirements.why_now}")
    if brief.requirements.must_link:
        parts.append(
            "These are the only internal pages that exist on the site; link them "
            "by path if you link them at all, and never invent one: "
            + ", ".join(brief.requirements.must_link)
        )
    if brief.evidence.context.strip():
        parts.append(
            "What the research found, in the words of the analyst who did it:\n\n"
            + brief.evidence.context.strip()[:8000]
        )
    return parts


def _correction_block(issues: list[str]) -> str:
    if any(str(issue).startswith("Length correction:") for issue in issues):
        return (
            "The review rejected these. Apply each correction instruction below, "
            "changing only what it requires for the target length and the flagged "
            "sentences, and do not add new facts:\n- "
            + "\n- ".join(issues)
        )
    return (
        "The fact check rejected these. Change only the flagged sentences and "
        "the minimum around them needed for flow; keep all other text as-is, "
        "and do not add new facts. Allowed fixes: correct to evidence, add "
        "attribution, narrow to source, delete:\n- "
        + "\n- ".join(issues)
    )


def _write_prompt(
    *,
    brief: Brief,
    locale: str,
    sources: list[Source],
    previous: Artifact | None = None,
    issues: list[str] | None = None,
    instructions: str | None = None,
) -> str:
    """What the writer is told.

    Almost nothing on purpose. The pipeline's job is to put the research in front
    of the writer and get a piece back; every instruction added here is a decision
    taken away from the person doing the writing. Two earlier versions of this
    function are the evidence. One handed over sixteen to twenty-eight sentences
    copied out of the sources and said every factual sentence must be one of
    them, which made an English article about Spanish reporting impossible. The
    next removed the sentences but still demanded the source sentence behind each
    fact, so the writer spent its effort hunting Spanish sentences and putting
    them in the English prose.

    What remains is the assignment and the material: what the piece is about, who
    reads it, how it sounds, the research's own reading, the documents, and the
    one mechanical requirement — name the document for each fact, because that is
    how the facts get checked. Nothing here says how to structure the argument,
    how long a section should be, whether to quote, or what shape the piece takes.
    """
    parts = _assignment(brief)
    if previous is not None and issues:
        parts.append(_correction_block(issues))
    if previous is not None:
        previous_document = {
            "title": previous.title,
            "dek": previous.dek,
            "slug": previous.slug,
            "body_markdown": previous.body_markdown,
            "excerpt": previous.excerpt,
            "meta_title": previous.meta_title,
            "meta_description": previous.meta_description,
            "tags": list(previous.tags),
            "category": previous.category,
            "quote_pull": previous.quote_pull,
            "claims": [
                {
                    "text": claim.text,
                    "quote": claim.quote,
                    "source_id": claim.source_id,
                }
                for claim in previous.claims
                if claim.verdict != "removed"
            ],
        }
        parts.append(
            "Your previous document:\n"
            + json.dumps(previous_document, ensure_ascii=False)[:30000]
        )

    catalogue = []
    total = 0
    count = 0
    for source in sources:
        if not source.text:
            continue
        body = _passage_body(source, fallback_budget=PASSAGE_CHAR_LIMIT)
        total += len(body)
        count += len(source.passages) if source.passages else 1
        _check_source_total(total, count)
        catalogue.append(
            f"<source id=\"{source.id}\" url=\"{source.url}\" "
            f"title=\"{source.title}\" published=\"{source.published_at}\">\n"
            f"{body}\n</source>"
        )
    parts.append("The reporting:\n\n" + "\n\n".join(catalogue))
    parts.append(
        instructions
        if instructions is not None
        else Prompts().render("writer.article", locale=locale)
    )
    return "\n\n".join(parts)


OMISSION_INSTRUCTION = (
    "OMISSION ONLY. Return the same article with exactly these sentences "
    "removed, no other change, and no new claims. Do not rewrite, add or alter "
    "any other sentence. Remove the claims for these sentences as well and "
    "leave every other field unchanged."
)


def _omission_prompt(
    *,
    brief: Brief,
    previous: Artifact,
    sentences: list[str],
) -> str:
    parts = _assignment(brief)
    payload = {
        "title": previous.title,
        "dek": previous.dek,
        "slug": previous.slug,
        "excerpt": previous.excerpt,
        "meta_title": previous.meta_title,
        "meta_description": previous.meta_description,
        "body_markdown": previous.body_markdown[:14000],
        "claims": [
            {"text": claim.text, "quote": claim.quote, "source_id": claim.source_id}
            for claim in previous.claims
            if claim.verdict != "removed"
        ],
    }
    parts.append(
        "Your previous draft:\n" + json.dumps(payload, ensure_ascii=False)[:18000]
    )
    parts.append(
        OMISSION_INSTRUCTION
        + "\n- "
        + "\n- ".join(sentence[:500] for sentence in sentences[:20])
    )
    return "\n\n".join(parts)


def _passage_catalogue(sources: list[Source]) -> str:
    """The reporting as the model reads it: a source, and the passages in it.

    The passage id is what a mode cites back (a guide paragraph, a newsletter
    item, a fact on a social cover). A source that kept no passage is offered as
    one, so a mode can still cite the document by its id.
    """
    catalogue = []
    total = 0
    count = 0
    for source in sources:
        if not source.text:
            continue
        blocks = []
        passages = source.passages or [source.text[:PASSAGE_CHAR_LIMIT]]
        for position, passage in enumerate(passages):
            if len(passage) > PASSAGE_CHAR_LIMIT:
                raise WriterError(
                    f"passage_overflow: source {source.id} passage exceeds "
                    f"{PASSAGE_CHAR_LIMIT} code points"
                )
            total += len(passage)
            count += 1
            _check_source_total(total, count)
            passage_id = (
                source.passage_ids[position]
                if position < len(source.passage_ids or [])
                else ""
            )
            opened = (
                f"<passage id=\"{passage_id}\">" if passage_id else "<passage>"
            )
            blocks.append(f"{opened}{passage}</passage>")
        catalogue.append(
            f"<source id=\"{source.id}\" url=\"{source.url}\" "
            f"title=\"{source.title}\" published=\"{source.published_at}\">\n"
            + "\n".join(blocks)
            + "\n</source>"
        )
    return "\n\n".join(catalogue)


def _copy_prompt(
    *,
    brief: Brief,
    locale: str,
    sources: list[Source],
    previous: Artifact | None = None,
    issues: list[str] | None = None,
    instructions: str,
) -> str:
    """The prompt for a mode that is not a page: a caption, an edition, fields.

    It is the article's assignment and the same reporting; what changes is the
    instruction block the caller passes, which asks for that mode's JSON. A
    correction round gets the previous document back, because a rewrite of a
    one-hundred-word caption cannot work from the fact check alone.
    """
    parts = _assignment(brief)
    if previous is not None and issues:
        parts.append(_correction_block(issues))
    if previous is not None:
        where = previous.document or previous.body_markdown or previous.excerpt
        parts.append(
            "Your previous document:\n"
            + json.dumps(where, ensure_ascii=False)[:30000]
        )
    parts.append("The reporting, passage by passage:\n\n" + _passage_catalogue(sources))
    parts.append(instructions)
    return "\n\n".join(parts)


def _social_prompt(
    *,
    brief: Brief,
    locale: str,
    sources: list[Source],
    previous: Artifact | None = None,
    issues: list[str] | None = None,
    instructions: str | None = None,
) -> str:
    """A social post: the assignment, the reporting, and the surface it lands on.

    The same scaffolding as ``_copy_prompt``, because a caption is a copy mode
    and not a second pipeline. The one thing the assignment does not carry is
    which channel renders the strings — Facebook and Instagram differ in how a
    caption is read — so that is named here as context, not as a rule.
    """
    parts = _assignment(brief)
    parts.append(f"Channel: {brief.social.channel}")
    if previous is not None and issues:
        parts.append(_correction_block(issues))
    if previous is not None:
        where = previous.document or previous.body_markdown or previous.excerpt
        parts.append(
            "Your previous document:\n"
            + json.dumps(where, ensure_ascii=False)[:30000]
        )
    parts.append("The reporting, passage by passage:\n\n" + _passage_catalogue(sources))
    parts.append(
        instructions
        if instructions is not None
        else Prompts().render("writer.social", locale=locale)
    )
    return "\n\n".join(parts)


def _guide_prompt(
    *,
    brief: Brief,
    locale: str,
    sources: list[Source],
    previous: Artifact | None = None,
    issues: list[str] | None = None,
    instructions: str | None = None,
) -> str:
    """The guide's own instruction, and the passage ids a paragraph may name.

    A guide is structure the destination renders, so the writer is asked for the
    sections it would have written anyway, each paragraph carrying the passages
    it rests on. Nothing about how to write them is added here: the assignment is
    the same one the article prompt carries, and the only new sentences are the
    document's shape and where a passage id comes from.
    """
    parts = _assignment(brief)
    if previous is not None and issues:
        parts.append(_correction_block(issues))
    if previous is not None:
        where = (previous.document or {}).get("sections") or previous.body_markdown
        parts.append(
            "Your previous document:\n"
            + json.dumps(where, ensure_ascii=False)[:30000]
        )

    parts.append("The reporting, passage by passage:\n\n" + _passage_catalogue(sources))
    parts.append(
        instructions
        if instructions is not None
        else Prompts().render("writer.guide", locale=locale)
    )
    return "\n\n".join(parts)


def _raw_response_content(response: Any, parsed: Any = None) -> str:
    """Exact model message content when available, else the parsed object."""
    if isinstance(response, Mapping):
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, Mapping):
                message = first.get("message")
                if isinstance(message, Mapping):
                    content = message.get("content")
                    if isinstance(content, str):
                        return content
    if parsed is not None:
        try:
            return json.dumps(parsed, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            return str(parsed)
    return ""


def _json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise WriterError("writer returned no JSON object")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise WriterError(f"writer returned unreadable JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise WriterError("writer returned a non-object")
    return data


# Abbreviations whose full stop is not the end of a sentence. A title is
# always an abbreviation; the others are only one when a word still follows,
# because "etc." may legitimately close a sentence.
_TITLES = frozenset(
    {"sr", "sra", "srta", "dr", "dra", "prof", "lic", "ud", "uds", "vds", "excmo", "ilmo", "dña", "dna"}
)
_ABBREVIATIONS = frozenset(
    {
        "etc", "ej", "p", "núm", "num", "art", "aprox", "pág", "pag", "cap", "tel", "av",
        "ltda", "sa", "sl", "cia", "ee", "uu", "s", "l", "c", "a", "d",
    }
)
# A standfirst may not stop on a word that is still asking for one.
_CONJUNCTIONS = frozenset(
    {
        "and", "or", "but", "nor", "yet", "so", "because", "although", "though", "while",
        "whereas", "y", "e", "o", "u", "pero", "sino", "aunque", "porque", "mientras", "que", "ni",
    }
)
_CLOSERS = "\"'”’»)]}"


def _is_abbreviation_dot(text: str, index: int) -> bool:
    """Is the full stop at `index` part of an abbreviation rather than a sentence end?

    The published defect was a cut that left "... EE." in front of "UU.": a
    fragment ending in a dot that was never a full stop. Only the shapes that
    actually occur are recognised — a single-letter initial, a title, an
    all-capitals acronym followed by another capitalised word, and a short
    lower-case abbreviation followed by a lower-case word. Anything else is
    treated as a real full stop; when the shape is ambiguous the caller falls
    back to a word boundary, so a wrong guess loses a sentence end, never adds
    one.
    """
    before = text[:index]
    match = re.search(r"([^\W\d_]+)$", before, re.UNICODE)
    token = match.group(1) if match else ""
    if not token:
        return False
    following = text[index + 1 :].lstrip()[:1]
    if not following:
        return False
    lower = token.lower()
    if len(token) == 1 and following.isalnum():
        return True
    if lower in _TITLES:
        return True
    if token.isupper() and len(token) <= 4 and following.isupper():
        return True
    return lower in _ABBREVIATIONS and (following.islower() or following.isdigit())


def _abbreviation_is_incomplete(text: str, index: int) -> bool:
    """Is the full stop at `index` in the middle of a written abbreviation?

    "EE." in "EE. UU." is; "UU." is not, because the abbreviation is already
    whole. This is the narrower question the word-boundary fallback asks: only
    an unfinished abbreviation must be stepped back over.
    """
    before = text[:index]
    match = re.search(r"([^\W\d_]+)$", before, re.UNICODE)
    token = match.group(1) if match else ""
    if not token:
        return False
    following = text[index + 1 :].lstrip()[:1]
    if not following:
        return False
    if len(token) == 1:
        return following.isalnum()
    return token.isupper() and len(token) <= 4 and following.isupper()


def _is_sentence_end(text: str, index: int) -> bool:
    """A terminal mark that actually closes a sentence.

    `¿` and `¡` open one; only `?`, `!`, `…` and a full stop close it. A run of
    marks (`?!`, `...`) ends on its last mark, and a dot inside a number, a
    domain or an abbreviation is not an end at all.
    """
    char = text[index]
    if char == "…":
        return True
    if char in "!?":
        following = text[index + 1 : index + 2]
        return not (following and following in ".!?…")
    if char == ".":
        following = text[index + 1 : index + 2]
        if following and not (following.isspace() or following in _CLOSERS):
            return False
        return not _is_abbreviation_dot(text, index)
    return False


def _without_dangling(text: str) -> str:
    """Drop a trailing comma, colon or conjunction, and whatever it hangs from."""
    while text:
        stripped = text.rstrip()
        without_punctuation = stripped.rstrip(",;:")
        if without_punctuation != stripped:
            text = without_punctuation
            continue
        match = re.search(r"([^\W\d_]+)$", stripped, re.UNICODE)
        if match and match.group(1).lower() in _CONJUNCTIONS:
            text = stripped[: match.start(1)].rstrip()
            continue
        return stripped
    return ""


def _ends_on_terminal(text: str) -> bool:
    """Does the text close on a sentence mark, ignoring trailing space and closers?"""
    stripped = text.rstrip()
    while stripped and stripped[-1] in _CLOSERS:
        stripped = stripped[:-1].rstrip()
    return bool(stripped) and stripped[-1] in ".!?…"


def trim_excerpt(text: str, limit: int = 400) -> str:
    """The standfirst a reader sees under the headline, never a cut sentence.

    Text within the limit is returned as it is only when it already ends on a
    terminal mark. A short excerpt that still stops mid-sentence — the published
    Spanish standfirst was exactly 400 characters and ended on "Para un
    comprador, " — is trimmed like a long one: the cut lands on the last
    sentence end at or before the limit and keeps its mark; with no sentence end
    to land on, it falls back to the last whole word and adds nothing. The result
    never stops on a comma, semicolon, colon or conjunction, and never on the dot
    of an abbreviation — "EE. UU." either survives whole or is dropped, it is not
    split.
    """
    if not text:
        return text
    if len(text) <= limit and _ends_on_terminal(text):
        return text
    window = text[:limit]
    for index in range(len(window) - 1, -1, -1):
        if _is_sentence_end(text, index):
            end = index + 1
            while end < len(text) and text[end] in _CLOSERS:
                end += 1
            return text[:end]
    if text[limit : limit + 1].isspace():
        cut = window.rstrip()
    else:
        boundary = max(window.rfind(" "), window.rfind("\n"), window.rfind("\t"))
        cut = window[:boundary].rstrip() if boundary > 0 else window.rstrip()
    while cut.endswith(".") and _abbreviation_is_incomplete(text, len(cut) - 1):
        previous = re.search(r"\s+\S+$", cut)
        cut = cut[: previous.start()].rstrip() if previous else ""
    return _without_dangling(cut)


def restrict_internal_links(body: str, allowed: list[str]) -> tuple[str, list[str]]:
    """Keep only the internal links the caller supplied.

    A writer asked to link "l'atelier tapisserie en Normandie" will happily
    invent `/atelier-tapisserie-normandie`, and publish a 404 on the site. The
    caller knows which paths exist; anything else keeps its words and loses its
    target. External links are left alone: they are citations.
    """
    allowed_paths = {link.rstrip("/") for link in allowed if link}
    removed: list[str] = []

    def replace(match: re.Match[str]) -> str:
        text, target = match.group(1), match.group(2)
        if not target.startswith("/") or target.startswith("//"):
            return match.group(0)
        if target.rstrip("/") in allowed_paths:
            return match.group(0)
        removed.append(target)
        return text

    return re.sub(r"\[([^\]]+)\]\((/[^)\s]+)\)", replace, body), removed


def thin_sections(body: str, minimum: int = 90) -> list[tuple[str, int]]:
    """Sections too short to teach the step they announce."""
    rows: list[tuple[str, int]] = []
    heading = ""
    words = 0
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            if heading and words < minimum:
                rows.append((heading, words))
            heading = stripped[3:].strip()
            words = 0
            continue
        if heading and stripped and not stripped.startswith("<!--"):
            words += len(re.findall(r"[A-Za-zÀ-ÿ0-9'’-]+", stripped))
    if heading and words < minimum:
        rows.append((heading, words))
    return rows


def normalize_headings(body: str) -> str:
    """Turn standalone bold lines into real H2s when the draft skipped headings.

    The delivery connectors build headings from Markdown; a bold paragraph is
    just a bold paragraph, and the post reads as an undifferentiated block. This
    is a repair, not a style: the prompt still asks for `##`.
    """
    lines = body.split("\n")
    headings = sum(1 for line in lines if line.strip().startswith("## "))
    bold = [
        index
        for index, line in enumerate(lines)
        if line.strip().startswith("**")
        and line.strip().endswith("**")
        and len(line.strip()) <= 90
        and line.strip().count("**") == 2
    ]
    if headings >= 2 or len(bold) < 2:
        return body
    for index in bold:
        text = lines[index].strip()[2:-2].strip().rstrip(":")
        lines[index] = f"## {text}"
    return "\n".join(lines)


# An internal id that reached the prose. `[src_123]`, `(src_123)` and a bare
# `src_123` are the same marker written three ways; the negative lookbehind
# keeps an id inside a URL path (`https://x.test/src_1`) and a longer word
# (`notsrc_1`) out of it, because those are not citation markers.
_INTERNAL_ID = re.compile(r"\[src_\w+\]|\(src_\w+\)|(?<![\w/])src_\w+")


def strip_internal_ids(body: str) -> str:
    """Remove citation markers from a body that is going to be published.

    The writer is asked to attribute facts in `claims`, and a model that also
    stamps its own ids into the prose publishes `[src_2034224686]` to a reader.
    The words stay; the marker goes. External links and ordinary prose are not
    touched.
    """
    cleaned = _INTERNAL_ID.sub("", body or "")
    # The marker usually stood between two spaces or before a full stop.
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:!?])", r"\1", cleaned)
    return cleaned


def _attributed_from_payload(data: dict[str, Any]) -> list[Claim]:
    """The claims a copy mode attributed, and no refusal when it made none.

    An article that attributes none has not done its job: it was given sources
    and told to name the document behind every fact. A newsletter item already
    names its sources in its own field, and a button label may assert nothing at
    all, so zero claims is a fact about the copy, not a writer defect. What is
    never allowed is a figure with no source, and that is caught by the same
    check an article's figures go through.
    """
    claims: list[Claim] = []
    for row in data.get("claims") or []:
        if not isinstance(row, dict):
            continue
        text_value = str(row.get("text") or "").strip()[:500]
        source_id = str(row.get("source_id") or "").strip()
        if not text_value:
            continue
        claims.append(
            Claim(
                text=text_value,
                quote=str(row.get("quote") or "").strip()[:1200],
                source_id=source_id,
            )
        )
    return claims


def _claims_from_payload(data: dict[str, Any]) -> list[Claim]:
    """The facts the draft attributes, and a refusal when it attributes none."""
    claims: list[Claim] = []
    for row in data.get("claims") or []:
        if not isinstance(row, dict):
            continue
        text_value = str(row.get("text") or "").strip()[:500]
        source_id = str(row.get("source_id") or "").strip()
        if not text_value:
            continue
        claims.append(
            Claim(
                text=text_value,
                # Every claim carries the passage copied verbatim from the
                # source that states it; verification checks the quotation
                # against the source and judges whether it states the claim.
                quote=str(row.get("quote") or "").strip()[:1200],
                source_id=source_id,
            )
        )
    if not claims:
        # The writer was given the sources and told to attribute every fact. A
        # draft that attributes none has not done the job it was given, which is
        # a writer defect and worth another attempt — not an editorial judgement
        # that the subject cannot be supported.
        raise WriterError(
            "the draft attributed none of its facts to a source, so it has no evidence"
        )
    return claims


def _edition_from_payload(
    data: dict[str, Any],
    *,
    brief: Brief,
    locale: str,
    sources: list[Source],
    model: str,
) -> Artifact:
    """A newsletter edition: an introduction and the items it selects.

    An item is not a paragraph of an article that was cut in half; it says what
    one piece of reporting establishes, and names the source it rests on. The
    caller attaches the link, so the writer is asked for the source and the URL
    is taken from it — an item whose source was not supplied is refused rather
    than published as a dead end.
    """
    title = str(data.get("title") or "").strip()[:160]
    intro = str(data.get("intro") or "").strip()
    if len(title) < 8:
        raise WriterError("newsletter has no usable title")
    if len(intro) < 40:
        raise WriterError("newsletter has no usable introduction")
    by_id = {source.id: source for source in sources}
    items: list[dict[str, Any]] = []
    claims: list[Claim] = []
    attributed = bool(data.get("claims"))
    for row in data.get("items") or []:
        if not isinstance(row, dict):
            continue
        summary = str(row.get("summary") or "").strip()
        references = [str(item) for item in row.get("source_ids") or [] if str(item).strip()]
        if len(summary) < 30:
            continue
        known = [reference for reference in references if reference in by_id]
        if not known:
            raise WriterError(
                f"an item rests on no supplied source: {summary[:80]!r}"
            )
        source = by_id[known[0]]
        items.append(
            {
                "title": str(row.get("title") or source.title or summary[:80]).strip()[:200],
                "url": source.url,
                "summary": summary[:1200],
                "source_ids": known,
            }
        )
        if not attributed:
            claims.append(Claim(text=summary[:300], source_id=source.id))
    if not items:
        raise WriterError("the newsletter selected no items")
    if attributed:
        claims = _claims_from_payload(data)
    return Artifact(
        locale=locale,
        title=title,
        dek=intro[:300],
        excerpt=trim_excerpt(intro),
        primary_keyword=brief.topic.primary_keyword,
        sources=sources,
        claims=claims,
        document={"intro": intro[:4000], "items": items},
        editorial={"model": model, "writer": "llm"},
    )


def _page_from_payload(
    data: dict[str, Any],
    *,
    brief: Brief,
    locale: str,
    sources: list[Source],
    model: str,
) -> Artifact:
    """Site copy: named slots, filled from the reporting and nothing else.

    The caller owns the layout and the slot names. A slot the writer would have
    to invent to fill is left out, and a slot with no value is not "empty
    prose": it is a request the reporting could not answer.
    """
    title = str(data.get("title") or "").strip()[:160]
    if len(title) < 4:
        raise WriterError("site copy has no usable title")
    fields: list[dict[str, Any]] = []
    for row in data.get("fields") or []:
        if not isinstance(row, dict):
            continue
        slot = str(row.get("slot") or "").strip()[:120]
        value = str(row.get("value") or "").strip()
        if slot and value:
            fields.append({"slot": slot, "value": value[:4000]})
    if not fields:
        raise WriterError("site copy filled no fields")
    return Artifact(
        locale=locale,
        title=title,
        excerpt=trim_excerpt(str(data.get("excerpt") or "").strip()),
        primary_keyword=brief.topic.primary_keyword,
        sources=sources,
        claims=_attributed_from_payload(data),
        document={"fields": fields},
        editorial={"model": model, "writer": "llm"},
    )


def _entry_from_payload(
    data: dict[str, Any],
    *,
    brief: Brief,
    locale: str,
    sources: list[Source],
    model: str,
) -> Artifact:
    """A collection entry: the destination's slots, filled from the reporting.

    The same rule as page copy — the caller owns the slots and the writer fills
    only what the reporting can answer — except that this is one item of another
    application's collection, so the schema the slots were read from travels with
    the document when the writer was given one.
    """
    title = str(data.get("title") or "").strip()[:160]
    if len(title) < 4:
        raise WriterError("collection entry has no usable title")
    collection = brief.destination.collection
    declared = {slot.slot: slot for slot in collection.slots} if collection else {}
    fields: list[dict[str, Any]] = []
    dropped: list[str] = []
    for row in data.get("fields") or []:
        if not isinstance(row, dict):
            continue
        slot = str(row.get("slot") or "").strip()[:120]
        value = str(row.get("value") or "").strip()
        if not (slot and value):
            continue
        if declared and slot not in declared:
            # A field list is closed. The destination declares its slots; a slot
            # the model invented is not copy, and a refusal after a paid draft is
            # the expensive way to learn that.
            dropped.append(slot)
            continue
        fields.append({"slot": slot, "value": value[:4000]})
    if not fields:
        raise WriterError("collection entry filled no fields")
    if dropped:
        # Recorded on the artifact, never on the brief: the brief's hash is the
        # generation key, and a writer must not change what was commissioned.
        note = "slots the collection does not declare, dropped: " + ", ".join(sorted(set(dropped)))
    else:
        note = ""
    document: dict[str, Any] = {"fields": fields}
    # The schema identity is the caller's declaration, not the writer's: a model
    # that repeats a revision it was not told is guessing which collection it
    # wrote for, so the brief wins whenever it named one.
    if collection is not None:
        if collection.id:
            document["schemaId"] = collection.id
        if collection.revision:
            document["schemaRevision"] = collection.revision
    for name in ("schemaId", "schemaRevision"):
        if document.get(name) in (None, ""):
            value = data.get(name)
            if value not in (None, ""):
                document[name] = str(value)
    return Artifact(
        locale=locale,
        title=title,
        primary_keyword=brief.topic.primary_keyword,
        sources=sources,
        claims=_attributed_from_payload(data),
        document=document,
        editorial={
            "model": model,
            "writer": "llm",
            **({"dropped_slots": note} if note else {}),
        },
    )


def _social_from_payload(
    data: dict[str, Any],
    *,
    brief: Brief,
    locale: str,
    sources: list[Source],
    model: str,
) -> Artifact:
    """One social post, as the strings a channel renders.

    The document is the frozen ``social_copy`` shape, not an article with the
    caption in the body. The channel is the caller's decision, so it is taken
    from the brief and never from the model.

    Grounding is deterministic: a cover fact survives only when the URL it cites
    is a source this run actually read. A fact citing a page nobody supplied is
    dropped rather than kept, because a citation the service cannot check is the
    model's word about its own work. The kept facts become the artifact's claims,
    so the same ``_verify_loop`` an article goes through assesses them.
    """
    channel = brief.social.channel
    kicker = str(data.get("kicker") or "").strip()[:120]
    headline = str(data.get("headline") or "").strip()[:220]
    subline = str(data.get("subline") or "").strip()[:220]
    caption = str(data.get("caption") or "").strip()
    if not headline:
        raise WriterError("social post has no usable headline")
    if not caption:
        raise WriterError("social post has no usable caption")
    shape = _shape_issues(channel, caption)
    if shape:
        # A layout the surface cannot render is a failed draft, not an
        # unverified post: the writer gets the reason and another attempt.
        raise WriterError("; ".join(issue["detail"] for issue in shape))

    by_url: dict[str, Source] = {}
    for source in sources:
        for url in (source.url, source.final_url):
            key = (url or "").strip().rstrip("/")
            if key:
                by_url.setdefault(key, source)
    facts: list[SocialFact] = []
    claims: list[Claim] = []
    for row in data.get("facts") or []:
        if not isinstance(row, dict):
            continue
        text_value = str(row.get("text") or "").strip()[:300]
        cited = str(row.get("source_url") or "").strip()
        if not text_value or not cited:
            continue
        source = by_url.get(cited.rstrip("/"))
        if source is None:
            continue
        facts.append(
            SocialFact(text=text_value, source_url=source.url or source.final_url or cited)
        )
        claims.append(
            Claim(
                text=text_value,
                quote=str(row.get("quote") or "").strip()[:1200],
                source_id=source.id,
            )
        )

    artifact = Artifact(
        locale=locale,
        title=headline,
        dek=subline,
        excerpt=caption,
        primary_keyword=brief.topic.primary_keyword,
        sources=sources,
        claims=claims,
        social=SocialArtifact(
            channel=channel,
            locale=locale,
            kicker=kicker,
            headline=headline,
            subline=subline,
            caption=caption,
            facts=facts,
            page_url=brief.social.page_url,
            images=[],
        ),
        editorial={"model": model, "writer": "llm"},
    )
    # The writer produces the document it promises, validated here rather than
    # in a destination: a social artifact that is not a social_copy document is
    # a writer defect.
    artifact.document = document_for(artifact)
    return artifact


def _artifact_from_payload(
    data: dict[str, Any],
    *,
    brief: Brief,
    locale: str,
    sources: list[Source],
    model: str,
) -> Artifact:
    title = str(data.get("title") or "").strip()[:160]
    body = strip_internal_ids(str(data.get("body_markdown") or "").strip())
    if len(title) < 8:
        raise WriterError("draft has no usable title")
    if len(body) < 120:
        raise WriterError("draft body is too short to review")
    body = normalize_headings(body)
    claims = _claims_from_payload(data)
    # Pictures: the writer names what each one should show and what it says. The
    # old contract asked only for a search query, so the alt text a screen reader
    # and a search engine read was Unsplash's own description of whatever the
    # library returned — "a stack of indian bank notes" as the caption of a piece
    # about Mexican property trusts.
    image_queries: dict[str, str] = {}
    image_alts: dict[str, str] = {}
    for row in list(data.get("images") or []) + list(data.get("image_queries") or []):
        if not isinstance(row, dict):
            continue
        query = str(row.get("query") or "").strip()[:120]
        heading = str(row.get("heading") or "").strip()[:160]
        if query:
            image_queries[heading] = query
        alt = str(row.get("alt") or "").strip()[:300]
        if alt:
            image_alts[heading] = alt
    outline = [str(item)[:160] for item in data.get("outline") or [] if str(item).strip()][:12]

    def _seo_text(value: object, fallback: str, limit: int) -> str:
        """A metadata field, cut at a word boundary rather than mid-word.

        Search truncates a title past about 60 characters and a description past
        about 160. The writer is asked to write within those, and this is the
        floor: when it does not, the text is cut at the last whole word so a
        result reads as a sentence rather than ending in the middle of one.
        """
        text = " ".join(str(value or "").strip().split()) or fallback
        if len(text) <= limit:
            return text
        cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.—-")
        return cut or text[:limit]

    tags = [str(item)[:40] for item in data.get("tags") or [] if str(item).strip()][:8]
    return Artifact(
        locale=locale,
        title=title,
        dek=str(data.get("dek") or "").strip()[:300],
        slug=slugify(str(data.get("slug") or title)),
        body_markdown=body,
        outline=outline,
        excerpt=trim_excerpt(str(data.get("excerpt") or "").strip()),
        meta_title=_seo_text(data.get("meta_title"), title, 60),
        meta_description=_seo_text(data.get("meta_description"), "", 160),
        primary_keyword=brief.topic.primary_keyword,
        tags=tags,
        category=str(data.get("category") or "").strip()[:80],
        quote_pull=str(data.get("quote_pull") or "").strip()[:300],
        sources=sources,
        claims=claims,
        editorial={
            "model": model,
            "writer": "llm",
            "image_queries": image_queries,
            # The writer's own description of each picture, kept beside the query
            # so the image planner can use it as the alt text instead of whatever
            # the stock library happened to call the photograph.
            "image_alts": image_alts,
        },
    )


def _guide_from_payload(
    data: dict[str, Any],
    *,
    brief: Brief,
    locale: str,
    sources: list[Source],
    model: str,
) -> Artifact:
    """A guide draft: the sections as written, before any reference is resolved.

    The structure is kept exactly as the writer gave it — the order of the
    sections is the writer's, not a city template's — and every reference is
    carried through untouched for the resolver to accept or refuse. Nothing is
    invented here: a paragraph that arrives with no reference keeps none.
    """
    from ..guides import body_from_sections

    title = str(data.get("title") or "").strip()[:160]
    if len(title) < 8:
        raise WriterError("guide has no usable title")
    raw_sections = data.get("sections")
    if not isinstance(raw_sections, list) or not raw_sections:
        raise WriterError("the guide returned no sections")
    sections: list[dict[str, Any]] = []
    for section in raw_sections:
        if not isinstance(section, dict):
            raise WriterError("a guide section is not an object")
        paragraphs = section.get("paragraphs")
        if not isinstance(paragraphs, list):
            raise WriterError("a guide section has no paragraphs")
        clean: list[dict[str, Any]] = []
        for paragraph in paragraphs:
            if isinstance(paragraph, str):
                paragraph = {"text": paragraph, "source_ids": []}
            if not isinstance(paragraph, dict):
                raise WriterError("a guide paragraph is neither text nor an object")
            references = paragraph.get("source_ids")
            if references is None:
                references = []
            if not isinstance(references, list):
                raise WriterError("a guide paragraph's source_ids is not a list")
            clean.append(
                {
                    "text": str(paragraph.get("text") or "").strip(),
                    "source_ids": [str(item) for item in references if str(item).strip()],
                }
            )
        sections.append(
            {"heading": str(section.get("heading") or "").strip(), "paragraphs": clean}
        )
    body = body_from_sections(sections)
    if len(body) < 120:
        raise WriterError("guide body is too short to review")
    excerpt = trim_excerpt(str(data.get("excerpt") or "").strip())
    return Artifact(
        locale=locale,
        title=title,
        dek=str(data.get("dek") or "").strip()[:300],
        slug=slugify(str(data.get("slug") or title)),
        body_markdown=body,
        outline=[section["heading"] for section in sections if section["heading"]][:12],
        excerpt=excerpt,
        meta_title=title[:60],
        meta_description=(excerpt or str(data.get("dek") or ""))[:160],
        primary_keyword=brief.topic.primary_keyword,
        sources=sources,
        claims=_claims_from_payload(data),
        # The draft's document is the sections it wrote. The resolver replaces
        # this with the sections it could stand behind, and packaging validates
        # the result against the frozen schema.
        document={"sections": sections},
        editorial={"model": model, "writer": "llm"},
    )


class OpenAIWriter:
    name = "openai-compatible"

    def __init__(
        self,
        *,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        providers: list[llm.Provider] | None = None,
        prompts: Prompts | None = None,
        model_transport: Any | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        # The instruction blocks, as this host has them. A save in the console
        # is picked up by the next generation; nothing is cached across calls.
        self.prompts = prompts or Prompts()
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        # The chain, resolved once so a run does not re-read the key file on
        # every one of its two dozen model calls. A caller that names one
        # provider explicitly keeps exactly that one, which is what the tests
        # and the fixtures expect.
        self._providers = providers
        # Opt-in single-call boundary for a host-injected, explicitly authorized
        # and metered model transport. When absent, the existing provider chain
        # and its vetted retry/default behaviour are unchanged.
        self.model_transport = model_transport
        if model_transport is not None and not _valid_model_transport(model_transport):
            raise WriterError(
                "injected model transport must be callable and explicitly authorized and metered"
            )
        # Which provider actually wrote the last draft. The artifact records
        # this instead of the model that was merely configured: with a chain the
        # two are different whenever the first account was out.
        self.last_model = model
        # The account, elapsed time and skipped providers of the last call.
        self.last_call: llm.CallInfo | None = None
        self.last_request: dict[str, Any] | None = None
        self.last_response: dict[str, Any] | None = None
        self.last_plan_request: dict[str, Any] | None = None
        self.last_plan_response: dict[str, Any] | None = None
        self.last_plan_model: str | None = None
        self.last_plan_search: dict[str, Any] | None = None
        self.last_plan_raw_response: str | None = None
        self.last_plan_parsed: Any = None
        self.last_plan_repair: dict[str, Any] | None = None

    @property
    def providers(self) -> list[llm.Provider]:
        if self._providers is not None:
            return self._providers
        if self.api_key:
            self._providers = [
                llm.Provider(
                    name="configured",
                    base_url=self.base_url or "https://api.openai.com/v1",
                    api_key=self.api_key,
                    model=self.model,
                )
            ]
        else:
            self._providers = llm.chain()
        return self._providers

    def _call(self, system: str, user: str) -> dict[str, Any]:
        """One completion, retrying malformed answers but never chain timeouts.

        Wall time for one call is bounded by the provider chain: each account is
        tried up to ``UNUSABLE_RETRIES_PER_PROVIDER`` times with
        ``self.timeout`` seconds each (1800 s by default), and when the whole
        chain times out `llm.chat` raises a non-retryable `LLMUnavailable`, so
        this loop stops instead of multiplying the wall time by its three
        attempts. The ceiling is `llm.call_wall_seconds(self.timeout)`; per
        locale the draft plus ``fact_check_rounds`` corrections bound the work,
        and the orchestrator's per-locale deadline is floored above this call
        ceiling.
        """
        self.last_response = None
        self.last_request = None
        max_tokens = WRITER_MAX_TOKENS
        if self.model_transport is not None:
            configured_max = getattr(
                self.model_transport, "max_output_tokens", None
            )
            if type(configured_max) is int and configured_max > 0:
                max_tokens = configured_max
        payload = {
            "temperature": 0.4,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.model_transport is not None:
            request = {
                "system": system,
                "user": user,
                "payload": payload,
                "model": self.model,
            }
            data = _injected_model_call(self.model_transport, request)
            self.last_request = request
            self.last_response = data
            response_model = data.get("model")
            self.last_model = (
                str(response_model)
                if isinstance(response_model, str) and response_model.strip()
                else f"injected:{self.model or 'transport'}"
            )
            self.last_call = None
            try:
                content = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise WriterError(
                    "injected model transport response has no message content"
                ) from exc
            if not isinstance(content, str) or not content.strip():
                raise WriterError(
                    "injected model transport response has no message content"
                )
            try:
                return _json_object(content)
            except WriterError:
                raise
            except ValueError as exc:
                raise WriterError(
                    "injected model transport returned non-JSON content"
                ) from exc
        if not self.providers:
            raise WriterError(
                "no writer is configured: set EDITORIAL_LLM_API_KEY, or put provider "
                "keys in /SOCIAL/configs/llm.env"
            )
        last: Exception | None = None
        # A long rewrite over several sources is where an upstream connection
        # drops, and a model asked for a JSON object sometimes returns prose.
        # Both are one bad completion, not a judgement about the article, so
        # they are retried. A malformed response raised outside this loop until
        # now, which failed a fully researched post on the first fumble.
        for attempt in range(3):
            try:
                data, provider = llm.chat(
                    system=system,
                    user=user,
                    payload=payload,
                    timeout=self.timeout,
                    providers=self.providers,
                    validator=_json_object,
                )
                self.last_model = f"{provider.name}:{provider.model}"
                self.last_response = data
                self.last_call = llm.last_call()
                content = data["choices"][0]["message"]["content"]
                return _json_object(str(content))
            except llm.LLMUnavailable as exc:
                # A malformed completion from every account is one bad round
                # and may be retried. An exhausted chain or a rejected request
                # (400) cannot change by re-asking, so it is raised at once.
                if exc.retryable and attempt < 2:
                    last = WriterError(str(exc))
                    time.sleep(2 * (attempt + 1))
                    continue
                raise WriterError(str(exc)) from exc
            except (WriterError, ValueError, KeyError, IndexError, TypeError) as exc:
                last = exc
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
        if isinstance(last, WriterError):
            raise last
        if isinstance(last, (KeyError, IndexError, TypeError)):
            raise WriterError("writer response has no message content") from last
        if isinstance(last, ValueError):
            raise WriterError("writer returned a non-JSON response") from last
        raise WriterError(f"writer request failed after retries: {last}") from last

    def plan(
        self,
        *,
        brief: Brief,
        voice: Voice,
        locale: str,
        findings: list[Any] | tuple[Any, ...] = (),
        analysis: Any = None,
        search_demand: Any = None,
        target_urls: Sequence[str] = (),
        assignment_terms: Sequence[str] = (),
        repair: Any = None,
    ) -> dict[str, Any]:
        """One writer-family plan call, or its bounded repair call.

        The plan is strict JSON validated against the finding ids, exclusion
        coverage, policy word range and disclosed conflicts. Search demand is
        audience context passed to the plan, never evidence for a claim. A
        repair request carries the prior raw response and validation errors.
        """
        from . import plan as plan_module

        search_context = plan_module.plan_search_context_from_brief(
            brief,
            search_demand,
            target_urls=target_urls,
            assignment_terms=assignment_terms,
        )
        prompt = plan_module.build_plan_prompt(
            brief=brief,
            findings=findings,
            analysis=analysis,
            search_context=search_context,
            locale=locale,
        )
        if isinstance(repair, Mapping):
            repair_prompt = plan_module.build_plan_repair_prompt(
                previous_raw=str(repair.get("previous_raw") or ""),
                errors=list(repair.get("errors") or []),
            )
            prompt = prompt + "\n\n" + repair_prompt
            self.last_plan_repair = copy.deepcopy(dict(repair))
        else:
            self.last_plan_repair = None
        system = _system_prompt(voice, locale)
        try:
            data = self._call(system, prompt)
        except WriterError as exc:
            raw_response = _raw_response_content(self.last_response, None)
            if raw_response:
                self.last_plan_request = copy.deepcopy(self.last_request)
                self.last_plan_response = copy.deepcopy(self.last_response)
                self.last_plan_model = self.last_model
                self.last_plan_search = copy.deepcopy(search_context["summary"])
                self.last_plan_raw_response = raw_response
                self.last_plan_parsed = None
                raise plan_module.PlanValidationError(
                    "malformed_json",
                    str(exc),
                    raw_response=raw_response,
                    parsed_plan=None,
                ) from exc
            raise
        raw_response = _raw_response_content(self.last_response, data)
        parsed_plan = copy.deepcopy(data) if isinstance(data, Mapping) else data
        self.last_plan_request = copy.deepcopy(self.last_request)
        self.last_plan_response = copy.deepcopy(self.last_response)
        self.last_plan_model = self.last_model
        self.last_plan_search = copy.deepcopy(search_context["summary"])
        self.last_plan_raw_response = raw_response
        self.last_plan_parsed = copy.deepcopy(parsed_plan)
        conflicts = (
            tuple(getattr(analysis, "unresolved_conflicts", ()) or ())
            if analysis is not None
            else ()
        )
        try:
            return plan_module.validate_plan(
                data,
                findings=findings,
                min_words=int(brief.policy.min_words),
                max_words=int(brief.policy.max_words),
                conflicts=conflicts,
                search_context=search_context,
                reader=brief.reader.model_dump(),
            )
        except plan_module.PlanValidationError as exc:
            exc.raw_response = raw_response
            exc.parsed_plan = copy.deepcopy(parsed_plan)
            raise

    def write(
        self,
        *,
        brief: Brief,
        voice: Voice,
        locale: str,
        sources: list[Source],
        previous: Artifact | None = None,
        issues: list[str] | None = None,
        omit_sentences: list[str] | None = None,
    ) -> Artifact:
        """Write the piece from the research and the reporting.

        One model call. The writer is given the research's own reading, the
        documents, and who it is writing for; it returns the piece and names the
        document behind each fact. Verification checks those facts deterministically
        afterwards. Nothing else in the pipeline has an opinion about the writing.

        A guide asks for the same thing in sections, and each paragraph also names
        the passages it rests on. That is the one shape the destination renders;
        the assignment is not different.
        """
        if not sources:
            raise WriterHold("there are no readable sources to write from")
        # The deliverable kind is the mode. It chooses exactly two things here:
        # the instruction block, and the shape the answer is parsed into. The
        # assignment, the reporting and the fact check are the same for all of
        # them, which is what makes a second mode a block and a parser, not a
        # second pipeline.
        kind = brief.artifact_kind
        shape = deliverable_mode(kind)
        part = shape.prompt
        instructions = self.prompts.render(part, locale=locale)
        if omit_sentences is not None and previous is not None and kind in {
            "article",
            "guide",
        }:
            prompt = _omission_prompt(
                brief=brief,
                previous=previous,
                sentences=list(omit_sentences),
            )
        elif kind == "guide":
            prompt = _guide_prompt(
                brief=brief,
                locale=locale,
                previous=previous,
                issues=issues or [],
                sources=sources,
                instructions=instructions,
            )
        elif kind == "article":
            prompt = _write_prompt(
                brief=brief,
                locale=locale,
                previous=previous,
                issues=issues or [],
                sources=sources,
                instructions=instructions,
            )
        elif kind == "social_copy":
            prompt = _social_prompt(
                brief=brief,
                locale=locale,
                previous=previous,
                issues=issues or [],
                sources=sources,
                instructions=instructions,
            )
        else:
            prompt = _copy_prompt(
                brief=brief,
                locale=locale,
                previous=previous,
                issues=issues or [],
                sources=sources,
                instructions=instructions,
            )
        data = self._call(_system_prompt(voice, locale), prompt)
        builders = {
            "article": _artifact_from_payload,
            "guide": _guide_from_payload,
            "newsletter_edition": _edition_from_payload,
            "site_copy": _page_from_payload,
            "collection_entry": _entry_from_payload,
            "social_copy": _social_from_payload,
        }
        build = builders[kind]
        artifact = build(
            data,
            brief=brief,
            locale=locale,
            sources=sources,
            model=self.last_model,
        )
        # Which instruction block produced this, and its version: without it a
        # refusal cannot be traced to the wording that caused it.
        artifact.editorial["prompts"] = {part: self.prompts.version(part)}
        return artifact


class FakeWriter:
    """Deterministic writer for smoke tests. Quotes real passages, invents nothing."""

    name = "fake"

    def plan(
        self,
        *,
        brief: Brief,
        voice: Voice,
        locale: str,
        findings: list[Any] | tuple[Any, ...] = (),
        analysis: Any = None,
        search_demand: Any = None,
        target_urls: Sequence[str] = (),
        assignment_terms: Sequence[str] = (),
        repair: Any = None,
    ) -> dict[str, Any]:
        from . import plan as plan_module

        search_context = plan_module.plan_search_context_from_brief(
            brief,
            search_demand,
            target_urls=target_urls,
            assignment_terms=assignment_terms,
        )
        conflicts = (
            tuple(getattr(analysis, "unresolved_conflicts", ()) or ())
            if analysis is not None
            else ()
        )
        return plan_module.fallback_plan(
            brief=brief,
            findings=findings,
            conflicts=conflicts,
            search_context=search_context,
        )

    def write(
        self,
        *,
        brief: Brief,
        voice: Voice,
        locale: str,
        sources: list[Source],
        previous: Artifact | None = None,
        issues: list[str] | None = None,
        omit_sentences: list[str] | None = None,
    ) -> Artifact:
        if omit_sentences is not None and previous is not None:
            # The deterministic path already tried exact sentence matching, so a
            # fallback fake keeps the previous draft; a real writer gets the
            # omission prompt above. Returning it unchanged makes the guard hold
            # rather than silently rewriting test fixtures.
            return previous.model_copy(deep=True)
        topic = brief.topic.question or brief.topic.primary_keyword
        title = topic.rstrip("?").strip().capitalize()[:120]
        if len(title) < 8:
            title = f"An update on {title or 'the week'}"
        kind = brief.artifact_kind
        if kind == "social_copy":
            # A social post can be drafted without a readable source (its facts
            # are then empty, not invented), so it does not take the article's
            # no-sources route.
            return self._social(brief=brief, locale=locale, sources=sources)
        if not sources:
            raise WriterError("no sources to write from")
        if kind == "guide":
            return self._guide(brief=brief, locale=locale, sources=sources,
                               title=title, previous=previous)
        if kind == "newsletter_edition":
            return self._edition(brief=brief, locale=locale, sources=sources,
                                 title=title)
        if kind == "site_copy":
            return self._page(brief=brief, locale=locale, sources=sources,
                              title=title)
        if kind == "collection_entry":
            return self._entry(brief=brief, locale=locale, sources=sources,
                               title=title)
        paragraphs = []
        claims = []
        for source in sources[:3]:
            passage = (source.passages or [source.text[:600]])[0]
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if len(s.strip()) > 40]
            quote = sentences[0] if sentences else passage[:300]
            claims.append(
                Claim(text=quote[:300], quote=quote[:300], source_id=source.id)
            )
            paragraphs.append(
                f"## {source.title or 'Reported'}\n\n{quote} "
                f"[{source.title or source.url}]({source.url})"
            )
        if previous:
            body = previous.body_markdown + "\n\n" + "\n\n".join(paragraphs)
        else:
            body = (
                f"{brief.topic.angle or topic}\n\n"
                + "\n\n".join(paragraphs)
                + "\n\nWhat this changes for the reader is a narrower set of questions to verify "
                "before acting. The evidence above does not support a stronger conclusion."
            )
        return Artifact(
            locale=locale,
            title=title,
            dek=(brief.topic.angle or topic)[:300],
            slug=slugify(title),
            body_markdown=body,
            outline=[s.title for s in sources[:3]],
            excerpt=trim_excerpt(brief.topic.angle or topic),
            meta_title=title[:120],
            meta_description=(brief.topic.angle or topic)[:240],
            primary_keyword=brief.topic.primary_keyword,
            tags=[brief.topic.cluster] if brief.topic.cluster else [],
            sources=sources,
            claims=claims,
            editorial={"model": "fake", "writer": "fake"},
        )

    def _edition(
        self,
        *,
        brief: Brief,
        locale: str,
        sources: list[Source],
        title: str,
    ) -> Artifact:
        """A deterministic edition: one item per source, cited to it."""
        items: list[dict[str, Any]] = []
        claims: list[Claim] = []
        for source in sources[:5]:
            passage = (source.passages or [source.text[:600]])[0]
            sentences = [
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+", passage)
                if len(sentence.strip()) > 40
            ]
            summary = sentences[0] if sentences else passage[:300]
            items.append(
                {
                    "title": (source.title or "Reported")[:200],
                    "url": source.url,
                    "summary": summary[:600],
                    "source_ids": [source.id],
                }
            )
            claims.append(
                Claim(text=summary[:300], quote=summary[:300], source_id=source.id)
            )
        if not items:
            raise WriterError("no source carries an item")
        intro = (
            f"{brief.topic.angle or brief.topic.question} "
            "This edition collects what the reporting establishes, one item at a time."
        )
        return Artifact(
            locale=locale,
            title=title,
            dek=intro[:300],
            excerpt=trim_excerpt(intro),
            primary_keyword=brief.topic.primary_keyword,
            sources=sources,
            claims=claims,
            document={"intro": intro[:4000], "items": items},
            editorial={"model": "fake", "writer": "fake"},
        )

    def _social(
        self,
        *,
        brief: Brief,
        locale: str,
        sources: list[Source],
    ) -> Artifact:
        """A deterministic post: strings from the topic, one fact from a source.

        The fact is the first sentence of the first passage, cited by the URL it
        actually came from, so the claim the verifier assesses is the source's
        own sentence. With no source the post says what it can and claims
        nothing; it never turns a topic into a figure.
        """
        channel = brief.social.channel
        subject = brief.topic.question or brief.topic.primary_keyword
        headline = (brief.topic.angle or subject).split(".")[0][:70].strip() or "An update"
        kicker = (brief.topic.primary_keyword or brief.social.subject or subject).upper()[:40]
        caption = headline if headline.endswith(".") else headline + "."
        shape = _shape_issues(channel, caption)
        if shape:
            raise WriterError("; ".join(issue["detail"] for issue in shape))
        facts: list[SocialFact] = []
        claims: list[Claim] = []
        if sources:
            source = sources[0]
            passage = (source.passages or [source.text[:600]])[0]
            sentences = [
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+", passage)
                if len(sentence.strip()) > 40
            ]
            statement = (sentences[0] if sentences else passage[:300]).strip()
            if statement:
                facts = [SocialFact(text=statement[:300], source_url=source.url)]
                claims = [
                    Claim(
                        text=statement[:300],
                        quote=statement[:300],
                        source_id=source.id,
                    )
                ]
        artifact = Artifact(
            locale=locale,
            title=headline,
            dek="",
            excerpt=caption,
            primary_keyword=brief.topic.primary_keyword,
            sources=sources,
            claims=claims,
            social=SocialArtifact(
                channel=channel,
                locale=locale,
                kicker=kicker,
                headline=headline,
                subline="",
                caption=caption,
                facts=facts,
                page_url=brief.social.page_url,
                images=[],
            ),
            editorial={"model": "fake", "writer": "fake"},
        )
        artifact.document = document_for(artifact)
        return artifact

    def _page(
        self,
        *,
        brief: Brief,
        locale: str,
        sources: list[Source],
        title: str,
    ) -> Artifact:
        """Deterministic site copy: one field per source, and a heading."""
        fields: list[dict[str, Any]] = []
        claims: list[Claim] = []
        for source in sources[:5]:
            passage = (source.passages or [source.text[:600]])[0]
            sentences = [
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+", passage)
                if len(sentence.strip()) > 40
            ]
            value = sentences[0] if sentences else passage[:300]
            fields.append(
                {
                    "slot": f"section.{slugify(source.title or 'reported')[:40]}",
                    "value": value[:600],
                }
            )
            claims.append(
                Claim(text=value[:300], quote=value[:300], source_id=source.id)
            )
        if not fields:
            raise WriterError("no source fills a field")
        excerpt = trim_excerpt(brief.topic.angle or brief.topic.question)
        return Artifact(
            locale=locale,
            title=title,
            excerpt=excerpt,
            primary_keyword=brief.topic.primary_keyword,
            sources=sources,
            claims=claims,
            document={"fields": fields},
            editorial={"model": "fake", "writer": "fake"},
        )

    def _entry(
        self,
        *,
        brief: Brief,
        locale: str,
        sources: list[Source],
        title: str,
    ) -> Artifact:
        """Deterministic collection entry: the collection's slots, filled from the reporting.

        When the brief declares the collection's slots, those are the slots and
        nothing else is invented; when it names none, each source fills a
        `section.*` field so the document is still a field list rather than a
        guide in disguise.
        """
        fields: list[dict[str, Any]] = []
        claims: list[Claim] = []
        collection = brief.destination.collection
        declared = [slot for slot in collection.slots] if collection else []
        for index, source in enumerate(sources[:5]):
            passage = (source.passages or [source.text[:600]])[0]
            sentences = [
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+", passage)
                if len(sentence.strip()) > 40
            ]
            value = sentences[0] if sentences else passage[:300]
            if declared:
                slot = declared[index % len(declared)].slot
            else:
                slot = f"section.{slugify(source.title or 'reported')[:40]}"
            fields.append({"slot": slot, "value": value[:600]})
            claims.append(
                Claim(text=value[:300], quote=value[:300], source_id=source.id)
            )
        if not fields:
            raise WriterError("no source fills a field")
        document: dict[str, Any] = {"fields": fields}
        if collection is not None:
            if collection.id:
                document["schemaId"] = collection.id
            if collection.revision:
                document["schemaRevision"] = collection.revision
        return Artifact(
            locale=locale,
            title=title,
            primary_keyword=brief.topic.primary_keyword,
            sources=sources,
            claims=claims,
            document=document,
            editorial={"model": "fake", "writer": "fake"},
        )

    def _guide(
        self,
        *,
        brief: Brief,
        locale: str,
        sources: list[Source],
        title: str,
        previous: Artifact | None,
    ) -> Artifact:
        """A deterministic guide: one section per source, its own sentences.

        It quotes only the passages it was given, and each paragraph names the
        passage it came from — the passage id when the manifest supplied one, the
        source id otherwise. A source with too little text to fill a section is
        left out rather than padded; the resolver is what decides whether the
        result is a guide the destination can take.
        """
        from ..guides import body_from_sections

        sections: list[dict[str, Any]] = []
        claims: list[Claim] = []
        for source in sources:
            paragraphs: list[dict[str, Any]] = []
            for position, passage in enumerate(source.passages or [source.text[:800]]):
                passage_id = (
                    source.passage_ids[position]
                    if position < len(source.passage_ids or [])
                    else ""
                )
                reference = passage_id or source.id
                for sentence in re.split(r"(?<=[.!?])\s+", passage):
                    sentence = sentence.strip()
                    if len(sentence) < 40:
                        continue
                    paragraphs.append({"text": sentence[:600], "source_ids": [reference]})
            if len(paragraphs) < 2:
                continue
            heading = (source.title or source.publisher or "Reported").strip()[:120]
            taken = {section["heading"].casefold() for section in sections}
            suffix = 2
            base = heading
            while heading.casefold() in taken:
                heading = f"{base} ({suffix})"
                suffix += 1
            sections.append({"heading": heading, "paragraphs": paragraphs[:6]})
            claims.append(
                Claim(
                    text=paragraphs[0]["text"][:300],
                    quote=paragraphs[0]["text"][:300],
                    source_id=source.id,
                )
            )
        if not sections or not claims:
            raise WriterError("the sources do not carry enough text for a guide")
        body = body_from_sections(sections)
        return Artifact(
            locale=locale,
            title=title,
            dek=(brief.topic.angle or brief.topic.question)[:300],
            slug=slugify(title),
            body_markdown=body,
            outline=[section["heading"] for section in sections],
            excerpt=trim_excerpt(brief.topic.angle or brief.topic.question),
            meta_title=title[:60],
            meta_description=(brief.topic.angle or brief.topic.question)[:160],
            primary_keyword=brief.topic.primary_keyword,
            tags=[brief.topic.cluster] if brief.topic.cluster else [],
            sources=sources,
            claims=claims,
            document={"sections": sections},
            editorial={"model": "fake", "writer": "fake"},
        )


def _valid_model_transport(transport: Any) -> bool:
    """Whether an injected writer transport is explicit, authorized and metered.

    A callable alone is not enough: a replay or host must opt in with a
    transport that declares both properties, so an accidental plain callback or
    ambient client can never become a silent model call path.
    """
    return (
        callable(transport)
        and getattr(transport, "authorized", None) is True
        and getattr(transport, "metered", None) is True
    )


def _injected_model_call(
    transport: Any, request: dict[str, Any]
) -> dict[str, Any]:
    """Exactly one dispatch to an authorized, metered transport; no retry."""
    if not _valid_model_transport(transport):
        raise WriterError(
            "injected model transport is unavailable: expected a callable, "
            "explicitly authorized and metered transport"
        )
    try:
        data = transport(request)
    except Exception as exc:  # noqa: BLE001 - host-supplied transport; fail closed
        detail = str(exc).strip()
        suffix = f": {detail}" if detail else ""
        raise WriterError(
            f"injected model transport failed: {type(exc).__name__}{suffix}"
        ) from exc
    if not isinstance(data, dict):
        raise WriterError("injected model transport returned no completion object")
    return data


def build_writer(settings: Any) -> Writer:
    if settings.writer == "fake":
        return FakeWriter()
    if settings.writer in {"openai", "openai-compatible"}:
        base_url = str(getattr(settings, "llm_base_url", "") or "")
        api_key = str(getattr(settings, "llm_api_key", "") or "").strip()
        model = str(getattr(settings, "llm_model", "") or "")
        # Shared host keys win when configured, even if an old
        # EDITORIAL_LLM_API_KEY is still in the service environment. That
        # explicit key is a standalone fallback only when no shared key is
        # configured, which also keeps isolated tests pinned to their fixture.
        return OpenAIWriter(
            base_url=base_url,
            api_key="",
            model=model,
            timeout=float(getattr(settings, "llm_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)),
            providers=llm.resolve_providers(
                base_url=base_url,
                api_key=api_key,
                model=model,
            ),
            prompts=Prompts(getattr(settings, "prompt_dir", "") or None),
        )
    raise WriterError(f"unknown writer: {settings.writer}")


class WriterOutput(FakeWriter):
    """A writer that accepts everything, for tests that vary one stage.

    Commissions and verdicts are editorial decisions with their own tests, so a
    pipeline test that is about research or verification must not fail because a
    fixture had an opinion about a subject. Subclass it and override exactly the
    stage under test.
    """

    name = "test"
