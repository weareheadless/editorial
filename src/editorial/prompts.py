"""The prompts, as parts that can be read and changed without a release.

Every instruction the writer and the translator are given used to be a Python
string inside the provider. That made "why did this piece come out like that"
answerable only by reading a commit, and made "try one sentence differently"
a deploy.

A part here is one block of instruction with a name, a default taken verbatim
from the code that shipped it, and an optional override file. Nothing else
about a prompt moves: the assignment, the sources and the JSON shape are still
built by the provider from the brief and the evidence, and the override replaces
only the instruction block.

Three rules, because a prompt is fleet-wide behaviour:

* one text for every tenant — there is no per-tenant prompt, and no flag;
* a save appends a version; it never rewrites history, so an artifact can name
  the version it was written under and a change is attributable;
* an override that is deleted is the code default again, which is how a change
  is rolled back without a release.

The version is the hash of the text, so two identical saves are one version and
the artifact's stamp is honest.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path


@dataclass(frozen=True)
class Part:
    """One editable instruction block, and what it is for."""

    name: str
    title: str
    stage: str
    text: str
    variables: tuple[str, ...] = ("locale",)


WRITER_GUIDANCE = """How to write it:
- Open with the most useful change for the reader's decision, not with what the evidence does not show.
- State the central practical conclusion early in one sentence, then organise the piece around it.
- Group attribution within each paragraph: name the source at least once in every paragraph that carries attributed facts, attribute consecutive facts from the same source once at that point and refer back to it later (for example, "the same report") instead of repeating the attribution each time; refer back only within that paragraph and keep every attribution-required fact clearly inside its attributed paragraph.
- When figures differ in date, scope or counting basis, state how they relate or that they cannot be compared; never make a trend claim ("more", "rising") without stating the basis. When one source gives two figures that look inconsistent, say how that source relates them, or flag that it does not; do not silently pick one or average them.
- For a disclosed conflict, state precisely who said what; do not treat compatible details as a contradiction. When two bodies acted separately, say who did what and when, and do not imply a joint action.
- Every section must change a decision or a check: tie context to a concrete check, or cut it; compress long lists of names into a compact reference that keeps what matters.
- Write to the editorial plan you are given: lead with its thesis for this reader, and use one illustrative case per pattern instead of listing every case.
- In-text attribution names the origin of a fact (for example, the agency or the person who said it); name the publisher only when the publisher is reporting its own account or when distinguishing accounts in a disclosed conflict, and keep the publisher in the source list.
- Frame recommendations as recommendations from the voice profile's perspective (in the first person when the profile uses it), separate from reported facts; a clearly labelled recommendation may draw on general knowledge, and any factual statement inside advice still needs attribution; never state an inference as fact."""

ARTICLE = """Write it in {locale}. The reporting is in another language, so write what \
it establishes in your own {locale} — it is the reporting you are using, not the \
language you are writing in.

Return JSON: {title, dek, slug, body_markdown, excerpt, meta_title, \
meta_description, tags, category, quote_pull, claims: [{text, source_id, quote}], \
images: [{heading, query, alt}]}.
In claims, text is a factual statement the article makes and source_id is \
the document that establishes it — that is how the facts are checked, and \
a factual statement you cannot attribute is one you must not make. A \
recommendation clearly framed as a recommendation may draw on general \
knowledge, but any factual assertion inside it must be claimed and its \
source_id named. Every claim must \
include quote: a passage copied verbatim from the cited source, at least 24 \
characters, in the source's language. Do not put internal source ids in the \
body; give in-text attribution in the prose where the source requires it.
The metadata is what a reader sees in a search result before they decide to \
click, so it is written, not truncated: meta_title is a short headline of \
at most 60 characters, meta_description is one or two sentences of 120 to \
160 characters that say what the piece establishes, and the title is the \
headline on the page itself.
excerpt is the standfirst a reader sees under the headline: one or two \
sentences, at most 300 characters, ending on a full stop.
In images, give one entry with an empty heading for the cover and one per \
section. query is 2-4 concrete nouns for a photograph of this subject: \
"upholstery workshop", not a sentence and not a brand. alt is the \
sentence a screen reader says and a search engine reads, describing what \
the photograph shows in the context of this piece — one plain sentence, \
no "image of", no keyword stuffing.""" + "\n\n" + WRITER_GUIDANCE

GUIDE = """Write it in {locale}. This is the city guide page itself: at least four \
sections, each with at least two paragraphs, and distinct headings.

Return JSON: {title, dek, slug, excerpt, sections: [{heading, paragraphs: \
[{text, source_ids}]}], claims: [{text, source_id, quote}]}.
In sections, source_ids is the list of passage ids a paragraph rests on, \
exactly as they appear in the reporting. A paragraph that states a fact no \
passage supports must name none rather than an id it was not given.
In claims, text is a factual statement the guide makes and source_id is the \
document that establishes it — that is how the facts are checked, and a \
statement you cannot attribute is one you must not make. Every claim must \
include quote: a passage copied verbatim from the cited source, at least 24 \
characters, in the source's language.
excerpt is the standfirst a reader sees under the headline: one or two \
sentences, at most 300 characters, ending on a full stop.""" + "\n\n" + WRITER_GUIDANCE

SOCIAL = """Write it in {locale}. This is one social post: the strings a channel \
renders, not a paragraph of an article, and not a summary of one.

Return JSON: {kicker, headline, subline, caption, \
facts: [{text, source_url, quote}], images: [{query, alt}]}.
kicker is a two-to-four word label; headline is one sentence a reader could \
scroll past and still understand; subline is one short line under it. caption is \
the post itself: its first line is the whole post for most readers, so it must \
stand alone in under 140 characters, and the whole caption stays under 600. Do \
not put a link in the caption unless the reporting gives you one.
In facts, text is a factual statement the post makes and source_url is the page \
that establishes it. Every figure in the copy is a fact and must appear here; a \
statement you cannot attribute is one you must not make. Every fact must include \
quote: a passage copied verbatim from the cited source, at least 24 characters, \
in the source's language.
In images, one entry: query is 2-4 concrete nouns for a photograph of this \
subject, alt is the sentence a screen reader says describing what it shows.""" + "\n\n" + WRITER_GUIDANCE

NEWSLETTER = """Write it in {locale}. This is one newsletter edition: an editor's \
introduction and the items selected from the reporting, each with what it \
establishes in a sentence or two.

Return JSON: {title, intro, items: [{title, summary, source_ids}], \
claims: [{text, source_id, quote}]}.
intro is written to the reader who has not read anything yet: what this edition \
is about and why it is worth their morning, in at most 120 words, in the site's \
voice. In items, summary states what the item establishes, not what it is \
about; source_ids lists the passage ids or source ids from the reporting that \
summary rests on, exactly as they appear, and an item that rests on none is one \
you must not include.
In claims, text is a factual statement the edition makes and source_id is the \
document that establishes it. Every claim must include quote: a passage copied \
verbatim from the cited source, at least 24 characters, in the source's language. \
Every figure in the intro is a claim. Do not repeat the article's links in items: \
the caller attaches them from the sources.""" + "\n\n" + WRITER_GUIDANCE

PAGE = """Write it in {locale}. This is copy for named fields of one website page, \
not an article: the caller decides the layout and the slots, and inserts this \
text.

Return JSON: {title, excerpt, fields: [{slot, value}], \
claims: [{text, source_id, quote}]}.
title is the page's own heading, excerpt is the standfirst a visitor reads \
under it. In fields, slot is the name the caller asked for and value is the \
copy that fills it — a sentence or two for a card, a line for a button, a \
paragraph for a section opener; write to the slot's name, and write nothing for \
a slot the reporting cannot fill rather than inventing a claim.
In claims, text is a factual statement the copy makes and source_id is the \
document that establishes it. Every claim must include quote: a passage copied \
verbatim from the cited source, at least 24 characters, in the source's language. \
A statement you cannot attribute is one you must not make.""" + "\n\n" + WRITER_GUIDANCE

COLLECTION = """Write it in {locale}. This is one entry for a CMS collection, \
not an article: the destination defines the collection's fields, and the caller \
has named the slots to fill.

Return JSON: {title, fields: [{slot, value}], claims: [{text, source_id, quote}]}.
title is the entry's own name in the collection, when the collection has one. In \
fields, slot is exactly the name the caller asked for and value is what that \
field stores — a line for a short field, a paragraph for a text field; write to \
the slot's name, and leave out a slot the reporting cannot fill rather than \
inventing a claim.
In claims, text is a factual statement the entry makes and source_id is the \
document that establishes it. Every claim must include quote: a passage copied \
verbatim from the cited source, at least 24 characters, in the source's language. \
A statement you cannot attribute is one you must not make.""" + "\n\n" + WRITER_GUIDANCE

TRANSLATOR_SYSTEM = """You translate a published piece into {locale}. You are not writing it: \
keep every fact, figure, date, name, unit, caveat and attribution exactly as the \
original states them, and keep the sections in order. Return only the JSON object \
requested, written in {locale}."""

TRANSLATOR_USER = """Translate this into {locale}. Return JSON: {title, dek, slug, excerpt, \
sections: [{heading, paragraphs: [{text}]}], claims: [{text}]}. One claim for each \
claim given, in the same order, with the same figures as its original."""


PARTS: tuple[Part, ...] = (
    Part(
        name="writer.article",
        title="Article: the instruction block",
        stage="draft",
        text=ARTICLE,
    ),
    Part(
        name="writer.guide",
        title="Guide: the instruction block",
        stage="draft",
        text=GUIDE,
    ),
    Part(
        name="writer.social",
        title="Social: one post's strings",
        stage="draft",
        text=SOCIAL,
    ),
    Part(
        name="writer.newsletter",
        title="Newsletter: one edition",
        stage="draft",
        text=NEWSLETTER,
    ),
    Part(
        name="writer.page",
        title="Site copy: named fields of a page",
        stage="draft",
        text=PAGE,
    ),
    Part(
        name="writer.collection",
        title="Collection entry: the destination's fields",
        stage="draft",
        text=COLLECTION,
    ),
    Part(
        name="translator.system",
        title="Translation: who the translator is",
        stage="translate",
        text=TRANSLATOR_SYSTEM,
    ),
    Part(
        name="translator.user",
        title="Translation: what to return",
        stage="translate",
        text=TRANSLATOR_USER,
    ),
)

BY_NAME: dict[str, Part] = {part.name: part for part in PARTS}


def version_of(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


class Prompts:
    """The parts as they are on this host: an override file, or the default."""

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory) if directory else None

    def _path(self, name: str) -> Path | None:
        if self.directory is None:
            return None
        return self.directory / f"{name}.txt"

    def text(self, name: str) -> str:
        part = BY_NAME.get(name)
        if part is None:
            raise KeyError(f"no prompt part named {name!r}")
        path = self._path(name)
        if path is not None and path.is_file():
            stored = path.read_text(encoding="utf-8")
            if stored.strip():
                return stored
        return part.text

    def render(self, name: str, **values: str) -> str:
        """The text with its variables filled in.

        Substitution is a literal replace rather than ``str.format`` because
        every instruction block also contains the JSON shape the answer must
        take, and those braces are content, not placeholders.
        """
        text = self.text(name)
        for key, value in values.items():
            text = text.replace("{" + key + "}", value)
        return text

    def version(self, name: str) -> str:
        return version_of(self.text(name))

    def overridden(self, name: str) -> bool:
        path = self._path(name)
        return bool(path is not None and path.is_file() and path.read_text(encoding="utf-8").strip())

    def save(self, name: str, text: str, *, actor: str = "", note: str = "") -> str:
        """Store an override and return its version. Never rewrites a version."""
        if name not in BY_NAME:
            raise KeyError(f"no prompt part named {name!r}")
        if not text.strip():
            raise ValueError("an empty prompt would leave the writer with no instruction")
        path = self._path(name)
        if path is None:
            raise ValueError("this book has no directory, so it cannot store an override")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return version_of(text)

    def reset(self, name: str) -> None:
        path = self._path(name)
        if path is not None and path.exists():
            path.unlink()


DEFAULTS: dict[str, str] = {part.name: part.text for part in PARTS}
