"""A guide is structure: sections in the writer's order, each paragraph naming
the passage it rests on.

The frozen ``guide`` schema is the contract. It says a paragraph carries the
manifest passage ids it rests on, and ``source_ids`` is where it says it — the
field is named after the source, but its comment, and the destination this feeds,
are about the passage. So a reference is a manifest ``passageId`` when the brief
pinned a manifest, and a source id otherwise (a bundle or URL brief has no
passages to name).

Resolving a reference is the whole job of this module, and it has one rule: a
reference either names something this run actually read, or the guide does not
ship. It is never silently dropped, and a resolved reference is not support — a
paragraph is prose, and support is still the claim the verifier checks against
the quoted text.

The destination's own editorial floor (four sections, two paragraphs each,
distinct headings) is enforced here because a guide that cannot be written into
the item is not a delivered guide. The frozen schema is silent on counts; where
it is silent this module is not permitted to be *looser* than the destination,
only to say why.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from .models import Source

# From the destination's document contract (`_validate_editorial`): a landing
# page needs at least four useful sections and two distinct paragraphs each.
MIN_SECTIONS = 4
MIN_PARAGRAPHS = 2


class GuideError(ValueError):
    """The guide is not the document the contract promises."""


def _key(value: str) -> str:
    """A heading's identity: case, accents and punctuation are not structure."""
    folded = unicodedata.normalize("NFKD", str(value or "").casefold())
    return re.sub(r"[^a-z0-9]+", " ", folded.encode("ascii", "ignore").decode()).strip()


def passage_index(sources: list[Source]) -> dict[str, dict[str, str]]:
    """Every manifest passage this run was given, by its own id."""
    index: dict[str, dict[str, str]] = {}
    for source in sources:
        for position, passage_id in enumerate(source.passage_ids or []):
            passage_id = str(passage_id or "").strip()
            if not passage_id:
                continue
            quote = (
                source.passages[position]
                if position < len(source.passages)
                else ""
            )
            index.setdefault(
                passage_id,
                {
                    "passage_id": passage_id,
                    "source_id": source.id,
                    "url": source.url or source.final_url,
                    "quote": quote,
                },
            )
    return index


def _reference_row(reference: str, *, sources: list[Source], passages: dict[str, dict[str, str]], pinned: bool):
    """What one paragraph reference names, or ``None`` when it names nothing read."""
    if pinned:
        # A pinned manifest is keyed by passage. A source id is not a passage:
        # accepting it would let a paragraph claim support at a granularity the
        # manifest never supplied.
        return passages.get(reference)
    for source in sources:
        if source.id == reference:
            return {
                "passage_id": "",
                "source_id": source.id,
                "url": source.url or source.final_url,
                "quote": "",
            }
    return None


def resolve(
    sections: Any,
    sources: list[Source],
    *,
    pinned: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve every paragraph reference, or raise naming the ones that do not.

    ``pinned`` says the brief named a manifest, so the reference namespace is the
    manifest's ``passageId``. Otherwise it is the source id the writer was given.
    The returned sections keep the writer's order and the reference strings the
    document records; the report names what each one resolved to.
    """
    if not isinstance(sections, list) or not sections:
        raise GuideError("a guide has at least one section; none were written")
    passages = passage_index(sources) if pinned else {}
    resolved: list[dict[str, Any]] = []
    references: list[dict[str, str]] = []
    unresolved: list[dict[str, str]] = []
    unreferenced = 0
    seen_references: set[tuple[str, str]] = set()

    for section in sections:
        if not isinstance(section, dict):
            raise GuideError("a section is an object with a heading and paragraphs")
        heading = str(section.get("heading") or "").strip()
        paragraphs = section.get("paragraphs")
        if not isinstance(paragraphs, list):
            raise GuideError(f"section {heading!r} has no paragraph list")
        clean: list[dict[str, Any]] = []
        for paragraph in paragraphs:
            if not isinstance(paragraph, dict):
                raise GuideError(f"section {heading!r} has a paragraph that is not an object")
            text = str(paragraph.get("text") or "").strip()
            if not text:
                raise GuideError(f"section {heading!r} has an empty paragraph")
            raw = paragraph.get("source_ids")
            if not isinstance(raw, list):
                raise GuideError(f"section {heading!r} has a paragraph without a source_ids list")
            kept: list[str] = []
            for reference in raw:
                if not isinstance(reference, str):
                    raise GuideError(f"section {heading!r} cites a reference that is not a string")
                reference = reference.strip()
                if not reference or reference in kept:
                    continue
                row = _reference_row(
                    reference, sources=sources, passages=passages, pinned=pinned
                )
                if row is None:
                    unresolved.append(
                        {
                            "section": heading,
                            "reference": reference,
                            "why": (
                                "the pinned manifest carries no such passage"
                                if pinned
                                else "no source this run read has that id"
                            ),
                        }
                    )
                    continue
                kept.append(reference)
                marker = (row["passage_id"] or row["source_id"], row["source_id"])
                if marker not in seen_references:
                    seen_references.add(marker)
                    references.append(dict(row))
            if not kept:
                unreferenced += 1
            clean.append({"text": text, "source_ids": kept})
        resolved.append({"heading": heading, "paragraphs": clean})

    report = {
        "namespace": "manifest_passage" if pinned else "source",
        "sections": len(resolved),
        "paragraphs": sum(len(section["paragraphs"]) for section in resolved),
        "references": [
            {k: v for k, v in row.items() if k != "quote"} for row in references
        ],
        "unresolved": unresolved,
        "unreferenced_paragraphs": unreferenced,
    }
    if unresolved:
        named = ", ".join(sorted({row["reference"] for row in unresolved})[:8])
        raise GuideError(
            f"{len(unresolved)} paragraph reference(s) name a passage this run was "
            f"not given: {named}"
        )
    return resolved, report


def shape_problems(sections: list[dict[str, Any]]) -> list[str]:
    """What keeps this document out of the destination, in its own terms."""
    problems: list[str] = []
    if len(sections) < MIN_SECTIONS:
        problems.append(
            f"the guide has {len(sections)} section(s); a landing page needs at least "
            f"{MIN_SECTIONS}"
        )
    headings: set[str] = set()
    for section in sections:
        heading = str(section.get("heading") or "").strip()
        if not heading:
            problems.append("a section has no heading")
            continue
        if _key(heading) in headings:
            problems.append(f"two sections are both called {heading!r}")
        headings.add(_key(heading))
        if len(section.get("paragraphs") or []) < MIN_PARAGRAPHS:
            problems.append(
                f"section {heading!r} has fewer than {MIN_PARAGRAPHS} paragraphs"
            )
    return problems


def guide_sections(document: Any) -> list[dict[str, Any]]:
    """The sections of a typed guide document or of a draft's own document."""
    if not isinstance(document, dict):
        return []
    if document.get("kind") not in {None, "guide"}:
        return []
    return [
        section
        for section in document.get("sections") or []
        if isinstance(section, dict)
    ]


def sections_from_body(body: str) -> list[dict[str, Any]]:
    """A guide's sections, from the headings a draft already has.

    A writer that returns only a body still yields a usable structure, and its
    paragraphs carry no references rather than invented ones.
    """
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for block in re.split(r"\n{2,}", body or ""):
        block = block.strip()
        if not block:
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", block)
        if heading:
            current = {"heading": heading.group(2).strip(), "paragraphs": []}
            sections.append(current)
            continue
        if current is None:
            current = {"heading": "", "paragraphs": []}
            sections.append(current)
        current["paragraphs"].append({"text": block, "source_ids": []})
    return sections


def body_from_sections(sections: list[dict[str, Any]]) -> str:
    """The one representation: the body is the document, not a second draft.

    A guide is stored as sections, and every consumer that still wants Markdown
    (the filesystem adapter, the word floor, the image planner) reads the body
    this builds from them. The two cannot disagree because there is only one.
    """
    blocks: list[str] = []
    for section in sections:
        heading = str(section.get("heading") or "").strip()
        if heading:
            blocks.append(f"## {heading}")
        for paragraph in section.get("paragraphs") or []:
            blocks.append(str(paragraph.get("text") or "").strip())
    return "\n\n".join(block for block in blocks if block)
