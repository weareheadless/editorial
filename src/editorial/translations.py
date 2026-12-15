"""A localisation is derived from its parent artifact, and proved against it.

The Spanish included guide is not a second piece. It is the English artifact in
another language: the same sections in the same order, the same passages behind
every paragraph, the same claims, the same figures. So it is built here, from the
parent, rather than researched or written again — the translator supplies text
and nothing else, and every id on the Spanish artifact is copied from the parent.

Parity is an evidence check, not a promise. The artifact carries what the check
ran and what it covered: which figures the English states and the Spanish does
not, which claims have no counterpart, which sections or paragraphs the
translator dropped. A missing figure is not "unassessed" — it is a fact the
Spanish edition would publish without — so it is a defect and the artifact is not
verified. What this cannot prove is that a Spanish sentence means what the English
one means; that remains unassessed, exactly as any paraphrase is, and a reader of
the result can see that in the parity block rather than inferring it from a
"verified" label.
"""

from __future__ import annotations

import copy
from typing import Any

from . import guides
from .models import Artifact, Brief, Claim
from .providers import figures as figure_values


class TranslationError(ValueError):
    """The parent cannot be localised into this locale."""


def _check_parent(parent: Artifact, *, locale: str) -> None:
    if not parent.content_hash.strip():
        raise TranslationError(
            f"artifact {parent.id or parent.locale} has no content hash, so a "
            "localisation cannot name the revision it translates"
        )
    if parent.role != "original":
        raise TranslationError(
            "a localisation names an original artifact; translating another "
            "translation has no declared lineage"
        )
    if parent.locale == locale:
        raise TranslationError(
            f"the parent is already {locale}; a localisation writes another locale"
        )


def _aligned_sections(
    parent: Artifact, answer: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The parent's structure, carrying the translator's text.

    The shape — sections, paragraph order and every passage reference — is the
    parent's. The translator cannot add a section or change what a paragraph
    rests on, because those are statements about evidence and it never saw the
    evidence. What it can do is return fewer paragraphs than the parent had, and
    that is counted rather than repaired silently.
    """
    source_sections = guides.guide_sections(parent.document)
    given = answer.get("sections")
    given = given if isinstance(given, list) else []
    shape = {
        "sections": 0,
        "paragraphs": 0,
        "extra_sections": max(0, len(given) - len(source_sections)),
        "extra_paragraphs": 0,
    }
    sections: list[dict[str, Any]] = []
    for index, section in enumerate(source_sections):
        translated = given[index] if index < len(given) and isinstance(given[index], dict) else None
        if translated is None:
            shape["sections"] += 1
        paragraphs: list[dict[str, Any]] = []
        source_paragraphs = section.get("paragraphs") or []
        given_paragraphs = (translated or {}).get("paragraphs")
        given_paragraphs = given_paragraphs if isinstance(given_paragraphs, list) else []
        shape["extra_paragraphs"] += max(
            0, len(given_paragraphs) - len(source_paragraphs)
        )
        for position, paragraph in enumerate(source_paragraphs):
            row = (
                given_paragraphs[position]
                if position < len(given_paragraphs) and isinstance(given_paragraphs[position], dict)
                else None
            )
            if row is None:
                shape["paragraphs"] += 1
            text = str((row or {}).get("text") or "").strip()
            paragraphs.append(
                {
                    "text": text,
                    "source_ids": list(paragraph.get("source_ids") or []),
                }
            )
        sections.append(
            {
                "heading": str((translated or {}).get("heading") or section.get("heading") or "").strip(),
                "paragraphs": paragraphs,
            }
        )
    return sections, shape


def _claims(parent: Artifact, answer: dict[str, Any]) -> list[Claim]:
    """The parent's claims, with the translator's text; a dropped one is empty."""
    given = answer.get("claims")
    given = given if isinstance(given, list) else []
    claims: list[Claim] = []
    for index, claim in enumerate(parent.claims):
        row = given[index] if index < len(given) and isinstance(given[index], dict) else None
        text = str((row or {}).get("text") or "").strip()[:500]
        # The quotation is the parent claim's passage from the cited source,
        # copied rather than translated: a localisation does not get a say in
        # what its evidence is. When the parent was supported only because its
        # own sentence was verbatim in the source, that sentence is the quote.
        quote = claim.quote.strip()
        if not quote and claim.support == "supported" and claim.text.strip():
            quote = claim.text.strip()
        claims.append(
            Claim(
                text=text,
                quote=quote[:1200],
                # The source is the parent's, never the translator's: a localisation
                # does not get a say in what its evidence is.
                source_id=claim.source_id,
            )
        )
    return claims


def parity(
    parent: Artifact,
    *,
    title: str = "",
    dek: str = "",
    excerpt: str = "",
    sections: list[dict[str, Any]],
    body: str,
    claims: list[Claim],
    shape: dict[str, int],
    extra_claims: int = 0,
) -> dict[str, Any]:
    """Which English facts the Spanish artifact does not carry.

    Every check here is deterministic and one-directional: English → Spanish. It
    can name a figure, a claim, a section or a paragraph the Spanish dropped. It
    cannot tell whether a Spanish sentence means what the English one meant, so it
    never says the translation is equivalent — only that these specific things are
    present, and that this is the whole of what was checked.
    """
    english = "\n".join(
        [
            parent.title,
            parent.dek,
            parent.excerpt,
            parent.body_markdown
            or guides.body_from_sections(guides.guide_sections(parent.document)),
        ]
    )
    spanish = "\n".join([title, dek, excerpt, body])
    missing_figures = [
        {"value": value, "percent": percent}
        for value, percent in figure_values.unstated(english, spanish)
    ]
    claim_figures: list[dict[str, Any]] = []
    missing_claims: list[int] = []
    for index, claim in enumerate(parent.claims):
        translated = claims[index] if index < len(claims) else None
        if translated is None or not translated.text.strip():
            missing_claims.append(index)
            continue
        absent = figure_values.unstated(claim.text, translated.text)
        if absent:
            missing_claims.append(index)
            claim_figures.append(
                {
                    "claim": index,
                    "figures": [
                        {"value": value, "percent": percent} for value, percent in absent
                    ],
                }
            )
    references = sum(
        len(paragraph.get("source_ids") or [])
        for section in sections
        for paragraph in section.get("paragraphs") or []
    )
    covered = {
        "figures": len(figure_values.figures(english)),
        "claims": len(parent.claims),
        "sections": len(sections),
        "paragraphs": sum(len(section.get("paragraphs") or []) for section in sections),
        "references": references,
    }
    missing = {
        "figures": missing_figures,
        "claims": missing_claims,
        "claim_figures": claim_figures,
        "sections": shape.get("sections") or 0,
        "paragraphs": shape.get("paragraphs") or 0,
        # A localisation that invents a section, a paragraph or a claim has said
        # something the English edition did not, which is not a translation.
        "extra_sections": shape.get("extra_sections") or 0,
        "extra_paragraphs": shape.get("extra_paragraphs") or 0,
        "extra_claims": extra_claims,
    }
    complete = not any(
        [
            missing_figures,
            missing_claims,
            missing["sections"],
            missing["paragraphs"],
            missing["extra_sections"],
            missing["extra_paragraphs"],
            missing["extra_claims"],
        ]
    )
    return {
        "status": "verified" if complete else "incomplete",
        # The checks that ran, named, and what each covered. A parity block with
        # no checks list would be a promise; this is a record.
        "checks": [
            "figures: every magnitude in the English body appears in the Spanish one",
            "claims: one Spanish claim per English claim, with its figures",
            "sections: the translator returned every section and paragraph",
            "references: carried from the parent, never accepted from the translator",
        ],
        "covered": covered,
        "missing": missing,
    }


def build(
    *,
    parent: Artifact,
    answer: dict[str, Any],
    brief: Brief,
    locale: str,
) -> Artifact:
    """The Spanish artifact, with its parentage and the parity result recorded."""
    _check_parent(parent, locale=locale)
    if parent.deliverable != "guide":
        raise TranslationError(
            f"no localisation pass for {parent.deliverable!r} yet; this one covers guides"
        )
    sections, shape = _aligned_sections(parent, answer)
    if not sections:
        raise TranslationError("the parent artifact carries no guide sections to translate")
    claims = _claims(parent, answer)
    body = guides.body_from_sections(sections)
    title = str(answer.get("title") or parent.title)[:160]
    dek = str(answer.get("dek") or "")[:300]
    excerpt = str(answer.get("excerpt") or parent.excerpt)
    report = parity(
        parent,
        title=title,
        dek=dek,
        excerpt=excerpt,
        sections=sections,
        body=body,
        claims=claims,
        shape=shape,
        extra_claims=max(0, len(answer.get("claims") or []) - len(parent.claims)),
    )
    artifact = Artifact(
        locale=locale,
        deliverable=parent.deliverable,
        role="localisation",
        parent_hash=parent.content_hash,
        title=title,
        dek=dek,
        slug=str(answer.get("slug") or parent.slug),
        body_markdown=body,
        excerpt=excerpt,
        meta_title=str(answer.get("title") or parent.meta_title)[:60],
        meta_description=str(answer.get("excerpt") or parent.meta_description)[:160],
        primary_keyword=parent.primary_keyword,
        tags=list(parent.tags),
        category=parent.category,
        # The evidence is the parent's, copied. A localisation reads nothing new.
        sources=[copy.deepcopy(source) for source in parent.sources],
        claims=claims,
        document={"sections": sections},
        editorial={
            "writer": str(answer.get("model") or "translator"),
            "model": str(answer.get("model") or "translator"),
            "parent_locale": parent.locale,
            "parent_artifact": parent.id,
            "parent_post": parent.post_id,
            "parity": report,
        },
    )
    return artifact
