"""Typed deliverables: one engine, seven shapes.

An article, a guide, a translation, a newsletter edition, social copy, site copy
and a collection entry are content types, not pipelines. Each has a frozen
document schema in ``contracts/`` and a destination-agnostic document: the caller
renders it, the adapter delivers it, and neither has to guess what an article is
by reading an HTML body.

The article document is the existing artifact surface, unchanged in meaning, so
the weekly lane keeps consuming what it consumes today. The other shapes are
additive. A translation is the only one whose relationship is declared rather
than inferred: it names the artifact hash it translates and the locale it
writes, because a list of locale codes is not a statement about parentage.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

CONTRACTS = Path(__file__).with_name("contracts")
SCHEMA_VERSION = "deliverable/1"

KINDS = (
    "article",
    "guide",
    "translation",
    "newsletter_edition",
    "social_copy",
    "site_copy",
    "collection_entry",
)


class DeliverableError(ValueError):
    """The document is not the shape its kind promises."""


@dataclass(frozen=True)
class Mode:
    """One deliverable kind, and the only things that differ about writing it.

    A kind is a mode: it picks one instruction block and one output shape. The
    pipeline around it — research, sources, claims, holds, hashing — is shared,
    so a mode that needs its own fact check or its own evidence rules is the
    wrong place for that idea. What genuinely differs is here: whether there is
    a body to plan pictures into, whether a word floor makes sense, whether an
    SEO pair is asked for, and which block the writer is given.
    """

    kind: str
    prompt: str
    # An article and a guide are pages: prose with headings, pictures and a
    # length a caller can ask for. A caption is not.
    writes_body: bool
    plans_images: bool
    word_floor: bool
    seo_pair: bool
    # A page has a URL: a slug, a title and a description a search result can
    # show. A caption and a newsletter edition are delivered into someone
    # else's page, so they do not pretend to be one.
    renders_as_page: bool = False


MODES: dict[str, Mode] = {
    "article": Mode(
        kind="article",
        prompt="writer.article",
        writes_body=True,
        plans_images=True,
        word_floor=True,
        seo_pair=True,
        renders_as_page=True,
    ),
    "guide": Mode(
        kind="guide",
        prompt="writer.guide",
        writes_body=True,
        plans_images=True,
        word_floor=True,
        seo_pair=True,
        renders_as_page=True,
    ),
    "social_copy": Mode(
        kind="social_copy",
        prompt="writer.social",
        writes_body=False,
        plans_images=False,
        word_floor=False,
        seo_pair=False,
    ),
    "newsletter_edition": Mode(
        kind="newsletter_edition",
        prompt="writer.newsletter",
        writes_body=False,
        plans_images=False,
        word_floor=False,
        seo_pair=False,
    ),
    "site_copy": Mode(
        kind="site_copy",
        prompt="writer.page",
        writes_body=False,
        plans_images=False,
        word_floor=False,
        # The frozen site_copy contract carries title and excerpt, not a search
        # pair. Adding one is a contract change, not a prompt.
        seo_pair=False,
        renders_as_page=True,
    ),
    "collection_entry": Mode(
        kind="collection_entry",
        prompt="writer.collection",
        writes_body=False,
        plans_images=False,
        word_floor=False,
        # The entry's fields are the destination's: a search pair and a slug are
        # the collection's business, not this document's.
        seo_pair=False,
        renders_as_page=False,
    ),
}


def mode(kind: str) -> Mode:
    """The mode for a deliverable kind. An unknown kind is a contract error."""
    try:
        return MODES[kind]
    except KeyError as exc:
        raise DeliverableError(f"unknown deliverable: {kind!r}") from exc


def load_schemas() -> dict[str, dict[str, Any]]:
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(CONTRACTS.glob("*.json"))
    }


SCHEMAS: dict[str, dict[str, Any]] = load_schemas()


def schema(kind: str) -> dict[str, Any]:
    try:
        return SCHEMAS[kind]
    except KeyError as exc:
        raise DeliverableError(f"unknown deliverable: {kind!r}") from exc


# -- a small JSON-Schema subset ---------------------------------------------
#
# The schemas are frozen as JSON so a caller can vendor them, and validated here
# without a dependency. The subset is deliberate: type, required, properties,
# items, enum, minLength, minItems, and a closed object. Anything a schema needs
# beyond that is a validator change, which is the point of keeping it small.

_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (int, float),
}


def _check(schema_node: dict[str, Any], value: Any, path: str) -> None:
    expected = schema_node.get("type")
    if expected:
        python_type = _TYPES.get(expected)
        if python_type is None:
            raise DeliverableError(f"{path}: unsupported schema type {expected!r}")
        if expected in {"integer", "number"} and isinstance(value, bool):
            raise DeliverableError(f"{path}: expected {expected}, got boolean")
        if not isinstance(value, python_type):
            raise DeliverableError(
                f"{path}: expected {expected}, got {type(value).__name__}"
            )
    enum = schema_node.get("enum")
    if enum is not None and value not in enum:
        raise DeliverableError(f"{path}: {value!r} is not one of {enum}")
    if isinstance(value, str) and "minLength" in schema_node:
        if len(value) < int(schema_node["minLength"]):
            raise DeliverableError(
                f"{path}: shorter than {schema_node['minLength']} characters"
            )
    if isinstance(value, list):
        if "minItems" in schema_node and len(value) < int(schema_node["minItems"]):
            raise DeliverableError(
                f"{path}: needs at least {schema_node['minItems']} item(s)"
            )
        item_schema = schema_node.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                _check(item_schema, item, f"{path}[{index}]")
    if isinstance(value, dict):
        for name in schema_node.get("required") or ():
            if name not in value:
                raise DeliverableError(f"{path}: missing required field {name!r}")
        properties = schema_node.get("properties") or {}
        for name, child in properties.items():
            if name in value:
                _check(child, value[name], f"{path}.{name}")
        # A closed object rejects what its shape does not name. Only a schema
        # that says so is closed; a schema that says nothing keeps accepting
        # extra fields, exactly as JSON Schema means.
        if schema_node.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                raise DeliverableError(
                    f"{path}: unexpected field(s) "
                    + ", ".join(repr(name) for name in unknown)
                )


def validate(kind: str, document: dict[str, Any]) -> None:
    """Raise :class:`DeliverableError` unless this is a document of ``kind``."""
    if not isinstance(document, dict):
        raise DeliverableError(f"{kind}: a document is an object")
    declared = document.get("kind")
    if declared != kind:
        raise DeliverableError(
            f"document says kind {declared!r}, schema is for {kind!r}"
        )
    _check(schema(kind), document, kind)


# -- building a document from an artifact ------------------------------------


def _sections_from_body(body: str) -> list[dict[str, Any]]:
    """A guide's sections, from the headings a draft already has.

    The structured guide path supplies richer sections with passage references.
    A body-only guide still yields an honest structure: sections come from its
    headings and their paragraphs carry no source ids rather than invented ones.
    """
    from .guides import sections_from_body

    return sections_from_body(body)


def _article_document(artifact: Any) -> dict[str, Any]:
    return {
        "schemaVersion": SCHEMA_VERSION,
        "kind": "article",
        "locale": artifact.locale,
        "title": artifact.title,
        "dek": artifact.dek,
        "slug": artifact.slug,
        "body_markdown": artifact.body_markdown,
        "outline": list(artifact.outline),
        "excerpt": artifact.excerpt,
        "meta_title": artifact.meta_title,
        "meta_description": artifact.meta_description,
        "primary_keyword": artifact.primary_keyword,
        "tags": list(artifact.tags),
        "category": artifact.category,
        "quote_pull": artifact.quote_pull,
        "sources": [
            {"id": source.id, "url": source.url, "sha256": source.sha256}
            for source in artifact.sources
        ],
        "claims": [
            {
                "text": claim.text,
                "quote": claim.quote,
                "source_id": claim.source_id,
                "verdict": claim.verdict,
                "support": claim.support,
            }
            for claim in artifact.claims
        ],
        "assets": list(artifact.assets),
    }


def _guide_document(artifact: Any) -> dict[str, Any]:
    supplied = artifact.document.get("sections") if isinstance(artifact.document, dict) else None
    if supplied is None:
        supplied = _sections_from_body(artifact.body_markdown)
    return {
        "schemaVersion": SCHEMA_VERSION,
        "kind": "guide",
        "locale": artifact.locale,
        "title": artifact.title,
        "dek": artifact.dek,
        "slug": artifact.slug,
        "summary": artifact.excerpt,
        "sections": supplied,
    }


def _declared_image(image: Any) -> bool:
    """Whether an image is an asset the caller declared, or the empty default.

    ``SocialArtifact`` always carries an ``image`` field, so an artifact with no
    picture holds a placeholder. Documenting that placeholder would tell a
    renderer the post has a picture with no asset id, no provenance and no alt
    text; the honest document lists no image at all.
    """
    return bool(
        str(getattr(image, "asset_id", "") or "").strip()
        or str(getattr(image, "credit", "") or "").strip()
        or str(getattr(image, "alt", "") or "").strip()
        or getattr(image, "provenance", "none") != "none"
    )


def _social_document(artifact: Any) -> dict[str, Any]:
    social = artifact.social
    if social is None:
        raise DeliverableError("a social_copy artifact carries no social surface")
    images = social.images or [social.image]
    return {
        "schemaVersion": SCHEMA_VERSION,
        "kind": "social_copy",
        "locale": social.locale,
        "channel": social.channel,
        "kicker": social.kicker,
        "headline": social.headline,
        "subline": social.subline,
        "caption": social.caption,
        "facts": [fact.model_dump() for fact in social.facts],
        "page_url": social.page_url,
        "images": [image.model_dump() for image in images if _declared_image(image)],
    }


def _field_document(artifact: Any, kind: str, required: tuple[str, ...]) -> dict[str, Any]:
    supplied = artifact.document if isinstance(artifact.document, dict) else {}
    document = {
        "schemaVersion": SCHEMA_VERSION,
        "kind": kind,
        "locale": artifact.locale,
        "title": artifact.title,
        "excerpt": artifact.excerpt,
    }
    for name in required:
        document[name] = supplied.get(name, [] if name in {"items", "fields"} else "")
    if kind == "newsletter_edition":
        document["intro"] = supplied.get("intro", artifact.dek or artifact.excerpt)
    return document


def _collection_document(artifact: Any) -> dict[str, Any]:
    """A collection entry: the destination's slots, and the schema they came from.

    A site_copy document is a page's own copy. This one is one item in someone
    else's collection, so it carries the schema revision the slots were read
    from when the artifact has it: an entry is only valid against the collection
    it was written for. The schema is omitted rather than invented when the
    caller named none.
    """
    supplied = artifact.document if isinstance(artifact.document, dict) else {}
    document = {
        "schemaVersion": SCHEMA_VERSION,
        "kind": "collection_entry",
        "locale": artifact.locale,
        "title": artifact.title,
        "fields": supplied.get("fields", []),
    }
    for name in ("schemaId", "schemaRevision"):
        value = supplied.get(name)
        if value not in (None, ""):
            document[name] = value
    return document


def inner_document(artifact: Any, kind: str) -> dict[str, Any]:
    if kind == "article":
        return _article_document(artifact)
    if kind == "guide":
        return _guide_document(artifact)
    if kind == "social_copy":
        return _social_document(artifact)
    if kind == "newsletter_edition":
        return _field_document(artifact, kind, ("items",))
    if kind == "site_copy":
        return _field_document(artifact, kind, ("fields",))
    if kind == "collection_entry":
        return _collection_document(artifact)
    raise DeliverableError(f"no document builder for {kind!r}")


def document_for(artifact: Any) -> dict[str, Any]:
    """The destination-agnostic document this artifact is.

    A localisation wraps the target-shaped document and names its parent; any
    other artifact is the target shape directly. The result is validated against
    the frozen schema before it is stored, so a shape that drifts fails at the
    point it is produced rather than in a destination.
    """
    kind = artifact.deliverable or "article"
    if artifact.social is not None and kind == "article":
        # A social surface is a social_copy document even if the caller did not
        # label it; there is no article with a social surface.
        kind = "social_copy"
    if artifact.role == "localisation":
        if not artifact.parent_hash.strip():
            raise DeliverableError(
                "a localisation names the artifact hash it translates; "
                "no parent was declared"
            )
        inner = inner_document(artifact, kind)
        validate(kind, inner)
        parent = {"artifact_hash": artifact.parent_hash}
        parent_locale = _parent_locale(artifact)
        if parent_locale:
            parent["locale"] = parent_locale
        document = {
            "schemaVersion": SCHEMA_VERSION,
            "kind": "translation",
            "locale": artifact.locale,
            "parent": parent,
            "targetKind": kind,
            "document": inner,
        }
        validate("translation", document)
        return document
    document = inner_document(artifact, kind)
    validate(kind, document)
    return document


def _parent_locale(artifact: Any) -> str:
    editorial = artifact.editorial or {}
    return str(editorial.get("parent_locale") or "")


def apply(artifact: Any) -> Any:
    """Give an artifact its typed document, or fail with the reason."""
    artifact.document = document_for(artifact)
    return artifact
