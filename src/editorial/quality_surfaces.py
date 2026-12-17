"""Deterministic inventory of reader-visible surfaces (``surfaces/1``).

This module is deliberately isolated: it produces an inventory and a digest of
what a reader can see on an :class:`~editorial.models.Artifact`, and nothing in
the pipeline calls it yet. The inventory is not a semantic verification result,
and a digest only says that two inventories contain the same reader-visible
values. It never says those values are true, supported or safe to publish.

The inventory covers:

* legacy artifact fields (title, dek, slug, body, excerpt, meta, tags, category,
  quote_pull);
* the typed ``document``, validated with the existing deliverable contracts and
  traversed by contract kind (article, guide, newsletter edition, site copy,
  collection entry, social copy and translation wrappers);
* social reader-visible copy on ``artifact.social``;
* asset alt/caption/credit/link fields from ``artifact.assets`` and typed
  document assets;
* typed collection/site slots, preserving exact scalar types (including numeric
  values and booleans) rather than coercing them to text.

Every surface has a stable RFC 6901 JSON-pointer path, exact value and JSON
type. Order is preserved. Paths and values use canonical JSON for the SHA-256
digest, which also binds the schema version, locale and deliverable.

Writer claims, evidence, sources, source references and social claim/research
records are excluded from the inventory and the digest. Unknown shapes are never
silently treated as covered: they appear explicitly in ``coverage.unsupported``
or ``coverage.invalid`` and make ``coverage.complete`` false.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from . import deliverables
from .models import Artifact

SURFACES_VERSION = "surfaces/1"

_LEGACY_SCALARS = (
    "title",
    "dek",
    "slug",
    "body_markdown",
    "excerpt",
    "meta_title",
    "meta_description",
    "primary_keyword",
    "category",
    "quote_pull",
)
_LEGACY_LISTS = ("tags", "outline")

_ARTICLE_SCALARS = (
    "title",
    "dek",
    "slug",
    "body_markdown",
    "excerpt",
    "meta_title",
    "meta_description",
    "primary_keyword",
    "category",
    "quote_pull",
)
_ARTICLE_LISTS = ("outline", "tags")
_GUIDE_SCALARS = ("title", "dek", "slug", "summary")
_NEWSLETTER_SCALARS = ("title", "intro")
_SITE_COPY_SCALARS = ("title", "excerpt")
_COLLECTION_SCALARS = ("title",)
_SOCIAL_SCALARS = ("kicker", "headline", "subline", "caption", "page_url")

_VISIBLE_ASSET_KEYS = (
    "alt",
    "alt_text",
    "caption",
    "credit",
    "url",
    "credit_url",
    "photo_url",
    "link",
    "href",
    "links",
)
_KNOWN_NON_VISIBLE_ASSET_KEYS = {
    "id",
    "role",
    "source",
    "photo_id",
    "width",
    "height",
    "query",
    "anchor",
    "media_id",
}


class SurfacesError(ValueError):
    """The supplied object is not an artifact/inventory this module understands."""


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _token(value: Any) -> str:
    """RFC 6901 escaping for one JSON-pointer reference token."""
    return str(value).replace("~", "~0").replace("/", "~1")


def _pointer(base: str, *parts: Any) -> str:
    path = base
    for part in parts:
        path += "/" + _token(part)
    return path


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _coverage_entry(path: str, reason: str, detail: str) -> dict[str, Any]:
    return {"path": path, "reason": reason, "detail": detail}


def _is_empty_scalar(value: Any) -> bool:
    return value is None or value == ""


def _add_surface(
    surfaces: list[dict[str, Any]],
    path: str,
    value: Any,
    *,
    slot: str | None = None,
) -> bool:
    """Add one scalar surface. Return False for a non-scalar/non-finite value."""
    if _is_empty_scalar(value):
        return True
    if isinstance(value, bool):
        surface_type = "boolean"
    elif isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return False
        surface_type = "number"
    elif isinstance(value, str):
        surface_type = "string"
    elif value is None:
        surface_type = "null"
    else:
        return False
    entry: dict[str, Any] = {
        "path": path,
        "type": surface_type,
        "value": value,
    }
    if slot is not None:
        entry["slot"] = slot
    surfaces.append(entry)
    return True


def _add_scalar_field(
    surfaces: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
    source: Any,
    key: str,
    path: str,
    *,
    getter=None,
) -> None:
    if getter is None:
        if not isinstance(source, dict) or key not in source:
            return
        value = source[key]
    else:
        value = getter(key)
        if value is None:
            return
    if not _add_surface(surfaces, path, value):
        if isinstance(value, (list, dict)):
            invalid.append(
                _coverage_entry(
                    path,
                    "scalar_expected",
                    f"expected a scalar value, got {_json_type(value)}",
                )
            )
        else:
            invalid.append(
                _coverage_entry(
                    path,
                    "non_finite_number",
                    "numeric surface must be finite JSON",
                )
            )


def _add_scalar_list(
    surfaces: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
    source: Any,
    key: str,
    path: str,
    *,
    getter=None,
) -> None:
    if getter is None:
        if not isinstance(source, dict) or key not in source:
            return
        value = source[key]
    else:
        value = getter(key)
    if value is None or value == []:
        return
    if not isinstance(value, list):
        invalid.append(
            _coverage_entry(
                path,
                "list_expected",
                f"expected a list, got {_json_type(value)}",
            )
        )
        return
    for index, item in enumerate(value):
        item_path = _pointer(path, index)
        if isinstance(item, (dict, list)):
            invalid.append(
                _coverage_entry(
                    item_path,
                    "scalar_expected",
                    f"expected a scalar item, got {_json_type(item)}",
                )
            )
            continue
        if not _add_surface(surfaces, item_path, item):
            invalid.append(
                _coverage_entry(
                    item_path,
                    "non_finite_number",
                    "numeric surface must be finite JSON",
                )
            )


def _extract_assets(
    assets: Any,
    base: str,
    surfaces: list[dict[str, Any]],
    unsupported: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    if assets is None or assets == []:
        return
    if not isinstance(assets, list):
        invalid.append(
            _coverage_entry(
                base,
                "list_expected",
                f"expected a list of assets, got {_json_type(assets)}",
            )
        )
        return
    for index, asset in enumerate(assets):
        asset_path = _pointer(base, index)
        if not isinstance(asset, dict):
            invalid.append(
                _coverage_entry(
                    asset_path,
                    "asset_object_expected",
                    f"expected an asset object, got {_json_type(asset)}",
                )
            )
            continue
        visible_keys = [key for key in _VISIBLE_ASSET_KEYS if key in asset]
        unknown_keys = sorted(
            key
            for key in asset
            if key not in _VISIBLE_ASSET_KEYS
            and key not in _KNOWN_NON_VISIBLE_ASSET_KEYS
        )
        for key in visible_keys:
            value = asset[key]
            child = _pointer(asset_path, key)
            if isinstance(value, (dict, list)):
                _extract_scalar_tree(value, child, surfaces, unsupported, invalid)
            elif not _add_surface(surfaces, child, value):
                invalid.append(
                    _coverage_entry(
                        child,
                        "non_finite_number",
                        "numeric asset surface must be finite JSON",
                    )
                )
        for key in unknown_keys:
            child = _pointer(asset_path, key)
            unsupported.append(
                _coverage_entry(
                    child,
                    "unknown_asset_field",
                    f"asset field {key!r} is not covered by surfaces/1",
                )
            )


def _extract_scalar_tree(
    value: Any,
    path: str,
    surfaces: list[dict[str, Any]],
    unsupported: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            child = value[key]
            child_path = _pointer(path, key)
            if isinstance(child, (dict, list)):
                _extract_scalar_tree(child, child_path, surfaces, unsupported, invalid)
            elif not _add_surface(surfaces, child_path, child):
                invalid.append(
                    _coverage_entry(
                        child_path,
                        "non_finite_number",
                        "numeric surface must be finite JSON",
                    )
                )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            child_path = _pointer(path, index)
            if isinstance(child, (dict, list)):
                _extract_scalar_tree(child, child_path, surfaces, unsupported, invalid)
            elif not _add_surface(surfaces, child_path, child):
                invalid.append(
                    _coverage_entry(
                        child_path,
                        "non_finite_number",
                        "numeric surface must be finite JSON",
                    )
                )
    else:
        if not _add_surface(surfaces, path, value):
            invalid.append(
                _coverage_entry(
                    path,
                    "non_finite_number",
                    "numeric surface must be finite JSON",
                )
            )


def _extract_typed_fields(
    document: Any,
    base: str,
    surfaces: list[dict[str, Any]],
    unsupported: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    if not isinstance(document, dict):
        return
    if not isinstance(document.get("fields"), list):
        return
    for index, field in enumerate(document["fields"]):
        field_path = _pointer(base, "fields", index)
        if not isinstance(field, dict):
            invalid.append(
                _coverage_entry(
                    field_path,
                    "field_object_expected",
                    f"expected a slot object, got {_json_type(field)}",
                )
            )
            continue
        slot = field.get("slot")
        if not isinstance(slot, str) or not slot:
            invalid.append(
                _coverage_entry(
                    _pointer(field_path, "slot"),
                    "slot_name_expected",
                    "typed slot needs a non-empty string slot name",
                )
            )
            slot = None
        if "value" not in field:
            invalid.append(
                _coverage_entry(
                    _pointer(field_path, "value"),
                    "slot_value_missing",
                    "typed slot has no value",
                )
            )
            continue
        value = field["value"]
        value_path = _pointer(field_path, "value")
        if isinstance(value, (dict, list)):
            invalid.append(
                _coverage_entry(
                    value_path,
                    "scalar_expected",
                    f"typed slot value must be scalar, got {_json_type(value)}",
                )
            )
            continue
        if not _add_surface(surfaces, value_path, value, slot=slot):
            invalid.append(
                _coverage_entry(
                    value_path,
                    "non_finite_number",
                    "numeric slot value must be finite JSON",
                )
            )


def _extract_guide_sections(
    document: dict[str, Any],
    base: str,
    surfaces: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    sections = document.get("sections")
    if sections is None or sections == []:
        return
    if not isinstance(sections, list):
        invalid.append(
            _coverage_entry(
                _pointer(base, "sections"),
                "list_expected",
                f"expected sections list, got {_json_type(sections)}",
            )
        )
        return
    for index, section in enumerate(sections):
        section_path = _pointer(base, "sections", index)
        if not isinstance(section, dict):
            invalid.append(
                _coverage_entry(
                    section_path,
                    "section_object_expected",
                    f"expected section object, got {_json_type(section)}",
                )
            )
            continue
        _add_scalar_field(
            surfaces, invalid, section, "heading", _pointer(section_path, "heading")
        )
        paragraphs = section.get("paragraphs")
        if paragraphs is None or paragraphs == []:
            continue
        if not isinstance(paragraphs, list):
            invalid.append(
                _coverage_entry(
                    _pointer(section_path, "paragraphs"),
                    "list_expected",
                    f"expected paragraphs list, got {_json_type(paragraphs)}",
                )
            )
            continue
        for p_index, paragraph in enumerate(paragraphs):
            paragraph_path = _pointer(section_path, "paragraphs", p_index)
            if not isinstance(paragraph, dict):
                invalid.append(
                    _coverage_entry(
                        paragraph_path,
                        "paragraph_object_expected",
                        f"expected paragraph object, got {_json_type(paragraph)}",
                    )
                )
                continue
            _add_scalar_field(
                surfaces,
                invalid,
                paragraph,
                "text",
                _pointer(paragraph_path, "text"),
            )


def _extract_newsletter_items(
    document: dict[str, Any],
    base: str,
    surfaces: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    items = document.get("items")
    if items is None or items == []:
        return
    if not isinstance(items, list):
        invalid.append(
            _coverage_entry(
                _pointer(base, "items"),
                "list_expected",
                f"expected items list, got {_json_type(items)}",
            )
        )
        return
    for index, item in enumerate(items):
        item_path = _pointer(base, "items", index)
        if not isinstance(item, dict):
            invalid.append(
                _coverage_entry(
                    item_path,
                    "item_object_expected",
                    f"expected item object, got {_json_type(item)}",
                )
            )
            continue
        for key in ("title", "url", "summary"):
            _add_scalar_field(
                surfaces, invalid, item, key, _pointer(item_path, key)
            )


def _extract_social_document(
    document: dict[str, Any],
    base: str,
    surfaces: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    for key in _SOCIAL_SCALARS:
        _add_scalar_field(
            surfaces, invalid, document, key, _pointer(base, key)
        )
    facts = document.get("facts")
    if isinstance(facts, list):
        for index, fact in enumerate(facts):
            fact_path = _pointer(base, "facts", index)
            if not isinstance(fact, dict):
                invalid.append(
                    _coverage_entry(
                        fact_path,
                        "fact_object_expected",
                        f"expected fact object, got {_json_type(fact)}",
                    )
                )
                continue
            for key in ("text", "source_url"):
                _add_scalar_field(
                    surfaces, invalid, fact, key, _pointer(fact_path, key)
                )
    elif facts not in (None, []):
        invalid.append(
            _coverage_entry(
                _pointer(base, "facts"),
                "list_expected",
                f"expected facts list, got {_json_type(facts)}",
            )
        )
    images = document.get("images")
    if images is None or images == []:
        return
    if not isinstance(images, list):
        invalid.append(
            _coverage_entry(
                _pointer(base, "images"),
                "list_expected",
                f"expected images list, got {_json_type(images)}",
            )
        )
        return
    for index, image in enumerate(images):
        image_path = _pointer(base, "images", index)
        if not isinstance(image, dict):
            invalid.append(
                _coverage_entry(
                    image_path,
                    "image_object_expected",
                    f"expected image object, got {_json_type(image)}",
                )
            )
            continue
        for key in ("alt", "credit"):
            _add_scalar_field(
                surfaces, invalid, image, key, _pointer(image_path, key)
            )


def _audit_document_schema(
    schema_node: dict[str, Any],
    value: Any,
    path: str,
    unsupported: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
    *,
    skip_keys: frozenset[str] = frozenset(),
) -> None:
    """Report unknown document fields instead of silently dropping them."""
    if not isinstance(schema_node, dict):
        return
    if isinstance(value, dict):
        properties = schema_node.get("properties")
        if not isinstance(properties, dict):
            return
        for key, child in value.items():
            child_path = _pointer(path, key)
            if key in skip_keys:
                continue
            if key not in properties:
                if schema_node.get("additionalProperties") is not False:
                    unsupported.append(
                        _coverage_entry(
                            child_path,
                            "unknown_document_field",
                            f"field {key!r} is not declared by the frozen contract",
                        )
                    )
                else:
                    invalid.append(
                        _coverage_entry(
                            child_path,
                            "unexpected_document_field",
                            f"field {key!r} is closed by the frozen contract",
                        )
                    )
                continue
            child_schema = properties[key]
            if isinstance(child_schema, dict):
                _audit_document_schema(
                    child_schema,
                    child,
                    child_path,
                    unsupported,
                    invalid,
                    skip_keys=frozenset({"source_ids", "claims", "sources"}),
                )
    elif isinstance(value, list):
        item_schema = schema_node.get("items")
        if not isinstance(item_schema, dict):
            return
        for index, item in enumerate(value):
            _audit_document_schema(
                item_schema,
                item,
                _pointer(path, index),
                unsupported,
                invalid,
                skip_keys=frozenset({"source_ids", "claims", "sources"}),
            )


def _extract_typed_target(
    kind: str,
    document: Any,
    base: str,
    surfaces: list[dict[str, Any]],
    unsupported: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    if kind == "article":
        for key in _ARTICLE_SCALARS:
            _add_scalar_field(
                surfaces, invalid, document, key, _pointer(base, key)
            )
        for key in _ARTICLE_LISTS:
            _add_scalar_list(
                surfaces, invalid, document, key, _pointer(base, key)
            )
        _extract_assets(
            document.get("assets"),
            _pointer(base, "assets"),
            surfaces,
            unsupported,
            invalid,
        )
    elif kind == "guide":
        for key in _GUIDE_SCALARS:
            _add_scalar_field(
                surfaces, invalid, document, key, _pointer(base, key)
            )
        _extract_guide_sections(document, base, surfaces, invalid)
    elif kind == "newsletter_edition":
        for key in _NEWSLETTER_SCALARS:
            _add_scalar_field(
                surfaces, invalid, document, key, _pointer(base, key)
            )
        _extract_newsletter_items(document, base, surfaces, invalid)
    elif kind == "site_copy":
        for key in _SITE_COPY_SCALARS:
            _add_scalar_field(
                surfaces, invalid, document, key, _pointer(base, key)
            )
        _extract_typed_fields(document, base, surfaces, unsupported, invalid)
    elif kind == "collection_entry":
        for key in _COLLECTION_SCALARS:
            _add_scalar_field(
                surfaces, invalid, document, key, _pointer(base, key)
            )
        _extract_typed_fields(document, base, surfaces, unsupported, invalid)
    elif kind == "social_copy":
        _extract_social_document(document, base, surfaces, invalid)


def _extract_document(
    artifact: Artifact,
    surfaces: list[dict[str, Any]],
    unsupported: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    deliverable = artifact.deliverable or "article"
    document = artifact.document

    if deliverable not in deliverables.KINDS:
        unsupported.append(
            _coverage_entry(
                "/document",
                "unknown_deliverable",
                f"deliverable {deliverable!r} has no surfaces/1 traversal",
            )
        )
        return

    if not document:
        if deliverable != "article":
            invalid.append(
                _coverage_entry(
                    "/document",
                    "missing_typed_document",
                    f"deliverable {deliverable!r} requires a typed document",
                )
            )
        return

    if not isinstance(document, dict):
        invalid.append(
            _coverage_entry(
                "/document",
                "invalid_typed_document",
                f"typed document must be an object, got {_json_type(document)}",
            )
        )
        return

    declared_kind = document.get("kind")
    if deliverable == "translation" or declared_kind == "translation":
        kind_to_check = "translation"
        try:
            deliverables.validate("translation", document)
        except deliverables.DeliverableError as exc:
            invalid.append(
                _coverage_entry(
                    "/document", "invalid_typed_document", str(exc)
                )
            )
        if declared_kind != "translation":
            invalid.append(
                _coverage_entry(
                    "/document",
                    "invalid_typed_document",
                    f"translation deliverable carries document kind {declared_kind!r}",
                )
            )
        _audit_document_schema(
            deliverables.schema("translation"),
            document,
            "/document",
            unsupported,
            invalid,
            skip_keys=frozenset({"parent"}),
        )
        target_kind = document.get("targetKind")
        inner = document.get("document")
        if not isinstance(target_kind, str) or target_kind not in deliverables.KINDS or target_kind == "translation":
            unsupported.append(
                _coverage_entry(
                    "/document/document",
                    "unknown_translation_target",
                    f"targetKind {target_kind!r} has no surfaces/1 traversal",
                )
            )
            return
        if not isinstance(inner, dict):
            invalid.append(
                _coverage_entry(
                    "/document/document",
                    "invalid_typed_document",
                    f"translation inner document must be an object, got {_json_type(inner)}",
                )
            )
            return
        try:
            deliverables.validate(target_kind, inner)
        except deliverables.DeliverableError as exc:
            invalid.append(
                _coverage_entry(
                    "/document/document", "invalid_typed_document", str(exc)
                )
            )
        _audit_document_schema(
            deliverables.schema(target_kind),
            inner,
            "/document/document",
            unsupported,
            invalid,
            skip_keys=frozenset({"claims", "sources"}),
        )
        _extract_typed_target(
            target_kind,
            inner,
            "/document/document",
            surfaces,
            unsupported,
            invalid,
        )
        return

    kind = deliverable
    try:
        deliverables.validate(kind, document)
    except deliverables.DeliverableError as exc:
        invalid.append(
            _coverage_entry("/document", "invalid_typed_document", str(exc))
        )
        # A known kind can still be inventoried best-effort when its kind
        # matches; e.g. a typed slot carrying a numeric value is visible text
        # even while the frozen schema says its value must be a string.
        if declared_kind != kind:
            return

    _audit_document_schema(
        deliverables.schema(kind),
        document,
        "/document",
        unsupported,
        invalid,
        skip_keys=frozenset({"claims", "sources"}),
    )
    _extract_typed_target(
        kind, document, "/document", surfaces, unsupported, invalid
    )


def _get(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _extract_social(
    artifact: Artifact,
    surfaces: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    social = artifact.social
    if social is None:
        return
    for key in _SOCIAL_SCALARS:
        value = _get(social, key)
        if value is not None:
            _add_scalar_field(
                surfaces, invalid, social, key, _pointer("/social", key),
                getter=lambda name, s=social: _get(s, name),
            )
    facts = _get(social, "facts")
    if isinstance(facts, list):
        for index, fact in enumerate(facts):
            fact_path = _pointer("/social", "facts", index)
            for key in ("text", "source_url"):
                value = _get(fact, key)
                if value is not None:
                    _add_scalar_field(
                        surfaces,
                        invalid,
                        fact,
                        key,
                        _pointer(fact_path, key),
                        getter=lambda name, f=fact: _get(f, name),
                    )
    images = _get(social, "images")
    if isinstance(images, list) and images:
        for index, image in enumerate(images):
            image_path = _pointer("/social", "images", index)
            for key in ("alt", "credit"):
                value = _get(image, key)
                if value is not None:
                    _add_scalar_field(
                        surfaces,
                        invalid,
                        image,
                        key,
                        _pointer(image_path, key),
                        getter=lambda name, i=image: _get(i, name),
                    )
    else:
        image = _get(social, "image")
        if image is not None:
            for key in ("alt", "credit"):
                value = _get(image, key)
                if value is not None:
                    _add_scalar_field(
                        surfaces,
                        invalid,
                        image,
                        key,
                        _pointer("/social", "image", key),
                        getter=lambda name, i=image: _get(i, name),
                    )


def _digest_payload(
    locale: str,
    deliverable: str,
    surfaces: list[dict[str, Any]],
    coverage: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schemaVersion": SURFACES_VERSION,
        "locale": locale,
        "deliverable": deliverable,
        "surfaces": surfaces,
        "coverage": coverage,
    }


def _digest_inventory(inventory: dict[str, Any]) -> str:
    payload = _digest_payload(
        str(inventory.get("locale", "")),
        str(inventory.get("deliverable", "")),
        list(inventory.get("surfaces", [])),
        dict(inventory.get("coverage", {})),
    )
    return "sha256:" + hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()


def inventory_artifact(artifact: Artifact) -> dict[str, Any]:
    """Return the deterministic ``surfaces/1`` inventory for one artifact.

    The result contains ``locale``, ``deliverable``, ordered ``surfaces`` and
    explicit ``coverage`` (unsupported/invalid entries), plus ``digest``.
    """
    if not isinstance(artifact, Artifact):
        raise SurfacesError("inventory_artifact expects editorial.models.Artifact")

    locale = artifact.locale
    deliverable = artifact.deliverable or "article"
    surfaces: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []

    for field in _LEGACY_SCALARS:
        _add_scalar_field(
            surfaces,
            invalid,
            artifact,
            field,
            _pointer("", field),
            getter=lambda name: getattr(artifact, name, None),
        )
    for field in _LEGACY_LISTS:
        _add_scalar_list(
            surfaces,
            invalid,
            artifact,
            field,
            _pointer("", field),
            getter=lambda name: getattr(artifact, name, None),
        )
    _extract_assets(
        artifact.assets, "/assets", surfaces, unsupported, invalid
    )
    _extract_social(artifact, surfaces, invalid)
    _extract_document(artifact, surfaces, unsupported, invalid)

    def _dedupe(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[tuple[str, str, str]] = set()
        result: list[dict[str, Any]] = []
        for item in items:
            key = (
                str(item.get("path", "")),
                str(item.get("reason", "")),
                str(item.get("detail", "")),
            )
            if key in seen:
                continue
            seen.add(key)
            result.append(item)
        return result

    unsupported = _dedupe(unsupported)
    invalid = _dedupe(invalid)
    coverage = {
        "valid": not invalid,
        "complete": not invalid and not unsupported,
        "unsupported": unsupported,
        "invalid": invalid,
    }
    digest = "sha256:" + hashlib.sha256(
        _canonical_json(
            _digest_payload(locale, deliverable, surfaces, coverage)
        ).encode("utf-8")
    ).hexdigest()
    return {
        "schemaVersion": SURFACES_VERSION,
        "locale": locale,
        "deliverable": deliverable,
        "surfaces": surfaces,
        "coverage": coverage,
        "digest": digest,
    }


def inventory_surfaces(artifact: Artifact) -> dict[str, Any]:
    """Alias for :func:`inventory_artifact`."""
    return inventory_artifact(artifact)


def surfaces_digest(artifact_or_inventory: Artifact | dict[str, Any]) -> str:
    """Return the SHA-256 digest of an artifact's ``surfaces/1`` inventory."""
    if isinstance(artifact_or_inventory, Artifact):
        return inventory_artifact(artifact_or_inventory)["digest"]
    if isinstance(artifact_or_inventory, dict):
        if artifact_or_inventory.get("schemaVersion") != SURFACES_VERSION:
            raise SurfacesError("inventory schemaVersion must be surfaces/1")
        return _digest_inventory(artifact_or_inventory)
    raise SurfacesError("surfaces_digest expects an Artifact or surfaces/1 inventory")


def canonical_surfaces_json(artifact_or_inventory: Artifact | dict[str, Any]) -> str:
    """Canonical JSON for the digest-bound ``surfaces/1`` payload."""
    if isinstance(artifact_or_inventory, Artifact):
        inventory = inventory_artifact(artifact_or_inventory)
    elif isinstance(artifact_or_inventory, dict):
        inventory = artifact_or_inventory
    else:
        raise SurfacesError(
            "canonical_surfaces_json expects an Artifact or surfaces/1 inventory"
        )
    return _canonical_json(
        _digest_payload(
            str(inventory.get("locale", "")),
            str(inventory.get("deliverable", "")),
            list(inventory.get("surfaces", [])),
            dict(inventory.get("coverage", {})),
        )
    )
