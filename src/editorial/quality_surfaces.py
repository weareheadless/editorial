"""Deterministic inventory of reader-visible surfaces (``surfaces/1``).

Isolated module: nothing in the pipeline calls it yet. An inventory/digest is
content identity, never semantic verification or support for a statement.

Typed documents are validated with :mod:`editorial.deliverables` and traversed
from the frozen contract schemas themselves, so new contract fields do not need
a hand-written per-format walker. Reader-visible values are collected through
one recursive scalar walker; only legacy fields, social copy and assets have
small explicit mappings. Claims, evidence, sources, source ids and research are
excluded from both the inventory and the digest.

Every surface carries a stable RFC 6901 JSON-pointer path, exact value and JSON
type. Order, locale and deliverable are bound into the SHA-256 canonical digest.
Unknown shapes, unknown nested fields and malformed documents fail closed in
explicit coverage instead of silently disappearing.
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

# Explicitly never checker inputs, even if a contract carries them.
_EXCLUDED_DOCUMENT_KEYS = frozenset(
    {
        "schemaVersion",
        "kind",
        "locale",
        "parent",
        "targetKind",
        "channel",
        "schemaId",
        "schemaRevision",
        "claims",
        "sources",
        "source_ids",
        "research",
        "evidence",
        "uncited",
        "document",
    }
)

_ASSET_VISIBLE_KEYS = (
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
_ASSET_KNOWN_NON_VISIBLE_KEYS = frozenset(
    {
        "id",
        "role",
        "source",
        "photo_id",
        "asset_id",
        "provenance",
        "width",
        "height",
        "query",
        "anchor",
        "media_id",
    }
)
_SOCIAL_IMAGE_VISIBLE_KEYS = ("alt", "credit")

_SOCIAL_SCALARS = ("kicker", "headline", "subline", "caption", "page_url")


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


def _pointer(base: str, *parts: Any) -> str:
    path = base
    for part in parts:
        token = str(part).replace("~", "~0").replace("/", "~1")
        path += "/" + token
    return path


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _entry(path: str, reason: str, detail: str) -> dict[str, Any]:
    return {"path": path, "reason": reason, "detail": detail}


def _add_surface(
    surfaces: list[dict[str, Any]],
    path: str,
    value: Any,
    *,
    slot: str | None = None,
) -> bool:
    if value is None or value == "":
        return True
    if isinstance(value, bool):
        surface_type = "boolean"
    elif isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return False
        surface_type = "number"
    elif isinstance(value, str):
        surface_type = "string"
    else:
        return False
    item: dict[str, Any] = {"path": path, "type": surface_type, "value": value}
    if slot is not None:
        item["slot"] = slot
    surfaces.append(item)
    return True


def _add_scalar(
    surfaces: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
    value: Any,
    path: str,
    *,
    slot: str | None = None,
) -> None:
    if isinstance(value, (dict, list)):
        invalid.append(
            _entry(
                path,
                "scalar_expected",
                f"expected a scalar value, got {_json_type(value)}",
            )
        )
        return
    if not _add_surface(surfaces, path, value, slot=slot):
        invalid.append(
            _entry(path, "non_finite_number", "numeric surface must be finite JSON")
        )


def _add_list_of_scalars(
    surfaces: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
    values: Any,
    path: str,
) -> None:
    if values is None or values == []:
        return
    if not isinstance(values, list):
        invalid.append(
            _entry(path, "list_expected", f"expected a list, got {_json_type(values)}")
        )
        return
    for index, value in enumerate(values):
        _add_scalar(surfaces, invalid, value, _pointer(path, index))


def _add_field(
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
    if isinstance(value, list) and key in {"tags", "outline"}:
        _add_list_of_scalars(surfaces, invalid, value, path)
        return
    _add_scalar(surfaces, invalid, value, path)


def _walk_scalar_tree(
    value: Any,
    path: str,
    surfaces: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            _walk_scalar_tree(value[key], _pointer(path, key), surfaces, invalid)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _walk_scalar_tree(item, _pointer(path, index), surfaces, invalid)
    else:
        _add_scalar(surfaces, invalid, value, path)


def _extract_assets(
    assets: Any,
    base: str,
    surfaces: list[dict[str, Any]],
    unsupported: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
    *,
    visible_keys: tuple[str, ...] = _ASSET_VISIBLE_KEYS,
) -> None:
    if assets is None or assets == []:
        return
    if not isinstance(assets, list):
        invalid.append(
            _entry(base, "list_expected", f"expected assets list, got {_json_type(assets)}")
        )
        return
    for index, asset in enumerate(assets):
        asset_path = _pointer(base, index)
        if not isinstance(asset, dict):
            invalid.append(
                _entry(
                    asset_path,
                    "asset_object_expected",
                    f"expected an asset object, got {_json_type(asset)}",
                )
            )
            continue
        for key in visible_keys:
            if key not in asset:
                continue
            value = asset[key]
            child = _pointer(asset_path, key)
            if isinstance(value, (dict, list)):
                _walk_scalar_tree(value, child, surfaces, invalid)
            else:
                _add_scalar(surfaces, invalid, value, child)
        for key in sorted(asset, key=str):
            if key in visible_keys or key in _ASSET_KNOWN_NON_VISIBLE_KEYS:
                continue
            unsupported.append(
                _entry(
                    _pointer(asset_path, key),
                    "unknown_asset_field",
                    f"asset field {key!r} is not covered by surfaces/1",
                )
            )


def _extract_legacy(
    artifact: Artifact,
    surfaces: list[dict[str, Any]],
    unsupported: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    for field in _LEGACY_SCALARS + _LEGACY_LISTS:
        _add_field(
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
            _add_scalar(surfaces, invalid, value, _pointer("/social", key))
    facts = _get(social, "facts")
    if isinstance(facts, list):
        for index, fact in enumerate(facts):
            fact_path = _pointer("/social", "facts", index)
            for key in ("text", "source_url"):
                value = _get(fact, key)
                if value is not None:
                    _add_scalar(
                        surfaces, invalid, value, _pointer(fact_path, key)
                    )
    images = _get(social, "images")
    if isinstance(images, list) and images:
        for index, image in enumerate(images):
            image_path = _pointer("/social", "images", index)
            for key in _SOCIAL_IMAGE_VISIBLE_KEYS:
                value = _get(image, key)
                if value is not None:
                    _add_scalar(
                        surfaces, invalid, value, _pointer(image_path, key)
                    )
    else:
        image = _get(social, "image")
        if image is not None:
            for key in _SOCIAL_IMAGE_VISIBLE_KEYS:
                value = _get(image, key)
                if value is not None:
                    _add_scalar(
                        surfaces,
                        invalid,
                        value,
                        _pointer("/social", "image", key),
                    )


def _is_slot_item_schema(schema_node: dict[str, Any]) -> bool:
    properties = schema_node.get("properties")
    return isinstance(properties, dict) and set(properties) == {"slot", "value"}


def _extract_slot_array(
    values: list[Any],
    base: str,
    surfaces: list[dict[str, Any]],
    unsupported: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    for index, field in enumerate(values):
        field_path = _pointer(base, index)
        if not isinstance(field, dict):
            invalid.append(
                _entry(
                    field_path,
                    "field_object_expected",
                    f"expected a slot object, got {_json_type(field)}",
                )
            )
            continue
        for key in field:
            if key not in {"slot", "value"}:
                unsupported.append(
                    _entry(
                        _pointer(field_path, key),
                        "unknown_slot_field",
                        f"slot field {key!r} is not covered by surfaces/1",
                    )
                )
        slot = field.get("slot")
        if not isinstance(slot, str) or not slot:
            invalid.append(
                _entry(
                    _pointer(field_path, "slot"),
                    "slot_name_expected",
                    "typed slot needs a non-empty string slot name",
                )
            )
            slot = None
        if "value" not in field:
            invalid.append(
                _entry(
                    _pointer(field_path, "value"),
                    "slot_value_missing",
                    "typed slot has no value",
                )
            )
            continue
        _add_scalar(
            surfaces,
            invalid,
            field["value"],
            _pointer(field_path, "value"),
            slot=slot,
        )


def _walk_schema(
    schema_node: dict[str, Any],
    value: Any,
    path: str,
    surfaces: list[dict[str, Any]],
    unsupported: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    """Traverse one typed document value using the frozen contract schema."""
    schema_type = schema_node.get("type")
    properties = schema_node.get("properties")

    if schema_type == "object" or isinstance(properties, dict):
        if not isinstance(value, dict):
            invalid.append(
                _entry(
                    path,
                    "object_expected",
                    f"expected an object, got {_json_type(value)}",
                )
            )
            return
        if not isinstance(properties, dict):
            if value:
                unsupported.append(
                    _entry(
                        path,
                        "unknown_object_shape",
                        "open object has no contract fields for surfaces/1",
                    )
                )
            return
        for key, child_schema in properties.items():
            if key in _EXCLUDED_DOCUMENT_KEYS or key not in value:
                continue
            child_path = _pointer(path, key)
            if key == "assets":
                _extract_assets(
                    value[key], child_path, surfaces, unsupported, invalid
                )
            elif key == "images":
                _extract_assets(
                    value[key],
                    child_path,
                    surfaces,
                    unsupported,
                    invalid,
                    visible_keys=_SOCIAL_IMAGE_VISIBLE_KEYS,
                )
            else:
                _walk_schema(
                    child_schema,
                    value[key],
                    child_path,
                    surfaces,
                    unsupported,
                    invalid,
                )
        for key in value:
            if key in properties or key in _EXCLUDED_DOCUMENT_KEYS:
                continue
            child_path = _pointer(path, key)
            if schema_node.get("additionalProperties") is False:
                invalid.append(
                    _entry(
                        child_path,
                        "unexpected_document_field",
                        f"field {key!r} is closed by the frozen contract",
                    )
                )
            else:
                unsupported.append(
                    _entry(
                        child_path,
                        "unknown_document_field",
                        f"field {key!r} is not declared by the frozen contract",
                    )
                )
        return

    if schema_type == "array" or "items" in schema_node:
        if not isinstance(value, list):
            invalid.append(
                _entry(
                    path,
                    "list_expected",
                    f"expected a list, got {_json_type(value)}",
                )
            )
            return
        item_schema = schema_node.get("items")
        if isinstance(item_schema, dict) and _is_slot_item_schema(item_schema):
            _extract_slot_array(value, path, surfaces, unsupported, invalid)
            return
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                _walk_schema(
                    item_schema,
                    item,
                    _pointer(path, index),
                    surfaces,
                    unsupported,
                    invalid,
                )
        else:
            _add_list_of_scalars(surfaces, invalid, value, path)
        return

    if schema_type in {"string", "number", "integer", "boolean", "null"}:
        _add_scalar(surfaces, invalid, value, path)
        return

    # Schema without a usable scalar/object/array shape: fail closed rather
    # than dropping visible content silently.
    if isinstance(value, (dict, list)):
        unsupported.append(
            _entry(
                path,
                "unknown_schema_shape",
                f"contract schema has no traversal for {_json_type(value)}",
            )
        )
    else:
        _add_scalar(surfaces, invalid, value, path)


def _validate_and_walk(
    kind: str,
    document: Any,
    base: str,
    surfaces: list[dict[str, Any]],
    unsupported: list[dict[str, Any]],
    invalid: list[dict[str, Any]],
) -> None:
    try:
        deliverables.validate(kind, document)
    except deliverables.DeliverableError as exc:
        invalid.append(
            _entry(base, "invalid_typed_document", str(exc))
        )
    if isinstance(document, dict) and document.get("kind") == kind:
        _walk_schema(
            deliverables.schema(kind),
            document,
            base,
            surfaces,
            unsupported,
            invalid,
        )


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
            _entry(
                "/document",
                "unknown_deliverable",
                f"deliverable {deliverable!r} has no surfaces/1 traversal",
            )
        )
        return

    if not document:
        if deliverable != "article":
            invalid.append(
                _entry(
                    "/document",
                    "missing_typed_document",
                    f"deliverable {deliverable!r} requires a typed document",
                )
            )
        return

    if not isinstance(document, dict):
        invalid.append(
            _entry(
                "/document",
                "invalid_typed_document",
                f"typed document must be an object, got {_json_type(document)}",
            )
        )
        return

    declared_kind = document.get("kind")
    if deliverable == "translation" or declared_kind == "translation":
        _validate_and_walk("translation", document, "/document", surfaces, unsupported, invalid)
        if declared_kind != "translation":
            invalid.append(
                _entry(
                    "/document",
                    "invalid_typed_document",
                    f"translation deliverable carries document kind {declared_kind!r}",
                )
            )
        target_kind = document.get("targetKind")
        inner = document.get("document")
        if (
            not isinstance(target_kind, str)
            or target_kind not in deliverables.KINDS
            or target_kind == "translation"
        ):
            unsupported.append(
                _entry(
                    "/document/document",
                    "unknown_translation_target",
                    f"targetKind {target_kind!r} has no surfaces/1 traversal",
                )
            )
            return
        if not isinstance(inner, dict):
            invalid.append(
                _entry(
                    "/document/document",
                    "invalid_typed_document",
                    f"translation inner document must be an object, got {_json_type(inner)}",
                )
            )
            return
        _validate_and_walk(
            target_kind,
            inner,
            "/document/document",
            surfaces,
            unsupported,
            invalid,
        )
        return

    try:
        deliverables.validate(deliverable, document)
    except deliverables.DeliverableError as exc:
        invalid.append(
            _entry("/document", "invalid_typed_document", str(exc))
        )
        if declared_kind != deliverable:
            return
    _walk_schema(
        deliverables.schema(deliverable),
        document,
        "/document",
        surfaces,
        unsupported,
        invalid,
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


def inventory_artifact(artifact: Artifact) -> dict[str, Any]:
    """Return the deterministic ``surfaces/1`` inventory for one artifact."""
    if not isinstance(artifact, Artifact):
        raise SurfacesError("inventory_artifact expects editorial.models.Artifact")

    locale = artifact.locale
    deliverable = artifact.deliverable or "article"
    surfaces: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []

    _extract_legacy(artifact, surfaces, unsupported, invalid)
    _extract_social(artifact, surfaces, invalid)
    _extract_document(artifact, surfaces, unsupported, invalid)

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


def surfaces_digest(artifact_or_inventory: Artifact | dict[str, Any]) -> str:
    """Return the SHA-256 digest of an artifact's ``surfaces/1`` inventory."""
    if isinstance(artifact_or_inventory, Artifact):
        return inventory_artifact(artifact_or_inventory)["digest"]
    if isinstance(artifact_or_inventory, dict):
        if artifact_or_inventory.get("schemaVersion") != SURFACES_VERSION:
            raise SurfacesError("inventory schemaVersion must be surfaces/1")
        payload = _digest_payload(
            str(artifact_or_inventory.get("locale", "")),
            str(artifact_or_inventory.get("deliverable", "")),
            list(artifact_or_inventory.get("surfaces", [])),
            dict(artifact_or_inventory.get("coverage", {})),
        )
        return "sha256:" + hashlib.sha256(
            _canonical_json(payload).encode("utf-8")
        ).hexdigest()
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
