"""Independent claim extraction boundary over ``surfaces/1``.

The extractor sees only the reader-visible inventory: locale, deliverable,
digest and ordered typed surfaces. It never receives the writer's claims,
evidence, sources, provenance, model answers or instructions. Transport is
injected by the caller; this module makes no model or network calls.

Routing identity is trusted caller-pinned canonical metadata, separate from the
model JSON: the pin names the actual writer model+family and the expected
checker model+family. The transport supplies only the resolved checker metadata
and an explicit completion marker, which must match the pin; missing/unknown
families, aliases, same model or same family (even with different model names)
are rejected.

The raw response is parsed strictly (no duplicate/extra keys, no coercion, no
truncation, no stale digest, no incomplete finish). For each nonempty surface
the checker returns ordered segments with exact keys ``classification``,
``text`` and either ``assertions`` (assertive) or ``reason`` (nonassertive).
The checker supplies no offsets: code matches each segment ``text`` exactly and
sequentially from a cursor, permits only whitespace gaps between segments and
requires the segments to cover every non-whitespace part of the surface.
Offsets and literals are stored in the result, computed by code. Nonassertive
spans carry an explicit classification and reason; assertive segments may carry
multiple atomic assertions whose texts are exact literals inside the segment.

An extraction result is inventory coverage only. It never states truth,
support, approval or reviewability, and zero assertions is not approval.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Callable, Sequence

from ..models import Artifact
from ..quality_surfaces import inventory_artifact

REQUEST_VERSION = "extraction/1"
RESULT_VERSION = "extraction-result/1"
_REQUEST_KEYS = frozenset({"version", "digest", "locale", "deliverable", "surfaces"})
_RESPONSE_KEYS = frozenset({"version", "digest", "surfaces"})
_SURFACE_KEYS = frozenset({"path", "segments"})
_ASSERTIVE_KEYS = frozenset({"classification", "text", "assertions"})
_NONASSERTIVE_KEYS = frozenset({"classification", "text", "reason"})
_RECOMMENDATION_ASSERTION_KEYS = frozenset(
    {"classification", "text", "assertions"}
)
_RECOMMENDATION_REASON_KEYS = frozenset(
    {"classification", "text", "reason"}
)
_RECOMMENDATION_BOTH_KEYS = frozenset(
    {"classification", "text", "assertions", "reason"}
)
_ASSERTION_KEYS = frozenset({"text"})
_ENVELOPE_KEYS = frozenset({"raw", "routing"})
_ROUTING_KEYS = frozenset({"checker", "finish"})
_ENDPOINT_KEYS = frozenset({"model", "family"})
_UNKNOWN_FAMILIES = frozenset(
    {"unknown", "unspecified", "none", "n/a", "na", "-", "?", ""}
)
_TOKEN_LIMIT_FINISH = frozenset(
    {"token_limit", "length", "max_tokens", "truncated", "incomplete"}
)


class ExtractionError(ValueError):
    """The response, request, pin, routing or transport violated the boundary."""

    def __init__(self, code: str, detail: str = "", path: str | None = None):
        self.code = code
        self.detail = detail
        self.path = path
        super().__init__(f"{code}: {detail}" if detail else code)

    def blocker(self) -> dict[str, Any]:
        return {"code": self.code, "path": self.path, "detail": self.detail}


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ExtractionError("duplicate_key", "response contains a duplicate key")
        result[key] = value
    return result


def _load_json(raw: Any) -> Any:
    if type(raw) is not str:
        raise ExtractionError("wrong_type", "raw response must be a string")
    if not raw.strip():
        raise ExtractionError("malformed_json", "raw response is empty")
    try:
        return json.loads(raw, object_pairs_hook=_no_duplicates)
    except ExtractionError:
        raise
    except json.JSONDecodeError as exc:
        code = (
            "truncated_json"
            if exc.pos >= len(raw.rstrip()) or "Unterminated" in exc.msg
            else "malformed_json"
        )
        raise ExtractionError(code, "raw response is not valid complete JSON") from None


def _exact(
    value: Any,
    expected: frozenset[str] | set[str],
    path: str,
    label: str,
) -> dict[str, Any]:
    if type(value) is not dict:
        raise ExtractionError(
            "wrong_type", f"{label} must be an object", path
        )
    keys = set(value)
    if keys - expected:
        raise ExtractionError("extra_key", f"{label} has unexpected keys", path)
    if expected - keys:
        raise ExtractionError("missing_key", f"{label} is missing required keys", path)
    return value


def _require_string(value: Any, path: str, label: str) -> str:
    if type(value) is not str:
        raise ExtractionError("wrong_type", f"{label} must be a string", path)
    return value


def _require_int(value: Any, path: str, label: str) -> int:
    if type(value) is not int:
        raise ExtractionError("wrong_type", f"{label} must be an integer", path)
    return value


def _model_tail(model: str) -> str:
    return model.strip().casefold().rsplit("/", 1)[-1].strip()


def _validate_endpoint(value: Any, role: str) -> dict[str, str]:
    if type(value) is not dict:
        raise ExtractionError("wrong_type", f"{role} pin must be an object")
    extra = set(value) - _ENDPOINT_KEYS
    if extra:
        raise ExtractionError("extra_key", f"{role} pin has unexpected keys")
    family = value.get("family")
    if type(family) is not str or not family.strip():
        raise ExtractionError("missing_family", f"{role} family is missing")
    family = family.strip()
    if family.casefold() in _UNKNOWN_FAMILIES:
        raise ExtractionError("unknown_family", f"{role} family is unknown")
    model = value.get("model")
    if type(model) is not str or not model.strip():
        raise ExtractionError("missing_model", f"{role} model is missing")
    return {"model": model.strip(), "family": family}


def _validate_pin(pin: Any) -> dict[str, dict[str, str]]:
    if type(pin) is not dict:
        raise ExtractionError("wrong_type", "pin must be an object")
    extra = set(pin) - {"writer", "checker"}
    if extra:
        raise ExtractionError("extra_key", "pin has unexpected keys")
    if "writer" not in pin or "checker" not in pin:
        raise ExtractionError("missing_key", "pin needs writer and checker")
    writer = _validate_endpoint(pin["writer"], "writer")
    checker = _validate_endpoint(pin["checker"], "checker")
    if writer["family"].casefold() == checker["family"].casefold():
        raise ExtractionError(
            "same_family",
            "writer and checker pin share a model family",
        )
    if _model_tail(writer["model"]) == _model_tail(checker["model"]):
        raise ExtractionError(
            "same_model",
            "writer and checker pin resolve to the same model",
        )
    return {"writer": writer, "checker": checker}


def _validate_checker_metadata(value: Any, pin: dict[str, dict[str, str]]) -> dict[str, str]:
    if type(value) is not dict:
        raise ExtractionError("wrong_type", "checker routing metadata must be an object")
    extra = set(value) - _ENDPOINT_KEYS
    if extra:
        raise ExtractionError("extra_key", "checker routing metadata has unexpected keys")
    family = value.get("family")
    if type(family) is not str or not family.strip():
        raise ExtractionError("missing_family", "checker family is missing")
    family = family.strip()
    if family.casefold() in _UNKNOWN_FAMILIES:
        raise ExtractionError("unknown_family", "checker family is unknown")
    model = value.get("model")
    if type(model) is not str or not model.strip():
        raise ExtractionError("missing_model", "checker model is missing")
    model = model.strip()
    expected = pin["checker"]
    if model != expected["model"] or family != expected["family"]:
        raise ExtractionError(
            "checker_mismatch",
            "resolved checker metadata does not match the pinned checker",
        )
    return {"model": model, "family": family}


def _validate_routing(routing: Any, pin: dict[str, dict[str, str]]) -> dict[str, Any]:
    if type(routing) is not dict:
        raise ExtractionError("wrong_type", "transport routing must be an object")
    extra = set(routing) - _ROUTING_KEYS
    if extra:
        raise ExtractionError("extra_key", "transport routing has unexpected keys")
    if "finish" not in routing:
        raise ExtractionError("incomplete_transport", "transport finish marker is missing")
    finish = routing["finish"]
    if type(finish) is not str:
        raise ExtractionError("wrong_type", "transport finish marker must be a string")
    if finish in _TOKEN_LIMIT_FINISH:
        raise ExtractionError("token_limit", "transport stopped at the token limit")
    if finish != "complete":
        raise ExtractionError("incomplete_transport", "transport output is not complete")
    if "checker" not in routing:
        raise ExtractionError("missing_key", "transport routing has no checker metadata")
    checker = _validate_checker_metadata(routing["checker"], pin)
    return {"checker": checker, "finish": "complete"}


def _surface_text(surface: dict[str, Any]) -> str:
    surface_type = surface["type"]
    value = surface["value"]
    if surface_type == "string":
        if type(value) is not str:
            raise ExtractionError(
                "invalid_request", "string surface value must be a string", surface["path"]
            )
        return value
    if surface_type == "number":
        if type(value) is bool or type(value) not in (int, float):
            raise ExtractionError(
                "invalid_request", "number surface value must be numeric", surface["path"]
            )
        try:
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            raise ExtractionError(
                "invalid_request", "number surface is not finite JSON", surface["path"]
            ) from None
    if surface_type == "boolean":
        if type(value) is not bool:
            raise ExtractionError(
                "invalid_request", "boolean surface value must be boolean", surface["path"]
            )
        return "true" if value else "false"
    if surface_type == "null":
        if value is not None:
            raise ExtractionError(
                "invalid_request", "null surface value must be null", surface["path"]
            )
        return "null"
    raise ExtractionError(
        "invalid_request", "unknown surface type", surface["path"]
    )


def _validate_request(request: Any) -> dict[str, dict[str, Any]]:
    _exact(request, _REQUEST_KEYS, "/request", "request")
    if request["version"] != REQUEST_VERSION:
        raise ExtractionError("invalid_request", "request version is not supported", "/request")
    for key in ("digest", "locale", "deliverable"):
        _require_string(request[key], "/request", f"request.{key}")
        if not request[key]:
            raise ExtractionError("invalid_request", f"request.{key} is empty", "/request")
    surfaces = request["surfaces"]
    if type(surfaces) is not list:
        raise ExtractionError("wrong_type", "request.surfaces must be a list", "/request")
    by_path: dict[str, dict[str, Any]] = {}
    for surface in surfaces:
        path = "/request"
        if type(surface) is not dict:
            raise ExtractionError("wrong_type", "request surface must be an object", path)
        keys = set(surface)
        if keys - {"path", "type", "value", "slot"}:
            raise ExtractionError("extra_key", "request surface has unexpected keys", path)
        if not {"path", "type", "value"} <= keys:
            raise ExtractionError("missing_key", "request surface needs path/type/value", path)
        surface_path = _require_string(surface["path"], path, "surface.path")
        if not surface_path:
            raise ExtractionError("invalid_request", "surface path is empty", path)
        if surface_path in by_path:
            raise ExtractionError(
                "duplicate_request_path", "duplicate request path", path
            )
        _require_string(surface["type"], path, "surface.type")
        if "slot" in surface and type(surface["slot"]) is not str:
            raise ExtractionError("wrong_type", "surface.slot must be a string", path)
        if not _surface_text(surface):
            raise ExtractionError(
                "invalid_request", "request surface text is empty", path
            )
        by_path[surface_path] = surface
    return by_path


def _validate_segments(
    segments: Any, text: str, path: str
) -> list[dict[str, Any]]:
    if type(segments) is not list:
        raise ExtractionError("wrong_type", "segments must be a list", path)
    if not segments:
        raise ExtractionError("unchecked_span", "surface has no segments", path)
    result: list[dict[str, Any]] = []
    cursor = 0
    for index, raw_segment in enumerate(segments):
        label = f"segment {index}"
        if type(raw_segment) is not dict:
            raise ExtractionError("wrong_type", f"{label} must be an object", path)
        classification = raw_segment.get("classification")
        if type(classification) is not str or classification not in {
            "assertive",
            "nonassertive",
            "recommendation",
        }:
            raise ExtractionError(
                "invalid_classification",
                f"{label} classification must be assertive, nonassertive or recommendation",
                path,
            )
        if classification == "assertive":
            expected = _ASSERTIVE_KEYS
        elif classification == "nonassertive":
            expected = _NONASSERTIVE_KEYS
        else:
            raw_keys = frozenset(raw_segment) if type(raw_segment) is dict else frozenset()
            if raw_keys not in {
                _RECOMMENDATION_ASSERTION_KEYS,
                _RECOMMENDATION_REASON_KEYS,
                _RECOMMENDATION_BOTH_KEYS,
            }:
                if raw_keys - _RECOMMENDATION_BOTH_KEYS:
                    raise ExtractionError(
                        "extra_key", f"{label} has unexpected keys", path
                    )
                raise ExtractionError(
                    "missing_key", f"{label} is missing required keys", path
                )
            expected = raw_keys
        segment = _exact(raw_segment, expected, path, label)
        segment_text = _require_string(segment["text"], path, f"{label}.text")
        if not segment_text:
            raise ExtractionError(
                "invalid_segment", f"{label} text must be non-empty", path
            )
        start = text.find(segment_text, cursor)
        if start < 0:
            if text.find(segment_text) >= 0:
                raise ExtractionError(
                    "overlap", f"{label} overlaps a previous span", path
                )
            raise ExtractionError(
                "literal_mismatch",
                f"{label} text does not occur in the surface",
                path,
            )
        if text[cursor:start].strip():
            raise ExtractionError(
                "unchecked_span",
                "surface has an unchecked non-whitespace gap",
                path,
            )
        end = start + len(segment_text)
        if classification in {"assertive", "recommendation"}:
            parsed_assertions: list[dict[str, str]] = []
            if "assertions" in segment:
                assertions = segment["assertions"]
                if type(assertions) is not list:
                    raise ExtractionError(
                        "invalid_assertions",
                        f"{label} assertions must be a list",
                        path,
                    )
                if classification == "assertive" and not assertions:
                    raise ExtractionError(
                        "invalid_assertions",
                        f"{label} assertive segment needs at least one assertion",
                        path,
                    )
                for a_index, assertion in enumerate(assertions):
                    assertion_label = f"{label}.assertions[{a_index}]"
                    item = _exact(
                        assertion, _ASSERTION_KEYS, path, assertion_label
                    )
                    assertion_text = _require_string(
                        item["text"], path, f"{assertion_label}.text"
                    )
                    if not assertion_text or assertion_text not in segment_text:
                        raise ExtractionError(
                            "assertion_literal_mismatch",
                            f"{assertion_label} text is not an exact literal in the segment",
                            path,
                        )
                    parsed_assertions.append({"text": assertion_text})
            reason_text: str | None = None
            if "reason" in segment:
                reason_text = _require_string(
                    segment["reason"], path, f"{label}.reason"
                )
                if not reason_text.strip():
                    raise ExtractionError(
                        "invalid_reason",
                        f"{label} recommendation reason must be nonblank",
                        path,
                    )
            normalized_segment: dict[str, Any] = {
                "start": start,
                "end": end,
                "literal": segment_text,
                "classification": classification,
                "assertions": parsed_assertions,
            }
            if reason_text is not None:
                normalized_segment["reason"] = reason_text
            result.append(normalized_segment)
        else:
            reason = _require_string(segment["reason"], path, f"{label}.reason")
            if not reason.strip():
                raise ExtractionError(
                    "invalid_reason", f"{label} nonassertive span needs a reason", path
                )
            result.append(
                {
                    "start": start,
                    "end": end,
                    "literal": segment_text,
                    "classification": "nonassertive",
                    "reason": reason,
                }
            )
        cursor = end
    if text[cursor:].strip():
        raise ExtractionError("unchecked_span", "surface has an unchecked trailing span", path)
    return result


def _parse_payload(
    request: dict[str, Any],
    raw: Any,
    routing: Any,
    pin: Any,
) -> dict[str, Any]:
    by_path = _validate_request(request)
    pinned = _validate_pin(pin)
    checked_routing = _validate_routing(routing, pinned)
    response = _load_json(raw)
    _exact(response, _RESPONSE_KEYS, "/response", "response")
    version = _require_string(response["version"], "/response", "response.version")
    if version != request["version"]:
        raise ExtractionError("invalid_version", "response version does not match request", "/response")
    digest = _require_string(response["digest"], "/response", "response.digest")
    if digest != request["digest"]:
        raise ExtractionError("stale_digest", "response digest is stale", "/response")
    raw_surfaces = response["surfaces"]
    if type(raw_surfaces) is not list:
        raise ExtractionError("wrong_type", "response.surfaces must be a list", "/response")
    parsed_by_path: dict[str, list[dict[str, Any]]] = {}
    for item in raw_surfaces:
        item_path = "/response"
        _exact(item, _SURFACE_KEYS, item_path, "surface")
        path = _require_string(item["path"], item_path, "surface.path")
        if path not in by_path:
            raise ExtractionError("unknown_path", "response answered an unknown path")
        if path in parsed_by_path:
            raise ExtractionError("duplicate_surface", "response answered a path twice", path)
        parsed_by_path[path] = _validate_segments(
            item["segments"], _surface_text(by_path[path]), path
        )
    missing = [path for path in by_path if path not in parsed_by_path]
    if missing:
        raise ExtractionError(
            "missing_surface",
            "response omitted one or more surfaces",
            missing[0],
        )

    result_surfaces: list[dict[str, Any]] = []
    assertions: list[dict[str, Any]] = []
    nonassertive: list[dict[str, Any]] = []
    for surface in request["surfaces"]:
        path = surface["path"]
        segments = parsed_by_path[path]
        entry: dict[str, Any] = {
            "path": path,
            "type": surface["type"],
            "value": copy.deepcopy(surface["value"]),
            "segments": segments,
        }
        if "slot" in surface:
            entry["slot"] = surface["slot"]
        result_surfaces.append(entry)
        for segment in segments:
            if segment["classification"] in {"assertive", "recommendation"}:
                for assertion in segment.get("assertions", []):
                    assertions.append(
                        {
                            "path": path,
                            "start": segment["start"],
                            "end": segment["end"],
                            "text": assertion["text"],
                        }
                    )
            elif segment["classification"] == "nonassertive":
                nonassertive.append(
                    {
                        "path": path,
                        "start": segment["start"],
                        "end": segment["end"],
                        "literal": segment["literal"],
                        "reason": segment["reason"],
                    }
                )
    return {
        "version": RESULT_VERSION,
        "request_version": request["version"],
        "digest": request["digest"],
        "locale": request["locale"],
        "deliverable": request["deliverable"],
        "identity": {
            "writer": dict(pinned["writer"]),
            "checker": dict(checked_routing["checker"]),
        },
        "complete": True,
        "blockers": [],
        "surfaces": result_surfaces,
        "assertions": assertions,
        "nonassertive_spans": nonassertive,
    }


def canonical_surfaces(
    surfaces: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """One representation per exact surface text, plus every alias path.

    The reader-visible document currently contains both legacy scalar fields
    and the same values copied into ``/document/...``. Extracting and reviewing
    both copies doubles assertions and tokens for no extra evidence. Exact
    text equality is the only grouping key; different wording is never merged.
    """
    canonical: list[dict[str, Any]] = []
    aliases: dict[str, list[str]] = {}
    by_text: dict[str, str] = {}
    for surface in surfaces:
        text = _surface_text(surface)
        path = surface["path"]
        existing = by_text.get(text)
        if existing is None:
            by_text[text] = path
            canonical.append(surface)
            aliases[path] = [path]
        else:
            aliases[existing].append(path)
    return canonical, aliases


def _expand_result_to_inventory(
    result: dict[str, Any], inventory: dict[str, Any]
) -> dict[str, Any]:
    """Map one canonical extraction result back onto every alias surface.

    The model sees each exact surface text once. The returned result still
    answers every reader-visible path, so every duplicate surface carries the
    same parsed segments, assertions and nonassertive spans at its own offsets.
    """
    if not result.get("surfaces"):
        return result
    canonical, aliases = canonical_surfaces(inventory["surfaces"])
    canonical_by_path = {
        path: alias_path
        for alias_path, paths in aliases.items()
        for path in paths
    }
    parsed_by_path = {
        surface["path"]: surface for surface in result.get("surfaces", [])
    }
    surfaces: list[dict[str, Any]] = []
    assertions: list[dict[str, Any]] = []
    nonassertive: list[dict[str, Any]] = []
    for surface in inventory["surfaces"]:
        canonical_path = canonical_by_path.get(surface["path"])
        parsed = parsed_by_path.get(canonical_path or "")
        if parsed is None:
            continue
        entry: dict[str, Any] = {
            "path": surface["path"],
            "type": surface["type"],
            "value": copy.deepcopy(surface["value"]),
            "segments": copy.deepcopy(parsed["segments"]),
        }
        if "slot" in surface:
            entry["slot"] = surface["slot"]
        surfaces.append(entry)
        for segment in parsed["segments"]:
            if segment["classification"] in {"assertive", "recommendation"}:
                for assertion in segment.get("assertions", []):
                    assertions.append(
                        {
                            "path": surface["path"],
                            "start": segment["start"],
                            "end": segment["end"],
                            "text": assertion["text"],
                        }
                    )
            elif segment["classification"] == "nonassertive":
                nonassertive.append(
                    {
                        "path": surface["path"],
                        "start": segment["start"],
                        "end": segment["end"],
                        "literal": segment["literal"],
                        "reason": segment["reason"],
                    }
                )
    return {
        **result,
        "surfaces": surfaces,
        "assertions": assertions,
        "nonassertive_spans": nonassertive,
    }


def _request_from_inventory(inventory: dict[str, Any]) -> dict[str, Any]:
    surfaces, _aliases = canonical_surfaces(inventory["surfaces"])
    requests = []
    for surface in surfaces:
        item = {
            "path": surface["path"],
            "type": surface["type"],
            "value": copy.deepcopy(surface["value"]),
        }
        if "slot" in surface:
            item["slot"] = surface["slot"]
        requests.append(item)
    return {
        "version": REQUEST_VERSION,
        "digest": inventory["digest"],
        "locale": inventory["locale"],
        "deliverable": inventory["deliverable"],
        "surfaces": requests,
    }


def build_extraction_request(artifact: Artifact) -> dict[str, Any]:
    """Build the typed, ordered extraction request from ``inventory_artifact``."""
    if not isinstance(artifact, Artifact):
        raise ExtractionError("invalid_request", "build_extraction_request expects Artifact")
    return _request_from_inventory(inventory_artifact(artifact))


def parse_extraction_response(
    raw: Any,
    request: dict[str, Any],
    *,
    pin: dict[str, Any],
    routing: dict[str, Any],
) -> dict[str, Any]:
    """Strictly parse one raw response against its request, pin and routing."""
    return _parse_payload(request, raw, routing, pin)


def _unpack_envelope(
    envelope: Any, pin: dict[str, dict[str, str]]
) -> tuple[str, dict[str, Any]]:
    if type(envelope) is not dict:
        raise ExtractionError("invalid_transport_response", "transport must return an object")
    if set(envelope) - _ENVELOPE_KEYS:
        raise ExtractionError("extra_key", "transport envelope has unexpected keys")
    if "raw" not in envelope or "routing" not in envelope:
        raise ExtractionError(
            "invalid_transport_response",
            "transport envelope needs raw and routing",
        )
    if type(envelope["raw"]) is not str:
        raise ExtractionError("wrong_type", "transport raw response must be a string")
    routing = _validate_routing(envelope["routing"], pin)
    return envelope["raw"], routing


def _incomplete_result(
    request: dict[str, Any],
    pin: dict[str, dict[str, str]] | None,
    blockers: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "version": RESULT_VERSION,
        "request_version": request.get("version"),
        "digest": request.get("digest"),
        "locale": request.get("locale"),
        "deliverable": request.get("deliverable"),
        "identity": (
            {"writer": dict(pin["writer"]), "checker": dict(pin["checker"])}
            if pin is not None
            else {"writer": None, "checker": None}
        ),
        "complete": False,
        "blockers": blockers,
        "surfaces": [],
        "assertions": [],
        "nonassertive_spans": [],
    }


def _canonicalize_legacy_response(
    raw: str,
    request: dict[str, Any],
    inventory: dict[str, Any],
) -> str | None:
    """Collapse a pre-dedupe saved response that answered alias paths too."""
    try:
        response = _load_json(raw)
    except ExtractionError:
        return None
    if type(response) is not dict:
        return None
    raw_surfaces = response.get("surfaces")
    if type(raw_surfaces) is not list:
        return None
    by_text: dict[str, str] = {}
    for surface in inventory["surfaces"]:
        by_text.setdefault(_surface_text(surface), surface["path"])
    canonical_by_path: dict[str, str] = {}
    canonical_set = {surface["path"] for surface in request["surfaces"]}
    for surface in inventory["surfaces"]:
        path = surface["path"]
        canonical = by_text[_surface_text(surface)]
        if canonical in canonical_set:
            canonical_by_path[path] = canonical
        else:
            return None
    seen: dict[str, Any] = {}
    collapsed: list[dict[str, Any]] = []
    for item in raw_surfaces:
        if type(item) is not dict:
            return None
        path = item.get("path")
        if type(path) is not str or path not in canonical_by_path:
            return None
        canonical = canonical_by_path[path]
        if canonical in seen:
            if item.get("segments") != seen[canonical]:
                return None
            continue
        seen[canonical] = item.get("segments")
        collapsed.append({**item, "path": canonical})
    if set(seen) != canonical_set:
        return None
    rewritten = {**response, "surfaces": collapsed}
    try:
        return json.dumps(rewritten, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def extract_artifact(
    artifact: Artifact,
    transport: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    pin: dict[str, Any],
) -> dict[str, Any]:
    """Run one offline/injected extraction and return a fail-closed result.

    Inventory coverage and the trusted routing pin are checked before transport
    is called. Unsupported/invalid inventory coverage, invalid pins, incomplete
    or mismatched transports and any unchecked or omitted span make ``complete``
    false. The result is never a truth, approval or reviewability verdict.

    Identical surface text is sent and parsed once; the returned result maps
    the accepted segments back to every original surface path.
    """
    inventory = inventory_artifact(artifact)
    request = _request_from_inventory(inventory)

    inventory_blockers: list[dict[str, Any]] = []
    for item in inventory["coverage"]["unsupported"]:
        inventory_blockers.append(
            {"code": "unsupported_surface", "path": item.get("path"), "detail": item.get("reason")}
        )
    for item in inventory["coverage"]["invalid"]:
        inventory_blockers.append(
            {"code": "invalid_surface", "path": item.get("path"), "detail": item.get("reason")}
        )
    if inventory_blockers:
        return _incomplete_result(request, None, inventory_blockers)

    try:
        pinned = _validate_pin(pin)
    except ExtractionError as exc:
        return _incomplete_result(request, None, [exc.blocker()])

    try:
        if not callable(transport):
            raise ExtractionError("invalid_transport", "transport must be callable")
        envelope = transport(copy.deepcopy(request))
        raw, routing = _unpack_envelope(envelope, pinned)
        try:
            result = _parse_payload(request, raw, routing, pinned)
        except ExtractionError as first_error:
            if first_error.code not in {"unknown_path", "duplicate_surface"}:
                raise
            rewritten = _canonicalize_legacy_response(raw, request, inventory)
            if rewritten is None:
                raise
            result = _parse_payload(request, rewritten, routing, pinned)
    except ExtractionError as exc:
        return _incomplete_result(request, pinned, [exc.blocker()])
    except Exception:  # transport failure is not a partial success; never echo it
        return _incomplete_result(
            request,
            pinned,
            [{"code": "transport_error", "path": None, "detail": "transport failed"}],
        )
    return _expand_result_to_inventory(result, inventory)
