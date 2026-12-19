"""Independent claim review boundary over extraction results and retained sources.

The reviewer sees the finished reader-visible surfaces, the indexed assertions
produced by :func:`editorial.providers.extraction.extract_artifact`, explicit
required material points, and only the exact retained source passages (source
id, passage id and text). It never sees the writer's claims, evidence,
provenance, research or instructions. Transport is injected by the caller;
this module makes no model or network calls.

Input shapes
------------
``sources`` is a retained list/tuple of :class:`~editorial.models.Source`
objects, snapshotted into immutable plain data before any transport runs.
Source ids must be unique, passage ids must be non-empty, unique within their
source and aligned with the passage texts, and every passage must be non-empty.
A duplicate or malformed id fails closed before transport.

``required_points`` is a list/tuple of exact objects
``{"id": str, "description": str}`` naming the material points (including
omissions of scope, certainty or inference) the reviewer must explicitly assess.
Ids must be unique and both fields non-empty.

Request and response
--------------------
The compact request has exactly: version, canonical digest, locale,
deliverable, finished typed surfaces, indexed assertions (``a0``, ``a1``, ...),
required points, and exact source passages. The SHA-256 digest is computed over
the canonical JSON of all request data plus the extraction result digest and the
trusted writer/checker pins, so a change in any input or pin invalidates old
responses.

The response is strict duplicate-free JSON with exactly the request version,
digest, one review for every assertion id and one review for every required
point id, with no unknown ids or keys. Routing reuses extraction's pinned
routing validator: an explicit complete finish and the same pinned checker
model and family are required.

Every assertion review carries an explicit reasoned verdict
(``supported``, ``contradicted`` or ``unresolved``), an explicit reasoned
assessment for ``scope``, ``certainty`` and ``inference``, and citations. Every
required point review carries an explicit reasoned verdict (``present`` or
``omitted``), source citations and finished-copy spans. The checker never
returns offsets: a citation is ``source_id``, ``passage_id`` and an exact
``literal`` found in that passage, and a copy span is ``path`` and an exact
``literal`` found in that finished surface; code derives and stores the
Unicode code-point start/end offsets. Citation matches prove only that the cited
literal occurs in that retained passage: they never by themselves prove that
the passage entails the assertion. A ``supported`` verdict must not carry a
broader/different scope, stronger/different certainty or unsupported inference;
supported and contradicted verdicts and present required points need at least
one validated citation. A ``present`` required point also needs exact
finished-copy spans in the reader-visible surfaces; ``omitted`` has none and may
cite the source alone.

An assertion review that carries a structured ``calculation`` matching
:mod:`editorial.providers.calculations` is checked with
``check_calculation`` and every grounding span must lie inside one of the actual
cited source literals (not merely the same source/passage id), at numeric token
boundaries in the retained passage. Result-bearing operations require an exact
``result_span`` in the finished surface within the extracted assertion text
whose exact ``literal`` matches the calculation result amount, sign and
unit/currency at numeric token boundaries (blocking clipped prefixes, decimals,
grouping, currency/units and negative signs). Directional comparisons require
ordered, disjoint ``left_span`` -> ``relation_span`` -> ``right_span`` prose
spans on the same assertion surface, each carrying an exact ``literal`` found
inside the assertion text; code derives their offsets. Operands are parsed with
the existing literal validator at token boundaries, the relation phrase is
mapped independently of the reviewer, and the connector prose must not contain
negation, another comparator or ambiguous modifiers. Unsupported or ambiguous
prose relations/operands cannot be supported or contradicted; they may be left
explicitly unresolved. A ``supported`` calculation verdict also requires a
numerically consistent check result.

Envelope problems still fail closed: invalid envelope shape, version or
digest mismatch, missing/extra top-level keys, missing/unknown/duplicate
assertion ids, missing assertion coverage, malformed assertion dimension
fields or required-point coverage review fail the whole response. A malformed
per-assertion calculation or citation is local to that assertion: it becomes
`verdict: unresolved` with the reviewer's reason and a recorded local error
describing the rejected calculation or citation, while the remaining
assertions and required-point reviews proceed. This applies to calculation
shape/grounding/span/arithmetic failures and assertion citation shape,
unknown-source, literal-mismatch or missing-evidence failures. Malformed
required-point reviews still fail the review.

The result is fail-closed for envelope, inventory, input, transport, routing,
protocol or coverage failures: any such violation sets `complete` false,
records safe blockers, and returns no partial reviews. Per-assertion
calculation or citation failures instead leave that assertion explicitly
unresolved and never upgrade it to supported or contradicted. A completed
result is still not an approval, publication, reviewability or truth verdict:
it can contain contradicted, unresolved or omitted findings.

Limitations: prose binding uses the existing exact literal grammar (punctuation
outside the token, a trailing ``%`` symbol and reformatted range bounds are
unsupported, failing closed to unresolved). Directional relation phrases are a
closed generic English set; an unsupported or non-English phrase cannot be
supported. These deterministic checks enforce agreement between the prose spans
and the reviewer's structured calculation; they do not prove the reviewer's
semantic judgement beyond those explicit bindings.
"""

from __future__ import annotations

import copy
from difflib import SequenceMatcher
import hashlib
import json
import re
from typing import Any, Callable, Sequence

from ..models import (
    PASSAGE_CHAR_LIMIT,
    PASSAGE_COUNT_LIMIT,
    PASSAGE_TOTAL_CHAR_LIMIT,
    Artifact,
    Source,
)
from ..quality_surfaces import inventory_artifact
from . import calculations
from . import extraction as _extraction
from .extraction import ExtractionError

REQUEST_VERSION = "claim-review/1"
RESULT_VERSION = "claim-review-result/1"

_ASSERTION_VERDICTS = frozenset({"supported", "contradicted", "unresolved"})
_REQUIRED_POINT_VERDICTS = frozenset({"present", "omitted"})
_SCOPE_STATUSES = frozenset({"matches", "narrower", "broader", "different", "not_applicable"})
_CERTAINTY_STATUSES = frozenset(
    {"matches", "stronger_than_source", "weaker_than_source", "different", "not_applicable"}
)
_INFERENCE_STATUSES = frozenset(
    {"directly_stated", "supported_inference", "unsupported_inference", "not_applicable"}
)
_SUPPORTED_SCOPE = frozenset({"matches", "narrower", "not_applicable"})
_SUPPORTED_CERTAINTY = frozenset({"matches", "weaker_than_source", "not_applicable"})
_SUPPORTED_INFERENCE = frozenset({"directly_stated", "supported_inference", "not_applicable"})

_RESPONSE_KEYS = frozenset({"version", "digest", "assertions", "required_points"})
_DIMENSION_KEYS = frozenset({"status", "reason"})
_CITATION_KEYS = frozenset({"source_id", "passage_id", "literal"})
_SPAN_KEYS = frozenset({"literal"})
_COPY_SPAN_KEYS = frozenset({"path", "literal"})
_ASSERTION_REVIEW_KEYS = frozenset(
    {"id", "verdict", "reason", "scope", "certainty", "inference", "citations"}
)
_ASSERTION_REVIEW_CALC_KEYS = _ASSERTION_REVIEW_KEYS | {"calculation"}
_ASSERTION_REVIEW_RESULT_KEYS = _ASSERTION_REVIEW_CALC_KEYS | {"result_span"}
_ASSERTION_REVIEW_COMPARE_KEYS = _ASSERTION_REVIEW_CALC_KEYS | {
    "left_span",
    "right_span",
    "relation_span",
}
_ASSERTION_REVIEW_CALC_SHAPE_KEYS = frozenset(
    {"calculation", "result_span", "left_span", "right_span", "relation_span"}
)
_REQUIRED_POINT_REVIEW_KEYS = frozenset(
    {"id", "verdict", "reason", "citations", "copy_spans"}
)
_REQUIRED_POINT_KEYS = frozenset({"id", "description"})
_REQUIRED_POINT_ATTRIBUTION_KEYS = frozenset(
    {"attribution_required", "attribution"}
)
_REQUIRED_POINT_ALL_KEYS = _REQUIRED_POINT_KEYS | _REQUIRED_POINT_ATTRIBUTION_KEYS
_ATTRIBUTION_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_ATTRIBUTION_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "citing",
        "cites",
        "cite",
        "for",
        "from",
        "in",
        "of",
        "on",
        "or",
        "origin",
        "reported",
        "report",
        "reports",
        "source",
        "the",
        "to",
        "via",
        "with",
    }
)

# Generic directional relation phrases only; no story, number or amount rules.
_RELATION_OPERATORS = {
    "greater than": "gt",
    "more than": "gt",
    "larger than": "gt",
    "higher than": "gt",
    "above": "gt",
    "exceeds": "gt",
    "over": "gt",
    "greater than or equal to": "gte",
    "at least": "gte",
    "no less than": "gte",
    "not less than": "gte",
    "smaller than": "lt",
    "less than": "lt",
    "lower than": "lt",
    "below": "lt",
    "under": "lt",
    "fewer than": "lt",
    "smaller than or equal to": "lte",
    "less than or equal to": "lte",
    "at most": "lte",
    "no more than": "lte",
    "not more than": "lte",
    "equal to": "eq",
    "equals": "eq",
    "equal": "eq",
    "not equal to": "ne",
    "different from": "ne",
    "unequal to": "ne",
}
_PERCENT_UNITS = frozenset({"percent", "percentage", "pct"})
_RELATION_CONTEXT_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
        "nor",
        "neither",
        "without",
        "cannot",
        "cant",
        "hardly",
        "barely",
        "scarcely",
        "than",
        "as",
        "more",
        "less",
        "greater",
        "smaller",
        "larger",
        "higher",
        "lower",
        "above",
        "below",
        "over",
        "under",
        "equal",
        "equals",
        "between",
        "versus",
        "vs",
        "compared",
        "or",
        "at",
        "least",
        "most",
        "about",
        "approximately",
        "around",
        "roughly",
        "nearly",
        "almost",
        "maybe",
        "possibly",
        "either",
    }
)
_WORD_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


class ClaimReviewError(ExtractionError):
    """The review input, response, protocol or arithmetic violated the boundary."""


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _require_reason(value: Any, path: str, label: str) -> str:
    text = _extraction._require_string(value, path, label)
    if not text.strip():
        raise ClaimReviewError("invalid_reason", f"{label} must not be empty", path)
    return text


def _freeze_sources(sources: Any) -> list[dict[str, Any]]:
    if not isinstance(sources, (list, tuple)):
        raise ClaimReviewError(
            "invalid_sources", "sources must be a list or tuple of retained Source objects"
        )
    if not sources:
        raise ClaimReviewError("missing_sources", "at least one retained source is required")
    frozen: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    total_chars = 0
    total_passages = 0
    for item in sources:
        if not isinstance(item, Source):
            raise ClaimReviewError(
                "invalid_source", "sources must contain editorial.models.Source objects"
            )
        source_id = item.id
        if type(source_id) is not str or not source_id.strip():
            raise ClaimReviewError("invalid_source", "source id must be a non-empty string")
        if source_id in seen_sources:
            raise ClaimReviewError("ambiguous_source", "source id is duplicated")
        seen_sources.add(source_id)
        passages = item.passages
        passage_ids = item.passage_ids
        if not isinstance(passages, list) or not isinstance(passage_ids, list):
            raise ClaimReviewError(
                "invalid_source", "source passages and passage_ids must be lists"
            )
        if len(passages) != len(passage_ids):
            raise ClaimReviewError(
                "passage_ids_mismatch",
                "source passages and passage_ids must be aligned in length",
            )
        if not passages:
            raise ClaimReviewError("missing_passages", "source has no retained passages")
        seen_passages: set[str] = set()
        frozen_passages: list[dict[str, str]] = []
        for passage_id, text in zip(passage_ids, passages):
            if type(passage_id) is not str or not passage_id.strip():
                raise ClaimReviewError(
                    "invalid_passage", "passage id must be a non-empty string"
                )
            if passage_id in seen_passages:
                raise ClaimReviewError(
                    "ambiguous_passage", "passage id is duplicated within a source"
                )
            seen_passages.add(passage_id)
            if type(text) is not str or not text.strip():
                raise ClaimReviewError(
                    "invalid_passage", "passage text must be a non-empty string"
                )
            if len(text) > PASSAGE_CHAR_LIMIT:
                raise ClaimReviewError(
                    "passage_overflow",
                    f"passage text exceeds {PASSAGE_CHAR_LIMIT} code points",
                )
            total_passages += 1
            if total_passages > PASSAGE_COUNT_LIMIT:
                raise ClaimReviewError(
                    "passages_total_overflow",
                    f"source passages exceed {PASSAGE_COUNT_LIMIT} entries",
                )
            total_chars += len(text)
            if total_chars > PASSAGE_TOTAL_CHAR_LIMIT:
                raise ClaimReviewError(
                    "passages_total_overflow",
                    f"source passages exceed {PASSAGE_TOTAL_CHAR_LIMIT} code points",
                )
            frozen_passages.append({"passage_id": passage_id, "text": text})
        frozen.append({"id": source_id, "passages": frozen_passages})
    return frozen


def _validate_required_points(required_points: Any) -> list[dict[str, Any]]:
    if not isinstance(required_points, (list, tuple)):
        raise ClaimReviewError(
            "invalid_required_points", "required_points must be a list or tuple"
        )
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in required_points:
        if type(item) is not dict:
            raise ClaimReviewError(
                "wrong_type", "required point must be an object", "/required_points"
            )
        keys = set(item)
        if not _REQUIRED_POINT_KEYS <= keys:
            raise ClaimReviewError(
                "missing_key", "required point is missing required keys", "/required_points"
            )
        if keys - _REQUIRED_POINT_ALL_KEYS:
            raise ClaimReviewError(
                "extra_key", "required point has unexpected keys", "/required_points"
            )
        if (
            keys & _REQUIRED_POINT_ATTRIBUTION_KEYS
            and not _REQUIRED_POINT_ATTRIBUTION_KEYS <= keys
        ):
            raise ClaimReviewError(
                "missing_key",
                "attribution required point needs attribution_required and attribution",
                "/required_points",
            )
        point_id = _extraction._require_string(
            item["id"], "/required_points", "required point.id"
        )
        description = _extraction._require_string(
            item["description"], "/required_points", "required point.description"
        )
        if not point_id.strip() or not description.strip():
            raise ClaimReviewError(
                "invalid_required_point",
                "required point id and description must be non-empty",
                "/required_points",
            )
        if point_id in seen:
            raise ClaimReviewError(
                "duplicate_required_point",
                "required point id is duplicated",
                "/required_points",
            )
        seen.add(point_id)
        point: dict[str, Any] = {"id": point_id, "description": description}
        if "attribution_required" in keys:
            attribution_required = item["attribution_required"]
            if type(attribution_required) is not bool:
                raise ClaimReviewError(
                    "invalid_required_point",
                    "required point attribution_required must be a boolean",
                    "/required_points",
                )
            attribution = item["attribution"]
            if type(attribution) is not str:
                raise ClaimReviewError(
                    "wrong_type",
                    "required point attribution must be a string",
                    "/required_points",
                )
            if attribution_required:
                if not attribution.strip():
                    raise ClaimReviewError(
                        "invalid_required_point",
                        "attribution-required point needs attribution text",
                        "/required_points",
                    )
            elif attribution != "":
                raise ClaimReviewError(
                    "invalid_required_point",
                    "non-attribution point attribution must be empty",
                    "/required_points",
                )
            point["attribution_required"] = attribution_required
            point["attribution"] = attribution
        result.append(point)
    return result


def _wire_sources(frozen_sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": source["id"],
            "passages": [
                {"passage_id": passage["passage_id"], "text": passage["text"]}
                for passage in source["passages"]
            ],
        }
        for source in frozen_sources
    ]


def _passage_index(frozen_sources: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    return {
        source["id"]: {
            passage["passage_id"]: passage["text"] for passage in source["passages"]
        }
        for source in frozen_sources
    }


def _calculation_sources(
    frozen_sources: list[dict[str, Any]],
) -> tuple[Source, ...]:
    return tuple(
        Source(
            id=source["id"],
            passages=[passage["text"] for passage in source["passages"]],
            passage_ids=[passage["passage_id"] for passage in source["passages"]],
        )
        for source in frozen_sources
    )


def _build_review_request(
    extraction_result: dict[str, Any],
    pinned: dict[str, dict[str, str]],
    wire_sources: list[dict[str, Any]],
    required_points: list[dict[str, Any]],
) -> dict[str, Any]:
    canonical, _aliases = _extraction.canonical_surfaces(
        extraction_result.get("surfaces", [])
    )
    canonical_paths = {surface["path"] for surface in canonical}
    surfaces: list[dict[str, Any]] = []
    for surface in canonical:
        item: dict[str, Any] = {
            "path": surface["path"],
            "type": surface["type"],
            "value": copy.deepcopy(surface["value"]),
        }
        if "slot" in surface:
            item["slot"] = surface["slot"]
        surfaces.append(item)
    assertions = []
    for assertion in extraction_result.get("assertions", []):
        if assertion["path"] not in canonical_paths:
            continue
        assertions.append(
            {
                "id": f"a{len(assertions)}",
                "path": assertion["path"],
                "start": assertion["start"],
                "end": assertion["end"],
                "text": assertion["text"],
            }
        )
    digest_payload = {
        "version": REQUEST_VERSION,
        "locale": extraction_result["locale"],
        "deliverable": extraction_result["deliverable"],
        "extraction_digest": extraction_result["digest"],
        "surfaces": surfaces,
        "assertions": assertions,
        "required_points": required_points,
        "sources": wire_sources,
        "pin": {
            "writer": dict(pinned["writer"]),
            "checker": dict(pinned["checker"]),
        },
    }
    digest = "sha256:" + hashlib.sha256(
        _canonical_json(digest_payload).encode("utf-8")
    ).hexdigest()
    return {
        "version": REQUEST_VERSION,
        "digest": digest,
        "locale": extraction_result["locale"],
        "deliverable": extraction_result["deliverable"],
        "surfaces": copy.deepcopy(surfaces),
        "assertions": copy.deepcopy(assertions),
        "required_points": copy.deepcopy(required_points),
        "sources": copy.deepcopy(wire_sources),
    }


def _parse_dimension(
    raw: Any, statuses: frozenset[str], path: str, label: str
) -> dict[str, str]:
    _extraction._exact(raw, _DIMENSION_KEYS, path, label)
    status = _extraction._require_string(raw["status"], path, f"{label}.status")
    if status not in statuses:
        raise ClaimReviewError(
            "invalid_dimension", f"{label} status is not supported", path
        )
    reason = _require_reason(raw["reason"], path, f"{label}.reason")
    return {"status": status, "reason": reason}


_REPAIR_MIN_LITERAL_CHARS = 24
_REPAIR_SIMILARITY = 0.95


def _normalised_with_map(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    index_map: list[int] = []
    previous_space = False
    for index, char in enumerate(text):
        if char.isspace():
            if chars and not previous_space:
                chars.append(" ")
                index_map.append(index)
                previous_space = True
            continue
        for piece in char.casefold():
            chars.append(piece)
            index_map.append(index)
        previous_space = False
    return "".join(chars), index_map


def _normalised_literal(text: str) -> str:
    normalised, _index_map = _normalised_with_map(text)
    return normalised.strip()


def _mapped_literal(
    text: str, index_map: list[int], start: int, end: int
) -> str | None:
    if start < 0 or end <= start or end > len(index_map):
        return None
    original_start = index_map[start]
    original_end = index_map[end - 1] + 1
    while original_start < original_end and text[original_start].isspace():
        original_start += 1
    while original_end > original_start and text[original_end - 1].isspace():
        original_end -= 1
    if original_end <= original_start:
        return None
    return text[original_start:original_end]


def _repair_citation_literal(literal: str, passage: str) -> str | None:
    """Return the exact passage span for a close reviewer transcription.

    First accepts case and whitespace differences only; otherwise finds the
    best-matching passage window with normalised similarity at least 0.95 for
    a literal of at least 24 characters. Below that threshold the caller keeps
    the failure local to the assertion.
    """
    needle = _normalised_literal(literal)
    normalised_passage, index_map = _normalised_with_map(passage)
    position = normalised_passage.find(needle)
    if position >= 0:
        return _mapped_literal(
            passage, index_map, position, position + len(needle)
        )
    if len(needle) < _REPAIR_MIN_LITERAL_CHARS:
        return None
    width = len(needle)
    if width > len(normalised_passage):
        return None
    matcher = SequenceMatcher(
        None, needle, normalised_passage, autojunk=False
    )
    blocks = sorted(
        (block for block in matcher.get_matching_blocks() if block.size),
        key=lambda block: (-block.size, block.b),
    )
    candidates: set[int] = set()
    for block in blocks[:24]:
        base = block.b - block.a
        for delta in range(-3, 4):
            start = base + delta
            if 0 <= start <= len(normalised_passage) - 1:
                if normalised_passage[start] != " ":
                    candidates.add(start)
    best: tuple[float, int, int] | None = None
    for start in sorted(candidates):
        for candidate_width in range(
            max(_REPAIR_MIN_LITERAL_CHARS, width - 8), width + 9
        ):
            if start + candidate_width > len(normalised_passage):
                continue
            window = normalised_passage[start : start + candidate_width]
            if not window or window[-1] == " ":
                continue
            ratio = SequenceMatcher(
                None, needle, window, autojunk=False
            ).ratio()
            if ratio < _REPAIR_SIMILARITY:
                continue
            rank = (ratio, -abs(candidate_width - width), -start)
            if best is None or rank > best[0]:
                best = (rank, start, candidate_width)
    if best is None:
        return None
    _, start, candidate_width = best
    return _mapped_literal(
        passage, index_map, start, start + candidate_width
    )


def _parse_citations(
    raw: Any, passage_index: dict[str, dict[str, str]], path: str
) -> list[dict[str, Any]]:
    if type(raw) is not list:
        raise ClaimReviewError("wrong_type", "citations must be a list", path)
    result: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        label = f"citation {index}"
        _extraction._exact(item, _CITATION_KEYS, path, label)
        source_id = _extraction._require_string(
            item["source_id"], path, f"{label}.source_id"
        )
        passage_id = _extraction._require_string(
            item["passage_id"], path, f"{label}.passage_id"
        )
        literal = _extraction._require_string(
            item["literal"], path, f"{label}.literal"
        )
        if not source_id.strip() or not passage_id.strip():
            raise ClaimReviewError(
                "invalid_citation", "citation source and passage ids must be non-empty", path
            )
        if source_id not in passage_index:
            raise ClaimReviewError("unknown_source", "citation names an unknown source", path)
        passages = passage_index[source_id]
        if passage_id not in passages:
            raise ClaimReviewError(
                "unknown_passage", "citation names an unknown passage", path
            )
        text = passages[passage_id]
        if not literal or not literal.strip():
            raise ClaimReviewError("empty_literal", "citation literal must be non-empty", path)
        start = text.find(literal)
        repaired = False
        if start < 0:
            exact = _repair_citation_literal(literal, text)
            if exact is None:
                raise ClaimReviewError(
                    "literal_mismatch",
                    "citation literal does not occur in the passage",
                    path,
                )
            start = text.find(exact)
            literal = exact
            repaired = True
        end = start + len(literal)
        entry: dict[str, Any] = {
            "source_id": source_id,
            "passage_id": passage_id,
            "start": start,
            "end": end,
            "literal": literal,
        }
        if repaired:
            entry["literal_repaired"] = True
        result.append(entry)
    return result


def _parse_finished_span(
    raw: Any,
    *,
    surface_text: str,
    assertion_ranges: list[tuple[int, int]],
    path: str,
    label: str,
) -> dict[str, Any]:
    _extraction._exact(raw, _SPAN_KEYS, path, label)
    literal = _extraction._require_string(raw["literal"], path, f"{label}.literal")
    if not literal or not literal.strip():
        raise ClaimReviewError("empty_span_literal", f"{label} literal must be non-empty", path)
    any_occurrence = False
    position = surface_text.find(literal)
    while position >= 0:
        any_occurrence = True
        end = position + len(literal)
        if any(low <= position and end <= high for low, high in assertion_ranges):
            return {"start": position, "end": end, "literal": literal}
        position = surface_text.find(literal, position + 1)
    if any_occurrence:
        raise ClaimReviewError(
            "prose_span_outside_assertion",
            f"{label} must lie within the extracted assertion range",
            path,
        )
    raise ClaimReviewError(
        "prose_span_mismatch",
        f"{label} literal does not occur in the finished surface",
        path,
    )


def _parse_copy_spans(
    raw: Any, surface_texts: dict[str, str], path: str
) -> list[dict[str, Any]]:
    if type(raw) is not list:
        raise ClaimReviewError("wrong_type", "copy_spans must be a list", path)
    result: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        label = f"copy span {index}"
        _extraction._exact(item, _COPY_SPAN_KEYS, path, label)
        surface_path = _extraction._require_string(
            item["path"], path, f"{label}.path"
        )
        if surface_path not in surface_texts:
            raise ClaimReviewError(
                "unknown_surface", "copy span names an unknown finished surface", path
            )
        text = surface_texts[surface_path]
        literal = _extraction._require_string(item["literal"], path, f"{label}.literal")
        if not literal or not literal.strip():
            raise ClaimReviewError("empty_span_literal", "copy span literal must be non-empty", path)
        start = text.find(literal)
        if start < 0:
            raise ClaimReviewError(
                "copy_span_mismatch",
                "copy span literal does not occur in the finished surface",
                path,
            )
        result.append(
            {
                "path": surface_path,
                "start": start,
                "end": start + len(literal),
                "literal": literal,
            }
        )
    return result


def _strict_calculation_keys(calculation: dict[str, Any], path: str) -> None:
    operation = calculation.get("operation")
    if operation == "compare":
        operand_names = ("left", "right")
        keys = {"operation", "operator", "left", "right"}
    elif operation == "difference":
        operand_names = ("minuend", "subtrahend")
        keys = {"operation", "minuend", "subtrahend", "result", "precision"}
    elif operation == "percentage_change":
        operand_names = ("from", "to")
        keys = {"operation", "from", "to", "basis", "result", "precision"}
    else:
        return
    _extraction._exact(calculation, keys, path, "calculation")
    for name in operand_names:
        operand = calculation[name]
        if type(operand) is not dict:
            continue
        if set(operand) - {"value", "grounding", "range", "currency", "unit"}:
            raise ClaimReviewError(
                "extra_key", "calculation operand has unexpected keys", path
            )
        grounding = operand.get("grounding")
        if type(grounding) is dict and set(grounding) - {"source_id", "passage_id", "span"}:
            raise ClaimReviewError(
                "extra_key", "calculation grounding has unexpected keys", path
            )
        range_value = operand.get("range")
        if type(range_value) is dict:
            if set(range_value) - {"min", "max", "min_grounding", "max_grounding"}:
                raise ClaimReviewError(
                    "extra_key", "calculation range has unexpected keys", path
                )
            for grounding_key in ("min_grounding", "max_grounding"):
                grounding = range_value.get(grounding_key)
                if type(grounding) is dict and set(grounding) - {
                    "source_id",
                    "passage_id",
                    "span",
                }:
                    raise ClaimReviewError(
                        "extra_key",
                        "calculation grounding has unexpected keys",
                        path,
                    )


def _grounding_entries(value: Any) -> set[tuple[str, str, str]]:
    entries: set[tuple[str, str, str]] = set()
    if isinstance(value, dict):
        source_id = value.get("source_id")
        passage_id = value.get("passage_id")
        span = value.get("span")
        if type(source_id) is str or type(passage_id) is str or type(span) is str:
            if (
                type(source_id) is str
                and type(passage_id) is str
                and type(span) is str
            ):
                entries.add((source_id, passage_id, span))
            else:
                entries.add(("", "", ""))
        for child in value.values():
            entries.update(_grounding_entries(child))
    elif isinstance(value, list):
        for child in value:
            entries.update(_grounding_entries(child))
    return entries


def _numeric_boundaries_ok(text: str, start: int, literal: str) -> bool:
    end = start + len(literal)
    if start < 0 or end > len(text) or text[start:end] != literal:
        return False
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    after2 = text[end + 1] if end + 1 < len(text) else ""
    if before and (before.isalnum() or before in calculations._BEFORE_BAD):
        return False
    if after and (after.isalnum() or after in calculations._AFTER_BAD):
        return False
    if after in {".", ","} and after2.isdigit():
        return False
    left = start - 1
    while left >= 0 and text[left] in " \t":
        left -= 1
    right = end
    while right < len(text) and text[right] in " \t":
        right += 1
    previous = text[left] if left >= 0 else ""
    following = text[right] if right < len(text) else ""
    if previous in calculations._SIGN_LIKE:
        return False
    if previous == "(" and following == ")":
        return False
    if following.isalpha():
        match = re.match(r"[A-Za-z][A-Za-z0-9_-]*", text[right:])
        if match:
            try:
                calculations._parse_literal(literal + " " + match.group(0))
            except calculations._Unresolved:
                pass
            else:
                return False
    return True


def _groundings_inside_citations(
    calculation: dict[str, Any],
    citations: list[dict[str, Any]],
    passage_index: dict[str, dict[str, str]],
) -> bool:
    entries = _grounding_entries(calculation)
    if not entries or ("", "", "") in entries:
        return False
    for source_id, passage_id, span in entries:
        passages = passage_index.get(source_id)
        if passages is None or passage_id not in passages:
            return False
        passage_text = passages[passage_id]
        found = False
        for citation in citations:
            if (
                citation["source_id"] != source_id
                or citation["passage_id"] != passage_id
            ):
                continue
            position = citation["literal"].find(span)
            while position >= 0:
                absolute = citation["start"] + position
                if _numeric_boundaries_ok(passage_text, absolute, span):
                    found = True
                    break
                position = citation["literal"].find(span, position + 1)
            if found:
                break
        if not found:
            return False
    return True


def _parse_calculation_literal(literal: str, path: str, code: str):
    try:
        return calculations._parse_literal(literal)
    except calculations._Unresolved:
        raise ClaimReviewError(
            code, "prose span is not a supported exact numeric literal", path
        ) from None


def _validate_result_span(
    span: dict[str, Any],
    calculation: dict[str, Any],
    operation: str,
    path: str,
    surface_text: str,
) -> None:
    if not _numeric_boundaries_ok(surface_text, span["start"], span["literal"]):
        raise ClaimReviewError(
            "calculation_result_boundary",
            "result span is not a whole numeric token in the finished surface",
            path,
        )
    parsed = _parse_calculation_literal(
        span["literal"], path, "calculation_result_unparsed"
    )
    try:
        expected = calculations._decimal(calculation.get("result"), "result")
    except calculations.CalculationInputError:
        raise ClaimReviewError(
            "invalid_calculation", "calculation input is invalid", path
        ) from None
    if parsed.value != expected or parsed.value.is_signed() != expected.is_signed():
        raise ClaimReviewError(
            "calculation_result_mismatch",
            "result span amount or sign does not match the calculation result",
            path,
        )
    if operation == "difference":
        try:
            operand = calculations._operand(calculation["minuend"], "minuend")
        except calculations.CalculationInputError:
            raise ClaimReviewError(
                "invalid_calculation", "calculation input is invalid", path
            ) from None
        if parsed.currency != operand.currency or parsed.unit != operand.unit:
            raise ClaimReviewError(
                "calculation_result_mismatch",
                "result span unit or currency does not match the calculation",
                path,
            )
    elif operation == "percentage_change":
        if parsed.currency is not None or (parsed.unit or "").casefold() not in _PERCENT_UNITS:
            raise ClaimReviewError(
                "calculation_result_mismatch",
                "result span must state a percentage unit with no currency",
                path,
            )


def _valid_positions(
    surface_text: str, span: dict[str, Any], needle: str
) -> list[int]:
    positions: list[int] = []
    literal = span["literal"]
    position = literal.find(needle)
    while position >= 0:
        if _numeric_boundaries_ok(surface_text, span["start"] + position, needle):
            positions.append(position)
        position = literal.find(needle, position + 1)
    return positions


def _validate_prose_operand_span(
    span: dict[str, Any],
    operand_raw: dict[str, Any],
    name: str,
    verdict: str,
    path: str,
    surface_text: str,
) -> None:
    try:
        operand = calculations._operand(operand_raw, name)
    except calculations.CalculationInputError:
        raise ClaimReviewError(
            "invalid_calculation", "calculation input is invalid", path
        ) from None
    literal = span["literal"]
    if operand.exact:
        if not _numeric_boundaries_ok(surface_text, span["start"], literal):
            raise ClaimReviewError(
                "calculation_operand_boundary",
                "prose operand span is not a whole numeric token in the finished surface",
                path,
            )
        try:
            parsed = calculations._parse_literal(literal)
        except calculations._Unresolved:
            if verdict == "unresolved":
                return
            raise ClaimReviewError(
                "calculation_operand_unsupported",
                "prose operand span is not a supported exact literal",
                path,
            ) from None
        if (
            parsed.value != operand.low.value
            or parsed.currency != operand.currency
            or parsed.unit != operand.unit
        ):
            raise ClaimReviewError(
                "calculation_operand_mismatch",
                "prose operand span does not match the calculation operand",
                path,
            )
        return
    range_raw = operand_raw["range"]
    min_span = range_raw["min_grounding"]["span"]
    max_span = range_raw["max_grounding"]["span"]
    min_positions_raw = []
    position = literal.find(min_span)
    while position >= 0:
        min_positions_raw.append(position)
        position = literal.find(min_span, position + 1)
    max_positions_raw = []
    position = literal.find(max_span)
    while position >= 0:
        max_positions_raw.append(position)
        position = literal.find(max_span, position + 1)
    if not min_positions_raw or not max_positions_raw or not any(
        low < high for low in min_positions_raw for high in max_positions_raw
    ):
        if verdict == "unresolved":
            return
        raise ClaimReviewError(
            "calculation_operand_unsupported",
            "prose range span does not state the calculation range bounds",
            path,
        )
    min_positions = _valid_positions(surface_text, span, min_span)
    max_positions = _valid_positions(surface_text, span, max_span)
    if not any(low < high for low in min_positions for high in max_positions):
        raise ClaimReviewError(
            "calculation_operand_boundary",
            "prose range bounds are not whole numeric tokens in the finished surface",
            path,
        )
    try:
        parsed_min = calculations._parse_literal(min_span)
        parsed_max = calculations._parse_literal(max_span)
    except calculations._Unresolved:
        if verdict == "unresolved":
            return
        raise ClaimReviewError(
            "calculation_operand_unsupported",
            "prose range bounds are not supported exact literals",
            path,
        ) from None
    for parsed, expected in (
        (parsed_min, operand.low.value),
        (parsed_max, operand.high.value),
    ):
        if (
            parsed.value != expected
            or parsed.currency != operand.currency
            or parsed.unit != operand.unit
        ):
            raise ClaimReviewError(
                "calculation_operand_mismatch",
                "prose range bound does not match the calculation operand",
                path,
            )


def _validate_relation_span(
    relation_span: dict[str, Any], operator: str, verdict: str, path: str
) -> None:
    normalized = " ".join(relation_span["literal"].strip().casefold().split())
    derived = _RELATION_OPERATORS.get(normalized)
    if derived is None:
        if verdict == "unresolved":
            return
        raise ClaimReviewError(
            "calculation_relation_unsupported",
            "prose relation is not a supported directional phrase",
            path,
        )
    if derived != operator:
        raise ClaimReviewError(
            "calculation_relation_mismatch",
            "prose relation does not match the calculation operator",
            path,
        )


def _relation_context_ok(
    surface_text: str,
    left_span: dict[str, Any],
    relation_span: dict[str, Any],
    right_span: dict[str, Any],
) -> bool:
    if not (
        left_span["end"] <= relation_span["start"]
        and relation_span["end"] <= right_span["start"]
    ):
        return False
    rel_start = relation_span["start"]
    rel_end = relation_span["end"]
    if rel_start > 0 and (surface_text[rel_start - 1].isalnum() or surface_text[rel_start - 1] == "_"):
        return False
    if rel_end < len(surface_text) and (surface_text[rel_end].isalnum() or surface_text[rel_end] == "_"):
        return False
    before = surface_text[left_span["end"]:relation_span["start"]]
    after = surface_text[relation_span["end"]:right_span["start"]]
    for chunk in (before, after):
        normalized = chunk.replace("\u2019", "'").replace("\u2018", "'").casefold()
        for token in _WORD_TOKEN.findall(normalized):
            if token in _RELATION_CONTEXT_TOKENS or token.endswith("n't"):
                return False
    return True


def _validate_calculation(
    calculation: dict[str, Any],
    citations: list[dict[str, Any]],
    frozen_sources: tuple[Source, ...],
    verdict: str,
    path: str,
    prose_spans: dict[str, dict[str, Any]],
    surface_text: str,
    passage_index: dict[str, dict[str, str]],
) -> dict[str, Any]:
    _strict_calculation_keys(calculation, path)
    try:
        result = calculations.check_calculation(calculation, frozen_sources)
    except calculations.CalculationInputError:
        raise ClaimReviewError(
            "invalid_calculation", "calculation input is invalid", path
        ) from None
    if not _groundings_inside_citations(calculation, citations, passage_index):
        raise ClaimReviewError(
            "calculation_citation_mismatch",
            "calculation grounding spans must lie inside the cited source passages at numeric token boundaries",
            path,
        )
    operation = calculation["operation"]
    if operation in {"difference", "percentage_change"}:
        _validate_result_span(
            prose_spans["result_span"], calculation, operation, path, surface_text
        )
    elif operation == "compare":
        left_span = prose_spans["left_span"]
        relation_span = prose_spans["relation_span"]
        right_span = prose_spans["right_span"]
        if not (
            left_span["end"] <= relation_span["start"]
            and relation_span["end"] <= right_span["start"]
        ):
            raise ClaimReviewError(
                "calculation_span_order",
                "left, relation and right spans must be ordered and disjoint on the same finished surface",
                path,
            )
        context_ok = _relation_context_ok(
            surface_text, left_span, relation_span, right_span
        )
        if not context_ok and verdict != "unresolved":
            raise ClaimReviewError(
                "calculation_relation_context",
                "prose relation context contains negation, another comparator, or ambiguous wording",
                path,
            )
        _validate_prose_operand_span(
            left_span, calculation["left"], "left", verdict, path, surface_text
        )
        _validate_prose_operand_span(
            right_span, calculation["right"], "right", verdict, path, surface_text
        )
        if context_ok:
            _validate_relation_span(
                relation_span, calculation["operator"], verdict, path
            )
    if verdict == "supported":
        if result.status == "numerically_inconsistent":
            raise ClaimReviewError(
                "calculation_inconsistent",
                "arithmetic check contradicts a supported calculation",
                path,
            )
        if result.status != "numerically_consistent":
            raise ClaimReviewError(
                "calculation_unresolved",
                "arithmetic check could not resolve a supported calculation",
                path,
            )
    return {
        "status": result.status,
        "reason": result.reason,
        "actual": result.actual,
        "expected": result.expected,
    }


def _local_unresolved_review(
    *,
    assertion_id: str,
    reason: str,
    scope: dict[str, str],
    certainty: dict[str, str],
    inference: dict[str, str],
    citations: list[dict[str, Any]],
    part: str,
    error: ExtractionError,
) -> dict[str, Any]:
    detail = f"{error.code}: {error.detail}" if error.detail else error.code
    return {
        "id": assertion_id,
        "verdict": "unresolved",
        "reason": (
            f"{reason} [local unresolved: malformed {part} ({detail})]"
        ),
        "scope": scope,
        "certainty": certainty,
        "inference": inference,
        "citations": citations,
        "local_error": {
            "part": part,
            "code": error.code,
            "detail": error.detail,
        },
    }


def _parse_assertion_review(
    raw: Any,
    *,
    expected_assertions: dict[str, dict[str, Any]],
    parsed: dict[str, dict[str, Any]],
    passage_index: dict[str, dict[str, str]],
    surface_texts: dict[str, str],
    frozen_sources: tuple[Source, ...],
) -> None:
    path = "/response/assertions"
    if type(raw) is not dict:
        raise ClaimReviewError("wrong_type", "assertion review must be an object", path)
    if "id" not in raw:
        raise ClaimReviewError(
            "missing_key", "assertion review is missing required keys", path
        )
    assertion_id = _extraction._require_string(
        raw["id"], path, "assertion review.id"
    )
    if assertion_id not in expected_assertions:
        raise ClaimReviewError(
            "unknown_assertion", "assertion review names an unknown assertion", path
        )
    if assertion_id in parsed:
        raise ClaimReviewError(
            "duplicate_assertion", "assertion was reviewed more than once", path
        )
    assertion = expected_assertions[assertion_id]
    has_calculation = "calculation" in raw
    calculation_candidate = raw.get("calculation")
    operation = None
    if has_calculation and type(calculation_candidate) is dict:
        candidate_operation = calculation_candidate.get("operation")
        if type(candidate_operation) is str:
            operation = candidate_operation
    if not has_calculation:
        expected_keys = _ASSERTION_REVIEW_KEYS
    elif operation == "compare":
        expected_keys = _ASSERTION_REVIEW_COMPARE_KEYS
    elif operation in {"difference", "percentage_change"}:
        expected_keys = _ASSERTION_REVIEW_RESULT_KEYS
    else:
        expected_keys = _ASSERTION_REVIEW_CALC_KEYS
    shape_error: ClaimReviewError | None = None
    keys = set(raw)
    if keys != expected_keys:
        changed = keys ^ expected_keys
        if has_calculation and changed <= _ASSERTION_REVIEW_CALC_SHAPE_KEYS:
            extra = sorted(keys - expected_keys)
            missing = sorted(expected_keys - keys)
            parts: list[str] = []
            if extra:
                parts.append("unexpected keys: " + ", ".join(extra))
            if missing:
                parts.append("missing keys: " + ", ".join(missing))
            shape_error = ClaimReviewError(
                "extra_key" if extra else "missing_key",
                "assertion review calculation shape has " + "; ".join(parts),
                path,
            )
        else:
            _extraction._exact(raw, expected_keys, path, "assertion review")
    verdict = _extraction._require_string(
        raw["verdict"], path, "assertion review.verdict"
    )
    if verdict not in _ASSERTION_VERDICTS:
        raise ClaimReviewError(
            "invalid_verdict", "assertion review verdict is not supported", path
        )
    reason = _require_reason(raw["reason"], path, "assertion review.reason")
    scope = _parse_dimension(raw["scope"], _SCOPE_STATUSES, path, "assertion review.scope")
    certainty = _parse_dimension(
        raw["certainty"], _CERTAINTY_STATUSES, path, "assertion review.certainty"
    )
    inference = _parse_dimension(
        raw["inference"], _INFERENCE_STATUSES, path, "assertion review.inference"
    )
    try:
        citations = _parse_citations(raw["citations"], passage_index, path)
        if verdict in {"supported", "contradicted"} and not citations:
            raise ClaimReviewError(
                "missing_evidence",
                "a supported or contradicted assertion review needs at least one citation",
                path,
            )
    except ExtractionError as exc:
        parsed[assertion_id] = _local_unresolved_review(
            assertion_id=assertion_id,
            reason=reason,
            scope=scope,
            certainty=certainty,
            inference=inference,
            citations=[],
            part="citation",
            error=exc,
        )
        return
    if verdict == "supported":
        if scope["status"] not in _SUPPORTED_SCOPE:
            raise ClaimReviewError(
                "inconsistent_review",
                "a supported assertion has a scope not supported by its evidence",
                path,
            )
        if certainty["status"] not in _SUPPORTED_CERTAINTY:
            raise ClaimReviewError(
                "inconsistent_review",
                "a supported assertion has stronger or different certainty than its evidence",
                path,
            )
        if inference["status"] not in _SUPPORTED_INFERENCE:
            raise ClaimReviewError(
                "inconsistent_review",
                "a supported assertion rests on an unsupported inference",
                path,
            )
    if shape_error is not None:
        parsed[assertion_id] = _local_unresolved_review(
            assertion_id=assertion_id,
            reason=reason,
            scope=scope,
            certainty=certainty,
            inference=inference,
            citations=citations,
            part="calculation",
            error=shape_error,
        )
        return
    entry: dict[str, Any] = {
        "id": assertion_id,
        "verdict": verdict,
        "reason": reason,
        "scope": scope,
        "certainty": certainty,
        "inference": inference,
        "citations": citations,
    }
    if any(citation.get("literal_repaired") is True for citation in citations):
        entry["literal_repaired"] = True
    if has_calculation:
        try:
            calculation = raw["calculation"]
            if type(calculation) is not dict:
                raise ClaimReviewError(
                    "wrong_type", "calculation must be an object", path
                )
            calculation = copy.deepcopy(calculation)
            surface_text = surface_texts[assertion["path"]]
            segment = surface_text[assertion["start"]:assertion["end"]]
            assertion_ranges: list[tuple[int, int]] = []
            cursor = 0
            while True:
                found = segment.find(assertion["text"], cursor)
                if found < 0:
                    break
                low = assertion["start"] + found
                assertion_ranges.append((low, low + len(assertion["text"])))
                cursor = found + 1
            if not assertion_ranges:
                raise ClaimReviewError(
                    "invalid_extraction",
                    "extraction assertion text is not inside its finished surface segment",
                    path,
                )
            prose_spans: dict[str, dict[str, Any]] = {}
            operation = calculation.get("operation")
            if operation in {"difference", "percentage_change"}:
                prose_spans["result_span"] = _parse_finished_span(
                    raw["result_span"],
                    surface_text=surface_text,
                    assertion_ranges=assertion_ranges,
                    path=path,
                    label="assertion review.result_span",
                )
            elif operation == "compare":
                for key in ("left_span", "right_span", "relation_span"):
                    prose_spans[key] = _parse_finished_span(
                        raw[key],
                        surface_text=surface_text,
                        assertion_ranges=assertion_ranges,
                        path=path,
                        label=f"assertion review.{key}",
                    )
            calculation_check = _validate_calculation(
                calculation,
                citations,
                frozen_sources,
                verdict,
                path,
                prose_spans,
                surface_text,
                passage_index,
            )
        except ExtractionError as exc:
            if exc.code == "invalid_extraction":
                raise
            parsed[assertion_id] = _local_unresolved_review(
                assertion_id=assertion_id,
                reason=reason,
                scope=scope,
                certainty=certainty,
                inference=inference,
                citations=citations,
                part="calculation",
                error=exc,
            )
            return
        entry["calculation"] = calculation
        entry["calculation_check"] = calculation_check
        for key, span in prose_spans.items():
            entry[key] = span
    parsed[assertion_id] = entry


def _word_tokens(value: str) -> list[str]:
    return _ATTRIBUTION_WORD.findall(value.casefold())


def _trim_attribution_stopwords(tokens: list[str]) -> list[str]:
    start = 0
    end = len(tokens)
    while start < end and tokens[start] in _ATTRIBUTION_STOPWORDS:
        start += 1
    while end > start and tokens[end - 1] in _ATTRIBUTION_STOPWORDS:
        end -= 1
    return tokens[start:end]


def _attribution_sequences(attribution: str) -> list[tuple[str, ...]]:
    sequences: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()

    def push(segment: str) -> None:
        tokens = _trim_attribution_stopwords(_word_tokens(segment))
        if not tokens:
            return
        key = tuple(tokens)
        if key not in seen:
            seen.add(key)
            sequences.append(key)

    def push_with_parts(segment: str) -> None:
        push(segment)
        for part in re.split(r"\s*,\s*|\s+and\s+|\s*&\s*", segment, flags=re.IGNORECASE):
            if part.strip() and part.strip() != segment.strip():
                push(part)

    for clause in re.split(r"[;\n]+", attribution):
        clause = clause.strip()
        if not clause:
            continue
        push_with_parts(clause)
        for match in re.finditer(r"\(([^()]*)\)", clause):
            inner = match.group(1)
            outer = (clause[: match.start()] + " " + clause[match.end() :]).strip()
            if outer:
                push_with_parts(outer)
            if inner:
                stripped = re.sub(
                    r"^(?:reported\s+by|citing|cites?|origin|according\s+to|source)\s*[:\-]?\s*",
                    "",
                    inner.strip(),
                    flags=re.IGNORECASE,
                )
                push_with_parts(stripped)
    return sequences


def _contains_token_subsequence(
    tokens: Sequence[str], needle: Sequence[str]
) -> bool:
    if not needle or len(needle) > len(tokens):
        return False
    width = len(needle)
    for index in range(len(tokens) - width + 1):
        if tuple(tokens[index : index + width]) == tuple(needle):
            return True
    return False


def _remove_token_subsequence(
    tokens: list[str], needle: Sequence[str]
) -> list[str]:
    if not needle or len(needle) > len(tokens):
        return tokens
    width = len(needle)
    for index in range(len(tokens) - width + 1):
        if tuple(tokens[index : index + width]) == tuple(needle):
            return tokens[:index] + tokens[index + width :]
    return tokens


def _copy_paragraph_context(
    copy_spans: Sequence[dict[str, Any]], surface_texts: dict[str, str]
) -> str:
    chunks: list[str] = []
    for span in copy_spans:
        text = surface_texts[span["path"]]
        start = span["start"]
        end = span["end"]
        left = text.rfind("\n\n", 0, start)
        left = 0 if left < 0 else left + 2
        right = text.find("\n\n", end)
        right = len(text) if right < 0 else right
        chunks.append(text[left:right])
    return "\n".join(chunks)


def _attribution_present(
    point: dict[str, Any],
    copy_spans: Sequence[dict[str, Any]],
    surface_texts: dict[str, str],
) -> bool:
    context = _copy_paragraph_context(copy_spans, surface_texts)
    tokens = _word_tokens(context)
    description_tokens = _word_tokens(point.get("description", ""))
    if description_tokens:
        tokens = _remove_token_subsequence(tokens, description_tokens)
    for sequence in _attribution_sequences(point.get("attribution", "")):
        if len(sequence) == 1 and len(sequence[0]) < 3:
            continue
        if _contains_token_subsequence(tokens, sequence):
            return True
    return False


def _parse_required_point_review(
    raw: Any,
    *,
    points_by_id: dict[str, dict[str, Any]],
    parsed: dict[str, dict[str, Any]],
    passage_index: dict[str, dict[str, str]],
    surface_texts: dict[str, str],
) -> None:
    path = "/response/required_points"
    if type(raw) is not dict:
        raise ClaimReviewError("wrong_type", "required point review must be an object", path)
    if "id" not in raw:
        raise ClaimReviewError(
            "missing_key", "required point review is missing required keys", path
        )
    point_id = _extraction._require_string(raw["id"], path, "required point review.id")
    if point_id not in points_by_id:
        raise ClaimReviewError(
            "unknown_required_point",
            "required point review names an unknown required point",
            path,
        )
    if point_id in parsed:
        raise ClaimReviewError(
            "duplicate_required_point", "required point was reviewed more than once", path
        )
    _extraction._exact(raw, _REQUIRED_POINT_REVIEW_KEYS, path, "required point review")
    verdict = _extraction._require_string(
        raw["verdict"], path, "required point review.verdict"
    )
    if verdict not in _REQUIRED_POINT_VERDICTS:
        raise ClaimReviewError(
            "invalid_verdict", "required point review verdict is not supported", path
        )
    reason = _require_reason(raw["reason"], path, "required point review.reason")
    citations = _parse_citations(raw["citations"], passage_index, path)
    copy_spans = _parse_copy_spans(raw["copy_spans"], surface_texts, path)
    if verdict == "present":
        if not citations:
            raise ClaimReviewError(
                "missing_evidence",
                "a present required point needs at least one citation",
                path,
            )
        if not copy_spans:
            raise ClaimReviewError(
                "missing_copy_span",
                "a present required point needs an exact finished-copy span",
                path,
            )
    elif copy_spans:
        raise ClaimReviewError(
            "inconsistent_review",
            "an omitted required point cannot cite a finished-copy span",
            path,
        )
    point = points_by_id[point_id]
    attribution_missing = False
    if verdict == "present" and point.get("attribution_required") is True:
        if not _attribution_present(point, copy_spans, surface_texts):
            attribution_missing = True
            verdict = "omitted"
            reason = (
                f"{reason} [missing attribution: the copy does not establish "
                "the required in-text attribution]"
            )
    parsed[point_id] = {
        "id": point_id,
        "verdict": verdict,
        "reason": reason,
        "citations": citations,
        "copy_spans": copy_spans,
    }
    if any(citation.get("literal_repaired") is True for citation in citations):
        parsed[point_id]["literal_repaired"] = True
    if attribution_missing:
        parsed[point_id]["attribution_missing"] = True


def _parse_response(
    raw: Any,
    request: dict[str, Any],
    *,
    passage_index: dict[str, dict[str, str]],
    frozen_sources: tuple[Source, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    response = _extraction._load_json(raw)
    _extraction._exact(response, _RESPONSE_KEYS, "/response", "response")
    version = _extraction._require_string(
        response["version"], "/response", "response.version"
    )
    if version != request["version"]:
        raise ClaimReviewError(
            "invalid_version", "response version does not match request", "/response"
        )
    digest = _extraction._require_string(
        response["digest"], "/response", "response.digest"
    )
    if digest != request["digest"]:
        raise ClaimReviewError("stale_digest", "response digest is stale", "/response")

    raw_assertions = response["assertions"]
    if type(raw_assertions) is not list:
        raise ClaimReviewError(
            "wrong_type", "response.assertions must be a list", "/response"
        )
    surface_texts = {
        surface["path"]: _extraction._surface_text(surface)
        for surface in request["surfaces"]
    }
    expected_assertions = {item["id"]: item for item in request["assertions"]}
    parsed_assertions: dict[str, dict[str, Any]] = {}
    for item in raw_assertions:
        _parse_assertion_review(
            item,
            expected_assertions=expected_assertions,
            parsed=parsed_assertions,
            passage_index=passage_index,
            surface_texts=surface_texts,
            frozen_sources=frozen_sources,
        )
    for assertion in request["assertions"]:
        if assertion["id"] not in parsed_assertions:
            raise ClaimReviewError(
                "missing_assertion",
                "response omitted one or more assertions",
                "/response/assertions",
            )

    raw_points = response["required_points"]
    if type(raw_points) is not list:
        raise ClaimReviewError(
            "wrong_type", "response.required_points must be a list", "/response"
        )
    points_by_id = {item["id"]: item for item in request["required_points"]}
    parsed_points: dict[str, dict[str, Any]] = {}
    for item in raw_points:
        _parse_required_point_review(
            item,
            points_by_id=points_by_id,
            parsed=parsed_points,
            passage_index=passage_index,
            surface_texts=surface_texts,
        )
    for point in request["required_points"]:
        if point["id"] not in parsed_points:
            raise ClaimReviewError(
                "missing_required_point",
                "response omitted one or more required points",
                "/response/required_points",
            )

    return (
        [parsed_assertions[assertion["id"]] for assertion in request["assertions"]],
        [parsed_points[point["id"]] for point in request["required_points"]],
    )


def _result(
    *,
    complete: bool,
    blockers: list[dict[str, Any]],
    request: dict[str, Any] | None = None,
    extraction_result: dict[str, Any] | None = None,
    pinned: dict[str, dict[str, str]] | None = None,
    assertion_reviews: list[dict[str, Any]] | None = None,
    required_point_reviews: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if extraction_result is not None and extraction_result.get("identity"):
        identity = copy.deepcopy(extraction_result["identity"])
    elif pinned is not None:
        identity = {
            "writer": dict(pinned["writer"]),
            "checker": dict(pinned["checker"]),
        }
    else:
        identity = {"writer": None, "checker": None}
    source = request or extraction_result or {}
    return {
        "version": RESULT_VERSION,
        "request_version": (request or {}).get("version", REQUEST_VERSION),
        "digest": (request or {}).get("digest"),
        "locale": source.get("locale"),
        "deliverable": source.get("deliverable"),
        "identity": identity,
        "complete": complete,
        "blockers": blockers,
        "assertion_reviews": assertion_reviews or [],
        "required_point_reviews": required_point_reviews or [],
    }


def _expand_assertion_reviews(
    surface_paths: list[str],
    review_request: dict[str, Any],
    parsed_reviews: list[dict[str, Any]],
    aliases: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Map each unique request verdict back onto every identical surface path."""
    reviews_by_id = {item["id"]: item for item in parsed_reviews}
    generated: dict[str, list[dict[str, Any]]] = {}
    for assertion in review_request["assertions"]:
        review = reviews_by_id[assertion["id"]]
        paths = aliases.get(assertion["path"], [assertion["path"]])
        for path in paths:
            entry = copy.deepcopy(review)
            entry["path"] = path
            entry["start"] = assertion["start"]
            entry["end"] = assertion["end"]
            entry["text"] = assertion["text"]
            generated.setdefault(path, []).append(entry)
    expanded: list[dict[str, Any]] = []
    for path in surface_paths:
        expanded.extend(generated.get(path, []))
    for index, entry in enumerate(expanded):
        entry["id"] = f"a{index}"
    return expanded


def _expand_extraction_result(
    extraction_result: dict[str, Any], inventory: dict[str, Any]
) -> dict[str, Any]:
    """Expand canonical extraction segments back onto every alias surface."""
    parsed_by_path = {
        surface["path"]: surface for surface in extraction_result.get("surfaces", [])
    }
    canonical, _aliases = _extraction.canonical_surfaces(inventory["surfaces"])
    canonical_by_text = {
        _extraction._surface_text(surface): surface["path"]
        for surface in canonical
    }
    surfaces: list[dict[str, Any]] = []
    assertions: list[dict[str, Any]] = []
    for surface in inventory["surfaces"]:
        canonical_path = canonical_by_text.get(_extraction._surface_text(surface))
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
            if segment["classification"] not in {"assertive", "recommendation"}:
                continue
            for assertion in segment.get("assertions", []):
                assertions.append(
                    {
                        "path": surface["path"],
                        "start": segment["start"],
                        "end": segment["end"],
                        "text": assertion["text"],
                    }
                )
    return {**extraction_result, "surfaces": surfaces, "assertions": assertions}


def _build_legacy_review_request(
    expanded: dict[str, Any],
    pinned: dict[str, dict[str, str]],
    wire_sources: list[dict[str, Any]],
    required_points: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pre-dedupe review request shape, for validating saved old responses."""
    surfaces: list[dict[str, Any]] = []
    for surface in expanded.get("surfaces", []):
        item: dict[str, Any] = {
            "path": surface["path"],
            "type": surface["type"],
            "value": copy.deepcopy(surface["value"]),
        }
        if "slot" in surface:
            item["slot"] = surface["slot"]
        surfaces.append(item)
    assertions = [
        {
            "id": f"a{index}",
            "path": assertion["path"],
            "start": assertion["start"],
            "end": assertion["end"],
            "text": assertion["text"],
        }
        for index, assertion in enumerate(expanded.get("assertions", []))
    ]
    digest_payload = {
        "version": REQUEST_VERSION,
        "locale": expanded["locale"],
        "deliverable": expanded["deliverable"],
        "extraction_digest": expanded["digest"],
        "surfaces": surfaces,
        "assertions": assertions,
        "required_points": required_points,
        "sources": wire_sources,
        "pin": {
            "writer": dict(pinned["writer"]),
            "checker": dict(pinned["checker"]),
        },
    }
    digest = "sha256:" + hashlib.sha256(
        _canonical_json(digest_payload).encode("utf-8")
    ).hexdigest()
    return {
        "version": REQUEST_VERSION,
        "digest": digest,
        "locale": expanded["locale"],
        "deliverable": expanded["deliverable"],
        "surfaces": copy.deepcopy(surfaces),
        "assertions": copy.deepcopy(assertions),
        "required_points": copy.deepcopy(required_points),
        "sources": copy.deepcopy(wire_sources),
    }


def _parse_legacy_review_response(
    *,
    raw: str,
    request: dict[str, Any],
    extraction_result: dict[str, Any],
    inventory: dict[str, Any],
    pinned: dict[str, dict[str, str]],
    wire_sources: list[dict[str, Any]],
    required_points: list[dict[str, Any]],
    passage_index: dict[str, dict[str, str]],
    frozen_sources: tuple[Any, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Validate a saved pre-dedupe response against its exact old request.

    The response proves its digest against the reconstructed legacy request,
    then only the canonical request assertions are mapped back; every review
    in the legacy response is validated by the strict parser first.
    """
    expanded = _expand_extraction_result(extraction_result, inventory)
    legacy_request = _build_legacy_review_request(
        expanded, pinned, wire_sources, required_points
    )
    try:
        response = _extraction._load_json(raw)
    except ExtractionError:
        return None
    if type(response) is not dict or response.get("digest") != legacy_request["digest"]:
        return None
    legacy_assertions, legacy_points = _parse_response(
        raw,
        legacy_request,
        passage_index=passage_index,
        frozen_sources=frozen_sources,
    )
    legacy_by_id = {item["id"]: item for item in legacy_assertions}
    legacy_ids_by_key: dict[tuple[str, int, int, str], list[str]] = {}
    for assertion in legacy_request["assertions"]:
        key = (
            assertion["path"],
            int(assertion["start"]),
            int(assertion["end"]),
            assertion["text"],
        )
        legacy_ids_by_key.setdefault(key, []).append(assertion["id"])
    canonical_assertions: list[dict[str, Any]] = []
    for assertion in request["assertions"]:
        key = (
            assertion["path"],
            int(assertion["start"]),
            int(assertion["end"]),
            assertion["text"],
        )
        candidates = legacy_ids_by_key.get(key)
        if not candidates:
            return None
        legacy_id = candidates.pop(0)
        review = copy.deepcopy(legacy_by_id[legacy_id])
        review["id"] = assertion["id"]
        canonical_assertions.append(review)
    return canonical_assertions, legacy_points


def _expand_copy_spans(
    spans: list[dict[str, Any]], aliases: dict[str, list[str]]
) -> list[dict[str, Any]]:
    canonical_by_path = {
        path: canonical
        for canonical, paths in aliases.items()
        for path in paths
    }
    expanded: list[dict[str, Any]] = []
    for span in spans:
        canonical = canonical_by_path.get(span["path"], span["path"])
        target_paths = aliases.get(canonical, [span["path"]])
        for path in target_paths:
            entry = copy.deepcopy(span)
            entry["path"] = path
            expanded.append(entry)
    return expanded


def review_artifact(
    artifact: Artifact,
    sources: Sequence[Source],
    *,
    pin: dict[str, Any],
    extraction_transport: Callable[[dict[str, Any]], dict[str, Any]],
    review_transport: Callable[[dict[str, Any]], dict[str, Any]],
    required_points: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Run one offline/injected independent claim review, failing closed.

    The retained sources, required points and pin are validated before any
    transport runs. Extraction is executed through the real
    :func:`extract_artifact` boundary; an incomplete extraction blocks review
    before the review transport is called. The returned review is never an
    approval, publication, reviewability or truth verdict.
    """
    if not isinstance(artifact, Artifact):
        return _result(
            complete=False,
            blockers=[
                {
                    "code": "invalid_artifact",
                    "path": None,
                    "detail": "review_artifact expects editorial.models.Artifact",
                }
            ],
        )
    try:
        pinned = _extraction._validate_pin(pin)
    except ExtractionError as exc:
        return _result(complete=False, blockers=[exc.blocker()])
    try:
        frozen_sources = _freeze_sources(sources)
        required = _validate_required_points(required_points)
    except ExtractionError as exc:
        return _result(complete=False, blockers=[exc.blocker()], pinned=pinned)

    try:
        extraction_result = _extraction.extract_artifact(
            artifact, extraction_transport, pin=pinned
        )
    except Exception:
        return _result(
            complete=False,
            blockers=[
                {
                    "code": "extraction_error",
                    "path": None,
                    "detail": "extraction failed",
                }
            ],
            pinned=pinned,
        )
    if not extraction_result.get("complete") or extraction_result.get("blockers"):
        blockers = list(extraction_result.get("blockers") or [])
        if not blockers:
            blockers = [
                {
                    "code": "incomplete_extraction",
                    "path": None,
                    "detail": "extraction did not complete",
                }
            ]
        return _result(
            complete=False,
            blockers=blockers,
            extraction_result=extraction_result,
            pinned=pinned,
        )
    expected_identity = {
        "writer": dict(pinned["writer"]),
        "checker": dict(pinned["checker"]),
    }
    if extraction_result.get("identity") != expected_identity:
        return _result(
            complete=False,
            blockers=[
                {
                    "code": "invalid_extraction",
                    "path": None,
                    "detail": "extraction identity does not match the pinned identity",
                }
            ],
            extraction_result=extraction_result,
            pinned=pinned,
        )

    wire_sources = _wire_sources(frozen_sources)
    passage_index = _passage_index(frozen_sources)
    frozen_sources_for_calc = _calculation_sources(frozen_sources)
    request = _build_review_request(
        extraction_result, pinned, wire_sources, required
    )
    if not callable(review_transport):
        return _result(
            complete=False,
            blockers=[
                {
                    "code": "invalid_transport",
                    "path": None,
                    "detail": "review transport must be callable",
                }
            ],
            request=request,
            extraction_result=extraction_result,
            pinned=pinned,
        )
    try:
        envelope = review_transport(copy.deepcopy(request))
    except Exception:
        return _result(
            complete=False,
            blockers=[
                {
                    "code": "transport_error",
                    "path": None,
                    "detail": "transport failed",
                }
            ],
            request=request,
            extraction_result=extraction_result,
            pinned=pinned,
        )
    raw: str | None = None
    try:
        raw, routing = _extraction._unpack_envelope(envelope, pinned)
        if routing["checker"] != extraction_result["identity"]["checker"]:
            raise ClaimReviewError(
                "checker_mismatch",
                "review checker does not match the pinned extraction checker",
            )
        assertion_reviews, required_point_reviews = _parse_response(
            raw,
            request,
            passage_index=passage_index,
            frozen_sources=frozen_sources_for_calc,
        )
    except ExtractionError as exc:
        recovered = None
        if raw is not None and exc.code in {
            "stale_digest",
            "unknown_assertion",
            "missing_assertion",
            "duplicate_assertion",
        }:
            try:
                inventory = inventory_artifact(artifact)
            except Exception:
                inventory = None
            if inventory is not None:
                try:
                    recovered = _parse_legacy_review_response(
                        raw=raw,
                        request=request,
                        extraction_result=extraction_result,
                        inventory=inventory,
                        pinned=pinned,
                        wire_sources=wire_sources,
                        required_points=required,
                        passage_index=passage_index,
                        frozen_sources=frozen_sources_for_calc,
                    )
                except ExtractionError:
                    recovered = None
        if recovered is None:
            return _result(
                complete=False,
                blockers=[exc.blocker()],
                request=request,
                extraction_result=extraction_result,
                pinned=pinned,
            )
        assertion_reviews, required_point_reviews = recovered
    try:
        inventory = inventory_artifact(artifact)
    except Exception:
        return _result(
            complete=False,
            blockers=[
                {
                    "code": "invalid_surfaces",
                    "path": None,
                    "detail": "artifact surfaces could not be inventoried",
                }
            ],
            request=request,
            extraction_result=extraction_result,
            pinned=pinned,
        )
    canonical, aliases = _extraction.canonical_surfaces(inventory["surfaces"])
    assertion_reviews = _expand_assertion_reviews(
        [surface["path"] for surface in inventory["surfaces"]],
        request,
        assertion_reviews,
        aliases,
    )
    for point_review in required_point_reviews:
        point_review["copy_spans"] = _expand_copy_spans(
            point_review.get("copy_spans", []), aliases
        )
    return _result(
        complete=True,
        blockers=[],
        request=request,
        extraction_result=extraction_result,
        pinned=pinned,
        assertion_reviews=assertion_reviews,
        required_point_reviews=required_point_reviews,
    )
