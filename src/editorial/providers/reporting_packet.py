"""Bounded Q2 -> Q3 bridge: pinned manifest + provenance -> reporting policy.

The evidence provider's ``manifest/1`` document and provenance registry are
trusted inputs fetched and authenticated outside this module. This module does
not fetch, sign or mutate anything. It:

- validates the real ``manifest/1`` contract (including the provider's canonical
  hash rule, ``hash`` excluded) and the exact pinned expectation;
- verifies pinned context tenant/site and pinned research runs against the
  expected runs and the passages' run ids;
- blocks resurrection of withdrawn or conflicted owner fields, including through
  crawl passages;
- requires an explicitly complete trusted provenance registry bound to the
  manifest hash and assignment scope, covering every pinned passage with zero
  (screened irrelevant) or more fact records, so opposing evidence cannot be
  hidden and stale classifications cannot transfer to altered text;
- fails closed when completeness is threatened by ``excerpt_truncated`` or
  ``passages_truncated`` gaps pending a scope proof;
- binds observations to real passage ids, source ids, exact quote slices,
  registered fact tuples, authority and provenance roots, with distinct
  deterministic ids for multiple facts from one passage;
- returns compact selected evidence ``Source`` objects built by the existing
  evidence adapter, an immutable packet digest over actual content, and either
  the ``decide_commission`` result or an explicit ``ReportingHold``.

Coverage and reporting stay separate: the request's canonical coverage snapshot
passes through unchanged; only reporting observations are bound from the
manifest and registry.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from ..models import Source
from .commission import (
    OWNERSHIP_EXTERNAL,
    OWNERSHIP_OWN,
    SOURCE_OWNER,
    SOURCE_PRIMARY,
    Authority,
    CommissionDecision,
    CommissionRequest,
    FactAssertion,
    ReportingObservation,
    RequiredFact,
    Scope,
    decide_commission,
)
from .evidence import sources_from_manifest

PACKET_SCHEMA = "reporting-packet/1"
MANIFEST_SCHEMA = "manifest/1"

ELIGIBILITY_PRIMARY = "primary"
ELIGIBILITY_OWNER = "owner"
ELIGIBILITY_INELIGIBLE = "ineligible"
_ELIGIBILITIES = frozenset(
    {ELIGIBILITY_PRIMARY, ELIGIBILITY_OWNER, ELIGIBILITY_INELIGIBLE}
)

TRUNCATION_GAPS = frozenset({"excerpt_truncated", "passages_truncated"})

BUSINESS_FIELDS = frozenset(
    {
        "businessName",
        "services",
        "location",
        "serviceArea",
        "differentiators",
        "verifiedTrustEvidence",
        "audienceMotivations",
        "concerns",
        "conversionGoals",
        "voice",
        "prohibitedClaims",
        "market",
        "audienceMarket",
        "audienceMarkets",
        "audienceLanguages",
    }
)
DELIVERABLE_KINDS = frozenset(
    {
        "article",
        "guide",
        "newsletter_edition",
        "social_copy",
        "site_copy",
        "translation",
        "collection_entry",
    }
)
RESEARCH_PURPOSES = DELIVERABLE_KINDS | {"market"}
RESEARCH_STATUSES = frozenset(
    {
        "queued",
        "running",
        "completed",
        "completed_with_gaps",
        "failed",
        "cancelled",
    }
)
PROVENANCE_KINDS = frozenset(
    {
        "owner_input",
        "admin_input",
        "intake",
        "official_source",
        "research_observation",
        "ai_observation",
    }
)
RESOLVED_STATUSES = frozenset(
    {
        "owner_confirmed",
        "admin_confirmed",
        "verified",
        "assumed",
        "advised",
        "unknown",
    }
)
PUBLICATION_USES = frozenset({"approved", "internal_only", "unknown"})
PASSAGE_KINDS = frozenset({"research", "crawl"})

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
_MANIFEST_HASH = re.compile(r"^sha256:[0-9a-f]{64}$")
_LOCALE = re.compile(r"^[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")

_MANIFEST_KEYS = (
    "schemaVersion",
    "id",
    "hash",
    "tenantId",
    "siteId",
    "purpose",
    "scope",
    "pins",
    "business",
    "withdrawn",
    "passages",
    "conflicts",
    "gaps",
    "createdAt",
    "expiresAt",
)
_SCOPE_KEYS = ("market", "city", "topics", "languages", "window")
_PINS_KEYS = ("context", "knowledge", "crawl", "research")
_CONTEXT_KEYS = ("tenantId", "siteId", "profileId", "profileRevision", "profileHash")
_KNOWLEDGE_KEYS = (
    "schemaVersion",
    "tenantId",
    "siteId",
    "projectId",
    "documentId",
    "revision",
    "acceptedRevision",
    "state",
    "hash",
)
_CRAWL_PIN_KEYS = (
    "siteId",
    "crawlId",
    "pageId",
    "url",
    "fetchedAt",
    "contentHash",
)
_RESEARCH_PIN_KEYS = ("runId", "purpose", "status", "finishedAt", "costUsd")
_RESOLVED_FACT_KEYS = (
    "value",
    "status",
    "provenance",
    "sourceId",
    "publicationUse",
    "observedAt",
)
_PASSAGE_KEYS = (
    "passageId",
    "runId",
    "sourceId",
    "kind",
    "url",
    "title",
    "publisher",
    "publishedAt",
    "fetchedAt",
    "contentHash",
    "language",
    "quote",
    "internalUseOnly",
)
_CONFLICT_KEYS = ("field", "statements")
_CONFLICT_STATEMENT_KEYS = ("sourceId", "value", "status")
_GAP_KEYS = ("field", "why")


@dataclass(frozen=True)
class ManifestExpectation:
    """The exact manifest identity the caller already pinned and trusted."""

    manifest_id: str
    manifest_hash: str
    tenant_id: str
    site_id: str
    purpose: str
    created_at: str
    expires_at: str
    selected_run_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProvenanceRecord:
    """Trusted provenance bound to one pinned manifest passage id."""

    authority: Authority | None
    root: str
    eligibility: str
    fact: FactAssertion
    quote_start: int
    quote_end: int


@dataclass(frozen=True)
class ProvenanceRegistry:
    """Trusted provenance classifications bound to one pinned manifest.

    ``manifest_hash`` and ``scope`` bind the registry to the exact manifest
    text and assignment so stale classifications cannot transfer to altered
    evidence. ``records`` maps every pinned passage id to zero (explicitly
    screened irrelevant) or more records: one passage may establish several
    facts or carry conflicting amounts. ``complete`` must be explicitly true;
    every pinned passage key must be present, even when its sequence is empty.
    """

    manifest_hash: str
    scope: Scope
    records: Mapping[str, Sequence[ProvenanceRecord]]
    complete: bool = False


@dataclass(frozen=True)
class ReportingHold:
    """The bridge could not bind trustworthy proof, so no decision was made."""

    reason: str
    missing_refs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"reason": self.reason, "missing_refs": list(self.missing_refs)}


@dataclass(frozen=True)
class ReportingPacketInputs:
    """Raw packet inputs returned by a trusted injected commissioning provider.

    ``assignment_id`` identifies the pinned editorial assignment (the post id)
    these inputs were prepared for. The orchestrator validates that identity and
    the post/manifest bindings, then calls :func:`build_reporting_packet` itself;
    returning this object does not make any field trusted evidence.
    """

    assignment_id: str
    manifest: Mapping[str, Any]
    expected: ManifestExpectation
    request: CommissionRequest
    provenance: ProvenanceRegistry


@dataclass(frozen=True)
class ReportingPacket:
    """One immutable commissioning packet and its result or explicit hold."""

    sources: tuple[Source, ...]
    packet_digest: str
    decision: CommissionDecision | None
    hold: ReportingHold | None
    selected_passage_ids: tuple[str, ...] = ()

    @property
    def held(self) -> bool:
        return self.hold is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PACKET_SCHEMA,
            "packet_digest": self.packet_digest,
            "selected_passage_ids": list(self.selected_passage_ids),
            "source_ids": [source.id for source in self.sources],
            "decision": self.decision.to_dict() if self.decision is not None else None,
            "hold": self.hold.to_dict() if self.hold is not None else None,
        }


class _ValidationError(Exception):
    def __init__(self, reason: str, refs: Sequence[str] = ()) -> None:
        self.reason = reason
        self.refs = tuple(sorted(set(refs)))
        super().__init__(reason)


# -- canonical JSON and manifest hash (provider rules) -------------------------


def _json_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _json_number(value: int | float) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError("canonical JSON cannot carry a non-finite number")
        if value == 0:
            return "0"
        if value.is_integer():
            return str(int(value))
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _key_sort_bytes(key: str) -> bytes:
    # JS array/object key comparison is by UTF-16 code units.
    return key.encode("utf-16-be", "surrogatepass")


def canonical_json(value: Any) -> str:
    """Provider ``canonicalJson`` rule: sorted keys at every depth, no spaces."""

    if value is None:
        return "null"
    if isinstance(value, (bool, int, float)):
        return _json_number(value)
    if isinstance(value, str):
        return _json_string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonical_json(item) for item in value) + "]"
    if isinstance(value, Mapping):
        entries: list[tuple[str, Any]] = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("canonical JSON keys must be strings")
            entries.append((key, item))
        entries.sort(key=lambda pair: _key_sort_bytes(pair[0]))
        body = ",".join(
            f"{_json_string(key)}:{canonical_json(item)}" for key, item in entries
        )
        return "{" + body + "}"
    raise TypeError(f"canonical JSON cannot carry {type(value).__name__}")


def hash_manifest(document: Mapping[str, Any]) -> str:
    """Provider ``hashManifest`` rule: digest over the document without hash."""

    rest = {key: value for key, value in document.items() if key != "hash"}
    digest = hashlib.sha256(canonical_json(rest).encode("utf-8")).hexdigest()
    return "sha256:" + digest


# -- exact-value and contract helpers ------------------------------------------


def _blank(value: Any) -> bool:
    return not isinstance(value, str) or not value.strip()


def _identifier(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 120
        and _IDENTIFIER.match(value) is not None
    )


def _sha256_value(value: Any) -> bool:
    return isinstance(value, str) and _MANIFEST_HASH.match(value) is not None


def _locale_value(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 2 <= len(value) <= 35
        and _LOCALE.match(value) is not None
    )


def _number(value: Any, low: float, high: float) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and low <= value <= high
    )


def _parse_time(value: Any) -> datetime | None:
    if _blank(value) or not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _require(value: Any, reason: str, ref: str) -> None:
    if not value:
        raise _ValidationError(reason, (ref,))


def _exact_object(value: Any, keys: Sequence[str], ref: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _ValidationError("manifest_invalid", (ref,))
    if set(value.keys()) != set(keys):
        raise _ValidationError("manifest_invalid", (ref,))
    return value


def _timestamp_field(value: Any, ref: str) -> datetime:
    parsed = _parse_time(value)
    if parsed is None:
        raise _ValidationError("manifest_invalid", (ref,))
    return parsed


def _nullable_timestamp(value: Any, ref: str) -> None:
    if value is not None and _parse_time(value) is None:
        raise _ValidationError("manifest_invalid", (ref,))


def _validate_scope(scope: Any) -> None:
    obj = _exact_object(scope, _SCOPE_KEYS, "manifest.scope")
    for key in ("market", "city"):
        value = obj[key]
        if value is not None and (
            not isinstance(value, str) or not 1 <= len(value) <= 200
        ):
            raise _ValidationError("manifest_invalid", (f"manifest.scope.{key}",))
    topics = obj["topics"]
    if (
        not isinstance(topics, list)
        or len(topics) > 20
        or any(
            not isinstance(item, str) or not 1 <= len(item) <= 200 for item in topics
        )
    ):
        raise _ValidationError("manifest_invalid", ("manifest.scope.topics",))
    languages = obj["languages"]
    if (
        not isinstance(languages, list)
        or not 1 <= len(languages) <= 4
        or any(not _locale_value(item) for item in languages)
    ):
        raise _ValidationError("manifest_invalid", ("manifest.scope.languages",))
    window = obj["window"]
    if window is not None:
        window_obj = _exact_object(window, ("from", "to"), "manifest.scope.window")
        _timestamp_field(window_obj["from"], "manifest.scope.window.from")
        _timestamp_field(window_obj["to"], "manifest.scope.window.to")


def _validate_pins(pins: Any) -> tuple[Mapping[str, Any], list[str]]:
    obj = _exact_object(pins, _PINS_KEYS, "manifest.pins")

    context = _exact_object(obj["context"], _CONTEXT_KEYS, "pins.context")
    _require(
        _identifier(context["tenantId"]),
        "manifest_invalid",
        "pins.context.tenantId",
    )
    if context["siteId"] is not None:
        _require(
            _identifier(context["siteId"]),
            "manifest_invalid",
            "pins.context.siteId",
        )
    _require(
        _identifier(context["profileId"]),
        "manifest_invalid",
        "pins.context.profileId",
    )
    _require(
        isinstance(context["profileRevision"], int)
        and not isinstance(context["profileRevision"], bool)
        and context["profileRevision"] >= 1,
        "manifest_invalid",
        "pins.context.profileRevision",
    )
    _require(
        _sha256_value(context["profileHash"]),
        "manifest_invalid",
        "pins.context.profileHash",
    )

    knowledge = obj["knowledge"]
    if knowledge is not None:
        info = _exact_object(knowledge, _KNOWLEDGE_KEYS, "pins.knowledge")
        _require(
            info["schemaVersion"] == "knowledge/1",
            "manifest_invalid",
            "pins.knowledge.schemaVersion",
        )
        for key in ("tenantId", "projectId", "documentId"):
            _require(_identifier(info[key]), "manifest_invalid", f"pins.knowledge.{key}")
        if info["siteId"] is not None:
            _require(_identifier(info["siteId"]), "manifest_invalid", "pins.knowledge.siteId")
        for key in ("revision", "acceptedRevision"):
            value = info[key]
            if key == "acceptedRevision" and value is None:
                continue
            _require(
                isinstance(value, int) and not isinstance(value, bool) and value >= 1,
                "manifest_invalid",
                f"pins.knowledge.{key}",
            )
        _require(
            info["state"] in {"working", "accepted"},
            "manifest_invalid",
            "pins.knowledge.state",
        )
        _require(_sha256_value(info["hash"]), "manifest_invalid", "pins.knowledge.hash")

    crawl = obj["crawl"]
    if not isinstance(crawl, list) or len(crawl) > 200:
        raise _ValidationError("manifest_invalid", ("pins.crawl",))
    for index, row in enumerate(crawl):
        ref = f"pins.crawl[{index}]"
        item = _exact_object(row, _CRAWL_PIN_KEYS, ref)
        for key in ("siteId", "crawlId", "pageId"):
            _require(_identifier(item[key]), "manifest_invalid", f"{ref}.{key}")
        if not isinstance(item["url"], str) or len(item["url"]) > 2000:
            raise _ValidationError("manifest_invalid", (f"{ref}.url",))
        _timestamp_field(item["fetchedAt"], f"{ref}.fetchedAt")
        _require(
            _sha256_value(item["contentHash"]),
            "manifest_invalid",
            f"{ref}.contentHash",
        )

    research = obj["research"]
    if not isinstance(research, list) or len(research) > 20:
        raise _ValidationError("manifest_invalid", ("pins.research",))
    run_ids: list[str] = []
    for index, row in enumerate(research):
        ref = f"pins.research[{index}]"
        item = _exact_object(row, _RESEARCH_PIN_KEYS, ref)
        _require(_identifier(item["runId"]), "manifest_invalid", f"{ref}.runId")
        _require(
            item["purpose"] in RESEARCH_PURPOSES,
            "manifest_invalid",
            f"{ref}.purpose",
        )
        _require(
            item["status"] in RESEARCH_STATUSES,
            "manifest_invalid",
            f"{ref}.status",
        )
        _nullable_timestamp(item["finishedAt"], f"{ref}.finishedAt")
        _require(
            _number(item["costUsd"], 0, 10_000),
            "manifest_invalid",
            f"{ref}.costUsd",
        )
        run_ids.append(item["runId"])
    return context, run_ids


def _validate_resolved_fact(fact: Any, ref: str) -> None:
    obj = _exact_object(fact, _RESOLVED_FACT_KEYS, ref)
    value = obj["value"]
    if isinstance(value, str):
        if len(value) > 4000:
            raise _ValidationError("manifest_invalid", (f"{ref}.value",))
    elif isinstance(value, list):
        if not 1 <= len(value) <= 30 or any(
            not isinstance(item, str) or not 1 <= len(item) <= 500 for item in value
        ):
            raise _ValidationError("manifest_invalid", (f"{ref}.value",))
    else:
        raise _ValidationError("manifest_invalid", (f"{ref}.value",))
    _require(
        obj["status"] in RESOLVED_STATUSES,
        "manifest_invalid",
        f"{ref}.status",
    )
    _require(
        obj["provenance"] in PROVENANCE_KINDS,
        "manifest_invalid",
        f"{ref}.provenance",
    )
    _require(_identifier(obj["sourceId"]), "manifest_invalid", f"{ref}.sourceId")
    _require(
        obj["publicationUse"] in PUBLICATION_USES,
        "manifest_invalid",
        f"{ref}.publicationUse",
    )
    _timestamp_field(obj["observedAt"], f"{ref}.observedAt")


def _validate_manifest_contract(
    document: Mapping[str, Any],
) -> dict[str, Any]:
    """Mirror the provider's ``manifest/1`` Zod contract (offline, no dependency)."""

    if not isinstance(document, Mapping):
        raise _ValidationError("manifest_invalid", ("manifest",))
    if set(document.keys()) != set(_MANIFEST_KEYS):
        raise _ValidationError("manifest_invalid", ("manifest",))
    _require(
        document["schemaVersion"] == MANIFEST_SCHEMA,
        "manifest_invalid",
        "manifest.schemaVersion",
    )
    _require(_identifier(document["id"]), "manifest_invalid", "manifest.id")
    _require(_sha256_value(document["hash"]), "manifest_invalid", "manifest.hash")
    _require(_identifier(document["tenantId"]), "manifest_invalid", "manifest.tenantId")
    if document["siteId"] is not None:
        _require(_identifier(document["siteId"]), "manifest_invalid", "manifest.siteId")
    _require(
        document["purpose"] in DELIVERABLE_KINDS,
        "manifest_invalid",
        "manifest.purpose",
    )
    _validate_scope(document["scope"])

    context, research_run_ids = _validate_pins(document["pins"])
    created_at = _timestamp_field(document["createdAt"], "manifest.createdAt")
    expires_at = _timestamp_field(document["expiresAt"], "manifest.expiresAt")
    if expires_at <= created_at:
        raise _ValidationError("manifest_invalid", ("manifest.expiresAt",))

    withdrawn_raw = document["withdrawn"]
    if not isinstance(withdrawn_raw, list) or len(withdrawn_raw) > 15:
        raise _ValidationError("manifest_invalid", ("manifest.withdrawn",))
    withdrawn_fields: set[str] = set()
    for field in withdrawn_raw:
        if not isinstance(field, str) or field not in BUSINESS_FIELDS:
            raise _ValidationError("manifest_invalid", ("manifest.withdrawn",))
        if field in withdrawn_fields:
            raise _ValidationError("manifest_invalid", ("manifest.withdrawn",))
        withdrawn_fields.add(field)

    business = document["business"]
    if not isinstance(business, Mapping):
        raise _ValidationError("manifest_invalid", ("manifest.business",))
    for field, fact in business.items():
        if not isinstance(field, str) or field not in BUSINESS_FIELDS:
            raise _ValidationError("manifest_invalid", ("manifest.business",))
        _validate_resolved_fact(fact, f"business.{field}")
        if field in withdrawn_fields:
            raise _ValidationError(
                "withdrawn_field_resurrection", (f"business.{field}",)
            )

    conflicts = document["conflicts"]
    if not isinstance(conflicts, list):
        raise _ValidationError("manifest_invalid", ("manifest.conflicts",))
    conflict_fields: set[str] = set()
    for index, row in enumerate(conflicts):
        ref = f"manifest.conflicts[{index}]"
        item = _exact_object(row, _CONFLICT_KEYS, ref)
        field = item["field"]
        if not isinstance(field, str) or field not in BUSINESS_FIELDS:
            raise _ValidationError("manifest_invalid", (f"{ref}.field",))
        statements = item["statements"]
        if not isinstance(statements, list) or len(statements) < 2:
            raise _ValidationError("manifest_invalid", (f"{ref}.statements",))
        for index2, statement in enumerate(statements):
            sref = f"{ref}.statements[{index2}]"
            obj = _exact_object(statement, _CONFLICT_STATEMENT_KEYS, sref)
            _require(_identifier(obj["sourceId"]), "manifest_invalid", f"{sref}.sourceId")
            if not isinstance(obj["value"], str) or len(obj["value"]) > 2000:
                raise _ValidationError("manifest_invalid", (f"{sref}.value",))
            if not isinstance(obj["status"], str) or len(obj["status"]) > 40:
                raise _ValidationError("manifest_invalid", (f"{sref}.status",))
        conflict_fields.add(field)
    for field in conflict_fields:
        if field in business:
            raise _ValidationError(
                "conflicted_field_resurrection", (f"business.{field}",)
            )

    raw_passages = document["passages"]
    if not isinstance(raw_passages, list) or len(raw_passages) > 500:
        raise _ValidationError("manifest_invalid", ("manifest.passages",))
    passages: list[Mapping[str, Any]] = []
    passage_by_id: dict[str, Mapping[str, Any]] = {}
    for index, row in enumerate(raw_passages):
        ref = f"manifest.passages[{index}]"
        item = _exact_object(row, _PASSAGE_KEYS, ref)
        _require(_identifier(item["passageId"]), "manifest_invalid", f"{ref}.passageId")
        passage_id = item["passageId"]
        if passage_id in passage_by_id:
            raise _ValidationError("duplicate_passage_id", (f"passage:{passage_id}",))
        if item["runId"] is not None:
            _require(_identifier(item["runId"]), "manifest_invalid", f"{ref}.runId")
        _require(_identifier(item["sourceId"]), "manifest_invalid", f"{ref}.sourceId")
        _require(
            item["kind"] in PASSAGE_KINDS,
            "manifest_invalid",
            f"{ref}.kind",
        )
        if not isinstance(item["url"], str) or len(item["url"]) > 2000:
            raise _ValidationError("manifest_invalid", (f"{ref}.url",))
        if item["title"] is not None and (
            not isinstance(item["title"], str) or len(item["title"]) > 500
        ):
            raise _ValidationError("manifest_invalid", (f"{ref}.title",))
        if item["publisher"] is not None and (
            not isinstance(item["publisher"], str) or len(item["publisher"]) > 200
        ):
            raise _ValidationError("manifest_invalid", (f"{ref}.publisher",))
        _nullable_timestamp(item["publishedAt"], f"{ref}.publishedAt")
        _timestamp_field(item["fetchedAt"], f"{ref}.fetchedAt")
        _require(
            _sha256_value(item["contentHash"]),
            "manifest_invalid",
            f"{ref}.contentHash",
        )
        if item["language"] is not None:
            _require(
                _locale_value(item["language"]),
                "manifest_invalid",
                f"{ref}.language",
            )
        if not isinstance(item["quote"], str) or not 1 <= len(item["quote"]) <= 2000:
            raise _ValidationError("manifest_invalid", (f"{ref}.quote",))
        if not isinstance(item["internalUseOnly"], bool):
            raise _ValidationError("manifest_invalid", (f"{ref}.internalUseOnly",))
        passages.append(item)
        passage_by_id[passage_id] = item

    gaps = document["gaps"]
    if not isinstance(gaps, list):
        raise _ValidationError("manifest_invalid", ("manifest.gaps",))
    gap_fields: list[str] = []
    for index, row in enumerate(gaps):
        ref = f"manifest.gaps[{index}]"
        item = _exact_object(row, _GAP_KEYS, ref)
        _require(_identifier(item["field"]), "manifest_invalid", f"{ref}.field")
        _require(
            isinstance(item["why"], str) and 1 <= len(item["why"]) <= 2000,
            "manifest_invalid",
            f"{ref}.why",
        )
        gap_fields.append(item["field"])

    return {
        "pins_context": context,
        "research_run_ids": tuple(research_run_ids),
        "passages": passages,
        "passage_by_id": passage_by_id,
        "withdrawn_fields": frozenset(withdrawn_fields),
        "conflict_fields": frozenset(conflict_fields),
        "gap_fields": tuple(gap_fields),
        "created_at": created_at,
        "expires_at": expires_at,
    }


# -- digest and fact helpers ---------------------------------------------------


def _canonical_fact(fact: FactAssertion) -> tuple[str, str, str, str]:
    def text(value: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", value).split())

    return fact.key, text(fact.value), fact.scope, text(fact.qualification)


def _canonical_packet_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return _canonical_packet_value(value.value)
    if isinstance(value, datetime):
        aware = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return aware.astimezone(timezone.utc).isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _canonical_packet_value(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): _canonical_packet_value(value[key])
            for key in sorted(value, key=str)
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_packet_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(
            (_canonical_packet_value(item) for item in value), key=lambda item: repr(item)
        )
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return f"{type(value).__name__}:{value!r}"


def _packet_digest(
    expected: Any,
    manifest: Any,
    provenance: Any,
    request: Any,
    bound_request: CommissionRequest | None,
) -> str:
    payload = {
        "schema": PACKET_SCHEMA,
        "expected": _canonical_packet_value(expected),
        "manifest": _canonical_packet_value(manifest),
        "provenance": _canonical_packet_value(provenance),
        "request": _canonical_packet_value(
            bound_request if bound_request is not None else request
        ),
    }
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _valid_authority(authority: Any) -> bool:
    if authority is None:
        return True
    return (
        isinstance(authority, Authority)
        and isinstance(authority.scope, str)
        and isinstance(authority.identity, str)
        and not _blank(authority.scope)
        and not _blank(authority.identity)
    )


def _valid_fact(fact: Any) -> bool:
    return (
        isinstance(fact, FactAssertion)
        and isinstance(fact.key, str)
        and isinstance(fact.value, str)
        and isinstance(fact.scope, str)
        and isinstance(fact.qualification, str)
        and not _blank(fact.key)
        and not _blank(fact.value)
        and (fact.scope == "" or not _blank(fact.scope))
    )


def observation_id_for(passage_id: str, record: ProvenanceRecord) -> str:
    """Deterministic id bound to the passage, fact and quote offsets."""

    payload = {
        "passageId": passage_id,
        "authority": (
            {"scope": record.authority.scope, "identity": record.authority.identity}
            if record.authority is not None
            else None
        ),
        "root": record.root,
        "eligibility": record.eligibility,
        "fact": {
            "key": record.fact.key,
            "value": record.fact.value,
            "scope": record.fact.scope,
            "qualification": record.fact.qualification,
        },
        "quoteStart": record.quote_start,
        "quoteEnd": record.quote_end,
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return f"{passage_id}:{digest[:16]}"


# -- main bridge ---------------------------------------------------------------


def build_reporting_packet(
    manifest: Mapping[str, Any],
    *,
    expected: ManifestExpectation,
    request: CommissionRequest,
    provenance: ProvenanceRegistry,
) -> ReportingPacket:
    """Bind trusted provider manifest + provenance to a policy decision."""

    def hold(
        reason: str,
        refs: Sequence[str] = (),
        *,
        bound: CommissionRequest | None = None,
    ) -> ReportingPacket:
        return ReportingPacket(
            sources=(),
            packet_digest=_packet_digest(expected, manifest, provenance, request, bound),
            decision=None,
            hold=ReportingHold(reason, tuple(sorted(set(refs)))),
            selected_passage_ids=(),
        )

    # 1. Expected pin and request shape.
    if not isinstance(expected, ManifestExpectation):
        return hold("invalid_expectation", ("expected",))
    if not isinstance(request, CommissionRequest):
        return hold("invalid_request", ("request",))
    if not isinstance(request.scope, Scope) or _blank(request.scope.tenant) or _blank(
        request.scope.site
    ):
        return hold("invalid_scope", ("request.scope",))
    for name in (
        "manifest_id",
        "manifest_hash",
        "tenant_id",
        "site_id",
        "purpose",
        "created_at",
        "expires_at",
    ):
        if _blank(getattr(expected, name)):
            return hold("invalid_expectation", (f"expected.{name}",))
    if not _sha256_value(expected.manifest_hash):
        return hold("invalid_expectation", ("expected.manifest_hash",))

    if expected.tenant_id != request.scope.tenant:
        return hold("cross_tenant_input", ("expected.tenant_id", "request.scope.tenant"))
    if expected.site_id != request.scope.site:
        return hold("scope_mismatch", ("expected.site_id", "request.scope.site"))

    selected_run_ids = expected.selected_run_ids
    if isinstance(selected_run_ids, (str, bytes)) or not isinstance(
        selected_run_ids, Sequence
    ):
        return hold("run_selection_mismatch", ("expected.selected_run_ids",))
    if any(_blank(run_id) for run_id in selected_run_ids):
        return hold("run_selection_mismatch", ("expected.selected_run_ids",))
    selected_run_set = set(selected_run_ids)
    if len(selected_run_set) != len(selected_run_ids):
        return hold("run_selection_mismatch", ("expected.selected_run_ids",))

    # 2. Exact manifest identity before contract parsing.
    if not isinstance(manifest, Mapping):
        return hold("manifest_invalid", ("manifest",))
    if manifest.get("schemaVersion") != MANIFEST_SCHEMA:
        return hold("manifest_invalid", ("manifest.schemaVersion",))

    if manifest.get("tenantId") != request.scope.tenant:
        return hold("cross_tenant_input", ("manifest.tenantId",))
    if manifest.get("tenantId") != expected.tenant_id:
        return hold("cross_tenant_input", ("manifest.tenantId", "expected.tenant_id"))

    for key, wanted, ref in (
        ("id", expected.manifest_id, "manifest.id"),
        ("hash", expected.manifest_hash, "manifest.hash"),
        ("siteId", expected.site_id, "manifest.siteId"),
        ("purpose", expected.purpose, "manifest.purpose"),
        ("createdAt", expected.created_at, "manifest.createdAt"),
        ("expiresAt", expected.expires_at, "manifest.expiresAt"),
    ):
        if manifest.get(key) != wanted:
            return hold("manifest_identity_mismatch", (ref,))

    if request.evidence_snapshot_id not in {
        expected.manifest_id,
        expected.manifest_hash,
    }:
        return hold("snapshot_mismatch", ("evidence_snapshot_id",))

    # 3. Validate the actual provider manifest contract.
    try:
        contract = _validate_manifest_contract(manifest)
    except _ValidationError as exc:
        return hold(exc.reason, exc.refs)

    # 4. Recompute the provider canonical digest with hash removed.
    if hash_manifest(manifest) != manifest["hash"]:
        return hold("manifest_hash_mismatch", ("manifest.hash",))

    # 5. Assessment time must fall inside the manifest lifetime, even when
    # fetchedAt is earlier than createdAt.
    if not isinstance(request.as_of, datetime):
        return hold("invalid_request", ("as_of",))
    assessment = (
        request.as_of
        if request.as_of.tzinfo is not None
        else request.as_of.replace(tzinfo=timezone.utc)
    ).astimezone(timezone.utc)
    if assessment < contract["created_at"]:
        return hold("manifest_not_yet_valid", ("manifest.createdAt",))
    if assessment >= contract["expires_at"]:
        return hold("manifest_expired", ("manifest.expiresAt",))

    # 6. Pinned context tenant/site must match the expectation and request.
    context = contract["pins_context"]
    if context["tenantId"] != expected.tenant_id or context["tenantId"] != request.scope.tenant:
        return hold("cross_tenant_input", ("pins.context.tenantId",))
    if context["siteId"] != expected.site_id or context["siteId"] != request.scope.site:
        return hold("manifest_identity_mismatch", ("pins.context.siteId",))

    # 7. Pinned research runs, passage run ids and expected selected runs.
    research_run_ids = contract["research_run_ids"]
    if len(research_run_ids) != len(set(research_run_ids)):
        return hold("run_selection_mismatch", ("pins.research",))
    pinned_run_set = set(research_run_ids)
    passage_run_set = {
        row["runId"]
        for row in contract["passages"]
        if row["runId"] is not None
    }
    if pinned_run_set != selected_run_set:
        refs = [
            f"run:{run_id}"
            for run_id in sorted(pinned_run_set ^ selected_run_set)
        ]
        return hold("run_selection_mismatch", refs or ("pins.research",))
    if passage_run_set - pinned_run_set:
        return hold(
            "run_selection_mismatch",
            tuple(f"run:{run_id}" for run_id in sorted(passage_run_set - pinned_run_set)),
        )
    if pinned_run_set - passage_run_set:
        return hold(
            "run_selection_mismatch",
            tuple(f"run:{run_id}" for run_id in sorted(pinned_run_set - passage_run_set)),
        )

    # 8. Truncation gaps affect evidence completeness; no local scope proof exists.
    truncating = sorted(
        {field for field in contract["gap_fields"] if field in TRUNCATION_GAPS}
    )
    if truncating:
        return hold(truncating[0], tuple(f"gap:{field}" for field in truncating))

    # 9. Trusted registry must bind to this manifest/scope and be complete.
    if not isinstance(provenance, ProvenanceRegistry):
        return hold("invalid_provenance", ("provenance",))
    if provenance.manifest_hash != manifest["hash"]:
        return hold("registry_hash_mismatch", ("provenance.manifest_hash",))
    if (
        not isinstance(provenance.scope, Scope)
        or _blank(provenance.scope.tenant)
        or _blank(provenance.scope.site)
    ):
        return hold("invalid_provenance", ("provenance.scope",))
    if provenance.scope != request.scope:
        reason = (
            "cross_tenant_input"
            if provenance.scope.tenant != request.scope.tenant
            else "scope_mismatch"
        )
        return hold(reason, ("provenance.scope",))
    if provenance.complete is not True:
        return hold("registry_incomplete", ("provenance.complete",))
    if not isinstance(provenance.records, Mapping):
        return hold("invalid_provenance", ("provenance.records",))

    passage_by_id = contract["passage_by_id"]
    validated: dict[str, tuple[ProvenanceRecord, ...]] = {}
    root_by_source: dict[str, str] = {}
    seen_observation_ids: set[str] = set()
    for passage_id, entries in provenance.records.items():
        if _blank(passage_id) or not isinstance(passage_id, str):
            return hold("invalid_provenance", ("provenance.<key>",))
        if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
            return hold("invalid_provenance", (f"passage:{passage_id}",))
        ref = f"passage:{passage_id}"
        row = passage_by_id.get(passage_id)
        validated_entries: list[ProvenanceRecord] = []
        for record in entries:
            if not isinstance(record, ProvenanceRecord):
                return hold("invalid_provenance", (ref,))
            if not _valid_authority(record.authority):
                return hold("invalid_provenance", (f"{ref}.authority",))
            if _blank(record.root):
                return hold("invalid_provenance", (f"{ref}.root",))
            if record.eligibility not in _ELIGIBILITIES:
                return hold("invalid_provenance", (f"{ref}.eligibility",))
            if not _valid_fact(record.fact):
                return hold("invalid_provenance", (f"{ref}.fact",))
            if (
                isinstance(record.quote_start, bool)
                or isinstance(record.quote_end, bool)
                or not isinstance(record.quote_start, int)
                or not isinstance(record.quote_end, int)
                or record.quote_start < 0
                or record.quote_end <= record.quote_start
            ):
                return hold("invalid_quote_slice", (f"{ref}.quote_offsets",))
            if row is not None:
                quote = row["quote"]
                if (
                    record.quote_end > len(quote)
                    or _blank(quote[record.quote_start : record.quote_end])
                ):
                    return hold(
                        "invalid_quote_slice", (f"{ref}.quote_offsets",)
                    )
                source_id = row["sourceId"]
                previous_root = root_by_source.get(source_id)
                if previous_root is not None and previous_root != record.root:
                    return hold(
                        "inconsistent_provenance_root",
                        (f"source:{source_id}",),
                    )
                root_by_source[source_id] = record.root
            observation_id = observation_id_for(passage_id, record)
            if observation_id in seen_observation_ids:
                return hold("duplicate_provenance_record", (ref,))
            seen_observation_ids.add(observation_id)
            validated_entries.append(record)
        validated_entries.sort(key=lambda item: observation_id_for(passage_id, item))
        validated[passage_id] = tuple(validated_entries)

    invented = sorted(set(validated) - set(passage_by_id))
    if invented:
        return hold(
            "invented_passage",
            tuple(f"passage:{passage_id}" for passage_id in invented),
        )
    missing = sorted(set(passage_by_id) - set(validated))
    if missing:
        return hold(
            "registry_incomplete",
            tuple(f"passage:{passage_id}" for passage_id in missing),
        )

    # 10. Withdrawn/conflicted owner business fields cannot be resurrected,
    # including by crawl passages.
    withdrawn_fields = contract["withdrawn_fields"]
    conflict_fields = contract["conflict_fields"]
    for passage_id, entries in sorted(validated.items()):
        for record in entries:
            if record.fact.key in withdrawn_fields:
                return hold("withdrawn_field_resurrection", (f"passage:{passage_id}",))
            if record.fact.key in conflict_fields:
                return hold("conflicted_field_resurrection", (f"passage:{passage_id}",))

    # 11. Select relevant registered, eligible passage facts.
    if isinstance(request.required_facts, (str, bytes)) or not isinstance(
        request.required_facts, Sequence
    ):
        return hold("invalid_request", ("required_facts",))
    required_keys: set[str] = set()
    allowed_eligibility: dict[str, set[str]] = {}
    for req in request.required_facts:
        if not isinstance(req, RequiredFact):
            return hold("invalid_request", ("required_facts",))
        if _blank(req.key):
            continue
        required_keys.add(req.key)
        if req.ownership == OWNERSHIP_EXTERNAL:
            allowed_eligibility.setdefault(req.key, set()).add(ELIGIBILITY_PRIMARY)
        elif req.ownership == OWNERSHIP_OWN:
            allowed_eligibility.setdefault(req.key, set()).add(ELIGIBILITY_OWNER)

    observations: list[ReportingObservation] = []
    included_passage_ids: set[str] = set()
    included_facts: dict[str, set[tuple[str, str, str, str]]] = {}
    excluded_relevant: list[tuple[str, FactAssertion]] = []

    for passage_id, entries in sorted(validated.items()):
        row = passage_by_id[passage_id]
        for record in entries:
            key = record.fact.key
            if key not in required_keys:
                continue
            eligibility_allowed = record.eligibility in allowed_eligibility.get(key, set())
            excluded = (
                not eligibility_allowed
                or row["internalUseOnly"]
                or record.eligibility == ELIGIBILITY_INELIGIBLE
                or (
                    record.eligibility == ELIGIBILITY_PRIMARY
                    and row["kind"] != "research"
                )
            )
            if excluded:
                excluded_relevant.append((passage_id, record.fact))
                continue

            if _blank(row["url"]) or _blank(row["quote"]):
                return hold("manifest_invalid", (f"passage:{passage_id}",))
            fetched_at = _parse_time(row["fetchedAt"])
            if fetched_at is None:
                return hold("manifest_invalid", (f"passage:{passage_id}.fetchedAt",))

            observations.append(
                ReportingObservation(
                    observation_id=observation_id_for(passage_id, record),
                    scope=request.scope,
                    fact=record.fact,
                    source_kind=(
                        SOURCE_PRIMARY
                        if record.eligibility == ELIGIBILITY_PRIMARY
                        else SOURCE_OWNER
                    ),
                    source_id=row["sourceId"],
                    passage_refs=(passage_id,),
                    observed_at=fetched_at,
                    fresh_until=contract["expires_at"],
                    evidence_snapshot_id=request.evidence_snapshot_id,
                    coverage_snapshot_id=request.coverage_snapshot_id,
                    provenance_root=record.root,
                    source_url=row["url"],
                    authority=record.authority,
                )
            )
            included_passage_ids.add(passage_id)
            included_facts.setdefault(key, set()).add(_canonical_fact(record.fact))

    omitted_counterevidence = sorted(
        {
            f"passage:{passage_id}"
            for passage_id, fact in excluded_relevant
            if included_facts.get(fact.key)
            and _canonical_fact(fact) not in included_facts[fact.key]
        }
    )
    if omitted_counterevidence:
        return hold("counterevidence_excluded", omitted_counterevidence)

    observations.sort(key=lambda observation: observation.observation_id)

    # 12. Caller observations must be absent or exactly match the bound set.
    supplied = request.observations
    if supplied:
        if isinstance(supplied, (str, bytes)) or not isinstance(supplied, Sequence):
            return hold("invalid_request", ("observations",))
        supplied_by_id: dict[str, ReportingObservation] = {}
        for observation in supplied:
            if not isinstance(observation, ReportingObservation):
                return hold("observation_mismatch", ("request.observations",))
            for passage_ref in observation.passage_refs:
                if _blank(passage_ref) or passage_ref not in passage_by_id:
                    return hold("invented_passage", (f"passage:{passage_ref}",))
            if observation.observation_id in supplied_by_id:
                return hold(
                    "observation_mismatch",
                    (f"observation:{observation.observation_id}",),
                )
            supplied_by_id[observation.observation_id] = observation
        bound_by_id = {
            observation.observation_id: observation for observation in observations
        }
        if supplied_by_id != bound_by_id:
            missing_ids = sorted(set(bound_by_id) - set(supplied_by_id))
            extra_ids = sorted(set(supplied_by_id) - set(bound_by_id))
            refs = [f"observation:{oid}" for oid in missing_ids + extra_ids]
            contradicting_missing = any(
                any(
                    peer.fact.key == bound_by_id[oid].fact.key
                    and _canonical_fact(peer.fact)
                    != _canonical_fact(bound_by_id[oid].fact)
                    for peer in bound_by_id.values()
                )
                for oid in missing_ids
            )
            return hold(
                "counterevidence_omitted"
                if contradicting_missing
                else "observation_mismatch",
                refs,
            )

    # 13. Compact selected Sources via the existing evidence adapter.
    selected_manifest = dict(manifest)
    selected_manifest["passages"] = [
        row
        for row in contract["passages"]
        if row["passageId"] in included_passage_ids
    ]
    sources_list, summary = sources_from_manifest(selected_manifest)
    if (
        summary.get("skipped_passages") != 0
        or summary.get("internal_withheld") != 0
        or summary.get("passages") != len(included_passage_ids)
    ):
        return hold("source_selection_failed", ("manifest.passages",))

    sources_by_id = {source.id: source for source in sources_list}
    for observation in observations:
        source = sources_by_id.get(observation.source_id)
        if source is None:
            return hold(
                "source_binding_failed",
                (f"passage:{observation.passage_refs[0]}",),
            )
        passage_id = observation.passage_refs[0]
        if passage_id not in source.passage_ids:
            return hold("source_binding_failed", (f"passage:{passage_id}",))

    bound_request = replace(request, observations=tuple(observations))
    decision = decide_commission(bound_request)
    return ReportingPacket(
        sources=tuple(sources_list),
        packet_digest=_packet_digest(
            expected, manifest, provenance, request, bound_request
        ),
        decision=decision,
        hold=None,
        selected_passage_ids=tuple(
            row["passageId"]
            for row in contract["passages"]
            if row["passageId"] in included_passage_ids
        ),
    )


reporting_packet = build_reporting_packet

__all__ = [
    "BUSINESS_FIELDS",
    "ELIGIBILITY_INELIGIBLE",
    "ELIGIBILITY_OWNER",
    "ELIGIBILITY_PRIMARY",
    "MANIFEST_SCHEMA",
    "PACKET_SCHEMA",
    "TRUNCATION_GAPS",
    "ManifestExpectation",
    "ProvenanceRecord",
    "ProvenanceRegistry",
    "ReportingHold",
    "ReportingPacket",
    "ReportingPacketInputs",
    "build_reporting_packet",
    "canonical_json",
    "hash_manifest",
    "observation_id_for",
    "reporting_packet",
]
