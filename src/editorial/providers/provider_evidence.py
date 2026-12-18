"""Offline verification of the provider evidence-provenance handoff.

Consumes the separate ``evidence-provenance-attachment/1`` document built and
verified by the shared provider's offline ``attach-evidence-provenance``
command, together with independently supplied trusted pins:

- the exact canonical SHA-256 pin of the attachment document;
- the exact SHA-256 pin of the supplied corpus manifest;
- when the attachment carries operator attestations, the exact canonical
  SHA-256 pin of the ``evidence-attestation-set/1`` document.

The verifier recomputes both provider response digests and the paired-result
digest from the actual legacy/companion bodies, rebuilds the exact attachment
from the validated pair and trusted attestations, compares canonical JSON,
verifies every exported quote against the exact verified corpus full document
(URL, derived source id, full-document hash, ordered Unicode code-point span,
quote text and digest) and checks the separate attachment/attestation pins.

Authority is only ever what the exact pinned attestation says for one exact
claim/quote scope. An attachment without attestations is accepted structurally
with every quote ``unknown``; consumers must keep such evidence held because
nothing attests authority or independent provenance. Quoting a URL, publisher,
source id or provider-declared quality never creates authority here.

Pure and offline: no network, credential, model, clock or storage access.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .reporting_packet import canonical_json

ATTACHMENT_SCHEMA = "evidence-provenance-attachment/1"
ATTACHMENT_KIND = "evidence_provenance_attachment"
ATTESTATION_SET_SCHEMA = "evidence-attestation-set/1"
ATTESTATION_SET_KIND = "evidence_attestation_set"

CONTROLLING_AUTHORITY_ACTION = "controlling_authority"
AUTHORITY_ACTIONS = frozenset(
    {
        "controlling_authority",
        "official_record",
        "primary_record",
        "direct_statement",
        "independent_confirmation",
        "counter_evidence",
    }
)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_TIMESTAMP_RE = re.compile(
    r"^(?:(?:\d\d[2468][048]|\d\d[13579][26]|\d\d0[48]|[02468][048]00|[13579][26]00)-02-29|"
    r"\d{4}-(?:(?:0[13578]|1[02])-(?:0[1-9]|[12]\d|3[01])|"
    r"(?:0[469]|11)-(?:0[1-9]|[12]\d|30)|(?:02)-(?:0[1-9]|1\d|2[0-8])))"
    r"T(?:(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?(?:Z|([+-](?:[01]\d|2[0-3]):[0-5]\d)))$"
)
_MAX_SAFE_INTEGER = 9007199254740991
_SEGMENTED_KEYS = frozenset(
    {
        "claimId",
        "statement",
        "statementDigest",
        "quotes",
    }
)
_QUOTE_KEYS = frozenset(
    {
        "ref",
        "sourceId",
        "url",
        "contentHash",
        "span",
        "authority",
    }
)
_SPAN_KEYS = frozenset(
    {"basis", "unit", "start", "end", "quote", "quoteDigest"}
)
_UNKNOWN_AUTHORITY_KEYS = frozenset(
    {"status", "authorityAction", "attestationId", "attestorId"}
)
_ATTESTATION_KEYS = frozenset(
    {
        "attestationId",
        "attestorId",
        "issuedAt",
        "pairedResultDigest",
        "claimId",
        "statementDigest",
        "sourceId",
        "url",
        "contentHash",
        "quoteDigest",
        "start",
        "end",
        "authorityAction",
    }
)


class ProviderEvidenceError(Exception):
    """Fail-closed evidence verification error with a stable code."""

    def __init__(self, code: str, message: str = "", refs: Sequence[str] = ()) -> None:
        self.code = code
        self.refs = tuple(sorted(set(refs)))
        super().__init__(message or code)


def _fail(code: str, message: str = "", *refs: str) -> None:
    raise ProviderEvidenceError(code, message, refs)


# -- common validation helpers -------------------------------------------------


def _sha256_prefixed(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_digest(value: Any) -> str:
    try:
        encoded = canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise ProviderEvidenceError(
            "invalid_document", "document cannot be canonicalized"
        ) from exc
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


def _identifier(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 120
        and _IDENTIFIER_RE.fullmatch(value) is not None
    )


def _sha256_value(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _exact_object(
    value: Any,
    keys: frozenset[str],
    *,
    code: str,
    ref: str,
    required: frozenset[str] | None = None,
    optional: frozenset[str] | None = None,
) -> Mapping[str, Any]:
    if not _is_mapping(value):
        _fail(code, f"{ref} must be an object", ref)
    actual = set(value.keys())
    if optional is None:
        if actual != set(keys):
            _fail(code, f"{ref} must have exactly the required keys", ref)
    else:
        required = required or frozenset()
        if not set(required).issubset(actual) or not actual.issubset(
            set(keys)
        ):
            _fail(code, f"{ref} has missing or unexpected keys", ref)
    if any(not isinstance(key, str) for key in value.keys()):
        _fail(code, f"{ref} has non-string keys", ref)
    return value


def _text(value: Any, *, max_len: int, code: str, ref: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= max_len:
        _fail(code, f"{ref} is invalid text", ref)
    return value


def _int_value(value: Any, low: int, high: int) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and low <= value <= high
    )


def _timestamp_value(value: Any) -> bool:
    if not isinstance(value, str) or _TIMESTAMP_RE.fullmatch(value) is None:
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None


def _parse_instant(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _normalize_sha256_pin(value: Any, code: str) -> str:
    if not isinstance(value, str):
        _fail(code, "trusted SHA-256 pin must be a string")
    normalized = value.strip().lower()
    if normalized.startswith("sha256:"):
        normalized = normalized[len("sha256:") :]
    if _SHA256_HEX_RE.fullmatch(normalized) is None:
        _fail(code, "trusted SHA-256 pin must be 64 hexadecimal characters")
    return normalized


# -- verified corpus documents -------------------------------------------------


@dataclass(frozen=True)
class ProviderEvidenceDocument:
    """One eligible full-document corpus file bound to the trusted manifest."""

    id: str
    url: str
    source_id: str
    content_hash: str
    body: str


@dataclass(frozen=True)
class ReconstructedPublicDocumentProof:
    """Verified extra document eligibility for an explicitly pinned expanded mode."""

    document_id: str
    url: str
    strict_exclusion_reason: str
    publication_recorded_at_utc: str
    retrieval_actual_at_utc: str
    retrieval_http_status: int
    revision_status: str
    revision_modified_at_utc: None
    revision_label: str
    extracted_body_sha256: str
    saved_bytes_sha256: str


@dataclass(frozen=True)
class ProviderEvidenceCorpus:
    """Exact trusted replay corpus: manifest pin plus eligible documents."""

    manifest_sha256: str
    documents: tuple[ProviderEvidenceDocument, ...]
    mode: str = "strict_historical"
    reconstructed_public_documents_sha256: str | None = None
    reconstructed_documents: tuple[ReconstructedPublicDocumentProof, ...] = ()


def _sha256_hex_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_confined_file(root_real: Path, relative_path: Any, label: str) -> bytes:
    if not isinstance(relative_path, str) or not relative_path.strip():
        _fail("corpus_invalid", f"{label} path is missing", label)
    if "\x00" in relative_path or os.path.isabs(relative_path):
        _fail("corpus_invalid", f"{label} path is unsafe", label)
    candidate = (root_real / relative_path).resolve()
    try:
        candidate.relative_to(root_real)
    except ValueError:
        _fail("corpus_invalid", f"{label} path escapes corpus root", label)
    if not candidate.is_file():
        _fail("corpus_invalid", f"{label} file is missing", label)
    return candidate.read_bytes()


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail("corpus_invalid", f"{label} is missing", label)
    return value


def _optional_string(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        _fail("corpus_invalid", f"{label} must be a string or null", label)
    return value


def _require_integer(value: Any, label: str, minimum: int = 0) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < minimum
    ):
        _fail("corpus_invalid", f"{label} must be an integer >= {minimum}", label)
    return value


def _load_json_bytes(data: bytes, label: str) -> Any:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                _fail("corpus_invalid", f"{label} has duplicate key", label)
            result[key] = item
        return result

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        _fail("corpus_invalid", f"{label} is not UTF-8", label)
    try:
        return json.loads(text, object_pairs_hook=no_duplicates)
    except ProviderEvidenceError:
        raise
    except json.JSONDecodeError:
        _fail("corpus_invalid", f"{label} is not valid JSON", label)


def _corpus_source_metadata(source: Mapping[str, Any], label: str) -> dict[str, Any] | None:
    raw = source.get("source_metadata")
    if raw is None:
        return None
    if not _is_mapping(raw):
        _fail("corpus_invalid", f"{label}.source_metadata must be an object", label)
    title = _optional_string(raw.get("title"), f"{label}.title") or ""
    publisher = _optional_string(raw.get("publisher"), f"{label}.publisher") or ""
    published = _optional_string(
        raw.get("published_at_utc"), f"{label}.published_at_utc"
    )
    published_status = _optional_string(
        raw.get("published_time_status"), f"{label}.published_time_status"
    )
    modified = _optional_string(raw.get("modified_at_utc"), f"{label}.modified_at_utc")
    modified_status = _optional_string(
        raw.get("modified_time_status"), f"{label}.modified_time_status"
    )
    return {
        "title": title,
        "publisher": publisher,
        "publishedAt": published,
        "publishedStatus": published_status,
        "modifiedAt": modified,
        "modifiedStatus": modified_status,
    }


def _corpus_classify_ineligible(
    *,
    http_status: int,
    has_body: bool,
    metadata: Mapping[str, Any] | None,
    relevance: Mapping[str, Any] | None,
    cutoff: datetime,
) -> str | None:
    if http_status != 200 or not has_body:
        return "access_failure"
    if metadata is None:
        return "ambiguous_time"
    if (
        metadata["publishedAt"] is None
        or metadata["modifiedAt"] is None
        or metadata["publishedStatus"] != "unambiguous"
        or metadata["modifiedStatus"] != "unambiguous"
    ):
        return "ambiguous_time"
    published_dt = _parse_instant(metadata["publishedAt"])
    modified_dt = _parse_instant(metadata["modifiedAt"])
    if published_dt is None or modified_dt is None:
        return "ambiguous_time"
    if published_dt > cutoff:
        return "post_cutoff_publication"
    if modified_dt > cutoff:
        return "post_cutoff_update"
    if relevance is not None and (
        relevance.get("body_available") is False
        or relevance.get("suitable_body") is False
    ):
        return "unsuitable_body"
    return None


def _validate_referenced_file(
    root_real: Path,
    record: Mapping[str, Any],
    *,
    path_key: str,
    hash_key: str,
    bytes_key: str | None,
    label: str,
) -> tuple[bytes | None, str | None, str | None]:
    path_value = record.get(path_key)
    if path_value is None:
        if bytes_key is not None and record.get(bytes_key) is not None:
            _fail(
                "corpus_invalid",
                f"{label}.{bytes_key} is present without {path_key}",
                label,
            )
        return None, None, None
    data = _read_confined_file(root_real, path_value, f"{label}.{path_key}")
    expected = _require_string(record.get(hash_key), f"{label}.{hash_key}").lower()
    if _SHA256_HEX_RE.fullmatch(expected) is None:
        _fail("corpus_invalid", f"{label}.{hash_key} is not a SHA-256 hex digest", label)
    actual = _sha256_hex_bytes(data)
    if actual != expected:
        _fail("corpus_invalid", f"{label} bytes do not match {hash_key}", label)
    if bytes_key is not None and record.get(bytes_key) is not None:
        declared = _require_integer(record.get(bytes_key), f"{label}.{bytes_key}")
        if declared != len(data):
            _fail("corpus_invalid", f"{label}.{bytes_key} does not match bytes", label)
    text: str | None = None
    if "extracted_body" in label:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            _fail("corpus_invalid", f"{label} is not valid UTF-8", label)
    return data, actual, text


def _json_file_in_root(root_real: Path, relative_path: Any, label: str) -> tuple[bytes, Any]:
    data = _read_confined_file(root_real, relative_path, label)
    return data, _load_json_bytes(data, label)


def _reconstructed_source_snapshot(source: Mapping[str, Any], label: str) -> dict[str, Any]:
    return {
        "id": source.get("id"),
        "citation_index": source.get("citation_index"),
        "url": source.get("cited_url"),
        "fetch": source.get("fetch"),
        "source_metadata": source.get("source_metadata"),
        "temporal_check": source.get("temporal_check"),
        "extracted_body": source.get("extracted_body"),
        "usable": source.get("usable"),
        "exclusion_reason": source.get("exclusion_reason"),
    }


def _verify_reconstructed_public_documents(
    *,
    root_real: Path,
    manifest: Mapping[str, Any],
    manifest_bytes: bytes,
    manifest_sha256_hex: str,
    cutoff: datetime,
    strict_eligible: Sequence[Mapping[str, Any]],
    strict_excluded: Sequence[Mapping[str, Any]],
    reconstructed_documents_path: str | Path,
    expected_reconstructed_documents_sha256: Any,
) -> tuple[tuple[ProviderEvidenceDocument, ...], tuple[ReconstructedPublicDocumentProof, ...]]:
    """Verify pinned reconstructed public documents for explicit expanded mode only.

    Strict manifest eligibility is never altered. Each extra document must be
    excluded from strict historical eligibility because its modification
    revision is unknown, while actual recorded publication is pre-cutoff, the
    saved raw/extracted body hashes verify, the actual retrieval metadata
    verifies, and the unknown revision is visibly labeled.
    """

    expected_hex = _normalize_sha256_pin(
        expected_reconstructed_documents_sha256,
        "reconstructed_documents_pin_mismatch",
    )
    candidate = Path(reconstructed_documents_path)
    if not candidate.is_absolute():
        candidate = root_real / candidate
    try:
        candidate_real = candidate.resolve(strict=True)
    except OSError:
        _fail(
            "reconstructed_documents_invalid",
            "reconstructed public documents file does not exist",
            "reconstructed-public-documents.json",
        )
    if not candidate_real.is_file():
        _fail(
            "reconstructed_documents_invalid",
            "reconstructed public documents path is not a file",
            "reconstructed-public-documents.json",
        )
    raw_bytes = candidate_real.read_bytes()
    actual_hex = _sha256_hex_bytes(raw_bytes)
    if actual_hex != expected_hex:
        _fail(
            "reconstructed_documents_pin_mismatch",
            "reconstructed public documents bytes do not match the separately supplied SHA-256 pin",
            "reconstructed-public-documents.json",
        )
    document = _load_json_bytes(raw_bytes, "reconstructed-public-documents.json")
    top_keys = frozenset(
        {
            "schemaVersion",
            "kind",
            "mode",
            "createdAtUtc",
            "cutoffUtc",
            "strictHistoricalManifest",
            "documents",
            "limitations",
        }
    )
    document = _exact_object(
        document,
        top_keys,
        code="reconstructed_documents_invalid",
        ref="reconstructed-public-documents.json",
    )
    if (
        document["schemaVersion"] != "reconstructed-public-documents/1"
        or document["kind"] != "reconstructed_public_documents"
        or document["mode"] != "reconstructed_public_document"
    ):
        _fail(
            "reconstructed_documents_invalid",
            "reconstructed public documents schema/mode is not supported",
            "reconstructed-public-documents.json",
        )
    if _parse_instant(document["createdAtUtc"]) is None:
        _fail(
            "reconstructed_documents_invalid",
            "createdAtUtc is invalid",
            "reconstructed-public-documents.json.createdAtUtc",
        )
    document_cutoff = _parse_instant(document["cutoffUtc"])
    if document_cutoff is None or document_cutoff != cutoff:
        _fail(
            "reconstructed_documents_invalid",
            "cutoffUtc does not match the trusted strict manifest cutoff",
            "reconstructed-public-documents.json.cutoffUtc",
        )
    limitations = document["limitations"]
    if (
        not isinstance(limitations, list)
        or not limitations
        or any(not isinstance(item, str) or not item.strip() for item in limitations)
    ):
        _fail(
            "reconstructed_documents_invalid",
            "limitations must be a nonempty list of strings",
            "reconstructed-public-documents.json.limitations",
        )

    strict_eligible_ids = sorted(str(item["id"]) for item in strict_eligible)
    strict_excluded_ids = sorted(str(item["id"]) for item in strict_excluded)
    excluded_reason_by_id = {
        str(item["id"]): str(item.get("reason") or "") for item in strict_excluded
    }
    source_by_id = {
        str(source["id"]): source
        for source in manifest["sources"]
        if _is_mapping(source) and isinstance(source.get("id"), str)
    }
    historical = document["strictHistoricalManifest"]
    historical = _exact_object(
        historical,
        frozenset({"path", "sha256", "eligibleIds", "excludedIds", "note"}),
        code="reconstructed_documents_invalid",
        ref="reconstructed-public-documents.json.strictHistoricalManifest",
    )
    if not isinstance(historical["path"], str) or not historical["path"].strip():
        _fail(
            "reconstructed_documents_invalid",
            "strictHistoricalManifest.path is missing",
            "reconstructed-public-documents.json.strictHistoricalManifest",
        )
    historical_path = Path(historical["path"])
    historical_resolved = (
        historical_path.resolve()
        if historical_path.is_absolute()
        else (root_real / historical_path).resolve()
    )
    if historical_resolved != (root_real / "manifest.json").resolve():
        _fail(
            "reconstructed_documents_invalid",
            "strictHistoricalManifest.path does not name the strict manifest",
            "reconstructed-public-documents.json.strictHistoricalManifest.path",
        )
    historical_sha = historical["sha256"]
    if not isinstance(historical_sha, str):
        _fail(
            "reconstructed_documents_invalid",
            "strictHistoricalManifest.sha256 is invalid",
            "reconstructed-public-documents.json.strictHistoricalManifest",
        )
    historical_hex = historical_sha.strip().lower()
    if historical_hex.startswith("sha256:"):
        historical_hex = historical_hex[len("sha256:") :]
    if historical_hex != manifest_sha256_hex:
        _fail(
            "reconstructed_documents_pin_mismatch",
            "strictHistoricalManifest.sha256 does not match the trusted manifest pin",
            "reconstructed-public-documents.json.strictHistoricalManifest.sha256",
        )
    for key, expected_ids in (
        ("eligibleIds", strict_eligible_ids),
        ("excludedIds", strict_excluded_ids),
    ):
        value = historical[key]
        if (
            not isinstance(value, list)
            or any(not isinstance(item, str) for item in value)
            or sorted(value) != expected_ids
        ):
            _fail(
                "reconstructed_documents_invalid",
                f"strictHistoricalManifest.{key} does not match the strict manifest eligibility",
                f"reconstructed-public-documents.json.strictHistoricalManifest.{key}",
            )
    if not isinstance(historical["note"], str) or not historical["note"].strip():
        _fail(
            "reconstructed_documents_invalid",
            "strictHistoricalManifest.note is missing",
            "reconstructed-public-documents.json.strictHistoricalManifest.note",
        )

    raw_documents = document["documents"]
    if not isinstance(raw_documents, list) or not raw_documents:
        _fail(
            "reconstructed_documents_invalid",
            "documents must be a nonempty list",
            "reconstructed-public-documents.json.documents",
        )
    document_keys = frozenset(
        {
            "schemaVersion",
            "kind",
            "mode",
            "documentId",
            "url",
            "documentProvenance",
            "savedBytes",
            "publication",
            "retrieval",
            "revision",
            "extractedBody",
            "eligibility",
            "authority",
            "authorityNote",
        }
    )
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    extra_documents: list[ProviderEvidenceDocument] = []
    proofs: list[ReconstructedPublicDocumentProof] = []
    strict_urls = {
        str(item["url"]) for item in strict_eligible if isinstance(item.get("url"), str)
    }
    for index, raw_document in enumerate(raw_documents):
        ref = f"reconstructed-public-documents.json.documents[{index}]"
        item = _exact_object(
            raw_document,
            document_keys,
            code="reconstructed_documents_invalid",
            ref=ref,
        )
        if (
            item["schemaVersion"] != "reconstructed-public-document/1"
            or item["kind"] != "reconstructed_public_document"
            or item["mode"] != "reconstructed_public_document"
        ):
            _fail(
                "reconstructed_documents_invalid",
                "document schema/mode is not supported",
                ref,
            )
        doc_id = item["documentId"]
        if not isinstance(doc_id, str) or not doc_id.strip() or doc_id in seen_ids:
            _fail(
                "reconstructed_documents_invalid",
                "documentId is missing or repeats",
                f"{ref}.documentId",
            )
        seen_ids.add(doc_id)
        source = source_by_id.get(doc_id)
        if source is None:
            _fail(
                "reconstructed_documents_invalid",
                "document does not name a source in the strict manifest",
                f"{ref}.documentId",
            )
        if doc_id in strict_eligible_ids:
            _fail(
                "reconstructed_documents_invalid",
                "reconstructed document is already strictly eligible",
                f"{ref}.documentId",
            )
        if doc_id not in excluded_reason_by_id:
            _fail(
                "reconstructed_documents_invalid",
                "document is not classified as strict excluded",
                f"{ref}.documentId",
            )
        url = item["url"]
        if not isinstance(url, str) or not url.strip() or source.get("cited_url") != url:
            _fail(
                "reconstructed_documents_invalid",
                "document url does not match the strict manifest cited_url",
                f"{ref}.url",
            )
        if url in strict_urls or url in seen_urls:
            _fail(
                "reconstructed_documents_invalid",
                "document url repeats an eligible or reconstructed URL",
                f"{ref}.url",
            )
        seen_urls.add(url)

        metadata = source.get("source_metadata")
        fetch = source.get("fetch")
        extracted = source.get("extracted_body")
        temporal = source.get("temporal_check")
        if not all(_is_mapping(value) for value in (metadata, fetch, extracted)):
            _fail(
                "reconstructed_documents_invalid",
                "strict manifest source lacks metadata, fetch or extracted body",
                ref,
            )
        assert isinstance(metadata, Mapping) and isinstance(fetch, Mapping)
        assert isinstance(extracted, Mapping)

        # Strict eligibility must remain excluded because modification time is unknown.
        strict_reason = excluded_reason_by_id[doc_id]
        if strict_reason not in {"modified_time_unknown", "ambiguous_time"}:
            _fail(
                "reconstructed_documents_invalid",
                "strict exclusion is not an unknown-modification exclusion",
                f"{ref}.eligibility",
            )
        if (
            metadata.get("modified_at_utc") is not None
            or metadata.get("modified_time_status") != "unknown"
        ):
            _fail(
                "reconstructed_documents_invalid",
                "strict source does not preserve unknown modification metadata",
                f"{ref}.revision",
            )
        if _is_mapping(temporal) and (
            temporal.get("modified_vs_cutoff") is not None
            or temporal.get("status")
            not in {"excluded_ambiguous_time_modified_unknown", "excluded_ambiguous_time"}
        ):
            _fail(
                "reconstructed_documents_invalid",
                "strict temporal classification does not preserve unknown modification",
                f"{ref}.revision",
            )

        provenance = item["documentProvenance"]
        provenance = _exact_object(
            provenance,
            frozenset(
                {
                    "origin",
                    "savedBytesPath",
                    "savedMetadataPath",
                    "savedMetadataSha256",
                    "originalCaptureFiles",
                    "articleMatchesOriginalCapture",
                }
            ),
            code="reconstructed_documents_invalid",
            ref=f"{ref}.documentProvenance",
        )
        if not isinstance(provenance["origin"], str) or not provenance["origin"].strip():
            _fail("reconstructed_documents_invalid", "documentProvenance.origin missing", ref)
        if provenance["articleMatchesOriginalCapture"] is not True:
            _fail(
                "reconstructed_documents_invalid",
                "articleMatchesOriginalCapture must be explicitly true",
                f"{ref}.documentProvenance",
            )
        originals = provenance["originalCaptureFiles"]
        if not isinstance(originals, list) or any(
            not isinstance(value, str) or not value.strip() for value in originals
        ):
            _fail(
                "reconstructed_documents_invalid",
                "originalCaptureFiles must be a list of paths",
                f"{ref}.documentProvenance",
            )

        saved = item["savedBytes"]
        saved = _exact_object(
            saved,
            frozenset({"path", "bytes", "sha256", "independentlyPinned", "pin"}),
            code="reconstructed_documents_invalid",
            ref=f"{ref}.savedBytes",
        )
        if saved["path"] != provenance["savedBytesPath"]:
            _fail(
                "reconstructed_documents_invalid",
                "savedBytes.path does not match documentProvenance.savedBytesPath",
                f"{ref}.savedBytes",
            )
        raw_file_relative = saved["path"]
        raw_file_bytes = _read_confined_file(root_real, raw_file_relative, "saved bytes")
        saved_hash = saved["sha256"]
        if not isinstance(saved_hash, str):
            _fail("reconstructed_documents_invalid", "savedBytes.sha256 invalid", f"{ref}.savedBytes")
        saved_hex = saved_hash.strip().lower()
        if saved_hex.startswith("sha256:"):
            saved_hex = saved_hex[len("sha256:") :]
        if saved_hex != _sha256_hex_bytes(raw_file_bytes):
            _fail(
                "reconstructed_documents_invalid",
                "saved bytes sha256 does not match actual bytes",
                f"{ref}.savedBytes.sha256",
            )
        if (
            not isinstance(saved["bytes"], int)
            or isinstance(saved["bytes"], bool)
            or saved["bytes"] != len(raw_file_bytes)
        ):
            _fail(
                "reconstructed_documents_invalid",
                "savedBytes.bytes does not match actual bytes",
                f"{ref}.savedBytes.bytes",
            )
        if fetch.get("raw_path") != raw_file_relative:
            _fail(
                "reconstructed_documents_invalid",
                "strict manifest raw_path does not match reconstructed saved bytes",
                f"{ref}.savedBytes.path",
            )
        fetch_raw_hex = str(fetch.get("raw_sha256") or "").lower()
        if fetch_raw_hex != saved_hex or fetch.get("raw_bytes") != len(raw_file_bytes):
            _fail(
                "reconstructed_documents_invalid",
                "strict manifest raw hash/bytes do not match verified saved bytes",
                f"{ref}.savedBytes",
            )
        if saved["independentlyPinned"] is not True:
            _fail(
                "reconstructed_documents_invalid",
                "savedBytes.independentlyPinned must be explicitly true",
                f"{ref}.savedBytes",
            )
        pin = saved["pin"]
        pin = _exact_object(
            pin,
            frozenset({"path", "sha256", "fields", "matchesSavedBytesSha256"}),
            code="reconstructed_documents_invalid",
            ref=f"{ref}.savedBytes.pin",
        )
        if pin["path"] != provenance["savedMetadataPath"]:
            _fail(
                "reconstructed_documents_invalid",
                "pin.path does not match documentProvenance.savedMetadataPath",
                f"{ref}.savedBytes.pin",
            )
        metadata_path = pin["path"]
        if not isinstance(metadata_path, str) or not metadata_path.strip():
            _fail("reconstructed_documents_invalid", "saved metadata path missing", ref)
        pinned_metadata_bytes, pinned_metadata = _json_file_in_root(
            root_real, metadata_path, "saved metadata"
        )
        pinned_metadata_sha = provenance["savedMetadataSha256"]
        pin_sha = pin["sha256"]
        for label, value in (
            ("savedMetadataSha256", pinned_metadata_sha),
            ("pin.sha256", pin_sha),
        ):
            if not isinstance(value, str) or _normalize_sha256_pin(
                value, "reconstructed_documents_invalid"
            ) != _sha256_hex_bytes(pinned_metadata_bytes):
                _fail(
                    "reconstructed_documents_invalid",
                    f"{label} does not match actual saved metadata bytes",
                    f"{ref}.savedBytes.pin",
                )
        if pin["matchesSavedBytesSha256"] is not True:
            _fail(
                "reconstructed_documents_invalid",
                "pin.matchesSavedBytesSha256 must be explicitly true",
                f"{ref}.savedBytes.pin",
            )
        if not _is_mapping(pinned_metadata):
            _fail(
                "reconstructed_documents_invalid",
                "saved metadata JSON must be an object",
                f"{ref}.savedBytes.pin",
            )
        pin_fields = pin["fields"]
        pin_fields = _exact_object(
            pin_fields,
            frozenset({"url", "retrieved", "http_status", "sha256", "headers", "article_matches"}),
            code="reconstructed_documents_invalid",
            ref=f"{ref}.savedBytes.pin.fields",
        )
        if pin_fields["url"] != url or pinned_metadata.get("url") != url:
            _fail(
                "reconstructed_documents_invalid",
                "saved metadata url does not match the document url",
                f"{ref}.savedBytes.pin.fields.url",
            )
        pin_sha_field = pin_fields["sha256"]
        if not isinstance(pin_sha_field, str):
            _fail("reconstructed_documents_invalid", "pin.sha256 field invalid", ref)
        pin_sha_hex = pin_sha_field.strip().lower()
        if pin_sha_hex.startswith("sha256:"):
            pin_sha_hex = pin_sha_hex[len("sha256:") :]
        if pin_sha_hex != saved_hex or pinned_metadata.get("sha256") != saved_hex:
            _fail(
                "reconstructed_documents_invalid",
                "saved metadata sha256 does not match saved bytes",
                f"{ref}.savedBytes.pin.fields.sha256",
            )
        if pin_fields["article_matches"] is not True or pinned_metadata.get("article_matches") is not True:
            _fail(
                "reconstructed_documents_invalid",
                "article_matches must be explicitly true in saved metadata",
                f"{ref}.savedBytes.pin.fields.article_matches",
            )

        publication = item["publication"]
        publication = _exact_object(
            publication,
            frozenset({"recordedAtUtc", "sources", "beforeCutoff", "cutoffUtc", "note"}),
            code="reconstructed_documents_invalid",
            ref=f"{ref}.publication",
        )
        recorded_dt = _parse_instant(publication["recordedAtUtc"])
        if recorded_dt is None:
            _fail("reconstructed_documents_invalid", "publication.recordedAtUtc invalid", ref)
        if recorded_dt >= cutoff:
            _fail(
                "reconstructed_documents_invalid",
                "extra document publication is not before the trusted cutoff",
                f"{ref}.publication.recordedAtUtc",
            )
        if publication["beforeCutoff"] is not True:
            _fail(
                "reconstructed_documents_invalid",
                "publication.beforeCutoff must be explicitly true",
                f"{ref}.publication.beforeCutoff",
            )
        if _parse_instant(publication["cutoffUtc"]) != cutoff:
            _fail(
                "reconstructed_documents_invalid",
                "publication.cutoffUtc does not match the trusted cutoff",
                f"{ref}.publication.cutoffUtc",
            )
        if not isinstance(publication["note"], str) or not publication["note"].strip():
            _fail("reconstructed_documents_invalid", "publication.note missing", ref)
        pub_sources = publication["sources"]
        if not isinstance(pub_sources, list) or not pub_sources:
            _fail(
                "reconstructed_documents_invalid",
                "publication.sources must be nonempty",
                f"{ref}.publication.sources",
            )
        has_recorded_source = False
        for source_index, raw_source in enumerate(pub_sources):
            source_ref = f"{ref}.publication.sources[{source_index}]"
            if not _is_mapping(raw_source):
                _fail("reconstructed_documents_invalid", "publication source invalid", source_ref)
            allowed = {"source", "raw", "utc", "note"}
            required = {"source", "raw", "utc"}
            if not required.issubset(set(raw_source)) or not set(raw_source).issubset(allowed):
                _fail("reconstructed_documents_invalid", "publication source keys invalid", source_ref)
            if not isinstance(raw_source["source"], str) or not raw_source["source"].strip():
                _fail("reconstructed_documents_invalid", "publication source.source invalid", source_ref)
            if not isinstance(raw_source["raw"], str) or not raw_source["raw"].strip():
                _fail("reconstructed_documents_invalid", "publication source.raw invalid", source_ref)
            if "note" in raw_source and (
                not isinstance(raw_source["note"], str) or not raw_source["note"].strip()
            ):
                _fail("reconstructed_documents_invalid", "publication source.note invalid", source_ref)
            if raw_source["utc"] is not None:
                source_utc = _parse_instant(raw_source["utc"])
                if source_utc is None:
                    _fail("reconstructed_documents_invalid", "publication source.utc invalid", source_ref)
                if source_utc == recorded_dt:
                    has_recorded_source = True
        if not has_recorded_source:
            _fail(
                "reconstructed_documents_invalid",
                "publication sources do not prove recordedAtUtc",
                f"{ref}.publication.sources",
            )
        manifest_published = _parse_instant(metadata.get("published_at_utc"))
        if (
            manifest_published != recorded_dt
            or metadata.get("published_time_status") != "unambiguous"
        ):
            _fail(
                "reconstructed_documents_invalid",
                "strict manifest publication metadata does not match reconstructed publication",
                f"{ref}.publication",
            )
        if _is_mapping(temporal) and temporal.get("published_vs_cutoff") != "before":
            _fail(
                "reconstructed_documents_invalid",
                "strict temporal check does not record pre-cutoff publication",
                ref,
            )

        retrieval = item["retrieval"]
        retrieval = _exact_object(
            retrieval,
            frozenset(
                {
                    "actualRetrievedAtUtc",
                    "httpStatus",
                    "headers",
                    "headersPath",
                    "contentType",
                    "finalUrl",
                    "source",
                }
            ),
            code="reconstructed_documents_invalid",
            ref=f"{ref}.retrieval",
        )
        retrieved_dt = _parse_instant(retrieval["actualRetrievedAtUtc"])
        if retrieved_dt is None:
            _fail("reconstructed_documents_invalid", "retrieval timestamp invalid", ref)
        if pin_fields["retrieved"] != retrieval["actualRetrievedAtUtc"] or pinned_metadata.get(
            "retrieved"
        ) != retrieval["actualRetrievedAtUtc"]:
            _fail(
                "reconstructed_documents_invalid",
                "retrieval timestamp does not match pinned saved metadata",
                f"{ref}.retrieval.actualRetrievedAtUtc",
            )
        if fetch.get("fetched_at_utc") is None or _parse_instant(fetch.get("fetched_at_utc")) != retrieved_dt:
            _fail(
                "reconstructed_documents_invalid",
                "strict manifest fetch.fetched_at_utc does not match actual retrieval",
                f"{ref}.retrieval.actualRetrievedAtUtc",
            )
        if (
            not _int_value(retrieval["httpStatus"], 100, 599)
            or retrieval["httpStatus"] != 200
            or fetch.get("http_status") != 200
            or pin_fields["http_status"] != 200
            or pinned_metadata.get("http_status") != 200
        ):
            _fail(
                "reconstructed_documents_invalid",
                "retrieval HTTP status must verify as 200 across metadata",
                f"{ref}.retrieval.httpStatus",
            )
        if not isinstance(retrieval["headers"], Mapping) or not isinstance(
            pin_fields["headers"], Mapping
        ) or not isinstance(pinned_metadata.get("headers"), Mapping):
            _fail("reconstructed_documents_invalid", "retrieval headers invalid", ref)
        if (
            dict(retrieval["headers"]) != dict(pin_fields["headers"])
            or dict(retrieval["headers"]) != dict(pinned_metadata.get("headers"))
        ):
            _fail(
                "reconstructed_documents_invalid",
                "retrieval headers do not match pinned saved metadata",
                f"{ref}.retrieval.headers",
            )
        headers_path = retrieval["headersPath"]
        if fetch.get("headers_path") != headers_path:
            _fail(
                "reconstructed_documents_invalid",
                "strict manifest headers_path does not match retrieval",
                f"{ref}.retrieval.headersPath",
            )
        headers_bytes = _read_confined_file(root_real, headers_path, "retrieval headers")
        headers_json = _load_json_bytes(headers_bytes, "retrieval headers")
        if not _is_mapping(headers_json) or dict(headers_json) != dict(retrieval["headers"]):
            _fail(
                "reconstructed_documents_invalid",
                "retrieval headers file does not match declared headers",
                f"{ref}.retrieval.headersPath",
            )
        if str(fetch.get("headers_sha256") or "").lower() != _sha256_hex_bytes(headers_bytes):
            _fail(
                "reconstructed_documents_invalid",
                "retrieval headers file hash does not match strict manifest",
                f"{ref}.retrieval.headersPath",
            )
        if (
            fetch.get("content_type") is not None
            and retrieval["contentType"] != fetch.get("content_type")
        ):
            _fail(
                "reconstructed_documents_invalid",
                "retrieval contentType does not match strict manifest",
                f"{ref}.retrieval.contentType",
            )
        if retrieval["finalUrl"] is not None and not isinstance(retrieval["finalUrl"], str):
            _fail("reconstructed_documents_invalid", "retrieval.finalUrl invalid", ref)
        if not isinstance(retrieval["source"], str) or not retrieval["source"].strip():
            _fail("reconstructed_documents_invalid", "retrieval.source missing", ref)

        revision = item["revision"]
        revision = _exact_object(
            revision,
            frozenset({"status", "modifiedAtUtc", "modifiedTimeSources", "label"}),
            code="reconstructed_documents_invalid",
            ref=f"{ref}.revision",
        )
        if revision["status"] != "unknown":
            _fail(
                "reconstructed_documents_invalid",
                "reconstructed revision status must be visibly unknown",
                f"{ref}.revision.status",
            )
        if revision["modifiedAtUtc"] is not None:
            _fail(
                "reconstructed_documents_invalid",
                "reconstructed revision must not invent a modified timestamp",
                f"{ref}.revision.modifiedAtUtc",
            )
        if not isinstance(revision["modifiedTimeSources"], list) or any(
            not isinstance(value, str) for value in revision["modifiedTimeSources"]
        ):
            _fail(
                "reconstructed_documents_invalid",
                "revision.modifiedTimeSources must be a list",
                f"{ref}.revision.modifiedTimeSources",
            )
        if (
            not isinstance(revision["label"], str)
            or not revision["label"].strip()
            or "unknown" not in revision["label"].lower()
        ):
            _fail(
                "reconstructed_documents_invalid",
                "revision unknown must be explicitly labeled",
                f"{ref}.revision.label",
            )

        extracted_body = item["extractedBody"]
        extracted_body = _exact_object(
            extracted_body,
            frozenset(
                {
                    "path",
                    "sha256",
                    "bytes",
                    "chars",
                    "paragraphs",
                    "derivation",
                    "container",
                    "excludedBlocks",
                    "topicTermsFound",
                    "matchesOriginalCaptureArticleText",
                }
            ),
            code="reconstructed_documents_invalid",
            ref=f"{ref}.extractedBody",
        )
        if extracted_body["path"] != extracted.get("path"):
            _fail(
                "reconstructed_documents_invalid",
                "extractedBody.path does not match strict manifest",
                f"{ref}.extractedBody.path",
            )
        extracted_bytes = _read_confined_file(
            root_real, extracted_body["path"], "reconstructed extracted body"
        )
        extracted_hash = str(extracted_body["sha256"] or "").strip().lower()
        if extracted_hash.startswith("sha256:"):
            extracted_hash = extracted_hash[len("sha256:") :]
        actual_extracted_hash = _sha256_hex_bytes(extracted_bytes)
        if extracted_hash != actual_extracted_hash:
            _fail(
                "reconstructed_documents_invalid",
                "extracted body sha256 does not match actual bytes",
                f"{ref}.extractedBody.sha256",
            )
        if str(extracted.get("sha256") or "").lower() != actual_extracted_hash:
            _fail(
                "reconstructed_documents_invalid",
                "extracted body hash does not match strict manifest",
                f"{ref}.extractedBody.sha256",
            )
        if extracted_body["bytes"] != len(extracted_bytes) or extracted.get("bytes") != len(
            extracted_bytes
        ):
            _fail(
                "reconstructed_documents_invalid",
                "extracted body byte count does not match actual bytes",
                f"{ref}.extractedBody.bytes",
            )
        try:
            extracted_text = extracted_bytes.decode("utf-8")
        except UnicodeDecodeError:
            _fail("reconstructed_documents_invalid", "extracted body is not UTF-8", ref)
        if (
            extracted_body["chars"] != len(extracted_text)
            or extracted.get("chars") != len(extracted_text)
        ):
            _fail(
                "reconstructed_documents_invalid",
                "extracted body char count does not match actual text",
                f"{ref}.extractedBody.chars",
            )
        if (
            not isinstance(extracted_body["paragraphs"], int)
            or isinstance(extracted_body["paragraphs"], bool)
            or extracted_body["paragraphs"] < 1
        ):
            _fail("reconstructed_documents_invalid", "extractedBody.paragraphs invalid", ref)
        if not isinstance(extracted_body["derivation"], str) or not extracted_body["derivation"].strip():
            _fail("reconstructed_documents_invalid", "extractedBody.derivation missing", ref)
        if not isinstance(extracted_body["container"], str) or not extracted_body["container"].strip():
            _fail("reconstructed_documents_invalid", "extractedBody.container missing", ref)
        if not isinstance(extracted_body["excludedBlocks"], list) or any(
            not isinstance(value, str) for value in extracted_body["excludedBlocks"]
        ):
            _fail("reconstructed_documents_invalid", "extractedBody.excludedBlocks invalid", ref)
        if not _is_mapping(extracted_body["topicTermsFound"]):
            _fail("reconstructed_documents_invalid", "extractedBody.topicTermsFound invalid", ref)
        if extracted_body["matchesOriginalCaptureArticleText"] is not True:
            _fail(
                "reconstructed_documents_invalid",
                "extractedBody.matchesOriginalCaptureArticleText must be explicitly true",
                f"{ref}.extractedBody",
            )

        eligibility = item["eligibility"]
        eligibility = _exact_object(
            eligibility,
            frozenset(
                {
                    "strictHistoricalGate",
                    "strictHistoricalReason",
                    "expandedComparisonMode",
                    "explicitOptInRequired",
                }
            ),
            code="reconstructed_documents_invalid",
            ref=f"{ref}.eligibility",
        )
        if (
            eligibility["strictHistoricalGate"] != "excluded"
            or not isinstance(eligibility["strictHistoricalReason"], str)
            or not eligibility["strictHistoricalReason"].strip()
            or eligibility["expandedComparisonMode"] != "reconstructed_public_document"
            or eligibility["explicitOptInRequired"] is not True
        ):
            _fail(
                "reconstructed_documents_invalid",
                "reconstructed eligibility labels are incomplete",
                f"{ref}.eligibility",
            )
        if item["authority"] is not None:
            _fail(
                "reconstructed_documents_invalid",
                "reconstructed public documents must not assert authority",
                f"{ref}.authority",
            )
        if not isinstance(item["authorityNote"], str) or not item["authorityNote"].strip():
            _fail("reconstructed_documents_invalid", "authorityNote missing", ref)

        content_hash = "sha256:" + actual_extracted_hash
        source_id = "deepseek:" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        extra_documents.append(
            ProviderEvidenceDocument(
                id=doc_id,
                url=url,
                source_id=source_id,
                content_hash=content_hash,
                body=extracted_text,
            )
        )
        proofs.append(
            ReconstructedPublicDocumentProof(
                document_id=doc_id,
                url=url,
                strict_exclusion_reason=strict_reason,
                publication_recorded_at_utc=str(publication["recordedAtUtc"]),
                retrieval_actual_at_utc=str(retrieval["actualRetrievedAtUtc"]),
                retrieval_http_status=int(retrieval["httpStatus"]),
                revision_status=str(revision["status"]),
                revision_modified_at_utc=None,
                revision_label=str(revision["label"]),
                extracted_body_sha256="sha256:" + actual_extracted_hash,
                saved_bytes_sha256="sha256:" + saved_hex,
            )
        )
    return tuple(extra_documents), tuple(proofs)


def load_provider_evidence_corpus(
    corpus_dir: str | Path,
    *,
    expected_manifest_sha256: Any,
    reconstructed_documents_path: str | Path | None = None,
    expected_reconstructed_documents_sha256: Any = None,
    allow_reconstructed_public_documents: bool = False,
) -> ProviderEvidenceCorpus:
    """Load and verify the exact local replay corpus against a trusted pin.

    Mirrors the provider replay-corpus eligibility rules for the fields needed
    by quote verification: manifest bytes match the separately supplied pin,
    every referenced file hash matches, and eligibility flags agree with the
    independent access/time/relevance classification in the manifest.
    """

    if (
        reconstructed_documents_path is not None
        or expected_reconstructed_documents_sha256 is not None
        or allow_reconstructed_public_documents
    ):
        if not allow_reconstructed_public_documents:
            _fail(
                "reconstructed_mode_required",
                "reconstructed public documents are supported only in explicit expanded comparison mode",
            )
        if (
            reconstructed_documents_path is None
            or expected_reconstructed_documents_sha256 is None
        ):
            _fail(
                "missing_reconstructed_documents_pin",
                "reconstructed public documents path and independent SHA-256 pin must be supplied together",
            )
    expected_hex = _normalize_sha256_pin(
        expected_manifest_sha256, "corpus_manifest_pin_mismatch"
    )
    root = Path(corpus_dir)
    try:
        root_real = root.resolve(strict=True)
    except OSError:
        _fail("corpus_invalid", "corpus directory does not exist", "corpus")
    if not root_real.is_dir():
        _fail("corpus_invalid", "corpus path is not a directory", "corpus")
    manifest_path = root_real / "manifest.json"
    try:
        manifest_bytes = manifest_path.read_bytes()
    except OSError:
        _fail("corpus_invalid", "manifest.json is missing", "manifest.json")
    actual_hex = _sha256_hex_bytes(manifest_bytes)
    if actual_hex != expected_hex:
        _fail(
            "corpus_manifest_mismatch",
            "manifest bytes do not match the independently supplied SHA-256 pin",
            "manifest.json",
        )
    manifest = _load_json_bytes(manifest_bytes, "manifest.json")
    if not _is_mapping(manifest):
        _fail("corpus_invalid", "manifest must be an object", "manifest")
    if "corpus" in manifest and (
        not isinstance(manifest["corpus"], str) or not manifest["corpus"].strip()
    ):
        _fail("corpus_invalid", "manifest.corpus is invalid", "manifest.corpus")
    created_at = _parse_instant(manifest.get("created_at_utc"))
    cutoff = _parse_instant(manifest.get("cutoff_utc"))
    if created_at is None or cutoff is None:
        _fail("corpus_invalid", "manifest instants are missing or invalid", "manifest")
    raw_sources = manifest.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        _fail("corpus_invalid", "manifest.sources must be a nonempty list", "manifest.sources")

    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    ids: set[str] = set()
    urls: set[str] = set()
    citation_indexes: set[int] = set()
    reason_counts: dict[str, int] = {}
    for index, raw_source in enumerate(raw_sources):
        label = f"manifest.sources[{index}]"
        source = raw_source
        if not _is_mapping(source):
            _fail("corpus_invalid", f"{label} must be an object", label)
        sid = _require_string(source.get("id"), f"{label}.id")
        if sid in ids:
            _fail("corpus_invalid", f"duplicate source id {sid}", label)
        ids.add(sid)
        citation_index = _require_integer(
            source.get("citation_index"), f"{label}.citation_index", 1
        )
        if citation_index in citation_indexes:
            _fail("corpus_invalid", "duplicate citation_index", label)
        citation_indexes.add(citation_index)
        url = _require_string(source.get("cited_url"), f"{label}.cited_url")
        if url in urls:
            _fail("corpus_invalid", f"duplicate cited_url for {sid}", label)
        urls.add(url)
        if not (url.startswith("https://") or url.startswith("http://")):
            _fail("corpus_invalid", f"cited_url for {sid} is not http(s)", label)

        fetch = source.get("fetch")
        if not _is_mapping(fetch):
            _fail("corpus_invalid", f"{label}.fetch must be an object", label)
        retrieved_at = _parse_instant(fetch.get("fetched_at_utc"))
        if retrieved_at is None:
            _fail("corpus_invalid", f"{label}.fetch.fetched_at_utc is invalid", label)
        if retrieved_at > created_at:
            _fail(
                "corpus_invalid",
                f"manifest created_at_utc precedes retrieval instant for {sid}",
                label,
            )
        http_status = _require_integer(
            fetch.get("http_status"), f"{label}.fetch.http_status"
        )
        _validate_referenced_file(
            root_real,
            fetch,
            path_key="raw_path",
            hash_key="raw_sha256",
            bytes_key="raw_bytes",
            label=f"{sid}.fetch",
        )
        _validate_referenced_file(
            root_real,
            fetch,
            path_key="headers_path",
            hash_key="headers_sha256",
            bytes_key=None,
            label=f"{sid}.fetch.headers",
        )
        metadata = _corpus_source_metadata(source, f"{label}.source_metadata")
        temporal = source.get("temporal_check")
        if temporal is not None:
            if not _is_mapping(temporal):
                _fail("corpus_invalid", f"{label}.temporal_check must be an object", label)
            if "cutoff_utc" in temporal:
                source_cutoff = _parse_instant(temporal.get("cutoff_utc"))
                if source_cutoff is None or source_cutoff != cutoff:
                    _fail(
                        "corpus_invalid",
                        f"source {sid} temporal cutoff is inconsistent",
                        label,
                    )
        extracted = source.get("extracted_body")
        if not _is_mapping(extracted):
            _fail("corpus_invalid", f"{label}.extracted_body must be an object", label)
        _, _, extracted_text = _validate_referenced_file(
            root_real,
            extracted,
            path_key="path",
            hash_key="sha256",
            bytes_key="bytes",
            label=f"{sid}.extracted_body",
        )
        if extracted_text is not None:
            if not extracted_text.strip():
                _fail("corpus_invalid", f"source {sid} extracted body is empty", label)
            declared_chars = extracted.get("chars")
            if declared_chars is not None and declared_chars != len(extracted_text):
                _fail(
                    "corpus_invalid",
                    f"source {sid} extracted char count does not match body",
                    label,
                )
        relevance = source.get("relevance_check")
        if relevance is not None and not _is_mapping(relevance):
            _fail("corpus_invalid", f"{label}.relevance_check must be an object", label)
        computed_reason = _corpus_classify_ineligible(
            http_status=http_status,
            has_body=extracted_text is not None,
            metadata=metadata,
            relevance=relevance,
            cutoff=cutoff,
        )
        manifest_usable = source.get("usable")
        if not isinstance(manifest_usable, bool):
            _fail("corpus_invalid", f"{label}.usable must be boolean", label)
        manifest_reason = _optional_string(
            source.get("exclusion_reason"), f"{label}.exclusion_reason"
        )
        if manifest_usable and manifest_reason is not None:
            _fail("corpus_invalid", f"usable source {sid} carries exclusion_reason", label)
        if not manifest_usable and (
            manifest_reason is None or not manifest_reason.strip()
        ):
            _fail("corpus_invalid", f"excluded source {sid} lacks exclusion_reason", label)
        if manifest_usable != (computed_reason is None):
            _fail(
                "corpus_invalid",
                f"source {sid} usable flag contradicts independent classification",
                label,
            )
        if computed_reason is not None:
            excluded.append(
                {
                    "id": sid,
                    "reason": computed_reason,
                    "manifest_reason": manifest_reason,
                    "url": url,
                    "source": _reconstructed_source_snapshot(source, label),
                }
            )
            reason_counts[computed_reason] = reason_counts.get(computed_reason, 0) + 1
            continue
        if metadata is None or extracted_text is None:
            _fail("corpus_invalid", f"eligible source {sid} lacks metadata or body", label)
        body_hash = "sha256:" + _sha256_hex_bytes(extracted_text.encode("utf-8"))
        eligible.append(
            {
                "id": sid,
                "url": url,
                "source_id": "deepseek:"
                + hashlib.sha256(url.encode("utf-8")).hexdigest()[:16],
                "content_hash": body_hash,
                "body": extracted_text,
                "source": _reconstructed_source_snapshot(source, label),
            }
        )

    summary = manifest.get("summary")
    if summary is not None:
        if not _is_mapping(summary):
            _fail("corpus_invalid", "manifest.summary must be an object", "manifest.summary")
        for key, expected_count in (
            ("selected_urls", len(raw_sources)),
            ("usable", len(eligible)),
        ):
            if summary.get(key) is not None:
                declared = _require_integer(summary.get(key), f"manifest.summary.{key}")
                if declared != expected_count:
                    _fail("corpus_invalid", f"manifest.summary.{key} is inconsistent", "manifest.summary")
        expected_by_key = {
            "usable_ids": sorted(item["id"] for item in eligible),
            "excluded_ids": sorted(item["id"] for item in excluded),
        }
        for key, expected_ids in expected_by_key.items():
            if summary.get(key) is not None:
                raw_ids = summary.get(key)
                if not isinstance(raw_ids, list) or any(
                    not isinstance(item, str) for item in raw_ids
                ):
                    _fail("corpus_invalid", f"manifest.summary.{key} must be a list", "manifest.summary")
                if sorted(raw_ids) != expected_ids:
                    _fail("corpus_invalid", f"manifest.summary.{key} is inconsistent", "manifest.summary")
        count_keys = {
            "excluded_post_cutoff_publication": "post_cutoff_publication",
            "excluded_post_cutoff_update": "post_cutoff_update",
            "excluded_access_failure": "access_failure",
            "excluded_ambiguous_time": "ambiguous_time",
            "excluded_unsuitable_body": "unsuitable_body",
        }
        for summary_key, reason in count_keys.items():
            if summary.get(summary_key) is not None:
                declared = _require_integer(
                    summary.get(summary_key), f"manifest.summary.{summary_key}"
                )
                if declared != reason_counts.get(reason, 0):
                    _fail(
                        "corpus_invalid",
                        f"manifest.summary.{summary_key} is inconsistent",
                        "manifest.summary",
                    )

    # Preserve citation order for deterministic verification diagnostics.
    by_id = {
        source["id"]: source.get("citation_index")
        for source in raw_sources
        if _is_mapping(source) and isinstance(source.get("id"), str)
    }
    eligible.sort(key=lambda item: by_id.get(item["id"], 0))
    documents = [
        ProviderEvidenceDocument(
            id=item["id"],
            url=item["url"],
            source_id=item["source_id"],
            content_hash=item["content_hash"],
            body=item["body"],
        )
        for item in eligible
    ]
    proofs: tuple[ReconstructedPublicDocumentProof, ...] = ()
    reconstructed_sha: str | None = None
    mode = "strict_historical"
    if allow_reconstructed_public_documents:
        assert reconstructed_documents_path is not None
        extra_docs, proofs = _verify_reconstructed_public_documents(
            root_real=root_real,
            manifest=manifest,
            manifest_bytes=manifest_bytes,
            manifest_sha256_hex=actual_hex,
            cutoff=cutoff,
            strict_eligible=eligible,
            strict_excluded=excluded,
            reconstructed_documents_path=reconstructed_documents_path,
            expected_reconstructed_documents_sha256=expected_reconstructed_documents_sha256,
        )
        if any(doc.url in {item.url for item in documents} for doc in extra_docs):
            _fail(
                "reconstructed_documents_invalid",
                "reconstructed document duplicates an eligible corpus URL",
                "reconstructed-public-documents.json",
            )
        documents.extend(extra_docs)
        reconstructed_sha = (
            "sha256:"
            + _sha256_hex_bytes(Path(
                reconstructed_documents_path
                if Path(reconstructed_documents_path).is_absolute()
                else root_real / reconstructed_documents_path
            ).read_bytes())
        )
        mode = "expanded_reconstructed_public_documents"
    return ProviderEvidenceCorpus(
        manifest_sha256="sha256:" + actual_hex,
        documents=tuple(documents),
        mode=mode,
        reconstructed_public_documents_sha256=reconstructed_sha,
        reconstructed_documents=proofs,
    )


# -- attachment / attestation parsing ------------------------------------------


def _parse_span(value: Any, ref: str) -> Mapping[str, Any]:
    span = _exact_object(
        value, _SPAN_KEYS, code="attachment_invalid", ref=ref
    )
    if span["basis"] != "full_document" or span["unit"] != "unicode_code_point":
        _fail("attachment_invalid", f"{ref} basis/unit unsupported", ref)
    if not _int_value(span["start"], 0, _MAX_SAFE_INTEGER) or not _int_value(
        span["end"], 1, _MAX_SAFE_INTEGER
    ):
        _fail("attachment_invalid", f"{ref} offsets invalid", ref)
    if span["end"] <= span["start"]:
        _fail("attachment_invalid", f"{ref} offsets must be ordered", ref)
    _text(span["quote"], max_len=2000, code="attachment_invalid", ref=f"{ref}.quote")
    if not _sha256_value(span["quoteDigest"]):
        _fail("attachment_invalid", f"{ref}.quoteDigest is invalid", ref)
    return span


def _parse_quote_authority(value: Any, ref: str) -> Mapping[str, Any]:
    authority = _exact_object(
        value,
        _UNKNOWN_AUTHORITY_KEYS,
        code="attachment_invalid",
        ref=ref,
    )
    status = authority["status"]
    if status == "unknown":
        if (
            authority["authorityAction"] is not None
            or authority["attestationId"] is not None
            or authority["attestorId"] is not None
        ):
            _fail("attachment_invalid", f"{ref} unknown authority must have null fields", ref)
        return authority
    if status == "attested":
        if authority["authorityAction"] not in AUTHORITY_ACTIONS:
            _fail("attachment_invalid", f"{ref}.authorityAction unsupported", ref)
        if not _identifier(authority["attestationId"]) or not _identifier(
            authority["attestorId"]
        ):
            _fail("attachment_invalid", f"{ref} attested identity invalid", ref)
        return authority
    _fail("attachment_invalid", f"{ref}.status unsupported", ref)
    raise AssertionError


def _parse_attachment(raw: Any) -> Mapping[str, Any]:
    keys = frozenset(
        {
            "schemaVersion",
            "kind",
            "pairedResultDigest",
            "researchResultDigest",
            "marketIntelligenceDigest",
            "attestationSetDigest",
            "claims",
        }
    )
    attachment = _exact_object(raw, keys, code="attachment_invalid", ref="attachment")
    if (
        attachment["schemaVersion"] != ATTACHMENT_SCHEMA
        or attachment["kind"] != ATTACHMENT_KIND
    ):
        _fail("attachment_invalid", "attachment schema identity is invalid", "attachment")
    for field in (
        "pairedResultDigest",
        "researchResultDigest",
        "marketIntelligenceDigest",
    ):
        if not _sha256_value(attachment[field]):
            _fail("attachment_invalid", f"attachment.{field} is invalid", "attachment")
    if attachment["attestationSetDigest"] is not None and not _sha256_value(
        attachment["attestationSetDigest"]
    ):
        _fail("attachment_invalid", "attachment.attestationSetDigest is invalid", "attachment")
    claims = attachment["claims"]
    if not isinstance(claims, list) or len(claims) > 20:
        _fail("attachment_invalid", "attachment.claims must be a list of at most 20", "attachment.claims")
    claim_ids: set[str] = set()
    for index, raw_claim in enumerate(claims):
        ref = f"attachment.claims[{index}]"
        claim = _exact_object(raw_claim, _SEGMENTED_KEYS, code="attachment_invalid", ref=ref)
        if not _identifier(claim["claimId"]):
            _fail("attachment_invalid", f"{ref}.claimId is invalid", ref)
        if claim["claimId"] in claim_ids:
            _fail("attachment_invalid", f"{ref}.claimId repeats", ref)
        claim_ids.add(claim["claimId"])
        _text(claim["statement"], max_len=4000, code="attachment_invalid", ref=f"{ref}.statement")
        if not _sha256_value(claim["statementDigest"]):
            _fail("attachment_invalid", f"{ref}.statementDigest is invalid", ref)
        quotes = claim["quotes"]
        if not isinstance(quotes, list) or not 1 <= len(quotes) <= 20:
            _fail("attachment_invalid", f"{ref}.quotes must have 1..20 items", ref)
        source_keys: set[tuple[str, str, str]] = set()
        for quote_index, raw_quote in enumerate(quotes):
            qref = f"{ref}.quotes[{quote_index}]"
            quote = _exact_object(raw_quote, _QUOTE_KEYS, code="attachment_invalid", ref=qref)
            if not _identifier(quote["ref"]) or not _identifier(quote["sourceId"]):
                _fail("attachment_invalid", f"{qref} identifiers invalid", qref)
            _text(quote["url"], max_len=2000, code="attachment_invalid", ref=f"{qref}.url")
            if not _sha256_value(quote["contentHash"]):
                _fail("attachment_invalid", f"{qref}.contentHash is invalid", qref)
            _parse_span(quote["span"], f"{qref}.span")
            _parse_quote_authority(quote["authority"], f"{qref}.authority")
            key = (quote["ref"], quote["sourceId"], quote["url"])
            if key in source_keys:
                _fail("attachment_invalid", f"{qref} repeats read-source binding", qref)
            source_keys.add(key)
    return attachment


def _parse_attestation_set(raw: Any) -> Mapping[str, Any]:
    keys = frozenset({"schemaVersion", "kind", "attestations"})
    document = _exact_object(raw, keys, code="attestation_invalid", ref="attestations")
    if (
        document["schemaVersion"] != ATTESTATION_SET_SCHEMA
        or document["kind"] != ATTESTATION_SET_KIND
    ):
        _fail("attestation_invalid", "attestation set schema identity is invalid", "attestations")
    rows = document["attestations"]
    if not isinstance(rows, list) or len(rows) > 500:
        _fail("attestation_invalid", "attestations must be a list of at most 500", "attestations")
    ids: set[str] = set()
    scopes: set[str] = set()
    for index, raw_row in enumerate(rows):
        ref = f"attestations[{index}]"
        row = _exact_object(raw_row, _ATTESTATION_KEYS, code="attestation_invalid", ref=ref)
        if not _identifier(row["attestationId"]) or not _identifier(row["attestorId"]):
            _fail("attestation_invalid", f"{ref} identifiers invalid", ref)
        if row["attestationId"] in ids:
            _fail("attestation_invalid", f"{ref}.attestationId repeats", ref)
        ids.add(row["attestationId"])
        if not _timestamp_value(row["issuedAt"]):
            _fail("attestation_invalid", f"{ref}.issuedAt is invalid", ref)
        for field in (
            "pairedResultDigest",
            "statementDigest",
            "contentHash",
            "quoteDigest",
        ):
            if not _sha256_value(row[field]):
                _fail("attestation_invalid", f"{ref}.{field} is invalid", ref)
        if not _identifier(row["claimId"]) or not _identifier(row["sourceId"]):
            _fail("attestation_invalid", f"{ref} identifiers invalid", ref)
        _text(row["url"], max_len=2000, code="attestation_invalid", ref=f"{ref}.url")
        if not _int_value(row["start"], 0, _MAX_SAFE_INTEGER) or not _int_value(
            row["end"], 1, _MAX_SAFE_INTEGER
        ):
            _fail("attestation_invalid", f"{ref} offsets invalid", ref)
        if row["end"] <= row["start"]:
            _fail("attestation_invalid", f"{ref} offsets must be ordered", ref)
        if row["authorityAction"] not in AUTHORITY_ACTIONS:
            _fail("attestation_invalid", f"{ref}.authorityAction unsupported", ref)
        scope_key = "\x00".join(
            str(value)
            for value in (
                row["pairedResultDigest"],
                row["claimId"],
                row["statementDigest"],
                row["sourceId"],
                row["url"],
                row["contentHash"],
                row["quoteDigest"],
                row["start"],
                row["end"],
            )
        )
        if scope_key in scopes:
            _fail("attestation_invalid", f"{ref} repeats an exact scope binding", ref)
        scopes.add(scope_key)
    return document


# -- verified value objects ----------------------------------------------------


@dataclass(frozen=True)
class VerifiedEvidenceQuote:
    claim_id: str
    ref: str
    source_id: str
    url: str
    content_hash: str
    quote_start: int
    quote_end: int
    quote: str
    quote_digest: str
    authority_status: str
    authority_action: str | None
    attestation_id: str | None
    attestor_id: str | None


@dataclass(frozen=True)
class VerifiedEvidenceClaim:
    claim_id: str
    statement: str
    statement_digest: str
    quotes: tuple[VerifiedEvidenceQuote, ...]


@dataclass(frozen=True)
class VerifiedProviderEvidence:
    attachment_digest: str
    paired_result_digest: str
    research_result_digest: str
    market_intelligence_digest: str
    attestation_set_digest: str | None
    corpus_manifest_sha256: str
    claims: tuple[VerifiedEvidenceClaim, ...]

    def quote_for(self, claim_id: str, ref: str) -> VerifiedEvidenceQuote | None:
        for claim in self.claims:
            if claim.claim_id != claim_id:
                continue
            for quote in claim.quotes:
                if quote.ref == ref:
                    return quote
        return None

    @property
    def quote_count(self) -> int:
        return sum(len(claim.quotes) for claim in self.claims)

    @property
    def attested_quote_count(self) -> int:
        return sum(
            1
            for claim in self.claims
            for quote in claim.quotes
            if quote.authority_status == "attested"
        )

    @property
    def controlling_authority_quote_count(self) -> int:
        return sum(
            1
            for claim in self.claims
            for quote in claim.quotes
            if quote.authority_status == "attested"
            and quote.authority_action == CONTROLLING_AUTHORITY_ACTION
        )


def _unknown_authority() -> dict[str, Any]:
    return {
        "status": "unknown",
        "authorityAction": None,
        "attestationId": None,
        "attestorId": None,
    }


def _attestation_scope_key(
    *,
    paired_result_digest: str,
    claim_id: str,
    statement_digest: str,
    source_id: str,
    url: str,
    content_hash: str,
    quote_digest: str,
    start: int,
    end: int,
) -> tuple[str, ...]:
    return (
        paired_result_digest,
        claim_id,
        statement_digest,
        source_id,
        url,
        content_hash,
        quote_digest,
        str(start),
        str(end),
    )


def _rebuild_attachment(
    legacy_body: Mapping[str, Any],
    companion_body: Mapping[str, Any],
    attestations: Mapping[str, Any] | None,
) -> dict[str, Any]:
    try:
        research_digest = _canonical_digest(legacy_body)
        companion_digest = _canonical_digest(companion_body)
    except ProviderEvidenceError:
        raise
    if companion_body.get("researchResultDigest") != research_digest:
        _fail(
            "paired_result_invalid",
            "companion researchResultDigest does not match recomputed legacy digest",
        )
    paired_digest = _canonical_digest(
        {
            "researchResultDigest": research_digest,
            "marketIntelligenceDigest": companion_digest,
        }
    )

    sources_by_id: dict[str, Mapping[str, Any]] = {}
    raw_sources = legacy_body.get("sources")
    if not isinstance(raw_sources, list):
        _fail("paired_result_invalid", "legacy sources are missing")
    for row in raw_sources:
        if not _is_mapping(row) or not isinstance(row.get("sourceId"), str):
            _fail("paired_result_invalid", "legacy source is malformed")
        sources_by_id[row["sourceId"]] = row
    bindings_by_ref: dict[str, Mapping[str, Any]] = {}
    raw_bindings = companion_body.get("readSources")
    if not isinstance(raw_bindings, list):
        _fail("paired_result_invalid", "companion readSources are missing")
    for row in raw_bindings:
        if not _is_mapping(row) or not isinstance(row.get("ref"), str):
            _fail("paired_result_invalid", "companion readSource is malformed")
        bindings_by_ref[row["ref"]] = row

    report = companion_body.get("report")
    claims: list[dict[str, Any]] = []
    if report is not None:
        if not _is_mapping(report) or not isinstance(report.get("findings"), list):
            _fail("paired_result_invalid", "companion report is malformed")
        claim_ids: set[str] = set()
        for finding in report["findings"]:
            if not _is_mapping(finding):
                _fail("paired_result_invalid", "companion finding is malformed")
            claim_id = finding.get("findingId")
            statement = finding.get("statement")
            source_refs = finding.get("sourceRefs")
            if not _identifier(claim_id) or not isinstance(statement, str):
                _fail("paired_result_invalid", "companion finding identity is malformed")
            if claim_id in claim_ids:
                _fail("source_mismatch", "companion report repeats a findingId")
            claim_ids.add(claim_id)
            if not isinstance(source_refs, list) or not source_refs:
                _fail("source_mismatch", "companion finding has no cited read source")
            quotes: list[dict[str, Any]] = []
            seen_quote_keys: set[tuple[str, str, str]] = set()
            for ref in source_refs:
                if not isinstance(ref, str) or ref not in bindings_by_ref:
                    _fail("source_mismatch", "finding sourceRef has no read-source binding")
                binding = bindings_by_ref[ref]
                source_id = binding.get("sourceId")
                source = sources_by_id.get(source_id) if isinstance(source_id, str) else None
                if source is None:
                    _fail("source_mismatch", "read-source binding has no retained legacy source")
                url = binding.get("url")
                if source.get("url") != url:
                    _fail("source_mismatch", "read-source URL does not match retained legacy source")
                content_hash = binding.get("contentHash")
                if source.get("contentHash") != content_hash:
                    _fail("source_mismatch", "read-source contentHash does not match retained legacy source")
                excerpt = source.get("excerpt")
                if not isinstance(excerpt, str) or not excerpt.strip():
                    _fail("source_mismatch", "read-source retained excerpt is empty")
                if _sha256_prefixed(excerpt) != binding.get("excerptDigest"):
                    _fail("source_mismatch", "read-source retained excerpt does not match excerptDigest")
                selection = binding.get("selection")
                if not _is_mapping(selection):
                    _fail("span_mismatch", "read-source binding has no exact selection span")
                quote_key = (ref, str(source_id), str(url))
                if quote_key in seen_quote_keys:
                    _fail("source_mismatch", "finding repeats a read-source quote binding")
                seen_quote_keys.add(quote_key)
                start = selection.get("start")
                end = selection.get("end")
                if (
                    not isinstance(start, int)
                    or isinstance(start, bool)
                    or not isinstance(end, int)
                    or isinstance(end, bool)
                ):
                    _fail("span_mismatch", "read-source selection offsets are invalid")
                quote_len = len(excerpt)
                if (
                    end <= start
                    or end - start != quote_len
                    or (selection.get("kind") == "complete_document" and start != 0)
                ):
                    _fail(
                        "span_mismatch",
                        "read-source selection offsets do not exactly span the retained quote",
                    )
                quote_digest = _sha256_prefixed(excerpt)
                quotes.append(
                    {
                        "ref": ref,
                        "sourceId": source_id,
                        "url": url,
                        "contentHash": content_hash,
                        "span": {
                            "basis": "full_document",
                            "unit": "unicode_code_point",
                            "start": start,
                            "end": end,
                            "quote": excerpt,
                            "quoteDigest": quote_digest,
                        },
                        "authority": _unknown_authority(),
                    }
                )
            claims.append(
                {
                    "claimId": claim_id,
                    "statement": statement,
                    "statementDigest": _sha256_prefixed(statement),
                    "quotes": quotes,
                }
            )

    attestation_set_digest: str | None = None
    if attestations is not None:
        attestation_set_digest = _canonical_digest(attestations)
        target_by_key: dict[tuple[str, ...], dict[str, Any]] = {}
        binding_keys: set[tuple[str, str, str]] = set()
        for claim in claims:
            for quote in claim["quotes"]:
                binding_key = (
                    claim["claimId"],
                    quote["sourceId"],
                    quote["url"],
                    quote["contentHash"],
                )
                if binding_key in binding_keys:
                    _fail("attestation_ambiguous", "multiple quotes share one claim/source binding")
                binding_keys.add(binding_key)
                key = _attestation_scope_key(
                    paired_result_digest=paired_digest,
                    claim_id=claim["claimId"],
                    statement_digest=claim["statementDigest"],
                    source_id=quote["sourceId"],
                    url=quote["url"],
                    content_hash=quote["contentHash"],
                    quote_digest=quote["span"]["quoteDigest"],
                    start=quote["span"]["start"],
                    end=quote["span"]["end"],
                )
                if key in target_by_key:
                    _fail("attestation_ambiguous", "multiple quotes share one exact attestation scope")
                target_by_key[key] = quote
        for attestation in attestations["attestations"]:
            key = _attestation_scope_key(
                paired_result_digest=attestation["pairedResultDigest"],
                claim_id=attestation["claimId"],
                statement_digest=attestation["statementDigest"],
                source_id=attestation["sourceId"],
                url=attestation["url"],
                content_hash=attestation["contentHash"],
                quote_digest=attestation["quoteDigest"],
                start=attestation["start"],
                end=attestation["end"],
            )
            quote = target_by_key.get(key)
            if quote is None:
                _fail(
                    "attestation_scope_mismatch",
                    "attestation does not match the exact paired result, statement, source, quote and span",
                )
            if quote["authority"]["status"] != "unknown":
                _fail("attestation_ambiguous", "multiple attestations target one exact quote")
            quote["authority"] = {
                "status": "attested",
                "authorityAction": attestation["authorityAction"],
                "attestationId": attestation["attestationId"],
                "attestorId": attestation["attestorId"],
            }

    return {
        "schemaVersion": ATTACHMENT_SCHEMA,
        "kind": ATTACHMENT_KIND,
        "pairedResultDigest": paired_digest,
        "researchResultDigest": research_digest,
        "marketIntelligenceDigest": companion_digest,
        "attestationSetDigest": attestation_set_digest,
        "claims": claims,
    }


def _verify_against_corpus(
    attachment: Mapping[str, Any],
    corpus: ProviderEvidenceCorpus,
) -> None:
    by_url: dict[str, ProviderEvidenceDocument] = {}
    for document in corpus.documents:
        if document.url in by_url:
            _fail("source_mismatch", "evidence corpus repeats a URL")
        if _sha256_prefixed(document.body) != document.content_hash:
            _fail("source_mismatch", "corpus document contentHash does not match its body")
        if document.source_id != "deepseek:" + hashlib.sha256(
            document.url.encode("utf-8")
        ).hexdigest()[:16]:
            _fail("source_mismatch", "corpus document sourceId does not match its URL")
        by_url[document.url] = document
    for claim in attachment["claims"]:
        for quote in claim["quotes"]:
            document = by_url.get(quote["url"])
            if document is None:
                _fail("source_mismatch", "quoted read source is absent from the verified corpus")
            if document.source_id != quote["sourceId"]:
                _fail("source_mismatch", "quoted sourceId does not match the verified document")
            if document.content_hash != quote["contentHash"]:
                _fail("source_mismatch", "quoted contentHash does not match the verified full document")
            span = quote["span"]
            if _sha256_prefixed(span["quote"]) != span["quoteDigest"]:
                _fail("span_mismatch", "quoted text does not match its quoteDigest")
            if span["start"] < 0 or span["end"] > len(document.body) or span["end"] <= span["start"]:
                _fail("span_mismatch", "quoted span lies outside the verified full document")
            if document.body[span["start"] : span["end"]] != span["quote"]:
                _fail("span_mismatch", "quoted span text does not match the verified full document")


def verify_provider_evidence_attachment(
    *,
    attachment: Any,
    expected_attachment_digest: Any,
    legacy_body: Mapping[str, Any],
    companion_body: Mapping[str, Any],
    corpus: ProviderEvidenceCorpus | None,
    attestations: Any = None,
    expected_attestations_digest: Any = None,
) -> VerifiedProviderEvidence:
    """Verify one provider evidence attachment against pins, pair and corpus.

    The caller must supply independent pins for every untrusted/allowed
    document. Missing or malformed pins fail closed. A valid attachment with no
    attestations is returned with all quote authorities ``unknown``; consumers
    cannot treat it as authority or independent provenance.
    """

    if expected_attachment_digest is None or (
        isinstance(expected_attachment_digest, str)
        and not expected_attachment_digest.strip()
    ):
        _fail("missing_attachment_digest", "attachment digest pin is required")
    if not _sha256_value(expected_attachment_digest):
        _fail("attachment_digest_mismatch", "attachment digest pin must be sha256:<64 lowercase hex>")
    if corpus is None:
        _fail("missing_corpus", "exact verified corpus is required")
    if not isinstance(corpus, ProviderEvidenceCorpus):
        _fail("missing_corpus", "exact verified corpus is required")

    parsed_attachment = _parse_attachment(attachment)
    if (
        parsed_attachment["attestationSetDigest"] is not None
        and (attestations is None or expected_attestations_digest is None)
    ):
        _fail(
            "missing_attestation_digest",
            "attachment carries an attestation set that requires the pinned attestation document",
        )

    parsed_attestations: Mapping[str, Any] | None = None
    if attestations is not None or expected_attestations_digest is not None:
        if attestations is None or expected_attestations_digest is None:
            _fail(
                "missing_attestation_digest",
                "attestation document and independent digest pin must be supplied together",
            )
        if not _sha256_value(expected_attestations_digest):
            _fail("attestation_pin_mismatch", "attestation digest pin must be sha256:<64 lowercase hex>")
        parsed_attestations = _parse_attestation_set(attestations)
        actual_attestation_digest = _canonical_digest(parsed_attestations)
        if actual_attestation_digest != expected_attestations_digest:
            _fail(
                "attestation_pin_mismatch",
                "attestation set does not match its independent canonical digest pin",
            )

    rebuilt = _rebuild_attachment(legacy_body, companion_body, parsed_attestations)
    if canonical_json(parsed_attachment) != canonical_json(rebuilt):
        _fail(
            "attachment_mismatch",
            "attachment does not match the trusted paired result and pinned attestations",
        )
    actual_attachment_digest = _canonical_digest(parsed_attachment)
    if actual_attachment_digest != expected_attachment_digest:
        _fail(
            "attachment_digest_mismatch",
            "attachment does not match the independently supplied canonical digest pin",
        )
    _verify_against_corpus(parsed_attachment, corpus)

    claims: list[VerifiedEvidenceClaim] = []
    for claim in parsed_attachment["claims"]:
        quotes = []
        for quote in claim["quotes"]:
            authority = quote["authority"]
            quoted_span = quote["span"]
            quotes.append(
                VerifiedEvidenceQuote(
                    claim_id=claim["claimId"],
                    ref=quote["ref"],
                    source_id=quote["sourceId"],
                    url=quote["url"],
                    content_hash=quote["contentHash"],
                    quote_start=quoted_span["start"],
                    quote_end=quoted_span["end"],
                    quote=quoted_span["quote"],
                    quote_digest=quoted_span["quoteDigest"],
                    authority_status=authority["status"],
                    authority_action=authority["authorityAction"],
                    attestation_id=authority["attestationId"],
                    attestor_id=authority["attestorId"],
                )
            )
        claims.append(
            VerifiedEvidenceClaim(
                claim_id=claim["claimId"],
                statement=claim["statement"],
                statement_digest=claim["statementDigest"],
                quotes=tuple(quotes),
            )
        )
    return VerifiedProviderEvidence(
        attachment_digest=actual_attachment_digest,
        paired_result_digest=parsed_attachment["pairedResultDigest"],
        research_result_digest=parsed_attachment["researchResultDigest"],
        market_intelligence_digest=parsed_attachment["marketIntelligenceDigest"],
        attestation_set_digest=parsed_attachment["attestationSetDigest"],
        corpus_manifest_sha256=corpus.manifest_sha256,
        claims=tuple(claims),
    )


__all__ = [
    "ATTACHMENT_KIND",
    "ATTACHMENT_SCHEMA",
    "ATTESTATION_SET_KIND",
    "ATTESTATION_SET_SCHEMA",
    "AUTHORITY_ACTIONS",
    "CONTROLLING_AUTHORITY_ACTION",
    "ProviderEvidenceCorpus",
    "ProviderEvidenceDocument",
    "ProviderEvidenceError",
    "ReconstructedPublicDocumentProof",
    "VerifiedEvidenceClaim",
    "VerifiedEvidenceQuote",
    "VerifiedProviderEvidence",
    "load_provider_evidence_corpus",
    "verify_provider_evidence_attachment",
]
