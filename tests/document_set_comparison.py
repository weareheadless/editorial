"""Isolated preflight/replay for an explicitly bounded document-set comparison.

This harness is separate from historical commissioning replay and carries no
case, tenant, vertical, voice, geography, subject or model defaults. The host
supplies every such value in an exercise configuration and in captured inputs.
The supplied corpus, the supplied prior document and their hashes define the
comparison boundary; the report never claims complete site history. Existing
Editorial commissioning, writer and review code is reused through the isolated
bounded transports in ``tests.dec7_replay``/``tests.dec7_bounded_transport``.

Preflight is offline: sockets/DNS and model calls are denied, no Store, writer,
artifact, receipt or work directory is created, and no env credential is read.
A live run is a separate explicit operation supplied by the host with a
canonical gateway URL, a token resolved by the host, and a streaming callable.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import hashlib
import html as html_lib
import json
import os
import re
import shlex
import sys
import unicodedata
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

from tests import dec7_replay
from tests.dec7_bounded_transport import ReplayAggregateBudget

ROOT = Path(__file__).resolve().parents[1]
CONFIG_SCHEMA = "document-set-comparison/1"
PREFLIGHT_SCHEMA = "document-set-comparison-preflight/1"
RUN_SCHEMA = "document-set-comparison-run/1"

INPUT_SPECS: tuple[dict[str, str], ...] = (
    {
        "name": "paired_capture",
        "file": "paired.json",
        "stage": "commissioning",
        "contract": "paired provider GET capture {legacy:{status,body}, companion:{status,body}}; exact profile, capture clock, prior body and exercise config derive the rest locally",
    },
)
INPUT_NAMES = frozenset(spec["name"] for spec in INPUT_SPECS)
DRAFTING_INPUT_NAMES = frozenset({"required_points"})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,119}$")


class HarnessBlocked(RuntimeError):
    """The bounded comparison cannot proceed without clearing blockers."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_sha256(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.startswith("sha256:"):
        text = text[len("sha256:") :]
    return text.lower() if _SHA256_RE.fullmatch(text.lower()) else None


def _normalize_url(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    parsed = urlsplit(value.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is not None and not (
        (scheme == "https" and port == 443) or (scheme == "http" and port == 80)
    ):
        host = f"{host}:{port}"
    return urlunsplit((scheme, host, parsed.path or "/", parsed.query, ""))


def _issue(code: str, stage: str, detail: str, refs: Sequence[str] = ()) -> dict[str, Any]:
    return {"code": code, "stage": stage, "detail": detail, "refs": list(refs)}


def _parse_decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if not parsed.is_finite():
        return None
    return parsed


def _usd_from_units(units: int, unit_usd: Decimal) -> str:
    value = (Decimal(units) * unit_usd).normalize()
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _positive_int(value: Any) -> int | None:
    if type(value) is int and value > 0:
        return value
    return None


def _build_plan(raw_models: Any) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Validate model routing, rates and shared ceiling from supplied config.

    No route, model, family, rate or ceiling is defaulted. Integer rate units
    are derived from explicit USD-per-million rates and an explicit unit size so
    all reservations are exact integers.
    """
    from editorial.providers import extraction as _extraction
    from editorial.providers import llm

    blockers: list[dict[str, Any]] = []
    if not isinstance(raw_models, Mapping):
        return None, [
            _issue("invalid_config", "config", "models must be an object", ("models",))
        ]
    route = raw_models.get("route")
    if not isinstance(route, str) or re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", route) is None:
        blockers.append(_issue("invalid_config", "config", "models.route is invalid", ("models.route",)))
        return None, blockers
    available = raw_models.get("availableRoutes")
    if not isinstance(available, list) or not available or any(
        not isinstance(item, str) or not item.strip() for item in available
    ):
        blockers.append(
            _issue(
                "invalid_config",
                "config",
                "models.availableRoutes must be a nonempty list of route names",
                ("models.availableRoutes",),
            )
        )
        return None, blockers
    if route not in available:
        blockers.append(
            _issue(
                "invalid_config",
                "config",
                "models.route must be included in models.availableRoutes",
                ("models.route", "models.availableRoutes"),
            )
        )
    unit_usd = _parse_decimal(raw_models.get("rateUnitUsd"))
    if unit_usd is None or unit_usd <= 0:
        blockers.append(
            _issue("invalid_config", "config", "models.rateUnitUsd must be positive", ("models.rateUnitUsd",))
        )
        return None, blockers
    context_bound = _positive_int(raw_models.get("inputContextBoundTokens"))
    max_output = _positive_int(raw_models.get("maxOutputTokens"))
    if context_bound is None:
        blockers.append(
            _issue(
                "invalid_config",
                "config",
                "models.inputContextBoundTokens must be a positive integer",
                ("models.inputContextBoundTokens",),
            )
        )
    if max_output is None:
        blockers.append(
            _issue(
                "invalid_config",
                "config",
                "models.maxOutputTokens must be a positive integer",
                ("models.maxOutputTokens",),
            )
        )
    aggregate_usd = _parse_decimal(raw_models.get("aggregateCeilingUsd"))
    if aggregate_usd is None or aggregate_usd <= 0:
        blockers.append(
            _issue(
                "invalid_config",
                "config",
                "models.aggregateCeilingUsd must be positive",
                ("models.aggregateCeilingUsd",),
            )
        )
        return None, blockers
    aggregate_units_decimal = aggregate_usd / unit_usd
    if aggregate_units_decimal != aggregate_units_decimal.to_integral_value():
        blockers.append(
            _issue(
                "invalid_config",
                "config",
                "models.aggregateCeilingUsd is not an exact integer number of rate units",
                ("models.aggregateCeilingUsd", "models.rateUnitUsd"),
            )
        )
        return None, blockers
    aggregate_units = int(aggregate_units_decimal)
    if aggregate_units <= 0:
        blockers.append(_issue("invalid_config", "config", "aggregate ceiling must be positive"))
        return None, blockers

    def endpoint(role: str) -> dict[str, Any] | None:
        raw = raw_models.get(role)
        if not isinstance(raw, Mapping):
            blockers.append(
                _issue("invalid_config", "config", f"models.{role} must be an object", (f"models.{role}",))
            )
            return None
        model = raw.get("model")
        family = raw.get("family")
        if not isinstance(model, str) or not model.strip():
            blockers.append(_issue("invalid_config", "config", f"models.{role}.model is required", (f"models.{role}.model",)))
            return None
        if not isinstance(family, str) or not family.strip():
            blockers.append(_issue("invalid_config", "config", f"models.{role}.family is required", (f"models.{role}.family",)))
            return None
        try:
            wire = llm.gateway_model(route, model.strip())
        except Exception:
            blockers.append(_issue("invalid_config", "config", f"models.{role}.model cannot be routed", (f"models.{role}.model",)))
            return None
        if raw.get("wireModel") is not None and raw.get("wireModel") != wire:
            blockers.append(
                _issue(
                    "invalid_config",
                    "config",
                    f"models.{role}.wireModel does not equal the selected route/model wire id",
                    (f"models.{role}.wireModel",),
                )
            )
        input_usd = _parse_decimal(raw.get("usdPerMillionInput"))
        output_usd = _parse_decimal(raw.get("usdPerMillionOutput"))
        if input_usd is None or input_usd < 0 or output_usd is None or output_usd < 0:
            blockers.append(
                _issue(
                    "invalid_config",
                    "config",
                    f"models.{role} input/output rates per million USD must be nonnegative numbers",
                    (f"models.{role}.usdPerMillionInput", f"models.{role}.usdPerMillionOutput"),
                )
            )
            return None
        input_units_decimal = input_usd / (Decimal(1_000_000) * unit_usd)
        output_units_decimal = output_usd / (Decimal(1_000_000) * unit_usd)
        if (
            input_units_decimal != input_units_decimal.to_integral_value()
            or output_units_decimal != output_units_decimal.to_integral_value()
        ):
            blockers.append(
                _issue(
                    "invalid_config",
                    "config",
                    f"models.{role} rates are not exact integer rate units",
                    (f"models.{role}", "models.rateUnitUsd"),
                )
            )
            return None
        input_units = int(input_units_decimal)
        output_units = int(output_units_decimal)
        if raw.get("inputRateUnitsPerToken") is not None and raw.get("inputRateUnitsPerToken") != input_units:
            blockers.append(
                _issue(
                    "invalid_config",
                    "config",
                    f"models.{role}.inputRateUnitsPerToken does not match supplied USD rate",
                    (f"models.{role}.inputRateUnitsPerToken",),
                )
            )
        if raw.get("outputRateUnitsPerToken") is not None and raw.get("outputRateUnitsPerToken") != output_units:
            blockers.append(
                _issue(
                    "invalid_config",
                    "config",
                    f"models.{role}.outputRateUnitsPerToken does not match supplied USD rate",
                    (f"models.{role}.outputRateUnitsPerToken",),
                )
            )
        return {
            "model": model.strip(),
            "wire_model": wire,
            "family": family.strip(),
            "usd_per_million_input": str(raw.get("usdPerMillionInput")),
            "usd_per_million_output": str(raw.get("usdPerMillionOutput")),
            "input_rate_units_per_token": input_units,
            "output_rate_units_per_token": output_units,
        }

    writer = endpoint("writer")
    checker = endpoint("checker")
    if blockers or writer is None or checker is None or context_bound is None or max_output is None:
        return None, blockers
    pin = {
        "writer": {"model": writer["model"], "family": writer["family"]},
        "checker": {"model": checker["model"], "family": checker["family"]},
    }
    try:
        _extraction._validate_pin(pin)
    except Exception as exc:  # fail closed generically
        code = getattr(exc, "code", type(exc).__name__)
        blockers.append(
            _issue("invalid_config", "config", f"derived review pin rejected: {code}", ("models",))
        )
        return None, blockers

    stages: dict[str, dict[str, Any]] = {}
    for stage, endpoint_conf in (
        ("writer", writer),
        ("extraction", checker),
        ("review", checker),
    ):
        ceiling = (
            context_bound * endpoint_conf["input_rate_units_per_token"]
            + max_output * endpoint_conf["output_rate_units_per_token"]
        )
        stages[stage] = {
            "ceiling_units": ceiling,
            "ceiling_usd": _usd_from_units(ceiling, unit_usd),
            "input_rate_units_per_token": endpoint_conf["input_rate_units_per_token"],
            "output_rate_units_per_token": endpoint_conf["output_rate_units_per_token"],
        }
    total_units = sum(stage["ceiling_units"] for stage in stages.values())
    if total_units > aggregate_units:
        blockers.append(
            _issue(
                "budget_ceiling_insufficient",
                "config",
                "the conservative stage ceilings exceed the shared aggregate ceiling",
                ("models.aggregateCeilingUsd",),
            )
        )
    rate_card: dict[str, dict[str, Any]] = {route: {}}
    metadata: dict[str, dict[str, Any]] = {route: {}}
    for endpoint_conf in (writer, checker):
        rate_card[route][endpoint_conf["wire_model"]] = {
            "input_rate_units_per_token": endpoint_conf["input_rate_units_per_token"],
            "output_rate_units_per_token": endpoint_conf["output_rate_units_per_token"],
        }
        metadata[route][endpoint_conf["wire_model"]] = {
            "family": endpoint_conf["family"],
        }
    plan = {
        "route": route,
        "available_routes": list(available),
        "rate_unit_usd": str(raw_models.get("rateUnitUsd")),
        "input_context_bound_tokens": context_bound,
        "max_output_tokens": max_output,
        "aggregate_ceiling_usd": str(raw_models.get("aggregateCeilingUsd")),
        "aggregate_ceiling_units": aggregate_units,
        "writer": writer,
        "checker": checker,
        "stages": stages,
        "total_stage_ceilings_units": total_units,
        "total_stage_ceilings_usd": _usd_from_units(total_units, unit_usd),
        "remaining_after_preallocation_units": aggregate_units - total_units,
        "remaining_after_preallocation_usd": _usd_from_units(aggregate_units - total_units, unit_usd),
        "pin": pin,
        "approved_rate_card": rate_card,
        "approved_model_metadata": metadata,
    }
    return plan, blockers


def validate_config(raw: Any, config_path: Path | None = None) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Validate supplied exercise configuration; no defaults for case data."""
    blockers: list[dict[str, Any]] = []
    if not isinstance(raw, Mapping):
        return None, [_issue("invalid_config", "config", "config must be a JSON object")]
    if raw.get("schema") != CONFIG_SCHEMA:
        blockers.append(
            _issue("invalid_config", "config", f"schema must be {CONFIG_SCHEMA}", ("schema",))
        )
    scope = raw.get("executionScope")
    reference = raw.get("referenceArticle")
    if not isinstance(reference, Mapping):
        blockers.append(_issue("invalid_config", "config", "referenceArticle is required", ("referenceArticle",)))
    if not isinstance(scope, Mapping):
        blockers.append(_issue("invalid_config", "config", "executionScope is required", ("executionScope",)))
    if isinstance(reference, Mapping) and isinstance(scope, Mapping):
        blockers.extend(dec7_replay.validate_execution_scope(scope, reference))
    descriptor = {
        "schema": "editorial-publication-disabled-replay/1",
        "reference_article": copy.deepcopy(dict(reference)) if isinstance(reference, Mapping) else {},
        "publication": copy.deepcopy(raw.get("publication")) if isinstance(raw.get("publication"), Mapping) else {},
        "runtime": {"writer": "openai"},
        "required_inputs": [dict(spec) for spec in INPUT_SPECS],
    }
    blockers.extend(dec7_replay._validate_descriptor(descriptor))
    pub = raw.get("publication")
    if isinstance(pub, Mapping):
        blockers.extend(dec7_replay.check_publication_disabled(descriptor))

    profile = raw.get("profile")
    if not isinstance(profile, Mapping):
        blockers.append(_issue("invalid_config", "config", "profile is required", ("profile",)))
    else:
        profile_id = profile.get("id")
        if not isinstance(profile_id, str) or _IDENTIFIER_RE.fullmatch(profile_id) is None:
            blockers.append(_issue("invalid_config", "config", "profile.id is invalid", ("profile.id",)))
        revision = profile.get("revision")
        if type(revision) is not int or revision < 1:
            blockers.append(_issue("invalid_config", "config", "profile.revision must be a positive integer", ("profile.revision",)))
        voice = profile.get("voice")
        if not isinstance(voice, str) or not voice.strip():
            blockers.append(_issue("invalid_config", "config", "profile.voice is required", ("profile.voice",)))
        source = profile.get("source")
        expected_hash = _normalize_sha256(profile.get("sha256"))
        if not isinstance(source, str) or not source.strip():
            blockers.append(_issue("invalid_config", "config", "profile.source is required", ("profile.source",)))
        elif expected_hash is None:
            blockers.append(_issue("invalid_config", "config", "profile.sha256 must be a 64-hex SHA-256", ("profile.sha256",)))
        else:
            source_path = Path(source)
            if not source_path.is_absolute():
                source_path = ROOT / source_path
            if not source_path.is_file():
                blockers.append(
                    _issue("invalid_config", "config", "profile.source file is missing", ("profile.source",))
                )
            else:
                actual = _sha256_bytes(source_path.read_bytes())
                if actual != expected_hash:
                    blockers.append(
                        _issue(
                            "profile_source_hash_mismatch",
                            "config",
                            "profile.source bytes do not match profile.sha256",
                            ("profile.source", "profile.sha256"),
                        )
                    )

    exercise = raw.get("exercise")
    if not isinstance(exercise, Mapping):
        blockers.append(_issue("invalid_config", "config", "exercise is required", ("exercise",)))
    else:
        from editorial.providers.reporting_packet import DELIVERABLE_KINDS

        purpose = exercise.get("purpose")
        if not isinstance(purpose, str) or purpose not in DELIVERABLE_KINDS:
            blockers.append(_issue("invalid_config", "config", "exercise.purpose is invalid", ("exercise.purpose",)))
        locales = exercise.get("locales")
        if (
            not isinstance(locales, list)
            or len(locales) != 1
            or not isinstance(locales[0], str)
            or re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]{2,8}){0,3}", locales[0].lower()) is None
        ):
            blockers.append(
                _issue("invalid_config", "config", "exercise.locales must be one valid locale", ("exercise.locales",))
            )
        if type(exercise.get("changeLed")) is not bool:
            blockers.append(_issue("invalid_config", "config", "exercise.changeLed must be boolean", ("exercise.changeLed",)))
        ttl = exercise.get("contextTtlSeconds")
        if type(ttl) is not int or ttl <= 0:
            blockers.append(
                _issue("invalid_config", "config", "exercise.contextTtlSeconds must be a positive integer", ("exercise.contextTtlSeconds",))
            )
        deliverable = exercise.get("deliverable")
        fmt = exercise.get("format")
        if not isinstance(deliverable, str) or deliverable not in DELIVERABLE_KINDS:
            blockers.append(_issue("invalid_config", "config", "exercise.deliverable is invalid", ("exercise.deliverable",)))
        if not isinstance(fmt, str) or fmt not in {"article", "page_update", "metadata", "social"}:
            blockers.append(_issue("invalid_config", "config", "exercise.format is invalid", ("exercise.format",)))

    boundary = raw.get("boundary")
    if not isinstance(boundary, Mapping):
        blockers.append(_issue("invalid_config", "config", "boundary is required", ("boundary",)))
    else:
        if boundary.get("siteHistoryComplete") is not False:
            blockers.append(
                _issue(
                    "site_history_completeness_forbidden",
                    "boundary",
                    "boundary.siteHistoryComplete must be false; this is a bounded supplied-document comparison, not site history completeness",
                    ("boundary.siteHistoryComplete",),
                )
            )
        if not isinstance(boundary.get("kind"), str) or not boundary["kind"].strip():
            blockers.append(
                _issue("invalid_config", "config", "boundary.kind is required", ("boundary.kind",))
            )

    plan, plan_blockers = _build_plan(raw.get("models"))
    blockers.extend(plan_blockers)

    corpus_conf = raw.get("corpus")
    if not isinstance(corpus_conf, Mapping):
        blockers.append(_issue("invalid_config", "config", "corpus is required", ("corpus",)))
    else:
        if _normalize_sha256(corpus_conf.get("expectedManifestSha256")) is None:
            blockers.append(
                _issue(
                    "invalid_config",
                    "config",
                    "corpus.expectedManifestSha256 must be a 64-hex SHA-256",
                    ("corpus.expectedManifestSha256",),
                )
            )
    prior_conf = raw.get("priorDocument")
    if not isinstance(prior_conf, Mapping):
        blockers.append(_issue("invalid_config", "config", "priorDocument is required", ("priorDocument",)))
    else:
        if _normalize_sha256(prior_conf.get("expectedSha256")) is None:
            blockers.append(
                _issue(
                    "invalid_config",
                    "config",
                    "priorDocument.expectedSha256 must be a 64-hex SHA-256",
                    ("priorDocument.expectedSha256",),
                )
            )
        container = prior_conf.get("bodyContainer")
        if not isinstance(container, Mapping) or not isinstance(container.get("tag"), str) or not isinstance(container.get("class"), str):
            blockers.append(
                _issue(
                    "invalid_config",
                    "config",
                    "priorDocument.bodyContainer must supply tag and class",
                    ("priorDocument.bodyContainer",),
                )
            )
    if blockers:
        return None, blockers
    config = copy.deepcopy(dict(raw))
    config["_descriptor"] = descriptor
    config["_plan"] = plan
    config["_scope"] = dec7_replay.normalized_execution_scope(scope)
    config["_config_path"] = str(config_path) if config_path is not None else ""
    config["_profile_hash"] = "sha256:" + _normalize_sha256(profile["sha256"])
    source_path = Path(profile["source"])
    config["_profile_path"] = str(
        source_path if source_path.is_absolute() else (ROOT / source_path)
    )
    return config, []


def validate_corpus(
    corpus_dir: str | Path,
    *,
    expected_manifest_sha256: Any,
    expected_cutoff_utc: Any = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Validate the supplied corpus manifest, checksums and usable/excluded docs."""
    path = Path(corpus_dir)
    blockers: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "path": str(path),
        "manifest_path": str(path / "manifest.json"),
        "checksums_path": str(path / "checksums.sha256"),
        "manifest_sha256": None,
        "expected_manifest_sha256": _normalize_sha256(expected_manifest_sha256),
        "cutoff_utc": None,
        "checks": {"manifest": False, "checksums": False, "sources": False},
        "usable_ids": [],
        "excluded_ids": [],
        "sources": {},
    }
    manifest_path = path / "manifest.json"
    checksums_path = path / "checksums.sha256"
    if not manifest_path.is_file():
        blockers.append(_issue("missing_corpus_manifest", "corpus", "manifest.json is missing", ("corpus.manifest",)))
        return summary, blockers
    raw_manifest = manifest_path.read_bytes()
    manifest_sha = _sha256_bytes(raw_manifest)
    summary["manifest_sha256"] = manifest_sha
    expected_manifest = summary["expected_manifest_sha256"]
    if expected_manifest is not None and manifest_sha != expected_manifest:
        blockers.append(
            _issue(
                "corpus_manifest_hash_mismatch",
                "corpus",
                "manifest.json SHA-256 does not match supplied expected hash",
                ("corpus.manifest.json",),
            )
        )
    else:
        summary["checks"]["manifest"] = True
    try:
        manifest = dec7_replay._read_json(manifest_path)
    except Exception as exc:
        blockers.append(
            _issue("invalid_corpus_manifest", "corpus", f"manifest.json is not valid JSON: {type(exc).__name__}")
        )
        return summary, blockers
    if not isinstance(manifest, Mapping):
        blockers.append(_issue("invalid_corpus_manifest", "corpus", "manifest.json must be an object"))
        return summary, blockers
    cutoff = manifest.get("cutoff_utc")
    summary["cutoff_utc"] = cutoff
    if expected_cutoff_utc is not None and cutoff != expected_cutoff_utc:
        blockers.append(
            _issue("corpus_cutoff_mismatch", "corpus", "manifest cutoff does not match supplied cutoff", ("corpus.cutoff_utc",))
        )
    if not checksums_path.is_file():
        blockers.append(_issue("missing_corpus_checksums", "corpus", "checksums.sha256 is missing", ("corpus.checksums",)))
    else:
        checked = 0
        for line_no, line in enumerate(checksums_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            match = re.fullmatch(r"([0-9a-f]{64})\s+\*?(.+)", line.strip())
            if match is None:
                blockers.append(
                    _issue(
                        "invalid_corpus_checksums",
                        "corpus",
                        f"checksums.sha256 line {line_no} is malformed",
                        ("corpus.checksums",),
                    )
                )
                continue
            expected_hex, rel = match.group(1), match.group(2).lstrip("./")
            candidate = (path / rel).resolve()
            if not dec7_replay._within(candidate, path.resolve()):
                blockers.append(
                    _issue("unsafe_corpus_checksum_path", "corpus", f"checksum path escapes corpus: {rel}")
                )
                continue
            if not candidate.is_file():
                blockers.append(
                    _issue("corpus_checksum_file_missing", "corpus", f"checksummed file missing: {rel}")
                )
                continue
            actual_hex = _sha256_bytes(candidate.read_bytes())
            if actual_hex != expected_hex:
                blockers.append(
                    _issue(
                        "corpus_checksum_mismatch",
                        "corpus",
                        f"checksum mismatch for {rel}",
                        ("corpus.checksums", rel),
                    )
                )
            checked += 1
        summary["checksums_verified_files"] = checked
        summary["checks"]["checksums"] = not any(
            b["code"]
            in {
                "invalid_corpus_checksums",
                "unsafe_corpus_checksum_path",
                "corpus_checksum_file_missing",
                "corpus_checksum_mismatch",
            }
            for b in blockers
        )

    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        blockers.append(_issue("invalid_corpus_manifest", "corpus", "manifest.sources must be a nonempty list"))
        return summary, blockers
    usable_ids: list[str] = []
    excluded_ids: list[str] = []
    docs: dict[str, Any] = {}
    for source in sources:
        if not isinstance(source, Mapping) or not isinstance(source.get("id"), str) or not source["id"].strip():
            blockers.append(_issue("invalid_corpus_manifest", "corpus", "source entry is malformed"))
            continue
        sid = source["id"].strip()
        usable = source.get("usable")
        if type(usable) is not bool:
            blockers.append(_issue("invalid_corpus_manifest", "corpus", f"source {sid} usable must be boolean"))
            continue
        if usable:
            usable_ids.append(sid)
            fetch = source.get("fetch") if isinstance(source.get("fetch"), Mapping) else {}
            extracted = source.get("extracted_body") if isinstance(source.get("extracted_body"), Mapping) else {}
            meta = source.get("source_metadata") if isinstance(source.get("source_metadata"), Mapping) else {}
            temporal = source.get("temporal_check") if isinstance(source.get("temporal_check"), Mapping) else {}
            raw_rel = fetch.get("raw_path")
            ext_rel = extracted.get("path")
            raw_hash = _normalize_sha256(fetch.get("raw_sha256"))
            ext_hash = _normalize_sha256(extracted.get("sha256"))
            if not isinstance(raw_rel, str) or not isinstance(ext_rel, str):
                blockers.append(
                    _issue("invalid_corpus_manifest", "corpus", f"source {sid} lacks raw/extracted paths")
                )
                continue
            raw_path = (path / raw_rel).resolve()
            ext_path = (path / ext_rel).resolve()
            if not dec7_replay._within(raw_path, path.resolve()) or not dec7_replay._within(ext_path, path.resolve()):
                blockers.append(_issue("unsafe_corpus_path", "corpus", f"source {sid} path escapes corpus"))
                continue
            if not raw_path.is_file() or not ext_path.is_file():
                blockers.append(_issue("corpus_document_missing", "corpus", f"source {sid} raw/extracted file missing"))
                continue
            raw_bytes = raw_path.read_bytes()
            ext_bytes = ext_path.read_bytes()
            if raw_hash is None or _sha256_bytes(raw_bytes) != raw_hash:
                blockers.append(_issue("corpus_document_hash_mismatch", "corpus", f"source {sid} raw hash mismatch"))
            if ext_hash is None or _sha256_bytes(ext_bytes) != ext_hash:
                blockers.append(_issue("corpus_document_hash_mismatch", "corpus", f"source {sid} extracted hash mismatch"))
            if fetch.get("http_status") != 200:
                blockers.append(_issue("invalid_corpus_manifest", "corpus", f"usable source {sid} must be HTTP 200"))
            if temporal.get("status") != "pre_cutoff":
                blockers.append(
                    _issue("invalid_corpus_manifest", "corpus", f"usable source {sid} is not pre-cutoff")
                )
            try:
                ext_text = ext_bytes.decode("utf-8")
            except UnicodeDecodeError:
                blockers.append(_issue("invalid_corpus_manifest", "corpus", f"source {sid} extracted text is not UTF-8"))
                continue
            urls = {
                _normalize_url(value)
                for value in (
                    source.get("cited_url"),
                    fetch.get("final_url"),
                    meta.get("canonical_url"),
                )
                if isinstance(value, str) and value.strip()
            }
            docs[sid] = {
                "id": sid,
                "urls": sorted(urls),
                "raw_sha256": _normalize_sha256(fetch.get("raw_sha256")),
                "extracted_sha256": _normalize_sha256(extracted.get("sha256")),
                "raw_path": str(raw_path),
                "extracted_path": str(ext_path),
                "extracted_text": ext_text,
                "published_at_utc": meta.get("published_at_utc"),
                "modified_at_utc": meta.get("modified_at_utc"),
                "fetched_at_utc": fetch.get("fetched_at_utc"),
            }
        else:
            if source.get("exclusion_reason") in {None, ""}:
                blockers.append(
                    _issue("invalid_corpus_manifest", "corpus", f"excluded source {sid} lacks exclusion_reason")
                )
            excluded_ids.append(sid)
    expected_summary = manifest.get("summary") if isinstance(manifest.get("summary"), Mapping) else {}
    if list(expected_summary.get("usable_ids") or []) != usable_ids:
        blockers.append(
            _issue("invalid_corpus_manifest", "corpus", "summary.usable_ids does not match sources")
        )
    if list(expected_summary.get("excluded_ids") or []) != excluded_ids:
        blockers.append(
            _issue("invalid_corpus_manifest", "corpus", "summary.excluded_ids does not match sources")
        )
    if set(usable_ids) & set(excluded_ids):
        blockers.append(_issue("invalid_corpus_manifest", "corpus", "usable/excluded ids overlap"))
    summary["usable_ids"] = usable_ids
    summary["excluded_ids"] = excluded_ids
    summary["sources"] = docs
    summary["excluded_source_urls"] = [
        source.get("cited_url")
        for source in sources
        if isinstance(source, Mapping) and source.get("usable") is False and isinstance(source.get("cited_url"), str)
    ]
    summary["checks"]["sources"] = not blockers
    return summary, blockers


class _TextCollector(HTMLParser):
    BLOCK_TAGS = {"p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "br", "tr", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in self.BLOCK_TAGS:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.BLOCK_TAGS:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def _html_text(fragment: str) -> str:
    collector = _TextCollector()
    collector.feed(fragment)
    collector.close()
    return re.sub(r"\s+", " ", "".join(collector.parts)).strip()


def _extract_marked_container(html: str, *, tag: str, class_name: str) -> tuple[str | None, str]:
    """Return (inner HTML, error code) for the first tag+class container."""
    tag_lower = tag.lower()
    if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9:-]*", tag_lower) is None:
        return None, "invalid_selector_tag"
    open_re = re.compile(rf"<{re.escape(tag_lower)}\b[^>]*>", re.IGNORECASE)
    start = None
    for match in open_re.finditer(html):
        cls_match = re.match(rf"<{re.escape(tag_lower)}\b", match.group(0), re.IGNORECASE)
        class_attr = None
        attr_match = re.search(r'\bclass\s*=\s*(["\'])(.*?)\1', match.group(0), re.IGNORECASE | re.DOTALL)
        if attr_match is not None:
            class_attr = attr_match.group(2)
        tokens = class_attr.split() if class_attr else []
        if class_name in tokens:
            start = match
            break
    if start is None:
        return None, "container_not_found"
    inner_start = start.end()
    token_re = re.compile(rf"<(/?){re.escape(tag_lower)}\b[^>]*>", re.IGNORECASE)
    depth = 1
    for token in token_re.finditer(html, inner_start):
        if token.group(1) == "/":
            depth -= 1
            if depth == 0:
                return html[inner_start : token.start()], ""
        else:
            depth += 1
    return None, "unclosed_container"


def validate_prior_document(
    prior_path: str | Path,
    config: Mapping[str, Any],
    *,
    corpus_dir: str | Path | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    path = Path(prior_path)
    blockers: list[dict[str, Any]] = []
    prior_conf = config["priorDocument"]
    summary: dict[str, Any] = {
        "path": str(path),
        "sha256": None,
        "expected_sha256": _normalize_sha256(prior_conf.get("expectedSha256")),
        "canonical_url": prior_conf.get("canonicalUrl"),
        "body_container": dict(prior_conf.get("bodyContainer") or {}),
        "body_sha256": None,
        "body_text_sha256": None,
        "body_chars": 0,
        "outside_corpus": True,
        "site_history_complete": False,
    }
    if not path.is_file():
        blockers.append(_issue("missing_prior_document", "prior_document", "prior document file is missing", ("prior_document",)))
        return summary, blockers
    data = path.read_bytes()
    actual_sha = _sha256_bytes(data)
    summary["sha256"] = actual_sha
    if actual_sha != summary["expected_sha256"]:
        blockers.append(
            _issue(
                "prior_document_hash_mismatch",
                "prior_document",
                "prior document SHA-256 does not match supplied expected hash",
                ("prior_document",),
            )
        )
    if corpus_dir is not None:
        try:
            if dec7_replay._within(path.resolve(), Path(corpus_dir).resolve()):
                summary["outside_corpus"] = False
                blockers.append(
                    _issue(
                        "prior_document_inside_corpus",
                        "prior_document",
                        "prior coverage document must be kept outside the evidence corpus",
                        ("prior_document", "corpus"),
                    )
                )
        except Exception:
            pass
    try:
        html = data.decode("utf-8")
    except UnicodeDecodeError:
        blockers.append(_issue("invalid_prior_document", "prior_document", "prior document is not UTF-8"))
        return summary, blockers
    container = prior_conf["bodyContainer"]
    body_html, error = _extract_marked_container(html, tag=container["tag"], class_name=container["class"])
    if body_html is None:
        blockers.append(
            _issue(
                "prior_document_body_unavailable",
                "prior_document",
                f"could not extract configured article body container: {error}",
                ("prior_document.bodyContainer",),
            )
        )
        return summary, blockers
    body_text = _html_text(body_html)
    if not body_text:
        blockers.append(
            _issue("prior_document_body_empty", "prior_document", "article body container is empty")
        )
        return summary, blockers
    summary["body_sha256"] = _sha256_bytes(body_html.encode("utf-8"))
    summary["body_text_sha256"] = _sha256_bytes(body_text.encode("utf-8"))
    summary["body_chars"] = len(body_text)
    summary["body_text"] = body_text
    expected_body = prior_conf.get("expectedBodyTextSha256")
    if expected_body is not None and summary["body_text_sha256"] != _normalize_sha256(expected_body):
        blockers.append(
            _issue(
                "prior_document_body_hash_mismatch",
                "prior_document",
                "extracted prior article body text hash does not match supplied expected hash",
                ("prior_document.bodyContainer",),
            )
        )
    return summary, blockers


def _source_matches_url(doc: Mapping[str, Any], url: str) -> bool:
    normalized = _normalize_url(url)
    return normalized in set(doc.get("urls") or [])


def _excerpt_literal_matches(extracted_text: str, excerpt: Any) -> bool:
    if not isinstance(excerpt, str) or not excerpt.strip():
        return True
    collapsed_excerpt = re.sub(r"\s+", " ", html_lib.unescape(excerpt)).strip()
    collapsed_text = re.sub(r"\s+", " ", extracted_text)
    return collapsed_excerpt in collapsed_text


def validate_capture_corpus_binding(
    legacy: Mapping[str, Any],
    companion: Mapping[str, Any],
    corpus: Mapping[str, Any],
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Bind captured provider sources to supplied usable docs and exclusions."""
    blockers: list[dict[str, Any]] = []
    docs: Mapping[str, Mapping[str, Any]] = corpus.get("sources") or {}
    excluded_urls = set(corpus.get("excluded_source_urls") or [])
    forbidden_urls = set()
    for key in ("referenceArticle",):
        value = config.get(key)
        if isinstance(value, Mapping) and isinstance(value.get("url"), str):
            forbidden_urls.add(_normalize_url(value["url"]))
    prior = config.get("priorDocument")
    if isinstance(prior, Mapping) and isinstance(prior.get("canonicalUrl"), str):
        forbidden_urls.add(_normalize_url(prior["canonicalUrl"]))

    def check_one(source: Mapping[str, Any], *, excerpt_required: bool) -> tuple[str | None, list[str]]:
        refs: list[str] = []
        url = source.get("url")
        if not isinstance(url, str) or not url.strip():
            return None, ["missing_url"]
        normalized = _normalize_url(url)
        if normalized in forbidden_urls:
            return None, ["excluded_reference_or_prior_document"]
        if any(normalized == _normalize_url(item) for item in excluded_urls):
            return None, ["excluded_corpus_document"]
        matched = next((doc for doc in docs.values() if normalized in set(doc["urls"])), None)
        if matched is None:
            return None, ["not_a_supplied_usable_document"]
        content_hash = _normalize_sha256(source.get("contentHash"))
        if content_hash is not None and content_hash not in {
            matched.get("raw_sha256"),
            matched.get("extracted_sha256"),
        }:
            return matched["id"], ["content_hash_mismatch"]
        excerpt = source.get("excerpt")
        if excerpt_required and not _excerpt_literal_matches(matched.get("extracted_text", ""), excerpt):
            return matched["id"], ["excerpt_not_in_supplied_document"]
        return matched["id"], []

    legacy_body = legacy.get("body") if isinstance(legacy, Mapping) else None
    companion_body = companion.get("body") if isinstance(companion, Mapping) else None
    legacy_ids: list[str] = []
    legacy_source_ids: list[str] = []
    companion_ids: list[str] = []
    if not isinstance(legacy_body, Mapping):
        blockers.append(_issue("invalid_capture_binding", "commissioning", "legacy capture body missing"))
        return {
            "legacy_source_ids": [],
            "legacy_document_ids": [],
            "companion_document_ids": [],
            "usable_documents_cited": [],
            "usable_documents_not_cited": sorted(docs),
        }, blockers
    for index, source in enumerate(legacy_body.get("sources") or []):
        if not isinstance(source, Mapping):
            blockers.append(_issue("invalid_capture_binding", "commissioning", f"legacy source[{index}] is malformed"))
            continue
        doc_id, failures = check_one(source, excerpt_required=True)
        if failures:
            blockers.append(
                _issue(
                    "capture_corpus_binding_failed",
                    "commissioning",
                    f"legacy source[{index}] failed supplied-document binding: {','.join(failures)}",
                    ("legacy_response.body.sources", f"source[{index}]"),
                )
            )
        if doc_id is not None:
            legacy_ids.append(doc_id)
            legacy_source_ids.append(str(source.get("sourceId") or ""))
    if isinstance(companion_body, Mapping):
        read_sources = companion_body.get("readSources") or []
        if isinstance(read_sources, list):
            for index, source in enumerate(read_sources):
                if not isinstance(source, Mapping):
                    blockers.append(
                        _issue("invalid_capture_binding", "commissioning", f"companion readSources[{index}] is malformed")
                    )
                    continue
                doc_id, failures = check_one(source, excerpt_required=False)
                if failures:
                    blockers.append(
                        _issue(
                            "capture_corpus_binding_failed",
                            "commissioning",
                            f"companion readSources[{index}] failed supplied-document binding: {','.join(failures)}",
                            ("companion_response.body.readSources", f"readSources[{index}]"),
                        )
                    )
                if doc_id is not None:
                    companion_ids.append(doc_id)
    cited = sorted(set(legacy_ids) | set(companion_ids))
    summary = {
        "legacy_source_ids": legacy_source_ids,
        "legacy_document_ids": sorted(set(legacy_ids)),
        "companion_document_ids": sorted(set(companion_ids)),
        "usable_documents_cited": cited,
        "usable_documents_not_cited": sorted(set(docs) - set(cited)),
    }
    return summary, blockers


def _validate_lookup_against_config(
    lookup: Mapping[str, Any],
    config: Mapping[str, Any],
    scope: Mapping[str, str],
) -> list[dict[str, Any]]:
    blockers: list[dict[str, Any]] = []
    profile = lookup.get("profile")
    expected_profile = config["profile"]
    if not isinstance(profile, Mapping):
        blockers.append(_issue("invalid_lookup", "commissioning", "lookup.profile is missing"))
        return blockers
    if profile.get("id") != expected_profile.get("id"):
        blockers.append(
            _issue(
                "profile_mismatch",
                "commissioning",
                "trusted lookup profile.id does not match supplied exercise profile",
                ("lookup.profile.id",),
            )
        )
    if profile.get("revision") != expected_profile.get("revision"):
        blockers.append(
            _issue(
                "profile_mismatch",
                "commissioning",
                "trusted lookup profile.revision does not match supplied exercise profile",
                ("lookup.profile.revision",),
            )
        )
    if profile.get("hash") != config["_profile_hash"]:
        blockers.append(
            _issue(
                "profile_mismatch",
                "commissioning",
                "trusted lookup profile.hash does not match supplied profile source bytes",
                ("lookup.profile.hash",),
            )
        )
    return blockers


def _normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def _iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _derive_identifier(prefix: str, parts: Mapping[str, Any], length: int = 24) -> str:
    from editorial.providers.reporting_packet import canonical_json

    digest = hashlib.sha256(canonical_json(parts).encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:length]}"


def _extract_capture_clock(
    legacy_body: Mapping[str, Any],
    companion_body: Mapping[str, Any],
) -> tuple[datetime | None, list[dict[str, Any]]]:
    blockers: list[dict[str, Any]] = []
    finished = legacy_body.get("finishedAt")
    clock = dec7_replay._parse_aware(finished)
    if clock is None:
        blockers.append(
            _issue(
                "capture_clock_missing",
                "capture_clock",
                "legacy.body.finishedAt must be a valid aware timestamp for the actual capture clock",
                ("legacy.body.finishedAt",),
            )
        )
        return None, blockers
    assignment = companion_body.get("assignment")
    if isinstance(assignment, Mapping):
        time = assignment.get("time")
        if isinstance(time, Mapping):
            as_of = dec7_replay._parse_aware(time.get("asOf"))
            if as_of is not None and as_of > clock:
                blockers.append(
                    _issue(
                        "capture_clock_inconsistent",
                        "capture_clock",
                        "companion assignment time.asOf is later than the legacy capture finishedAt",
                        ("companion.assignment.time.asOf", "legacy.finishedAt"),
                    )
                )
    return clock, blockers


def _assemble_from_paired(
    paired: Mapping[str, Any],
    config: Mapping[str, Any],
    prior_summary: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Derive scoped context from paired.json, exact profile, capture clock and prior body."""
    from editorial.providers.reporting_packet import canonical_json

    blockers: list[dict[str, Any]] = []
    legacy = paired.get("legacy")
    companion = paired.get("companion")
    blockers.extend(dec7_replay.validate_legacy_response(legacy))
    blockers.extend(dec7_replay.validate_companion_response(companion))
    if blockers:
        return None, blockers
    assert isinstance(legacy, Mapping) and isinstance(companion, Mapping)
    legacy_body = legacy.get("body")
    companion_body = companion.get("body")
    if not isinstance(legacy_body, Mapping) or not isinstance(companion_body, Mapping):
        return None, [_issue("invalid_paired_capture", "paired", "legacy/companion bodies must be objects")]

    scope = config["_scope"]
    identity = companion_body.get("assignment", {}).get("identity", {})
    run_id = legacy_body.get("runId")
    if not isinstance(run_id, str) or not run_id.strip():
        blockers.append(_issue("invalid_paired_capture", "paired", "legacy.body.runId is missing", ("legacy.body.runId",)))
    if legacy_body.get("tenantId") != scope["tenant"] or legacy_body.get("siteId") != scope["site_id"]:
        blockers.append(
            _issue(
                "paired_scope_mismatch",
                "paired",
                "legacy capture tenant/site does not match the supplied execution scope",
                ("legacy.body.tenantId", "legacy.body.siteId"),
            )
        )
    if (
        identity.get("tenantId") != scope["tenant"]
        or identity.get("siteId") != scope["site_id"]
        or identity.get("runId") != run_id
    ):
        blockers.append(
            _issue(
                "paired_scope_mismatch",
                "paired",
                "companion assignment identity does not match the supplied scope/run",
                ("companion.assignment.identity",),
            )
        )
    if paired.get("tenantId") is not None and paired.get("tenantId") != scope["tenant"]:
        blockers.append(_issue("paired_scope_mismatch", "paired", "paired.tenantId does not match scope", ("tenantId",)))
    if paired.get("runId") is not None and paired.get("runId") != run_id:
        blockers.append(_issue("paired_scope_mismatch", "paired", "paired.runId does not match legacy run", ("runId",)))

    assignment = companion_body.get("assignment")
    profile = assignment.get("profile") if isinstance(assignment, Mapping) else None
    if not isinstance(profile, Mapping):
        blockers.append(_issue("profile_mismatch", "profile", "companion assignment.profile is missing"))
    else:
        if profile.get("revision") != config["profile"]["revision"]:
            blockers.append(
                _issue(
                    "profile_mismatch",
                    "profile",
                    "paired capture profile revision does not match exact exercise profile",
                    ("companion.assignment.profile.revision",),
                )
            )
        if profile.get("hash") != config["_profile_hash"]:
            blockers.append(
                _issue(
                    "profile_mismatch",
                    "profile",
                    "paired capture profile hash does not match exact exercise profile source",
                    ("companion.assignment.profile.hash",),
                )
            )
    question = legacy_body.get("question")
    if not isinstance(question, str) or not question.strip():
        blockers.append(_issue("invalid_paired_capture", "paired", "legacy question is missing"))
    elif isinstance(assignment, Mapping) and assignment.get("question") != question:
        blockers.append(
            _issue(
                "paired_assignment_mismatch",
                "paired",
                "legacy question does not equal companion assignment question",
                ("legacy.body.question", "companion.assignment.question"),
            )
        )
    clock_dt, clock_blockers = _extract_capture_clock(legacy_body, companion_body)
    blockers.extend(clock_blockers)
    if blockers or clock_dt is None:
        return None, blockers

    exercise = config["exercise"]
    expires_dt = clock_dt + timedelta(seconds=exercise["contextTtlSeconds"])
    expires_iso = _iso_utc(expires_dt)
    clock_iso = _iso_utc(clock_dt)
    scope_meta = assignment.get("scope") if isinstance(assignment, Mapping) else {}
    query = assignment.get("queryConstraints") if isinstance(assignment, Mapping) else {}
    time_window = assignment.get("time") if isinstance(assignment, Mapping) else {}
    assignment_id = _derive_identifier(
        "assignment",
        {
            "tenant": scope["tenant"],
            "site": scope["site_id"],
            "run": run_id,
        },
    )
    topic_identity = _derive_identifier(
        "document_set_topic",
        {
            "tenant": scope["tenant"],
            "site": scope["site_id"],
            "run": run_id,
            "question": _normalize_text(str(question or "")),
            "market": scope_meta.get("market") if isinstance(scope_meta, Mapping) else None,
            "geography": scope_meta.get("geography") if isinstance(scope_meta, Mapping) else None,
            "topics": query.get("topics") if isinstance(query, Mapping) else None,
            "languages": query.get("languages") if isinstance(query, Mapping) else None,
            "window": {
                "from": time_window.get("from") if isinstance(time_window, Mapping) else None,
                "to": time_window.get("to") if isinstance(time_window, Mapping) else None,
            },
        },
        length=32,
    )
    prior_conf = config["priorDocument"]
    canonical_url = prior_conf.get("canonicalUrl") or ""
    slug = urlsplit(str(canonical_url)).path.rstrip("/").rsplit("/", 1)[-1]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", slug).strip("_") or "supplied"
    body_text_sha = prior_summary.get("body_text_sha256")
    if not isinstance(body_text_sha, str) or len(body_text_sha) != 64:
        return None, [_issue("invalid_prior_document", "prior_document", "prior body text hash unavailable")]
    target_id = f"prior_document_{slug[:48]}_{body_text_sha[:12]}"
    target_revision = f"sha256:{body_text_sha}"
    companion_digest = "sha256:" + hashlib.sha256(
        canonical_json(companion_body).encode("utf-8")
    ).hexdigest()
    coverage = {
        "snapshotId": f"bounded_document_set_{body_text_sha[:16]}",
        "revision": f"document_set:{body_text_sha}",
        "scope": {"tenantId": scope["tenant"], "siteId": scope["site_id"]},
        "complete": False,
        "observedAt": clock_iso,
        "expiresAt": expires_iso,
        "items": [
            {
                "canonicalId": target_id,
                "revision": target_revision,
                "topicIdentity": topic_identity,
                # No fabricated coverage fact keys: the prior document body is
                # compared literally at decision time, not encoded as facts.
                "facts": [],
                "aliases": [canonical_url] if isinstance(canonical_url, str) and canonical_url.strip() else [],
                "locales": list(exercise["locales"]),
                "adapters": ["supplied_prior_document"],
            }
        ],
    }
    lookup = {
        "schemaVersion": "research-assessment-lookup/1",
        "tenantId": scope["tenant"],
        "runId": run_id,
        "siteId": scope["site_id"],
        "profile": {
            "id": config["profile"]["id"],
            "revision": config["profile"]["revision"],
            "hash": config["_profile_hash"],
        },
        "assignments": [
            {
                "assignmentId": assignment_id,
                "eligible": True,
                "purpose": exercise["purpose"],
                "question": question,
                "changeLed": exercise["changeLed"],
                "topicIdentity": topic_identity,
                "companion": {"status": "present", "digest": companion_digest},
                "contextExpiry": expires_iso,
                "target": {"canonicalId": target_id, "revision": target_revision},
                "manifestId": "",
                "coverage": coverage,
            }
        ],
    }
    return {
        "tenant": scope["tenant"],
        "site_id": scope["site_id"],
        "run_id": run_id,
        "assignment_id": assignment_id,
        "question": question,
        "topic_identity": topic_identity,
        "target_id": target_id,
        "target_revision": target_revision,
        "companion_digest": companion_digest,
        "capture_clock": clock_iso,
        "capture_clock_source": "legacy.body.finishedAt",
        "context_expiry": expires_iso,
        "lookup": lookup,
        "legacy_response": copy.deepcopy(dict(legacy)),
        "companion_response": copy.deepcopy(dict(companion)),
        "profile": {
            "id": config["profile"]["id"],
            "revision": config["profile"]["revision"],
            "hash": config["_profile_hash"],
            "voice": config["profile"]["voice"],
        },
    }, []


def _resolve_assembly_context(assembly: Mapping[str, Any], blockers: list[dict[str, Any]]) -> Any:
    from editorial.research_assessment_resolver import create_platform_context_resolver

    clock_dt = dec7_replay._parse_aware(assembly["capture_clock"])
    tenant = assembly["tenant"]
    run_id = assembly["run_id"]

    async def lookup_fn(candidate_tenant: str, candidate_run: str) -> Any:
        if candidate_tenant == tenant and candidate_run == run_id:
            return copy.deepcopy(assembly["lookup"])
        return None

    resolver = create_platform_context_resolver(lookup=lookup_fn, clock=lambda: clock_dt)
    try:
        context = asyncio.run(resolver(tenant, run_id))
    except Exception as exc:  # noqa: BLE001 - fail closed generically
        blockers.append(
            _issue(
                "trusted_context_unavailable",
                "commissioning",
                f"derived scoped context was refused: {type(exc).__name__}",
                ("lookup", "capture_clock"),
            )
        )
        return None
    if context is None:
        blockers.append(_issue("trusted_context_not_found", "commissioning", "derived context resolved no assignment"))
        return None
    if context.scope.tenant != tenant or context.scope.site != assembly["site_id"]:
        blockers.append(_issue("execution_scope_mismatch", "commissioning", "resolved context scope mismatch"))
        return None
    return context


def _build_brief_from_assembly(
    config: Mapping[str, Any],
    assembly: Mapping[str, Any],
    manifest_hash: str,
) -> dict[str, Any]:
    scope = config["_scope"]
    profile = config["profile"]
    exercise = config["exercise"]
    raw_policy = config["publication"]["policy"]
    policy_keys = (
        "approval",
        "publish",
        "on_unverified",
        "min_words",
        "max_words",
        "fact_check_rounds",
        "max_cost_usd",
        "deadline_seconds",
    )
    policy = {key: copy.deepcopy(raw_policy[key]) for key in policy_keys if key in raw_policy}
    destination = {
        "site_id": scope["site_id"],
        "domain": scope["domain"],
    }
    adapter = exercise.get("destinationAdapter")
    if isinstance(adapter, str) and adapter.strip():
        destination["adapter"] = adapter.strip()
    return {
        "tenant": scope["tenant"],
        "destination": destination,
        "mode": "brief",
        "format": exercise["format"],
        "deliverable": exercise["deliverable"],
        "locales": list(exercise["locales"]),
        "topic": {
            "question": assembly["question"],
        },
        "business": {},
        "voice": profile["voice"],
        "evidence": {"manifest_hash": manifest_hash, "min_sources": 1},
        "target": {"mode": "auto"},
        "policy": policy,
        "metadata": {"topic_identity": assembly["topic_identity"]},
        "idempotency_key": f"document-set-{assembly['run_id']}",
    }


def _required_points_from_findings(
    findings: Sequence[Any],
) -> tuple[list[dict[str, str]] | None, list[dict[str, Any]]]:
    from editorial.providers import claim_review

    points: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, finding in enumerate(findings):
        statement = _normalize_text(str(getattr(finding, "statement", "") or ""))
        if not statement:
            continue
        finding_id = str(getattr(finding, "finding_id", "") or "").strip()
        point_id = finding_id if finding_id and finding_id not in seen else f"finding_{index}"
        suffix = 2
        while point_id in seen:
            point_id = f"finding_{index}_{suffix}"
            suffix += 1
        seen.add(point_id)
        points.append({"id": point_id, "description": statement})
    try:
        return claim_review._validate_required_points(points), []
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", type(exc).__name__)
        return None, [
            _issue(
                "invalid_derived_required_points",
                "independent_review",
                f"required points derived from validated findings were rejected: {code}",
                ("required_points",),
            )
        ]


def _bounded_document_set_decision(
    findings: Sequence[Any],
    prior_body_text: str,
    target_id: str,
    target_revision: str,
) -> tuple[Callable[[Any], Any], dict[str, Any]]:
    """Build the bounded prior-document decision closure.

    The prior body itself is the coverage basis: a finding is considered
    present only when its exact normalized statement occurs literally in the
    supplied prior body. No coverage fact keys are fabricated and no site-wide
    completeness is asserted. Missing literal statements yield update_existing
    against the supplied prior document target; full literal coverage yields
    skip. Provider validation and writer/review boundaries remain real.
    """
    from editorial.providers.commission import (
        DISPOSITION_SKIP,
        DISPOSITION_UPDATE,
        CommissionDecision,
        UpdateTarget,
        input_digest,
    )

    normalized_body = _normalize_text(prior_body_text)
    checks: list[dict[str, Any]] = []
    covered_ids: list[str] = []
    uncovered: list[Any] = []
    for finding in findings:
        fid = str(getattr(finding, "finding_id", "") or "")
        statement = _normalize_text(str(getattr(finding, "statement", "") or ""))
        matched = bool(statement) and statement in normalized_body
        checks.append({"finding_id": fid, "literal_in_prior_body": matched})
        if matched:
            covered_ids.append(fid)
        else:
            uncovered.append(finding)

    def decide(bound_request: Any) -> Any:
        digest = input_digest(bound_request)
        if not uncovered:
            return CommissionDecision(
                DISPOSITION_SKIP,
                "bounded_prior_document_contains_findings",
                (),
                digest,
            )
        return CommissionDecision(
            DISPOSITION_UPDATE,
            "bounded_prior_document_missing_findings",
            tuple(f"finding:{getattr(finding, 'finding_id', '')}" for finding in uncovered),
            digest,
            UpdateTarget(target_id, target_revision),
        )

    metadata = {
        "decision_source": "bounded_document_set_literal_prior_body",
        "match_method": "exact_normalized_statement_substring",
        "prior_body_chars": len(normalized_body),
        "findings_checked": checks,
        "covered_finding_ids": covered_ids,
        "uncovered_finding_ids": [
            str(getattr(finding, "finding_id", "")) for finding in uncovered
        ],
        "coverage_snapshot_complete": False,
        "site_history_complete": False,
        "coverage_item_facts_count": 0,
    }
    return decide, metadata


@contextlib.contextmanager
def _patched_bounded_decision(decision_fn: Callable[[Any], Any]):
    from editorial.providers import reporting_packet

    original = reporting_packet.decide_commission
    reporting_packet.decide_commission = decision_fn
    try:
        yield
    finally:
        reporting_packet.decide_commission = original


def _paired_summary(paired: Mapping[str, Any]) -> dict[str, Any]:
    legacy = paired.get("legacy")
    companion = paired.get("companion")
    legacy_body = legacy.get("body") if isinstance(legacy, Mapping) else {}
    companion_body = companion.get("body") if isinstance(companion, Mapping) else {}
    investigation = companion_body.get("investigation") if isinstance(companion_body, Mapping) else {}
    report = companion_body.get("report") if isinstance(companion_body, Mapping) else None
    assignment = companion_body.get("assignment") if isinstance(companion_body, Mapping) else {}
    return {
        "schemaVersion": paired.get("schemaVersion"),
        "scenario": paired.get("scenario"),
        "tenantId": paired.get("tenantId"),
        "runId": paired.get("runId"),
        "legacy_status": legacy_body.get("status") if isinstance(legacy_body, Mapping) else None,
        "legacy_error_code": (
            legacy_body.get("error", {}).get("code")
            if isinstance(legacy_body, Mapping) and isinstance(legacy_body.get("error"), Mapping)
            else None
        ),
        "legacy_sources": len(legacy_body.get("sources") or []) if isinstance(legacy_body, Mapping) else 0,
        "legacy_findings": len(legacy_body.get("findings") or []) if isinstance(legacy_body, Mapping) else 0,
        "companion_investigation_status": investigation.get("status") if isinstance(investigation, Mapping) else None,
        "companion_outcome": investigation.get("outcome") if isinstance(investigation, Mapping) else None,
        "companion_stop_reason": investigation.get("stopReason") if isinstance(investigation, Mapping) else None,
        "companion_report_present": report is not None,
        "question": legacy_body.get("question") if isinstance(legacy_body, Mapping) else None,
        "profile": copy.deepcopy(assignment.get("profile")) if isinstance(assignment, Mapping) else None,
        "assignment_time": copy.deepcopy(assignment.get("time")) if isinstance(assignment, Mapping) else None,
    }


def _preflight_commands(paths: Mapping[str, Any]) -> dict[str, str]:
    base = " ".join(
        [
            "PYTHONPATH=src",
            "python3",
            "-m",
            "tests.document_set_comparison",
            "--config",
            shlex.quote(str(paths.get("config"))),
            "--corpus",
            shlex.quote(str(paths.get("corpus"))),
            "--prior-document",
            shlex.quote(str(paths.get("prior_document"))),
            "--paired",
            shlex.quote(str(paths.get("paired"))),
        ]
    )
    return {
        "dry_preflight": base,
        "live_run_template": (
            base
            + " --run --work-dir <disposable-work-dir> --gateway-url <canonical-gateway-url> --gateway-token-env <TOKEN_ENV_NAME>"
        ),
    }


def _prepare(
    *,
    config_path: str | Path,
    corpus_dir: str | Path,
    prior_document: str | Path,
    paired_path: str | Path,
    work_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    config_path_obj = Path(config_path)
    corpus_path = Path(corpus_dir)
    prior_path = Path(prior_document)
    paired_path_obj = Path(paired_path)
    report: dict[str, Any] = {
        "schema": PREFLIGHT_SCHEMA,
        "status": "blocked",
        "config_path": str(config_path_obj),
        "corpus_dir": str(corpus_path),
        "prior_document_path": str(prior_path),
        "paired_path": str(paired_path_obj),
        "boundary": {
            "kind": None,
            "site_history_complete": False,
            "historical_commissioning_unchanged": True,
            "explicitly_bounded_to_supplied_documents": True,
        },
        "execution_scope": None,
        "profile": None,
        "model_plan": None,
        "corpus": None,
        "prior_document": None,
        "paired": None,
        "assembly": None,
        "input_checks": [],
        "missing_inputs": [],
        "blockers": [],
        "provider_result": None,
        "commissioning": None,
        "assessment": None,
        "drafting": None,
        "api_contract": None,
        "review_inputs": {
            "pin_source": "operator_config",
            "pin": None,
            "required_points": [],
            "required_points_source": "not_derived",
            "claim_review_only": True,
        },
        "capture_corpus_binding": None,
        "gateway_dependencies": {
            "injected_at_execution": ["gateway_url", "gateway_token", "gateway_stream"],
            "credentials_read_in_preflight": False,
            "network_called": False,
            "live_calls_authorized": False,
            "token_env_used_by_live_command": None,
        },
        "readiness": {
            "config_valid": False,
            "disposable_scope_ok": False,
            "profile_source_hash_ok": False,
            "corpus_valid": False,
            "prior_document_valid": False,
            "paired_capture_valid": False,
            "commissioning_contract_ok": False,
            "review_inputs_ready": False,
            "budget_plan_ok": False,
            "paid_execution_allowed": False,
        },
        "isolation": {
            "offline_guard": True,
            "service_db_accessed": False,
            "service_files_accessed": False,
            "network_called": False,
            "model_called": False,
            "artifact_written": False,
            "published": False,
            "work_dir": str(work_dir) if work_dir is not None else None,
        },
        "outputs": {
            "article_generated": False,
            "artifact_written": False,
            "published": False,
            "model_calls": 0,
        },
        "proposed_commands": {},
        "missing_data": [],
    }
    if work_dir is not None:
        work_issue = dec7_replay.check_work_dir(work_dir)
        if work_issue is not None:
            report["blockers"].append(work_issue)

    with dec7_replay.offline_guard():
        try:
            raw_config = dec7_replay._read_json(config_path_obj)
        except Exception as exc:
            report["blockers"].append(
                _issue("invalid_config", "config", f"cannot read config JSON: {type(exc).__name__}", ("config",))
            )
            return report, None
        config, config_blockers = validate_config(raw_config, config_path_obj)
        if config_blockers or config is None:
            report["blockers"].extend(config_blockers)
            return report, None
        report["boundary"] = {
            "kind": config["boundary"].get("kind"),
            "site_history_complete": False,
            "historical_commissioning_unchanged": True,
            "explicitly_bounded_to_supplied_documents": True,
            "declared": copy.deepcopy(config["boundary"]),
        }
        report["execution_scope"] = copy.deepcopy(config["_scope"])
        report["profile"] = {
            "id": config["profile"]["id"],
            "revision": config["profile"]["revision"],
            "voice": config["profile"]["voice"],
            "source": config["profile"]["source"],
            "sha256": config["_profile_hash"],
        }
        report["model_plan"] = copy.deepcopy(config["_plan"])
        report["review_inputs"]["pin"] = copy.deepcopy(config["_plan"]["pin"])
        report["readiness"]["config_valid"] = True
        report["readiness"]["disposable_scope_ok"] = True
        report["readiness"]["profile_source_hash_ok"] = True
        report["readiness"]["budget_plan_ok"] = True
        report["proposed_commands"] = _preflight_commands(
            {
                "config": config_path_obj,
                "corpus": corpus_path,
                "prior_document": prior_path,
                "paired": paired_path_obj,
            }
        )

        descriptor = config["_descriptor"]
        scope = config["_scope"]
        corpus, corpus_blockers = validate_corpus(
            corpus_path,
            expected_manifest_sha256=config["corpus"]["expectedManifestSha256"],
            expected_cutoff_utc=config["corpus"].get("cutoffUtc"),
        )
        report["corpus"] = corpus
        if corpus_blockers:
            report["blockers"].extend(corpus_blockers)
        else:
            report["readiness"]["corpus_valid"] = True
        prior, prior_blockers = validate_prior_document(
            prior_path, config, corpus_dir=corpus_path
        )
        prior_body_text = prior.pop("body_text", "") if isinstance(prior, dict) else ""
        report["prior_document"] = prior
        if prior_blockers:
            report["blockers"].extend(prior_blockers)
        else:
            report["readiness"]["prior_document_valid"] = True

        report["input_checks"].append(
            {
                "name": "paired_capture",
                "file": str(paired_path_obj),
                "stage": "commissioning",
                "contract": "paired provider GET capture {legacy:{status,body}, companion:{status,body}}; derives all context locally from exact profile, capture clock, prior body and exercise config",
                "present": paired_path_obj.is_file(),
                "valid": False,
                "required": True,
            }
        )
        if not paired_path_obj.is_file():
            report["missing_inputs"].append(
                {
                    "name": "paired_capture",
                    "file": str(paired_path_obj),
                    "stage": "commissioning",
                    "contract": report["input_checks"][-1]["contract"],
                    "reason": "missing_file",
                }
            )
            report["missing_data"] = [
                {
                    "name": "paired_capture",
                    "file": str(paired_path_obj),
                    "reason": "missing_file",
                }
            ]
            return report, None
        try:
            paired = dec7_replay._read_json(paired_path_obj)
        except Exception as exc:
            report["blockers"].append(
                _issue("invalid_paired_capture", "paired", f"paired.json is not valid JSON: {type(exc).__name__}", ("paired",))
            )
            return report, None
        if not isinstance(paired, Mapping):
            report["blockers"].append(_issue("invalid_paired_capture", "paired", "paired.json must be an object"))
            return report, None
        report["paired"] = _paired_summary(paired)

        assembly, assembly_blockers = _assemble_from_paired(paired, config, prior or {})
        if assembly_blockers or assembly is None:
            report["blockers"].extend(assembly_blockers)
            return report, None
        report["assembly"] = {
            "tenant": assembly["tenant"],
            "site_id": assembly["site_id"],
            "run_id": assembly["run_id"],
            "assignment_id": assembly["assignment_id"],
            "question": assembly["question"],
            "topic_identity": assembly["topic_identity"],
            "target_id": assembly["target_id"],
            "target_revision": assembly["target_revision"],
            "capture_clock": assembly["capture_clock"],
            "capture_clock_source": assembly["capture_clock_source"],
            "context_expiry": assembly["context_expiry"],
            "profile": copy.deepcopy(assembly["profile"]),
            "companion_digest": assembly["companion_digest"],
            "assembled_lookup": copy.deepcopy(assembly["lookup"]),
        }

        binding, binding_blockers = validate_capture_corpus_binding(
            assembly["legacy_response"],
            assembly["companion_response"],
            corpus or {},
            config,
        )
        report["capture_corpus_binding"] = binding
        if binding_blockers:
            report["blockers"].extend(binding_blockers)
            return report, None

        if report["blockers"]:
            return report, None
        report["readiness"]["paired_capture_valid"] = True
        for entry in report["input_checks"]:
            if entry.get("name") == "paired_capture":
                entry["valid"] = True

        context = _resolve_assembly_context(assembly, report["blockers"])
        if context is None or report["blockers"]:
            return report, None

        from editorial import commissioning
        from editorial.models import Post, PostState
        from editorial.providers import reporting_packet
        from editorial.providers.research_commissioning import build_research_commissioning_input

        clock_dt = dec7_replay._parse_aware(assembly["capture_clock"])
        result = build_research_commissioning_input(
            assembly["legacy_response"],
            assembly["companion_response"],
            tenant=context.scope.tenant,
            site_id=context.scope.site,
            run_id=assembly["run_id"],
            profile_revision=context.profile_revision,
            profile_hash=context.profile_hash,
            assignment_id=context.assignment_id,
            purpose=context.purpose,
            topic_identity=context.topic_identity,
            profile_id=context.profile_id,
            context_expiry=context.context_expiry,
            as_of=clock_dt,
            expected_companion_digest=context.expected_companion_digest,
            expected_question=context.expected_question,
            change_led=context.change_led,
            coverage=context.coverage,
            coverage_snapshot_id=context.coverage_snapshot_id,
            explicit_target_canonical_id=context.explicit_target_canonical_id,
            explicit_target_revision=context.explicit_target_revision,
            manifest_id=context.manifest_id,
        )
        provider_summary = {
            "status": result.status,
            "reason": result.reason,
            "missing_refs": list(result.missing_refs),
            "terminal": result.terminal,
            "finding_ids": list(result.provenance.finding_ids) if result.provenance else [],
            "investigation_status": result.provenance.investigation_status if result.provenance else None,
            "legacy_status": result.provenance.legacy_status if result.provenance else None,
        }
        report["provider_result"] = provider_summary
        if result.status == "hold" and result.reason in {"needs_research", "legacy_failed"}:
            report["status"] = "held"
            report["readiness"]["commissioning_contract_ok"] = False
            return report, None
        if result.status == "skip":
            report["status"] = "no_draft"
            report["readiness"]["commissioning_contract_ok"] = True
            report["review_inputs"]["required_points_source"] = "not_needed_no_draft"
            report["assessment"] = {
                "disposition": "skip",
                "reason": result.reason,
                "terminal": True,
                "target": None,
                "source": "provider_adapter_skip",
            }
            report["drafting"] = {
                "required": False,
                "ready": False,
                "outcome": "no_draft",
                "target": None,
                "blockers": [],
            }
            return report, None
        if result.status != "consideration" or result.inputs is None:
            report["blockers"].append(
                _issue(
                    "commissioning_hold",
                    "commissioning",
                    f"provider adapter returned status={result.status!r} reason={result.reason!r}",
                    result.missing_refs,
                )
            )
            return report, None
        inputs = result.inputs
        findings = list(result.material.findings) if result.material else []
        if not findings:
            report["blockers"].append(
                _issue("commissioning_hold", "commissioning", "consideration returned no validated findings")
            )
            return report, None
        manifest_hash = inputs.manifest["hash"]
        brief_data = _build_brief_from_assembly(config, assembly, manifest_hash)
        brief, brief_issues = dec7_replay.validate_brief_data(brief_data, descriptor, scope)
        if brief_issues or brief is None:
            report["blockers"].extend(brief_issues)
            return report, None
        post = Post(id=context.assignment_id, tenant=brief.tenant, state=PostState.QUEUED, brief=brief)
        post_problem = commissioning.validate_commission_post(post)
        if post_problem is not None:
            report["blockers"].append(
                _issue("commission_post_refused", "commissioning", f"real commissioning validation refused the post: {post_problem[0]}", post_problem[1])
            )
        inputs_problem = commissioning.validate_commission_inputs(post, inputs)
        if inputs_problem is not None:
            report["blockers"].append(
                _issue("commission_inputs_refused", "commissioning", f"real commission input validation refused: {inputs_problem[0]}", inputs_problem[1])
            )
        if report["blockers"]:
            return report, None

        decision_fn, match_metadata = _bounded_document_set_decision(
            findings, prior_body_text, assembly["target_id"], assembly["target_revision"]
        )
        with _patched_bounded_decision(decision_fn):
            packet = reporting_packet.build_reporting_packet(
                inputs.manifest,
                expected=inputs.expected,
                request=inputs.request,
                provenance=inputs.provenance,
            )
        if packet.hold is not None:
            report["blockers"].append(
                _issue("reporting_packet_hold", "commissioning", f"real reporting packet held: {packet.hold.reason}", packet.hold.missing_refs)
            )
            return report, None
        decision = packet.decision
        if decision is None:
            report["blockers"].append(
                _issue("invalid_commission_decision", "commissioning", "packet returned no decision")
            )
            return report, None
        target = None
        if decision.disposition == "update_existing":
            target, target_problem = commissioning.resolve_commission_target(decision, inputs.request)
            if target_problem is not None:
                report["blockers"].append(
                    _issue("invalid_commission_target", "drafting", f"bounded prior document target unresolved: {target_problem}", ("decision.target",))
                )
                return report, None
        if commissioning.commission_target_conflict(post, inputs.request, decision, target):
            report["blockers"].append(
                _issue("target_conflict", "drafting", "brief target conflicts with bounded prior document decision target", ("brief.target",))
            )
            return report, None

        terminal = decision.disposition in {"skip", "needs_reporting"}
        required_points: list[dict[str, str]] = []
        if not terminal:
            derived_points, points_blockers = _required_points_from_findings(findings)
            if points_blockers or derived_points is None:
                report["blockers"].extend(points_blockers)
                return report, None
            required_points = derived_points
        assessment = {
            "disposition": decision.disposition,
            "reason": decision.reason,
            "missing_refs": list(decision.missing_refs),
            "target": (
                {"canonical_id": target["canonical_id"], "revision": target["revision"]}
                if target is not None
                else None
            ),
            "terminal": terminal,
            "decision_source": match_metadata["decision_source"],
            "prior_body_match": {
                "match_method": match_metadata["match_method"],
                "prior_body_chars": match_metadata["prior_body_chars"],
                "prior_document_body_text_sha256": (prior or {}).get("body_text_sha256"),
                "findings_checked": match_metadata["findings_checked"],
                "covered_finding_ids": match_metadata["covered_finding_ids"],
                "uncovered_finding_ids": match_metadata["uncovered_finding_ids"],
            },
            "coverage_boundary": {
                "kind": "supplied_prior_document_only",
                "site_history_complete": False,
                "coverage_snapshot_complete": False,
                "coverage_item_facts_count": 0,
                "coverage_keys_fabricated": 0,
                "owner_claims_added": 0,
            },
        }
        drafting = {
            "required": not terminal,
            "ready": (not terminal) and bool(required_points),
            "outcome": "no_draft" if terminal else "draft",
            "target": assessment["target"],
            "blockers": [],
        }
        report["commissioning"] = {
            "adapter_status": result.status,
            "adapter_reason": result.reason,
            "manifest_hash": manifest_hash,
            "packet_digest": packet.packet_digest,
            "source_count": len(packet.sources),
            "passage_count": len(packet.selected_passage_ids),
            "finding_count": len(findings),
            "brief": {
                "tenant": brief.tenant,
                "destination": brief.destination.model_dump(mode="json"),
                "locales": list(brief.locales),
                "voice": brief.voice,
                "deliverable": brief.deliverable,
                "target_mode": brief.target.mode,
                "manifest_hash": brief.evidence.manifest_hash,
                "metadata": copy.deepcopy(brief.metadata),
                "reference_article_metadata_in_brief": False,
            },
        }
        report["assessment"] = assessment
        report["drafting"] = drafting
        report["readiness"]["commissioning_contract_ok"] = True
        report["review_inputs"]["required_points"] = copy.deepcopy(required_points)
        report["review_inputs"]["required_points_source"] = (
            "derived_from_validated_findings" if required_points else "not_needed_no_draft"
        )
        report["readiness"]["review_inputs_ready"] = not terminal and bool(required_points)
        report["status"] = "no_draft" if terminal else "ready"

        probe = {
            "blockers": [],
            "summary": report["commissioning"],
            "context": context,
            "inputs": inputs,
            "packet": packet,
            "post": post,
            "assessment": assessment,
            "drafting": drafting,
        }
        prepared = {
            "config": config,
            "assembly": assembly,
            "probe": probe,
            "decision_fn": decision_fn,
            "prior_body_text": prior_body_text,
            "required_points": required_points,
            "findings": findings,
            "material": result.material,
            "report": report,
        }
        return report, prepared


def preflight(
    *,
    config_path: str | Path,
    corpus_dir: str | Path,
    prior_document: str | Path,
    paired_path: str | Path,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Offline preflight assembled only from paired.json + supplied inputs/config."""
    report, _prepared = _prepare(
        config_path=config_path,
        corpus_dir=corpus_dir,
        prior_document=prior_document,
        paired_path=paired_path,
        work_dir=work_dir,
    )
    return report


def build_gateway_transports(
    *,
    config: Mapping[str, Any],
    work_dir: str | Path,
    gateway_url: str,
    gateway_token: str,
    gateway_stream: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Construct the three real bounded single-use transports for a live run."""
    import httpx

    plan = config["_plan"]
    if gateway_stream is None:
        gateway_stream = httpx.stream
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    budget = ReplayAggregateBudget(approved_ceiling_units=plan["aggregate_ceiling_units"])
    counter_limit = plan["input_context_bound_tokens"]

    def trusted_counter(canonical: str) -> int:
        parsed = json.loads(canonical)
        if set(parsed) != {"system", "user", "payload", "model"}:
            raise ValueError("canonical request shape invalid")
        return counter_limit

    common = {
        "available_routes": plan["available_routes"],
        "gateway_url": gateway_url,
        "gateway_token": gateway_token,
        "gateway_stream": gateway_stream,
        "approved_rate_card": plan["approved_rate_card"],
        "approved_model_metadata": plan["approved_model_metadata"],
        "input_token_counter": trusted_counter,
        "max_output_tokens": plan["max_output_tokens"],
        "aggregate_budget": budget,
    }
    writer = dec7_replay.build_bounded_gateway_transport(
        run_record_path=work / "writer.jsonl",
        requested_model=plan["writer"]["model"],
        input_rate_units_per_token=plan["stages"]["writer"]["input_rate_units_per_token"],
        output_rate_units_per_token=plan["stages"]["writer"]["output_rate_units_per_token"],
        approved_ceiling_units=plan["stages"]["writer"]["ceiling_units"],
        budget_stage="writer",
        **common,
    )
    extraction = dec7_replay.build_bounded_gateway_transport(
        run_record_path=work / "extraction.jsonl",
        requested_model=plan["checker"]["model"],
        input_rate_units_per_token=plan["stages"]["extraction"]["input_rate_units_per_token"],
        output_rate_units_per_token=plan["stages"]["extraction"]["output_rate_units_per_token"],
        approved_ceiling_units=plan["stages"]["extraction"]["ceiling_units"],
        budget_stage="extraction",
        **common,
    )
    review = dec7_replay.build_bounded_gateway_transport(
        run_record_path=work / "review.jsonl",
        requested_model=plan["checker"]["model"],
        input_rate_units_per_token=plan["stages"]["review"]["input_rate_units_per_token"],
        output_rate_units_per_token=plan["stages"]["review"]["output_rate_units_per_token"],
        approved_ceiling_units=plan["stages"]["review"]["ceiling_units"],
        budget_stage="review",
        **common,
    )
    return {
        "budget": budget,
        "writer": writer,
        "extraction": extraction,
        "review": review,
        "approved_model_metadata": plan["approved_model_metadata"],
        "pin": plan["pin"],
    }


def run_prepared_draft(
    prepared: Mapping[str, Any],
    work_dir: str | Path,
    *,
    model_transport: Any = None,
    extraction_transport: Any = None,
    review_transport: Any = None,
    aggregate_budget: Any = None,
) -> dict[str, Any]:
    """Run the real Orchestrator under the bounded document-set decision."""
    probe = prepared["probe"]
    assessment = probe.get("assessment") or {}
    config = prepared["config"]
    with _patched_bounded_decision(prepared["decision_fn"]):
        if assessment.get("terminal") is True:
            return dec7_replay.run_isolated_commissioned_draft(
                probe,
                work_dir,
                model_transport=None,
                voice_source=config.get("_profile_path"),
            )
        if extraction_transport is not None and review_transport is not None:
            return dec7_replay.run_isolated_commissioned_draft(
                probe,
                work_dir,
                model_transport=model_transport,
                extraction_transport=extraction_transport,
                review_transport=review_transport,
                review_pin=config["_plan"]["pin"],
                required_points=prepared["required_points"],
                aggregate_budget=aggregate_budget,
                approved_model_metadata=config["_plan"]["approved_model_metadata"],
                voice_source=config.get("_profile_path"),
            )
        return dec7_replay.run_isolated_commissioned_draft(
            probe,
            work_dir,
            model_transport=model_transport,
            voice_source=config.get("_profile_path"),
        )


def _run_prepared_comparison(
    report: Mapping[str, Any],
    prepared: Mapping[str, Any] | None,
    *,
    work_dir: str | Path,
    gateway_url: str,
    gateway_token: str,
    gateway_stream: Callable[..., Any] | None = None,
    include_review: bool = True,
) -> dict[str, Any]:
    if report["status"] == "blocked":
        raise HarnessBlocked("preflight blocked; run dry preflight and supply the missing inputs")
    if report["status"] == "held":
        return {
            "schema": RUN_SCHEMA,
            "status": "held",
            "provider_result": report["provider_result"],
            "boundary": report["boundary"],
            "model_plan": report["model_plan"],
            "outputs": copy.deepcopy(report["outputs"]),
        }
    result: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "boundary": report["boundary"],
        "model_plan": report["model_plan"],
        "assessment": report["assessment"],
        "drafting": report["drafting"],
        "review_inputs": {
            "required_points": copy.deepcopy(report["review_inputs"]["required_points"]),
            "required_points_source": report["review_inputs"]["required_points_source"],
            "claim_review_only": True,
        },
        "published": False,
    }
    if report["status"] == "no_draft" and prepared is None:
        result["status"] = "no_draft"
        result["model_calls"] = 0
        result["result"] = None
        return result
    if prepared is None:
        raise HarnessBlocked("prepared comparison state unavailable")
    if report["status"] == "no_draft":
        result["status"] = "no_draft"
        result["model_calls"] = 0
        result["result"] = run_prepared_draft(prepared, work_dir, model_transport=None)
        return result
    if include_review:
        transports = build_gateway_transports(
            config=prepared["config"],
            work_dir=work_dir,
            gateway_url=gateway_url,
            gateway_token=gateway_token,
            gateway_stream=gateway_stream,
        )
        draft = run_prepared_draft(
            prepared,
            work_dir,
            model_transport=transports["writer"],
            extraction_transport=transports["extraction"],
            review_transport=transports["review"],
            aggregate_budget=transports["budget"],
        )
    else:
        raise HarnessBlocked("live writer-only run is not enabled; inject transports in an offline test")
    result["status"] = "held_pending_review"
    result["model_calls"] = draft.get("model_calls", 0)
    result["result"] = draft
    return result


def run_document_set_comparison(
    *,
    config_path: str | Path,
    corpus_dir: str | Path,
    prior_document: str | Path,
    paired_path: str | Path,
    work_dir: str | Path,
    gateway_url: str,
    gateway_token: str,
    gateway_stream: Callable[..., Any] | None = None,
    include_review: bool = True,
) -> dict[str, Any]:
    """Run the isolated replay after a clean preflight."""
    report, prepared = _prepare(
        config_path=config_path,
        corpus_dir=corpus_dir,
        prior_document=prior_document,
        paired_path=paired_path,
        work_dir=work_dir,
    )
    return _run_prepared_comparison(
        report,
        prepared,
        work_dir=work_dir,
        gateway_url=gateway_url,
        gateway_token=gateway_token,
        gateway_stream=gateway_stream,
        include_review=include_review,
    )
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Offline preflight (default) or host-injected isolated replay for a "
            "bounded supplied-document comparison, assembled from paired.json. "
            "No case data or model defaults."
        )
    )
    parser.add_argument("--config", required=True, help="exercise configuration JSON")
    parser.add_argument("--corpus", required=True, help="supplied corpus directory containing manifest.json")
    parser.add_argument("--prior-document", required=True, help="supplied prior coverage HTML document")
    parser.add_argument("--paired", required=True, help="provider GET capture pair JSON")
    parser.add_argument("--work-dir", default=None, help="disposable work directory (checked against service paths)")
    parser.add_argument("--run", action="store_true", help="execute isolated replay (requires host gateway deps)")
    parser.add_argument("--gateway-url", default=None, help="canonical host-supplied gateway URL (run only)")
    parser.add_argument(
        "--gateway-token-env",
        default=None,
        help="name of host environment variable containing gateway token (run only; never printed)",
    )
    args = parser.parse_args(argv)
    if not args.run:
        report = preflight(
            config_path=args.config,
            corpus_dir=args.corpus,
            prior_document=args.prior_document,
            paired_path=args.paired,
            work_dir=args.work_dir,
        )
        report["gateway_dependencies"]["token_env_used_by_live_command"] = args.gateway_token_env
        if args.gateway_token_env:
            report["proposed_commands"]["live_run_template"] = (
                report["proposed_commands"]["live_run_template"].rsplit(
                    "--gateway-token-env", 1
                )[0]
                + f"--gateway-token-env {shlex.quote(args.gateway_token_env)}"
            )
        print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=False))
        return 0 if report["status"] in {"ready", "no_draft", "held"} else 2
    report, prepared = _prepare(
        config_path=args.config,
        corpus_dir=args.corpus,
        prior_document=args.prior_document,
        paired_path=args.paired,
        work_dir=args.work_dir,
    )
    if report["status"] in {"blocked", "held"} or prepared is None:
        try:
            result = _run_prepared_comparison(
                report,
                prepared,
                work_dir=args.work_dir or "",
                gateway_url="",
                gateway_token="",
            )
        except HarnessBlocked as exc:
            print(json.dumps({"schema": RUN_SCHEMA, "status": "blocked", "reason": str(exc)}))
            return 2
        print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=False))
        return 0 if result["status"] in {"held", "no_draft"} else 2
    if not args.work_dir:
        print(json.dumps({"schema": RUN_SCHEMA, "status": "blocked", "reason": "work_dir_required"}))
        return 2
    if not args.gateway_url or not args.gateway_token_env:
        print(
            json.dumps(
                {
                    "schema": RUN_SCHEMA,
                    "status": "blocked",
                    "reason": "gateway_dependencies_required",
                    "required": ["gateway_url", "gateway_token_env"],
                }
            )
        )
        return 2
    token = os.environ.get(args.gateway_token_env, "")
    if not token:
        print(
            json.dumps(
                {
                    "schema": RUN_SCHEMA,
                    "status": "blocked",
                    "reason": "gateway_token_env_missing_or_empty",
                    "token_env": args.gateway_token_env,
                }
            )
        )
        return 2
    try:
        result = _run_prepared_comparison(
            report,
            prepared,
            work_dir=args.work_dir,
            gateway_url=args.gateway_url,
            gateway_token=token,
        )
    except HarnessBlocked as exc:
        print(json.dumps({"schema": RUN_SCHEMA, "status": "blocked", "reason": str(exc)}))
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
