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
Opt-in isolated evaluation may perform one bounded checker call through
``editorial.providers.document_set_coverage`` using the existing bounded
checker rate/transport; no assessment is made unless explicitly invoked. A
live run is a separate explicit operation supplied by the host with a canonical
gateway URL, a token resolved by the host, and a streaming callable.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
from dataclasses import replace
import html as html_lib
import json
import os
import re
import shlex
import sys
import unicodedata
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
        ("document_set_coverage", checker),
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

    reader = raw.get("reader")
    if reader is not None:
        if not isinstance(reader, Mapping):
            blockers.append(
                _issue("invalid_config", "config", "reader must be an object when present", ("reader",))
            )
        else:
            allowed_reader = {"who", "place", "decision"}
            if set(reader) - allowed_reader:
                blockers.append(
                    _issue(
                        "invalid_config",
                        "config",
                        "reader accepts only who, place and decision",
                        ("reader",),
                    )
                )
            for key in ("who", "place", "decision"):
                if key in reader and not isinstance(reader[key], str):
                    blockers.append(
                        _issue(
                            "invalid_config",
                            "config",
                            f"reader.{key} must be a string",
                            (f"reader.{key}",),
                        )
                    )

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
    reconstructed_conf = raw.get("reconstructedPublicDocuments")
    if reconstructed_conf is not None:
        if not isinstance(reconstructed_conf, Mapping):
            blockers.append(
                _issue(
                    "invalid_config",
                    "config",
                    "reconstructedPublicDocuments must be an object when present",
                    ("reconstructedPublicDocuments",),
                )
            )
        else:
            if set(reconstructed_conf) != {"path", "expectedSha256"}:
                blockers.append(
                    _issue(
                        "invalid_config",
                        "config",
                        "reconstructedPublicDocuments must have exactly path and expectedSha256",
                        ("reconstructedPublicDocuments",),
                    )
                )
            if not isinstance(reconstructed_conf.get("path"), str) or not reconstructed_conf["path"].strip():
                blockers.append(
                    _issue(
                        "invalid_config",
                        "config",
                        "reconstructedPublicDocuments.path is required",
                        ("reconstructedPublicDocuments.path",),
                    )
                )
            if _normalize_sha256(reconstructed_conf.get("expectedSha256")) is None:
                blockers.append(
                    _issue(
                        "invalid_config",
                        "config",
                        "reconstructedPublicDocuments.expectedSha256 must be a 64-hex SHA-256",
                        ("reconstructedPublicDocuments.expectedSha256",),
                    )
                )
    provider_evidence_conf = raw.get("providerEvidence")
    if provider_evidence_conf is not None:
        if not isinstance(provider_evidence_conf, Mapping):
            blockers.append(
                _issue(
                    "invalid_config",
                    "config",
                    "providerEvidence must be an object when present",
                    ("providerEvidence",),
                )
            )
        else:
            allowed = {
                "attachmentPath",
                "expectedAttachmentSha256",
                "attestationsPath",
                "expectedAttestationsSha256",
            }
            required = {"attachmentPath", "expectedAttachmentSha256"}
            actual = set(provider_evidence_conf)
            if not required.issubset(actual) or not actual.issubset(allowed):
                blockers.append(
                    _issue(
                        "invalid_config",
                        "config",
                        "providerEvidence must carry attachmentPath and expectedAttachmentSha256, optionally paired attestationsPath and expectedAttestationsSha256",
                        ("providerEvidence",),
                    )
                )
            if not isinstance(provider_evidence_conf.get("attachmentPath"), str) or not provider_evidence_conf["attachmentPath"].strip():
                blockers.append(
                    _issue(
                        "invalid_config",
                        "config",
                        "providerEvidence.attachmentPath is required",
                        ("providerEvidence.attachmentPath",),
                    )
                )
            if _normalize_sha256(provider_evidence_conf.get("expectedAttachmentSha256")) is None:
                blockers.append(
                    _issue(
                        "invalid_config",
                        "config",
                        "providerEvidence.expectedAttachmentSha256 must be a 64-hex SHA-256",
                        ("providerEvidence.expectedAttachmentSha256",),
                    )
                )
            has_att_path = provider_evidence_conf.get("attestationsPath") is not None
            has_att_pin = provider_evidence_conf.get("expectedAttestationsSha256") is not None
            if has_att_path != has_att_pin:
                blockers.append(
                    _issue(
                        "invalid_config",
                        "config",
                        "providerEvidence.attestationsPath and expectedAttestationsSha256 must be supplied together",
                        ("providerEvidence.attestationsPath", "providerEvidence.expectedAttestationsSha256"),
                    )
                )
            if has_att_path and (
                not isinstance(provider_evidence_conf.get("attestationsPath"), str)
                or not provider_evidence_conf["attestationsPath"].strip()
            ):
                blockers.append(
                    _issue(
                        "invalid_config",
                        "config",
                        "providerEvidence.attestationsPath is invalid",
                        ("providerEvidence.attestationsPath",),
                    )
                )
            if has_att_pin and _normalize_sha256(provider_evidence_conf.get("expectedAttestationsSha256")) is None:
                blockers.append(
                    _issue(
                        "invalid_config",
                        "config",
                        "providerEvidence.expectedAttestationsSha256 must be a 64-hex SHA-256",
                        ("providerEvidence.expectedAttestationsSha256",),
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
    reconstructed_documents_path: str | Path | None = None,
    expected_reconstructed_documents_sha256: Any = None,
    allow_reconstructed_public_documents: bool = False,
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
        "comparison_mode": "strict_historical",
        "checks": {"manifest": False, "checksums": False, "sources": False},
        "usable_ids": [],
        "excluded_ids": [],
        "strict_usable_ids": [],
        "strict_excluded_ids": [],
        "reconstructed_documents": None,
        "sources": {},
        "limitations": None,
    }
    reconstructed_args = (
        reconstructed_documents_path is not None
        or expected_reconstructed_documents_sha256 is not None
        or allow_reconstructed_public_documents
    )
    if reconstructed_args:
        if not allow_reconstructed_public_documents:
            blockers.append(
                _issue(
                    "reconstructed_mode_required",
                    "corpus",
                    "reconstructed public documents are supported only in explicit pinned expanded comparison mode",
                    ("corpus.reconstructed",),
                )
            )
        if (
            reconstructed_documents_path is None
            or expected_reconstructed_documents_sha256 is None
        ):
            blockers.append(
                _issue(
                    "reconstructed_documents_pin_missing",
                    "corpus",
                    "reconstructed public documents path and independent SHA-256 pin must be supplied together",
                    ("corpus.reconstructed",),
                )
            )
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
    excluded_records: list[dict[str, Any]] = []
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
            fetch = source.get("fetch") if isinstance(source.get("fetch"), Mapping) else {}
            meta = source.get("source_metadata") if isinstance(source.get("source_metadata"), Mapping) else {}
            temporal = source.get("temporal_check") if isinstance(source.get("temporal_check"), Mapping) else {}
            excluded_records.append(
                {
                    "id": sid,
                    "url": source.get("cited_url"),
                    "reason": source.get("exclusion_reason"),
                    "http_status": fetch.get("http_status"),
                    "published_at_utc": meta.get("published_at_utc"),
                    "modified_at_utc": meta.get("modified_at_utc"),
                    "temporal_status": temporal.get("status"),
                }
            )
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
    strict_usable_ids = list(usable_ids)
    strict_excluded_ids = list(excluded_ids)
    strict_excluded_records = list(excluded_records)
    strict_excluded_source_urls = [
        source.get("cited_url")
        for source in sources
        if isinstance(source, Mapping) and source.get("usable") is False and isinstance(source.get("cited_url"), str)
    ]
    reconstructed_summary: dict[str, Any] | None = None
    effective_usable_ids = list(strict_usable_ids)
    effective_excluded_ids = list(strict_excluded_ids)
    effective_excluded_records = list(strict_excluded_records)
    effective_excluded_source_urls = list(strict_excluded_source_urls)
    if (
        allow_reconstructed_public_documents
        and reconstructed_documents_path is not None
        and expected_reconstructed_documents_sha256 is not None
        and not blockers
    ):
        from editorial.providers.provider_evidence import (
            ProviderEvidenceError,
            load_provider_evidence_corpus,
        )

        try:
            expanded_corpus = load_provider_evidence_corpus(
                path,
                expected_manifest_sha256=expected_manifest_sha256,
                reconstructed_documents_path=reconstructed_documents_path,
                expected_reconstructed_documents_sha256="sha256:"
                + str(_normalize_sha256(expected_reconstructed_documents_sha256)),
                allow_reconstructed_public_documents=True,
            )
        except ProviderEvidenceError as exc:
            blockers.append(
                _issue(
                    "reconstructed_public_documents_invalid",
                    "corpus",
                    f"pinned reconstructed public documents were refused: {exc.code}",
                    exc.refs,
                )
            )
            expanded_corpus = None
        if expanded_corpus is not None:
            proofs = list(expanded_corpus.reconstructed_documents)
            extra_ids = [proof.document_id for proof in proofs]
            extra_set = set(extra_ids)
            extra_urls: set[str] = set()
            source_by_id = {
                str(entry.get("id")): entry
                for entry in sources
                if isinstance(entry, Mapping)
            }
            for proof in proofs:
                entry = source_by_id.get(proof.document_id)
                if not isinstance(entry, Mapping):
                    blockers.append(
                        _issue(
                            "reconstructed_public_documents_invalid",
                            "corpus",
                            f"reconstructed document {proof.document_id} is absent from the strict manifest",
                        )
                    )
                    continue
                fetch = entry.get("fetch") if isinstance(entry.get("fetch"), Mapping) else {}
                meta = entry.get("source_metadata") if isinstance(entry.get("source_metadata"), Mapping) else {}
                extracted_entry = (
                    entry.get("extracted_body")
                    if isinstance(entry.get("extracted_body"), Mapping)
                    else {}
                )
                raw_rel = fetch.get("raw_path")
                ext_rel = extracted_entry.get("path")
                if not isinstance(raw_rel, str) or not isinstance(ext_rel, str):
                    blockers.append(
                        _issue(
                            "reconstructed_public_documents_invalid",
                            "corpus",
                            f"reconstructed document {proof.document_id} lacks raw/extracted paths",
                        )
                    )
                    continue
                raw_abs = (path / raw_rel).resolve()
                ext_abs = (path / ext_rel).resolve()
                try:
                    ext_text = ext_abs.read_text(encoding="utf-8")
                except OSError:
                    blockers.append(
                        _issue(
                            "reconstructed_public_documents_invalid",
                            "corpus",
                            f"reconstructed document {proof.document_id} extracted text unreadable",
                        )
                    )
                    continue
                urls = {
                    _normalize_url(value)
                    for value in (
                        entry.get("cited_url"),
                        fetch.get("final_url"),
                        meta.get("canonical_url"),
                    )
                    if isinstance(value, str) and value.strip()
                }
                extra_urls.update(urls)
                docs[proof.document_id] = {
                    "id": proof.document_id,
                    "urls": sorted(urls),
                    "raw_sha256": _normalize_sha256(fetch.get("raw_sha256")),
                    "extracted_sha256": _normalize_sha256(
                        extracted_entry.get("sha256")
                    ),
                    "raw_path": str(raw_abs),
                    "extracted_path": str(ext_abs),
                    "extracted_text": ext_text,
                    "published_at_utc": meta.get("published_at_utc"),
                    "modified_at_utc": meta.get("modified_at_utc"),
                    "fetched_at_utc": fetch.get("fetched_at_utc"),
                    "reconstructed": True,
                    "strict_usable": False,
                    "strict_exclusion_reason": proof.strict_exclusion_reason,
                    "comparison_mode": "expanded_reconstructed_public_documents",
                    "publication_recorded_at_utc": proof.publication_recorded_at_utc,
                    "publication_before_cutoff": True,
                    "retrieval_actual_at_utc": proof.retrieval_actual_at_utc,
                    "retrieval_http_status": proof.retrieval_http_status,
                    "revision_status": proof.revision_status,
                    "revision_modified_at_utc": proof.revision_modified_at_utc,
                    "revision_label": proof.revision_label,
                    "extracted_body_sha256": proof.extracted_body_sha256,
                    "saved_bytes_sha256": proof.saved_bytes_sha256,
                }
                effective_usable_ids.append(proof.document_id)
                effective_excluded_ids = [
                    value for value in effective_excluded_ids if value != proof.document_id
                ]
                effective_excluded_records = [
                    record
                    for record in effective_excluded_records
                    if record.get("id") != proof.document_id
                ]
                effective_excluded_source_urls = [
                    value
                    for value in effective_excluded_source_urls
                    if not (
                        isinstance(value, str)
                        and _normalize_url(value) in extra_urls
                    )
                ]
            reconstructed_summary = {
                "mode": "expanded_reconstructed_public_documents",
                "explicitOptInRequired": True,
                "file_sha256": expanded_corpus.reconstructed_public_documents_sha256,
                "strict_manifest_sha256": "sha256:" + manifest_sha,
                "strict_historical_gate_unchanged": True,
                "strict_usable_ids": strict_usable_ids,
                "strict_excluded_ids": strict_excluded_ids,
                "documents": [
                    {
                        "document_id": proof.document_id,
                        "url": proof.url,
                        "strict_exclusion_reason": proof.strict_exclusion_reason,
                        "publication_recorded_at_utc": proof.publication_recorded_at_utc,
                        "publication_before_cutoff": True,
                        "retrieval_actual_at_utc": proof.retrieval_actual_at_utc,
                        "retrieval_http_status": proof.retrieval_http_status,
                        "revision_status": proof.revision_status,
                        "revision_modified_at_utc": proof.revision_modified_at_utc,
                        "revision_unknown_labeled": True,
                        "revision_label": proof.revision_label,
                        "extracted_body_sha256": proof.extracted_body_sha256,
                        "saved_bytes_sha256": proof.saved_bytes_sha256,
                        "eligible_only_in_expanded_comparison": True,
                    }
                    for proof in proofs
                ],
                "limitations": [
                    "These extra documents are included only in the explicit pinned expanded comparison mode; strict historical mode keeps them excluded.",
                    "Unknown revision/modification metadata is preserved and labeled unknown; no modification timestamp is invented.",
                    "No authority, trust, independence or approval assertion is created.",
                ],
            }
            summary["comparison_mode"] = "expanded_reconstructed_public_documents"
            summary["reconstructed_documents"] = reconstructed_summary
    summary["strict_usable_ids"] = strict_usable_ids
    summary["strict_excluded_ids"] = strict_excluded_ids
    summary["usable_ids"] = effective_usable_ids
    summary["excluded_ids"] = effective_excluded_ids
    summary["sources"] = docs
    summary["excluded_sources"] = effective_excluded_records
    summary["excluded_source_urls"] = effective_excluded_source_urls
    reason_counts: dict[str, int] = {}
    for record in effective_excluded_records:
        reason = str(record.get("reason") or "unspecified")
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    exclusion_lines = [
        f"{count} document(s) excluded for {reason}: "
        + ", ".join(
            sorted(
                str(record["id"])
                for record in effective_excluded_records
                if str(record.get("reason") or "unspecified") == reason
            )
        )
        for reason, count in sorted(reason_counts.items())
    ]
    reconstructed_lines = []
    if reconstructed_summary is not None:
        reconstructed_lines = [
            f"{len(reconstructed_summary['documents'])} reconstructed public document(s) included only in explicit pinned expanded comparison mode: "
            + ", ".join(
                f"{row['document_id']} (strict exclusion {row['strict_exclusion_reason']}; revision {row['revision_status']})"
                for row in reconstructed_summary["documents"]
            ),
            "Strict historical mode still excludes unknown revisions and is unchanged.",
            "Reconstructed extra-document eligibility is verified only from the separately pinned reconstructed-public-documents.json alongside the pinned manifest.",
        ]
    notes = [
        f"{len(effective_usable_ids)} usable supplied documents out of {len(sources)} selected URLs; "
        "the supplied corpus is not complete site history.",
        *exclusion_lines,
        *reconstructed_lines,
        "Comparison is bounded to the supplied usable documents and the supplied prior document; "
        "the prior document is outside the evidence corpus and is not evidence.",
        "Retrieved copies preserve their actual fetch times; supplied citations are not credited as discovery.",
    ]
    exclusion_details = []
    for record in effective_excluded_records:
        detail = {
            "id": record["id"],
            "url": record["url"],
            "reason": record["reason"],
            "http_status": record["http_status"],
        }
        if record.get("published_at_utc") is not None:
            detail["published_at_utc"] = record["published_at_utc"]
        if record.get("modified_at_utc") is not None:
            detail["modified_at_utc"] = record["modified_at_utc"]
        if record.get("temporal_status") is not None:
            detail["temporal_status"] = record["temporal_status"]
        exclusion_details.append(detail)
    summary["limitations"] = {
        "selected_url_count": len(sources),
        "usable_document_count": len(effective_usable_ids),
        "strict_usable_document_count": len(strict_usable_ids),
        "reconstructed_document_count": (
            len(reconstructed_summary["documents"]) if reconstructed_summary else 0
        ),
        "excluded_document_count": len(effective_excluded_ids),
        "strict_excluded_document_count": len(strict_excluded_ids),
        "exclusion_reason_counts": reason_counts,
        "excluded_documents": exclusion_details,
        "reconstructed_public_documents": copy.deepcopy(reconstructed_summary),
        "site_history_complete": False,
        "corpus_exhaustive": False,
        "prior_document_outside_corpus": True,
        "citations_not_credited_as_discovery": True,
        "notes": notes,
    }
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
    from editorial.providers.search_demand import (
        match_search_demand,
        parse_search_demand,
    )

    parsed_search_demand = parse_search_demand(companion_body.get("searchDemand"))
    search_assignment_terms = [question]
    if isinstance(scope_meta, Mapping):
        for key in ("market", "geography"):
            value = scope_meta.get(key)
            if isinstance(value, str) and value.strip():
                search_assignment_terms.append(value.strip())
    if isinstance(query, Mapping):
        topics = query.get("topics")
        if isinstance(topics, list):
            search_assignment_terms.extend(
                str(item) for item in topics if isinstance(item, str) and item.strip()
            )
    matched_search = match_search_demand(
        parsed_search_demand,
        target_urls=[canonical_url] if isinstance(canonical_url, str) else [],
        assignment_terms=search_assignment_terms,
    )
    search_queries: list[str] = []
    for opportunity in matched_search.matched:
        for query_text in opportunity.query_terms():
            if query_text not in search_queries:
                search_queries.append(query_text)
    search_context = {
        "status": parsed_search_demand.status,
        "source": parsed_search_demand.source,
        "projectId": parsed_search_demand.project_id,
        "siteId": parsed_search_demand.site_id,
        "readAt": parsed_search_demand.read_at,
        "reason": parsed_search_demand.reason,
        "truncated": parsed_search_demand.truncated,
        "opportunity_count": len(parsed_search_demand.opportunities),
        "matched_opportunity_ids": matched_search.opportunity_ids,
        "informing_opportunity_ids": matched_search.opportunity_ids,
        "match_reasons": dict(matched_search.reasons),
        "search_queries": search_queries,
        "matched_opportunities": [
            opportunity.to_dict() for opportunity in matched_search.matched
        ],
        **(
            {"problem": parsed_search_demand.problem}
            if parsed_search_demand.problem
            else {}
        ),
        "consumed_fields": [
            "status",
            "source",
            "projectId",
            "siteId",
            "readAt",
            "reason",
            "truncated",
            "opportunities[].id",
            "opportunities[].title",
            "opportunities[].summary",
            "opportunities[].type",
            "opportunities[].status",
            "opportunities[].pageUrl",
            "opportunities[].newPage",
            "opportunities[].action",
            "opportunities[].successMeasure",
            "opportunities[].decisionReady",
            "opportunities[].queries",
            "opportunities[].evidence",
        ],
    }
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
        "search_demand": parsed_search_demand,
        "search_context": search_context,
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
        "reader": copy.deepcopy(dict(config.get("reader") or {})),
        "voice": profile["voice"],
        "evidence": {"manifest_hash": manifest_hash, "min_sources": 1},
        "target": {"mode": "auto"},
        "policy": policy,
        "metadata": {
            "topic_identity": assembly["topic_identity"],
            "prior_page_url": str(
                config.get("priorDocument", {}).get("canonicalUrl") or ""
            ),
        },
        "idempotency_key": f"document-set-{assembly['run_id']}",
    }


def _required_points_from_findings(
    findings: Sequence[Any],
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]]]:
    from editorial.providers import claim_review

    points: list[dict[str, Any]] = []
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
        point: dict[str, Any] = {"id": point_id, "description": statement}
        if getattr(finding, "attribution_required", False) is True:
            point["attribution_required"] = True
            point["attribution"] = str(
                getattr(finding, "attribution", "") or ""
            ).strip()
        points.append(point)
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


def _record_decision(
    *,
    report: dict[str, Any],
    config: Mapping[str, Any],
    assembly: Mapping[str, Any],
    prior: Mapping[str, Any] | None,
    context: Any,
    inputs: Any,
    findings: Sequence[Any],
    post: Any,
    brief: Any,
    packet: Any,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Apply one genuine reporting-packet decision to the report/probe."""
    from editorial import commissioning

    if packet.hold is not None:
        report["blockers"].append(
            _issue(
                "reporting_packet_hold",
                "commissioning",
                f"real reporting packet held: {packet.hold.reason}",
                packet.hold.missing_refs,
            )
        )
        return None
    decision = packet.decision
    if decision is None:
        report["blockers"].append(
            _issue("invalid_commission_decision", "commissioning", "packet returned no decision")
        )
        return None
    target = None
    if decision.disposition == "update_existing":
        target, target_problem = commissioning.resolve_commission_target(
            decision, inputs.request
        )
        if target_problem is not None:
            report["blockers"].append(
                _issue(
                    "invalid_commission_target",
                    "drafting",
                    f"commissioned target unresolved: {target_problem}",
                    ("decision.target",),
                )
            )
            return None
    if commissioning.commission_target_conflict(post, inputs.request, decision, target):
        report["blockers"].append(
            _issue(
                "target_conflict",
                "drafting",
                "brief target conflicts with commission decision target",
                ("brief.target",),
            )
        )
        return None

    terminal = decision.disposition in {"skip", "needs_reporting"}
    required_points: list[dict[str, str]] = []
    if not terminal:
        derived_points, points_blockers = _required_points_from_findings(findings)
        if points_blockers or derived_points is None:
            report["blockers"].extend(points_blockers)
            return None
        required_points = derived_points
    request_coverage = inputs.request.coverage
    coverage_item_facts_count = (
        sum(len(item.facts) for item in request_coverage.items)
        if request_coverage is not None
        else 0
    )
    required_fact_keys = [fact.key for fact in inputs.request.required_facts]
    document_set_bound = bool(
        request_coverage is not None
        and getattr(request_coverage, "document_set_assessment", None) is not None
    )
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
        "decision_source": "editorial.providers.commission.decide_commission",
        "decision_override": False,
        "coverage_boundary": {
            "kind": "supplied_document_set_only",
            "site_history_complete": False,
            "coverage_snapshot_complete": bool(
                request_coverage is not None and request_coverage.complete
            ),
            "coverage_snapshot_id": (
                request_coverage.snapshot_id if request_coverage is not None else None
            ),
            "document_set_assessment_bound": document_set_bound,
            "coverage_basis": (
                "explicit_scoped_document_set_assessment"
                if document_set_bound
                else "none"
            ),
            "coverage_item_facts_count": coverage_item_facts_count,
            "prior_document_body_text_sha256": (prior or {}).get("body_text_sha256"),
            "prior_document_body_chars": (prior or {}).get("body_chars"),
            "prior_body_text_used_by_decision": False,
            "coverage_keys_fabricated": 0,
            "owner_claims_added": 0,
        },
        "minimum_real_decision_input": {
            "decision_engine": "editorial.providers.commission.decide_commission",
            "coverage_required": {
                "complete": True,
                "scope": {
                    "tenant": inputs.request.scope.tenant,
                    "site": inputs.request.scope.site,
                },
                "snapshot_id": inputs.request.coverage_snapshot_id,
                "revision": "<non-empty supplied coverage snapshot revision>",
                "items": [
                    {
                        "canonical_id": assembly["target_id"],
                        "revision": assembly["target_revision"],
                        "topic_identity": inputs.request.topic_identity,
                        "facts": [
                            {
                                "key": key,
                                "value": "<exact canonical value evidenced in the supplied document set>",
                                "scope": "",
                                "qualification": "",
                            }
                            for key in required_fact_keys
                        ],
                    }
                ],
            },
            "document_set_assessment_option": {
                "requires": [
                    "explicit supplied_document_set scope matching tenant/site/topic",
                    "exact input digest over all required findings and prior document bodies",
                    "exhaustive verified checker judgment for every finding x prior document",
                    "exact verified prior excerpts for covered/conflicting judgments",
                    "actionable_difference for materially_new judgments",
                ],
                "uncertain_or_conflicting_result": "needs_reporting",
            },
            "required_fact_keys": required_fact_keys,
            "required_fact_ownership": sorted(
                {fact.ownership for fact in inputs.request.required_facts}
            ),
            "decision_effects": {
                "target_facts_match_required_values": "skip",
                "target_facts_missing_or_differ": "update_existing",
                "no_coverage_item_with_topic_identity": "new",
            },
            "observations_source": (
                "already supplied by the validated capture manifest; each required "
                "external fact needs fresh primary observations with matching fact "
                "scope and identical canonical value from at least two distinct "
                "provenance roots, unless the required fact pins a matching "
                "controlling authority"
            ),
            "not_supplied_by_harness": [
                "coverage.complete=true",
                "unverified coverage facts",
                "semantic extraction or paraphrase matching outside the bounded assessment",
            ],
        },
    }
    drafting = {
        "required": not terminal,
        "ready": (not terminal) and bool(required_points),
        "outcome": "no_draft" if terminal else "draft",
        "target": assessment["target"],
        "blockers": [],
    }
    excluded_findings = copy.deepcopy(report.get("excluded_findings") or [])
    assessment["excluded_findings"] = copy.deepcopy(excluded_findings)
    report["commissioning"] = {
        "adapter_status": "consideration",
        "adapter_reason": "",
        "manifest_hash": inputs.manifest["hash"],
        "packet_digest": packet.packet_digest,
        "source_count": len(packet.sources),
        "passage_count": len(packet.selected_passage_ids),
        "finding_count": len(findings),
        "excluded_findings": copy.deepcopy(excluded_findings),
        "brief": {
            "tenant": brief.tenant,
            "destination": brief.destination.model_dump(mode="json"),
            "locales": list(brief.locales),
            "voice": brief.voice,
            "deliverable": brief.deliverable,
            "reader": brief.reader.model_dump(mode="json"),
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
        "required_points": required_points,
        "findings": findings,
        "excluded_findings": copy.deepcopy(excluded_findings),
        "material": None,
        "report": report,
    }
    return prepared


def _config_relative_input(config_path: Path, value: Any) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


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
        "limitations": None,
        "reconstructed_public_documents": None,
        "provider_evidence": {"configured": False},
        "prior_document": None,
        "paired": None,
        "assembly": None,
        "input_checks": [],
        "missing_inputs": [],
        "blockers": [],
        "provider_result": None,
        "excluded_findings": [],
        "search_demand": None,
        "plan_request": None,
        "commissioning": None,
        "assessment": None,
        "drafting": None,
        "document_set_coverage_assessment": None,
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
        reconstructed_conf = config.get("reconstructedPublicDocuments")
        allow_reconstructed = isinstance(reconstructed_conf, Mapping)
        reconstructed_path: Path | None = None
        reconstructed_pin: str | None = None
        if allow_reconstructed:
            reconstructed_path = _config_relative_input(
                config_path_obj, reconstructed_conf["path"]
            )
            reconstructed_pin = "sha256:" + str(
                _normalize_sha256(reconstructed_conf["expectedSha256"])
            )
        corpus, corpus_blockers = validate_corpus(
            corpus_path,
            expected_manifest_sha256=config["corpus"]["expectedManifestSha256"],
            expected_cutoff_utc=config["corpus"].get("cutoffUtc"),
            reconstructed_documents_path=reconstructed_path,
            expected_reconstructed_documents_sha256=reconstructed_pin,
            allow_reconstructed_public_documents=allow_reconstructed,
        )
        report["corpus"] = corpus
        if isinstance(corpus, Mapping):
            report["limitations"] = copy.deepcopy(corpus.get("limitations"))
            report["reconstructed_public_documents"] = copy.deepcopy(
                corpus.get("reconstructed_documents")
            )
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
            "search_demand": copy.deepcopy(assembly["search_context"]),
            "assembled_lookup": copy.deepcopy(assembly["lookup"]),
        }
        report["search_demand"] = copy.deepcopy(assembly["search_context"])

        evidence_kwargs: dict[str, Any] = {}
        provider_evidence_conf = config.get("providerEvidence")
        if isinstance(provider_evidence_conf, Mapping):
            from editorial.providers.provider_evidence import (
                ProviderEvidenceError,
                load_provider_evidence_corpus,
                verify_provider_evidence_attachment,
            )

            attach_path = _config_relative_input(
                config_path_obj, provider_evidence_conf["attachmentPath"]
            )
            attach_pin = "sha256:" + str(
                _normalize_sha256(provider_evidence_conf["expectedAttachmentSha256"])
            )
            attestations_path = (
                _config_relative_input(
                    config_path_obj, provider_evidence_conf["attestationsPath"]
                )
                if provider_evidence_conf.get("attestationsPath") is not None
                else None
            )
            attestations_pin = (
                "sha256:"
                + str(
                    _normalize_sha256(
                        provider_evidence_conf["expectedAttestationsSha256"]
                    )
                )
                if provider_evidence_conf.get("expectedAttestationsSha256")
                is not None
                else None
            )
            if not attach_path.is_file():
                report["blockers"].append(
                    _issue(
                        "provider_evidence_missing",
                        "commissioning",
                        "configured provider evidence attachment file is missing",
                        ("providerEvidence.attachmentPath",),
                    )
                )
                return report, None
            if attestations_path is not None and not attestations_path.is_file():
                report["blockers"].append(
                    _issue(
                        "provider_evidence_missing",
                        "commissioning",
                        "configured provider evidence attestations file is missing",
                        ("providerEvidence.attestationsPath",),
                    )
                )
                return report, None
            try:
                attachment_doc = dec7_replay._read_json(attach_path)
                attestations_doc = (
                    dec7_replay._read_json(attestations_path)
                    if attestations_path is not None
                    else None
                )
            except Exception as exc:
                report["blockers"].append(
                    _issue(
                        "provider_evidence_invalid",
                        "commissioning",
                        f"provider evidence JSON could not be read: {type(exc).__name__}",
                        ("providerEvidence",),
                    )
                )
                return report, None
            try:
                provider_evidence_corpus = load_provider_evidence_corpus(
                    corpus_path,
                    expected_manifest_sha256=config["corpus"]["expectedManifestSha256"],
                    reconstructed_documents_path=(
                        reconstructed_path if allow_reconstructed else None
                    ),
                    expected_reconstructed_documents_sha256=(
                        reconstructed_pin if allow_reconstructed else None
                    ),
                    allow_reconstructed_public_documents=allow_reconstructed,
                )
                verified_evidence = verify_provider_evidence_attachment(
                    attachment=attachment_doc,
                    expected_attachment_digest=attach_pin,
                    legacy_body=assembly["legacy_response"]["body"],
                    companion_body=assembly["companion_response"]["body"],
                    corpus=provider_evidence_corpus,
                    attestations=attestations_doc,
                    expected_attestations_digest=attestations_pin,
                )
            except ProviderEvidenceError as exc:
                report["provider_evidence"] = {
                    "configured": True,
                    "verified": False,
                    "error_code": exc.code,
                    "error_refs": list(exc.refs),
                    "attachment_path": str(attach_path),
                    "expected_attachment_sha256": attach_pin,
                    "attestations_path": str(attestations_path) if attestations_path else None,
                    "expected_attestations_sha256": attestations_pin,
                    "corpus_manifest_sha256": "sha256:"
                    + str(corpus.get("manifest_sha256") or ""),
                    "comparison_mode": (
                        "expanded_reconstructed_public_documents"
                        if allow_reconstructed
                        else "strict_historical"
                    ),
                }
                report["blockers"].append(
                    _issue(
                        "provider_evidence_invalid",
                        "commissioning",
                        f"provider evidence attachment was refused: {exc.code}",
                        exc.refs,
                    )
                )
                return report, None
            report["provider_evidence"] = {
                "configured": True,
                "verified": True,
                "attachment_path": str(attach_path),
                "attachment_sha256": verified_evidence.attachment_digest,
                "expected_attachment_sha256": attach_pin,
                "attestations_path": str(attestations_path) if attestations_path else None,
                "attestation_set_sha256": verified_evidence.attestation_set_digest,
                "expected_attestations_sha256": attestations_pin,
                "corpus_manifest_sha256": verified_evidence.corpus_manifest_sha256,
                "comparison_mode": provider_evidence_corpus.mode,
                "paired_result_digest": verified_evidence.paired_result_digest,
                "research_result_digest": verified_evidence.research_result_digest,
                "market_intelligence_digest": verified_evidence.market_intelligence_digest,
                "claims": len(verified_evidence.claims),
                "quotes": verified_evidence.quote_count,
                "attested_quotes": verified_evidence.attested_quote_count,
                "controlling_authority_quotes": verified_evidence.controlling_authority_quote_count,
                "unknown_quotes": (
                    verified_evidence.quote_count
                    - verified_evidence.attested_quote_count
                ),
                "reconstructed_document_ids": [
                    proof.document_id
                    for proof in provider_evidence_corpus.reconstructed_documents
                ],
            }
            evidence_kwargs = {
                "evidence_attachment": attachment_doc,
                "expected_evidence_attachment_digest": attach_pin,
                "evidence_attestations": attestations_doc,
                "expected_evidence_attestations_digest": attestations_pin,
                "evidence_corpus": provider_evidence_corpus,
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
            **evidence_kwargs,
        )
        excluded_findings = [
            row.to_dict()
            for row in (
                result.excluded_findings
                if hasattr(result, "excluded_findings")
                else result.material.excluded_findings
                if result.material is not None
                else ()
            )
        ]
        report["excluded_findings"] = copy.deepcopy(excluded_findings)
        provider_summary = {
            "status": result.status,
            "reason": result.reason,
            "missing_refs": list(result.missing_refs),
            "terminal": result.terminal,
            "finding_ids": list(result.provenance.finding_ids) if result.provenance else [],
            "excluded_findings": copy.deepcopy(excluded_findings),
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
        if not findings and not excluded_findings:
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

        packet = reporting_packet.build_reporting_packet(
            inputs.manifest,
            expected=inputs.expected,
            request=inputs.request,
            provenance=inputs.provenance,
        )
        prepared_core = _record_decision(
            report=report,
            config=config,
            assembly=assembly,
            prior=prior,
            context=context,
            inputs=inputs,
            findings=findings,
            post=post,
            brief=brief,
            packet=packet,
        )
        if prepared_core is None:
            return report, None
        prepared_core["material"] = result.material
        prepared_core["required_findings"] = [
            {"id": fact.key, "statement": finding.statement}
            for fact, finding in zip(inputs.request.required_facts, findings)
        ]
        prepared_core["prior_document_bodies"] = [
            {
                "id": assembly["target_id"],
                "canonical_id": config["priorDocument"].get("canonicalUrl")
                or assembly["target_id"],
                "revision": assembly["target_revision"],
                "sha256": "sha256:" + str((prior or {}).get("body_text_sha256", "")),
                "text": prior_body_text,
            }
        ]
        from editorial.providers import plan as plan_provider

        plan_preview = plan_provider.plan_request_preview(
            brief=post.brief,
            findings=findings,
            analysis=inputs.analysis,
            search_demand=inputs.search_demand,
        )
        report["plan_request"] = copy.deepcopy(plan_preview)
        report["search_demand"] = copy.deepcopy(assembly["search_context"])
        prepared_core["plan_request"] = copy.deepcopy(plan_preview)
        prepared_core["search_demand"] = copy.deepcopy(assembly["search_context"])
        return report, prepared_core
        return report, prepared


def _provenance_gate_summary(inputs: Any) -> dict[str, Any]:
    from editorial.providers.commission import MIN_INDEPENDENT_ROOTS, OWNERSHIP_EXTERNAL
    from editorial.providers.reporting_packet import ELIGIBILITY_PRIMARY

    roots_by_key: dict[str, set[str]] = {}
    eligibilities_by_key: dict[str, list[str]] = {}
    for records in inputs.provenance.records.values():
        for record in records:
            eligibilities_by_key.setdefault(record.fact.key, []).append(
                record.eligibility
            )
            if record.eligibility == ELIGIBILITY_PRIMARY:
                roots_by_key.setdefault(record.fact.key, set()).add(record.root)
    facts: list[dict[str, Any]] = []
    for required in inputs.request.required_facts:
        roots = sorted(roots_by_key.get(required.key, set()))
        eligibilities = sorted(set(eligibilities_by_key.get(required.key, [])))
        if required.ownership == OWNERSHIP_EXTERNAL:
            if required.attribution_required:
                satisfied = len(roots) >= 1
                basis = "attribution_required_one_root"
            elif required.controlling_authority is not None:
                satisfied = bool(roots)
                basis = "controlling_authority"
            else:
                satisfied = len(roots) >= MIN_INDEPENDENT_ROOTS
                basis = "independent_provenance_roots"
        else:
            satisfied = True
            basis = "owner_observation"
        facts.append(
            {
                "fact_key": required.key,
                "ownership": required.ownership,
                "attribution_required": required.attribution_required,
                "attribution": required.attribution,
                "controlling_authority": (
                    {
                        "scope": required.controlling_authority.scope,
                        "identity": required.controlling_authority.identity,
                    }
                    if required.controlling_authority is not None
                    else None
                ),
                "record_eligibilities": eligibilities,
                "provenance_roots": roots,
                "root_count": len(roots),
                "satisfies_gate": satisfied,
                "gate_basis": basis,
            }
        )
    return {
        "minimum_independent_roots": MIN_INDEPENDENT_ROOTS,
        "all_required_facts_satisfied": all(row["satisfies_gate"] for row in facts),
        "facts": facts,
    }


def _document_set_assessment_summary(
    *,
    request: Mapping[str, Any],
    result: Mapping[str, Any],
    bound: bool,
    bind_error: Mapping[str, Any] | None,
    inputs: Any,
) -> dict[str, Any]:
    assessments = list(result.get("assessments") or [])
    excerpt_count = sum(
        len(row.get("prior_excerpts") or [])
        for row in assessments
        if isinstance(row, Mapping)
    )
    return {
        "engine": "editorial.providers.document_set_coverage",
        "request_version": request.get("version"),
        "request_digest": request.get("digest"),
        "scope": copy.deepcopy(request.get("scope")),
        "result_version": result.get("version"),
        "complete": result.get("complete") is True,
        "blockers": copy.deepcopy(result.get("blockers") or []),
        "identity": copy.deepcopy(result.get("identity")),
        "judgments": copy.deepcopy(assessments),
        "verified_prior_excerpt_count": excerpt_count,
        "bound": bound,
        "bind_error": copy.deepcopy(dict(bind_error)) if bind_error else None,
        "coverage_complete_flag": False,
        "site_history_complete": False,
        "provenance_gate": _provenance_gate_summary(inputs),
        "diagnostic_only": True,
        "decision_disposition": None,
        "decision_reason": None,
    }


def evaluate_prepared_document_set_coverage(
    prepared: Mapping[str, Any],
    *,
    coverage_transport: Callable[[dict[str, Any]], dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Opt-in isolated evaluation: one bounded checker call, then real decision.

    The transport accepts the exact ``document-set-coverage/1`` provider
    request and returns the bounded model envelope. No transport is constructed
    or called by preflight. A complete verified assessment binds into the
    supplied coverage snapshot with ``complete=False``; the real
    :func:`reporting_packet.build_reporting_packet` /
    :func:`commission.decide_commission` path then decides. An incomplete or
    fabricated assessment binds nothing and leaves genuine ``needs_reporting``.
    """
    from editorial import commissioning
    from editorial.providers import document_set_coverage as _coverage
    from editorial.providers import reporting_packet

    report = prepared["report"]
    config = prepared["config"]
    assembly = prepared["assembly"]
    probe = prepared["probe"]
    inputs = probe["inputs"]
    context = probe["context"]
    findings = list(prepared["findings"])
    base_coverage = inputs.request.coverage
    pin = config["_plan"]["pin"]

    if not findings:
        # Every validated finding failed the evidence gate; the genuine
        # needs_reporting decision and recorded exclusions remain as-is.
        return report, dict(prepared)

    if base_coverage is None:
        report["blockers"].append(
            _issue(
                "document_set_coverage_unavailable",
                "document_set_coverage",
                "trusted supplied-document coverage snapshot is unavailable",
            )
        )
        return report, None

    try:
        request = _coverage.build_document_set_coverage_request(
            tenant_id=context.scope.tenant,
            site_id=context.scope.site,
            topic_identity=context.topic_identity,
            document_set_id=base_coverage.snapshot_id,
            required_findings=prepared["required_findings"],
            prior_documents=prepared["prior_document_bodies"],
        )
    except Exception as exc:  # noqa: BLE001 - fail closed without provider detail
        report["blockers"].append(
            _issue(
                "document_set_coverage_request_invalid",
                "document_set_coverage",
                f"assessment request could not be built: {getattr(exc, 'code', type(exc).__name__)}",
            )
        )
        return report, None

    result = _coverage.assess_document_set_coverage(
        request, coverage_transport, pin=pin
    )
    bound_coverage = None
    bind_error = None
    if result.get("complete") is True:
        try:
            bound_coverage = _coverage.bind_document_set_coverage(
                base_coverage,
                request=request,
                result=result,
                target_canonical_id=assembly["target_id"],
            )
        except Exception as exc:  # noqa: BLE001 - fail closed
            bind_error = {
                "code": str(getattr(exc, "code", type(exc).__name__)),
                "detail": str(getattr(exc, "detail", ""))[:300],
            }
    summary = _document_set_assessment_summary(
        request=request,
        result=result,
        bound=bound_coverage is not None,
        bind_error=bind_error,
        inputs=inputs,
    )
    report["document_set_coverage_assessment"] = summary
    if bound_coverage is None:
        # The existing genuine needs_reporting decision stands; the unfinished
        # assessment remains available only as diagnostic evidence.
        baseline_assessment = report.get("assessment") or {}
        summary["decision_disposition"] = baseline_assessment.get("disposition")
        summary["decision_reason"] = baseline_assessment.get("reason")
        summary["diagnostic_only"] = True
        return report, dict(prepared)

    new_request = replace(inputs.request, coverage=bound_coverage)
    new_inputs = replace(inputs, request=new_request)
    post = probe["post"]
    input_problem = commissioning.validate_commission_inputs(post, new_inputs)
    if input_problem is not None:
        report["blockers"].append(
            _issue(
                "commission_inputs_refused",
                "commissioning",
                f"bound document-set coverage inputs were refused: {input_problem[0]}",
                input_problem[1],
            )
        )
        return report, None
    packet = reporting_packet.build_reporting_packet(
        new_inputs.manifest,
        expected=new_inputs.expected,
        request=new_inputs.request,
        provenance=new_inputs.provenance,
    )
    new_prepared = _record_decision(
        report=report,
        config=config,
        assembly=assembly,
        prior=report.get("prior_document") or {},
        context=context,
        inputs=new_inputs,
        findings=findings,
        post=post,
        brief=post.brief,
        packet=packet,
    )
    if new_prepared is None:
        report["document_set_coverage_assessment"] = summary
        return report, None
    new_prepared["material"] = prepared.get("material")
    new_prepared["required_findings"] = copy.deepcopy(prepared.get("required_findings"))
    new_prepared["prior_document_bodies"] = copy.deepcopy(
        prepared.get("prior_document_bodies")
    )
    final_assessment = report.get("assessment") or {}
    summary["decision_disposition"] = final_assessment.get("disposition")
    summary["decision_reason"] = final_assessment.get("reason")
    summary["diagnostic_only"] = (
        final_assessment.get("disposition") == "needs_reporting"
        or not summary["provenance_gate"]["all_required_facts_satisfied"]
    )
    report["document_set_coverage_assessment"] = summary
    return report, new_prepared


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
    """Construct the four bounded single-use transports for a live run."""
    import httpx

    plan = config["_plan"]
    if gateway_stream is None:
        gateway_stream = httpx.stream
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    budget = ReplayAggregateBudget(approved_ceiling_units=plan["aggregate_ceiling_units"])
    counter_limit = plan["input_context_bound_tokens"]
    raw_policy = (config.get("publication") or {}).get("policy") or {}
    fact_check_rounds = raw_policy.get("fact_check_rounds", 2)
    if type(fact_check_rounds) is not int or fact_check_rounds < 0:
        raise HarnessBlocked("invalid fact_check_rounds in publication policy")
    review_stage_calls = fact_check_rounds + 1
    writer_calls = review_stage_calls + 2
    stage_calls = {
        "writer": writer_calls,
        # One extraction retry is allowed per round for an unchecked span.
        "extraction": review_stage_calls * 2,
        "review": review_stage_calls,
        "document_set_coverage": 1,
    }
    stage_ceilings = {
        stage: plan["stages"][stage]["ceiling_units"] * calls
        for stage, calls in stage_calls.items()
    }
    if sum(stage_ceilings.values()) > plan["aggregate_ceiling_units"]:
        raise HarnessBlocked("stage ceiling for allowed calls exceeds aggregate ceiling")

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
        approved_ceiling_units=stage_ceilings["writer"],
        budget_stage="writer",
        max_calls=writer_calls,
        **common,
    )
    extraction = dec7_replay.build_bounded_gateway_transport(
        run_record_path=work / "extraction.jsonl",
        requested_model=plan["checker"]["model"],
        input_rate_units_per_token=plan["stages"]["extraction"]["input_rate_units_per_token"],
        output_rate_units_per_token=plan["stages"]["extraction"]["output_rate_units_per_token"],
        approved_ceiling_units=stage_ceilings["extraction"],
        budget_stage="extraction",
        max_calls=review_stage_calls,
        **common,
    )
    review = dec7_replay.build_bounded_gateway_transport(
        run_record_path=work / "review.jsonl",
        requested_model=plan["checker"]["model"],
        input_rate_units_per_token=plan["stages"]["review"]["input_rate_units_per_token"],
        output_rate_units_per_token=plan["stages"]["review"]["output_rate_units_per_token"],
        approved_ceiling_units=stage_ceilings["review"],
        budget_stage="review",
        max_calls=review_stage_calls,
        **common,
    )
    coverage_transport = dec7_replay.build_bounded_gateway_transport(
        run_record_path=work / "document_set_coverage.jsonl",
        requested_model=plan["checker"]["model"],
        input_rate_units_per_token=plan["stages"]["document_set_coverage"]["input_rate_units_per_token"],
        output_rate_units_per_token=plan["stages"]["document_set_coverage"]["output_rate_units_per_token"],
        approved_ceiling_units=stage_ceilings["document_set_coverage"],
        budget_stage="document_set_coverage",
        **common,
    )
    coverage_assessment = dec7_replay.build_bounded_document_set_coverage_adapter(
        coverage_transport, pin=plan["pin"]
    )
    return {
        "budget": budget,
        "writer": writer,
        "extraction": extraction,
        "review": review,
        "coverage_transport": coverage_transport,
        "coverage_assessment": coverage_assessment,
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
    """Run the real Orchestrator after the genuine commission decision."""
    probe = prepared["probe"]
    assessment = probe.get("assessment") or {}
    config = prepared["config"]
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
            "limitations": copy.deepcopy(report.get("limitations")),
            "model_plan": report["model_plan"],
            "outputs": copy.deepcopy(report["outputs"]),
        }
    result: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "boundary": report["boundary"],
        "limitations": copy.deepcopy(report.get("limitations")),
        "model_plan": report["model_plan"],
        "assessment": report["assessment"],
        "drafting": report["drafting"],
        "review_inputs": {
            "required_points": copy.deepcopy(report["review_inputs"]["required_points"]),
            "required_points_source": report["review_inputs"]["required_points_source"],
            "claim_review_only": True,
        },
        "search_demand": copy.deepcopy(report.get("search_demand")),
        "plan_request": copy.deepcopy(report.get("plan_request")),
        "published": False,
    }
    if report["status"] == "no_draft" and prepared is None:
        result["status"] = "no_draft"
        result["model_calls"] = 0
        result["result"] = None
        return result
    if prepared is None:
        raise HarnessBlocked("prepared comparison state unavailable")
    transports: dict[str, Any] | None = None
    if (
        report["status"] == "no_draft"
        and report.get("assessment")
        and report["assessment"].get("disposition") == "needs_reporting"
        and report.get("document_set_coverage_assessment") is None
    ):
        # Opt-in isolated diagnostic comparison: one bounded checker call may
        # assess the supplied documents even when the genuine commissioning
        # decision is held for coverage or provenance reasons. It never forces
        # an actionable decision or draft; no live call is made when preflight
        # is held (for example run 1).
        transports = build_gateway_transports(
            config=prepared["config"],
            work_dir=work_dir,
            gateway_url=gateway_url,
            gateway_token=gateway_token,
            gateway_stream=gateway_stream,
        )
        updated_report, updated_prepared = evaluate_prepared_document_set_coverage(
            prepared, coverage_transport=transports["coverage_assessment"]
        )
        report = updated_report
        prepared = updated_prepared
        result = {
            "schema": RUN_SCHEMA,
            "boundary": report["boundary"],
            "limitations": copy.deepcopy(report.get("limitations")),
            "model_plan": report["model_plan"],
            "assessment": report["assessment"],
            "drafting": report["drafting"],
            "document_set_coverage_assessment": report.get(
                "document_set_coverage_assessment"
            ),
            "review_inputs": {
                "required_points": copy.deepcopy(
                    report["review_inputs"]["required_points"]
                ),
                "required_points_source": report["review_inputs"][
                    "required_points_source"
                ],
                "claim_review_only": True,
            },
            "published": False,
        }
    if prepared is None:
        result["status"] = "no_draft"
        result["model_calls"] = 0
        result["result"] = None
        return result
    if report["status"] == "no_draft":
        result["status"] = "no_draft"
        result["model_calls"] = 0
        result["result"] = run_prepared_draft(prepared, work_dir, model_transport=None)
        return result
    if include_review:
        if transports is None:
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
    result["status"] = draft.get("artifact_status") or "held_pending_review"
    result["artifact_status"] = draft.get("artifact_status")
    result["refusal_reason"] = draft.get("refusal_reason", "")
    result["refusal_decision"] = draft.get("refusal_decision", "")
    result["model_calls"] = draft.get("model_calls", 0)
    result["plan"] = copy.deepcopy(draft.get("plan"))
    result["plan_raw_responses"] = copy.deepcopy(
        draft.get("plan_raw_responses") or []
    )
    result["plan_parsed"] = copy.deepcopy(draft.get("plan_parsed"))
    result["plan_attempts"] = copy.deepcopy(draft.get("plan_attempts") or [])
    if isinstance(draft.get("plan"), Mapping):
        excluded = copy.deepcopy(report.get("excluded_findings") or [])
        seen_excluded = {
            str(item.get("finding_id"))
            for item in excluded
            if isinstance(item, Mapping)
        }
        for item in draft["plan"].get("excluded_findings") or []:
            if not isinstance(item, Mapping):
                continue
            finding_id = str(item.get("finding_id") or "")
            if finding_id and finding_id not in seen_excluded:
                excluded.append(copy.deepcopy(dict(item)))
                seen_excluded.add(finding_id)
        result["excluded_findings"] = excluded
        result["search_demand"] = copy.deepcopy(draft["plan"].get("search_demand"))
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
