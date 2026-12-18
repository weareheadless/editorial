"""Opt-in async HTTP lookup transport for the trusted research assessment resolver.

The host injects a fixed HTTPS Platform origin and a dedicated bearer token; this
module sends exactly one ``POST /v1/research-assessment-lookups`` with JSON
``{"tenantId": ..., "runId": ...}`` and returns either the parsed lookup object
or ``None`` for HTTP 404 (no assignment). It performs no registration, env
lookup, retry, redirect following, logging or storage write, and never echoes
the token or response body in errors.

The returned lookup callable is intended for
:func:`editorial.research_assessment_resolver.create_platform_context_resolver`,
which remains responsible for the full strict lookup schema, scope, assignment,
coverage and clock checks. Tests inject ``httpx.MockTransport`` so no live
network call is made.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

import httpx

from .research_assessment_resolver import ResearchAssessmentContextUnavailable

LOOKUP_PATH = "/v1/research-assessment-lookups"
MAX_RESPONSE_BYTES = 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 5.0
MAX_TIMEOUT_SECONDS = 30.0


def _normalize_origin(origin: Any) -> str:
    if not isinstance(origin, str) or not origin or origin != origin.strip():
        raise ValueError("origin must be a fixed HTTPS origin")
    if any(character.isspace() or character == "\\" for character in origin):
        raise ValueError("origin must be a fixed HTTPS origin")
    try:
        parsed = urlsplit(origin)
        parsed.port  # validate any explicit port
    except ValueError:
        raise ValueError("origin must be a fixed HTTPS origin") from None
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("origin must be a fixed HTTPS origin")
    return f"{parsed.scheme}://{parsed.netloc}"


def _validate_token(token: Any) -> str:
    if not isinstance(token, str) or not token or token != token.strip():
        raise ValueError("token must be a dedicated non-empty bearer token")
    if any(
        character.isspace() or ord(character) < 0x20 or ord(character) == 0x7F
        for character in token
    ):
        raise ValueError("token must be a dedicated non-empty bearer token")
    return token


def _validate_timeout(timeout: Any) -> float:
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or not 0 < timeout <= MAX_TIMEOUT_SECONDS
    ):
        raise ValueError("timeout must be finite and bounded")
    return float(timeout)


def _reject_json_constant(_value: str) -> None:
    raise ValueError("invalid JSON constant")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _parse_strict_json(raw: bytes) -> Mapping[str, Any]:
    text: str | None = None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is None:
        raise ResearchAssessmentContextUnavailable()
    parsed: Any = None
    valid = True
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except Exception:  # noqa: BLE001 - malformed JSON is generic unavailable
        valid = False
    if not valid or not isinstance(parsed, dict):
        raise ResearchAssessmentContextUnavailable()
    return parsed


async def _read_bounded(response: httpx.Response) -> bytes:
    declared = response.headers.get("content-length")
    if declared is not None:
        try:
            declared_bytes = int(declared)
        except ValueError:
            raise ResearchAssessmentContextUnavailable()
        if declared_bytes < 0 or declared_bytes > MAX_RESPONSE_BYTES:
            raise ResearchAssessmentContextUnavailable()
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
            raise ResearchAssessmentContextUnavailable()
        body.extend(chunk)
    return bytes(body)


def create_platform_lookup_transport(
    *,
    origin: str,
    token: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Callable[[str, str], Awaitable[Mapping[str, Any] | None]]:
    """Build the opt-in async lookup callable over a fixed HTTPS origin.

    The origin must be a bare ``https://host[:port]`` origin (no path other
    than ``/``, query, fragment or userinfo). ``token`` is sent only as the
    dedicated ``Authorization: Bearer`` header. Each lookup sends one POST with
    JSON ``{"tenantId", "runId"}`` only, follows no redirects, retries nothing,
    bounds total wall time, streams at most 1 MiB, parses strict UTF-8 JSON and
    maps all failures to generic ``ResearchAssessmentContextUnavailable``.
    """

    fixed_origin = _normalize_origin(origin)
    fixed_token = _validate_token(token)
    bounded_timeout = _validate_timeout(timeout)
    url = f"{fixed_origin}{LOOKUP_PATH}"

    async def perform(tenant: str, run_id: str) -> Mapping[str, Any] | None:
        payload = {"tenantId": tenant, "runId": run_id}
        headers = {
            "authorization": f"Bearer {fixed_token}",
            "accept": "application/json",
        }
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(bounded_timeout),
            follow_redirects=False,
            transport=transport,
            trust_env=False,
        ) as client:
            async with client.stream(
                "POST",
                url,
                json=payload,
                headers=headers,
            ) as response:
                if response.status_code == 404:
                    return None
                if response.status_code != 200:
                    raise ResearchAssessmentContextUnavailable()
                raw = await _read_bounded(response)
                return _parse_strict_json(raw)

    async def lookup(tenant: str, run_id: str) -> Mapping[str, Any] | None:
        if (
            not isinstance(tenant, str)
            or not isinstance(run_id, str)
            or not tenant
            or not run_id
        ):
            raise ResearchAssessmentContextUnavailable()
        result: Mapping[str, Any] | None = None
        failed = False
        try:
            result = await asyncio.wait_for(
                perform(tenant, run_id), timeout=bounded_timeout
            )
        except ResearchAssessmentContextUnavailable:
            failed = True
        except Exception:  # noqa: BLE001 - transport failure is generic
            failed = True
        if failed:
            raise ResearchAssessmentContextUnavailable()
        return result

    return lookup


__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "LOOKUP_PATH",
    "MAX_RESPONSE_BYTES",
    "MAX_TIMEOUT_SECONDS",
    "create_platform_lookup_transport",
]
