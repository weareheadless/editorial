"""Verification of the dashboard's short-lived tenant assertions.

A caller marked ``requires_assertion`` is the tenant gateway: its bearer token
proves the app, and the ``X-Tenant-Assertion`` JWT proves which tenant the
request acts on. The JWT is ES256, signed by the dashboard's key; its public
half is fetched from the configured JWKS URL, cached for ten minutes, and
refetched once when an assertion names a ``kid`` the cache does not hold.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils

ISSUER = "https://app.weareheadless.com"
SKEW_SECONDS = 60
JWKS_TTL_SECONDS = 600


class AssertionRefused(Exception):
    """The assertion is missing, malformed, expired or not signed by the dashboard."""


@dataclass(frozen=True)
class AssertionClaims:
    sub: str
    aud: str
    scope: frozenset[str]
    editorial_tenant: str
    iat: int
    exp: int
    jti: str


# url -> (fetched_at monotonic, keys)
_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_fetch: Callable[[str], list[dict[str, Any]]] | None = None


def _default_fetch(url: str) -> list[dict[str, Any]]:
    response = httpx.get(url, timeout=10.0)
    response.raise_for_status()
    body = response.json()
    keys = body.get("keys") if isinstance(body, dict) else None
    if not isinstance(keys, list):
        raise ValueError("JWKS response has no keys list")
    return [key for key in keys if isinstance(key, dict)]


def _fetch_jwks(url: str) -> list[dict[str, Any]]:
    fetcher = _fetch or _default_fetch
    return fetcher(url)


def clear_jwks_cache() -> None:
    _cache.clear()


def _cached_keys(url: str, *, force: bool = False) -> list[dict[str, Any]]:
    now = time.monotonic()
    cached = _cache.get(url)
    if cached is not None and not force and now - cached[0] < JWKS_TTL_SECONDS:
        return cached[1]
    keys = _fetch_jwks(url)
    _cache[url] = (now, keys)
    return keys


def _b64url_decode(text: str) -> bytes:
    padded = text + "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def _find_key(url: str, kid: str) -> dict[str, Any] | None:
    keys = _cached_keys(url)
    for key in keys:
        if key.get("kid") == kid:
            return key
    # A rotation can publish a new key between cache fills: refresh once.
    keys = _cached_keys(url, force=True)
    for key in keys:
        if key.get("kid") == kid:
            return key
    return None


def _verify_signature(token: str, key: dict[str, Any]) -> None:
    if key.get("kty") != "EC" or key.get("crv") != "P-256":
        raise AssertionRefused("assertion key is not an EC P-256 key")
    try:
        x = int.from_bytes(_b64url_decode(str(key["x"])), "big")
        y = int.from_bytes(_b64url_decode(str(key["y"])), "big")
        public_key = ec.EllipticCurvePublicNumbers(x, y, ec.SECP256R1()).public_key()
        header_part, payload_part, signature_part = token.split(".")
        signature = _b64url_decode(signature_part)
        if len(signature) != 64:
            raise AssertionRefused("assertion signature has the wrong shape")
        r = int.from_bytes(signature[:32], "big")
        s = int.from_bytes(signature[32:], "big")
        der = utils.encode_dss_signature(r, s)
        public_key.verify(der, f"{header_part}.{payload_part}".encode("ascii"), ec.ECDSA(hashes.SHA256()))
    except AssertionRefused:
        raise
    except (InvalidSignature, ValueError, KeyError, TypeError) as exc:
        raise AssertionRefused("assertion signature does not verify") from exc


def verify_tenant_assertion(
    token: str,
    *,
    jwks_url: str,
    audience: str = "editorial",
    now: float | None = None,
) -> AssertionClaims:
    if not jwks_url:
        raise RuntimeError("TENANT_ASSERTION_JWKS_URL is not configured")
    parts = token.split(".")
    if len(parts) != 3:
        raise AssertionRefused("assertion is not a JWT")
    header_part, payload_part, _ = parts
    try:
        header = json.loads(_b64url_decode(header_part))
        claims = json.loads(_b64url_decode(payload_part))
    except (ValueError, UnicodeDecodeError) as exc:
        raise AssertionRefused("assertion is not a JWT") from exc
    if not isinstance(header, dict) or not isinstance(claims, dict):
        raise AssertionRefused("assertion is not a JWT")
    if header.get("alg") != "ES256" or not isinstance(header.get("kid"), str) or not header["kid"]:
        raise AssertionRefused("assertion header is not ES256 with a kid")
    key = _find_key(jwks_url, header["kid"])
    if key is None:
        raise AssertionRefused("assertion key is not in the JWKS")
    _verify_signature(token, key)

    if claims.get("iss") != ISSUER:
        raise AssertionRefused("assertion issuer is not the platform")
    if claims.get("aud") != audience:
        raise AssertionRefused("assertion audience is not this service")
    exp = claims.get("exp")
    if not isinstance(exp, (int, float)) or isinstance(exp, bool):
        raise AssertionRefused("assertion has no expiry")
    current = time.time() if now is None else now
    if current > exp + SKEW_SECONDS:
        raise AssertionRefused("assertion has expired")
    sub = claims.get("sub")
    scope = claims.get("scope")
    editorial_tenant = claims.get("editorial_tenant")
    iat = claims.get("iat")
    jti = claims.get("jti")
    if (
        not isinstance(sub, str)
        or not sub
        or not isinstance(scope, str)
        or not isinstance(editorial_tenant, str)
        or not isinstance(iat, (int, float))
        or isinstance(iat, bool)
        or not isinstance(jti, str)
    ):
        raise AssertionRefused("assertion is missing a required claim")
    return AssertionClaims(
        sub=sub,
        aud=str(claims["aud"]),
        scope=frozenset(scope.split()),
        editorial_tenant=editorial_tenant,
        iat=int(iat),
        exp=int(exp),
        jti=jti,
    )
