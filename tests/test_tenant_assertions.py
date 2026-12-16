from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils
from fastapi.testclient import TestClient

from editorial import assertion
from editorial.api import create_app
from editorial.config import Settings, Token

from .conftest import EVIDENCE

JWKS_URL = "https://platform.test/.well-known/tenant-assertions/jwks.json"
GATEWAY_TOKEN = "gateway-token"


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _key_pair():
    return ec.generate_private_key(ec.SECP256R1())


def _public_jwk(key, kid: str = "key-1") -> dict:
    numbers = key.public_key().public_numbers()
    return {
        "kty": "EC",
        "crv": "P-256",
        "kid": kid,
        "alg": "ES256",
        "use": "sig",
        "x": _b64(numbers.x.to_bytes(32, "big")),
        "y": _b64(numbers.y.to_bytes(32, "big")),
    }


def _sign(key, claims: dict, kid: str = "key-1", alg: str = "ES256") -> str:
    header = _b64(json.dumps({"alg": alg, "kid": kid}).encode())
    payload = _b64(json.dumps(claims).encode())
    signing_input = f"{header}.{payload}".encode("ascii")
    der = key.sign(signing_input, ec.ECDSA(hashes.SHA256()))
    r, s = utils.decode_dss_signature(der)
    signature = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    return f"{header}.{payload}.{_b64(signature)}"


def _claims(**overrides) -> dict:
    now = int(time.time())
    base = {
        "iss": "https://app.weareheadless.com",
        "sub": "cust-1",
        "aud": "editorial",
        "scope": "read write",
        "iat": now,
        "exp": now + 300,
        "jti": "jti-1",
        "editorial_tenant": "demo",
        "crawlseo_projects": ["project-1"],
        "crawlseo_sites": ["site-1"],
    }
    base.update(overrides)
    return base


def _settings(tmp_path: Path, *, gateway_scopes: set[str] | None = None) -> Settings:
    settings = Settings(
        db_path=str(tmp_path / "api.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(Path(__file__).resolve().parents[1] / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        writer="fake",
        adapters={"filesystem"},
        tenant_assertion_jwks_url=JWKS_URL,
        tokens={
            "test-token": Token(
                token="test-token",
                tenant="demo",
                scopes={"read", "write", "publish", "approve"},
            ),
            GATEWAY_TOKEN: Token(
                token=GATEWAY_TOKEN,
                tenant="workspace-gateway",
                scopes=gateway_scopes or {"read", "write"},
                tenants=frozenset({"*"}),
                actor="workspace-gateway",
                requires_assertion=True,
            ),
        },
    )
    settings.ensure_dirs()
    return settings


def _brief(tenant: str = "demo", key: str = "assertion-brief-1") -> dict:
    return {
        "tenant": tenant,
        "destination": {"adapter": "filesystem", "domain": "example.org"},
        "mode": "brief",
        "locales": ["en"],
        "topic": {"question": "What changed in Tulum condo prices in 2026?", "primary_keyword": "tulum condo prices 2026"},
        "evidence": {"bundle_path": str(EVIDENCE), "min_sources": 1},
        "voice": "susi",
        "policy": {"approval": "none", "publish": False, "min_words": 40, "fact_check_rounds": 0, "on_unverified": "hold"},
        "idempotency_key": key,
    }


@pytest.fixture(autouse=True)
def _reset_cache():
    assertion.clear_jwks_cache()
    yield
    assertion._fetch = None
    assertion.clear_jwks_cache()


def _setup(tmp_path: Path, monkeypatch, keys: list[dict] | None = None):
    key = _key_pair()
    published = {"keys": keys if keys is not None else [_public_jwk(key)]}
    calls = {"count": 0}

    def fetch(url: str) -> list[dict]:
        assert url == JWKS_URL
        calls["count"] += 1
        return published["keys"]

    monkeypatch.setattr(assertion, "_fetch", fetch)
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    return key, published, calls, app, settings


def _gateway_headers(token: str, key=None, claims: dict | None = None) -> dict:
    headers = {"authorization": f"Bearer {GATEWAY_TOKEN}"}
    if token:
        headers["x-tenant-assertion"] = token
    return headers


def test_tokens_config_parses_requires_assertion(monkeypatch):
    monkeypatch.setenv(
        "EDITORIAL_TOKENS",
        json.dumps(
            {
                "gw": {"tenant": "workspace-gateway", "actor": "workspace-gateway", "scopes": ["read", "write"], "tenants": ["*"], "requires_assertion": True},
                "plain": {"tenant": "demo"},
            }
        ),
    )
    monkeypatch.setenv("TENANT_ASSERTION_JWKS_URL", JWKS_URL)
    parsed = Settings.from_env()
    assert parsed.tokens["gw"].requires_assertion is True
    assert parsed.tokens["plain"].requires_assertion is False
    assert parsed.tenant_assertion_jwks_url == JWKS_URL

    monkeypatch.setenv("EDITORIAL_TOKENS", json.dumps({"gw": {"tenant": "x", "requires_assertion": "yes"}}))
    with pytest.raises(ValueError):
        Settings.from_env()


def test_valid_assertion_reads_lists_and_creates_for_its_tenant(tmp_path, monkeypatch):
    key, _published, _calls, app, _settings_obj = _setup(tmp_path, monkeypatch)
    with TestClient(app) as client:
        auth = {"authorization": "Bearer test-token"}
        created = client.post("/v1/posts", json=_brief(key="base-1"), headers=auth)
        assert created.status_code == 202
        post_id = created.json()["post_id"]

        token = _sign(key, _claims())
        headers = _gateway_headers(token)
        listed = client.get("/v1/posts?tenant=demo", headers=headers)
        assert listed.status_code == 200
        assert listed.json()["count"] == 1
        assert client.get(f"/v1/posts/{post_id}", headers=headers).status_code == 200

        # No tenant query: the assertion's tenant is the tenant it acts for.
        own = client.get("/v1/posts", headers=headers)
        assert own.status_code == 200
        assert own.json()["count"] == 1

        wrote = client.post("/v1/posts", json=_brief(key="gateway-1"), headers=headers)
        assert wrote.status_code == 202, wrote.text


def test_missing_header_and_bad_claims_are_refused(tmp_path, monkeypatch):
    key, _published, _calls, app, _settings_obj = _setup(tmp_path, monkeypatch)
    with TestClient(app) as client:
        assert client.get("/v1/posts", headers=_gateway_headers("")).status_code == 401
        now = int(time.time())
        cases = [
            _sign(key, _claims(exp=now - 120)),
            _sign(key, _claims(aud="crawlseo")),
            _sign(key, _claims(iss="https://elsewhere.test")),
            _sign(key, _claims(), kid="unknown-key"),
            _sign(key, _claims()) + "tampered",
        ]
        for token in cases:
            assert client.get("/v1/posts", headers=_gateway_headers(token)).status_code == 401


def test_expiry_allows_sixty_seconds_of_skew(tmp_path, monkeypatch):
    key, _published, _calls, app, _settings_obj = _setup(tmp_path, monkeypatch)
    with TestClient(app) as client:
        now = int(time.time())
        inside = _sign(key, _claims(exp=now - 30))
        assert client.get("/v1/posts", headers=_gateway_headers(inside)).status_code == 200
        outside = _sign(key, _claims(exp=now - 120))
        assert client.get("/v1/posts", headers=_gateway_headers(outside)).status_code == 401


def test_read_scope_on_a_write_is_refused(tmp_path, monkeypatch):
    key, _published, _calls, app, _settings_obj = _setup(tmp_path, monkeypatch)
    with TestClient(app) as client:
        read_only = _sign(key, _claims(scope="read"))
        headers = _gateway_headers(read_only)
        assert client.get("/v1/posts?tenant=demo", headers=headers).status_code == 200
        assert client.post("/v1/posts", json=_brief(key="readonly-1"), headers=headers).status_code == 403


def test_tenant_mismatch_is_403_for_body_query_and_stored_post(tmp_path, monkeypatch):
    key, _published, _calls, app, _settings_obj = _setup(tmp_path, monkeypatch)
    with TestClient(app) as client:
        app.state.settings.tokens["other-token"] = Token(
            token="other-token", tenant="other-tenant", scopes={"read", "write"}
        )
        auth = {"authorization": "Bearer other-token"}
        other = client.post("/v1/posts", json=_brief(tenant="other-tenant", key="other-1"), headers=auth)
        assert other.status_code == 202
        other_id = other.json()["post_id"]

        token = _sign(key, _claims(editorial_tenant="demo"))
        headers = _gateway_headers(token)
        assert client.get("/v1/posts?tenant=other-tenant", headers=headers).status_code == 403
        assert client.post("/v1/posts", json=_brief(tenant="other-tenant", key="mismatch-1"), headers=headers).status_code == 403
        assert client.get(f"/v1/posts/{other_id}", headers=headers).status_code == 403


def test_publish_and_approve_are_never_granted(tmp_path, monkeypatch):
    key, _published, _calls, app, _settings_obj = _setup(tmp_path, monkeypatch, None)
    with TestClient(app) as client:
        auth = {"authorization": "Bearer test-token"}
        created = client.post("/v1/posts", json=_brief(key="publish-1"), headers=auth)
        post_id = created.json()["post_id"]
        # Even a token misconfigured with publish/approve still cannot use them.
        settings = app.state.settings
        settings.tokens[GATEWAY_TOKEN].scopes.add("publish")
        settings.tokens[GATEWAY_TOKEN].scopes.add("approve")
        token = _sign(key, _claims(scope="read write publish approve"))
        headers = _gateway_headers(token)
        assert client.post(f"/v1/posts/{post_id}/publish", headers=headers).status_code == 403
        assert client.post(f"/v1/posts/{post_id}/approve", json={}, headers=headers).status_code == 403


def test_other_callers_are_unchanged(tmp_path, monkeypatch):
    _key, _published, _calls, app, _settings_obj = _setup(tmp_path, monkeypatch)
    with TestClient(app) as client:
        auth = {"authorization": "Bearer test-token"}
        assert client.get("/v1/posts", headers=auth).status_code == 200
        assert client.post("/v1/posts", json=_brief(key="plain-1"), headers=auth).status_code == 202


def test_jwks_is_cached_and_refetched_once_on_unknown_kid(tmp_path, monkeypatch):
    old_key = _key_pair()
    new_key = _key_pair()
    published_keys = [_public_jwk(old_key, "key-1")]

    def fetch(_url: str) -> list[dict]:
        calls["count"] += 1
        return list(published_keys)

    calls = {"count": 0}
    monkeypatch.setattr(assertion, "_fetch", fetch)
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        first = _sign(old_key, _claims(), kid="key-1")
        assert client.get("/v1/posts?tenant=demo", headers=_gateway_headers(first)).status_code == 200
        assert client.get("/v1/posts?tenant=demo", headers=_gateway_headers(first)).status_code == 200
        assert calls["count"] == 1

        # Rotation publishes the second key; an assertion signed by it refreshes once.
        published_keys.append(_public_jwk(new_key, "key-2"))
        rotated = _sign(new_key, _claims(), kid="key-2")
        assert client.get("/v1/posts?tenant=demo", headers=_gateway_headers(rotated)).status_code == 200
        assert calls["count"] == 2
        assert client.get("/v1/posts?tenant=demo", headers=_gateway_headers(rotated)).status_code == 200
        assert calls["count"] == 2

        # An unknown kid triggers one refresh and is still refused.
        unknown = _sign(new_key, _claims(), kid="key-9")
        assert client.get("/v1/posts?tenant=demo", headers=_gateway_headers(unknown)).status_code == 401
        assert calls["count"] == 3
