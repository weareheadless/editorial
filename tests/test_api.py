from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from editorial.api import create_app
from editorial.config import Settings, Token
from editorial.providers import llm

from .conftest import EVIDENCE


def _settings(tmp_path: Path) -> Settings:
    settings = Settings(
        db_path=str(tmp_path / "api.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(Path(__file__).resolve().parents[1] / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        writer="fake",
        adapters={"filesystem"},
        tokens={"test-token": Token(token="test-token", tenant="demo", scopes={"read", "write", "publish", "approve"})},
    )
    settings.ensure_dirs()
    return settings


def _brief() -> dict:
    return {
        "tenant": "demo",
        "destination": {"adapter": "filesystem", "domain": "example.org"},
        "mode": "brief",
        "locales": ["en"],
        "topic": {
            "question": "What changed in Tulum condo prices in 2026?",
            "primary_keyword": "tulum condo prices 2026",
        },
        "evidence": {"bundle_path": str(EVIDENCE), "min_sources": 1},
        "voice": "susi",
        "policy": {
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
            "on_unverified": "hold",
        },
        "idempotency_key": "api-test-1",
    }


def test_capabilities_announce_the_collection_entry_deliverable(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        auth = {"authorization": "Bearer test-token"}
        body = client.get("/v1/capabilities", headers=auth).json()
        assert "collection_entry" in body["deliverables"]


def test_writers_operator_endpoint_requires_admin_scope_and_is_empty_for_fake(tmp_path):
    settings = _settings(tmp_path)
    settings.tokens["operator"] = Token(
        token="operator", tenant="demo", scopes={"admin:tenants"}
    )
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        assert client.get("/v1/writers", headers={"authorization": "Bearer test-token"}).status_code == 403
        assert client.get("/v1/writers", headers={"authorization": "Bearer operator"}).json() == {"items": []}


def test_writers_lists_resolved_chain_order_and_unknown_accounts(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    settings.writer = "openai"
    settings.llm_api_key = "not-returned"
    settings.tokens["operator"] = Token(
        token="operator", tenant="demo", scopes={"admin:tenants"}
    )
    providers = [
        llm.Provider("second", "https://secret.invalid", "secret-key", "model-b"),
        llm.Provider("first", "https://also-secret.invalid", "also-key", "model-a"),
    ]
    monkeypatch.setattr(llm, "resolve_providers", lambda **_: providers)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        body = client.get(
            "/v1/writers", headers={"authorization": "Bearer operator"}
        ).json()
    assert [(item["name"], item["model"]) for item in body["items"]] == [
        ("second", "model-b"),
        ("first", "model-a"),
    ]
    assert all(item["state"] == "unknown" for item in body["items"])
    rendered = json.dumps(body)
    assert "https://" not in rendered
    assert "secret-key" not in rendered


def test_post_lifecycle_over_http(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        auth = {"authorization": "Bearer test-token"}

        assert client.get("/healthz").json()["ok"] is True
        assert client.get("/v1/capabilities").status_code == 401

        created = client.post("/v1/posts", json=_brief(), headers=auth)
        assert created.status_code == 202, created.text
        post_id = created.json()["post_id"]
        assert created.json()["state"] == "queued"

        assert client.get(f"/v1/posts/{post_id}", headers=auth).json()["state"] == "queued"

        assert app.state.worker.run_once() is True

        detail = client.get(f"/v1/posts/{post_id}", headers=auth).json()
        assert detail["state"] == "published", detail
        assert detail["artifacts"]["en"]["content_hash"].startswith("sha256:")
        assert detail["receipts"][0]["verified"] is True
        assert any(event["type"] == "coverage.decided" for event in detail["events"])

        replay = client.post("/v1/posts", json=_brief(), headers=auth)
        assert replay.status_code == 200
        assert replay.json()["idempotent_replay"] is True
        assert replay.json()["post_id"] == post_id


def test_tenant_scope_is_enforced(tmp_path):
    settings = _settings(tmp_path)
    settings.tokens["other"] = Token(token="other", tenant="somebody", scopes={"read", "write"})
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        response = client.post(
            "/v1/posts", json=_brief(), headers={"authorization": "Bearer other"}
        )
        assert response.status_code == 403


def test_approval_route_and_illegal_transition(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        auth = {"authorization": "Bearer test-token"}
        brief = _brief()
        brief["policy"]["approval"] = "owner"
        brief["idempotency_key"] = "api-test-2"
        post_id = client.post("/v1/posts", json=brief, headers=auth).json()["post_id"]
        app.state.worker.run_once()

        detail = client.get(f"/v1/posts/{post_id}", headers=auth).json()
        assert detail["state"] == "awaiting_approval"

        publish_early = client.post(f"/v1/posts/{post_id}/publish", headers=auth)
        assert publish_early.status_code == 409

        approved = client.post(
            f"/v1/posts/{post_id}/approve",
            # The identity is the token's, not the body's: a caller cannot
            # approve as somebody else. The regression test for that is in
            # test_security.py.
            json={"approved_by": "demo", "reference": "chat-1"},
            headers=auth,
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["state"] == "published"


def test_unknown_destination_is_reported_as_unavailable(tmp_path):
    settings = _settings(tmp_path)
    settings.max_attempts = 1
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        auth = {"authorization": "Bearer test-token"}
        brief = _brief()
        brief["idempotency_key"] = "api-test-3"
        brief["destination"] = {"adapter": "wix_blog"}
        post_id = client.post("/v1/posts", json=brief, headers=auth).json()["post_id"]
        app.state.worker.run_once()
        detail = client.get(f"/v1/posts/{post_id}", headers=auth).json()
        assert detail["state"] == "failed"
        assert "not implemented" in detail["error"]

def test_a_host_connection_may_name_tenants_without_gaining_publish(tmp_path):
    """Naming a tenant is a scope of its own, not a promotion to superuser.

    site-agent holds one connection for every tenant. That used to be modelled
    as an `admin` token, which also handed it approval and publication — powers
    it never uses, because the payload write it authorises belongs to the
    tenant's own release path.
    """
    settings = Settings(
        db_path=str(tmp_path / "api.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(Path(__file__).resolve().parents[1] / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        writer="fake",
        adapters={"filesystem"},
        tokens={
            "host-token": Token(
                token="host-token",
                tenant="site-agent",
                scopes={"read", "write"},
                tenants=frozenset({"*"}),
            )
        },
    )
    settings.ensure_dirs()
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        auth = {"authorization": "Bearer host-token"}
        brief = _brief()
        brief["tenant"] = "some-other-tenant"
        # A brief that asks to publish needs the publish scope, which this token
        # does not have; so it creates a generation-only post. (The refusal of a
        # publish-requesting brief is its own regression test.)
        brief["policy"]["publish"] = False
        brief["idempotency_key"] = "api-host-1"
        created = client.post("/v1/posts", json=brief, headers=auth)
        assert created.status_code == 202, created.text
        assert created.json()["post_id"]
        # It wrote the brief; it cannot approve or publish it.
        post_id = created.json()["post_id"]
        assert client.post(
            f"/v1/posts/{post_id}/approve",
            json={"approved_by": "someone"},
            headers=auth,
        ).status_code == 403
        assert client.post(f"/v1/posts/{post_id}/publish", headers=auth).status_code == 403


def test_a_tenant_token_still_cannot_name_another_tenant(tmp_path):
    settings = _settings(tmp_path)
    settings.tokens = {
        "tenant-token": Token(token="tenant-token", tenant="demo", scopes={"read", "write"})
    }
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        brief = _brief()
        brief["tenant"] = "someone-else"
        brief["idempotency_key"] = "api-cross-1"
        response = client.post("/v1/posts", json=brief, headers={"authorization": "Bearer tenant-token"})
        assert response.status_code == 403
