"""The authorization defects the audit reproduced, each as a regression test.

Every test here failed on the merged tree before the change; the failure itself
is quoted in the P2 report. They are grouped because they are one property with
four doors: generating is not publishing, consent is not self-grantable, a
tenant boundary is a boundary on reads too, and a key identifies one payload.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from editorial.api import create_app
from editorial.config import Settings, Token
from editorial.models import Brief, Post, PostState

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "examples" / "evidence.json"


def settings_for(tmp_path: Path, tokens: dict[str, Token]) -> Settings:
    settings = Settings(
        db_path=str(tmp_path / "security.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(ROOT / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        writer="fake",
        adapters={"filesystem"},
        tokens=tokens,
    )
    settings.ensure_dirs()
    return settings


def brief(**overrides) -> dict:
    data = {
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
        },
        "idempotency_key": "security-1",
    }
    data.update(overrides)
    return data


def test_a_receipt_at_another_revision_is_a_failure_not_a_publish(tmp_path):
    """Publication refers to a content hash; a different revision is an error.

    Before: the post was `published` with `verified: false` and a revision of
    ``wrong-hash``. The thing a reader would see was not the thing reviewed.
    """
    from editorial.adapters.base import receipt

    class WrongAdapter:
        id = "wrong"

        def describe(self):
            return {"id": self.id, "available": True, "writes": "test"}

        def publish(self, *, post, artifact, destination):
            return receipt(
                post=post, artifact=artifact, adapter=self.id,
                url="https://example.org/wrong", verified=False,
            )

    settings = settings_for(
        tmp_path,
        {"writer": Token(token="writer", tenant="demo", scopes={"read", "write"})},
    )
    settings.max_attempts = 1
    app = create_app(settings, start_worker=False)
    app.state.registry._adapters["wrong"] = WrongAdapter()
    settings.tokens["writer"] = Token(
        token="writer", tenant="demo", scopes={"read", "write", "publish"}
    )
    with TestClient(app) as client:
        body = brief(
            policy={"approval": "none", "publish": False, "min_words": 40,
                    "fact_check_rounds": 0},
            destination={"adapter": "wrong"},
        )
        post_id = client.post(
            "/v1/posts", json=body, headers={"authorization": "Bearer writer"}
        ).json()["post_id"]
        # Generation is fine; an explicit publish is where the receipt is judged.
        app.state.worker.run_once()
        published = client.post(
            f"/v1/posts/{post_id}/publish",
            headers={"authorization": "Bearer writer"},
        )
        assert published.status_code in {409, 502, 422}, published.text
        post = app.state.store.get_post(post_id)
        assert post.state == PostState.FAILED
        assert "not" in post.error and "sha256:" in post.error
        assert post.receipts == []


def test_a_key_created_before_the_payload_hash_is_still_checked(tmp_path):
    """A row without a stored payload hash is hashed from its brief, not trusted."""
    settings = settings_for(
        tmp_path,
        {"writer": Token(token="writer", tenant="demo", scopes={"read", "write"})},
    )
    app = create_app(settings, start_worker=False)
    body = brief(policy={"approval": "none", "publish": False, "min_words": 40,
                         "fact_check_rounds": 0})
    legacy_id = "post_legacy"
    app.state.store.create_post(
        Post(
            id=legacy_id,
            tenant="demo",
            state=PostState.QUEUED,
            brief=Brief.model_validate(body),
        ),
        idempotency_key="security-1",
    )
    with TestClient(app) as client:
        different = dict(body)
        different["topic"] = {"question": "A different legacy question?", "primary_keyword": "x"}
        conflict = client.post(
            "/v1/posts", json=different, headers={"authorization": "Bearer writer"}
        )
        assert conflict.status_code == 409, conflict.text

        replay = client.post(
            "/v1/posts", json=body, headers={"authorization": "Bearer writer"}
        )
        assert replay.status_code == 200
        assert replay.json()["post_id"] == legacy_id


def test_a_write_token_cannot_create_a_publishing_post(tmp_path):
    """Before: `202` and the queue published it. A write scope is not a publish grant."""
    settings = settings_for(
        tmp_path,
        {"writer": Token(token="writer", tenant="demo", scopes={"read", "write"})},
    )
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        response = client.post(
            "/v1/posts",
            json=brief(),
            headers={"authorization": "Bearer writer"},
        )
        assert response.status_code == 403, response.text
        assert "publish" in response.json()["error"]
        # Nothing was created, so nothing can be published by the worker.
        assert client.get(
            "/v1/posts", headers={"authorization": "Bearer writer"}
        ).json()["count"] == 0


def test_a_write_token_may_generate_and_then_cannot_publish(tmp_path):
    settings = settings_for(
        tmp_path,
        {
            "writer": Token(token="writer", tenant="demo", scopes={"read", "write"}),
            "publisher": Token(token="publisher", tenant="demo", scopes={"read", "publish"}),
        },
    )
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        body = brief(policy={"approval": "none", "publish": False, "min_words": 40,
                             "fact_check_rounds": 0})
        created = client.post(
            "/v1/posts", json=body, headers={"authorization": "Bearer writer"}
        )
        assert created.status_code == 202, created.text
        post_id = created.json()["post_id"]
        app.state.worker.run_once()
        detail = client.get(
            f"/v1/posts/{post_id}", headers={"authorization": "Bearer writer"}
        ).json()
        assert detail["state"] == "ready"
        assert detail["delivery"]["state"] == "not_requested"
        assert client.post(
            f"/v1/posts/{post_id}/publish",
            headers={"authorization": "Bearer writer"},
        ).status_code == 403


def test_owner_approval_cannot_be_bypassed_by_publishing_a_ready_post(tmp_path):
    """Before: a publish token turned a `ready` owner-approval post into `published`.

    The post never asked for approval to be skipped; it asked for owner approval
    and the publish route ignored the policy entirely.
    """
    settings = settings_for(
        tmp_path,
        {
            "writer": Token(token="writer", tenant="demo", scopes={"read", "write"}),
            "publisher": Token(token="publisher", tenant="demo", scopes={"read", "publish"}),
        },
    )
    app = create_app(settings, start_worker=False)
    store = app.state.store
    body = brief(policy={"approval": "owner", "publish": False, "min_words": 40,
                         "fact_check_rounds": 0})
    with TestClient(app) as client:
        post_id = client.post(
            "/v1/posts", json=body, headers={"authorization": "Bearer writer"}
        ).json()["post_id"]
        app.state.worker.run_once()
        assert store.get_post(post_id).state == PostState.READY

        refused = client.post(
            f"/v1/posts/{post_id}/publish",
            headers={"authorization": "Bearer publisher"},
        )
        assert refused.status_code == 409, refused.text
        assert "owner approval" in refused.json()["error"]
        post = store.get_post(post_id)
        assert post.state == PostState.READY
        assert post.receipts == []
        assert post.approval == {}


def test_an_approval_is_recorded_against_the_authenticated_caller(tmp_path):
    """Before: the body's `approved_by` was written down as the owner."""
    settings = settings_for(
        tmp_path,
        {"owner": Token(token="owner", tenant="demo", scopes={"read", "write", "approve", "publish"})},
    )
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        body = brief(policy={"approval": "owner", "publish": True, "min_words": 40,
                             "fact_check_rounds": 0})
        post_id = client.post(
            "/v1/posts", json=body, headers={"authorization": "Bearer owner"}
        ).json()["post_id"]
        app.state.worker.run_once()

        claimed = client.post(
            f"/v1/posts/{post_id}/approve",
            json={"approved_by": "susi", "reference": "a screenshot"},
            headers={"authorization": "Bearer owner"},
        )
        assert claimed.status_code == 403, claimed.text
        assert "authenticated caller" in claimed.json()["error"]
        assert app.state.store.get_post(post_id).approval == {}

        approved = client.post(
            f"/v1/posts/{post_id}/approve",
            json={"reference": "owner said yes in chat"},
            headers={"authorization": "Bearer owner"},
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["approval"]["approved_by"] == "demo"
        assert approved.json()["state"] == "published"


def test_an_approval_does_not_cover_a_revised_artifact(tmp_path):
    settings = settings_for(
        tmp_path,
        {"owner": Token(token="owner", tenant="demo", scopes={"read", "write", "approve", "publish"})},
    )
    app = create_app(settings, start_worker=False)
    store = app.state.store
    body = brief(policy={"approval": "owner", "publish": False, "min_words": 40,
                         "fact_check_rounds": 0})
    with TestClient(app) as client:
        post_id = client.post(
            "/v1/posts", json=body, headers={"authorization": "Bearer owner"}
        ).json()["post_id"]
        app.state.worker.run_once()
        post = store.get_post(post_id)
        # Approve the hash that exists, then revise the artifact behind it.
        post.approval = {
            "approved_by": "demo",
            "hashes": {locale: artifact.content_hash for locale, artifact in post.artifacts.items()},
            "approved_at": "2026-12-08T00:00:00+00:00",
        }
        store.update_post(post)

        artifact = post.artifacts["en"]
        artifact.title = "A rewritten title"
        artifact.content_hash = artifact.fingerprint()
        store.put_artifact(artifact)

        refused = client.post(
            f"/v1/posts/{post_id}/publish",
            headers={"authorization": "Bearer owner"},
        )
        assert refused.status_code == 409, refused.text
        assert "changed after approval" in refused.json()["error"]


def test_mcp_reads_are_tenant_scoped(tmp_path, monkeypatch):
    """Before: the MCP server returned another tenant's post when asked by id."""
    pytest.importorskip("mcp")
    from editorial import mcp_server

    monkeypatch.setenv("EDITORIAL_DB", str(tmp_path / "mcp-security.db"))
    monkeypatch.setenv("EDITORIAL_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("EDITORIAL_CANDIDATES", str(tmp_path / "candidates.json"))
    monkeypatch.setenv("EDITORIAL_WRITER", "fake")
    monkeypatch.setenv("EDITORIAL_MCP_TENANT", "demo")
    monkeypatch.setenv("EDITORIAL_MCP_ALLOW_ANY", "0")
    mcp_server._ready.clear()
    context = mcp_server._context()

    foreign = Brief.model_validate(
        {
            "tenant": "other-tenant",
            "mode": "brief",
            "topic": {"question": "Someone else's brief?"},
        }
    )
    post = Post(
        id="post_foreign",
        tenant="other-tenant",
        state=PostState.QUEUED,
        brief=foreign,
    )
    context["store"].create_post(post)

    with pytest.raises(Exception) as raised:
        mcp_server.editorial_get_post("post_foreign")
    assert "not found" in str(raised.value)
    mcp_server._ready.clear()


def test_the_same_key_with_a_different_payload_is_a_conflict(tmp_path):
    """Before: the second request received the first request's post, `200` and all."""
    settings = settings_for(
        tmp_path,
        {"writer": Token(token="writer", tenant="demo", scopes={"read", "write"})},
    )
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        first = brief(policy={"approval": "none", "publish": False, "min_words": 40,
                              "fact_check_rounds": 0})
        created = client.post(
            "/v1/posts", json=first, headers={"authorization": "Bearer writer"}
        )
        assert created.status_code == 202, created.text

        different = dict(first)
        different["topic"] = {"question": "A completely different question?", "primary_keyword": "other"}
        conflict = client.post(
            "/v1/posts", json=different, headers={"authorization": "Bearer writer"}
        )
        assert conflict.status_code == 409, conflict.text
        assert "different payload" in conflict.json()["error"]

        replay = client.post(
            "/v1/posts", json=first, headers={"authorization": "Bearer writer"}
        )
        assert replay.status_code == 200
        assert replay.json()["post_id"] == created.json()["post_id"]
