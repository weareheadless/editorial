from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from editorial.api import create_app
from editorial.config import Settings, Token
from editorial.models import Brief, Post, PostState
from editorial.service import Caller, PermissionDenied

from .conftest import EVIDENCE


def _settings(tmp_path: Path) -> Settings:
    settings = Settings(
        db_path=str(tmp_path / "tenant.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(Path(__file__).resolve().parents[1] / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        writer="fake",
        adapters={"filesystem"},
        tokens={
            "admin": Token(
                token="admin",
                tenant="platform",
                scopes={"read", "write", "admin:tenants"},
            ),
            "writer": Token(token="writer", tenant="demo", scopes={"read", "write", "publish"}),
        },
    )
    settings.ensure_dirs()
    return settings


def _brief(tenant: str = "demo", key: str = "tenant-delete-1", publish: bool = True) -> dict:
    return {
        "tenant": tenant,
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
            "publish": publish,
            "min_words": 40,
            "fact_check_rounds": 0,
            "on_unverified": "hold",
        },
        "idempotency_key": key,
    }


def _publish(app, tenant: str = "demo", key: str = "tenant-delete-1") -> str:
    body = _brief(tenant=tenant, key=key)
    store = app.state.store
    from editorial.models import Brief as BriefModel

    brief = BriefModel.model_validate(body)
    post = Post(
        id=f"post_{key.replace('-', '_')}",
        tenant=tenant,
        state=PostState.QUEUED,
        brief=brief,
    )
    store.create_post(post, idempotency_key=brief.idempotency_key)
    store.enqueue(f"job_{key.replace('-', '_')}", post.id)
    app.state.worker.run_once()
    return post.id


def test_delete_tenant_dry_run_then_apply_removes_rows_and_artifacts(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    post_id = _publish(app, "demo", "demo-post")
    other_id = _publish(app, "other", "other-post")
    assert app.state.store.get_post(other_id).state == PostState.PUBLISHED
    assert app.state.store.get_post(post_id).state == PostState.PUBLISHED

    auth = {"authorization": "Bearer admin"}
    artifact_root = Path(settings.artifact_dir)
    assert (artifact_root / "demo" / post_id).is_dir()
    assert (artifact_root / "other" / other_id).is_dir()

    with TestClient(app) as client:
        # Default is dry run: counts come back, nothing is removed.
        dry = client.delete("/v1/tenants/demo", headers=auth)
        assert dry.status_code == 200, dry.text
        counts = dry.json()
        assert counts["posts"] == 1
        assert counts["jobs"] == 0
        assert counts["artifacts"] == 1
        assert counts["receipts"] == 1
        assert counts["events"] >= 1
        assert counts["artifact_files"] == 2
        assert app.state.store.get_post(post_id) is not None
        assert (artifact_root / "demo" / post_id).is_dir()

        explicit = client.delete("/v1/tenants/demo?dryRun=1", headers=auth)
        assert explicit.status_code == 200
        assert explicit.json() == counts
        assert app.state.store.get_post(post_id) is not None

        applied = client.delete("/v1/tenants/demo?apply=1", headers=auth)
        assert applied.status_code == 200, applied.text
        assert applied.json() == counts

    assert app.state.store.get_post(post_id) is None
    assert app.state.store.get_post(other_id) is not None
    assert not (artifact_root / "demo").exists()
    assert (artifact_root / "other" / other_id).is_dir()
    # Rows keyed by post_id were removed too.
    assert app.state.store.events(post_id) == []


def test_delete_refuses_an_active_post_with_its_count(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    for i, state in enumerate((PostState.PLANNING, PostState.RESEARCHING, PostState.DRAFTING, PostState.VERIFYING)):
        post = Post(
            id=f"post_active_{i}",
            tenant="busy",
            state=state,
            brief=Brief.model_validate(_brief("busy", f"busy-{i}")),
        )
        app.state.store.create_post(post, idempotency_key=f"busy-{i}")

    auth = {"authorization": "Bearer admin"}
    with TestClient(app) as client:
        response = client.delete("/v1/tenants/busy?apply=1", headers=auth)
        assert response.status_code == 409, response.text
        assert response.json()["active_posts"] == 4
        assert "4" in response.json()["error"]
    assert len(app.state.store.tenant_post_ids("busy")) == 4

    # State names not in this branch's enum still block deletion.
    app.state.store._conn.execute(
        "UPDATE posts SET state = 'published' WHERE id <> 'post_active_0'"
    )
    app.state.store._conn.execute(
        "UPDATE posts SET state = 'translating' WHERE id = 'post_active_0'"
    )
    app.state.store._conn.commit()
    with TestClient(app) as client:
        response = client.delete("/v1/tenants/busy?apply=1", headers=auth)
        assert response.status_code == 409
        assert response.json()["active_posts"] == 1


def test_delete_tenant_requires_admin_scope(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        response = client.delete(
            "/v1/tenants/demo", headers={"authorization": "Bearer writer"}
        )
        assert response.status_code == 403
        missing = client.delete("/v1/tenants/demo")
        assert missing.status_code == 401


def test_workspace_gateway_can_never_delete_tenants(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    gateway = Caller(
        tenant="workspace-gateway",
        actor="workspace-gateway",
        scopes=frozenset({"read", "write", "admin:tenants"}),
        tenants=frozenset({"*"}),
        requires_assertion=True,
        assertion_tenant="demo",
        assertion_scopes=frozenset({"read", "write", "admin:tenants"}),
    )
    assert not gateway.allows("admin:tenants")
    with pytest.raises(PermissionDenied):
        app.state.service.delete_tenant("demo", gateway, dry_run=True)


def test_lists_tenants_with_post_count_and_last_activity_for_admin_only(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    _publish(app, "demo", "demo-post")
    _publish(app, "other", "other-post")
    _publish(app, "other", "other-post-2")
    with TestClient(app) as client:
        response = client.get("/v1/tenants", headers={"authorization": "Bearer admin"})
        assert response.status_code == 200, response.text
        items = response.json()["items"]
        assert [(item["tenant"], item["posts"]) for item in items] == [("demo", 1), ("other", 2)]
        assert all(item["lastActivityAt"] for item in items)
        assert client.get("/v1/tenants", headers={"authorization": "Bearer writer"}).status_code == 403
        assert client.get("/v1/tenants").status_code == 401
    gateway = Caller(
        tenant="workspace-gateway",
        actor="workspace-gateway",
        scopes=frozenset({"read", "write", "admin:tenants"}),
        tenants=frozenset({"*"}),
        requires_assertion=True,
        assertion_tenant="demo",
        assertion_scopes=frozenset({"read", "write", "admin:tenants"}),
    )
    with pytest.raises(PermissionDenied):
        app.state.service.list_tenants(gateway)
