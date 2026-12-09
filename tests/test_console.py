"""The operator's console: read-only, token-scoped, and honest about a queue.

These tests are about what a person running the service can see, not about the
markup: that the page needs a token, that a token sees only the tenants it may
name, that one post's page carries the reason it stopped and the trace of what
happened, and that the queue is the lease table rather than a history.
"""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from editorial.api import create_app
from editorial.config import Settings, Token

from .conftest import make_brief, new_post


def _settings(tmp_path: Path, **overrides) -> Settings:
    tokens = {
        "host-token": Token(
            token="host-token",
            tenant="host",
            scopes={"read", "write", "publish", "approve"},
            tenants=frozenset({"*"}),
        ),
        "acme-token": Token(
            token="acme-token",
            tenant="acme",
            scopes={"read"},
            tenants=frozenset({"acme"}),
        ),
    }
    return Settings(
        db_path=str(tmp_path / "console.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(Path(__file__).resolve().parents[1] / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        writer="fake",
        adapters={"filesystem"},
        tokens=tokens,
        **overrides,
    )


def test_the_console_asks_for_a_token(tmp_path):
    settings = _settings(tmp_path)
    with TestClient(create_app(settings, start_worker=False)) as client:
        response = client.get("/console", follow_redirects=False)
        assert response.status_code == 303
        assert response.headers["location"] == "/console/login"

        form = client.get("/console/login")
        assert form.status_code == 200
        assert "bearer token" in form.text

        refused = client.post("/console/login", data={"token": "not-a-token"})
        assert refused.status_code == 401
        assert "not one this service knows" in refused.text


def test_a_token_opens_the_console_for_its_tenants(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        store = app.state.store
        post = new_post(store, make_brief(tenant="acme"))

        login = client.post("/console/login", data={"token": "acme-token"}, follow_redirects=False)
        assert login.status_code == 303
        assert login.headers["location"] == "/console"

        overview = client.get("/console")
        assert overview.status_code == 200
        assert "acme" in overview.text
        assert "What changed in Tulum condo prices in 2026?" in overview.text

        listing = client.get("/console/posts")
        assert listing.status_code == 200
        assert post.id in listing.text

        detail = client.get(f"/console/post/{post.id}")
        assert detail.status_code == 200
        assert post.id in detail.text
        assert "queued" in detail.text
        # The page explains why a post is where it is, even when the answer is
        # "nothing stopped it".
        assert "Why it is where it is" in detail.text

        queue = client.get("/console/queue")
        assert queue.status_code == 200
        assert post.id in queue.text


def test_a_token_sees_only_the_tenants_it_may_name(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        store = app.state.store
        mine = new_post(store, make_brief(tenant="acme"))
        theirs = new_post(store, make_brief(tenant="other"))

        client.post("/console/login", data={"token": "acme-token"})
        overview = client.get("/console")
        assert "acme" in overview.text
        assert "other" not in overview.text

        # Naming another tenant in the query does not widen the scope.
        assert "other" not in client.get("/console/posts?tenant=other").text

        assert client.get(f"/console/post/{mine.id}").status_code == 200
        assert client.get(f"/console/post/{theirs.id}").status_code == 404


def test_the_host_token_sees_every_tenant(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        store = app.state.store
        new_post(store, make_brief(tenant="acme"))
        new_post(store, make_brief(tenant="other"))

        client.post("/console/login", data={"token": "host-token"})
        overview = client.get("/console")
        assert "acme" in overview.text
        assert "other" in overview.text
        assert "every tenant" in overview.text


def test_the_queue_is_the_lease_table_not_a_history(tmp_path):
    """A queued job is shown with its attempt count; finishing it removes it."""
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        store = app.state.store
        post = new_post(store, make_brief(tenant="acme"))
        client.post("/console/login", data={"token": "host-token"})

        queue = client.get("/console/queue")
        assert post.id in queue.text
        assert "attempt" in queue.text.lower()

        job = store.job_for_post(post.id)
        assert job is not None
        store.finish_job(str(job["id"]))
        assert post.id not in client.get("/console/queue").text
        assert "The queue is empty." in client.get("/console/queue").text


def test_the_console_is_not_part_of_the_api_schema(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    paths = app.openapi()["paths"]
    assert not any(path.startswith("/console") for path in paths)
    assert "/v1/posts" in paths
