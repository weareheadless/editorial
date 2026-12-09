"""The operator's console: open on the host, and honest about a queue.

These tests are about what a person running the service can see, not about the
markup: that the page opens without a credential, that it shows every tenant and
filters on request, that one post's page carries the reason it stopped and the
trace of what happened, and that the queue is the lease table, not a history.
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


def test_the_console_opens_without_a_credential(tmp_path):
    """It is an internal page: a laptop on the tailnet should not need a token."""
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        store = app.state.store
        new_post(store, make_brief(tenant="acme"))
        new_post(store, make_brief(tenant="other"))

        for path in ("/console", "/console/posts", "/console/queue", "/console/prompts"):
            response = client.get(path, follow_redirects=False)
            assert response.status_code == 200, path

        overview = client.get("/console")
        assert "acme" in overview.text
        assert "other" in overview.text
        assert "every tenant" in overview.text
        # No sign-in page is served; the console is not a second door in.
        assert client.get("/console/login", follow_redirects=False).status_code == 404


def test_one_post_explains_where_it_is_and_what_happened(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        store = app.state.store
        post = new_post(store, make_brief(tenant="acme"))

        listing = client.get("/console/posts")
        assert post.id in listing.text

        detail = client.get(f"/console/post/{post.id}")
        assert detail.status_code == 200
        assert post.id in detail.text
        assert "queued" in detail.text
        # The page explains why a post is where it is, even when the answer is
        # "nothing stopped it".
        assert "Why it is where it is" in detail.text


def test_the_listing_filters_by_tenant_and_state(tmp_path):
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        store = app.state.store
        mine = new_post(store, make_brief(tenant="acme"))
        theirs = new_post(store, make_brief(tenant="other"))

        listed = client.get("/console/posts?tenant=acme")
        assert mine.id in listed.text
        assert theirs.id not in listed.text

        # A filter the console does not know is not an error: it shows nothing.
        assert "Nothing in this state." in client.get("/console/posts?state=nonsense").text


def test_the_queue_is_the_lease_table_not_a_history(tmp_path):
    """A queued job is shown with its attempt count; finishing it removes it."""
    settings = _settings(tmp_path)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        store = app.state.store
        post = new_post(store, make_brief(tenant="acme"))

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
