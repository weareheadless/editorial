from __future__ import annotations

from pathlib import Path

import pytest

from editorial.adapters import AdapterError, Registry
from editorial.adapters.webhook import WebhookAdapter
from editorial.models import Artifact, Destination, Post
from editorial.providers.writer import FakeWriter

from .conftest import make_brief, new_post


def test_filesystem_writes_and_reads_back(tmp_path):
    registry = Registry(artifact_dir=str(tmp_path / "out"), enabled={"filesystem"})
    brief = make_brief()
    post = Post(id="post_1", tenant="demo", state="ready", brief=brief)
    artifact = Artifact(
        post_id=post.id,
        title="A title worth reading",
        slug="a-title-worth-reading",
        body_markdown="The body.",
        content_hash="sha256:abc",
    )
    receipt = registry.get("filesystem").publish(
        post=post, artifact=artifact, destination=Destination(adapter="filesystem")
    )
    assert receipt.verified
    path = Path(receipt.detail["path"])
    assert path.read_text(encoding="utf-8").endswith("The body.\n")
    assert (path.parent / "en.json").is_file()


def test_unimplemented_adapter_is_visible_and_refuses(monkeypatch):
    registry = Registry(artifact_dir="/tmp/unused", enabled={"filesystem"})
    capabilities = {item["id"]: item for item in registry.capabilities()}
    assert capabilities["payload"]["available"] is False
    with pytest.raises(Exception):
        registry.get("payload").publish(post=None, artifact=None, destination=None)
    with pytest.raises(AdapterError):
        registry.get("nonsense")


def test_webhook_refuses_a_host_that_is_not_allowed(tmp_path):
    adapter = WebhookAdapter(allowed_hosts={"hooks.example.org"})
    brief = make_brief()
    post = Post(id="post_1", tenant="demo", state="ready", brief=brief)
    artifact = Artifact(post_id=post.id, title="T", body_markdown="B", content_hash="sha256:abc")
    with pytest.raises(AdapterError):
        adapter.publish(
            post=post,
            artifact=artifact,
            destination=Destination(adapter="webhook", config={"url": "https://evil.example.net/x"}),
        )


def test_webhook_verifies_the_revision_the_destination_stored(monkeypatch):
    adapter = WebhookAdapter(allowed_hosts={"hooks.example.org"})

    class Response:
        status_code = 200
        content = b"{}"

        def raise_for_status(self):
            return None

        def json(self):
            return {"external_id": "42", "url": "https://hooks.example.org/p/42",
                    "revision": "sha256:wrong"}

    monkeypatch.setattr("editorial.adapters.webhook.httpx.post", lambda *a, **k: Response())
    post = Post(id="post_1", tenant="demo", state="ready", brief=make_brief())
    artifact = Artifact(post_id=post.id, title="T", body_markdown="B", content_hash="sha256:abc")
    with pytest.raises(AdapterError):
        adapter.publish(
            post=post,
            artifact=artifact,
            destination=Destination(adapter="webhook", config={"url": "https://hooks.example.org/x"}),
        )


def test_pipeline_artifact_is_a_markdown_file(store, orchestrator, tmp_path):
    post = orchestrator.run(new_post(store, make_brief()).id)
    receipt = post.receipts[0]
    text = Path(receipt.detail["path"]).read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert "content_hash" in text
    assert post.artifacts["en"].title in text
