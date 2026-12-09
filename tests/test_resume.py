"""A worker can be killed at any stage; the work it finished survives.

The audit killed the process during research, between the two locales of a draft
and inside a publish. Each time the next run either lost completed work or paid
for it again, and a partial publish redelivered the locale that had already
landed. The unit of work here is a stage, so these tests kill at a stage
boundary and assert the next run continues from it.

A ``BaseException`` is used on purpose: it models a process that died, not a
failure the orchestrator caught, classified and cleaned up after.
"""

from __future__ import annotations

import pytest

from editorial.models import Post, PostState, Source
from editorial.providers.writer import FakeWriter

from .conftest import make_brief, new_post


class Killed(BaseException):
    """The process died here."""


class CountingWriter(FakeWriter):
    def __init__(self, kill_locale: str | None = None):
        self.calls: list[str] = []
        self.kill_locale = kill_locale

    def write(self, *, locale, **kwargs):
        self.calls.append(locale)
        if self.kill_locale == locale:
            self.kill_locale = None
            raise Killed()
        return super().write(locale=locale, **kwargs)


def test_a_kill_during_drafting_keeps_the_locale_that_finished(store, orchestrator):
    writer = CountingWriter(kill_locale="es")
    orchestrator.writer = writer
    post = new_post(store, make_brief(locales=["en", "es"]))

    with pytest.raises(Killed):
        orchestrator.run(post.id)

    interrupted = store.get_post(post.id)
    assert interrupted.state == PostState.DRAFTING
    assert interrupted.artifacts["en"].content_hash.startswith("sha256:")
    assert "es" not in interrupted.artifacts

    resumed = orchestrator.run(post.id)
    assert resumed.state == PostState.PUBLISHED
    assert set(resumed.artifacts) == {"en", "es"}
    # The English edition was drafted and verified once. Only the locale whose
    # draft never completed was written again.
    assert writer.calls == ["en", "es", "es"]


def test_a_kill_during_verification_reuses_the_stored_draft(store, orchestrator, monkeypatch):
    from editorial.providers import verify as real_verify

    writer = CountingWriter()
    orchestrator.writer = writer
    post = new_post(store, make_brief())
    calls = {"count": 0}
    original = real_verify.verify

    def dying(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise Killed()
        return original(*args, **kwargs)

    monkeypatch.setattr("editorial.orchestrator.verifier.verify", dying)
    with pytest.raises(Killed):
        orchestrator.run(post.id)

    interrupted = store.get_post(post.id)
    assert interrupted.state == PostState.VERIFYING
    assert interrupted.artifacts["en"].status == "draft"

    resumed = orchestrator.run(post.id)
    assert resumed.state == PostState.PUBLISHED
    # The draft written before the kill is the draft that was verified.
    assert writer.calls == ["en"]


def test_a_kill_after_research_does_not_research_again(store, orchestrator, monkeypatch):
    """A post left in `researching` with sources already persisted is a resume."""
    brief = make_brief()
    post = Post(
        id="post_research_resume",
        tenant=brief.tenant,
        state=PostState.RESEARCHING,
        brief=brief,
        sources=[
            Source(
                id="src_demo_1",
                url="https://example.org/demo/tulum-prices",
                sha256="sha256:kept",
                text="Average condo prices in Tulum fell 48 percent from their 2023 peak.",
            )
        ],
    )
    store.put_sources(post.sources)
    store.create_post(post, idempotency_key=brief.idempotency_key)
    # The text is not part of the post row; it is restored from the store.
    post.sources[0].text = ""

    def must_not_run(*args, **kwargs):
        raise AssertionError("research was paid for twice")

    monkeypatch.setattr("editorial.orchestrator.research_provider.gather", must_not_run)
    resumed = orchestrator.run(post.id)
    assert resumed.state == PostState.PUBLISHED
    assert resumed.artifacts["en"].content_hash.startswith("sha256:")


def test_a_kill_in_a_publish_resends_only_the_locale_that_did_not_land(
    store, orchestrator
):
    """Before: `en, es, en, es`. The English edition was delivered twice."""

    class PartialAdapter:
        id = "partial"

        def __init__(self):
            self.calls: list[str] = []
            self.kill_locale: str | None = "es"

        def describe(self):
            return {"id": self.id, "available": True, "writes": "test"}

        def publish(self, *, post, artifact, destination):
            from editorial.adapters.base import receipt

            self.calls.append(artifact.locale)
            if self.kill_locale == artifact.locale:
                self.kill_locale = None
                raise Killed()
            return receipt(
                post=post, artifact=artifact, adapter=self.id,
                url=f"https://example.org/{artifact.locale}", verified=True,
            )

    adapter = PartialAdapter()
    orchestrator.adapters._adapters["partial"] = adapter
    brief = make_brief(
        locales=["en", "es"],
        destination={"adapter": "partial", "domain": "example.org"},
    )
    post = new_post(store, brief)

    with pytest.raises(Killed):
        orchestrator.run(post.id)
    interrupted = store.get_post(post.id)
    assert interrupted.state == PostState.PUBLISHING
    assert [r.locale for r in interrupted.receipts] == ["en"]

    resumed = orchestrator.run(post.id)
    assert resumed.state == PostState.PUBLISHED
    assert adapter.calls == ["en", "es", "es"]
    assert [r.locale for r in resumed.receipts] == ["en", "es"]
    assert resumed.delivery["state"] == "delivered"


def test_a_ready_post_is_not_run_again(store, orchestrator):
    """Before: a second `run` failed with `ready → planning` and marked it failed."""
    post = new_post(store, make_brief(policy={"publish": False, "approval": "none", "min_words": 40}))
    first = orchestrator.run(post.id)
    assert first.state == PostState.READY

    second = orchestrator.run(post.id)
    assert second.state == PostState.READY
    assert second.error == ""

    third = orchestrator.run(post.id)
    assert third.state == PostState.READY


def test_a_post_that_lost_its_worker_before_any_stage_runs_from_the_start(store, orchestrator):
    """The ordinary case: a claimed job whose process died before any work."""
    post = new_post(store, make_brief(policy={"publish": False, "approval": "none", "min_words": 40}))
    # The worker claimed it; the process died before planning moved the state.
    assert store.get_post(post.id).state == PostState.QUEUED
    resumed = orchestrator.run(post.id)
    assert resumed.state == PostState.READY


def test_a_held_draft_is_retried_from_the_preserved_draft(store, orchestrator):
    """A retry re-checks the draft rather than losing it, and does not crash."""
    from editorial.models import Claim

    class LiarWriter(FakeWriter):
        def write(self, **kwargs):
            artifact = super().write(**kwargs)
            artifact.claims = [
                Claim(text="Sales rose 90 percent.", source_id=artifact.sources[0].id)
            ]
            return artifact

    orchestrator.writer = LiarWriter()
    post = new_post(
        store,
        make_brief(policy={"approval": "none", "publish": True, "min_words": 40,
                           "fact_check_rounds": 0}),
    )
    held = orchestrator.run(post.id)
    assert held.state == PostState.HELD
    assert held.outcome == "held"
    assert held.artifacts["en"].status == "held"

    orchestrator.retry(post.id)
    again = orchestrator.run(post.id)
    assert again.state == PostState.HELD
    assert "unproved fact" in again.error
