"""Approved social ideas that were never made expire after one fixed window."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from editorial import state
from editorial.models import SOCIAL_IDEA_EXPIRY_DAYS, Post, PostState
from editorial.service import Caller, EditorialService, PermissionDenied, next_actions

from .conftest import make_brief
from .test_social import _brief as social_brief

READY_AT = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)


def _ready(store, brief, ready_at=READY_AT) -> Post:
    post = Post(id=f"post_{uuid.uuid4().hex[:12]}", tenant=brief.tenant, state=PostState.READY, brief=brief)
    store.create_post(post, idempotency_key=f"idea-{uuid.uuid4().hex[:8]}")
    with store._lock, store._conn:
        store._conn.execute(
            "INSERT INTO events (post_id, type, data, at) VALUES (?, 'state.ready', '{}', ?)",
            (post.id, ready_at.isoformat()),
        )
    return post


def test_an_idea_exactly_at_the_window_stays_and_one_second_later_expires(store, orchestrator):
    post = _ready(store, social_brief())
    boundary = READY_AT + timedelta(days=SOCIAL_IDEA_EXPIRY_DAYS)

    assert orchestrator.expire_stale_social(now=boundary) == []
    assert store.get_post(post.id).state == PostState.READY

    assert orchestrator.expire_stale_social(now=boundary + timedelta(seconds=1)) == [post.id]
    expired = store.get_post(post.id)
    assert expired.state == PostState.EXPIRED
    assert expired.expired_at is not None
    assert expired.expired_reason == "approved 2026-11-01 and not made into a post within 30 days"
    assert next_actions(expired) == ["restore"]
    assert any(event["type"] == "expired" for event in store.events(post.id))


def test_only_ready_social_ideas_expire(store, orchestrator):
    article = _ready(store, make_brief(tenant="susimacdonald"))
    held = _ready(store, social_brief())
    held.state = PostState.HELD
    store.update_post(held)

    assert orchestrator.expire_stale_social(now=READY_AT + timedelta(days=90)) == []
    assert store.get_post(article.id).state == PostState.READY
    assert store.get_post(held.id).state == PostState.HELD


def test_the_rule_is_the_same_for_every_tenant(store, orchestrator):
    ids = {_ready(store, social_brief()).id}
    other = social_brief()
    other.tenant = "another-tenant"
    ids.add(_ready(store, other).id)

    assert set(orchestrator.expire_stale_social(now=READY_AT + timedelta(days=31))) == ids


def test_a_person_restores_an_expired_idea_and_its_window_starts_again(store, orchestrator, settings):
    post = _ready(store, social_brief())
    orchestrator.expire_stale_social(now=READY_AT + timedelta(days=31))
    service = EditorialService(store=store, settings=settings, orchestrator=orchestrator)
    person = Caller(tenant="susimacdonald", actor="owner@example.com", scopes=frozenset({"read", "write", "approve"}))

    restored = service.restore(post.id, person, reason="still timely")

    assert restored.state == PostState.READY
    assert restored.restored_by == "owner@example.com"
    assert restored.restored_reason == "still timely"
    assert restored.expired_reason  # the history stays
    # The restore is a new move to `ready`, so the next sweep counts from now.
    assert orchestrator.expire_stale_social() == []
    assert store.get_post(post.id).state == PostState.READY


def test_restore_needs_approve_and_an_expired_post(store, orchestrator, settings):
    post = _ready(store, social_brief())
    service = EditorialService(store=store, settings=settings, orchestrator=orchestrator)
    writer = Caller(tenant="susimacdonald", scopes=frozenset({"read", "write"}))
    person = Caller(tenant="susimacdonald", scopes=frozenset({"read", "write", "approve"}))

    with pytest.raises(state.TransitionError):
        service.restore(post.id, person)
    orchestrator.expire_stale_social(now=READY_AT + timedelta(days=31))
    with pytest.raises(PermissionDenied):
        service.restore(post.id, writer)
