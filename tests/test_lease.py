"""The lease protects a running post; it is not a second deadline.

A fixed lease shorter than the brief's own deadline lets the retry sweep hand a
live post to a second worker while the first is still writing it: two articles,
two bills, two writes to one document. Research plus a long article takes longer
than five minutes, so this is a real collision, not a theoretical one.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from editorial.models import Brief, Post, PostState, utcnow
from editorial.providers import llm
from editorial.store import LEASE_MARGIN_SECONDS, Store


def _post(store: Store, *, deadline_seconds: int) -> Post:
    brief = Brief.model_validate(
        {
            "tenant": "demo",
            "mode": "brief",
            "topic": {"question": "What changed in Tulum condo prices in 2026?"},
            "policy": {"deadline_seconds": deadline_seconds},
            "idempotency_key": "lease-test",
        }
    )
    post = Post(id="post_lease", tenant="demo", state=PostState.QUEUED, brief=brief)
    store.create_post(post, idempotency_key=brief.idempotency_key)
    store.enqueue("job_lease", post.id)
    return post


def _lease_seconds(store: Store, job_id: str) -> float:
    row = store.job_for_post("post_lease")
    assert row and row["id"] == job_id
    return (datetime.fromisoformat(row["lease_until"]) - utcnow()).total_seconds()


def test_a_long_brief_gets_a_lease_longer_than_its_own_deadline(store):
    _post(store, deadline_seconds=900)
    store.claim_job(lease_seconds=300)

    remaining = _lease_seconds(store, "job_lease")
    assert remaining > 900
    assert remaining <= 900 + LEASE_MARGIN_SECONDS + 5


def test_a_short_brief_still_gets_a_margin_beyond_its_deadline(store):
    _post(store, deadline_seconds=60)
    store.claim_job(lease_seconds=300)

    remaining = _lease_seconds(store, "job_lease")
    assert remaining > 60
    assert remaining <= 60 + LEASE_MARGIN_SECONDS + 5


def test_a_job_is_not_reclaimed_while_its_worker_is_still_writing(store):
    """The collision this prevents: recovery sweeping a live job back to queued."""
    _post(store, deadline_seconds=900)
    claimed = store.claim_job(lease_seconds=300)

    assert claimed is not None
    assert store.recover_leases() == 0
    assert store.claim_job(lease_seconds=300) is None


def test_a_dead_workers_job_is_reclaimed_after_its_lease_expires(store):
    post = _post(store, deadline_seconds=900)
    store.claim_job(lease_seconds=300)
    # Simulate the process dying well past its lease.
    with store._lock, store._conn:
        past = (utcnow() - timedelta(seconds=5)).isoformat()
        store._conn.execute(
            "UPDATE jobs SET lease_until = ? WHERE post_id = ?", (past, post.id)
        )

    assert store.recover_leases() == 1
    assert store.claim_job(lease_seconds=300) is not None


def test_a_short_policy_lease_still_outlives_a_full_provider_chain_call(store):
    wall = llm.call_wall_seconds(llm.DEFAULT_TIMEOUT_SECONDS)
    _post(store, deadline_seconds=60)
    store.claim_job(
        lease_seconds=300, min_lease_per_locale_seconds=wall
    )

    remaining = _lease_seconds(store, "job_lease")
    assert remaining > wall
    assert remaining <= wall + LEASE_MARGIN_SECONDS + 5


def test_the_lease_floor_is_per_locale(store):
    brief = Brief.model_validate(
        {
            "tenant": "demo",
            "mode": "brief",
            "topic": {"question": "What changed?"},
            "locales": ["es", "en"],
            "policy": {"deadline_seconds": 60},
            "idempotency_key": "lease-floor-two",
        }
    )
    post = Post(id="post_floor", tenant="demo", state=PostState.QUEUED, brief=brief)
    store.create_post(post, idempotency_key=brief.idempotency_key)
    store.enqueue("job_floor", post.id)
    wall = llm.call_wall_seconds(llm.DEFAULT_TIMEOUT_SECONDS)
    store.claim_job(
        lease_seconds=300, min_lease_per_locale_seconds=wall
    )

    row = store.job_for_post("post_floor")
    remaining = (datetime.fromisoformat(row["lease_until"]) - utcnow()).total_seconds()
    expected = wall * 2
    assert remaining > expected
    assert remaining <= expected + LEASE_MARGIN_SECONDS + 5


def test_the_deadline_is_per_locale_not_flat(store):
    """Two editions are twice the drafting, verifying and reviewing."""
    brief = Brief.model_validate(
        {
            "tenant": "demo",
            "mode": "brief",
            "topic": {"question": "What changed?"},
            "locales": ["es", "en"],
            "policy": {"deadline_seconds": 900},
        }
    )
    assert brief.policy.total_deadline_seconds(2) == 1800
    assert brief.policy.total_deadline_seconds(1) == 900


def test_a_two_locale_post_is_leased_for_both_editions(store):
    brief = Brief.model_validate(
        {
            "tenant": "demo",
            "mode": "brief",
            "topic": {"question": "What changed in Tulum condo prices in 2026?"},
            "locales": ["es", "en"],
            "policy": {"deadline_seconds": 900},
            "idempotency_key": "lease-two-locales",
        }
    )
    post = Post(id="post_two", tenant="demo", state=PostState.QUEUED, brief=brief)
    store.create_post(post, idempotency_key=brief.idempotency_key)
    store.enqueue("job_two", post.id)
    store.claim_job(lease_seconds=300)

    remaining = (datetime.fromisoformat(store.job_for_post("post_two")["lease_until"]) - utcnow())
    assert remaining > timedelta(seconds=1800)
