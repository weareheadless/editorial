from __future__ import annotations

import pytest

from editorial import state
from editorial.models import PostState


def test_happy_path_is_legal():
    path = [
        PostState.QUEUED,
        PostState.PLANNING,
        PostState.RESEARCHING,
        PostState.DRAFTING,
        PostState.VERIFYING,
        PostState.READY,
        PostState.PUBLISHING,
        PostState.PUBLISHED,
    ]
    for current, target in zip(path, path[1:]):
        state.check(current, target)


def test_commissioning_happens_before_research_is_paid_for():
    """A refusal must be cheap: no sources are fetched to learn it.

    Planning decides whether the piece should exist at all, and coverage decides
    whether it is an update. Neither needs a source, so both run first; research
    is the step that costs money.
    """
    state.check(PostState.QUEUED, PostState.PLANNING)
    state.check(PostState.PLANNING, PostState.HELD)
    state.check(PostState.PLANNING, PostState.RESEARCHING)


def test_second_locale_can_go_back_to_drafting():
    state.check(PostState.VERIFYING, PostState.DRAFTING)


def test_terminal_states_do_not_move():
    for terminal in (PostState.PUBLISHED, PostState.CANCELLED):
        with pytest.raises(state.TransitionError):
            state.check(terminal, PostState.READY)


def test_cannot_skip_verification():
    with pytest.raises(state.TransitionError):
        state.check(PostState.RESEARCHING, PostState.PUBLISHED)


def test_retry_only_from_held_or_failed():
    state.check(PostState.HELD, PostState.QUEUED)
    state.check(PostState.FAILED, PostState.QUEUED)
    with pytest.raises(state.TransitionError):
        state.check(PostState.PUBLISHED, PostState.QUEUED)


def test_a_rewrite_keeps_a_revision_of_the_artifact(tmp_path):
    """A gate that asks for a rewrite must not crash the run.

    The artifact id is the primary key and the row is keyed on
    (post_id, locale, revision). A rewrite that reused `art_{post}_{locale}`
    therefore collided with the artifact it was replacing, and the first time the
    review gate asked for one the whole run failed with
    "UNIQUE constraint failed: artifacts.id". Every revision now gets its own id
    and the upsert targets the natural key, so writing a revision twice is an
    update rather than a crash.
    """
    from editorial.models import Artifact, Brief, Post, PostState
    from editorial.store import Store

    store = Store(str(tmp_path / "editorial.db"))
    post = Post(id="post_1", tenant="t", state=PostState.DRAFTING,
                brief=Brief(tenant="t", topic={"question": "A question worth answering?"}))
    store.create_post(post)

    first = Artifact(id="art_post_1_en_r1", post_id="post_1", locale="en",
                     revision=1, title="First", body_markdown="a" * 200)
    store.put_artifact(first)

    second = Artifact(id="art_post_1_en_r2", post_id="post_1", locale="en",
                      revision=2, title="Second", body_markdown="b" * 200)
    store.put_artifact(second)

    # Writing the same revision twice updates it instead of raising.
    store.put_artifact(second)

    reloaded = store.get_post("post_1")
    assert reloaded is not None
    assert reloaded.artifacts["en"].revision == 2
    assert reloaded.artifacts["en"].title == "Second"
