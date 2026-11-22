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
