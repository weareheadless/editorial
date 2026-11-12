from __future__ import annotations

import pytest

from editorial import state
from editorial.models import PostState


def test_happy_path_is_legal():
    path = [
        PostState.QUEUED,
        PostState.RESEARCHING,
        PostState.PLANNING,
        PostState.DRAFTING,
        PostState.VERIFYING,
        PostState.READY,
        PostState.PUBLISHING,
        PostState.PUBLISHED,
    ]
    for current, target in zip(path, path[1:]):
        state.check(current, target)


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
