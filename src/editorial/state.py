"""The one legal path through a post."""

from __future__ import annotations

from .models import PostState

ALLOWED: dict[PostState, set[PostState]] = {
    PostState.QUEUED: {PostState.RESEARCHING, PostState.CANCELLED, PostState.HELD, PostState.FAILED},
    PostState.RESEARCHING: {PostState.PLANNING, PostState.HELD, PostState.FAILED, PostState.CANCELLED},
    PostState.PLANNING: {PostState.DRAFTING, PostState.HELD, PostState.FAILED, PostState.CANCELLED},
    PostState.DRAFTING: {PostState.VERIFYING, PostState.HELD, PostState.FAILED, PostState.CANCELLED},
    PostState.VERIFYING: {
        PostState.DRAFTING,
        PostState.READY,
        PostState.AWAITING_APPROVAL,
        PostState.PUBLISHING,
        PostState.HELD,
        PostState.FAILED,
        PostState.CANCELLED,
    },
    PostState.READY: {
        PostState.PUBLISHING,
        PostState.AWAITING_APPROVAL,
        PostState.CANCELLED,
        PostState.HELD,
        PostState.FAILED,
    },
    PostState.AWAITING_APPROVAL: {
        PostState.PUBLISHING,
        PostState.READY,
        PostState.CANCELLED,
        PostState.HELD,
        PostState.FAILED,
    },
    PostState.PUBLISHING: {PostState.PUBLISHED, PostState.FAILED, PostState.HELD},
    PostState.PUBLISHED: set(),
    PostState.HELD: {PostState.QUEUED},
    PostState.FAILED: {PostState.QUEUED},
    PostState.CANCELLED: set(),
}


class TransitionError(RuntimeError):
    pass


def check(current: PostState, target: PostState) -> None:
    if target not in ALLOWED[current]:
        raise TransitionError(f"cannot move a post from {current.value} to {target.value}")


def can(current: PostState, target: PostState) -> bool:
    return target in ALLOWED[current]
