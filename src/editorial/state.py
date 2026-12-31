"""The one legal path through a post."""

from __future__ import annotations

from .models import PostState

ALLOWED: dict[PostState, set[PostState]] = {
    PostState.QUEUED: {PostState.PLANNING, PostState.CANCELLED, PostState.HELD, PostState.FAILED},
    # Planning before research, because both planning decisions — "should this
    # site publish this at all" and "is this an update of something it already
    # published" — need no sources. Research is the expensive step, and paying
    # for it before deciding whether the piece should exist is how a refused
    # subject still cost a full pass.
    PostState.PLANNING: {PostState.RESEARCHING, PostState.DRAFTING, PostState.HELD, PostState.FAILED, PostState.CANCELLED},
    PostState.RESEARCHING: {PostState.DRAFTING, PostState.HELD, PostState.FAILED, PostState.CANCELLED},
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
        PostState.EXPIRED,
    },
    PostState.AWAITING_APPROVAL: {
        PostState.PUBLISHING,
        PostState.READY,
        PostState.CANCELLED,
        PostState.HELD,
        PostState.FAILED,
    },
    PostState.PUBLISHING: {PostState.PUBLISHED, PostState.FAILED, PostState.HELD},
    # A published article can be revised. `publish` only permits this for a brief
    # whose target is an update — a revision replaces the post the destination
    # already holds rather than creating a second one — so this is the update
    # path, not a way to republish a new post twice.
    PostState.PUBLISHED: {PostState.PUBLISHING},
    PostState.HELD: {PostState.QUEUED},
    PostState.FAILED: {PostState.QUEUED},
    PostState.CANCELLED: set(),
    # An expired approved social idea is not offered for production, but a
    # person can explicitly restore it to `ready`.
    PostState.EXPIRED: {PostState.READY},
}


class TransitionError(RuntimeError):
    pass


def check(current: PostState, target: PostState) -> None:
    if target not in ALLOWED[current]:
        raise TransitionError(f"cannot move a post from {current.value} to {target.value}")


def can(current: PostState, target: PostState) -> bool:
    return target in ALLOWED[current]
