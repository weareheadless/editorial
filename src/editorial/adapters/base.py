"""Destinations are adapters. An adapter never decides whether approval was needed."""

from __future__ import annotations

from typing import Any, Protocol

from ..models import Artifact, Destination, Post, Receipt


class AdapterError(RuntimeError):
    pass


class AdapterUnavailable(AdapterError):
    pass


class PublishAdapter(Protocol):
    id: str

    def describe(self) -> dict[str, Any]: ...

    def publish(
        self, *, post: Post, artifact: Artifact, destination: Destination
    ) -> Receipt: ...


def receipt(
    *,
    post: Post,
    artifact: Artifact,
    adapter: str,
    external_id: str = "",
    url: str = "",
    verified: bool = False,
    detail: dict[str, Any] | None = None,
) -> Receipt:
    return Receipt(
        post_id=post.id,
        locale=artifact.locale,
        adapter=adapter,
        external_id=external_id,
        url=url,
        revision=artifact.content_hash,
        verified=verified,
        detail=detail or {},
    )
