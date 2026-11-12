"""Webhook destination: hand the artifact to a system that already owns publishing."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

import httpx

from ..models import Artifact, Destination, Post
from .base import AdapterError, receipt


class WebhookAdapter:
    id = "webhook"

    def __init__(self, *, allowed_hosts: set[str], timeout: float = 20.0):
        self.allowed_hosts = allowed_hosts
        self.timeout = timeout

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "available": bool(self.allowed_hosts),
            "writes": "POST artifact to destination.config.url",
            "allowed_hosts": sorted(self.allowed_hosts),
        }

    def _url(self, destination: Destination) -> str:
        url = str(destination.config.get("url") or "")
        if not url:
            raise AdapterError("webhook destination needs config.url")
        host = urlsplit(url).hostname or ""
        if host not in self.allowed_hosts:
            raise AdapterError(f"webhook host {host!r} is not in EDITORIAL_WEBHOOK_ALLOWED_HOSTS")
        return url

    def publish(
        self, *, post: Post, artifact: Artifact, destination: Destination
    ) -> Receipt:
        url = self._url(destination)
        headers = {"content-type": "application/json"}
        authorization = str(destination.config.get("authorization") or "")
        if authorization:
            headers["authorization"] = authorization
        payload = {
            "post_id": post.id,
            "tenant": post.tenant,
            "locale": artifact.locale,
            "content_hash": artifact.content_hash,
            "target": post.brief.target.model_dump(),
            "artifact": artifact.model_dump(),
        }
        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            data = response.json() if response.content else {}
        except httpx.HTTPError as exc:
            raise AdapterError(f"webhook publish failed: {exc}") from exc
        except ValueError:
            data = {}
        external_id = str(data.get("external_id") or data.get("id") or "")
        returned = str(data.get("revision") or data.get("content_hash") or "")
        if returned and returned != artifact.content_hash:
            raise AdapterError(
                "destination stored a different revision than the one reviewed "
                f"({returned} != {artifact.content_hash})"
            )
        return receipt(
            post=post,
            artifact=artifact,
            adapter=self.id,
            external_id=external_id,
            url=str(data.get("url") or ""),
            verified=bool(returned) and returned == artifact.content_hash,
            detail={"status": response.status_code},
        )
