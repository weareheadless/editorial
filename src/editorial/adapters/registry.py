"""Adapter registry. Unimplemented destinations are visible, not hidden."""

from __future__ import annotations

from typing import Any

from .base import AdapterError, AdapterUnavailable, PublishAdapter
from .filesystem import FilesystemAdapter
from .webhook import WebhookAdapter
from .wix_blog import WixBlogAdapter

DOCUMENTED = {
    "wix_blog": "Wix Blog API (needs WIX_API_KEY, WIX_SITE_ID, and EDITORIAL_ADAPTERS=wix_blog)",
    "payload": "site-agent Payload articles (needs payload gateway URL + service credential)",
    "worker_d1": "Cloudflare Worker ingest (needs ingest URL + bearer secret)",
    "lemmy": "Lemmy community post (needs instance, community, credential)",
}


class _Unavailable:
    def __init__(self, adapter_id: str):
        self.id = adapter_id

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "available": False,
            "writes": DOCUMENTED.get(self.id, "not implemented"),
        }

    def publish(self, **_: Any) -> Any:
        raise AdapterUnavailable(
            f"adapter {self.id!r} is not implemented yet; {DOCUMENTED.get(self.id, '')}"
        )


class Registry:
    def __init__(
        self,
        *,
        artifact_dir: str,
        enabled: set[str],
        webhook_allowed_hosts: set[str] | None = None,
    ):
        self._adapters: dict[str, Any] = {"filesystem": FilesystemAdapter(artifact_dir)}
        if "webhook" in enabled:
            self._adapters["webhook"] = WebhookAdapter(
                allowed_hosts=webhook_allowed_hosts or set()
            )
        if "wix_blog" in enabled:
            self._adapters["wix_blog"] = WixBlogAdapter.from_env()
        for adapter_id in DOCUMENTED:
            self._adapters.setdefault(adapter_id, _Unavailable(adapter_id))

    def get(self, adapter_id: str) -> PublishAdapter:
        adapter = self._adapters.get(adapter_id)
        if adapter is None:
            raise AdapterError(f"unknown destination adapter: {adapter_id}")
        return adapter

    def capabilities(self) -> list[dict[str, Any]]:
        return [adapter.describe() for adapter in self._adapters.values()]
