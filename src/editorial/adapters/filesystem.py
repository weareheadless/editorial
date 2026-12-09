"""Filesystem destination: inspectable output for local runs and dry runs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..models import Artifact, Destination, Post
from .base import AdapterError, receipt


def _front_matter(artifact: Artifact) -> str:
    meta = {
        "title": artifact.title,
        "slug": artifact.slug,
        "locale": artifact.locale,
        "dek": artifact.dek,
        "excerpt": artifact.excerpt,
        "meta_title": artifact.meta_title,
        "meta_description": artifact.meta_description,
        "primary_keyword": artifact.primary_keyword,
        "tags": artifact.tags,
        "category": artifact.category,
        "content_hash": artifact.content_hash,
        "sources": [{"id": s.id, "url": s.url, "title": s.title} for s in artifact.sources],
    }
    return "---\n" + json.dumps(meta, indent=2, ensure_ascii=False) + "\n---\n\n"


class FilesystemAdapter:
    id = "filesystem"

    def __init__(self, root: str):
        self.root = Path(root).resolve()

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "available": True,
            "writes": "markdown + json under EDITORIAL_ARTIFACT_DIR",
        }

    def _folder(self, tenant: str, post_id: str) -> Path:
        """The tenant's folder, proved to be inside the artifact root.

        ``tenant`` and ``post_id`` become path components. A tenant called
        ``../escaped`` used to write outside the root and report a successful
        publish, which is a path traversal with a receipt. Both components are
        checked as identifiers, then the resolved path is checked again against
        the root, so a value that survives validation cannot climb out.
        """
        for name, value in (("tenant", tenant), ("post id", post_id)):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value or ""):
                raise AdapterError(
                    f"{name} {value!r} is not a path-safe identifier; refusing to write"
                )
        folder = (self.root / tenant / post_id).resolve()
        if folder == self.root or self.root not in folder.parents:
            raise AdapterError(
                f"artifact path {str(folder)!r} is outside {str(self.root)!r}; refusing to write"
            )
        return folder

    def publish(
        self, *, post: Post, artifact: Artifact, destination: Destination
    ) -> Receipt:
        folder = self._folder(post.tenant, post.id)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{artifact.locale}.md"
        body = _front_matter(artifact) + artifact.body_markdown + "\n"
        path.write_text(body, encoding="utf-8")
        (folder / f"{artifact.locale}.json").write_text(
            artifact.model_dump_json(indent=2),
            encoding="utf-8",
        )
        written = path.read_text(encoding="utf-8")
        if artifact.body_markdown not in written:
            raise AdapterError(f"filesystem write did not read back at {path}")
        return receipt(
            post=post,
            artifact=artifact,
            adapter=self.id,
            external_id=str(path.relative_to(self.root)),
            url=path.as_uri(),
            verified=True,
            detail={"path": str(path)},
        )


def safe_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", value.lower()).strip("-") or "post"
