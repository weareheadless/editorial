"""MCP surface: the same operations as HTTP, for agents.

Tenant is fixed by EDITORIAL_MCP_TENANT unless EDITORIAL_MCP_ALLOW_ANY=1.
Approve and publish stay unavailable unless EDITORIAL_MCP_SCOPES grants them.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

from mcp.server.fastmcp import FastMCP

from .adapters import Registry
from .config import Settings
from .models import Brief, Post, PostState
from .orchestrator import Orchestrator
from .providers import candidates as candidate_feed
from .providers.research import build_discovery
from .providers.writer import build_writer
from .store import Store

mcp = FastMCP("editorial")

_ready: dict[str, Any] = {}


def _context() -> dict[str, Any]:
    if _ready:
        return _ready
    settings = Settings.from_env()
    settings.ensure_dirs()
    store = Store(settings.db_path)
    registry = Registry(
        artifact_dir=settings.artifact_dir,
        enabled=settings.adapters,
        webhook_allowed_hosts=settings.webhook_allowed_hosts,
    )
    orchestrator = Orchestrator(
        store=store,
        settings=settings,
        writer=build_writer(settings),
        adapters=registry,
        candidate_source=candidate_feed.build_candidate_source(settings),
        discovery=build_discovery(settings),
    )
    _ready.update(
        {
            "settings": settings,
            "store": store,
            "registry": registry,
            "orchestrator": orchestrator,
            "tenant": os.getenv("EDITORIAL_MCP_TENANT", "dev"),
            "allow_any": os.getenv("EDITORIAL_MCP_ALLOW_ANY", "") == "1",
            "scopes": {
                item.strip()
                for item in os.getenv("EDITORIAL_MCP_SCOPES", "read,write").split(",")
                if item.strip()
            },
        }
    )
    return _ready


def _scope(scope: str) -> None:
    context = _context()
    if "admin" not in context["scopes"] and scope not in context["scopes"]:
        raise RuntimeError(f"this MCP server has no {scope!r} scope")


def _tenant(brief: Brief) -> None:
    context = _context()
    if not context["allow_any"] and brief.tenant != context["tenant"]:
        raise RuntimeError(
            f"this MCP server is scoped to tenant {context['tenant']!r}"
        )


@mcp.tool()
def editorial_capabilities() -> dict[str, Any]:
    """What this editorial service can write, where, and with which gates."""
    context = _context()
    settings: Settings = context["settings"]
    return {
        "service": "editorial",
        "tenant": context["tenant"],
        "scopes": sorted(context["scopes"]),
        "adapters": context["registry"].capabilities(),
        "writers": [settings.writer],
        "formats": ["article", "page_update", "metadata"],
        "approval": ["none", "auto", "owner"],
    }


@mcp.tool()
def editorial_create_post(brief: dict[str, Any], wait: bool = False) -> dict[str, Any]:
    """Create a post from a brief. wait=false returns a job; poll with editorial_get_post."""
    _scope("write")
    context = _context()
    store: Store = context["store"]
    validated = Brief.model_validate(brief)
    _tenant(validated)
    existing = store.find_idempotent(validated.tenant, validated.idempotency_key)
    if existing:
        post = store.get_post(existing)
        if post is not None:
            return {"post_id": post.id, "state": post.state.value, "idempotent_replay": True}
    post = Post(
        id=f"post_{uuid.uuid4().hex[:16]}",
        tenant=validated.tenant,
        state=PostState.QUEUED,
        brief=validated,
    )
    store.create_post(post, idempotency_key=validated.idempotency_key)
    store.enqueue(f"job_{uuid.uuid4().hex[:12]}", post.id)
    store.add_event(post.id, "created", {"via": "mcp", "mode": validated.mode})
    if wait:
        post = context["orchestrator"].run(post.id)
    return {
        "post_id": post.id,
        "state": post.state.value,
        "error": post.error,
        "status_url": f"/v1/posts/{post.id}",
    }


@mcp.tool()
def editorial_get_post(post_id: str) -> dict[str, Any]:
    """Read a post, its artifacts, receipts, events and job state."""
    _scope("read")
    context = _context()
    post = context["store"].get_post(post_id)
    if post is None:
        raise RuntimeError(f"post not found: {post_id}")
    payload = post.model_dump(mode="json")
    payload["events"] = context["store"].events(post.id)
    payload["job"] = context["store"].job_for_post(post.id)
    return payload


@mcp.tool()
def editorial_list_posts(tenant: str = "", state: str = "", limit: int = 20) -> dict[str, Any]:
    """List recent posts, newest first."""
    _scope("read")
    context = _context()
    wanted = tenant or context["tenant"]
    if not context["allow_any"] and wanted != context["tenant"]:
        raise RuntimeError(f"this MCP server is scoped to tenant {context['tenant']!r}")
    items = context["store"].list_posts(tenant=wanted, state=state, limit=limit)
    return {"items": items, "count": len(items)}


@mcp.tool()
def editorial_approve_post(
    post_id: str, approved_by: str, reference: str = ""
) -> dict[str, Any]:
    """Approve a post that is awaiting owner approval, then publish it."""
    _scope("approve")
    context = _context()
    post = context["orchestrator"].approve(
        post_id, approved_by=approved_by, reference=reference
    )
    return {"post_id": post.id, "state": post.state.value, "error": post.error}


@mcp.tool()
def editorial_publish_post(post_id: str) -> dict[str, Any]:
    """Publish a ready post through its destination adapter."""
    _scope("publish")
    context = _context()
    post = context["orchestrator"].publish(post_id)
    return {"post_id": post.id, "state": post.state.value, "error": post.error}


@mcp.tool()
def editorial_cancel_post(post_id: str, reason: str = "") -> dict[str, Any]:
    """Cancel a post that has not reached a terminal state."""
    _scope("write")
    context = _context()
    post = context["orchestrator"].cancel(post_id, reason)
    return {"post_id": post.id, "state": post.state.value}


@mcp.tool()
def editorial_candidates(tenant: str = "", limit: int = 10) -> dict[str, Any]:
    """Read the candidate feed: what the service could write next for this tenant."""
    _scope("read")
    context = _context()
    wanted = tenant or context["tenant"]
    if not context["allow_any"] and wanted != context["tenant"]:
        raise RuntimeError(f"this MCP server is scoped to tenant {context['tenant']!r}")
    source = candidate_feed.build_candidate_source(context["settings"])
    items = source.candidates(wanted, limit=limit)
    return {"items": [item.model_dump() for item in items], "count": len(items)}


if __name__ == "__main__":
    if os.getenv("EDITORIAL_MCP_DEBUG", "") == "1":
        print(json.dumps(editorial_capabilities(), indent=2))
    else:
        mcp.run()
