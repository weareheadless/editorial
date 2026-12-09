"""MCP surface: the same application service as HTTP, for agents.

Tenant is fixed by EDITORIAL_MCP_TENANT unless EDITORIAL_MCP_ALLOW_ANY=1. Reads
are tenant-scoped here too: a server scoped to one tenant may not return another
tenant's run or artifact, whether or not the caller knows its id. Approve and
publish stay unavailable unless EDITORIAL_MCP_SCOPES grants them.
"""

from __future__ import annotations

import json
import os
from typing import Any

from mcp.server.fastmcp import FastMCP

from .config import Settings
from .models import Brief
from .service import Caller, build as build_service

mcp = FastMCP("editorial")

_ready: dict[str, Any] = {}


def _context() -> dict[str, Any]:
    if _ready:
        return _ready
    settings = Settings.from_env()
    settings.ensure_dirs()
    store, registry, orchestrator, service = build_service(settings)
    _ready.update(
        {
            "settings": settings,
            "store": store,
            "registry": registry,
            "orchestrator": orchestrator,
            "service": service,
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


def _caller() -> Caller:
    context = _context()
    return Caller(
        tenant=context["tenant"],
        actor=f"mcp:{context['tenant']}",
        scopes=frozenset(context["scopes"]),
        tenants=frozenset({"*"}) if context["allow_any"] else frozenset(),
    )


def _scope(scope: str) -> None:
    context = _context()
    if scope not in context["scopes"]:
        raise RuntimeError(f"this MCP server has no {scope!r} scope")


@mcp.tool()
def editorial_capabilities() -> dict[str, Any]:
    """What this editorial service can write, where, and with which gates."""
    context = _context()
    _scope("read")
    return context["service"].overview(_caller())


@mcp.tool()
def editorial_create_post(brief: dict[str, Any], wait: bool = False) -> dict[str, Any]:
    """Create a post from a brief. wait=false returns a job; poll with editorial_get_post."""
    _scope("write")
    context = _context()
    validated = Brief.model_validate(brief)
    created = context["service"].create_post(validated, _caller())
    post = created.post
    if created.replay:
        return {"post_id": post.id, "state": post.state.value, "idempotent_replay": True}
    if wait:
        post = context["service"].run(post.id)
    return {
        "post_id": post.id,
        "state": post.state.value,
        "outcome": post.outcome,
        "error": post.error,
        "status_url": f"/v1/posts/{post.id}",
    }


@mcp.tool()
def editorial_get_post(post_id: str) -> dict[str, Any]:
    """Read a post, its artifacts, receipts, events and job state."""
    _scope("read")
    context = _context()
    post = context["service"].get_post(post_id, _caller())
    payload = post.model_dump(mode="json")
    payload["events"] = context["store"].events(post.id)
    payload["job"] = context["store"].job_for_post(post.id)
    return payload


@mcp.tool()
def editorial_list_posts(tenant: str = "", state: str = "", limit: int = 20) -> dict[str, Any]:
    """List recent posts, newest first."""
    _scope("read")
    context = _context()
    items = context["service"].list_posts(
        _caller(), tenant=tenant, state_filter=state, limit=limit
    )
    return {"items": items, "count": len(items)}


@mcp.tool()
def editorial_approve_post(
    post_id: str, approved_by: str = "", reference: str = ""
) -> dict[str, Any]:
    """Approve a post that is awaiting owner approval, then publish it.

    The approval is recorded against this connection's identity. ``approved_by``
    is accepted so an older client is told plainly, not ignored: naming another
    identity is refused.
    """
    _scope("approve")
    context = _context()
    post = context["service"].approve(
        post_id, _caller(), reference=reference, approved_by=approved_by
    )
    return {"post_id": post.id, "state": post.state.value, "error": post.error}


@mcp.tool()
def editorial_publish_post(post_id: str) -> dict[str, Any]:
    """Publish a ready post through its destination adapter."""
    _scope("publish")
    context = _context()
    post = context["service"].publish(post_id, _caller())
    return {
        "post_id": post.id,
        "state": post.state.value,
        "outcome": post.outcome,
        "delivery": post.delivery,
        "error": post.error,
    }


@mcp.tool()
def editorial_cancel_post(post_id: str, reason: str = "") -> dict[str, Any]:
    """Cancel a post that has not reached a terminal state."""
    _scope("write")
    context = _context()
    post = context["service"].cancel(post_id, _caller(), reason)
    return {"post_id": post.id, "state": post.state.value}


@mcp.tool()
def editorial_candidates(tenant: str = "", limit: int = 10) -> dict[str, Any]:
    """Read the candidate feed: what the service could write next for this tenant."""
    _scope("read")
    context = _context()
    items = context["service"].candidates(_caller(), tenant=tenant, limit=limit)
    return {"items": items, "count": len(items)}


if __name__ == "__main__":
    if os.getenv("EDITORIAL_MCP_DEBUG", "") == "1":
        print(json.dumps(editorial_capabilities(), indent=2))
    else:
        mcp.run()
