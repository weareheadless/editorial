"""HTTP interface. The only required surface for crawlseo, site-agent or a human."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from . import state
from .adapters import AdapterError, AdapterUnavailable, Registry
from .config import Settings, Token
from .models import SHAPES, Brief, Post, PostState
from .social_copy import SocialCopyError, build_social_copy
from .orchestrator import Orchestrator
from .providers import candidates as candidate_feed
from .providers.research import build_discovery_chain
from .providers.writer import REFUSAL_REASONS, build_writer
from .store import Store
from .worker import Worker


class ApprovalBody(BaseModel):
    approved_by: str
    reference: str = ""
    note: str = ""


class CancelBody(BaseModel):
    reason: str = ""


class RetryBody(BaseModel):
    reason: str = ""


class SocialCopyBody(BaseModel):
    """What the desk is given to write from: the decision and its evidence."""

    tenant: str
    locale: str = "en"
    subject: str
    angle: str = ""
    voice: dict[str, Any] = {}
    brand: dict[str, Any] = {}
    evidence: list[dict[str, str]] = []
    # The page the post promotes: its title and description are context for the
    # caption, never a source for a figure.
    page: dict[str, str] = {}
    # The last captions this brand published, so one post is not a template.
    recent_captions: list[str] = []
    # What the research turned up, with a passage per finding. The angle is chosen
    # from this as much as from the page.
    research: list[dict] = []
    # The post as the editor described it. The desk writes to the shape it names,
    # not to one fixed set of strings.
    medium: str = ""
    # What the caption is for, in the editor's words. Without it the desk guesses,
    # and a carousel gets a caption written frame by frame.
    caption_job: str = ""
    # What this business actually teaches: the method, its steps and its rules. This
    # is the writer's training — the difference between a copywriter paraphrasing a
    # page and the practitioner who wrote it.
    method: dict[str, Any] = {}
    # The surface the shape of the caption is held to.
    channel: str = "facebook_page"


def _authorize(request: Request, authorization: str | None) -> Token:
    settings: Settings = request.app.state.settings
    raw = (authorization or "").removeprefix("Bearer ").strip()
    if raw:
        token = settings.token(raw)
        if token is not None:
            return token
    if settings.allow_anon:
        return Token(token="anon", tenant="dev", scopes={"read", "write", "publish", "approve"}, tenants=frozenset({"*"}))
    raise HTTPException(status_code=401, detail="missing or unknown bearer token")


def _require(scope: str):
    def dependency(request: Request, authorization: str | None = Header(default=None)) -> Token:
        token = _authorize(request, authorization)
        settings: Settings = request.app.state.settings
        if not settings.scope_for(token, scope):
            raise HTTPException(status_code=403, detail=f"token lacks scope {scope}")
        return token

    return dependency


def _tenant(token: Token, requested: str) -> str:
    if token.may_name(requested):
        return requested
    raise HTTPException(status_code=403, detail="token is scoped to another tenant")


def _error(exc: Exception) -> JSONResponse:
    if isinstance(exc, KeyError):
        return JSONResponse({"error": "not found"}, status_code=404)
    if isinstance(exc, state.TransitionError):
        return JSONResponse({"error": str(exc)}, status_code=409)
    if isinstance(exc, AdapterUnavailable):
        return JSONResponse({"error": str(exc)}, status_code=503)
    if isinstance(exc, AdapterError):
        return JSONResponse({"error": str(exc)}, status_code=502)
    return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


def create_app(
    settings: Settings,
    *,
    store: Store | None = None,
    registry: Registry | None = None,
    start_worker: bool = True,
    social_copy=None,
) -> FastAPI:
    settings.ensure_dirs()
    store = store or Store(settings.db_path)
    registry = registry or Registry(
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
        discovery=build_discovery_chain(settings),
    )
    worker = Worker(store=store, settings=settings, orchestrator=orchestrator)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_worker:
            worker.start()
        yield
        await worker.stop()

    app = FastAPI(title="editorial", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store
    app.state.registry = registry
    app.state.orchestrator = orchestrator
    app.state.worker = worker
    app.state.social_copy = social_copy or build_social_copy(settings)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"ok": True, "service": "editorial"}

    @app.get("/v1/capabilities")
    def capabilities(
        request: Request, token: Token = Depends(_require("read"))
    ) -> dict[str, Any]:
        voices = []
        from pathlib import Path

        for path in sorted(Path(settings.voice_dir).glob("*.json")):
            voices.append(path.stem)
        return {
            "service": "editorial",
            "version": "0.1.0",
            "tenant": token.tenant,
            "scopes": sorted(token.scopes),
            "adapters": registry.capabilities(),
            "writers": [settings.writer],
            "voices": voices or ["default"],
            "formats": ["article", "page_update", "metadata", "social_copy"],
            "shapes": list(SHAPES),
            "approval": ["none", "auto", "owner"],
            "evidence": ["url", "bundle"],
            "refusal": {
                "stages": ["commission", "verdict"],
                "reasons": sorted(REFUSAL_REASONS),
                "retryable": ["evidence_insufficient"],
            },
            "research": {
                "discovery": "deepseek" if settings.deepseek_api_key else "none",
                "reader": "page text only; quotes verified literally",
            },
            "candidates": ["file"],
        }

    @app.post("/v1/posts", status_code=202)
    def create_post(
        brief: Brief, request: Request, token: Token = Depends(_require("write"))
    ) -> JSONResponse:
        _tenant(token, brief.tenant)
        existing = store.find_idempotent(brief.tenant, brief.idempotency_key)
        if existing:
            post = store.get_post(existing)
            if post is not None:
                return JSONResponse(
                    {
                        "post_id": post.id,
                        "state": post.state.value,
                        "idempotent_replay": True,
                    },
                    status_code=200,
                )
        post = Post(
            id=f"post_{uuid.uuid4().hex[:16]}",
            tenant=brief.tenant,
            state=PostState.QUEUED,
            brief=brief,
        )
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        try:
            store.create_post(post, idempotency_key=brief.idempotency_key)
        except Exception as exc:  # noqa: BLE001 - unique race on idempotency
            existing = store.find_idempotent(brief.tenant, brief.idempotency_key)
            if existing:
                current = store.get_post(existing)
                if current is not None:
                    return JSONResponse(
                        {"post_id": current.id, "state": current.state.value, "idempotent_replay": True}
                    )
            return _error(exc)
        store.enqueue(job_id, post.id)
        store.add_event(post.id, "created", {"mode": brief.mode, "format": brief.format})
        return JSONResponse(
            {
                "post_id": post.id,
                "job_id": job_id,
                "state": post.state.value,
                "status_url": f"/v1/posts/{post.id}",
            },
            status_code=202,
        )

    @app.get("/v1/posts/{post_id}")
    def get_post(
        post_id: str, request: Request, token: Token = Depends(_require("read"))
    ) -> dict[str, Any]:
        post = store.get_post(post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="post not found")
        _tenant(token, post.tenant)
        payload = post.model_dump(mode="json")
        payload["events"] = store.events(post.id)
        payload["job"] = store.job_for_post(post.id)
        return payload

    @app.get("/v1/posts")
    def list_posts(
        request: Request,
        tenant: str = Query(default=""),
        state_filter: str = Query(default="", alias="state"),
        limit: int = Query(default=50, ge=1, le=200),
        token: Token = Depends(_require("read")),
    ) -> dict[str, Any]:
        tenant = _tenant(token, tenant or token.tenant)
        items = store.list_posts(tenant=tenant, state=state_filter, limit=limit)
        return {"items": items, "count": len(items)}

    @app.post("/v1/posts/{post_id}/approve")
    def approve(
        post_id: str,
        body: ApprovalBody,
        token: Token = Depends(_require("approve")),
    ) -> dict[str, Any]:
        post = store.get_post(post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="post not found")
        _tenant(token, post.tenant)
        try:
            updated = orchestrator.approve(
                post_id, approved_by=body.approved_by, reference=body.reference
            )
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        return updated.model_dump(mode="json")

    @app.post("/v1/posts/{post_id}/publish")
    def publish(post_id: str, token: Token = Depends(_require("publish"))) -> dict[str, Any]:
        post = store.get_post(post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="post not found")
        _tenant(token, post.tenant)
        try:
            updated = orchestrator.publish(post_id)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        return updated.model_dump(mode="json")

    @app.post("/v1/posts/{post_id}/cancel")
    def cancel(
        post_id: str, body: CancelBody, token: Token = Depends(_require("write"))
    ) -> dict[str, Any]:
        post = store.get_post(post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="post not found")
        _tenant(token, post.tenant)
        try:
            updated = orchestrator.cancel(post_id, body.reason)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        return updated.model_dump(mode="json")

    @app.post("/v1/posts/{post_id}/retry")
    def retry(
        post_id: str, body: RetryBody, token: Token = Depends(_require("write"))
    ) -> dict[str, Any]:
        post = store.get_post(post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="post not found")
        _tenant(token, post.tenant)
        try:
            updated = orchestrator.retry(post_id, body.reason)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        return updated.model_dump(mode="json")

    @app.post("/v1/social/copy")
    def social_copy_write(
        body: SocialCopyBody, request: Request, token: Token = Depends(_require("write"))
    ) -> JSONResponse:
        """The words for one post. Verification is a separate call."""
        _tenant(token, body.tenant)
        writer = request.app.state.social_copy
        try:
            copy = writer.write(
                locale=body.locale,
                subject=body.subject,
                angle=body.angle,
                voice=body.voice,
                brand=body.brand,
                evidence=body.evidence,
                page=body.page,
                recent_captions=body.recent_captions,
                research=body.research,
                channel=body.channel,
                medium=body.medium,
                caption_job=body.caption_job,
                method=body.method,
            )
        except SocialCopyError as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)
        return JSONResponse(
            {
                "tenant": body.tenant,
                "locale": body.locale,
                "writer": writer.name,
                "model": getattr(writer, "model", ""),
                "copy": copy.as_dict(),
            }
        )

    @app.get("/v1/candidates")
    def candidates(
        tenant: str = Query(default=""), token: Token = Depends(_require("read"))
    ) -> dict[str, Any]:
        tenant = _tenant(token, tenant or token.tenant)
        source = candidate_feed.build_candidate_source(settings)
        items = source.candidates(tenant, limit=20)
        return {"items": [item.model_dump() for item in items], "count": len(items)}

    @app.get("/v1/posts/{post_id}/artifact/{locale}")
    def artifact(
        post_id: str, locale: str, token: Token = Depends(_require("read"))
    ) -> dict[str, Any]:
        post = store.get_post(post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="post not found")
        _tenant(token, post.tenant)
        found = post.artifact(locale)
        if found is None:
            raise HTTPException(status_code=404, detail="artifact not found")
        return found.model_dump(mode="json")

    return app
