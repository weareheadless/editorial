"""HTTP interface. The only required surface for crawlseo, site-agent or a human.

Every route is a thin translation: authenticate the bearer, turn it into a
:class:`~editorial.service.Caller`, call the application service, map its typed
errors to status codes. No route decides what a post is allowed to do, because
three copies of that decision is how the audit found a publish bypass in one copy
and not the others.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from . import state
from .adapters import AdapterError, AdapterUnavailable, Registry
from .assertion import AssertionRefused, verify_tenant_assertion
from .config import Settings, Token
from .console import build_console
from .models import Brief, PostState
from .service import (
    Caller,
    Conflict,
    NotFound,
    PermissionDenied,
    TenantHasActivePosts,
    build as build_service,
    generation_envelope,
)
from .social_copy import SocialCopyError, build_social_copy
from .store import Store
from .worker import Worker


class ApprovalBody(BaseModel):
    """Who approved is not in the body.

    ``approved_by`` is accepted so an older caller is told plainly rather than
    silently ignored: if it is present and is not the authenticated caller, the
    request is refused. The identity recorded is the calling credential's.
    """

    approved_by: str = ""
    reference: str = ""
    note: str = ""


class CancelBody(BaseModel):
    reason: str = ""


class RetryBody(BaseModel):
    reason: str = ""


class RestoreBody(BaseModel):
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


def _authorize(request: Request, authorization: str | None) -> Caller:
    settings: Settings = request.app.state.settings
    raw = (authorization or "").removeprefix("Bearer ").strip()
    if raw:
        token: Token | None = settings.token(raw)
        if token is not None:
            if not token.requires_assertion:
                return Caller.from_token(token)
            assertion = request.headers.get("x-tenant-assertion")
            if not assertion:
                raise HTTPException(status_code=401, detail="missing tenant assertion")
            try:
                claims = verify_tenant_assertion(
                    assertion,
                    jwks_url=settings.tenant_assertion_jwks_url,
                    audience="editorial",
                )
            except AssertionRefused as exc:
                raise HTTPException(status_code=401, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except Exception as exc:  # noqa: BLE001 - JWKS fetch failed
                raise HTTPException(status_code=503, detail="tenant assertion verifier unavailable") from exc
            return Caller.from_token(token, claims)
    if settings.allow_anon:
        return Caller(
            tenant="dev",
            actor="anonymous",
            scopes=frozenset({"read", "write", "publish", "approve"}),
            tenants=frozenset({"*"}),
        )
    raise HTTPException(status_code=401, detail="missing or unknown bearer token")


def _require(scope: str):
    def dependency(request: Request, authorization: str | None = Header(default=None)) -> Caller:
        caller = _authorize(request, authorization)
        if not caller.allows(scope):
            raise HTTPException(status_code=403, detail=f"token lacks scope {scope}")
        return caller

    return dependency


def _error(exc: Exception) -> JSONResponse:
    if isinstance(exc, (KeyError, NotFound)):
        return JSONResponse({"error": "not found"}, status_code=404)
    if isinstance(exc, PermissionDenied):
        return JSONResponse({"error": str(exc)}, status_code=403)
    if isinstance(exc, Conflict):
        return JSONResponse({"error": str(exc)}, status_code=409)
    if isinstance(exc, TenantHasActivePosts):
        return JSONResponse(
            {
                "error": str(exc),
                "tenant": exc.tenant,
                "active_posts": exc.count,
                "count": exc.count,
            },
            status_code=409,
        )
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
    store, registry, orchestrator, service = build_service(
        settings, store=store, registry=registry
    )
    worker = Worker(store=store, settings=settings, orchestrator=orchestrator)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_worker:
            worker.start()
        yield
        await worker.stop()

    app = FastAPI(title="editorial", version="0.2.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store
    app.state.registry = registry
    app.state.orchestrator = orchestrator
    app.state.service = service
    app.state.worker = worker
    app.state.social_copy = social_copy or build_social_copy(settings)

    # The operator's console: read-only pages over the same store, behind the
    # same token registry. Mounted here so it ships with the service it reads.
    app.include_router(build_console())

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"ok": True, "service": "editorial"}

    @app.get("/v1/capabilities")
    def capabilities(
        request: Request, caller: Caller = Depends(_require("read"))
    ) -> dict[str, Any]:
        return request.app.state.service.overview(caller)

    # -- posts: the existing surface, unchanged in shape -------------------
    @app.post("/v1/posts", status_code=202)
    def create_post(
        brief: Brief, request: Request, caller: Caller = Depends(_require("write"))
    ) -> JSONResponse:
        try:
            created = request.app.state.service.create_post(brief, caller)
        except Exception as exc:  # noqa: BLE001 - typed below
            return _error(exc)
        if created.replay:
            return JSONResponse(
                {
                    "post_id": created.post.id,
                    "state": created.post.state.value,
                    "idempotent_replay": True,
                },
                status_code=200,
            )
        return JSONResponse(
            {
                "post_id": created.post.id,
                "job_id": created.job_id,
                "state": created.post.state.value,
                "status_url": f"/v1/posts/{created.post.id}",
            },
            status_code=202,
        )

    @app.get("/v1/posts/{post_id}")
    def get_post(
        post_id: str, request: Request, caller: Caller = Depends(_require("read"))
    ) -> dict[str, Any]:
        try:
            post = request.app.state.service.get_post(post_id, caller)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        payload = post.model_dump(mode="json")
        payload["events"] = request.app.state.store.events(post.id)
        payload["job"] = request.app.state.store.job_for_post(post.id)
        return payload

    @app.get("/v1/posts")
    def list_posts(
        request: Request,
        tenant: str = Query(default=""),
        state_filter: str = Query(default="", alias="state"),
        limit: int = Query(default=50, ge=1, le=200),
        caller: Caller = Depends(_require("read")),
    ) -> dict[str, Any]:
        try:
            items = request.app.state.service.list_posts(
                caller, tenant=tenant, state_filter=state_filter, limit=limit
            )
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        return {"items": items, "count": len(items)}

    @app.post("/v1/posts/{post_id}/approve")
    def approve(
        post_id: str,
        body: ApprovalBody,
        request: Request,
        caller: Caller = Depends(_require("approve")),
    ) -> dict[str, Any]:
        try:
            updated = request.app.state.service.approve(
                post_id,
                caller,
                reference=body.reference,
                approved_by=body.approved_by,
            )
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        if updated.state == PostState.FAILED:
            return JSONResponse(
                {"error": updated.error, "post_id": updated.id, "state": updated.state.value},
                status_code=502,
            )
        return updated.model_dump(mode="json")

    @app.post("/v1/posts/{post_id}/publish")
    def publish(
        post_id: str, request: Request, caller: Caller = Depends(_require("publish"))
    ) -> dict[str, Any]:
        try:
            updated = request.app.state.service.publish(post_id, caller)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        if updated.state == PostState.FAILED:
            # A publish that the destination refused is a failure, not a `200`
            # with a failed document in the body.
            return JSONResponse(
                {"error": updated.error, "post_id": updated.id, "state": updated.state.value},
                status_code=502,
            )
        return updated.model_dump(mode="json")

    @app.post("/v1/posts/{post_id}/cancel")
    def cancel(
        post_id: str,
        body: CancelBody,
        request: Request,
        caller: Caller = Depends(_require("write")),
    ) -> dict[str, Any]:
        try:
            updated = request.app.state.service.cancel(post_id, caller, body.reason)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        return updated.model_dump(mode="json")

    @app.post("/v1/posts/{post_id}/retry")
    def retry(
        post_id: str,
        body: RetryBody,
        request: Request,
        caller: Caller = Depends(_require("write")),
    ) -> dict[str, Any]:
        try:
            updated = request.app.state.service.retry(post_id, caller, body.reason)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        return updated.model_dump(mode="json")

    @app.post("/v1/posts/{post_id}/restore")
    def restore(
        post_id: str,
        body: RestoreBody,
        request: Request,
        caller: Caller = Depends(_require("approve")),
    ) -> dict[str, Any]:
        try:
            updated = request.app.state.service.restore(post_id, caller, body.reason)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        return updated.model_dump(mode="json")

    # -- tenant deprovisioning -------------------------------------------
    @app.get("/v1/tenants")
    def list_tenants(
        request: Request,
        caller: Caller = Depends(_require("admin:tenants")),
    ) -> Any:
        try:
            return {"items": request.app.state.service.list_tenants(caller)}
        except Exception as exc:  # noqa: BLE001
            return _error(exc)

    @app.get("/v1/writers")
    def list_writers(
        request: Request,
        caller: Caller = Depends(_require("admin:tenants")),
    ) -> dict[str, Any]:
        """Operator account status; the dashboard reconciler uses this token for /v1/tenants."""
        from .providers.writer import FakeWriter

        writer = request.app.state.orchestrator.writer
        if isinstance(writer, FakeWriter):
            return {"items": []}
        records = {
            (item["name"], item["model"]): item
            for item in request.app.state.store.writer_accounts()
        }
        items = []
        for provider in writer.providers:
            record = records.get((provider.name, provider.model))
            items.append(
                {
                    "name": provider.name,
                    "model": provider.model,
                    "state": record["state"] if record else "unknown",
                    "httpStatus": record["http_status"] if record else None,
                    "at": record["at"] if record else None,
                }
            )
        return {"items": items}

    @app.delete("/v1/tenants/{tenant}")
    def delete_tenant(
        tenant: str,
        request: Request,
        dryRun: str = Query(default=""),
        apply: str = Query(default=""),
        caller: Caller = Depends(_require("admin:tenants")),
    ) -> dict[str, Any]:
        if apply.strip().lower() in {"1", "true", "yes", "on"}:
            dry_run = False
        elif dryRun.strip():
            dry_run = dryRun.strip().lower() not in {"0", "false", "no", "off"}
        else:
            dry_run = True
        try:
            return request.app.state.service.delete_tenant(
                tenant, caller, dry_run=dry_run
            )
        except Exception as exc:  # noqa: BLE001
            return _error(exc)

    # -- generations: the same queue, an envelope with four results --------
    @app.post("/v1/generations", status_code=202)
    def create_generation(
        brief: Brief, request: Request, caller: Caller = Depends(_require("write"))
    ) -> JSONResponse:
        try:
            created = request.app.state.service.create_post(brief, caller)
            envelope = generation_envelope(created.post)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        if created.replay:
            return JSONResponse(envelope, status_code=200)
        return JSONResponse(envelope, status_code=202)

    @app.get("/v1/generations/{request_id}")
    def get_generation(
        request_id: str, request: Request, caller: Caller = Depends(_require("read"))
    ) -> dict[str, Any]:
        try:
            return request.app.state.service.envelope(request_id, caller)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)

    @app.post("/v1/generations/{request_id}/cancel")
    def cancel_generation(
        request_id: str,
        body: CancelBody,
        request: Request,
        caller: Caller = Depends(_require("write")),
    ) -> dict[str, Any]:
        try:
            post = request.app.state.service.cancel(request_id, caller, body.reason)
            return generation_envelope(post)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)

    @app.post("/v1/social/copy")
    def social_copy_write(
        body: SocialCopyBody, request: Request, caller: Caller = Depends(_require("write"))
    ) -> JSONResponse:
        """The words for one post. Verification is a separate call."""
        if not caller.may_name(body.tenant):
            raise HTTPException(status_code=403, detail="token is scoped to another tenant")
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
        request: Request,
        tenant: str = Query(default=""),
        caller: Caller = Depends(_require("read")),
    ) -> dict[str, Any]:
        try:
            items = request.app.state.service.candidates(caller, tenant=tenant)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        return {"items": items, "count": len(items)}

    @app.get("/v1/posts/{post_id}/artifact/{locale}")
    def artifact(
        post_id: str,
        locale: str,
        request: Request,
        caller: Caller = Depends(_require("read")),
    ) -> dict[str, Any]:
        try:
            found = request.app.state.service.artifact(post_id, locale, caller)
        except Exception as exc:  # noqa: BLE001
            return _error(exc)
        return found.model_dump(mode="json")

    return app
