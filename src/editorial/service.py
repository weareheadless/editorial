"""The application service: one queue, one place that decides.

HTTP, MCP and the command line are three faces of this. They translate their own
kind of authentication into a :class:`Caller`, then call the same methods. The
point is not tidiness: three copies of "create, replay, enqueue" is three places
where an idempotency key, a tenant check or a permission can drift, and the
audit found each of those in a different copy.

Nothing here is per tenant. A caller can name tenants because that is what a
host connection is for; naming one never carries permission to approve or
publish it, which are separate capabilities it either has or does not.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .assertion import AssertionClaims
from .config import Settings, Token
from .deliverables import KINDS
from .models import Brief, Post, PostState
from .orchestrator import Orchestrator
from .store import Store, TenantActivePosts

ALL_SCOPES = frozenset({"read", "write", "publish", "approve", "admin:tenants"})

# States in which a post is still being worked on. A tenant with one of these
# cannot be deleted: the worker would write into rows that no longer exist.
ACTIVE_TENANT_STATES = frozenset(
    {"planning", "researching", "drafting", "verifying", "translating", "correcting"}
)


class PermissionDenied(RuntimeError):
    """This caller may not do this, here."""


class Conflict(RuntimeError):
    """The idempotency key already names a different request."""


class NotFound(RuntimeError):
    """No such post, or not one this caller may see."""


class TenantHasActivePosts(RuntimeError):
    """A tenant cannot be deleted while one of its posts is in flight."""

    def __init__(self, tenant: str, count: int):
        self.tenant = tenant
        self.count = count
        super().__init__(
            f"tenant {tenant!r} has {count} post(s) in an active state"
        )


@dataclass(frozen=True)
class Caller:
    """Who is asking, what they may do, and which tenants they may name.

    ``actor`` is the identity an approval is recorded against. It comes from the
    authenticated connection, never from a request body: a caller that can write
    its own name into an approval has approved itself.
    """

    tenant: str
    actor: str = ""
    scopes: frozenset[str] = frozenset({"read", "write"})
    tenants: frozenset[str] = frozenset()
    # Set only for a `requires_assertion` token (the tenant gateway): the tenant
    # and scopes come from the verified assertion, and publish/approve never do.
    requires_assertion: bool = False
    assertion_tenant: str = ""
    assertion_scopes: frozenset[str] = frozenset()

    def allows(self, scope: str) -> bool:
        if self.requires_assertion:
            if scope not in {"read", "write"}:
                return False
            return scope in self.scopes and scope in self.assertion_scopes
        return scope in self.scopes

    def may_name(self, tenant: str) -> bool:
        if self.requires_assertion:
            return bool(self.assertion_tenant) and tenant == self.assertion_tenant
        return tenant == self.tenant or "*" in self.tenants or tenant in self.tenants

    @property
    def identity(self) -> str:
        return self.actor or self.tenant

    @classmethod
    def operator(cls, tenant: str) -> "Caller":
        """The command line and the test harness: the host, acting for a tenant."""
        return cls(
            tenant=tenant,
            actor=f"operator:{tenant}",
            scopes=ALL_SCOPES,
            tenants=frozenset({"*"}),
        )

    @classmethod
    def from_token(cls, token: Token, assertion: AssertionClaims | None = None) -> "Caller":
        if token.requires_assertion:
            if assertion is None:
                raise ValueError("a requires_assertion token needs a verified assertion")
            return cls(
                tenant=token.tenant,
                actor=token.actor or token.tenant,
                scopes=frozenset(token.scopes),
                tenants=frozenset(token.tenants),
                requires_assertion=True,
                assertion_tenant=assertion.editorial_tenant,
                assertion_scopes=assertion.scope,
            )
        return cls(
            tenant=token.tenant,
            actor=token.actor or token.tenant,
            scopes=frozenset(token.scopes),
            tenants=frozenset(token.tenants),
        )


@dataclass
class Created:
    post: Post
    replay: bool = False
    job_id: str = ""


def payload_hash(brief: Brief) -> str:
    """A stable hash of the request body, excluding the key that identifies it.

    The key says "this is the same request"; the hash proves it. Without the
    hash, a key reused for a different payload returns the first result and one
    caller's retry becomes another caller's article.
    """
    body = brief.model_dump(mode="json")
    body.pop("idempotency_key", None)
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def generation_envelope(post: Post) -> dict[str, Any]:
    """One generation, with its four results kept apart.

    ``artifactsAvailable`` says whether there is anything to read;
    ``outcome`` says how generation ended; ``evidence`` says what the checks
    could establish; ``delivery`` says what a destination received. A reader
    never has to infer one from another.
    """
    artifacts = []
    for locale in sorted(post.artifacts):
        artifact = post.artifacts[locale]
        artifacts.append(
            {
                "locale": artifact.locale,
                "deliverable": artifact.deliverable,
                "role": artifact.role,
                "parentRevision": artifact.parent_hash,
                "hash": artifact.content_hash,
                "status": artifact.status,
                "revision": artifact.revision,
                "document": artifact.document,
            }
        )
    return {
        "schemaVersion": "generation/1",
        "requestId": post.id,
        "tenant": post.tenant,
        "state": post.state.value,
        "outcome": post.outcome or None,
        "artifactsAvailable": bool(post.artifacts),
        "artifacts": artifacts,
        "evidence": post.evidence,
        "evidenceSource": post.evidence_source or None,
        "delivery": post.delivery,
        "error": post.error,
        "nextActions": next_actions(post),
    }


def next_actions(post: Post) -> list[str]:
    """What the caller may legitimately do next, from the state alone."""
    if post.state == PostState.AWAITING_APPROVAL:
        return ["approve", "cancel"]
    if post.state in {PostState.READY}:
        return (["publish"] if post.artifacts else []) + ["cancel"]
    if post.state in {PostState.HELD, PostState.FAILED}:
        return ["retry", "read_artifact"]
    if post.state == PostState.PUBLISHED:
        return ["read_artifact", "deliver"]
    if post.state == PostState.CANCELLED:
        return []
    if post.state == PostState.EXPIRED:
        return ["restore"]
    return ["wait", "cancel"]


class EditorialService:
    def __init__(
        self,
        *,
        store: Store,
        settings: Settings,
        orchestrator: Orchestrator,
        adapters: Any = None,
    ):
        self.store = store
        self.settings = settings
        self.orchestrator = orchestrator
        self.adapters = adapters if adapters is not None else orchestrator.adapters

    # -- guards ----------------------------------------------------------
    def _require(self, caller: Caller, scope: str) -> None:
        if not caller.allows(scope):
            raise PermissionDenied(f"this caller has no {scope!r} scope")

    def _visible(self, post_id: str, caller: Caller) -> Post:
        post = self.store.get_post(post_id)
        if post is None:
            raise NotFound(f"post not found: {post_id}")
        if not caller.may_name(post.tenant):
            if caller.requires_assertion:
                raise PermissionDenied("tenant assertion does not match this post's tenant")
            # Other callers: a post that exists in another tenant does not exist
            # for this caller. The distinction is not observable.
            raise NotFound(f"post not found: {post_id}")
        return post

    def _actionable(self, post_id: str, caller: Caller) -> Post:
        post = self.store.get_post(post_id)
        if post is None:
            raise KeyError(post_id)
        if not caller.may_name(post.tenant):
            raise PermissionDenied("this caller cannot act on another tenant's post")
        return post

    # -- generation ------------------------------------------------------
    def create_post(self, brief: Brief, caller: Caller) -> Created:
        self._require(caller, "write")
        if not caller.may_name(brief.tenant):
            raise PermissionDenied("this caller cannot name that tenant")
        if brief.policy.publish and not caller.allows("publish"):
            # The audited bypass: a write-scoped credential created a brief with
            # `publish: true` and the queue published it. Generating is not
            # publishing; ask for the scope rather than quietly granting it.
            raise PermissionDenied(
                "creating a post that publishes needs the publish scope; "
                "create it with policy.publish=false and publish it explicitly"
            )
        digest = payload_hash(brief)
        existing = self.store.idempotent_record(brief.tenant, brief.idempotency_key)
        if existing:
            return self._replay(existing, digest)
        post = Post(
            id=f"post_{uuid.uuid4().hex[:16]}",
            tenant=brief.tenant,
            state=PostState.QUEUED,
            brief=brief,
            authority={"publish": caller.allows("publish"), "actor": caller.identity},
            delivery={"state": "pending"},
        )
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        try:
            self.store.create_post(
                post, idempotency_key=brief.idempotency_key, payload_hash=digest
            )
        except sqlite3.IntegrityError:
            # Two requests with one key raced. The loser reports what the winner
            # wrote — or a conflict if the payloads differ.
            existing = self.store.idempotent_record(brief.tenant, brief.idempotency_key)
            if existing:
                return self._replay(existing, digest)
            raise
        self.store.enqueue(job_id, post.id)
        self.store.add_event(post.id, "created", {"mode": brief.mode, "format": brief.format})
        return Created(post=post, job_id=job_id)

    def _replay(self, existing: dict[str, str], digest: str) -> Created:
        post = self.store.get_post(existing["id"])
        if post is None:
            raise NotFound(f"post not found: {existing['id']}")
        # A row created before this release has no stored payload hash. Its
        # brief is still the request, so it is hashed now rather than trusting
        # the key: a legacy row must not become a hole in the conflict rule.
        stored = existing.get("payload_hash") or payload_hash(post.brief)
        if stored != digest:
            raise Conflict(
                "this idempotency key was used for a different payload; "
                "reusing it would return a result that does not answer this request"
            )
        return Created(post=post, replay=True)

    def find(self, tenant: str, idempotency_key: str) -> Post | None:
        """The post a key already created for this tenant, if any."""
        record = self.store.idempotent_record(tenant, idempotency_key)
        return self.store.get_post(record["id"]) if record else None

    def run(self, post_id: str) -> Post:
        """Execute a queued post synchronously. The CLI's and MCP's wait path."""
        return self.orchestrator.run(post_id)

    # -- reads -----------------------------------------------------------
    def get_post(self, post_id: str, caller: Caller) -> Post:
        self._require(caller, "read")
        return self._visible(post_id, caller)

    def list_posts(
        self,
        caller: Caller,
        *,
        tenant: str = "",
        state_filter: str = "",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        self._require(caller, "read")
        if tenant and not caller.may_name(tenant):
            raise PermissionDenied("this caller cannot read that tenant")
        wanted = tenant or (caller.assertion_tenant if caller.requires_assertion else caller.tenant)
        if caller.requires_assertion and not wanted:
            raise PermissionDenied("the assertion names no tenant")
        return self.store.list_posts(tenant=wanted, state=state_filter, limit=limit)

    def artifact(self, post_id: str, locale: str, caller: Caller) -> Any:
        post = self.get_post(post_id, caller)
        found = post.artifact(locale)
        if found is None:
            raise NotFound(f"no {locale} artifact for {post_id}")
        return found

    def candidates(self, caller: Caller, *, tenant: str = "", limit: int = 20) -> list[dict]:
        self._require(caller, "read")
        if tenant and not caller.may_name(tenant):
            raise PermissionDenied("this caller cannot read that tenant")
        wanted = tenant or (caller.assertion_tenant if caller.requires_assertion else caller.tenant)
        if caller.requires_assertion and not wanted:
            raise PermissionDenied("the assertion names no tenant")
        from .providers import candidates as candidate_feed

        source = candidate_feed.build_candidate_source(self.settings)
        return [item.model_dump() for item in source.candidates(wanted, limit=limit)]

    # -- decisions -------------------------------------------------------
    def approve(
        self,
        post_id: str,
        caller: Caller,
        *,
        reference: str = "",
        approved_by: str = "",
    ) -> Post:
        if caller.requires_assertion:
            raise PermissionDenied("the tenant gateway never approves")
        self._require(caller, "approve")
        post = self._actionable(post_id, caller)
        if post.brief.policy.publish:
            self._require(caller, "publish")
        claimed = approved_by.strip()
        if claimed and claimed != caller.identity:
            # The approval is the owner's consent, and the only identity this
            # service can trust is the authenticated one. A caller that names
            # someone else is approving as them.
            raise PermissionDenied(
                "an approval is recorded against the authenticated caller, "
                f"not against {claimed!r}"
            )
        return self.orchestrator.approve(
            post_id, approved_by=caller.identity, reference=reference
        )

    def publish(self, post_id: str, caller: Caller) -> Post:
        if caller.requires_assertion:
            raise PermissionDenied("the tenant gateway never publishes")
        self._require(caller, "publish")
        self._actionable(post_id, caller)
        return self.orchestrator.publish(post_id)

    def cancel(self, post_id: str, caller: Caller, reason: str = "") -> Post:
        self._require(caller, "write")
        self._actionable(post_id, caller)
        return self.orchestrator.cancel(post_id, reason)

    def retry(self, post_id: str, caller: Caller, reason: str = "") -> Post:
        self._require(caller, "write")
        self._actionable(post_id, caller)
        return self.orchestrator.retry(post_id, reason)

    def restore(self, post_id: str, caller: Caller, reason: str = "") -> Post:
        """Putting an idea back on offer is a person's decision, like approving it."""
        if caller.requires_assertion:
            raise PermissionDenied("the tenant gateway never restores")
        self._require(caller, "approve")
        self._actionable(post_id, caller)
        return self.orchestrator.restore(post_id, restored_by=caller.identity, reason=reason)

    # -- tenant deletion ------------------------------------------------
    def list_tenants(self, caller: Caller) -> list[dict[str, Any]]:
        """The tenants Editorial holds, for the platform's reconciler.

        Same credential rule as `delete_tenant`: a token-map entry carrying
        `admin:tenants`, never the workspace gateway.
        """
        if caller.requires_assertion:
            raise PermissionDenied("the workspace gateway never lists tenants")
        self._require(caller, "admin:tenants")
        return self.store.list_tenants()

    def delete_tenant(self, tenant: str, caller: Caller, *, dry_run: bool = True) -> dict[str, int]:
        """Count (and with apply, delete) everything a tenant owns.

        Only a token-map entry carrying `admin:tenants` may call this. The
        workspace gateway proves a tenant during a request; it is never an
        administrative delete credential, even if its assertion asks for it.
        """
        if caller.requires_assertion:
            raise PermissionDenied("the workspace gateway never deletes tenants")
        self._require(caller, "admin:tenants")
        if not tenant or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", tenant):
            raise NotFound(f"tenant not found: {tenant}")
        active = self.store.tenant_active_posts(tenant, ACTIVE_TENANT_STATES)
        if active:
            raise TenantHasActivePosts(tenant, active)
        post_ids = self.store.tenant_post_ids(tenant)
        artifact_files = self._artifact_file_count(tenant, post_ids)
        if dry_run:
            counts = self.store.tenant_counts(tenant)
            counts["artifact_files"] = artifact_files
            return counts
        try:
            counts = self.store.delete_tenant(tenant, ACTIVE_TENANT_STATES)
        except TenantActivePosts as exc:
            raise TenantHasActivePosts(tenant, exc.count) from exc
        # Artifacts are removed only after the row transaction committed.
        self._remove_tenant_artifacts(tenant, post_ids)
        counts["artifact_files"] = artifact_files
        return counts

    def _tenant_artifact_dir(self, tenant: str, post_id: str = "") -> Path | None:
        root = Path(self.settings.artifact_dir).resolve()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", tenant or ""):
            return None
        folder = (root / tenant).resolve()
        if folder == root or root not in folder.parents:
            return None
        if post_id:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", post_id or ""):
                return None
            folder = (folder / post_id).resolve()
            if root not in folder.parents:
                return None
        return folder

    def _artifact_file_count(self, tenant: str, post_ids: list[str]) -> int:
        total = 0
        for post_id in post_ids:
            folder = self._tenant_artifact_dir(tenant, post_id)
            if folder is not None and folder.is_dir():
                total += sum(1 for item in folder.rglob("*") if item.is_file())
        return total

    def _remove_tenant_artifacts(self, tenant: str, post_ids: list[str]) -> None:
        tenant_dir = self._tenant_artifact_dir(tenant)
        for post_id in post_ids:
            folder = self._tenant_artifact_dir(tenant, post_id)
            if folder is not None and folder.exists():
                shutil.rmtree(folder, ignore_errors=True)
        if tenant_dir is not None and tenant_dir.is_dir():
            try:
                tenant_dir.rmdir()
            except OSError:
                pass

    # -- envelope --------------------------------------------------------
    def envelope(self, post_id: str, caller: Caller) -> dict[str, Any]:
        return generation_envelope(self.get_post(post_id, caller))

    def overview(self, caller: Caller) -> dict[str, Any]:
        """What this service can do for this caller, from its own configuration."""
        voices = sorted(path.stem for path in Path(self.settings.voice_dir).glob("*.json"))
        return {
            "service": "editorial",
            "version": "0.2.0",
            "tenant": caller.tenant,
            "scopes": sorted(caller.scopes),
            "adapters": self.adapters.capabilities(),
            "writers": [self.settings.writer],
            "voices": voices or ["default"],
            "formats": ["article", "page_update", "metadata", "social_copy"],
            "deliverables": list(KINDS),
            "approval": ["none", "auto", "owner"],
            "evidence": ["url", "bundle", "manifest"],
        }


def build(
    settings: Settings,
    *,
    store: Store | None = None,
    registry: Any = None,
) -> tuple[Store, Any, Orchestrator, EditorialService]:
    """Wire the one service. The three faces call this, never their own copy.

    A caller may inject a store or a registry (tests do), but the policy that
    decides what those objects are allowed to do is here, once.
    """
    from .adapters import Registry  # noqa: F401 - documented dependency
    from .providers import candidates as candidate_feed
    from .providers.evidence import EvidenceClient
    from .providers.research import build_discovery_chain
    from .providers.writer import build_writer
    from .providers import llm

    store = store or Store(settings.db_path)
    llm.set_account_observer(store.record_writer_account)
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
        evidence=EvidenceClient.from_settings(settings),
    )
    service = EditorialService(
        store=store, settings=settings, orchestrator=orchestrator, adapters=registry
    )
    return store, registry, orchestrator, service
