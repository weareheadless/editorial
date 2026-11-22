"""The editorial contract.

A caller sends a :class:`Brief`. The service stores one :class:`Post` and
publishes one verified :class:`Artifact` per locale. Nothing else is required
to understand what the service did or why.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def slugify(value: str, *, fallback: str = "post") -> str:
    value = (value or "").strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    return value[:90] or fallback


class PostState(str, Enum):
    QUEUED = "queued"
    RESEARCHING = "researching"
    PLANNING = "planning"
    DRAFTING = "drafting"
    VERIFYING = "verifying"
    READY = "ready"
    AWAITING_APPROVAL = "awaiting_approval"
    PUBLISHING = "publishing"
    PUBLISHED = "published"
    HELD = "held"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {
            PostState.PUBLISHED,
            PostState.HELD,
            PostState.FAILED,
            PostState.CANCELLED,
        }


class Target(BaseModel):
    """Where the artifact lands. ``update`` requires an existing identity."""

    mode: Literal["new", "update", "auto"] = "auto"
    url: str = ""
    external_id: str = ""

    @model_validator(mode="after")
    def _update_needs_identity(self) -> "Target":
        if self.mode == "update" and not (self.url or self.external_id):
            raise ValueError("target.mode=update needs target.url or target.external_id")
        return self


class Topic(BaseModel):
    question: str = ""
    angle: str = ""
    primary_keyword: str = ""
    cluster: str = ""
    notes: str = ""


class Business(BaseModel):
    """What CrawlSEO already knows about this site.

    The writer must not be told the business exists; it must use this to write
    for the right reader, in the right subject area. All fields are optional so
    a new tenant can start without a profile.
    """

    name: str = ""
    domain: str = ""
    audience: str = ""
    topics: list[str] = Field(default_factory=list)
    services: list[str] = Field(default_factory=list)
    location: str = ""
    locale: str = ""


class Requirements(BaseModel):
    """The opportunity's instruction, treated as a spec rather than a mood."""

    action: str = ""
    why_now: str = ""
    must_link: list[str] = Field(default_factory=list)


class EvidenceInput(BaseModel):
    source_urls: list[str] = Field(default_factory=list)
    bundle_path: str = ""
    min_sources: int = 1


class Policy(BaseModel):
    approval: Literal["none", "auto", "owner"] = "owner"
    publish: bool = False
    min_words: int = 350
    max_words: int = 1600
    fact_check_rounds: int = 2
    on_unverified: Literal["hold", "strip"] = "hold"
    max_cost_usd: float = 0.75
    deadline_seconds: int = 900

    def total_deadline_seconds(self, locales: int) -> int:
        """How long this post may run, in one place for every caller.

        The work is per locale: each one is extracted, drafted, verified and
        reviewed on its own. A flat wall clock that fits one edition holds a
        two-edition post for half its work, so the deadline is declared per
        locale and multiplied here rather than guessed at each call site.
        """
        return max(1, int(self.deadline_seconds)) * max(1, int(locales))


class Destination(BaseModel):
    adapter: str = "filesystem"
    site_id: str = ""
    domain: str = ""
    config: dict[str, Any] = Field(default_factory=dict)


class Brief(BaseModel):
    tenant: str
    destination: Destination = Field(default_factory=Destination)
    mode: Literal["brief", "pick"] = "brief"
    format: Literal["article", "page_update", "metadata"] = "article"
    locales: list[str] = Field(default_factory=lambda: ["en"])
    topic: Topic = Field(default_factory=Topic)
    business: Business = Field(default_factory=Business)
    requirements: Requirements = Field(default_factory=Requirements)
    evidence: EvidenceInput = Field(default_factory=EvidenceInput)
    voice: str = "default"
    target: Target = Field(default_factory=Target)
    policy: Policy = Field(default_factory=Policy)
    idempotency_key: str = ""
    callback_url: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tenant")
    @classmethod
    def _tenant_required(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("tenant is required")
        return value

    @field_validator("locales")
    @classmethod
    def _locales(cls, value: list[str]) -> list[str]:
        cleaned = []
        for locale in value or ["en"]:
            locale = locale.strip().lower()
            if not re.fullmatch(r"[a-z]{2}(-[a-z]{2})?", locale):
                raise ValueError(f"invalid locale: {locale!r}")
            if locale not in cleaned:
                cleaned.append(locale)
        return cleaned or ["en"]

    @model_validator(mode="after")
    def _brief_is_answerable(self) -> "Brief":
        if self.mode == "brief" and not (self.topic.question or self.topic.primary_keyword):
            raise ValueError("mode=brief needs topic.question or topic.primary_keyword")
        return self


class Source(BaseModel):
    id: str
    url: str = ""
    final_url: str = ""
    title: str = ""
    publisher: str = ""
    published_at: str = ""
    fetched_at: str = ""
    sha256: str = ""
    text: str = Field(default="", exclude=True)
    passages: list[str] = Field(default_factory=list)


class Claim(BaseModel):
    text: str
    quote: str
    source_id: str = ""
    verdict: Literal["pending", "supported", "unsupported", "removed"] = "pending"
    note: str = ""


class Coverage(BaseModel):
    disposition: Literal["new", "update_existing", "no_publish"] = "new"
    existing_post_id: str = ""
    existing_url: str = ""
    similarity: float = 0.0
    rationale: str = ""


class Artifact(BaseModel):
    id: str = ""
    post_id: str = ""
    locale: str = "en"
    revision: int = 1
    status: Literal["draft", "verified", "held", "published"] = "draft"
    title: str = ""
    dek: str = ""
    slug: str = ""
    body_markdown: str = ""
    outline: list[str] = Field(default_factory=list)
    excerpt: str = ""
    meta_title: str = ""
    meta_description: str = ""
    primary_keyword: str = ""
    tags: list[str] = Field(default_factory=list)
    category: str = ""
    quote_pull: str = ""
    sources: list[Source] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    coverage: Coverage = Field(default_factory=Coverage)
    assets: list[dict[str, Any]] = Field(default_factory=list)
    schema_hint: dict[str, Any] = Field(default_factory=dict)
    editorial: dict[str, Any] = Field(default_factory=dict)
    content_hash: str = ""

    def fingerprint(self) -> str:
        """Stable hash of the published surface, not of provenance."""
        payload = {
            "locale": self.locale,
            "title": self.title,
            "dek": self.dek,
            "slug": self.slug,
            "body_markdown": self.body_markdown,
            "excerpt": self.excerpt,
            "meta_title": self.meta_title,
            "meta_description": self.meta_description,
            "primary_keyword": self.primary_keyword,
            "tags": self.tags,
            "quote_pull": self.quote_pull,
            "sources": [
                {"id": s.id, "url": s.url, "sha256": s.sha256} for s in self.sources
            ],
            "assets": self.assets,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def word_count(self) -> int:
        return len(re.findall(r"[A-Za-z0-9'’-]+", self.body_markdown))


class Receipt(BaseModel):
    post_id: str
    locale: str
    adapter: str
    external_id: str = ""
    url: str = ""
    revision: str = ""
    verified: bool = False
    detail: dict[str, Any] = Field(default_factory=dict)
    at: datetime = Field(default_factory=utcnow)


class Candidate(BaseModel):
    """A possible post the service could produce without being asked."""

    id: str
    tenant: str
    question: str
    angle: str = ""
    primary_keyword: str = ""
    cluster: str = ""
    source: str = ""
    score: float = 0.0
    evidence: EvidenceInput = Field(default_factory=EvidenceInput)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Event(BaseModel):
    post_id: str
    type: str
    data: dict[str, Any] = Field(default_factory=dict)
    at: datetime = Field(default_factory=utcnow)


class Job(BaseModel):
    id: str
    post_id: str
    state: str = "queued"
    attempts: int = 0
    lease_until: str = ""
    error: str = ""


class Post(BaseModel):
    id: str
    tenant: str
    state: PostState
    brief: Brief
    artifacts: dict[str, Artifact] = Field(default_factory=dict)
    receipts: list[Receipt] = Field(default_factory=list)
    error: str = ""
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    approval: dict[str, Any] = Field(default_factory=dict)

    def artifact(self, locale: str) -> Artifact | None:
        return self.artifacts.get(locale)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "tenant": self.tenant,
            "state": self.state.value,
            "title": (next(iter(self.artifacts.values())).title if self.artifacts else ""),
            "locales": list(self.artifacts),
            "destination": self.brief.destination.adapter,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "error": self.error,
        }
