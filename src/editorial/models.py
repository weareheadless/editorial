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

from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator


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
    """What the caller knows about this site, and where the voice came from.

    The writer must not be told the business exists; it must use this to write
    for the right reader, in the right subject area. All fields are optional so
    a new tenant can start without a profile.

    ``identity`` and ``voice_sample`` are the voice itself, not a description of
    it. A generic house style applied to every tenant produced an article that
    read like a trade journal about a local studio, so the writer is given the
    site's own words instead of adjectives about them.

    ``voice_basis`` says which source produced the voice, because silence is not
    evidence: ``customer_context`` and ``site_copy`` are recorded facts, and
    ``none`` is the writer being told it has no house style to imitate. A writer
    that cannot tell those apart invents a personality and calls it consistency.
    """

    name: str = ""
    domain: str = ""
    audience: str = ""
    topics: list[str] = Field(default_factory=list)
    services: list[str] = Field(default_factory=list)
    location: str = ""
    locale: str = ""
    identity: str = ""
    voice_sample: str = ""
    voice_basis: Literal["customer_context", "site_copy", "none"] = "none"


class Reader(BaseModel):
    """Who the piece serves, where they are, and the decision it informs.

    Case data supplied with the brief so the planner and writer can choose what
    serves this reader rather than summarising everything the research found.
    Empty fields are simply unknown.
    """

    who: str = ""
    place: str = ""
    decision: str = ""


class Requirements(BaseModel):
    """The opportunity's instruction, treated as a spec rather than a mood."""

    action: str = ""
    why_now: str = ""
    must_link: list[str] = Field(default_factory=list)


# How a piece is built. The writer used to be told one shape for every article,
# which is why a local studio's piece came back as eleven identical "Step N"
# sections. Shape is a commissioning decision about this subject, not a format
# the caller declares once and every tenant inherits.
SHAPES = ("how_to", "explainer", "list", "piece")


class Plan(BaseModel):
    """What the piece is, decided before anyone spends money researching it.

    A commission is the assignment editor's answer to "should we run this, and
    as what". The thesis is the sentence the reader should be able to repeat
    afterwards; without one the article is a summary of its sources, which is
    exactly the failure this stage exists to catch.
    """

    shape: Literal["how_to", "explainer", "list", "piece"] = "piece"
    thesis: str = ""
    reader_value: str = ""
    sections: list[str] = Field(default_factory=list)
    why_this_site: str = ""

    @property
    def usable(self) -> bool:
        return bool(self.thesis.strip())


class Verdict(BaseModel):
    """The editor-in-chief's decision on a finished draft.

    ``refuse`` is a publication decision, not a failure: a well-written,
    well-quoted article that says nothing worth reading is the common case this
    has to catch. Only ``evidence_insufficient`` is worth another research pass;
    the rest would produce the same judgement for the same money.
    """

    decision: Literal["accept", "refuse"] = "accept"
    reason: Literal[
        "accepted",
        "out_of_beat",
        "unsupported_by_business",
        "no_distinct_value",
        "no_thesis",
        "evidence_insufficient",
    ] = "accepted"
    rationale: str = ""

    @property
    def refused(self) -> bool:
        return self.decision == "refuse"

    @property
    def retryable(self) -> bool:
        return self.refused and self.reason == "evidence_insufficient"


class Deliverable(str, Enum):
    """The typed documents this service produces.

    A deliverable is a shape, not a pipeline: every kind is generated by the
    same engine and differs in its document schema and its destination. A
    translation is the one kind that names another artifact, because its
    relationship to that artifact is a fact about the work rather than
    something inferred from a list of locales.
    """

    ARTICLE = "article"
    GUIDE = "guide"
    TRANSLATION = "translation"
    NEWSLETTER_EDITION = "newsletter_edition"
    SOCIAL_COPY = "social_copy"
    SITE_COPY = "site_copy"
    COLLECTION_ENTRY = "collection_entry"


class EvidenceInput(BaseModel):
    source_urls: list[str] = Field(default_factory=list)
    bundle_path: str = ""
    # A pinned ``manifest/1`` document, by digest. The service reads it from the
    # evidence provider and drafts from the passages it carries, so the caller
    # no longer has to hand over the pages as well: the brief names evidence it
    # did not fetch. Empty means the older paths (``source_urls``/``bundle_path``
    # or discovery) apply, unchanged.
    manifest_hash: str = ""
    min_sources: int = 1
    # What the caller's research already understands, in its own words: the
    # thesis it reached, the context behind it, the position it takes and the
    # pressure it documents. This is CONTEXT, not a rule book and not a source.
    #
    # The weekly pipeline researches fifteen cities in depth and then used to
    # hand the writer twelve URLs and nothing else, so the writer met a Spanish
    # newspaper page with no English understanding to write from and could only
    # quote it. A writer given the research's own reading has something to say;
    # one given only quotations has only quotations to offer.
    context: str = ""

    @model_validator(mode="after")
    def _one_evidence_source(self) -> "EvidenceInput":
        """One brief, one account of where its evidence came from.

        A caller that names a pinned manifest *and* its own URLs has told the
        service two different things about what the piece may quote. Quietly
        preferring either one writes an article from evidence the other half of
        the brief contradicts, so the request is refused instead.
        """
        self.manifest_hash = (self.manifest_hash or "").strip()
        if not self.manifest_hash:
            return self
        if self.source_urls or self.bundle_path.strip():
            raise ValueError(
                "evidence names a manifest_hash and also source_urls/bundle_path; "
                "a pinned manifest already supplies the evidence, so name one or the other"
            )
        if not self.manifest_hash.startswith("sha256:"):
            raise ValueError(
                "evidence.manifest_hash is the sha256: digest the evidence provider "
                "answered when it composed the manifest"
            )
        return self


class Policy(BaseModel):
    approval: Literal["none", "auto", "owner"] = "owner"
    publish: bool = False
    min_words: int = 350
    max_words: int = 1600
    fact_check_rounds: int = 2
    # What to do when a fact cannot be proved. `hold` stops the post and keeps the
    # draft for a human to read. `strip` used to delete the offending sentence from
    # the body, which was possible while a claim was a copied quotation that could
    # be found and cut. A claim is now the statement the article makes, so there is
    # nothing to locate and nothing that can be safely removed by a regex; the
    # option is gone rather than left looking like it works.
    on_unverified: Literal["hold"] = "hold"
    max_cost_usd: float = 0.75
    # Per-locale wall clock. It must exceed one retried model call across the
    # provider chain (3 providers x 3 x 1800 s + backoff by default), and slow
    # generation should be allowed to run.
    deadline_seconds: int = 18000

    def total_deadline_seconds(self, locales: int) -> int:
        """How long this post may run, in one place for every caller.

        The work is per locale: each one is extracted, drafted, verified and
        reviewed on its own. A flat wall clock that fits one edition holds a
        two-edition post for half its work, so the deadline is declared per
        locale and multiplied here rather than guessed at each call site.
        """
        return max(1, int(self.deadline_seconds)) * max(1, int(locales))


class CollectionSlot(BaseModel):
    """One field of a destination collection, as the destination declares it.

    ``type`` is the destination's own word for it: this document is not a place
    to translate another system's value types, only to keep the slot's identity
    and whether the collection requires it.
    """

    slot: str
    type: str = ""
    required: bool = False


class CollectionSchema(BaseModel):
    """The collection an entry is written for, and the slots it permits.

    A collection entry is one row in someone else's collection, so the schema is
    the caller's declaration rather than the writer's guess: which collection it
    is, which revision of it was read, and which fields it has. An empty slot
    list means the caller named none, and then nothing is closed beyond what the
    destination itself refuses at delivery.
    """

    id: str = ""
    revision: str = ""
    slots: list[CollectionSlot] = Field(default_factory=list)


class Destination(BaseModel):
    adapter: str = "filesystem"
    site_id: str = ""
    domain: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    # The collection a `collection_entry` is written for. Absent for every other
    # deliverable kind, and absent when a caller has not read the destination's
    # schema yet — never filled in here.
    collection: CollectionSchema | None = None


class SocialImage(BaseModel):
    """The one asset a social post carries, and where it came from.

    A named project must never be illustrated with a photograph of something
    else, so provenance is a declaration the caller makes and the verifier
    checks — not a note in a caption.
    """

    asset_id: str = ""
    provenance: Literal["own_photo", "generic_location", "none"] = "none"
    credit: str = ""
    alt: str = ""


class SocialFact(BaseModel):
    """A short statement a cover may set, and the page it came from.

    A fact is not prose: it is a claim in cover-line clothing, so it keeps the
    source it was drawn from. A fact with no source is an assertion.
    """

    text: str
    source_url: str = ""


class SocialCopy(BaseModel):
    """The strings that may appear on the image, plus the caption."""

    kicker: str = ""
    headline: str
    subline: str = ""
    caption: str = ""
    # Short statements the cover may set as cover lines. Each has to be grounded
    # in a supported claim: a cover line is where a price gets invented.
    facts: list[SocialFact] = Field(default_factory=list, max_length=4)

    def on_image(self) -> list[str]:
        return [value for value in (self.kicker, self.headline, self.subline) if value.strip()]


class SocialClaim(BaseModel):
    """A claim the post makes, already checked by whoever supplied the brief.

    The default verdict is ``unsupported``: a claim that arrives without an
    explicit verdict is refused rather than published on trust.
    """

    text: str
    quote: str = ""
    source_url: str = ""
    source_sha256: str = ""
    verdict: Literal["supported", "unsupported", "removed"] = "unsupported"


class SocialBrief(BaseModel):
    """A post instead of an article. Same verification, different surface."""

    channel: Literal["facebook_page", "instagram"] = "facebook_page"
    copy_by_locale: dict[str, SocialCopy] = Field(default_factory=dict)
    # One to three images, each with its own provenance. A cover may use them
    # together; a second image is a second source, never an illustrator's prop.
    images: list[SocialImage] = Field(default_factory=list)
    image: SocialImage = Field(default_factory=SocialImage)
    representation: Literal["represented", "own_service", "commentary", "unrepresented"] = "commentary"
    subject: str = ""
    # The page this post promotes. When set, a cover line may only state what
    # that page says; the post is about a page, not a topic in the abstract.
    page_url: str = ""
    claims: list[SocialClaim] = Field(default_factory=list)
    # The research the writer was given. A post built on research states things no
    # single page says, so checking it against the page's claims alone fails true
    # sentences. This is the same material the writer saw, with its source.
    research: list[SocialClaim] = Field(default_factory=list)

    def all_images(self) -> list[SocialImage]:
        return self.images or [self.image]


class Brief(BaseModel):
    tenant: str
    destination: Destination = Field(default_factory=Destination)
    mode: Literal["brief", "pick"] = "brief"
    format: Literal["article", "page_update", "metadata", "social"] = "article"
    # Which typed document the caller is asking for. Empty means "decide from
    # `format`", so every caller written before deliverables existed keeps its
    # meaning. A translation must name the artifact it translates; the locales
    # list is never read as a relationship.
    deliverable: Literal[
        "article",
        "guide",
        "translation",
        "newsletter_edition",
        "social_copy",
        "site_copy",
        "collection_entry",
        "",
    ] = ""
    parent_artifact_hash: str = ""
    locales: list[str] = Field(default_factory=lambda: ["en"])
    topic: Topic = Field(default_factory=Topic)
    business: Business = Field(default_factory=Business)
    reader: Reader = Field(default_factory=Reader)
    requirements: Requirements = Field(default_factory=Requirements)
    evidence: EvidenceInput = Field(default_factory=EvidenceInput)
    voice: str = "default"
    target: Target = Field(default_factory=Target)
    social: SocialBrief = Field(default_factory=SocialBrief)
    policy: Policy = Field(default_factory=Policy)
    idempotency_key: str = ""
    callback_url: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tenant")
    @classmethod
    def _tenant_required(cls, value: str) -> str:
        """A tenant is an identifier, not a path fragment.

        It is used to build the directory an artifact lands in, so a value like
        ``../../etc`` is a path escape rather than an unusual customer. The
        adapter re-checks containment; this is the first door.
        """
        value = value.strip()
        if not value:
            raise ValueError("tenant is required")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}", value):
            raise ValueError(
                "tenant must be one path-safe identifier: letters, digits, '.', '_' or '-', "
                "starting with a letter or digit"
            )
        return value

    @field_validator("locales")
    @classmethod
    def _locales(cls, value: list[str]) -> list[str]:
        """A language tag, lowercased, as far as it can be spelled in a directory name.

        The wire form is lowercase because every artifact path and every stored
        locale is built from it. The shape is BCP 47's language-region-script
        core: a language of two or three letters and up to three subtags of
        letters or digits. That is what lets ``es-419``, the Spanish this
        business actually publishes, travel as itself instead of collapsing to
        ``es`` and losing its region. Anything that could not be a tag — a path
        fragment, an underscore, a single letter — is still refused.
        """
        cleaned = []
        for locale in value or ["en"]:
            locale = locale.strip().lower()
            if not re.fullmatch(r"[a-z]{2,3}(-[a-z0-9]{2,8}){0,3}", locale):
                raise ValueError(f"invalid locale: {locale!r}")
            if locale not in cleaned:
                cleaned.append(locale)
        return cleaned or ["en"]

    @property
    def kind(self) -> str:
        """The deliverable this brief asks for, explicit or implied by format."""
        if self.deliverable:
            return self.deliverable
        if self.format == "social":
            return Deliverable.SOCIAL_COPY.value
        if self.format in {"page_update", "metadata"}:
            return Deliverable.SITE_COPY.value
        return Deliverable.ARTICLE.value

    @property
    def artifact_kind(self) -> str:
        """The shape the artifact takes; a translation takes its target's shape."""
        if self.deliverable and self.deliverable != Deliverable.TRANSLATION.value:
            return self.deliverable
        if self.format == "social":
            return Deliverable.SOCIAL_COPY.value
        if self.format in {"page_update", "metadata"}:
            return Deliverable.SITE_COPY.value
        return Deliverable.ARTICLE.value

    @model_validator(mode="after")
    def _brief_is_answerable(self) -> "Brief":
        if self.deliverable == Deliverable.TRANSLATION.value:
            if not self.parent_artifact_hash.strip():
                raise ValueError(
                    "deliverable=translation names the artifact it translates in "
                    "parent_artifact_hash; a locale list is not a relationship"
                )
            if len(self.locales) != 1:
                raise ValueError(
                    "a translation produces exactly one locale; declare it, do not infer it"
                )
        if self.format == "social" or self.kind == Deliverable.SOCIAL_COPY.value:
            # Editorial verifies and drafts social copy; it never publishes it.
            # The refusal is the same whether the caller spells the request as
            # `format=social` or as `deliverable=social_copy`, because it is a
            # statement about the surface, not about the field that named it.
            if self.policy.publish:
                raise ValueError("format=social is never published by editorial")
            # Copy the caller supplied is verified; a locale it did not supply is
            # drafted by the writer, and a writer with no subject would guess at
            # one. Same rule as mode=brief, refused here rather than after a paid
            # draft comes back about something nobody asked for.
            missing = [
                locale for locale in self.locales if locale not in self.social.copy_by_locale
            ]
            if missing and not (self.topic.question.strip() or self.topic.primary_keyword.strip()):
                raise ValueError(
                    f"format=social is missing copy for {missing}; a locale that will "
                    "be written needs a subject: set topic.question or "
                    "topic.primary_keyword"
                )
            return self
        if self.mode == "brief" and not (self.topic.question or self.topic.primary_keyword):
            raise ValueError("mode=brief needs topic.question or topic.primary_keyword")
        if self.deliverable == Deliverable.COLLECTION_ENTRY.value:
            # A collection entry is a field list: the slots are the deliverable,
            # and there is no body to fall back on. The destination's schema
            # arrives in the assignment — structurally in `destination.collection`
            # when the caller read it, or named in prose in `topic.notes` /
            # `requirements.action` — so a brief that names none of them would ask
            # the writer to guess the collection. Same class of requirement as
            # `mode=brief` needing a question, and the same place: refuse it at
            # submission, not after a paid draft comes back empty.
            declared = self.destination.collection
            if not (
                self.topic.notes.strip()
                or self.requirements.action.strip()
                or (declared is not None and declared.slots)
            ):
                raise ValueError(
                    "deliverable=collection_entry needs its field list: declare the "
                    "destination's slots in destination.collection, topic.notes or "
                    "requirements.action"
                )
        return self


EXCERPT_DIGEST_VERSION = "excerpt/1"

# Retained passage bounds.  The stored ``research-run/1`` source excerpt keeps
# its own 2000-code-point contract in the research adapter; these bounds apply
# to the passages handed to the writer and independent checks, which may also
# carry exact companion support quotes.  They are code points (``len(str)``).
PASSAGE_COUNT_LIMIT = 500
PASSAGE_CHAR_LIMIT = 12_000
PASSAGE_TOTAL_CHAR_LIMIT = 240_000


def compute_excerpt_digest(
    passage_ids: list[str], passages: list[str], text: str
) -> str:
    """Versioned digest of one source's exact retained excerpt.

    ``Source.sha256`` stays the upstream document's identity.  A manifest can
    select different passage subsets from the same document in two executions,
    so the retained text needs its own key: the canonical ordered passage
    id/text pairs plus the exact stored text (including its framing).  The
    version is part of both the payload and the returned prefix so a future
    framing change cannot silently collide with rows stored by this version.
    """
    pairs: list[dict[str, str]] = []
    for index in range(max(len(passages), len(passage_ids))):
        pairs.append(
            {
                "passageId": passage_ids[index] if index < len(passage_ids) else "",
                "text": passages[index] if index < len(passages) else "",
            }
        )
    payload = {
        "schemaVersion": EXCERPT_DIGEST_VERSION,
        "storedText": text,
        "passages": pairs,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return f"{EXCERPT_DIGEST_VERSION}:sha256:" + hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


class Source(BaseModel):
    id: str
    url: str = ""
    final_url: str = ""
    title: str = ""
    publisher: str = ""
    published_at: str = ""
    fetched_at: str = ""
    # The upstream document's identity.  Manifest excerpts do not replace it.
    sha256: str = ""
    text: str = Field(default="", exclude=True)
    passages: list[str] = Field(default_factory=list)
    # The manifest's own id for each passage, aligned with ``passages``. A guide
    # paragraph rests on a *passage*, and ``sourceId`` alone cannot tell two
    # passages of one page apart; an empty entry is a passage with no id (every
    # source read through the URL or bundle paths has none).
    passage_ids: list[str] = Field(default_factory=list)
    # Optional digest of the exact ordered passage ids/texts and stored text
    # framing, set on manifest-derived sources and used as their source_texts
    # key.  Empty means the older/direct path keyed by ``sha256``.
    excerpt_digest: str = ""

    @model_serializer(mode="wrap")
    def _omit_empty_excerpt_digest(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and not self.excerpt_digest:
            data.pop("excerpt_digest", None)
        return data


class Claim(BaseModel):
    """A factual statement the article makes, and how far it was checked.

    ``quote`` is optional provenance. Two questions that used to be one are now
    kept apart:

    * ``quote_status`` is about the quotation's *authenticity*: is the passage
      the writer supplied actually in the document it names, read in this run?
    * ``support`` is about *semantic support*: does that document establish the
      statement? It is ``supported`` only when the statement itself appears in
      the document. Figures matching is not support — "15 percent" in a page
      about units is not a page about prices — so a claim whose numbers line up
      but whose sentence is not in the source is ``unassessed``, not
      ``supported``. An English sentence written from Spanish reporting is the
      honest case for that verdict.

    ``verdict`` stays as the publish-facing roll-up: ``unsupported`` holds a
    post, ``unassessed`` is recorded as a gap and never as a verified success.
    """

    text: str
    quote: str = ""
    source_id: str = ""
    verdict: Literal["pending", "supported", "unsupported", "unassessed", "removed"] = "pending"
    note: str = ""
    quote_status: Literal["none", "verbatim", "absent"] = "none"
    support: Literal["supported", "unsupported", "unassessed"] = "unassessed"


class SocialArtifact(BaseModel):
    """What editorial verified, before any renderer touches it."""

    channel: Literal["facebook_page", "instagram"] = "facebook_page"
    locale: str = "en"
    kicker: str = ""
    headline: str = ""
    subline: str = ""
    caption: str = ""
    facts: list[SocialFact] = Field(default_factory=list)
    page_url: str = ""
    image: SocialImage = Field(default_factory=SocialImage)
    images: list[SocialImage] = Field(default_factory=list)
    representation: Literal["represented", "own_service", "commentary", "unrepresented"] = "commentary"
    subject: str = ""
    claims: list[SocialClaim] = Field(default_factory=list)
    # The research the writer wrote from. Carried through so the gate checks the
    # post against the same material instead of a narrower one.
    research: list[SocialClaim] = Field(default_factory=list)
    # Figures the writer printed with no cited line behind them. Recorded for a
    # reader, not a reason to refuse the post.
    uncited: list[dict] = Field(default_factory=list)

    def on_image(self) -> list[str]:
        return [value for value in (self.kicker, self.headline, self.subline) if value.strip()]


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
    status: Literal[
        "draft",
        "verified",
        "incomplete",
        "held",
        "published",
        "reviewed",
        "needs_reporting",
        "failed",
    ] = "draft"
    # Which typed document this is, and whether it stands on its own or is a
    # localisation of another artifact. A localisation names its parent's content
    # hash; the pair is never inferred from the locale list.
    deliverable: str = "article"
    role: Literal["original", "localisation"] = "original"
    parent_hash: str = ""
    document: dict[str, Any] = Field(default_factory=dict)
    # What the evidence checks established for this artifact, kept when it is
    # published. A destination receipt must not overwrite the fact that an
    # assertion was unassessed.
    evidence: dict[str, Any] = Field(default_factory=dict)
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
    social: SocialArtifact | None = None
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
            "social": self.social.model_dump() if self.social else None,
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
    # A typed refusal: which stage declined the piece and why. Empty unless the
    # post was held by an editorial decision rather than an outage.
    refusal: dict[str, Any] = Field(default_factory=dict)
    # Four things that used to be one status. They answer different questions,
    # and collapsing them is how a preserved draft becomes a "verified success"
    # or a delivered post hides an unsupported assertion:
    #   - artifact availability is `artifacts` being non-empty;
    #   - `outcome` is the generation outcome;
    #   - `evidence` is what the checks could and could not establish;
    #   - `delivery` is what a destination received.
    outcome: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)
    delivery: dict[str, Any] = Field(default_factory=dict)
    # The capabilities the creating caller held. Persisted so a resumed job does
    # not gain a permission the caller never had.
    authority: dict[str, Any] = Field(default_factory=dict)
    # The sources this post read, kept so a resume after a killed worker does not
    # pay for the research twice. Their text lives in `source_texts` by hash.
    sources: list[Source] = Field(default_factory=list)
    # Where the evidence came from, when it was not the service's own read: the
    # pinned manifest's digest, the revisions it pinned and the gaps it carried.
    # A generation result is traceable to the exact composition it was written
    # from, not to "whatever the provider said that week".
    evidence_source: dict[str, Any] = Field(default_factory=dict)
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
            "outcome": self.outcome,
            "title": (next(iter(self.artifacts.values())).title if self.artifacts else ""),
            "locales": list(self.artifacts),
            "destination": self.brief.destination.adapter,
            "refusal": dict(self.refusal),
            "evidence": dict(self.evidence),
            "delivery": dict(self.delivery),
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "error": self.error,
        }
