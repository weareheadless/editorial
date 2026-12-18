"""Retention integrity across resume, approval, publish and HTTP observation.

These tests reproduce the three stale-evidence gaps with real temporary
stores: a post must not reuse a previous research pass, reuse an already
verified locale, localise a parent, approve, or create a first/new publish
effect when required retained text is missing or corrupt in the Store. They
also pin the positive controls, sourceless formats, historical reads and zero
new writer/delivery calls on refusal.
"""

from __future__ import annotations

import copy
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from editorial import guides
from editorial.adapters.base import receipt
from editorial.api import create_app
from editorial.config import Settings, Token
from editorial.models import (
    Artifact,
    Claim,
    Post,
    PostState,
    Source,
)
from editorial.orchestrator import Orchestrator
from editorial.providers.evidence import EvidenceClient, sources_from_manifest
from editorial.providers.translate import FakeTranslator
from editorial.providers.writer import FakeWriter
from editorial.store import Store

from .conftest import EVIDENCE, make_brief, new_post

TENANT = "demo"
MANIFEST_HASH = "sha256:" + "f" * 64
UPSTREAM = "sha256:" + "2" * 64
QUOTE = (
    "Average condo prices in Tulum fell 48 percent from their 2023 peak, "
    "according to the registry."
)
QUOTE_B = (
    "About 96 percent of registered units are already completed, so the measure "
    "understates supply."
)
DIRECT_TEXT = (
    "Average condo prices in Tulum fell 48 percent from their 2023 peak, "
    "according to the registry."
)


class Killed(BaseException):
    """A process death, not a caught failure."""


class CountingWriter(FakeWriter):
    def __init__(self, kill_locale: str | None = None):
        self.calls: list[str] = []
        self.kill_locale = kill_locale
        self.seen_sources: list[list[tuple[list[str], list[str]]]] = []

    def write(self, *, locale, **kwargs):
        self.calls.append(locale)
        self.seen_sources.append(
            [
                (list(source.passage_ids), list(source.passages))
                for source in kwargs.get("sources") or []
            ]
        )
        if self.kill_locale == locale:
            self.kill_locale = None
            raise Killed()
        return super().write(locale=locale, **kwargs)


class CountingAdapter:
    id = "counting"

    def __init__(self, kill_locale: str | None = None):
        self.calls: list[str] = []
        self.kill_locale = kill_locale

    def describe(self):
        return {"id": self.id, "available": True, "writes": "test"}

    def publish(self, *, post, artifact, destination):
        self.calls.append(artifact.locale)
        if self.kill_locale == artifact.locale:
            self.kill_locale = None
            raise Killed()
        return receipt(
            post=post,
            artifact=artifact,
            adapter=self.id,
            external_id=f"{artifact.locale}-external",
            url=f"https://example.test/{artifact.locale}",
            verified=True,
        )


class CountingTranslator(FakeTranslator):
    def __init__(self):
        self.calls = 0

    def translate(self, *, parent, brief, locale):
        self.calls += 1
        return super().translate(parent=parent, brief=brief, locale=locale)


class FixtureProvider(EvidenceClient):
    def __init__(self, document: dict):
        super().__init__(base_url="https://evidence.example.test", token="provider-token")
        self._document = document
        self.reads = 0

    def read(self, *, tenant: str, manifest_hash: str) -> dict:
        self.reads += 1
        return self._document


def _manifest(*, passages: list[dict] | None = None) -> dict:
    rows = passages or [
        {
            "passageId": "p1",
            "sourceId": "src_prices",
            "url": "https://example.org/tulum-prices",
            "title": "Tulum price correction",
            "publisher": "example.org",
            "fetchedAt": "2026-12-05T04:10:00Z",
            "contentHash": UPSTREAM,
            "quote": QUOTE,
            "internalUseOnly": False,
        }
    ]
    return {
        "schemaVersion": "manifest/1",
        "id": "m_retention_0001",
        "hash": MANIFEST_HASH,
        "tenantId": TENANT,
        "pins": {},
        "business": {},
        "withdrawn": [],
        "passages": rows,
        "conflicts": [],
        "gaps": [],
        "createdAt": "2026-12-08T10:00:00.000Z",
        "expiresAt": "2027-01-07T10:00:00.000Z",
    }


def _manifest_source() -> Source:
    sources, _ = sources_from_manifest(_manifest())
    return sources[0]


def _direct_source(text: str = DIRECT_TEXT) -> Source:
    return Source(
        id="src_direct",
        url="https://example.org/direct",
        title="Direct report",
        sha256="sha256:" + "3" * 64,
        text=text,
        passages=[text],
    )


def _pipeline(
    settings,
    store,
    registry,
    *,
    writer=None,
    adapter: CountingAdapter | None = None,
    provider: FixtureProvider | None = None,
) -> Orchestrator:
    if adapter is not None:
        registry._adapters["counting"] = adapter
    return Orchestrator(
        store=store,
        settings=settings,
        writer=writer or FakeWriter(),
        adapters=registry,
        evidence=provider,
    )


def _manifest_brief(**overrides):
    overrides.setdefault("tenant", TENANT)
    overrides.setdefault("evidence", {"manifest_hash": MANIFEST_HASH, "min_sources": 1})
    return make_brief(**overrides)


def _direct_brief(**overrides):
    overrides.setdefault(
        "evidence", {"bundle_path": str(EVIDENCE), "min_sources": 1}
    )
    return make_brief(**overrides)


def _damage(store: Store, source: Source, *, mode: str) -> None:
    if source.excerpt_digest:
        with store._lock, store._conn:
            if mode == "missing":
                store._conn.execute(
                    "DELETE FROM source_excerpts WHERE digest = ?",
                    (source.excerpt_digest,),
                )
            else:
                store._conn.execute(
                    "UPDATE source_excerpts SET text = ? WHERE digest = ?",
                    ("Corrupted retained text that no longer proves the digest.", source.excerpt_digest),
                )
        return
    with store._lock, store._conn:
        if mode == "missing":
            store._conn.execute(
                "DELETE FROM source_texts WHERE sha256 = ?", (source.sha256,)
            )
        else:
            store._conn.execute(
                "UPDATE source_texts SET text = '' WHERE sha256 = ?", (source.sha256,)
            )


def _safe_refusal(post: Post) -> None:
    assert post.state == PostState.HELD
    ref = post.refusal
    assert ref["decision"] == "refuse"
    assert ref["reason"] == "evidence_unavailable"
    assert ref["retryable"] is False
    assert ref["stage"]
    assert ref["rationale"]
    assert "retained source evidence is missing or corrupt" in post.error
    assert QUOTE not in post.error
    assert QUOTE_B not in post.error
    assert DIRECT_TEXT not in post.error


# -- Store integrity check itself --------------------------------------------


def test_store_integrity_uses_store_metadata_not_cached_text_or_passages(tmp_path):
    store = Store(tmp_path / "editorial.db")
    try:
        source = _manifest_source()
        store.put_sources([source])

        # A Source carrying only identity/digest (no cached text or passages)
        # still proves itself through the Store row's own metadata.
        bare = Source(
            id=source.id,
            url=source.url,
            sha256=source.sha256,
            excerpt_digest=source.excerpt_digest,
        )
        assert store.check_retained_evidence([bare]) == []
        assert store.load_source_text(bare) == QUOTE

        # Cached text/passages are not evidence when the Store row is gone.
        _damage(store, source, mode="missing")
        cached = source.model_copy(deep=True)
        assert cached.text == QUOTE
        issues = store.check_retained_evidence([cached])
        assert [(row["source_id"], row["reason"]) for row in issues] == [
            (source.id, "missing")
        ]
        assert store.load_source_text(cached) == ""

        # Corrupt stored text is caught even while the cached Source looks fine.
        store.put_sources([source])
        _damage(store, source, mode="corrupt")
        issues = store.check_retained_evidence([source])
        assert [(row["source_id"], row["reason"]) for row in issues] == [
            (source.id, "corrupt")
        ]
        assert store.load_source_text(source) == ""

        # Direct legacy source: missing/empty source_texts row is an issue even
        # with cached source.text/passages present.
        direct = _direct_source()
        assert store.check_retained_evidence([direct])[0]["reason"] == "missing"
        store.put_sources([direct])
        assert store.check_retained_evidence([direct]) == []
        _damage(store, direct, mode="corrupt")
        assert store.check_retained_evidence([direct])[0]["reason"] == "corrupt"

        # A genuinely sourceless artifact has no retained-text expectation.
        assert store.check_retained_evidence([]) == []
        assert store.check_retained_evidence([Source(id="meta", url="https://x")]) == []
    finally:
        store.close()


# -- 1. reuse of stored sources ----------------------------------------------


@pytest.mark.parametrize("kind", ["manifest", "direct"])
@pytest.mark.parametrize("mode", ["missing", "corrupt"])
def test_resume_stored_sources_hold_without_writer_or_delivery(
    settings, store, registry, kind, mode
):
    source = _manifest_source() if kind == "manifest" else _direct_source()
    brief = (
        _manifest_brief()
        if kind == "manifest"
        else _direct_brief()
    )
    brief.policy.publish = True
    brief.policy.approval = "none"
    brief.policy.min_words = 40
    brief.policy.fact_check_rounds = 0
    brief.destination.adapter = "counting"
    store.put_sources([source])
    post = Post(
        id=f"post_resume_{kind}_{mode}",
        tenant=TENANT,
        state=PostState.RESEARCHING,
        brief=brief,
        sources=[source.model_copy(deep=True)],
        authority={"publish": True},
    )
    store.create_post(post)
    _damage(store, source, mode=mode)

    writer = CountingWriter()
    adapter = CountingAdapter()
    pipeline = _pipeline(settings, store, registry, writer=writer, adapter=adapter)
    result = pipeline.run(post.id)

    _safe_refusal(result)
    assert result.refusal["stage"] == "resume.sources"
    assert writer.calls == []
    assert adapter.calls == []
    assert result.receipts == []
    # No new external effect and no research/repair fallback.
    assert store_jobs_count(store) == 0


def store_jobs_count(store: Store) -> int:
    return int(store._conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])


@pytest.mark.parametrize("kind", ["manifest", "direct"])
def test_resume_stored_sources_positive_control_drafts_and_delivers_once(
    settings, store, registry, kind
):
    source = _manifest_source() if kind == "manifest" else _direct_source()
    brief = _manifest_brief() if kind == "manifest" else _direct_brief()
    brief.policy.publish = True
    brief.policy.approval = "none"
    brief.policy.min_words = 40
    brief.policy.fact_check_rounds = 0
    brief.destination.adapter = "counting"
    store.put_sources([source])
    post = Post(
        id=f"post_positive_{kind}",
        tenant=TENANT,
        state=PostState.RESEARCHING,
        brief=brief,
        sources=[source.model_copy(deep=True)],
        authority={"publish": True},
    )
    store.create_post(post)

    writer = CountingWriter()
    adapter = CountingAdapter()
    result = _pipeline(
        settings, store, registry, writer=writer, adapter=adapter
    ).run(post.id)

    assert result.state == PostState.PUBLISHED
    assert writer.calls == ["en"]
    assert adapter.calls == ["en"]
    assert len(result.receipts) == 1


# -- 2. already-verified locale shortcut -------------------------------------


@pytest.mark.parametrize("mode", ["missing", "corrupt"])
def test_resume_verified_locale_shortcut_holds_before_reuse(
    settings, store, registry, mode
):
    brief = _manifest_brief(
        locales=["en", "es"],
        destination={"adapter": "counting", "domain": "example.org"},
        policy={
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    provider = FixtureProvider(_manifest())
    writer = CountingWriter(kill_locale="es")
    adapter = CountingAdapter()
    pipeline = _pipeline(
        settings, store, registry, writer=writer, adapter=adapter, provider=provider
    )
    post = new_post(store, brief)
    with pytest.raises(Killed):
        pipeline.run(post.id)

    interrupted = store.get_post(post.id)
    assert interrupted.artifacts["en"].content_hash
    assert interrupted.artifacts["en"].status == "verified"
    assert writer.calls == ["en", "es"]
    source = interrupted.sources[0]
    _damage(store, source, mode=mode)

    writer2 = CountingWriter()
    adapter2 = CountingAdapter()
    resumed = _pipeline(
        settings, store, registry, writer=writer2, adapter=adapter2, provider=provider
    ).run(post.id)

    _safe_refusal(resumed)
    assert writer2.calls == []
    assert adapter2.calls == []
    assert resumed.receipts == []
    # The verified locale's document/hash is preserved for historical reading,
    # but it is no longer presented as verified clearance.
    en = resumed.artifacts["en"]
    assert en.content_hash == interrupted.artifacts["en"].content_hash
    assert en.title == interrupted.artifacts["en"].title
    assert en.status == "held"


def test_resume_verified_locale_shortcut_positive_control_reuses_completed_locale(
    settings, store, registry
):
    brief = _manifest_brief(
        locales=["en", "es"],
        destination={"adapter": "counting", "domain": "example.org"},
        policy={
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    provider = FixtureProvider(_manifest())
    writer = CountingWriter(kill_locale="es")
    adapter = CountingAdapter()
    pipeline = _pipeline(
        settings, store, registry, writer=writer, adapter=adapter, provider=provider
    )
    post = new_post(store, brief)
    with pytest.raises(Killed):
        pipeline.run(post.id)

    writer2 = CountingWriter()
    adapter2 = CountingAdapter()
    resumed = _pipeline(
        settings, store, registry, writer=writer2, adapter=adapter2, provider=provider
    ).run(post.id)

    assert resumed.state == PostState.PUBLISHED
    # The completed English locale was not drafted or verified again.
    assert writer2.calls == ["es"]
    assert adapter2.calls == ["en", "es"]
    assert {row.locale for row in resumed.receipts} == {"en", "es"}


# -- 3. translation parent ---------------------------------------------------


def _guide_parent(store: Store, source: Source) -> Artifact:
    brief = make_brief(tenant=TENANT, locales=["en"])
    post = new_post(store, brief)
    sections = [
        {
            "heading": "Beach",
            "paragraphs": [
                {"text": QUOTE, "source_ids": [source.id]},
                {"text": QUOTE_B, "source_ids": [source.id]},
            ],
        }
    ]
    parent = Artifact(
        id="art_parent",
        post_id=post.id,
        locale="en",
        deliverable="guide",
        role="original",
        title="Tulum guide",
        slug="tulum-guide",
        body_markdown=guides.body_from_sections(sections),
        document={"sections": copy.deepcopy(sections)},
        sources=[source],
        claims=[
            Claim(text=QUOTE, quote=QUOTE, source_id=source.id),
            Claim(text=QUOTE_B, quote=QUOTE_B, source_id=source.id),
        ],
    )
    parent.content_hash = parent.fingerprint()
    store.put_artifact(parent)
    return parent


def _translation_brief(parent_hash: str) -> object:
    brief = make_brief(
        tenant=TENANT,
        locales=["es"],
        deliverable="translation",
        parent_artifact_hash=parent_hash,
        evidence={"min_sources": 1},
        destination={"adapter": "counting", "domain": "example.org"},
        policy={
            "approval": "none",
            "publish": True,
            "min_words": 10,
            "fact_check_rounds": 0,
        },
    )
    return brief


@pytest.mark.parametrize("mode", ["missing", "corrupt"])
def test_translation_parent_missing_or_corrupt_holds_before_translator(
    settings, store, registry, mode
):
    source = _manifest_source()
    store.put_sources([source])
    parent = _guide_parent(store, source)
    _damage(store, source, mode=mode)

    brief = _translation_brief(parent.content_hash)
    post = Post(
        id=f"post_translation_{mode}",
        tenant=TENANT,
        state=PostState.QUEUED,
        brief=brief,
        authority={"publish": True},
    )
    store.create_post(post)
    writer = CountingWriter()
    translator = CountingTranslator()
    adapter = CountingAdapter()
    pipeline = _pipeline(settings, store, registry, writer=writer, adapter=adapter)
    pipeline.translator = translator

    result = pipeline.run(post.id)

    _safe_refusal(result)
    assert result.refusal["stage"] == "translation.parent"
    assert translator.calls == 0
    assert writer.calls == []
    assert adapter.calls == []
    assert result.artifacts == {}
    assert result.receipts == []


def test_translation_parent_positive_control_localises_and_delivers(
    settings, store, registry
):
    source = _manifest_source()
    store.put_sources([source])
    parent = _guide_parent(store, source)
    brief = _translation_brief(parent.content_hash)
    post = Post(
        id="post_translation_ok",
        tenant=TENANT,
        state=PostState.QUEUED,
        brief=brief,
        authority={"publish": True},
    )
    store.create_post(post)
    writer = CountingWriter()
    translator = CountingTranslator()
    adapter = CountingAdapter()
    pipeline = _pipeline(settings, store, registry, writer=writer, adapter=adapter)
    pipeline.translator = translator

    result = pipeline.run(post.id)

    assert result.state == PostState.PUBLISHED
    assert translator.calls == 1
    assert writer.calls == []
    assert adapter.calls == ["es"]
    assert len(result.receipts) == 1


# -- 4. approval after generation --------------------------------------------


@pytest.mark.parametrize("mode", ["missing", "corrupt"])
def test_approval_after_generation_holds_without_approval_or_delivery(
    settings, store, registry, mode
):
    brief = _manifest_brief(
        destination={"adapter": "counting", "domain": "example.org"},
        policy={
            "approval": "owner",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    provider = FixtureProvider(_manifest())
    writer = CountingWriter()
    adapter = CountingAdapter()
    pipeline = _pipeline(
        settings, store, registry, writer=writer, adapter=adapter, provider=provider
    )
    post = Post(
        id=f"post_approval_{mode}",
        tenant=TENANT,
        state=PostState.QUEUED,
        brief=brief,
        authority={"publish": True},
    )
    store.create_post(post)
    generated = pipeline.run(post.id)
    assert generated.state == PostState.AWAITING_APPROVAL
    assert writer.calls == ["en"]
    assert adapter.calls == []
    source = generated.sources[0]
    _damage(store, source, mode=mode)

    approved = pipeline.approve(post.id, approved_by="owner", reference="ok")

    _safe_refusal(approved)
    assert approved.refusal["stage"] == "approval"
    assert approved.approval == {}
    assert approved.receipts == []
    assert adapter.calls == []
    assert writer.calls == ["en"]
    assert approved.artifacts["en"].status == "held"


def test_approval_after_generation_positive_control_approves_and_publishes(
    settings, store, registry
):
    brief = _manifest_brief(
        destination={"adapter": "counting", "domain": "example.org"},
        policy={
            "approval": "owner",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    provider = FixtureProvider(_manifest())
    writer = CountingWriter()
    adapter = CountingAdapter()
    pipeline = _pipeline(
        settings, store, registry, writer=writer, adapter=adapter, provider=provider
    )
    post = Post(
        id="post_approval_ok",
        tenant=TENANT,
        state=PostState.QUEUED,
        brief=brief,
        authority={"publish": True},
    )
    store.create_post(post)
    generated = pipeline.run(post.id)
    assert generated.state == PostState.AWAITING_APPROVAL

    approved = pipeline.approve(post.id, approved_by="owner", reference="ok")

    assert approved.state == PostState.PUBLISHED
    assert approved.approval["approved_by"] == "owner"
    assert adapter.calls == ["en"]
    assert len(approved.receipts) == 1


# -- 5. first/new publish effects and prior receipts -------------------------


@pytest.mark.parametrize("mode", ["missing", "corrupt"])
def test_publish_new_effect_refuses_before_delivery_and_keeps_history(
    settings, store, registry, mode
):
    brief = _manifest_brief(
        destination={"adapter": "counting", "domain": "example.org"},
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    provider = FixtureProvider(_manifest())
    writer = CountingWriter()
    adapter = CountingAdapter()
    pipeline = _pipeline(
        settings, store, registry, writer=writer, adapter=adapter, provider=provider
    )
    post = new_post(store, brief)
    ready = pipeline.run(post.id)
    assert ready.state == PostState.READY
    assert writer.calls == ["en"]
    _damage(store, ready.sources[0], mode=mode)

    refused = pipeline.publish(post.id)

    _safe_refusal(refused)
    assert refused.refusal["stage"] == "publish"
    assert adapter.calls == []
    assert refused.receipts == []
    assert writer.calls == ["en"]
    assert refused.artifacts["en"].content_hash == ready.artifacts["en"].content_hash
    assert refused.artifacts["en"].status == "held"


def test_publish_positive_control_delivers_new_effect_once(
    settings, store, registry
):
    brief = _manifest_brief(
        destination={"adapter": "counting", "domain": "example.org"},
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    provider = FixtureProvider(_manifest())
    writer = CountingWriter()
    adapter = CountingAdapter()
    pipeline = _pipeline(
        settings, store, registry, writer=writer, adapter=adapter, provider=provider
    )
    post = new_post(store, brief)
    ready = pipeline.run(post.id)
    published = pipeline.publish(post.id)

    assert ready.state == PostState.READY
    assert published.state == PostState.PUBLISHED
    assert adapter.calls == ["en"]
    assert len(published.receipts) == 1


def test_publish_missing_excerpt_preserves_prior_receipt_and_stops_new_effect(
    settings, store, registry
):
    brief = _manifest_brief(
        locales=["en", "es"],
        destination={"adapter": "counting", "domain": "example.org"},
        policy={
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    provider = FixtureProvider(_manifest())
    writer = CountingWriter()
    adapter = CountingAdapter(kill_locale="es")
    pipeline = _pipeline(
        settings, store, registry, writer=writer, adapter=adapter, provider=provider
    )
    post = new_post(store, brief)
    with pytest.raises(Killed):
        pipeline.run(post.id)

    interrupted = store.get_post(post.id)
    assert interrupted.state == PostState.PUBLISHING
    assert [row.locale for row in interrupted.receipts] == ["en"]
    assert adapter.calls == ["en", "es"]
    _damage(store, interrupted.sources[0], mode="missing")

    adapter2 = CountingAdapter()
    writer2 = CountingWriter()
    pipeline2 = _pipeline(
        settings, store, registry, writer=writer2, adapter=adapter2, provider=provider
    )
    held = pipeline2.run(post.id)

    _safe_refusal(held)
    assert held.refusal["stage"] == "publish"
    assert adapter2.calls == []
    assert writer2.calls == []
    assert [row.locale for row in held.receipts] == ["en"]
    assert held.artifacts["en"].status == "published"
    assert held.artifacts["es"].status == "held"
    stored = store.get_post(post.id)
    assert [row.locale for row in stored.receipts] == ["en"]
    assert stored.delivery["state"] == "partial"


def test_publish_partial_resume_positive_control_reconciles_and_finishes(
    settings, store, registry
):
    brief = _manifest_brief(
        locales=["en", "es"],
        destination={"adapter": "counting", "domain": "example.org"},
        policy={
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    provider = FixtureProvider(_manifest())
    writer = CountingWriter()
    adapter = CountingAdapter(kill_locale="es")
    pipeline = _pipeline(
        settings, store, registry, writer=writer, adapter=adapter, provider=provider
    )
    post = new_post(store, brief)
    with pytest.raises(Killed):
        pipeline.run(post.id)

    adapter2 = CountingAdapter()
    resumed = _pipeline(
        settings, store, registry, writer=CountingWriter(), adapter=adapter2, provider=provider
    ).run(post.id)

    assert resumed.state == PostState.PUBLISHED
    assert adapter2.calls == ["es"]
    assert [row.locale for row in resumed.receipts] == ["en", "es"]


# -- 6. HTTP generation observation and historical read access ---------------


def _db_snapshot(store: Store) -> dict[str, list[tuple]]:
    tables = (
        "posts",
        "artifacts",
        "jobs",
        "events",
        "receipts",
        "source_excerpts",
        "source_texts",
    )
    snapshot: dict[str, list[tuple]] = {}
    with store._lock:
        for table in tables:
            rows = store._conn.execute(f"SELECT * FROM {table}").fetchall()
            snapshot[table] = [tuple(row) for row in rows]
    return snapshot


def _settings_for(tmp_path: Path, writer: str = "fake") -> Settings:
    settings = Settings(
        db_path=str(tmp_path / "http.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(Path(__file__).resolve().parents[1] / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        writer=writer,
        adapters={"filesystem"},
        tokens={
            "reader": Token(
                token="reader",
                tenant=TENANT,
                scopes={"read", "write", "publish", "approve"},
                actor="jobs",
            )
        },
    )
    settings.ensure_dirs()
    return settings


def _http_brief(**overrides) -> dict:
    body = {
        "tenant": TENANT,
        "destination": {"adapter": "filesystem", "domain": "example.org"},
        "mode": "brief",
        "locales": ["en"],
        "topic": {
            "question": "What changed in Tulum condo prices in 2026?",
            "primary_keyword": "tulum condo prices 2026",
        },
        "evidence": {"bundle_path": str(EVIDENCE), "min_sources": 1},
        "voice": "susi",
        "policy": {
            "approval": "none",
            "publish": False,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
        "idempotency_key": "retention-http-1",
    }
    body.update(overrides)
    return body


@pytest.mark.parametrize("mode", ["missing", "corrupt"])
def test_http_generation_observation_withdraws_stale_clearance_and_keeps_reads(
    tmp_path, mode
):
    settings = _settings_for(tmp_path)
    app = create_app(settings, start_worker=False)
    writer = CountingWriter()
    app.state.orchestrator.writer = writer
    auth = {"authorization": "Bearer reader"}
    with TestClient(app) as client:
        created = client.post("/v1/generations", json=_http_brief(), headers=auth)
        assert created.status_code == 202, created.text
        post_id = created.json()["requestId"]
        assert app.state.worker.run_once() is True
        assert writer.calls == ["en"]

        fresh = client.get(f"/v1/generations/{post_id}", headers=auth).json()
        assert fresh["state"] == "ready"
        assert fresh["outcome"] == "completed"
        assert fresh["artifacts"][0]["status"] == "verified"
        saved_hash = fresh["artifacts"][0]["hash"]
        stored = app.state.store.get_post(post_id)
        source = stored.artifacts["en"].sources[0]
        _damage(app.state.store, source, mode=mode)
        before = _db_snapshot(app.state.store)

        observed = client.get(f"/v1/generations/{post_id}", headers=auth).json()
        assert observed["state"] == "held"
        assert observed["outcome"] == "held"
        assert observed["refusal"]["reason"] == "evidence_unavailable"
        assert observed["refusal"]["retryable"] is False
        assert observed["error"]
        assert "retained source evidence is missing or corrupt" in observed["error"]
        assert observed["artifacts"][0]["status"] == "held"
        assert observed["artifacts"][0]["status"] != "verified"
        assert "publish" not in observed["nextActions"]
        assert "approve" not in observed["nextActions"]
        assert observed["nextActions"] == ["read_artifact"]
        # Observation is read-only: no writer/delivery call and no DB writes or
        # events. The stored post remains truthfully ready/verified.
        assert writer.calls == ["en"]
        assert app.state.store.get_post(post_id).state == PostState.READY
        assert app.state.store.get_post(post_id).artifacts["en"].status == "verified"
        assert _db_snapshot(app.state.store) == before
        repeated = client.get(f"/v1/generations/{post_id}", headers=auth).json()
        assert repeated == observed
        assert _db_snapshot(app.state.store) == before

        # Historical read access keeps the document and its hash readable.
        detail = client.get(f"/v1/posts/{post_id}", headers=auth)
        assert detail.status_code == 200
        artifact = client.get(f"/v1/posts/{post_id}/artifact/en", headers=auth)
        assert artifact.status_code == 200
        body = artifact.json()
        assert body["content_hash"] == saved_hash
        assert body["title"]
        assert body["body_markdown"]

        # The stale READY post cannot be newly published after evidence loss:
        # the publish mutation path persists the refusal and calls no adapter.
        adapter = CountingAdapter()
        app.state.orchestrator.adapters._adapters["filesystem"] = adapter
        refused = client.post(f"/v1/posts/{post_id}/publish", headers=auth)
        assert refused.status_code == 200, refused.text
        refused_body = refused.json()
        assert refused_body["state"] == "held"
        assert refused_body["refusal"]["reason"] == "evidence_unavailable"
        assert refused_body["receipts"] == []
        assert adapter.calls == []
        assert app.state.store.get_post(post_id).state == PostState.HELD
        assert app.state.store.get_post(post_id).artifacts["en"].status == "held"

        # A replay of POST /v1/generations observes held, not fresh clearance.
        replayed = client.post("/v1/generations", json=_http_brief(), headers=auth)
        assert replayed.status_code == 200
        assert replayed.json()["state"] == "held"
        assert replayed.json()["refusal"]["reason"] == "evidence_unavailable"


def test_http_generation_observation_positive_control_keeps_verified_clearance(
    tmp_path,
):
    settings = _settings_for(tmp_path)
    app = create_app(settings, start_worker=False)
    auth = {"authorization": "Bearer reader"}
    with TestClient(app) as client:
        created = client.post("/v1/generations", json=_http_brief(), headers=auth)
        post_id = created.json()["requestId"]
        app.state.worker.run_once()
        observed = client.get(f"/v1/generations/{post_id}", headers=auth).json()
        assert observed["state"] == "ready"
        assert observed["outcome"] == "completed"
        assert observed["artifacts"][0]["status"] == "verified"
        assert "refusal" not in observed
        assert "publish" in observed["nextActions"]


def test_http_published_history_keeps_receipts_when_excerpt_disappears(tmp_path):
    settings = _settings_for(tmp_path)
    app = create_app(settings, start_worker=False)
    auth = {"authorization": "Bearer reader"}
    body = _http_brief(
        policy={
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
        idempotency_key="retention-http-published",
    )
    with TestClient(app) as client:
        created = client.post("/v1/generations", json=body, headers=auth)
        post_id = created.json()["requestId"]
        assert app.state.worker.run_once() is True
        published = client.get(f"/v1/generations/{post_id}", headers=auth).json()
        assert published["state"] == "published"
        assert published["delivery"]["state"] == "delivered"
        stored = app.state.store.get_post(post_id)
        assert len(stored.receipts) == 1
        _damage(app.state.store, stored.artifacts["en"].sources[0], mode="missing")
        before = _db_snapshot(app.state.store)

        observed = client.get(f"/v1/generations/{post_id}", headers=auth).json()
        assert observed["state"] == "published"
        assert observed["outcome"] == "completed"
        assert observed["delivery"]["state"] == "delivered"
        assert observed["delivery"]["receipts"]
        assert observed["refusal"]["reason"] == "evidence_unavailable"
        assert observed["nextActions"] == ["read_artifact"]
        assert all(row["status"] != "verified" for row in observed["artifacts"])
        # Historical published state, receipts and rows are unchanged.
        assert _db_snapshot(app.state.store) == before
        assert len(app.state.store.get_post(post_id).receipts) == 1
        artifact = client.get(f"/v1/posts/{post_id}/artifact/en", headers=auth)
        assert artifact.status_code == 200
        assert artifact.json()["status"] == "published"


def test_sourceless_format_is_not_blocked_by_retention_integrity(
    settings, store, registry
):
    copy_payload = {
        "channel": "facebook_page",
        "representation": "own_service",
        "image": {"asset_id": "photo-1", "provenance": "own_photo"},
        "copy_by_locale": {
            "en": {
                "kicker": "TULUM",
                "headline": "A headline.",
                "subline": "",
                "caption": "A caption that stands on its own and says what the post is about.",
            }
        },
    }
    brief = make_brief(
        format="social",
        social=copy_payload,
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    post = new_post(store, brief)
    result = Orchestrator(
        store=store,
        settings=settings,
        writer=FakeWriter(),
        adapters=registry,
    ).run(post.id)
    assert result.state == PostState.READY
    assert result.artifacts["en"].sources == []
    observed = Orchestrator(
        store=store,
        settings=settings,
        writer=FakeWriter(),
        adapters=registry,
    ).enforce_observed_retention(store.get_post(post.id))
    assert observed.state == PostState.READY
    assert observed.refusal == {}


def test_previous_release_source_excerpts_migrates_columns_and_fails_closed(tmp_path):
    db = tmp_path / "editorial.db"
    source = _manifest_source()
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE source_excerpts (
            digest TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL DEFAULT '',
            url TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL,
            at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO source_excerpts (digest, sha256, url, text, at)"
        " VALUES (?, ?, ?, ?, ?)",
        (
            source.excerpt_digest,
            source.sha256,
            source.url,
            source.text,
            "2026-12-10T00:00:00+00:00",
        ),
    )
    conn.commit()
    conn.close()

    store = Store(db)
    try:
        columns = {
            row["name"]
            for row in store._conn.execute("PRAGMA table_info(source_excerpts)").fetchall()
        }
        assert {"passage_ids", "passages"} <= columns
        # A row written before the table carried self-proving passage metadata
        # cannot prove its digest; integrity fails closed instead of trusting
        # the caller's cached Source.passages/text.
        issues = store.check_retained_evidence([source])
        assert issues == [
            {"source_id": source.id, "store": "source_excerpts", "reason": "corrupt"}
        ]
        assert store.load_source_text(source) == ""
    finally:
        store.close()


@pytest.mark.parametrize("mode", ["missing", "corrupt"])
def test_http_approve_after_generation_holds_without_approval_or_delivery(
    tmp_path, mode
):
    settings = _settings_for(tmp_path)
    app = create_app(settings, start_worker=False)
    adapter = CountingAdapter()
    app.state.orchestrator.adapters._adapters["filesystem"] = adapter
    body = _http_brief(
        policy={
            "approval": "owner",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        }
    )
    auth = {"authorization": "Bearer reader"}
    with TestClient(app) as client:
        created = client.post("/v1/generations", json=body, headers=auth)
        assert created.status_code == 202, created.text
        post_id = created.json()["requestId"]
        assert app.state.worker.run_once() is True
        generated = client.get(f"/v1/generations/{post_id}", headers=auth).json()
        assert generated["state"] == "awaiting_approval"
        assert adapter.calls == []
        stored = app.state.store.get_post(post_id)
        _damage(app.state.store, stored.artifacts["en"].sources[0], mode=mode)

        approved = client.post(
            f"/v1/posts/{post_id}/approve",
            json={"reference": "looks good"},
            headers=auth,
        )
        assert approved.status_code == 200, approved.text
        body_json = approved.json()
        assert body_json["state"] == "held"
        assert body_json["approval"] == {}
        assert body_json["receipts"] == []
        assert body_json["refusal"]["reason"] == "evidence_unavailable"
        assert body_json["refusal"]["retryable"] is False
        assert adapter.calls == []
        assert app.state.store.get_post(post_id).state == PostState.HELD


def test_observed_active_publishing_and_lease_are_not_overwritten(tmp_path):
    settings = _settings_for(tmp_path)
    app = create_app(settings, start_worker=False)
    store = app.state.store
    orchestrator = app.state.orchestrator
    provider = FixtureProvider(_manifest())
    orchestrator.evidence = provider
    writer = CountingWriter()
    orchestrator.writer = writer
    adapter = CountingAdapter(kill_locale="es")
    orchestrator.adapters._adapters["counting"] = adapter
    brief = _manifest_brief(
        locales=["en", "es"],
        destination={"adapter": "counting", "domain": "example.org"},
        policy={
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
    )
    post = new_post(store, brief)
    with pytest.raises(Killed):
        orchestrator.run(post.id)
    interrupted = store.get_post(post.id)
    assert interrupted.state == PostState.PUBLISHING
    assert [row.locale for row in interrupted.receipts] == ["en"]
    assert interrupted.artifacts["en"].status == "published"
    assert interrupted.artifacts["es"].status == "verified"

    # An active worker holds the lease for this post; observation must not
    # overwrite its running job or mutate state/artifacts/events/receipts.
    existing_job = store.job_for_post(post.id)
    assert existing_job is not None
    claimed = store.claim_job(900)
    assert claimed is not None and claimed["id"] == existing_job["id"]
    _damage(store, interrupted.sources[0], mode="missing")
    before = _db_snapshot(store)
    auth = {"authorization": "Bearer reader"}

    with TestClient(app) as client:
        observed = client.get(f"/v1/generations/{post.id}", headers=auth).json()
        assert observed["state"] == "held"
        assert observed["refusal"]["reason"] == "evidence_unavailable"
        assert observed["delivery"]["state"] == "partial"
        assert [row["locale"] for row in observed["delivery"]["receipts"]] == ["en"]
        assert all(row["status"] != "verified" for row in observed["artifacts"])
        assert next(
            row for row in observed["artifacts"] if row["locale"] == "en"
        )["status"] == "published"
        assert observed["nextActions"] == ["read_artifact"]
        assert adapter.calls == ["en", "es"]
        assert writer.calls == ["en", "es"]
        assert _db_snapshot(store) == before
        again = client.get(f"/v1/generations/{post.id}", headers=auth).json()
        assert again == observed
        assert _db_snapshot(store) == before

    stored = store.get_post(post.id)
    assert stored.state == PostState.PUBLISHING
    assert stored.artifacts["es"].status == "verified"
    assert [row.locale for row in stored.receipts] == ["en"]
    job = store.job_for_post(post.id)
    assert job is not None
    assert job["state"] == "running"
    assert job["lease_until"]


def test_resume_restores_manifest_passages_and_ids_when_cached_source_is_corrupt(
    settings, store, registry
):
    source = _manifest_source()
    canonical_ids = list(source.passage_ids)
    canonical_passages = list(source.passages)
    store.put_sources([source])
    tampered = source.model_copy(deep=True)
    tampered.passage_ids = ["p_corrupt"]
    tampered.passages = ["A corrupt cached passage that is not in the Store row."]
    brief = _manifest_brief()
    brief.policy.publish = False
    brief.policy.approval = "none"
    brief.policy.min_words = 40
    brief.policy.fact_check_rounds = 0
    post = Post(
        id="post_cached_passage_corrupt",
        tenant=TENANT,
        state=PostState.RESEARCHING,
        brief=brief,
        sources=[tampered],
        authority={},
    )
    store.create_post(post)
    writer = CountingWriter()
    pipeline = _pipeline(
        settings,
        store,
        registry,
        writer=writer,
        provider=FixtureProvider(_manifest()),
    )
    result = pipeline.run(post.id)
    assert result.state == PostState.READY
    assert writer.seen_sources == [[(canonical_ids, canonical_passages)]]
    artifact = result.artifacts["en"]
    assert [(s.passage_ids, s.passages) for s in artifact.sources] == [
        (canonical_ids, canonical_passages)
    ]
    assert "corrupt cached passage" not in artifact.body_markdown
    assert all(claim.support == "supported" for claim in artifact.claims)


def test_resume_verification_rehydrates_canonical_passages_and_ids(
    settings, store, registry, monkeypatch
):
    from editorial.providers import verify as real_verify

    source = _manifest_source()
    canonical_ids = list(source.passage_ids)
    canonical_passages = list(source.passages)
    store.put_sources([source])
    brief = _manifest_brief()
    brief.policy.publish = False
    brief.policy.approval = "none"
    brief.policy.min_words = 40
    brief.policy.fact_check_rounds = 0
    post = Post(
        id="post_cached_artifact_source_corrupt",
        tenant=TENANT,
        state=PostState.QUEUED,
        brief=brief,
        authority={},
    )
    store.create_post(post)
    writer = CountingWriter()
    pipeline = _pipeline(
        settings,
        store,
        registry,
        writer=writer,
        provider=FixtureProvider(_manifest()),
    )
    calls = {"count": 0}
    original = real_verify.verify

    def dying(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise Killed()
        return original(*args, **kwargs)

    monkeypatch.setattr("editorial.orchestrator.verifier.verify", dying)
    with pytest.raises(Killed):
        pipeline.run(post.id)
    interrupted = store.get_post(post.id)
    assert interrupted.state == PostState.VERIFYING
    assert interrupted.artifacts["en"].status == "draft"

    tampered = interrupted.sources[0].model_copy(deep=True)
    tampered.passage_ids = ["p_corrupt"]
    tampered.passages = ["A corrupt cached passage that is not in the Store row."]
    interrupted.sources[0] = tampered
    artifact = interrupted.artifacts["en"]
    artifact.sources[0] = tampered.model_copy(deep=True)
    store.update_post(interrupted)
    store.put_artifact(artifact)

    resumed = pipeline.run(post.id)
    assert resumed.state == PostState.READY
    assert writer.calls == ["en"]
    stored_artifact = resumed.artifacts["en"]
    assert stored_artifact.status == "verified"
    assert [(s.passage_ids, s.passages) for s in stored_artifact.sources] == [
        (canonical_ids, canonical_passages)
    ]
    assert "corrupt cached passage" not in stored_artifact.body_markdown
    assert all(claim.support == "supported" for claim in stored_artifact.claims)
