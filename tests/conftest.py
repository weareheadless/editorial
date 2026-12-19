from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from editorial.adapters import Registry
from editorial.config import Settings
from editorial.models import Brief, Post, PostState
from editorial.orchestrator import Orchestrator
from editorial.providers import candidates as candidate_feed
from editorial.providers.writer import FakeWriter
from editorial.store import Store

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "examples" / "evidence.json"


@pytest.fixture(autouse=True)
def _reset_exhausted_providers():
    """A 402/429 remembered by one test must not skip a provider in the next."""
    from editorial.providers import llm

    llm.reset_exhausted_providers()
    yield
    llm.reset_exhausted_providers()


@pytest.fixture(autouse=True)
def _no_host_llm_credentials(tmp_path_factory, monkeypatch):
    """Tests never reach a host key file or the network by accident."""
    monkeypatch.setenv(
        "LLM_KEYS_FILE", str(tmp_path_factory.mktemp("llm") / "missing.env")
    )
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    monkeypatch.delenv("AI_GATEWAY_URL", raising=False)
    monkeypatch.delenv("AI_GATEWAY_TOKEN", raising=False)
    for name in ("OPEN_DESIGN", "OPENCODE", "COMMANDCODE", "OPENROUTER"):
        monkeypatch.delenv(f"LLM_{name}_BASE_URL", raising=False)
        monkeypatch.delenv(f"LLM_{name}_MODEL", raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=str(tmp_path / "editorial.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(ROOT / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        writer="fake",
        adapters={"filesystem"},
        allow_anon=False,
        tokens={},
    )


@pytest.fixture
def store(settings: Settings) -> Store:
    settings.ensure_dirs()
    return Store(settings.db_path)


@pytest.fixture
def registry(settings: Settings) -> Registry:
    return Registry(artifact_dir=settings.artifact_dir, enabled=settings.adapters)


@pytest.fixture
def orchestrator(settings, store, registry) -> Orchestrator:
    return Orchestrator(
        store=store,
        settings=settings,
        writer=FakeWriter(),
        adapters=registry,
        candidate_source=candidate_feed.NoCandidates(),
    )


def make_brief(**overrides) -> Brief:
    data = {
        "tenant": "demo",
        "destination": {"adapter": "filesystem", "site_id": "demo", "domain": "example.org"},
        "mode": "brief",
        "format": "article",
        "locales": ["en"],
        "topic": {
            "question": "What changed in Tulum condo prices in 2026?",
            "angle": "The price correction is real; the rental case is not better.",
            "primary_keyword": "tulum condo prices 2026",
            "cluster": "tulum-prices",
        },
        "evidence": {"bundle_path": str(EVIDENCE), "min_sources": 1},
        "voice": "susi",
        "target": {"mode": "new"},
        "policy": {
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 1,
            "on_unverified": "hold",
        },
        "idempotency_key": f"test-{uuid.uuid4().hex[:8]}",
    }
    data.update(overrides)
    return Brief.model_validate(data)


def new_post(store: Store, brief: Brief) -> Post:
    post = Post(
        id=f"post_{uuid.uuid4().hex[:12]}",
        tenant=brief.tenant,
        state=PostState.QUEUED,
        brief=brief,
    )
    store.create_post(post, idempotency_key=brief.idempotency_key)
    store.enqueue(f"job_{uuid.uuid4().hex[:8]}", post.id)
    return post


def write_bundle(path: Path, sources: list[dict]) -> str:
    path.write_text(json.dumps({"sources": sources}), encoding="utf-8")
    return str(path)
