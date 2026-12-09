"""The envelope API: one generation, four results, byte-identical replay.

`POST /v1/generations`, `GET /v1/generations/{id}` and cancel are the same queue
the post endpoints use, with the outcome, evidence and delivery kept as separate
fields. A replay returns the stored result itself, not a pointer to it.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from editorial.api import create_app
from editorial.config import Settings, Token

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "examples" / "evidence.json"


def _settings(tmp_path: Path) -> Settings:
    settings = Settings(
        db_path=str(tmp_path / "generations.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(ROOT / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        writer="fake",
        adapters={"filesystem"},
        tokens={
            "app": Token(
                token="app",
                tenant="demo",
                scopes={"read", "write", "publish", "approve"},
                actor="site-agent",
            )
        },
    )
    settings.ensure_dirs()
    return settings


def _body(*, publish: bool = True, key: str = "gen-1") -> dict:
    return {
        "tenant": "demo",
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
            "publish": publish,
            "min_words": 40,
            "fact_check_rounds": 0,
        },
        "idempotency_key": key,
    }


def _canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def test_a_generation_separates_outcome_evidence_and_delivery(tmp_path):
    app = create_app(_settings(tmp_path), start_worker=False)
    with TestClient(app) as client:
        auth = {"authorization": "Bearer app"}
        created = client.post("/v1/generations", json=_body(), headers=auth)
        assert created.status_code == 202, created.text
        envelope = created.json()
        assert envelope["schemaVersion"] == "generation/1"
        assert envelope["artifactsAvailable"] is False
        assert envelope["outcome"] is None
        assert envelope["delivery"]["state"] == "pending"

        assert app.state.worker.run_once() is True
        finished = client.get(
            f"/v1/generations/{envelope['requestId']}", headers=auth
        ).json()
        assert finished["state"] == "published"
        assert finished["outcome"] == "completed"
        assert finished["artifactsAvailable"] is True
        assert finished["artifacts"][0]["hash"].startswith("sha256:")
        assert finished["artifacts"][0]["deliverable"] == "article"
        assert finished["evidence"]["status"] == "supported"
        assert finished["delivery"]["state"] == "delivered"
        assert finished["nextActions"]


def test_a_replay_returns_the_stored_result_byte_identically(tmp_path):
    app = create_app(_settings(tmp_path), start_worker=False)
    with TestClient(app) as client:
        auth = {"authorization": "Bearer app"}
        first = client.post("/v1/generations", json=_body(), headers=auth)
        assert first.status_code == 202
        request_id = first.json()["requestId"]
        app.state.worker.run_once()

        one = client.get(f"/v1/generations/{request_id}", headers=auth).json()
        two = client.get(f"/v1/generations/{request_id}", headers=auth).json()
        assert _canonical(one) == _canonical(two)

        replay = client.post("/v1/generations", json=_body(), headers=auth)
        assert replay.status_code == 200
        assert _canonical(replay.json()) == _canonical(one)


def test_cancel_is_an_outcome_of_its_own(tmp_path):
    app = create_app(_settings(tmp_path), start_worker=False)
    with TestClient(app) as client:
        auth = {"authorization": "Bearer app"}
        created = client.post(
            "/v1/generations", json=_body(publish=False, key="gen-cancel"), headers=auth
        )
        request_id = created.json()["requestId"]
        cancelled = client.post(
            f"/v1/generations/{request_id}/cancel",
            json={"reason": "the commission was withdrawn"},
            headers=auth,
        )
        assert cancelled.status_code == 200, cancelled.text
        body = cancelled.json()
        assert body["state"] == "cancelled"
        assert body["outcome"] == "cancelled"
        assert body["artifactsAvailable"] is False
        assert body["nextActions"] == []


def test_a_generation_read_is_tenant_scoped(tmp_path):
    settings = _settings(tmp_path)
    settings.tokens["other"] = Token(token="other", tenant="somebody", scopes={"read"})
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        created = client.post(
            "/v1/generations",
            json=_body(publish=False, key="gen-tenant"),
            headers={"authorization": "Bearer app"},
        )
        request_id = created.json()["requestId"]
        other = client.get(
            f"/v1/generations/{request_id}",
            headers={"authorization": "Bearer other"},
        )
        assert other.status_code == 404
