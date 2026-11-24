from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from editorial.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _brief(tmp_path: Path) -> Path:
    brief = json.loads((ROOT / "examples" / "brief.json").read_text(encoding="utf-8"))
    brief["evidence"] = {"bundle_path": str(ROOT / "examples" / "evidence.json"), "min_sources": 1}
    brief["idempotency_key"] = "demo-weekly"
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(brief), encoding="utf-8")
    return path


def test_a_second_run_in_the_same_week_reuses_the_post(tmp_path, monkeypatch):
    db = tmp_path / "editorial.db"
    monkeypatch.setenv("EDITORIAL_DB", str(db))
    monkeypatch.setenv("EDITORIAL_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("EDITORIAL_VOICE_DIR", str(ROOT / "voices"))
    monkeypatch.setenv("EDITORIAL_WRITER", "fake")
    monkeypatch.setenv("EDITORIAL_ADAPTERS", "filesystem")
    brief = _brief(tmp_path)

    assert main(["run", str(brief)]) == 0
    assert main(["run", str(brief)]) == 0

    with sqlite3.connect(db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    assert count == 1
