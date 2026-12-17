"""Q1 offline producer contract fixtures for the quality wire.

This test module generates the checked-in, sanitized JSON under
``tests/fixtures/quality_wire/`` from the real Editorial pipeline, the real
evidence aggregation and outcome code, ``service.generation_envelope`` and the
artifact readback serialization served by the HTTP artifact endpoint. It never
uses the network, host credentials or a paid model: the deterministic
``FakeWriter`` is used and a missing LLM key file plus an offline socket guard
is installed for the whole run.

Reproduce the checked-in fixtures from the repository root:

    PYTHONPATH=src python3 -m tests.test_quality_wire_contract --write

Check for drift (no writes):

    PYTHONPATH=src python3 -m pytest -q tests/test_quality_wire_contract.py

Layout:
    evidence.json                         sanitized evidence bundle input
    manifest.json                         case index, command and expectations
    completed_verified_en.json            one verified locale (en)
    completed_verified_en_es_419.json     paired verified locales (en, es-419)
    completed_with_gaps_partial_en.json   completed_with_gaps / partial evidence
    unsupported_claims_held_en.json       held with preserved draft / unsupported
    held_needs_input.json                 held with no artifact / needs_input

Each sample pairs the request ``brief`` with the served ``envelope`` and the
per-locale ``artifacts`` readback (``GET /v1/posts/{id}/artifact/{locale}``).
All ids and clocks are fixed; no temporary path, host key or runtime stamp is
written into the fixtures.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from fastapi.testclient import TestClient

from editorial import models, orchestrator as orchestrator_module, store as store_module
from editorial.api import create_app
from editorial.config import Settings, Token
from editorial.models import Brief, Claim, Post, PostState, Source
from editorial.providers import llm, research as research_module
from editorial.providers.writer import FakeWriter

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "quality_wire"
FIXTURE_REL = "tests/fixtures/quality_wire/evidence.json"

SCHEMA_SET = "quality-wire-fixture-set/1"
SCHEMA_SAMPLE = "quality-wire-sample/1"
CLOCK = datetime(2026, 12, 17, 12, 0, 0, tzinfo=timezone.utc)
CLOCK_ISO = "2026-12-17T12:00:00+00:00"
TENANT = "quality-wire-demo"
TOKEN = "quality-wire-reader"
VOICE_DIR = ROOT / "voices"
REPRO_COMMAND = "PYTHONPATH=src python3 -m tests.test_quality_wire_contract --write"
CHECK_COMMAND = "PYTHONPATH=src python3 -m pytest -q tests/test_quality_wire_contract.py"

EVIDENCE_SOURCES = [
    {
        "id": "src_wire_prices",
        "url": "https://evidence.example.test/tulum-prices",
        "title": "Demo Wire: Tulum price correction",
        "publisher": "Demo Wire",
        "published_at": "2026-11-09",
        "text": (
            "Average condo prices in Tulum fell 48 percent from their 2023 peak, "
            "according to the demo dataset. Sales roughly halved over the same "
            "period. Gross rental yields reported by owners sit between 0 and 5 "
            "percent, while monthly condominium fees run about 29 percent above "
            "the comparison market. The dataset covers completed units only and "
            "excludes pre-construction contracts that were never delivered."
        ),
    },
    {
        "id": "src_wire_supply",
        "url": "https://evidence.example.test/tulum-supply",
        "title": "Demo Wire: Tulum supply and registration",
        "publisher": "Demo Wire",
        "published_at": "2026-11-08",
        "text": (
            "No new tourism registrations were recorded for Tulum after August "
            "2026. About 96 percent of registered units are already completed. "
            "The registry does not include projects that are still marketing "
            "lots, so the measure understates supply that is not yet legally "
            "sellable. Buyers should verify a project's registration before "
            "treating a listed price as a market price."
        ),
    },
]


def dump_json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=False) + "\n"


@contextlib.contextmanager
def offline_environment() -> Iterator[None]:
    """No host keys, no image calls, no network and no paid LLM calls."""
    names = (
        "LLM_CHAIN",
        "AI_GATEWAY_URL",
        "AI_GATEWAY_TOKEN",
        "UNSPLASH_ACCESS_KEY",
        "DEEPSEEK_API_KEY",
        "EVIDENCE_PROVIDER_URL",
        "EVIDENCE_PROVIDER_TOKEN",
        "OPENCODE_BASE_URL",
        "OPENCODE_API_KEY",
        "COMMANDCODE_BASE_URL",
        "COMMANDCODE_API_KEY",
        "OPENROUTER_BASE_URL",
        "OPENROUTER_API_KEY",
    )
    saved = {name: os.environ.get(name) for name in names}
    saved_chain = llm.chain
    saved_chat = llm.chat
    saved_connect = socket.socket.connect
    saved_connect_ex = socket.socket.connect_ex
    saved_create = socket.create_connection
    saved_dns = socket.getaddrinfo
    with tempfile.TemporaryDirectory(prefix="quality-wire-llm-") as tmp:
        for name in names:
            os.environ.pop(name, None)
        os.environ["LLM_KEYS_FILE"] = str(Path(tmp) / "missing.env")
        os.environ["EDITORIAL_IMAGES"] = "none"

        def deny_network(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("network is disabled for quality-wire fixtures")

        def deny_chat(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("paid model calls are disabled for quality-wire fixtures")

        socket.socket.connect = deny_network  # type: ignore[method-assign]
        socket.socket.connect_ex = deny_network  # type: ignore[method-assign]
        socket.create_connection = deny_network
        socket.getaddrinfo = deny_network
        llm.chain = lambda *args, **kwargs: []  # type: ignore[assignment]
        llm.chat = deny_chat  # type: ignore[assignment]
        try:
            yield
        finally:
            socket.socket.connect = saved_connect  # type: ignore[method-assign]
            socket.socket.connect_ex = saved_connect_ex  # type: ignore[method-assign]
            socket.create_connection = saved_create
            socket.getaddrinfo = saved_dns
            llm.chain = saved_chain
            llm.chat = saved_chat
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


@contextlib.contextmanager
def fixed_clock(now: datetime = CLOCK) -> Iterator[None]:
    """Every persisted clock in a fixture run is this one instant."""
    targets = (
        (models, "utcnow"),
        (orchestrator_module, "utcnow"),
        (store_module, "utcnow"),
        (research_module, "utcnow"),
    )
    saved = [(module, name, getattr(module, name)) for module, name in targets]
    for module, name, _ in saved:
        setattr(module, name, lambda: now)
    try:
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


@contextlib.contextmanager
def working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def make_brief(case_id: str, **overrides: Any) -> Brief:
    data: dict[str, Any] = {
        "tenant": TENANT,
        "destination": {
            "adapter": "filesystem",
            "site_id": "quality-wire-demo",
            "domain": "demo.example.test",
        },
        "mode": "brief",
        "format": "article",
        "deliverable": "article",
        "locales": ["en"],
        "topic": {
            "question": "What changed in Tulum condo prices in 2026?",
            "angle": "The price correction is real; the rental case is not better.",
            "primary_keyword": "tulum condo prices 2026",
            "cluster": "tulum-prices",
        },
        "business": {
            "name": "Demo Quality Wire",
            "domain": "demo.example.test",
            "audience": "buyers tracking Tulum inventory",
            "topics": ["Tulum condo prices"],
            "services": ["market notes"],
            "location": "Tulum, Mexico",
            "locale": "en",
        },
        "evidence": {
            "bundle_path": FIXTURE_REL,
            "min_sources": 1,
        },
        "voice": "susi",
        "target": {"mode": "new"},
        "policy": {
            "approval": "none",
            "publish": False,
            "min_words": 40,
            "max_words": 1600,
            "fact_check_rounds": 0,
            "on_unverified": "hold",
            "max_cost_usd": 0.75,
            "deadline_seconds": 18000,
        },
        "idempotency_key": f"quality-wire-{case_id}",
    }
    data.update(overrides)
    return Brief.model_validate(data)


def first_sentence(source: Source) -> str:
    passage = (source.passages or [source.text[:600]])[0]
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", passage)
        if len(sentence.strip()) > 40
    ]
    return sentences[0] if sentences else passage[:300]


class ParaphraseWriter(FakeWriter):
    """Authentic quotation with a paraphrase: unassessed, therefore partial."""

    def write(self, *, brief, voice, locale, sources, previous=None, issues=None, omit_sentences=None):
        artifact = super().write(
            brief=brief,
            voice=voice,
            locale=locale,
            sources=sources,
            previous=previous,
            issues=issues,
            omit_sentences=omit_sentences,
        )
        source = artifact.sources[0]
        artifact.claims = [
            Claim(
                text="The market softened considerably after its recent high point.",
                quote=first_sentence(source),
                source_id=source.id,
            )
        ]
        return artifact


class UnsupportedClaimWriter(FakeWriter):
    """A draft with one fabricated figure claim: unsupported, held with draft."""

    def write(self, *, brief, voice, locale, sources, previous=None, issues=None, omit_sentences=None):
        artifact = super().write(
            brief=brief,
            voice=voice,
            locale=locale,
            sources=sources,
            previous=previous,
            issues=issues,
            omit_sentences=omit_sentences,
        )
        if omit_sentences is not None and previous is not None:
            return artifact
        artifact.body_markdown += "\n\nPrices fell 90 percent."
        artifact.claims.append(
            Claim(
                text="Prices fell 90 percent in the demo dataset.",
                quote="Prices fell 90 percent in the demo dataset.",
                source_id=artifact.sources[0].id,
            )
        )
        return artifact


def _settings(work: Path) -> Settings:
    settings = Settings(
        db_path=str(work / "editorial.db"),
        artifact_dir=str(work / "artifacts"),
        voice_dir=str(VOICE_DIR),
        candidate_file=str(work / "candidates.json"),
        prompt_dir=str(work / "prompts"),
        writer="fake",
        adapters={"filesystem"},
        allow_anon=False,
        tokens={
            TOKEN: Token(
                token=TOKEN,
                tenant=TENANT,
                scopes={"read", "write", "publish", "approve"},
                actor="fixture-reader",
            )
        },
    )
    settings.ensure_dirs()
    return settings


def run_case(case_id: str, brief: Brief, writer: FakeWriter, work: Path) -> dict[str, Any]:
    settings = _settings(work)
    app = create_app(settings, start_worker=False)
    store = app.state.store
    post = Post(
        id=f"post_quality_wire_{case_id}",
        tenant=brief.tenant,
        state=PostState.QUEUED,
        brief=brief,
        authority={"publish": False, "actor": "fixture-reader"},
        delivery={"state": "pending"},
        created_at=CLOCK,
        updated_at=CLOCK,
    )
    store.create_post(post, idempotency_key=brief.idempotency_key)
    store.enqueue(f"job_quality_wire_{case_id}", post.id)
    app.state.orchestrator.writer = writer
    completed = app.state.orchestrator.run(post.id)

    headers = {"authorization": f"Bearer {TOKEN}"}
    with TestClient(app) as client:
        envelope_response = client.get(
            f"/v1/generations/{post.id}", headers=headers
        )
        assert envelope_response.status_code == 200, envelope_response.text
        envelope = envelope_response.json()
        artifacts: dict[str, Any] = {}
        for locale in sorted(completed.artifacts):
            response = client.get(
                f"/v1/posts/{post.id}/artifact/{locale}", headers=headers
            )
            assert response.status_code == 200, response.text
            artifacts[locale] = response.json()
    return {
        "brief": brief.model_dump(mode="json"),
        "envelope": envelope,
        "artifacts": artifacts,
        "post_state": completed.state.value,
    }


def case_specs() -> list[dict[str, Any]]:
    return [
        {
            "case_id": "completed_verified_en",
            "description": (
                "One locale, every claim supported: outcome completed, evidence "
                "supported, artifact verified."
            ),
            "brief": make_brief("completed_verified_en", locales=["en"]),
            "writer": FakeWriter(),
        },
        {
            "case_id": "completed_verified_en_es_419",
            "description": (
                "Paired locales en and es-419 drafted from the same evidence: both "
                "artifacts verified, evidence supported, outcome completed."
            ),
            "brief": make_brief(
                "completed_verified_en_es_419", locales=["en", "es-419"]
            ),
            "writer": FakeWriter(),
        },
        {
            "case_id": "completed_with_gaps_partial_en",
            "description": (
                "Authentic quotation attached to a paraphrase: one unassessed "
                "claim, needs_input gap, outcome completed_with_gaps, artifact "
                "incomplete."
            ),
            "brief": make_brief(
                "completed_with_gaps_partial_en",
                locales=["en"],
                topic={
                    "question": "What changed in Tulum condo prices in 2026?",
                    "angle": "A softer market changes which questions a buyer should ask.",
                    "primary_keyword": "tulum condo prices 2026",
                    "cluster": "tulum-prices",
                },
            ),
            "writer": ParaphraseWriter(),
        },
        {
            "case_id": "unsupported_claims_held_en",
            "description": (
                "A fabricated figure claim survives the omission pass: outcome "
                "held with preserved draft, evidence unsupported."
            ),
            "brief": make_brief("unsupported_claims_held_en", locales=["en"]),
            "writer": UnsupportedClaimWriter(),
        },
        {
            "case_id": "held_needs_input",
            "description": (
                "The brief requires five readable sources and the bundle supplies "
                "two: held with no artifact, outcome needs_input, evidence none."
            ),
            "brief": make_brief(
                "held_needs_input",
                locales=["en"],
                evidence={"bundle_path": FIXTURE_REL, "min_sources": 5},
            ),
            "writer": FakeWriter(),
        },
    ]


def build_fixture_files() -> dict[str, dict[str, Any]]:
    """Generate every fixture JSON object without writing to the repository."""
    with tempfile.TemporaryDirectory(prefix="quality-wire-work-") as tmp:
        work = Path(tmp)
        evidence_path = work / FIXTURE_REL
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_document = {"sources": EVIDENCE_SOURCES}
        evidence_path.write_text(dump_json(evidence_document), encoding="utf-8")

        with offline_environment(), fixed_clock(), working_directory(work):
            files: dict[str, dict[str, Any]] = {"evidence.json": evidence_document}
            manifest_cases: list[dict[str, Any]] = []
            for index, spec in enumerate(case_specs()):
                case_id = spec["case_id"]
                run_dir = work / "runs" / case_id
                run_dir.mkdir(parents=True, exist_ok=True)
                result = run_case(case_id, spec["brief"], spec["writer"], run_dir)
                envelope = result["envelope"]
                artifacts = result["artifacts"]
                expectations = {
                    "postState": result["post_state"],
                    "outcome": envelope["outcome"],
                    "artifactsAvailable": envelope["artifactsAvailable"],
                    "evidenceStatus": envelope["evidence"]["status"],
                    "deliveryState": envelope["delivery"]["state"],
                    "locales": sorted(artifacts),
                    "artifactStatuses": {
                        locale: artifact["status"]
                        for locale, artifact in sorted(artifacts.items())
                    },
                    "artifactEvidenceStatuses": {
                        locale: (artifact.get("evidence") or {}).get("status", "")
                        for locale, artifact in sorted(artifacts.items())
                    },
                }
                sample = {
                    "schemaVersion": SCHEMA_SAMPLE,
                    "caseId": case_id,
                    "description": spec["description"],
                    "brief": result["brief"],
                    "envelope": envelope,
                    "artifacts": artifacts,
                    "expect": expectations,
                }
                filename = f"{case_id}.json"
                files[filename] = sample
                manifest_cases.append(
                    {
                        "order": index + 1,
                        "caseId": case_id,
                        "file": filename,
                        "description": spec["description"],
                        "expect": expectations,
                    }
                )

            manifest = {
                "schemaVersion": SCHEMA_SET,
                "producer": {
                    "service": "editorial",
                    "schemaVersion": "generation/1",
                    "artifactDeliverable": "article",
                },
                "offline": True,
                "writer": "fake",
                "clock": CLOCK_ISO,
                "reproducibleCommand": REPRO_COMMAND,
                "driftCheckCommand": CHECK_COMMAND,
                "sanitization": {
                    "clock": "all generated and persisted timestamps fixed to clock",
                    "ids": "post and artifact ids fixed from caseId; no temp path",
                    "bundlePath": FIXTURE_REL,
                    "network": "sockets denied; LLM chain empty; paid chat denied",
                },
                "contractNotes": [
                    "Served serialization: envelope is GET /v1/generations/{id}; each artifact is GET /v1/posts/{id}/artifact/{locale}.",
                    "A held preserved draft (unsupported_claims_held_en) has content_hash empty because the pipeline holds it before hashing; its artifact.evidence is {} while post.evidence carries the aggregate unsupported count, as served.",
                    "A held post with no artifact (held_needs_input) has delivery.state pending from creation, outcome needs_input and evidence.status none.",
                ],
                "files": {
                    "evidence": "evidence.json",
                    "samples": [row["file"] for row in manifest_cases],
                },
                "cases": manifest_cases,
            }
            files["manifest.json"] = manifest
            return files


def write_fixtures() -> dict[str, dict[str, Any]]:
    files = build_fixture_files()
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for filename, payload in files.items():
        (FIXTURE_DIR / filename).write_text(dump_json(payload), encoding="utf-8")
    return files


def test_checked_in_quality_wire_fixtures_match_actual_output():
    expected = build_fixture_files()
    on_disk = sorted(
        path.name
        for path in FIXTURE_DIR.iterdir()
        if path.is_file() and path.suffix == ".json"
    )
    assert on_disk == sorted(expected)

    for filename, payload in expected.items():
        path = FIXTURE_DIR / filename
        assert path.is_file(), f"missing fixture: {filename}"
        text = path.read_text(encoding="utf-8")
        assert json.loads(text) == payload, f"fixture drifted: {filename}"
        assert text == dump_json(payload), f"serialization drifted: {filename}"


def test_fixture_bundle_is_valid_and_references_are_authentic():
    files = build_fixture_files()
    manifest = files["manifest.json"]
    assert manifest["schemaVersion"] == SCHEMA_SET
    assert manifest["offline"] is True
    assert manifest["reproducibleCommand"] == REPRO_COMMAND
    assert len(manifest["cases"]) == 5

    for entry in manifest["cases"]:
        sample = files[entry["file"]]
        assert sample["schemaVersion"] == SCHEMA_SAMPLE
        assert sample["caseId"] == entry["caseId"]
        envelope = sample["envelope"]
        assert envelope["schemaVersion"] == "generation/1"
        assert envelope["requestId"] == f"post_quality_wire_{entry['caseId']}"
        assert envelope["tenant"] == TENANT
        assert envelope["artifactsAvailable"] is (
            bool(sample["artifacts"])
        )
        assert sorted(sample["artifacts"]) == sorted(
            artifact["locale"] for artifact in envelope["artifacts"]
        )
        assert sample["brief"]["evidence"]["bundle_path"] == FIXTURE_REL

        for locale, artifact in sample["artifacts"].items():
            source_ids = {source["id"] for source in artifact["sources"]}
            assert source_ids
            assert all(source["sha256"].startswith("sha256:") for source in artifact["sources"])
            # Source.text is excluded from artifact serialization.
            assert all("text" not in source for source in artifact["sources"])
            assert all(claim["source_id"] in source_ids for claim in artifact["claims"])
            assert artifact["locale"] == locale
            if artifact["content_hash"]:
                restored = models.Artifact.model_validate(artifact)
                assert artifact["content_hash"] == restored.fingerprint()
            if locale in sample["artifacts"]:
                envelope_artifact = next(
                    row for row in envelope["artifacts"] if row["locale"] == locale
                )
                assert envelope_artifact["hash"] == artifact["content_hash"]


def test_fixture_cases_cover_the_contracted_results():
    files = build_fixture_files()
    by_id = {
        entry["caseId"]: files[entry["file"]]
        for entry in files["manifest.json"]["cases"]
    }

    done = by_id["completed_verified_en"]
    assert done["envelope"]["state"] == "ready"
    assert done["envelope"]["outcome"] == "completed"
    assert done["envelope"]["evidence"]["status"] == "supported"
    assert done["envelope"]["evidence"]["unassessed"] == 0
    assert done["envelope"]["evidence"]["unsupported"] == 0
    assert done["envelope"]["delivery"]["state"] == "not_requested"
    assert done["artifacts"]["en"]["status"] == "verified"
    assert done["artifacts"]["en"]["evidence"]["status"] == "supported"
    assert done["artifacts"]["en"]["content_hash"].startswith("sha256:")

    paired = by_id["completed_verified_en_es_419"]
    assert paired["envelope"]["outcome"] == "completed"
    assert paired["envelope"]["evidence"]["status"] == "supported"
    assert sorted(paired["artifacts"]) == ["en", "es-419"]
    assert {a["status"] for a in paired["artifacts"].values()} == {"verified"}
    assert paired["artifacts"]["en"]["content_hash"] != paired["artifacts"]["es-419"]["content_hash"]
    assert set(paired["envelope"]["evidence"]["locales"]) == {"en", "es-419"}

    partial = by_id["completed_with_gaps_partial_en"]
    assert partial["envelope"]["outcome"] == "completed_with_gaps"
    assert partial["envelope"]["evidence"]["status"] == "partial"
    assert partial["envelope"]["evidence"]["unassessed"] >= 1
    assert partial["envelope"]["evidence"]["needs_input"]
    assert partial["envelope"]["evidence"]["needs_input"][0]["why"]
    assert partial["artifacts"]["en"]["status"] == "incomplete"
    assert partial["artifacts"]["en"]["evidence"]["status"] == "partial"
    assert partial["artifacts"]["en"]["content_hash"].startswith("sha256:")

    unsupported = by_id["unsupported_claims_held_en"]
    assert unsupported["envelope"]["state"] == "held"
    assert unsupported["envelope"]["outcome"] == "held"
    assert unsupported["envelope"]["evidence"]["status"] == "unsupported"
    assert unsupported["envelope"]["evidence"]["unsupported"] >= 1
    assert unsupported["artifacts"]["en"]["status"] == "held"
    assert unsupported["artifacts"]["en"]["editorial"]["hold"]["unsupported"]
    assert unsupported["artifacts"]["en"]["content_hash"] == ""
    assert unsupported["envelope"]["nextActions"] == ["retry", "read_artifact"]

    held = by_id["held_needs_input"]
    assert held["envelope"]["state"] == "held"
    assert held["envelope"]["outcome"] == "needs_input"
    assert held["envelope"]["artifactsAvailable"] is False
    assert held["envelope"]["artifacts"] == []
    assert held["artifacts"] == {}
    assert held["envelope"]["evidence"]["status"] == "none"
    assert held["envelope"]["error"]
    assert held["envelope"]["nextActions"] == ["retry", "read_artifact"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="regenerate the checked-in JSON fixtures",
    )
    args = parser.parse_args(argv)
    files = write_fixtures() if args.write else build_fixture_files()
    if args.write:
        print(
            f"wrote {len(files)} fixture files to {FIXTURE_DIR.relative_to(ROOT)}"
        )
    else:
        print(json.dumps(files["manifest.json"], indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
