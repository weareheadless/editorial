"""Offline tests for the Dec 7 publication-disabled preflight/replay harness.

These are disposable harness tests. They do not call a model, network, live
service, writer or destination. They prove that missing real inputs fail
closed, that fake writers/review transports are refused, and that the real
commissioning adapter + opt-in HTTP contract are wired without publishing.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tests import dec7_replay
from tests.dec7_bounded_transport import (
    BoundedSingleUseTransport,
    canonical_request,
    read_record_events,
    request_digest,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "research_api" / "findings_independent_provenance.json"
PINNED_MODEL = "recording-offline"


class _TrustedCounter:
    """Offline trusted input-token counter invoked on the exact request text."""

    def __init__(self, bound: int | None = None):
        self.bound = bound
        self.canonical_requests: list[str] = []
        self.bounds: list[int] = []

    def __call__(self, canonical: str) -> int:
        parsed = json.loads(canonical)
        assert set(parsed) == {"system", "user", "payload", "model"}
        self.canonical_requests.append(canonical)
        value = (
            self.bound
            if self.bound is not None
            else max(8000, len(canonical.encode("utf-8")))
        )
        self.bounds.append(value)
        return value


def _valid_response(payload: dict, *, prompt_tokens: int = 900, completion_tokens: int = 700):
    return {
        "model": PINNED_MODEL,
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": json.dumps(payload)},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _bounded_transport(tmp_path, inner, *, name="run-record.jsonl", counter=None, **overrides):
    if counter is None:
        counter = _TrustedCounter()
    kwargs = {
        "inner": inner,
        "run_record_path": tmp_path / name,
        "pinned_model": PINNED_MODEL,
        "input_token_counter": counter,
        "max_output_tokens": 24000,
        "input_rate_units_per_token": 2,
        "output_rate_units_per_token": 10,
        "approved_ceiling_units": 5_000_000,
    }
    kwargs.update(overrides)
    return BoundedSingleUseTransport(**kwargs)


@pytest.fixture(autouse=True)
def _deny_network(monkeypatch):
    def deny(*_args, **_kwargs):
        raise AssertionError("network call is forbidden in Dec 7 replay tests")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


def _required_names() -> set[str]:
    return {
        row["name"]
        for row in dec7_replay.required_input_specs(dec7_replay.load_descriptor())
    }


def test_preflight_fails_closed_when_all_real_inputs_are_missing(tmp_path, monkeypatch):
    inputs = tmp_path / "no-real-inputs"
    work = tmp_path / "disposable-work"
    inputs.mkdir()

    # Preflight must not even construct a Store, writer or model call.
    from editorial import store as store_module
    from editorial.providers import writer as writer_module

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preflight must not touch storage or build a writer")

    monkeypatch.setattr(store_module.Store, "__init__", forbidden)
    monkeypatch.setattr(writer_module, "build_writer", forbidden)

    report = dec7_replay.preflight(inputs, work_dir=work)

    assert report["schema"] == "dec7-replay-preflight/1"
    assert report["status"] == "blocked"
    assert report["publication_disabled"] is True
    assert report["reference_article"]["url"] == (
        "https://www.susimacdonald.com/post/"
        "quintana-roo-irregular-developments-playa-del-carmen-buyers"
    )
    assert report["reference_article"]["voice"] == "susi"
    assert "tenant" not in report["reference_article"]
    assert report["execution_scope"] is None
    assert report["readiness"]["disposable_scope_ok"] is False
    assert {row["name"] for row in report["missing_inputs"]} == _required_names()
    assert len(report["missing_inputs"]) == len(_required_names())
    assert all(row["present"] is False for row in report["input_checks"])
    assert report["readiness"]["real_inputs_present"] is False
    assert report["readiness"]["commissioning_contract_ok"] is False
    assert report["readiness"]["paid_execution_allowed"] is False
    assert report["outputs"] == {
        "article_generated": False,
        "artifact_written": False,
        "published": False,
        "adapter_calls": 0,
        "model_calls": 0,
    }
    assert report["isolation"]["service_db_accessed"] is False
    assert report["isolation"]["network_called"] is False
    assert report["isolation"]["model_called"] is False
    codes = {row["code"] for row in report["blockers"]}
    assert "disposable_scope_required" in codes
    assert "independent_review_model_transport_missing" in codes
    assert "max_cost_usd_not_enforced" in codes
    assert "commissioning_provider_not_wired_in_service" in codes
    assert not work.exists()
    # The report is JSON-serialisable and names exact model path + cost bounds.
    json.dumps(report)
    paths = report["model_call_paths"]
    assert paths["writer"]["factory"] == "editorial.providers.writer.OpenAIWriter"
    assert "model_transport" in paths["writer"]["replay_path"]
    assert paths["independent_review"]["production_model_transport"] is None
    assert report["cost_limits"]["monetary"]["enforced"] is False
    assert report["cost_limits"]["monetary"]["policy_max_cost_usd"] == 0.75
    assert report["cost_limits"]["model_call_bounds"]["call_wall_seconds_default"] == 16221
    assert report["cost_limits"]["wall_clock"]["enforced"] is True


def test_cli_exits_nonzero_and_reports_missing_inputs(tmp_path):
    inputs = tmp_path / "empty-inputs"
    inputs.mkdir()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.dec7_replay",
            "--inputs",
            str(inputs),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 2, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "blocked"
    assert {row["name"] for row in report["missing_inputs"]} == _required_names()
    assert report["outputs"]["article_generated"] is False
    assert report["outputs"]["published"] is False


def test_publish_enabled_brief_and_fake_writer_fail_closed(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    descriptor = dec7_replay.load_descriptor()
    reference = descriptor["reference_article"]
    execution_scope = {
        "tenant": "t_dec7_policy_probe",
        "site_id": "s_dec7_policy_probe",
        "domain": "policy-probe.example.test",
    }
    brief = {
        "tenant": execution_scope["tenant"],
        "destination": {
            "adapter": "filesystem",
            "site_id": execution_scope["site_id"],
            "domain": execution_scope["domain"],
        },
        "mode": "brief",
        "format": "article",
        "deliverable": "article",
        "locales": ["en"],
        "topic": {
            "question": "What changed?",
            "angle": "The reported facts, separated from analysis.",
            "primary_keyword": "quintana roo developments",
        },
        "voice": reference["voice"],
        "evidence": {"manifest_hash": "sha256:" + "a" * 64, "min_sources": 1},
        "target": {"mode": "new"},
        "policy": {
            "approval": "auto",
            "publish": True,
            "on_unverified": "hold",
            "fact_check_rounds": 0,
        },
        "idempotency_key": "dec7-replay-policy-test",
    }
    (inputs / "brief.json").write_text(json.dumps(brief), encoding="utf-8")

    report = dec7_replay.preflight(
        inputs, writer_mode="fake", execution_scope=execution_scope
    )
    assert report["status"] == "blocked"
    codes = {row["code"] for row in report["blockers"]}
    assert "publication_not_disabled" in codes
    assert "fake_or_unsupported_writer" in codes
    brief_check = next(
        row for row in report["input_checks"] if row["name"] == "brief"
    )
    assert brief_check["present"] is True
    assert brief_check["valid"] is False
    assert report["outputs"]["published"] is False


def test_fake_writers_are_refused(tmp_path):
    assert dec7_replay.check_writer_boundary("openai") is None
    assert dec7_replay.check_writer_boundary("fake")["code"] == "fake_or_unsupported_writer"


def test_replay_model_transport_must_be_bounded_single_use_and_unused(tmp_path):
    calls = []

    def inner(request):
        calls.append(request)
        return _valid_response({})

    class BooleanOnlyTransport:
        authorized = True
        metered = True

        def __call__(self, request):
            calls.append(request)
            raise AssertionError("boolean-only transport must not dispatch")

    used = _bounded_transport(tmp_path, inner, name="used.jsonl")
    used({"system": "s", "user": "u", "payload": {"temperature": 0.4, "max_tokens": 1, "response_format": {"type": "json_object"}}, "model": PINNED_MODEL})

    existing_path = tmp_path / "existing.jsonl"
    existing_path.write_text("prior run\n", encoding="utf-8")
    existing = _bounded_transport(tmp_path, inner, name="existing.jsonl")

    work = tmp_path / "work"
    for transport, expected in (
        (None, "model transport is unavailable"),
        (BooleanOnlyTransport(), "booleans do not enforce a budget"),
        (object(), "booleans do not enforce a budget"),
        (used, "already used"),
        (existing, "run record already exists"),
    ):
        before = len(calls)
        with pytest.raises(dec7_replay.ReplayBlocked, match=expected):
            dec7_replay.run_isolated_commissioned_draft(
                {}, work, model_transport=transport
            )
        assert len(calls) == before
        assert not work.exists()


def test_research_assessment_route_is_opt_in_and_fails_closed_without_context(tmp_path):
    from fastapi.testclient import TestClient

    from editorial.api import create_app
    from editorial.config import Settings, Token
    from editorial.research_assessment_api import create_research_assessment_router

    tenant = "t_dec7_route_disposable"
    token = "dec7-disposable-test-token"
    settings = Settings(
        db_path=str(tmp_path / "editorial.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(ROOT / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        prompt_dir=str(tmp_path / "prompts"),
        writer="openai",
        adapters=set(),
        tokens={
            token: Token(token=token, tenant=tenant, scopes={"read", "write"})
        },
    )
    request_body = {
        "schemaVersion": "research-assessment/1",
        "tenantId": tenant,
        "runId": "run_missing_real_inputs",
        "handoff": {
            "schemaVersion": "platform-market-intelligence-handoff/1",
            "legacyResponse": {"status": 200, "body": {}},
            "companionResponse": {
                "status": 404,
                "body": {
                    "schemaVersion": "error/1",
                    "error": {
                        "code": "NOT_FOUND",
                        "message": "not found",
                        "retryable": False,
                    },
                },
            },
            "envelopeDigest": None,
        },
    }
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        default_route = client.post(
            "/v1/research-assessments",
            json=request_body,
            headers={"authorization": f"Bearer {token}"},
        )
    assert default_route.status_code == 404

    mounted = create_app(settings, start_worker=False)
    mounted.include_router(
        create_research_assessment_router(
            context_resolver=lambda _tenant, _run_id: None,
            clock=lambda: datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc),
        )
    )
    with TestClient(mounted) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_body,
            headers={"authorization": f"Bearer {token}"},
        )
    assert response.status_code == 404
    assert response.json() == {"error": "assessment context not found"}
    import sqlite3

    con = sqlite3.connect(settings.db_path)
    try:
        assert con.execute("SELECT COUNT(*) FROM posts").fetchone()[0] == 0
        assert con.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0
    finally:
        con.close()
    assert not (tmp_path / "artifacts").exists() or not any(
        (tmp_path / "artifacts").rglob("*")
    )


def _synthetic_contract_bundle():
    """Existing synthetic provider fixture used only as an offline contract probe."""
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    companion_body = fixture["companion"]["body"]
    digest = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                companion_body,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
    )
    legacy_body = fixture["legacy"]["body"]
    tenant = fixture["tenantId"]
    site = legacy_body["siteId"]
    profile = companion_body["assignment"]["profile"]
    question = legacy_body["question"]
    topic = "cinderport:inner-harbour-berthing-fees:2027"
    lookup = {
        "schemaVersion": "research-assessment-lookup/1",
        "tenantId": tenant,
        "runId": fixture["runId"],
        "siteId": site,
        "profile": {
            "id": "p_cinderport_desk",
            "revision": profile["revision"],
            "hash": profile["hash"],
        },
        "assignments": [
            {
                "assignmentId": "post_dec7_contract_probe",
                "eligible": True,
                "purpose": "article",
                "question": question,
                "changeLed": True,
                "topicIdentity": topic,
                "companion": {"status": "present", "digest": digest},
                "contextExpiry": "2027-04-06T10:00:00Z",
                "target": None,
                "manifestId": "",
                "coverage": {
                    "snapshotId": "cov_dec7_probe_1",
                    "revision": "r1",
                    "scope": {"tenantId": tenant, "siteId": site},
                    "complete": True,
                    "observedAt": "2027-04-05T09:30:00Z",
                    "expiresAt": "2027-04-06T09:30:00Z",
                    "items": [],
                },
            }
        ],
    }
    clock = {"as_of": "2027-04-05T10:00:00Z"}
    return fixture, digest, lookup, clock, tenant, site, question, topic


def _synthetic_probe(original_body_marker: str | None = None):
    """Build the disposable commissioned probe from the existing fixture."""
    import asyncio

    from editorial.models import Brief
    from editorial.providers.research_commissioning import (
        build_research_commissioning_input,
    )
    from editorial.research_assessment_resolver import (
        create_platform_context_resolver,
    )

    fixture, digest, lookup, clock, tenant, site, question, topic = (
        _synthetic_contract_bundle()
    )
    descriptor = dec7_replay.load_descriptor()
    if original_body_marker is not None:
        descriptor = json.loads(json.dumps(descriptor))
        descriptor["reference_article"]["original_body"] = original_body_marker
    reference = descriptor["reference_article"]
    execution_scope = {
        "tenant": tenant,
        "site_id": site,
        "domain": "probe.example.test",
    }
    assert execution_scope["tenant"] != dec7_replay._reference_customer_tenant(
        reference
    )
    clock_dt = datetime(2027, 4, 5, 10, 0, tzinfo=timezone.utc)

    async def lookup_fn(candidate_tenant: str, candidate_run: str):
        if candidate_tenant == lookup["tenantId"] and candidate_run == lookup["runId"]:
            return lookup
        return None

    resolver = create_platform_context_resolver(
        lookup=lookup_fn,
        clock=lambda: clock_dt,
    )
    context = asyncio.run(resolver(tenant, lookup["runId"]))
    assert context is not None
    inputs = build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        tenant=context.scope.tenant,
        site_id=context.scope.site,
        run_id=lookup["runId"],
        profile_revision=context.profile_revision,
        profile_hash=context.profile_hash,
        assignment_id=context.assignment_id,
        purpose=context.purpose,
        topic_identity=context.topic_identity,
        profile_id=context.profile_id,
        context_expiry=context.context_expiry,
        as_of=clock_dt,
        expected_companion_digest=context.expected_companion_digest,
        expected_question=context.expected_question,
        change_led=context.change_led,
        coverage=context.coverage,
        coverage_snapshot_id=context.coverage_snapshot_id,
        explicit_target_canonical_id=context.explicit_target_canonical_id,
        explicit_target_revision=context.explicit_target_revision,
        manifest_id=context.manifest_id,
    )
    assert inputs.status == "consideration" and inputs.inputs is not None
    manifest_hash = inputs.inputs.manifest["hash"]

    brief = Brief.model_validate(
        {
            "tenant": execution_scope["tenant"],
            "destination": {
                "adapter": "filesystem",
                "site_id": execution_scope["site_id"],
                "domain": execution_scope["domain"],
            },
            "mode": "brief",
            "format": "article",
            "deliverable": "article",
            "locales": ["en"],
            "topic": {
                "question": question,
                "angle": "Contract probe only; held pending review.",
                "primary_keyword": "contract probe",
                "cluster": "probe",
            },
            "voice": reference["voice"],
            "evidence": {"manifest_hash": manifest_hash, "min_sources": 1},
            "target": {"mode": "new"},
            "policy": {
                "approval": "owner",
                "publish": False,
                "on_unverified": "hold",
                "fact_check_rounds": 0,
            },
            "metadata": {"topic_identity": topic},
            "idempotency_key": "dec7-contract-probe",
        }
    )
    assert brief.voice == "susi"
    raw_inputs = {
        "legacy_response": fixture["legacy"],
        "companion_response": fixture["companion"],
        "trusted_lookup": lookup,
        "trusted_clock": clock,
    }
    probe = dec7_replay._probe_commissioning(
        raw_inputs, brief, descriptor, execution_scope
    )
    assert probe["blockers"] == []
    return probe, raw_inputs, descriptor, execution_scope


PRIOR_TARGET_ID = "post_nov16_prior_coverage"
PRIOR_TARGET_REVISION = "r_2026_11_16"
PRIOR_TARGET_URL = (
    "https://www.susimacdonald.com/post/november-16-prior-harbour-coverage"
)


def _real_decision_bundle(
    kind: str,
    *,
    brief_target: dict | None = None,
    original_body_marker: str | None = None,
):
    """Mutate only trusted provider/lookup inputs to get a real decision."""
    from editorial.models import Brief
    from editorial.providers.research_commissioning import editorial_comparison_key

    probe, raw_inputs, descriptor, execution_scope = _synthetic_probe(
        original_body_marker
    )
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    statement = fixture["legacy"]["body"]["findings"][0]["statement"]
    legacy_finding_id = fixture["companion"]["body"]["report"]["findings"][0][
        "findingId"
    ]
    lookup = copy.deepcopy(raw_inputs["trusted_lookup"])
    assignment = lookup["assignments"][0]
    if kind == "skip":
        fact_key = legacy_finding_id
        fact_value = statement
    elif kind == "update":
        fact_key = editorial_comparison_key(
            tenant=execution_scope["tenant"],
            site_id=execution_scope["site_id"],
            topic_identity=assignment["topicIdentity"],
            statement=statement,
        )
        fact_value = (
            "Prior coverage from 16 November stated the inner harbour berthing "
            "fee was £44 per metre per day from 1 January 2027."
        )
    elif kind == "needs_reporting":
        assignment["coverage"]["complete"] = False
    else:
        raise AssertionError(kind)
    if kind in {"skip", "update"}:
        assignment["coverage"]["items"] = [
            {
                "canonicalId": PRIOR_TARGET_ID,
                "revision": PRIOR_TARGET_REVISION,
                "topicIdentity": assignment["topicIdentity"],
                "facts": [
                    {
                        "key": fact_key,
                        "value": fact_value,
                        "scope": "",
                        "qualification": "",
                    }
                ],
                "aliases": [],
                "locales": ["en"],
                "adapters": ["filesystem"],
            }
        ]
        assignment["target"] = {
            "canonicalId": PRIOR_TARGET_ID,
            "revision": PRIOR_TARGET_REVISION,
        }
    raw_inputs = {**raw_inputs, "trusted_lookup": lookup}
    brief_data = probe["post"].brief.model_dump(mode="json")
    if brief_target is not None:
        brief_data["target"] = copy.deepcopy(brief_target)
    brief = Brief.model_validate(brief_data)
    return raw_inputs, brief, descriptor, execution_scope


def _decision_probe(kind: str, **kwargs):
    raw_inputs, brief, descriptor, execution_scope = _real_decision_bundle(
        kind, **kwargs
    )
    return dec7_replay._probe_commissioning(
        raw_inputs, brief, descriptor, execution_scope
    )


def _write_assessment_inputs(directory: Path, raw_inputs, brief) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    values = {
        "brief.json": brief.model_dump(mode="json"),
        "legacy_response.json": raw_inputs["legacy_response"],
        "companion_response.json": raw_inputs["companion_response"],
        "lookup.json": raw_inputs["trusted_lookup"],
        "trusted_clock.json": raw_inputs["trusted_clock"],
    }
    for filename, value in values.items():
        (directory / filename).write_text(json.dumps(value), encoding="utf-8")


def test_real_commissioning_adapter_and_api_contract_probe_are_wired():
    """Prove the harness invokes the real adapter and wire contract in-process."""
    probe, raw_inputs, descriptor, execution_scope = _synthetic_probe()
    assert execution_scope["tenant"] != "susimacdonald"
    assert probe["post"].brief.voice == "susi"
    assert probe["summary"]["disposition"] == "new"
    assert probe["summary"]["decision_reason"] == "new_topic_uncovered"
    assert probe["blockers"] == []
    assert probe["assessment"]["disposition"] == "new"
    assert probe["assessment"]["terminal"] is False
    assert probe["drafting"]["required"] is True
    assert probe["drafting"]["ready"] is True
    assert probe["drafting"]["blockers"] == []
    api = dec7_replay._probe_api_contract(raw_inputs, descriptor, probe)
    assert api["blockers"] == []
    assert api["summary"]["status_code"] == 200
    assert api["summary"]["decision"] == "new"
    assert api["summary"]["reason"] == "new_topic_uncovered"


def test_disposable_scope_is_explicit_and_customer_identity_is_rejected(tmp_path):
    descriptor = dec7_replay.load_descriptor()
    reference = descriptor["reference_article"]
    assert reference["voice"] == "susi"
    assert "tenant" not in reference
    assert "article" not in descriptor
    assert dec7_replay._reference_customer_tenant(reference) == "susimacdonald"

    missing = dec7_replay.validate_execution_scope(None, reference)
    assert [issue["code"] for issue in missing] == ["disposable_scope_required"]
    invalid = dec7_replay.validate_execution_scope(
        {"tenant": "t_only", "site_id": "  ", "domain": "probe.example.test"},
        reference,
    )
    assert [issue["code"] for issue in invalid] == ["invalid_disposable_scope"]

    customer_scope = {
        "tenant": "susimacdonald",
        "site_id": "s_disposable",
        "domain": "probe.example.test",
    }
    customer_issues = dec7_replay.validate_execution_scope(
        customer_scope, reference
    )
    assert [issue["code"] for issue in customer_issues] == [
        "customer_tenant_forbidden"
    ]
    customer_domain_scope = {
        "tenant": "t_disposable",
        "site_id": "s_disposable",
        "domain": reference["domain"],
    }
    assert [
        issue["code"]
        for issue in dec7_replay.validate_execution_scope(
            customer_domain_scope, reference
        )
    ] == ["customer_domain_forbidden"]

    disposable_scope = {
        "tenant": "t_disposable",
        "site_id": "s_disposable",
        "domain": "probe.example.test",
    }
    assert dec7_replay.validate_execution_scope(disposable_scope, reference) == []

    inputs = tmp_path / "empty"
    inputs.mkdir()
    blocked = dec7_replay.preflight(inputs, execution_scope=customer_scope)
    blocked_codes = {issue["code"] for issue in blocked["blockers"]}
    assert "customer_tenant_forbidden" in blocked_codes
    assert blocked["readiness"]["disposable_scope_ok"] is False
    assert blocked["execution_scope"] == customer_scope
    assert "tenant" not in blocked["reference_article"]

    scoped = dec7_replay.preflight(inputs, execution_scope=disposable_scope)
    scoped_codes = {issue["code"] for issue in scoped["blockers"]}
    assert scoped["readiness"]["disposable_scope_ok"] is True
    assert not scoped_codes & {
        "disposable_scope_required",
        "invalid_disposable_scope",
        "customer_tenant_forbidden",
        "customer_domain_forbidden",
    }
    assert scoped["reference_article"]["voice"] == "susi"
    assert "tenant" not in scoped["reference_article"]
    assert scoped["execution_scope"] == disposable_scope


def test_execution_scope_alignment_and_susi_voice_are_enforced():
    probe, raw_inputs, descriptor, execution_scope = _synthetic_probe()
    brief = probe["post"].brief
    reference = descriptor["reference_article"]
    raw_brief = brief.model_dump(mode="json")

    def codes_for(mutate):
        candidate = copy.deepcopy(raw_brief)
        mutate(candidate)
        _, issues = dec7_replay.validate_brief_data(
            candidate, descriptor, execution_scope
        )
        return {issue["code"] for issue in issues}

    assert dec7_replay.validate_brief_data(
        raw_brief, descriptor, execution_scope
    )[1] == []
    assert "execution_scope_mismatch" in codes_for(
        lambda row: row.__setitem__("tenant", "t_other")
    )
    assert "execution_scope_mismatch" in codes_for(
        lambda row: row["destination"].__setitem__("site_id", "s_other")
    )
    assert "execution_scope_mismatch" in codes_for(
        lambda row: row["destination"].__setitem__(
            "domain", "other.example.test"
        )
    )
    assert "reference_voice_mismatch" in codes_for(
        lambda row: row.__setitem__("voice", "ada")
    )
    assert "reference_target_forbidden" in codes_for(
        lambda row: row["target"].update(
            {"mode": "update", "url": reference["url"]}
        )
    )
    assert "reference_target_forbidden" in codes_for(
        lambda row: row["target"].update(
            {"mode": "update", "url": reference["path"]}
        )
    )
    prior_target = {
        "mode": "update",
        "url": "https://www.susimacdonald.com/post/november-16-prior-harbour-coverage",
        "external_id": "post_nov16_prior_coverage",
    }
    assert codes_for(lambda row: row["target"].update(prior_target)) == set()

    lookup = raw_inputs["trusted_lookup"]
    assert dec7_replay.validate_lookup_basic(lookup, execution_scope) == []
    bad_tenant = copy.deepcopy(lookup)
    bad_tenant["tenantId"] = "t_other"
    assert "execution_scope_mismatch" in {
        issue["code"]
        for issue in dec7_replay.validate_lookup_basic(
            bad_tenant, execution_scope
        )
    }
    bad_site = copy.deepcopy(lookup)
    bad_site["siteId"] = "s_other"
    assert "execution_scope_mismatch" in {
        issue["code"]
        for issue in dec7_replay.validate_lookup_basic(bad_site, execution_scope)
    }
    bad_inputs = dict(raw_inputs)
    bad_inputs["trusted_lookup"] = bad_tenant
    bad_probe = dec7_replay._probe_commissioning(
        bad_inputs, brief, descriptor, execution_scope
    )
    assert "execution_scope_mismatch" in {
        issue["code"] for issue in bad_probe["blockers"]
    }
    assert bad_probe["inputs"] is None
    assert probe["post"].brief.voice == "susi"


@pytest.mark.parametrize(
    ("kind", "disposition", "reason"),
    [
        ("skip", "skip", "skip_coverage_current"),
        ("needs_reporting", "needs_reporting", "unknown_coverage"),
    ],
)
def test_real_skip_and_needs_reporting_are_valid_no_draft_outcomes(
    tmp_path, monkeypatch, kind, disposition, reason
):
    from editorial import store as store_module
    from editorial.providers import writer as writer_module

    raw_inputs, brief, descriptor, execution_scope = _real_decision_bundle(kind)
    probe = dec7_replay._probe_commissioning(
        raw_inputs, brief, descriptor, execution_scope
    )
    assert probe["blockers"] == []
    assert probe["summary"]["disposition"] == disposition
    assert probe["summary"]["decision_reason"] == reason
    assert probe["assessment"] == {
        "disposition": disposition,
        "reason": reason,
        "missing_refs": probe["assessment"]["missing_refs"],
        "target": None,
        "terminal": True,
    }
    assert probe["drafting"] == {
        "required": False,
        "ready": False,
        "outcome": "no_draft",
        "target": None,
        "blockers": [],
    }
    inputs = tmp_path / f"inputs-{kind}"
    _write_assessment_inputs(inputs, raw_inputs, brief)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("no writer or store is needed for a no-draft outcome")

    with monkeypatch.context() as patch:
        patch.setattr(store_module.Store, "__init__", forbidden)
        patch.setattr(writer_module.OpenAIWriter, "__init__", forbidden)
        patch.setattr(writer_module.OpenAIWriter, "write", forbidden)
        report = dec7_replay.preflight(inputs, execution_scope=execution_scope)
    assert report["status"] == "no_draft"
    assert report["blockers"] == []
    assert report["missing_inputs"] == []
    assert report["assessment"]["disposition"] == disposition
    assert report["assessment"]["reason"] == reason
    assert report["assessment"]["terminal"] is True
    assert report["drafting"]["required"] is False
    assert report["readiness"]["drafting_required"] is False
    review_checks = [
        row
        for row in report["input_checks"]
        if row["name"] in {"review_pin", "required_points"}
    ]
    assert len(review_checks) == 2
    assert all(row["required"] is False for row in review_checks)
    json.dumps(report)

    with monkeypatch.context() as patch:
        patch.setattr(writer_module.OpenAIWriter, "__init__", forbidden)
        result = dec7_replay.run_isolated_commissioned_draft(
            probe,
            tmp_path / f"work-{kind}",
            model_transport=None,
        )
    assert result["state"] == "held"
    assert result["refusal_decision"] == disposition
    assert result["refusal_reason"] == reason
    assert result["artifact_status"] is None
    assert result["artifact_revision"] is None
    assert result["receipts"] == 0
    assert result["published"] is False
    assert result["model_call"] is None
    assert result["model_calls"] == 0
    assert result["assessment"]["disposition"] == disposition
    assert result["drafting"] == probe["drafting"]


def test_real_update_existing_requires_prior_target_and_never_drafts_new(
    tmp_path,
):
    raw_inputs, brief, descriptor, execution_scope = _real_decision_bundle("update")
    probe = dec7_replay._probe_commissioning(
        raw_inputs, brief, descriptor, execution_scope
    )
    assert probe["blockers"] == []
    assert probe["assessment"]["disposition"] == "update_existing"
    assert probe["assessment"]["reason"] == "update_existing_fact_differs"
    assert probe["assessment"]["terminal"] is False
    assert probe["assessment"]["target"] == {
        "canonical_id": PRIOR_TARGET_ID,
        "revision": PRIOR_TARGET_REVISION,
    }
    assert probe["drafting"]["required"] is True
    assert probe["drafting"]["ready"] is False
    assert probe["drafting"]["blockers"][0]["code"] == "update_target_required"

    with pytest.raises(dec7_replay.ReplayBlocked, match="update_target_required"):
        dec7_replay.run_isolated_commissioned_draft(
            probe, tmp_path / "bad-update-work", model_transport=None
        )
    assert not (tmp_path / "bad-update-work").exists()

    bad_inputs = tmp_path / "inputs-update-new"
    _write_assessment_inputs(bad_inputs, raw_inputs, brief)
    report = dec7_replay.preflight(bad_inputs, execution_scope=execution_scope)
    codes = {row["code"] for row in report["blockers"]}
    assert "update_target_required" in codes
    assert "commissioning_not_actionable" not in codes
    assert report["assessment"]["disposition"] == "update_existing"
    assert report["drafting"]["required"] is True
    assert report["drafting"]["ready"] is False
    assert report["status"] == "blocked"

    original_body_marker = (
        "ORIGINAL DEC 7 ARTICLE BODY SENTINEL 9b2e - must stay excluded"
    )
    prior_target = {
        "mode": "update",
        "url": PRIOR_TARGET_URL,
        "external_id": PRIOR_TARGET_ID,
    }
    good_raw, good_brief, descriptor, execution_scope = _real_decision_bundle(
        "update",
        brief_target=prior_target,
        original_body_marker=original_body_marker,
    )
    good_probe = dec7_replay._probe_commissioning(
        good_raw, good_brief, descriptor, execution_scope
    )
    assert good_probe["blockers"] == []
    assert good_probe["assessment"]["disposition"] == "update_existing"
    assert good_probe["drafting"]["required"] is True
    assert good_probe["drafting"]["ready"] is True
    assert good_probe["drafting"]["blockers"] == []

    prior_inputs = tmp_path / "inputs-update-prior"
    _write_assessment_inputs(prior_inputs, good_raw, good_brief)
    prior_report = dec7_replay.preflight(
        prior_inputs, execution_scope=execution_scope
    )
    assert prior_report["status"] == "blocked"
    assert prior_report["assessment"]["disposition"] == "update_existing"
    assert prior_report["drafting"]["required"] is True
    assert prior_report["drafting"]["ready"] is True
    assert {row["name"] for row in prior_report["missing_inputs"]} == {
        "review_pin",
        "required_points",
    }

    conflict_raw, conflict_brief, descriptor, execution_scope = (
        _real_decision_bundle(
            "update",
            brief_target={
                "mode": "update",
                "url": PRIOR_TARGET_URL,
                "external_id": "post_some_other_prior_article",
            },
        )
    )
    conflict_probe = dec7_replay._probe_commissioning(
        conflict_raw, conflict_brief, descriptor, execution_scope
    )
    assert {
        blocker["code"] for blocker in conflict_probe["blockers"]
    } == {"commission_inputs_refused"}
    assert any(
        "target_conflict" in blocker["detail"]
        for blocker in conflict_probe["blockers"]
    )
    assert conflict_probe["drafting"] is None

    passage = good_probe["inputs"].manifest["passages"][0]
    quote = passage["quote"]
    payload = {
        "title": "Cinderport berthing notice prior coverage update",
        "dek": "Recorded transport response; held pending review.",
        "slug": "cinderport-berthing-notice-prior-coverage-update",
        "excerpt": "Recorded transport response; held pending review.",
        "body_markdown": (
            "## What the notice states\n\n"
            + quote
            + "\n\n## Replay status\n\n"
            + "This synthetic recording updates prior coverage and is held "
            "pending independent review; it is not verified or publishable."
        ),
        "meta_title": "Cinderport berthing notice prior coverage update",
        "meta_description": "Synthetic update recording for the replay path.",
        "claims": [
            {
                "text": "The notice states the inner-harbour berthing fee.",
                "quote": quote,
                "source_id": passage["sourceId"],
            }
        ],
    }
    inner = _RecordingInner(payload)
    transport = _bounded_transport(tmp_path, inner, name="update-run.jsonl")
    result = dec7_replay.run_isolated_commissioned_draft(
        good_probe,
        tmp_path / "update-work",
        model_transport=transport,
    )
    assert len(inner.calls) == 1
    request = inner.calls[0]
    assert result["state"] == "held"
    assert result["refusal_reason"] == "commission_review_required"
    assert result["artifact_status"] == "held"
    assert result["artifact_coverage"] == {
        "disposition": "update_existing",
        "existing_post_id": PRIOR_TARGET_ID,
    }
    assert result["model_calls"] == 1
    assert result["assessment"]["disposition"] == "update_existing"
    prompt_text = request["system"] + "\n" + request["user"]
    assert "Susi MacDonald" in request["system"]
    assert f"target_id: {PRIOR_TARGET_ID}" in request["user"]
    assert f"target_revision: {PRIOR_TARGET_REVISION}" in request["user"]
    reference = dec7_replay.load_descriptor()["reference_article"]
    for reference_value in (
        reference["url"],
        reference["domain"],
        reference["slug"],
        reference["path"],
    ):
        assert reference_value not in prompt_text
    assert original_body_marker not in prompt_text


class _RecordingInner:
    """Offline inner transport: records one request and returns a held draft payload."""

    def __init__(self, payload: dict, response_builder=None):
        import copy

        self.payload = payload
        self.response_builder = response_builder
        self.calls: list[dict] = []
        self.responses: list[dict] = []
        self._copy = copy.deepcopy

    def __call__(self, request: dict) -> dict:
        self.calls.append(self._copy(request))
        if self.response_builder is not None:
            response = self.response_builder(self.payload)
        else:
            response = _valid_response(self.payload)
        self.responses.append(self._copy(response))
        return response


def test_commissioned_orchestrator_with_offline_recording_transport_only(
    tmp_path, monkeypatch
):
    """Prove the real Orchestrator/writer path with one bounded offline call.

    The returned draft is held pending independent review; this is not a
    quality, verification or publication claim.
    """
    from editorial.providers import llm

    def deny_live(*_args, **_kwargs):
        raise AssertionError("ambient model call must not be reached")

    monkeypatch.setattr(llm, "chat", deny_live)
    monkeypatch.setattr(llm, "chain", deny_live)
    monkeypatch.setattr(llm, "resolve_providers", deny_live)
    monkeypatch.setattr(llm, "gateway_chat_completion", deny_live)

    original_body_marker = (
        "ORIGINAL PUBLISHED ARTICLE BODY SENTINEL 4f1c - never in the new-story prompt"
    )
    probe, _, descriptor, execution_scope = _synthetic_probe(original_body_marker)
    reference = descriptor["reference_article"]
    assert execution_scope["tenant"] != dec7_replay._reference_customer_tenant(
        reference
    )
    assert probe["post"].brief.tenant == execution_scope["tenant"]
    assert probe["post"].brief.destination.site_id == execution_scope["site_id"]
    assert probe["post"].brief.destination.domain == execution_scope["domain"]
    assert probe["post"].brief.voice == "susi"
    passage = probe["inputs"].manifest["passages"][0]
    quote = passage["quote"]
    payload = {
        "title": "Cinderport berthing notice contract probe",
        "dek": "Recorded transport response; held pending review.",
        "slug": "cinderport-berthing-notice-contract-probe",
        "excerpt": "Recorded transport response; held pending review.",
        "body_markdown": (
            "## What the notice states\n\n"
            + quote
            + "\n\n## Replay status\n\n"
            + "This synthetic recording exercises the commissioned writer and "
            "parser only. The draft is held pending independent review and is "
            "not verified, quality-assessed or publishable."
        ),
        "meta_title": "Cinderport berthing notice contract probe",
        "meta_description": "Synthetic recording for the replay path.",
        "claims": [
            {
                "text": "The notice states the inner-harbour berthing fee.",
                "quote": quote,
                "source_id": passage["sourceId"],
            }
        ],
    }
    inner = _RecordingInner(payload)
    record_path = tmp_path / "bounded-run.jsonl"
    counter = _TrustedCounter()
    transport = _bounded_transport(
        tmp_path, inner, name=record_path.name, counter=counter
    )
    result = dec7_replay.run_isolated_commissioned_draft(
        probe,
        tmp_path / "orchestrated",
        model_transport=transport,
    )
    assert len(inner.calls) == 1
    request = inner.calls[0]
    assert request["payload"] == {
        "temperature": 0.4,
        "max_tokens": 24000,
        "response_format": {"type": "json_object"},
    }
    assert request["model"] == PINNED_MODEL
    assert "Trusted assignment context:" in request["user"]
    assert quote[:80] in request["user"]
    assert "Return only the JSON object requested." in request["system"]
    assert "Susi MacDonald" in request["system"]
    prompt_text = request["system"] + "\n" + request["user"]
    for reference_value in (
        reference["url"],
        reference["domain"],
        reference["slug"],
        reference["path"],
    ):
        assert reference_value not in prompt_text
    assert original_body_marker not in prompt_text
    assert "Your previous draft" not in request["user"]
    assert result["state"] == "held"
    assert result["outcome"] == "held"
    assert result["refusal_reason"] == "commission_review_required"
    assert result["artifact_status"] == "held"
    assert result["published"] is False
    assert result["receipts"] == 0
    model_call = result["model_call"]
    assert model_call["calls"] == 1
    assert model_call["pinned_model"] == PINNED_MODEL
    assert model_call["request"] == request
    assert model_call["response"] == inner.responses[0]
    assert counter.canonical_requests == [canonical_request(request)]
    assert json.loads(counter.canonical_requests[0]) == request
    assert model_call["request_digest"] == request_digest(request)
    assert model_call["approved_request_digest"] is None
    assert model_call["input_bound_source"] == "trusted_request_input_counter"
    assert model_call["request_input_token_upper_bound"] == counter.bounds[0]
    assert model_call["usage"] == {
        "prompt_tokens": 900,
        "completion_tokens": 700,
        "total_tokens": 1600,
    }
    assert model_call["actual_units"] == 900 * 2 + 700 * 10
    assert model_call["reserved_units"] == counter.bounds[0] * 2 + 24000 * 10
    assert model_call["approved_ceiling_units"] == 5_000_000
    assert model_call["record_path"] == str(record_path)
    assert [event["state"] for event in model_call["record_events"]] == [
        "reserved",
        "settled",
    ]
    reserved_event = model_call["record_events"][0]
    assert reserved_event["request_digest"] == request_digest(request)
    assert reserved_event["approved_request_digest"] is None
    assert reserved_event["input_bound_source"] == "trusted_request_input_counter"
    assert reserved_event["request_input_token_upper_bound"] == counter.bounds[0]
    assert model_call["record_events"][1]["request_digest"] == request_digest(request)
    assert model_call["model"] == PINNED_MODEL
    assert transport.used is True
    assert transport.call_count == 1


def test_commissioned_replay_rejects_truncated_bounded_response(tmp_path, monkeypatch):
    """A truncated completion must not be accepted as a draft or retried."""
    from editorial.providers import llm

    def deny_live(*_args, **_kwargs):
        raise AssertionError("ambient model call must not be reached")

    monkeypatch.setattr(llm, "chat", deny_live)
    monkeypatch.setattr(llm, "chain", deny_live)
    monkeypatch.setattr(llm, "resolve_providers", deny_live)
    monkeypatch.setattr(llm, "gateway_chat_completion", deny_live)

    probe, _, _, _ = _synthetic_probe()

    def truncated(payload):
        return {
            "model": PINNED_MODEL,
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": json.dumps(payload)},
                }
            ],
            "usage": {
                "prompt_tokens": 900,
                "completion_tokens": 700,
                "total_tokens": 1600,
            },
        }

    inner = _RecordingInner({}, response_builder=truncated)
    transport = _bounded_transport(tmp_path, inner, name="truncated-run.jsonl")
    with pytest.raises(dec7_replay.ReplayBlocked, match="finish_reason_not_stop"):
        dec7_replay.run_isolated_commissioned_draft(
            probe,
            tmp_path / "work-truncated",
            model_transport=transport,
        )
    assert len(inner.calls) == 1
    assert transport.used is True
    assert transport.call_count == 1
    assert transport.response is None
    assert transport.actual_units is None
    events = read_record_events(transport.record_path)
    assert [event["state"] for event in events] == ["reserved", "ambiguous"]
    assert events[1]["reason"] == "finish_reason_not_stop"

    restarted_inner = _RecordingInner({})
    restarted = _bounded_transport(
        tmp_path, restarted_inner, name="truncated-run.jsonl"
    )
    with pytest.raises(dec7_replay.ReplayBlocked, match="run record already exists"):
        dec7_replay.run_isolated_commissioned_draft(
            probe,
            tmp_path / "work-restart",
            model_transport=restarted,
        )
    assert restarted_inner.calls == []
