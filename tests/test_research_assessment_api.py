"""Offline HTTP tests for the opt-in research assessment router.

The router is mounted explicitly on a real ``editorial.api.create_app`` app in
these disposable tests; it is not registered by ``create_app``. No network,
model, research, writer, adapter or database mutation is expected.
"""

from __future__ import annotations

import copy
import hashlib
import json
import socket
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from editorial.adapters.filesystem import FilesystemAdapter
from editorial.api import create_app
from editorial.config import Settings, Token
from editorial.providers import research as research_module
from editorial.providers import writer as writer_module
from editorial.providers.commission import CoverageSnapshot, Scope
from editorial.providers.reporting_packet import canonical_json
from editorial.research_assessment_api import (
    RESPONSE_SCHEMA,
    TrustedResearchAssessmentContext,
    create_research_assessment_router,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "research_api"
TENANT = "t_api_fixture"
SITE = "s_api_fixture"
PROFILE_ID = "p_northport_desk"
PROFILE_REVISION = 4
PROFILE_HASH = (
    "sha256:a1c07953f5df8cab7a662e75146056db112353fd48c48898be85f3ef4ed427d9"
)
ASSIGNMENT_ID = "post_api_fixture"
TOPIC = "northport:market-stall-fees:2027"
FRESH_NOW = datetime(2027, 4, 5, 10, 0, tzinfo=timezone.utc)
EXPIRED_NOW = datetime(2027, 4, 6, 10, 0, 1, tzinfo=timezone.utc)
CONTEXT_EXPIRY = datetime(2027, 4, 6, 10, 0, tzinfo=timezone.utc)
COMPANION_DIGESTS = {
    "findings": "sha256:8fedc9869fcd2797b5fbbf504405cd663d5f6a14ceef9428140e64a97be380ef",
    "needs_research": "sha256:fdcb41958503572043cbfb17695444b0dbfa488cad0ff00e40bff85ad6b67671",
    "no_material_change": "sha256:07e8a963c4f1877e6dd5a44ec5733a80b47fa0fc7d173d1859e22a0139cef16a",
}
RESPONSE_KEYS = {"schemaVersion", "tenantId", "runId", "decision", "reason"}


@pytest.fixture(autouse=True)
def deny_external(monkeypatch):
    calls: list[str] = []

    def deny(label: str):
        def _deny(*_args, **_kwargs):
            calls.append(label)
            raise AssertionError(f"forbidden external call: {label}")

        return _deny

    monkeypatch.setattr(socket.socket, "connect", deny("socket.connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", deny("socket.connect_ex"))
    monkeypatch.setattr(socket, "create_connection", deny("socket.create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", deny("socket.getaddrinfo"))
    monkeypatch.setattr(research_module, "gather", deny("research.gather"))
    monkeypatch.setattr(research_module, "_post_json", deny("research._post_json"))
    monkeypatch.setattr(writer_module.OpenAIWriter, "_call", deny("writer._call"))
    monkeypatch.setattr(writer_module.FakeWriter, "write", deny("fake_writer.write"))
    monkeypatch.setattr(FilesystemAdapter, "publish", deny("adapter.publish"))
    yield calls


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def handoff_for(name: str) -> dict:
    fixture = load_fixture(name)
    companion = copy.deepcopy(fixture["companion"])
    digest = COMPANION_DIGESTS.get(name)
    if name == "missing_companion":
        companion["body"]["error"]["message"] = (
            "market intelligence companion is not available"
        )
    return {
        "schemaVersion": "platform-market-intelligence-handoff/1",
        "legacyResponse": copy.deepcopy(fixture["legacy"]),
        "companionResponse": companion,
        "envelopeDigest": digest,
    }


def request_for(name: str, *, handoff: dict | None = None, **overrides) -> dict:
    fixture = load_fixture(name)
    payload = {
        "schemaVersion": "research-assessment/1",
        "tenantId": TENANT,
        "runId": fixture["runId"],
        "handoff": handoff_for(name) if handoff is None else handoff,
    }
    payload.update(overrides)
    return payload


def context_for(name: str, **overrides) -> TrustedResearchAssessmentContext:
    values = {
        "expected_companion_digest": COMPANION_DIGESTS.get(name),
        "scope": Scope(TENANT, SITE),
        "profile_id": PROFILE_ID,
        "profile_revision": PROFILE_REVISION,
        "profile_hash": PROFILE_HASH,
        "context_expiry": CONTEXT_EXPIRY,
        "change_led": True,
        "assignment_id": ASSIGNMENT_ID,
        "purpose": "article",
        "topic_identity": TOPIC,
        "coverage": CoverageSnapshot(
            snapshot_id="cov_api_1",
            revision="cov_rev_1",
            scope=Scope(TENANT, SITE),
            items=(),
            complete=True,
        ),
    }
    values.update(overrides)
    return TrustedResearchAssessmentContext(**values)


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=str(tmp_path / "editorial.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(ROOT / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        writer="fake",
        adapters={"filesystem"},
        allow_anon=False,
        tokens={
            "write-token": Token(
                token="write-token",
                tenant=TENANT,
                scopes={"read", "write"},
            ),
            "read-token": Token(
                token="read-token",
                tenant=TENANT,
                scopes={"read"},
            ),
            "other-token": Token(
                token="other-token",
                tenant="other_tenant",
                scopes={"read", "write"},
            ),
            "host-token": Token(
                token="host-token",
                tenant="host",
                scopes={"read", "write"},
                tenants=frozenset({TENANT}),
            ),
        },
    )


def auth(token: str = "write-token") -> dict[str, str]:
    return {"authorization": f"Bearer {token}"}


def make_client(
    tmp_path: Path,
    *,
    resolver=None,
    clock=None,
    include_router: bool = True,
):
    settings = make_settings(tmp_path)
    app = create_app(settings, start_worker=False)
    if include_router:
        app.include_router(
            create_research_assessment_router(
                context_resolver=resolver
                if resolver is not None
                else (lambda tenant, run_id: context_for("findings")),
                clock=clock if clock is not None else (lambda: FRESH_NOW),
            )
        )
    return settings, app


def db_counts(db_path: str) -> dict[str, int]:
    connection = sqlite3.connect(db_path)
    try:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        return {
            table: int(connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            for table in tables
        }
    finally:
        connection.close()


def assert_minimal(response, *, decision: str, reason: str, run_id: str) -> None:
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == RESPONSE_KEYS
    assert body == {
        "schemaVersion": RESPONSE_SCHEMA,
        "tenantId": TENANT,
        "runId": run_id,
        "decision": decision,
        "reason": reason,
    }
    lowered = json.dumps(body).lower()
    for forbidden in ("approval", "approved", "publish", "artifact", "body"):
        assert forbidden not in lowered


def test_router_is_not_registered_by_default(tmp_path):
    settings, app = make_client(tmp_path, include_router=False)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for("findings"),
            headers=auth(),
        )
    assert response.status_code == 404


def test_authentication_and_write_scope_are_enforced(tmp_path):
    settings, app = make_client(tmp_path)
    with TestClient(app) as client:
        missing = client.post(
            "/v1/research-assessments", json=request_for("findings")
        )
        assert missing.status_code == 401
        read_only = client.post(
            "/v1/research-assessments",
            json=request_for("findings"),
            headers=auth("read-token"),
        )
        assert read_only.status_code == 403
        assert "write" in read_only.json()["detail"]
        unknown = client.post(
            "/v1/research-assessments",
            json=request_for("findings"),
            headers=auth("unknown-token"),
        )
        assert unknown.status_code == 401


def test_wrong_tenant_is_rejected_before_resolver_or_assessment(tmp_path):
    calls: list[tuple[str, str]] = []

    def resolver(tenant: str, run_id: str):
        calls.append((tenant, run_id))
        return context_for("findings")

    settings, app = make_client(tmp_path, resolver=resolver)
    with TestClient(app) as client:
        wrong = client.post(
            "/v1/research-assessments",
            json=request_for("findings"),
            headers=auth("other-token"),
        )
    assert wrong.status_code == 403
    assert "tenant" in wrong.json()["error"]
    assert calls == []
    # A host token may name its allowed tenant.
    with TestClient(app) as client:
        allowed = client.post(
            "/v1/research-assessments",
            json=request_for("findings"),
            headers=auth("host-token"),
        )
    assert allowed.status_code == 200
    assert calls == [(TENANT, load_fixture("findings")["runId"])]


def test_resolver_expected_digest_is_required_instead_of_self_attested_handoff_digest(tmp_path):
    settings, app = make_client(
        tmp_path,
        resolver=lambda tenant, run_id: context_for(
            "findings", expected_companion_digest=None
        ),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for("findings"),
            headers=auth(),
        )
    assert_minimal(
        response,
        decision="hold",
        reason="missing_envelope_digest",
        run_id=load_fixture("findings")["runId"],
    )


def test_resolver_and_clock_outages_are_generic_without_echo(tmp_path):
    secret = "SECRET-CONTEXT-DETAIL-321"

    def broken_resolver(tenant: str, run_id: str):
        raise RuntimeError(secret)

    settings, app = make_client(tmp_path, resolver=broken_resolver)
    with TestClient(app) as client:
        resolver_failure = client.post(
            "/v1/research-assessments",
            json=request_for("findings"),
            headers=auth(),
        )
    assert resolver_failure.status_code == 503
    assert secret not in resolver_failure.text

    def broken_clock():
        raise RuntimeError(secret)

    settings2, app2 = make_client(
        tmp_path / "clock",
        resolver=lambda tenant, run_id: context_for("findings"),
        clock=broken_clock,
    )
    with TestClient(app2) as client:
        clock_failure = client.post(
            "/v1/research-assessments",
            json=request_for("findings"),
            headers=auth(),
        )
    assert clock_failure.status_code == 503
    assert secret not in clock_failure.text


def test_resolver_scope_mismatch_and_missing_context_are_rejected(tmp_path):
    settings, app = make_client(
        tmp_path,
        resolver=lambda tenant, run_id: context_for(
            "findings", scope=Scope("other_tenant", SITE)
        ),
    )
    with TestClient(app) as client:
        mismatch = client.post(
            "/v1/research-assessments",
            json=request_for("findings"),
            headers=auth(),
        )
    assert mismatch.status_code == 403
    assert "scope" in mismatch.json()["error"]

    settings2, app2 = make_client(
        tmp_path / "missing", resolver=lambda tenant, run_id: None
    )
    with TestClient(app2) as client:
        missing = client.post(
            "/v1/research-assessments",
            json=request_for("findings"),
            headers=auth(),
        )
    assert missing.status_code == 404


def test_findings_run_real_commissioning_decision_needs_reporting_single_source(tmp_path):
    settings, app = make_client(tmp_path)
    before_files = sorted(p.name for p in Path(settings.artifact_dir).rglob("*"))
    with TestClient(app) as client:
        before = db_counts(settings.db_path)
        response = client.post(
            "/v1/research-assessments",
            json=request_for("findings"),
            headers=auth(),
        )
        after = db_counts(settings.db_path)
    assert_minimal(
        response,
        decision="needs_reporting",
        reason="insufficient_independent_provenance",
        run_id=load_fixture("findings")["runId"],
    )
    assert before == after
    assert sorted(p.name for p in Path(settings.artifact_dir).rglob("*")) == before_files


def test_tampering_and_recomputed_digest_are_rejected_by_trusted_context(tmp_path):
    settings, app = make_client(tmp_path)
    fixture = load_fixture("findings")
    run_id = fixture["runId"]

    tampered_body = handoff_for("findings")
    tampered_body["companionResponse"]["body"]["report"]["businessImplications"] = [
        "A tampered implication."
    ]
    with TestClient(app) as client:
        without_recompute = client.post(
            "/v1/research-assessments",
            json=request_for("findings", handoff=tampered_body),
            headers=auth(),
        )
    assert_minimal(
        without_recompute,
        decision="hold",
        reason="envelope_digest_mismatch",
        run_id=run_id,
    )

    recomputed = copy.deepcopy(tampered_body)
    recomputed_digest = "sha256:" + hashlib.sha256(
        canonical_json(recomputed["companionResponse"]["body"]).encode("utf-8")
    ).hexdigest()
    recomputed["envelopeDigest"] = recomputed_digest
    with TestClient(app) as client:
        with_recompute = client.post(
            "/v1/research-assessments",
            json=request_for("findings", handoff=recomputed),
            headers=auth(),
        )
    assert_minimal(
        with_recompute,
        decision="hold",
        reason="envelope_digest_mismatch",
        run_id=run_id,
    )

    tampered_legacy = handoff_for("findings")
    tampered_legacy["legacyResponse"]["body"]["sources"][0]["excerpt"] += " Changed."
    with TestClient(app) as client:
        legacy_changed = client.post(
            "/v1/research-assessments",
            json=request_for("findings", handoff=tampered_legacy),
            headers=auth(),
        )
    assert_minimal(
        legacy_changed,
        decision="hold",
        reason="legacy_digest_mismatch",
        run_id=run_id,
    )


def test_no_material_change_skips_when_fresh_and_holds_when_expired(tmp_path):
    clock_now = {"value": FRESH_NOW}
    settings, app = make_client(
        tmp_path,
        resolver=lambda tenant, run_id: context_for("no_material_change"),
        clock=lambda: clock_now["value"],
    )
    run_id = load_fixture("no_material_change")["runId"]
    with TestClient(app) as client:
        before = db_counts(settings.db_path)
        fresh = client.post(
            "/v1/research-assessments",
            json=request_for("no_material_change"),
            headers=auth(),
        )
        clock_now["value"] = EXPIRED_NOW
        expired = client.post(
            "/v1/research-assessments",
            json=request_for("no_material_change"),
            headers=auth(),
        )
        after = db_counts(settings.db_path)
    assert_minimal(
        fresh, decision="skip", reason="no_material_change", run_id=run_id
    )
    assert_minimal(expired, decision="hold", reason="context_expired", run_id=run_id)
    assert before == after


def test_needs_research_and_missing_companion_are_explicit_holds(tmp_path):
    settings, app = make_client(
        tmp_path,
        resolver=lambda tenant, run_id: (
            context_for("needs_research")
            if run_id == load_fixture("needs_research")["runId"]
            else context_for("missing_companion")
        ),
    )
    with TestClient(app) as client:
        needs = client.post(
            "/v1/research-assessments",
            json=request_for("needs_research"),
            headers=auth(),
        )
        missing = client.post(
            "/v1/research-assessments",
            json=request_for("missing_companion"),
            headers=auth(),
        )
    assert_minimal(
        needs,
        decision="hold",
        reason="needs_research",
        run_id=load_fixture("needs_research")["runId"],
    )
    assert_minimal(
        missing,
        decision="hold",
        reason="companion_missing",
        run_id=load_fixture("missing_companion")["runId"],
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda body: body.update({"schemaVersion": "research-assessment/2"}),
        lambda body: body.pop("schemaVersion"),
        lambda body: body.update({"tenantId": "bad tenant!"}),
        lambda body: body.update({"runId": ""}),
        lambda body: body["handoff"].update(
            {"schemaVersion": "platform-market-intelligence-handoff/2"}
        ),
        lambda body: body["handoff"]["legacyResponse"].update({"status": 201}),
        lambda body: body["handoff"]["companionResponse"].update({"status": 500}),
        lambda body: body["handoff"].update({"envelopeDigest": None}),
        lambda body: body["handoff"].update(
            {"envelopeDigest": "sha256:" + "a" * 64, "companionResponse": {"status": 404, "body": {"schemaVersion": "error/1", "error": {"code": "NOT_FOUND", "message": "x", "retryable": False}}}}
        ),
        lambda body: body.update({"profileId": "caller-supplied"}),
        lambda body: body.update({"asOf": "2027-04-05T10:00:00Z"}),
        lambda body: body.update({"expectedCompanionDigest": "sha256:" + "a" * 64}),
        lambda body: body.update({"scope": {"tenant": TENANT, "site": SITE}}),
        lambda body: body["handoff"]["legacyResponse"].update({"headers": "secret"}),
    ],
)
def test_malformed_or_self_attested_requests_are_rejected_without_echo(tmp_path, mutate):
    settings, app = make_client(tmp_path)
    body = request_for("findings")
    secret = "SECRET-VALUE-DO-NOT-ECHO-123"
    body["handoff"]["legacyResponse"]["body"]["secret"] = secret
    mutate(body)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=body,
            headers=auth(),
        )
    assert response.status_code == 422
    assert secret not in response.text
    assert all(secret not in str(ref) for ref in response.json()["refs"])
    assert set(response.json()) == {"error", "refs"}


def test_extra_secret_field_name_is_not_reflected_in_validation_refs(tmp_path):
    settings, app = make_client(tmp_path)
    secret_key = "SECRET_EXTRA_FIELD_NAME_456"
    body = request_for("findings")
    body[secret_key] = "SECRET_EXTRA_FIELD_VALUE_789"
    body["handoff"][secret_key] = "SECRET_NESTED_VALUE_101"
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=body,
            headers=auth(),
        )
    assert response.status_code == 422
    assert set(response.json()) == {"error", "refs"}
    assert secret_key not in response.text
    assert "SECRET_EXTRA_FIELD_VALUE_789" not in response.text
    assert "SECRET_NESTED_VALUE_101" not in response.text
    assert set(response.json()["refs"]) <= {"unknown", "handoff.unknown"}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda body: body.update({"tenantId": TENANT + "\n"}),
        lambda body: body.update({"runId": body["runId"] + "\n"}),
        lambda body: body["handoff"].update(
            {"envelopeDigest": body["handoff"]["envelopeDigest"] + "\n"}
        ),
    ],
)
def test_identifiers_and_digest_reject_trailing_newline(tmp_path, mutate):
    settings, app = make_client(tmp_path)
    body = request_for("findings")
    mutate(body)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=body,
            headers=auth(),
        )
    assert response.status_code == 422
    assert set(response.json()) == {"error", "refs"}
    assert "refs" in response.json()


def test_non_boolean_change_led_context_is_rejected_before_assessment(tmp_path):
    settings, app = make_client(
        tmp_path,
        resolver=lambda tenant, run_id: context_for(
            "no_material_change", change_led="false"
        ),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for("no_material_change"),
            headers=auth(),
        )
    assert response.status_code == 503
    assert response.json() == {"error": "assessment context unavailable"}
    assert "false" not in response.text.lower()


def test_malformed_json_and_malformed_provider_body_do_not_echo(tmp_path):
    settings, app = make_client(tmp_path)
    secret = "SECRET-MALFORMED-JSON-999"
    with TestClient(app) as client:
        malformed_json = client.post(
            "/v1/research-assessments",
            content=f'{{"secret": "{secret}"'.encode(),
            headers={**auth(), "content-type": "application/json"},
        )
        provider_secret = "SECRET-PROVIDER-BODY-777"
        body = request_for("findings")
        body["handoff"]["legacyResponse"]["body"] = {"secret": provider_secret}
        malformed_provider = client.post(
            "/v1/research-assessments",
            json=body,
            headers=auth(),
        )
    assert malformed_json.status_code == 422
    assert secret not in malformed_json.text
    assert malformed_provider.status_code == 200
    assert provider_secret not in malformed_provider.text
    assert malformed_provider.json()["decision"] == "hold"
    assert malformed_provider.json()["reason"] == "legacy_invalid"
