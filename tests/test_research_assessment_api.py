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
from editorial.providers.commission import (
    CoverageItem,
    CoverageSnapshot,
    FactAssertion,
    Scope,
)
from editorial.providers.reporting_packet import build_reporting_packet, canonical_json
from editorial.providers.research_commissioning import (
    build_research_commissioning_input,
    editorial_comparison_key,
)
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
INDEPENDENT_SCENARIO = "findings_independent_provenance"
INDEPENDENT_FIXTURE_SHA256 = (
    "0e5dcefc7e6edf4b2892128a4084904998a0f052b03b69db4d85f44efd4766ab"
)
INDEPENDENT_LEGACY_DIGEST = (
    "sha256:f4123fc2ce5de0fc2939253d91187be3af44a2ada9726e62a319424319266c36"
)
INDEPENDENT_COMPANION_DIGEST = (
    "sha256:6aede16e4613bb855c99fc374460c0ff14bb9f65724dbbede7454024e35f9490"
)
COMPANION_DIGESTS[INDEPENDENT_SCENARIO] = INDEPENDENT_COMPANION_DIGEST
INDEPENDENT_FINDING_ID = "mkt_find:0f70465864574202efa1b132"
INDEPENDENT_STATEMENT = (
    "Cinderport's 2027 inner harbour commercial berthing fee for visiting cargo "
    "barges rises from £48 to £56 per metre per day from 1 May 2027, and the "
    "separate £12 weekly waste-handling charge is withdrawn from the same date."
)
INDEPENDENT_TOPIC = "cinderport:inner-harbour-berthing-fees:2027"
INDEPENDENT_PROFILE_ID = "p_cinderport_desk"
INDEPENDENT_ASSIGNMENT_ID = "post_api_fixture_independent"
INDEPENDENT_COVERAGE_SNAPSHOT_ID = "cov_cinderport_1"
INDEPENDENT_COVERAGE_REVISION = "cov_rev_1"
INDEPENDENT_CANONICAL_ID = "guide_cinderport_berthing_fees"
INDEPENDENT_OLD_TARIFF_FACT = (
    "Cinderport inner harbour commercial berthing fee was £48 per metre per day "
    "in the 2026 tariff."
)
# Realistic prior snapshot: same canonical topic, but its older finding had its
# own distinct content-derived fact key and revision. Policy keys are opaque, so
# this must not be conflated with the current finding key.
PRIOR_OLDER_TARIFF_FACT_KEY = "mkt_find:5a1f0c3d7e9b2468ac13579b"
PRIOR_OLDER_TARIFF_REVISION = "r7"
PRIOR_ALTERNATE_LEGACY_KEY = "mkt_find:1b2c3d4e5f60718293a4b5c6"
# Unrelated arbitrary key (not a legacy mkt_find key) carrying the identical
# current statement: proves opaque-key policy does not perform semantic
# statement deduplication and arbitrary keys do not match legacy equivalence.
UNRELATED_FACT_KEY = "unrelated_fact_key:9f8e7d6c5b4a39281706f5e4"
UNRELATED_FACT_REVISION = "r8"
OTHER_TOPIC = "cinderport:outer-harbour-pilotage:2027"
INDEPENDENT_UNRESOLVED_QUESTION = (
    "Whether Cinderport's outer waiting-pontoon berths are covered by the £56 "
    "inner-harbour fee remains unresolved: the Marine Licensing Office register "
    "records outer waiting-pontoon treatment as undetermined, and neither "
    "primary notice confirms whether the rate applies there; the £56 "
    "inner-harbour rate and 1 May 2027 effective date are confirmed by both "
    "notices."
)
INDEPENDENT_IMPLICATION_BUDGET = (
    "Independent cargo barge operators should budget £56 per metre per day for "
    "Cinderport inner-harbour berths from 1 May 2027 and remove the £12 weekly "
    "waste-handling charge from May cost forecasts."
)
INDEPENDENT_IMPLICATION_CONFIRM = (
    "Operators should confirm outer waiting-pontoon treatment with the Port of "
    "Cinderport Authority before committing May schedules because neither "
    "primary notice confirms whether the rate applies there."
)
INDEPENDENT_COUNTEREVIDENCE = (
    "Both primary records report an unadopted earlier trade-newsletter proposal "
    "of £61 per metre per day; the Port of Cinderport Authority order and the "
    "Cinderport Marine Licensing Office register instead confirm £56."
)
RESPONSE_KEYS = {"schemaVersion", "tenantId", "runId", "decision", "reason"}
_UNSET = object()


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


def independent_coverage(
    *,
    items=(),
    complete: bool = True,
    snapshot_id: str = INDEPENDENT_COVERAGE_SNAPSHOT_ID,
    revision: str = INDEPENDENT_COVERAGE_REVISION,
    scope: Scope | None = None,
) -> CoverageSnapshot:
    return CoverageSnapshot(
        snapshot_id=snapshot_id,
        revision=revision,
        scope=Scope(TENANT, SITE) if scope is None else scope,
        items=tuple(items),
        complete=complete,
    )


def independent_coverage_item(
    *,
    fact_value: str | None = None,
    fact_key: str = INDEPENDENT_FINDING_ID,
    revision: str = "r2",
    topic_identity: str = INDEPENDENT_TOPIC,
    canonical_id: str = INDEPENDENT_CANONICAL_ID,
    scope: str = "",
    qualification: str = "",
    facts: tuple[FactAssertion, ...] | None = None,
) -> CoverageItem:
    if facts is None:
        assert fact_value is not None
        facts = (
            FactAssertion(
                key=fact_key,
                value=fact_value,
                scope=scope,
                qualification=qualification,
            ),
        )
    return CoverageItem(
        canonical_id=canonical_id,
        revision=revision,
        topic_identity=topic_identity,
        facts=tuple(facts),
        locales=("en",),
    )


def independent_context_for(*, coverage=_UNSET, **overrides):
    values = {
        "expected_companion_digest": INDEPENDENT_COMPANION_DIGEST,
        "scope": Scope(TENANT, SITE),
        "profile_id": INDEPENDENT_PROFILE_ID,
        "profile_revision": PROFILE_REVISION,
        "profile_hash": PROFILE_HASH,
        "context_expiry": CONTEXT_EXPIRY,
        "change_led": True,
        "assignment_id": INDEPENDENT_ASSIGNMENT_ID,
        "purpose": "article",
        "topic_identity": INDEPENDENT_TOPIC,
        "coverage": independent_coverage() if coverage is _UNSET else coverage,
    }
    values.update(overrides)
    return TrustedResearchAssessmentContext(**values)


def run_independent_adapter(coverage: CoverageSnapshot | None):
    fixture = load_fixture(INDEPENDENT_SCENARIO)
    return build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        tenant=TENANT,
        site_id=SITE,
        run_id=fixture["runId"],
        profile_revision=PROFILE_REVISION,
        profile_hash=PROFILE_HASH,
        assignment_id=INDEPENDENT_ASSIGNMENT_ID,
        purpose="article",
        topic_identity=INDEPENDENT_TOPIC,
        profile_id=INDEPENDENT_PROFILE_ID,
        context_expiry=CONTEXT_EXPIRY,
        as_of=FRESH_NOW,
        expected_companion_digest=INDEPENDENT_COMPANION_DIGEST,
        coverage=coverage,
    )


def provider_finding_id(
    *,
    statement: str,
    what_changed: str,
    affected_segments,
    confidence: str,
    source_ids,
) -> str:
    body = canonical_json(
        {
            "statement": statement,
            "whatChanged": what_changed,
            "affectedSegments": list(affected_segments),
            "confidence": confidence,
            "sourceIds": sorted(set(source_ids)),
        }
    )
    return "mkt_find:" + hashlib.sha256(body.encode("utf-8")).hexdigest()[:24]


def refreshed_independent_fixture():
    """Same statement after source URL/id, fetchedAt and metadata refresh."""

    fixture = copy.deepcopy(load_fixture(INDEPENDENT_SCENARIO))
    legacy = fixture["legacy"]["body"]
    companion = fixture["companion"]["body"]
    mapping: dict[str, tuple[str, str]] = {}
    for source in legacy["sources"]:
        old_id = source["sourceId"]
        new_url = source["url"] + "?refresh=2027-04-05"
        new_id = "deepseek:" + hashlib.sha256(
            new_url.encode("utf-8")
        ).hexdigest()[:16]
        mapping[old_id] = (new_id, new_url)
        source["sourceId"] = new_id
        source["url"] = new_url
        source["fetchedAt"] = "2027-04-05T09:30:00.000Z"
    for finding in legacy["findings"]:
        finding["sourceIds"] = [
            mapping[source_id][0] for source_id in finding["sourceIds"]
        ]
    for read_source in companion["readSources"]:
        new_id, new_url = mapping[read_source["sourceId"]]
        read_source["sourceId"] = new_id
        read_source["url"] = new_url
    report_finding = companion["report"]["findings"][0]
    report_finding["confidence"] = "medium"
    report_finding["affectedSegments"] = [
        *report_finding["affectedSegments"],
        "Independent cargo barge operators refreshing May schedules",
    ]
    companion["report"]["confidence"] = "medium"
    read_by_ref = {row["ref"]: row["sourceId"] for row in companion["readSources"]}
    new_finding_id = provider_finding_id(
        statement=report_finding["statement"],
        what_changed=report_finding["whatChanged"],
        affected_segments=report_finding["affectedSegments"],
        confidence=report_finding["confidence"],
        source_ids=[read_by_ref[ref] for ref in report_finding["sourceRefs"]],
    )
    report_finding["findingId"] = new_finding_id
    legacy_digest = "sha256:" + hashlib.sha256(
        canonical_json(legacy).encode("utf-8")
    ).hexdigest()
    companion["researchResultDigest"] = legacy_digest
    companion_digest = "sha256:" + hashlib.sha256(
        canonical_json(companion).encode("utf-8")
    ).hexdigest()
    return fixture, new_finding_id, companion_digest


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
        reason="missing_reporting",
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


def test_independent_provenance_fixture_is_verbatim_and_context_pins_match():
    raw = (FIXTURE_DIR / f"{INDEPENDENT_SCENARIO}.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == INDEPENDENT_FIXTURE_SHA256
    fixture = load_fixture(INDEPENDENT_SCENARIO)
    assert fixture["schemaVersion"] == "research-api-fixture/1"
    assert fixture["scenario"] == INDEPENDENT_SCENARIO
    assert fixture["runId"] == "run_api_fixture_findings_independent_provenance"
    assert fixture["tenantId"] == TENANT
    legacy_body = fixture["legacy"]["body"]
    companion_body = fixture["companion"]["body"]
    assert legacy_body["siteId"] == SITE
    assert len(legacy_body["sources"]) == 2
    assert len({row["url"] for row in legacy_body["sources"]}) == 2
    assert len(companion_body["readSources"]) == 2
    assert companion_body["researchResultDigest"] == INDEPENDENT_LEGACY_DIGEST
    recomputed_legacy = "sha256:" + hashlib.sha256(
        canonical_json(legacy_body).encode("utf-8")
    ).hexdigest()
    recomputed_companion = "sha256:" + hashlib.sha256(
        canonical_json(companion_body).encode("utf-8")
    ).hexdigest()
    assert recomputed_legacy == INDEPENDENT_LEGACY_DIGEST
    assert recomputed_companion == INDEPENDENT_COMPANION_DIGEST
    assert companion_body["report"]["findings"][0]["findingId"] == (
        INDEPENDENT_FINDING_ID
    )
    assert companion_body["report"]["findings"][0]["statement"] == (
        INDEPENDENT_STATEMENT
    )
    handoff = handoff_for(INDEPENDENT_SCENARIO)
    assert handoff["envelopeDigest"] == INDEPENDENT_COMPANION_DIGEST
    readme = (FIXTURE_DIR / "README.md").read_text(encoding="utf-8")
    assert "37fc3582260de22c3dae330cb41be733604f1d5e" in readme
    assert "37fc358" in readme


def test_independent_provenance_assessment_endpoint_coverage_decisions(
    tmp_path, deny_external
):
    settings = make_settings(tmp_path)
    app = create_app(settings, start_worker=False)
    current: dict[str, CoverageSnapshot | None] = {"coverage": independent_coverage()}
    app.include_router(
        create_research_assessment_router(
            context_resolver=lambda tenant, run_id: independent_context_for(
                coverage=current["coverage"]
            ),
            clock=lambda: FRESH_NOW,
        )
    )
    fixture = load_fixture(INDEPENDENT_SCENARIO)
    run_id = fixture["runId"]
    request = request_for(INDEPENDENT_SCENARIO)
    assert request["handoff"]["envelopeDigest"] == INDEPENDENT_COMPANION_DIGEST
    cases = [
        (
            "verified_empty_coverage",
            independent_coverage(),
            "needs_reporting",
            "missing_reporting",
        ),
        (
            # Hypothetical policy-only same-key example. A realistic prior
            # snapshot keys the old tariff by its own content-derived finding
            # id and is covered by the next case.
            "hypothetical_same_key_older_tariff",
            independent_coverage(
                items=(
                    independent_coverage_item(fact_value=INDEPENDENT_OLD_TARIFF_FACT),
                )
            ),
            "needs_reporting",
            "missing_reporting",
        ),
        (
            "realistic_prior_snapshot_distinct_fact_key",
            independent_coverage(
                items=(
                    independent_coverage_item(
                        fact_key=PRIOR_OLDER_TARIFF_FACT_KEY,
                        fact_value=INDEPENDENT_OLD_TARIFF_FACT,
                        revision=PRIOR_OLDER_TARIFF_REVISION,
                    ),
                )
            ),
            "needs_reporting",
            "missing_reporting",
        ),
        (
            "identical_statement_under_unrelated_key",
            independent_coverage(
                items=(
                    independent_coverage_item(
                        fact_key=UNRELATED_FACT_KEY,
                        fact_value=INDEPENDENT_STATEMENT,
                        revision=UNRELATED_FACT_REVISION,
                    ),
                )
            ),
            "needs_reporting",
            "missing_reporting",
        ),
        (
            "accurate_coverage",
            independent_coverage(
                items=(
                    independent_coverage_item(
                        fact_value=INDEPENDENT_STATEMENT, revision="r3"
                    ),
                )
            ),
            "needs_reporting",
            "missing_reporting",
        ),
        (
            "qualified_prior_legacy_fact",
            independent_coverage(
                items=(
                    independent_coverage_item(
                        fact_key=PRIOR_OLDER_TARIFF_FACT_KEY,
                        fact_value=INDEPENDENT_STATEMENT,
                        qualification="seasonal",
                        revision=PRIOR_OLDER_TARIFF_REVISION,
                    ),
                )
            ),
            "needs_reporting",
            "missing_reporting",
        ),
        (
            "scoped_prior_legacy_fact",
            independent_coverage(
                items=(
                    independent_coverage_item(
                        fact_key=PRIOR_OLDER_TARIFF_FACT_KEY,
                        fact_value=INDEPENDENT_STATEMENT,
                        scope="seasonal",
                        revision=PRIOR_OLDER_TARIFF_REVISION,
                    ),
                )
            ),
            "needs_reporting",
            "missing_reporting",
        ),
        (
            "qualified_aligned_current_key",
            independent_coverage(
                items=(
                    independent_coverage_item(
                        fact_key=INDEPENDENT_FINDING_ID,
                        fact_value=INDEPENDENT_STATEMENT,
                        qualification="seasonal",
                        revision="r3",
                    ),
                )
            ),
            "needs_reporting",
            "missing_reporting",
        ),
        (
            "ambiguous_prior_legacy_keys",
            independent_coverage(
                items=(
                    independent_coverage_item(
                        facts=(
                            FactAssertion(
                                key=PRIOR_OLDER_TARIFF_FACT_KEY,
                                value=INDEPENDENT_STATEMENT,
                            ),
                            FactAssertion(
                                key=PRIOR_ALTERNATE_LEGACY_KEY,
                                value=INDEPENDENT_STATEMENT,
                            ),
                        ),
                        revision=PRIOR_OLDER_TARIFF_REVISION,
                    ),
                )
            ),
            "needs_reporting",
            "missing_reporting",
        ),
        (
            "legacy_key_only_outside_validated_target",
            independent_coverage(
                items=(
                    independent_coverage_item(
                        facts=(),
                        canonical_id="guide_cinderport_berthing_fees",
                        revision="r2",
                    ),
                    independent_coverage_item(
                        fact_key=INDEPENDENT_FINDING_ID,
                        fact_value=INDEPENDENT_STATEMENT,
                        canonical_id="guide_other_topic",
                        topic_identity=OTHER_TOPIC,
                        revision="r1",
                    ),
                )
            ),
            "needs_reporting",
            "missing_reporting",
        ),
        (
            "cross_topic_only_legacy_key",
            independent_coverage(
                items=(
                    independent_coverage_item(
                        fact_key=INDEPENDENT_FINDING_ID,
                        fact_value=INDEPENDENT_STATEMENT,
                        topic_identity=OTHER_TOPIC,
                        revision="r1",
                    ),
                )
            ),
            "needs_reporting",
            "missing_reporting",
        ),
        (
            "ambiguous_coverage_targets",
            independent_coverage(
                items=(
                    independent_coverage_item(
                        fact_key=INDEPENDENT_FINDING_ID,
                        fact_value=INDEPENDENT_STATEMENT,
                        canonical_id="guide_cinderport_berthing_fees_a",
                        revision="r2",
                    ),
                    independent_coverage_item(
                        fact_key=PRIOR_OLDER_TARIFF_FACT_KEY,
                        fact_value=INDEPENDENT_STATEMENT,
                        canonical_id="guide_cinderport_berthing_fees_b",
                        revision="r3",
                    ),
                )
            ),
            "needs_reporting",
            "ambiguous_target",
        ),
        (
            "absent_coverage",
            None,
            "needs_reporting",
            "unknown_coverage",
        ),
        (
            "incomplete_coverage",
            independent_coverage(complete=False),
            "needs_reporting",
            "unknown_coverage",
        ),
        (
            "scope_mismatched_coverage",
            independent_coverage(scope=Scope(TENANT, "other_site")),
            "needs_reporting",
            "scope_mismatch",
        ),
    ]
    before_files = sorted(p.name for p in Path(settings.artifact_dir).rglob("*"))
    with TestClient(app) as client:
        before = db_counts(settings.db_path)
        for label, coverage, decision, reason in cases:
            current["coverage"] = coverage
            response = client.post(
                "/v1/research-assessments",
                json=request,
                headers=auth(),
            )
            assert_minimal(
                response,
                decision=decision,
                reason=reason,
                run_id=run_id,
            )
            assert "cinderport" not in response.text.lower(), label
            assert "should" not in response.text.lower(), label
            assert "budget" not in response.text.lower(), label
            assert "undetermined" not in response.text.lower(), label
        after = db_counts(settings.db_path)
    assert before == after
    assert sorted(p.name for p in Path(settings.artifact_dir).rglob("*")) == before_files
    assert deny_external == []


def test_realistic_prior_snapshot_preserves_target_revision_and_no_semantic_dedup():
    assert PRIOR_OLDER_TARIFF_FACT_KEY != INDEPENDENT_FINDING_ID
    assert UNRELATED_FACT_KEY != INDEPENDENT_FINDING_ID
    assert PRIOR_OLDER_TARIFF_FACT_KEY != UNRELATED_FACT_KEY
    assert not UNRELATED_FACT_KEY.startswith("mkt_find:")
    stable_key = editorial_comparison_key(
        tenant=TENANT,
        site_id=SITE,
        topic_identity=INDEPENDENT_TOPIC,
        statement=INDEPENDENT_STATEMENT,
    )
    cases = (
        (
            "hypothetical_same_key_older_tariff",
            INDEPENDENT_FINDING_ID,
            INDEPENDENT_OLD_TARIFF_FACT,
            "r6",
            "update_existing_fact_differs",
            INDEPENDENT_FINDING_ID,
        ),
        (
            "realistic_prior_snapshot_distinct_fact_key",
            PRIOR_OLDER_TARIFF_FACT_KEY,
            INDEPENDENT_OLD_TARIFF_FACT,
            PRIOR_OLDER_TARIFF_REVISION,
            "update_existing_missing_facts",
            stable_key,
        ),
        (
            "identical_statement_under_unrelated_key",
            UNRELATED_FACT_KEY,
            INDEPENDENT_STATEMENT,
            UNRELATED_FACT_REVISION,
            "update_existing_missing_facts",
            stable_key,
        ),
    )
    for label, fact_key, fact_value, revision, reason, comparison_key in cases:
        coverage = independent_coverage(
            items=(
                independent_coverage_item(
                    fact_key=fact_key,
                    fact_value=fact_value,
                    revision=revision,
                ),
            )
        )
        coverage_before = copy.deepcopy(coverage)
        result = run_independent_adapter(coverage)
        assert result.consideration, label
        assert result.inputs is not None, label
        assert result.material is not None, label
        assert result.provenance is not None, label
        assert result.material.findings[0].finding_id == INDEPENDENT_FINDING_ID, label
        assert result.provenance.finding_ids == (INDEPENDENT_FINDING_ID,), label
        assert result.inputs.request.required_facts[0].key == comparison_key, label
        assert result.inputs.request.coverage is coverage, label
        assert coverage == coverage_before, label
        packet = build_reporting_packet(
            result.inputs.manifest,
            expected=result.inputs.expected,
            request=result.inputs.request,
            provenance=result.inputs.provenance,
        )
        assert packet.hold is None, label
        assert packet.decision is not None, label
        # Unverified sources remain ineligible, so the real policy must hold
        # instead of acting on the synthetic prior coverage snapshot.
        assert packet.decision.disposition == "needs_reporting", label
        assert packet.decision.reason == "missing_reporting", label
        assert packet.decision.target is None, label
        assert packet.decision.missing_refs == (f"fact:{comparison_key}",), label
        # The supplied prior snapshot itself remains untouched.
        assert coverage.items[0].revision == revision, label
        if fact_key == UNRELATED_FACT_KEY:
            # The current statement is byte-identical under an unrelated
            # arbitrary key; opaque-key policy still sees the required stable
            # fact as missing and performs no semantic deduplication.
            assert fact_value == INDEPENDENT_STATEMENT
            assert coverage.items[0].facts == (
                FactAssertion(key=UNRELATED_FACT_KEY, value=INDEPENDENT_STATEMENT),
            )


def test_refreshed_metadata_unchanged_statement_skips_via_prior_legacy_key(
    tmp_path, deny_external
):
    fixture, refreshed_finding_id, refreshed_digest = (
        refreshed_independent_fixture()
    )
    assert refreshed_finding_id != INDEPENDENT_FINDING_ID
    assert refreshed_digest != INDEPENDENT_COMPANION_DIGEST
    companion_finding = fixture["companion"]["body"]["report"]["findings"][0]
    assert companion_finding["statement"] == INDEPENDENT_STATEMENT
    assert companion_finding["findingId"] == refreshed_finding_id
    prior_coverage = independent_coverage(
        items=(
            independent_coverage_item(
                fact_key=INDEPENDENT_FINDING_ID,
                fact_value=INDEPENDENT_STATEMENT,
                revision="r7",
            ),
        )
    )
    coverage_before = copy.deepcopy(prior_coverage)
    result = build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        tenant=TENANT,
        site_id=SITE,
        run_id=fixture["runId"],
        profile_revision=PROFILE_REVISION,
        profile_hash=PROFILE_HASH,
        assignment_id=INDEPENDENT_ASSIGNMENT_ID,
        purpose="article",
        topic_identity=INDEPENDENT_TOPIC,
        profile_id=INDEPENDENT_PROFILE_ID,
        context_expiry=CONTEXT_EXPIRY,
        as_of=FRESH_NOW,
        expected_companion_digest=refreshed_digest,
        coverage=prior_coverage,
    )
    assert result.consideration
    assert result.inputs is not None
    assert result.material is not None
    assert result.provenance is not None
    assert result.material.findings[0].finding_id == refreshed_finding_id
    assert result.provenance.finding_ids == (refreshed_finding_id,)
    assert result.inputs.request.required_facts[0].key == INDEPENDENT_FINDING_ID
    for entries in result.inputs.provenance.records.values():
        for record in entries:
            assert record.fact.key == INDEPENDENT_FINDING_ID
            assert record.fact.value == INDEPENDENT_STATEMENT
    assert result.inputs.request.coverage is prior_coverage
    assert prior_coverage == coverage_before
    # Without a legacy key in coverage the refreshed run uses the same stable
    # Editorial comparison key as the original run, independent of findingId.
    stable_key = editorial_comparison_key(
        tenant=TENANT,
        site_id=SITE,
        topic_identity=INDEPENDENT_TOPIC,
        statement=INDEPENDENT_STATEMENT,
    )
    refreshed_empty = build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        tenant=TENANT,
        site_id=SITE,
        run_id=fixture["runId"],
        profile_revision=PROFILE_REVISION,
        profile_hash=PROFILE_HASH,
        assignment_id=INDEPENDENT_ASSIGNMENT_ID,
        purpose="article",
        topic_identity=INDEPENDENT_TOPIC,
        profile_id=INDEPENDENT_PROFILE_ID,
        context_expiry=CONTEXT_EXPIRY,
        as_of=FRESH_NOW,
        expected_companion_digest=refreshed_digest,
        coverage=independent_coverage(),
    )
    assert refreshed_empty.consideration and refreshed_empty.inputs is not None
    assert refreshed_empty.inputs.request.required_facts[0].key == stable_key
    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None
    assert packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"

    settings = make_settings(tmp_path)
    app = create_app(settings, start_worker=False)
    app.include_router(
        create_research_assessment_router(
            context_resolver=lambda tenant, run_id: independent_context_for(
                coverage=prior_coverage,
                expected_companion_digest=refreshed_digest,
            ),
            clock=lambda: FRESH_NOW,
        )
    )
    body = {
        "schemaVersion": "research-assessment/1",
        "tenantId": TENANT,
        "runId": fixture["runId"],
        "handoff": {
            "schemaVersion": "platform-market-intelligence-handoff/1",
            "legacyResponse": copy.deepcopy(fixture["legacy"]),
            "companionResponse": copy.deepcopy(fixture["companion"]),
            "envelopeDigest": refreshed_digest,
        },
    }
    before_files = sorted(p.name for p in Path(settings.artifact_dir).rglob("*"))
    with TestClient(app) as client:
        before = db_counts(settings.db_path)
        response = client.post(
            "/v1/research-assessments",
            json=body,
            headers=auth(),
        )
        after = db_counts(settings.db_path)
    assert_minimal(
        response,
        decision="needs_reporting",
        reason="missing_reporting",
        run_id=fixture["runId"],
    )
    assert "cinderport" not in response.text.lower()
    assert before == after
    assert sorted(p.name for p in Path(settings.artifact_dir).rglob("*")) == before_files
    assert deny_external == []


def test_independent_provenance_uncertainty_and_advice_stay_non_fact(deny_external):
    fixture = load_fixture(INDEPENDENT_SCENARIO)
    result = build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        tenant=TENANT,
        site_id=SITE,
        run_id=fixture["runId"],
        profile_revision=PROFILE_REVISION,
        profile_hash=PROFILE_HASH,
        assignment_id=INDEPENDENT_ASSIGNMENT_ID,
        purpose="article",
        topic_identity=INDEPENDENT_TOPIC,
        profile_id=INDEPENDENT_PROFILE_ID,
        context_expiry=CONTEXT_EXPIRY,
        as_of=FRESH_NOW,
        expected_companion_digest=INDEPENDENT_COMPANION_DIGEST,
        coverage=independent_coverage(),
    )
    assert result.consideration
    assert result.reason == "findings_for_consideration"
    assert result.inputs is not None
    material = result.material
    assert material is not None
    assert material.confidence == "high"
    assert result.unresolved_questions == (INDEPENDENT_UNRESOLVED_QUESTION,)
    assert result.uncertainty == (INDEPENDENT_UNRESOLVED_QUESTION,)
    assert result.implications == (
        INDEPENDENT_IMPLICATION_BUDGET,
        INDEPENDENT_IMPLICATION_CONFIRM,
    )
    assert result.counterevidence == (INDEPENDENT_COUNTEREVIDENCE,)
    assert [fact.statement for fact in result.facts] == [INDEPENDENT_STATEMENT]
    assert result.facts[0].finding_id == INDEPENDENT_FINDING_ID
    assert len(result.facts[0].citations) == 2
    assert len({citation.url for citation in result.facts[0].citations}) == 2

    inputs = result.inputs
    manifest_text = json.dumps(inputs.manifest, ensure_ascii=False).lower()
    for phrase in (
        "should budget",
        "should confirm",
        "operators should",
        "waste-handling charge from may cost forecasts",
    ):
        assert phrase not in manifest_text
    assert any(
        "outer waiting-pontoon treatment as undetermined" in passage["quote"]
        for passage in inputs.manifest["passages"]
    )
    assert any(
        "unadopted earlier trade-newsletter proposal of £61" in passage["quote"]
        for passage in inputs.manifest["passages"]
    )
    stable_key = editorial_comparison_key(
        tenant=TENANT,
        site_id=SITE,
        topic_identity=INDEPENDENT_TOPIC,
        statement=INDEPENDENT_STATEMENT,
    )
    assert result.provenance is not None
    assert result.provenance.finding_ids == (INDEPENDENT_FINDING_ID,)
    assert result.inputs.request.required_facts[0].key == stable_key
    for entries in inputs.provenance.records.values():
        for record in entries:
            assert record.fact.key == stable_key
            assert record.fact.value == INDEPENDENT_STATEMENT
            assert "should" not in record.fact.value.lower()
            assert "budget" not in record.fact.value.lower()
            assert "undetermined" not in record.fact.value.lower()

    packet = build_reporting_packet(
        inputs.manifest,
        expected=inputs.expected,
        request=inputs.request,
        provenance=inputs.provenance,
    )
    assert packet.hold is None
    assert packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_reporting"
    for source in packet.sources:
        for passage in source.passages:
            lowered = passage.lower()
            assert "should budget" not in lowered
            assert "should confirm" not in lowered
    assert deny_external == []
