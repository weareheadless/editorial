"""Offline tests for the opt-in trusted Platform lookup resolver.

The resolver is mounted explicitly on a real ``editorial.api.create_app`` app
with an injected async synthetic Platform lookup and trusted clock. No network,
database write, artifact write, writer, research or adapter call is expected.
"""

from __future__ import annotations

import copy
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
from editorial.providers.commission import Scope
from editorial.research_assessment_api import (
    RESPONSE_SCHEMA,
    create_research_assessment_router,
)
from editorial.research_assessment_resolver import (
    LOOKUP_SCHEMA,
    create_platform_context_resolver,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "research_api"
TENANT = "t_api_fixture"
SITE = "s_api_fixture"
PROFILE_ID = "p_cinderport_desk"
PROFILE_REVISION = 4
PROFILE_HASH = (
    "sha256:a1c07953f5df8cab7a662e75146056db112353fd48c48898be85f3ef4ed427d9"
)
ASSIGNMENT_ID = "post_api_fixture_independent"
TOPIC = "cinderport:inner-harbour-berthing-fees:2027"
INDEPENDENT_SCENARIO = "findings_independent_provenance"
INDEPENDENT_RUN_ID = "run_api_fixture_findings_independent_provenance"
INDEPENDENT_COMPANION_DIGEST = (
    "sha256:6aede16e4613bb855c99fc374460c0ff14bb9f65724dbbede7454024e35f9490"
)
INDEPENDENT_FINDING_ID = "mkt_find:0f70465864574202efa1b132"
INDEPENDENT_STATEMENT = (
    "Cinderport's 2027 inner harbour commercial berthing fee for visiting cargo "
    "barges rises from £48 to £56 per metre per day from 1 May 2027, and the "
    "separate £12 weekly waste-handling charge is withdrawn from the same date."
)
INDEPENDENT_OLD_TARIFF_FACT = (
    "Cinderport inner harbour commercial berthing fee was £48 per metre per day "
    "in the 2026 tariff."
)
CANONICAL_ID = "guide_cinderport_berthing_fees"
COVERAGE_SNAPSHOT_ID = "cov_cinderport_1"
COVERAGE_REVISION = "cov_rev_1"
FRESH_NOW = datetime(2027, 4, 5, 10, 0, tzinfo=timezone.utc)
EXPIRED_NOW = datetime(2027, 4, 6, 10, 0, tzinfo=timezone.utc)
CONTEXT_EXPIRY = "2027-04-06T10:00:00Z"
COVERAGE_OBSERVED = "2027-04-05T09:30:00Z"
COVERAGE_EXPIRES = "2027-04-06T09:30:00Z"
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


def request_for(name: str, *, tenant: str = TENANT) -> dict:
    fixture = load_fixture(name)
    companion = copy.deepcopy(fixture["companion"])
    digest = (
        INDEPENDENT_COMPANION_DIGEST
        if name == INDEPENDENT_SCENARIO
        else None
    )
    return {
        "schemaVersion": "research-assessment/1",
        "tenantId": tenant,
        "runId": fixture["runId"],
        "handoff": {
            "schemaVersion": "platform-market-intelligence-handoff/1",
            "legacyResponse": copy.deepcopy(fixture["legacy"]),
            "companionResponse": companion,
            "envelopeDigest": digest,
        },
    }


def coverage_fact(
    *,
    key: str = INDEPENDENT_FINDING_ID,
    value: str = INDEPENDENT_STATEMENT,
    scope: str = "",
    qualification: str = "",
) -> dict:
    return {
        "key": key,
        "value": value,
        "scope": scope,
        "qualification": qualification,
    }


def coverage_item(
    *,
    facts: list[dict] | None = None,
    canonical_id: str = CANONICAL_ID,
    revision: str = "r3",
    topic: str = TOPIC,
) -> dict:
    return {
        "canonicalId": canonical_id,
        "revision": revision,
        "topicIdentity": topic,
        "facts": [coverage_fact()] if facts is None else facts,
        "aliases": [],
        "locales": ["en"],
        "adapters": [],
    }


def lookup_coverage(
    *,
    items: list[dict] | None = None,
    complete: bool = True,
    snapshot_id: str = COVERAGE_SNAPSHOT_ID,
    revision: str = COVERAGE_REVISION,
    observed_at: str = COVERAGE_OBSERVED,
    expires_at: str = COVERAGE_EXPIRES,
    scope: dict | None = None,
) -> dict:
    return {
        "snapshotId": snapshot_id,
        "revision": revision,
        "scope": {"tenantId": TENANT, "siteId": SITE} if scope is None else scope,
        "complete": complete,
        "observedAt": observed_at,
        "expiresAt": expires_at,
        "items": [] if items is None else items,
    }


def lookup_assignment(
    *,
    question: str | None = None,
    companion: dict | None = None,
    coverage=_UNSET,
    target: dict | None = None,
    **overrides,
) -> dict:
    fixture = load_fixture(INDEPENDENT_SCENARIO)
    if question is None:
        question = fixture["legacy"]["body"]["question"]
    values = {
        "assignmentId": ASSIGNMENT_ID,
        "eligible": True,
        "purpose": "article",
        "question": question,
        "changeLed": True,
        "topicIdentity": TOPIC,
        "companion": (
            {"status": "present", "digest": INDEPENDENT_COMPANION_DIGEST}
            if companion is None
            else companion
        ),
        "contextExpiry": CONTEXT_EXPIRY,
        "target": target,
        "manifestId": "",
        "coverage": (
            lookup_coverage(items=[coverage_item()])
            if coverage is _UNSET
            else coverage
        ),
    }
    values.update(overrides)
    return values


def lookup_response(
    *,
    assignments: list[dict] | None = None,
    tenant: str = TENANT,
    run_id: str = INDEPENDENT_RUN_ID,
    site_id: str = SITE,
    schema_version: str = LOOKUP_SCHEMA,
    profile: dict | None = None,
    **overrides,
) -> dict:
    values = {
        "schemaVersion": schema_version,
        "tenantId": tenant,
        "runId": run_id,
        "siteId": site_id,
        "profile": {
            "id": PROFILE_ID,
            "revision": PROFILE_REVISION,
            "hash": PROFILE_HASH,
        }
        if profile is None
        else profile,
        "assignments": [lookup_assignment()] if assignments is None else assignments,
    }
    values.update(overrides)
    return values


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
            "other-token": Token(
                token="other-token",
                tenant="other_tenant",
                scopes={"read", "write"},
            ),
        },
    )


def auth(token: str = "write-token") -> dict[str, str]:
    return {"authorization": f"Bearer {token}"}


class SyntheticLookup:
    def __init__(self, result=None, *, error: Exception | None = None):
        self.result = result
        self.error = error
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, tenant: str, run_id: str):
        self.calls.append((tenant, run_id))
        if self.error is not None:
            raise self.error
        if callable(self.result):
            return self.result(tenant, run_id)
        return copy.deepcopy(self.result)


class SteppingClock:
    """Trusted clock whose value changes between resolver lookup and endpoint."""

    def __init__(self, *values: datetime):
        self.values = list(values)
        self.index = 0

    def __call__(self) -> datetime:
        value = self.values[min(self.index, len(self.values) - 1)]
        self.index += 1
        return value


def mount(
    tmp_path: Path,
    *,
    lookup,
    clock=lambda: FRESH_NOW,
):
    settings = make_settings(tmp_path)
    app = create_app(settings, start_worker=False)
    resolver = create_platform_context_resolver(lookup=lookup, clock=clock)
    app.include_router(
        create_research_assessment_router(
            context_resolver=resolver,
            clock=clock,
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


def assert_decision(response, *, decision: str, reason: str, run_id: str = INDEPENDENT_RUN_ID):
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


def test_no_match_returns_404_and_wrong_run_is_generic_503(tmp_path):
    lookup = SyntheticLookup(None)
    settings, app = mount(tmp_path, lookup=lookup)
    with TestClient(app) as client:
        missing = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert missing.status_code == 404
    assert missing.json() == {"error": "assessment context not found"}
    assert lookup.calls == [(TENANT, INDEPENDENT_RUN_ID)]

    wrong_run = SyntheticLookup(
        lookup_response(
            run_id="run_api_fixture_some_other_run",
        )
    )
    settings2, app2 = mount(tmp_path / "wrong_run", lookup=wrong_run)
    with TestClient(app2) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert response.status_code == 503
    assert response.json() == {"error": "assessment context unavailable"}
    assert wrong_run.calls == [(TENANT, INDEPENDENT_RUN_ID)]


def test_no_eligible_assignment_returns_404(tmp_path):
    lookup = SyntheticLookup(
        lookup_response(assignments=[lookup_assignment(eligible=False)])
    )
    settings, app = mount(tmp_path, lookup=lookup)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert response.status_code == 404
    assert response.json() == {"error": "assessment context not found"}


def test_multiple_eligible_assignments_same_report_are_ambiguous_503(tmp_path):
    lookup = SyntheticLookup(
        lookup_response(
            assignments=[
                lookup_assignment(assignmentId="post_api_fixture_a"),
                lookup_assignment(assignmentId="post_api_fixture_b"),
            ]
        )
    )
    settings, app = mount(tmp_path, lookup=lookup)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert response.status_code == 503
    assert response.json() == {"error": "assessment context unavailable"}


def test_one_eligible_assignment_resolves_even_with_another_ineligible_same_report(tmp_path):
    lookup = SyntheticLookup(
        lookup_response(
            assignments=[
                lookup_assignment(assignmentId="post_api_fixture_a", eligible=True),
                lookup_assignment(assignmentId="post_api_fixture_b", eligible=False),
            ]
        )
    )
    settings, app = mount(tmp_path, lookup=lookup)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_decision(
        response,
        decision="needs_reporting",
        reason="missing_reporting",
    )


@pytest.mark.parametrize(
    "response_builder",
    [
        lambda: lookup_response(schema_version="research-assessment-lookup/2"),
        lambda: lookup_response(extra="nope"),
        lambda: lookup_response(
            profile={"id": PROFILE_ID, "revision": PROFILE_REVISION, "hash": "bad"}
        ),
        lambda: lookup_response(
            assignments=[lookup_assignment(changeLed="true")]
        ),
        lambda: lookup_response(
            assignments=[
                lookup_assignment(
                    companion={"status": "present", "digest": None}
                )
            ]
        ),
        lambda: lookup_response(
            assignments=[
                lookup_assignment(
                    companion={
                        "status": "missing",
                        "digest": INDEPENDENT_COMPANION_DIGEST,
                    }
                )
            ]
        ),
        lambda: lookup_response(
            assignments=[lookup_assignment(contextExpiry="2027-04-06T10:00:00")]
        ),
        lambda: lookup_response(
            assignments=[lookup_assignment(question="   ")]
        ),
        lambda: lookup_response(
            assignments=[
                lookup_assignment(
                    coverage=lookup_coverage(
                        scope={"tenantId": "other_tenant", "siteId": SITE}
                    )
                )
            ]
        ),
        lambda: lookup_response(
            assignments=[
                lookup_assignment(
                    coverage=lookup_coverage(observed_at="2027-04-06T09:30:00Z")
                )
            ]
        ),
        lambda: lookup_response(
            assignments=[
                lookup_assignment(
                    coverage=lookup_coverage(expires_at="not-a-time")
                )
            ]
        ),
    ],
)
def test_malformed_lookup_responses_are_generic_503(tmp_path, response_builder):
    secret = "SECRET-LOOKUP-MALFORMED-123"
    payload = response_builder()
    payload["secret"] = secret
    lookup = SyntheticLookup(payload)
    settings, app = mount(tmp_path, lookup=lookup)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert response.status_code == 503
    assert response.json() == {"error": "assessment context unavailable"}
    assert secret not in response.text


def test_lookup_outage_and_clock_outage_are_generic_503(tmp_path):
    secret = "SECRET-LOOKUP-OUTAGE-456"
    lookup = SyntheticLookup(error=RuntimeError(secret))
    settings, app = mount(tmp_path, lookup=lookup)
    with TestClient(app) as client:
        outage = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert outage.status_code == 503
    assert outage.json() == {"error": "assessment context unavailable"}
    assert secret not in outage.text

    def broken_clock():
        raise RuntimeError(secret)

    settings2, app2 = mount(
        tmp_path / "clock",
        lookup=SyntheticLookup(lookup_response()),
        clock=broken_clock,
    )
    with TestClient(app2) as client:
        clock_outage = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert clock_outage.status_code == 503
    assert clock_outage.json() == {"error": "assessment context unavailable"}
    assert secret not in clock_outage.text

    non_mapping = SyntheticLookup(["not", "a", "mapping"])
    settings3, app3 = mount(tmp_path / "nonmapping", lookup=non_mapping)
    with TestClient(app3) as client:
        malformed_shape = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert malformed_shape.status_code == 503
    assert malformed_shape.json() == {"error": "assessment context unavailable"}

    settings4, app4 = mount(
        tmp_path / "naive_clock",
        lookup=SyntheticLookup(lookup_response()),
        clock=lambda: datetime(2027, 4, 5, 10, 0),
    )
    with TestClient(app4) as client:
        naive_clock = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert naive_clock.status_code == 503
    assert naive_clock.json() == {"error": "assessment context unavailable"}


def test_fresh_accurate_coverage_skips_and_empty_coverage_is_new(tmp_path, deny_external):
    accurate = SyntheticLookup(lookup_response())
    settings, app = mount(tmp_path, lookup=accurate)
    before_files = sorted(p.name for p in Path(settings.artifact_dir).rglob("*"))
    with TestClient(app) as client:
        before = db_counts(settings.db_path)
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
        after = db_counts(settings.db_path)
    assert_decision(
        response,
        decision="needs_reporting",
        reason="missing_reporting",
    )
    assert accurate.calls == [(TENANT, INDEPENDENT_RUN_ID)]
    assert before == after
    assert sorted(p.name for p in Path(settings.artifact_dir).rglob("*")) == before_files

    empty = SyntheticLookup(
        lookup_response(assignments=[lookup_assignment(coverage=lookup_coverage(items=[]))])
    )
    settings2, app2 = mount(tmp_path / "empty", lookup=empty)
    with TestClient(app2) as client:
        empty_response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_decision(
        empty_response,
        decision="needs_reporting",
        reason="missing_reporting",
    )
    assert deny_external == []


def test_valid_target_pins_are_required_for_actionable_coverage(tmp_path):
    valid_target = SyntheticLookup(
        lookup_response(
            assignments=[
                lookup_assignment(
                    target={
                        "canonicalId": CANONICAL_ID,
                        "revision": "r3",
                    }
                )
            ]
        )
    )
    settings, app = mount(tmp_path, lookup=valid_target)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_decision(response, decision="needs_reporting", reason="missing_reporting")

    for target in (
        {"canonicalId": CANONICAL_ID, "revision": "wrong_revision"},
        {"canonicalId": "missing_target", "revision": "r3"},
    ):
        bad_target = SyntheticLookup(
            lookup_response(assignments=[lookup_assignment(target=target)])
        )
        settings2, app2 = mount(tmp_path / f"bad_{target['canonicalId']}", lookup=bad_target)
        with TestClient(app2) as client:
            bad_response = client.post(
                "/v1/research-assessments",
                json=request_for(INDEPENDENT_SCENARIO),
                headers=auth(),
            )
        assert bad_response.status_code == 503
        assert bad_response.json() == {"error": "assessment context unavailable"}


@pytest.mark.parametrize(
    "coverage",
    [
        None,
        lookup_coverage(items=[coverage_item()], complete=False),
        lookup_coverage(
            items=[coverage_item()],
            observed_at="2027-04-05T09:30:00Z",
            expires_at="2027-04-05T10:00:00Z",
        ),
        lookup_coverage(
            items=[coverage_item()],
            observed_at="2027-04-05T10:00:01Z",
            expires_at="2027-04-06T09:30:00Z",
        ),
    ],
    ids=["absent", "incomplete", "stale", "future_observed"],
)
def test_absent_stale_or_incomplete_coverage_cannot_authorize_actionable(
    tmp_path, coverage
):
    lookup = SyntheticLookup(
        lookup_response(assignments=[lookup_assignment(coverage=coverage)])
    )
    settings, app = mount(tmp_path, lookup=lookup)
    with TestClient(app) as client:
        before = db_counts(settings.db_path)
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
        after = db_counts(settings.db_path)
    assert_decision(
        response,
        decision="needs_reporting",
        reason="unknown_coverage",
    )
    assert before == after


def test_coverage_observed_at_boundary_is_inclusive_and_expiry_exclusive(tmp_path):
    at_observed = SyntheticLookup(
        lookup_response(
            assignments=[
                lookup_assignment(
                    coverage=lookup_coverage(
                        items=[coverage_item()],
                        observed_at="2027-04-05T10:00:00Z",
                        expires_at="2027-04-06T10:00:00Z",
                    )
                )
            ]
        )
    )
    settings, app = mount(tmp_path, lookup=at_observed)
    with TestClient(app) as client:
        allowed = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_decision(allowed, decision="needs_reporting", reason="missing_reporting")

    at_expiry = SyntheticLookup(
        lookup_response(
            assignments=[
                lookup_assignment(
                    coverage=lookup_coverage(
                        items=[coverage_item()],
                        observed_at="2027-04-05T09:30:00Z",
                        expires_at="2027-04-05T10:00:00Z",
                    )
                )
            ]
        )
    )
    settings2, app2 = mount(tmp_path / "expiry", lookup=at_expiry)
    with TestClient(app2) as client:
        stale = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    # now == expiresAt is stale (the window is half-open).
    assert_decision(
        stale,
        decision="needs_reporting",
        reason="unknown_coverage",
    )


def test_clock_advance_after_lookup_cannot_authorize_expired_coverage(tmp_path):
    coverage_expiry = datetime(2027, 4, 6, 9, 30, tzinfo=timezone.utc)
    clock = SteppingClock(FRESH_NOW, coverage_expiry)
    lookup = SyntheticLookup(lookup_response())
    settings, app = mount(tmp_path, lookup=lookup, clock=clock)
    with TestClient(app) as client:
        before = db_counts(settings.db_path)
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
        after = db_counts(settings.db_path)
    # Lookup accepted fresh coverage at FRESH_NOW, but the endpoint clock is
    # now exactly at coverage.expiresAt (earlier than assignment contextExpiry);
    # the resolver bound context_expiry to min(assignment, coverage expiry).
    assert_decision(
        response,
        decision="hold",
        reason="context_expired",
    )
    assert clock.index == 2
    assert before == after


def test_clock_regression_before_coverage_observed_cannot_authorize(tmp_path):
    regressed = datetime(2027, 4, 5, 9, 0, tzinfo=timezone.utc)
    clock = SteppingClock(FRESH_NOW, regressed)
    lookup = SyntheticLookup(lookup_response())
    settings, app = mount(tmp_path, lookup=lookup, clock=clock)
    with TestClient(app) as client:
        before = db_counts(settings.db_path)
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
        after = db_counts(settings.db_path)
    # Lookup accepted fresh coverage at FRESH_NOW, but the endpoint clock
    # regressed before coverage.observedAt (2027-04-05T09:30:00Z).
    assert_decision(
        response,
        decision="hold",
        reason="coverage_not_yet_valid",
    )
    assert clock.index == 2
    assert before == after


def test_companion_missing_digest_only_allowed_for_explicit_missing_companion(tmp_path):
    missing_fixture = load_fixture("missing_companion")
    missing_lookup = SyntheticLookup(
        lookup_response(
            run_id=missing_fixture["runId"],
            assignments=[
                lookup_assignment(
                    question=missing_fixture["legacy"]["body"]["question"],
                    companion={"status": "missing", "digest": None},
                    coverage=None,
                )
            ],
        )
    )
    settings, app = mount(tmp_path / "missing", lookup=missing_lookup)
    with TestClient(app) as client:
        missing_response = client.post(
            "/v1/research-assessments",
            json=request_for("missing_companion"),
            headers=auth(),
        )
    assert_decision(
        missing_response,
        decision="hold",
        reason="companion_missing",
        run_id=missing_fixture["runId"],
    )

    # A lookup that says the companion is missing cannot authorize a handoff
    # carrying a companion response.
    lookup_missing_for_present = SyntheticLookup(
        lookup_response(
            assignments=[
                lookup_assignment(
                    companion={"status": "missing", "digest": None},
                )
            ]
        )
    )
    settings2, app2 = mount(
        tmp_path / "mismatch", lookup=lookup_missing_for_present
    )
    with TestClient(app2) as client:
        mismatch = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_decision(
        mismatch,
        decision="hold",
        reason="missing_envelope_digest",
    )


def test_tenant_isolation_and_scope_mismatch_do_not_call_or_resolve_cross_tenant(tmp_path):
    lookup = SyntheticLookup(lookup_response())
    settings, app = mount(tmp_path, lookup=lookup)
    with TestClient(app) as client:
        wrong_token = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth("other-token"),
        )
    assert wrong_token.status_code == 403
    assert wrong_token.json() == {"error": "token is scoped to another tenant"}
    assert lookup.calls == []

    for index, (response, expected_status) in enumerate(
        (
            (lookup_response(tenant="other_tenant"), 503),
            (
                lookup_response(
                    assignments=[lookup_assignment(eligible=False)]
                ),
                404,
            ),
            (
                lookup_response(
                    assignments=[
                        lookup_assignment(
                            coverage=lookup_coverage(
                                scope={"tenantId": TENANT, "siteId": "other_site"}
                            )
                        )
                    ]
                ),
                503,
            ),
        )
    ):
        other = SyntheticLookup(response)
        settings2, app2 = mount(
            tmp_path / f"isolation_{index}", lookup=other
        )
        with TestClient(app2) as client:
            response_obj = client.post(
                "/v1/research-assessments",
                json=request_for(INDEPENDENT_SCENARIO),
                headers=auth(),
            )
        assert response_obj.status_code == expected_status
        if expected_status == 503:
            assert response_obj.json() == {"error": "assessment context unavailable"}
        else:
            assert response_obj.json() == {"error": "assessment context not found"}


def test_wrong_exact_question_is_a_policy_hold_not_an_actionable_decision(tmp_path):
    lookup = SyntheticLookup(
        lookup_response(
            assignments=[
                lookup_assignment(question="A different question entirely?")
            ]
        )
    )
    settings, app = mount(tmp_path, lookup=lookup)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_decision(
        response,
        decision="hold",
        reason="assignment_mismatch",
    )
