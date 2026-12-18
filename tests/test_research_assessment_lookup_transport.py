"""Offline tests for the opt-in async Platform lookup HTTP transport.

Every request uses ``httpx.MockTransport``; socket calls are denied and no live
network, Platform edit, registration, env change or database/artifact write is
expected. The transport is wired into the real trusted resolver and mounted
FastAPI assessment endpoint.
"""

from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from editorial.adapters.filesystem import FilesystemAdapter
from editorial.api import create_app
from editorial.providers import research as research_module
from editorial.providers import writer as writer_module
from editorial.research_assessment_api import create_research_assessment_router
from editorial.research_assessment_lookup_transport import (
    DEFAULT_TIMEOUT_SECONDS,
    LOOKUP_PATH,
    MAX_RESPONSE_BYTES,
    MAX_TIMEOUT_SECONDS,
    create_platform_lookup_transport,
)
from editorial.research_assessment_resolver import (
    ResearchAssessmentContextUnavailable,
    create_platform_context_resolver,
)
from tests.test_research_assessment_resolver import (
    FRESH_NOW,
    INDEPENDENT_RUN_ID,
    INDEPENDENT_SCENARIO,
    TENANT,
    assert_decision,
    auth,
    db_counts,
    lookup_assignment,
    lookup_coverage,
    lookup_response,
    make_settings,
    request_for,
)

ORIGIN = "https://platform.example"
TOKEN = "dedicated-platform-bearer-token-123"
LOOKUP_URL = f"{ORIGIN}{LOOKUP_PATH}"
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


class TrackingStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], *, delay: float = 0.0):
        self.chunks = chunks
        self.delay = delay
        self.yielded = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            if self.delay:
                await asyncio.sleep(self.delay)
            self.yielded += len(chunk)
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def mount_transport(
    tmp_path: Path,
    *,
    handler,
    origin: str = ORIGIN,
    token: str = TOKEN,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
):
    settings = make_settings(tmp_path)
    app = create_app(settings, start_worker=False)
    lookup = create_platform_lookup_transport(
        origin=origin,
        token=token,
        timeout=timeout,
        transport=httpx.MockTransport(handler),
    )
    resolver = create_platform_context_resolver(
        lookup=lookup,
        clock=lambda: FRESH_NOW,
    )
    app.include_router(
        create_research_assessment_router(
            context_resolver=resolver,
            clock=lambda: FRESH_NOW,
        )
    )
    return settings, app


def assert_unavailable(response) -> None:
    assert response.status_code == 503, response.text
    assert response.json() == {"error": "assessment context unavailable"}
    assert TOKEN not in response.text


def test_transport_posts_only_tenant_run_to_fixed_origin_and_endpoint_skips(
    tmp_path, deny_external
):
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=lookup_response())

    settings, app = mount_transport(
        tmp_path,
        handler=handler,
        origin=ORIGIN + "/",
    )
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
    assert len(seen) == 1
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == LOOKUP_URL
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    assert request.headers["content-type"].startswith("application/json")
    assert json.loads(request.content) == {
        "tenantId": TENANT,
        "runId": INDEPENDENT_RUN_ID,
    }
    assert set(json.loads(request.content)) == {"tenantId", "runId"}
    assert TOKEN not in response.text
    assert before == after
    assert sorted(p.name for p in Path(settings.artifact_dir).rglob("*")) == before_files
    assert deny_external == []


def test_transport_404_maps_to_none_and_endpoint_404(tmp_path):
    calls: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(404, json={"schemaVersion": "error/1"})

    settings, app = mount_transport(tmp_path, handler=handler)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert response.status_code == 404
    assert response.json() == {"error": "assessment context not found"}
    assert len(calls) == 1


@pytest.mark.parametrize(
    "status_code",
    [201, 204, 301, 302, 307, 308, 400, 500, 503],
)
def test_transport_rejects_redirects_and_non_200_without_following_or_retrying(
    tmp_path, status_code
):
    calls: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        headers = {"location": "https://evil.example/redirected"}
        return httpx.Response(status_code, headers=headers, json={"ok": False})

    settings, app = mount_transport(tmp_path, handler=handler)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_unavailable(response)
    assert len(calls) == 1
    assert all(str(call.url) == LOOKUP_URL for call in calls)


def test_transport_streams_bounded_1_mib_response(tmp_path):
    stream = TrackingStream(
        [
            b"{",
            b" " * MAX_RESPONSE_BYTES,
            b"}",
        ]
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    settings, app = mount_transport(tmp_path, handler=handler)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_unavailable(response)
    # Reading stopped as soon as the stream exceeded the bound; the third
    # chunk was never consumed and the response stream was closed.
    assert stream.yielded < 1 + MAX_RESPONSE_BYTES + 1
    assert stream.closed is True


def test_transport_rejects_declared_content_length_over_bound(tmp_path):
    calls: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            headers={"content-length": str(MAX_RESPONSE_BYTES + 1)},
            content=b"{}",
        )

    settings, app = mount_transport(tmp_path, handler=handler)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_unavailable(response)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "body",
    [
        b"{not json",
        b'{"schemaVersion":"research-assessment-lookup/1","schemaVersion":"x"}',
        b'{"schemaVersion": NaN}',
        b"[]",
        b"\xff\xfe",
        b"",
    ],
)
def test_transport_strict_json_failures_are_generic_without_echo(tmp_path, body):
    secret = "SECRET-BODY-DO-NOT-ECHO-789"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=body + (b" " + secret.encode() if body else secret.encode()),
            headers={"content-type": "application/json"},
        )

    settings, app = mount_transport(tmp_path, handler=handler)
    with TestClient(app) as client:
        response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_unavailable(response)
    assert secret not in response.text


def test_transport_uses_real_resolver_schema_and_scope_checks(tmp_path):
    for index, response_payload in enumerate(
        (
            lookup_response(tenant="other_tenant"),
            lookup_response(run_id="run_api_fixture_other_run"),
            lookup_response(
                assignments=[
                    lookup_assignment(
                        coverage=lookup_coverage(
                            scope={"tenantId": TENANT, "siteId": "other_site"}
                        )
                    )
                ]
            ),
        )
    ):
        calls: list[httpx.Request] = []

        async def handler(request: httpx.Request, payload=response_payload) -> httpx.Response:
            calls.append(request)
            return httpx.Response(200, json=payload)

        settings, app = mount_transport(
            tmp_path / f"scope_{index}", handler=handler
        )
        with TestClient(app) as client:
            response = client.post(
                "/v1/research-assessments",
                json=request_for(INDEPENDENT_SCENARIO),
                headers=auth(),
            )
        assert_unavailable(response)
        assert len(calls) == 1


def test_transport_bounded_timeout_and_credentials_are_sanitized(tmp_path):
    calls: list[httpx.Request] = []

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        await asyncio.sleep(0.2)
        return httpx.Response(200, json=lookup_response())

    settings, app = mount_transport(
        tmp_path / "timeout",
        handler=slow_handler,
        timeout=0.05,
    )
    with TestClient(app) as client:
        timeout_response = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_unavailable(timeout_response)
    assert len(calls) == 1

    async def failing_handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise RuntimeError(f"boom {TOKEN}")

    settings2, app2 = mount_transport(
        tmp_path / "failure",
        handler=failing_handler,
        token=TOKEN,
    )
    with TestClient(app2) as client:
        failure = client.post(
            "/v1/research-assessments",
            json=request_for(INDEPENDENT_SCENARIO),
            headers=auth(),
        )
    assert_unavailable(failure)

    async def direct():
        lookup = create_platform_lookup_transport(
            origin=ORIGIN,
            token=TOKEN,
            transport=httpx.MockTransport(failing_handler),
        )
        with pytest.raises(ResearchAssessmentContextUnavailable) as caught:
            await lookup(TENANT, INDEPENDENT_RUN_ID)
        assert TOKEN not in str(caught.value)
        assert TOKEN not in repr(caught.value)

    asyncio.run(direct())


def test_transport_rejects_bad_origin_token_and_timeout_configuration():
    invalid_origins = [
        "http://platform.example",
        "https://platform.example/api",
        "https://user:pass@platform.example",
        "https://platform.example?x=1",
        "https://platform.example#fragment",
        "platform.example",
        "https://platform.example\\evil",
        "https://platform.example:notaport",
    ]
    for origin in invalid_origins:
        with pytest.raises(ValueError):
            create_platform_lookup_transport(
                origin=origin,
                token=TOKEN,
                transport=httpx.MockTransport(lambda request: httpx.Response(500)),
            )

    invalid_tokens = [
        ("", None),
        (" SECRET-TOKEN", "SECRET-TOKEN"),
        ("SECRET-TOKEN ", "SECRET-TOKEN"),
        ("SECRET TOKEN", "SECRET TOKEN"),
        ("SECRET\r\nInjected: yes", "SECRET"),
        ("SECRET-TOKEN\t", "SECRET-TOKEN"),
    ]
    for token, secret in invalid_tokens:
        with pytest.raises(ValueError) as caught:
            create_platform_lookup_transport(
                origin=ORIGIN,
                token=token,
                transport=httpx.MockTransport(lambda request: httpx.Response(500)),
            )
        if secret is not None:
            assert secret not in str(caught.value)

    for timeout in (0, -1, float("inf"), float("nan"), MAX_TIMEOUT_SECONDS + 1, True):
        with pytest.raises(ValueError):
            create_platform_lookup_transport(
                origin=ORIGIN,
                token=TOKEN,
                timeout=timeout,
                transport=httpx.MockTransport(lambda request: httpx.Response(500)),
            )


def test_transport_rejects_invalid_lookup_arguments_before_request():
    calls: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=lookup_response())

    async def direct():
        lookup = create_platform_lookup_transport(
            origin=ORIGIN,
            token=TOKEN,
            transport=httpx.MockTransport(handler),
        )
        for tenant, run_id in (("", INDEPENDENT_RUN_ID), (TENANT, ""), (None, INDEPENDENT_RUN_ID)):
            with pytest.raises(ResearchAssessmentContextUnavailable):
                await lookup(tenant, run_id)  # type: ignore[arg-type]
        assert calls == []

    asyncio.run(direct())
