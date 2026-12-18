"""Opt-in single-call model transport boundary on the real OpenAIWriter.

Default provider-chain behaviour is unchanged (model_transport omitted). An
injected transport must be callable and explicitly authorized and metered; it
is called exactly once with the writer's normal request defaults, no retry or
fallback. Real prompts and artifact parsing remain in use.
"""

from __future__ import annotations

import json

import pytest

from editorial.models import Brief, Source
from editorial.providers import llm
from editorial.providers.voice import Voice
from editorial.providers.writer import OpenAIWriter, WriterError

TEXT = (
    "The synthetic notice sets the annual fee at £56 per metre from 1 May 2027 "
    "and withdraws the separate £12 weekly charge from the same date."
)
PAYLOAD = {
    "title": "Synthetic fee notice parsed from transport",
    "dek": "Recorded transport output held for review.",
    "slug": "synthetic-fee-notice-parsed-from-transport",
    "excerpt": "Recorded transport output held for review.",
    "body_markdown": (
        "## What the notice states\n\n"
        + TEXT
        + "\n\n## Reader impact\n\n"
        + "Operators should confirm the effective date and withdrawn charge "
        "before updating budgets; this draft is held pending independent review."
    ),
    "meta_title": "Synthetic fee notice parsed from transport",
    "meta_description": "Recorded transport output held for review.",
    "claims": [
        {
            "text": "The notice sets the annual fee at £56 per metre from 1 May 2027.",
            "quote": "The synthetic notice sets the annual fee at £56 per metre from 1 May 2027",
            "source_id": "src_1",
        }
    ],
}
VOICE = Voice(
    id="test",
    name="Test Desk",
    guidance="Write plainly.",
    banned=[],
    locale_guidance={},
    identity="You are Test Desk, writing for operators.",
)
BRIEF = Brief.model_validate(
    {
        "tenant": "demo",
        "mode": "brief",
        "locales": ["en"],
        "topic": {
            "question": "What changed in the synthetic fee notice?",
            "primary_keyword": "synthetic fee notice",
        },
        "policy": {"publish": False, "approval": "owner"},
        "idempotency_key": "writer-transport-test",
    }
)
SOURCES = [
    Source(
        id="src_1",
        url="https://example.test/notice",
        title="Synthetic notice",
        text=TEXT,
        passages=[TEXT],
    )
]


class RecordingTransport:
    authorized = True
    metered = True

    def __init__(self, payload=PAYLOAD, *, model="recording-offline"):
        self.payload = payload
        self.model = model
        self.calls: list[dict] = []

    def __call__(self, request: dict) -> dict:
        self.calls.append(request)
        return {
            "model": self.model,
            "choices": [{"message": {"content": json.dumps(self.payload)}}],
        }


def write(transport):
    writer = OpenAIWriter(model="replay-model", providers=[], model_transport=transport)
    artifact = writer.write(
        brief=BRIEF,
        voice=VOICE,
        locale="en",
        sources=SOURCES,
    )
    return writer, artifact


def test_injected_transport_uses_real_prompts_defaults_and_parser():
    transport = RecordingTransport()
    writer, artifact = write(transport)

    assert len(transport.calls) == 1
    request = transport.calls[0]
    assert request["payload"] == {
        "temperature": 0.4,
        "max_tokens": 24000,
        "response_format": {"type": "json_object"},
    }
    assert request["model"] == "replay-model"
    assert "You are Test Desk, writing for operators." in request["system"]
    assert "What changed in the synthetic fee notice?" in request["user"]
    assert TEXT in request["user"]

    assert writer.last_request == request
    assert writer.last_response["model"] == "recording-offline"
    assert writer.last_model == "recording-offline"
    assert writer.last_call is None
    assert artifact.title == "Synthetic fee notice parsed from transport"
    assert TEXT in artifact.body_markdown
    assert artifact.claims[0].quote == PAYLOAD["claims"][0]["quote"]
    assert artifact.editorial["model"] == "recording-offline"


def test_injected_transport_failure_is_single_attempt_no_retry(monkeypatch):
    class FailingTransport:
        authorized = True
        metered = True

        def __init__(self):
            self.calls = 0

        def __call__(self, request):
            self.calls += 1
            raise RuntimeError("transport unavailable")

    def no_sleep(*_args, **_kwargs):
        raise AssertionError("no retry/backoff should run")

    monkeypatch.setattr("editorial.providers.writer.time.sleep", no_sleep)
    transport = FailingTransport()
    writer = OpenAIWriter(providers=[], model_transport=transport)
    with pytest.raises(WriterError, match="injected model transport failed: RuntimeError"):
        writer.write(brief=BRIEF, voice=VOICE, locale="en", sources=SOURCES)
    assert transport.calls == 1
    assert writer.last_response is None


def test_injected_transport_malformed_response_is_single_attempt(monkeypatch):
    class MalformedTransport:
        authorized = True
        metered = True

        def __init__(self):
            self.calls = 0

        def __call__(self, request):
            self.calls += 1
            return {"choices": [{"message": {"content": "not json"}}]}

    def no_sleep(*_args, **_kwargs):
        raise AssertionError("no retry/backoff should run")

    monkeypatch.setattr("editorial.providers.writer.time.sleep", no_sleep)
    transport = MalformedTransport()
    writer = OpenAIWriter(providers=[], model_transport=transport)
    with pytest.raises(WriterError):
        writer.write(brief=BRIEF, voice=VOICE, locale="en", sources=SOURCES)
    assert transport.calls == 1


def test_invalid_or_unauthorized_transport_fails_before_dispatch():
    class Unauthorized:
        authorized = False
        metered = True

        def __init__(self):
            self.calls = 0

        def __call__(self, request):
            self.calls += 1
            raise AssertionError("must not dispatch")

    class Unmetered:
        authorized = True
        metered = False

        def __init__(self):
            self.calls = 0

        def __call__(self, request):
            self.calls += 1
            raise AssertionError("must not dispatch")

    plain_calls = []

    def plain(request):
        plain_calls.append(request)
        return {}

    for transport in (Unauthorized(), Unmetered(), plain, object()):
        with pytest.raises(WriterError, match="explicitly authorized and metered"):
            OpenAIWriter(providers=[], model_transport=transport)
        if hasattr(transport, "calls"):
            assert transport.calls == 0
    assert plain_calls == []


def test_normal_writer_keeps_provider_chain_when_no_transport(monkeypatch):
    called = []

    def fake_chat(**kwargs):
        called.append(kwargs)
        provider = llm.Provider(
            name="fixture", base_url="https://example.test", api_key="k", model="m"
        )
        return (
            {"choices": [{"message": {"content": json.dumps(PAYLOAD)}}]},
            provider,
        )

    monkeypatch.setattr(llm, "chat", fake_chat)
    writer = OpenAIWriter(
        providers=[
            llm.Provider(
                name="fixture",
                base_url="https://example.test",
                api_key="k",
                model="m",
            )
        ]
    )
    assert writer.model_transport is None
    artifact = writer.write(brief=BRIEF, voice=VOICE, locale="en", sources=SOURCES)
    assert len(called) == 1
    assert artifact.title == "Synthetic fee notice parsed from transport"
    assert writer.last_model == "fixture:m"


def test_injected_transport_max_output_tokens_drives_request_max_tokens():
    class MaxOutputRecordingTransport(RecordingTransport):
        max_output_tokens = 96000

    transport = MaxOutputRecordingTransport()
    writer, artifact = write(transport)
    assert len(transport.calls) == 1
    request = transport.calls[0]
    assert request["payload"]["max_tokens"] == 96000
    assert request["payload"]["temperature"] == 0.4
    assert request["payload"]["response_format"] == {"type": "json_object"}
    assert writer.last_request == request
    assert TEXT in artifact.body_markdown
