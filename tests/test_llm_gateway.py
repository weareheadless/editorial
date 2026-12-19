"""AI Gateway transport: streaming assembly, headers and the provider chain.

When AI_GATEWAY_URL and AI_GATEWAY_TOKEN are set the provider keys are not
needed: every provider in the same chain is reached through one OpenAI-compatible
endpoint, every call streams, and the SSE stream is assembled back into the
completion shape the callers already use.
"""

from __future__ import annotations

import json

import httpx
import pytest

from editorial.config import Settings
from editorial.providers import llm
from editorial.providers import research
from editorial.social_copy import build_social_copy

GW_URL = "https://gateway.test/v1/account/weareheadless"
GW_TOKEN = "gw-token-fake-0123456789"


def _sse(chunks: list[str], *, done: bool = True, finish_reason: str | None = "stop") -> bytes:
    events = []
    for index, item in enumerate(chunks):
        payload = item if item.startswith("{") else json.dumps({"choices": [{"delta": {"content": item}}]})
        events.append(f"data: {payload}\n\n")
    if finish_reason is not None and not any('"finish_reason"' in item for item in chunks):
        events.append(
            "data: "
            + json.dumps({"choices": [{"delta": {}, "finish_reason": finish_reason}], "usage": {"completion_tokens": 7}})
            + "\n\n"
        )
    if done:
        events.append("data: [DONE]\n\n")
    return "".join(events).encode()


class _FakeStreamResponse:
    def __init__(self, *, status: int = 200, chunks: list[bytes] | None = None, body: bytes = b""):
        self.status_code = status
        self._chunks = chunks or []
        self._body = body

    def iter_bytes(self):
        for chunk in self._chunks:
            yield chunk

    def read(self) -> bytes:
        return self._body if self._body else b"".join(self._chunks)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _patch_stream(monkeypatch, responses):
    calls: list[dict] = []
    queue = list(responses)

    def stream(method, url, **kwargs):
        calls.append({"method": method, "url": url, **kwargs})
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(llm.httpx, "stream", stream)
    return calls


def _gateway_env(monkeypatch):
    monkeypatch.setenv("AI_GATEWAY_URL", GW_URL)
    monkeypatch.setenv("AI_GATEWAY_TOKEN", GW_TOKEN)


def test_gateway_env_switches_chain_without_provider_keys(tmp_path, monkeypatch):
    _gateway_env(monkeypatch)
    keys = tmp_path / "llm.env"
    keys.write_text("", encoding="utf-8")
    monkeypatch.setenv("LLM_KEYS_FILE", str(keys))
    monkeypatch.delenv("LLM_CHAIN", raising=False)

    providers = llm.chain()

    assert [p.name for p in providers] == ["opencode", "commandcode", "openrouter"]
    assert all(p.gateway for p in providers)
    assert all(p.base_url == GW_URL for p in providers)
    assert all(p.api_key == GW_TOKEN for p in providers)
    assert {p.name: p.model for p in providers} == {
        "opencode": "deepseek-v4.1-flash",
        "commandcode": "deepseek/deepseek-v4.1-flash",
        "openrouter": "deepseek/deepseek-v4.1-flash",
    }


def test_gateway_request_headers_model_prefix_and_stream(monkeypatch):
    _gateway_env(monkeypatch)
    calls = _patch_stream(monkeypatch, [_FakeStreamResponse(chunks=[_sse(["hello ", "world"])])])
    providers = [
        llm.Provider("opencode", GW_URL, GW_TOKEN, "deepseek-v4.1-flash", gateway=True)
    ]

    data, provider = llm.chat(system="s", user="u", providers=providers)

    assert provider.name == "opencode"
    assert data["choices"][0]["message"]["content"] == "hello world"
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"] == {"completion_tokens": 7}
    call = calls[0]
    assert call["url"] == f"{GW_URL}/compat/chat/completions"
    headers = call["headers"]
    assert headers["cf-aig-authorization"] == f"Bearer {GW_TOKEN}"
    assert "Authorization" not in headers
    assert headers["cf-aig-collect-log"] == "false"
    assert headers["cf-aig-request-timeout"] == "1800000"
    assert headers["User-Agent"].startswith("Mozilla/5.0")
    assert headers["x-opencode-session"].startswith("editorial-")
    assert call["json"]["model"] == "custom-opencode-go/deepseek-v4.1-flash"
    assert call["json"]["stream"] is True
    assert "stream_options" not in call["json"]
    assert call["timeout"] == 1800.0


def test_gateway_prefixes_each_provider(monkeypatch):
    _gateway_env(monkeypatch)
    calls = _patch_stream(
        monkeypatch,
        [
            _FakeStreamResponse(status=402, body=b"out of credits"),
            _FakeStreamResponse(status=402, body=b"out of credits"),
            _FakeStreamResponse(chunks=[_sse(["ok"])]),
        ],
    )
    providers = [
        llm.Provider("opencode", GW_URL, GW_TOKEN, "m", gateway=True),
        llm.Provider("commandcode", GW_URL, GW_TOKEN, "m", gateway=True),
        llm.Provider("openrouter", GW_URL, GW_TOKEN, "m", gateway=True),
    ]

    llm.chat(system="s", user="u", providers=providers)

    assert [c["json"]["model"] for c in calls] == [
        "custom-opencode-go/m",
        "custom-commandcode/m",
        "openrouter/m",
    ]
    assert all(c["url"] == f"{GW_URL}/compat/chat/completions" for c in calls)
    assert "x-opencode-session" in calls[0]["headers"]
    assert "x-opencode-session" not in calls[1]["headers"]


CANONICAL_GW = "https://gateway.ai.cloudflare.com/v1/account123/weareheadless"


def test_open_design_route_is_gateway_only_and_uses_the_compat_endpoint(monkeypatch):
    _gateway_env(monkeypatch)
    calls = _patch_stream(monkeypatch, [_FakeStreamResponse(chunks=[_sse(["ok"])])])
    provider = llm.select_gateway_provider(
        available=["open-design"],
        gateway_url=CANONICAL_GW,
        gateway_token=GW_TOKEN,
    )
    assert provider.name == "open-design"
    assert provider.model == "deepseek-v4.1-flash"
    assert provider.gateway is True
    assert (
        llm.gateway_model(provider.name, provider.model)
        == "custom-open-design/deepseek-v4.1-flash"
    )

    llm.chat(system="s", user="u", providers=[provider])

    call = calls[0]
    assert call["url"] == f"{CANONICAL_GW}/compat/chat/completions"
    assert call["json"]["model"] == "custom-open-design/deepseek-v4.1-flash"
    assert call["headers"]["cf-aig-authorization"] == f"Bearer {GW_TOKEN}"
    assert "Authorization" not in call["headers"]
    # The session id is an opencode-go trace requirement, not a gateway one.
    assert "x-opencode-session" not in call["headers"]


def test_the_default_gateway_routes_keep_priority_over_open_design():
    provider = llm.select_gateway_provider(
        available=["open-design", "opencode"],
        gateway_url=CANONICAL_GW,
        gateway_token=GW_TOKEN,
    )
    assert provider.name == "opencode"


def test_open_design_joins_the_chain_only_through_the_gateway(tmp_path, monkeypatch):
    path = tmp_path / "llm.env"
    path.write_text("OPEN_DESIGN=od-key\n", encoding="utf-8")
    monkeypatch.delenv("AI_GATEWAY_URL", raising=False)
    monkeypatch.delenv("AI_GATEWAY_TOKEN", raising=False)

    assert llm.chain(keys_file=str(path), order=["open-design"]) == []

    _gateway_env(monkeypatch)
    providers = llm.chain(keys_file=str(path), order=["open-design"])
    assert [p.name for p in providers] == ["open-design"]
    assert providers[0].model == "deepseek-v4.1-flash"
    assert providers[0].base_url == GW_URL
    assert providers[0].api_key == GW_TOKEN
    assert providers[0].gateway is True


def test_sse_assembly_handles_split_chunks_and_done(monkeypatch):
    _gateway_env(monkeypatch)
    raw = _sse(["one ", "two ", "three"])
    # Split every byte boundary across chunks to prove line/event reassembly.
    chunks = [raw[i : i + 3] for i in range(0, len(raw), 3)]
    chunks.append(b"data: {\"choices\":[{\"delta\":{\"content\":\"ignored\"}}]}\n\n")
    _patch_stream(monkeypatch, [_FakeStreamResponse(chunks=chunks)])
    providers = [llm.Provider("commandcode", GW_URL, GW_TOKEN, "m", gateway=True)]

    data, _ = llm.chat(system="s", user="u", providers=providers)

    assert data["choices"][0]["message"]["content"] == "one two three"
    assert data["choices"][0]["finish_reason"] == "stop"


def test_sse_error_mid_stream_retries_like_a_5xx_then_falls_through(monkeypatch):
    _gateway_env(monkeypatch)
    bad = _sse(["partial"], done=False, finish_reason=None) + b'data: {"error":{"message":"upstream reset"}}\n\n'
    good = _sse(["answer"])
    calls = _patch_stream(
        monkeypatch,
        [
            _FakeStreamResponse(chunks=[bad]),
            _FakeStreamResponse(chunks=[bad]),
            _FakeStreamResponse(chunks=[bad]),
            _FakeStreamResponse(chunks=[good]),
        ],
    )
    sleeps: list[float] = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    providers = [
        llm.Provider("opencode", GW_URL, GW_TOKEN, "m", gateway=True),
        llm.Provider("commandcode", GW_URL, GW_TOKEN, "m", gateway=True),
    ]

    data, provider = llm.chat(system="s", user="u", providers=providers)

    assert provider.name == "commandcode"
    assert data["choices"][0]["message"]["content"] == "answer"
    assert len(calls) == 4
    assert [c["json"]["model"] for c in calls] == [
        "custom-opencode-go/m",
        "custom-opencode-go/m",
        "custom-opencode-go/m",
        "custom-commandcode/m",
    ]
    assert sleeps == [2.0, 5.0]
    assert llm.last_call().skipped[0]["kind"] == "transient"
    assert llm.last_call().skipped[0]["status"] == 502


def test_gateway_429_is_remembered_and_skipped_by_the_next_call(monkeypatch):
    _gateway_env(monkeypatch)
    calls = _patch_stream(
        monkeypatch,
        [
            _FakeStreamResponse(status=429, body=b"quota"),
            _FakeStreamResponse(chunks=[_sse(["one"])]),
            _FakeStreamResponse(chunks=[_sse(["two"])]),
        ],
    )
    providers = [
        llm.Provider("opencode", GW_URL, GW_TOKEN, "m", gateway=True),
        llm.Provider("commandcode", GW_URL, GW_TOKEN, "m", gateway=True),
    ]

    _, first = llm.chat(system="s", user="u", providers=providers)
    assert first.name == "commandcode"
    _, second = llm.chat(system="s", user="u", providers=providers)
    assert second.name == "commandcode"
    assert [c["json"]["model"] for c in calls] == [
        "custom-opencode-go/m",
        "custom-commandcode/m",
        "custom-commandcode/m",
    ]
    skipped = llm.last_call().skipped
    assert [(row["name"], row["kind"], row["status"]) for row in skipped] == [
        ("opencode", "exhausted", 429),
    ]


def test_stream_closed_without_finish_reason_retries(monkeypatch):
    _gateway_env(monkeypatch)
    truncated = _sse(["half"], done=False, finish_reason=None)
    calls = _patch_stream(
        monkeypatch,
        [_FakeStreamResponse(chunks=[truncated]), _FakeStreamResponse(chunks=[_sse(["done"])])],
    )
    providers = [llm.Provider("openrouter", GW_URL, GW_TOKEN, "m", gateway=True)]
    data, _ = llm.chat(system="s", user="u", providers=providers, sleep=lambda _: None)
    assert data["choices"][0]["message"]["content"] == "done"
    assert len(calls) == 2


def test_gateway_transport_timeout_retries_as_timeout(monkeypatch):
    _gateway_env(monkeypatch)
    calls = _patch_stream(
        monkeypatch,
        [httpx.ReadTimeout("slow"), _FakeStreamResponse(chunks=[_sse(["ok"])])],
    )
    providers = [llm.Provider("openrouter", GW_URL, GW_TOKEN, "m", gateway=True)]
    data, _ = llm.chat(system="s", user="u", providers=providers, sleep=lambda _: None)
    assert data["choices"][0]["message"]["content"] == "ok"
    assert len(calls) == 2
    assert llm.last_call().skipped[0]["kind"] == "timeout"


def test_direct_path_has_no_gateway_headers(tmp_path, monkeypatch):
    path = tmp_path / "llm.env"
    path.write_text("OPENROUTER=or-key\n", encoding="utf-8")
    monkeypatch.setenv("LLM_KEYS_FILE", str(path))
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    calls: list[dict] = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return type(
            "_R",
            (),
            {
                "status_code": 200,
                "text": "{}",
                "json": lambda self: {"choices": [{"message": {"content": "ok"}}]},
            },
        )()

    monkeypatch.setattr(llm.httpx, "post", post)
    llm.chat(system="s", user="u")
    headers = calls[0]["headers"]
    assert headers["Authorization"] == "Bearer or-key"
    assert "cf-aig-authorization" not in headers
    assert calls[0]["json"]["model"] == "deepseek/deepseek-v4.1-flash"
    assert "stream" not in calls[0]["json"]


def test_research_deep_search_uses_gateway_compat_and_deepseek_prefix(monkeypatch):
    _gateway_env(monkeypatch)
    calls: list[dict] = []

    def stream(method, url, **kwargs):
        calls.append({"url": url, **kwargs})
        body = {
            "choices": [
                {
                    "delta": {"content": ""},
                    "finish_reason": "stop",
                }
            ]
        }
        raw = f"data: {json.dumps(body)}\n\ndata: [DONE]\n\n".encode()
        return _FakeStreamResponse(chunks=[raw])

    monkeypatch.setattr(llm.httpx, "stream", stream)
    discovery = research.DeepSeekDiscovery(api_key="", model="deepseek-flash")
    from .conftest import make_brief

    rows, errors = discovery._deep_search(make_brief(topic={"question": "q", "primary_keyword": "q"}))
    assert rows == [] and errors == []
    call = calls[0]
    assert call["url"] == f"{GW_URL}/compat/chat/completions"
    assert call["json"]["model"] == "deepseek/deepseek-flash"
    assert call["json"]["stream"] is True
    assert call["headers"]["cf-aig-authorization"] == f"Bearer {GW_TOKEN}"
    assert call["headers"]["cf-aig-collect-log"] == "false"


def test_social_writer_builds_from_chain_on_gateway_without_provider_key(monkeypatch):
    _gateway_env(monkeypatch)
    settings = Settings(llm_model="deepseek/deepseek-v4.1-flash", llm_base_url="https://openrouter.ai/api/v1")
    writer = build_social_copy(settings)
    assert writer.api_key == ""
    assert writer.model == "deepseek/deepseek-v4.1-flash"


def _gateway_raw_events(events: list[dict]) -> bytes:
    raw = "".join(
        f"data: {json.dumps(event, ensure_ascii=False)}\n\n" for event in events
    )
    return (raw + "data: [DONE]\n\n").encode("utf-8")


def test_gateway_sse_incremental_utf8_preserves_spanish_split_per_byte(monkeypatch):
    _gateway_env(monkeypatch)
    text = "Café España — ¿qué tal? La señal de revisión: niño."
    events = [
        {
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": text},
                    "finish_reason": None,
                }
            ],
        },
        {
            "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {
            "model": "m",
            "choices": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            },
        },
    ]
    raw = _gateway_raw_events(events)
    chunks = [raw[index : index + 1] for index in range(len(raw))]
    _patch_stream(monkeypatch, [_FakeStreamResponse(chunks=chunks)])
    providers = [
        llm.Provider("opencode", GW_URL, GW_TOKEN, "m", gateway=True)
    ]
    data, _ = llm.chat(system="s", user="u", providers=providers)
    assert data["choices"][0]["message"]["content"] == text
    assert data["model"] == "m"


def test_gateway_single_choice_and_index_validation_is_opt_in_for_replay():
    model = "openrouter/deepseek/deepseek-v4.1-flash"
    two_choices = [
        {
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "first choice"},
                    "finish_reason": "stop",
                },
                {
                    "index": 1,
                    "delta": {"content": "second choice"},
                    "finish_reason": "stop",
                },
            ],
        }
    ]
    nonzero = [
        {
            "model": model,
            "choices": [
                {
                    "index": 1,
                    "delta": {"content": "wrong index"},
                    "finish_reason": "stop",
                }
            ],
        }
    ]
    calls: list[dict] = []
    responses = [
        _FakeStreamResponse(chunks=[_gateway_raw_events(two_choices)]),
        _FakeStreamResponse(chunks=[_gateway_raw_events(two_choices)]),
        _FakeStreamResponse(chunks=[_gateway_raw_events(nonzero)]),
    ]

    def stream(method, url, **kwargs):
        calls.append({"method": method, "url": url, **kwargs})
        return responses.pop(0)

    base = dict(
        base_url=GW_URL,
        token=GW_TOKEN,
        model=model,
        body={"messages": [{"role": "user", "content": "q"}]},
        timeout=60.0,
        stream=stream,
    )
    normal = llm.gateway_chat_completion(**base)
    assert normal.status_code == 200
    assert (
        normal.json()["choices"][0]["message"]["content"] == "first choice"
    )
    assert "stream_options" not in calls[0]["json"]
    strict_choices = llm.gateway_chat_completion(
        **base, require_single_choice=True
    )
    assert strict_choices.status_code == 502
    assert "single completion choice" in strict_choices.text
    strict_index = llm.gateway_chat_completion(
        **base, require_single_choice=True
    )
    assert strict_index.status_code == 502
    assert "choice index 0" in strict_index.text
    assert len(calls) == 3
    assert all(call["method"] == "POST" for call in calls)
