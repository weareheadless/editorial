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

    assert [p.name for p in providers] == ["opencode", "open-design", "commandcode", "openrouter"]
    assert all(p.gateway for p in providers)
    assert all(p.base_url == GW_URL for p in providers)
    assert all(p.api_key == GW_TOKEN for p in providers)
    assert {p.name: p.model for p in providers} == {
        "open-design": "deepseek-v4.1-flash",
        "opencode": "deepseek-v4.1-flash",
        "commandcode": "deepseek/deepseek-v4.1-flash",
        "openrouter": "deepseek/deepseek-v4.1-flash",
    }


def test_opencode_heads_the_default_gateway_chain_and_is_the_first_call(tmp_path, monkeypatch):
    _gateway_env(monkeypatch)
    keys = tmp_path / "llm.env"
    keys.write_text("", encoding="utf-8")
    monkeypatch.setenv("LLM_KEYS_FILE", str(keys))
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    calls = _patch_stream(monkeypatch, [_FakeStreamResponse(chunks=[_sse(["ok"])])])

    data, provider = llm.chat(system="s", user="u")

    assert provider.name == "opencode"
    assert data["choices"][0]["message"]["content"] == "ok"
    assert len(calls) == 1
    assert calls[0]["url"] == f"{GW_URL}/compat/chat/completions"
    assert calls[0]["json"]["model"] == "custom-opencode-go/deepseek-v4.1-flash"
    assert calls[0]["headers"]["x-opencode-session"].startswith("editorial-")


def test_the_stream_is_read_past_done_so_the_gateway_records_a_served_request(
    tmp_path, monkeypatch
):
    """A client that closes at [DONE] is logged as 499, not the 200 it got."""
    _gateway_env(monkeypatch)
    keys = tmp_path / "llm.env"
    keys.write_text("", encoding="utf-8")
    monkeypatch.setenv("LLM_KEYS_FILE", str(keys))
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    tail = b'data: {"usage": {"completion_tokens": 9}}\n\n'
    response = _FakeStreamResponse(chunks=[_sse(["ok"]), tail])
    pulled: list[bytes] = []
    original = response.iter_bytes

    def iter_bytes():
        for chunk in original():
            pulled.append(chunk)
            yield chunk

    response.iter_bytes = iter_bytes
    _patch_stream(monkeypatch, [response])

    data, provider = llm.chat(system="s", user="u")

    assert provider.name == "opencode"
    assert data["choices"][0]["message"]["content"] == "ok"
    assert pulled[-1] == tail


def test_a_broken_tail_after_done_does_not_fail_a_complete_answer(tmp_path, monkeypatch):
    _gateway_env(monkeypatch)
    keys = tmp_path / "llm.env"
    keys.write_text("", encoding="utf-8")
    monkeypatch.setenv("LLM_KEYS_FILE", str(keys))
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    response = _FakeStreamResponse(chunks=[_sse(["ok"])])

    def iter_bytes():
        yield response._chunks[0]
        raise httpx.ReadTimeout("the closing frame never arrived")

    response.iter_bytes = iter_bytes
    _patch_stream(monkeypatch, [response])

    data, provider = llm.chat(system="s", user="u")

    assert provider.name == "opencode"
    assert data["choices"][0]["message"]["content"] == "ok"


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
    assert "commandcode-session-id" not in calls[0]["headers"]
    assert calls[1]["headers"]["commandcode-session-id"].startswith("editorial-")
    assert "commandcode-session-id" not in calls[2]["headers"]


def test_commandcode_gateway_uses_a_fresh_session_header(monkeypatch):
    _gateway_env(monkeypatch)
    calls = _patch_stream(
        monkeypatch,
        [
            _FakeStreamResponse(chunks=[_sse(["one"])]),
            _FakeStreamResponse(chunks=[_sse(["two"])]),
        ],
    )
    providers = [llm.Provider("commandcode", GW_URL, GW_TOKEN, "m", gateway=True)]

    llm.chat(system="s", user="u", providers=providers)
    llm.chat(system="s", user="u", providers=providers)

    sessions = [c["headers"]["commandcode-session-id"] for c in calls]
    assert all(s.startswith("editorial-") for s in sessions)
    assert all(len(s) == len("editorial-") + 32 for s in sessions)
    assert len(set(sessions)) == 2
    assert all("x-opencode-session" not in c["headers"] for c in calls)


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


def test_social_gateway_model_uses_each_chain_providers_default_base_url():
    from editorial.social_copy import _gateway_model_for

    models = {
        name: _gateway_model_for(base_url, model)
        for name, (base_url, model) in llm.PROVIDERS.items()
    }
    assert models == {
        "opencode": "custom-opencode-go/deepseek-v4.1-flash",
        "open-design": "custom-open-design/deepseek-v4.1-flash",
        "commandcode": "custom-commandcode/deepseek/deepseek-v4.1-flash",
        "openrouter": "openrouter/deepseek/deepseek-v4.1-flash",
    }
    assert _gateway_model_for(
        "https://api.commandcode.ai/provider/v1", "deepseek/deepseek-v4.1-flash"
    ) == "custom-commandcode/deepseek/deepseek-v4.1-flash"
    assert _gateway_model_for("https://api.deepseek.com", "deepseek-flash") == "deepseek/deepseek-flash"
    assert _gateway_model_for("https://api.openai.com/v1", "m") == "openrouter/m"
    assert _gateway_model_for("not a url", "m") == "openrouter/m"


def test_social_writer_sends_commandcode_session_header(monkeypatch):
    _gateway_env(monkeypatch)
    from .test_social_copy import BODY
    from editorial.social_copy import OpenAIWriter

    payload = {key: value for key, value in BODY.items() if key != "tenant"}
    copy_json = json.dumps(
        {"kicker": "A", "headline": "H", "subline": "S", "caption": "C"}
    )
    copy_event = json.dumps({"choices": [{"delta": {"content": copy_json}}]})
    calls = _patch_stream(
        monkeypatch,
        [
            _FakeStreamResponse(chunks=[_sse([copy_event])]),
            _FakeStreamResponse(chunks=[_sse([copy_event])]),
        ],
    )
    OpenAIWriter(
        base_url="https://api.commandcode.ai/provider/v1",
        api_key="",
        model="deepseek/deepseek-v4.1-flash",
    ).write(**payload)
    OpenAIWriter(
        base_url="https://openrouter.ai/api/v1",
        api_key="",
        model="deepseek/deepseek-v4.1-flash",
    ).write(**payload)

    assert len(calls) == 2
    assert calls[0]["json"]["model"] == "custom-commandcode/deepseek/deepseek-v4.1-flash"
    assert calls[0]["headers"]["commandcode-session-id"].startswith("editorial-")
    assert "x-opencode-session" not in calls[0]["headers"]
    assert calls[1]["json"]["model"] == "openrouter/deepseek/deepseek-v4.1-flash"
    assert "commandcode-session-id" not in calls[1]["headers"]


def test_social_writer_direct_path_sends_commandcode_header(monkeypatch):
    from .test_social_copy import BODY
    from editorial.social_copy import OpenAIWriter

    payload = {key: value for key, value in BODY.items() if key != "tenant"}
    copy_json = json.dumps(
        {"kicker": "A", "headline": "H", "subline": "S", "caption": "C"}
    )
    headers_seen: list[dict] = []

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": copy_json}}]}

    def post(url, **kwargs):
        headers_seen.append(kwargs["headers"])
        return Response()

    monkeypatch.setattr("editorial.social_copy.httpx.post", post)
    OpenAIWriter(
        base_url="https://api.commandcode.ai/provider/v1", api_key="k", model="m"
    ).write(**payload)
    OpenAIWriter(
        base_url="https://openrouter.ai/api/v1", api_key="k", model="m"
    ).write(**payload)

    assert headers_seen[0]["commandcode-session-id"].startswith("editorial-")
    assert "commandcode-session-id" not in headers_seen[1]


def test_social_writer_builds_from_chain_on_gateway_without_provider_key(monkeypatch):
    _gateway_env(monkeypatch)
    settings = Settings(llm_model="deepseek/deepseek-v4.1-flash", llm_base_url="https://openrouter.ai/api/v1")
    writer = build_social_copy(settings)
    assert writer.api_key == ""
    assert writer.model == "deepseek/deepseek-v4.1-flash"
