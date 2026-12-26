"""The provider chain: one exhausted account must not end the run.

The week of 2026-11-30 lost the article, every city guide and the newsletter to
a single `402` from one provider, because each call site named exactly one
account and had nowhere to go. These tests hold the replacement to the behaviour
that failure requires: move on when the account is the problem, and stop when the
request is.
"""

from __future__ import annotations

import httpx
import pytest

from editorial.providers import llm


class _Response:
    def __init__(self, status: int, body: dict | str):
        self.status_code = status
        self._body = body
        self.text = body if isinstance(body, str) else "{}"
        self.request = httpx.Request("POST", "https://example.invalid")

    def json(self):
        if isinstance(self._body, str):
            raise ValueError("not json")
        return self._body


def _ok(text: str = '{"ok": true}') -> _Response:
    return _Response(200, {"choices": [{"message": {"content": text}}]})


def _fake_post(responses: list[_Response], seen: list[str]):
    def post(url, **kwargs):
        seen.append(url)
        return responses.pop(0)

    return post


def _providers(*names: str) -> list[llm.Provider]:
    return [
        llm.Provider(name=n, base_url=f"https://{n}.invalid/v1", api_key=f"{n}-key", model=f"{n}-model")
        for n in names
    ]


def test_a_dead_balance_moves_to_the_next_provider(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_Response(402, "Out of credits"), _ok()], seen),
    )
    data, provider = llm.chat(
        system="s", user="u", providers=_providers("commandcode", "openrouter")
    )
    assert provider.name == "openrouter"
    assert data["choices"][0]["message"]["content"] == '{"ok": true}'
    assert seen == ["https://commandcode.invalid/v1/chat/completions", "https://openrouter.invalid/v1/chat/completions"]


@pytest.mark.parametrize("status", [402, 429])
def test_account_observer_reports_exhaustion_and_accepted_answer(monkeypatch, status):
    calls = []
    llm.set_account_observer(lambda *args: calls.append(args))
    monkeypatch.setattr(
        llm.httpx, "post", _fake_post([_Response(status, "quota"), _ok()], [])
    )
    try:
        llm.chat(system="s", user="u", providers=_providers("alpha", "beta"))
    finally:
        llm.set_account_observer(None)
    assert calls == [
        ("alpha", "alpha-model", "exhausted", status),
        ("beta", "beta-model", "ok", None),
    ]


def test_raising_account_observer_does_not_change_answer(monkeypatch):
    llm.set_account_observer(lambda *_: (_ for _ in ()).throw(RuntimeError("oops")))
    monkeypatch.setattr(llm.httpx, "post", _fake_post([_ok()], []))
    try:
        data, provider = llm.chat(system="s", user="u", providers=_providers("alpha"))
    finally:
        llm.set_account_observer(None)
    assert provider.name == "alpha"
    assert data["choices"][0]["message"]["content"] == '{"ok": true}'


def test_a_bad_request_does_not_burn_the_whole_chain(monkeypatch):
    """A request every provider will reject is one honest error, not three."""
    seen: list[str] = []
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_Response(400, "unsupported parameter: thinking")], seen),
    )
    with pytest.raises(llm.LLMUnavailable) as excinfo:
        llm.chat(system="s", user="u", providers=_providers("commandcode", "openrouter"))
    assert "400" in str(excinfo.value)
    assert len(seen) == 1


def test_every_reason_is_reported(monkeypatch):
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post(
            [_Response(402, "Out of credits"), _Response(401, "invalid api key")],
            [],
        ),
    )
    with pytest.raises(llm.LLMUnavailable) as excinfo:
        llm.chat(system="s", user="u", providers=_providers("commandcode", "openrouter"))
    message = str(excinfo.value)
    assert "commandcode" in message and "openrouter" in message
    assert "Out of credits" in message


def test_a_browser_user_agent_is_sent(monkeypatch):
    """Two of the three gateways answer a library agent with a Cloudflare 403."""
    captured: dict = {}

    def post(url, **kwargs):
        captured.update(kwargs.get("headers") or {})
        return _ok()

    monkeypatch.setattr(llm.httpx, "post", post)
    llm.chat(system="s", user="u", providers=_providers("commandcode"))
    assert captured["User-Agent"].startswith("Mozilla/5.0")


def test_keys_are_unquoted(tmp_path):
    """A quoted secret sent verbatim is rejected as a bad key."""
    path = tmp_path / "llm.env"
    path.write_text('COMMANDCODE="user_abc"\nOPENROUTER=\'sk-or-1\'\n', encoding="utf-8")
    providers = llm.chain(keys_file=str(path), order=["commandcode", "openrouter"])
    assert [p.api_key for p in providers] == ["user_abc", "sk-or-1"]


def test_a_provider_with_no_key_is_skipped(tmp_path):
    path = tmp_path / "llm.env"
    path.write_text("OPENROUTER=sk-or-1\n", encoding="utf-8")
    providers = llm.chain(keys_file=str(path), order=["commandcode", "openrouter", "opencode"])
    assert [p.name for p in providers] == ["openrouter"]


def test_the_chain_names_a_model_per_gateway(tmp_path, monkeypatch):
    """The gateways do not spell the same model the same way."""
    path = tmp_path / "llm.env"
    path.write_text("COMMANDCODE=a\nOPENROUTER=b\nOPENCODE=c\n", encoding="utf-8")
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    providers = llm.chain(keys_file=str(path))
    models = {p.name: p.model for p in providers}
    assert models["commandcode"] == "deepseek/deepseek-v4.1-flash"
    assert models["openrouter"] == "deepseek/deepseek-v4.1-flash"
    assert models["opencode"] == "deepseek-v4.1-flash"


def test_the_order_can_be_overridden(tmp_path, monkeypatch):
    path = tmp_path / "llm.env"
    path.write_text("COMMANDCODE=a\nOPENROUTER=b\n", encoding="utf-8")
    monkeypatch.setenv("LLM_CHAIN", "openrouter,commandcode")
    assert [p.name for p in llm.chain(keys_file=str(path))] == ["openrouter", "commandcode"]


def _shared_keys(tmp_path, monkeypatch, body: str = "OPEN_DESIGN=od-key\nOPENCODE=oc-key\nCOMMANDCODE=cc-key\nOPENROUTER=or-key\n"):
    path = tmp_path / "llm.env"
    path.write_text(body, encoding="utf-8")
    monkeypatch.setenv("LLM_KEYS_FILE", str(path))
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    for name in ("OPEN_DESIGN", "OPENCODE", "COMMANDCODE", "OPENROUTER"):
        monkeypatch.delenv(f"LLM_{name}_BASE_URL", raising=False)
        monkeypatch.delenv(f"LLM_{name}_MODEL", raising=False)
    return path


def _settings(tmp_path, *, api_key: str = "stale-key"):
    from editorial.config import Settings

    return Settings(
        writer="openai",
        llm_api_key=api_key,
        llm_base_url="https://stale.invalid/v1",
        llm_model="stale-model",
        prompt_dir=str(tmp_path / "prompts"),
    )


def test_the_default_order_matches_the_platform_llm_chain(tmp_path, monkeypatch):
    _shared_keys(tmp_path, monkeypatch)
    providers = llm.chain()
    assert [p.name for p in providers] == ["opencode", "open-design", "commandcode", "openrouter"]
    assert llm.DEFAULT_ORDER[0] == "opencode"
    opencode = providers[0]
    assert opencode.base_url == "https://opencode.ai/inference/go/openai/v1"
    assert opencode.model == "deepseek-v4.1-flash"
    open_design = providers[1]
    assert open_design.base_url == "https://amr-link.open-design.ai/v1"
    assert open_design.model == "deepseek-v4.1-flash"


def test_open_design_reads_its_hyphenated_key_and_model_override(tmp_path, monkeypatch):
    """A hyphen cannot appear in an env var name; open-design maps to OPEN_DESIGN."""
    path = tmp_path / "llm.env"
    path.write_text("OPEN_DESIGN=od-key\n", encoding="utf-8")
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    providers = llm.chain(keys_file=str(path))
    assert [p.name for p in providers] == ["open-design"]
    assert providers[0].api_key == "od-key"
    assert providers[0].model == "deepseek-v4.1-flash"

    monkeypatch.setenv("LLM_OPEN_DESIGN_MODEL", "deepseek-v4-flash")
    overridden = llm.chain(keys_file=str(path))
    assert overridden[0].model == "deepseek-v4-flash"
    monkeypatch.delenv("LLM_OPEN_DESIGN_MODEL", raising=False)


def test_opencode_uses_the_go_endpoint_and_a_session_header(tmp_path, monkeypatch):
    path = tmp_path / "llm.env"
    path.write_text("OPENCODE=oc-key\n", encoding="utf-8")
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    monkeypatch.delenv("LLM_OPENCODE_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_OPENCODE_MODEL", raising=False)
    calls: list[tuple[str, dict]] = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return _ok()

    monkeypatch.setattr(llm.httpx, "post", post)
    providers = llm.chain(keys_file=str(path))
    llm.chat(system="s", user="u", providers=providers)
    llm.chat(system="s", user="u", providers=providers)

    assert len(calls) == 2
    url, kwargs = calls[0]
    assert url == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    assert kwargs["json"]["model"] == "deepseek-v4.1-flash"
    sessions = [call[1]["headers"]["x-opencode-session"] for call in calls]
    assert all(s.startswith("editorial-") for s in sessions)
    assert all(len(s) == len("editorial-") + 32 for s in sessions)
    assert len(set(sessions)) == 2
    assert all("oc-key" not in s for s in sessions)


def test_the_session_header_is_sent_only_to_opencode(monkeypatch):
    seen: list[tuple[str, dict]] = []

    def post(url, **kwargs):
        seen.append((url, kwargs.get("headers") or {}))
        if len(seen) == 1:
            return _Response(401, "invalid api key")
        return _ok()

    monkeypatch.setattr(llm.httpx, "post", post)
    data, provider = llm.chat(
        system="s", user="u", providers=_providers("opencode", "commandcode")
    )
    assert provider.name == "commandcode"
    assert "x-opencode-session" in seen[0][1]
    assert "commandcode-session-id" not in seen[0][1]
    assert "x-opencode-session" not in seen[1][1]
    assert seen[1][1]["commandcode-session-id"].startswith("editorial-")


def test_commandcode_uses_a_fresh_session_header(tmp_path, monkeypatch):
    path = tmp_path / "llm.env"
    path.write_text("COMMANDCODE=cc-key\n", encoding="utf-8")
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    monkeypatch.delenv("LLM_COMMANDCODE_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_COMMANDCODE_MODEL", raising=False)
    calls: list[dict] = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return _ok()

    monkeypatch.setattr(llm.httpx, "post", post)
    providers = llm.chain(keys_file=str(path))
    llm.chat(system="s", user="u", providers=providers)
    llm.chat(system="s", user="u", providers=providers)

    assert len(calls) == 2
    assert calls[0]["json"]["model"] == "deepseek/deepseek-v4.1-flash"
    sessions = [call["headers"]["commandcode-session-id"] for call in calls]
    assert all(s.startswith("editorial-") for s in sessions)
    assert all(len(s) == len("editorial-") + 32 for s in sessions)
    assert len(set(sessions)) == 2
    assert all("cc-key" not in s for s in sessions)

    llm.chat(
        system="s", user="u",
        providers=[llm.Provider("configured", "https://api.commandcode.ai/provider/v1", "key", "m")],
    )
    llm.chat(
        system="s", user="u",
        providers=[llm.Provider("configured", "https://openrouter.ai/api/v1", "key", "m")],
    )
    assert calls[2]["headers"]["commandcode-session-id"].startswith("editorial-")
    assert "commandcode-session-id" not in calls[3]["headers"]


def test_transient_unavailability_retries_same_provider_then_succeeds(monkeypatch):
    seen: list[str] = []
    sleeps: list[float] = []

    def post(url, **kwargs):
        seen.append(url)
        if len(seen) == 1:
            raise httpx.ConnectTimeout("timed out", request=httpx.Request("POST", url))
        return _ok()

    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.setattr(llm.httpx, "post", post)
    data, provider = llm.chat(
        system="s", user="u", providers=_providers("opencode", "commandcode")
    )
    assert provider.name == "opencode"
    assert seen == ["https://opencode.invalid/v1/chat/completions"] * 2
    assert sleeps == [2.0]


@pytest.mark.parametrize("status", [408, 500, 502, 503, 504])
def test_transient_statuses_retry_the_same_provider(status, monkeypatch):
    seen: list[str] = []
    sleeps: list[float] = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_Response(status, "temporarily unavailable"), _ok()], seen),
    )
    data, provider = llm.chat(
        system="s", user="u", providers=_providers("opencode", "commandcode")
    )
    assert provider.name == "opencode"
    assert seen == ["https://opencode.invalid/v1/chat/completions"] * 2
    assert sleeps == [2.0]
    assert llm.last_call().skipped[0]["kind"] == "transient"
    assert llm.last_call().skipped[0]["attempt"] == 1


def test_transient_failures_exhaust_retries_then_move_to_the_next_provider(monkeypatch):
    seen: list[str] = []
    sleeps: list[float] = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post(
            [_Response(503, "unavailable")] * 3 + [_ok()],
            seen,
        ),
    )
    data, provider = llm.chat(
        system="s", user="u", providers=_providers("opencode", "commandcode")
    )
    assert provider.name == "commandcode"
    assert seen == [
        "https://opencode.invalid/v1/chat/completions",
        "https://opencode.invalid/v1/chat/completions",
        "https://opencode.invalid/v1/chat/completions",
        "https://commandcode.invalid/v1/chat/completions",
    ]
    assert sleeps == [2.0, 5.0]


@pytest.mark.parametrize(
    "bad",
    [
        _Response(200, {"choices": []}),
        _Response(200, {"choices": [{"message": {"content": ""}}]}),
        _Response(200, {"choices": [{"message": {"content": "   "}}]}),
        _Response(200, {"choices": [{"message": {}}]}),
        _Response(200, {"error": {"message": "success-shaped error"}}),
        _Response(200, []),
        _Response(200, "not json"),
    ],
)
def test_empty_or_malformed_successful_responses_retry_three_times_then_fall_through(
    bad, monkeypatch
):
    seen: list[str] = []
    sleeps: list[float] = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([bad, bad, bad, _ok()], seen),
    )
    data, provider = llm.chat(
        system="s", user="u", providers=_providers("opencode", "commandcode")
    )
    assert provider.name == "commandcode"
    assert data["choices"][0]["message"]["content"] == '{"ok": true}'
    assert len(seen) == 4
    assert sleeps == [2.0, 5.0]


def test_failure_reasons_never_expose_keys(monkeypatch):
    providers = _providers("opencode", "commandcode")
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post(
            [
                _Response(401, f"bad key opencode-key {providers[0].api_key}"),
                _Response(403, f"forbidden commandcode-key {providers[1].api_key}"),
            ],
            [],
        ),
    )
    with pytest.raises(llm.LLMUnavailable) as excinfo:
        llm.chat(system="s", user="u", providers=providers)
    message = str(excinfo.value)
    assert "opencode-key" not in message
    assert "commandcode-key" not in message
    assert "opencode" in message and "commandcode" in message
    assert "opencode-key" not in repr(providers[0])


def test_a_request_error_redacts_keys_and_stops_the_chain(monkeypatch):
    providers = _providers("opencode", "commandcode")
    seen: list[str] = []
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post(
            [_Response(400, "unsupported parameter: opencode-key")],
            seen,
        ),
    )
    with pytest.raises(llm.LLMUnavailable) as excinfo:
        llm.chat(system="s", user="u", providers=providers)
    message = str(excinfo.value)
    assert "400" in message
    assert "opencode-key" not in message
    assert len(seen) == 1


@pytest.mark.parametrize("role", ["writer", "translator"])
def test_writer_and_translator_prefer_the_shared_chain_over_a_stale_key(
    role, tmp_path, monkeypatch
):
    from editorial.providers.translate import build_translator
    from editorial.providers.writer import build_writer

    _shared_keys(tmp_path, monkeypatch)
    settings = _settings(tmp_path)
    service = build_writer(settings) if role == "writer" else build_translator(settings)
    assert [p.name for p in service.providers] == [
        "opencode",
        "open-design",
        "commandcode",
        "openrouter",
    ]
    assert [p.api_key for p in service.providers] == ["oc-key", "od-key", "cc-key", "or-key"]
    assert all("stale" not in p.base_url and p.model != "stale-model" for p in service.providers)


@pytest.mark.parametrize("role", ["writer", "translator"])
def test_writer_and_translator_use_the_explicit_key_only_without_shared_keys(
    role, tmp_path, monkeypatch
):
    from editorial.providers.translate import build_translator
    from editorial.providers.writer import build_writer

    monkeypatch.setenv("LLM_KEYS_FILE", str(tmp_path / "missing.env"))
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    settings = _settings(tmp_path, api_key="explicit-key")
    service = build_writer(settings) if role == "writer" else build_translator(settings)
    assert [(p.name, p.base_url, p.api_key, p.model) for p in service.providers] == [
        ("configured", "https://stale.invalid/v1", "explicit-key", "stale-model")
    ]


def test_writer_falls_through_a_malformed_completion_to_the_next_provider(
    tmp_path, monkeypatch
):
    from editorial.providers.writer import build_writer

    _shared_keys(tmp_path, monkeypatch)
    seen: list[str] = []
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)

    def post(url, **kwargs):
        seen.append(url)
        if len(seen) <= 3:
            return _ok("I cannot return JSON today.")
        return _ok('{"title": "ok"}')

    monkeypatch.setattr(llm.httpx, "post", post)
    writer = build_writer(_settings(tmp_path))
    assert writer._call("system", "user") == {"title": "ok"}
    assert writer.last_model == "open-design:deepseek-v4.1-flash"
    assert seen == [
        "https://opencode.ai/inference/go/openai/v1/chat/completions",
        "https://opencode.ai/inference/go/openai/v1/chat/completions",
        "https://opencode.ai/inference/go/openai/v1/chat/completions",
        "https://amr-link.open-design.ai/v1/chat/completions",
    ]


def test_translator_falls_through_a_malformed_completion_to_the_next_provider(
    tmp_path, monkeypatch
):
    from editorial.models import Artifact, Brief
    from editorial.providers.translate import build_translator

    _shared_keys(tmp_path, monkeypatch)
    seen: list[str] = []
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)

    def post(url, **kwargs):
        seen.append(url)
        if len(seen) <= 3:
            return _ok("not a JSON object")
        return _ok('{"sections": []}')

    monkeypatch.setattr(llm.httpx, "post", post)
    translator = build_translator(_settings(tmp_path))
    parent = Artifact(
        locale="en",
        title="A guide",
        body_markdown="## A heading\n\nA paragraph.",
        document={"sections": [{"heading": "A heading", "paragraphs": [{"text": "A paragraph."}]}]},
    )
    brief = Brief.model_validate({"tenant": "demo", "mode": "brief", "topic": {"question": "Q"}})
    answer = translator.translate(parent=parent, brief=brief, locale="es")
    assert answer["model"] == "open-design:deepseek-v4.1-flash"
    assert seen == [
        "https://opencode.ai/inference/go/openai/v1/chat/completions",
        "https://opencode.ai/inference/go/openai/v1/chat/completions",
        "https://opencode.ai/inference/go/openai/v1/chat/completions",
        "https://amr-link.open-design.ai/v1/chat/completions",
    ]


def test_an_isolated_direct_constructor_with_a_key_stays_pinned(tmp_path, monkeypatch):
    from editorial.providers.writer import OpenAIWriter

    _shared_keys(tmp_path, monkeypatch)
    writer = OpenAIWriter(
        base_url="https://isolated.invalid/v1",
        api_key="isolated-key",
        model="isolated-model",
    )
    assert [(p.name, p.api_key) for p in writer.providers] == [("configured", "isolated-key")]


# -- what the chain skipped, and the post event that records it -------------


def test_timeout_fallthrough_records_skipped_and_answering_provider(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)

    def post(url, **kwargs):
        seen.append(url)
        if len(seen) == 1:
            raise httpx.ReadTimeout("timed out", request=httpx.Request("POST", url))
        return _ok()

    monkeypatch.setattr(llm.httpx, "post", post)
    data, provider = llm.chat(
        system="s", user="u", providers=_providers("opencode", "commandcode")
    )
    assert provider.name == "opencode"
    info = llm.last_call()
    assert info is not None
    assert info.provider == "opencode"
    assert info.model == "opencode-model"
    assert info.elapsed_ms >= 0
    assert len(info.skipped) == 1
    skipped = info.skipped[0]
    assert skipped["name"] == "opencode"
    assert skipped["kind"] == "timeout"
    assert skipped["attempt"] == 1
    assert skipped["elapsed_ms"] >= 0
    assert len(skipped["detail"]) <= 200
    assert "status" not in skipped


def test_exhausted_429_is_recorded_with_status_and_redacted_detail(monkeypatch):
    providers = _providers("opencode", "openrouter")
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_Response(429, f"rate limited {providers[0].api_key}"), _ok()], []),
    )
    _, provider = llm.chat(system="s", user="u", providers=providers)
    assert provider.name == "openrouter"
    skipped = llm.last_call().skipped
    assert len(skipped) == 1
    assert skipped[0]["name"] == "opencode"
    assert skipped[0]["kind"] == "exhausted"
    assert skipped[0]["status"] == 429
    assert providers[0].api_key not in skipped[0]["detail"]


def test_unusable_completion_is_recorded_with_attempts(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)

    def reject(content):
        if content != '{"ok": true}':
            raise ValueError("not the JSON asked for")

    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_ok("not json")] * 3 + [_ok('{"ok": true}')], []),
    )
    _, provider = llm.chat(
        system="s",
        user="u",
        providers=_providers("opencode", "commandcode"),
        validator=reject,
    )
    assert provider.name == "commandcode"
    skipped = llm.last_call().skipped
    assert [row["name"] for row in skipped] == ["opencode", "opencode", "opencode"]
    assert [row["kind"] for row in skipped] == ["unusable", "unusable", "unusable"]
    assert [row["attempt"] for row in skipped] == [1, 2, 3]
    assert all("not the JSON asked for" in row["detail"] for row in skipped)
    assert sleeps == [2.0, 5.0]


def test_no_skipped_entries_when_the_first_provider_answers(monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", _fake_post([_ok()], []))
    _, provider = llm.chat(system="s", user="u", providers=_providers("commandcode"))
    assert provider.name == "commandcode"
    info = llm.last_call()
    assert info is not None
    assert info.provider == "commandcode"
    assert info.elapsed_ms >= 0
    assert info.skipped == []


def test_writer_emits_llm_call_event_with_skipped_reasons_and_no_secrets(
    store, orchestrator, monkeypatch
):
    import json

    from editorial.providers.writer import OpenAIWriter

    from .conftest import make_brief, new_post

    providers = _providers("opencode", "commandcode", "openrouter")
    seen: list[str] = []
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)

    def post(url, **kwargs):
        seen.append(url)
        if len(seen) <= 3:
            raise httpx.ConnectTimeout(
                f"timed out with {providers[0].api_key}",
                request=httpx.Request("POST", url),
            )
        if len(seen) == 4:
            return _Response(429, f"rate limited with {providers[1].api_key}")
        return _ok(
            json.dumps(
                {
                    "title": "Tulum prices correct",
                    "dek": "A market reading.",
                    "slug": "tulum-prices-correct",
                    "body_markdown": (
                        "Average condo prices in Tulum fell 48 percent from their "
                        "2023 peak, according to the demo dataset. Sales roughly "
                        "halved over the same period."
                    ),
                    "claims": [
                        {
                            "text": (
                                "Average condo prices in Tulum fell 48 percent from "
                                "their 2023 peak."
                            ),
                            "source_id": "src_demo_1",
                        }
                    ],
                }
            )
        )

    monkeypatch.setattr(llm.httpx, "post", post)
    orchestrator.writer = OpenAIWriter(providers=providers, timeout=5)
    brief = make_brief(
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 20,
            "fact_check_rounds": 0,
            "on_unverified": "hold",
        }
    )
    created = new_post(store, brief)
    orchestrator.run(created.id)

    events = [event for event in store.events(created.id) if event["type"] == "llm.call"]
    assert len(events) == 1
    payload = events[0]["data"]
    assert payload["stage"] == "draft"
    assert payload["locale"] == "en"
    assert payload["provider"] == "openrouter"
    assert payload["model"] == "openrouter-model"
    assert isinstance(payload["elapsed_ms"], int) and payload["elapsed_ms"] >= 0
    assert [item["name"] for item in payload["skipped"]] == [
        "opencode",
        "opencode",
        "opencode",
        "commandcode",
    ]
    assert [item["kind"] for item in payload["skipped"]] == [
        "timeout",
        "timeout",
        "timeout",
        "exhausted",
    ]
    assert [item["attempt"] for item in payload["skipped"]] == [1, 2, 3, 1]
    assert payload["skipped"][3]["status"] == 429
    assert all(len(item["detail"]) <= 200 for item in payload["skipped"])
    encoded = json.dumps(payload)
    for secret in (providers[0].api_key, providers[1].api_key, providers[2].api_key):
        assert secret not in encoded
    assert "Average condo prices in Tulum" not in encoded
    assert "What changed in Tulum condo prices" not in encoded


def test_correction_round_emits_llm_call_event_with_correction_stage(
    store, orchestrator, monkeypatch
):
    from editorial.models import Artifact, Claim, Source
    from editorial.providers.writer import FakeWriter

    from .conftest import make_brief, new_post

    providers = _providers("opencode", "openrouter")
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_Response(402, "Out of credits"), _ok('{"ok": true}')], []),
    )

    class ChattingWriter(FakeWriter):
        def write(self, **kwargs):
            llm.chat(system="s", user="u", providers=providers)
            return super().write(**kwargs)

    brief = make_brief(
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 20,
            "fact_check_rounds": 1,
            "on_unverified": "hold",
        }
    )
    created = new_post(store, brief)
    orchestrator.writer = ChattingWriter()
    source = Source(
        id="src_good",
        url="https://example.test/good",
        title="Good source",
        text="Average condo prices in Tulum fell 48 percent from their 2023 peak.",
        passages=[
            "Average condo prices in Tulum fell 48 percent from their 2023 peak."
        ],
    )
    artifact = Artifact(
        locale="en",
        title="A title",
        slug="a-title",
        body_markdown="The market changed.",
        sources=[source],
        claims=[Claim(text="Prices fell 90 percent.", source_id="src_good")],
    )
    orchestrator._verify_loop(created, artifact, orchestrator._voice(created))

    events = [event for event in store.events(created.id) if event["type"] == "llm.call"]
    assert len(events) == 1
    payload = events[0]["data"]
    assert payload["stage"] == "correction"
    assert payload["locale"] == "en"
    assert payload["provider"] == "openrouter"
    assert payload["skipped"][0]["kind"] == "exhausted"
    assert payload["skipped"][0]["status"] == 402


def test_translation_emits_llm_call_event_with_translation_stage(
    store, orchestrator, monkeypatch
):
    import json

    from editorial.models import Artifact
    from editorial.providers.translate import LLMTranslator

    from .conftest import make_brief, new_post

    providers = _providers("opencode", "commandcode")
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post(
            [
                _Response(200, {"choices": []}),
                _ok(
                    json.dumps(
                        {
                            "title": "Precios de Tulum",
                            "dek": "Una lectura.",
                            "slug": "tulum",
                            "excerpt": "Una lectura.",
                            "sections": [
                                {
                                    "heading": "La costa",
                                    "paragraphs": [{"text": "El texto."}],
                                }
                            ],
                            "claims": [{"text": "El texto."}],
                        }
                    )
                ),
            ],
            [],
        ),
    )
    parent_post = new_post(store, make_brief(locales=["en"]))
    parent = Artifact(
        post_id=parent_post.id,
        locale="en",
        title="Tulum",
        dek="A reading.",
        slug="tulum",
        excerpt="A reading.",
        body_markdown="## The coast\n\nSome text.",
        document={
            "sections": [
                {
                    "heading": "The coast",
                    "paragraphs": [{"text": "Some text.", "source_ids": []}],
                }
            ]
        },
        claims=[],
    )
    parent.content_hash = parent.fingerprint()
    store.put_artifact(parent)
    brief = make_brief(
        tenant="demo",
        locales=["es"],
        deliverable="translation",
        parent_artifact_hash=parent.content_hash,
        evidence={"min_sources": 1},
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 5,
            "fact_check_rounds": 0,
            "on_unverified": "hold",
        },
    )
    created = new_post(store, brief)
    orchestrator.translator = LLMTranslator(providers=providers)
    orchestrator.run(created.id)

    events = [event for event in store.events(created.id) if event["type"] == "llm.call"]
    assert len(events) == 1
    payload = events[0]["data"]
    assert payload["stage"] == "translation"
    assert payload["locale"] == "es"
    assert payload["provider"] == "opencode"
    assert [row["name"] for row in payload["skipped"]] == ["opencode"]
    assert payload["skipped"][0]["kind"] == "empty"
    assert payload["skipped"][0]["attempt"] == 1


# -- same-provider retries, exhausted accounts, and retryability -------------


def test_unusable_answer_retries_same_provider_then_succeeds(monkeypatch):
    sleeps: list[float] = []

    def reject(content):
        if content != '{"ok": true}':
            raise ValueError("not the JSON asked for")

    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_ok("not json"), _ok('{"ok": true}')], []),
    )
    data, provider = llm.chat(
        system="s",
        user="u",
        providers=_providers("opencode", "commandcode"),
        validator=reject,
    )
    assert provider.name == "opencode"
    assert data["choices"][0]["message"]["content"] == '{"ok": true}'
    skipped = llm.last_call().skipped
    assert len(skipped) == 1
    assert skipped[0]["name"] == "opencode"
    assert skipped[0]["kind"] == "unusable"
    assert skipped[0]["attempt"] == 1
    assert sleeps == [2.0]


def test_unreadable_json_body_retries_same_provider_then_succeeds(monkeypatch):
    sleeps: list[float] = []
    seen: list[str] = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_Response(200, "not json"), _ok()], seen),
    )
    data, provider = llm.chat(
        system="s", user="u", providers=_providers("opencode", "commandcode")
    )
    assert provider.name == "opencode"
    assert len(seen) == 2
    assert seen[0] == seen[1]
    skipped = llm.last_call().skipped
    assert [(row["kind"], row["attempt"]) for row in skipped] == [("unreadable", 1)]
    assert sleeps == [2.0]


def test_sleep_callback_is_injectable(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_ok(""), _ok()], []),
    )
    _, provider = llm.chat(
        system="s",
        user="u",
        providers=_providers("opencode"),
        sleep=sleeps.append,
    )
    assert provider.name == "opencode"
    assert sleeps == [2.0]


def test_exhausted_providers_are_skipped_immediately_without_retry(monkeypatch):
    sleeps: list[float] = []
    seen: list[str] = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post(
            [
                _Response(429, "rate limited"),
                _Response(402, "Out of credits"),
                _ok(),
            ],
            seen,
        ),
    )
    _, provider = llm.chat(
        system="s",
        user="u",
        providers=_providers("opencode", "commandcode", "openrouter"),
    )
    assert provider.name == "openrouter"
    assert seen == [
        "https://opencode.invalid/v1/chat/completions",
        "https://commandcode.invalid/v1/chat/completions",
        "https://openrouter.invalid/v1/chat/completions",
    ]
    assert sleeps == []
    skipped = llm.last_call().skipped
    assert [(row["name"], row["kind"], row["attempt"]) for row in skipped] == [
        ("opencode", "exhausted", 1),
        ("commandcode", "exhausted", 1),
    ]


@pytest.mark.parametrize("status", [402, 429])
def test_an_exhausted_provider_is_remembered_and_skipped_by_later_calls(monkeypatch, caplog, status):
    import logging

    caplog.set_level(logging.WARNING, logger="editorial.providers.llm")
    providers = _providers("opencode", "commandcode")
    seen: list[str] = []
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post(
            [
                _Response(status, f"out of credits {providers[0].api_key}"),
                _ok(),
                _ok(),
            ],
            seen,
        ),
    )

    _, first = llm.chat(system="s", user="u", providers=providers)
    assert first.name == "commandcode"
    assert len(seen) == 2

    _, second = llm.chat(system="s", user="u", providers=providers)
    assert second.name == "commandcode"
    assert seen == [
        "https://opencode.invalid/v1/chat/completions",
        "https://commandcode.invalid/v1/chat/completions",
        "https://commandcode.invalid/v1/chat/completions",
    ]
    skipped = llm.last_call().skipped
    assert [(row["name"], row["kind"], row["status"]) for row in skipped] == [
        ("opencode", "exhausted", status),
    ]
    assert providers[0].api_key not in skipped[0]["detail"]

    logs = [record.getMessage() for record in caplog.records if record.name == "editorial.providers.llm"]
    assert len(logs) == 1
    assert "opencode" in logs[0] and str(status) in logs[0]
    assert providers[0].api_key not in logs[0]


def test_exhausted_provider_is_tried_again_after_the_cooldown(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock[0])
    providers = _providers("opencode", "commandcode")
    seen: list[str] = []
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_Response(429, "quota"), _ok(), _ok(), _ok()], seen),
    )

    llm.chat(system="s", user="u", providers=providers)
    assert len(seen) == 2

    clock[0] += llm.EXHAUSTED_COOLDOWN_SECONDS - 1
    llm.chat(system="s", user="u", providers=providers)
    assert len(seen) == 3
    assert llm.last_call().provider == "commandcode"

    clock[0] += 2
    _, provider = llm.chat(system="s", user="u", providers=providers)
    assert provider.name == "opencode"
    assert len(seen) == 4
    assert llm.last_call().skipped == []


def test_chain_error_keeps_the_whole_summary_and_redacts_every_key(monkeypatch):
    providers = _providers("opencode", "commandcode", "openrouter")
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post(
            [
                _Response(402, f"out of credits {providers[0].api_key} " + "a" * 200),
                _Response(429, f"insufficient quota {providers[1].api_key} " + "b" * 200),
                _Response(429, f"rate limited {providers[2].api_key} " + "c" * 200),
            ],
            [],
        ),
    )
    with pytest.raises(llm.LLMUnavailable) as excinfo:
        llm.chat(system="s", user="u", providers=providers)
    message = str(excinfo.value)
    assert len(message) > 300
    for provider in providers:
        assert f"{provider.name}:" in message
        assert provider.api_key not in message
        assert provider.api_key not in repr(excinfo.value.skipped)


def test_transient_5xx_and_timeouts_are_not_remembered(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    providers = _providers("opencode", "commandcode")
    seen: list[str] = []
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_Response(503, "busy"), _Response(503, "busy"), _Response(503, "busy"), _ok(), _ok()], seen),
    )
    _, first = llm.chat(system="s", user="u", providers=providers)
    assert first.name == "commandcode"
    _, second = llm.chat(system="s", user="u", providers=providers)
    assert second.name == "opencode"
    assert len(seen) == 5

    timeouts = _providers("opencode", "commandcode")
    seen.clear()

    def post(url, **kwargs):
        seen.append(url)
        if len(seen) <= 3:
            raise httpx.ReadTimeout("slow", request=httpx.Request("POST", url))
        return _ok()

    monkeypatch.setattr(llm.httpx, "post", post)
    _, third = llm.chat(system="s", user="u", providers=timeouts)
    assert third.name == "commandcode"
    _, fourth = llm.chat(system="s", user="u", providers=timeouts)
    assert fourth.name == "opencode"
    assert len(seen) == 5


def test_bad_request_raises_immediately_without_retry_or_sleep(monkeypatch):
    sleeps: list[float] = []
    seen: list[str] = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post([_Response(400, "unsupported parameter")], seen),
    )
    with pytest.raises(llm.LLMUnavailable) as excinfo:
        llm.chat(
            system="s",
            user="u",
            providers=_providers("opencode", "commandcode"),
        )
    assert "400" in str(excinfo.value)
    assert excinfo.value.retryable is False
    assert len(seen) == 1
    assert sleeps == []


def test_retryable_is_true_for_mixed_exhausted_and_invalid_providers(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post(
            [
                _Response(200, {"choices": []}),
                _Response(200, {"choices": []}),
                _Response(200, {"choices": []}),
                _Response(402, "Out of credits"),
            ],
            [],
        ),
    )
    with pytest.raises(llm.LLMUnavailable) as excinfo:
        llm.chat(
            system="s",
            user="u",
            providers=_providers("opencode", "commandcode"),
        )
    assert excinfo.value.retryable is True
    assert sleeps == [2.0, 5.0]
    skipped = excinfo.value.skipped
    assert [(row["name"], row["kind"], row["attempt"]) for row in skipped] == [
        ("opencode", "empty", 1),
        ("opencode", "empty", 2),
        ("opencode", "empty", 3),
        ("commandcode", "exhausted", 1),
    ]


def test_retryable_is_false_when_only_exhausted_providers_failed(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(
        llm.httpx,
        "post",
        _fake_post(
            [_Response(402, "Out of credits"), _Response(429, "rate limited")],
            seen,
        ),
    )
    with pytest.raises(llm.LLMUnavailable) as excinfo:
        llm.chat(
            system="s",
            user="u",
            providers=_providers("opencode", "commandcode"),
        )
    assert excinfo.value.retryable is False
    assert len(seen) == 2


def test_translator_retries_malformed_json_from_chat_then_succeeds(
    tmp_path, monkeypatch
):
    from editorial.models import Artifact, Brief
    from editorial.providers import translate as translate_module

    content = '{"title": "Precios", "sections": []}'
    responses = [
        _ok("not a JSON object"),
        _ok(content),
    ]
    sleeps: list[float] = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.setattr(llm.httpx, "post", _fake_post(responses, []))
    translator = translate_module.LLMTranslator(providers=_providers("opencode"))
    parent = Artifact(
        locale="en",
        title="A guide",
        body_markdown="## A heading\n\nA paragraph.",
        document={
            "sections": [
                {"heading": "A heading", "paragraphs": [{"text": "A paragraph."}]}
            ]
        },
    )
    brief = Brief.model_validate(
        {"tenant": "demo", "mode": "brief", "topic": {"question": "Q"}}
    )
    answer = translator.translate(parent=parent, brief=brief, locale="es")
    assert answer["title"] == "Precios"
    assert answer["model"] == "opencode:opencode-model"
    assert sleeps == [2.0]


def test_translator_retries_post_chat_parse_failure_then_succeeds(
    tmp_path, monkeypatch
):
    from editorial.models import Artifact, Brief
    from editorial.providers import translate as translate_module

    good = '{"title": "Precios", "sections": []}'
    replies = [
        {"choices": [{"message": {"content": "not JSON at all"}}]},
        {"choices": [{"message": {"content": good}}]},
    ]
    calls: list[str] = []
    sleeps: list[float] = []

    def fake_chat(**kwargs):
        calls.append(kwargs["validator"] and "validator" or "no-validator")
        return replies.pop(0), _providers("opencode")[0]

    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(translate_module, "_sleep", sleeps.append)
    translator = translate_module.LLMTranslator(providers=_providers("opencode"))
    parent = Artifact(
        locale="en",
        title="A guide",
        body_markdown="## A heading\n\nA paragraph.",
        document={
            "sections": [
                {"heading": "A heading", "paragraphs": [{"text": "A paragraph."}]}
            ]
        },
    )
    brief = Brief.model_validate(
        {"tenant": "demo", "mode": "brief", "topic": {"question": "Q"}}
    )
    answer = translator.translate(parent=parent, brief=brief, locale="es")
    assert answer["title"] == "Precios"
    assert len(calls) == 2
    assert sleeps == [2.0]


# -- a reasoning cap cut-off doubles max_tokens on the same provider ----------


def _length_truncated(*, completion_tokens: int | None = 4000) -> _Response:
    body: dict = {
        "choices": [
            {"message": {"content": ""}, "finish_reason": "length"}
        ]
    }
    if completion_tokens is not None:
        body["usage"] = {"completion_tokens": completion_tokens}
    return _Response(200, body)


def test_truncated_answer_records_truncated_and_retries_with_doubled_max_tokens(monkeypatch):
    calls: list[dict] = []
    sleeps: list[float] = []
    responses = [_length_truncated(completion_tokens=4000), _ok()]

    def post(url, **kwargs):
        calls.append(kwargs["json"])
        return responses.pop(0)

    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.setattr(llm.httpx, "post", post)
    data, provider = llm.chat(
        system="s",
        user="u",
        providers=_providers("opencode", "commandcode"),
        payload={"max_tokens": 4000},
    )

    assert provider.name == "opencode"
    assert data["choices"][0]["message"]["content"] == '{"ok": true}'
    assert [call["max_tokens"] for call in calls] == [4000, 8000]
    skipped = llm.last_call().skipped
    assert len(skipped) == 1
    assert skipped[0]["name"] == "opencode"
    assert skipped[0]["kind"] == "truncated"
    assert skipped[0]["completion_tokens"] == 4000
    assert "4000" in skipped[0]["detail"]
    assert sleeps == [2.0]


def test_truncated_retry_doubling_respects_the_65536_ceiling(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)

    def post(url, **kwargs):
        calls.append(kwargs["json"])
        return _length_truncated(completion_tokens=32000)

    monkeypatch.setattr(llm.httpx, "post", post)
    with pytest.raises(llm.LLMUnavailable) as excinfo:
        llm.chat(
            system="s",
            user="u",
            providers=_providers("opencode"),
            payload={"max_tokens": 40000},
        )

    assert [call["max_tokens"] for call in calls] == [40000, 65536, 65536]
    assert all(call["max_tokens"] <= 65536 for call in calls)
    assert [row["kind"] for row in excinfo.value.skipped] == ["truncated"] * 3
    assert excinfo.value.retryable is True


def test_truncated_answer_without_max_tokens_is_not_given_a_cap(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)
    responses = [_length_truncated(completion_tokens=9000), _ok()]

    def post(url, **kwargs):
        calls.append(kwargs["json"])
        return responses.pop(0)

    monkeypatch.setattr(llm.httpx, "post", post)
    data, provider = llm.chat(
        system="s", user="u", providers=_providers("opencode")
    )

    assert provider.name == "opencode"
    assert all("max_tokens" not in call for call in calls)
    assert len(calls) == 2
    skipped = llm.last_call().skipped
    assert [row["kind"] for row in skipped] == ["truncated"]
    assert skipped[0]["completion_tokens"] == 9000


def test_truncated_answer_without_usage_still_records_kind(monkeypatch):
    calls: list[dict] = []
    responses = [_length_truncated(completion_tokens=None), _ok()]
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)
    monkeypatch.setattr(
        llm.httpx, "post",
        lambda url, **kwargs: (calls.append(kwargs["json"]), responses.pop(0))[1],
    )
    llm.chat(
        system="s", user="u", providers=_providers("opencode"),
        payload={"max_tokens": 4000},
    )
    skipped = llm.last_call().skipped[0]
    assert skipped["kind"] == "truncated"
    assert "completion_tokens" not in skipped
    assert [call["max_tokens"] for call in calls] == [4000, 8000]


def test_empty_response_without_length_keeps_empty_kind_and_cap(monkeypatch):
    calls: list[dict] = []
    responses = [_ok(""), _ok()]
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)
    monkeypatch.setattr(
        llm.httpx, "post",
        lambda url, **kwargs: (calls.append(kwargs["json"]), responses.pop(0))[1],
    )
    llm.chat(
        system="s", user="u", providers=_providers("opencode"),
        payload={"max_tokens": 4000},
    )
    assert [call["max_tokens"] for call in calls] == [4000, 4000]
    assert llm.last_call().skipped[0]["kind"] == "empty"
