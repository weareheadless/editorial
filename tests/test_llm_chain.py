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
