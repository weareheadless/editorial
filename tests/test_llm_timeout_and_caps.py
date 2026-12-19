"""Per-provider LLM timeouts and the max_tokens cap on every chat call.

A slow reasoning model may run for many minutes, so every chat call gets 1800 s
per provider; and a request without max_tokens lets a metered provider reserve
its whole context window and fail with 402 before answering.
"""

from __future__ import annotations

import json

import httpx
import pytest

from editorial.config import Settings
from editorial.models import Artifact, Brief, Policy, PostState, Source
from editorial.providers import judge, llm, research
from editorial.social_copy import build_social_copy
from editorial.providers.translate import (
    DEFAULT_TIMEOUT_SECONDS as TRANSLATOR_DEFAULT_TIMEOUT,
    LLMTranslator,
    TRANSLATOR_MAX_TOKENS,
    build_translator,
)
from editorial.providers.voice import BUILTIN
from editorial.providers.writer import (
    DEFAULT_TIMEOUT_SECONDS as WRITER_DEFAULT_TIMEOUT,
    OpenAIWriter,
    WRITER_MAX_TOKENS,
    WriterError,
    build_writer,
)


class _Response:
    def __init__(self, content: str, status: int = 200):
        self.status_code = status
        self.text = content
        self._content = content
        self.request = httpx.Request("POST", "https://example.invalid")

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def _providers(*names: str) -> list[llm.Provider]:
    return [
        llm.Provider(
            name=name,
            base_url=f"https://{name}.invalid/v1",
            api_key=f"{name}-key",
            model=f"{name}-model",
        )
        for name in names
    ]


def _brief() -> Brief:
    return Brief.model_validate(
        {
            "tenant": "demo",
            "mode": "brief",
            "topic": {
                "question": "What changed in Tulum condo prices in 2026?",
                "primary_keyword": "tulum condo prices",
            },
        }
    )


def test_default_timeout_is_1800_seconds():
    assert Settings().llm_timeout_seconds == 1800
    assert WRITER_DEFAULT_TIMEOUT == 1800.0
    assert TRANSLATOR_DEFAULT_TIMEOUT == 1800.0
    assert OpenAIWriter().timeout == 1800.0
    assert LLMTranslator().timeout == 1800.0
    assert llm.DEFAULT_TIMEOUT_SECONDS == 1800.0
    assert judge.DEFAULT_TIMEOUT_SECONDS == 1800.0
    assert research.DEFAULT_RESEARCH_TIMEOUT_SECONDS == 1800.0
    assert research.DeepSeekDiscovery(api_key="k").research_timeout == 1800.0


def test_env_overrides_the_timeout(monkeypatch):
    monkeypatch.setenv("EDITORIAL_LLM_TIMEOUT_SECONDS", "95")
    settings = Settings.from_env()
    assert settings.llm_timeout_seconds == 95


@pytest.mark.parametrize("role", ["writer", "translator", "judge", "discovery", "social"])
def test_factory_passes_the_configured_timeout(role, tmp_path, monkeypatch):
    monkeypatch.setenv("EDITORIAL_LLM_TIMEOUT_SECONDS", "137")
    settings = Settings.from_env()
    settings.writer = "openai"
    if role == "writer":
        assert build_writer(settings).timeout == 137.0
    elif role == "translator":
        assert build_translator(settings).timeout == 137.0
    elif role == "judge":
        artifact = _judge_artifact()
        calls: list[dict] = []

        def post(url, **kwargs):
            calls.append(kwargs)
            return _Response(json.dumps({
                "verdicts": [
                    {"id": "c1", "verdict": "entailed", "reason": "It says so."}
                ]
            }))

        monkeypatch.setattr(llm.httpx, "post", post)
        judge.judge_artifact(
            artifact,
            providers=_providers("commandcode"),
            timeout=float(settings.llm_timeout_seconds),
        )
        assert calls[0]["timeout"] == 137.0
    elif role == "discovery":
        keys = tmp_path / "llm.env"
        keys.write_text("OPENCODE=oc-key\n", encoding="utf-8")
        monkeypatch.setenv("LLM_KEYS_FILE", str(keys))
        discovery = research.build_discovery_chain(settings)
        assert discovery is not None
        assert discovery.research_timeout == 137.0
    else:
        settings.llm_api_key = "explicit-key"
        assert build_social_copy(settings).timeout == 137.0


def test_writer_article_and_correction_payloads_include_max_tokens(monkeypatch):
    calls: list[dict] = []
    quote = "Average condo prices in Tulum fell 48 percent from their 2023 peak."
    body = (
        "## Prices\n\n"
        "Average condo prices in Tulum fell 48 percent from their 2023 peak, "
        "according to the reporting in the cited document, while rental yields "
        "stayed flat across the rest of the year."
    )
    content = json.dumps(
        {
            "title": "Tulum condo prices fell 48 percent in 2026",
            "body_markdown": body,
            "claims": [
                {
                    "text": "Average condo prices in Tulum fell 48 percent.",
                    "quote": quote,
                    "source_id": "src_1",
                }
            ],
        }
    )

    def post(url, **kwargs):
        calls.append(kwargs)
        return _Response(content)

    monkeypatch.setattr(llm.httpx, "post", post)
    writer = OpenAIWriter(providers=_providers("opencode"), timeout=137)
    source = Source(
        id="src_1",
        url="https://example.org/tulum",
        title="Tulum market",
        text=quote,
        passages=[quote],
    )
    brief = _brief()
    article = writer.write(
        brief=brief, voice=BUILTIN, locale="en", sources=[source]
    )
    writer.write(
        brief=brief,
        voice=BUILTIN,
        locale="en",
        sources=[source],
        previous=article,
        issues=["fix the unsupported sentence"],
    )

    assert len(calls) == 2
    assert all(call["json"]["max_tokens"] == WRITER_MAX_TOKENS for call in calls)
    assert WRITER_MAX_TOKENS >= 24000
    assert all(call["timeout"] == 137 for call in calls)


def test_translator_payload_includes_max_tokens(monkeypatch):
    calls: list[dict] = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return _Response(json.dumps({"title": "Precios", "sections": []}))

    monkeypatch.setattr(llm.httpx, "post", post)
    translator = LLMTranslator(providers=_providers("opencode"), timeout=99)
    parent = Artifact(
        locale="en",
        title="Tulum condo prices fell 48 percent",
        body_markdown="## Prices\n\nAverage condo prices fell 48 percent.",
        document={
            "sections": [
                {"heading": "Prices", "paragraphs": [{"text": "A paragraph."}]}
            ]
        },
    )
    translator.translate(parent=parent, brief=_brief(), locale="es")

    assert len(calls) == 1
    assert calls[0]["json"]["max_tokens"] == TRANSLATOR_MAX_TOKENS
    assert TRANSLATOR_MAX_TOKENS >= 24000
    assert calls[0]["timeout"] == 99


def test_research_discovery_payload_includes_max_tokens(tmp_path, monkeypatch):
    calls: list[dict] = []
    keys = tmp_path / "llm.env"
    keys.write_text("OPENCODE=oc-key\n", encoding="utf-8")
    monkeypatch.setenv("LLM_KEYS_FILE", str(keys))

    def post(url, **kwargs):
        calls.append(kwargs)
        return _Response("no pages")

    monkeypatch.setattr(llm.httpx, "post", post)
    discovery = research.ChatDiscovery(api_key="chain", base_url="", model="")
    discovery.discover(_brief(), limit=2)

    assert calls
    assert all(
        call["json"]["max_tokens"] == research.DISCOVERY_MAX_TOKENS
        for call in calls
    )
    assert research.DISCOVERY_MAX_TOKENS >= 24000


def _judge_artifact():
    from editorial.models import Claim
    from editorial.providers.verify import verify

    text = (
        "Average condo prices in Tulum fell 48 percent from their 2023 peak, "
        "according to the registry."
    )
    quote = "Average condo prices in Tulum fell 48 percent from their 2023 peak"
    source = Source(
        id="src_1",
        url="https://example.test/report",
        title="Registry",
        text=text,
        passages=[text],
    )
    artifact = Artifact(
        locale="en",
        title="A market reading",
        slug="a-market-reading",
        body_markdown="The article body.",
        sources=[source],
        claims=[
            Claim(
                text="Condo prices in Tulum dropped by 48% from their 2023 high.",
                quote=quote,
                source_id="src_1",
            )
        ],
        editorial={"model": "opencode:deepseek-v4.1-flash", "writer": "llm"},
    )
    verify(artifact)
    return artifact


def test_judge_uses_its_1800_second_default(monkeypatch):
    calls: list[dict] = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return _Response(json.dumps({
            "verdicts": [
                {"id": "c1", "verdict": "entailed", "reason": "It says so."}
            ]
        }))

    monkeypatch.setattr(llm.httpx, "post", post)
    judge.judge_artifact(_judge_artifact(), providers=_providers("commandcode"))
    assert calls[0]["timeout"] == 1800.0


def test_policy_deadline_exceeds_one_model_call_across_the_chain():
    timeout = 1800.0
    expected = len(llm.DEFAULT_ORDER) * (
        llm.UNUSABLE_RETRIES_PER_PROVIDER * timeout
        + sum(llm._RETRY_BACKOFF_SECONDS)
    )
    assert llm.call_wall_seconds(timeout) == expected
    assert Policy().deadline_seconds >= llm.call_wall_seconds(timeout)


def test_a_timeout_across_the_whole_chain_is_not_retried_by_the_writer(monkeypatch):
    """Each provider gets its retry budget once; the writer does not repeat the chain."""
    seen: list[str] = []
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)

    def post(url, **kwargs):
        seen.append(url)
        raise httpx.ReadTimeout("timed out", request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", post)
    writer = OpenAIWriter(
        providers=_providers("opencode", "commandcode", "openrouter"),
        timeout=3,
    )
    with pytest.raises(WriterError, match="ReadTimeout"):
        writer._call("system", "user")

    assert len(seen) == 3 * llm.UNUSABLE_RETRIES_PER_PROVIDER


def test_orchestrator_deadline_is_floored_above_a_short_policy(
    store, orchestrator, monkeypatch
):
    from editorial import orchestrator as orchestrator_module
    from .conftest import make_brief, new_post

    # If the policy's 1 s deadline were used as-is, the post would fail at the
    # first guard; the effective deadline is floored at the call ceiling.
    ticks = iter([0.0] + [10.0] * 1000)
    monkeypatch.setattr(
        orchestrator_module.time, "monotonic", lambda: next(ticks)
    )
    brief = make_brief(
        policy={
            "approval": "none",
            "publish": False,
            "min_words": 20,
            "fact_check_rounds": 0,
            "on_unverified": "hold",
            "deadline_seconds": 1,
        }
    )
    created = new_post(store, brief)
    result = orchestrator.run(created.id)
    assert result.state != PostState.FAILED


def test_every_output_cap_leaves_room_for_reasoning_tokens():
    assert judge.JUDGE_MAX_TOKENS == 24000
    assert WRITER_MAX_TOKENS >= 24000
    assert TRANSLATOR_MAX_TOKENS >= 24000
    assert research.DISCOVERY_MAX_TOKENS >= 24000


def test_judge_payload_uses_the_24000_cap(monkeypatch):
    calls: list[dict] = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return _Response(json.dumps({
            "verdicts": [
                {"id": "c1", "verdict": "entailed", "reason": "It says so."}
            ]
        }))

    monkeypatch.setattr(llm.httpx, "post", post)
    judge.judge_artifact(_judge_artifact(), providers=_providers("commandcode"))
    assert calls[0]["json"]["max_tokens"] == 24000
