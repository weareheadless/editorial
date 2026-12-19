"""One model call, over a chain of providers that each hold their own key.

The keys live in one host file, `/SOCIAL/configs/llm.env`, because they are shell
configuration: every tenant, every purpose and every worker draws on the same
three accounts. Nothing here is per-tenant.

A weekly run used to die on a single exhausted balance. The 2026-11-30 article
failed with `402 Payment Required` from the one provider it was given, and the
same dead balance stopped the city guides and the newsletter in the same hour —
three subsystems, one cause, no failover anywhere. A key that has run out is not
an editorial outcome and it is not a reason to publish nothing; it is a reason to
ask the next account.

The chain is ordered and the model id travels with each entry, because the three
providers do not name the same model the same way. `LLM_CHAIN` in the environment
overrides the order (for example `openrouter,commandcode`); without it the shared
default is `opencode,commandcode,openrouter`, the order the platform's own
`llm.env` declares.
"""

from __future__ import annotations

import codecs
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping
from urllib.parse import urlsplit

import httpx

DEFAULT_KEYS_FILE = "/SOCIAL/configs/llm.env"
_LOGGER = logging.getLogger(__name__)

# A browser-shaped agent. Two of the three gateways sit behind Cloudflare and
# answer the library's default `python-httpx/…` with an opaque `403 error code:
# 1010` before the request ever reaches the provider, which reads exactly like a
# rejected key and made this look like an auth problem for an hour.
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    # Never in a repr: a dataclass is printed in debugging and in tracebacks.
    api_key: str = field(repr=False)
    model: str
    # True when base_url/api_key point at the AI Gateway rather than the provider.
    gateway: bool = False


# AI Gateway model names carry the provider prefix. BYOK keys live in the gateway,
# so the caller holds only the one gateway token. `open-design` is a custom
# provider configured in the gateway: it answers only through the gateway's
# OpenAI-compatible endpoint, never at a direct provider URL.
GATEWAY_MODEL_PREFIX = {
    "opencode": "custom-opencode-go",
    "open-design": "custom-open-design",
    "commandcode": "custom-commandcode",
    "openrouter": "openrouter",
    "deepseek": "deepseek",
}
GATEWAY_REQUEST_TIMEOUT_MS = 1800000


def gateway_config() -> tuple[str, str] | None:
    """The gateway base URL and token, or None when the direct path is in use.

    Presence of both switches transport; with either missing the old per-provider
    key path is unchanged so a rollout (or rollback) is just the env.
    """
    url = os.getenv("AI_GATEWAY_URL", "").strip().rstrip("/")
    token = os.getenv("AI_GATEWAY_TOKEN", "").strip()
    if url and token:
        return url, token
    return None


def gateway_model(name: str, model: str) -> str:
    prefix = GATEWAY_MODEL_PREFIX.get(name, name)
    return f"{prefix}/{model}"


def gateway_headers(token: str, *, session: bool = False) -> dict[str, str]:
    headers = {
        "cf-aig-authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        "cf-aig-collect-log": "false",
        "cf-aig-request-timeout": str(GATEWAY_REQUEST_TIMEOUT_MS),
    }
    if session:
        headers["x-opencode-session"] = f"editorial-{uuid.uuid4().hex}"
    return headers


class _GatewayResult:
    """The small part of an httpx.Response the chat loop consumes."""

    def __init__(self, status_code: int, text: str = "", data: dict | None = None):
        self.status_code = status_code
        self.text = text
        self._data = data

    def json(self):
        if self._data is None:
            raise ValueError("no JSON body")
        return self._data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "https://gateway.invalid")
            raise httpx.HTTPStatusError(
                f"{self.status_code} {self.text[:300]}",
                request=request,
                response=httpx.Response(self.status_code, request=request, text=self.text),
            )


class _MidStreamError(Exception):
    """The stream failed after a 200: retried like a 5xx, not treated as a reply."""


def _assemble_sse(
    chunks: Iterable[bytes | str],
    deadline: float,
    *,
    require_single_choice: bool = False,
) -> dict[str, Any]:
    """Collect an OpenAI-style SSE stream into one completion body.

    Chunks may split lines, events or UTF-8 code points anywhere; bytes are
    decoded incrementally and the buffer is cut at blank-line event boundaries.
    An error event, malformed event, or a stream that closes without a
    finish_reason/[DONE] raises _MidStreamError so the caller's retry path treats
    it exactly like a transient 5xx. ``require_single_choice`` is opt-in replay
    validation: every streamed choice event must carry exactly one choice with
    integer index 0.
    """
    content: list[str] = []
    finish_reason: str | None = None
    response_model: str | None = None
    usage: dict[str, Any] | None = None
    extra: dict[str, list[Any]] = {}
    done = False
    buffer = ""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def consume_event(event: str):
        nonlocal finish_reason, response_model, usage, done
        data_lines = []
        for line in event.split("\n"):
            if line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if not data_lines:
            return
        payload = "\n".join(part for part in data_lines if part)
        if payload == "[DONE]":
            done = True
            return
        try:
            obj = json.loads(payload)
        except ValueError as exc:
            raise _MidStreamError(f"unreadable stream event: {exc}") from exc
        if not isinstance(obj, dict):
            return
        if obj.get("error"):
            raise _MidStreamError(str(obj.get("error")))
        stream_model = obj.get("model")
        if isinstance(stream_model, str) and stream_model.strip():
            if response_model is not None and response_model != stream_model:
                raise _MidStreamError("stream model changed mid-response")
            response_model = stream_model
        if isinstance(obj.get("usage"), dict):
            usage = obj["usage"]
        choices = obj.get("choices")
        if not isinstance(choices, list):
            if require_single_choice and choices is not None:
                raise _MidStreamError("replay requires a valid choices list")
            return
        if not choices:
            return
        if require_single_choice:
            if len(choices) != 1:
                raise _MidStreamError("replay requires a single completion choice")
            first = choices[0]
            if not isinstance(first, dict):
                raise _MidStreamError("replay requires a valid completion choice")
            index = first.get("index")
            if type(index) is not int or index != 0:
                raise _MidStreamError("replay requires completion choice index 0")
        else:
            first = choices[0]
            if not isinstance(first, dict):
                return
        if first.get("finish_reason") is not None:
            finish_reason = first["finish_reason"]
        delta = first.get("delta")
        if isinstance(delta, dict):
            if isinstance(delta.get("content"), str):
                content.append(delta["content"])
            for key in ("server_tool_calls", "annotations", "tool_calls"):
                value = delta.get(key)
                if isinstance(value, list):
                    extra.setdefault(key, []).extend(value)
        message = first.get("message")
        if isinstance(message, dict):
            if isinstance(message.get("content"), str):
                content.append(message["content"])
            for key in ("server_tool_calls", "annotations", "tool_calls"):
                value = message.get(key)
                if isinstance(value, list):
                    extra.setdefault(key, []).extend(value)

    for raw in chunks:
        if time.monotonic() > deadline:
            raise httpx.ReadTimeout("gateway stream exceeded the read deadline")
        data = raw if isinstance(raw, bytes) else raw.encode("utf-8")
        piece = decoder.decode(data)
        buffer += piece.replace("\r\n", "\n").replace("\r", "\n")
        while "\n\n" in buffer:
            event, buffer = buffer.split("\n\n", 1)
            consume_event(event)
            if done:
                break
        if done:
            break
    if not done:
        buffer += decoder.decode(b"", final=True).replace("\r\n", "\n").replace("\r", "\n")
        while "\n\n" in buffer:
            event, buffer = buffer.split("\n\n", 1)
            consume_event(event)
            if done:
                break
    if not done and buffer.strip():
        consume_event(buffer)
    if not done and finish_reason is None:
        raise _MidStreamError("stream ended before completion")
    message: dict[str, Any] = {"role": "assistant", "content": "".join(content)}
    for key, values in extra.items():
        message[key] = values
    data: dict[str, Any] = {
        "choices": [{"message": message, "finish_reason": finish_reason}],
    }
    if response_model is not None:
        data["model"] = response_model
    if usage is not None:
        data["usage"] = usage
    return data


def gateway_chat_completion(
    *,
    base_url: str,
    token: str,
    model: str,
    body: dict[str, Any],
    timeout: float,
    session: bool = False,
    stream: Callable[..., Any] | None = None,
    require_single_choice: bool = False,
    include_usage: bool = False,
) -> _GatewayResult:
    """One streaming chat call through the AI Gateway, assembled to one body.

    ``stream`` is an explicit dependency (default ``httpx.stream``) so a host
    or isolated replay can inject its transport without ambient HTTP settings.
    ``require_single_choice`` opts into replay's strict choice/index stream
    validation; the default keeps normal service compatibility.
    ``include_usage`` opts into the replay-only ``stream_options.include_usage``
    wire field; normal callers keep their existing request body unchanged.
    """
    if stream is not None and not callable(stream):
        raise TypeError("gateway stream dependency must be callable")
    stream_fn = stream if stream is not None else httpx.stream
    deadline = time.monotonic() + timeout
    payload = dict(body)
    payload["model"] = model
    payload["stream"] = True
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    headers = gateway_headers(token, session=session)
    url = f"{base_url.rstrip('/')}/compat/chat/completions"
    try:
        with stream_fn(
            "POST", url, json=payload, timeout=timeout, headers=headers
        ) as response:
            if response.status_code != 200:
                raw = response.read()
                text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
                return _GatewayResult(response.status_code, text[:4000])
            data = _assemble_sse(
                response.iter_bytes(),
                deadline,
                require_single_choice=require_single_choice,
            )
            return _GatewayResult(200, "", data)
    except _MidStreamError as exc:
        return _GatewayResult(502, f"stream error: {exc}")


# Where each key is used, and which model that gateway answers to. The key is
# read from the host file; the base URL and model are properties of the gateway,
# so they belong in code rather than being copied into an env file three ways.
PROVIDERS: dict[str, tuple[str, str]] = {
    # opencode-go is the gateway's own provider id; the OpenAI-compatible
    # endpoint is under /inference/go, which is the account the platform uses.
    "opencode": ("https://opencode.ai/inference/go/openai/v1", "deepseek-v4.1-flash"),
    "commandcode": ("https://api.commandcode.ai/provider/v1", "deepseek/deepseek-v4.1-flash"),
    "openrouter": ("https://openrouter.ai/api/v1", "deepseek/deepseek-v4.1-flash"),
    # open-design is a custom provider that exists only in the AI Gateway: the
    # gateway holds its URL and key, so there is no direct base to fall back to.
    # Without the gateway it is skipped like a provider with no host key.
    "open-design": ("", "deepseek-v4.1-flash"),
}
DEFAULT_ORDER = ("opencode", "commandcode", "openrouter")
# A provider that answers 402/429 is out of credits or quota for this process
# window; remember it so later calls do not pay the failed round trip again.
EXHAUSTED_COOLDOWN_SECONDS = 15 * 60
# Keyed by the provider the caller configured, never by a credential value.
_EXHAUSTED: dict[tuple[str, str, str, bool], tuple[float, int]] = {}
_EXHAUSTED_LOCK = threading.Lock()


def _provider_key(provider: Provider) -> tuple[str, str, str, bool]:
    return (provider.name, provider.base_url, provider.model, provider.gateway)


def reset_exhausted_providers() -> None:
    """Forget every remembered 402/429 provider (for tests and explicit resets)."""
    with _EXHAUSTED_LOCK:
        _EXHAUSTED.clear()


def _exhausted_status(provider: Provider) -> tuple[int, float] | None:
    """(status, seconds remaining) when this provider is still in its cooldown."""
    key = _provider_key(provider)
    now = time.monotonic()
    with _EXHAUSTED_LOCK:
        entry = _EXHAUSTED.get(key)
        if entry is None:
            return None
        until, status = entry
        if now >= until:
            del _EXHAUSTED[key]
            return None
        return status, max(1.0, until - now)


def _mark_exhausted(provider: Provider, status: int) -> None:
    key = _provider_key(provider)
    now = time.monotonic()
    with _EXHAUSTED_LOCK:
        previous = _EXHAUSTED.get(key)
        _EXHAUSTED[key] = (now + EXHAUSTED_COOLDOWN_SECONDS, status)
    if previous is None or previous[0] <= now:
        # Once per cooldown window, without the response body or any credential.
        _LOGGER.warning(
            "llm provider %s is exhausted (HTTP %s); skipping it for %s seconds",
            provider.name,
            status,
            EXHAUSTED_COOLDOWN_SECONDS,
        )


# Every chat call gets this long to answer per provider unless the caller
# overrides it; slow reasoning models can take many minutes.
DEFAULT_TIMEOUT_SECONDS = 1800.0
# A provider that returns an unusable answer or a transient transport failure is
# asked the same question again before the chain gives up on it: one bad reply
# from the only account with balance should not decide the post.
UNUSABLE_RETRIES_PER_PROVIDER = 3
_RETRY_BACKOFF_SECONDS = (2.0, 5.0)
# Tests replace this (or pass `sleep=` to chat, or replace time.sleep) so
# backoff does not wait.
_sleep: Callable[[float], None] | None = None
sleep: Callable[[float], None] | None = None


def _pause(seconds: float, sleep_fn: Callable[[float], None] | None = None) -> None:
    if sleep_fn is not None:
        sleep_fn(seconds)
    elif _sleep is not None:
        _sleep(seconds)
    elif sleep is not None:
        sleep(seconds)
    else:
        time.sleep(seconds)


def _retry_wait(attempt: int) -> float:
    """Backoff after failed attempt ``attempt`` (1-based), before the next."""
    index = min(max(attempt - 1, 0), len(_RETRY_BACKOFF_SECONDS) - 1)
    return _RETRY_BACKOFF_SECONDS[index]


def call_wall_seconds(timeout: float) -> float:
    """Worst-case wall time of one chat() call across the default provider chain.

    Each provider may be asked up to ``UNUSABLE_RETRIES_PER_PROVIDER`` times
    (timeouts are retried on the same account) with the backoff between those
    attempts, before the chain moves to the next provider. The count follows
    ``DEFAULT_ORDER``: a gateway-only route selected explicitly by a host (for
    example ``open-design``) is not part of the default chain and does not
    lengthen the default bound.
    """
    per_provider = (
        UNUSABLE_RETRIES_PER_PROVIDER * max(0.1, float(timeout))
        + sum(_RETRY_BACKOFF_SECONDS)
    )
    return max(1, len(DEFAULT_ORDER)) * per_provider

# The failures that mean *this account cannot answer*, rather than *this request
# is wrong*. Only these move to the next provider: a malformed prompt or an
# unsupported parameter returns 400 from every account in turn, and retrying it
# three times would turn one honest error into three.
_EXHAUSTED_HINTS = (
    "insufficient balance",
    "insufficient_quota",
    "out of credits",
    "quota",
    "free usage limit",
    "rate limit",
    "rate_limit",
    "too many requests",
    "credit",
    "billing",
    "model_not_in_plan",
    "model is unavailable",
    "does not exist",
    "unauthorized",
    "invalid api key",
)
_EXHAUSTED_STATUS = {401, 402, 403, 404, 408, 425, 429}


class LLMUnavailable(RuntimeError):
    """Every provider in the chain refused, and the reasons are all here."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        skipped: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        # True when at least one account answered with an unusable completion
        # and no account rejected the request itself; exhausted accounts do not
        # block a retry. A caller may retry such a response; an exhausted-only
        # chain or a 400 is final.
        self.retryable = retryable
        self.skipped = list(skipped or [])


def select_gateway_provider(
    *,
    available: Callable[[str], bool] | Iterable[str] | Mapping[str, bool],
    gateway_url: str,
    gateway_token: str,
) -> Provider:
    """First explicitly available route in the fixed gateway chain.

    The default route order is always OpenCode -> CommandCode -> OpenRouter and
    model names come from the static provider table. A route the caller names
    and the table knows (a gateway-only custom provider such as ``open-design``)
    is tried after that fixed order when none of the defaults is available. This
    reads no ambient gateway, chain, key-file or model-override environment, so
    a replay host supplies every credential and availability decision
    explicitly.
    """
    if not isinstance(gateway_url, str) or not isinstance(gateway_token, str):
        raise ValueError("gateway_url_invalid")
    token = gateway_token.strip()
    if not token:
        raise ValueError("gateway_credentials_invalid")
    try:
        parts = urlsplit(gateway_url)
    except ValueError:
        raise ValueError("gateway_url_invalid") from None
    match = re.fullmatch(
        r"/v1/([A-Za-z0-9][A-Za-z0-9_-]{0,63})/weareheadless", parts.path
    )
    canonical = (
        f"https://gateway.ai.cloudflare.com/v1/{match.group(1)}/weareheadless"
        if match is not None
        else ""
    )
    if (
        parts.scheme != "https"
        or parts.netloc != "gateway.ai.cloudflare.com"
        or parts.query
        or parts.fragment
        or parts.username is not None
        or parts.password is not None
        or not canonical
        or gateway_url != canonical
    ):
        raise ValueError("gateway_url_invalid")
    base = canonical
    extra_routes: list[str] = []
    if callable(available):

        def is_available(name: str) -> bool:
            return bool(available(name))

    elif isinstance(available, Mapping):

        def is_available(name: str) -> bool:
            return available.get(name) is True

        extra_routes = [name for name in available if isinstance(name, str)]
    elif isinstance(available, str):
        route = available.strip()

        def is_available(name: str) -> bool:
            return name == route

        extra_routes = [route] if route else []
    else:
        try:
            names = list(available)
        except TypeError as exc:
            raise ValueError(
                "available must be route names, a mapping of booleans or a predicate"
            ) from exc

        def is_available(name: str) -> bool:
            return name in names

        extra_routes = [name for name in names if isinstance(name, str)]
    # The default chain keeps its fixed priority; a route the caller names and
    # the table knows (gateway-only providers such as open-design) follows it.
    ordered = list(DEFAULT_ORDER)
    for name in extra_routes:
        if name not in ordered:
            ordered.append(name)
    for name in ordered:
        if name not in PROVIDERS or not is_available(name):
            continue
        _, model = PROVIDERS[name]
        return Provider(
            name=name,
            base_url=base,
            api_key=token,
            model=model,
            gateway=True,
        )
    raise LLMUnavailable("gateway_route_unavailable")


@dataclass(frozen=True)
class CallInfo:
    """What one successful `chat()` call cost and which providers it skipped."""

    provider: str
    model: str
    elapsed_ms: int
    skipped: list[dict[str, Any]] = field(default_factory=list)


_LAST_CALL: ContextVar[CallInfo | None] = ContextVar(
    "editorial_llm_last_call", default=None
)
_OBSERVER: ContextVar[Callable[[CallInfo], None] | None] = ContextVar(
    "editorial_llm_observer", default=None
)


def last_call() -> CallInfo | None:
    """The metadata of the most recent successful `chat()` in this context."""
    return _LAST_CALL.get()


@contextmanager
def observe(callback: Callable[[CallInfo], None]) -> Iterator[None]:
    """Observe successful `chat()` calls made inside this context."""
    token = _OBSERVER.set(callback)
    try:
        yield
    finally:
        _OBSERVER.reset(token)


def _elapsed_ms(started: float) -> int:
    return max(0, int(round((time.perf_counter() - started) * 1000)))


def _skipped(
    provider: Provider,
    *,
    kind: str,
    elapsed_ms: int,
    detail: str,
    secrets: Iterable[str],
    status: int | None = None,
    attempt: int | None = None,
    completion_tokens: int | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": provider.name,
        "kind": kind,
        "elapsed_ms": elapsed_ms,
        "detail": _redact(detail, secrets)[:200],
    }
    if status is not None:
        entry["status"] = status
    if attempt is not None:
        entry["attempt"] = attempt
    if completion_tokens is not None:
        entry["completion_tokens"] = completion_tokens
    return entry


def _read_env(path: str) -> dict[str, str]:
    """The key file, parsed once.

    Values are unquoted: a quoted secret sent verbatim in an `Authorization`
    header is rejected as a bad key, which is the failure that cost an hour on
    this box before.
    """
    values: dict[str, str] = {}
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError:
        return values
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def _model_override(name: str) -> str:
    return os.getenv(f"LLM_{name.upper()}_MODEL", "").strip()


def _base_override(name: str) -> str:
    return os.getenv(f"LLM_{name.upper()}_BASE_URL", "").strip().rstrip("/")


def chain(*, keys_file: str | None = None, order: Iterable[str] | None = None) -> list[Provider]:
    """The providers this host can actually try, in the order it should try them.

    A provider with no key in the file is skipped rather than carried as a
    certainty of failure: the file is shared, and one account missing from one
    host is a normal state, not a misconfiguration to fail on. When the AI
    Gateway env is present the gateway token is the only credential, so every
    provider in the order is available without a key in the host file.
    """
    path = keys_file or os.getenv("LLM_KEYS_FILE", DEFAULT_KEYS_FILE)
    keys = _read_env(path)
    gateway = gateway_config()
    wanted = [item.strip().lower() for item in (order or os.getenv("LLM_CHAIN", "").split(",")) if item.strip()]
    if not wanted:
        wanted = list(DEFAULT_ORDER)
    providers: list[Provider] = []
    for name in wanted:
        if gateway is not None:
            if name not in PROVIDERS:
                continue
            _base, default_model = PROVIDERS[name]
            model = _model_override(name) or default_model
            if not model:
                continue
            base, token = gateway
            providers.append(
                Provider(
                    name=name,
                    base_url=base,
                    api_key=token,
                    model=model,
                    gateway=True,
                )
            )
            continue
        key = keys.get(name.upper(), "").strip()
        if not key:
            continue
        base, model = PROVIDERS.get(name, ("", ""))
        base = _base_override(name) or base
        model = _model_override(name) or model
        if not base or not model:
            continue
        providers.append(Provider(name=name, base_url=base, api_key=key, model=model))
    return providers


def resolve_providers(
    *,
    base_url: str = "",
    api_key: str = "",
    model: str = "",
) -> list[Provider]:
    """The accounts a configured writer or translator should try.

    Shared host keys win whenever they are configured, even if a stale
    `EDITORIAL_LLM_API_KEY` is still present in the service environment: the
    file is the fleet's chain order. The explicit key is a standalone fallback
    used only when no shared key is configured (for example an isolated test
    or a host with no shared file).
    """
    shared = chain()
    if shared:
        return shared
    key = str(api_key or "").strip()
    if not key:
        return []
    return [
        Provider(
            name="configured",
            base_url=(str(base_url or "").strip().rstrip("/") or "https://api.openai.com/v1"),
            api_key=key,
            model=str(model or "").strip() or "deepseek-v4-flash",
        )
    ]


# A reasoning model's reasoning tokens count toward max_tokens. An answer cut off
# by the cap has finish_reason "length" and no content; the retry doubles the cap
# up to this ceiling instead of repeating the same doomed request.
MAX_TOKENS_CEILING = 65536


def _finish_reason(data: object) -> str | None:
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    reason = first.get("finish_reason")
    return reason if isinstance(reason, str) else None


def _completion_tokens(data: object) -> int | None:
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None
    tokens = usage.get("completion_tokens")
    return tokens if isinstance(tokens, int) and not isinstance(tokens, bool) else None


def _message_content(data: object) -> str | None:
    """The assistant text of a successful response, or None if it is unusable."""
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    return content


def _redact(text: str, secrets: Iterable[str]) -> str:
    """Remove provider keys from anything that may reach a log or an error."""
    cleaned = text
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[key]")
    return cleaned


def is_exhausted(status: int, body: str) -> bool:
    """Is this the provider's account problem, or is the request itself wrong?"""
    text = (body or "").casefold()
    if any(hint in text for hint in _EXHAUSTED_HINTS):
        return True
    return status in _EXHAUSTED_STATUS or 500 <= status <= 599


def chat(
    *,
    system: str,
    user: str,
    payload: dict | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    providers: list[Provider] | None = None,
    validator: Callable[[str], object] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> tuple[dict, Provider]:
    """One chat completion, from the first provider that can answer.

    Returns the parsed body *and* the provider that answered, so a caller can
    record which model wrote a piece rather than the one it meant to use. Raises
    `LLMUnavailable` carrying every provider's own reason, because "all three
    failed" is not a diagnosis. Provider keys are redacted from every reason.

    An unusable answer (invalid JSON, missing choices, empty content, or content
    the caller's validator rejects) and a transient transport failure (timeout,
    connection error, HTTP 408 or 5xx) are retried on the same provider up to
    `UNUSABLE_RETRIES_PER_PROVIDER` total attempts with a short backoff before
    moving to the next account. An exhausted account (402/429 quota) moves on
    immediately. A real request error (400 and friends) is raised at once: it
    would fail on every account.
    """
    candidates = providers if providers is not None else chain()
    if not candidates:
        raise LLMUnavailable(
            "no LLM provider is configured; put OPENCODE / COMMANDCODE / OPENROUTER "
            f"keys in {os.getenv('LLM_KEYS_FILE', DEFAULT_KEYS_FILE)}"
        )
    secrets = [provider.api_key for provider in candidates if provider.api_key]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    _LAST_CALL.set(None)
    reasons: list[str] = []
    skipped: list[dict[str, Any]] = []
    invalid_responses = 0
    for provider in candidates:
        cooldown = _exhausted_status(provider)
        if cooldown is not None:
            status, remaining = cooldown
            detail = (
                f"skipped: provider answered {status} earlier; "
                f"marked exhausted for {int(round(remaining))}s more"
            )
            skipped.append(
                _skipped(
                    provider,
                    kind="exhausted",
                    elapsed_ms=0,
                    detail=detail,
                    secrets=secrets,
                    status=status,
                )
            )
            reasons.append(f"{provider.name}: {detail}")
            continue
        has_max_tokens = "max_tokens" in (payload or {})
        max_tokens = payload.get("max_tokens") if payload else None
        for attempt in range(1, UNUSABLE_RETRIES_PER_PROVIDER + 1):
            started = time.perf_counter()
            body = dict(payload or {})
            if has_max_tokens and max_tokens is not None:
                body["max_tokens"] = max_tokens
            if provider.gateway:
                body["model"] = gateway_model(provider.name, provider.model)
            else:
                body["model"] = provider.model
            body["messages"] = messages
            if provider.gateway:
                try:
                    response = gateway_chat_completion(
                        base_url=provider.base_url,
                        token=provider.api_key,
                        model=body["model"],
                        body=body,
                        timeout=timeout,
                        session=provider.name == "opencode",
                    )
                except httpx.HTTPError as exc:
                    kind = "timeout" if isinstance(exc, httpx.TimeoutException) else "connection"
                    detail = f"{type(exc).__name__}: {exc}"
                    skipped.append(
                        _skipped(
                            provider,
                            kind=kind,
                            elapsed_ms=_elapsed_ms(started),
                            detail=detail,
                            secrets=secrets,
                            attempt=attempt,
                        )
                    )
                    reasons.append(f"{provider.name}: {detail}")
                    if attempt < UNUSABLE_RETRIES_PER_PROVIDER:
                        _pause(_retry_wait(attempt), sleep)
                        continue
                    break
            else:
                headers = {
                    "Authorization": f"Bearer {provider.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": USER_AGENT,
                }
                if provider.name == "opencode":
                    # The opencode-go gateway requires a session id; it carries no
                    # credential, only a per-request trace identity.
                    headers["x-opencode-session"] = f"editorial-{uuid.uuid4().hex}"
                try:
                    response = httpx.post(
                        f"{provider.base_url}/chat/completions",
                        json=body,
                        timeout=timeout,
                        headers=headers,
                    )
                except httpx.HTTPError as exc:
                    # A dropped connection is the provider's failure too: the next
                    # attempt or the next account may well answer, and a weekly run
                    # should not lose the week to it.
                    kind = "timeout" if isinstance(exc, httpx.TimeoutException) else "connection"
                    detail = f"{type(exc).__name__}: {exc}"
                    skipped.append(
                        _skipped(
                            provider,
                            kind=kind,
                            elapsed_ms=_elapsed_ms(started),
                            detail=detail,
                            secrets=secrets,
                            attempt=attempt,
                        )
                    )
                    reasons.append(f"{provider.name}: {detail}")
                    if attempt < UNUSABLE_RETRIES_PER_PROVIDER:
                        _pause(_retry_wait(attempt), sleep)
                        continue
                    break

            if response.status_code == 200:
                try:
                    data = response.json()
                except ValueError as exc:
                    invalid_responses += 1
                    detail = f"unreadable JSON: {exc}"
                    skipped.append(
                        _skipped(
                            provider,
                            kind="unreadable",
                            elapsed_ms=_elapsed_ms(started),
                            detail=detail,
                            secrets=secrets,
                            attempt=attempt,
                        )
                    )
                    reasons.append(f"{provider.name}: {detail}")
                    if attempt < UNUSABLE_RETRIES_PER_PROVIDER:
                        _pause(_retry_wait(attempt), sleep)
                        continue
                    break
                content = _message_content(data)
                if content is None:
                    invalid_responses += 1
                    tokens = _completion_tokens(data)
                    if _finish_reason(data) == "length":
                        kind = "truncated"
                        detail = "truncated response: finish_reason=length with no content"
                        if tokens is not None:
                            detail += f" (completion_tokens={tokens})"
                        if has_max_tokens and isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
                            max_tokens = min(max_tokens * 2, MAX_TOKENS_CEILING)
                    else:
                        kind = "empty"
                        detail = "empty or malformed response"
                    skipped.append(
                        _skipped(
                            provider,
                            kind=kind,
                            elapsed_ms=_elapsed_ms(started),
                            detail=detail,
                            secrets=secrets,
                            attempt=attempt,
                            completion_tokens=tokens if kind == "truncated" else None,
                        )
                    )
                    reasons.append(f"{provider.name}: {detail}")
                    if attempt < UNUSABLE_RETRIES_PER_PROVIDER:
                        _pause(_retry_wait(attempt), sleep)
                        continue
                    break
                if validator is not None:
                    try:
                        validator(content)
                    except Exception as exc:  # noqa: BLE001 - any unusable answer retries
                        invalid_responses += 1
                        detail = f"unusable completion: {type(exc).__name__}: {exc}"
                        skipped.append(
                            _skipped(
                                provider,
                                kind="unusable",
                                elapsed_ms=_elapsed_ms(started),
                                detail=detail,
                                secrets=secrets,
                                attempt=attempt,
                            )
                        )
                        reasons.append(f"{provider.name}: {detail}")
                        if attempt < UNUSABLE_RETRIES_PER_PROVIDER:
                            _pause(_retry_wait(attempt), sleep)
                            continue
                        break
                info = CallInfo(
                    provider=provider.name,
                    model=provider.model,
                    elapsed_ms=_elapsed_ms(started),
                    skipped=list(skipped),
                )
                _LAST_CALL.set(info)
                observer = _OBSERVER.get()
                if observer is not None:
                    observer(info)
                return data, provider

            text = _redact(response.text or "", secrets)[:300]
            status = response.status_code
            if status == 408 or 500 <= status <= 599:
                detail = f"{status} {text}"
                skipped.append(
                    _skipped(
                        provider,
                        kind="transient",
                        elapsed_ms=_elapsed_ms(started),
                        detail=detail,
                        secrets=secrets,
                        status=status,
                        attempt=attempt,
                    )
                )
                reasons.append(f"{provider.name}: {detail}")
                if attempt < UNUSABLE_RETRIES_PER_PROVIDER:
                    _pause(_retry_wait(attempt), sleep)
                    continue
                break
            if not is_exhausted(status, text):
                # Not the account: the request is wrong at every provider, so
                # asking the next one only delays an honest error.
                detail = f"{status} {text}"
                skipped.append(
                    _skipped(
                        provider,
                        kind="rejected",
                        elapsed_ms=_elapsed_ms(started),
                        detail=detail,
                        secrets=secrets,
                        status=status,
                        attempt=attempt,
                    )
                )
                raise LLMUnavailable(
                    _redact(
                        f"{provider.name} rejected the request ({status}): {text}",
                        secrets,
                    ),
                    skipped=skipped,
                )
            skipped.append(
                _skipped(
                    provider,
                    kind="exhausted",
                    elapsed_ms=_elapsed_ms(started),
                    detail=f"{status} {text}",
                    secrets=secrets,
                    status=status,
                    attempt=attempt,
                )
            )
            if status in (402, 429):
                _mark_exhausted(provider, status)
            reasons.append(f"{provider.name}: {status} {text}")
            # The account cannot answer this request; do not ask it again.
            break
    message = _redact("every provider in the chain refused:\n  " + "\n  ".join(reasons), secrets)
    raise LLMUnavailable(
        message,
        retryable=invalid_responses > 0,
        skipped=skipped,
    )
