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
overrides the order (for example `openrouter,commandcode`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import httpx

DEFAULT_KEYS_FILE = "/SOCIAL/configs/llm.env"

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
    api_key: str
    model: str


# Where each key is used, and which model that gateway answers to. The key is
# read from the host file; the base URL and model are properties of the gateway,
# so they belong in code rather than being copied into an env file three ways.
PROVIDERS: dict[str, tuple[str, str]] = {
    "commandcode": ("https://api.commandcode.ai/provider/v1", "deepseek/deepseek-v4.1-flash"),
    "openrouter": ("https://openrouter.ai/api/v1", "deepseek/deepseek-v4.1-flash"),
    "opencode": ("https://opencode.ai/inference/openai/v1", "deepseek-v4.1-flash"),
}
DEFAULT_ORDER = ("commandcode", "openrouter", "opencode")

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
_EXHAUSTED_STATUS = {401, 402, 403, 404, 429}


class LLMUnavailable(RuntimeError):
    """Every provider in the chain refused, and the reasons are all here."""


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
    host is a normal state, not a misconfiguration to fail on.
    """
    path = keys_file or os.getenv("LLM_KEYS_FILE", DEFAULT_KEYS_FILE)
    keys = _read_env(path)
    wanted = [item.strip().lower() for item in (order or os.getenv("LLM_CHAIN", "").split(",")) if item.strip()]
    if not wanted:
        wanted = list(DEFAULT_ORDER)
    providers: list[Provider] = []
    for name in wanted:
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
    timeout: float = 180.0,
    providers: list[Provider] | None = None,
) -> tuple[dict, Provider]:
    """One chat completion, from the first provider that can answer.

    Returns the parsed body *and* the provider that answered, so a caller can
    record which model wrote a piece rather than the one it meant to use. Raises
    `LLMUnavailable` carrying every provider's own reason, because "all three
    failed" is not a diagnosis.
    """
    candidates = providers if providers is not None else chain()
    if not candidates:
        raise LLMUnavailable(
            "no LLM provider is configured; put OPENCODE / COMMANDCODE / OPENROUTER "
            f"keys in {os.getenv('LLM_KEYS_FILE', DEFAULT_KEYS_FILE)}"
        )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    reasons: list[str] = []
    for provider in candidates:
        body = dict(payload or {})
        body["model"] = provider.model
        body["messages"] = messages
        try:
            response = httpx.post(
                f"{provider.base_url}/chat/completions",
                json=body,
                timeout=timeout,
                headers={
                    "Authorization": f"Bearer {provider.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": USER_AGENT,
                },
            )
        except httpx.HTTPError as exc:
            # A dropped connection is the provider's failure too: the next one
            # may well answer, and a weekly run should not lose the week to it.
            reasons.append(f"{provider.name}: {type(exc).__name__}: {exc}")
            continue
        if response.status_code == 200:
            try:
                data = response.json()
            except ValueError as exc:
                reasons.append(f"{provider.name}: unreadable JSON: {exc}")
                continue
            return data, provider
        text = response.text[:300]
        if not is_exhausted(response.status_code, text):
            # Not the account: the request is wrong at every provider, so
            # asking the next one only delays an honest error.
            raise LLMUnavailable(f"{provider.name} rejected the request ({response.status_code}): {text}")
        reasons.append(f"{provider.name}: {response.status_code} {text}")
    raise LLMUnavailable("every provider in the chain refused:\n  " + "\n  ".join(reasons))
