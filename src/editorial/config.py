"""Runtime configuration, read once and passed explicitly."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


def _bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


@dataclass
class Token:
    token: str
    tenant: str
    scopes: set[str] = field(default_factory=lambda: {"read", "write"})
    # Tenants this token may name in a brief. A host connection is scoped to
    # *which tenants* it may serve, not to extra powers: naming a tenant must
    # never also hand out publish or approve, which is what `admin` did.
    tenants: frozenset[str] = frozenset()
    # The identity an approval is recorded against. It defaults to the tenant,
    # because that is the only identity a configured token can prove; a caller
    # cannot write its own name into the approval body.
    actor: str = ""
    # The tenant gateway: the token proves the caller is the app, and a signed
    # tenant assertion in `X-Tenant-Assertion` proves which tenant the request
    # acts on. Read/write only; publish and approve are never granted here.
    requires_assertion: bool = False

    def may_name(self, tenant: str) -> bool:
        return tenant == self.tenant or "*" in self.tenants or tenant in self.tenants


@dataclass
class Settings:
    db_path: str = "var/editorial.db"
    host: str = "127.0.0.1"
    port: int = 8790
    artifact_dir: str = "var/artifacts"
    voice_dir: str = "voices"
    candidate_file: str = "var/candidates.json"
    # Instruction blocks an operator may override. Fleet-wide: one text for every
    # tenant. A file here replaces the code default; deleting it restores it.
    prompt_dir: str = "var/prompts"
    writer: str = "fake"
    research: str = "auto"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    # The evidence provider: one app-to-app connection for every tenant. There is
    # no per-tenant token and no enable flag; a host without it cannot draft a
    # brief that pins a manifest, and says so with `evidence_not_configured`.
    evidence_provider_url: str = ""
    evidence_provider_token: str = ""
    evidence_timeout_seconds: float = 30.0
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-v4-flash"
    # Per-provider timeout for every chat call. Speed does not matter and a slow
    # reasoning model may need many minutes; 30 minutes lets it finish.
    llm_timeout_seconds: int = 1800
    adapters: set[str] = field(default_factory=lambda: {"filesystem"})
    allow_anon: bool = False
    worker_poll_seconds: float = 1.0
    worker_lease_seconds: int = 300
    max_attempts: int = 2
    callback_timeout_seconds: int = 10
    tokens: dict[str, Token] = field(default_factory=dict)
    webhook_allowed_hosts: set[str] = field(default_factory=set)
    # The dashboard's public JWKS for tenant assertions. One URL for every
    # tenant; the keys are cached and refetched on an unknown `kid`.
    tenant_assertion_jwks_url: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        tokens: dict[str, Token] = {}
        raw = os.getenv("EDITORIAL_TOKENS", "").strip()
        if raw:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError("EDITORIAL_TOKENS must be a JSON object") from exc
            for token, value in parsed.items():
                if not isinstance(value, dict) or not value.get("tenant"):
                    raise ValueError("each EDITORIAL_TOKENS entry needs a tenant")
                named = value.get("tenants")
                if named is not None and not isinstance(named, list):
                    raise ValueError("an EDITORIAL_TOKENS entry's tenants must be a list")
                requires_assertion = value.get("requires_assertion", False)
                if not isinstance(requires_assertion, bool):
                    raise ValueError("an EDITORIAL_TOKENS entry's requires_assertion must be a boolean")
                tokens[token] = Token(
                    token=token,
                    tenant=str(value["tenant"]),
                    scopes=set(value.get("scopes") or ["read", "write"]),
                    tenants=frozenset(str(item) for item in named or []),
                    actor=str(value.get("actor") or ""),
                    requires_assertion=requires_assertion,
                )
        dev_token = os.getenv("EDITORIAL_DEV_TOKEN", "").strip()
        if dev_token:
            tokens.setdefault(
                dev_token,
                Token(
                    token=dev_token,
                    tenant=os.getenv("EDITORIAL_DEV_TENANT", "dev"),
                    scopes={"read", "write", "publish", "approve"},
                    tenants=frozenset({"*"}),
                    actor=os.getenv("EDITORIAL_DEV_TOKEN", ""),
                ),
            )
        adapters = {
            item.strip()
            for item in os.getenv("EDITORIAL_ADAPTERS", "filesystem").split(",")
            if item.strip()
        }
        allowed = {
            item.strip()
            for item in os.getenv("EDITORIAL_WEBHOOK_ALLOWED_HOSTS", "").split(",")
            if item.strip()
        }
        return cls(
            db_path=os.getenv("EDITORIAL_DB", "var/editorial.db"),
            host=os.getenv("EDITORIAL_HOST", "127.0.0.1"),
            port=_int("EDITORIAL_PORT", 8790),
            artifact_dir=os.getenv("EDITORIAL_ARTIFACT_DIR", "var/artifacts"),
            voice_dir=os.getenv("EDITORIAL_VOICE_DIR", "voices"),
            candidate_file=os.getenv("EDITORIAL_CANDIDATES", "var/candidates.json"),
            writer=os.getenv("EDITORIAL_WRITER", "fake"),
            research=os.getenv("EDITORIAL_RESEARCH", "auto"),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
            deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
            evidence_provider_url=os.getenv("EVIDENCE_PROVIDER_URL", "").strip(),
            evidence_provider_token=os.getenv("EVIDENCE_PROVIDER_TOKEN", "").strip(),
            evidence_timeout_seconds=_float("EVIDENCE_TIMEOUT_SECONDS", 30.0),
            llm_base_url=os.getenv("EDITORIAL_LLM_BASE_URL", "https://api.openai.com/v1"),
            llm_api_key=os.getenv("EDITORIAL_LLM_API_KEY", ""),
            llm_model=os.getenv("EDITORIAL_LLM_MODEL", "deepseek-v4-flash"),
            llm_timeout_seconds=_int("EDITORIAL_LLM_TIMEOUT_SECONDS", 1800),
            adapters=adapters,
            allow_anon=_bool("EDITORIAL_ALLOW_ANON"),
            worker_poll_seconds=_float("EDITORIAL_WORKER_POLL", 1.0),
            worker_lease_seconds=_int("EDITORIAL_WORKER_LEASE", 300),
            max_attempts=_int("EDITORIAL_MAX_ATTEMPTS", 2),
            callback_timeout_seconds=_int("EDITORIAL_CALLBACK_TIMEOUT", 10),
            tokens=tokens,
            webhook_allowed_hosts=allowed,
            tenant_assertion_jwks_url=os.getenv("TENANT_ASSERTION_JWKS_URL", "").strip(),
        )

    def ensure_dirs(self) -> None:
        for path in (self.db_path, self.artifact_dir, self.candidate_file):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.prompt_dir).mkdir(parents=True, exist_ok=True)

    def token(self, value: str) -> Token | None:
        return self.tokens.get(value)

    def scope_for(self, token: Token, action: str) -> bool:
        return action in token.scopes
