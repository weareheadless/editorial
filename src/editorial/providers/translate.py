"""Translators. A translation is derived from an artifact, never researched.

The pipeline drafts from sources; a localisation drafts from the piece the parent
artifact already is. That is a different job with a different input, so it is a
different provider rather than a second author: it is given the English document
and returns the same document in one locale. It is never given the research, and
the sources on the Spanish artifact are the parent's, copied — a translator that
could fetch a page would be a second writer.

What it returns carries text only. References, structure and provenance are
carried by the caller from the parent, because "the Spanish says the same thing
with the same passages behind it" is a statement the translator is not allowed to
make about itself.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Protocol

from ..guides import guide_sections
from ..models import Artifact, Brief
from ..prompts import Prompts
from . import llm

# A full translated guide is as long as the parent article, and reasoning tokens
# count toward max_tokens; without a cap a metered provider reserves its entire
# context window and 402.
TRANSLATOR_MAX_TOKENS = 24000
# Per-provider timeout for a full translation; a slow reasoning model may run
# for many minutes, so give it 30 minutes to answer.
DEFAULT_TIMEOUT_SECONDS = 1800.0
# Same retry budget as the writer: a malformed translation is one bad answer,
# not a verdict on the parent.
TRANSLATION_ATTEMPTS = 3
# Injectable backoff for tests; unset falls back to llm's sleeper, then sleep.
_sleep: Callable[[float], None] | None = None
sleep: Callable[[float], None] | None = None


def _pause(seconds: float) -> None:
    if _sleep is not None:
        _sleep(seconds)
    elif sleep is not None:
        sleep(seconds)
    elif llm._sleep is not None:
        llm._sleep(seconds)
    elif llm.sleep is not None:
        llm.sleep(seconds)
    else:
        time.sleep(seconds)


class TranslationError(RuntimeError):
    """The parent cannot be translated, or the answer is not a translation."""


class Translator(Protocol):
    name: str

    def translate(
        self, *, parent: Artifact, brief: Brief, locale: str
    ) -> dict[str, Any]: ...


class LLMTranslator:
    """One model call, over the English document and nothing else."""

    name = "llm"

    def __init__(
        self,
        *,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        providers: list[llm.Provider] | None = None,
        prompts: Prompts | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.prompts = prompts or Prompts()
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._providers = providers
        self.last_model = model
        self.last_call: llm.CallInfo | None = None

    @property
    def providers(self) -> list[llm.Provider]:
        if self._providers is not None:
            return self._providers
        if self.api_key:
            self._providers = [
                llm.Provider(
                    name="configured",
                    base_url=self.base_url or "https://api.openai.com/v1",
                    api_key=self.api_key,
                    model=self.model,
                )
            ]
        else:
            self._providers = llm.chain()
        return self._providers

    def translate(
        self, *, parent: Artifact, brief: Brief, locale: str
    ) -> dict[str, Any]:
        sections = guide_sections(parent.document)
        if not sections:
            raise TranslationError(
                f"artifact {parent.content_hash or parent.id} is not a guide document"
            )
        if not self.providers:
            raise TranslationError(
                "no translator is configured: set EDITORIAL_LLM_API_KEY, or put "
                "provider keys in /SOCIAL/configs/llm.env"
            )
        payload = {
            "sections": [
                {
                    "heading": section.get("heading", ""),
                    "paragraphs": [
                        {"text": paragraph.get("text", "")}
                        for paragraph in section.get("paragraphs") or []
                    ],
                }
                for section in sections
            ],
            "claims": [{"text": claim.text} for claim in parent.claims],
        }
        # The two instruction blocks are named parts so a change is a version,
        # not a release; the payload below is derived and never editable.
        system = self.prompts.render("translator.system", locale=locale)
        user = (
            self.prompts.render("translator.user", locale=locale)
            + "\n\n"
            + _json(payload)
        )
        from .writer import WriterError, _json_object

        last: Exception | None = None
        for attempt in range(TRANSLATION_ATTEMPTS):
            try:
                data, provider = llm.chat(
                    system=system,
                    user=user,
                    payload={
                        "temperature": 0.2,
                        "max_tokens": TRANSLATOR_MAX_TOKENS,
                        "response_format": {"type": "json_object"},
                    },
                    timeout=self.timeout,
                    providers=self.providers,
                    validator=_json_object,
                )
                self.last_model = f"{provider.name}:{provider.model}"
                self.last_call = llm.last_call()
                content = data["choices"][0]["message"]["content"]
                answer = _json_object(str(content))
                answer["model"] = self.last_model
                return answer
            except llm.LLMUnavailable as exc:
                # A malformed completion from every account is one bad round
                # and may be retried; an exhausted chain or rejected request
                # (400) cannot change by re-asking, so it is raised at once.
                if exc.retryable and attempt < TRANSLATION_ATTEMPTS - 1:
                    last = TranslationError(str(exc))
                    _pause(2 * (attempt + 1))
                    continue
                raise TranslationError(str(exc)) from exc
            except (TranslationError, WriterError, ValueError, KeyError, IndexError, TypeError) as exc:
                last = exc
                if attempt < TRANSLATION_ATTEMPTS - 1:
                    _pause(2 * (attempt + 1))
        if isinstance(last, TranslationError):
            raise last
        if isinstance(last, WriterError):
            raise TranslationError(str(last)) from last
        if isinstance(last, (KeyError, IndexError, TypeError)):
            raise TranslationError("translator response has no message content") from last
        if isinstance(last, ValueError):
            raise TranslationError("translator returned a non-JSON response") from last
        raise TranslationError(f"translator request failed after retries: {last}") from last


class FakeTranslator:
    """A deterministic translation for tests: the same text, same figures.

    It exists so a fixture can prove the *relationship* — parent hash, role,
    parity — without a model. It does not pretend to write Spanish.
    """

    name = "fake"

    def translate(
        self, *, parent: Artifact, brief: Brief, locale: str
    ) -> dict[str, Any]:
        sections = guide_sections(parent.document)
        if not sections:
            raise TranslationError(
                f"artifact {parent.content_hash or parent.id} is not a guide document"
            )
        return {
            "title": parent.title,
            "dek": parent.dek,
            "slug": parent.slug,
            "excerpt": parent.excerpt,
            "sections": [
                {
                    "heading": section.get("heading", ""),
                    "paragraphs": [
                        {"text": paragraph.get("text", "")}
                        for paragraph in section.get("paragraphs") or []
                    ],
                }
                for section in sections
            ],
            "claims": [{"text": claim.text} for claim in parent.claims],
            "model": "fake",
        }


def build_translator(settings: Any) -> Translator:
    if settings.writer == "fake":
        return FakeTranslator()
    base_url = str(getattr(settings, "llm_base_url", "") or "")
    api_key = str(getattr(settings, "llm_api_key", "") or "").strip()
    model = str(getattr(settings, "llm_model", "") or "")
    # Same precedence as the writer: the shared ordered chain when configured,
    # the explicit key only as a standalone fallback when no shared key exists.
    return LLMTranslator(
        base_url=base_url,
        api_key="",
        model=model,
        timeout=float(getattr(settings, "llm_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)),
        providers=llm.resolve_providers(
            base_url=base_url,
            api_key=api_key,
            model=model,
        ),
        prompts=Prompts(getattr(settings, "prompt_dir", "") or None),
    )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
