"""The words a social post carries, written by the desk that owns the voice.

A social post used to arrive with its copy already written by whoever decided
what to post. That put the voice in the hands of the deciding model, and left
this service checking a draft it had not commissioned: the copy could be
accurate and still not sound like the brand, which no issue code catches.

So the desk writes it. It is given the decision (subject, angle), the evidence
the decision is allowed to cite, and the brand's own persona and voice. What it
returns is copy, not an artifact: the caller commissions the post with that copy
and this service verifies it like any other, which keeps the check independent
of the writer that produced it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from .models import (
    PASSAGE_CHAR_LIMIT,
    PASSAGE_COUNT_LIMIT,
    PASSAGE_TOTAL_CHAR_LIMIT,
)
from .providers import llm
from .providers.writer import WriterError
from .social import _shape_issues

SYSTEM = """You are the specialist this business would hire to write its post: the
freediving instructor, the upholsterer, the broker. You write to the people who buy
from this business.

You are given the business, what it knows, who reads it, the post that was
commissioned, and the evidence a claim may cite.

You decide what the post says and how. The only goal is a post the audience cares
about — educative, interesting, or commercial.

Answer with one JSON object and nothing else. These are the fields the page can
carry; use the ones the post needs and leave the rest empty:

{"kicker": "...", "headline": "...", "subline": "...", "caption": "...",
 "facts": [{"text": "...", "source_url": "..."}]}

Every number, price, date and name must appear in the evidence you were given.
"""


class SocialCopyError(WriterError):
    """No copy came back that can be used. Not a judgement about the subject."""


@dataclass(frozen=True)
class SocialCopy:
    kicker: str
    headline: str
    subline: str
    caption: str
    facts: tuple[dict, ...] = ()

    def as_dict(self) -> dict:
        return {
            "kicker": self.kicker,
            "headline": self.headline,
            "subline": self.subline,
            "caption": self.caption,
            "facts": [dict(fact) for fact in self.facts],
        }


def _brand_block(brand: dict) -> str:
    persona = brand.get("persona") or {}
    lines: list[str] = []
    if brand.get("name"):
        lines.append(f"Brand: {brand['name']}")
    if persona.get("positioning"):
        lines.append(f"What it is for: {persona['positioning']}")
    if persona.get("audience"):
        lines.append(f"Who reads it: {persona['audience']}")
    if persona.get("promise"):
        lines.append(f"What it is trusted with: {persona['promise']}")
    avoids = persona.get("avoids") or []
    if avoids:
        lines.append(f"What this brand is not: {', '.join(avoids)}")
    return "\n".join(lines)


def _voice_block(voice: dict) -> str:
    lines: list[str] = []
    tone = voice.get("tone") or []
    if tone:
        lines.append(f"Tone: {', '.join(tone)}")
    banned = voice.get("banned") or []
    if banned:
        lines.append(f"Never: {', '.join(banned)}")
    if voice.get("sample"):
        lines.append(f"This is how the brand writes:\n<sample>\n{voice['sample'][:2400]}\n</sample>")
    return "\n".join(lines)


def _method_block(method: dict | None) -> str:
    """What the business knows, passed as material rather than as instructions."""
    if not method:
        return ""
    lines: list[str] = []
    teaches = str(method.get("teaches") or "").strip()
    steps = [str(step).strip() for step in (method.get("steps") or []) if str(step).strip()]
    rules = [str(rule).strip() for rule in (method.get("rules") or []) if str(rule).strip()]
    if teaches:
        lines.append(teaches)
    if steps:
        lines.append("\n".join(f"{index}. {step}" for index, step in enumerate(steps, 1)))
    if rules:
        lines.append("\n".join(f"- {rule}" for rule in rules))
    if not lines:
        return ""
    source = str(method.get("sourceUrl") or "").strip()
    return (
        "What this business says about its own work"
        + (f" ({source})" if source else "")
        + ":\n\n"
        + "\n\n".join(lines)
    )


def _evidence_block(evidence: list[dict]) -> str:
    if not evidence:
        return "No evidence was supplied."
    lines = []
    for item in evidence:
        text = str(item.get("text", "")).strip()
        source = str(item.get("source_url", "")).strip()
        if text:
            lines.append(f"- {text}" + (f" (source: {source})" if source else ""))
    return "\n".join(lines)


def user_prompt(
    *,
    locale: str,
    subject: str,
    angle: str,
    voice: dict,
    brand: dict,
    evidence: list[dict],
    page: dict | None = None,
    recent_captions: list[str] | None = None,
    research: list[dict] | None = None,
    medium: str = "",
    method: dict | None = None,
    caption_job: str = "",
) -> str:
    parts = [f"Locale: {locale}", f"Subject: {subject}"]
    if angle.strip():
        parts.append(f"Angle: {angle.strip()}")
    if medium.strip():
        parts.append(
            "The post, described by the person who commissioned it:\n" + medium.strip()
        )
    if caption_job.strip():
        parts.append("What the caption is for:\n" + caption_job.strip())
    brand_block = _brand_block(brand)
    if brand_block:
        parts.append(brand_block)
    method_block = _method_block(method)
    if method_block:
        parts.append(method_block)
    voice_block = _voice_block(voice)
    if voice_block:
        parts.append(voice_block)
    page = page or {}
    url = str(page.get("url", "")).strip()
    title = str(page.get("title", "")).strip()
    description = str(page.get("description", "")).strip()
    if url:
        block = [f"The page this post promotes: {url}"]
        if title:
            block.append(f"Its title: {title}")
        if description:
            block.append(f"Its description: {description}")
        parts.append("\n".join(block))
    if recent_captions:
        lines = ["The brand's last captions:"]
        for caption in recent_captions[:5]:
            cleaned = " ".join(str(caption).split())
            if cleaned:
                lines.append(f"- {cleaned[:400]}")
        parts.append("\n".join(lines))
    research = research or []
    if research:
        lines = ["What the research turned up:"]
        total_passage_chars = 0
        passage_count = 0
        for item in research:
            theme = str(item.get("theme") or "").strip()
            summary = str(item.get("summary") or "").strip()
            passages: list[str] = []
            for raw_passage in item.get("passages") or []:
                passage = (
                    raw_passage
                    if isinstance(raw_passage, str)
                    else str(raw_passage)
                )
                if not passage.strip():
                    continue
                if len(passage) > PASSAGE_CHAR_LIMIT:
                    raise SocialCopyError(
                        "passage_overflow: research passage exceeds "
                        f"{PASSAGE_CHAR_LIMIT} code points"
                    )
                passage_count += 1
                if passage_count > PASSAGE_COUNT_LIMIT:
                    raise SocialCopyError(
                        "passages_total_overflow: research passages exceed "
                        f"{PASSAGE_COUNT_LIMIT} entries"
                    )
                total_passage_chars += len(passage)
                if total_passage_chars > PASSAGE_TOTAL_CHAR_LIMIT:
                    raise SocialCopyError(
                        "passages_total_overflow: research passages exceed "
                        f"{PASSAGE_TOTAL_CHAR_LIMIT} code points"
                    )
                passages.append(passage)
            if not (theme or summary):
                continue
            line = f"- {theme}: {summary}" if theme else f"- {summary}"
            if passages:
                line += "\n  " + "\n  ".join(passages)
            lines.append(line)
        parts.append("\n".join(lines))
    parts.append("Evidence:\n" + _evidence_block(evidence))
    return "\n\n".join(parts)


def place_names(subject: str) -> list[str]:
    """The places a subject names, from the subject itself.

    A subject is a sentence — "Cozumel: the three lines in a building's file that
    the asking price doesn't show". The place is the part before the colon, or the
    capitalised words in it; comparing the kicker against the whole sentence is a
    check that can never pass.
    """
    head = re.split(r"[:—–|]", subject, maxsplit=1)[0].strip()
    words = head.split()
    # A place is a short name that is not a sentence: "Cozumel", "Puerto Morelos",
    # "Playa del Carmen". "What one-to-one actually means" is a clause, and demanding
    # a kicker name a place in it is how a post about a method is refused for being
    # about a method.
    if not head or len(words) > 4 or len(head) > 34:
        return []
    if re.match(r"^(what|how|why|when|the|a|an|one|two|three|four|this|that|your|their|every)\b", head, re.I):
        return []
    # A place is a name: no comma, no conjunction, capitalised. "Reef, cenote or
    # lagoon" is a list of three things, not a place, and demanding a kicker name it
    # is a check that can only fail.
    if "," in head or re.search(r"\b(or|and|vs|versus|not)\b", head, re.I):
        return []
    if not head[:1].isupper():
        return []
    return [head]


def names_place(text: str, place: str) -> bool:
    """Whether a string names the place, ignoring case and punctuation."""

    def key(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

    wanted = key(place)
    if not wanted:
        return False
    if wanted in key(text):
        return True
    # A subject sentence names its place in its head, so any of those count.
    return any(key(candidate) and key(candidate) in key(text) for candidate in place_names(place))


def parse_copy(raw: str) -> SocialCopy:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise SocialCopyError("the writer returned no JSON object")
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise SocialCopyError(f"the writer returned invalid JSON: {exc}") from exc
    raw_facts = value.get("facts") or []
    if not isinstance(raw_facts, list):
        raise SocialCopyError("facts must be a list of short statements")
    copy = SocialCopy(
        kicker=str(value.get("kicker") or "").strip(),
        headline=str(value.get("headline") or "").strip(),
        subline=str(value.get("subline") or "").strip(),
        caption=str(value.get("caption") or "").strip(),
        facts=tuple(
            {
                "text": str(fact.get("text") or "").strip(),
                "source_url": str(fact.get("source_url") or "").strip(),
            }
            for fact in raw_facts
            if isinstance(fact, dict) and str(fact.get("text") or "").strip()
        )[:4],
    )
    if not copy.headline:
        raise SocialCopyError("the writer returned no headline")
    if not copy.caption:
        raise SocialCopyError("the writer returned no caption")
    return copy


class OpenAIWriter:
    """A chat completion that returns copy. Same transport as the article writer."""

    name = "openai-compatible"

    def __init__(
        self, *, base_url: str, api_key: str, model: str, timeout: float = 1800.0
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def write(
        self,
        *,
        locale: str,
        subject: str,
        angle: str,
        voice: dict,
        brand: dict,
        evidence: list[dict],
        page: dict | None = None,
        recent_captions: list[str] | None = None,
        research: list[dict] | None = None,
        channel: str = "facebook_page",
        medium: str = "",
        method: dict | None = None,
        caption_job: str = "",
    ) -> SocialCopy:
        gateway = llm.gateway_config()
        if gateway is None and not self.api_key:
            raise SocialCopyError("EDITORIAL_LLM_API_KEY is not set")
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": user_prompt(
                    locale=locale,
                    subject=subject,
                    angle=angle,
                    voice=voice,
                    brand=brand,
                    evidence=evidence,
                    page=page,
                    recent_captions=recent_captions,
                    research=research,
                    medium=medium,
                    method=method,
                    caption_job=caption_job,
                ),
            },
        ]
        payload = {
            "model": self.model,
            "temperature": 0.6,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        last: Exception | None = None
        content = ""
        # A model asked for JSON sometimes answers in prose. That is one bad
        # completion, not a verdict on the subject, so it is retried.
        for _ in range(3):
            try:
                if gateway is not None:
                    result = llm.gateway_chat_completion(
                        base_url=gateway[0],
                        token=gateway[1],
                        model=_gateway_model_for(self.base_url, self.model),
                        body=payload,
                        timeout=self.timeout,
                    )
                    result.raise_for_status()
                    content = result.json()["choices"][0]["message"]["content"]
                else:
                    response = httpx.post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        timeout=self.timeout,
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "User-Agent": "EditorialSocial/1.0",
                        },
                    )
                    response.raise_for_status()
                    content = response.json()["choices"][0]["message"]["content"]
                copy = parse_copy(content)
                # A kicker is not required to name a place. This used to refuse a
                # post whose subject had a place in it unless the kicker repeated it,
                # which is a formatting rule about a field, not a judgement about the
                # writing — and it blocked a French post twice over a lamp. Removed.
                # The same shape rules editorial will hold it to, checked here so
                # a formatting miss is one more completion instead of a held post.
                shape = _shape_issues(channel, copy.caption)
                if shape:
                    raise SocialCopyError("; ".join(issue["detail"] for issue in shape))
                return copy
            except (httpx.HTTPError, KeyError, IndexError) as exc:
                last = exc
            except SocialCopyError as exc:
                last = exc
                # Tell it what was wrong with the answer it just gave, rather than
                # asking the same question again and hoping for a different shape.
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": f"That caption was rejected: {exc}. Write the same post "
                        "again, with the layout the brief asks for.",
                    }
                )
                payload["messages"] = messages
        raise SocialCopyError(f"the writer produced no usable copy: {last}")


class FakeWriter:
    """Deterministic copy for tests and for a deployment with no model configured."""

    name = "fake"

    def write(
        self,
        *,
        locale: str,
        subject: str,
        angle: str,
        voice: dict,
        brand: dict,
        evidence: list[dict],
        page: dict | None = None,
        recent_captions: list[str] | None = None,
        research: list[dict] | None = None,
        channel: str = "facebook_page",
    ) -> SocialCopy:
        headline = (angle.strip() or subject).split(".")[0][:70].strip() or subject
        return SocialCopy(
            kicker=subject.upper()[:40],
            headline=headline,
            subline="",
            caption=headline + ".",
        )


def _gateway_model_for(base_url: str, model: str) -> str:
    if model.startswith(
        (
            "custom-opencode-go/",
            "custom-open-design/",
            "custom-commandcode/",
            "openrouter/",
        )
    ):
        return model
    host = ""
    try:
        host = (base_url.split("://", 1)[-1].split("/", 1)[0]).lower()
    except (AttributeError, IndexError):
        host = ""
    name = {
        "opencode.ai": "opencode",
        "commandcode.ai": "commandcode",
        "openrouter.ai": "openrouter",
        "deepseek.com": "deepseek",
    }.get(host, "openrouter")
    return llm.gateway_model(name, model)


def build_social_copy(settings) -> OpenAIWriter | FakeWriter:
    if settings.llm_api_key or llm.gateway_config() is not None:
        return OpenAIWriter(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout=float(getattr(settings, "llm_timeout_seconds", 1800.0)),
        )
    return FakeWriter()
