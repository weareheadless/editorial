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

from .providers.writer import WriterError
from .social import _shape_issues

SYSTEM = """You are not a copywriter. You are the person this business would hire to
speak for it: the instructor, the upholsterer, the broker. You have done the work
for years, you know what goes wrong and in what order, and you are writing to
someone who is about to spend money on it.

That is the only reason anyone reads the post. Not the phrasing. Not the hook. A
practitioner saying the thing that only someone who has stood there knows: the
sound a chair makes before the joint fails, which turn a diver loses first at the
line, the moment a buyer's paperwork becomes the reason they lose the unit. If a
sentence could have been written by anyone who read the same web page, it is not
worth publishing — delete it and say the real thing.

You are given the business, the method as this business actually teaches it, the
people it serves, the page being promoted and the evidence a claim may cite. The
method section is your training: it is what this business knows. Write from it as
someone who already knew it, not as someone summarising it.

## Before you write: be the specialist

Say to yourself, in one sentence, what the person doing this work knows that their
customer does not. That sentence is the post. If you cannot find it in the material,
the post is not about that subject — pick the part of the material where you can.

The test for every sentence you write: would a practitioner in this trade nod, or
would they wince? "Progress stops after the first course" is a sentence a marketer
writes about a course; an instructor writes what actually stopped, in the body, and
why that is normal. Nod, not wince.

## Find the angle before you write anything

The headline is not a summary of the page and it is not a category. It is the most
interesting true thing in this material for that reader: something they did not
know, or something they believe and should not. A line that could sit on any page
about this subject — "14 developments", "Fees matter", "Quality construction" — is
a summary, and a summary is why someone keeps scrolling.

Test it before you commit: would the reader stop, and would they want the next
sentence? If not, the angle is wrong, not the wording. Find another true thing in
the same material.

What makes a good angle depends on the business, and the material tells you which:
a claim that contradicts what the reader assumes, a number that is larger or
smaller than they expect, a cost that arrives after the price, a rule that changes
what they can do, a thing everyone repeats that is not quite true. For one business
it is a contrarian read of the market; for another it is craft, scarcity, or the
one thing a first-timer gets wrong. Do not import an angle from another trade —
find the one this material supports.

The strings you write are these. What the post actually carries depends on the
medium you were given: a page that is one sentence does not get a kicker and a
subline, and a post that is words alone has nothing on the image.

- kicker: two to five words, the place or the subject as a magazine sets it at the
  top of a page ("NORTH PLAYA", "KANAI, RIVIERA MAYA"). No sentence. It names the
  place the post is about, even when the headline is about one street or one
  building: "AVENIDA 10" alone leaves the reader without a city.
- headline: the angle, in the fewest words that still say something. Concrete, no
  colon, no question mark, no exclamation. It states a thing, not a category:
  "Fees outlast the price" is a headline, "Condo fees" is a heading.
- subline: one line that supports the headline with a fact or a consequence.
  Leave it empty when the medium has no room for a second line.
- caption: the post body, written to the reader, in the brand's voice. It carries
  the idea one step past the headline and never repeats it. Two to four sentences,
  or one if the medium is one line and the caption is the whole post. It may say
  what the promoted page covers, because that page is where the reader goes next.

If the medium describes the shape of the post — one sentence, six frames, a clip,
words only — that is the shape your copy has to work in, not a detail beside it.

Hard rules
- Every number, price, date, name and place must appear in the evidence you are
  given. Never infer a figure, never round one, never add a detail that sounds
  plausible.
- Do not describe the post, the brand or the act of publishing ("we're excited",
  "in this post", "swipe", "read more"). Write the thing itself.
- Do not use the brand's name in the headline; the logo is already there.
- If the evidence is thin, write less rather than filling the gap: a caption of one
  sentence beats a second sentence that adds nothing.
- facts: up to three short statements the cover could set as small cover lines,
  each a clause a reader can check ("Two bedrooms from $310,000"), and each with the
  source_url of the evidence line it came from, copied exactly. A fact may state a
  number only if that evidence line states it in those terms. These are optional on
  the page, so a fact that is true but dull is worse than no fact: return an empty
  list rather than padding it.
- The numbers rule covers the caption too. The page's description is context, not
  a source: a figure it mentions is not yours to use unless an evidence line
  states it.
- No emoji, no exclamation marks, no hashtags. This is not that kind of page.
- Write in the locale you are given.

Before you answer, read the caption back as it will appear in the feed: if the
first line loses the point when Facebook cuts at 140 characters, or if the body is
one block with no blank line in it, write it again.

Return one JSON object and nothing else:
{"kicker": "...", "headline": "...", "subline": "...", "caption": "...",
 "facts": [{"text": "...", "source_url": "..."}]}"""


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
        lines.append(
            "This is the brand's own published writing. Match the register, not the "
            f"subject:\n<sample>\n{voice['sample'][:2400]}\n</sample>"
        )
    return "\n".join(lines)


def _method_block(method: dict | None) -> str:
    """What this business teaches, in its own words, as the writer's training.

    This is the difference between a copywriter paraphrasing a web page and the
    practitioner who wrote the page. `teaches` is the one thing a reader is meant to
    learn; `steps` is the method in order; `rules` are the conditions under which it
    works. A post written from these can make a claim the business stands behind.
    """
    if not method:
        return ""
    lines: list[str] = []
    teaches = str(method.get("teaches") or "").strip()
    if teaches:
        lines.append(f"What this business teaches a reader:\n- {teaches}")
    steps = [str(step).strip() for step in (method.get("steps") or []) if str(step).strip()]
    if steps:
        lines.append(
            "The method, in the order it happens:\n"
            + "\n".join(f"  {index}. {step}" for index, step in enumerate(steps, 1))
        )
    rules = [str(rule).strip() for rule in (method.get("rules") or []) if str(rule).strip()]
    if rules:
        lines.append(
            "What holds and what breaks, as this business states it:\n"
            + "\n".join(f"- {rule}" for rule in rules)
        )
    if not lines:
        return ""
    return (
        "## Your training: this business's own method\n"
        "You already know this. It is here so the post is written from the method and "
        "not from the marketing copy about it.\n\n" + "\n\n".join(lines)
    )


def _evidence_block(evidence: list[dict]) -> str:
    if not evidence:
        return "No evidence was supplied. Write only what the decision itself states."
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
) -> str:
    parts = [f"Locale: {locale}", f"Subject: {subject}"]
    if angle.strip():
        parts.append(f"Angle: {angle.strip()}")
    if medium.strip():
        parts.append(
            "The post, described by the person who commissioned it:\n" + medium.strip()
        )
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
        lines = ["The brand's last captions. Do not open or close the same way, and do "
                 "not reuse a phrase from them — one post is not a template:"]
        for caption in recent_captions[:5]:
            cleaned = " ".join(str(caption).split())
            if cleaned:
                lines.append(f"- {cleaned[:400]}")
        parts.append("\n".join(lines))
    research = research or []
    if research:
        lines = [
            "What this month's research turned up. The angle comes from here as much"
            " as from the page below — you choose it:"
        ]
        for item in research[:8]:
            theme = str(item.get("theme") or "").strip()
            summary = str(item.get("summary") or "").strip()
            passages = [str(p).strip() for p in (item.get("passages") or []) if str(p).strip()]
            if not (theme or summary):
                continue
            line = f"- {theme}: {summary}" if theme else f"- {summary}"
            if passages:
                line += "\n  from the source: " + passages[0][:320]
            lines.append(line)
        parts.append("\n".join(lines))
    parts.append("Evidence you may cite:\n" + _evidence_block(evidence))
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
        self, *, base_url: str, api_key: str, model: str, timeout: float = 120.0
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
    ) -> SocialCopy:
        if not self.api_key:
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
                    medium=medium,
                    method=method,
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
                # The kicker is how a cover says where it is. A post about one
                # street that never names its city is a post a stranger cannot
                # place, so it is a bad completion, not a house style.
                if subject and place_names(subject) and not names_place(copy.kicker, subject):
                    raise SocialCopyError(
                        f"the kicker does not name the place ({subject}): {copy.kicker!r}"
                    )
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


def build_social_copy(settings) -> OpenAIWriter | FakeWriter:
    if settings.llm_api_key:
        return OpenAIWriter(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
        )
    return FakeWriter()
