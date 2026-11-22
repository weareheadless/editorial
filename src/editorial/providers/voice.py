"""Who is speaking, and in whose words.

A voice used to be a JSON file keyed by a name, so every tenant without one ran
the same generic prompt: "write for the reader, not the rubric". That prompt is
not a house style, it is the absence of one, and the article it produced about a
private hair and makeup studio in Playa del Carmen read like a trade journal
about red-carpet skincare. The tenant was never asked who it was.

A named profile stays data, because a real publication has an editor with a
point of view and that is worth writing down once. A tenant's voice is not a
file to be authored: it already exists in what the site says about itself, and
in the accepted customer context when the owner has given one. It is composed
here, from the brief, so that every tenant gets one by inheritance.

The third case matters as much as the first two. A tenant with no accepted
context and no readable site copy has no voice, and the writer must be told that
rather than being handed a plausible personality to imitate. Silence is not
evidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Voice:
    id: str
    name: str
    guidance: str
    banned: list[str]
    locale_guidance: dict[str, str]
    # Who is speaking. A site writes as itself, never about itself: without
    # this the model narrates the business in the third person, which reads
    # like an external review of the client.
    identity: str = ""
    # The site's own sentences, verbatim, as the model's only model of how this
    # business writes. Adjectives about a voice ("warm, professional, local")
    # are the thing models imitate most and least usefully.
    sample: str = ""
    # Where the voice came from: customer_context, site_copy or none.
    basis: str = "named_profile"

    def for_locale(self, locale: str) -> str:
        return self.locale_guidance.get(locale, "") or self.guidance


BUILTIN = Voice(
    id="default",
    name="Editorial",
    guidance=(
        "Write for the reader, not the rubric. Lead with the answer. Separate what "
        "is reported from what is analysis. Do not invent facts, quotes, numbers, "
        "dates or credentials."
    ),
    banned=[],
    locale_guidance={},
    basis="none",
)


def load_voice(directory: str, voice_id: str) -> Voice:
    """Load a named voice profile. Only real editorial identities live here."""
    if voice_id == "default":
        return BUILTIN
    path = Path(directory) / f"{voice_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"voice profile not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    guidance = str(data.get("guidance") or "").strip()
    if not guidance:
        raise ValueError(f"voice profile {voice_id} has no guidance")
    locales = data.get("locales") if isinstance(data.get("locales"), dict) else {}
    return Voice(
        id=voice_id,
        name=str(data.get("name") or voice_id),
        guidance=guidance,
        banned=[str(item) for item in data.get("banned") or []],
        locale_guidance={
            str(locale): str(value.get("guidance") or "")
            for locale, value in locales.items()
            if isinstance(value, dict)
        },
        identity=str(data.get("identity") or "").strip(),
    )


# A tenant's voice, composed from what the brief says the site is. Kept as one
# function so there is exactly one place that decides it, and so the writer can
# be told which of the three cases it is in.
def derive_voice(brief: "object") -> Voice:
    """The site's own voice, from the brief, or an honest admission of none.

    ``brief`` is an editorial :class:`~editorial.models.Brief`. It is typed
    loosely to keep this module importable without the model layer.
    """
    business = getattr(brief, "business", None)
    if business is None:
        return BUILTIN

    name = str(getattr(business, "name", "") or "").strip()
    identity_note = str(getattr(business, "identity", "") or "").strip()
    sample = str(getattr(business, "voice_sample", "") or "").strip()
    basis = str(getattr(business, "voice_basis", "none") or "none").strip()
    audience = str(getattr(business, "audience", "") or "").strip()
    topics = [str(item).strip() for item in getattr(business, "topics", []) or [] if str(item).strip()]
    services = [str(item).strip() for item in getattr(business, "services", []) or [] if str(item).strip()]
    location = str(getattr(business, "location", "") or "").strip()
    locale = str(getattr(business, "locale", "") or "").strip()

    if basis == "none" and not (name or sample or identity_note):
        return BUILTIN

    parts: list[str] = []
    if name:
        parts.append(f"You write as {name}, in the first person, to its own reader.")
    if basis == "site_copy" and sample:
        parts.append(
            "The only evidence of how this business writes is what it publishes about "
            "itself. Match it: its register, its sentence length, how formal it is, "
            "what it assumes the reader already knows, and the words it uses for its "
            "own work. Do not upgrade the register into marketing or trade copy, and "
            "do not make it chattier than it is."
        )
    elif basis == "customer_context" and identity_note:
        parts.append(f"The owner describes the voice this way: {identity_note}")
    if audience:
        parts.append(f"The reader is: {audience}.")
    if services:
        parts.append(
            "This is the work the site actually does: " + "; ".join(services[:8])
            + ". Write inside it. A piece that needs a service this business does not "
            "offer is the wrong piece, not a stretch."
        )
    if topics:
        parts.append("The subjects it covers: " + "; ".join(topics[:8]) + ".")
    if location:
        parts.append(f"It works in {location}, and writes for readers there.")
    if basis == "none":
        # No house style exists. Saying so is the instruction: the alternative is
        # a model inventing a personality and repeating it with confidence.
        parts.append(
            "Nothing is known about how this site writes, so do not invent a "
            "personality for it. Write plainly and directly, avoid ornament, and let "
            "the subject carry the piece."
        )
    parts.append(
        "Never describe the business from the outside as \"the brand\", \"the company\" "
        "or \"it\", and never write an article about the business: write it for the "
        "reader, in the business's own voice."
    )

    return Voice(
        id="derived",
        name=name or "this site",
        guidance=" ".join(parts),
        banned=[],
        locale_guidance={},
        identity="",
        sample=sample,
        basis=basis,
    )
