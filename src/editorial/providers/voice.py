"""Voice profiles are data, one JSON file per voice."""

from __future__ import annotations

import json
from dataclasses import dataclass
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
)


def load_voice(directory: str, voice_id: str) -> Voice:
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
