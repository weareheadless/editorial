"""Images are part of the article, not of the destination.

A draft leaves here with a cover and inline pictures already chosen, described
and attributed, so every connector renders the same piece: Wix imports the
files into its media library, Payload uploads the same URLs into its own. The
body carries an invisible marker per inline image; the asset list is the only
place the image data lives.

Unsplash is the only source today: it needs no account per site, its licence
allows use and the attribution is part of the contract.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
from typing import Any
from urllib.parse import urlencode

import httpx

from ..models import Brief

API = "https://api.unsplash.com"
MARKER = "<!-- image: {id} -->"


def _access_key() -> str:
    return (os.environ.get("UNSPLASH_ACCESS_KEY") or "").strip()


def enabled() -> bool:
    choice = (os.environ.get("EDITORIAL_IMAGES") or "").strip().lower()
    if choice == "none":
        return False
    if choice == "unsplash":
        return bool(_access_key())
    return bool(_access_key())


def _max_images() -> int:
    try:
        value = int(os.environ.get("EDITORIAL_IMAGES_MAX") or "3")
    except ValueError:
        value = 3
    return max(0, min(value, 5))


def _with_utm(value: str, tenant: str) -> str:
    if not value:
        return value
    separator = "&" if "?" in value else "?"
    return f"{value}{separator}{urlencode({'utm_source': tenant, 'utm_medium': 'referral'})}"


def _credit(photographer: str, locale: str) -> str:
    return (
        f"Photo de {photographer} sur Unsplash"
        if locale.startswith("fr")
        else f"Photo by {photographer} on Unsplash"
    )


def _search(query: str) -> list[dict[str, Any]]:
    key = _access_key()
    if not key:
        return []
    try:
        response = httpx.get(
            f"{API}/search/photos",
            params={
                "query": query[:180],
                "orientation": "landscape",
                "per_page": "20",
                "content_filter": "high",
            },
            headers={"Authorization": f"Client-ID {key}"},
            timeout=20.0,
        )
        if response.status_code != 200:
            return []
        rows = response.json().get("results") or []
    except (httpx.HTTPError, ValueError):
        return []
    return [
        row
        for row in rows
        if isinstance(row, dict)
        and not row.get("sponsorship")
        and row.get("id")
        and (row.get("urls") or {}).get("regular")
        and (row.get("links") or {}).get("download_location")
        and (row.get("user") or {}).get("name")
    ]


STOPWORDS = {
    "comment", "pourquoi", "quoi", "quel", "quelle", "quels", "quelles",
    "soi", "meme", "même", "avec", "pour", "dans", "sur", "une", "des",
    "les", "est", "que", "qui", "son", "sa", "ses", "vos", "votre",
}


def search_query(keyword: str) -> str:
    """A short visual query: interview wording makes Unsplash return junk."""
    words = [
        word
        for word in re.split(r"[^\wà-ÿ'’-]+", (keyword or "").lower())
        if len(word) > 2 and word not in STOPWORDS
    ]
    return " ".join(words[:4]).strip() or (keyword or "").strip()


def _relevance(row: dict[str, Any]) -> str:
    return " ".join(
        str(value or "")
        for value in (
            row.get("alt_description"),
            row.get("description"),
            " ".join(str(tag.get("title") or "") for tag in row.get("tags") or [] if isinstance(tag, dict)),
        )
    ).lower()


# Words a photo description shares with almost any query. Overlapping on one
# of them says nothing about relevance ("a workshop" matched a blacksmith).
GENERIC = {
    "person", "people", "man", "woman", "room", "workshop", "sitting",
    "standing", "holding", "indoor", "indoors", "closeup", "close",
}


def _pick(rows: list[dict[str, Any]], seed: str, used: set[str], query: str = "") -> dict[str, Any] | None:
    pool = [row for row in rows if str(row.get("id")) not in used]
    if not pool:
        pool = rows
    if not pool:
        return None
    wanted = {
        word
        for word in re.split(r"\W+", query.lower())
        if len(word) > 3 and word not in GENERIC
    }
    if wanted:
        relevant = [row for row in pool if wanted & set(re.split(r"\W+", _relevance(row)))]
        if relevant:
            pool = relevant
    # Search ranks by relevance; the top two keep that signal while still
    # varying between posts. Randomising across eight is how a French
    # upholstery guide got a plastic beach chair.
    return random.Random(seed).choice(pool[:2])


def _download(photo: dict[str, Any]) -> None:
    """Unsplash counts a download when the app calls this endpoint."""
    location = (photo.get("links") or {}).get("download_location")
    if not location:
        return
    try:
        httpx.get(
            location,
            params={"client_id": _access_key()},
            timeout=10.0,
        )
    except httpx.HTTPError:
        pass


def _asset(
    *,
    asset_id: str,
    role: str,
    photo: dict[str, Any],
    query: str,
    locale: str,
    tenant: str,
    anchor: str = "",
    alt: str = "",
) -> dict[str, Any]:
    user = photo.get("user") or {}
    photographer = str(user.get("name") or "Unsplash contributor")
    asset = {
        "id": asset_id,
        "role": role,
        "source": "unsplash",
        "photo_id": str(photo.get("id") or ""),
        "url": str((photo.get("urls") or {}).get("regular") or ""),
        "width": int(photo.get("width") or 1600),
        "height": int(photo.get("height") or 1067),
        # What the writer said the picture shows, when it said anything. Falling
        # back to the stock library's own description is how a photograph of bank
        # notes became the alt text of a piece about Mexican property trusts.
        "alt": str(alt or photo.get("alt_description") or photo.get("description") or query)[:300],
        "caption": "",
        "credit": _credit(photographer, locale),
        "credit_url": _with_utm(str((user.get("links") or {}).get("html") or ""), tenant),
        "photo_url": _with_utm(str((photo.get("links") or {}).get("html") or ""), tenant),
        "query": query,
        "anchor": anchor,
    }
    return asset


def _h2_headings(body: str) -> list[str]:
    return [
        match.group(1).strip()
        for match in re.finditer(r"^##\s+(.+)$", body, flags=re.MULTILINE)
    ]


def _query_for(heading: str, keyword: str) -> str:
    cleaned = re.sub(r"^[ÉE]tape\s+\d+\s*[—:-]\s*", "", heading)
    base = search_query(cleaned)
    return f"{search_query(keyword)} {base}".strip()


def _insert_markers(body: str, anchors: dict[str, str]) -> str:
    """Put each marker directly under its heading, as its own block."""
    if not anchors:
        return body
    lines = body.split("\n")
    out: list[str] = []
    for line in lines:
        out.append(line)
        match = re.match(r"^##\s+(.+)$", line)
        if not match:
            continue
        heading = match.group(1).strip()
        asset_id = anchors.get(heading)
        if not asset_id:
            continue
        out.append("")
        out.append(MARKER.format(id=asset_id))
    return "\n".join(out)


def plan_images(
    *,
    brief: Brief,
    locale: str,
    body: str,
    tenant: str,
    seed: str = "",
    queries: dict[str, str] | None = None,
    alts: dict[str, str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Choose a cover and inline pictures, and mark where they belong.

    Returns the body with markers and the asset list. When images are disabled
    or Unsplash returns nothing, the body is returned untouched: an article
    without pictures is still a complete article.
    """
    total = _max_images()
    if total == 0 or not enabled():
        return body, []

    keyword = (brief.topic.primary_keyword or brief.topic.question or brief.topic.cluster).strip()
    keyword = search_query(keyword) or keyword
    if not keyword:
        return body, []

    used: set[str] = set()
    assets: list[dict[str, Any]] = []

    queries = queries or {}
    alts = alts or {}
    cover_query = (queries.get("") or "").strip() or keyword
    cover = _pick(_search(cover_query), f"{seed}:cover:{cover_query}", used, cover_query)
    if cover is None:
        # The writer's cover phrase is often too specific for a stock library:
        # "Tulum condominium construction site" returns nothing at all, so the
        # article publishes with no picture while every other query worked.
        # Broaden it a word at a time before giving up — the subject is still
        # the subject with one adjective fewer.
        # Broadening stops at two words. Cutting all the way to "Tulum" returns
        # a photograph of a woman on a rock, which is a picture of the place and
        # not of the piece; two words ("Tulum construction") still describe the
        # article and are broad enough for the library to have something.
        words = cover_query.split()
        while cover is None and len(words) > 2:
            words = words[:-1]
            broader = " ".join(words)
            cover = _pick(_search(broader), f"{seed}:cover:{broader}", used, broader)
            if cover is not None:
                cover_query = broader
    if cover is None:
        # Last resort: the article's own keyword, which is what the piece is
        # about rather than a phrase about it.
        cover = _pick(_search(keyword), f"{seed}:cover:{keyword}", used, keyword)
        if cover is not None:
            cover_query = keyword
    if cover is not None:
        used.add(str(cover.get("id")))
        assets.append(
            _asset(
                asset_id="img_1",
                role="cover",
                photo=cover,
                query=cover_query,
                locale=locale,
                tenant=tenant,
                alt=alts.get("", ""),
            )
        )
        _download(cover)

    anchors: dict[str, str] = {}
    headings = _h2_headings(body)
    inline_slots = max(0, total - len(assets))
    if headings and inline_slots:
        # Spread the pictures through the piece rather than stacking them at the
        # top: the first section, then evenly spaced sections after it.
        step = max(1, len(headings) // inline_slots)
        chosen = headings[::step][:inline_slots]
        for index, heading in enumerate(chosen, start=len(assets) + 1):
            query = (queries.get(heading) or "").strip() or _query_for(heading, keyword)
            photo = _pick(_search(query), f"{seed}:{heading}:{query}", used, query)
            if photo is None:
                continue
            used.add(str(photo.get("id")))
            asset_id = f"img_{index}"
            anchors[heading] = asset_id
            assets.append(
                _asset(
                    asset_id=asset_id,
                    role="inline",
                    photo=photo,
                    query=query,
                    locale=locale,
                    tenant=tenant,
                    anchor=heading,
                    alt=alts.get(heading, ""),
                )
            )
            _download(photo)

    if not anchors:
        return body, assets
    return _insert_markers(body, anchors), assets
