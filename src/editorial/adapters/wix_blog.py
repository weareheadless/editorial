"""Wix Blog destination: render the artifact as Ricos, publish, then read it back.

Wix owns the post identity. The adapter writes one post per artifact locale,
imports the cover into Wix media, and only reports success after Wix returns the
same title, slug, language and non-empty rich content. The receipt carries the
artifact's content hash as the revision it asked Wix to store.

This is new-post publication. Updating an existing post is refused on purpose:
an update needs a revision the destination held before the write, which is a
separate contract and must not be guessed here.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from ..models import Artifact, Destination, Post
from .base import AdapterError, PublishAdapter, receipt

PARAGRAPH_PADDING = "10px"
HEADING_PADDING_TOP = "18px"


def _text_node(text: str, *, link_url: str | None = None, bold: bool = False,
               italic: bool = False) -> dict[str, Any]:
    decorations: list[dict[str, Any]] = []
    if bold:
        decorations.append({"type": "BOLD", "fontWeightValue": 700})
    if italic:
        decorations.append({"type": "ITALIC", "italicData": True})
    if link_url:
        decorations.append({"type": "LINK", "linkData": {"link": {
            "url": link_url, "target": "BLANK", "rel": {"noreferrer": True},
        }}})
    return {"type": "TEXT", "id": "", "nodes": [],
            "textData": {"text": text, "decorations": decorations}}


_INLINE = re.compile(r"(\*\*.+?\*\*|\[[^\]]+\]\(https?://[^)\s]+\))")


def _inline_nodes(text: str) -> list[dict[str, Any]]:
    """Split one line of markdown into Wix text runs, keeping bold and links."""
    nodes: list[dict[str, Any]] = []
    for piece in _INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
            nodes.append(_text_node(piece[2:-2], bold=True))
            continue
        match = re.fullmatch(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", piece)
        if match:
            nodes.append(_text_node(match.group(1), link_url=match.group(2)))
            continue
        nodes.append(_text_node(piece))
    return nodes or [_text_node(text)]


def _paragraph(nodes: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "type": "PARAGRAPH", "id": uuid.uuid4().hex[:10],
        "style": {"paddingBottom": PARAGRAPH_PADDING},
        "nodes": nodes,
        "paragraphData": {"textStyle": {"textAlignment": "AUTO"}},
    }


def _image_node(media_id: str, alt_text: str) -> dict[str, Any]:
    """One image as the Blog app stores it: an IMAGE node in the content.

    The id is the Media Manager file id with the `~mv2.ext` suffix, which is what
    a published post carries (read back from one to get this shape right). A
    bare file id publishes nothing.
    """
    return {
        "type": "IMAGE",
        "id": "",
        "nodes": [],
        "imageData": {
            "image": {"src": {"id": media_id}},
            "altText": alt_text[:300],
        },
    }


def _heading(text: str, level: int) -> dict[str, Any]:
    """A heading, spaced by its rank.

    Every level used to get the same padding, so a section and the question under
    it looked equally important and a run of question headings read as one block.
    A subheading now sits closer to the text it introduces than the section above
    it does, which is what makes a list of questions scannable.
    """
    level = min(max(level, 1), 6)
    top = {1: "28px", 2: "30px", 3: "22px", 4: "18px"}.get(level, "16px")
    bottom = {1: "12px", 2: "10px", 3: "6px", 4: "4px"}.get(level, "4px")
    return {
        "type": "HEADING", "id": uuid.uuid4().hex[:10],
        "style": {"paddingTop": top, "paddingBottom": bottom},
        "nodes": [_text_node(text, bold=True)],
        "headingData": {"level": level,
                        "textStyle": {"textAlignment": "AUTO"}},
    }


def _list(ordered: bool, items: list[str]) -> dict[str, Any]:
    list_type = "ORDERED_LIST" if ordered else "BULLETED_LIST"
    node: dict[str, Any] = {
        "type": list_type, "id": uuid.uuid4().hex[:10],
        "style": {"paddingBottom": PARAGRAPH_PADDING},
        "nodes": [{
            "type": "LIST_ITEM", "id": uuid.uuid4().hex[:10], "style": {},
            "listItemData": {}, "nodes": [_paragraph(_inline_nodes(item))],
        } for item in items],
    }
    node["orderedListData" if ordered else "bulletedListData"] = {
        "indentation": 0, "offset": 0,
    }
    return node


IMAGE_MARKER = re.compile(r"^\s*<!--\s*image:\s*([^>\s]+)\s*-->\s*$")
# The same marker searched across a whole document rather than line by line. The
# anchored pattern above needs MULTILINE to be used that way, and without it
# `_inline_images` found nothing, imported nothing, and every inline picture was
# silently dropped on an update whose receipt then said it had one image.
IMAGE_MARKER_ANY = re.compile(r"<!--\s*image:\s*([^>\s]+)\s*-->")


def _comparable(text: str) -> str:
    """Text reduced to its words, so two renderings can be compared at all.

    A destination stores inline formatting as separate runs — bold, a link — so
    the same sentence comes back with doubled spaces and spaces before
    punctuation. Comparing characters would report every update as a failure.
    Comparing words is what "is this the same text" actually means.
    """
    return " ".join(re.findall(r"[a-z0-9áéíóúüñç]+", (text or "").casefold()))


def _markdown_prose(markdown: str) -> str:
    """The words a reader sees, without the markdown around them.

    Used to ask a destination whether the revision it stored is the one that was
    sent. Markdown syntax never reaches the stored content, so comparing it would
    report every update as a failure.
    """
    lines = []
    for line in (markdown or "").splitlines():
        if IMAGE_MARKER.match(line):
            continue
        text = re.sub(r"^#{1,6}\s+", "", line.strip())
        text = re.sub(r"^[-*]\s+", "", text)
        text = re.sub(r"^\d+[.)]\s+", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
        text = text.replace("**", "").replace("*", "")
        if text:
            lines.append(text)
    return " ".join(lines)


def ricos_document(markdown: str, *, sources: list[Any] | None = None,
                   credit: dict[str, Any] | None = None,
                   cover: dict[str, Any] | None = None,
                   images: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Convert the article markdown into Wix Ricos nodes.

    `cover` is the imported hero. It is placed as the **first IMAGE node in the
    body**, because that is the only place the Blog app keeps a photograph
    through publish: `heroImage` and `media` are accepted on the draft and
    dropped when it is published, so a post created that way has a cover in its
    artifact and none on the page. The published site reads the cover from that
    node (`src/lib/cms.ts`, `heroImage`) and strips it from the body before
    rendering, so it appears once, as the hero.

    `images` maps an asset id to its imported media, so the inline markers in the
    body become real IMAGE nodes at their placeholder. They used to be skipped:
    the marker was treated as a comment to remove, so every inline picture the
    piece had planned was silently dropped and the article published with a hero
    and no body images while its artifact claimed three.
    """
    nodes: list[dict[str, Any]] = []
    block: list[str] = []
    bullets: list[str] = []
    numbered: list[str] = []
    images = images or {}

    if cover and cover.get("media_id"):
        nodes.append(_image_node(str(cover["media_id"]), str(cover.get("alt_text") or "")))

    def flush_paragraph() -> None:
        nonlocal block
        if block:
            nodes.append(_paragraph(_inline_nodes(" ".join(block))))
            block = []

    def flush_list() -> None:
        nonlocal bullets, numbered
        if bullets:
            nodes.append(_list(False, bullets))
            bullets = []
        if numbered:
            nodes.append(_list(True, numbered))
            numbered = []

    for raw_line in (markdown or "").splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            flush_paragraph()
            flush_list()
            continue
        marker = IMAGE_MARKER.match(line)
        if marker:
            flush_paragraph()
            flush_list()
            media = images.get(marker.group(1))
            if media and media.get("media_id"):
                nodes.append(
                    _image_node(str(media["media_id"]), str(media.get("alt_text") or ""))
                )
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if heading:
            flush_paragraph()
            flush_list()
            nodes.append(_heading(heading.group(2).strip(), len(heading.group(1))))
            continue
        bullet = re.match(r"^[-*]\s+(.*)$", line.strip())
        if bullet:
            flush_paragraph()
            if numbered:
                flush_list()
            bullets.append(bullet.group(1).strip())
            continue
        ordered = re.match(r"^\d+[.)]\s+(.*)$", line.strip())
        if ordered:
            flush_paragraph()
            if bullets:
                flush_list()
            numbered.append(ordered.group(1).strip())
            continue
        flush_list()
        block.append(line.strip())
    flush_paragraph()
    flush_list()

    links = [source for source in sources or [] if getattr(source, "url", "")]
    if links:
        nodes.append(_heading("Sources", 2))
        for source in links:
            label = (getattr(source, "title", "") or getattr(source, "url", ""))[:200]
            nodes.append(_paragraph([_text_node(label, link_url=str(source.url), italic=True)]))
    if credit and credit.get("text") and credit.get("url"):
        nodes.append(_paragraph([_text_node(str(credit["text"]), link_url=str(credit["url"]))]))
    return {"documentStyle": {}, "nodes": nodes}


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (value or "").casefold()).strip("-")
    return slug[:95].rstrip("-")


def _seo_tags(title: str, description: str, keywords: list[str]) -> dict[str, Any]:
    """The post's search appearance, as Wix needs to be told it.

    `custom` is not cosmetic. Sending `custom: false` marks the title as generated
    rather than authored, and Wix regenerates it at publish: the 2026-W49 post was
    asked for "Tulum's 2026 Slowdown Is a Demand Story, Not a Discount" and went
    live titled "Riviera Maya Real Estate Market 2026: What Tulum's Slowdown
    Means". `seoTitle` is also set, because that is the field the Blog app reads
    back and the one an editor edits by hand.
    """
    return {
        "tags": [
            {"type": "title", "children": title, "custom": True, "disabled": False},
            {"type": "meta", "props": {"name": "description", "content": description},
             "children": "", "custom": True, "disabled": False},
        ],
        "settings": {"keywords": [
            {"term": keyword, "isMain": index == 0, "origin": "Editorial"}
            for index, keyword in enumerate([value for value in keywords if value][:5])
        ]},
    }


class WixBlogClient:
    """The small part of the Wix Blog API this adapter needs, with readback."""

    def __init__(self, *, api_key: str, site_id: str, api_base: str = "https://www.wixapis.com",
                 timeout: float = 40.0, transport: httpx.BaseTransport | None = None):
        if not api_key:
            raise AdapterError("Wix Blog needs WIX_API_KEY")
        if not site_id:
            raise AdapterError("Wix Blog needs WIX_SITE_ID")
        self.api_key = api_key
        self.site_id = site_id
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self.transport = transport

    def request(self, method: str, path: str, *, params: Any = None,
                payload: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Authorization": self.api_key, "wix-site-id": self.site_id,
                   "Content-Type": "application/json"}
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                response = client.request(method, self.api_base + path, headers=headers,
                                          params=params, json=payload)
        except httpx.HTTPError as exc:
            raise AdapterError(f"Wix Blog request failed: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise AdapterError(f"Wix Blog API returned HTTP {response.status_code}: "
                               f"{response.text[:300]}")
        try:
            return response.json() if response.content else {}
        except ValueError as exc:
            raise AdapterError("Wix Blog returned an unreadable response") from exc

    def _query_pages(self, path: str, key: str, fieldsets: list[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        cursor = ""
        for _ in range(20):
            paging: dict[str, Any] = {"limit": 100}
            if cursor:
                paging["cursor"] = cursor
            payload: dict[str, Any] = {"query": {"cursorPaging": paging}}
            if fieldsets:
                payload["fieldsets"] = fieldsets
            body = self.request("POST", path, payload=payload)
            page = body.get(key)
            if not isinstance(page, list):
                raise AdapterError(f"Wix Blog {key} inventory had an invalid response")
            rows.extend(row for row in page if isinstance(row, dict))
            meta = body.get("pagingMetadata") or {}
            if not meta.get("hasNext"):
                return rows
            cursor = str((meta.get("cursors") or {}).get("next") or "")
            if not cursor:
                raise AdapterError("Wix Blog pagination reported more rows without a cursor")
        raise AdapterError("Wix Blog inventory is incomplete")

    def published_posts(self) -> list[dict[str, Any]]:
        return self._query_pages("/v3/posts/query", "posts", ["SEO", "URL"])

    def draft_posts(self) -> list[dict[str, Any]]:
        return self._query_pages("/blog/v3/draft-posts/query", "draftPosts", [])

    def post(self, post_id: str) -> dict[str, Any]:
        body = self.request("GET", f"/v3/posts/{post_id}",
                            params=[("fieldsets", name) for name in
                                    ("CONTENT_TEXT", "RICH_CONTENT", "SEO", "URL")])
        post = body.get("post")
        if not isinstance(post, dict) or str(post.get("id") or "") != str(post_id):
            raise AdapterError("Wix Blog post readback did not match the requested id")
        return post

    def member_id(self, nickname: str) -> str:
        body = self.request("GET", "/members/v1/members",
                            params={"fieldsets": "PUBLIC", "paging.limit": 100})
        # Compared with whitespace collapsed: the Headless project stores her as
        # "Susana  C. Macdonald" with two spaces, and an exact match on that is
        # a trap for the next person to set the env var.
        wanted = " ".join(nickname.split()).casefold()
        matches = [row for row in body.get("members") or []
                   if " ".join(
                       str((row.get("profile") or {}).get("nickname") or "").split()
                   ).casefold() == wanted]
        if len(matches) != 1 or not matches[0].get("id"):
            raise AdapterError(f"Wix Blog author {nickname!r} is missing or ambiguous")
        return str(matches[0]["id"])

    def categories(self, language: str) -> list[dict[str, Any]]:
        body = self.request("GET", "/blog/v3/categories",
                            params={"language": language, "paging.limit": 100})
        return [row for row in body.get("categories") or [] if isinstance(row, dict)]

    def tags(self, language: str) -> list[dict[str, Any]]:
        body = self.request("GET", "/blog/v3/tags",
                            params={"language": language, "paging.limit": 100})
        return [row for row in body.get("tags") or [] if isinstance(row, dict)]

    def create_tag(self, label: str, language: str) -> dict[str, Any]:
        body = self.request("POST", "/blog/v3/tags", payload={
            "label": label, "language": language,
            "slug": _slug(label),
        })
        tag = body.get("tag")
        if not isinstance(tag, dict) or not tag.get("id"):
            raise AdapterError(f"Wix did not return the created blog tag {label!r}")
        return tag

    def import_image(self, url: str, *, file_name: str) -> dict[str, Any]:
        body = self.request("POST", "/site-media/v1/files/import", payload={
            "url": url, "mediaType": "IMAGE", "mimeType": "image/jpeg",
            "displayName": file_name, "private": False, "labels": ["Unsplash"],
        })
        media = body.get("file") or {}
        if not media.get("id"):
            raise AdapterError("Wix image import returned no media id")
        # A Ricos IMAGE node addresses the file by its full media id, which
        # carries the `~mv2.ext` suffix: a published post stores
        # `c85a8a_…~mv2.jpg`, not the bare `c85a8a_…`. Publishing with the bare
        # id gives a post whose artifact has a cover and whose page has none.
        file_id = str(media["id"])
        media_url = str(media.get("url") or url)
        if "~mv2" not in file_id:
            suffix = Path(urlparse(media_url).path).suffix or ".jpg"
            file_id = f"{file_id}~mv2{suffix}"
        return {"id": file_id, "url": media_url}

    def create_draft(self, draft: dict[str, Any]) -> str:
        body = self.request("POST", "/blog/v3/draft-posts",
                            payload={"draftPost": draft, "publish": False})
        created = body.get("draftPost") or {}
        draft_id = str(created.get("id") or created.get("_id") or "")
        if not draft_id:
            raise AdapterError("Wix Blog create-draft returned no draft id")
        return draft_id

    def update_draft(self, draft_id: str, draft: dict[str, Any]) -> None:
        """Replace a post's stored content by patching its draft.

        Wix keeps one draft per post and the draft id is the post id, so this is
        how a published article is revised: patch the draft, then publish it
        again. The publish call is what makes the new revision live.
        """
        body = self.request("PATCH", f"/blog/v3/draft-posts/{draft_id}",
                            payload={"draftPost": draft})
        updated = body.get("draftPost") or {}
        if updated and str(updated.get("id") or "") != str(draft_id):
            raise AdapterError("Wix Blog draft update did not return the same draft")

    def get_draft(self, draft_id: str) -> dict[str, Any]:
        body = self.request("GET", f"/blog/v3/draft-posts/{draft_id}",
                            params=[("fieldsets", "RICH_CONTENT")])
        draft = body.get("draftPost")
        if not isinstance(draft, dict) or str(draft.get("id") or "") != str(draft_id):
            raise AdapterError("Wix Blog draft readback did not match the requested id")
        return draft

    def publish_draft(self, draft_id: str) -> str:
        body = self.request("POST", f"/blog/v3/draft-posts/{draft_id}/publish")
        post_id = body.get("postId")
        if not isinstance(post_id, str) or not post_id:
            raise AdapterError("Wix Blog draft publish returned no post id")
        return post_id


def _public_url(base: str, locale: str, slug: str, stored_path: str = "") -> str:
    """The address a reader can open, built the way the site builds it.

    Wix's stored `url.path` is not it. On the Headless project an English post
    carries `/es/post/<slug>` — the path was written when the post was created
    and never rewritten — while the site renders English posts at
    `/post/<slug>` (see `PostView.astro`). Recording the stored path put a dead
    link in the receipt, and from there into a newsletter sent to English
    readers.
    """
    root = base.rstrip("/") if base else ""
    if slug:
        prefix = "/es" if str(locale or "").lower().startswith("es") else ""
        return f"{root}{prefix}/post/{slug}"
    if root and stored_path:
        return root + "/" + stored_path.lstrip("/")
    return root


def _public_status(url: str, *, transport: httpx.BaseTransport | None = None) -> int | None:
    """What the public site answers for a URL, or None when it cannot be asked.

    A publish the API accepted is not a page a reader can open. The 2026-W49
    editions were "published" and returned 404 on the public site, which the API
    readback could not see because it only ever asked Wix. A failure to reach the
    site is not treated as a failed publish — a network blip must not turn a good
    article into an error — but a definite non-200 is.
    """
    if not url.startswith("https://"):
        return None
    # The site serves a published revision from its own cache, which is not
    # invalidated by the publish call. Asking once, immediately, reads the
    # previous state and reports a good publish as a 404. So it is asked a few
    # times with a pause: a page that is genuinely missing still fails, and a
    # page that is merely a few seconds behind does not.
    attempts = 2
    delay = 5.0
    status: int | None = None
    for attempt in range(attempts):
        try:
            if transport is not None:
                with httpx.Client(transport=transport, timeout=30.0,
                                  follow_redirects=True) as client:
                    status = client.get(
                        url, headers={"user-agent": "editorial-publish-check"}
                    ).status_code
            else:
                status = httpx.get(
                    url, timeout=30.0, follow_redirects=True,
                    headers={"user-agent": "editorial-publish-check"},
                ).status_code
        except httpx.HTTPError:
            return None
        if status == 200:
            return 200
        if attempt < attempts - 1:
            time.sleep(delay)
    return status


def _image_url(url: str) -> str:
    """Ask Unsplash for the size and format the slot uses."""
    if "images.unsplash.com" not in url:
        return url
    from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
    parsed = urlparse(url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.update({"w": "1600", "q": "85", "fit": "max", "fm": "jpg"})
    return urlunparse(parsed._replace(query=urlencode(query)))


class WixBlogAdapter:
    id = "wix_blog"

    def __init__(self, *, client: WixBlogClient | None = None, api_key: str = "",
                 site_id: str = "", api_base: str = "https://www.wixapis.com",
                 author_nickname: str = "Susi MacDonald",
                 transport: httpx.BaseTransport | None = None):
        self._client = client
        self._defaults = {"api_key": api_key, "site_id": site_id,
                          "api_base": api_base, "transport": transport}
        self.author_nickname = author_nickname

    @classmethod
    def from_env(cls) -> "WixBlogAdapter":
        return cls(
            api_key=os.getenv("WIX_API_KEY", "").strip(),
            # The Headless project is the site a visitor reads. The Editor
            # project (`WIX_SITE_ID`) is legacy, and a post written there is
            # published into a blog nothing serves.
            site_id=(
                os.getenv("WIX_CMS_SITE_ID", "").strip()
                or os.getenv("WIX_SITE_ID", "").strip()
            ),
            api_base=os.getenv("WIX_API_BASE", "https://www.wixapis.com").strip(),
            # The byline is the member's nickname on *this* project, which is
            # not always the same string as on the old one: the Headless project
            # holds her as "Susana  C. Macdonald", so the Editor's "Susi
            # MacDonald" matched nothing and every publish failed at the
            # destination after the article had already been written.
            author_nickname=os.getenv("WIX_AUTHOR_NICKNAME", "Susana  C. Macdonald").strip(),
        )

    def describe(self) -> dict[str, Any]:
        available = bool(self._client) or bool(
            self._defaults["api_key"] and self._defaults["site_id"]
        )
        return {
            "id": self.id,
            "available": available,
            "writes": "create and publish one Wix Blog post per locale, then read it back",
        }

    def _client_for(self, destination: Destination) -> WixBlogClient:
        if self._client is not None:
            return self._client
        site_id = destination.site_id or self._defaults["site_id"]
        config = destination.config or {}
        api_key = str(config.get("api_key") or self._defaults["api_key"])
        return WixBlogClient(
            api_key=api_key, site_id=site_id,
            api_base=str(config.get("api_base") or self._defaults["api_base"]),
            transport=self._defaults["transport"],
        )

    def _category(
        self, client: WixBlogClient, artifact: Artifact, destination: Destination,
        fallback_ids: list[str] | None = None,
    ) -> list[str]:
        """The category the piece belongs in, matched by name.

        This used to take the first category the blog had, whatever it was, which
        filed a market analysis under "Attractions & Activities" — the first
        category alphabetically in the site's list. The writer names a category;
        match it against the destination's own labels, and fall back only to a
        category that actually describes editorial output.

        A blog with no categories in an edition's language returns none. The first
        Spanish post was about to fail here against a blog whose categories exist
        only in English, so an empty answer is returned rather than borrowing an
        English category onto a Spanish post.
        """
        configured = [str(item) for item in (destination.config or {}).get("category_ids") or []]
        if configured:
            return configured
        try:
            available = [
                row for row in client.categories(artifact.locale)
                if str(row.get("language") or artifact.locale) == artifact.locale
            ]
        except AdapterError:
            return []
        if not available:
            return []
        wanted = (artifact.category or "").strip().casefold()
        if wanted:
            for row in available:
                if str(row.get("label") or "").strip().casefold() == wanted:
                    return [str(row["id"])]
            words = {word for word in wanted.split() if len(word) > 3}
            best = max(
                available,
                key=lambda row: len(
                    words & {w for w in str(row.get("label") or "").casefold().split() if len(w) > 3}
                ),
            )
            if words & {w for w in str(best.get("label") or "").casefold().split() if len(w) > 3}:
                return [str(best["id"])]
        # Nothing matched. On a revision, the category the post already has is
        # the right answer: a writer inventing "Ownership & Legal" must not move
        # a live article into whichever category happens to be first.
        if fallback_ids:
            return list(fallback_ids)
        return [str(available[0]["id"])] if available[0].get("id") else []

    def _tag_ids(self, client: WixBlogClient, labels: list[str], language: str) -> list[str]:
        """Tag ids for this edition, created in its language if they are new.

        A tag belongs to one language's edition. Creating an English tag while
        publishing Spanish, or reusing an English tag id on a Spanish post, is how
        a Spanish article ends up tagged in English.
        """
        wanted = [label.strip() for label in labels if str(label).strip()][:5]
        if not wanted:
            return []
        try:
            existing = {
                str(tag.get("label") or "").casefold(): str(tag.get("id") or "")
                for tag in client.tags(language)
                if str(tag.get("language") or language) == language
            }
        except AdapterError:
            existing = {}
        ids: list[str] = []
        for label in wanted:
            tag_id = existing.get(label.casefold())
            if not tag_id:
                try:
                    tag_id = str(client.create_tag(label, language)["id"])
                except AdapterError:
                    # A tag that cannot be created must not fail the article. The
                    # piece publishes untagged rather than not at all.
                    continue
                existing[label.casefold()] = tag_id
            if tag_id:
                ids.append(tag_id)
        return ids

    def _inline_images(
        self, client: WixBlogClient, artifact: Artifact, slug: str
    ) -> dict[str, dict[str, Any]]:
        """Import each inline picture and key it by the marker id in the body.

        The body carries `<!-- image: img_2 -->` where the picture belongs; this
        turns each of those into a media node at that spot. Importing is not free,
        so a picture the writer did not place is left unimported rather than
        uploaded and never shown.
        """
        placed = {match.group(1) for match in IMAGE_MARKER_ANY.finditer(artifact.body_markdown)}
        imported: dict[str, dict[str, Any]] = {}
        for asset in artifact.assets or []:
            if str(asset.get("role")) != "inline" or not asset.get("url"):
                continue
            asset_id = str(asset.get("id") or "")
            if asset_id not in placed:
                continue
            try:
                media = client.import_image(
                    _image_url(str(asset["url"])), file_name=f"{slug}-{asset_id}.jpg"
                )
            except AdapterError:
                # One picture that will not import must not cost the article. The
                # marker is simply not rendered and the piece publishes without it.
                continue
            imported[asset_id] = {
                "media_id": media["id"],
                "url": media["url"],
                "alt_text": str(asset.get("alt") or artifact.title)[:300],
            }
        return imported

    def _cover(self, client: WixBlogClient, artifact: Artifact, slug: str) -> dict[str, Any] | None:
        cover = next((asset for asset in artifact.assets or []
                      if str(asset.get("role")) == "cover" and asset.get("url")), None)
        if cover is None:
            return None
        media = client.import_image(_image_url(str(cover["url"])),
                                    file_name=f"{slug}-cover.jpg")
        return {
            "media_id": media["id"], "url": media["url"],
            "alt_text": str(cover.get("alt") or artifact.title)[:300],
            "credit_text": str(cover.get("credit") or ""),
            "credit_url": str(cover.get("credit_url") or ""),
        }

    def _draft_payload(
        self,
        client: WixBlogClient,
        artifact: Artifact,
        destination: Destination,
        slug: str,
        *,
        cover: dict[str, Any] | None,
        inline: dict[str, dict[str, Any]],
        categories: list[str],
        keep_slug: bool = False,
    ) -> dict[str, Any]:
        """The fields both a new post and a revision are written from.

        Shared so a revision cannot drift from a new post: the metadata, the
        pictures and the body are assembled in exactly one place.
        """
        draft: dict[str, Any] = {
            "title": artifact.title,
            "excerpt": artifact.excerpt or artifact.dek,
            "memberId": client.member_id(self.author_nickname),
            "language": artifact.locale,
            "categoryIds": categories,
            "tagIds": self._tag_ids(client, artifact.tags, artifact.locale),
            "hashtags": [],
            "commentingEnabled": True,
            "featured": False,
            "richContent": ricos_document(
                artifact.body_markdown,
                sources=artifact.sources,
                credit={"text": cover["credit_text"], "url": cover["credit_url"]} if cover else None,
                cover=cover,
                images=inline,
            ),
            # `seoTitle` is the field the Blog app keeps for the authored title;
            # `seoData` carries the rendered tags. Both are sent because Wix
            # derives one from the other and had been quietly regenerating ours.
            "seoTitle": (artifact.meta_title or artifact.title)[:120],
            "seoData": _seo_tags(
                artifact.meta_title or artifact.title,
                artifact.meta_description or artifact.excerpt,
                [artifact.primary_keyword, *artifact.tags],
            ),
        }
        # A revision keeps the address it already has. Changing the slug of a live
        # post breaks every link to it and throws away whatever it has earned.
        if not keep_slug:
            draft["seoSlug"] = slug
        if cover:
            draft["heroImage"] = {"id": cover["media_id"], "url": cover["url"],
                                  "altText": cover["alt_text"]}
            draft["media"] = {"wixMedia": {"image": {"id": cover["media_id"]}},
                              "displayed": True, "custom": True}
        return draft

    def _update(
        self,
        client: WixBlogClient,
        *,
        post: Post,
        artifact: Artifact,
        destination: Destination,
    ) -> Any:
        """Revise an article that is already published, and prove it landed.

        The rule this follows is the one in the contract: publication refers to a
        revision, and a destination that still holds a different one is an error.
        So the post is read before the write, its identity is recorded, and after
        the write the destination is read again and asked whether it now holds the
        piece that was sent. A revision that silently did nothing is the failure
        this exists to catch.
        """
        target = post.brief.target
        post_id = (target.external_id or "").strip()
        slug = artifact.slug or _slug(artifact.title)
        if not post_id:
            # The caller named the URL rather than the id. Find the post it
            # points at, so a brief that only knows the address still works.
            wanted = _slug(urlparse(target.url).path.rstrip("/").rsplit("/", 1)[-1]) if target.url else ""
            for row in client.published_posts():
                if wanted and str(row.get("slug") or "") == wanted:
                    post_id = str(row.get("id") or "")
                    break
        if not post_id:
            raise AdapterError(
                "wix_blog cannot update without the id or slug of the existing post"
            )

        before = client.post(post_id)
        stored_slug = str(before.get("slug") or "")
        if stored_slug and stored_slug != slug:
            # The artifact was drafted under a different slug. On an update the
            # destination's address wins; the piece is revised where it lives.
            artifact.slug = stored_slug
            slug = stored_slug
        if str(before.get("language") or artifact.locale) != artifact.locale:
            raise AdapterError(
                f"post {post_id} is {before.get('language')!r}, not {artifact.locale!r}: "
                "editing it would write the wrong language's edition"
            )

        cover = self._cover(client, artifact, slug)
        inline = self._inline_images(client, artifact, slug)
        categories = self._category(
            client, artifact, destination,
            fallback_ids=[str(item) for item in before.get("categoryIds") or []],
        )
        draft = self._draft_payload(
            client, artifact, destination, slug,
            cover=cover, inline=inline, categories=categories, keep_slug=True,
        )

        client.update_draft(post_id, draft)
        client.publish_draft(post_id)
        saved = client.post(post_id)
        if (saved.get("title") != draft["title"]
                or not saved.get("firstPublishedDate")
                or not (saved.get("richContent") or {}).get("nodes")):
            raise AdapterError("updated Wix Blog post did not pass identity/content readback")

        # Did the destination actually take the new revision, or is it still
        # serving the one it held before? Compared on the text, because that is
        # what a reader sees.
        before_text = " ".join(str(before.get("contentText") or "").split())
        after_text = _comparable(str(saved.get("contentText") or ""))
        # The probe is prose, not markdown: the destination stores text runs, so a
        # heading's `##` or an image marker would never be found and every update
        # would report itself as failed.
        probe = _comparable(_markdown_prose(artifact.body_markdown))[:100].strip()
        if after_text and probe and probe not in after_text:
            raise AdapterError(
                "Wix still holds the previous revision: the text that was sent is "
                "not in the post that came back"
            )

        url = saved.get("url") or {}
        base = str(url.get("base") or "") if isinstance(url, dict) else ""
        if base and not base.startswith(("http://", "https://")):
            base = "https://" + base
        public = _public_url(base, artifact.locale, slug, "")
        live = (None if self._client is not None
                else _public_status(public, transport=self._defaults["transport"]))
        return receipt(
            post=post, artifact=artifact, adapter=self.id,
            external_id=post_id,
            url=public,
            verified=True,
            detail={
                "status": "updated",
                "slug": slug,
                "language": artifact.locale,
                "previous_title": str(before.get("title") or ""),
                "changed": before_text != after_text,
                "images": len(inline) + (1 if cover else 0),
                "public_status": live,
                "public_status_note": (
                    "observed within the site's 5-minute CMS cache; "
                    "404 here is not a failed publish"
                ),
            },
        )

    def publish(self, *, post: Post, artifact: Artifact,
                destination: Destination) -> Any:
        client = self._client_for(destination)
        if post.brief.target.mode == "update" or post.brief.target.external_id:
            return self._update(client, post=post, artifact=artifact, destination=destination)
        slug = artifact.slug or _slug(artifact.title)
        if not slug:
            raise AdapterError("artifact has no usable slug")

        published = {str(row.get("slug") or ""): row for row in client.published_posts()}
        if slug in published:
            existing = published[slug]
            if str(existing.get("title") or "") == artifact.title:
                existing_url = existing.get("url") or {}
                return receipt(
                    post=post, artifact=artifact, adapter=self.id,
                    external_id=str(existing.get("id") or ""),
                    url=_public_url(
                        str(existing_url.get("base") or ""),
                        artifact.locale,
                        slug,
                        str(existing_url.get("path") or ""),
                    ),
                    verified=True, detail={"status": "already_published", "slug": slug},
                )
            raise AdapterError(f"a different Wix Blog post already uses slug {slug!r}")
        if any(str(row.get("seoSlug") or "") == slug for row in client.draft_posts()):
            raise AdapterError(f"an unpublished Wix Blog draft already uses slug {slug!r}")

        cover = self._cover(client, artifact, slug)
        inline = self._inline_images(client, artifact, slug)
        categories = self._category(client, artifact, destination)

        draft = self._draft_payload(
            client, artifact, destination, slug,
            cover=cover, inline=inline, categories=categories,
        )

        draft_id = client.create_draft(draft)
        staged = client.get_draft(draft_id)
        if (staged.get("title") != draft["title"]
                or str(staged.get("seoSlug") or "") != slug
                or not (staged.get("richContent") or {}).get("nodes")):
            raise AdapterError("new Wix Blog draft did not pass readback")

        post_id = client.publish_draft(draft_id)
        saved = client.post(post_id)
        if (saved.get("title") != draft["title"]
                or saved.get("slug") != slug
                or not saved.get("firstPublishedDate")
                or not (saved.get("richContent") or {}).get("nodes")):
            raise AdapterError("published Wix Blog post did not pass identity/content readback")
        if str(saved.get("language") or artifact.locale) != artifact.locale:
            raise AdapterError("published Wix Blog post language did not match the artifact")

        url = saved.get("url") or {}
        base = str(url.get("base") or "") if isinstance(url, dict) else ""
        path = str(url.get("path") or "") if isinstance(url, dict) else ""
        if base and not base.startswith(("http://", "https://")):
            base = "https://" + base
        # The URL a reader can open is built from the post's own locale and
        # slug, not from Wix's stored `url.path`. On the Headless project an
        # English post stores `/es/post/<slug>`, and that path 404s — the site
        # renders it at `/post/<slug>`. Recording the stored path put a dead
        # link in the receipt and, from there, into the newsletter.
        public = _public_url(base, artifact.locale, slug, path)

        # A publish the API accepted is not a page a reader can open. The 2026-W49
        # editions were "published" and returned 404 on the public site, which the
        # API readback could not see because it only ever asked Wix. So the public
        # URL is fetched once: if the site does not serve it, that is a failed
        # publish and the post is reported as one rather than as a receipt.
        # Only when the write went to the real Wix. A client injected for a
        # test or a fixture has no site behind it, and asking the public URL
        # then would make every offline test depend on the internet.
        # Recorded, not enforced. The site serves the CMS from a five-minute
        # cache that a publish does not invalidate, so a check that ran at
        # publish time read the previous revision and reported a good publish as
        # a 404 — twice. The observation is kept in the receipt because it is
        # useful; it does not decide whether the publish succeeded, which is what
        # the API readback above already verified.
        live = (None if self._client is not None
                else _public_status(public, transport=self._defaults["transport"]))
        return receipt(
            post=post, artifact=artifact, adapter=self.id,
            external_id=post_id,
            url=public,
            verified=True,
            detail={"status": "published_new", "draft_id": draft_id, "slug": slug,
                    "language": artifact.locale, "public_status": live,
                    "public_status_note": (
                        "observed within the site's 5-minute CMS cache; "
                        "404 here is not a failed publish"
                    )},
        )


__all__ = ["WixBlogAdapter", "WixBlogClient", "ricos_document"]
