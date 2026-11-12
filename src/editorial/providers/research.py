"""Research: turn URLs or a local evidence bundle into readable sources.

Nothing here invents a source. A page that cannot be fetched is reported and
excluded; the caller decides whether the remaining evidence is enough.
"""

from __future__ import annotations

import hashlib
import html
import ipaddress
import json
import re
import socket
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin, urlsplit

import httpx

from ..models import Brief, Source, utcnow


class ResearchError(RuntimeError):
    pass


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hidden = 0
        self.parts: list[str] = []
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "nav", "header", "footer", "noscript", "svg", "form"}:
            self.hidden += 1
        if tag == "title":
            self._in_title = True
        if tag in {"p", "div", "article", "section", "h1", "h2", "h3", "li", "br", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "nav", "header", "footer", "noscript", "svg", "form"}:
            self.hidden = max(0, self.hidden - 1)
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self.hidden:
            self.parts.append(data)


def _public_host(url: str) -> bool:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    if parsed.username or parsed.password or parsed.port not in {None, 80, 443}:
        return False
    try:
        addresses = socket.getaddrinfo(parsed.hostname, None)
    except OSError:
        return False
    return bool(addresses) and all(
        ipaddress.ip_address(entry[4][0]).is_global for entry in addresses
    )


def _clean(text: str) -> str:
    text = html.unescape(text).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _passages(text: str, topic: str, limit: int = 6) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if len(p.strip()) >= 120]
    terms = {t for t in re.findall(r"[a-z0-9]{4,}", topic.lower())}
    ranked = sorted(
        paragraphs,
        key=lambda p: sum(1 for term in terms if term in p.lower()),
        reverse=True,
    )
    chosen = [p[:900] for p in ranked[:limit]]
    return chosen or [text[:900]]


def _source_from_html(url: str, body: str, content_type: str) -> Source:
    parser = _Text()
    parser.feed(body)
    text = _clean("\n".join(parser.parts))
    if len(text) < 200:
        raise ResearchError(f"no readable text at {url}")
    title = _clean(parser.title) or urlsplit(url).path.rsplit("/", 1)[-1]
    published = ""
    match = re.search(r'"datePublished"\s*:\s*"([^"]+)"', body)
    if match:
        published = match.group(1)[:32]
    return Source(
        id="src_" + str(abs(hash(url)) % (10**10)),
        url=url,
        final_url=url,
        title=title[:300],
        published_at=published,
        fetched_at=utcnow().isoformat(),
        sha256="sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest(),
        text=text,
        passages=_passages(text, title),
    )


def fetch_source(url: str, *, timeout: float = 12.0, max_bytes: int = 2_500_000) -> Source:
    if not _public_host(url):
        raise ResearchError(f"refusing to fetch non-public URL: {url}")
    current = url
    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        for _ in range(4):
            try:
                with client.stream(
                    "GET",
                    current,
                    headers={"User-Agent": "Editorial/0.1 (source verification)"},
                ) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        target = urljoin(current, response.headers.get("location", ""))
                        if not _public_host(target):
                            raise ResearchError(f"redirect left the public web: {target}")
                        current = target
                        continue
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").lower()
                    if "html" not in content_type and "text" not in content_type:
                        raise ResearchError(f"unsupported content type at {current}: {content_type}")
                    raw = bytearray()
                    for chunk in response.iter_bytes(8192):
                        raw.extend(chunk)
                        if len(raw) > max_bytes:
                            raise ResearchError(f"source is too large: {current}")
            except httpx.HTTPError as exc:
                raise ResearchError(f"could not fetch {current}: {exc}") from exc
            source = _source_from_html(current, raw.decode("utf-8", "replace"), content_type)
            return source
    raise ResearchError(f"too many redirects: {url}")


def sources_from_bundle(path: str) -> list[Source]:
    file = Path(path)
    if not file.is_file():
        raise ResearchError(f"evidence bundle not found: {path}")
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ResearchError(f"evidence bundle is not JSON: {exc}") from exc
    rows = data.get("sources") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ResearchError("evidence bundle must be a list or {'sources': [...]}")
    sources = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        text = _clean(str(row.get("text") or row.get("body") or ""))
        if len(text) < 120:
            continue
        url = str(row.get("url") or "")
        title = str(row.get("title") or "").strip()
        sources.append(
            Source(
                id=str(row.get("id") or f"src_bundle_{index}"),
                url=url,
                final_url=url,
                title=title[:300],
                publisher=str(row.get("publisher") or ""),
                published_at=str(row.get("published_at") or ""),
                fetched_at=utcnow().isoformat(),
                sha256="sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest(),
                text=text,
                passages=_passages(text, f"{title} {text[:200]}"),
            )
        )
    return sources


def gather(brief: Brief, *, limit: int = 8) -> tuple[list[Source], list[str]]:
    """Return sources and the errors for evidence that could not be read."""
    sources: list[Source] = []
    errors: list[str] = []
    if brief.evidence.bundle_path:
        try:
            sources.extend(sources_from_bundle(brief.evidence.bundle_path))
        except ResearchError as exc:
            errors.append(str(exc))
    seen = {s.url for s in sources if s.url}
    for url in brief.evidence.source_urls:
        if url in seen:
            continue
        try:
            sources.append(fetch_source(url))
            seen.add(url)
        except ResearchError as exc:
            errors.append(str(exc))
    unique: dict[str, Source] = {}
    for source in sources:
        key = source.sha256 or source.url or source.id
        unique.setdefault(key, source)
    return list(unique.values())[:limit], errors
