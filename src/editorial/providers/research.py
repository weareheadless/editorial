"""Research: turn URLs, a local evidence bundle, or a topic into readable sources.

Nothing here invents a source. A page that cannot be read is reported and
excluded; the caller decides whether the remaining evidence is enough.

Two jobs live here, and they are different jobs:

- **Caller evidence.** The brief names the pages, or a bundle carries their text.
  That is the CrawlSEO shape: the destination already knows what to read.
- **Discovery.** The brief names a topic and no pages, because nobody has read
  the subject yet. ``DeepSeekDiscovery`` searches the open web for the pages that
  know, then reads each page's own text.

Discovery never supplies facts. It supplies *documents*; the verifier still
checks every quote against the text that was read, so a model's summary can never
become the evidence.
"""

from __future__ import annotations

import hashlib
import html
import ipaddress
import json
import re
import socket
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin, urlsplit

import httpx

from ..models import Brief, Source, utcnow
from . import llm


class ResearchError(RuntimeError):
    pass


DEEPSEEK_BASE_URL = "https://api.deepseek.com"
# Slow reasoning models get 30 minutes per provider for research/discovery.
DEFAULT_RESEARCH_TIMEOUT_SECONDS = 1800.0

# A URL list is short, but a reasoning model spends output tokens before it
# answers and those reasoning tokens count toward max_tokens; without a cap a
# metered provider reserves its whole context window. 24000 leaves reasoning
# room without asking for the full context.
DISCOVERY_MAX_TOKENS = 24000


def _post_json(url: str, payload: dict[str, Any], *, headers: dict[str, str], timeout: float) -> dict[str, Any]:
    """POST once, retrying only what a retry can fix.

    Search and Fetch are read-only and billed per successful request, so a 429
    or a 5xx is worth retrying; a 401/402/404 is not. The caller decides what a
    failure means for the post.
    """
    last: Exception | None = None
    for attempt in range(3):
        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=timeout)
            if response.status_code in {429, 500, 502, 503, 504}:
                last = ResearchError(f"{url} returned {response.status_code}")
                time.sleep(1 + attempt)
                continue
            if response.status_code != 200:
                raise ResearchError(
                    f"{url} returned {response.status_code}: {response.text[:200]}"
                )
            data = response.json()
            if not isinstance(data, dict):
                raise ResearchError(f"{url} returned no JSON object")
            return data
        except (httpx.HTTPError, ValueError) as exc:
            last = exc
            time.sleep(1 + attempt)
    raise ResearchError(f"{url} could not be reached: {last}")


class DeepSeekDiscovery:
    """Deep search for the pages that know the subject, then read their own text.

    ``deepseek_web_search`` with thinking enabled searches, opens pages and finds
    text across roughly twenty tool calls: that is the research step a news or
    how-to piece needs, and a single keyword query cannot match it. The model's
    *answer* is not used for anything, though. It only names the pages it read;
    each page is then fetched independently and its text stored, so
    ``verify.py`` keeps checking quotes literally against the page and no model
    summary can become the evidence.

    Fetch is used rather than editorial's own reader because several publishers
    (Grazia, Byrdie, WWD) answer a plain crawler with 403 and the Fetch API
    returns them as Markdown.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEEPSEEK_BASE_URL,
        model: str = "deepseek-flash",
        timeout: float = 60.0,
        research_timeout: float = DEFAULT_RESEARCH_TIMEOUT_SECONDS,
        per_query: int = 8,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.research_timeout = research_timeout
        self.per_query = max(1, per_query)

    @property
    def _headers(self) -> dict[str, str]:
        gateway = llm.gateway_config()
        if gateway is not None:
            return llm.gateway_headers(gateway[1])
        if not self.api_key:
            raise ResearchError(
                "DEEPSEEK_API_KEY is not set, so the editorial service cannot research a topic"
            )
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _tools_url(self, endpoint: str) -> str:
        gateway = llm.gateway_config()
        if gateway is not None:
            return f"{gateway[0]}/deepseek/v1/tools/{endpoint}"
        return f"{self.base_url}/v1/tools/{endpoint}"

    def _search(self, query: str, *, brief: Brief) -> list[dict[str, Any]]:
        data = _post_json(
            self._tools_url("search"),
            {
                "query": query,
                "count": self.per_query,
                "need_content": True,
                # The reason the piece exists, not the keyword alone. The search
                # API uses it to understand what the reader is looking for.
                "ori_question": (brief.topic.question or brief.topic.primary_keyword)[:128],
            },
            headers=self._headers,
            timeout=self.timeout,
        )
        rows = data.get("results")
        return [row for row in rows or [] if isinstance(row, dict)]

    def _fetch(self, url: str) -> tuple[str, str]:
        data = _post_json(
            self._tools_url("fetch"),
            {"url": url},
            headers=self._headers,
            timeout=self.timeout,
        )
        return str(data.get("title") or ""), str(data.get("content") or "")

    def queries(self, brief: Brief) -> list[str]:
        """One query per thing the piece must answer, not one keyword.

        The topic question, the keyword it is measured on, and one query per
        locale the site publishes: a Spanish reader's sources are not the
        English ones, and the writer needs both to write both.
        """
        topic = (brief.topic.question or brief.topic.primary_keyword).strip()
        queries: list[str] = []
        if topic:
            queries.append(topic)
        keyword = brief.topic.primary_keyword.strip()
        if keyword and keyword.lower() not in topic.lower():
            queries.append(keyword)
        if brief.business.location:
            queries.append(f"{topic} {brief.business.location}".strip())
        for locale in brief.locales[:2]:
            language = locale.split("-")[0]
            queries.append(f"{topic} lang:{language}")
        unique: list[str] = []
        for query in queries:
            query = re.sub(r"\s+", " ", query).strip()[:128]
            if query and query.lower() not in {item.lower() for item in unique}:
                unique.append(query)
        return unique[:4]

    def _research_prompt(self, brief: Brief) -> str:
        """What the researcher must find, as a contract.

        It is asked for pages, not prose: the writer is the only thing in this
        system allowed to write, and a research answer is not evidence.
        """
        audience = f" The reader is: {brief.business.audience}." if brief.business.audience else ""
        subjects = (
            " The site covers: " + "; ".join(brief.business.topics[:6]) + "."
            if brief.business.topics
            else ""
        )
        action = (
            f" The piece must deliver: {brief.requirements.action}."
            if brief.requirements.action
            else ""
        )
        languages = ", ".join(brief.locales)
        return (
            "You are the researcher for an editor. Find the pages that establish the "
            "concrete facts the piece will need: named people, named products or "
            "materials, exact figures, dates, and the words of the people involved. "
            "Search, open the pages, and read them.\n\n"
            "Do not write the piece, and do not summarise it. Return only a short list "
            "of the pages you actually read that carry those facts, one URL per line, "
            f"most useful first.{audience}{subjects}{action}\n\n"
            f"Write in and cite the languages the site publishes: {languages}.\n\n"
            f"Subject: {brief.topic.question or brief.topic.primary_keyword}\n"
            f"Angle: {brief.topic.angle}"
        )

    def _gateway_deep_search(
        self, payload: dict[str, Any], gateway: tuple[str, str]
    ) -> dict[str, Any]:
        base_url, token = gateway
        body = {key: value for key, value in payload.items() if key != "stream"}
        last: Exception | None = None
        for attempt in range(3):
            result = llm.gateway_chat_completion(
                base_url=base_url,
                token=token,
                model=llm.gateway_model("deepseek", self.model),
                body=body,
                timeout=self.research_timeout,
            )
            if result.status_code in {429, 500, 502, 503, 504}:
                last = ResearchError(f"gateway returned {result.status_code}")
                time.sleep(1 + attempt)
                continue
            if result.status_code != 200:
                raise ResearchError(
                    f"gateway returned {result.status_code}: {result.text[:200]}"
                )
            try:
                data = result.json()
            except ValueError as exc:
                raise ResearchError("gateway returned invalid JSON") from exc
            if not isinstance(data, dict):
                raise ResearchError("gateway returned no JSON object")
            return data
        raise ResearchError(f"chat/completions could not be reached: {last}")

    def _deep_search(self, brief: Brief) -> tuple[list[dict[str, Any]], list[str]]:
        """Pages the model searched for, opened and cited, in the order it used them."""
        payload = {
            "model": self.model,
            "thinking": {"type": "enabled"},
            "tools": [{"type": "deepseek_web_search"}],
            "messages": [{"role": "user", "content": self._research_prompt(brief)}],
            "stream": False,
        }
        try:
            gateway = llm.gateway_config()
            if gateway is not None:
                data = self._gateway_deep_search(payload, gateway)
            else:
                data = _post_json(
                    f"{self.base_url}/chat/completions",
                    payload,
                    headers=self._headers,
                    timeout=self.research_timeout,
                )
        except ResearchError as exc:
            return [], [str(exc)]
        choices = data.get("choices") or [{}]
        message = (choices[0] or {}).get("message") or {}
        title_by_url: dict[str, str] = {}
        published_by_url: dict[str, str] = {}

        def remember(url: str, title: str = "", published: str = "") -> None:
            if title and not title_by_url.get(url):
                title_by_url[url] = title
            if published and not published_by_url.get(url):
                published_by_url[url] = published

        opened: list[str] = []
        searched: list[str] = []
        for step in message.get("server_tool_calls") or []:
            for call in (step or {}).get("calls") or []:
                action = (call or {}).get("action") or {}
                if action.get("type") == "search":
                    for row in call.get("sources") or []:
                        url = str((row or {}).get("url") or "").strip()
                        if url:
                            remember(url, str(row.get("title") or ""), str(row.get("published_at") or ""))
                            searched.append(url)
                elif action.get("type") in {"open_page", "find_in_page", "read_link"}:
                    page = call.get("page") or {}
                    url = str(page.get("url") or action.get("url") or "").strip()
                    if url:
                        remember(url, str(page.get("title") or ""), str(page.get("published_at") or ""))
                        opened.append(url)
        cited: list[str] = []
        for annotation in message.get("annotations") or []:
            citation = annotation.get("url_citation") or {}
            url = str(citation.get("url") or "").strip()
            if url:
                remember(url, str(citation.get("title") or ""))
                cited.append(url)
        # Cited pages are the ones the researcher stood behind; opened pages it
        # read but did not cite come next, then what it merely saw in results.
        order: list[str] = []
        for url in cited + opened + searched:
            if url not in order:
                order.append(url)
        rows = [
            {
                "url": url,
                "title": title_by_url.get(url, ""),
                "date": published_by_url.get(url, ""),
            }
            for url in order
        ]
        return rows, []

    def discover(self, brief: Brief, *, limit: int = 8) -> tuple[list[Source], list[str]]:
        # A missing key is a host misconfiguration, not an empty search: it must
        # surface as an error, never as a post that quietly has no evidence.
        self._headers
        errors: list[str] = []
        candidates, research_errors = self._deep_search(brief)
        errors.extend(research_errors)
        rows_with_text: dict[str, str] = {}
        if not candidates:
            # Deep search found nothing worth reading. A plain query per angle is
            # the cheaper second attempt, and it sometimes carries page text.
            for query in self.queries(brief):
                try:
                    found = self._search(query, brief=brief)
                except ResearchError as exc:
                    errors.append(str(exc))
                    continue
                rows_with_text.update(
                    {
                        str(row.get("url") or ""): str(row.get("content") or "")
                        for row in found
                        if row.get("url")
                    }
                )
                candidates.extend(found)
            if not candidates:
                return [], errors or ["the research step found no pages for this topic"]
        for row in candidates:
            url = str(row.get("url") or "").strip()
            if url and row.get("content"):
                rows_with_text.setdefault(url, str(row.get("content") or ""))

        sources: list[Source] = []
        seen: set[str] = set()
        for row in candidates:
            if len(sources) >= limit:
                break
            url = str(row.get("url") or "").strip()
            if not url or url in seen:
                continue
            seen.add(url)
            if not _public_host(url):
                errors.append(f"refusing to read non-public URL: {url}")
                continue
            title = str(row.get("title") or "")
            published = str(row.get("date") or "")[:32]
            text = _clean(rows_with_text.get(url, ""))
            if len(text) < 400:
                try:
                    fetched_title, markdown = self._fetch(url)
                except ResearchError as exc:
                    errors.append(str(exc))
                    continue
                title = title or fetched_title
                text = _clean(markdown)
            if len(text) < 400:
                errors.append(f"no readable text at {url}")
                continue
            sources.append(
                Source(
                    id="src_" + str(abs(hash(url)) % (10**10)),
                    url=url,
                    final_url=url,
                    title=title[:300] or urlsplit(url).path.rsplit("/", 1)[-1],
                    publisher=urlsplit(url).hostname or "",
                    published_at=published,
                    fetched_at=utcnow().isoformat(),
                    sha256="sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    text=text,
                    passages=_passages(text, f"{brief.topic.question} {title}"),
                )
            )
            if len(sources) >= limit:
                break
        return sources, errors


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


def gather(
    brief: Brief,
    *,
    limit: int = 8,
    discovery: DeepSeekDiscovery | None = None,
) -> tuple[list[Source], list[str]]:
    """Return sources and the errors for evidence that could not be read.

    A caller that names pages is answered with those pages. A caller that names
    only a topic — an owner asking for an article, with nobody having read the
    subject yet — is answered by discovery. Never both by accident: re-measuring
    what the destination already established is the caller's decision, not this
    function's.
    """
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
    if not brief.evidence.bundle_path and not brief.evidence.source_urls:
        if discovery is None:
            raise ResearchError(
                "this brief names no pages and discovery is not configured; "
                "set DEEPSEEK_API_KEY or send source_urls/bundle_path"
            )
        discovered, discovery_errors = discovery.discover(brief, limit=limit)
        errors.extend(discovery_errors)
        for source in discovered:
            key = source.url or source.id
            if key not in seen:
                seen.add(key)
                sources.append(source)
    unique: dict[str, Source] = {}
    for source in sources:
        key = source.sha256 or source.url or source.id
        unique.setdefault(key, source)
    return list(unique.values())[:limit], errors


def build_discovery(settings: Any) -> DeepSeekDiscovery | None:
    """The discovery provider, or none when this host has no search credential.

    ``None`` is not a degraded mode: a brief that names its own pages needs no
    discovery, and a brief that names only a topic fails loudly in ``gather``.
    """
    api_key = str(getattr(settings, "deepseek_api_key", "") or "").strip()
    if not api_key and llm.gateway_config() is None:
        return None
    return DeepSeekDiscovery(
        api_key=api_key,
        base_url=str(getattr(settings, "deepseek_base_url", DEEPSEEK_BASE_URL)),
        model=str(getattr(settings, "deepseek_model", "deepseek-flash")),
        research_timeout=float(
            getattr(settings, "llm_timeout_seconds", DEFAULT_RESEARCH_TIMEOUT_SECONDS)
        ),
    )


class ChatDiscovery(DeepSeekDiscovery):
    """Discovery through the shared provider chain instead of DeepSeek's tools.

    DeepSeek's `tools/search` and `tools/fetch` are a single account: when that
    balance is out, a topic-only brief can neither search nor read and the week
    is lost — which is what happened to the 2026-11-30 run. This asks the same
    question over the ordinary chat protocol and accepts the same answer, a list
    of URLs, then fetches each page locally with the reader the other providers
    already use.

    It is weaker than DeepSeek's own grounded search and says so: the URLs are a
    model's suggestion, but the *text* is still read from the page, so the quote
    verifier's guarantee is unchanged. A model that names a page which does not
    exist costs a failed fetch, not an unverified claim.
    """

    def discover(
        self, brief: Brief, *, limit: int = 8
    ) -> tuple[list[Source], list[str]]:
        errors: list[str] = []
        seen: set[str] = set()
        found: list[str] = []
        for query in self.queries(brief):
            try:
                data, _provider = llm.chat(
                    system=(
                        "You find primary sources for a researcher. Return only URLs, "
                        "one per line, most authoritative first. No commentary, no "
                        "markdown, no numbering."
                    ),
                    user=self._research_prompt(brief) + f"\n\nSearch for: {query}",
                    payload={
                        "temperature": 0.2,
                        "max_tokens": DISCOVERY_MAX_TOKENS,
                    },
                    timeout=self.research_timeout,
                )
                answer = str(
                    (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                )
            except llm.LLMUnavailable as exc:
                errors.append(str(exc))
                continue
            for match in re.findall(r"https?://[^\s<>\"')]+", answer):
                url = match.rstrip(".,;:")
                if url and url not in seen:
                    seen.add(url)
                    found.append(url)
            if len(found) >= limit:
                break
        sources: list[Source] = []
        for url in found[:limit]:
            if len(sources) >= limit:
                break
            try:
                sources.append(fetch_source(url))
            except ResearchError as exc:
                errors.append(str(exc))
        return sources, errors


def build_discovery_chain(settings: Any) -> DeepSeekDiscovery | None:
    """Discovery over DeepSeek when it has a key, else over the provider chain.

    One host credential covers every tenant either way; a tenant is never given
    a research key. This only decides *which* host credential asks the question.
    """
    direct = build_discovery(settings)
    if direct is not None:
        return direct
    if not llm.chain():
        return None
    return ChatDiscovery(
        api_key="chain",
        base_url="",
        model="",
        research_timeout=float(
            getattr(settings, "llm_timeout_seconds", DEFAULT_RESEARCH_TIMEOUT_SECONDS)
        ),
    )
