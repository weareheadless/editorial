"""The operator's console: what the pipeline did, for whoever runs it.

Editorial is an HTTP API behind a bearer token and has no page of its own. The
people who run it still need three things that sqlite was the only answer to:
what is in the queue, why a post was refused, and the trace of one generation.
This is that view — server-rendered, behind the same token registry as the API,
scoped to the tenants a token may name, and read-only on purpose. Nothing here
decides or changes a post; approve, cancel and retry stay on the API, where
each one records who asked.

The console is mounted in the same process as the service (`/console`), so it
reads what the worker writes without a second deployment or a second database.
"""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from .config import Settings, Token
from .prompts import PARTS, Prompts
from .service import Caller, NotFound, PermissionDenied

COOKIE = "editorial_console"

# The states a reader cares about, in the order a life goes, so two posts in the
# same state sort together and an empty queue is visibly empty.
STATE_ORDER = [
    "queued",
    "researching",
    "planning",
    "drafting",
    "verifying",
    "ready",
    "awaiting_approval",
    "publishing",
    "published",
    "held",
    "failed",
    "cancelled",
]

CSS = """
:root{color-scheme:light dark;--bg:#fff;--panel:#f6f6f7;--line:#ddd;--ink:#16161a;--mute:#6b6b76;
--good:#1a7f4b;--bad:#b3261e;--warn:#8a5a00;--accent:#2b4b8f}
@media (prefers-color-scheme:dark){:root{--bg:#101013;--panel:#17171c;--line:#2b2b33;--ink:#e8e8ee;
--mute:#9a9aa8;--good:#5cc98b;--bad:#ff8b80;--warn:#e0b055;--accent:#8fb3ff}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
a{color:var(--accent)}
header{display:flex;gap:18px;align-items:baseline;flex-wrap:wrap;padding:14px 22px;border-bottom:1px solid var(--line)}
header b{font-size:15px;letter-spacing:.2px}
header nav a{margin-right:14px;text-decoration:none;color:var(--mute)}
header nav a[aria-current]{color:var(--ink);font-weight:600}
header .who{margin-left:auto;color:var(--mute);font-size:12px}
main{padding:22px;max-width:1180px}
h1{font-size:19px;margin:0 0 4px}
h2{font-size:13px;margin:26px 0 8px;color:var(--mute);text-transform:uppercase;letter-spacing:.06em}
p.lede{color:var(--mute);margin:0 0 18px}
table{border-collapse:collapse;width:100%;font-size:13px}
th{text-align:left;font-weight:600;color:var(--mute);padding:6px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
tr:hover td{background:var(--panel)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
td.clip{max-width:620px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
/* A phone is a real place to read this: a wide table scrolls inside itself
   instead of pushing the page sideways. */
@media (max-width:760px){table{display:block;overflow-x:auto;white-space:nowrap}td.clip{max-width:none;white-space:normal;min-width:180px}main{padding:14px}}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
.chip{display:inline-block;padding:1px 7px;border-radius:999px;border:1px solid var(--line);font-size:11.5px;white-space:nowrap}
.chip.s-good{color:var(--good);border-color:var(--good)}
.chip.s-bad{color:var(--bad);border-color:var(--bad)}
.chip.s-warn{color:var(--warn);border-color:var(--warn)}
.chip.s-live{color:var(--accent);border-color:var(--accent)}
.stats{display:flex;gap:10px;flex-wrap:wrap;margin:0 0 8px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:104px}
.stat b{display:block;font-size:20px;font-variant-numeric:tabular-nums}
.stat span{color:var(--mute);font-size:12px}
.filters{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:0 0 12px}
.filters a{text-decoration:none;padding:2px 8px;border:1px solid var(--line);border-radius:999px;font-size:12px;color:var(--mute)}
.filters a[aria-current]{color:var(--ink);border-color:var(--ink)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:0 0 14px}
.panel h3{margin:0 0 8px;font-size:12px;color:var(--mute);text-transform:uppercase;letter-spacing:.06em}
.panel p{margin:0 0 8px}
.err{color:var(--bad);white-space:pre-wrap;word-break:break-word}
.muted{color:var(--mute)}
pre{overflow:auto;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px;font-size:12px}
details summary{cursor:pointer;color:var(--mute);font-size:12px}
form.login{max-width:360px;margin:60px auto}
form.login input{width:100%;padding:9px 11px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--ink)}
form.login button{margin-top:10px;padding:9px 14px;border-radius:8px;border:0;background:var(--accent);color:#fff;font-weight:600}
.empty{color:var(--mute);padding:18px 0}
"""


def _e(value: Any) -> str:
    return escape("" if value is None else str(value), quote=True)


def _when(value: Any) -> str:
    text = str(value or "")
    if not text:
        return "—"
    return _e(text[:16].replace("T", " "))


def _short(value: Any, limit: int = 80) -> str:
    text = " ".join(str(value or "").split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return _e(text)


def _json(value: Any, limit: int = 400) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(value)
    return _short(text, limit)


def _token_of(request: Request) -> Token | None:
    """The console's bearer, from the cookie the login form set or a header."""
    settings: Settings = request.app.state.settings
    raw = (request.cookies.get(COOKIE) or "").strip()
    if not raw:
        raw = (request.headers.get("authorization") or "").removeprefix("Bearer ").strip()
    return settings.token(raw) if raw else None


def _caller_of(request: Request) -> Caller | None:
    token = _token_of(request)
    if token is None or "read" not in token.scopes:
        return None
    return Caller.from_token(token)


def _visible(caller: Caller) -> frozenset[str] | None:
    """The tenants this caller may see, or None for every tenant."""
    if "*" in caller.tenants:
        return None
    return frozenset(caller.tenants | {caller.tenant})


def _allowed(caller: Caller, tenant: str) -> bool:
    visible = _visible(caller)
    return visible is None or tenant in visible


def _chip(state: str) -> str:
    tone = {
        "published": "s-good",
        "ready": "s-live",
        "awaiting_approval": "s-warn",
        "held": "s-warn",
        "failed": "s-bad",
        "cancelled": "s-bad",
    }.get(state, "")
    return f'<span class="chip {tone}">{_e(state)}</span>'


def _login_page(message: str = "") -> HTMLResponse:
    alert = "" if not message else f'<p class="err">{_e(message)}</p>'
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>sign in · editorial</title><style>{CSS}</style></head><body>
<form class="login" method="post" action="/console/login">
<h1>Editorial console</h1>
<p class="lede">Read-only view of the pipeline. Paste the token you were given.</p>
{alert}
<input type="password" name="token" autocomplete="current-password" placeholder="bearer token" autofocus>
<button type="submit">Open</button></form></body></html>"""
    return HTMLResponse(html, status_code=200 if not message else 401)


def _page(*, title: str, body: str, active: str, caller: Caller) -> HTMLResponse:
    visible = _visible(caller)
    scope = "every tenant" if visible is None else ", ".join(sorted(visible))
    nav = "".join(
        f'<a href="{href}"{" aria-current" if name == active else ""}>{label}</a>'
        for name, href, label in (
            ("overview", "/console", "Overview"),
            ("posts", "/console/posts", "Posts"),
            ("queue", "/console/queue", "Queue"),
            ("prompts", "/console/prompts", "Prompts"),
        )
    )
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)} · editorial</title><style>{CSS}</style></head>
<body><header><b>editorial</b><nav>{nav}</nav>
<span class="who">{_e(caller.identity)} · {_e(scope)}</span></header>
<main>{body}</main></body></html>"""
    return HTMLResponse(html)


def _question(post: dict[str, Any]) -> str:
    """What the piece is about, from whichever field the caller filled in.

    A brief names its subject in `topic.question` when it has one, but a social
    post carries its subject in `notes` or `angle`, and a lane that only knows
    the angle should still read as something other than "(no question)".
    """
    brief = post.get("brief") or {}
    topic = brief.get("topic") or {}
    for key in ("question", "notes", "angle"):
        text = str(topic.get(key) or "").strip()
        if text:
            return text
    for section, keys in (
        ("social", ("headline", "subject", "topic")),
        ("requirements", ("action", "why_now")),
        ("business", ("name",)),
    ):
        block = brief.get(section) or {}
        for key in keys:
            text = str(block.get(key) or "").strip()
            if text:
                return text
    return "(no question)"


class _NeedsLogin(Exception):
    """Raised instead of a 401 so a browser gets the form, not JSON."""


def build_console() -> APIRouter:
    router = APIRouter(prefix="/console", include_in_schema=False)

    @router.get("/login")
    def login_form() -> HTMLResponse:
        return _login_page()

    @router.post("/login")
    async def login(request: Request) -> Any:
        settings: Settings = request.app.state.settings
        form = await request.form()
        raw = str(form.get("token") or "").strip()
        token = settings.token(raw)
        if token is None or "read" not in token.scopes:
            return _login_page("That token is not one this service knows.")
        response = RedirectResponse("/console", status_code=303)
        response.set_cookie(COOKIE, raw, httponly=True, samesite="strict", path="/console")
        return response

    @router.get("/logout")
    def logout() -> Any:
        response = RedirectResponse("/console/login", status_code=303)
        response.delete_cookie(COOKIE, path="/console")
        return response

    def require(request: Request) -> Caller:
        caller = _caller_of(request)
        if caller is None:
            raise _NeedsLogin()
        return caller

    @router.get("", response_class=HTMLResponse)
    def overview(request: Request) -> Any:
        try:
            caller = require(request)
        except _NeedsLogin:
            return RedirectResponse("/console/login", status_code=303)
        store = request.app.state.store
        visible = _visible(caller)

        totals: dict[str, int] = {}
        per_tenant: dict[str, dict[str, Any]] = {}
        for row in store.tenant_states():
            if visible is not None and row["tenant"] not in visible:
                continue
            totals[row["state"]] = totals.get(row["state"], 0) + int(row["n"])
            entry = per_tenant.setdefault(row["tenant"], {"states": {}, "last": ""})
            entry["states"][row["state"]] = int(row["n"])
            entry["last"] = max(entry["last"], str(row.get("last") or ""))

        jobs = [job for job in store.jobs() if visible is None or job["tenant"] in visible]
        recent = [
            post
            for post in store.list_posts(limit=200)
            if visible is None or post["tenant"] in visible
        ][:15]

        stats = "".join(
            f'<div class="stat"><b>{totals.get(state, 0)}</b><span>{state}</span></div>'
            for state in ("ready", "held", "failed", "published")
        )
        stats += f'<div class="stat"><b>{len(jobs)}</b><span>in the queue</span></div>'

        ordered = sorted(
            per_tenant.items(),
            key=lambda item: -(
                item[1]["states"].get("ready", 0) + item[1]["states"].get("held", 0)
            ),
        )
        fleet_rows = []
        for tenant, entry in ordered:
            states = entry["states"]
            fleet_rows.append(
                "<tr>"
                f'<td><a href="/console/posts?tenant={_e(tenant)}">{_e(tenant)}</a></td>'
                f'<td class="num">{states.get("ready", 0)}</td>'
                f'<td class="num">{states.get("held", 0)}</td>'
                f'<td class="num">{states.get("failed", 0)}</td>'
                f'<td class="num">{states.get("published", 0)}</td>'
                f'<td class="muted">{_when(entry["last"])}</td></tr>'
            )
        latest_rows = [
            "<tr>"
            f'<td>{_chip(post["state"])}</td>'
            f'<td class="clip"><a href="/console/post/{_e(post["id"])}">{_short(_question(post), 120)}</a></td>'
            f'<td class="muted">{_e(post["tenant"])}</td>'
            f'<td class="muted">{_when(post["updated_at"])}</td></tr>'
            for post in recent
        ]

        fleet = "".join(fleet_rows) or '<tr><td colspan="6" class="empty">No posts yet.</td></tr>'
        latest = "".join(latest_rows) or '<tr><td colspan="4" class="empty">Nothing here yet.</td></tr>'
        body = f"""<h1>Overview</h1>
<p class="lede">Every tenant this token can see, from the service's own database.</p>
<div class="stats">{stats}</div>
<h2>Per tenant</h2>
<table><thead><tr><th>Tenant</th><th class="num">Ready</th><th class="num">Held</th>
<th class="num">Failed</th><th class="num">Published</th><th>Last activity</th></tr></thead>
<tbody>{fleet}</tbody></table>
<h2>Latest</h2>
<table><thead><tr><th>State</th><th>Piece</th><th>Tenant</th><th>Updated</th></tr></thead>
<tbody>{latest}</tbody></table>"""
        return _page(title="Overview", body=body, active="overview", caller=caller)

    @router.get("/posts", response_class=HTMLResponse)
    def posts(request: Request) -> Any:
        try:
            caller = require(request)
        except _NeedsLogin:
            return RedirectResponse("/console/login", status_code=303)
        store = request.app.state.store
        visible = _visible(caller)
        params = request.query_params
        tenant = (params.get("tenant") or "").strip()
        state = (params.get("state") or "").strip()
        if tenant and not _allowed(caller, tenant):
            tenant = ""

        rows = [
            post
            for post in store.list_posts(tenant=tenant, state=state, limit=60)
            if visible is None or post["tenant"] in visible
        ]
        tenants = sorted(
            {
                row["tenant"]
                for row in store.tenant_states()
                if visible is None or row["tenant"] in visible
            }
        )

        prefix = f"tenant={tenant}&" if tenant else ""
        state_links = [
            f'<a href="/console/posts?{prefix}"{" aria-current" if not state else ""}>all</a>'
        ]
        for name in STATE_ORDER:
            current = " aria-current" if name == state else ""
            state_links.append(
                f'<a href="/console/posts?{prefix}state={name}"{current}>{name}</a>'
            )
        tenant_links = ""
        if len(tenants) > 1:
            suffix = f"&state={state}" if state else ""
            tenant_links = "".join(
                f'<a href="/console/posts?tenant={_e(name)}{suffix}"'
                f'{" aria-current" if name == tenant else ""}>{_e(name)}</a>'
                for name in tenants
            )

        listing = [
            "<tr>"
            f'<td>{_chip(post["state"])}</td>'
            f'<td class="clip"><a href="/console/post/{_e(post["id"])}">{_short(_question(post), 120)}</a>'
            f'<div class="muted mono">{_e(post["id"])}</div></td>'
            f'<td class="muted">{_e(post["tenant"])}</td>'
            f'<td class="muted">{_when(post["updated_at"])}</td></tr>'
            for post in rows
        ]
        body_rows = "".join(listing) or '<tr><td colspan="4" class="empty">Nothing in this state.</td></tr>'
        tenant_filter = "" if not tenant_links else f'<div class="filters">{tenant_links}</div>'
        body = f"""<h1>Posts</h1>
<p class="lede">Newest first. {len(rows)} shown (at most 60; narrow it by state or tenant).</p>
<div class="filters">{"".join(state_links)}</div>
{tenant_filter}
<table><thead><tr><th>State</th><th>Piece</th><th>Tenant</th><th>Updated</th></tr></thead>
<tbody>{body_rows}</tbody></table>"""
        return _page(title="Posts", body=body, active="posts", caller=caller)

    @router.get("/post/{post_id}", response_class=HTMLResponse)
    def post_detail(post_id: str, request: Request) -> Any:
        try:
            caller = require(request)
        except _NeedsLogin:
            return RedirectResponse("/console/login", status_code=303)
        service = request.app.state.service
        store = request.app.state.store
        try:
            found = service.get_post(post_id, caller)
        except (NotFound, PermissionDenied, KeyError):
            html = (
                f'<!doctype html><html lang="en"><meta charset="utf-8"><style>{CSS}</style>'
                '<main><h1>Not found</h1><p class="lede">No post here by that id, or not one '
                'this token may see.</p><p><a href="/console/posts">Back to posts</a></p></main></html>'
            )
            return HTMLResponse(html, status_code=404)

        envelope = service.envelope(post_id, caller)
        events = store.events(post_id)
        job = store.job_for_post(post_id)
        brief = found.brief

        # Why it is where it is: the error, the refusal, what the checks found.
        reasons: list[str] = []
        if found.error:
            reasons.append(f'<p class="err">{_e(found.error)}</p>')
        if found.refusal:
            reasons.append(
                '<p><b>Refused</b> <span class="mono">'
                f"{_e(json.dumps(found.refusal, ensure_ascii=False, default=str))}</span></p>"
            )
        evidence = found.evidence or {}
        if evidence:
            counts = (
                f'supported {int(evidence.get("supported") or 0)} · '
                f'unassessed {int(evidence.get("unassessed") or 0)} · '
                f'unsupported {int(evidence.get("unsupported") or 0)}'
            )
            reasons.append(
                f'<p>Evidence: <b>{_e(evidence.get("status") or "—")}</b> — {counts}</p>'
            )
            needs = evidence.get("needs_input") or []
            if needs:
                need_rows = []
                for need in needs[:20]:
                    need = need or {}
                    need_rows.append(
                        f'<tr><td class="mono">{_e(need.get("quote_status") or "—")}</td>'
                        f'<td>{_short(need.get("why"), 240)}</td></tr>'
                    )
                reasons.append(
                    '<table><thead><tr><th>Quote</th><th>What is missing</th></tr></thead>'
                    f'<tbody>{"".join(need_rows)}</tbody></table>'
                )
        source = found.evidence_source or {}
        if source:
            pins = {
                key: value
                for key, value in (source.get("pins") or {}).items()
                if not isinstance(value, (dict, list))
            }
            pins_text = ", ".join(f"{key} {value}" for key, value in pins.items()) or "—"
            expired = " · expired" if source.get("expired") else ""
            reasons.append(
                '<p class="muted">Composed from '
                f'<span class="mono">{_e(str(source.get("hash") or "")[:24])}</span> · '
                f'pins {_e(pins_text)} · passages {int(source.get("passages") or 0)}{expired}</p>'
            )
            gaps = source.get("gaps") or []
            if gaps:
                gap_text = ", ".join(
                    f'<span class="mono">{_e(str((gap or {}).get("field") or gap))}</span>'
                    for gap in gaps
                )
                reasons.append(f'<p class="muted">Gaps: {gap_text}</p>')
        if not reasons:
            reasons.append('<p class="muted">Nothing reported. The post has not stopped.</p>')

        artifacts_html: list[str] = []
        for locale_code in sorted(found.artifacts):
            artifact = service.artifact(post_id, locale_code, caller)
            claims = artifact.claims or []
            claim_rows = []
            for claim in claims[:80]:
                # Older artifacts stored the statement itself in ``quote``;
                # repeating it as evidence is noise, not provenance.
                quote_text = "" if claim.quote.strip() == claim.text.strip() else claim.quote
                claim_rows.append(
                    f'<tr><td>{_e(claim.support)}</td>'
                    f'<td class="mono">{_e(claim.quote_status)}</td>'
                    f'<td>{_short(claim.text, 170)}</td>'
                    f'<td class="muted">{_short(quote_text, 120) or "—"}</td>'
                    f'<td class="mono">{_e(claim.source_id)}</td></tr>'
                )
            source_rows = []
            for item in artifact.sources or []:
                source_rows.append(
                    f'<tr><td class="mono">{_e(item.id)}</td>'
                    f'<td><a href="{_e(item.url)}" target="_blank" rel="noreferrer">'
                    f"{_short(item.title or item.url, 70)}</a></td>"
                    f'<td class="num">{len(item.passages or [])}</td></tr>'
                )
            claims_table = ""
            if claim_rows:
                claims_table = (
                    '<table><thead><tr><th>Support</th><th>Quote</th><th>Claim</th>'
                    '<th>Quote text</th><th>Source</th></tr></thead>'
                    f'<tbody>{"".join(claim_rows)}</tbody></table>'
                )
            sources_table = ""
            if source_rows:
                sources_table = (
                    '<h3 style="margin-top:18px">Sources</h3>'
                    '<table><thead><tr><th>Id</th><th>Document</th>'
                    '<th class="num">Passages</th></tr></thead>'
                    f'<tbody>{"".join(source_rows)}</tbody></table>'
                )
            role = "" if artifact.role != "localisation" else (
                f' · localisation of <span class="mono">{_e(str(artifact.parent_hash)[:22])}</span>'
            )
            # What it actually wrote: the body for an article, the sections for a
            # guide, the strings for a social post. An operator looking at a
            # refusal needs the draft, not just its status.
            written = artifact.body_markdown or ""
            if not written:
                sections = (artifact.document or {}).get("sections") or []
                blocks = []
                for section in sections:
                    if not isinstance(section, dict):
                        continue
                    blocks.append(f"## {section.get('heading') or ''}")
                    for paragraph in section.get("paragraphs") or []:
                        text = paragraph.get("text") if isinstance(paragraph, dict) else paragraph
                        blocks.append(str(text or ""))
                written = "\n\n".join(blocks)
            preview = ""
            if written.strip():
                words = len(written.split())
                preview = (
                    f'<details style="margin-top:10px"><summary>What it wrote · {words} words</summary>'
                    f"<pre>{_e(written[:6000])}</pre></details>"
                )
            elif artifact.social is not None:
                social = artifact.social
                written = "\n\n".join(
                    part
                    for part in (
                        f"kicker: {social.kicker}" if social.kicker else "",
                        f"headline: {social.headline}" if social.headline else "",
                        f"subline: {social.subline}" if social.subline else "",
                        social.caption or "",
                    )
                    if part
                )
                preview = (
                    '<details style="margin-top:10px"><summary>The cover and its caption</summary>'
                    f"<pre>{_e(written[:6000])}</pre></details>"
                )
            elif artifact.document:
                document_json = json.dumps(
                    artifact.document, ensure_ascii=False, indent=1, default=str
                )
                preview = (
                    '<details style="margin-top:10px"><summary>Document</summary>'
                    f"<pre>{_e(document_json[:6000])}</pre></details>"
                )
            artifacts_html.append(
                f'<div class="panel"><h3>{_e(locale_code)} · {_e(artifact.deliverable)}{role}</h3>'
                f'<p><b>{_e(artifact.title or "(untitled)")}</b> {_chip(artifact.status)} '
                f'<span class="mono muted">{_e(str(artifact.content_hash)[:22])}</span></p>'
                f'<p class="muted">{_e(artifact.meta_description or "")}</p>'
                f"{preview}{claims_table}{sources_table}</div>"
            )

        trace_rows = []
        for event in events:
            trace_rows.append(
                "<tr>"
                f'<td class="muted mono">{_when(event.get("at"))}</td>'
                f'<td class="mono">{_e(event.get("type"))}</td>'
                f'<td>{_json(event.get("data") or {}, 240)}</td></tr>'
            )

        receipt_rows = []
        for receipt in found.receipts or []:
            receipt_rows.append(
                f'<tr><td class="mono">{_e(receipt.locale)}</td>'
                f'<td>{_short(receipt.adapter, 40)}</td>'
                f'<td>{_short(receipt.external_id or receipt.url, 60)}</td>'
                f'<td class="mono">{_e(str(receipt.revision)[:20])}</td>'
                f'<td class="muted">{_when(receipt.at)}</td></tr>'
            )
        delivery_block = ""
        if receipt_rows:
            delivery_block = (
                '<table><thead><tr><th>Locale</th><th>Adapter</th><th>Where</th>'
                '<th>Revision</th><th>When</th></tr></thead>'
                f'<tbody>{"".join(receipt_rows)}</tbody></table>'
            )
        else:
            delivery_block = (
                '<p class="empty">No receipt. Nothing was delivered for this post.</p>'
            )

        job_block = ""
        if job:
            job_error = ""
            if job["error"]:
                job_error = f'<p class="err">{_e(job["error"])}</p>'
            job_block = (
                '<div class="panel"><h3>Queue</h3>'
                f'<p class="mono">{_e(job["state"])} · attempt {int(job["attempts"])} · '
                f'available {_when(job["available_at"])} · '
                f'lease {_when(job["lease_until"])}</p>{job_error}</div>'
            )

        trace_block = ""
        if trace_rows:
            trace_block = (
                '<table><thead><tr><th>When</th><th>Event</th><th>Data</th></tr></thead>'
                f'<tbody>{"".join(trace_rows)}</tbody></table>'
            )
        else:
            trace_block = '<p class="empty">No events recorded.</p>'

        subject = _question(brief.model_dump(mode="json"))
        if subject == "(no question)" and found.artifacts:
            first = service.artifact(post_id, sorted(found.artifacts)[0], caller)
            subject = first.title or subject
        heading = _short(subject, 160)
        brief_json = _e(
            json.dumps(brief.model_dump(mode="json"), ensure_ascii=False, indent=2, default=str)[:12000]
        )
        body = f"""<h1>{heading}</h1>
<p class="lede">{_chip(envelope["state"])} <span class="muted">{_e(found.tenant)} ·
{_e(envelope.get("outcome") or "")}</span> <span class="mono muted">{_e(post_id)}</span>
· created {_when(found.created_at)} · updated {_when(found.updated_at)}</p>
<h2>Why it is where it is</h2><div class="panel">{"".join(reasons)}</div>
{job_block}
<h2>Artifacts</h2>{"".join(artifacts_html) or '<p class="empty">No artifact. Nothing was written.</p>'}
<h2>Delivery</h2>{delivery_block}
<h2>Trace</h2>{trace_block}
<details><summary>Brief as the caller sent it</summary><pre>{brief_json}</pre></details>"""
        return _page(title=post_id, body=body, active="posts", caller=caller)

    @router.get("/queue", response_class=HTMLResponse)
    def queue(request: Request) -> Any:
        try:
            caller = require(request)
        except _NeedsLogin:
            return RedirectResponse("/console/login", status_code=303)
        store = request.app.state.store
        visible = _visible(caller)
        jobs = [job for job in store.jobs() if visible is None or job["tenant"] in visible]
        now = datetime.now(timezone.utc).isoformat()
        stale = 0
        rows = []
        for job in jobs:
            lease = str(job["lease_until"] or "")
            stuck = job["job_state"] == "running" and lease and lease < now
            if stuck:
                stale += 1
            marker = " · past lease" if stuck else ""
            rows.append(
                "<tr>"
                f'<td>{_chip(job["job_state"])}{_e(marker)}</td>'
                f'<td><a href="/console/post/{_e(job["post_id"])}">{_e(job["tenant"])}</a>'
                f'<div class="muted mono">{_e(job["post_id"])}</div></td>'
                f'<td class="num">{int(job["attempts"])}</td>'
                f'<td class="muted">{_when(job["available_at"])}</td>'
                f'<td class="muted">{_when(job["lease_until"])}</td>'
                f'<td class="err">{_short(job["error"], 120) or "—"}</td></tr>'
            )
        warning = ""
        if stale:
            warning = (
                '<div class="panel"><p class="err">'
                f"{stale} job(s) still running past their lease. The next worker tick "
                "takes them back; if this does not clear, a worker died mid-write.</p></div>"
            )
        body_rows = "".join(rows) or '<tr><td colspan="6" class="empty">The queue is empty.</td></tr>'
        body = f"""<h1>Queue</h1>
<p class="lede">The lease table. A finished job is deleted, so this is what is waiting,
running or stuck — the rest of the history is the trace on each post.</p>
{warning}
<table><thead><tr><th>State</th><th>Post</th><th class="num">Attempt</th>
<th>Available</th><th>Lease until</th><th>Last error</th></tr></thead>
<tbody>{body_rows}</tbody></table>"""
        return _page(title="Queue", body=body, active="queue", caller=caller)

    @router.get("/prompts", response_class=HTMLResponse)
    def prompts_page(request: Request, saved: str = "") -> Any:
        try:
            caller = require(request)
        except _NeedsLogin:
            return RedirectResponse("/console/login", status_code=303)
        settings: Settings = request.app.state.settings
        store = request.app.state.store
        book = Prompts(settings.prompt_dir)
        writable = caller.allows("write")
        flash = ""
        if saved:
            flash = (
                '<div class="panel"><p class="err" style="color:var(--good)">'
                f"Saved as <span class=\"mono\">{_e(saved)}</span>. The next "
                "generation uses it; a finished artifact keeps the version it was "
                "written under.</p></div>"
            )

        panels = []
        for part in PARTS:
            current = book.version(part.name)
            overridden = book.overridden(part.name)
            history = store.prompt_history(part.name, limit=8)
            history_rows = "".join(
                "<tr>"
                f'<td class="mono">{_e(row["version"])}</td>'
                f'<td class="muted">{_when(row["created_at"])}</td>'
                f'<td class="muted">{_e(row["actor"])}</td>'
                f'<td>{_short(row["note"], 140) or "—"}</td></tr>'
                for row in history
            )
            history_block = ""
            if history_rows:
                history_block = (
                    '<h3 style="margin-top:16px">Versions in force before</h3>'
                    '<table><thead><tr><th>Version</th><th>When</th><th>By</th>'
                    f'<th>Note</th></tr></thead><tbody>{history_rows}</tbody></table>'
                )
            state = "changed on this host" if overridden else "code default"
            if writable:
                form = (
                    f'<form method="post" action="/console/prompts/{_e(part.name)}">'
                    f'<textarea name="text" rows="14" spellcheck="false" '
                    f'style="width:100%;font-family:ui-monospace,Menlo,monospace;'
                    f'font-size:12px;background:var(--bg);color:var(--ink);'
                    f'border:1px solid var(--line);border-radius:8px;padding:10px">'
                    f"{_e(book.text(part.name))}</textarea>"
                    '<div class="filters" style="margin-top:8px">'
                    '<input name="note" placeholder="why this change" '
                    'style="flex:1;min-width:220px;padding:6px 9px;border:1px solid var(--line);'
                    'border-radius:8px;background:var(--bg);color:var(--ink)">'
                    '<button name="action" value="save" '
                    'style="padding:7px 12px;border:0;border-radius:8px;'
                    'background:var(--accent);color:#fff;font-weight:600">Save</button>'
                    '<button name="action" value="reset" '
                    'style="padding:7px 12px;border:1px solid var(--line);'
                    'border-radius:8px;background:transparent;color:var(--mute)">'
                    "Back to the code default</button></div></form>"
                )
            else:
                form = f"<pre>{_e(book.text(part.name))}</pre>"
            panels.append(
                f'<div class="panel"><h3>{_e(part.title)}</h3>'
                f'<p class="muted">{_e(part.stage)} · <span class="mono">{_e(part.name)}</span> · '
                f'<span class="mono">{_e(current)}</span> · {_e(state)}</p>'
                f"{form}{history_block}</div>"
            )

        note = (
            '<p class="lede">A prompt is fleet-wide: one text for every tenant, picked up '
            "by the next generation. A save appends a version, and the version an artifact "
            "was written under is stamped on it.</p>"
        )
        if not writable:
            note += (
                '<div class="panel"><p class="err">This token can read the prompts but not '
                "change them: saving needs the <span class=\"mono\">write</span> scope.</p></div>"
            )
        body = f"<h1>Prompts</h1>{note}{flash}{''.join(panels)}"
        return _page(title="Prompts", body=body, active="prompts", caller=caller)

    @router.post("/prompts/{name}")
    async def save_prompt(name: str, request: Request) -> Any:
        caller = _caller_of(request)
        if caller is None:
            return RedirectResponse("/console/login", status_code=303)
        if not caller.allows("write"):
            return HTMLResponse(
                f'<!doctype html><meta charset="utf-8"><style>{CSS}</style>'
                '<main><h1>Not allowed</h1><p class="lede">Saving a prompt needs the '
                "write scope. Ask for a token that has it.</p></main>",
                status_code=403,
            )
        from .prompts import BY_NAME, DEFAULTS

        if name not in BY_NAME:
            return HTMLResponse(
                f'<!doctype html><meta charset="utf-8"><style>{CSS}</style>'
                f'<main><h1>No such part</h1><p class="lede">{_e(name)} is not a prompt '
                'part this service knows.</p><p><a href="/console/prompts">Back</a></p></main>',
                status_code=404,
            )
        settings: Settings = request.app.state.settings
        store = request.app.state.store
        form = await request.form()
        action = str(form.get("action") or "save")
        note = str(form.get("note") or "").strip()
        book = Prompts(settings.prompt_dir)

        if action == "reset":
            book.reset(name)
            text = DEFAULTS[name]
            from .prompts import version_of

            version = version_of(text)
            store.record_prompt(
                name, version, text,
                actor=caller.identity,
                note=note or "back to the code default",
            )
        else:
            text = str(form.get("text") or "")
            try:
                version = book.save(name, text, actor=caller.identity, note=note)
            except ValueError as exc:
                return HTMLResponse(
                    f'<!doctype html><meta charset="utf-8"><style>{CSS}</style>'
                    f'<main><h1>Not saved</h1><p class="err">{_e(exc)}</p>'
                    '<p><a href="/console/prompts">Back</a></p></main>',
                    status_code=400,
                )
            store.record_prompt(name, version, text, actor=caller.identity, note=note)
        return RedirectResponse(f"/console/prompts?saved={version}", status_code=303)

    return router
