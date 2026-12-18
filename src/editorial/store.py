"""SQLite persistence. One file, JSON documents, no ORM."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from .models import (
    Artifact,
    Brief,
    Post,
    PostState,
    Receipt,
    Source,
    compute_excerpt_digest,
    utcnow,
)

# How much longer than the brief's own deadline a claimed job stays leased. It
# covers the request in flight and the final write; it is not a deadline itself.
LEASE_MARGIN_SECONDS = 300

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    state TEXT NOT NULL,
    brief TEXT NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    approval TEXT NOT NULL DEFAULT '{}',
    idempotency_key TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS posts_idempotency
    ON posts(tenant, idempotency_key) WHERE idempotency_key <> '';
CREATE INDEX IF NOT EXISTS posts_tenant_state ON posts(tenant, state);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL,
    locale TEXT NOT NULL,
    revision INTEGER NOT NULL,
    status TEXT NOT NULL,
    content_hash TEXT NOT NULL DEFAULT '',
    doc TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(post_id, locale, revision)
);
CREATE INDEX IF NOT EXISTS artifacts_post ON artifacts(post_id);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    available_at TEXT NOT NULL,
    lease_until TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS jobs_claim ON jobs(state, available_at);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id TEXT NOT NULL,
    type TEXT NOT NULL,
    data TEXT NOT NULL DEFAULT '{}',
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_post ON events(post_id);

-- Every prompt version that was ever in force. A save appends; nothing is
-- rewritten, so an artifact's stamped version still resolves after a change.
CREATE TABLE IF NOT EXISTS prompt_versions (
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    text TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    PRIMARY KEY (name, version)
);

CREATE TABLE IF NOT EXISTS receipts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id TEXT NOT NULL,
    locale TEXT NOT NULL,
    adapter TEXT NOT NULL,
    external_id TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    revision TEXT NOT NULL DEFAULT '',
    verified INTEGER NOT NULL DEFAULT 0,
    doc TEXT NOT NULL DEFAULT '{}',
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS receipts_post ON receipts(post_id);

-- The text each source was read as, content-addressed by its own hash.
--
-- `Source.text` is excluded from the artifact document on purpose: an artifact
-- is what a destination consumes, and shipping 50 kB of newspaper per citation
-- into a Wix draft is waste. But dropping the text meant the audit trail ended
-- at publish — re-verifying a published article returned "not found verbatim"
-- for every claim, because the thing the quote was checked against was never
-- stored. A verification nobody can repeat is not an audit.
--
-- Keyed by sha256, so the eight sources of a weekly post cost one copy each and
-- a re-run that reads the same page again costs nothing.
CREATE TABLE IF NOT EXISTS source_texts (
    sha256 TEXT PRIMARY KEY,
    url TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    at TEXT NOT NULL
);

-- Manifest-derived sources retain only selected passages. Two manifests can
-- select different passages from the same upstream document, so their retained
-- text has its own versioned digest key. This table is additive: the original
-- `source_texts` table, its schema and its key stay byte-compatible for direct
-- sources and older writers.
CREATE TABLE IF NOT EXISTS source_excerpts (
    digest TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    passage_ids TEXT NOT NULL DEFAULT '[]',
    passages TEXT NOT NULL DEFAULT '[]',
    at TEXT NOT NULL
);
"""


def _iso(value: datetime | None = None) -> str:
    return (value or utcnow()).isoformat()


# Columns added after the first release. SQLite has no ADD COLUMN IF NOT EXISTS,
# and the schema block above runs on every start, so these are applied by
# inspecting the live table first. A refusal must survive a restart: it is the
# only record of why a piece was declined, and it is what the caller acts on.
#
# The same is true of the four separate results (outcome, evidence, delivery and
# the caller's authority) and of the research a resumed worker must not pay for
# twice. All of them are post state, so they live beside the post.
COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("posts", "refusal", "TEXT NOT NULL DEFAULT '{}'"),
    ("posts", "payload_hash", "TEXT NOT NULL DEFAULT ''"),
    ("posts", "outcome", "TEXT NOT NULL DEFAULT ''"),
    ("posts", "evidence", "TEXT NOT NULL DEFAULT '{}'"),
    ("posts", "delivery", "TEXT NOT NULL DEFAULT '{}'"),
    ("posts", "authority", "TEXT NOT NULL DEFAULT '{}'"),
    ("posts", "sources", "TEXT NOT NULL DEFAULT '[]'"),
    ("posts", "evidence_source", "TEXT NOT NULL DEFAULT '{}'"),
    # The additive excerpt table gained self-proving passage metadata. An
    # existing source_excerpts from the previous release gets the columns with
    # fail-closed defaults; a row written without that metadata cannot prove
    # its digest, which is exactly what the retention check must detect.
    ("source_excerpts", "passage_ids", "TEXT NOT NULL DEFAULT '[]'"),
    ("source_excerpts", "passages", "TEXT NOT NULL DEFAULT '[]'"),
)


class TenantActivePosts(RuntimeError):
    """A tenant still has posts in flight, so it cannot be deleted."""

    def __init__(self, count: int):
        self.count = count
        super().__init__(f"tenant has {count} post(s) in an active state")


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            for table, column, declaration in COLUMNS:
                present = {
                    str(row["name"])
                    for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
                }
                if column not in present:
                    self._conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN {column} {declaration}"
                    )

    # -- posts -----------------------------------------------------------
    def create_post(
        self, post: Post, idempotency_key: str = "", payload_hash: str = ""
    ) -> Post:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO posts (id, tenant, state, brief, error, approval,"
                " idempotency_key, payload_hash, outcome, evidence, delivery,"
                " authority, sources, evidence_source, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    post.id,
                    post.tenant,
                    post.state.value,
                    post.brief.model_dump_json(),
                    post.error,
                    json.dumps(post.approval),
                    idempotency_key,
                    payload_hash,
                    post.outcome,
                    json.dumps(post.evidence),
                    json.dumps(post.delivery),
                    json.dumps(post.authority),
                    json.dumps([source.model_dump() for source in post.sources]),
                    json.dumps(post.evidence_source),
                    _iso(post.created_at),
                    _iso(post.updated_at),
                ),
            )
        return post

    def find_idempotent(self, tenant: str, key: str) -> str | None:
        record = self.idempotent_record(tenant, key)
        return str(record["id"]) if record else None

    def idempotent_record(self, tenant: str, key: str) -> dict[str, str] | None:
        """The post this key already created, and the payload that created it.

        The payload hash is what lets a replay answer with the stored result and
        a *different* body answer with a conflict. Returning the first result for
        an unrelated request is how one caller's retry silently becomes another
        caller's article.
        """
        if not key:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT id, payload_hash FROM posts WHERE tenant = ? AND idempotency_key = ?",
                (tenant, key),
            ).fetchone()
        if not row:
            return None
        return {"id": str(row["id"]), "payload_hash": str(row["payload_hash"] or "")}

    def get_post(self, post_id: str) -> Post | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            if not row:
                return None
            artifacts = [
                Artifact.model_validate_json(item["doc"])
                for item in self._conn.execute(
                    "SELECT doc FROM artifacts WHERE post_id = ? ORDER BY revision", (post_id,)
                ).fetchall()
            ]
            receipts = [
                Receipt.model_validate_json(item["doc"])
                for item in self._conn.execute(
                    "SELECT doc FROM receipts WHERE post_id = ? ORDER BY id", (post_id,)
                ).fetchall()
            ]
        post = Post(
            id=row["id"],
            tenant=row["tenant"],
            state=PostState(row["state"]),
            brief=Brief.model_validate_json(row["brief"]),
            error=row["error"],
            refusal=json.loads(row["refusal"] or "{}"),
            approval=json.loads(row["approval"] or "{}"),
            outcome=row["outcome"] or "",
            evidence=json.loads(row["evidence"] or "{}"),
            delivery=json.loads(row["delivery"] or "{}"),
            authority=json.loads(row["authority"] or "{}"),
            sources=[
                Source.model_validate(item)
                for item in json.loads(row["sources"] or "[]")
            ],
            evidence_source=json.loads(row["evidence_source"] or "{}"),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
        for artifact in artifacts:
            post.artifacts[artifact.locale] = artifact
        post.receipts = receipts
        return post

    def update_post(self, post: Post) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE posts SET state = ?, error = ?, refusal = ?, approval = ?,"
                " outcome = ?, evidence = ?, delivery = ?, authority = ?, sources = ?,"
                " evidence_source = ?, updated_at = ? WHERE id = ?",
                (
                    post.state.value,
                    post.error,
                    json.dumps(post.refusal),
                    json.dumps(post.approval),
                    post.outcome,
                    json.dumps(post.evidence),
                    json.dumps(post.delivery),
                    json.dumps(post.authority),
                    json.dumps([source.model_dump() for source in post.sources]),
                    json.dumps(post.evidence_source),
                    _iso(),
                    post.id,
                ),
            )

    def list_posts(
        self, tenant: str = "", state: str = "", limit: int = 50
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM posts WHERE 1=1"
        args: list[Any] = []
        if tenant:
            query += " AND tenant = ?"
            args.append(tenant)
        if state:
            query += " AND state = ?"
            args.append(state)
        query += " ORDER BY created_at DESC LIMIT ?"
        args.append(max(1, min(limit, 200)))
        with self._lock:
            rows = self._conn.execute(query, args).fetchall()
        out = []
        for row in rows:
            out.append(
                {
                    "id": row["id"],
                    "tenant": row["tenant"],
                    "state": row["state"],
                    "error": row["error"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "brief": json.loads(row["brief"]),
                    "artifacts": self._artifact_summaries(row["id"]),
                }
            )
        return out

    # -- tenant deletion --------------------------------------------------
    def tenant_post_ids(self, tenant: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM posts WHERE tenant = ? ORDER BY id", (tenant,)
            ).fetchall()
        return [str(row["id"]) for row in rows]

    def tenant_active_posts(self, tenant: str, states: frozenset[str]) -> int:
        if not states:
            return 0
        marks = ",".join("?" for _ in states)
        with self._lock:
            row = self._conn.execute(
                f"SELECT count(*) AS n FROM posts WHERE tenant = ? AND state IN ({marks})",
                (tenant, *sorted(states)),
            ).fetchone()
        return int(row["n"]) if row else 0

    def tenant_counts(self, tenant: str) -> dict[str, int]:
        """Rows belonging to a tenant across every table that scopes to one.

        `source_texts` is content-addressed shared evidence, not a tenant's
        row, and `prompt_versions` is fleet-wide; neither is touched.
        """
        with self._lock:
            ids = "SELECT id FROM posts WHERE tenant = ?"
            counts: dict[str, int] = {}
            row = self._conn.execute(
                "SELECT count(*) AS n FROM posts WHERE tenant = ?", (tenant,)
            ).fetchone()
            counts["posts"] = int(row["n"]) if row else 0
            for table in ("jobs", "artifacts", "events", "receipts"):
                row = self._conn.execute(
                    f"SELECT count(*) AS n FROM {table} WHERE post_id IN ({ids})",
                    (tenant,),
                ).fetchone()
                counts[table] = int(row["n"]) if row else 0
        return counts

    def delete_tenant(
        self, tenant: str, active_states: frozenset[str]
    ) -> dict[str, int]:
        """Delete every row a tenant owns, in one transaction.

        The active check is repeated under the write lock so a post that moved
        into an active state between a dry run and the apply is not deleted
        out from under its worker.
        """
        with self._lock, self._conn:
            active = self.tenant_active_posts(tenant, active_states)
            if active:
                raise TenantActivePosts(active)
            ids = "SELECT id FROM posts WHERE tenant = ?"
            counts: dict[str, int] = {}
            row = self._conn.execute(
                "SELECT count(*) AS n FROM posts WHERE tenant = ?", (tenant,)
            ).fetchone()
            counts["posts"] = int(row["n"]) if row else 0
            for table in ("jobs", "artifacts", "events", "receipts"):
                cursor = self._conn.execute(
                    f"DELETE FROM {table} WHERE post_id IN ({ids})", (tenant,)
                )
                counts[table] = cursor.rowcount
            cursor = self._conn.execute("DELETE FROM posts WHERE tenant = ?", (tenant,))
            counts["posts"] = cursor.rowcount
        return counts

    # -- prompt versions --------------------------------------------------
    def record_prompt(
        self, name: str, version: str, text: str, *, actor: str = "", note: str = ""
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO prompt_versions"
                " (name, version, text, actor, note, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (name, version, text, actor, note[:2000], _iso()),
            )

    def prompt_history(self, name: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT name, version, actor, note, created_at FROM prompt_versions"
                " WHERE name = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (name, max(1, min(limit, 200))),
            ).fetchall()
        return [dict(row) for row in rows]

    # -- the operator console --------------------------------------------
    def tenant_states(self) -> list[dict[str, Any]]:
        """Posts per tenant and state, with the last time each moved."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT tenant, state, count(*) AS n, max(updated_at) AS last"
                " FROM posts GROUP BY tenant, state"
            ).fetchall()
        return [dict(row) for row in rows]

    def jobs(self, state: str = "", limit: int = 200) -> list[dict[str, Any]]:
        """The queue as leases: what is waiting, running or stuck right now.

        A finished job is deleted, so this is never a history. It is the one
        thing sqlite was needed for: a row still `running` past its lease is a
        worker that died mid-write.
        """
        query = (
            "SELECT jobs.id, jobs.post_id, jobs.state AS job_state, jobs.attempts,"
            " jobs.available_at, jobs.lease_until, jobs.error,"
            " posts.tenant, posts.state AS post_state"
            " FROM jobs JOIN posts ON posts.id = jobs.post_id"
        )
        args: list[Any] = []
        if state:
            query += " WHERE jobs.state = ?"
            args.append(state)
        query += " ORDER BY jobs.available_at LIMIT ?"
        args.append(max(1, min(limit, 500)))
        with self._lock:
            rows = self._conn.execute(query, args).fetchall()
        return [dict(row) for row in rows]

    def _artifact_summaries(self, post_id: str) -> dict[str, Any]:
        rows = self._conn.execute(
            "SELECT locale, revision, status, content_hash, doc FROM artifacts"
            " WHERE post_id = ? ORDER BY revision",
            (post_id,),
        ).fetchall()
        latest: dict[str, Any] = {}
        for row in rows:
            doc = json.loads(row["doc"])
            latest[row["locale"]] = {
                "locale": row["locale"],
                "revision": row["revision"],
                "status": row["status"],
                "content_hash": row["content_hash"],
                "title": doc.get("title", ""),
                "slug": doc.get("slug", ""),
            }
        return latest

    def published_index(self, tenant: str, adapter: str = "") -> list[dict[str, Any]]:
        """Titles and slugs already live, for coverage decisions."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT p.brief, a.locale, a.doc FROM posts p"
                " JOIN artifacts a ON a.post_id = p.id"
                " WHERE p.tenant = ? AND p.state = ?",
                (tenant, PostState.PUBLISHED.value),
            ).fetchall()
        index = []
        for row in rows:
            brief = json.loads(row["brief"])
            if adapter and brief.get("destination", {}).get("adapter") != adapter:
                continue
            doc = json.loads(row["doc"])
            index.append(
                {
                    "post_id": doc.get("post_id", ""),
                    "locale": row["locale"],
                    "title": doc.get("title", ""),
                    "slug": doc.get("slug", ""),
                    "primary_keyword": doc.get("primary_keyword", ""),
                    "url": (doc.get("coverage") or {}).get("existing_url", ""),
                }
            )
        return index

    # -- artifacts -------------------------------------------------------
    def put_artifact(self, artifact: Artifact) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                # Keyed on (post_id, locale, revision), not on the id: a
                # rewoven revision is the same artifact superseded, and the
                # caller sets a fresh id for it. Without the conflict target on
                # the natural key, re-running a post collided on the primary
                # key instead of updating the row it meant to update.
                "INSERT INTO artifacts (id, post_id, locale, revision, status,"
                " content_hash, doc, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(post_id, locale, revision) DO UPDATE SET"
                " id = excluded.id,"
                " status = excluded.status, content_hash = excluded.content_hash,"
                " doc = excluded.doc",
                (
                    artifact.id,
                    artifact.post_id,
                    artifact.locale,
                    artifact.revision,
                    artifact.status,
                    artifact.content_hash,
                    artifact.model_dump_json(),
                    _iso(),
                ),
            )

    # -- source text -----------------------------------------------------
    def put_sources(self, sources: list[Source]) -> None:
        """Keep the text a source was read as, so the check can be repeated.

        Called once per post, before drafting. Direct sources keep the upstream
        hash as their key; manifest-derived sources carry an ``excerpt_digest``
        so distinct selected passages from one upstream document never collide.
        """
        direct_rows: list[tuple[str, str, str, str]] = []
        excerpt_rows: list[tuple[str, str, str, str, str]] = []
        for source in sources:
            if not source.text:
                continue
            url = source.url or source.final_url
            if source.excerpt_digest:
                excerpt_rows.append(
                    (
                        source.excerpt_digest,
                        source.sha256,
                        url,
                        source.text,
                        json.dumps(list(source.passage_ids or []), ensure_ascii=False),
                        json.dumps(list(source.passages or []), ensure_ascii=False),
                        _iso(),
                    )
                )
            elif source.sha256:
                direct_rows.append((source.sha256, url, source.text, _iso()))
        if not direct_rows and not excerpt_rows:
            return
        with self._lock, self._conn:
            if direct_rows:
                # The original statement and key, unchanged, so an older writer
                # and this one can share source_texts without conflict.
                self._conn.executemany(
                    "INSERT INTO source_texts (sha256, url, text, at) VALUES (?, ?, ?, ?)"
                    " ON CONFLICT(sha256) DO NOTHING",
                    direct_rows,
                )
            if excerpt_rows:
                self._conn.executemany(
                    "INSERT INTO source_excerpts"
                    " (digest, sha256, url, text, passage_ids, passages, at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT(digest) DO NOTHING",
                    excerpt_rows,
                )

    def _excerpt_row_payload(
        self, row: sqlite3.Row
    ) -> tuple[str, list[str], list[str]] | None:
        """Canonical text/passages from a row that proves its own digest."""
        try:
            passage_ids = json.loads(str(row["passage_ids"] or "[]"))
            passages = json.loads(str(row["passages"] or "[]"))
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        if not isinstance(passage_ids, list) or not isinstance(passages, list):
            return None
        if not all(isinstance(item, str) for item in [*passage_ids, *passages]):
            return None
        text = str(row["text"] or "")
        if (
            compute_excerpt_digest(passage_ids, passages, text)
            != str(row["digest"] or "")
        ):
            return None
        return text, list(passage_ids), list(passages)

    def _excerpt_row_valid(self, row: sqlite3.Row) -> bool:
        """Whether a stored excerpt row proves its own digest from Store fields.

        The canonical passage ids/texts are read from the row, not from the
        caller's cached ``Source.passages``; a tampered or incomplete store row
        fails closed even if the in-memory Source still carries text.
        """
        return self._excerpt_row_payload(row) is not None

    def _valid_excerpt_payload(
        self, source: Source
    ) -> tuple[str, list[str], list[str]] | None:
        digest = (source.excerpt_digest or "").strip()
        if not digest:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT digest, sha256, text, passage_ids, passages"
                " FROM source_excerpts WHERE digest = ?",
                (digest,),
            ).fetchone()
        if not row:
            return None
        if source.sha256 and str(row["sha256"] or "") != source.sha256:
            return None
        return self._excerpt_row_payload(row)

    def load_source_text(self, source: Source) -> str:
        """The stored text for one source, or "" when this host never kept it.

        A manifest excerpt is looked up only by its versioned digest and its
        stored row must prove that digest; a missing or corrupt excerpt is
        empty, never another excerpt kept under the upstream sha256. The check
        reads Store metadata, not cached ``Source.text`` or ``Source.passages``.
        """
        if (source.excerpt_digest or "").strip():
            payload = self._valid_excerpt_payload(source)
            return payload[0] if payload is not None else ""
        if not source.sha256:
            return ""
        with self._lock:
            row = self._conn.execute(
                "SELECT text FROM source_texts WHERE sha256 = ?", (source.sha256,)
            ).fetchone()
        return str(row["text"]) if row else ""

    def restore_source(self, source: Source) -> Source:
        """Restore canonical retained text and passage metadata onto a source.

        A post or artifact row caches ``Source.passages``/``passage_ids`` as
        JSON, but those cached lists are not trusted evidence. For a manifest
        excerpt the canonical text, passage ids and passages come from the
        Store row that proves its digest, replacing anything a tampered cache
        carried. A direct source gets its stored text; cached passage fragments
        that are not in that text are discarded so the writer falls back to the
        canonical text instead. Missing/corrupt evidence yields empty text.
        """
        if (source.excerpt_digest or "").strip():
            payload = self._valid_excerpt_payload(source)
            if payload is None:
                source.text = ""
                return source
            text, passage_ids, passages = payload
            source.text = text
            source.passage_ids = list(passage_ids)
            source.passages = list(passages)
            return source
        if not source.sha256:
            return source
        with self._lock:
            row = self._conn.execute(
                "SELECT text FROM source_texts WHERE sha256 = ?", (source.sha256,)
            ).fetchone()
        if row is None:
            # A fresh writer artifact may carry the text it just read in memory
            # before a Store row exists; stored artifacts exclude text, so a
            # resumed direct source arrives here empty and stays empty. Never
            # let cached passage fragments contradict the text we do have.
            if source.passages and any(
                str(passage) not in (source.text or "")
                for passage in source.passages
            ):
                source.passages = []
                source.passage_ids = []
            elif source.passage_ids and len(source.passage_ids) != len(source.passages):
                source.passage_ids = []
            return source
        text = str(row["text"] or "")
        source.text = text
        if source.passages and (
            not text or any(str(passage) not in text for passage in source.passages)
        ):
            source.passages = []
            source.passage_ids = []
        elif source.passage_ids and len(source.passage_ids) != len(source.passages):
            source.passage_ids = []
        return source

    def check_retained_evidence(
        self, sources: Iterable[Source]
    ) -> list[dict[str, str]]:
        """Issues for sources whose expected retained text is absent or corrupt.

        This is the reusable retention-integrity check. It asks the Store for
        the retained row and validates its own stored passage metadata/text;
        cached ``Source.text`` and ``Source.passages`` are never evidence that
        text was retained. A source with neither a digest nor an upstream sha256
        has no retained-text expectation (for example a genuinely sourceless
        social artifact), and an artifact with no sources is likewise intact.
        """
        issues: list[dict[str, str]] = []
        for source in sources:
            digest = (source.excerpt_digest or "").strip()
            if digest:
                with self._lock:
                    row = self._conn.execute(
                        "SELECT digest, sha256, text, passage_ids, passages"
                        " FROM source_excerpts WHERE digest = ?",
                        (digest,),
                    ).fetchone()
                if not row:
                    issues.append(
                        {
                            "source_id": source.id,
                            "store": "source_excerpts",
                            "reason": "missing",
                        }
                    )
                elif (
                    (source.sha256 and str(row["sha256"] or "") != source.sha256)
                    or not self._excerpt_row_valid(row)
                ):
                    issues.append(
                        {
                            "source_id": source.id,
                            "store": "source_excerpts",
                            "reason": "corrupt",
                        }
                    )
                continue
            if not source.sha256:
                continue
            with self._lock:
                row = self._conn.execute(
                    "SELECT text FROM source_texts WHERE sha256 = ?",
                    (source.sha256,),
                ).fetchone()
            if row is None:
                issues.append(
                    {
                        "source_id": source.id,
                        "store": "source_texts",
                        "reason": "missing",
                    }
                )
            elif not str(row["text"] or "").strip():
                issues.append(
                    {
                        "source_id": source.id,
                        "store": "source_texts",
                        "reason": "corrupt",
                    }
                )
        return issues

    def rehydrate(self, artifact: Artifact) -> Artifact:
        """An artifact with its sources' text restored, for a repeat check.

        A published artifact is stored without the text it was verified against.
        This puts it back from the content-addressed store, so anyone can re-run
        the verification on what actually shipped rather than taking the receipt
        on trust. Sources whose text was never kept are left empty and are
        reported as such by the caller.
        """
        for source in artifact.sources:
            self.restore_source(source)
        return artifact

    def artifact_by_hash(self, tenant: str, content_hash: str) -> Artifact | None:
        """The stored artifact at exactly this content hash, for this tenant.

        A localisation names its parent by hash, and the hash is the review
        boundary: the row returned is the revision that was reviewed, not the
        latest revision of the same post. Another tenant's artifact is not
        visible here for the same reason a post is not — 404, not a hint.
        """
        content_hash = str(content_hash or "").strip()
        if not content_hash:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT a.doc FROM artifacts a JOIN posts p ON p.id = a.post_id"
                " WHERE p.tenant = ? AND a.content_hash = ?"
                " ORDER BY a.created_at DESC LIMIT 1",
                (tenant, content_hash),
            ).fetchone()
        if row is None:
            return None
        return Artifact.model_validate_json(row["doc"])

    # -- jobs ------------------------------------------------------------
    def enqueue(self, job_id: str, post_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO jobs (id, post_id, state, attempts, available_at, lease_until)"
                " VALUES (?, ?, 'queued', 0, ?, '')"
                " ON CONFLICT(post_id) DO UPDATE SET state = 'queued',"
                " available_at = excluded.available_at, lease_until = '', error = ''",
                (job_id, post_id, _iso()),
            )

    def claim_job(
        self,
        lease_seconds: int,
        *,
        min_lease_per_locale_seconds: float = 0.0,
    ) -> dict[str, Any] | None:
        """Claim one due job, with a lease that outlives the work it authorises.

        The lease exists for one purpose: a process that died mid-run leaves a
        job `running`, and the next process must be able to take it back. It is
        not a second deadline. A fixed lease shorter than the brief's own
        deadline would hand a live post to a second worker while the first was
        still writing it — two articles, two bills, two writes to one document.
        So the lease is derived from the post's own deadline, the same number the
        orchestrator enforces, plus one margin for the request in flight. It is
        also floored at the worst-case model call time per locale so a lease can
        never expire while one provider call is still running.
        """
        now = utcnow()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT jobs.*, posts.brief AS brief FROM jobs"
                " JOIN posts ON posts.id = jobs.post_id"
                " WHERE jobs.state = 'queued' AND jobs.available_at <= ?"
                " ORDER BY jobs.available_at LIMIT 1",
                (_iso(now),),
            ).fetchone()
            if not row:
                return None
            seconds = max(1, int(lease_seconds))
            locale_count = 1
            declared = 0
            try:
                brief = json.loads(row["brief"] or "{}")
                policy = brief.get("policy") or {}
                locale_count = max(1, len(brief.get("locales") or ["en"]))
                declared = int(policy.get("deadline_seconds") or 0)
            except (ValueError, TypeError):
                declared = 0
            floor = int(math.ceil(max(0.0, float(min_lease_per_locale_seconds))))
            if declared > 0:
                per_locale = max(declared, floor)
                seconds = per_locale * locale_count + LEASE_MARGIN_SECONDS
            elif floor > 0:
                seconds = max(
                    seconds, floor * locale_count + LEASE_MARGIN_SECONDS
                )
            lease = _iso(now + timedelta(seconds=seconds))
            self._conn.execute(
                "UPDATE jobs SET state = 'running', lease_until = ?, attempts = attempts + 1"
                " WHERE id = ?",
                (lease, row["id"]),
            )
        return {"id": row["id"], "post_id": row["post_id"], "attempts": row["attempts"] + 1}

    def finish_job(self, job_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    def retry_job(self, job_id: str, error: str, delay_seconds: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE jobs SET state = 'queued', error = ?, lease_until = '',"
                " available_at = ? WHERE id = ?",
                (error[:2000], _iso(utcnow() + timedelta(seconds=delay_seconds)), job_id),
            )

    def fail_job(self, job_id: str, error: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE jobs SET state = 'failed', error = ?, lease_until = '' WHERE id = ?",
                (error[:2000], job_id),
            )

    def recover_leases(self) -> int:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE jobs SET state = 'queued', lease_until = ''"
                " WHERE state = 'running' AND lease_until <> '' AND lease_until < ?",
                (_iso(),),
            )
        return cursor.rowcount

    def job_for_post(self, post_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE post_id = ?", (post_id,)).fetchone()
        return dict(row) if row else None

    # -- events and receipts --------------------------------------------
    def add_event(self, post_id: str, event_type: str, data: dict[str, Any] | None = None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO events (post_id, type, data, at) VALUES (?, ?, ?, ?)",
                (post_id, event_type, json.dumps(data or {}), _iso()),
            )

    def events(self, post_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT type, data, at FROM events WHERE post_id = ? ORDER BY id", (post_id,)
            ).fetchall()
        return [
            {"type": row["type"], "data": json.loads(row["data"]), "at": row["at"]}
            for row in rows
        ]

    def add_receipt(self, receipt: Receipt) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO receipts (post_id, locale, adapter, external_id, url,"
                " revision, verified, doc, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    receipt.post_id,
                    receipt.locale,
                    receipt.adapter,
                    receipt.external_id,
                    receipt.url,
                    receipt.revision,
                    int(receipt.verified),
                    receipt.model_dump_json(),
                    _iso(receipt.at),
                ),
            )

    def receipt_for(self, post_id: str, locale: str, content_hash: str) -> Receipt | None:
        """The verified receipt for exactly this revision of this locale.

        Delivery is idempotent per destination/target/locale/artifact hash. A
        retry after a partial publish must not hand a completed locale to the
        destination a second time: it is the same article at the same hash, and
        a second write is a duplicate at best and a duplicate post at worst.
        """
        if not content_hash:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT doc FROM receipts WHERE post_id = ? AND locale = ?"
                " AND revision = ? AND verified = 1 ORDER BY id DESC LIMIT 1",
                (post_id, locale, content_hash),
            ).fetchone()
        return Receipt.model_validate_json(row["doc"]) if row else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()
