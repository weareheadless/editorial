"""Exact excerpt retention for manifest-derived sources.

``Source.sha256`` is the upstream document's identity.  Two executions can
select different passages from the same upstream document, so source text must
also be content-addressed by a digest of the exact ordered passage ids, their
texts and the stored text framing.  These tests pin:

- the digest is separate from ``sha256`` and reacts to order, ids and framing;
- two excerpts from one upstream hash keep two rows through a real close/reopen;
- missing or corrupt retained text never falls back to another excerpt stored
  under the upstream hash;
- legacy rows and direct (non-manifest) sources keep working unchanged;
- the digest travels through the post row and the persisted artifact.
"""

from __future__ import annotations

import sqlite3

from editorial.models import Artifact, Claim, PostState, Source, compute_excerpt_digest
from editorial.orchestrator import Orchestrator
from editorial.providers import verify as verifier
from editorial.providers.evidence import EvidenceClient, sources_from_manifest
from editorial.providers.writer import FakeWriter
from editorial.store import Store

from .conftest import make_brief, new_post

UPSTREAM = "sha256:" + "2" * 64
QUOTE_A = (
    "Average condo prices in Tulum fell 48 percent from their 2023 peak, "
    "according to the registry."
)
QUOTE_B = (
    "About 96 percent of registered units are already completed, so the measure "
    "understates supply."
)


def _manifest(
    *,
    manifest_hash: str = "sha256:" + "f" * 64,
    tenant: str = "demo",
    passages: list[dict] | None = None,
) -> dict:
    return {
        "schemaVersion": "manifest/1",
        "id": "m_excerpt_0001",
        "hash": manifest_hash,
        "tenantId": tenant,
        "pins": {},
        "business": {},
        "withdrawn": [],
        "passages": passages or [],
        "conflicts": [],
        "gaps": [],
        "createdAt": "2026-12-08T10:00:00.000Z",
        "expiresAt": "2027-01-07T10:00:00.000Z",
    }


def _passage(
    passage_id: str = "p1",
    quote: str = QUOTE_A,
    *,
    source_id: str = "src_prices",
    content_hash: str = UPSTREAM,
) -> dict:
    return {
        "passageId": passage_id,
        "runId": None,
        "sourceId": source_id,
        "kind": "crawl",
        "url": "https://example.org/tulum-prices",
        "title": "Tulum price correction",
        "publisher": "example.org",
        "publishedAt": None,
        "fetchedAt": "2026-12-05T04:10:00Z",
        "contentHash": content_hash,
        "language": "en",
        "quote": quote,
        "internalUseOnly": False,
    }


def _source(document: dict) -> Source:
    sources, _ = sources_from_manifest(document)
    assert len(sources) == 1
    return sources[0]


def _without_text(source: Source) -> Source:
    """How the artifact stores a source: the text is excluded from its JSON."""
    payload = source.model_dump()
    payload["text"] = ""
    return Source.model_validate(payload)


class FixtureProvider(EvidenceClient):
    def __init__(self, document: dict):
        super().__init__(base_url="https://evidence.example.test", token="provider-token")
        self._document = document

    def read(self, *, tenant: str, manifest_hash: str) -> dict:
        return self._document


def test_manifest_sources_keep_upstream_sha_and_get_a_separate_versioned_digest():
    source = _source(_manifest(passages=[_passage()]))

    assert source.sha256 == UPSTREAM
    assert source.excerpt_digest.startswith("excerpt/1:sha256:")
    assert source.excerpt_digest != source.sha256
    # Same input is deterministic.
    assert _source(_manifest(passages=[_passage()])).excerpt_digest == source.excerpt_digest


def test_excerpt_digest_distinguishes_passage_id_order_and_stored_framing():
    texts = [QUOTE_A, QUOTE_B]
    ids = ["p1", "p2"]
    joined = "\n\n".join(texts)
    base = compute_excerpt_digest(ids, texts, joined)

    # Same text and framing, a different passage id.
    assert compute_excerpt_digest(["p9", "p2"], texts, joined) != base
    # Same text and ids, a different order of ids.
    assert compute_excerpt_digest(["p2", "p1"], texts, joined) != base
    # Same pairs, different stored framing (how the retained text is joined).
    assert compute_excerpt_digest(ids, texts, "\n".join(texts)) != base
    # Reordered pairs/texts differ too.
    assert compute_excerpt_digest(ids, list(reversed(texts)), "\n\n".join(reversed(texts))) != base


def test_two_excerpts_from_one_upstream_hash_reload_exactly_after_reopen(tmp_path):
    db = tmp_path / "editorial.db"
    first_doc = _manifest(passages=[_passage("p1", QUOTE_A)])
    second_doc = _manifest(passages=[_passage("p2", QUOTE_B)])
    first = _source(first_doc)
    second = _source(second_doc)
    assert first.sha256 == second.sha256 == UPSTREAM
    assert first.excerpt_digest != second.excerpt_digest

    store = Store(db)
    store.put_sources([first, second])
    store.close()

    reopened = Store(db)
    try:
        rows = reopened._conn.execute(
            "SELECT digest, sha256, text FROM source_excerpts ORDER BY digest"
        ).fetchall()
        assert len(rows) == 2
        assert {row["sha256"] for row in rows} == {UPSTREAM}
        assert {row["digest"] for row in rows} == {
            first.excerpt_digest,
            second.excerpt_digest,
        }
        # The original source_texts table is not used for manifest excerpts.
        assert reopened._conn.execute(
            "SELECT COUNT(*) FROM source_texts"
        ).fetchone()[0] == 0

        reloaded_first = _without_text(first)
        reloaded_second = _without_text(second)
        # The digest survived the artifact-style round trip.
        assert reloaded_first.excerpt_digest == first.excerpt_digest
        assert reloaded_second.excerpt_digest == second.excerpt_digest
        reopened.rehydrate(Artifact(sources=[reloaded_first, reloaded_second]))
        assert reloaded_first.text == QUOTE_A
        assert reloaded_second.text == QUOTE_B
        assert reopened.load_source_text(reloaded_first) == QUOTE_A
        assert reopened.load_source_text(reloaded_second) == QUOTE_B
    finally:
        reopened.close()


def test_missing_or_corrupt_excerpt_does_not_fall_back_to_the_upstream_row(tmp_path):
    db = tmp_path / "editorial.db"
    store = Store(db)
    # A row under the upstream hash with *different* retained text. A manifest
    # source must never read this as a fallback when its own excerpt is absent.
    direct = Source(
        id="src_direct",
        url="https://example.org/tulum-prices",
        sha256=UPSTREAM,
        text="Unrelated full-page text that is not the selected passage.",
    )
    store.put_sources([direct])
    selected = _source(_manifest(passages=[_passage("p1", QUOTE_A)]))
    assert selected.sha256 == direct.sha256
    store.close()

    reopened = Store(db)
    try:
        # Missing excerpt row: no fallback to the upstream key, and a claim
        # checked against it is explicitly unreadable/unsupported.
        missing = _without_text(selected)
        missing_artifact = Artifact(
            locale="en",
            sources=[missing],
            claims=[Claim(text=QUOTE_A, quote=QUOTE_A, source_id=selected.id)],
        )
        reopened.rehydrate(missing_artifact)
        assert missing.text == ""
        assert reopened.load_source_text(_without_text(selected)) == ""
        issues = verifier.verify(missing_artifact)
        assert issues
        assert missing_artifact.claims[0].support == "unsupported"
        assert "not kept" in missing_artifact.claims[0].note

        # Corrupt retained text: still keyed by the digest, but the text no
        # longer proves the digest. It is rejected rather than returned.
        reopened.put_sources([selected])
        reopened._conn.execute(
            "UPDATE source_excerpts SET text = ? WHERE digest = ?",
            ("Corrupted retained text that does not match the digest.", selected.excerpt_digest),
        )
        reopened._conn.commit()
        corrupt = _without_text(selected)
        corrupt_artifact = Artifact(
            locale="en",
            sources=[corrupt],
            claims=[Claim(text=QUOTE_A, quote=QUOTE_A, source_id=selected.id)],
        )
        reopened.rehydrate(corrupt_artifact)
        assert corrupt.text == ""
        assert reopened.load_source_text(_without_text(selected)) == ""
        assert verifier.verify(corrupt_artifact)
        assert corrupt_artifact.claims[0].support == "unsupported"

        # The direct source is unchanged and still reads its own row.
        assert reopened.load_source_text(_without_text(direct)) == direct.text
    finally:
        reopened.close()


def _source_texts_schema(conn) -> list[tuple]:
    return [
        (row["name"], row["type"], row["notnull"], row["pk"])
        for row in conn.execute("PRAGMA table_info(source_texts)").fetchall()
    ]


def test_fresh_db_keeps_original_source_texts_schema_and_adds_source_excerpts(tmp_path):
    db = tmp_path / "editorial.db"
    store = Store(db)
    try:
        # The exact original table shape, unchanged.
        assert _source_texts_schema(store._conn) == [
            ("sha256", "TEXT", 0, 1),
            ("url", "TEXT", 1, 0),
            ("text", "TEXT", 1, 0),
            ("at", "TEXT", 1, 0),
        ]
        excerpt_columns = [
            (row["name"], row["type"], row["pk"])
            for row in store._conn.execute(
                "PRAGMA table_info(source_excerpts)"
            ).fetchall()
        ]
        assert excerpt_columns == [
            ("digest", "TEXT", 1),
            ("sha256", "TEXT", 0),
            ("url", "TEXT", 0),
            ("text", "TEXT", 0),
            ("passage_ids", "TEXT", 0),
            ("passages", "TEXT", 0),
            ("at", "TEXT", 0),
        ]

        direct = Source(
            id="src_direct",
            url="https://example.org/direct",
            sha256="sha256:" + "d" * 64,
            text="Direct page text.",
        )
        selected = _source(_manifest(passages=[_passage("p1", QUOTE_A)]))
        store.put_sources([direct, selected])
        direct_rows = store._conn.execute(
            "SELECT sha256, text FROM source_texts"
        ).fetchall()
        excerpt_rows = store._conn.execute(
            "SELECT digest, sha256, text FROM source_excerpts"
        ).fetchall()
        assert [(row["sha256"], row["text"]) for row in direct_rows] == [
            (direct.sha256, direct.text)
        ]
        assert [
            (row["digest"], row["sha256"], row["text"]) for row in excerpt_rows
        ] == [(selected.excerpt_digest, UPSTREAM, QUOTE_A)]
        assert store.load_source_text(_without_text(direct)) == direct.text
        assert store.load_source_text(_without_text(selected)) == QUOTE_A
    finally:
        store.close()


def test_legacy_db_keeps_original_schema_and_old_writer_still_works(tmp_path):
    db = tmp_path / "editorial.db"
    legacy_text = "Legacy page text stored before manifest excerpts had a digest."
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE source_texts (
            sha256 TEXT PRIMARY KEY,
            url TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL,
            at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO source_texts (sha256, url, text, at) VALUES (?, ?, ?, ?)",
        ("sha256:legacy", "https://example.org/legacy", legacy_text, "2026-12-01T00:00:00+00:00"),
    )
    conn.commit()
    legacy_schema = _source_texts_schema(conn)
    conn.close()

    store = Store(db)
    try:
        # Opening the new store did not rename, copy or alter source_texts.
        assert _source_texts_schema(store._conn) == legacy_schema
        legacy = Source.model_validate(
            {"id": "src_legacy", "url": "https://example.org/legacy", "sha256": "sha256:legacy"}
        )
        store.rehydrate(Artifact(sources=[legacy]))
        assert legacy.text == legacy_text

        selected = _source(_manifest(passages=[_passage("p1", QUOTE_A)]))
        store.put_sources([selected])
        assert store.load_source_text(_without_text(selected)) == QUOTE_A
        # Only the new table got the excerpt; the original table is untouched.
        assert store._conn.execute(
            "SELECT COUNT(*) FROM source_texts"
        ).fetchone()[0] == 1
        assert store._conn.execute(
            "SELECT COUNT(*) FROM source_excerpts WHERE digest = ?",
            (selected.excerpt_digest,),
        ).fetchone()[0] == 1
    finally:
        store.close()

    # An older writer using the original statement, on its own connection,
    # still works after the new excerpt was saved. It overwrites nothing and
    # writes only source_texts.
    old_db = sqlite3.connect(db)
    old_db.execute(
        "INSERT INTO source_texts (sha256, url, text, at) VALUES (?, ?, ?, ?)"
        " ON CONFLICT(sha256) DO NOTHING",
        (
            "sha256:legacy",
            "https://example.org/legacy",
            "An old writer must not overwrite the existing row.",
            "2026-12-17T00:00:00+00:00",
        ),
    )
    old_db.execute(
        "INSERT INTO source_texts (sha256, url, text, at) VALUES (?, ?, ?, ?)"
        " ON CONFLICT(sha256) DO NOTHING",
        (
            UPSTREAM,
            "https://example.org/tulum-prices",
            "Old writer text under the upstream document hash.",
            "2026-12-17T00:00:00+00:00",
        ),
    )
    old_db.commit()
    old_db.close()

    reopened = Store(db)
    try:
        assert _source_texts_schema(reopened._conn) == legacy_schema
        assert reopened._conn.execute(
            "SELECT COUNT(*) FROM source_texts"
        ).fetchone()[0] == 2
        assert reopened._conn.execute(
            "SELECT COUNT(*) FROM source_excerpts"
        ).fetchone()[0] == 1

        legacy = Source(
            id="src_legacy",
            url="https://example.org/legacy",
            sha256="sha256:legacy",
        )
        assert reopened.load_source_text(legacy) == legacy_text
        old_direct = Source(
            id="src_direct",
            url="https://example.org/tulum-prices",
            sha256=UPSTREAM,
        )
        assert (
            reopened.load_source_text(old_direct)
            == "Old writer text under the upstream document hash."
        )
        # The manifest excerpt still reads its own exact text, not the old
        # writer's row under the same upstream hash.
        selected = _source(_manifest(passages=[_passage("p1", QUOTE_A)]))
        assert reopened.load_source_text(_without_text(selected)) == QUOTE_A
    finally:
        reopened.close()


def test_direct_sources_and_serialization_are_unchanged():
    direct = Source(id="src_1", url="https://example.org/a", sha256="sha256:direct", text="Body")
    dumped = direct.model_dump()
    assert "excerpt_digest" not in dumped
    # Serialization contains no new key for the path existing callers use.
    assert "excerpt_digest" not in direct.model_dump_json()

    selected = _source(_manifest(passages=[_passage()]))
    assert selected.model_dump()["excerpt_digest"] == selected.excerpt_digest

    # Fingerprint is the approval boundary and is over the same published fields.
    without = Artifact(
        locale="en", title="Title", body_markdown="Body", slug="title",
        sources=[Source(id="src_1", url="https://example.org/a", sha256=UPSTREAM)],
    )
    with_digest = Artifact(
        locale="en", title="Title", body_markdown="Body", slug="title",
        sources=[Source(
            id="src_1", url="https://example.org/a", sha256=UPSTREAM,
            passages=[QUOTE_A], passage_ids=["p1"],
            excerpt_digest=selected.excerpt_digest,
        )],
    )
    assert without.fingerprint() == with_digest.fingerprint()


def test_manifest_digest_persists_through_post_and_artifact_rehydrate(
    settings, store, registry, tmp_path
):
    tenant = "demo"
    hash_a = "sha256:" + "a" * 64
    hash_b = "sha256:" + "b" * 64
    doc_a = _manifest(
        manifest_hash=hash_a, tenant=tenant, passages=[_passage("p1", QUOTE_A)]
    )
    doc_b = _manifest(
        manifest_hash=hash_b, tenant=tenant, passages=[_passage("p2", QUOTE_B)]
    )

    def make_pipeline(current_store: Store, document: dict) -> Orchestrator:
        return Orchestrator(
            store=current_store,
            settings=settings,
            writer=FakeWriter(),
            adapters=registry,
            evidence=FixtureProvider(document),
        )

    brief_a = make_brief(
        tenant=tenant,
        evidence={"manifest_hash": hash_a, "min_sources": 1},
        policy={"approval": "none", "publish": False, "min_words": 40, "fact_check_rounds": 0},
    )
    post_a = new_post(store, brief_a)
    result_a = make_pipeline(store, doc_a).run(post_a.id)
    assert result_a.state == PostState.READY
    assert result_a.sources[0].sha256 == UPSTREAM
    assert result_a.artifacts["en"].sources[0].excerpt_digest == result_a.sources[0].excerpt_digest
    store.close()

    reopened = Store(settings.db_path)
    try:
        brief_b = make_brief(
            tenant=tenant,
            evidence={"manifest_hash": hash_b, "min_sources": 1},
            policy={"approval": "none", "publish": False, "min_words": 40, "fact_check_rounds": 0},
        )
        post_b = new_post(reopened, brief_b)
        result_b = make_pipeline(reopened, doc_b).run(post_b.id)
        assert result_b.state == PostState.READY
    finally:
        reopened.close()

    final = Store(settings.db_path)
    try:
        loaded_a = final.get_post(post_a.id)
        loaded_b = final.get_post(post_b.id)
        assert loaded_a is not None and loaded_b is not None
        assert loaded_a.sources[0].excerpt_digest == result_a.sources[0].excerpt_digest
        assert loaded_b.sources[0].excerpt_digest == result_b.sources[0].excerpt_digest
        assert loaded_a.sources[0].sha256 == loaded_b.sources[0].sha256 == UPSTREAM
        # Text is not in the post/artifact rows; rehydrate restores each one's
        # own exact selected passage, never the other's or the upstream page.
        assert loaded_a.sources[0].text == ""
        assert loaded_b.sources[0].text == ""
        artifact_a = loaded_a.artifacts["en"]
        artifact_b = loaded_b.artifacts["en"]
        final.rehydrate(artifact_a)
        final.rehydrate(artifact_b)
        assert artifact_a.sources[0].text == QUOTE_A
        assert artifact_b.sources[0].text == QUOTE_B
        assert final.load_source_text(_without_text(loaded_a.sources[0])) == QUOTE_A
        assert final.load_source_text(_without_text(loaded_b.sources[0])) == QUOTE_B
    finally:
        final.close()
