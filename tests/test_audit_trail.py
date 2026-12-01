"""The receipt says "verified"; this is what makes that repeatable.

A published article is stored without the text its claims were checked against,
so every attempt to re-verify one reported "not found verbatim" for every claim.
That is indistinguishable from an article full of fabrications, which is the
worst possible failure for an audit: it is silent and it looks like a catastrophe.

These tests hold the property: what shipped can be checked again, and the result
means the same thing it did on the day.
"""

from __future__ import annotations

from editorial.models import Artifact, Claim, Source
from editorial.providers import verify as verifier
from editorial.store import Store

TEXT = (
    "Las unidades vendidas pasaron de 3 mil 487 en 2023 a mil 711 en 2025. "
    "La incidencia económica y el exceso de oferta frenaron las decisiones de compra."
)
QUOTE = "Las unidades vendidas pasaron de 3 mil 487 en 2023 a mil 711 en 2025."


def _artifact(sources: list[Source]) -> Artifact:
    return Artifact(
        id="art_post_x_en_r1",
        post_id="post_x",
        locale="en",
        title="A market reading",
        slug="a-market-reading",
        body_markdown="## Units\n\nUnits sold fell from 3,487 in 2023 to 1,711 in 2025.",
        sources=sources,
        claims=[Claim(text="Units sold fell from 3,487", quote=QUOTE, source_id="src_1")],
    )


def test_the_text_a_source_was_read_as_survives_the_round_trip(tmp_path):
    store = Store(tmp_path / "editorial.db")
    source = Source(id="src_1", url="https://example.mx/a", text=TEXT,
                    sha256="sha256:aaaa", passages=[TEXT[:120]])
    store.put_sources([source])

    stored = Artifact.model_validate_json(_artifact(
        [Source(id="src_1", url="https://example.mx/a", sha256="sha256:aaaa")]
    ).model_dump_json())
    # The artifact document does not carry the text: that is deliberate, an
    # artifact is what a destination consumes.
    assert stored.sources[0].text == ""

    store.rehydrate(stored)
    assert stored.sources[0].text == TEXT
    assert verifier.verify(stored) == []


def test_a_published_article_can_be_re_verified_after_the_run(tmp_path):
    """The whole point: the check is repeatable, not a claim in a receipt."""
    store = Store(tmp_path / "editorial.db")
    store.put_sources([Source(id="src_1", url="https://example.mx/a", text=TEXT,
                              sha256="sha256:bbbb")])
    shipped = _artifact([Source(id="src_1", url="https://example.mx/a", sha256="sha256:bbbb")])
    store.put_artifact(shipped)

    reloaded = store.get_post("post_x")
    assert reloaded is None  # no post row is needed to re-check an artifact

    from editorial.models import Artifact as A

    rows = store._conn.execute("SELECT doc FROM artifacts WHERE post_id='post_x'").fetchall()
    artifact = A.model_validate_json(rows[0]["doc"])
    assert artifact.sources[0].text == ""
    store.rehydrate(artifact)
    assert verifier.verify(artifact) == []


def test_a_source_that_was_never_kept_is_reported_rather_than_passing(tmp_path):
    """Silence would read as "passed". It has to say what it could not check."""
    store = Store(tmp_path / "editorial.db")
    artifact = _artifact([Source(id="src_1", url="https://example.mx/a",
                                 sha256="sha256:never-stored")])
    store.rehydrate(artifact)
    assert artifact.sources[0].text == ""
    # With no text the claim cannot be matched, and that is an issue, not a pass.
    assert verifier.verify(artifact) != []


def test_the_same_source_read_twice_is_stored_once(tmp_path):
    store = Store(tmp_path / "editorial.db")
    source = Source(id="src_1", url="https://example.mx/a", text=TEXT, sha256="sha256:cccc")
    store.put_sources([source, source, Source(id="src_2", url="https://example.mx/a",
                                              text=TEXT, sha256="sha256:cccc")])
    count = store._conn.execute("SELECT COUNT(*) FROM source_texts").fetchone()[0]
    assert count == 1
