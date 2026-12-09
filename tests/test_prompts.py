"""Prompts as parts: readable, versioned, and honest about what a change reaches.

An instruction block used to live only in a Python string, so "try one sentence
differently" was a deploy and "why did this piece come out like that" was a
`git log`. These tests pin the three things that make the console safe:

* the default is the text that shipped — an override replaces the block, not the
  assignment, the sources or the JSON shape;
* a save appends a version and never rewrites one, so an artifact's stamp still
  resolves afterwards;
* only a token with `write` may change it, because a prompt is fleet-wide.
"""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from editorial.api import create_app
from editorial.config import Settings, Token
from editorial.prompts import Prompts, version_of
from editorial.providers.writer import OpenAIWriter, _write_prompt
from editorial.store import Store

from .conftest import make_brief
from editorial.models import Source


def test_the_default_block_is_the_text_that_shipped():
    text = Prompts().render("writer.article", locale="fr")
    assert text.startswith("Write it in fr.")
    # The JSON shape is content, not a placeholder: a render must not touch it.
    assert "claims: [{text, source_id}]" in text
    assert "images: [{heading, query, alt}]" in text


def test_an_override_replaces_the_instruction_block_only(tmp_path: Path):
    book = Prompts(tmp_path / "prompts")
    book.save(
        "writer.article",
        "Write it in {locale}, and never use the word 'delve'.",
    )
    assert book.overridden("writer.article")

    prompt = _write_prompt(
        brief=make_brief(),
        locale="fr",
        sources=[],
        instructions=book.render("writer.article", locale="fr"),
    )
    # The changed block took effect …
    assert prompt.endswith("Write it in fr, and never use the word 'delve'.")
    # … and the assignment and the source catalogue are still the writer's.
    assert "What changed in Tulum condo prices in 2026?" in prompt
    assert "The reporting:" in prompt


def test_a_version_is_appended_and_never_rewritten(tmp_path: Path):
    book = Prompts(tmp_path / "prompts")
    store = Store(tmp_path / "prompts.db")

    first = book.save("writer.guide", "First text about {locale}.")
    store.record_prompt("writer.guide", first, book.text("writer.guide"), actor="me")
    second = book.save("writer.guide", "Second text about {locale}.")
    store.record_prompt("writer.guide", second, book.text("writer.guide"), actor="me")

    history = store.prompt_history("writer.guide")
    assert [row["version"] for row in history] == [second, first]
    assert first != second

    # The earlier version is still resolvable from the ledger.
    assert store.prompt_history("writer.guide")[-1]["version"] == first

    # Saving the same text again is the same version, not a new one.
    assert book.save("writer.guide", "Second text about {locale}.") == second
    store.record_prompt("writer.guide", second, "Second text about {locale}.")
    assert len(store.prompt_history("writer.guide")) == 2


def test_the_writer_stamps_the_version_it_used(tmp_path: Path):
    book = Prompts(tmp_path / "prompts")
    book.save("writer.article", "Write it in {locale} for the console test.")
    writer = OpenAIWriter(prompts=book)

    payload = {
        "title": "A title about the market",
        "dek": "A standfirst",
        "slug": "a-title",
        "body_markdown": (
            "## One\n\nA paragraph long enough to look like prose, with no quote in it, "
            "written so the writer's own guard against a stub draft does not fire before "
            "the version stamp can be observed. It carries no claim and needs none."
        ),
        "excerpt": "A standfirst.",
        "meta_title": "A title",
        "meta_description": "A description of what the piece establishes for a reader.",
        "claims": [{"text": "A page of reporting states this.", "source_id": "src_1"}],
        "images": [],
    }
    captured: dict = {}

    def fake_call(system: str, user: str):
        captured["system"] = system
        captured["user"] = user
        return payload

    writer._call = fake_call  # type: ignore[assignment]
    source = Source(id="src_1", url="https://example.org/a", title="Example", text="A page of reporting.")
    artifact = writer.write(
        brief=make_brief(), voice=_voice(), locale="en", sources=[source]
    )

    assert "for the console test" in captured["user"]
    assert artifact.editorial["prompts"] == {
        "writer.article": version_of("Write it in {locale} for the console test.")
    }


def _voice():
    from editorial.providers.voice import Voice

    return Voice(
        id="demo",
        name="demo",
        guidance="Plain words.",
        banned=[],
        locale_guidance={},
        identity="You write for a demo business.",
    )


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=str(tmp_path / "console.db"),
        artifact_dir=str(tmp_path / "artifacts"),
        voice_dir=str(Path(__file__).resolve().parents[1] / "voices"),
        candidate_file=str(tmp_path / "candidates.json"),
        prompt_dir=str(tmp_path / "prompts"),
        writer="fake",
        adapters={"filesystem"},
        tokens={
            "host": Token(token="host", tenant="host", scopes={"read", "write"}, tenants=frozenset({"*"})),
            "reader": Token(token="reader", tenant="host", scopes={"read"}, tenants=frozenset({"*"})),
        },
    )


def test_the_prompts_page_shows_the_parts_and_their_versions(tmp_path):
    settings = _settings(tmp_path)
    with TestClient(create_app(settings, start_worker=False)) as client:
        client.post("/console/login", data={"token": "host"})
        page = client.get("/console/prompts")
        assert page.status_code == 200
        for name in ("writer.article", "writer.guide", "translator.system", "translator.user"):
            assert name in page.text
        assert "sha256:" in page.text
        assert "code default" in page.text


def test_only_a_write_token_may_change_a_prompt(tmp_path):
    settings = _settings(tmp_path)
    with TestClient(create_app(settings, start_worker=False)) as client:
        client.post("/console/login", data={"token": "reader"})
        refused = client.post(
            "/console/prompts/writer.article",
            data={"action": "save", "text": "nope", "note": ""},
            follow_redirects=False,
        )
        assert refused.status_code == 403
        assert not (Path(settings.prompt_dir) / "writer.article.txt").exists()

        client.post("/console/login", data={"token": "host"})
        saved = client.post(
            "/console/prompts/writer.article",
            data={"action": "save", "text": "Write it in {locale} as a test.", "note": "trial"},
            follow_redirects=False,
        )
        assert saved.status_code == 303
        assert (Path(settings.prompt_dir) / "writer.article.txt").is_file()

        page = client.get("/console/prompts")
        assert "changed on this host" in page.text
        assert "trial" in page.text

        reset = client.post(
            "/console/prompts/writer.article",
            data={"action": "reset"},
            follow_redirects=False,
        )
        assert reset.status_code == 303
        assert not (Path(settings.prompt_dir) / "writer.article.txt").exists()
