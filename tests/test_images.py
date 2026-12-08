from __future__ import annotations

import pytest

from editorial.models import Brief
from editorial.providers import images
from editorial.providers.voice import load_voice
from editorial.providers.writer import _system_prompt, normalize_headings


def photo(photo_id: str, photographer: str = "Camille Martin") -> dict:
    return {
        "id": photo_id,
        "width": 1600,
        "height": 1067,
        "alt_description": "un fauteuil en cours de retapissage",
        "urls": {"regular": f"https://images.unsplash.com/photo-{photo_id}"},
        "links": {
            "html": f"https://unsplash.com/photos/{photo_id}",
            "download_location": f"https://api.unsplash.com/photos/{photo_id}/download",
        },
        "user": {"name": photographer, "links": {"html": f"https://unsplash.com/@{photo_id}"}},
    }


BODY = """## Dégarnissage

Le dégarnissage retire l'ancien tissu.

## Sanglage

Le sanglage tend les sangles neuves.

## Couverture

La couverture referme le fauteuil.
"""


@pytest.fixture(autouse=True)
def unsplash(monkeypatch):
    monkeypatch.setenv("UNSPLASH_ACCESS_KEY", "test-key")
    monkeypatch.delenv("EDITORIAL_IMAGES", raising=False)
    monkeypatch.setenv("EDITORIAL_IMAGES_MAX", "3")
    counter = {"n": 0}

    def search(query: str):
        counter["n"] += 1
        return [photo(f"p{counter['n']}_{index}") for index in range(3)]

    monkeypatch.setattr(images, "_search", search)
    monkeypatch.setattr(images, "_download", lambda row: None)


def brief() -> Brief:
    return Brief(
        tenant="atelier-harmonie",
        topic={"question": "comment retapisser un fauteuil", "primary_keyword": "retapisser fauteuil"},
        locales=["fr"],
    )


def test_a_cover_and_spread_inline_markers():
    body, assets = images.plan_images(
        brief=brief(), locale="fr", body=BODY, tenant="atelier-harmonie", seed="post-1"
    )
    assert [asset["role"] for asset in assets] == ["cover", "inline", "inline"]
    assert [asset["id"] for asset in assets] == ["img_1", "img_2", "img_3"]
    # Markers sit under their own heading, never on the heading line.
    assert "## Dégarnissage\n\n<!-- image: img_2 -->" in body
    assert "## Sanglage\n\n<!-- image: img_3 -->" in body
    assert "<!-- image: img_1 -->" not in body  # the cover is the hero, not inline
    for asset in assets:
        assert asset["credit"].startswith("Photo de ")
        assert "utm_source=atelier-harmonie" in asset["credit_url"]
        assert asset["alt"]
        assert asset["url"].startswith("https://images.unsplash.com/")


def test_the_writers_english_queries_win(monkeypatch):
    seen: list[str] = []

    def search(query: str):
        seen.append(query)
        return [photo(f"q{len(seen)}_{index}") for index in range(3)]

    monkeypatch.setattr(images, "_search", search)
    images.plan_images(
        brief=brief(),
        locale="fr",
        body=BODY,
        tenant="atelier-harmonie",
        queries={"": "upholstery workshop", "Dégarnissage": "armchair upholstery"},
    )
    assert seen[0] == "upholstery workshop"
    assert "armchair upholstery" in seen


def test_the_body_is_untouched_when_images_are_off(monkeypatch):
    monkeypatch.setenv("EDITORIAL_IMAGES", "none")
    body, assets = images.plan_images(
        brief=brief(), locale="fr", body=BODY, tenant="atelier-harmonie"
    )
    assert body == BODY
    assert assets == []


def test_no_headings_still_leaves_a_cover(monkeypatch):
    monkeypatch.setenv("EDITORIAL_IMAGES_MAX", "1")
    body, assets = images.plan_images(
        brief=brief(), locale="fr", body="Un seul paragraphe, sans intertitre.", tenant="atelier-harmonie"
    )
    assert body == "Un seul paragraphe, sans intertitre."
    assert [asset["role"] for asset in assets] == ["cover"]


def test_bold_pseudo_headings_become_real_sections():
    body = """**Introduction**

Un paragraphe.

**Étape 1 : le dégarnissage**

Un autre paragraphe.

**Étape 2 : le sanglage**

Encore un.
"""
    normalized = normalize_headings(body)
    assert "## Introduction" in normalized
    assert "## Étape 1 : le dégarnissage" in normalized
    assert "**Introduction**" not in normalized


def test_real_headings_are_left_alone():
    body = "## Déjà un titre\n\n**Un mot en gras** dans une phrase.\n\n## Un autre\n\nTexte."
    assert normalize_headings(body) == body


def test_the_search_query_drops_interview_wording():
    assert images.search_query("comment retapisser un fauteuil soi même") == "retapisser fauteuil"
    assert images.search_query("Étape 1 — Le dégarnissage") == "étape dégarnissage"


def test_voice_identity_is_carried_into_the_system_prompt(tmp_path):
    import json

    path = tmp_path / "atelier.json"
    path.write_text(
        json.dumps(
            {
                "id": "atelier",
                "name": "Atelier de l'Harmonie",
                "guidance": "Écris pour des particuliers.",
                "identity": "Tu es l'atelier et tu parles à la première personne du pluriel.",
            }
        )
    )
    voice = load_voice(str(tmp_path), "atelier")
    prompt = _system_prompt(voice, "fr")
    assert "première personne du pluriel" in prompt
    # The identity is context. The rule that used to follow it was one of the
    # sentences removed when the pipeline stopped legislating about prose.
    assert "Never use the third person for the site itself" not in prompt


def test_a_cover_query_too_specific_for_the_library_still_yields_a_cover(monkeypatch):
    """A piece must not publish with no picture because a phrase missed.

    The writer proposed "Tulum condominium construction site" for the cover,
    Unsplash returned nothing for it, and the article published with no hero
    while every inline query worked. The phrase is shortened a word at a time,
    stopping at two words so the cover still describes the piece.
    """
    seen: list[str] = []

    def search(query: str):
        seen.append(query)
        # Nothing until the phrase is down to two words.
        if len(query.split()) > 2:
            return []
        return [photo("ok")]

    monkeypatch.setattr(images, "_search", search)
    _body, assets = images.plan_images(
        brief=brief(), locale="fr", body=BODY, tenant="atelier-harmonie",
        queries={"": "retapisser fauteuil ancien atelier"},
    )
    cover = next(a for a in assets if a["role"] == "cover")
    assert cover["query"] == "retapisser fauteuil"
