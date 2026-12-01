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


def test_the_cover_is_searched_from_the_subject_not_the_writers_own_phrase(monkeypatch):
    """The cover must be of the subject, not a metaphor the writer invented.

    The writer proposed "aerial Caribbean coastline highway" for an article about
    Tulum, and that became the hero image of a market piece. The place the brief
    names leads the cover query; the writer's per-section queries still shape the
    inline pictures.
    """
    seen: list[str] = []

    def search(query: str):
        seen.append(query)
        return [photo(f"q{len(seen)}_{index}") for index in range(3)]

    monkeypatch.setattr(images, "_search", search)
    located = Brief(
        tenant="atelier-harmonie",
        topic={"question": "comment retapisser un fauteuil",
               "primary_keyword": "retapisser fauteuil"},
        locales=["fr"],
        business={"location": "Normandie, France"},
    )
    images.plan_images(
        brief=located,
        locale="fr",
        body=BODY,
        tenant="atelier-harmonie",
        queries={"": "upholstery workshop", "Dégarnissage": "armchair upholstery"},
    )
    # The place from the brief is the cover search: a market keyword dilutes it
    # and returns a picture of something else entirely.
    assert seen[0] == "Normandie", seen[0]
    assert "upholstery workshop" not in seen[0]
    # The writer's section query still chooses the inline picture.
    assert "armchair upholstery" in seen


def test_without_a_place_the_keyword_still_searches_the_cover(monkeypatch):
    seen: list[str] = []

    def search(query: str):
        seen.append(query)
        return [photo(f"q{len(seen)}_{index}") for index in range(3)]

    monkeypatch.setattr(images, "_search", search)
    images.plan_images(
        brief=brief(), locale="fr", body=BODY, tenant="atelier-harmonie",
        queries={"": "upholstery workshop"},
    )
    # No place recorded: the article's own keyword carries the cover, and the
    # writer's abstract phrase is not what gets searched first.
    assert seen[0] == "retapisser fauteuil"


def test_an_off_subject_cover_is_refused(monkeypatch):
    """A photograph of a ledger is not a picture of a place."""

    def search(query: str):
        if "Normandie" in query or "normandie" in query:
            # Unsplash's answer to an abstract query, none of it the subject.
            return [
                {**photo("ledger"), "alt_description": "a handwritten ledger with a pen",
                 "description": "document paper desk"},
            ]
        return [photo("right")]

    monkeypatch.setattr(images, "_search", search)
    _body, assets = images.plan_images(
        brief=brief(), locale="fr", body=BODY, tenant="atelier-harmonie"
    )
    cover = next(a for a in assets if a["role"] == "cover")
    assert "ledger" not in (cover["alt"] or "").lower()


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
    assert "Never use the third person for the site itself" in prompt
