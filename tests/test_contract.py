from __future__ import annotations

import pytest
from pydantic import ValidationError

from editorial.models import Brief, slugify


def test_slug_is_deterministic():
    assert slugify("A 48% Correction, But It Doesn't Close!") == "a-48-correction-but-it-doesn-t-close"
    assert slugify("   ") == "post"


def test_brief_needs_a_question_or_keyword():
    with pytest.raises(ValidationError):
        Brief.model_validate({"tenant": "x"})


def test_update_target_needs_an_identity():
    with pytest.raises(ValidationError):
        Brief.model_validate(
            {
                "tenant": "x",
                "mode": "brief",
                "topic": {"question": "What changed?"},
                "target": {"mode": "update"},
            }
        )


def test_locales_are_normalised_and_unique():
    brief = Brief.model_validate(
        {
            "tenant": "x",
            "mode": "brief",
            "topic": {"question": "What changed?"},
            "locales": ["EN", "es", "en", "pt-br"],
        }
    )
    assert brief.locales == ["en", "es", "pt-br"]


def test_locale_rejects_nonsense():
    for bad in ("english", "e", "en_US", "../../etc", "en-", "-en"):
        with pytest.raises(ValidationError):
            Brief.model_validate(
                {"tenant": "x", "mode": "brief", "topic": {"question": "q"}, "locales": [bad]}
            )


def test_locale_keeps_a_region_it_can_spell():
    """`es-419` is the Spanish this business publishes: it must not collapse to `es`."""
    brief = Brief.model_validate(
        {
            "tenant": "x",
            "mode": "brief",
            "topic": {"question": "What changed?"},
            "locales": ["es-419", "zh-Hant", "EN-us"],
        }
    )
    assert brief.locales == ["es-419", "zh-hant", "en-us"]


def test_fingerprint_ignores_provenance_but_not_body():
    from editorial.models import Artifact, Source

    source = Source(id="s1", url="https://example.org", sha256="sha256:1")
    first = Artifact(title="Title here", body_markdown="Body", slug="title-here", sources=[source])
    second = Artifact(title="Title here", body_markdown="Body", slug="title-here", sources=[source])
    assert first.fingerprint() == second.fingerprint()
    second.body_markdown = "Body changed"
    assert first.fingerprint() != second.fingerprint()
