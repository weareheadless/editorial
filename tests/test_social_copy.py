"""The desk writes the copy for a social post.

The route is the contract crawlseo calls before it commissions a post: the
decision and its evidence in, the four strings out. What is asserted here is the
shape of the answer and the refusal to invent one, not the taste of the words —
that is what the model is for and what the human draft read is for.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from editorial.api import create_app
from editorial.config import Settings
from editorial.social_copy import FakeWriter, SocialCopy, SocialCopyError, parse_copy


class StubWriter:
    name = "stub"
    model = "stub-1"

    def __init__(self, copy=None, error=None):
        self.copy = copy
        self.error = error

    def write(self, **kwargs):
        if self.error:
            raise self.error
        self.kwargs = kwargs
        return self.copy or SocialCopy(
            kicker="NORTH PLAYA",
            headline="Xcalacoco turns residential",
            subline="The beach road is becoming an address.",
            caption="Two sentences about the neighbourhood.",
        )


def _client(writer):
    settings = Settings.from_env()
    settings.allow_anon = True
    settings.ensure_dirs()
    return TestClient(create_app(settings, start_worker=False, social_copy=writer))


BODY = {
    "tenant": "susimacdonald",
    "locale": "en",
    "subject": "Playa del Carmen",
    "angle": "Xcalacoco is turning residential",
    "voice": {"tone": ["calm", "precise"], "sample": "Not the postcard version."},
    "brand": {"name": "Susana MacDonald", "persona": {"positioning": "Keep the capital."}},
    "evidence": [{"text": "The beach road is filling with year-round residents", "source_url": "https://example.test/a"}],
}


def test_copy_comes_back_in_the_four_strings_the_post_carries():
    response = _client(StubWriter()).post("/v1/social/copy", json=BODY)
    assert response.status_code == 200
    body = response.json()
    assert body["copy"] == {
        "kicker": "NORTH PLAYA",
        "headline": "Xcalacoco turns residential",
        "subline": "The beach road is becoming an address.",
        "caption": "Two sentences about the neighbourhood.",
        "facts": [],
    }
    assert body["model"] == "stub-1"
    assert body["tenant"] == "susimacdonald"


def test_the_decision_and_its_evidence_reach_the_writer():
    writer = StubWriter()
    _client(writer).post("/v1/social/copy", json=BODY)
    assert writer.kwargs["subject"] == "Playa del Carmen"
    assert writer.kwargs["evidence"] == BODY["evidence"]
    assert writer.kwargs["brand"]["persona"]["positioning"] == "Keep the capital."


def test_no_copy_is_a_gateway_error_not_a_fallback():
    response = _client(StubWriter(error=SocialCopyError("no headline"))).post("/v1/social/copy", json=BODY)
    assert response.status_code == 502
    assert "no headline" in response.json()["error"]


class TestParse:
    def test_reads_a_json_object(self):
        copy = parse_copy('{"kicker":"A","headline":"H","subline":"S","caption":"C"}')
        assert copy.headline == "H"

    def test_reads_json_wrapped_in_a_fence(self):
        copy = parse_copy('```json\n{"headline":"H","caption":"C"}\n```')
        assert copy.headline == "H"

    def test_refuses_a_headline_or_caption_that_is_missing(self):
        with pytest.raises(SocialCopyError):
            parse_copy('{"headline":"","caption":"C"}')
        with pytest.raises(SocialCopyError):
            parse_copy('{"headline":"H"}')

    def test_reads_the_cover_lines_with_their_sources_and_caps_them(self):
        copy = parse_copy(
            '{"headline":"H","caption":"C","facts":['
            '{"text":"Two bedrooms from $310,000","source_url":"https://a"},'
            '{"text":"","source_url":"https://b"},'
            '{"text":"x","source_url":"https://c"},{"text":"y","source_url":"https://d"},'
            '{"text":"z","source_url":"https://e"}]}'
        )
        assert copy.facts == (
            {"text": "Two bedrooms from $310,000", "source_url": "https://a"},
            {"text": "x", "source_url": "https://c"},
            {"text": "y", "source_url": "https://d"},
            {"text": "z", "source_url": "https://e"},
        )

    def test_refuses_prose(self):
        with pytest.raises(SocialCopyError):
            parse_copy("Here are some words.")


def test_the_fake_writer_still_returns_usable_copy():
    copy = FakeWriter().write(
        locale="en", subject="Playa", angle="It is a neighbourhood now.", voice={}, brand={}, evidence=[]
    )
    assert copy.headline == "It is a neighbourhood now"
    assert copy.caption.endswith(".")


def test_a_kicker_that_omits_the_place_is_not_a_usable_copy():
    from editorial.social_copy import names_place

    assert names_place("AVENIDA 10, PLAYA DEL CARMEN", "Playa del Carmen")
    assert names_place("PLAYA DEL CARMEN · AVENIDA 10", "Playa del Carmen")
    assert not names_place("AVENIDA 10", "Playa del Carmen")


def test_research_passages_reach_the_social_writer_whole_and_bounded():
    from editorial.social_copy import user_prompt

    passage = "START_" + "x" * (12000 - len("START_") - len("_TAIL")) + "_TAIL"
    assert len(passage) == 12000
    research = [
        {"theme": f"theme {index}", "summary": "summary", "passages": [passage]}
        for index in range(9)
    ]
    prompt = user_prompt(
        locale="en",
        subject="Playa del Carmen",
        angle="Angle",
        voice={},
        brand={},
        evidence=[],
        research=research,
    )
    for index in range(9):
        assert f"theme {index}" in prompt
    assert prompt.count(passage) == 9

    many_passages = user_prompt(
        locale="en",
        subject="Playa del Carmen",
        angle="Angle",
        voice={},
        brand={},
        evidence=[],
        research=[
            {
                "theme": "all passages",
                "summary": "summary",
                "passages": [f"passage-{index}" for index in range(7)],
            }
        ],
    )
    for index in range(7):
        assert f"passage-{index}" in many_passages

    with pytest.raises(SocialCopyError, match="passage_overflow"):
        user_prompt(
            locale="en",
            subject="Playa del Carmen",
            angle="Angle",
            voice={},
            brand={},
            evidence=[],
            research=[{"theme": "t", "summary": "s", "passages": ["x" * 12001]}],
        )


def test_social_writer_total_research_passages_bound(monkeypatch):
    from editorial import social_copy

    monkeypatch.setattr(social_copy, "PASSAGE_TOTAL_CHAR_LIMIT", 12000)
    with pytest.raises(SocialCopyError, match="passages_total_overflow"):
        social_copy.user_prompt(
            locale="en",
            subject="Playa del Carmen",
            angle="Angle",
            voice={},
            brand={},
            evidence=[],
            research=[
                {"theme": "t", "summary": "s", "passages": ["x" * 6000, "y" * 6000, "z"]}
            ],
        )
