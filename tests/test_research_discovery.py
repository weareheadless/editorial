"""Discovery finds documents; it never becomes the evidence.

The researcher chooses which pages to read. The verifier still checks every quote
against the text of those pages, so a model's answer can never stand in for a
source that actually said something.
"""

from __future__ import annotations

import pytest

from editorial.models import PostState
from editorial.providers import research, verify
from editorial.providers.research import DeepSeekDiscovery, ResearchError
from editorial.providers.writer import FakeWriter

from .conftest import make_brief, new_post

PAGE = (
    "Camila Cabello's makeup artist Yasmin Istanbouli used the YSL Skin Affair "
    "Soft Glow Cushion Foundation for the red carpet, with YSL All Hours Hyper "
    "Bronzer in shade Buff Dune 02 and the Kiss Shaper liner in Spicy Smoke 106. "
    "She said the rule for the look was to layer each product little by little "
    "so the skin still reads as skin under the lights of the arena. "
    "For the eyes she kept the liner tight to the lash line instead of a wing, "
    "and finished with the Lovenude Lip Blusher in Nude Lavalliere shade 8. "
    "The look was built for photographs taken with flash at a distance, which "
    "is why the base is luminous rather than matte and the blush sits high on "
    "the cheekbone. Istanbouli prepped the skin with a hydrating primer and "
    "pressed the cushion foundation in with a damp sponge, then powdered only "
    "the centre of the face so the outer cheeks kept their sheen."
)


@pytest.fixture(autouse=True)
def public_web(monkeypatch):
    """The tests name the pages; hostname resolution is not what they assert."""
    monkeypatch.setattr(research, "_public_host", lambda url: True)


def topic_brief(**overrides):
    """A brief that names a topic and no pages: the discovery case."""
    overrides.setdefault(
        "evidence", {"source_urls": [], "bundle_path": "", "min_sources": 1}
    )
    return make_brief(**overrides)


class FakeDiscovery(DeepSeekDiscovery):
    """A discovery provider whose network is a dictionary."""

    def __init__(self, *, researched=None, results=None, pages=None):
        super().__init__(api_key="test-key")
        self._researched = researched
        self._results = results
        self._pages = pages or {}
        self.fetched: list[str] = []

    def _deep_search(self, brief):
        if self._researched is None:
            return [], []
        return self._researched(brief)

    def _search(self, query, *, brief):
        if self._results is None:
            return []
        return self._results(query)

    def _fetch(self, url):
        self.fetched.append(url)
        if url not in self._pages:
            raise ResearchError(f"could not fetch {url}")
        return "A page", self._pages[url]


def test_the_pages_the_researcher_read_are_fetched_and_stored():
    discovery = FakeDiscovery(
        researched=lambda brief: (
            [{"url": "https://example.com/beauty", "title": "Red carpet beauty"}],
            [],
        ),
        pages={"https://example.com/beauty": PAGE},
    )
    sources, errors = research.gather(topic_brief(), discovery=discovery)

    assert errors == []
    assert discovery.fetched == ["https://example.com/beauty"]
    assert sources[0].title == "Red carpet beauty"
    assert sources[0].publisher == "example.com"
    assert "Buff Dune 02" in sources[0].text


def test_a_page_without_text_is_read_once_not_twice():
    """Search may already carry the text; the page must not be fetched again."""
    discovery = FakeDiscovery(
        researched=lambda brief: (
            [{"url": "https://example.com/a", "title": "A", "content": PAGE}],
            [],
        )
    )
    sources, _ = research.gather(topic_brief(), discovery=discovery)

    assert discovery.fetched == []
    assert sources[0].text.startswith("Camila Cabello")


def test_an_unreadable_page_is_reported_and_excluded():
    discovery = FakeDiscovery(
        researched=lambda brief: ([{"url": "https://gone.example/a"}], []), pages={}
    )
    sources, errors = research.gather(topic_brief(), discovery=discovery)

    assert sources == []
    assert any("gone.example" in error for error in errors)


def test_a_plain_search_is_the_fallback_when_deep_search_finds_nothing():
    discovery = FakeDiscovery(
        researched=None,
        results=lambda query: [
            {"url": "https://example.com/b", "title": "B", "content": PAGE}
        ],
    )
    sources, errors = research.gather(topic_brief(), discovery=discovery)

    assert errors == []
    assert sources[0].url == "https://example.com/b"


def test_nothing_found_is_an_error_the_caller_sees():
    discovery = FakeDiscovery(researched=lambda brief: ([], []), results=lambda q: [])
    sources, errors = research.gather(topic_brief(), discovery=discovery)

    assert sources == []
    assert errors == ["the research step found no pages for this topic"]


def test_discovery_is_never_used_when_the_caller_named_pages():
    def explode(brief):  # pragma: no cover - must not run
        raise AssertionError("discovery must not research a brief that has evidence")

    discovery = FakeDiscovery(researched=explode)
    brief = make_brief(evidence={"bundle_path": "examples/evidence.json", "min_sources": 1})
    sources, errors = research.gather(brief, discovery=discovery)

    assert sources and errors == []


def test_a_topic_without_discovery_fails_loudly_instead_of_writing_from_nothing():
    with pytest.raises(ResearchError, match="names no pages"):
        research.gather(topic_brief(), discovery=None)


def test_a_keyless_provider_says_so_rather_than_searching_anonymously():
    discovery = DeepSeekDiscovery(api_key="")
    with pytest.raises(ResearchError, match="DEEPSEEK_API_KEY"):
        discovery.discover(topic_brief())


def test_the_researcher_is_asked_for_pages_not_prose():
    prompt = DeepSeekDiscovery(api_key="k")._research_prompt(topic_brief(locales=["es", "en"]))

    assert "Do not write the piece" in prompt
    assert "one URL per line" in prompt
    assert "es, en" in prompt


def test_the_researcher_cites_before_it_merely_saw():
    """A cited page outranks a page that only appeared in a result list."""
    import httpx

    def fake_post(url, json=None, headers=None, timeout=None):
        class Response:
            status_code = 200

            def json(self):
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "https://seen.example/c",
                                "server_tool_calls": [
                                    {
                                        "calls": [
                                            {
                                                "action": {"type": "search"},
                                                "sources": [
                                                    {"url": "https://seen.example/c"},
                                                    {"url": "https://cited.example/a"},
                                                ],
                                            },
                                            {
                                                "action": {"type": "open_page"},
                                                "page": {"url": "https://opened.example/b"},
                                            },
                                        ]
                                    }
                                ],
                                "annotations": [
                                    {
                                        "url_citation": {
                                            "url": "https://cited.example/a",
                                            "title": "Cited",
                                        }
                                    }
                                ],
                            }
                        }
                    ]
                }

        return Response()

    original = research.httpx.post
    research.httpx.post = fake_post
    try:
        rows, errors = DeepSeekDiscovery(api_key="k")._deep_search(topic_brief())
    finally:
        research.httpx.post = original

    assert errors == []
    assert [row["url"] for row in rows] == [
        "https://cited.example/a",
        "https://opened.example/b",
        "https://seen.example/c",
    ]
    assert rows[0]["title"] == "Cited"


def test_a_quote_the_page_did_not_contain_is_refused(store, orchestrator):
    """The fetched text is the floor: a fluent sentence is not evidence."""

    class SummarisingWriter(FakeWriter):
        name = "summarising"

        def write(self, *, brief, sources, locale, **kwargs):
            from editorial.models import Claim

            artifact = super().write(
                brief=brief, voice=None, locale=locale, sources=sources
            )
            # The page never says she used 40 percent more product on tour. A
            # fluent sentence with a number in it is not evidence.
            artifact.claims = [
                Claim(
                    text="She used 40 percent more of the liner on tour than at home.",
                    source_id=sources[0].id,
                )
            ]
            return artifact

    orchestrator.discovery = FakeDiscovery(
        researched=lambda brief: ([{"url": "https://example.com/beauty"}], []),
        pages={"https://example.com/beauty": PAGE},
    )
    orchestrator.writer = SummarisingWriter()

    result = orchestrator.run(new_post(store, topic_brief()).id)

    assert result.state == PostState.HELD
    assert "unproved fact" in result.error


def test_the_verifier_accepts_a_quote_the_fetched_page_contained(store, orchestrator):
    class QuotingWriter(FakeWriter):
        name = "quoting"

        def write(self, *, brief, sources, locale, **kwargs):
            from editorial.models import Claim

            artifact = super().write(
                brief=brief, voice=None, locale=locale, sources=sources
            )
            # Stated in the article's own words, proved by the page it read.
            artifact.claims = [
                Claim(
                    text="The bronzer is Buff Dune 02 and the liner is Spicy Smoke 106.",
                    quote=(
                        "YSL All Hours Hyper Bronzer in shade Buff Dune 02 and the "
                        "Kiss Shaper liner in Spicy Smoke 106"
                    ),
                    source_id=sources[0].id,
                )
            ]
            return artifact

    orchestrator.discovery = FakeDiscovery(
        researched=lambda brief: ([{"url": "https://example.com/beauty"}], []),
        pages={"https://example.com/beauty": PAGE},
    )
    orchestrator.writer = QuotingWriter()

    result = orchestrator.run(new_post(store, topic_brief()).id)

    assert result.state != PostState.FAILED
    assert verify.unsupported(result.artifacts["en"]) == []
