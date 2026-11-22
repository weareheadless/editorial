from __future__ import annotations

import pytest

from editorial.models import Artifact, Source
from editorial.providers.verify import verify
from editorial.providers.writer import WriterHold, _verified_quotes

TEXT = (
    "Le kit contient un cercle nu et un cercle à jeton avec pieds en epoxy blanc. "
    "Le tissu est collé sur une feuille de PVC rigide appelée polyphane, puis fixé "
    "sur les cercles métalliques. Le montage annoncé prend moins d'une heure."
)


def source(source_id: str = "src_1") -> Source:
    return Source(id=source_id, url="https://example.org/kit", text=TEXT)


def test_only_quotes_found_verbatim_survive():
    payload = {
        "quotes": [
            {
                "source_id": "src_1",
                "quote": "Le tissu est collé sur une feuille de PVC rigide appelée polyphane, puis fixé sur les cercles métalliques.",
            },
            {
                "source_id": "src_1",
                "quote": "Le kit comprend aussi la colle et une notice illustrée.",
            },
        ]
    }
    verified = _verified_quotes(payload, [source()])
    assert len(verified) == 1
    assert verified[0].verdict == "supported"
    assert "polyphane" in verified[0].quote


def test_a_quote_from_the_wrong_source_is_rejected():
    payload = {
        "quotes": [
            {
                "source_id": "src_2",
                "quote": "Le tissu est collé sur une feuille de PVC rigide appelée polyphane, puis fixé sur les cercles métalliques.",
            }
        ]
    }
    with pytest.raises(WriterHold):
        _verified_quotes(payload, [source("src_1")])


def test_no_quotes_at_all_is_an_editorial_hold_not_a_draft():
    with pytest.raises(WriterHold):
        _verified_quotes({"quotes": []}, [source()])


def test_a_draft_without_claims_fails_verification():
    artifact = Artifact(title="A title", body_markdown="Un texte sans preuve.", slug="a-title")
    assert verify(artifact) == ["the draft states no verifiable claim"]


def test_only_the_callers_internal_paths_survive():
    from editorial.providers.writer import restrict_internal_links

    body = (
        "Dans [notre atelier](/atelier-tapisserie-normandie) nous pratiquons ces gestes. "
        "Pour un projet, [demandez un devis](/devis). "
        "Le crin vient de [la source](https://example.org/crin)."
    )
    cleaned, removed = restrict_internal_links(body, ["/devis"])
    assert removed == ["/atelier-tapisserie-normandie"]
    assert "[notre atelier]" not in cleaned
    assert "notre atelier" in cleaned
    assert "(/devis)" in cleaned
    assert "(https://example.org/crin)" in cleaned


def test_a_draft_that_ignores_its_verified_quotes_is_a_writer_failure_not_a_hold():
    """Insufficient evidence and a careless draft are different outcomes.

    The evidence was already extracted and verified before the writer ran. A
    draft that cites none of it is a writer defect worth retrying; calling it a
    hold told the owner the subject could not be supported, which was untrue.
    """
    import pytest

    from editorial.models import Brief, Coverage, Source
    from editorial.providers.writer import WriterError, WriterHold, _artifact_from_payload

    source = Source(id="src_1", url="https://example.test/a", text="A long enough sentence to quote.")
    quote = type("Q", (), {"quote": "A long enough sentence to quote.", "source_id": "src_1"})()
    brief = Brief.model_validate(
        {"tenant": "demo", "mode": "brief", "topic": {"question": "What changed in Tulum?"}}
    )

    with pytest.raises(WriterError) as failure:
        _artifact_from_payload(
            {
                "title": "A usable title",
                "body_markdown": "x" * 200,
                "claims": [],
            },
            brief=brief,
            locale="en",
            sources=[source],
            coverage=Coverage(),
            quotes=[quote],
            model="test",
        )

    assert not isinstance(failure.value, WriterHold)
    assert "verified quote" in str(failure.value)


def test_a_malformed_completion_is_retried_not_failed(monkeypatch):
    """A model that answers in prose is one bad completion, not a verdict.

    The retry loop caught connection and parsing errors but not the WriterError
    raised for "no JSON object", so the most likely upstream fumble escaped
    every attempt and failed a post that had already been researched.
    """
    import httpx

    from editorial.providers.writer import OpenAIWriter, WriterError

    responses = [
        "I'm sorry, I can't produce that.",  # not JSON
        '{"title": "ok"}',
    ]

    class Response:
        status_code = 200
        request = httpx.Request("POST", "https://example.test")

        def __init__(self, content: str):
            self._content = content

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": self._content}}]}

    monkeypatch.setattr(httpx, "post", lambda *a, **k: Response(responses.pop(0)))
    writer = OpenAIWriter(base_url="https://example.test", api_key="key", model="model")

    assert writer._call("system", "user") == {"title": "ok"}
    assert not responses
