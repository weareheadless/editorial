"""The writer's contract: it writes the piece and attributes its facts.

There is no extraction stage any more, and nothing asks the writer to reproduce
its sources. What replaces both is one requirement — name the document behind
each fact — and verification that proves the fact from that document.
"""

from __future__ import annotations

import pytest

from editorial.models import Artifact, Brief, Claim, Coverage, Source
from editorial.providers.verify import verify
from editorial.providers.writer import (
    WriterError,
    _artifact_from_payload,
    restrict_internal_links,
)

TEXT = (
    "Le kit contient un cercle nu et un cercle à jeton avec pieds en epoxy blanc. "
    "Le tissu est collé sur une feuille de PVC rigide appelée polyphane, puis fixé "
    "sur les cercles métalliques. Le montage annoncé prend moins d'une heure."
)


def source(source_id: str = "src_1") -> Source:
    return Source(id=source_id, url="https://example.org/kit", text=TEXT, passages=[TEXT])


def brief() -> Brief:
    return Brief.model_validate(
        {"tenant": "demo", "mode": "brief", "topic": {"question": "Comment monter le kit ?"}}
    )


def payload(**overrides) -> dict:
    data = {
        "title": "Monter le kit en moins d'une heure",
        "body_markdown": (
            "## Le geste\n\nLe tissu se colle sur une feuille de PVC rigide appelée "
            "polyphane, puis se fixe sur les cercles métalliques. C'est ce collage "
            "qui tient l'ensemble."
        ),
        "claims": [{
            "text": "Le tissu se colle sur du polyphane.",
            "quote": "Le tissu est collé sur une feuille de PVC rigide appelée polyphane",
            "source_id": "src_1",
        }],
    }
    data.update(overrides)
    return data


def build(data: dict, sources: list[Source] | None = None) -> Artifact:
    return _artifact_from_payload(
        data, brief=brief(), locale="fr", sources=sources or [source()], model="test"
    )


def test_a_claim_is_the_statement_and_the_document_that_proves_it():
    """The claim is what the article says, with a quote copied from its source."""
    artifact = build(payload())
    claim = artifact.claims[0]
    assert claim.text == "Le tissu se colle sur du polyphane."
    assert claim.source_id == "src_1"
    assert claim.quote == "Le tissu est collé sur une feuille de PVC rigide appelée polyphane"


def test_a_fact_the_document_does_not_carry_fails():
    data = payload(claims=[{
        "text": "Le montage prend 3 heures et exige 4 personnes.",
        "source_id": "src_1",
    }])
    artifact = build(data)
    assert verify(artifact) != []


def test_a_fact_from_a_source_that_was_not_read_fails():
    data = payload(claims=[{"text": "Le tissu se colle sur du polyphane.",
                            "source_id": "src_2"}])
    artifact = build(data)
    assert any("src_2" in issue for issue in verify(artifact))


def test_no_attribution_at_all_is_a_writer_failure_not_a_hold():
    with pytest.raises(WriterError) as failure:
        build(payload(claims=[]))
    assert "attributed none" in str(failure.value)


def test_only_the_callers_internal_paths_survive():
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


@pytest.mark.parametrize("locale", ["en", "es"])
def test_internal_citation_markers_never_reach_the_published_body(locale):
    """A published body carries no internal ids, in either locale.

    The Spanish weekly kept `[src_2034224686]` in the prose, which is a reader
    seeing the pipeline's plumbing and the verifier reading it as a number.
    """
    body = (
        "## Le geste\n\nLe tissu se colle sur une feuille de PVC rigide [src_1] "
        "appelée polyphane (src_2), puis se fixe sur les cercles métalliques "
        "src_3 comme le montre [le guide](https://example.org/guide)."
    )
    artifact = _artifact_from_payload(
        payload(body_markdown=body),
        brief=brief(),
        locale=locale,
        sources=[source()],
        model="test",
    )
    for marker in ("src_1", "src_2", "src_3"):
        assert marker not in artifact.body_markdown, marker
    assert "Le tissu se colle sur une feuille de PVC rigide" in artifact.body_markdown
    assert "appelée polyphane" in artifact.body_markdown
    assert "[le guide](https://example.org/guide)" in artifact.body_markdown


def test_a_draft_without_claims_fails_verification():
    artifact = Artifact(title="A title", body_markdown="Un texte sans preuve.", slug="a-title")
    assert verify(artifact) == ["the draft states no verifiable claim"]


def test_a_malformed_completion_is_retried_not_failed(monkeypatch):
    """A model that answers in prose is one bad completion, not a verdict."""
    import httpx

    from editorial.providers.writer import OpenAIWriter

    responses = ["I'm sorry, I can't produce that.", '{"title": "ok"}']

    class Response:
        status_code = 200
        request = httpx.Request("POST", "https://example.test")

        def __init__(self, content: str):
            self._content = content

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": self._content}}]}

    from editorial.providers import llm

    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)
    monkeypatch.setattr(httpx, "post", lambda *a, **k: Response(responses.pop(0)))
    writer = OpenAIWriter(base_url="https://example.test", api_key="key", model="model")
    assert writer._call("system", "user") == {"title": "ok"}
    assert not responses
