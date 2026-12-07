from __future__ import annotations

from editorial.models import Claim, PostState
from editorial.providers.writer import FakeWriter

from .conftest import make_brief, new_post


def test_publishes_a_verified_post_with_a_receipt(store, orchestrator):
    post = new_post(store, make_brief())
    result = orchestrator.run(post.id)
    assert result.state == PostState.PUBLISHED
    artifact = result.artifacts["en"]
    assert artifact.status == "published"
    assert artifact.content_hash.startswith("sha256:")
    assert artifact.claims
    assert all(claim.verdict == "supported" for claim in artifact.claims)
    assert result.receipts and result.receipts[0].verified
    assert result.receipts[0].url.startswith("file://")


def test_holds_when_a_claim_cannot_be_found_verbatim(store, orchestrator):
    class LiarWriter(FakeWriter):
        def write(self, **kwargs):
            artifact = super().write(**kwargs)
            artifact.claims = [
                Claim(
                    text="Prices fell 90 percent in the demo dataset.",
                    source_id=artifact.sources[0].id,
                )
            ]
            return artifact

    orchestrator.writer = LiarWriter()
    post = new_post(store, make_brief())
    result = orchestrator.run(post.id)
    assert result.state == PostState.HELD
    assert "unproved fact" in result.error


def test_an_unprovable_fact_holds_and_the_draft_is_kept(store, orchestrator):
    """There is no longer a mode that deletes the sentence and publishes.

    `strip` existed while a claim was a copied quotation that could be found in
    the body and cut out. A claim is now the statement the article makes, so a
    regex has nothing to aim at — and silently removing the wrong sentence from
    a fact-checked article is worse than not publishing it.
    """
    class LiarWriter(FakeWriter):
        def write(self, **kwargs):
            artifact = super().write(**kwargs)
            artifact.body_markdown += "\n\nPrices fell 90 percent."
            artifact.claims = [
                Claim(
                    text="Prices fell 90 percent in the demo dataset.",
                    source_id=artifact.sources[0].id,
                )
            ]
            return artifact

    orchestrator.writer = LiarWriter()
    brief = make_brief(
        policy={"approval": "none", "publish": True, "min_words": 20,
                "fact_check_rounds": 0}
    )
    result = orchestrator.run(new_post(store, brief).id)
    assert result.state == PostState.HELD
    # The draft survives, so a person can read what was refused.
    artifact = result.artifacts["en"]
    assert artifact.status == "held"
    assert artifact.editorial["hold"]["unsupported"]
    # The hold names the issue itself, not only a count.
    assert any("90" in issue for issue in artifact.editorial["hold"]["issues"])


def test_a_hold_names_its_cause_even_when_no_claim_is_unsupported(store, orchestrator):
    """The aggregate figure issue belongs to no claim, so `unsupported` is empty.

    This is the shape of the Spanish weekly: every claim supported, and a hold
    whose record named nothing. The issues are what a person can act on.
    """
    class LeakingWriter(FakeWriter):
        def write(self, **kwargs):
            artifact = super().write(**kwargs)
            artifact.body_markdown += "\n\nSales reached 987 units."
            return artifact

    orchestrator.writer = LeakingWriter()
    brief = make_brief(
        policy={"approval": "none", "publish": True, "min_words": 20,
                "fact_check_rounds": 0}
    )
    result = orchestrator.run(new_post(store, brief).id)
    assert result.state == PostState.HELD
    hold = result.artifacts["en"].editorial["hold"]
    assert hold["unsupported"] == []
    assert any("987" in issue for issue in hold["issues"]), hold


def test_holds_when_the_brief_requires_more_sources_than_were_read(store, orchestrator):
    brief = make_brief(evidence={"bundle_path": "examples/evidence.json", "min_sources": 5})
    result = orchestrator.run(new_post(store, brief).id)
    assert result.state == PostState.HELD
    assert "readable source" in result.error


def test_second_post_on_the_same_question_updates_instead_of_duplicating(store, orchestrator):
    first = orchestrator.run(new_post(store, make_brief()).id)
    assert first.state == PostState.PUBLISHED

    second = orchestrator.run(
        new_post(
            store,
            make_brief(
                topic={
                    "question": "What changed in Tulum condo prices in 2026?",
                    "angle": "A second pass at the same question.",
                    "primary_keyword": "tulum condo prices 2026",
                    "cluster": "tulum-prices",
                }
            ),
        ).id
    )
    assert second.state == PostState.PUBLISHED
    assert second.artifacts["en"].coverage.disposition == "update_existing"
    assert second.artifacts["en"].coverage.existing_post_id == first.id


def test_second_locale_is_drafted_and_published(store, orchestrator):
    result = orchestrator.run(new_post(store, make_brief(locales=["en", "es"])).id)
    assert result.state == PostState.PUBLISHED
    assert set(result.artifacts) == {"en", "es"}
    assert {receipt.locale for receipt in result.receipts} == {"en", "es"}


def test_owner_approval_gates_publication(store, orchestrator):
    brief = make_brief(
        policy={
            "approval": "owner",
            "publish": True,
            "min_words": 20,
            "fact_check_rounds": 0,
            "on_unverified": "hold",
        }
    )
    post = orchestrator.run(new_post(store, brief).id)
    assert post.state == PostState.AWAITING_APPROVAL
    assert post.receipts == []

    approved = orchestrator.approve(post.id, approved_by="susi", reference="chat-123")
    assert approved.state == PostState.PUBLISHED
    assert approved.approval["approved_by"] == "susi"
    assert approved.receipts[0].verified


def test_a_named_target_url_fixes_the_slug():
    from editorial.models import Artifact, Brief, Post, PostState
    from editorial.orchestrator import Orchestrator

    post = Post(
        id="post_1",
        tenant="t",
        state=PostState.DRAFTING,
        brief=Brief(
            tenant="t",
            topic={"question": "q", "primary_keyword": "k"},
            target={"mode": "new", "url": "https://example.com/post/le-vrai-slug"},
        ),
    )
    artifact = Artifact(title="A", slug="another-slug", body_markdown="x")
    # Only the slug decision is exercised; the store is not consulted when the
    # brief names the URL.
    orchestrator = Orchestrator.__new__(Orchestrator)
    assert orchestrator._unique_slug(post, artifact) == "le-vrai-slug"
