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
                    text="Prices fell 90 percent",
                    quote="Prices fell 90 percent according to the report",
                    source_id=artifact.sources[0].id,
                )
            ]
            return artifact

    orchestrator.writer = LiarWriter()
    post = new_post(store, make_brief())
    result = orchestrator.run(post.id)
    assert result.state == PostState.HELD
    assert "unsupported claim" in result.error


def test_strip_policy_removes_the_flagged_passage_and_publishes(store, orchestrator):
    class LiarWriter(FakeWriter):
        def write(self, **kwargs):
            artifact = super().write(**kwargs)
            artifact.body_markdown += (
                "\n\nPrices fell 90 percent according to the report, which is false."
            )
            artifact.claims = [
                Claim(
                    text="Prices fell 90 percent",
                    quote="Prices fell 90 percent according to the report",
                    source_id=artifact.sources[0].id,
                )
            ]
            return artifact

    orchestrator.writer = LiarWriter()
    brief = make_brief(
        policy={
            "approval": "none",
            "publish": True,
            "min_words": 20,
            "fact_check_rounds": 0,
            "on_unverified": "strip",
        }
    )
    result = orchestrator.run(new_post(store, brief).id)
    assert result.state == PostState.PUBLISHED
    artifact = result.artifacts["en"]
    assert artifact.claims[0].verdict == "removed"
    assert "90 percent" not in artifact.body_markdown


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


def test_a_brief_gap_forces_one_rewrite(store, orchestrator):
    class ReviewerWriter(FakeWriter):
        def __init__(self):
            self.issues: list[list[str]] = []

        def review(self, **kwargs):
            return ["The guide names the steps but never teaches them."]

        def write(self, **kwargs):
            self.issues.append(list(kwargs.get("issues") or []))
            return super().write(**kwargs)

    writer = ReviewerWriter()
    orchestrator.writer = writer
    brief = make_brief(
        requirements={"action": "Écrire un guide pas à pas avec la liste des matériaux."},
        business={"audience": "Particuliers et décorateurs"},
        policy={"approval": "none", "publish": False, "min_words": 40, "fact_check_rounds": 0},
    )
    result = orchestrator.run(new_post(store, brief).id)
    assert result.state in {PostState.READY, PostState.HELD}
    assert len(writer.issues) == 2
    assert any("never teaches them" in issue for issue in writer.issues[1])
