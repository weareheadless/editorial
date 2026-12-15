"""Truthful evidence outcomes: what was checked, and what was not.

The audit's two false positives are the fixtures here. Both had a genuine
quotation and both were reported as ``supported``: one because the quotation was
only checked for being *in* the source, the other because the numbers matched.
Neither is support. The other side of the same rule is that advice is not
refused for containing a number — a digit is not a fact check.
"""

from __future__ import annotations

from editorial.models import (
    Artifact,
    Brief,
    Claim,
    SocialBrief,
    SocialClaim,
    SocialCopy,
    SocialFact,
    SocialImage,
    Source,
)
from editorial.orchestrator import Orchestrator
from editorial.providers import verify as verifier
from editorial.providers.writer import FakeWriter
from editorial.social import build_artifact, verify as verify_social

from .conftest import make_brief, new_post

SOURCE_TEXT = "The workshop produced 15 units and repairs chairs."


def _source(text: str = SOURCE_TEXT, source_id: str = "s1") -> Source:
    return Source(id=source_id, url="https://example.org/workshop", text=text)


def _artifact(claims: list[Claim], body: str = "## The workshop\n\nA short report.") -> Artifact:
    return Artifact(
        locale="en",
        title="A workshop report",
        slug="a-workshop-report",
        body_markdown=body,
        sources=[_source()],
        claims=claims,
    )


# -- quotation authenticity is not semantic support ---------------------------


def test_a_genuine_quote_that_does_not_state_the_claim_is_not_supported():
    """The audit fixture: the quotation is in the source, the claim is not.

    Before: ``supported``, no issues — a fabricated fact passed because the
    passage it cited was real.
    """
    claim = Claim(
        text="The workshop was permanently closed by the regulator.",
        quote=SOURCE_TEXT,
        source_id="s1",
    )
    artifact = _artifact([claim])
    verifier.verify(artifact)

    assert claim.quote_status == "verbatim"
    assert claim.support == "unassessed"
    assert claim.verdict != "supported"
    assert any(row["assertion"] == claim.text for row in verifier.gaps(artifact))


def test_matching_figures_are_not_support():
    """Before: ``supported``. "15" was in the source, so the sentence was accepted."""
    claim = Claim(
        text="The workshop raised its prices by 15 percent.",
        quote=SOURCE_TEXT,
        source_id="s1",
    )
    artifact = _artifact([claim])
    verifier.verify(artifact)

    assert claim.support == "unassessed", claim.note
    assert claim.verdict != "supported"
    assert claim.quote_status == "verbatim"

    missing_quote = Claim(
        text="The workshop raised its prices by 15 percent.",
        source_id="s1",
    )
    artifact = _artifact([missing_quote])
    verifier.verify(artifact)
    assert missing_quote.support == "unsupported"
    assert "no quotation supplied" in missing_quote.note


def test_a_fabricated_quotation_is_unsupported():
    claim = Claim(
        text="The workshop repairs chairs.",
        quote="A sentence that appears in no document at all, ever.",
        source_id="s1",
    )
    artifact = _artifact([claim])
    issues = verifier.verify(artifact)

    assert claim.quote_status == "absent"
    assert claim.support == "unsupported"
    assert issues


def test_a_statement_the_document_makes_is_supported():
    claim = Claim(text="The workshop produced 15 units and repairs chairs.", source_id="s1")
    artifact = _artifact([claim])
    assert verifier.verify(artifact) == []
    assert claim.support == "supported"
    assert claim.quote_status == "none"


def test_an_incomplete_result_is_not_a_verified_success(store, orchestrator):
    class ParaphraseWriter(FakeWriter):
        def write(self, **kwargs):
            artifact = super().write(**kwargs)
            artifact.claims = [
                Claim(
                    text="The market softened as supply outran demand.",
                    quote=artifact.sources[0].text[:200],
                    source_id=artifact.sources[0].id,
                )
            ]
            return artifact

    orchestrator.writer = ParaphraseWriter()
    post = new_post(store, make_brief(policy={"approval": "none", "publish": True,
                                              "min_words": 40, "fact_check_rounds": 0}))
    result = orchestrator.run(post.id)

    assert result.state.value == "published"
    artifact = result.artifacts["en"]
    # Available, generated, delivered — and explicitly not fully supported.
    assert artifact.status == "published"
    assert artifact.evidence["status"] == "partial"
    assert artifact.evidence["unassessed"] >= 1
    assert artifact.evidence["needs_input"]
    assert result.outcome == "completed_with_gaps"
    assert result.evidence["status"] == "partial"
    assert result.evidence["unassessed"] >= 1
    assert result.evidence["needs_input"]
    assert result.delivery["state"] == "delivered"


def test_a_supported_generation_is_completed(store, orchestrator):
    post = new_post(store, make_brief(policy={"approval": "none", "publish": False,
                                              "min_words": 40, "fact_check_rounds": 0}))
    result = orchestrator.run(post.id)
    assert result.outcome == "completed"
    assert result.evidence["status"] == "supported"
    assert result.artifacts["en"].status == "verified"


# -- a digit is not a gate on advice -----------------------------------------


def test_advice_that_contains_a_number_is_not_refused():
    brief = Brief(
        tenant="susimacdonald",
        format="social",
        social=SocialBrief(
            copy_by_locale={
                "en": SocialCopy(
                    headline="H",
                    caption="C.",
                    facts=[
                        SocialFact(text="Ask for 12 months of owner statements"),
                        SocialFact(text="Walk the site twice before you sign"),
                    ],
                )
            },
            image=SocialImage(asset_id="a", provenance="own_photo"),
            representation="own_service",
        ),
    )
    artifact = build_artifact(brief, "en", "post_advice_digits")
    issues = verify_social(brief, artifact, "en")
    assert issues == []
    recorded = [row for row in artifact.social.uncited if row["field"] == "fact"]
    assert len(recorded) == 2
    assert recorded[0]["figures"] == ["12"]


def test_a_number_under_a_citation_still_has_to_be_in_the_source():
    brief = Brief(
        tenant="susimacdonald",
        format="social",
        social=SocialBrief(
            copy_by_locale={
                "en": SocialCopy(
                    headline="H",
                    caption="C.",
                    facts=[
                        SocialFact(
                            text="From $3.2 million",
                            source_url="https://robbreport.com/x",
                        )
                    ],
                )
            },
            image=SocialImage(asset_id="a", provenance="own_photo"),
            representation="commentary",
            claims=[
                SocialClaim(
                    text="Sales opened for 49 homes at $4.5 million and up",
                    quote="49 homes, pricing starts at $4.5 million",
                    source_url="https://robbreport.com/x",
                    verdict="supported",
                )
            ],
        ),
    )
    artifact = build_artifact(brief, "en", "post_invented")
    codes = {issue["code"] for issue in verify_social(brief, artifact, "en")}
    assert "FACT_UNSUPPORTED" in codes
    assert "FACT_OFF_PAGE" not in codes
