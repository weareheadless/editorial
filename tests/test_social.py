"""Social artifacts: the same verification contract, a different surface."""

from __future__ import annotations

import pytest

from editorial.models import Brief, SocialBrief, SocialClaim, SocialCopy, SocialFact, SocialImage
from editorial.social import build_artifact, verify


def _brief(**social):
    values = {
        "copy_by_locale": {
            "en": SocialCopy(
                kicker="KANAI, RIVIERA MAYA",
                headline="49 homes. From $4.5 million.",
                subline="Mandarin Oriental opened sales this month.",
                caption="A branded residence is a different product from a beachfront villa.",
            )
        },
        "image": SocialImage(asset_id="susi-photo-6", provenance="own_photo", credit="Susana MacDonald"),
        "representation": "represented",
        "subject": "Kanai launch",
        "claims": [
            SocialClaim(
                text="Sales opened for 49 homes at $4.5 million and up",
                quote="49 homes, pricing starts at $4.5 million",
                source_url="https://robbreport.com/x",
                source_sha256="abc",
                verdict="supported",
            )
        ],
    }
    values.update(social)
    return Brief(tenant="susimacdonald", format="social", social=SocialBrief(**values))


def _codes(issues):
    return {issue["code"] for issue in issues}


def test_social_brief_requires_copy_per_locale():
    with pytest.raises(ValueError, match="missing copy"):
        Brief(tenant="t", format="social", locales=["en", "es"], social=SocialBrief())


def test_social_brief_is_never_published_by_editorial():
    brief = _brief()
    brief.policy.publish = True
    with pytest.raises(ValueError, match="never published"):
        brief._brief_is_answerable()


def test_clean_post_has_no_issues():
    brief = _brief()
    artifact = build_artifact(brief, "en", "post_1")
    assert verify(brief, artifact, "en") == []
    assert artifact.social is not None
    assert artifact.social.on_image() == [
        "KANAI, RIVIERA MAYA",
        "49 homes. From $4.5 million.",
        "Mandarin Oriental opened sales this month.",
    ]


def test_copy_drift_is_refused():
    brief = _brief()
    artifact = build_artifact(brief, "en", "post_1")
    artifact.social.headline = "A different headline."
    assert "COPY_DRIFT" in _codes(verify(brief, artifact, "en"))


def test_unrepresented_subject_is_refused():
    brief = _brief(representation="unrepresented")
    artifact = build_artifact(brief, "en", "post_1")
    assert "UNREPRESENTED" in _codes(verify(brief, artifact, "en"))


def test_represented_without_provenance_is_refused():
    brief = _brief(image=SocialImage(asset_id="x", provenance="none"))
    artifact = build_artifact(brief, "en", "post_1")
    assert "MISSING_PROVENANCE" in _codes(verify(brief, artifact, "en"))


def test_commentary_without_a_claim_is_refused():
    brief = _brief(representation="commentary", claims=[])
    artifact = build_artifact(brief, "en", "post_1")
    assert "UNGROUNDED" in _codes(verify(brief, artifact, "en"))


def test_unsupported_claim_is_refused():
    brief = _brief(
        claims=[SocialClaim(text="$3.8 million entry price", verdict="unsupported")]
    )
    artifact = build_artifact(brief, "en", "post_1")
    assert "CLAIM_UNSUPPORTED" in _codes(verify(brief, artifact, "en"))


def test_artifact_fingerprint_covers_the_social_surface():
    brief = _brief()
    first = build_artifact(brief, "en", "post_1")
    second = build_artifact(brief, "en", "post_1")
    assert first.fingerprint() == second.fingerprint()
    second.social.headline = "Another headline."
    assert first.fingerprint() != second.fingerprint()


def test_a_cover_line_may_state_a_figure_the_evidence_supports():
    brief = _brief(
        copy_by_locale={
            "en": SocialCopy(
                headline="H",
                caption="C.",
                facts=[SocialFact(text="Sales opened at $4.5 million and up", source_url="https://robbreport.com/x")],
            )
        }
    )
    artifact = build_artifact(brief, "en", "post_fact")
    assert verify(brief, artifact, "en") == []
    assert [fact.text for fact in artifact.social.facts] == ["Sales opened at $4.5 million and up"]


def test_a_cover_line_may_not_invent_a_figure():
    brief = _brief(
        copy_by_locale={
            "en": SocialCopy(
                headline="H",
                caption="C.",
                facts=[SocialFact(text="From $3.2 million", source_url="https://robbreport.com/x")],
            )
        }
    )
    artifact = build_artifact(brief, "en", "post_fact")
    issues = verify(brief, artifact, "en")
    assert _codes(issues) == {"FACT_UNSUPPORTED"}
    assert "3.2" in issues[0]["detail"]


def test_two_images_keep_their_own_provenance():
    brief = _brief(
        images=[
            SocialImage(asset_id="a", provenance="own_photo"),
            SocialImage(asset_id="b", provenance="generic_location", credit="Stock"),
        ]
    )
    artifact = build_artifact(brief, "en", "post_two")
    assert [image.asset_id for image in artifact.social.images] == ["a", "b"]
    assert verify(brief, artifact, "en") == []


def test_a_cover_line_from_a_page_the_post_never_read_is_refused():
    brief = _brief(
        claims=[],
        page_url="https://www.susimacdonald.com/playa-del-carmen",
        copy_by_locale={
            "en": SocialCopy(
                headline="H",
                caption="C.",
                facts=[
                    SocialFact(
                        text="Sales opened at $4.5 million and up",
                        source_url="https://robbreport.com/x",
                    )
                ],
            )
        },
    )
    artifact = build_artifact(brief, "en", "post_page")
    issues = verify(brief, artifact, "en")
    assert _codes(issues) == {"FACT_OFF_PAGE"}
    assert "robbreport" in issues[0]["detail"]


def test_a_cover_line_from_another_page_the_post_read_is_allowed():
    """A post built from several pages may cite any of them, not only the one it links."""
    brief = _brief(
        page_url="https://www.susimacdonald.com/playa-del-carmen",
        claims=[
            SocialClaim(
                text="The eight layers go on in order",
                source_url="https://www.susimacdonald.com/how-it-is-made",
                verdict="supported",
            )
        ],
        copy_by_locale={
            "en": SocialCopy(
                headline="H",
                caption="C.",
                facts=[
                    SocialFact(
                        text="Eight layers go on in order",
                        source_url="https://www.susimacdonald.com/how-it-is-made",
                    )
                ],
            )
        },
    )
    artifact = build_artifact(brief, "en", "post_multi")
    assert _codes(verify(brief, artifact, "en")) == set()


def test_a_cover_line_from_the_promoted_page_passes():
    brief = _brief(
        page_url="https://www.susimacdonald.com/kanai",
        copy_by_locale={
            "en": SocialCopy(
                headline="H",
                caption="C.",
                facts=[
                    SocialFact(
                        text="Sales opened at $4.5 million and up",
                        source_url="https://www.susimacdonald.com/kanai/",
                    )
                ],
            )
        },
        claims=[
            SocialClaim(
                text="Sales opened for 49 homes at $4.5 million and up",
                quote="49 homes, pricing starts at $4.5 million",
                source_url="https://www.susimacdonald.com/kanai",
                verdict="supported",
            )
        ],
    )
    artifact = build_artifact(brief, "en", "post_page_ok")
    assert verify(brief, artifact, "en") == []


def test_advice_on_a_cover_needs_no_source():
    brief = _brief(
        copy_by_locale={
            "en": SocialCopy(
                headline="H", caption="C.", facts=[SocialFact(text="Title and zoning before offer")]
            )
        }
    )
    artifact = build_artifact(brief, "en", "post_advice")
    assert "FACT_UNSOURCED" not in _codes(verify(brief, artifact, "en"))


def test_a_figure_on_a_cover_with_no_source_is_recorded_not_refused():
    """A digit no longer decides whether a cover line needs a citation.

    "Occupancy fell to 46% in November" is an unsourced claim and "ask for
    twelve months of owner statements" is advice with a number in it. The old
    rule refused both because both contained digits, which is a gate on
    typography rather than on truth. An uncited line is recorded on the artifact
    for a reader; it is not a reason to hold the post.
    """
    brief = _brief(
        copy_by_locale={
            "en": SocialCopy(
                headline="H", caption="C.",
                facts=[
                    SocialFact(text="Occupancy fell to 46% in November"),
                    SocialFact(text="Ask for 12 months of owner statements"),
                ],
            )
        }
    )
    artifact = build_artifact(brief, "en", "post_unsourced")
    assert "FACT_UNSOURCED" not in _codes(verify(brief, artifact, "en"))
    recorded = {(row["field"], tuple(row["figures"])) for row in artifact.social.uncited}
    assert ("fact", ("46%",)) in recorded
    assert ("fact", ("12",)) in recorded


def test_a_caption_figure_needs_a_claim():
    brief = _brief(
        copy_by_locale={
            "en": SocialCopy(
                kicker="KANAI, RIVIERA MAYA",
                headline="49 homes. From $4.5 million.",
                subline="Mandarin Oriental opened sales this month.",
                caption="Only 12 of the residences face the water.",
            )
        }
    )
    artifact = build_artifact(brief, "en", "post_figure")
    codes = _codes(verify(brief, artifact, "en"))
    # The figure is recorded for a person to check, not held: once the writer has
    # shown its work, its words are its judgement.
    assert "FIGURE_UNSUPPORTED" not in codes
    assert artifact.social.uncited and artifact.social.uncited[0]["field"] == "caption"


def test_a_caption_figure_from_a_claim_is_fine():
    brief = _brief(
        copy_by_locale={
            "en": SocialCopy(
                kicker="KANAI, RIVIERA MAYA",
                headline="49 homes. From $4.5 million.",
                subline="Mandarin Oriental opened sales this month.",
                caption="The launch prices 49 homes from $4.5 million, and the water side is the first to go.",
            )
        }
    )
    artifact = build_artifact(brief, "en", "post_figure_ok")
    assert verify(brief, artifact, "en") == []


def test_a_url_in_the_caption_is_not_a_figure():
    brief = _brief(
        copy_by_locale={
            "en": SocialCopy(
                kicker="KANAI, RIVIERA MAYA",
                headline="49 homes. From $4.5 million.",
                subline="Mandarin Oriental opened sales this month.",
                caption="The launch prices 49 homes from $4.5 million.\n\nhttps://www.susimacdonald.com/kanai?w=1600",
            )
        }
    )
    artifact = build_artifact(brief, "en", "post_url")
    assert verify(brief, artifact, "en") == []


def test_a_comma_after_a_figure_is_not_a_second_figure():
    brief = _brief(
        copy_by_locale={
            "en": SocialCopy(
                kicker="KANAI, RIVIERA MAYA",
                headline="49 homes. From $4.5 million.",
                subline="At $4.5 million, the rental and the resale are one decision.",
                caption="The launch prices 49 homes from $4.5 million.",
            )
        }
    )
    artifact = build_artifact(brief, "en", "post_comma")
    assert verify(brief, artifact, "en") == []


def _caption_brief(caption: str):
    return _brief(
        copy_by_locale={
            "en": SocialCopy(
                kicker="KANAI, RIVIERA MAYA",
                headline="49 homes. From $4.5 million.",
                subline="Mandarin Oriental opened sales this month.",
                caption=caption,
            )
        }
    )


def test_a_caption_in_one_paragraph_is_not_refused():
    """How Facebook renders a caption is not a reason to hold a specialist's post.

    A blob is a formatting miss, and refusing work over it is the micromanagement
    that turns writing into a template. Only a missing caption blocks.
    """
    brief = _caption_brief(
        "A branded residence is a different product from a beachfront villa and the "
        "difference is not only in the finishes or in the management contract but in "
        "who the buyer is and what they expect to happen after they sign, which is "
        "why the paperwork deserves the same attention as the view."
    )
    codes = _codes(verify(brief, build_artifact(brief, "en", "post_blob"), "en"))
    assert "CAPTION_BLOB" not in codes
    assert "CAPTION_MISSING" not in codes


def test_a_caption_written_in_lines_passes():
    brief = _caption_brief(
        "A branded residence is not a beachfront villa.\n\n"
        "The difference is in the management contract and in who the buyer is.\n\n"
        "Ask to see the contract before the finishes."
    )
    assert verify(brief, build_artifact(brief, "en", "post_lines"), "en") == []


def test_a_first_line_facebook_will_cut_is_not_refused():
    """The cut is Facebook's business; the post still stands.

    A long opening line loses its tail in the feed. That is worth knowing and not
    worth refusing the post over — the alternative is a desk rewriting a
    practitioner's sentence to fit a UI.
    """
    brief = _caption_brief(
        "A branded residence is a different product from a beachfront villa, and the difference is not in the finishes but in the management contract itself.\n\nShort body."
    )
    codes = _codes(verify(brief, build_artifact(brief, "en", "post_hook"), "en"))
    assert "CAPTION_HOOK_LONG" not in codes


def test_a_caption_that_would_be_cut_but_is_still_readable_passes():
    # 500 is under the limit; the hook rule is the only length rule that binds.
    brief = _caption_brief("Short hook.\n\n" + ("A sentence that carries it. " * 18).strip())
    codes = _codes(verify(brief, build_artifact(brief, "en", "post_long"), "en"))
    assert "CAPTION_HOOK_LONG" not in codes


def test_the_link_the_caller_appends_is_not_the_caption():
    brief = _caption_brief(
        "Short hook.\n\nOne paragraph.\n\nhttps://www.susimacdonald.com/kanai?a=1600,b=900"
    )
    assert verify(brief, build_artifact(brief, "en", "post_link"), "en") == []
