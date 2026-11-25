"""Social artifacts: the same contract as an article, a different surface.

Editorial writes and verifies; it still never publishes. For a social post the
copy is supplied by the caller (it is grounded in a page or a hashed source
before it arrives), so there is nothing to research or draft. What remains is
the part this service exists for: refuse a post whose copy drifted, whose claim
is unsupported, or whose subject the brand has no right to promote.
"""

from __future__ import annotations

import re

from .models import Artifact, Brief, SocialArtifact


def build_artifact(brief: Brief, locale: str, post_id: str) -> Artifact:
    """The artifact is the verified surface, not a draft of one."""
    copy = brief.social.copy_by_locale[locale]
    artifact = Artifact(
        id=f"art_{post_id}_{locale}",
        post_id=post_id,
        locale=locale,
        status="draft",
        title=copy.headline,
        dek=copy.subline,
        excerpt=copy.caption,
        social=SocialArtifact(
            channel=brief.social.channel,
            locale=locale,
            kicker=copy.kicker,
            headline=copy.headline,
            subline=copy.subline,
            caption=copy.caption,
            facts=list(copy.facts),
            image=brief.social.image,
            images=list(brief.social.images),
            representation=brief.social.representation,
            subject=brief.social.subject,
            claims=list(brief.social.claims),
        ),
    )
    return artifact


def _issue(code: str, detail: str) -> dict:
    return {"code": code, "detail": detail, "severity": "error"}


def verify(brief: Brief, artifact: Artifact, locale: str) -> list[dict]:
    """Every reason a social post must not be published, as stable codes."""
    social = artifact.social
    if social is None:
        return [_issue("NO_SOCIAL_ARTIFACT", "the artifact carries no social surface")]

    issues: list[dict] = []
    copy = brief.social.copy_by_locale.get(locale)
    if copy is None:
        return [_issue("LOCALE_MISSING", f"the brief has no copy for {locale}")]

    if (social.kicker, social.headline, social.subline, social.caption) != (
        copy.kicker,
        copy.headline,
        copy.subline,
        copy.caption,
    ):
        issues.append(
            _issue("COPY_DRIFT", "the artifact copy differs from the commissioned copy")
        )
    if not social.headline.strip():
        issues.append(_issue("HEADLINE_MISSING", "a social post needs a headline"))

    if social.representation == "unrepresented":
        issues.append(
            _issue(
                "UNREPRESENTED",
                "the brand does not represent this subject; it cannot be promoted",
            )
        )
    images = social.images or [social.image]
    if social.representation == "represented" and all(i.provenance == "none" for i in images):
        issues.append(
            _issue(
                "MISSING_PROVENANCE",
                "a represented subject needs an image whose provenance is declared",
            )
        )
    if social.representation == "commentary" and not social.claims:
        issues.append(
            _issue(
                "UNGROUNDED",
                "commentary needs at least one sourced claim; there is nothing to stand on",
            )
        )
    for fact in social.facts:
        # A cover line is a published statement. Every figure in it has to come
        # from a claim that was checked: the desk writes the words, the evidence
        # writes the numbers.
        missing = [
            number
            for number in re.findall(r"[\d][\d,.%]*", fact)
            if not any(number in f"{claim.text} {claim.quote}" for claim in social.claims if claim.verdict == "supported")
        ]
        if missing:
            issues.append(
                _issue(
                    "FACT_UNSUPPORTED",
                    f"a cover line states {', '.join(missing)}, which no supported claim contains: {fact[:90]}",
                )
            )
    for claim in social.claims:
        if claim.verdict != "supported":
            issues.append(
                _issue(
                    "CLAIM_UNSUPPORTED",
                    f"claim is {claim.verdict}: {claim.text[:90]}",
                )
            )
    return issues
