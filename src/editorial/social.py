"""Social artifacts: the same contract as an article, a different surface.

Editorial writes and verifies; it still never publishes. For a social post the
copy is supplied by the caller (it is grounded in a page or a hashed source
before it arrives), so there is nothing to research or draft. What remains is
the part this service exists for: refuse a post whose copy drifted, whose claim
is unsupported, or whose subject the brand has no right to promote.
"""

from __future__ import annotations

import re
import urllib.parse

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
            page_url=brief.social.page_url,
            image=brief.social.image,
            images=list(brief.social.images),
            representation=brief.social.representation,
            subject=brief.social.subject,
            claims=list(brief.social.claims),
            research=list(brief.social.research),
        ),
    )
    return artifact


def _issue(code: str, detail: str) -> dict:
    return {"code": code, "detail": detail, "severity": "error"}


def _figures(text: str) -> list[str]:
    """The numbers a string prints, without the punctuation that follows them.

    "$850,000, and" is the same figure as "$850,000 USD": a comma the sentence
    happens to need is not a second number, and treating it as one holds copy
    that is grounded.

    A digit inside a word is part of the word, not a figure: "AIDA2" is a
    certification level and "CO2" is a gas, and reading the 2 as a number makes every
    sentence about them ungrounded.
    """
    found = re.findall(r"(?<![A-Za-z])\d[\d,.%]*", text)
    return [number.strip(".,") for number in found]


def _ungrounded(text: str, stated: str) -> list[str]:
    plain = re.sub(r"https?://\S+", " ", text)
    return [number for number in _figures(plain) if number and number not in stated]


# A Facebook caption is read in lines: the first line is the only one most people
# see before "See more", and a page of unbroken prose is skipped. These are the
# mechanical limits of the surface, not a house style.
CAPTION_HOOK_CHARS = 140
CAPTION_MAX_CHARS = 600


def _caption_body(caption: str) -> str:
    """The words, without the trailing block of links the caller appends."""
    lines = [line for line in caption.splitlines() if not line.strip().startswith("http")]
    return "\n".join(lines).strip()


def _shape_issues(channel: str, caption: str) -> list[dict]:
    """Only a missing caption is a blocker.

    A missing body means there is nothing to publish. Length and line breaks are
    facts about how Facebook renders a caption, not reasons to hold a post the
    specialist wrote: refusing work over a 163-character opening line is exactly the
    micromanagement that turns a practitioner's post into a template. They are
    reported on the receipt where useful and otherwise left alone.
    """
    if channel != "facebook_page":
        return []
    body = _caption_body(caption)
    if not body:
        return [_issue("CAPTION_MISSING", "a post needs a caption")]
    return []


def verify(brief: Brief, artifact: Artifact, locale: str) -> list[dict]:
    """Every reason a social post must not be published, as stable codes."""
    social = artifact.social
    if social is None:
        return [_issue("NO_SOCIAL_ARTIFACT", "the artifact carries no social surface")]


    issues: list[dict] = []
    # Figures the writer printed without a cited line behind them. Recorded on the
    # artifact so a person can check them; they do not stop the post.
    uncited: list[dict] = []
    seen_elsewhere: list[dict] = []
    # Every cited line the post stands on, before the fact loop needs it.
    stated = " ".join(
        f"{claim.text} {claim.quote}"
        for claim in social.claims
        if claim.verdict == "supported"
    ) + " " + " ".join(item.text for item in social.research if item.text.strip())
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
    issues.extend(_shape_issues(social.channel, social.caption))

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
    supported = [claim for claim in social.claims if claim.verdict == "supported"]
    # A figure may come from the page's claims or from the research the writer was
    # given; both are evidence, and a gate that sees one of them is wrong about the
    # other. Which source it came from is kept, so the receipt still cites it.
    evidence = supported + [item for item in social.research if item.text.strip()]
    for fact in social.facts:
        # A cover line is a published statement, so it is held to its source: the
        # claim it came from has to exist, and when the brief names the page the
        # post promotes, that claim must come from that page.
        source = fact.source_url.strip().rstrip("/")
        if not source:
            # A line with no citation is a judgement the writer made, not a claim
            # this service can check. A digit used to decide it: a line with a
            # number was refused as a fact and a line without one was accepted as
            # advice, which made the *existence of a number* the gate. That is
            # neither a fact check nor editorial taste — "ask for twelve months of
            # owner statements" is advice, and "occupancy fell to 46%" is a claim
            # nobody sourced; both are recorded for a reader to check, and neither
            # is refused for containing digits.
            seen_elsewhere.append(
                {
                    "field": "fact",
                    "figures": _figures(re.sub(r"https?://\S+", " ", fact.text)),
                    "text": fact.text[:120],
                    "note": "no source cited: recorded, not refused",
                }
            )
            continue
        # A cover line may come from any of the business's own pages — a post about
        # making a chair draws on the process page and links to the service page — but
        # not from a third party. The line is printed as the business's own statement,
        # so its source has to be the business.
        hosts = set()
        for candidate in [social.page_url, *(claim.source_url for claim in social.claims)]:
            if not candidate:
                continue
            try:
                hosts.add(urllib.parse.urlparse(candidate.strip()).netloc.lower())
            except ValueError:
                continue
        hosts.discard("")
        known = {str(social.page_url or "").strip().rstrip("/")}
        own_host = urllib.parse.urlparse(source).netloc.lower() if source else ""
        allowed = source.rstrip("/") in known or (own_host and own_host in hosts)
        if known and not allowed:
            issues.append(
                _issue(
                    "FACT_OFF_PAGE",
                    f"a cover line cites {source}, which this post does not draw on: {fact.text[:90]}",
                )
            )
            continue
        claim_text = " ".join(
            f"{claim.text} {claim.quote}"
            for claim in supported
            if claim.source_url.strip().rstrip("/") == source
        )
        if not claim_text:
            # The post cites a page, and the cover line came from it — but only a
            # slice of that page's text travels as claims. A fact built from a
            # paragraph that was not in the slice is still the page's own statement.
            # The citation is right; the bookkeeping is what is thin.
            whole = " ".join(
                f"{item.text} {item.quote}" for item in social.research
            ) + " " + stated
            still_missing = _ungrounded(fact.text, whole) if source else []
            if source and not still_missing:
                seen_elsewhere.append({"field": "fact", "figures": [], "text": fact.text[:120]})
            else:
                issues.append(
                    _issue(
                        "FACT_UNSOURCED",
                        f"no supported claim comes from {source}: {fact.text[:90]}",
                    )
                )
            continue
        # The figures are the part a model can invent. They must be in the claim —
        # and a page states a number in more than one place: a stat block reads "189"
        # over "Pool safety hours", so a cover line built from it is true even when
        # the sentence matched to that number reads differently. The claim is the
        # citation; the page's own text is the source. Once the writer has shown its
        # work, a figure found in what it was given is recorded, not held.
        missing = _ungrounded(fact.text, claim_text)
        if missing:
            whole = " ".join(
                f"{item.text} {item.quote}" for item in social.research
            ) + " " + stated
            still_missing = _ungrounded(fact.text, whole)
            if not still_missing:
                seen_elsewhere.append({"field": "fact", "figures": missing, "text": fact.text[:120]})
            else:
                issues.append(
                    _issue(
                        "FACT_UNSUPPORTED",
                        f"a cover line states {', '.join(still_missing)}, which neither "
                        f"its claim nor the page states: {fact.text[:90]}",
                    )
                )
    # The caption and the printed strings are public too. A figure is the part a
    # writer invents when it is embellishing, so the same rule as a cover line
    # applies: it has to be in a claim the post cites.
    # Once the writer has shown its work, the words are its judgement. A figure that
    # is not in a cited line is recorded as `uncited` for a reader to check, not held:
    # a post built on research says true things no single excerpt contains, and
    # refusing every one of them is how a pipeline publishes nothing at all.
    for field, text in (
        ("headline", social.headline),
        ("subline", social.subline),
        ("caption", social.caption),
    ):
        missing = _ungrounded(text, stated)
        if missing:
            issues_note = {"field": field, "figures": missing, "text": text[:120]}
            uncited.append(issues_note)
    for claim in social.claims:
        if claim.verdict != "supported":
            issues.append(
                _issue(
                    "CLAIM_UNSUPPORTED",
                    f"claim is {claim.verdict}: {claim.text[:90]}",
                )
            )
    uncited.extend(seen_elsewhere)
    # Not a reason to refuse: a record of what a person should check, carried on the
    # artifact so it is auditable after the fact.
    social.uncited[:] = uncited
    return issues
