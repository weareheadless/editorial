"""A brief can name evidence it did not fetch.

The weekly lane does not read the web itself any more: it pins one ``manifest/1``
document, and the service drafts from the passages that document quotes. What
these tests hold fixed:

- the passages become the sources the writer and verifier already use, one per
  ``sourceId``, with the digest, the URL and the instant the provider read them;
- a manifest that cannot be read fails the post with its code, and never
  composes with an empty evidence set;
- a brief that names a manifest *and* its own URLs is refused, because it made
  two statements about what the piece may quote;
- a passage the writer's claim did not get from the source it names is not
  support, so the artifact cannot become verified.

No network: the client's transport is a dictionary here, exactly as a fixture
manifest is.
"""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from editorial.models import Brief, Claim, PostState
from editorial.orchestrator import Orchestrator
from editorial.providers.evidence import EvidenceClient, EvidenceError
from editorial.providers.writer import FakeWriter

from .conftest import make_brief, new_post

TENANT = "cust_disposable_intake"
HASH = "sha256:" + "f" * 64

PRICE_QUOTE = (
    "Average condo prices in Tulum fell 48 percent from their 2023 peak, "
    "according to the registry."
)
SUPPLY_QUOTE = (
    "About 96 percent of registered units are already completed, so the measure "
    "understates supply."
)


def manifest(**overrides) -> dict:
    document = {
        "schemaVersion": "manifest/1",
        "id": "m_disposable_0001",
        "hash": HASH,
        "tenantId": TENANT,
        "siteId": None,
        "purpose": "article",
        "scope": {
            "market": None,
            "city": "Tulum",
            "topics": ["Riviera Maya real estate market"],
            "languages": ["en"],
            "window": None,
        },
        "pins": {
            "context": {
                "tenantId": TENANT,
                "siteId": None,
                "profileId": "p_0001",
                "profileRevision": 2,
                "profileHash": "sha256:" + "1" * 64,
            },
            "knowledge": None,
            "crawl": [],
            "research": [],
        },
        "business": {},
        "withdrawn": [],
        "passages": [
            {
                "passageId": "p1",
                "runId": None,
                "sourceId": "src_prices",
                "kind": "crawl",
                "url": "https://example.org/tulum-prices",
                "title": "Tulum price correction",
                "publisher": "example.org",
                "publishedAt": None,
                "fetchedAt": "2026-12-05T04:10:00Z",
                "contentHash": "sha256:" + "2" * 64,
                "language": "en",
                "quote": PRICE_QUOTE,
                "internalUseOnly": False,
            },
            {
                "passageId": "p2",
                "runId": None,
                "sourceId": "src_supply",
                "kind": "crawl",
                "url": "https://example.org/tulum-supply",
                "title": "Tulum supply",
                "publisher": "example.org",
                "publishedAt": None,
                "fetchedAt": "2026-12-05T04:10:00Z",
                "contentHash": "sha256:" + "3" * 64,
                "language": "en",
                "quote": SUPPLY_QUOTE,
                "internalUseOnly": False,
            },
        ],
        "conflicts": [],
        "gaps": [
            {
                "field": "crawl_unavailable",
                "why": "no crawl records were supplied, so no page of the tenant's own site could be quoted",
            }
        ],
        "createdAt": "2026-12-08T10:00:00.000Z",
        "expiresAt": "2027-01-07T10:00:00.000Z",
    }
    document.update(overrides)
    return document


class FixtureProvider(EvidenceClient):
    """A provider whose one document is a fixture; it records what it was asked."""

    def __init__(self, document: dict | None = None, *, failure: EvidenceError | None = None):
        super().__init__(base_url="https://evidence.example.test", token="provider-token")
        self._document = document
        self._failure = failure
        self.reads: list[tuple[str, str]] = []

    def read(self, *, tenant: str, manifest_hash: str) -> dict:
        self.reads.append((tenant, manifest_hash))
        if self._failure is not None:
            raise self._failure
        assert self._document is not None
        return self._document


def manifest_brief(**overrides) -> Brief:
    overrides.setdefault("tenant", TENANT)
    overrides.setdefault(
        "evidence",
        {"manifest_hash": HASH, "min_sources": 1},
    )
    overrides.setdefault("format", "article")
    return make_brief(**overrides)


def orchestrator_with(settings, store, registry, provider) -> Orchestrator:
    return Orchestrator(
        store=store,
        settings=settings,
        writer=FakeWriter(),
        adapters=registry,
        evidence=provider,
    )


# -- the passages are the evidence -------------------------------------------


def test_a_pinned_manifest_supplies_the_sources_the_writer_and_verifier_use(
    settings, store, registry
):
    provider = FixtureProvider(manifest())
    pipeline = orchestrator_with(settings, store, registry, provider)
    post = new_post(
        store,
        manifest_brief(
            policy={"approval": "none", "publish": False, "min_words": 40, "fact_check_rounds": 0}
        ),
    )

    result = pipeline.run(post.id)

    assert provider.reads == [(TENANT, HASH)]
    assert result.state == PostState.READY
    artifact = result.artifacts["en"]
    assert [source.id for source in artifact.sources] == ["src_prices", "src_supply"]
    prices = artifact.sources[0]
    assert prices.url == "https://example.org/tulum-prices"
    assert prices.title == "Tulum price correction"
    assert prices.fetched_at == "2026-12-05T04:10:00Z"
    assert prices.sha256 == "sha256:" + "2" * 64
    # The text is kept content-addressed, not inside the artifact document.
    store.rehydrate(artifact)
    assert PRICE_QUOTE in prices.text
    # The claim the writer made from the passage is checked against the passage.
    assert all(claim.support == "supported" for claim in artifact.claims)
    assert artifact.status == "verified"
    assert result.evidence["status"] == "supported"

    # The generation result names the composition it was written from, not
    # "whatever the provider said that week".
    source = result.evidence_source
    assert source["kind"] == "manifest"
    assert source["hash"] == HASH
    assert source["pins"]["context"]["profileRevision"] == 2
    assert source["gaps"] == [
        {
            "field": "crawl_unavailable",
            "why": "no crawl records were supplied, so no page of the tenant's own site could be quoted",
        }
    ]
    assert source["sources"] == 2
    assert source["expired"] is False
    # The sources are part of the post, so a resume does not read the manifest
    # again and a re-check can still see what was quoted.
    assert [item.id for item in result.sources] == ["src_prices", "src_supply"]


def test_a_resumed_post_does_not_read_the_manifest_again(settings, store, registry):
    provider = FixtureProvider(manifest())
    pipeline = orchestrator_with(settings, store, registry, provider)
    post = new_post(store, manifest_brief())
    pipeline.run(post.id)
    assert len(provider.reads) == 1

    # A second run of a settled post does nothing at all; a resumed one reads the
    # stored sources. Either way the provider is not asked twice.
    pipeline.run(post.id)
    assert len(provider.reads) == 1


# -- a failure is an outage, not an empty evidence set -----------------------


def test_a_manifest_that_cannot_be_read_fails_the_post_with_its_code(
    settings, store, registry
):
    provider = FixtureProvider(
        failure=EvidenceError("evidence_timeout", "no answer within 30s", retryable=True)
    )
    pipeline = orchestrator_with(settings, store, registry, provider)
    post = new_post(store, manifest_brief())

    result = pipeline.run(post.id)

    assert result.state == PostState.FAILED
    assert "evidence_timeout" in result.error
    # Not composed with nothing: no artifact, no source list, no draft bought.
    assert result.artifacts == {}
    assert result.sources == []
    assert result.evidence_source == {}


def test_a_brief_that_names_a_manifest_without_a_configured_provider_fails(
    settings, store, registry
):
    pipeline = orchestrator_with(settings, store, registry, EvidenceClient())
    post = new_post(store, manifest_brief())

    result = pipeline.run(post.id)

    assert result.state == PostState.FAILED
    assert "evidence_not_configured" in result.error


def test_a_manifest_with_no_passage_holds_rather_than_inventing_evidence(
    settings, store, registry
):
    empty = manifest(
        passages=[],
        gaps=[{"field": "crawl_unavailable", "why": "no crawl records were supplied"}],
    )
    pipeline = orchestrator_with(settings, store, registry, FixtureProvider(empty))
    post = new_post(store, manifest_brief())

    result = pipeline.run(post.id)

    assert result.state == PostState.HELD
    assert result.outcome == "needs_input"
    assert result.artifacts == {}
    assert "no readable passage" in result.error
    assert "crawl_unavailable" in result.error
    # A held post still names the composition it held on: the durable record,
    # not just the message, has to say which manifest to go and repair.
    assert result.evidence_source["hash"] == HASH
    assert [gap["field"] for gap in result.evidence_source["gaps"]] == ["crawl_unavailable"]
    stored = store.get_post(post.id)
    assert stored.evidence_source["hash"] == HASH


# -- one statement of where the evidence came from ---------------------------


def test_a_brief_naming_a_manifest_and_source_urls_is_refused():
    with pytest.raises(ValidationError) as caught:
        make_brief(
            evidence={
                "manifest_hash": HASH,
                "source_urls": ["https://example.org/one"],
                "min_sources": 1,
            }
        )
    message = str(caught.value)
    assert "manifest_hash" in message
    assert "one or the other" in message


def test_a_brief_naming_a_manifest_and_a_bundle_is_refused():
    with pytest.raises(ValidationError):
        make_brief(
            evidence={
                "manifest_hash": HASH,
                "bundle_path": "examples/evidence.json",
                "min_sources": 1,
            }
        )


def test_a_manifest_hash_that_is_not_a_digest_is_refused():
    with pytest.raises(ValidationError) as caught:
        make_brief(evidence={"manifest_hash": "m_0001", "min_sources": 1})
    assert "sha256" in str(caught.value)


def test_a_brief_with_urls_and_no_manifest_still_works(settings, store, registry):
    """The path every caller has today is unchanged, and never touches the provider."""
    provider = FixtureProvider(failure=AssertionError("the provider must not be asked"))
    pipeline = orchestrator_with(settings, store, registry, provider)
    post = new_post(
        store,
        make_brief(
            policy={"approval": "none", "publish": False, "min_words": 40, "fact_check_rounds": 0}
        ),
    )

    result = pipeline.run(post.id)

    assert result.state == PostState.READY
    assert provider.reads == []
    assert result.evidence_source == {}
    assert result.artifacts["en"].sources


# -- a passage is quotable evidence only in the source it belongs to ---------


class CrossCitingWriter(FakeWriter):
    """Quotes the prices passage while citing the supply source."""

    def write(self, **kwargs):
        artifact = super().write(**kwargs)
        artifact.claims = [
            Claim(text="Prices fell 48 percent in Tulum.", quote=PRICE_QUOTE, source_id="src_supply")
        ]
        return artifact


def test_a_passage_quoted_against_another_source_is_not_support(settings, store, registry):
    """The manifest quoted the passage from ``src_prices``; it did not say it of ``src_supply``.

    A writer that attaches a real quotation to the wrong source has not supported
    the claim, and the artifact must not become verified.
    """
    pipeline = orchestrator_with(settings, store, registry, FixtureProvider(manifest()))
    pipeline.writer = CrossCitingWriter()
    post = new_post(
        store,
        manifest_brief(
            policy={
                "approval": "none",
                "publish": True,
                "min_words": 40,
                "fact_check_rounds": 0,
            }
        ),
    )

    result = pipeline.run(post.id)

    assert result.state == PostState.HELD
    artifact = result.artifacts["en"]
    claim = artifact.claims[0]
    assert claim.quote_status == "absent"
    assert claim.support == "unsupported"
    assert artifact.status == "held"
    assert result.evidence["status"] == "unsupported"
    assert result.outcome == "held"


def test_a_quote_the_manifest_never_quoted_is_absent(settings, store, registry):
    """Only the passages are quotable; a sentence nobody read is not evidence."""

    class InventedQuoteWriter(FakeWriter):
        def write(self, **kwargs):
            artifact = super().write(**kwargs)
            artifact.claims = [
                Claim(
                    text="Prices fell 90 percent in Tulum.",
                    quote="Prices fell 90 percent in Tulum during the last quarter of 2026.",
                    source_id="src_prices",
                )
            ]
            return artifact

    pipeline = orchestrator_with(settings, store, registry, FixtureProvider(manifest()))
    pipeline.writer = InventedQuoteWriter()
    post = new_post(
        store,
        manifest_brief(
            policy={
                "approval": "none",
                "publish": True,
                "min_words": 40,
                "fact_check_rounds": 0,
            }
        ),
    )

    result = pipeline.run(post.id)

    assert result.state == PostState.HELD
    claim = result.artifacts["en"].claims[0]
    assert claim.quote_status == "absent"
    assert claim.support == "unsupported"


# -- a candidate feed must not contradict a pinned manifest -------------------


def test_mode_pick_does_not_copy_candidate_urls_into_a_manifest_brief(
    settings, store, registry
):
    """A picked candidate's URLs would be a second statement of the evidence.

    The brief may not name a manifest and its own URLs; copying one in after
    validation would also make the brief unloadable on a resume.
    """
    from editorial.models import Candidate, EvidenceInput
    from editorial.providers.candidates import CandidateSource

    class OneCandidate(CandidateSource):
        def candidates(self, tenant: str, limit: int = 10):
            return [
                Candidate(
                    id="cand_1",
                    tenant=tenant,
                    question="A different question",
                    evidence=EvidenceInput(source_urls=["https://example.org/candidate"]),
                )
            ]

    pipeline = orchestrator_with(settings, store, registry, FixtureProvider(manifest()))
    pipeline.candidate_source = OneCandidate()
    post = new_post(store, manifest_brief(mode="pick"))
    pipeline.run(post.id)

    stored = store.get_post(post.id)
    assert stored is not None
    assert stored.brief.evidence.manifest_hash == HASH
    assert stored.brief.evidence.source_urls == []
