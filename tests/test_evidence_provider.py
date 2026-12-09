"""The provider client: four ways to fail, each with its own stable code.

An evidence outage must never look like an empty evidence set. These tests use an
``httpx.MockTransport``, so no network is touched: what is asserted is the code a
monitor would branch on, and that a body which cannot be read is a failure rather
than a manifest with no passages.
"""

from __future__ import annotations

import json

import httpx
import pytest

from editorial.providers.evidence import EvidenceClient, EvidenceError, sources_from_manifest

HASH = "sha256:" + "a" * 64
TENANT = "cust_disposable_intake"


def _client(handler, *, token: str = "provider-token") -> EvidenceClient:
    return EvidenceClient(
        base_url="https://evidence.example.test",
        token=token,
        timeout=5,
        transport=httpx.MockTransport(handler),
    )


def _manifest(**overrides) -> dict:
    document = {
        "schemaVersion": "manifest/1",
        "id": "m_0001",
        "hash": HASH,
        "tenantId": TENANT,
        "siteId": None,
        "purpose": "article",
        "pins": {"context": {"profileRevision": 2}, "knowledge": None, "crawl": [], "research": []},
        "business": {},
        "withdrawn": [],
        "passages": [],
        "conflicts": [],
        "gaps": [{"field": "crawl", "why": "crawl_unavailable"}],
        "createdAt": "2026-12-08T10:00:00.000Z",
        "expiresAt": "2027-01-07T10:00:00.000Z",
    }
    document.update(overrides)
    return document


def test_a_manifest_is_read_with_the_tenant_it_was_composed_for():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_manifest())

    document = _client(handler).read(tenant=TENANT, manifest_hash=HASH)

    assert document["hash"] == HASH
    request = seen[0]
    assert request.method == "GET"
    # The digest keeps its prefix, and the colon is percent-encoded on the wire
    # so a proxy cannot read it as a scheme.
    assert request.url.path == f"/v1/manifests/{HASH}"
    assert request.url.raw_path.decode().split("?")[0].endswith("%3A" + "a" * 64)
    assert request.url.params["tenantId"] == TENANT
    assert request.headers["authorization"] == "Bearer provider-token"
    assert request.headers["cache-control"] == "no-store"


def test_a_timeout_is_evidence_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    with pytest.raises(EvidenceError) as caught:
        _client(handler).read(tenant=TENANT, manifest_hash=HASH)
    assert caught.value.code == "evidence_timeout"
    assert caught.value.retryable is True


def test_an_unreachable_host_is_not_a_manifest_with_no_evidence():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(EvidenceError) as caught:
        _client(handler).read(tenant=TENANT, manifest_hash=HASH)
    assert caught.value.code == "evidence_unreachable"


def test_another_tenants_manifest_is_not_found():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={
                "schemaVersion": "error/1",
                "error": {"code": "NOT_FOUND", "message": "does not exist", "retryable": False},
            },
        )

    with pytest.raises(EvidenceError) as caught:
        _client(handler).read(tenant=TENANT, manifest_hash=HASH)
    assert caught.value.code == "evidence_not_found"
    assert caught.value.status == 404


def test_a_non_2xx_is_refused_and_keeps_the_providers_own_code():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={
                "schemaVersion": "error/1",
                "error": {"code": "stale_context", "message": "moved", "retryable": False},
            },
        )

    with pytest.raises(EvidenceError) as caught:
        _client(handler).compose(
            tenant=TENANT,
            project="cmxfcvujg000moyz1sajxfhlx",
            purpose="article",
            scope={"market": None, "city": None, "topics": [], "languages": ["en"], "window": None},
        )
    assert caught.value.code == "evidence_refused"
    assert caught.value.status == 409
    assert "stale_context" in caught.value.message


def test_a_body_that_is_not_json_is_evidence_bad_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>an edge</html>")

    with pytest.raises(EvidenceError) as caught:
        _client(handler).read(tenant=TENANT, manifest_hash=HASH)
    assert caught.value.code == "evidence_bad_response"


def test_a_document_served_under_another_hash_is_refused():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_manifest(hash="sha256:" + "b" * 64))

    with pytest.raises(EvidenceError) as caught:
        _client(handler).read(tenant=TENANT, manifest_hash=HASH)
    assert caught.value.code == "evidence_bad_response"


def test_a_document_for_another_tenant_is_refused():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_manifest(tenantId="somebody-else"))

    with pytest.raises(EvidenceError) as caught:
        _client(handler).read(tenant=TENANT, manifest_hash=HASH)
    assert caught.value.code == "evidence_bad_response"


def test_an_unconfigured_host_says_so_instead_of_composing():
    client = EvidenceClient(base_url="", token="")
    with pytest.raises(EvidenceError) as caught:
        client.read(tenant=TENANT, manifest_hash=HASH)
    assert caught.value.code == "evidence_not_configured"

    composed = EvidenceClient(base_url="https://evidence.example.test", token="")
    with pytest.raises(EvidenceError) as caught:
        composed.compose(
            tenant=TENANT,
            project="p_1",
            purpose="article",
            scope={"market": None, "city": None, "topics": [], "languages": ["en"], "window": None},
        )
    assert caught.value.code == "evidence_not_configured"


def test_compose_answers_the_pinned_pair():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201, json={"id": "m_0001", "hash": HASH})

    pin = _client(handler).compose(
        tenant=TENANT,
        project="cmxfcvujg000moyz1sajxfhlx",
        purpose="article",
        scope={
            "market": None,
            "city": "Tulum",
            "topics": ["Riviera Maya real estate market"],
            "languages": ["en", "es"],
            "window": {"from": "2026-12-01T00:00:00Z", "to": "2026-12-08T00:00:00Z"},
        },
    )
    assert pin == {"id": "m_0001", "hash": HASH}
    body = json.loads(seen[0].content)
    # The request shape is the provider's frozen one, not something re-derived.
    assert body["kind"] == "manifest_request"
    assert body["schemaVersion"] == "manifest/1"
    assert body["siteId"] is None
    assert body["projectId"] == "cmxfcvujg000moyz1sajxfhlx"
    assert body["purpose"] == "article"
    assert body["scope"]["city"] == "Tulum"
    assert "tenant" not in body


def test_a_compose_that_answers_no_hash_is_not_a_manifest():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json={"ok": True})

    with pytest.raises(EvidenceError) as caught:
        _client(handler).compose(
            tenant=TENANT,
            project="p_1",
            purpose="article",
            scope={"market": None, "city": None, "topics": [], "languages": ["en"], "window": None},
        )
    assert caught.value.code == "evidence_bad_response"


# -- passages become sources, and nothing else does --------------------------


def _passage(**overrides) -> dict:
    row = {
        "passageId": "p1",
        "runId": None,
        "sourceId": "src_1",
        "kind": "crawl",
        "url": "https://example.org/tulum",
        "title": "Tulum prices",
        "publisher": "example.org",
        "publishedAt": None,
        "fetchedAt": "2026-12-05T04:10:00Z",
        "contentHash": "sha256:" + "c" * 64,
        "language": "en",
        "quote": "Average condo prices in Tulum fell 48 percent from their 2023 peak.",
        "internalUseOnly": False,
    }
    row.update(overrides)
    return row


def test_one_source_per_source_id_and_its_text_is_the_quotes():
    sources, summary = sources_from_manifest(
        _manifest(
            passages=[
                _passage(),
                _passage(passageId="p2", quote="Sales roughly halved over the same period."),
                _passage(passageId="p3", sourceId="src_2", url="https://example.org/supply",
                         contentHash="sha256:" + "d" * 64, title="Supply"),
            ]
        )
    )

    assert [source.id for source in sources] == ["src_1", "src_2"]
    first = sources[0]
    assert first.url == "https://example.org/tulum"
    assert first.title == "Tulum prices"
    assert first.fetched_at == "2026-12-05T04:10:00Z"
    assert first.sha256 == "sha256:" + "c" * 64
    assert first.passages == [
        "Average condo prices in Tulum fell 48 percent from their 2023 peak.",
        "Sales roughly halved over the same period.",
    ]
    assert "Sales roughly halved" in first.text
    assert summary == {"passages": 3, "sources": 2, "internal_withheld": 0, "skipped_passages": 0}


def test_a_manifest_with_no_passage_adds_no_source():
    sources, summary = sources_from_manifest(_manifest(passages=[]))
    assert sources == []
    assert summary["sources"] == 0


def test_a_passage_without_a_quote_or_a_source_is_not_a_source():
    sources, summary = sources_from_manifest(
        _manifest(passages=[_passage(quote=""), _passage(passageId="p2", sourceId="")])
    )
    assert sources == []
    assert summary["skipped_passages"] == 2


def test_an_internal_passage_is_not_given_to_the_writer():
    sources, summary = sources_from_manifest(
        _manifest(passages=[_passage(internalUseOnly=True), _passage(passageId="p2")])
    )
    assert [source.id for source in sources] == ["src_1"]
    assert summary["internal_withheld"] == 1
