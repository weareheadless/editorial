"""The evidence provider: a pinned document, not a search.

Editorial does not crawl, and it never calls CrawlSEO or the research module.
A brief may name one ``manifest/1`` document by its digest; this module is the
one connection that reads it, and the only thing that turns its passages into
the sources the writer and the verifier already use.

Three shapes live here and nothing else:

- :class:`EvidenceClient` — ``POST /v1/manifests`` (compose) and
  ``GET /v1/manifests/{hash}?tenantId=`` (read a pinned one). One app-to-app
  credential (``EVIDENCE_PROVIDER_URL`` + ``EVIDENCE_PROVIDER_TOKEN``); the
  tenant is a request parameter, as it is on the provider's own surface. There
  is no per-tenant token and no enable flag: a missing URL or token is
  ``evidence_not_configured``, which fails the post rather than drafting from
  nothing.
- :class:`EvidenceError` — the typed operational failure. A timeout, a non-2xx
  and an unreadable body are three codes, never a silent empty evidence set.
  An empty evidence set is a *statement* ("the manifest carries no passage"),
  and an outage must not be reported as one.
- :func:`sources_from_manifest` — one :class:`~editorial.models.Source` per
  ``sourceId``, whose ``text`` is exactly the passages the manifest quotes.

What this does not do is prove a passage is in the page it names. That claim is
the provider's, and it is pinned by the manifest's digest; Editorial's own
invariant is unchanged and is what the verifier enforces: a claim is supported
only by a quotation that appears literally in the text this run was given.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import quote

import httpx

from ..models import Source, compute_excerpt_digest

# A compose reads the platform, the crawl and the run ledger before it answers;
# the provider's own platform deadline is 10 s, so this leaves room for the
# crawl pages on top of it without turning a slow compose into a retry loop.
DEFAULT_TIMEOUT_SECONDS = 30.0

# The digest the provider answers and the caller pins, including its prefix.
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")


class EvidenceError(RuntimeError):
    """An operational failure of the evidence provider, with a stable code.

    ``code`` is what a monitor and the weekly lane branch on, so it is part of
    this module's contract and not a message: ``evidence_not_configured``,
    ``evidence_timeout``, ``evidence_unreachable``, ``evidence_refused``,
    ``evidence_not_found``, ``evidence_bad_response``.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int = 0,
        retryable: bool = False,
    ) -> None:
        self.code = code
        self.message = message
        self.status = status
        self.retryable = retryable
        super().__init__(f"{code}: {message}")


class EvidenceClient:
    """One connection to the evidence provider, for every tenant."""

    def __init__(
        self,
        *,
        base_url: str = "",
        token: str = "",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or "").strip().rstrip("/")
        self.token = (token or "").strip()
        self.timeout = max(0.1, float(timeout))
        # A test hands in an ``httpx.MockTransport``; the Worker hands in
        # nothing and gets the network.
        self._transport = transport

    @classmethod
    def from_settings(cls, settings: Any) -> "EvidenceClient":
        return cls(
            base_url=str(getattr(settings, "evidence_provider_url", "") or ""),
            token=str(getattr(settings, "evidence_provider_token", "") or ""),
            timeout=float(getattr(settings, "evidence_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)),
        )

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.token)

    # -- transport -------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
        what: str,
    ) -> Any:
        if not self.configured:
            # Not a degraded mode: an unnamed provider would draft from nothing.
            raise EvidenceError(
                "evidence_not_configured",
                "EVIDENCE_PROVIDER_URL or EVIDENCE_PROVIDER_TOKEN is not set, so the "
                "pinned manifest named by this brief cannot be read",
            )
        url = f"{self.base_url}{path}"
        headers = {
            "authorization": f"Bearer {self.token}",
            "accept": "application/json",
            "cache-control": "no-store",
        }
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                response = client.request(method, url, json=body, params=params, headers=headers)
        except httpx.TimeoutException as exc:
            raise EvidenceError(
                "evidence_timeout",
                f"no answer from the evidence provider within {self.timeout:g}s while {what}",
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise EvidenceError(
                "evidence_unreachable",
                f"the evidence provider could not be reached while {what}: {exc}",
                retryable=True,
            ) from exc

        if response.status_code == 404:
            # Absent, or another tenant's: the provider refuses to distinguish
            # them, and so does this.
            raise EvidenceError(
                "evidence_not_found",
                f"{what}: the provider has no such manifest for this tenant",
                status=404,
            )
        if response.status_code >= 400:
            detail = _error_detail(response)
            raise EvidenceError(
                "evidence_refused",
                f"{what}: the provider answered {response.status_code}"
                + (f" {detail}" if detail else ""),
                status=response.status_code,
                retryable=response.status_code in {429, 500, 502, 503, 504},
            )
        try:
            return response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise EvidenceError(
                "evidence_bad_response",
                f"{what}: the provider's answer is not JSON",
                status=response.status_code,
            ) from exc

    # -- the two calls ---------------------------------------------------
    def compose(
        self,
        *,
        tenant: str,
        project: str,
        purpose: str,
        scope: dict[str, Any],
        site_id: str | None = None,
        research_run_ids: list[str] | None = None,
        expected: dict[str, int] | None = None,
        freshness_horizon_seconds: int | None = None,
    ) -> dict[str, str]:
        """Compose and store one manifest. Answers ``{id, hash}``.

        The request shape is the provider's frozen ``manifest_request``: this
        function exists so no caller re-derives it from a document.
        """
        if not tenant or not project:
            raise EvidenceError(
                "evidence_not_configured",
                "a manifest cannot be composed without a tenant and a project id",
            )
        body: dict[str, Any] = {
            "schemaVersion": "manifest/1",
            "kind": "manifest_request",
            "tenantId": tenant,
            # The site is the platform's statement. ``null`` means "unspecified,
            # the platform decides", which is what a caller that only knows a
            # tenant and a project must say; a non-null value would be a claim
            # this caller cannot make.
            "siteId": site_id,
            "projectId": project,
            "purpose": purpose,
            "scope": scope,
        }
        if research_run_ids:
            body["researchRunIds"] = list(research_run_ids)
        if expected:
            body["expected"] = dict(expected)
        if freshness_horizon_seconds:
            body["freshnessHorizonSeconds"] = int(freshness_horizon_seconds)

        answer = self._request(
            "POST", "/v1/manifests", body=body, what="composing a manifest"
        )
        return _pinned(answer, what="composing a manifest")

    def read(self, *, tenant: str, manifest_hash: str) -> dict[str, Any]:
        """Read the pinned manifest. It is the document, or it is a failure."""
        if not _SHA256.match(manifest_hash or ""):
            raise EvidenceError(
                "evidence_bad_response",
                f"evidence.manifest_hash is not a sha256: digest: {manifest_hash!r}",
            )
        document = self._request(
            "GET",
            f"/v1/manifests/{quote(manifest_hash, safe='')}",
            params={"tenantId": tenant},
            what=f"reading manifest {manifest_hash}",
        )
        if not isinstance(document, dict) or document.get("schemaVersion") != "manifest/1":
            raise EvidenceError(
                "evidence_bad_response",
                f"manifest {manifest_hash} is not a manifest/1 document",
            )
        # The provider already recomputes the digest over the stored bytes. This
        # repeats the two identity checks that matter to a *reader*: a document
        # served under another hash, or for another tenant, is not the evidence
        # this brief named.
        if str(document.get("hash") or "") != manifest_hash:
            raise EvidenceError(
                "evidence_bad_response",
                f"the provider served manifest {document.get('hash')!r} for {manifest_hash!r}",
            )
        if str(document.get("tenantId") or "") != tenant:
            raise EvidenceError(
                "evidence_bad_response",
                f"manifest {manifest_hash} belongs to {document.get('tenantId')!r}, "
                f"not {tenant!r}",
            )
        return document


def _pinned(answer: Any, *, what: str) -> dict[str, str]:
    if (
        not isinstance(answer, dict)
        or not str(answer.get("id") or "")
        or not _SHA256.match(str(answer.get("hash") or ""))
    ):
        raise EvidenceError(
            "evidence_bad_response",
            f"{what}: the provider did not answer {{id, hash}}",
        )
    return {"id": str(answer["id"]), "hash": str(answer["hash"])}


def _error_detail(response: httpx.Response) -> str:
    """The provider's own ``error/1`` code and message, when it sent one."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:200].strip()
    error = (body or {}).get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return ""
    code = str(error.get("code") or "").strip()
    message = str(error.get("message") or "").strip()[:200]
    return f"{code}: {message}".strip(": ")


def _manifest_text(value: Any) -> str:
    return "" if value is None else str(value)


def _invalid_passage(field: str) -> EvidenceError:
    # Never echo arbitrary ids, quotes or internal data back in the error.
    return EvidenceError("evidence_bad_response", f"manifest passage has invalid {field}")


# Document identity carried by a passage. Passages may share a sourceId only
# when every one of these agrees; otherwise stamping the first row's metadata
# on all of them would relabel another document's quotation.
_PASSAGE_IDENTITY_FIELDS = (
    "url",
    "title",
    "publisher",
    "publishedAt",
    "fetchedAt",
    "contentHash",
    "runId",
    "kind",
)


def sources_from_manifest(document: dict[str, Any]) -> tuple[list[Source], dict[str, Any]]:
    """Turn a manifest's passages into the sources the writer and verifier use.

    One source per ``sourceId``, and one document identity per source id. The
    manifest quotes a passage per source, and each passage was cut from that
    source by the provider, so the source's ``text`` is exactly those quotations
    and nothing else: a claim is quotable only where the manifest supplied
    words, which is the same floor the URL and bundle paths already have (they
    store the page's text; this stores the quoted part of it).

    Passages that share a ``sourceId`` must name the same document
    (``url``/``contentHash``/``runId``/``kind`` and the rest of the document
    metadata). A mixed identity is an ``evidence_bad_response``, not a first-row
    guess. Passage ids are unique across the manifest; a repeat is refused.
    Passage ids and quote text are kept exactly as supplied, including
    whitespace, and distinct passage ids are never deduplicated by quote.

    For an actual ``manifest/1`` document the typed contract is enforced here:
    ``passageId``, ``sourceId`` and ``quote`` must be strings (a nonblank
    passage id for every row; blank source id or quote still adds nothing) and
    ``internalUseOnly`` must be a Boolean. Invalid types are never stringified,
    and a missing or invalid internal flag never authorizes public use. The
    legacy adapter path (documents without ``schemaVersion: manifest/1``) keeps
    its historical coercion and missing-flag default.

    A passage with no source id or no quote adds nothing — never a placeholder.
    A passage marked ``internalUseOnly`` is not given to the writer: an internal
    fact may inform a manifest without becoming publishable prose, and copying
    it here would publish material the owner marked internal. The count travels
    with the rest of the provenance so the reduction is visible.
    """
    strict_manifest = document.get("schemaVersion") == "manifest/1"
    by_source: dict[str, list[dict[str, Any]]] = {}
    identity: dict[str, dict[str, str]] = {}
    seen_passage_ids: set[str] = set()
    withheld = 0
    skipped = 0
    for passage in document.get("passages") or []:
        if not isinstance(passage, dict):
            skipped += 1
            continue
        if strict_manifest:
            internal = passage.get("internalUseOnly")
            if not isinstance(internal, bool):
                raise _invalid_passage("internalUseOnly")
            for field in ("passageId", "sourceId", "quote"):
                if not isinstance(passage.get(field), str):
                    raise _invalid_passage(field)
            passage_id = passage["passageId"]
            source_id = passage["sourceId"]
            quote = passage["quote"]
            if not passage_id.strip():
                raise _invalid_passage("passageId")
            current: dict[str, str] = {}
            for field in _PASSAGE_IDENTITY_FIELDS:
                value = passage.get(field)
                if value is None:
                    current[field] = ""
                elif isinstance(value, str):
                    current[field] = value
                else:
                    raise _invalid_passage(field)
            if passage_id in seen_passage_ids:
                raise EvidenceError(
                    "evidence_bad_response",
                    "manifest repeats a passageId; a passage id must identify one quotation",
                )
            seen_passage_ids.add(passage_id)
            if internal:
                withheld += 1
                continue
            if not source_id.strip() or not quote.strip():
                skipped += 1
                continue
        else:
            passage_id = _manifest_text(passage.get("passageId"))
            if passage_id:
                if passage_id in seen_passage_ids:
                    raise EvidenceError(
                        "evidence_bad_response",
                        "manifest repeats a passageId; a passage id must identify one quotation",
                    )
                seen_passage_ids.add(passage_id)
            source_id = _manifest_text(passage.get("sourceId"))
            quote = _manifest_text(passage.get("quote"))
            if not source_id.strip() or not quote.strip():
                skipped += 1
                continue
            if passage.get("internalUseOnly"):
                withheld += 1
                continue
            current = {
                field: _manifest_text(passage.get(field))
                for field in _PASSAGE_IDENTITY_FIELDS
            }
        prior = identity.get(source_id)
        if prior is None:
            identity[source_id] = current
        else:
            conflicts = [
                field for field in _PASSAGE_IDENTITY_FIELDS if prior[field] != current[field]
            ]
            if conflicts:
                raise EvidenceError(
                    "evidence_bad_response",
                    "manifest passages sharing a sourceId disagree on document identity "
                    f"({', '.join(conflicts)})",
                )
        by_source.setdefault(source_id, []).append(passage)

    sources: list[Source] = []
    for source_id, passages in by_source.items():
        first = passages[0]
        # One entry per passage, aligned with ``quotes``. The manifest's
        # ``passageId`` used to be dropped here, which left a guide unable to
        # name the passage its paragraph rests on — the source id cannot tell
        # two passages of the same page apart. Keep every row and its exact
        # quote/id, even when two ids carry the same text.
        quotes = [_manifest_text(row.get("quote")) for row in passages]
        passage_ids = [_manifest_text(row.get("passageId")) for row in passages]
        stored_text = "\n\n".join(quotes)
        url = _manifest_text(first.get("url"))
        sources.append(
            Source(
                id=source_id,
                url=url,
                final_url=url,
                title=_manifest_text(first.get("title")),
                publisher=_manifest_text(first.get("publisher")),
                published_at=_manifest_text(first.get("publishedAt")),
                fetched_at=_manifest_text(first.get("fetchedAt")),
                sha256=_manifest_text(first.get("contentHash")),
                text=stored_text,
                passages=quotes,
                passage_ids=passage_ids,
                excerpt_digest=compute_excerpt_digest(
                    passage_ids, quotes, stored_text
                ),
            )
        )
    summary = {
        "passages": sum(len(rows) for rows in by_source.values()),
        "sources": len(sources),
        "internal_withheld": withheld,
        "skipped_passages": skipped,
    }
    return sources, summary
