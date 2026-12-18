# API

All routes except `/healthz` require `Authorization: Bearer <token>`.

| Method | Path | Scope | Purpose |
|---|---|---|---|
| GET | `/healthz` | none | Liveness. |
| GET | `/v1/capabilities` | read | Adapters, writers, voices, formats, deliverables, gates. |
| POST | `/v1/posts` | write | Create a post from a brief. `202` with `post_id`, `job_id`. A brief with `policy.publish=true` needs the `publish` scope as well. |
| GET | `/v1/posts` | read | List posts for a tenant. |
| GET | `/v1/posts/{id}` | read | Post, artifacts, receipts, events, job. |
| GET | `/v1/posts/{id}/artifact/{locale}` | read | One artifact. |
| POST | `/v1/posts/{id}/approve` | approve (+publish when the brief publishes) | Record the owner's approval, bound to the artifact hashes, and publish when policy says so. |
| POST | `/v1/posts/{id}/publish` | publish | Publish a ready or approved post. Delivered locales at the same hash are skipped. |
| POST | `/v1/posts/{id}/cancel` | write | Cancel a non-terminal post. |
| POST | `/v1/posts/{id}/retry` | write | Requeue a held or failed post. |
| GET | `/v1/candidates` | read | Candidate feed for a tenant. |
| POST | `/v1/generations` | write (+publish when the brief publishes) | The same queue, returning a generation envelope. `202`, or `200` on replay. |
| GET | `/v1/generations/{id}` | read | The generation envelope. |
| POST | `/v1/generations/{id}/cancel` | write | Cancel and return the envelope. |
| DELETE | `/v1/tenants/{tenant}` | admin:tenants | Count a tenant's rows and artifacts; `?apply=1` deletes them, otherwise dry run. `409` while any post is planning, researching, drafting, verifying, translating or correcting. |

## Create

```http
POST /v1/posts
authorization: Bearer <token>
content-type: application/json

{
  "tenant": "susimacdonald",
  "destination": {"adapter": "filesystem", "domain": "www.susimacdonald.com"},
  "mode": "brief",
  "locales": ["en", "es"],
  "topic": {"question": "What changed in Tulum condo prices in 2026?",
            "primary_keyword": "tulum condo prices 2026"},
  "evidence": {"bundle_path": "/REAIupdate/data/evidence.json", "min_sources": 2},
  "voice": "susi",
  "target": {"mode": "auto"},
  "policy": {"approval": "owner", "publish": true, "on_unverified": "hold"},
  "idempotency_key": "susi-2026-w46"
}
```

`202`:

```json
{"post_id": "post_…", "job_id": "job_…", "state": "queued",
 "status_url": "/v1/posts/post_…"}
```

A repeated `idempotency_key` with the same payload returns `200` with the
original `post_id` and `"idempotent_replay": true`. The same key with a
**different payload** returns `409`: returning the first result would answer a
request nobody made.

Asking to publish is a separate capability. A token with `write` may create a
post, but a brief with `policy.publish=true` is refused `403` unless the same
token also has `publish`; without the scope, create a generation-only post and
publish it explicitly.

## Generation envelope

`POST /v1/generations` takes the same brief and answers:

```json
{
  "schemaVersion": "generation/1",
  "requestId": "post_…",
  "tenant": "…",
  "state": "published",
  "outcome": "completed_with_gaps",
  "artifactsAvailable": true,
  "artifacts": [
    {"locale": "en", "deliverable": "article", "role": "original",
     "parentRevision": "", "hash": "sha256:…", "status": "published",
     "revision": 1, "document": {"kind": "article"}}
  ],
  "evidence": {"status": "partial", "supported": 4, "unassessed": 1,
               "unsupported": 0, "needs_input": [{"assertion": "…", "why": "…"}]},
  "evidenceSource": {"kind": "manifest", "hash": "sha256:…", "id": "m_…",
                     "pins": {"context": {"profileRevision": 2}, "knowledge": null,
                              "crawl": [], "research": []},
                     "gaps": [{"field": "crawl_unavailable", "why": "…"}],
                     "sources": 2, "passages": 2, "expired": false},
  "delivery": {"state": "delivered", "locales": {"en": "delivered"}, "receipts": []},
  "error": "",
  "nextActions": ["read_artifact", "deliver"]
}
```

`evidenceSource` is `null` when the service read the evidence itself (URLs, a
bundle or its own research). When the brief pinned a `manifest/1`
(`evidence.manifest_hash`), it names the exact composition the piece was written
from — digest, pinned revisions, the gaps the manifest carried and how many of its
passages became sources — so a result is never attributable to "whatever the
provider said that week".

`outcome`, `evidence` and `delivery` are separate fields on purpose: an artifact
can exist, have been delivered, and still carry an assertion the checks could
not assess. `completed_with_gaps` is the honest outcome for that, and it is not
`completed`. Replaying the same request returns the stored envelope, byte for
byte, unless observing it finds the retained evidence for its sources missing
or corrupt (see "Retention integrity" below); in that case the replay returns a
detached non-clearance projection (a held/refused envelope) while the stored
post itself is untouched.

### Retention integrity

Every source whose retained text backs a post or its artifacts must still be
proved by the Store itself (`source_excerpts` by versioned digest and its own
stored passage metadata, or `source_texts` by upstream hash for direct/legacy
sources). Cached `Source.text` / `Source.passages` are never accepted as that
proof. On resume, canonical retained text, passage ids and passages are restored
from the verified Store row before they reach the writer or verification, so a
corrupt cached copy cannot become evidence. A genuinely sourceless artifact (no
sources, or caller-supplied social copy) has no retained-text expectation and is
unaffected.

`GET /v1/generations/{id}` and an idempotent replay of `POST /v1/generations`
are read-only observations of generation state. They apply the same check but
never mutate the stored post, artifacts, events, receipts or job lease, and
never overwrite an active worker. If a non-terminal result (`ready`,
`awaiting_approval`, or an artifact still marked `verified`/`incomplete`) would
otherwise convey new readiness or verified clearance and its retained evidence
is missing or corrupt, the response is a detached non-clearance projection: it
is `held` with the refusal attached and verified/incomplete artifacts projected
to `held`, while any receipt-backed delivery state is preserved. Repeated reads
return the same projection and write nothing. Terminal or historical results
keep their truthful stored state: `published` stays `published` with its
delivery and receipts intact (the refusal is noted and `deliver` is omitted from
`nextActions`), and `GET /v1/posts/{id}` plus
`GET /v1/posts/{id}/artifact/{locale}` continue to serve the stored document
and receipts for audit. No writer, repair, research or destination call is made
by observation.

Approval, resume and publish are the mutation paths and persist refusal there.
`POST /v1/posts/{id}/approve` checks retained evidence before recording
approval; on failure it persists the post in `held` with no approval recorded
and no publish attempt.
`POST /v1/posts/{id}/publish` checks before any new adapter write. Locales
that already have a receipt for their exact content hash are never handed to
the destination again and their prior receipts are kept; if another locale or
first effect is still pending, missing/corrupt evidence holds the post with no
new adapter call.

A held/refused generation envelope adds a `refusal` object on top of the
existing `generation/1` fields (normal envelopes keep their exact shape). A
retention failure reports:

```json
"refusal": {
  "decision": "refuse",
  "reason": "evidence_unavailable",
  "retryable": false,
  "stage": "approval",
  "rationale": "retained source evidence is missing or corrupt for 1 source(s) …"
}
```

`retryable` is `false`, the rationale and `error` name only the count and
source ids (never retained text), and `nextActions` omits `retry`. Retrying
unchanged cannot restore text that is no longer in the Store, and `held`
posts are not retried automatically. Existing receipts are preserved even when
a partially delivered post is held.

## Read

`GET /v1/posts/{id}` returns the post plus:

- `artifacts` keyed by locale, each with sources, claims, coverage, the typed
  `document` and its own `evidence`;
- `receipts` with the adapter, external id, URL, revision and whether the
  destination read back the same bytes;
- `events`, the audit trail (`state.*`, `research.done`, `coverage.decided`,
  `verification.pass`, `approved`, `published`, `published.already`, `held`,
  `failed`, `callback.failed`);
- `job`, for queue state;
- `outcome`, `evidence` and `delivery`, the three results that used to be one
  status. `held` with no artifact is `outcome: "needs_input"`; `held` with a
  preserved draft is `outcome: "held"`;
- `evidence_source`, the pinned manifest (`hash`, `id`, `pins`, `gaps`) when the
  brief named one instead of naming pages.

## Errors

| Status | Meaning |
|---|---|
| 401 | Missing or unknown token. |
| 403 | Token belongs to another tenant, lacks the scope, or asked to publish without the publish scope. |
| 404 | No such post — including another tenant's. |
| 409 | Illegal state transition, a publish without the required approval, an artifact revised after approval, or an idempotency key reused with a different payload. |
| 422 | Brief does not validate. |

A brief whose `evidence` names a `manifest_hash` that cannot be read fails the
post with the provider's code (`evidence_timeout`, `evidence_refused`,
`evidence_bad_response`, `evidence_not_found`) rather than drafting from an empty
evidence set; `evidence_not_configured` means the host has no
`EVIDENCE_PROVIDER_URL`/`EVIDENCE_PROVIDER_TOKEN`. A manifest that carries no
passage holds the post as `needs_input` and names the gaps it reported — that is
an editorial outcome, not an outage.
| 502 | Destination failed or stored a different revision. |
| 503 | Destination adapter is not implemented or not configured. |

The worker retries a `failed` post up to `EDITORIAL_MAX_ATTEMPTS` with backoff,
then leaves it failed. `held` is never retried automatically.
