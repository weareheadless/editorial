# API

All routes except `/healthz` require `Authorization: Bearer <token>`.

| Method | Path | Scope | Purpose |
|---|---|---|---|
| GET | `/healthz` | none | Liveness. |
| GET | `/v1/capabilities` | read | Adapters, writers, voices, formats, gates. |
| POST | `/v1/posts` | write | Create a post from a brief. `202` with `post_id`, `job_id`. |
| GET | `/v1/posts` | read | List posts for a tenant. |
| GET | `/v1/posts/{id}` | read | Post, artifacts, receipts, events, job. |
| GET | `/v1/posts/{id}/artifact/{locale}` | read | One artifact. |
| POST | `/v1/posts/{id}/approve` | approve | Owner gate; publishes when policy says publish. |
| POST | `/v1/posts/{id}/publish` | publish | Publish a ready post. |
| POST | `/v1/posts/{id}/cancel` | write | Cancel a non-terminal post. |
| POST | `/v1/posts/{id}/retry` | write | Requeue a held or failed post. |
| GET | `/v1/candidates` | read | Candidate feed for a tenant. |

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

A repeated `idempotency_key` returns `200` with the original `post_id` and
`"idempotent_replay": true`.

## Read

`GET /v1/posts/{id}` returns the post plus:

- `artifacts` keyed by locale, each with sources, claims and coverage;
- `receipts` with the adapter, external id, URL, revision and whether the
  destination read back the same bytes;
- `events`, the audit trail (`state.*`, `research.done`, `coverage.decided`,
  `verification.pass`, `verification.stripped`, `approved`, `published`, `held`,
  `failed`, `callback.failed`);
- `job`, for queue state.

## Errors

| Status | Meaning |
|---|---|
| 401 | Missing or unknown token. |
| 403 | Token belongs to another tenant or lacks the scope. |
| 404 | No such post. |
| 409 | Illegal state transition (e.g. approving a post that is not awaiting approval). |
| 422 | Brief does not validate. |
| 502 | Destination failed. |
| 503 | Destination adapter is not implemented or not configured. |

The worker retries a `failed` post up to `EDITORIAL_MAX_ATTEMPTS` with backoff,
then leaves it failed. `held` is never retried automatically.
