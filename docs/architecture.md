# Architecture

```
caller (crawlseo / site-agent / schedule / agent via MCP)
        │  POST /v1/posts or /v1/generations   (brief, idempotency key)
        ▼
   api.py | mcp_server.py | cli.py      ← the same application service
        │
        ▼
   service.py  ──  posts + jobs  ──  worker (lease, resume)  ──  orchestrator
                                                                  ├─ research
                                                                  ├─ plan
                                                                  ├─ write
                                                                  ├─ verify
                                                                  └─ package
                                                                       │
                                                             approval policy
                                                                       │
                                                                    adapter
                                              filesystem | webhook | payload | wix | d1 | lemmy
                                                                       │
                                                                    receipt
```

## Modules

| Module | Responsibility |
|---|---|
| `models.py` | Brief, Post, Artifact, Source, Claim, Coverage, Receipt, Candidate, deliverable kinds. The contract. |
| `state.py` | The one legal transition map. |
| `store.py` | SQLite: posts, artifacts, jobs, events, receipts, source text. JSON documents, no ORM. Resume state lives on the post row. |
| `service.py` | The application service: creation, replay/conflict, tenant visibility, approval identity, the generation envelope. |
| `orchestrator.py` | Runs one post through the stages, resumable at each, applies policy, records every step. |
| `worker.py` | Claims jobs, runs them in a thread, retries failures with backoff. |
| `api.py` | HTTP surface and token scopes; `/v1/posts` and `/v1/generations`. |
| `mcp_server.py` | The same operations as MCP tools, tenant-scoped. |
| `cli.py` | An operator adapter over the same service. |
| `deliverables.py` + `contracts/` | The six typed documents and their frozen JSON schemas. |
| `providers/research.py` | Read the pages a caller names, or research a topic (DeepSeek deep search + Fetch); refuse private hosts. |
| `providers/evidence.py` | The one provider client: compose and read `manifest/1`, and turn its passages into sources. Typed operational failures. |
| `providers/plan.py` | New vs update vs no-publish. |
| `providers/writer.py` | OpenAI-compatible writer plus a deterministic fake. |
| `providers/verify.py` | Quotation authenticity and semantic support, as two separate answers; strip policy. |
| `providers/voice.py` | JSON voice profiles. |
| `providers/candidates.py` | Candidate feed interface; local file today. |
| `adapters/` | Destination implementations and the documented unavailable ones. |

## Boundaries

- The service does not read another system's database. Evidence arrives as a
  bundle path, source URLs, a topic it researches, or a pinned `manifest/1`
  document read from the evidence provider through one app-to-app credential.
  A manifest read that times out, is refused or cannot be parsed is a failure
  with a stable code (`evidence_timeout`, `evidence_refused`,
  `evidence_bad_response`, `evidence_not_found`, `evidence_not_configured`) —
  never an empty evidence set.
- The service does not authenticate owners. It records the identity a caller
  asserts on approval, with its reference, and leaves owner authentication to
  the system that has the session.
- Adapters own provider details (paths, tokens, API shapes). They do not own
  approval, coverage or voice.
- The candidate feed is the only place a demand system is consulted, and it is
  replaceable without touching the pipeline.

## Concurrency and failure

- One SQLite file in WAL mode; writes are serialised in-process.
- A job is claimed with a lease. Expired leases are requeued on startup.
- A failed post is retried at most `EDITORIAL_MAX_ATTEMPTS`, then stays failed.
- A held post is never retried automatically.
- A publish failure never leaves the post `published`; the receipt is written
  per locale only after the adapter reports success and the same content hash,
  and a mismatched revision is an error.
- A stage is the unit of resume. Sources and every artifact revision are
  persisted as they are produced, so a killed worker continues from the last
  completed stage; a completed locale is not re-drafted and a delivered locale
  at the same hash is not sent again.
- A regenerated artifact is a new revision with a new hash; delivery is
  idempotent per destination/locale/hash, and never regenerates.
