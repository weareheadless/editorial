# Architecture

```
caller (crawlseo / site-agent / schedule / agent via MCP)
        │  POST /v1/posts   (brief, idempotency key)
        ▼
   posts + jobs  ──  worker (lease, retry)  ──  orchestrator
                                                ├─ research   (URLs, bundle, or deep search)
                                                ├─ plan       (coverage)
                                                ├─ write      (voice profile)
                                                ├─ verify     (literal claims)
                                                └─ package    (content hash)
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
| `models.py` | Brief, Post, Artifact, Source, Claim, Coverage, Receipt, Candidate. The contract. |
| `state.py` | The one legal transition map. |
| `store.py` | SQLite: posts, artifacts, jobs, events, receipts. JSON documents, no ORM. |
| `orchestrator.py` | Runs one post through the stages, applies policy, records every step. |
| `worker.py` | Claims jobs, runs them in a thread, retries failures with backoff. |
| `api.py` | HTTP surface and token scopes. |
| `mcp_server.py` | The same operations as MCP tools for agents. |
| `providers/research.py` | Read the pages a caller names, or research a topic (DeepSeek deep search + Fetch); refuse private hosts. |
| `providers/plan.py` | New vs update vs no-publish. |
| `providers/writer.py` | OpenAI-compatible writer plus a deterministic fake. |
| `providers/verify.py` | Literal claim checking, correction support, strip policy. |
| `providers/voice.py` | JSON voice profiles. |
| `providers/candidates.py` | Candidate feed interface; local file today. |
| `adapters/` | Destination implementations and the documented unavailable ones. |

## Boundaries

- The service does not read another system's database. Evidence arrives as a
  bundle path, source URLs, or (later) a provider call.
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
  per locale only after the adapter reports success, and a mismatched revision
  is an error.
