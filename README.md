# Editorial

One service that turns a brief into a verified post, then hands it to the system
that owns the destination.

- `POST /v1/posts` — brief in, job out. The worker researches, plans, drafts,
  verifies claims against the sources it actually read, and packages a post
  with a content hash.
- `POST /v1/generations` — the same queue, returning an envelope in which the
  outcome, the evidence status and the delivery state are separate fields.
- `GET /v1/posts/{id}` — the artifact, provenance, claims, receipts and every
  state change.
- `POST /v1/posts/{id}/approve` — the owner gate, when the brief asks for one.
- `POST /v1/posts/{id}/publish` — write through one destination adapter, then
  record what the destination stored.
- `GET /v1/candidates` — what this tenant could write next, from a pluggable
  feed. Local file today; CrawlSEO's owner-accepted work later, behind the same
  method and in CrawlSEO's plan order. The service never picks topics itself.

The same operations are exposed over MCP for agents (`editorial/mcp_server.py`).

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'

cp .env.example .env
.venv/bin/editorial init
.venv/bin/editorial run examples/brief.json
```

`editorial run` uses the deterministic fake writer and the filesystem adapter,
so it needs no API key and writes to `var/artifacts/<tenant>/<post>/`.

Serve the API and worker:

```bash
EDITORIAL_DEV_TOKEN=dev-token EDITORIAL_WRITER=fake .venv/bin/editorial serve --port 8790
curl -s localhost:8790/v1/capabilities -H 'authorization: Bearer dev-token'
```

## What is real, what is not

Implemented: the contract, the state machine, durable jobs with leases and
resumable stages, evidence fetching and bundle ingest, evidence read from a
pinned `manifest/1` at the evidence provider, topic research (DeepSeek deep
search for the pages that know a subject, then Fetch for their own text),
coverage decisions, claim verification that separates quotation authenticity
from semantic support, correction rounds, hold policy, content hashing,
approval bound to artifact hashes, publish receipts, six typed deliverables,
filesystem and webhook adapters, HTTP + MCP surfaces, the generation envelope
and the candidate feed.

Deliberately not implemented yet: Payload, Wix Blog, Worker/D1 and Lemmy
adapters (listed as unavailable in `/v1/capabilities`), generated images, cost
accounting per model call, and a CrawlSEO candidate source. Those are adapters
and providers, not changes to the contract.

Research picks one of two lanes from the brief. Pages the caller names — a site's
own crawled URLs, in CrawlSEO's case — are read directly. A brief that names only
a topic is researched: deep search finds the pages, Fetch returns their text, and
the verifier still checks every quote against that text. The researcher is never
asked to write, and its answer is never evidence.

Images are not generated: the writer picks a cover and inline Unsplash photos,
stores them in `assets` with alt text and credit, and marks their placement in
the body. Every destination connector renders the same pictures.

## Contract in one screen

```json
{
  "tenant": "susimacdonald",
  "destination": {"adapter": "filesystem", "site_id": "susi", "domain": "www.susimacdonald.com"},
  "mode": "brief",
  "format": "article",
  "locales": ["en", "es"],
  "topic": {"question": "...", "angle": "...", "primary_keyword": "...", "cluster": "..."},
  "evidence": {"source_urls": ["https://..."], "bundle_path": "", "min_sources": 1},
  "voice": "susi",
  "target": {"mode": "auto", "url": "", "external_id": ""},
  "policy": {"approval": "owner", "publish": true, "on_unverified": "hold"},
  "idempotency_key": "susi-2026-w46"
}
```

Full field list and the guarantees attached to each: [docs/contract.md](docs/contract.md).
Design decisions and what was deliberately left out: [docs/decisions.md](docs/decisions.md).
