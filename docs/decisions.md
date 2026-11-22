# Decisions

## 001 — The unit is a post with one artifact per locale, not a job

**Context.** Susi's weekly flow already publishes paired EN/ES editions and treats
the pair as one editorial act. CrawlSEO's Content Studio stores one draft;
site-agent mirrors one draft per article. Three shapes for the same thing.

**Decision.** A post owns one artifact per locale and a receipt set. Publication
is a post-level state, so a half-translated post is visible as a post with a
missing artifact and cannot be called published.

**Consequence.** Adapters receive one artifact at a time but never choose the
locale set; the service does, from the brief.

## 002 — The queue is durable and asynchronous; no request waits for the model

**Context.** Provider latency for the same prompt has ranged from seconds to over
ten minutes. The existing Ada dispatch had to fit a 420-second deadline into a
480-second request.

**Decision.** `POST /v1/posts` persists a post and a job and returns `202`. A
worker with leases and bounded retries executes it. Callers poll
`GET /v1/posts/{id}` or receive a callback after publish.

**Consequence.** CrawlSEO and site-agent request URLs are never editorial
deadlines. A worker restart resumes leased jobs instead of losing them.

## 003 — Verification is deterministic before it is clever

**Context.** Ada's beta already proved the useful rule: public citations must be
literal substrings of documents that were read in that run, and corrections are
rechecked. Susi's bridge proved the same with claim-level fact checks and source
link validation.

**Decision.** Claims carry their quote. The verifier normalises whitespace and
checks the quote against the fetched text. No model grades its own facts.
Correction rounds re-run the writer on the flagged passages only.

**Consequence.** A writer cannot publish a plausible sentence whose source never
said it. The verifier can be strict without understanding the subject.

## 004 — `held` is a successful outcome

**Decision.** Insufficient evidence, a `no_publish` coverage decision, and
exhausted correction rounds end in `held`, not `failed`. Held posts are not
retried automatically.

**Consequence.** Rejection is measurable and cheap. A site's publish rate is a
quality signal, not a liveness signal.

## 005 — Destinations are adapters, approval is policy

**Decision.** Adapters write and report what the destination stored. They never
decide whether approval was required. Approval lives in the brief's policy and
is recorded with the approving identity and reference.

**Consequence.** The same artifact can go to Payload, Wix Blog, a Worker ingest
endpoint or Lemmy without changing editorial code.

## 006 — Voice is data

**Decision.** A voice is a JSON profile: guidance, banned moves, locale guidance.
It is referenced by the brief.

**Consequence.** Susi's analyst voice and Ada's theatrical voice are two files,
not two code paths. A new tenant's persona is a file plus a token.

## 007 — The candidate feed is an interface with no CrawlSEO dependency

**Decision.** `GET /v1/candidates` reads a `CandidateSource`. The first
implementation is a local JSON file. A CrawlSEO implementation will call its
project-scoped MCP tools behind the same method.

**Consequence.** This repo can be built and tested while CrawlSEO is changing.
The coupling is one provider class, added later.

## 008 — Coverage is decided across systems, once

**Context.** In the week of 2026-11-09, three systems produced editorial for the
same site: a CrawlSEO proposal, a REAI-led weekly article, and an existing Tulum
piece eight days older.

**Decision.** The service owns the coverage decision. Every publish is indexed
by tenant, destination, locale, title, slug and keyword; a new brief is scored
against that index and becomes `update_existing` above a threshold.

**Consequence.** Deduplication happens where all callers meet. Callers can still
override with `target.mode = update`, but they cannot silently create a second
URL for the same question.

## 009 — Research that nobody has done is discovery, not a second demand check

**Context.** A caller can name the pages it already trusts: CrawlSEO sends the
site's own crawled URLs, and that is the right evidence for an article that
explains the site's own craft. An owner asking for news or trend coverage has no
such pages. Nobody in the system had read the subject, and a keyword overview
cannot supply a single quotable sentence about what a named artist actually wore.

**Decision.** `providers/research.py` has two jobs and picks one from the brief.
Named URLs or a bundle are read directly. A brief that names only a topic is
researched through `DeepSeekDiscovery`: deep search (`deepseek_web_search` with
thinking enabled) searches, opens pages and finds text across roughly twenty
steps and returns the pages it read; each page is then fetched through the
Fetch API and its own text stored as the source.

**Consequence.** The researcher is asked for pages, never for prose, and its
answer is never evidence. `verify.py` still checks every quote literally against
the fetched text, so the invariant in 003 survives: no model grades its own
facts. Fetch is used instead of editorial's own reader because several
publishers (Grazia, Byrdie, WWD) answer a plain crawler with 403 and the Fetch
API returns them as Markdown. One host credential covers every tenant; a tenant
is never given a research key.

## Deliberately deferred

- Image generation and alt text (artifact has `assets`, unused).
- Per-call cost accounting (policy has `max_cost_usd`, not yet enforced).
- Translation as its own pass (locales are written independently from the same
  evidence; a translator provider is a writer swap).
- Payload, Wix Blog, Worker/D1 and Lemmy adapters.
- CrawlSEO as a candidate provider.
