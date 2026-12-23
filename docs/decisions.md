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
project-scoped MCP tools behind the same method, and lists CrawlSEO's
owner-accepted work in CrawlSEO's plan order (weareheadless/crawlseo
`docs/SPEC.md`).

**Consequence.** This repo can be built and tested while CrawlSEO is changing.
The coupling is one provider class, added later.

## 008 — Coverage is checked across systems, once

**Context.** In the week of 2026-11-09, three systems produced editorial for the
same site: a CrawlSEO proposal, a REAI-led weekly article, and an existing Tulum
piece eight days older.

**Decision.** The service guards coverage; it does not choose topics. Every
publish is indexed by tenant, destination, locale, title, slug and keyword; a new
brief is scored against that index and becomes `update_existing` above a
threshold. What to write comes from the caller: for SEO work, CrawlSEO's
owner-accepted plan (weareheadless/crawlseo `docs/SPEC.md`).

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

## 010 — A provider account is not a single point of failure

**Context.** The week of 2026-11-30 lost three jobs in the same hour: the weekly
article failed with `402 Payment Required` from Entrim, every city guide failed
with `APIStatusError` from the same account, and the newsletter fell back to its
last resort. Each call site named exactly one provider and had nowhere to go, so
one balance reaching zero silently skipped the week. Nothing reported it as a
provider problem; the article was recorded as a writer failure.

**Decision.** Model credentials are host configuration in one file,
`/SOCIAL/configs/llm.env`, holding the accounts. `providers/llm.py` walks them
in order, each with the model id that gateway actually answers to, and moves to
the next only when the *account* or answer is the problem — a `401`, `402`,
`403`, `404`, `429`, a transient transport/5xx failure, or a `200` carrying
empty or malformed content. A `400` is raised at once: the request is wrong at
every provider, and retrying it three times turns one honest error into three.
`LLM_CHAIN` reorders the list, defaulting to
`open-design,opencode,commandcode,openrouter` to match the platform's chain.
The writer and translator use that chain
whenever shared keys are configured, even if a stale `EDITORIAL_LLM_API_KEY`
is still set; the explicit key is a standalone fallback only when no shared key
is configured, so an isolated test or fixture never reaches the network. The
open-design entry is the AI Gateway custom provider `custom-open-design` over
`https://amr-link.open-design.ai/v1` with the model id `deepseek-v4.1-flash`;
its key, like the others, is read from the host file as `OPEN_DESIGN`. The
opencode entry uses the `opencode-go` endpoint
(`https://opencode.ai/inference/go/openai/v1`) with the model id
`deepseek-v4.1-flash` and the gateway's required `x-opencode-session` header.
Provider keys are redacted from every failure reason.

**Consequence.** A dead balance costs a retry, not the week. `LLMUnavailable`
carries every provider's own reason, so the next failure names every
account instead of blaming the writer. The artifact records
`provider:model` — the account that actually wrote, not the one configured.
Discovery falls back the same way: `ChatDiscovery` asks the chain for URLs and
still fetches each page itself, so 009's guarantee survives — the text is read
from the page, never from the model's answer.

## 011 — Write where the site reads

**Context.** The public site renders the Headless project's blog
(`WIX_CMS_SITE_ID`), but the weekly article published into the Editor project
(`WIX_SITE_ID`). The 2026-11 posts were published, readable through the API, and
**404 on www.susimacdonald.com**. Meanwhile a second, half-migrated blog sat in
the Headless project with the same slugs and no rendered content, which made the
mistake look like a rendering bug rather than a destination error.

**Decision.** `WIX_SITE_ID` is the legacy Editor project and is not a content
destination. Anything that reads or writes what a visitor sees resolves the CMS
project: `wix_blog/api.py`, `build_editorial_brief.py`, the editorial
`WixBlogAdapter`, and `mcp_server.config.WIX_BLOG_SITE_ID`.

**Consequence.** A published post is a page a reader can open. The test is not
"did the API accept it" but "does the URL return 200", which is what caught this.

## 012 — One application service behind HTTP, MCP and the CLI

**Context.** The merge put the social desk and the weekly article in one
checkout, but each face still built its own orchestrator, store and "create,
replay, enqueue" sequence. The audit found a permission check in one copy, an
idempotency rule in another and a tenant check missing from the third.

**Decision.** `service.py` owns creation, replay, tenant visibility, approval
identity and the envelope. `api.py`, `mcp_server.py` and `cli.py` translate their
own authentication into a `Caller` and call it. A `Caller` carries scopes and the
tenants it may name; the actor an approval is recorded against comes from the
connection, never from the request body.

**Consequence.** A defect is fixed once. A capability is a scope, not a role:
naming a tenant conveys no publish or approve, and asking the pipeline to
publish requires the publish scope at creation time.

## 013 — A stage is the unit of resume, not the request

**Decision.** The sources a post read and every artifact revision it wrote are
persisted as they are produced. A worker killed during research, drafting,
verification or a multi-locale publish resumes from the last completed stage;
a stage that never finished is retried, which is not duplication. A completed
locale is never re-drafted, and a delivered locale is never handed to the
destination again at the same content hash.

**Consequence.** Killing the process is cheap and safe. A resume does not buy a
second article, and a partial publish completes rather than repeating.

## 014 — Approval is a hash, and an identity

**Decision.** An owner approval records the authenticated caller's identity, the
reference and the exact artifact hashes it approves. Publishing an
`approval: owner` post without a recorded approval is a transition error, not a
warning; revising an artifact after approval requires approving the new hash.

**Consequence.** A publish credential cannot publish on the owner's behalf just
because the post reached `ready`. The audit's bypass was exactly that: a `ready`
post with `approval: {}` published by a token that had `publish`.

## 015 — Evidence: authenticity and support are two answers

**Decision.** A claim records `quote_status` (is the supplied passage in the
document?) and `support` (does the document state the sentence?). Matching
figures is a necessary check, never support. `unsupported` is kept for what the
check can prove; a paraphrase or a translation is `unassessed`. Unassessed
claims produce a preserved, delivered artifact with `completed_with_gaps` and
specific needs-input, not a "verified" success and not a hold.

**Consequence.** The audit's two false positives cannot be labelled proven, and
an English article written from Spanish reporting is not refused for being in
another language. See `docs/contract.md`, "Verification floor".

## 016 — A digit is not a gate on advice

**Decision.** An uncited social cover line is recorded on the artifact for a
reader, whether or not it contains a number. A figure printed *under a citation*
must still be in the source that citation names.

**Consequence.** "Ask for twelve months of owner statements" is no longer
refused for containing `12`, and "occupancy fell to 46%" is recorded rather than
held. Advice is not a factual assertion, and a number alone cannot tell them
apart.

## 017 — Deliverables are documents, and a translation names its parent

**Decision.** `article`, `guide`, `translation`, `newsletter_edition`,
`social_copy`, `site_copy` and `collection_entry` each have a frozen schema in
`contracts/` and a destination-agnostic document on the artifact. A localisation
carries its parent's content hash; two locales drafted from one brief are two
originals. The article document is the existing artifact surface, so the weekly
lane keeps consuming it.

**Consequence.** Destinations render a known shape instead of guessing from a
markdown body, and no code infers that `["en","es"]` means one translates the
other.

## 018 — Evidence arrives as a pinned manifest, and the caller does not fetch it

**Context.** P3 moves the weekly article lane off its local research and its
local CLI. The lane used to hand Editorial twelve URLs and let it read them; the
pages that answer a Riviera Maya question increasingly answer a plain crawler with
403, and two callers reading the same week twice was two reads and two opinions
about what the evidence was. The provider composes one `manifest/1` from the
owner profile, the knowledge document, the crawl and the finished research runs,
and pins it by digest.

**Decision.** A brief may carry `evidence.manifest_hash`. The service reads that
one document through `providers/evidence.py` (`POST /v1/manifests` to compose,
`GET /v1/manifests/{hash}?tenantId=` to read) and turns its passages into the
sources the writer and verifier already use: one source per `sourceId`, carrying
the URL, title, `fetched_at`, `contentHash` and the passage quote as its text. A
manifest that quotes no passage for a source adds no source. Naming a manifest
*and* the brief's own URLs or bundle is refused at validation, rather than one
silently winning.

**Consequence.** The invariant of 003 survives unchanged where it can be checked:
a claim is still supported only by a quotation that appears literally in the text
this run was given, and a writer cannot attach a real quotation to the wrong
source to make it count. What moved is *who read the page*. Editorial cannot
prove a passage is in the page that it names — that statement is the provider's,
and it is pinned by the manifest digest, which is why the digest, the pinned
revisions and the manifest's own gaps travel in `evidenceSource` on the result.
A passage marked `internalUseOnly` is not given to the writer: it may inform a
manifest without becoming publishable prose.

## 019 — A guide names passages, and a localisation is proved against its parent

**Context.** P4 moves the city guides off `sync_wix_city_guide.py`, whose writer
returns sections with `source_ids` drawn from the research packet. Editorial's
`guide` deliverable already had a frozen schema, but its paragraphs came from
Markdown headings and carried no references at all, and its `translation`
deliverable named a parent without anything checking the two editions said the
same thing. `sources_from_manifest()` kept the manifest's `sourceId` and dropped
its `passageId`, so a paragraph could not name the passage it rested on — and
`sourceId` alone cannot tell two passages of one page apart.

**Decision.** A guide paragraph's `source_ids` carries the manifest `passageId`
when the brief pinned a manifest (the frozen schema's own comment says the field
holds passage ids), and the source id otherwise. `Source.passage_ids` travels with
the source on the artifact and on the post, so the passage-to-source mapping is
never reconstructed. A reference that does not name a passage the manifest carried
holds the post with its draft kept; it is not dropped and it is not support. A
localisation is built from the parent artifact — its sections, references,
sources and claims — with a translator supplying text only, and it records a
deterministic parity result: every figure and claim in the English edition must be
present in the Spanish one or the artifact is held as not in parity.

**Consequence.** The guide document is the same shape the Wix City Guides item is
validated against, except where the frozen schema is silent: the destination's
editorial floor (four sections, two paragraphs each, distinct headings) is now
enforced here, so a thin guide holds rather than being discovered by the
destination. Parity proves presence, never meaning: a Spanish sentence that says
something different with the same figures is `unassessed`, exactly as any
translation is, and the parity block names what was checked. The adapter still
has to map a passage id to the registered source id it renders links from, and
the market-context note has no place in the frozen schema yet; both are P4b's.

## 020 — A collection entry is the destination's field list, not a page

**Context.** Content jobs deliver into collections that already exist: a CMS
collection, a template, a row somebody else's application renders. Editorial had
no `collection_entry` document, so the nearest route was to squeeze an entry into
`article` or `guide` and let the destination discard the parts it does not store.
A guide is a structured page (`sections[{heading, paragraphs[]}]`), not a field
map, and an article's body is prose, not a slot.

**Decision.** `collection_entry` is a frozen `deliverable/1` document:
`schemaVersion`, `kind`, `locale`, `title`, `fields[{slot, value}]` with at least
one field, and `schemaId`/`schemaRevision` when the caller names the destination
schema the slots were read from. The object is closed: a property the collection
does not declare is not this document's to carry, so no article surface travels
into it. A brief must name its slots in `topic.notes` or `requirements.action`;
one that names none is refused at submission, the same way a brief with no
question is, because a field list has no body to fall back on. The writer sends
its own instruction block and refuses an empty field list rather than inventing
slots the caller did not ask for.

**Consequence.** An entry is validated against the collection it was written for
before delivery instead of being discovered by the destination, and a
`collection_entry` brief that names no slot fails before any paid work starts. The
destination still owns the collection and its schema; Editorial owns only the
values it filled.

## Deliberately deferred

- Image generation and alt text (artifact has `assets`, unused).
- Per-call cost accounting (policy has `max_cost_usd`, not yet enforced).
- Translation as its own pass for the remaining deliverables: a guide now has
  one (see 019), and article, newsletter and site copy still write their locales
  independently from the same evidence. A translator provider is a writer swap.
- Payload, Wix Blog, Worker/D1 and Lemmy adapters.
- CrawlSEO as a candidate provider.
