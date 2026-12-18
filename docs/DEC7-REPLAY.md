# Dec 7 article — isolated publication-disabled replay preflight

Target reference article:
`https://www.susimacdonald.com/post/quintana-roo-irregular-developments-playa-del-carmen-buyers`
Worktree: `quality-editorial-integration` (`integration/editorial-quality`).
The production changes are the opt-in `model_transport` parameter on
`OpenAIWriter`, optional injected `stream` dependency plus preserved stream
model in `llm.gateway_chat_completion`/SSE assembly, explicit fixed-chain
`llm.select_gateway_provider` (normal default provider-chain behaviour is
unchanged), and the optional bounded non-fact research-analysis block on
`ReportingPacketInputs` carried from `research_commissioning.py` through
`commissioning.validate_commission_inputs` / `commission_writer_brief` to the
real writer prompt. No other production source, tenant configuration, database
or artifact file was changed. No live model, network, credential, publish,
deploy or push was used.

The user mandate is that DeepSeek model calls use only the existing
OpenCode → CommandCode → OpenRouter gateway chain; the direct DeepSeek API is
exclusively the research tool (`DeepSeekDiscovery`). The replay writer path
therefore selects only those three gateway routes and never a direct provider
key or direct DeepSeek endpoint.

The fixture carries reference article metadata only (URL, slug, domain, path,
voice `susi`); it holds no customer tenant and no published body. Every
rehearsal requires an explicit disposable execution scope
(`--tenant`, `--site-id`, `--domain`) that is not the reference customer's
tenant/domain. Brief, trusted lookup, resolved context, manifest and post must
all align on that disposable tenant/site/domain, while the voice remains
`Susi`.

Assessment verdict and drafting readiness are separate. The real reporting
packet decision is reported as the assessment (`new`, `update_existing`,
`skip`, `needs_reporting`, reason, target, terminal). `skip` and
`needs_reporting` are valid no-draft outcomes: they need no writer, model
transport or review inputs (`review_pin.json` / `required_points.json`), and
preflight returns `status: "no_draft"` with no blocking issues. `new` or a
resolved `update_existing` requires drafting inputs; review/writer constraints
apply only then. An `update_existing` verdict never drafts as new: it requires
a matching prior scoped update target, otherwise `update_target_required` is
reported. The reference Dec 7 article target stays excluded from brief targets
(and from new-story prompts); an independently supplied prior coverage target
(such as 16 November) is allowed.

## Harness

- `tests/dec7_replay.py` — runnable offline preflight/replay harness.
- `tests/dec7_bounded_transport.py` — narrow bounded single-use model
  transport wrapper for a replay call (pinned model, conservative budget
  reservation, exclusive run record, response/cost validation) plus
  `ReplayAggregateBudget` exclusive stage-ceiling preallocation under one
  aggregate ceiling.
- `tests/dec7_replay.py` — also holds the replay-only fresh-context review
  adapter (`BoundedReviewRequestAdapter`) and shared-budget prerequisite
  validation used by the isolated review tests.
- `tests/fixtures/dec7_replay/article.json` — reference article metadata and
  publication-disabled policy (`publish=false`, `approval=owner`,
  `on_unverified=hold`), metadata only; no customer tenant, brief, article
  body or source text.
- `tests/test_dec7_replay.py` — offline harness, commissioning/API contract and
  commissioned-Orchestrator tests.
- `tests/test_dec7_bounded_transport.py` — adversarial budget/record/response
  validation tests for the wrapper.
- `tests/test_writer_model_transport.py` — opt-in writer transport boundary tests.

Run:

```bash
PYTHONPATH=src python3 -m tests.dec7_replay \
  --inputs <captured-bundle-directory> \
  --tenant <disposable-tenant> --site-id <disposable-site> \
  --domain <disposable-domain.example.test>
```

Current result without a scope/inputs: exit code `2`, `status: "blocked"`,
with `disposable_scope_required` plus the missing real inputs. Preflight runs
under an offline guard that denies sockets/DNS and
`llm.chat`/`llm.chain`/gateway calls. It creates no Store, writer, artifact or
receipt and writes no files. Supplying the actual customer tenant or the
reference article domain is refused (`customer_tenant_forbidden` /
`customer_domain_forbidden`). A completed `skip`/`needs_reporting` assessment
reports `status: "no_draft"` and exits `0`; actionable verdicts still require
drafting/review inputs and the checkout integration gaps remain blockers.

## Missing real market investigation inputs

The harness names each missing file/contract in the report:

| Input | Contract |
|---|---|
| `brief.json` | Actual `Brief` (`POST /v1/posts`) aligned to the explicit disposable tenant/site/domain, voice `susi`, `policy.publish=false`, one locale, and its pinned `evidence.manifest_hash`. `target` may be `auto`/`new`/`update`, but must not refer to the reference Dec 7 article; an independently supplied prior coverage target (e.g. 16 November) is allowed |
| `legacy_response.json` | Authenticated provider GET capture `{status:200, body: research-run/1}` |
| `companion_response.json` | Authenticated provider GET capture `{status:200, body: market-intelligence/1}` or `{status:404, body: error/1}` |
| `lookup.json` | Trusted `research-assessment-lookup/1` response aligned to the explicit disposable tenant/site: tenant/run/site, profile id/revision/hash, one eligible assignment (assignmentId = post id, question, purpose, topicIdentity, companion digest, expiry, coverage/target, manifestId) |
| `trusted_clock.json` | Trusted host clock capture `{"as_of": "<aware ISO-8601>"}` |
| `review_pin.json` | Extraction/claim-review pin `{writer:{model,family}, checker:{model,family}}` with distinct families/models; required only when drafting is required |
| `required_points.json` | Explicit required material points `[{id, description}]` for `claim-review/1`; required only when drafting is required |

No real `research-run/1`, `market-intelligence/1`, trusted lookup/clock, brief,
manifest hash, post/assignment id, review pin or required points for this run
were available locally, and the harness does not reconstruct them or read the
service DB/files.

## Exact supported model call paths

- **Commissioning:** `build_research_commissioning_input` →
  `build_reporting_packet`/`decide_commission`, and the opt-in
  `POST /v1/research-assessments` route with
  `create_platform_context_resolver`. No model call. The default
  `build_service`/`create_app` does **not** inject a `CommissioningProvider`
  and does **not** mount the assessment route (blocker).
- **Bounded non-fact research analysis:** the validated adapter builds
  `ReportingPacketInputs.analysis` from and only from that run's
  `ResearchMaterial` non-fact fields: affected audience, what-changed summary,
  business implications, confidence/baseline, counterevidence and unresolved
  questions/conflicts. It is labelled `interpretation_only_not_facts`, bound to
  exact tenant/site/manifest hash/evidence snapshot id and the authenticated
  companion envelope digest (`ReportingPacketInputs.companion_digest`, verified
  against the resolver's expected digest during adapter validation), and
  whitespace-normalised/deduplicated. Statements are never sliced:
  counterevidence, unresolved questions and unresolved conflicts must fit
  whole within the bounds (6 items per field, 500 chars per item, 2400 total
  chars, including optional context); otherwise builder emits an
  `overflow_fields` marker and the real commissioned path holds before any
  writer call with reason `bounded_analysis_overflow` (and explicit field refs).
  Optional interpretation/baseline omits whole items that do not fit and marks
  `truncated`; no partial item is ever rendered. Findings outcomes with
  non-empty disclosed `unresolvedConflicts` are accepted (while
  `no_material_change` with conflicts stays invalid); each conflict is
  mandatory analysis and reaches the writer whole with an instruction to
  present the competing accounts and not resolve them. Terminal `skip` /
  `needs_reporting` decisions are checked before the writer-brief step and stay
  independent even if an overflow marker is attached. `commissioning.validate_commission_inputs`
  rejects malformed or cross-tenant/scope/manifest/companion-digest analysis,
  while accepting a structurally valid overflow marker so real packet decisions
  remain observable. `commission_writer_brief` renders only non-overflow
  analysis as explicitly labelled data (never instructions) in the trusted
  writer prompt. Analysis stays separate from manifest passages, provenance
  facts and required facts; it never copies the full provider report. A legacy
  provider returning inputs without `analysis` remains valid, retaining the
  previous prompt behavior. Binding is to the provider-exposed authenticated
  companion digest; a wholesale provider replacement of the entire
  `ReportingPacketInputs` (including its digest) is outside what the
  Orchestrator can independently detect because no separate resolver digest
  channel is attached to the Post, and provider trust remains the boundary.
- **Writer normal path:** `build_writer(settings)` with `settings.writer` in
  `openai`/`openai-compatible` → `OpenAIWriter._call` → `llm.chat` →
  `llm.resolve_providers`; unchanged defaults (`temperature=0.4`,
  `max_tokens=24000`, `response_format=json_object`).
- **Writer opt-in injected single-call boundary:** `OpenAIWriter(...,
  model_transport=...)` validates at construction/dispatch that the transport
  is callable with `authorized=True` and `metered=True`, then calls it once
  with `{system, user, payload, model}` (real prompts and defaults
  `temperature=0.4`, `response_format=json_object`, and `max_tokens` from the
  injected bounded transport's approved `max_output_tokens`, falling back to
  `24000` only when a transport carries no positive integer limit) and parses
  the response with the real JSON/artifact path. No ambient
  `llm.chain`/`llm.chat`, fallback or retry. The first request/response are
  captured (`writer.last_request`/`last_response`) for review. `FakeWriter`,
  `WriterOutput`, `FeeReplayWriter` and custom `_call` doubles remain
  forbidden outputs. The document-set harness's configured
  `models.maxOutputTokens` reaches writer, extraction, review and document-set
  coverage stage requests through their transport's `max_output_tokens`
  (`96000` in the expanded exercise config).
- **Replay gateway path:** `build_bounded_gateway_transport` connects the
  bounded replay writer to the existing `llm.gateway_chat_completion` streaming
  path with explicit injected dependencies: route availability
  (`available_routes`), canonical gateway URL, `gateway_token`,
  `gateway_stream` and an explicitly scoped `approved_rate_card`. No ambient
  `AI_GATEWAY_*`/`LLM_CHAIN`/key-file lookup, direct provider key,
  model/base-URL env override or global `httpx.stream` is read. Only the
  canonical HTTPS URL `https://gateway.ai.cloudflare.com/v1/<account>/weareheadless`
  is accepted (no userinfo, query, fragment, port, trailing slash, extra path
  or direct provider/DeepSeek URL). Before the bounded transport is constructed
  or any reservation/run record exists, `llm.select_gateway_provider` picks the
  first available route in the fixed OpenCode → CommandCode → OpenRouter chain
  (unknown/direct routes such as `deepseek` are ignored and no route fails
  closed). The selected route and exact prefixed wire model must have a
  matching `route -> wire_model -> {input/output rate}` entry in the approved
  rate card and the supplied integer rates must equal it; otherwise reservation
  is refused generically. That exact route, wire model and rate approval are
  pinned in the exclusive record for that one request. The inner call invokes
  `llm.gateway_chat_completion` once with the real writer messages/default
  payload, `stream=true`, replay-only `stream_options.include_usage=true` (the
  normal service body has no `stream_options`) and the opencode session header
  only on opencode. Streaming SSE is decoded incrementally across arbitrary
  UTF-8 byte splits (including accented Spanish text) and preserves
  model/usage/finish events. A final `choices: []` usage trailer after
  `finish_reason` is accepted; a missing trailer/usage fails closed. Replay
  requires exactly one streamed choice with integer index `0`; normal service
  callers keep the existing permissive default. Any HTTP/stream/
  ambiguous-charge failure returns through the wrapper as `ambiguous` with
  generic errors (no gateway URL, token, response body or provider detail); there
  is no retry or fallback to a later route.
- **Bounded single-use replay transport:** isolated replay refuses boolean-only
  transports; `BoundedSingleUseTransport` requires an explicit `pinned_model`
  (no default), optional `pinned_route` and validated `pinned_family`, `max_output_tokens`, validated
  nonnegative integer rate units and a positive `approved_ceiling_units`, plus
  an input bound bound to the
  exact request either as `approved_request_digest` paired with
  `request_input_token_upper_bound` or as a trusted `input_token_counter`
  invoked pre-dispatch on the canonical immutable `{system,user,payload,model}`
  text. A changed prompt, model, temperature, max_tokens or response_format
  changes the digest / fails validation, so another request's approved bound
  cannot be reused. It:
  - computes `reserved_units = input_bound * input_rate + max_output * output_rate`
    (at construction for digest mode, pre-dispatch after the trusted counter
    for counter mode) and refuses when reservation exceeds the ceiling;
  - optionally preallocates its positive stage ceiling once, at construction
    and before any dispatch, into a shared `ReplayAggregateBudget`; stage
    names are exclusive, the combined preallocated ceilings may never exceed
    the one host-approved aggregate ceiling, and an over-ceiling preallocation
    refuses before any transaction record or call exists;
  - validates request shape, pinned wire model, prompt text and payload defaults
    before any record or dispatch; the request carries the exact configured
    prefixed wire model while the response must equal the configured
    unprefixed logical model exactly;
  - creates an exclusive append-only run record (`O_CREAT|O_EXCL`, mode 0600)
    with the `reserved` event _before_ calling the inner transport; an existing
    record refuses restart/retry;
  - calls the inner transport exactly once with no retry; dispatch exceptions
    and invalid completions are marked `ambiguous` in the record and block
    reuse/restart;
  - snapshots the exact immutable request before calling the trusted counter,
    then performs all validation, digesting, reservation and dispatch only
    from that snapshot so a counter mutating the caller's original object
    cannot change what is checked or sent;
  - rejects missing/malformed responses, any response model other than the
    configured unprefixed model id (including the prefixed wire id unless it is
    itself the configured id; no prefix stripping or fuzzy matching), non-single
    choices, `finish_reason != "stop"` (including truncation; the actual
    non-stop `finish_reason` value is recorded on the `ambiguous` run-record
    event), missing/blank
    content, missing/invalid/zero usage, `prompt_tokens` over the approved
    input bound, `completion_tokens` over `max_output_tokens`, non-integer
    usage, `total_tokens` mismatch, and computes exact integer actual cost
    (`prompt_tokens * input_rate + completion_tokens * output_rate`), checking
    it against reservation and ceiling; and
  - settles the record only after a validated response, then returns a copy to
    the writer.
- **Replay execution:** `run_isolated_commissioned_draft` requires an unused
  `BoundedSingleUseTransport` with no existing run record for actionable
  assessments and fails closed before creating a store or dispatching
  otherwise. A terminal `skip`/`needs_reporting` assessment runs the real
  Orchestrator with no model transport, no writer construction and no review
  inputs, returning a held no-draft refusal and no artifact. For drafting it
  writes the writer with `model=transport.pinned_model`, `providers=[]` and a
  no-translation guard, so no ambient provider resolution occurs. The real
  commissioned `Orchestrator` runs with an offline recording inner transport
  in one test and, in the gateway tests, with a mocked HTTP SSE gateway stream
  injected through `gateway_stream`; both return a draft held pending
  independent review only — not verified, quality-assessed or published.
  `update_existing` is drafted only for its resolved prior target (e.g. 16
  November), never as `new`; the result records the assessment/drafting
  verdicts, target, coverage disposition and existing post id, pinned route and
  gateway model, request, response, digest, bound source, rate approval, bounds,
  usage, cost and `reserved`/`settled` record events.

  When explicit `review_pin`, `required_points`, `extraction_transport` and
  `review_transport` are supplied for an actionable assessment, the same run
  also wires the real independent review: writer, extraction and review must
  be three separate unused `BoundedSingleUseTransport`s with distinct run
  records sharing one `ReplayAggregateBudget` whose preallocated stage ceilings
  are exactly `writer`, `extraction` and `review` (aggregate ceiling includes
  the writer). Pin structure/distinctness, exact route/wire-model binding,
  host-approved model family binding (an independent route → exact wire model →
  family `approved_model_metadata` input to both transport construction and the
  run, never derived from the pin), non-empty valid required
  points and checker route/model binding are checked before any writer call,
  store or work directory exists. Wrong namespaces, forged families (including
  two DeepSeek variants labelled as different families), transport-family
  metadata mismatch, missing family metadata and missing run-level metadata
  fail closed. Gateway-backed reviewed replay requires all three transports to
  be gateway-backed with approved metadata; non-gateway synthetic transports
  keep their existing tail-only binding. On success the held draft
  is copied, the retained sources are restored from the Store's exact
  excerpt rows, and `quality_report.build_quality_report` runs the real
  `claim_review.review_artifact` + `extraction.extract_artifact` boundaries
  through fresh-context bounded gateway adapters. The report is validated
  against current bindings, `review_input_digest` captured from the actual
  review request and a replay-captured `report_hash`; the held draft and
  publication-disabled state are verified unchanged after review. Failures
  (invalid extraction JSON, invalid citations, ambiguous review transport,
  etc.) leave the result held with a failed quality report and no retry or
  fallback route; no verification, judging, quality clearance or publish path
  runs. A no-draft outcome skips all three transports and records zero calls
  even when review inputs are supplied.
- **Independent review:** `claim_review.review_artifact` and
  `quality_report.build_quality_report` require injected
  `extraction_transport` and `review_transport` callables. On this checkout a
  replay-only adapter exists in `tests/dec7_replay.py`
  (`BoundedReviewRequestAdapter` / `build_bounded_extraction_adapter` /
  `build_bounded_claim_review_adapter`):
  - it validates the extraction or claim-review request shape before dispatch
    (extraction through `extraction._validate_request`), serializes only that
    exact provider-built request as canonical JSON into the user message,
    uses a stage-specific fresh system prompt, and builds one bounded
    `{system,user,payload:{temperature:0.0,max_tokens:<transport max_output_tokens>,response_format:
    {type:json_object}},model}` request per call; no writer prompt/claims,
    reporting analysis, original body, baseline or author notes enter the
    context, and extraction and review each get their own system prompt and
    single-use transport. Both system prompts state the exact response JSON
    keys with a short neutral skeleton. Extraction returns ordered segments
    with exact `classification`, `text` and `assertions`/`reason` keys only;
    code matches each segment text sequentially, allows only whitespace gaps,
    rejects aliases/extra keys (including `type`, `start`, `end`, `literal`
    and `kind`), and computes stored offsets. Review returns exact verdict,
    dimension, citation and copy-span keys; citations use `source_id`,
    `passage_id` and an exact `literal`, copy spans use `path` and `literal`,
    and calculation prose spans use only `literal`. Code locates each literal
    and computes stored offsets; nothing asks the model to count characters or
    return positions;
  - its transport must be bound to the explicit pin's checker model and family
    (`gateway_model(route, pin.checker.model) == pinned_model` exactly for a
    gateway route selected from the fixed OpenCode → CommandCode → OpenRouter
    chain, with the pin family matching the host-approved exact route/wire-model
    family metadata); it returns only `{raw: model message content,
    routing:{checker: pinned checker, finish:"complete"}}` after the bounded
    wrapper validated model, single stop choice, content and usage; no
    test/deterministic transport is substituted;
  - `build_bounded_gateway_transport` accepts an explicit `requested_model`
    for the checker pin (default `None` keeps the writer's static chain model),
    optional `approved_model_metadata` keyed by exact route and full wire model
    to a family (independent of the pin; missing/malformed/unknown entries are
    rejected before record/reservation), and optional shared
    `aggregate_budget`/`budget_stage`; rate-card approval is still required for
    the exact prefixed wire model before reservation, the request sends that
    prefixed wire model, the response model must equal the configured
    unprefixed logical model exactly (all four writer/extraction/review/
    coverage transports bind it from the supplied config stage model), and the
    resolved family is recorded with the transport/run record. Gateway-backed
    reviewed replay also requires the independent `approved_model_metadata`
    argument at run time and refuses transports whose `pinned_family` does not
    match it.
  - No production model transport prompt, API route, held-to-review service
    transition or real ledger exists; deterministic/test transports are
    forbidden. The only wired model review elsewhere is the legacy-path
    quotation judge `judge.judge_artifact` via `llm.chat`;
    `Orchestrator._run_commissioned` stops at `commission_review_required`
    (draft held pending independent review) and never calls
    `_verify_and_judge`. The static `llm.PROVIDERS` table only maps
    DeepSeek-family models on the three routes, so an explicit host-pinned
    distinct checker model/family and checked rate-card entry are an interface
    gap, not a real live route proof.
- **Research discovery / evidence provider** are not used by the commissioned
  replay path (`DeepSeekDiscovery`/`EvidenceClient` remain unused when real
  provider captures are supplied).

## Cost limits available

- **No enforced monetary cap.** `Policy.max_cost_usd` exists with default
  `0.75` (`src/editorial/models.py:248`) but nothing in `src/editorial` reads
  it; `docs/decisions.md:333` states per-call cost accounting is not enforced.
  The legacy provider `cost.costUsd` is only validated (`0..10000`) and pinned
  into the manifest, never compared with policy.
- **Enforced walls:** `policy.deadline_seconds` default `18000` per locale,
  multiplied by locales and floored at the worst-case LLM call wall time
  (`orchestrator.py:977-1000`); worker lease derived from it
  (`store.py:831-874`); per-provider timeout default `1800s`; worst-case
  `llm.call_wall_seconds` = `16221s` across 3 providers × 3 retries + backoff.
- **Token caps:** writer/judge/translator/discovery each request at most
  `24000` max_tokens; truncated retries double up to `65536`.
- **Replay-only budget enforcement:** the isolated replay uses
  `BoundedSingleUseTransport` with a host-supplied positive integer-unit
  ceiling and rate units, an input bound bound to the approved exact request
  digest or trusted pre-dispatch counter, conservative reservation in an
  exclusive run record, and post-response usage/actual-cost validation. When
  the replay runs writer + extraction + review, each stage gets its own
  single-use reservation/run record and its stage ceiling must already be
  preallocated into one `ReplayAggregateBudget` whose aggregate ceiling
  includes the writer; preallocation is exclusive, immutable and checked
  before dispatch. This is harness enforcement only; production service code
  still has no enforced monetary cap, so an external spend cap is required
  before any host supplies a live metered transport. No existing billing
  ledger/rate implementation was found in `src/editorial`, so the wrapper
  stays narrow in `tests/` with no new service wiring or customer flag, and
  no real rates or credentials are embedded.

## Proof

```bash
PYTHONPATH=src python3 -m pytest -q \
  tests/test_dec7_bounded_transport.py \
  tests/test_dec7_replay.py \
  tests/test_writer_model_transport.py \
  tests/test_llm_gateway.py
# 178 passed in 3.80s

PYTHONPATH=src python3 -m pytest -q
# 1050 passed in 36.54s

PYTHONPATH=src python3 -m tests.dec7_replay
# exit 2; status "blocked"; missing_inputs lists all 7 real inputs;
# blockers: disposable_scope_required,
#           independent_review_model_transport_missing,
#           max_cost_usd_not_enforced,
#           commissioning_provider_not_wired_in_service;
# outputs: article_generated=false, artifact_written=false, published=false,
#          adapter_calls=0, model_calls=0
```

The tests also prove:

- the opt-in `POST /v1/research-assessments` route is absent from
  `create_app` by default and returns `404` without a trusted context; DB post
  and artifact counts stay zero;
- the real adapter and HTTP route contract work in-process against the
  existing synthetic provider fixture, producing `new` /
  `new_topic_uncovered` without a writer, model or adapter call;
- the real commissioned `Orchestrator` completes with one bounded offline
  transport call, real prompts/defaults/parsing, a held artifact and zero
  receipts/publications; `llm.chat`/`llm.chain`/`resolve_providers`/gateway are
  denied and never reached; the run record contains `reserved` then `settled`
  events with exact actual cost and usage;
- before/after prompt proof through the real commissioned `Orchestrator` and
  offline capture: with distinct sentinels in a long counterevidence item whose
  negation is at the end, implications, unresolved questions and what-changed
  summary, the legacy inputs shape (no bounded analysis) omits every sentinel
  from the actual writer prompt; the current adapter path includes each
  mandatory sentinel and the long counterevidence in full exactly once inside
  the labelled `interpretation_only_not_facts` bounded JSON data block, omits a
  >500-character optional implication whole with `"truncated":true` (no
  ellipsis/slicing) and preserves contrary evidence/unknowns, does not promote
  any sentinel into manifest/provenance facts, and keeps the
  reference/body markers absent;
- aggregate mandatory overflow and a >500-character mandatory item hold before
  any writer call through the real `Orchestrator` with explicit reason
  `bounded_analysis_overflow` and analysis field refs; long optional/baseline
  items are omitted whole with truncation and never sliced; structurally valid
  overflow markers leave real terminal `skip` and `needs_reporting` decisions
  unchanged with zero writer calls; same-manifest different-companion analysis
  substitution is rejected via the companion digest binding (wholesale provider
  inputs replacement remains a documented provider-trust limitation);
- the commissioned replay also completes against a mocked gateway HTTP SSE
  stream (split arbitrary byte chunks, OpenAI delta events, exact model, usage
  and `[DONE]`): real OpenCode and CommandCode route selection, canonical
  injected URL and token headers (no `Authorization`, no ambient env, no global
  HTTP), prefixed gateway model, real Susi prompt/source/default payload,
  accented Spanish text preserved across split UTF-8 chunks, held draft, zero
  publication/receipts, and route/model/rate-approval/request-digest/
  reservation/settlement recorded. Injected availability chooses the first
  route in fixed OpenCode → CommandCode → OpenRouter order before any record;
  unknown-only availability (`deepseek`/none) fails closed with no record;
- the replay selector rejects non-canonical HTTP/userinfo/query/fragment/port/
  trailing-slash/extra-path URLs and direct provider or DeepSeek URLs with a
  generic error, no record and no HTTP; normal gateway paths keep their
  existing URL permissiveness and permissive choice handling;
- the replay builder rejects missing/mismatched route or prefixed wire-model
  rate-card entries and mismatched/malformed/bool rates before reservation or
  HTTP (generic error, no record); the approved route/wire model/rates are
  recorded with the one request;
- the replay mock captures the replay-only `stream_options: {"include_usage":
  true}` wire field; normal gateway requests (`llm.chat` and default
  `gateway_chat_completion`) still omit `stream_options`. The mocked replay SSE
  places a terminal `choices: []` usage trailer after `finish_reason=stop` and
  the resulting usage/actual units settle the record; streams with no usage
  trailer, a trailer without usage, or empty usage fail closed (`missing_usage`,
  `reserved`/`ambiguous` record, one HTTP attempt, no draft/fallback);
- replay SSE requires one choice with integer index `0`; multi-choice,
  non-zero-index and missing-index streams fail closed as `ambiguous` with one
  HTTP attempt and no fallback; injected-stream/normal gateway SSE decodes
  Spanish characters split at every byte boundary without corruption;
- gateway HTTP error bodies, URL, token and stream details do not leak into
  replay failures (generic error message, ambiguous record, one attempt);
- a partial gateway stream (charge ambiguous) is refused through the bounded
  wrapper with one HTTP attempt, a `reserved` then `ambiguous` record, no
  accepted draft and no fallback to the later available routes;
- a publish-enabled brief and `writer=fake` are refused; missing, boolean-only,
  already-used or already-recorded transports fail closed before dispatch
  (zero calls);
- adversarial wrapper tests reject invalid budget configs (including bools,
  floats, negative units, malformed/missing approval digests and reservation
  above ceiling), changed prompts/model/limits reusing another approved bound,
  invalid requests, transport failures, mismatched models, zero/two choices,
  missing/blank content, truncated `finish_reason`, missing/invalid/
  bound-exceeding usage, `total_tokens` mismatch, reuse, and restart; failures
  leave an `ambiguous` record and never retry;
- trusted-counter mode invokes the counter on the exact canonical immutable
  request before reservation/dispatch, rejects failing/invalid/over-ceiling
  counter results before any record or call, and records the bound source; a
  counter that mutates the caller's original request leaves validation,
  reservation, digest, dispatch and settlement on the pre-counter snapshot;
- the fixture reference metadata has no customer tenant; missing/invalid
  scope and the actual customer tenant or reference domain are refused, while
  a disposable scope succeeds; brief tenant/site/domain, lookup tenant/site,
  resolved context and Susi voice must all align with that scope;
- real commissioning paths mutate only trusted provider inputs to produce the
  actual packet verdicts: `skip` (`skip_coverage_current`) and
  `needs_reporting` (`unknown_coverage`) are valid no-draft outcomes without
  review inputs; preflight reports `no_draft` with no Store/writer constructed,
  and the real Orchestrator returns the matching terminal refusal with zero
  writer/model calls and no artifact;
- `update_existing` (`update_existing_fact_differs`) with a new-story brief is
  reported as `update_target_required`, fails closed before transport/store,
  and never drafts; with a matching 16 November prior coverage target it
  drafts a held update artifact (`existing_post_id` = prior target) while the
  Dec 7 reference URL/domain/slug/path and a test original-body marker stay
  absent from the prompt and Susi voice is preserved;
- the commissioned new-story prompt carries the Susi voice and contains no
  reference article URL/domain/slug/path, no prior draft, and none of a
  test-supplied original-body marker in reference metadata;
- a truncated completion through the real commissioned path is refused, leaves
  an `ambiguous` record, produces no accepted draft, and blocks restart;
- the replay-only independent review path runs against mocked gateway HTTP SSE
  only (three fresh two-message requests through the real chain, no live
  calls): writer `temperature=0.4`; extraction and review `temperature=0.0`,
  `max_tokens=<configured models.maxOutputTokens>` (`24000` in the legacy
  fixture, `96000` in the expanded config), `response_format=json_object`, exact prefixed checker
  model, no `Authorization` header, opencode session header, replay usage
  trailer. Extraction receives only the exact provider `extraction/1` request
  and review only the exact `claim-review/1` request (retained sources,
  assertions, explicit `required_points` and pin); writer prompt/claims, bounded
  research analysis, original-body marker, baseline marker and author/claim
  marker are absent from extraction/review contexts. Each of writer, extraction
  and review reserves and settles in its own exclusive record and each stage
  ceiling is preallocated into one aggregate ceiling that includes the writer;
  the quality report validates `facts_complete` with exact quote offsets/copy
  spans, current bindings and captured review input digest, and the held draft
  is unchanged and still publication-disabled;
- review failures stay held with no retry or fallback: malformed extraction
  JSON produces a failed report and never calls the review transport; a review
  citation whose literal is absent from the named passage fails the evidence
  binding; an ambiguous review gateway
  stream failure records `reserved` then `ambiguous`, uses one HTTP attempt,
  returns a failed report while leaving the held draft untouched, and refuses
  reuse/restart; invalid/same-family/same-model pins, empty/duplicate required
  points and a checker model/transport mismatch fail before any work directory,
  record or HTTP call;
- gateway-backed reviewed replay binds each exact selected route and full
  prefixed wire model to a trusted host-approved family metadata entry
  independent of the supplied pin and records `pinned_family` in the transport
  record: forged writer/checker families, two DeepSeek variants labelled as
  different families, wrong writer/checker namespaces, transport-family
  metadata mismatch, missing family metadata, missing exactly-keyed
  route/wire metadata and a run missing the independent metadata argument all
  fail before the writer call and leave no work dir, HTTP call or run record;
- aggregate budget tests reject bool/float/negative/zero ceilings, duplicate or
  missing stages, preallocation above the aggregate ceiling and invalid
  transport configs before any record/call; every stage record carries its
  budget stage, stage ceiling and aggregate ceiling;
- terminal `skip` and `needs_reporting` outcomes make zero writer, extraction
  or review requests even when review inputs/transports are supplied, leave no
  transport records and produce no artifact; preflight stays `blocked` with
  all synthetic inputs including valid `review_pin`/`required_points`, still
  reports missing real review transport/cost/wiring blockers and lists the
  production interface gaps;
- the provider adapter, publisher, sockets and DNS are never invoked.

## Remaining gaps and live blockers

- The seven real market-investigation inputs for this article are absent; no
  live fetch, service DB read or invented brief is used.
- No live gateway call was made: a host must still supply the real canonical
  Cloudflare account URL/token, route availability, stream dependency, approved
  route/wire-model rate card and integer rate units/ceiling, and pin the real
  request digest/counter. The real gateway's streaming response must honor
  `stream_options.include_usage=true`, emit the exact prefixed route model, a
  terminal `choices: []` trailer with positive `prompt_tokens`/
  `completion_tokens` usage and a single choice with integer index `0`;
  otherwise the bounded wrapper fails closed as ambiguous. Exact per-route
  response model naming, usage trailer presence/shape and choice index on live
  streams remain unverified, and no real rate-card values are embedded.
- No production model-backed extraction/claim-review transport, prompt or API
  route exists in this checkout; only the replay-only fresh-context bounded
  adapter in the harness is wired, against mocked SSE. Independent review in
  production remains blocked and the commissioned path still ends at
  `commission_review_required` (held); no live extraction/review call, quality
  clearance, verification or publication is claimed.
- Interface gaps reported rather than invented: the static
  `llm.PROVIDERS` chain maps only DeepSeek-family models on the fixed three
  routes, so a distinct checker model/family requires an explicit pin plus
  host route/model/family metadata and rate approval and is not a proven live
  route; no real
  gateway response model/usage proof or rate card exists; no production
  aggregate spend cap / ledger persistence exists; and no held-to-review or
  review-to-verification service transition is wired. The replay validates a
  captured report hash for isolation only, not a production write-side ledger.
- The seven real market-investigation inputs and the synthetic review inputs
  used by tests are distinct: tests use the existing synthetic contract fixture
  and mocked gateway SSE and never classify those fixtures as real market
  research or a real model review.
- No enforced monetary cap exists in production service code (`max_cost_usd`
  declarative only); the replay wrapper's ceiling is host-supplied harness
  enforcement. Production spend enforcement remains a gap, and no real rates
  are assumed or stored.
- Default service wiring still lacks a `CommissioningProvider` injection and
  does not mount `POST /v1/research-assessments`.
- The writer transport boundary is opt-in only; a host must explicitly supply
  a `BoundedSingleUseTransport` (or build it with
  `build_bounded_gateway_transport` and explicit injected dependencies) with a
  pinned route/model, an input bound bound to an approved exact request digest
  or trusted pre-dispatch counter, max output, validated integer rate units,
  positive approved ceiling and unique run-record path. No ambient credential
  lookup, direct key or fallback occurs.
