# Research assessment HTTP wire contract (opt-in, offline)

This slice bridges Editorial's offline
`providers.research_commissioning.build_research_commissioning_input` adapter to
an authenticated HTTP route. It is **not registered by
`editorial.api.create_app`** and adds no scheduler, job, queue, credential,
model call, research call, database write, approval or publication path.

The opt-in factory is:

```python
from editorial.research_assessment_api import create_research_assessment_router
from editorial.research_assessment_resolver import create_platform_context_resolver

context_resolver = create_platform_context_resolver(
    lookup=platform_lookup,  # injected async (tenant, run_id) -> lookup JSON | None
    clock=trusted_clock,     # injected trusted () -> aware UTC datetime
)

app.include_router(
    create_research_assessment_router(
        context_resolver=context_resolver,
        clock=trusted_clock,
    )
)
```

The route is mounted explicitly by tests on a real `create_app(...)` app; it is
not part of the default service surface. Nothing is registered by default: the
host injects the async lookup service, or wires the opt-in HTTP lookup
transport described below. Editorial reads no Platform credentials from env and
keeps no second ledger.

## Request

`POST /v1/research-assessments` requires the existing Editorial `write` bearer
scope (and tenant assertion where the existing token requires one) and the
existing tenant naming rules. The request body is strict: unknown keys are
rejected so a caller cannot self-attest profile, scope, time, expected digest
or change intent.

```json
{
  "schemaVersion": "research-assessment/1",
  "tenantId": "t_api_fixture",
  "runId": "run_api_fixture_findings",
  "handoff": {
    "schemaVersion": "platform-market-intelligence-handoff/1",
    "legacyResponse": {"status": 200, "body": {}},
    "companionResponse": {"status": 200, "body": {}},
    "envelopeDigest": "sha256:..."
  }
}
```

- `tenantId` and `runId` are identifiers. The authenticated caller must be
  allowed to name `tenantId`; otherwise the route returns `403` before calling
  the resolver.
- `handoff` is the existing Platform
  `platform-market-intelligence-handoff/1` object, strictly shaped:
  `legacyResponse.status` is `200`; `companionResponse.status` is `200` or
  `404`; `envelopeDigest` is a `sha256:` string for `200` and `null` only for
  `404`; each response has exactly `status` and `body`.
- The handoff `envelopeDigest` is never trusted as the expected digest. It is
  compared with the resolver's trusted expected digest; a disagreement returns
  a safe assessment hold (`envelope_digest_mismatch`). Provider bodies are
  validated by the real adapter and never echoed in error or decision
  responses.

Malformed JSON, malformed/strict-schema violations and self-attested context
fields return `422` with only `{"error": "invalid_request", "refs": [...]}`.
Field-path refs contain no request values, bodies or secrets: only known static
request fields are emitted and any attacker-supplied extra key is replaced by
the generic `unknown` segment. Identifiers and digests are matched in full, so
trailing newlines are rejected.

## Trusted context resolver (`research-assessment-lookup/1`)

`create_platform_context_resolver(lookup=..., clock=...)` returns the async
resolver for `create_research_assessment_router`. It is opt-in and isolated:
nothing is registered by `create_app`, and the resolver itself adds no Platform
HTTP client, credential, network registration or second ledger. The injected
`lookup(tenant_id, run_id)` (a host service or the opt-in transport below) is
called only with the authenticated tenant and requested run id (after the
existing token tenant scoping). It returns either `None` or one strict
versioned JSON lookup response. All other identity and time values come from
that trusted response and the injected server clock; the request handoff/body
cannot supply them.

```json
{
  "schemaVersion": "research-assessment-lookup/1",
  "tenantId": "t_api_fixture",
  "runId": "run_api_fixture_findings_independent_provenance",
  "siteId": "s_api_fixture",
  "profile": {
    "id": "p_cinderport_desk",
    "revision": 4,
    "hash": "sha256:..."
  },
  "assignments": [
    {
      "assignmentId": "post_api_fixture_independent",
      "eligible": true,
      "purpose": "article",
      "question": "What changed ...?",
      "changeLed": true,
      "topicIdentity": "cinderport:inner-harbour-berthing-fees:2027",
      "companion": {
        "status": "present",
        "digest": "sha256:..."
      },
      "contextExpiry": "2027-04-06T10:00:00Z",
      "target": null,
      "manifestId": "",
      "coverage": {
        "snapshotId": "cov_cinderport_1",
        "revision": "cov_rev_1",
        "scope": {"tenantId": "t_api_fixture", "siteId": "s_api_fixture"},
        "complete": true,
        "observedAt": "2027-04-05T09:30:00Z",
        "expiresAt": "2027-04-06T09:30:00Z",
        "items": [
          {
            "canonicalId": "guide_cinderport_berthing_fees",
            "revision": "r3",
            "topicIdentity": "cinderport:inner-harbour-berthing-fees:2027",
            "facts": [
              {
                "key": "mkt_find:...",
                "value": "Cinderport's 2027 ...",
                "scope": "",
                "qualification": ""
              }
            ],
            "aliases": [],
            "locales": ["en"],
            "adapters": []
          }
        ]
      }
    }
  ]
}
```

Strict lookup contract:

- `schemaVersion` is exactly `research-assessment-lookup/1`; unknown keys are
  rejected at every level. `tenantId`/`runId` must equal the lookup arguments;
  `siteId` is a required immutable identifier. `profile` requires identifier
  `id`, positive integer `revision` and `sha256:` `hash`.
- `assignments` is a required list of strict assignment objects. Each requires
  `assignmentId`, boolean `eligible`, a valid deliverable `purpose`, exact
  nonblank `question`, boolean `changeLed`, `topicIdentity`, `companion`,
  aware-timestamp `contextExpiry`, and optional nullable `target`, optional
  `manifestId`, optional nullable `coverage`.
- Resolver selects exactly one assignment with `eligible: true`. Zero eligible
  assignments (or a `None` lookup result) returns `None` → `404`. Multiple
  eligible assignments for the same report, malformed response, identity
  mismatch or lookup outage raises a generic unavailable error → `503` without
  detail. It never chooses the latest or first assignment.
- `companion` is `{"status": "present", "digest": "sha256:..."}` or
  `{"status": "missing", "digest": null}`. Explicit missing digest is allowed
  only for status `missing`; any other combination is malformed `503`. The
  router/adapter still rejects a present companion handoff without a trusted
  digest (`missing_envelope_digest`) and a missing companion handoff stays
  `companion_missing`; neither can authorize a decision.
- `target`, when present, must be a non-null object with `canonicalId` and
  `revision` naming exactly one coverage item with the same topic identity and
  revision; invalid target pins are generic `503`. A null target leaves
  universal policy to resolve the topic target and reject ambiguity/conflict.
- `coverage` may be absent/null. When present it requires `snapshotId`,
  `revision`, `scope` matching the top-level tenant/site, boolean `complete`,
  aware `observedAt`/`expiresAt` with `observedAt < expiresAt`, and `items`
  with canonical id/revision/topic and fact key/value/scope/qualification.
  The injected server clock enforces `observedAt <= now < expiresAt` (start
  inclusive, expiry exclusive). Fresh complete coverage is passed as trusted;
  fresh incomplete coverage is passed with `complete: false`; stale, future or
  absent coverage is passed as absent coverage. Absent, stale or incomplete
  coverage cannot authorize `new`, `update_existing` or
  `skip_coverage_current`; universal policy returns `needs_reporting` /
  `unknown_coverage`. Malformed coverage or scope mismatch is generic `503`.
- For accepted fresh coverage, the resolver binds the returned context expiry
  to `min(assignment.contextExpiry, coverage.expiresAt)` and carries the
  optional coverage `observedAt` timestamp on the typed context. The endpoint
  rechecks with its own trusted server clock before assessment: a clock advance
  to or past coverage expiry yields `hold` / `context_expired`, and a clock
  regression before coverage `observedAt` yields `hold` /
  `coverage_not_yet_valid`. Neither race can authorize
  `new`/`update_existing`/`skip_coverage_current`. Stale-at-lookup coverage
  keeps the existing behavior: it is neutralized to absent coverage and returns
  `needs_reporting` / `unknown_coverage`. Wire request/response and lookup JSON
  shapes are unchanged.
- The resolver produces the existing `TrustedResearchAssessmentContext`; it
  does not add another context type or ledger and does not change universal
  commissioning policy.

The injected trusted server clock also supplies the assessment `as_of` used by
the router; the caller cannot send it. An invalid/naive clock or lookup failure
returns generic `503`.

## Opt-in Platform lookup transport

An isolated async transport can be injected as the resolver's `lookup`
callable when the host wants the editorial service to perform the Platform
lookup itself:

```python
from editorial.research_assessment_lookup_transport import (
    create_platform_lookup_transport,
)

lookup = create_platform_lookup_transport(
    origin="https://platform.example",  # fixed bare HTTPS origin
    token=platform_dedicated_token,     # dedicated bearer token
    timeout=5.0,                        # finite, 0 < timeout <= 30s
    transport=mock_transport,           # optional injected httpx async transport
)
resolver = create_platform_context_resolver(lookup=lookup, clock=trusted_clock)
```

The transport is opt-in only: nothing is registered by `create_app`, no env
vars, credentials or Platform settings are read, and no shared Platform code is
modified. It sends exactly one `POST https://platform.example/v1/research-assessment-lookups`
with JSON body `{"tenantId": ..., "runId": ...}` only and the dedicated
`Authorization: Bearer <token>` header. No other request fields are sent.

Transport contract:

- **Strict origin:** `origin` must be a bare `https://host[:port]` origin with
  no path other than `/`, query, fragment, userinfo, whitespace or backslash;
  any other value raises `ValueError` at construction without echoing a token.
- **Dedicated token:** token must be non-empty and contain no whitespace or
  control characters; it is used only in the bearer header, never logged or
  echoed in errors.
- **No redirects, no retries:** the async client has `follow_redirects=False`
  and makes exactly one request; any 3xx/non-200 status other than 404 raises
  generic unavailable (`503`).
- **Bounded timeout:** total request/stream time is bounded by `timeout`
  (default 5s, maximum 30s) through both the HTTP client timeout and an overall
  wait bound.
- **Streamed 1 MiB cap:** declared `Content-Length` above 1 MiB is rejected
  before reading; response bytes are streamed and rejected as soon as they
  exceed 1 MiB, closing the stream without buffering an unbounded body.
- **Strict JSON:** HTTP `200` must be strict UTF-8 JSON with a top-level object,
  no duplicate keys, no NaN/Infinity constants and no trailing garbage. HTTP
  `404` maps to `None` (resolver/endpoint `404` no-match). Malformed JSON, bad
  status, timeout, transport errors and oversized bodies all become generic
  `ResearchAssessmentContextUnavailable` with no response body, URL or token in
  the error; the router returns generic `503`.
- **Existing resolver still validates everything:** the transport returns only
  the parsed lookup object (or `None`); the real resolver performs all strict
  schema, immutable identity/scope, assignment eligibility, coverage freshness,
  target pin and clock checks described above. Transport success never bypasses
  resolver checks.

The wire request/response shapes of `POST /v1/research-assessments` and the
lookup JSON schema are unchanged. Tests use `httpx.MockTransport` with the real
resolver and mounted FastAPI endpoint; no live network call is made.

## Response

Success is `200` with a minimal versioned decision only:

```json
{
  "schemaVersion": "research-assessment-result/1",
  "tenantId": "t_api_fixture",
  "runId": "run_api_fixture_findings",
  "decision": "needs_reporting",
  "reason": "missing_reporting"
}
```

`decision` is one of the existing Editorial commissioning dispositions
(`new`, `update_existing`, `skip`, `needs_reporting`) for a consideration input
or terminal skip, or `hold` for an explicit editorial hold (`companion_missing`,
`needs_research`, `context_expired`, `coverage_not_yet_valid`,
`future_dated_evidence`, `envelope_digest_mismatch`, provider validation
failures, etc.). The route runs
the real `build_research_commissioning_input` and then the real existing
`reporting_packet.build_reporting_packet` decision; it never returns an
approval, publish instruction, artifact, evidence body or provider prose.

## Provider source trust and coverage outcomes

`tests/fixtures/research_api/findings_independent_provenance.json` is copied
byte-identically from the shared provider repository at commit
`37fc3582260de22c3dae330cb41be733604f1d5e` (`37fc358`, "Add independent-provenance
API fixture"), sha256
`0e5dcefc7e6edf4b2892128a4084904998a0f052b03b69db4d85f44efd4766ab`. Despite its
historical name, its two retained sources carry provider `sourceQuality:
"unverified"`, and the `research-run/1` contract supplies no independently
attested provenance root. URLs, source ids, publisher text and numeric search
authority tiers are not independent attestations.

The adapter therefore preserves actual trust: only provider `sourceQuality`
`official` or `primary` maps to a primary observation; missing, `unverified`,
`secondary`, `untrusted` and `search grounding` rows map to
`eligibility=ineligible`. No URL is promoted into an independent provenance
root, so two URLs alone can never satisfy `MIN_INDEPENDENT_ROOTS=2`; until the
provider contract supplies independently attested roots, external findings
hold truthfully through the real commissioning policy.

The HTTP test pins an independent synthetic trusted context for this run:
tenant `t_api_fixture`, site `s_api_fixture`, profile revision `4`, the
fixture's profile hash, `topic_identity`
`cinderport:inner-harbour-berthing-fees:2027`, expected companion digest
`sha256:6aede16e4613bb855c99fc374460c0ff14bb9f65724dbbede7454024e35f9490`,
and the same handoff envelope digest. The trusted coverage snapshot is synthetic
and supplied only by the resolver, never by the request:

| Trusted coverage snapshot | HTTP decision | Reason |
|---|---|---|
| Complete, verified empty (`complete=True`, no items) | `needs_reporting` | `missing_reporting` |
| Refreshed metadata, unchanged statement, prior legacy `mkt_find` assertion in the same validated target | `needs_reporting` | `missing_reporting` |
| Hypothetical same-key older-tariff fact (not a realistic prior snapshot) | `needs_reporting` | `missing_reporting` |
| Realistic prior snapshot: same topic, older tariff under a distinct prior content-derived fact key | `needs_reporting` | `missing_reporting` |
| Identical current statement under an unrelated arbitrary key only | `needs_reporting` | `missing_reporting` |
| Qualified/scoped prior legacy assertion, or ambiguous prior legacy assertions | `needs_reporting` | `missing_reporting` |
| Topic match with the accurate finding fact under the current finding key | `needs_reporting` | `missing_reporting` |
| Absent (`coverage=None`) | `needs_reporting` | `unknown_coverage` |
| Incomplete (`complete=False`) | `needs_reporting` | `unknown_coverage` |
| Scope-mismatched snapshot | `needs_reporting` | `scope_mismatch` |
| Multiple coverage items matching the topic without an explicit target | `needs_reporting` | `ambiguous_target` |

The comparison-key and target-revision assertions still exercise the adapter's
stable Editorial keys and preserve the synthetic prior revision exactly, while
the genuine decision remains a truthful provenance hold rather than acting on
unverified sources. Coverage action outcomes (`new`, `update_existing`, `skip`)
remain covered by direct `decide_commission` and reporting-packet tests with
trusted provenance records. The HTTP response remains minimal and does not
expose target details.

The fixture's bounded uncertainty and advice stay non-fact material:
`unresolvedQuestions` / `unresolved_questions` (the outer waiting-pontoon
coverage question), `counterevidence` (the unadopted £61 proposal) and
`businessImplications` (budget/confirm advice) remain separate adapter material
and are never promoted to manifest facts, provenance fact values, observations
or the HTTP response. The response remains the minimal decision object; the
test also asserts unchanged SQLite row counts, unchanged artifact files and no
network/research/writer/adapter calls.

## Provider evidence attachment and expanded reconstructed corpus

Provider commit `0a7a7d7` adds a separate offline
`evidence-provenance-attachment/1` document plus optional
`evidence-attestation-set/1`. Editorial consumes that output through
`editorial.providers.provider_evidence` without changing provider code, making a
live call, reading a credential or changing `decide_commission`.

Every input is untrusted until independently pinned:

- the attachment's **canonical JSON** SHA-256 digest; and
- the supplied corpus manifest's raw file SHA-256; and
- whenever the attachment carries an attestation set, the attestation set's
  **canonical JSON** SHA-256 digest.

Trust is never inferred from a URL, source id, publisher, `sourceQuality`,
provider claim prose or a self-declared authority. The Python verifier parses
both documents with strict schemas, recomputes the legacy/companion research
digests and paired-result digest from the actual pair, rebuilds every claim from
the companion findings and `readSources`/legacy retained excerpts, requires the
rebuilt attachment to equal the supplied canonical document exactly, and
verifies every quote against the exact verified corpus full document: URL,
URL-derived source id, full-document `contentHash`, code-point span bounds,
quote digest and quoted substring. An attestation is applied only when its
`pairedResultDigest`, `claimId`, `statementDigest`, `sourceId`, URL,
`contentHash`, `quoteDigest`, `start` and `end` all match one rebuilt quote
exactly; multiple attestations for one scope or one claim/source binding fail
closed.

Authority mapping is deliberately narrow. Only an attested quote whose action
is exactly `controlling_authority` for the exact verified claim/statement/quote
produces `Authority(scope=attestorId, identity=attestationId)` on that finding's
required fact and on that exact quote's provenance record. Other quotes of the
same fact remain `ineligible` without authority; other actions (including
`direct_statement`, `official_record`, `primary_record`,
`independent_confirmation` and `counter_evidence`) and every `unknown` authority
remain held with no bypass, cross-claim or cross-URL inference. Distinct
controlling authorities for one fact fail closed. The real
`build_reporting_packet` / `decide_commission` path is unchanged: with a
verified exact authority it produces the ordinary `new`, `skip` or
`update_existing` decision; with unknown/unsupported authority it truthfully
reports a provenance/reporting hold.

Adapter call shape (all optional; supplying any evidence argument without the
required attachment/pin/corpus holds closed):

```python
corpus = load_provider_evidence_corpus(
    corpus_dir,
    expected_manifest_sha256=raw_manifest_sha256,
    reconstructed_documents_path=...,          # expanded mode only
    expected_reconstructed_documents_sha256=..., # expanded mode only
    allow_reconstructed_public_documents=False,  # strict default
)
result = build_research_commissioning_input(
    legacy_response,
    companion_response,
    ...,
    evidence_attachment=attachment,
    expected_evidence_attachment_digest=canonical_attachment_digest,
    evidence_attestations=attestations,  # when present
    expected_evidence_attestations_digest=canonical_attestation_set_digest,
    evidence_corpus=corpus,
)
```

Fail-closed reasons include `missing_evidence_attachment`,
`missing_evidence_attachment_digest`, `attachment_digest_mismatch`,
`missing_evidence_corpus`, `missing_attestation_digest`,
`attestation_pin_mismatch`, `attachment_invalid`, `attestation_invalid`,
`paired_result_invalid`, `attachment_mismatch`, `source_mismatch`,
`span_mismatch`, `attestation_scope_mismatch`, `attestation_ambiguous`,
`ambiguous_controlling_authority`, `corpus_manifest_mismatch`,
`reconstructed_mode_required`, `reconstructed_documents_pin_mismatch` and
`reconstructed_documents_invalid`. A changed statement, quote, span, pair,
attestation or corpus document therefore holds with no inputs and no
fabricated trust.

### Provider finding support judgments

`market-intelligence/1` findings may optionally carry `support`: one or more
entries per finding `sourceRef` (every `sourceRef` has at least one entry, every
support `ref` is in `sourceRefs`, at most 20 entries per finding, and an exact
duplicate `(ref, quote)` entry is rejected). Each entry has `ref`, `sourceId`,
`url`, `contentHash`, `quote`, `quoteDigest`, `start`, `end`, `origin`
(`issuer`, `original_reporting` or `republication` role is carried by `role`).
Multiple entries for one ref may carry different quotes, origins and roles (one
document can quote an official in one passage and report its own findings in
another); they must share the same `sourceId`/`url`/`contentHash` source
binding. The provider computes each quote span in Unicode code points in the
full retained read document and the support-aware `findingId` includes all
support rows. `build_research_commissioning_input` verifies the strict object
shape, `quoteDigest == sha256(quote)`, ordered offsets equal to the quote
length, and `sourceId`/`url`/`contentHash` against the companion read source
binding; the same identity and digest checks apply to every entry. The
companion excerpt is only a bounded selection of the full document, so the
adapter additionally checks that the excerpt slice equals `quote` only when
the declared span lies wholly inside the retained excerpt; a quote outside
that excerpt is accepted. Integrity failures (shape, duplicate `(ref, quote)`,
digest, identity, span, refs not in `sourceRefs` or a `sourceRef` without
support) hold closed with `support_invalid` or `support_binding_mismatch` and
no inputs for the whole run. Finding-level semantic support problems exclude
that finding with a recorded issue instead of holding the run.

For every supported finding all of its support quotes reach the
writer/reviewer passage whole: the retained excerpt is kept unchanged, support
quotes outside the excerpt are appended to it while the combined passage stays
within 12,000 code points (the stored excerpt contract remains 2,000 code
points), and support quotes that do not fit become bounded support-only
passages carrying the same provenance record. No excerpt or support quote is
trimmed; a passage or support quote beyond the bound holds closed with
`passage_overflow`, and a manifest exceeding the 500-entry or 240,000-code-point
total bound holds closed with `passages_total_overflow`.

When support is present, provider judgments replace the legacy source-quality
path for that material. Eligibility is per support item: `issuer`,
`original_reporting` and `republication` entries with a non-empty origin are
eligible; a `republication` entry without a non-empty origin is not eligible.
Only `issuer` entries produce
`Authority(scope=<normalized issuer origin>, identity=<findingId>)` as
controlling authority for that one finding only. Absent support keeps the
previous legacy `sourceQuality`/pinned-attestation mapping and behavior, and
existing attestation tests remain unchanged.

Independence groups origins per finding by shared refs/sources: origins that
co-occur in the same ref (or retained source) merge into one root group, and
groups transitively linked through shared refs/sources merge too; root count is
the number of groups among the finding's eligible refs, so one document can
never yield two roots. A single-origin root is
`research_origin:<runId>:<origin>` (origin case-folded and
whitespace-collapsed); a merged group is
`research_origin:<runId>:<origin1>+<origin2>...` with normalized origins
sorted. A merged group still counts as one root. Multiple issuer origins in
one finding or a pinned/support authority conflict is a finding-level semantic
problem: that finding is excluded as `ambiguous_controlling_authority` while
the rest of the report proceeds.

A finding is kept plainly stated when it has two or more independent eligible
provenance roots or an issuer controlling authority, and proceeds through the
genuine `build_reporting_packet` / `decide_commission` decision. An external
fact whose only eligible support has fewer than two independent roots (for
example one `original_reporting` root or `republication` support naming a
non-empty origin) is kept as `attribution_required` instead of excluded. Its
attribution text carries the support publisher and origin label (for example
`Other Register (origin: cinderport HARBOUR authority)`), and the required
fact/point carries `attribution_required: true` and that attribution text
through commissioning, required-point derivation, writer prompt and
independent review input. The writer prompt instructs that such facts may
only be stated with in-text attribution naming who reported them and whom
they cited, never as the writer's own assertion. Independent review treats a
`present` attribution-required point whose finished copy lacks in-text
attribution as a `missing_attribution` failure; reviewer instructions also
return omitted/contradicted for unattributed attribution-required claims.

A finding with no eligible support (no support entry in a support-bearing
story, or only an ineligible republication), incorrect pinned authority, or
an attribution-ineligible evidence item remains excluded; stale reporting,
fact scope mismatch and contradictory reporting remain policy failures even
for attribution-required facts. Exclusions are recorded as
`{"finding_id": ..., "issue": ...}` and flow through the adapter material,
document-set report, assessment, commissioning summary and provider result.
Excluded findings contribute no required facts, passages, provenance records,
required points or writer/analysis material. With zero supported findings the
adapter still builds evidence-bound inputs (empty passages/records) and the
genuine policy returns terminal `needs_reporting` (`missing_required_facts`
when coverage is complete; the harness's incomplete coverage snapshot holds at
`unknown_coverage`) with the recorded exclusion reasons. Thresholds and
`MIN_INDEPENDENT_ROOTS = 2` are unchanged; only an explicit
`attribution_required` required fact may satisfy the evidence policy with one
root. The offline constructed fixture and coverage are in
`tests/fixtures/research_api/support_paired.json` and
`tests/test_finding_support.py`.

### Disclosed unresolved conflicts with findings

Provider `findings` outcomes may carry non-empty `report.unresolvedConflicts`
(disclosed disagreements between sources, for example two accounts of who
ordered an action). The adapter accepts that capture shape and carries every
conflict into `ResearchMaterial.unresolved_conflicts` and the bounded
`ReportingPacketInputs.analysis.unresolved_conflicts` as mandatory analysis.
Each conflict must fit whole within the existing 6-item, 500-character and
2400-total bounds; overflow produces the existing `overflow_fields` marker and
`commission_writer_brief` holds drafting with `bounded_analysis_overflow`
rather than partially rendering or dropping a conflict. When conflicts are
present, the writer prompt includes the whole conflict text plus an instruction
to present the competing accounts and not resolve them. Per-fact
`contradictory_reporting` in `decide_commission` is unchanged, and
`no_material_change` outcomes with unresolved conflicts remain invalid
(`outcome_invalid`, `report.unresolvedConflicts`).

### Explicitly pinned reconstructed public documents

Strict historical replay remains the default and never changes eligibility of
unknown-revision documents. Expanded comparison requires both:

1. `reconstructedPublicDocuments.path` pointing to an
   `reconstructed-public-documents/1` file whose raw bytes match an independent
   `expectedSha256`; and
2. the compiled `manifest.json` pin and cutoff matching that same strict
   manifest.

The reconstructed file must explicitly reference the strict manifest and its
eligible/excluded ids, and every extra document must:

- be in the strict manifest as excluded for unknown/ambiguous modification
  time, never already strictly eligible, and preserve `modified_at_utc: null`
  and `modified_time_status: "unknown"`;
- have an actual recorded publication timestamp before the trusted cutoff with
  source evidence and matching strict metadata/temporal classification;
- have verified raw saved bytes, extracted body bytes/chars/paragraphs, body
  hash, metadata pin and headers/retrieval values including HTTP `200` and the
  actual retrieval timestamp;
- keep `revision.status == "unknown"`, `modifiedAtUtc == null` and an explicit
  unknown revision label, and assert `authority: null`; and
- stay absent from strict historical mode.

Only after all checks pass is the extra document merged into expanded
comparison/binding/evidence corpus (`comparison_mode:
"expanded_reconstructed_public_documents"`). The preflight report keeps
`strict_usable_ids`, `strict_excluded_ids`, `reconstructed_document_ids`,
truthful counts/notes, `site_history_complete: false`,
`corpus_exhaustive: false` and the unknown revision label. The provider evidence
loader supports the same opt-in only when `allow_reconstructed_public_documents`
plus both reconstructed path and pin are supplied; strict mode fails closed if
the reconstructed arguments are passed without explicit opt-in.

### Document-set comparison preflight configuration

`tests/document_set_comparison.py` accepts two optional config blocks,
resolved relative to the config file:

```json
{
  "corpus": {
    "expectedManifestSha256": "<raw manifest.json SHA-256>",
    "cutoffUtc": "..."
  },
  "reconstructedPublicDocuments": {
    "path": "expanded-evidence/corpus/reconstructed-public-documents.json",
    "expectedSha256": "<raw reconstructed file SHA-256>"
  },
  "providerEvidence": {
    "attachmentPath": "evidence-provenance.json",
    "expectedAttachmentSha256": "<canonical attachment digest>",
    "attestationsPath": "attestations.json",
    "expectedAttestationsSha256": "<canonical attestation set digest>"
  }
}
```

`attestationsPath` and `expectedAttestationsSha256` must be supplied together.
`expectedAttachmentSha256` and `expectedAttestationsSha256` are the provider's
**canonical document digests** (with or without `sha256:`), while
`corpus.expectedManifestSha256` is the raw manifest file hash and the
reconstructed pin is the raw reconstructed file hash. The offline invocation is:

```bash
PYTHONPATH=src:. python3 tests/document_set_comparison.py \
  --config <config.json> --corpus <corpus-dir> \
  --prior-document <prior.html> --paired <paired.json>
```

The report records verified provider evidence counts/digests/mode,
reconstructed-document proofs or truthful failure codes, corpus limitations,
capture/corpus binding and the unchanged real
`decide_commission` assessment; it makes no model or network call. Fixtures
under `tests/fixtures/provider_evidence/` are actual outputs of the provider's
TypeScript `attach-evidence-provenance.ts` CLI at `0a7a7d7`; see that
directory's `README.md` for exact inputs, pins and regeneration constraints.
Python tests re-verify them without invoking provider code. Focused offline
check:

```bash
PYTHONPATH=src:. pytest -q tests/test_provider_evidence.py \
  tests/test_document_set_comparison.py tests/test_research_commissioning.py
```

## Stable Editorial comparison keys and legacy coverage equivalence

The provider `findingId` (`mkt_find:<24hex>`) hashes the statement together
with `whatChanged`, audience segments, confidence and source ids. A source or
metadata refresh can therefore change the provider id while the statement is
unchanged, which previously looked like a missing fact and recommended a
rewrite. The isolated adapter now chooses a fact-comparison key per finding:

1. **Aligned legacy key.** If the validated coverage target contains the exact
   current provider `findingId`, that legacy key is used for comparison,
   preserving existing same-key behaviour (`skip_coverage_current` when the
   value matches, `update_existing_fact_differs` when the old value differs).
2. **Conservative prior legacy equivalence.** Otherwise, if the same validated
   coverage target contains exactly one legacy `mkt_find:<24hex>` assertion
   with the identical exact statement, empty scope and empty qualification, its
   key is selected. This lets a refreshed run with the same statement skip
   against a prior snapshot keyed by the earlier provider id.
3. **Stable Editorial key.** Otherwise the adapter uses
   `editorial_comparison_key(...)`:
   `editorial_fact:v1:` plus the sha256 of canonical JSON containing the key
   version, validated tenant, site, canonical topic identity and exact UTF-8
   statement. There is no normalization, case folding, whitespace collapsing or
   fuzzy matching.

Original provider finding ids remain on `ResearchMaterial.findings[].finding_id`,
`ResearchFinding.legacy_finding_id` and `ResearchProvenance.finding_ids`; the
comparison key is used only for the commissioning request's required facts and
bound provenance fact records. Target resolution mirrors the universal policy's
validated scope/topic/explicit-target rules. Absent, incomplete, out-of-scope,
snapshot-mismatched, cross-topic, explicitly invalid or ambiguous coverage
falls back to the stable key and remains fail-closed. Coverage snapshots and
their items/facts are only read, never mutated or rewritten; ownership,
conflict, independence and cross-topic policy checks are unchanged. Unrelated
arbitrary keys never participate in legacy equivalence, and qualified, scoped
or ambiguous prior legacy assertions produce no false skip.

Current policy gaps observed and deliberately not changed in this slice:

- Absent or incomplete coverage is a terminal policy `needs_reporting` decision
  (`unknown_coverage`) returned with HTTP `200`, not the route's explicit
  `hold` decision. The opt-in lookup resolver neutralizes stale/future coverage
  to absent coverage for the same fail-closed result, while malformed lookup
  coverage or scope mismatch is generic `503`. A caller that needs to
  distinguish coverage unavailable/untrustworthy from other editorial holds
  must inspect `decision` and `reason`; no policy change is made here.
- The universal commission policy still compares opaque fact keys and exact
  canonical fact values; it has no semantic statement matching or
  deduplication. The adapter-only stable key and conservative prior-legacy
  equivalence address refreshed metadata without changing that universal policy.
  The hypothetical same-key older-tariff row remains a policy-only exercise to
  reach `update_existing_fact_differs`; a realistic prior snapshot with a
  distinct prior key yields `update_existing` / `update_existing_missing_facts`
  and preserves the matched target revision. An identical current statement
  under an unrelated arbitrary key alone still yields `update_existing` /
  `update_existing_missing_facts`, not `skip_coverage_current`.

## Status codes

| Status | Meaning |
|---|---|
| `200` | Pure assessment decision, including editorial holds, skips and needs-reporting. |
| `401` | Missing or unknown bearer token (existing API auth). |
| `403` | Missing `write` scope, token scoped to another tenant, or resolver scope mismatch. |
| `404` | No trusted assessment context for this authenticated tenant + run (lookup returned `None` or no eligible assignment). |
| `422` | Malformed JSON or strict request/handoff schema violation; no request body echoed. |
| `503` | Injected resolver/lookup malformed, ambiguous, identity-mismatched, transport-malformed/timed-out or unavailable, or trusted clock unavailable; generic error only. |

## Purity

The route reads no post/job, writes no post/job/event/artifact/source row,
enqueues no work, calls no writer, model, research provider or destination,
approves nothing and publishes nothing. Tests assert unchanged SQLite row
counts and artifact directories, socket denial and zero writer/research calls.
