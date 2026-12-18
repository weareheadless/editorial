# Research assessment HTTP wire contract (opt-in, offline)

This slice bridges Editorial's offline
`providers.research_commissioning.build_research_commissioning_input` adapter to
an authenticated HTTP route. It is **not registered by
`editorial.api.create_app`** and adds no scheduler, job, queue, credential,
model call, research call, database write, approval or publication path.

The opt-in factory is:

```python
from editorial.research_assessment_api import (
    TrustedResearchAssessmentContext,
    create_research_assessment_router,
)

app.include_router(
    create_research_assessment_router(
        context_resolver=resolve_trusted_context,  # (tenant, run_id) -> context | None
        clock=trusted_clock,                       # () -> aware UTC datetime
    )
)
```

The route is mounted explicitly by tests on a real `create_app(...)` app; it is
not part of the default service surface.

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

## Trusted context resolver (unresolved production adapter)

No production context store, lookup implementation, platform client or
credential is added by this slice. The host must inject a trusted resolver
keyed on the authenticated `(tenantId, runId)` returning a
`TrustedResearchAssessmentContext` or `None`:

```python
@dataclass(frozen=True)
class TrustedResearchAssessmentContext:
    expected_companion_digest: str | None
    scope: Scope                         # tenant must equal authenticated tenant; site required
    profile_id: str
    profile_revision: int
    profile_hash: str
    context_expiry: datetime
    change_led: bool
    assignment_id: str
    purpose: str
    topic_identity: str
    coverage: CoverageSnapshot | None = None
    coverage_snapshot_id: str = ""
    expected_question: str | None = None
    explicit_target_canonical_id: str = ""
    explicit_target_revision: str = ""
    manifest_id: str = ""
```

`None` returns `404` (`assessment context not found`); a resolver exception
returns generic `503` (`assessment context unavailable`). A resolver scope
tenant mismatch returns `403` (`assessment scope mismatch`). A resolver context
whose `change_led` is not a real `bool` (for example the string `"false"`) is
also rejected with generic `503` before assessment. The resolver is
unresolved on purpose: deciding where trusted Platform-validated envelope
digests, profile, expiry, assignment and coverage live and how they are
authenticated is the next integration decision.

The injected trusted server clock supplies the assessment `as_of`; the caller
cannot send it. An invalid/naive clock returns generic `503`.

## Response

Success is `200` with a minimal versioned decision only:

```json
{
  "schemaVersion": "research-assessment-result/1",
  "tenantId": "t_api_fixture",
  "runId": "run_api_fixture_findings",
  "decision": "needs_reporting",
  "reason": "insufficient_independent_provenance"
}
```

`decision` is one of the existing Editorial commissioning dispositions
(`new`, `update_existing`, `skip`, `needs_reporting`) for a consideration input
or terminal skip, or `hold` for an explicit editorial hold (`companion_missing`,
`needs_research`, `context_expired`, `future_dated_evidence`,
`envelope_digest_mismatch`, provider validation failures, etc.). The route runs
the real `build_research_commissioning_input` and then the real existing
`reporting_packet.build_reporting_packet` decision; it never returns an
approval, publish instruction, artifact, evidence body or provider prose.

## Independent-provenance fixture and coverage outcomes

`tests/fixtures/research_api/findings_independent_provenance.json` is copied
byte-identically from the shared provider repository at commit
`37fc3582260de22c3dae330cb41be733604f1d5e` (`37fc358`, "Add independent-provenance
API fixture"), sha256
`0e5dcefc7e6edf4b2892128a4084904998a0f052b03b69db4d85f44efd4766ab`. Its two
retained primary sources have distinct URLs/provenance roots, so the existing
commissioning policy can reach actionable outcomes instead of the single-source
`needs_reporting` / `insufficient_independent_provenance` result.

The HTTP test pins an independent synthetic trusted context for this run:
tenant `t_api_fixture`, site `s_api_fixture`, profile revision `4`, the
fixture's profile hash, `topic_identity`
`cinderport:inner-harbour-berthing-fees:2027`, expected companion digest
`sha256:6aede16e4613bb855c99fc374460c0ff14bb9f65724dbbede7454024e35f9490`,
and the same handoff envelope digest. The trusted coverage snapshot is synthetic
and supplied only by the resolver, never by the request:

| Trusted coverage snapshot | HTTP decision | Reason |
|---|---|---|
| Complete, verified empty (`complete=True`, no items) | `new` | `new_topic_uncovered` |
| Refreshed metadata, unchanged statement, prior legacy `mkt_find` assertion in the same validated target | `skip` | `skip_coverage_current` |
| Hypothetical same-key older-tariff fact (not a realistic prior snapshot) | `update_existing` | `update_existing_fact_differs` |
| Realistic prior snapshot: same topic, older tariff under a distinct prior content-derived fact key | `update_existing` | `update_existing_missing_facts` |
| Identical current statement under an unrelated arbitrary key only | `update_existing` | `update_existing_missing_facts` |
| Qualified/scoped prior legacy assertion, or ambiguous prior legacy assertions | `update_existing` | `update_existing_missing_facts` |
| Topic match with the accurate finding fact under the current finding key | `skip` | `skip_coverage_current` |
| Absent (`coverage=None`) | `needs_reporting` | `unknown_coverage` |
| Incomplete (`complete=False`) | `needs_reporting` | `unknown_coverage` |
| Scope-mismatched snapshot | `needs_reporting` | `scope_mismatch` |
| Multiple coverage items matching the topic without an explicit target | `needs_reporting` | `ambiguous_target` |

For the realistic prior-snapshot and unrelated-key cases, the test also checks
the underlying commissioning decision target directly: `target.canonical_id`
is the matched coverage item and `target.revision` is preserved exactly (the
synthetic prior revision is not replaced with a guessed or current revision).
The HTTP response remains minimal and does not expose target details.

The fixture's bounded uncertainty and advice stay non-fact material:
`unresolvedQuestions` / `unresolved_questions` (the outer waiting-pontoon
coverage question), `counterevidence` (the unadopted £61 proposal) and
`businessImplications` (budget/confirm advice) remain separate adapter material
and are never promoted to manifest facts, provenance fact values, observations
or the HTTP response. The response remains the minimal decision object; the
test also asserts unchanged SQLite row counts, unchanged artifact files and no
network/research/writer/adapter calls.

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

- Absent, incomplete or scope-mismatched coverage is a terminal policy
  `needs_reporting` decision (`unknown_coverage`, `scope_mismatch`) returned with
  HTTP `200`, not the route's explicit `hold` decision. A caller that needs to
  distinguish "coverage unavailable/untrustworthy" from other editorial holds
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
| `404` | No trusted assessment context for this authenticated tenant + run. |
| `422` | Malformed JSON or strict request/handoff schema violation; no request body echoed. |
| `503` | Injected resolver or trusted clock unavailable; generic error only. |

## Purity

The route reads no post/job, writes no post/job/event/artifact/source row,
enqueues no work, calls no writer, model, research provider or destination,
approves nothing and publishes nothing. Tests assert unchanged SQLite row
counts and artifact directories, socket denial and zero writer/research calls.
