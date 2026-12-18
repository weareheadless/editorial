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
