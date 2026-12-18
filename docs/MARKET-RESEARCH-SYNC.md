# Editorial architecture sync — 2026-12-17

[Shared architecture handoff and branch map](https://github.com/weareheadless/evidence-provider/blob/feat/editorial-quality/docs/ARCHITECTURE-SYNC.md). Review the local quality slice from `0054100`. This is a feature branch, not a deployment.

Editorial consumes shared market intelligence through service APIs. It compares findings with existing coverage, chooses whether to update, write, skip or request more reporting, and owns customer-facing copy and localisation. It does not own market discovery. A skip does not suppress an alert or invalidate a finding. Platform owns approval and delivery.

Offline work includes retained excerpts, commissioning, typed held drafts, reader-visible surface inventory, claim review and factual reports. See `tests/test_commissioning_orchestrator.py`, `tests/test_fee_replay.py` and `tests/test_quality_report.py`. Synthetic cases demonstrate held updates and zero writer calls for accurate coverage or missing primary evidence. They do not establish model quality or publication clearance.

The rich market view is not yet connected to commissioning. Preserve originating run, finding, revision and citations. Missing evidence must stay explicit. Durable factual-ledger work remains local and outside this branch snapshot pending review. Parent-linked localisation, independent editorial acceptance and scheduled delivery still need proof. Keep the existing [service contract](contract.md) and [decisions](decisions.md) in view.
