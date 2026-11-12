# Agent notes

Read `docs/contract.md` and `docs/decisions.md` before changing behaviour.

Invariants:

- An adapter writes and reports; it never decides whether approval was required.
- A claim is supported only by a quote that appears literally in a source read
  in the same run. Do not add a model-graded shortcut around this.
- `held` is an editorial outcome, not an error. Do not turn it into an automatic
  retry.
- Publication refers to a content hash. A destination that stores a different
  revision is an error, not a warning.
- Voice is data in `voices/`. Do not add per-tenant code paths.
- The candidate feed is the only coupling to a demand system. Keep it behind
  `CandidateSource`.

Run `pytest` before committing. Prefer adding a provider or adapter over
branching the pipeline.
