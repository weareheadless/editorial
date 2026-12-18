# Dec 7 publication-disabled replay reference metadata

This directory contains only the reference article metadata (public URL,
slug, domain, path and voice) and the publication-disabled policy for the
article:

`https://www.susimacdonald.com/post/quintana-roo-irregular-developments-playa-del-carmen-buyers`

It carries no customer tenant and no published article body. A rehearsal must
supply an explicit disposable execution scope (`--tenant`, `--site-id`,
`--domain`) that is not the reference customer tenant/domain; all captured
inputs (brief, trusted lookup and resolved context) must align with that
disposable scope, with the `susi` voice preserved. The reference Dec 7 article
target stays excluded; the real decision may be `skip`/`needs_reporting`
(valid no-draft without writer or review inputs) or `update_existing` only
against an independently supplied prior scoped target such as 16 November.

No real market investigation capture, brief, trusted lookup/clock, review pin
or required-points input is checked in here. The harness
(`tests/dec7_replay.py`) fails closed when they are missing and never
substitutes synthetic fixtures, a deterministic writer or a test review
transport for them.

A real input bundle is supplied at run time through `--inputs <directory>` (or
`DEC7_REPLAY_INPUTS`) and must contain the files named in
`article.json["required_inputs"]`. Placeholder fixtures in this directory are
not article inputs.
