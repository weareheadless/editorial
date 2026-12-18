# Provider research API captures (verbatim test data)

Copied unchanged from the shared evidence-provider repository at commit
`0708936201815fce64898565eff7425b30e179c5` (`0708936`,
"Add synthetic research API response contract fixtures"):

- source directory in that tree: `fixtures/research-api/`
- files: `findings.json`, `missing_companion.json`, `needs_research.json`,
  `no_material_change.json`

Each file is a synthetic `research-api-fixture/1` capture of authenticated
legacy (`research-run/1`) and optional companion (`market-intelligence/1` or
`error/1` 404) GET responses. They contain only synthetic `.example` URLs,
synthetic ids and response bodies: no credentials, auth headers or bucket keys.
They are test data only; no network or live provider call is made.
