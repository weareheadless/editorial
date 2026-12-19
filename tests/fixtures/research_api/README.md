# Provider research API captures (verbatim test data)

Copied unchanged from the shared evidence-provider repository at commit
`0708936201815fce64898565eff7425b30e179c5` (`0708936`,
"Add synthetic research API response contract fixtures"):

- source directory in that tree: `fixtures/research-api/`
- files: `findings.json`, `missing_companion.json`, `needs_research.json`,
  `no_material_change.json`

`findings_independent_provenance.json` was added byte-identically from the same
repository at commit `37fc3582260de22c3dae330cb41be733604f1d5e` (`37fc358`,
"Add independent-provenance API fixture"), same source directory
`fixtures/research-api/`. It is the two-publisher synthetic findings case used
to exercise actionable commissioning outcomes instead of single-source
`needs_reporting`.

Each file is a synthetic `research-api-fixture/1` capture of authenticated
legacy (`research-run/1`) and optional companion (`market-intelligence/1` or
`error/1` 404) GET responses. They contain only synthetic `.example` URLs,
synthetic ids and response bodies: no credentials, auth headers or bucket keys.
They are test data only; no network or live provider call is made.

`search_demand_available.json`, `search_demand_unavailable.json` and
`search_demand_absent.json` are locally constructed synthetic companions in
the optional `searchDemand` shape of `market-intelligence/1` (available with two
opportunities, unavailable with `reason: "unauthorized"`, and absent). They
contain synthetic `.example` URLs, ids and data only and drive offline tests
proving optional search demand is parsed, matched and recorded as audience
context without becoming evidence or blocking commissioning.

`support_paired.json` is a locally constructed synthetic capture (not copied
from the provider repository) in the exact optional `support` shape of
`market-intelligence/1`: each finding has the provider support fields
(`ref`, `sourceId`, `url`, `contentHash`, `quote`, `quoteDigest`, `start`,
`end`, `origin`, `role`) and support-aware finding ids. Provider support may
carry several entries with distinct quotes for one `ref`, including different
origins and roles; every `sourceRef` has at least one entry and exact
duplicate `(ref, quote)` entries are rejected. Tests mutate this fixture to
exercise multi-quote support, origin grouping, exclusion and attribution
paths. It contains synthetic `.example` URLs and exercise data
only: no credentials, auth headers, bucket keys or live call bodies.
