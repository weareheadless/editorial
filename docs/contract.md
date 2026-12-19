# Contract

Everything a caller needs is in the brief; everything the service did is in the
post. No caller reads the database and no adapter decides editorial policy.

## Brief

| Field | Meaning | Guarantee |
|---|---|---|
| `tenant` | Billing and scope owner. | The service refuses a token scoped to another tenant. A host connection may name tenants it serves (`tenants`), which is a separate grant from publish or approve: naming a tenant never conveys either. |
| `destination` | `adapter`, `site_id`, `domain`, adapter `config`. | The adapter is chosen before work starts; unavailable adapters fail fast. |
| `mode` | `brief` or `pick`. | `pick` takes the top candidate for the tenant and records which one. |
| `format` | `article`, `page_update`, `metadata`, `social`. | `page_update` requires an existing target or a close coverage match. |
| `deliverable` | `article`, `guide`, `translation`, `newsletter_edition`, `social_copy`, `site_copy`, `collection_entry`. | Empty means "implied by `format`", so older callers keep their meaning. A `translation` must name `parent_artifact_hash` and exactly one locale: the relationship is declared, never inferred from `locales`. A `collection_entry` is one item of a CMS collection the destination defines: the caller names its slots in the brief's own context and the document carries the schema they were read from. |
| `locales` | One artifact per locale, published as a set. | A post is only `published` when every locale has a receipt. |
| `topic` | `question`, `angle`, `primary_keyword`, `cluster`, `notes`. | The question or keyword is mandatory in `brief` mode. The `angle` is the instruction, not a mood: an angle with no figure and no thesis produces a survey of quotations, so the caller assembles it from its own research rather than emitting a boilerplate sentence. |
| `business` | `name`, `domain`, `audience`, `topics`, `services`, `location`, `locale`. | What the caller already knows about the site. The writer uses it to write for the right reader; empty fields are simply unknown. `audience` and `requirements.action` are also what the review pass checks the draft against, and the review runs for every article regardless — a check that an absent field can switch off is not a gate. `location` anchors the cover image's search, so a place-named brief gets a picture of that place. |
| `reader` | `who`, `place`, `decision`. | Who the piece serves, where they are, and the decision it informs. The plan stage and writer use it to choose what serves this reader instead of summarising every finding; empty fields are unknown. It is case data, not tenant configuration. |
| `requirements` | `action`, `why_now`, `must_link[]`. | The caller's instruction is a spec: every named step and element must appear, and `must_link` paths must be linked. The draft is reviewed against it before it can ship. |
| `evidence` | `source_urls`, `bundle_path`, `manifest_hash`, `min_sources`. | A post cannot be drafted from fewer readable sources than `min_sources`. A caller that names a pinned `manifest/1` (`manifest_hash`) has its evidence read from the evidence provider and drafted from the passages that document quotes; naming a manifest *and* its own `source_urls`/`bundle_path` is refused, because it states two different things about what the piece may quote. When all are empty the brief names only a topic, and the service researches it: deep search finds the pages that know the subject, Fetch returns their own text, and quotes are verified against that text. A host without a research credential fails the post rather than drafting from nothing. |
| `voice` | Name of a JSON profile in `voices/`. | Voice is data; the same tenant can have several. The profile's `identity` is who is speaking: the article is written as the site, first person, never about it in the third person. |
| `target` | `mode` (`new`/`update`/`auto`), `url`, `external_id`. | `update` requires identity; the artifact keeps the URL. |
| `policy` | approval, publish, length, fact-check rounds, hold/strip, budget, deadline. | Every value is applied, not advisory. `deadline_seconds` is per locale: a post in two languages gets two of them, because each edition is extracted, drafted, verified and reviewed on its own. |
| `idempotency_key` | Caller-generated. | The same key with the same payload returns the same post, even under a race. The same key with a different payload is a `409` conflict, never the first result. |
| `callback_url` | Optional. | Fired after publish; failure is recorded, never retried into a duplicate publish. |

`policy.publish` is not a capability. A token with `write` may create a post,
but a brief asking the pipeline to publish is refused unless the same token has
`publish`. Approval is recorded against the authenticated caller, not against a
name in the body, and it is bound to the artifact hashes it approved.

## Artifact

An artifact is the unit one destination consumes. It carries:

- `deliverable`, `role` (`original` or `localisation`), `parent_hash` and a
  typed `document` validated against `contracts/`: `article`, `guide`,
  `translation`, `newsletter_edition`, `social_copy`, `site_copy`,
  `collection_entry`. The article document is the fields below, unchanged in
  meaning;
- `title`, `dek`, `slug`, `body_markdown`, `outline`, `excerpt`, `meta_title`,
  `meta_description`, `primary_keyword`, `tags`, `category`, `quote_pull`;
- `sources[]` with `id`, `url`, `final_url`, `publisher`, `published_at`,
  `sha256`, the exact `passages` used and the manifest `passage_id` of each of
  them — a guide paragraph rests on a passage, which `id` alone cannot name;
- `assets[]` with `id`, `role` (`cover` or `inline`), `source`, `url`, `width`,
  `height`, `alt`, `credit`, `credit_url`, `photo_url`, `query` and, for inline
  images, `anchor` (the heading it follows). The body carries an invisible
  `<!-- image: img_2 -->` marker as its own block under that heading, so a
  connector places the picture without guessing. Images are chosen once, here,
  and are destination-neutral: Wix imports the files, Payload uploads the same
  URLs;
- `claims[]` with the statement the article makes, its `source_id`, the
  `quote` if the writer volunteered one, `quote` authenticity
  (`quote_status`: `none`, `verbatim`, `absent`), semantic `support`
  (`supported`, `unsupported`, `unassessed`) and the publish-facing `verdict`;
- `evidence` for this artifact: counts and the specific needs-input gaps;
- `evidenceSource`, on the generation envelope rather than the artifact, when the
  evidence came from a pinned manifest: its `hash`, `id`, the revisions it pinned,
  its gaps and how many passages became sources. A result is traceable to the
  composition it was written from;
- `coverage` with `new` / `update_existing` / `no_publish`, the closest existing
  post, the similarity and the reason;
- `editorial` with the question, angle, model, verification rounds and timing;
- `content_hash`, a SHA-256 over the published surface only (not provenance).

The hash is the review boundary. Approval and publication refer to a hash, and
an adapter that stores a different revision is treated as an error.

## States

```
queued → researching → planning → drafting → verifying → ready
                                                   ↘ awaiting_approval
ready / awaiting_approval → publishing → published
any non-terminal → held | failed | cancelled
held | failed → queued (explicit retry)
```

`held` is an editorial outcome: the evidence did not support the piece, a
coverage decision said do not publish, or verification still failed under
`on_unverified: hold`. It is not an outage and is never retried automatically.

A held post with a preserved draft has `outcome: "held"`; a held post with no
draft (the research never reached the minimum) has `outcome: "needs_input"`.

## Four results, not one status

A post carries four things that used to be one word:

- **artifact availability** — is there a document? (`artifacts`)
- **generation outcome** — `completed`, `completed_with_gaps`, `needs_input`,
  `held`, `failed`, `cancelled` (`outcome`)
- **evidence status** — per assertion, and a summary: `supported`, `partial`,
  `unsupported`, `none`, with the exact needs-input gaps (`evidence`)
- **delivery state** — `not_requested`, `pending`, `partial`, `delivered`,
  `failed`, per locale (`delivery`)

`completed_with_gaps` means the artifact exists and is usable, and at least one
assertion is `unassessed`. It is not a verified success. A localisation is
`role: "localisation"` with `parent_hash` set to the artifact it translates; two
locales drafted from one brief are two originals unless parentage is declared. A
localisation also carries `evidence.parity`: the figures, claims, sections and
references the parent has and the localisation does not. Parity proves presence,
never meaning, and a missing figure holds the post.

## Verification floor

1. **Quotation authenticity.** A quoted passage must appear literally in a
   source read in this run, after whitespace normalisation (a quotation may stop
   at the last sentence where the reader's paragraph did). A quotation that is
   not there is `absent`; the claim cannot rest on it.
2. **Semantic support.** A claim is `supported` only when the document states
   the sentence. Matching figures is a necessary check, never a sufficient one:
   "15 percent" in a page about units is not a page about prices. A claim whose
   figures match but whose sentence is not in the document is `unassessed`, and
   so is an English sentence written from Spanish reporting. `unsupported` is
   reserved for what the check can prove: no readable source, figures the
   document does not state, a fabricated quotation, or a claim too short to be
   one.
3. Quotes shorter than 24 characters are not evidence.
4. `on_unverified: hold` stops the post on `unsupported` claims; `unassessed`
   claims are recorded as needs-input and never as a verified success.
5. `min_words` is a request to the writer and a floor for delivery: a draft
   below 60% of it is held rather than published thin.
6. Style, length rules and approximate topic overlap are advisory. They do not
   decide whether a post publishes.
