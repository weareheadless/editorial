# Contract

Everything a caller needs is in the brief; everything the service did is in the
post. No caller reads the database and no adapter decides editorial policy.

## Brief

| Field | Meaning | Guarantee |
|---|---|---|
| `tenant` | Billing and scope owner. | The service refuses a token scoped to another tenant. A host connection may name tenants it serves (`tenants`), which is a separate grant from publish or approve: naming a tenant never conveys either. |
| `destination` | `adapter`, `site_id`, `domain`, adapter `config`. | The adapter is chosen before work starts; unavailable adapters fail fast. |
| `mode` | `brief` or `pick`. | `pick` takes the top candidate for the tenant and records which one. |
| `format` | `article`, `page_update`, `metadata`. | `page_update` requires an existing target or a close coverage match. |
| `locales` | One artifact per locale, published as a set. | A post is only `published` when every locale has a receipt. |
| `topic` | `question`, `angle`, `primary_keyword`, `cluster`, `notes`. | The question or keyword is mandatory in `brief` mode. The `angle` is the instruction, not a mood: an angle with no figure and no thesis produces a survey of quotations, so the caller assembles it from its own research rather than emitting a boilerplate sentence. |
| `business` | `name`, `domain`, `audience`, `topics`, `services`, `location`, `locale`. | What the caller already knows about the site. The writer uses it to write for the right reader; empty fields are simply unknown. `audience` and `requirements.action` are also what the review pass checks the draft against, and the review runs for every article regardless — a check that an absent field can switch off is not a gate. `location` anchors the cover image's search, so a place-named brief gets a picture of that place. |
| `requirements` | `action`, `why_now`, `must_link[]`. | The caller's instruction is a spec: every named step and element must appear, and `must_link` paths must be linked. The draft is reviewed against it before it can ship. |
| `evidence` | `source_urls`, `bundle_path`, `min_sources`. | A post cannot be drafted from fewer readable sources than `min_sources`. When both are empty the brief names only a topic, and the service researches it: deep search finds the pages that know the subject, Fetch returns their own text, and quotes are verified against that text. A host without a research credential fails the post rather than drafting from nothing. |
| `voice` | Name of a JSON profile in `voices/`. | Voice is data; the same tenant can have several. The profile's `identity` is who is speaking: the article is written as the site, first person, never about it in the third person. |
| `target` | `mode` (`new`/`update`/`auto`), `url`, `external_id`. | `update` requires identity; the artifact keeps the URL. |
| `policy` | approval, publish, length, fact-check rounds, hold/strip, budget, deadline. | Every value is applied, not advisory. `deadline_seconds` is per locale: a post in two languages gets two of them, because each edition is extracted, drafted, verified and reviewed on its own. |
| `idempotency_key` | Caller-generated. | The same key returns the same post, even under a race. |
| `callback_url` | Optional. | Fired after publish; failure is recorded, never retried into a duplicate publish. |

## Artifact

An artifact is the unit one destination consumes. It carries:

- `title`, `dek`, `slug`, `body_markdown`, `outline`, `excerpt`, `meta_title`,
  `meta_description`, `primary_keyword`, `tags`, `category`, `quote_pull`;
- `sources[]` with `id`, `url`, `final_url`, `publisher`, `published_at`,
  `sha256` and the exact `passages` used;
- `assets[]` with `id`, `role` (`cover` or `inline`), `source`, `url`, `width`,
  `height`, `alt`, `credit`, `credit_url`, `photo_url`, `query` and, for inline
  images, `anchor` (the heading it follows). The body carries an invisible
  `<!-- image: img_2 -->` marker as its own block under that heading, so a
  connector places the picture without guessing. Images are chosen once, here,
  and are destination-neutral: Wix imports the files, Payload uploads the same
  URLs;
- `claims[]` with the `quote` each claim rests on, its `source_id`, and a
  verdict of `supported`, `unsupported` or `removed`;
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

## Verification floor

1. A claim is only supported by a quote that appears literally in a source the
   service read in this run, after whitespace normalisation.
2. Quotes shorter than 24 characters are not evidence.
3. `on_unverified: hold` stops the post; `strip` removes exactly the flagged
   passages, marks the claims `removed`, and records the removal.
4. `min_words` is a request to the writer and a floor for delivery: a draft
   below 60% of it is held rather than published thin.
