# CrawlSEO → editorial → Wix Blog

The first integration. CrawlSEO owns demand, the action, the owner gate and the
Wix delivery receipt. Editorial owns the writing and the verification. Neither
becomes the other's database.

```
CrawlSEO action (ResearchAction)
   │  brief + evidence bundle (crawl pages, action metrics)
   ▼
POST /v1/posts            editorial, publish=false
   │  research → plan → draft → verify → ready
   ▼
GET /v1/posts/{id}        poll until ready | held | failed
   │  artifact (markdown, meta, sources, claims, hash)
   ▼
ContentDraft              linked to the action, provider=editorial
   │  owner reviews in Content Studio
   ▼
createWixBlogDraftForDraft → approve → publish   existing CrawlSEO code
```

Why this shape:

- **Editorial never publishes here.** `policy.publish=false` and
  `approval=owner`. The approved candidate is the CrawlSEO `ContentDraft`,
  because CrawlSEO already owns the Wix approval hash, the action revision and
  the delivery receipt.
- **Editorial never reads the CrawlSEO database.** The caller sends the brief
  and, when the facts live in the site's own pages, an evidence bundle built
  from the crawl's `AuditPage.contentText`. That keeps the verification floor
  honest: editorial can quote exactly what it was given.
- **The action is the identity.** The `ContentDraft.actionId` stays set; the Wix
  Blog delivery code requires a linked `ResearchAction`. A brief without an
  action would produce a draft that cannot be delivered.
- **The idempotency key is the action revision**:
  `crawlseo:action:<actionId>:rev:<revision>`. A retried worker cannot buy a
  second article for the same reviewed action.

## Evidence bundle

```json
{
  "sources": [
    {
      "id": "src_demo",
      "url": "https://www.atelier-harmonie.com/product-page/kit-diy-ma-lampe",
      "title": "...",
      "publisher": "atelier-harmonie.com",
      "published_at": "2026-11-11",
      "text": "Extracted body text from the crawl."
    }
  ]
}
```

`text` must be readable prose, not navigation or boilerplate. A source shorter
than 120 characters is dropped. The verifier checks quotes against exactly this
text.

## Test harness

`weareheadless/crawlseo` carries `scripts/editorial-article.ts` for the first
Atelier Harmonie run. It builds the bundle from the latest crawl, creates the
brief, polls editorial, writes the `ContentDraft`, and optionally creates the Wix
Blog draft. It is a harness, not the final route: once the flow survives a
review, the same calls move behind
`POST /api/sites/[siteId]/content-studio/editorial`.
