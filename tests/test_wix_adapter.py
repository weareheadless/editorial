"""The Wix Blog adapter: draft shape, readback, and refusal to guess."""

from __future__ import annotations

import json

import pytest

from editorial.adapters import AdapterError, Registry
from editorial.adapters.wix_blog import WixBlogAdapter, ricos_document
from editorial.models import Artifact, Destination, Post, Source

from .conftest import make_brief


class FakeWixClient:
    """A destination that holds one post and remembers what it was sent.

    Stateful on purpose: an update has to be able to read the post *before* it
    writes, so a fake that only knows about the last payload cannot test the
    path at all.
    """

    def __init__(self, *, published=None, drafts=None):
        self.published = published or []
        self.drafts = drafts or []
        self.sent: list[dict] = []
        self.published_ids: list[str] = []
        self.imported: list[str] = []
        self.created_tags: list[str] = []
        self.updated: list[tuple[str, dict]] = []
        # What the destination currently holds, before anything is written.
        self.stored_title = "The article as it was published in 2023"
        self.stored_slug = "an-existing-post"
        self.stored_language = "en"
        self.stored_text = "the old article text"
        self.ignore_writes = False

    def published_posts(self):
        return self.published

    def draft_posts(self):
        return self.drafts

    def import_image(self, url, *, file_name):
        self.imported.append(url)
        return {"id": f"media-{len(self.imported)}", "url": url}

    def member_id(self, nickname):
        return "member-1"

    def categories(self, language):
        return [{"id": "cat-1"}]

    def tags(self, language):
        return []

    def create_tag(self, label, language):
        self.created_tags.append(label)
        return {"id": f"tag-{label}"}

    def create_draft(self, draft):
        self.sent.append(draft)
        self.stored_title = draft["title"]
        self.stored_slug = draft.get("seoSlug") or self.stored_slug
        self.stored_language = draft["language"]
        self.stored_text = _text_of(draft["richContent"])
        return "draft-1"

    def update_draft(self, draft_id, draft):
        self.updated.append((draft_id, draft))
        self.sent.append(draft)
        if self.ignore_writes:
            return
        self.stored_title = draft["title"]
        self.stored_language = draft["language"]
        self.stored_text = _text_of(draft["richContent"])

    def get_draft(self, draft_id):
        draft = self.sent[-1]
        return {"id": draft_id, "title": draft["title"],
                "seoSlug": draft.get("seoSlug", self.stored_slug),
                "richContent": draft["richContent"]}

    def publish_draft(self, draft_id):
        self.published_ids.append(draft_id)
        return "post-1"

    def post(self, post_id):
        return {
            "id": post_id,
            "title": self.stored_title,
            "slug": self.stored_slug,
            "language": self.stored_language,
            "firstPublishedDate": "2026-11-23T12:00:00Z",
            "richContent": {"nodes": [{"type": "PARAGRAPH"}]},
            "contentText": self.stored_text,
            "url": {"base": "https://www.susimacdonald.com",
                    "path": f"/post/{self.stored_slug}"},
        }


def _text_of(document):
    """Everything the document says, nested nodes included.

    The real contentText covers lists and nested paragraphs too, so a fake that
    stopped at one level would report updates as failed.
    """
    parts: list[str] = []

    def walk(node):
        if isinstance(node, dict):
            text = (node.get("textData") or {}).get("text")
            if text:
                parts.append(str(text))
            for child in node.get("nodes") or []:
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk((document or {}).get("nodes") or [])
    return " ".join(parts)


def make_artifact(**overrides) -> Artifact:
    data = {
        "id": "art_1", "post_id": "post_1", "locale": "en",
        "title": "Approved Is Not Absorbed",
        "excerpt": "Why a permit is a supply signal.",
        "slug": "approved-is-not-absorbed",
        "body_markdown": (
            "Lead paragraph with **bold** and a [source](https://example.org/a).\n\n"
            "## What the approvals show\n\n"
            "Second paragraph.\n\n"
            "- first point\n- second point\n"
        ),
        "meta_title": "Approved Is Not Absorbed",
        "meta_description": "A permit is a supply signal, not a demand signal.",
        "primary_keyword": "Riviera Maya new-build risk",
        "tags": ["Tulum oversupply"],
        "sources": [Source(id="s1", url="https://example.org/a", title="Example report")],
        "assets": [{
            "id": "img_1", "role": "cover", "url": "https://images.unsplash.com/photo-1?w=1",
            "alt": "Tulum coastline", "credit": "Ana Ruiz",
            "credit_url": "https://unsplash.com/@ana",
        }],
        "content_hash": "sha256:abc",
    }
    data.update(overrides)
    return Artifact(**data)


def make_post(brief=None) -> Post:
    return Post(id="post_1", tenant="susimacdonald", state="ready",
                brief=brief or make_brief(destination={
                    "adapter": "wix_blog", "site_id": "site-1",
                    "domain": "www.susimacdonald.com",
                }))


def test_publishes_new_post_and_verifies_readback():
    client = FakeWixClient()
    adapter = WixBlogAdapter(client=client)
    artifact = make_artifact()

    receipt = adapter.publish(post=make_post(), artifact=artifact,
                              destination=Destination(adapter="wix_blog", site_id="site-1"))

    assert receipt.verified
    assert receipt.external_id == "post-1"
    assert receipt.url == "https://www.susimacdonald.com/post/approved-is-not-absorbed"
    assert receipt.revision == "sha256:abc"
    draft = client.sent[0]
    assert draft["language"] == "en"
    assert draft["seoSlug"] == "approved-is-not-absorbed"
    assert draft["memberId"] == "member-1"
    assert draft["heroImage"]["id"] == "media-1"
    assert client.imported[0].startswith("https://images.unsplash.com/photo-1")
    assert client.created_tags == ["Tulum oversupply"]
    types = [node["type"] for node in draft["richContent"]["nodes"]]
    assert "HEADING" in types and "BULLETED_LIST" in types and "PARAGRAPH" in types
    assert draft["seoData"]["tags"][0]["children"] == "Approved Is Not Absorbed"


def test_spanish_artifact_publishes_as_spanish():
    client = FakeWixClient()
    adapter = WixBlogAdapter(client=client)
    artifact = make_artifact(
        locale="es", title="Aprobado no es absorbido",
        slug="aprobado-no-es-absorbido",
        body_markdown="Primer párrafo.\n\n## Lo que muestran las autorizaciones\n",
    )

    receipt = adapter.publish(post=make_post(), artifact=artifact,
                              destination=Destination(adapter="wix_blog", site_id="site-1"))

    assert receipt.verified
    assert client.sent[0]["language"] == "es"


def test_refuses_a_slug_that_belongs_to_another_post():
    client = FakeWixClient(published=[{
        "id": "post-9", "title": "Something else", "slug": "approved-is-not-absorbed",
    }])
    adapter = WixBlogAdapter(client=client)
    with pytest.raises(AdapterError):
        adapter.publish(post=make_post(), artifact=make_artifact(),
                        destination=Destination(adapter="wix_blog", site_id="site-1"))
    assert client.sent == []


def test_an_already_published_slug_returns_a_verified_receipt():
    client = FakeWixClient(published=[{
        "id": "post-9", "title": "Approved Is Not Absorbed",
        "slug": "approved-is-not-absorbed", "url": {"base": "https://www.susimacdonald.com"},
    }])
    adapter = WixBlogAdapter(client=client)

    receipt = adapter.publish(post=make_post(), artifact=make_artifact(),
                              destination=Destination(adapter="wix_blog", site_id="site-1"))

    assert receipt.verified
    assert receipt.external_id == "post-9"
    assert client.sent == []


def test_an_update_patches_the_existing_post_and_republishes_it():
    """Updating a live article is a normal editorial act, not an error.

    The adapter refused it outright: "wix_blog publishes new posts only". That
    left every stale article on the site impossible to revise through the
    pipeline, so the only way to update one was by hand in the Wix editor.
    """
    client = FakeWixClient()
    client.existing_slug = "an-existing-post"
    brief = make_brief(destination={"adapter": "wix_blog", "site_id": "site-1"},
                       target={"mode": "update", "external_id": "post-9",
                               "url": "https://www.susimacdonald.com/post/an-existing-post"})
    adapter = WixBlogAdapter(client=client)
    receipt = adapter.publish(
        post=make_post(brief),
        artifact=make_artifact(),
        destination=Destination(adapter="wix_blog", site_id="site-1"),
    )

    assert client.updated and client.updated[0][0] == "post-9"
    assert receipt.external_id == "post-9"
    assert receipt.detail["status"] == "updated"
    # The address is kept: a revision must not move a live URL.
    assert "seoSlug" not in client.updated[0][1]


def test_an_update_refuses_to_write_another_languages_edition():
    client = FakeWixClient()
    brief = make_brief(destination={"adapter": "wix_blog", "site_id": "site-1"},
                       target={"mode": "update", "external_id": "post-9"})
    adapter = WixBlogAdapter(client=client)
    original = client.post
    client.post = lambda pid: {**original(pid), "language": "es"}
    with pytest.raises(AdapterError, match="not 'en'"):
        adapter.publish(post=make_post(brief), artifact=make_artifact(locale="en"),
                        destination=Destination(adapter="wix_blog", site_id="site-1"))


def test_an_update_that_left_the_old_revision_in_place_is_an_error():
    """The contract: a destination holding a different revision is an error.

    A patch that silently changes nothing is the failure this catches — the
    receipt would otherwise say the article was updated when the page still shows
    last year's copy.
    """
    client = FakeWixClient()
    brief = make_brief(destination={"adapter": "wix_blog", "site_id": "site-1"},
                       target={"mode": "update", "external_id": "post-9"})
    adapter = WixBlogAdapter(client=client)
    original = client.post
    # The destination answers with the text it held before, not the new piece.
    client.post = lambda pid: {**original(pid), "contentText": "the old article text"}
    with pytest.raises(AdapterError, match="previous revision"):
        adapter.publish(post=make_post(brief), artifact=make_artifact(),
                        destination=Destination(adapter="wix_blog", site_id="site-1"))


def test_ricos_document_keeps_bold_links_lists_and_sources():
    doc = ricos_document(
        "Text with **bold** and [a link](https://example.org/x).\n\n"
        "<!-- image: img_2 -->\n\n"
        "## Heading\n\n1. one\n2. two\n",
        sources=[Source(id="s1", url="https://example.org/a", title="Example report")],
    )
    nodes = doc["nodes"]
    text_runs = [node for node in nodes if node["type"] == "PARAGRAPH"][0]["nodes"]
    assert any(run["textData"]["decorations"] for run in text_runs)
    assert nodes[1]["type"] == "HEADING"
    assert any(node["type"] == "ORDERED_LIST" for node in nodes)
    links = [run for node in nodes if node["type"] == "PARAGRAPH" for run in node["nodes"]
             if any(decoration["type"] == "LINK"
                    for decoration in run["textData"]["decorations"])]
    assert any(run["textData"]["text"] == "Example report" for run in links)
    rendered = json.dumps(nodes)
    assert "image:" not in rendered


def test_registry_exposes_wix_blog_only_when_enabled(monkeypatch):
    monkeypatch.delenv("WIX_API_KEY", raising=False)
    monkeypatch.delenv("WIX_SITE_ID", raising=False)
    without = Registry(artifact_dir="/tmp/unused", enabled={"filesystem"})
    capabilities = {item["id"]: item for item in without.capabilities()}
    assert capabilities["wix_blog"]["available"] is False

    with_wix = Registry(artifact_dir="/tmp/unused", enabled={"filesystem", "wix_blog"})
    capabilities = {item["id"]: item for item in with_wix.capabilities()}
    assert capabilities["wix_blog"]["available"] is False
    with pytest.raises(AdapterError):
        with_wix.get("wix_blog").publish(
            post=make_post(), artifact=make_artifact(),
            destination=Destination(adapter="wix_blog", site_id="site-1"),
        )


def test_public_url_ignores_a_stored_locale_prefix():
    """Wix stores /es/post/<slug> for English posts on the Headless project.

    That path 404s. The site renders English posts at /post/<slug>, so the
    receipt has to report the address a reader can actually open.
    """
    from editorial.adapters.wix_blog import _public_url

    assert _public_url("https://www.example.com", "en",
                       "a-story", "/es/post/a-story") == \
        "https://www.example.com/post/a-story"
    assert _public_url("https://www.example.com", "es",
                       "una-historia", "/es/post/una-historia") == \
        "https://www.example.com/es/post/una-historia"
    assert _public_url("https://www.example.com/", "en", "a-story") == \
        "https://www.example.com/post/a-story"


def test_the_cover_is_the_first_image_node():
    """Publishing drops `heroImage` and `media`; only a content IMAGE survives.

    The 2026-W49 post was published from an artifact that carried an Unsplash
    cover and rendered with no photograph at all, because the adapter set
    `heroImage` and `media` and the Blog app discarded both at publish. The
    published site reads the cover from the first IMAGE node in the body and
    strips it before rendering, so it must be that node, and must be first.
    """
    from editorial.adapters.wix_blog import ricos_document

    cover = {"media_id": "c85a8a_abc~mv2.jpg", "alt_text": "A beach"}
    doc = ricos_document("# Heading\n\nSome prose.", cover=cover)
    first = doc["nodes"][0]
    assert first["type"] == "IMAGE"
    assert first["imageData"]["image"]["src"]["id"] == "c85a8a_abc~mv2.jpg"
    assert first["imageData"]["altText"] == "A beach"
    # The prose still follows it.
    assert any(node["type"] == "PARAGRAPH" for node in doc["nodes"][1:])


def test_no_cover_no_image_node():
    from editorial.adapters.wix_blog import ricos_document

    doc = ricos_document("Some prose.", cover=None)
    assert all(node["type"] != "IMAGE" for node in doc["nodes"])


def test_the_authored_seo_title_is_marked_authored():
    """Wix regenerates a title it thinks it wrote.

    The first published post asked for "Tulum's 2026 Slowdown Is a Demand Story,
    Not a Discount" and went live as "Riviera Maya Real Estate Market 2026: What
    Tulum's Slowdown Means". The draft carried `custom: false` on the title tag,
    which tells Wix the title is generated and may be rewritten. The same post
    carried no `seoTitle` at all, so there was nothing for the Blog app to prefer.
    """
    from editorial.adapters.wix_blog import _seo_tags

    tags = _seo_tags("The title we chose", "A description.", ["a keyword"])
    title = next(tag for tag in tags["tags"] if tag["type"] == "title")
    meta = next(tag for tag in tags["tags"] if tag["type"] == "meta")

    assert title["children"] == "The title we chose"
    assert title["custom"] is True, "custom=false means 'generated', and Wix rewrites those"
    assert meta["custom"] is True


def _artifact_with(**overrides):
    from editorial.models import Artifact

    data = {
        "locale": "en", "title": "A title that runs long enough to be real",
        "slug": "a-title", "body_markdown": "## A\n\nText.",
        "category": "Market Analysis",
    }
    data.update(overrides)
    return Artifact(**data)


def test_the_piece_is_filed_in_the_category_it_names():
    """It was filed under the site's first category, whatever that was.

    A market analysis was published under "Attractions & Activities" because the
    adapter took available[0] — the first category in the site's own list.
    """
    from editorial.adapters.wix_blog import WixBlogAdapter

    class Client:
        def categories(self, language):
            return [
                {"id": "cat-attractions", "label": "Attractions & Activities"},
                {"id": "cat-market", "label": "Real Estate Market Updates"},
            ]

    adapter = WixBlogAdapter()
    got = adapter._category(Client(), _artifact_with(), type("D", (), {"config": {}})())
    assert got == ["cat-market"]


def test_a_category_the_site_does_not_have_falls_back_to_a_related_one():
    from editorial.adapters.wix_blog import WixBlogAdapter

    class Client:
        def categories(self, language):
            return [
                {"id": "cat-attractions", "label": "Attractions & Activities"},
                {"id": "cat-market", "label": "Market Updates"},
            ]

    adapter = WixBlogAdapter()
    got = adapter._category(Client(), _artifact_with(category="Market Analysis"),
                            type("D", (), {"config": {}})())
    assert got == ["cat-market"], "a word in common must beat the first row"


def test_a_configured_category_wins_over_guessing():
    from editorial.adapters.wix_blog import WixBlogAdapter

    class Client:
        def categories(self, language):
            return [{"id": "cat-attractions", "label": "Attractions & Activities"}]

    adapter = WixBlogAdapter()
    got = adapter._category(Client(), _artifact_with(),
                            type("D", (), {"config": {"category_ids": ["cat-chosen"]}})())
    assert got == ["cat-chosen"]


def test_inline_pictures_are_placed_where_the_body_puts_them():
    """The markers were being removed and never replaced.

    Every inline picture the piece planned was dropped at publish: the marker was
    treated as a comment to delete, so an article with three planned images went
    live with a hero and none in the body while its artifact claimed three.
    """
    from editorial.adapters.wix_blog import ricos_document

    markdown = "## A section\n\nText.\n\n<!-- image: img_2 -->\n\nMore text."
    document = ricos_document(
        markdown,
        images={"img_2": {"media_id": "abc~mv2.jpg", "alt_text": "A pool at a hotel"}},
    )
    image_nodes = [n for n in document["nodes"] if n["type"] == "IMAGE"]
    assert len(image_nodes) == 1
    assert image_nodes[0]["imageData"]["image"]["src"]["id"] == "abc~mv2.jpg"
    assert image_nodes[0]["imageData"]["altText"] == "A pool at a hotel"
    # The marker itself must not survive as text.
    assert not any(
        "<!--" in str(n.get("nodes") or "") for n in document["nodes"]
    )


def test_a_marker_with_no_imported_picture_is_dropped_quietly():
    from editorial.adapters.wix_blog import ricos_document

    document = ricos_document("## A\n\nText.\n\n<!-- image: img_9 -->\n\nMore.", images={})
    assert not [n for n in document["nodes"] if n["type"] == "IMAGE"]
    assert not any("<!--" in str(n.get("nodes") or "") for n in document["nodes"])


def test_a_revision_keeps_the_category_the_post_already_has():
    """A writer inventing a category must not move a live article.

    The brief for the fideicomiso refresh named "Ownership & Legal", which the
    site does not have. Without a fallback the resolver picked the first category
    in the list — "Attractions & Activities" — and would have refiled a legal
    guide there.
    """
    from editorial.adapters.wix_blog import WixBlogAdapter

    class Client:
        def categories(self, language):
            return [
                {"id": "cat-attractions", "label": "Attractions & Activities"},
                {"id": "cat-market", "label": "Real Estate Market Updates"},
            ]

    adapter = WixBlogAdapter()
    got = adapter._category(
        Client(), _artifact_with(category="Ownership & Legal"),
        type("D", (), {"config": {}})(), fallback_ids=["cat-existing"],
    )
    assert got == ["cat-existing"]


def test_every_planned_inline_picture_is_imported_and_placed():
    """The marker search must see the whole body, not only its first line.

    `IMAGE_MARKER` is anchored, and it was being searched across a joined document
    without MULTILINE — so it matched nothing, no inline picture was ever
    imported, and an update whose artifact planned three images published one.
    """
    from editorial.adapters.wix_blog import IMAGE_MARKER_ANY

    body = "## A\n\nText.\n\n<!-- image: img_2 -->\n\nMore.\n\n<!-- image: img_3 -->\n"
    assert [m.group(1) for m in IMAGE_MARKER_ANY.finditer(body)] == ["img_2", "img_3"]


def test_an_update_imports_and_places_its_inline_pictures():
    artifact = make_artifact()
    artifact.body_markdown = "Text before.\n\n<!-- image: img_2 -->\n\nText after."
    artifact.assets = [
        {"id": "img_1", "role": "cover", "url": "https://images.unsplash.com/cover",
         "alt": "A cover"},
        {"id": "img_2", "role": "inline", "url": "https://images.unsplash.com/i2",
         "alt": "An inline picture"},
    ]
    client = FakeWixClient()
    brief = make_brief(destination={"adapter": "wix_blog", "site_id": "site-1"},
                       target={"mode": "update", "external_id": "post-9"})
    adapter = WixBlogAdapter(client=client)
    receipt = adapter.publish(
        post=make_post(brief), artifact=artifact,
        destination=Destination(adapter="wix_blog", site_id="site-1"),
    )
    assert len(client.imported) == 2, "cover and the one placed inline picture"
    assert receipt.detail["images"] == 2
    nodes = client.updated[0][1]["richContent"]["nodes"]
    assert len([n for n in nodes if n["type"] == "IMAGE"]) == 2
