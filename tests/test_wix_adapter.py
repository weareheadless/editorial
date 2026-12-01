"""The Wix Blog adapter: draft shape, readback, and refusal to guess."""

from __future__ import annotations

import json

import pytest

from editorial.adapters import AdapterError, Registry
from editorial.adapters.wix_blog import WixBlogAdapter, ricos_document
from editorial.models import Artifact, Destination, Post, Source

from .conftest import make_brief


class FakeWixClient:
    def __init__(self, *, published=None, drafts=None):
        self.published = published or []
        self.drafts = drafts or []
        self.sent: list[dict] = []
        self.published_ids: list[str] = []
        self.imported: list[str] = []
        self.created_tags: list[str] = []

    def published_posts(self):
        return self.published

    def draft_posts(self):
        return self.drafts

    def import_image(self, url, *, file_name):
        self.imported.append(url)
        return {"id": "media-1", "url": url}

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
        return "draft-1"

    def get_draft(self, draft_id):
        draft = self.sent[-1]
        return {"id": draft_id, "title": draft["title"],
                "seoSlug": draft["seoSlug"],
                "richContent": draft["richContent"]}

    def publish_draft(self, draft_id):
        self.published_ids.append(draft_id)
        return "post-1"

    def post(self, post_id):
        draft = self.sent[-1]
        return {
            "id": post_id, "title": draft["title"], "slug": draft["seoSlug"],
            "language": draft["language"], "firstPublishedDate": "2026-11-23T12:00:00Z",
            "richContent": draft["richContent"],
            "url": {"base": "https://www.susimacdonald.com", "path": f"/post/{draft['seoSlug']}"},
        }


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


def test_update_mode_is_refused_instead_of_overwritten():
    brief = make_brief(destination={"adapter": "wix_blog", "site_id": "site-1"},
                       target={"mode": "update", "external_id": "post-9"})
    adapter = WixBlogAdapter(client=FakeWixClient())
    with pytest.raises(AdapterError):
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
