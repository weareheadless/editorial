"""An artifact lands under the tenant root, whatever the tenant is called.

Before: a tenant named ``../escaped`` produced a published receipt and wrote
``<root>/../escaped/<post>/en.md`` — a path escape with a success report. The
tenant is an identifier; both doors now say so.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from editorial.adapters.base import AdapterError
from editorial.adapters.filesystem import FilesystemAdapter
from editorial.models import Artifact, Post, PostState


@pytest.mark.parametrize(
    "tenant",
    ["../escaped", "..", ".", "/etc", "tenant/nested", "tenant\\nested", "", " "],
)
def test_a_tenant_that_is_a_path_fragment_is_rejected(tenant):
    from editorial.models import Brief

    with pytest.raises(ValidationError):
        Brief.model_validate({"tenant": tenant, "topic": {"question": "What changed?"}})


def test_the_adapter_refuses_a_path_outside_its_root(tmp_path):
    root = tmp_path / "artifacts"
    adapter = FilesystemAdapter(str(root))
    # Built without Brief validation on purpose: the adapter is the second door
    # and must hold even when something upstream did not.
    post = Post.model_construct(
        id="post_escape",
        tenant="../escaped",
        state=PostState.PUBLISHING,
        brief=None,
        artifacts={},
        receipts=[],
    )
    artifact = Artifact(locale="en", title="Escape", body_markdown="Body")

    with pytest.raises(AdapterError) as raised:
        adapter.publish(post=post, artifact=artifact, destination=None)
    assert "path-safe" in str(raised.value) or "outside" in str(raised.value)
    assert not (tmp_path / "escaped").exists()


def test_an_ordinary_tenant_still_lands_under_the_root(tmp_path):
    root = tmp_path / "artifacts"
    adapter = FilesystemAdapter(str(root))
    post = Post.model_construct(
        id="post_ok",
        tenant="demo",
        state=PostState.PUBLISHING,
        brief=None,
        artifacts={},
        receipts=[],
    )
    artifact = Artifact(locale="en", title="Fine", body_markdown="Body", content_hash="sha256:x")

    receipt = adapter.publish(post=post, artifact=artifact, destination=None)
    written = Path(receipt.detail["path"]).resolve()
    assert root.resolve() in written.parents
    assert written.exists()
