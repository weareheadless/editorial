from __future__ import annotations

import pytest

pytest.importorskip("mcp")


def test_mcp_module_exposes_the_same_operations():
    from editorial import mcp_server

    for name in (
        "editorial_capabilities",
        "editorial_create_post",
        "editorial_get_post",
        "editorial_list_posts",
        "editorial_approve_post",
        "editorial_publish_post",
        "editorial_cancel_post",
        "editorial_candidates",
    ):
        assert callable(getattr(mcp_server, name)), name


def test_mcp_capabilities_read_from_the_registry(tmp_path, monkeypatch):
    from editorial import mcp_server

    monkeypatch.setenv("EDITORIAL_DB", str(tmp_path / "mcp.db"))
    monkeypatch.setenv("EDITORIAL_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("EDITORIAL_CANDIDATES", str(tmp_path / "candidates.json"))
    monkeypatch.setenv("EDITORIAL_WRITER", "fake")
    monkeypatch.setenv("EDITORIAL_MCP_TENANT", "demo")
    mcp_server._ready.clear()

    capabilities = mcp_server.editorial_capabilities()
    assert capabilities["tenant"] == "demo"
    assert any(item["id"] == "filesystem" for item in capabilities["adapters"])
    assert next(item for item in capabilities["adapters"] if item["id"] == "wix_blog")[
        "available"
    ] is False
