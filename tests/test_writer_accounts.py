from editorial.store import Store


def test_writer_account_upsert_updates_single_row(tmp_path):
    store = Store(tmp_path / "accounts.db")
    store.record_writer_account("alpha", "model-x", "exhausted", 429)
    first = store.writer_accounts()[0]["at"]
    store.record_writer_account("alpha", "model-x", "ok", None)
    rows = store.writer_accounts()
    assert len(rows) == 1
    assert rows[0]["state"] == "ok"
    assert rows[0]["http_status"] is None
    assert rows[0]["at"].endswith("Z")
    assert rows[0]["at"] >= first
