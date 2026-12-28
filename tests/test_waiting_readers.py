"""The two queue readers must agree even if a commit outlives its queue rewrite."""

import json
from pathlib import Path
from unittest.mock import patch

import apsw
import pytest

from brainlayer.mcp import store_handler
from brainlayer.mcp.search_handler import _exact_chunk_lookup_result
from brainlayer.store import store_memory
from brainlayer.vector_store import VectorStore

CASES = json.loads((Path(__file__).parent / "fixtures/pending-store-ids.json").read_text())


@pytest.fixture
def waiting(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    with VectorStore(db) as store:
        yield store, tmp_path / "pending-stores.jsonl"


def test_shared_ids():
    from brainlayer.pending_store import queue_id

    for index, case in enumerate(CASES):
        assert queue_id(json.loads(case["line"]), index) == case["expected"]


def test_fallback_writes_both_ids(waiting):
    _, path = waiting
    with patch("brainlayer.queue_io.enqueue_store", side_effect=OSError):
        store_handler._queue_store({"content": "summer"})
    item = json.loads(path.read_bytes())
    assert item["queue_id"] and item["chunk_id"]


@pytest.mark.parametrize("cli", [False, True])
@pytest.mark.parametrize("receipt", [False, True])
def test_committed_brainbar_line_without_ids(waiting, cli, receipt):
    from brainlayer.cli import flush

    store, path = waiting
    key = CASES[0]["expected"]
    store_memory(store=store, embed_fn=None, chunk_id="brainbar-kept", content="orchid", memory_type="learning")
    if receipt:
        store.conn.execute("CREATE TABLE brainbar_deferred_receipts(receipt_id PRIMARY KEY,queue_id UNIQUE,chunk_id)")
        store.conn.execute(
            "INSERT INTO brainbar_deferred_receipts VALUES ('brainbar-repeat',?,'brainbar-kept')", (key,)
        )
    else:
        store.conn.execute("UPDATE chunks SET metadata=?", (json.dumps({"brainbar_queue_id": key}),))
    path.write_text(CASES[0]["line"] + "\n")
    if cli:
        flush(pending_only=True)
        assert not list((path.parent / "queue").glob("*.jsonl"))
    else:
        store_handler._flush_pending_stores(store, None)
    assert not path.exists()
    assert store.conn.execute("SELECT id, seen_count FROM chunks").fetchall() == [("brainbar-kept", 1)]


@pytest.mark.parametrize("damaged", [b"", b'\xff\n{"content":"left\\u0000right"}\r\n'])
def test_move_keeps_original_id_and_recovery_bytes(waiting, damaged):
    store, path = waiting
    twin = b' {"content":"orchid","line_number":' + b"9" * 400 + b"}  \r\n"
    path.write_bytes(b'{"content":"orchid"}\n\r\n' + twin + damaged)
    store.conn.execute(
        "CREATE TRIGGER second BEFORE INSERT ON chunks WHEN EXISTS(SELECT 1 FROM chunks) "
        "BEGIN SELECT RAISE(ABORT,'later'); END"
    )
    assert store_handler._flush_pending_stores(store, None) == 1
    marker = b',"queue_id":"' + CASES[1]["expected"].encode() + b'"'
    assert path.read_bytes() == b"\r\n" + twin.replace(b"}", marker + b"}") + damaged
    store.conn.execute("DROP TRIGGER second")
    assert store_handler._flush_pending_stores(store, None) == 1
    assert store.conn.execute("SELECT count(*) FROM chunks").fetchone() == (2,)
    assert path.read_bytes() == b"\r\n" + damaged


def test_outside_append_keeps_positions(waiting, monkeypatch):
    store, path = waiting
    line = b'{"content":"orchid"}\n'
    path.write_bytes(line)

    def append(**kwargs):
        result = store_memory(**kwargs)
        with path.open("ab") as handle:
            handle.write(line)
        return result

    with monkeypatch.context() as mp:
        mp.setattr("brainlayer.store.store_memory", append)
        store_handler._flush_pending_stores(store, None)
    assert path.read_bytes() == line * 2
    store_handler._flush_pending_stores(store, None)
    assert store.conn.execute("SELECT count(*) FROM chunks").fetchone() == (2,)
    assert not path.exists()


def test_replacement_rolls_back_and_retries_once(waiting):
    store, path = waiting
    store_memory(store=store, embed_fn=None, chunk_id="manual-old", content="older value", memory_type="learning")
    line = b'{"content":"new value","chunk_id":"manual-new","supersedes":"manual-old"}\n'
    path.write_bytes(line)
    with patch.object(store, "supersede_chunk", side_effect=apsw.BusyError("invented: store is locked")):
        assert store_handler._flush_pending_stores(store, None) == 0
    assert path.read_bytes() == line
    assert store.conn.execute("SELECT id FROM chunks").fetchall() == [("manual-old",)]
    store_handler._flush_pending_stores(store, None)
    assert not path.exists()
    path.write_bytes(line)
    with patch.object(store, "supersede_chunk", side_effect=AssertionError("reapplied")):
        store_handler._flush_pending_stores(store, None)
    assert not path.exists()
    assert store.conn.execute("SELECT id,superseded_by,seen_count FROM chunks ORDER BY id").fetchall() == [
        ("manual-new", None, 1),
        ("manual-old", "manual-new", 1),
    ]


def test_exact_receipt_uses_kept_visibility(waiting):
    store, _ = waiting
    store_memory(store=store, embed_fn=None, chunk_id="manual-kept", content="violet petals", memory_type="learning")
    store.conn.execute("CREATE TABLE brainbar_deferred_receipts(receipt_id PRIMARY KEY,queue_id UNIQUE,chunk_id)")
    store.conn.execute("INSERT INTO brainbar_deferred_receipts VALUES ('brainbar-other','queue','manual-kept')")
    _, result = _exact_chunk_lookup_result("brainbar-other", store, "full")
    assert result["results"][0]["chunk_id"] == "manual-kept"
    store.conn.execute("UPDATE chunks SET archived_at='2026-01-01'")
    assert _exact_chunk_lookup_result("brainbar-other", store, "full") is None


def test_cli_preserves_replacement_until_full_flush(waiting):
    from brainlayer.cli import flush

    store, path = waiting
    store_memory(store=store, embed_fn=None, chunk_id="manual-old", content="earlier decision", memory_type="decision")
    original = b'{"content":"revised decision","chunk_id":"manual-new","supersedes":"manual-old"}\n'
    path.write_bytes(original)
    flush(pending_only=True)
    assert path.read_bytes() == original
    assert not list((path.parent / "queue").glob("*.jsonl"))
    with patch("brainlayer.runtime_store.open_writer_store", return_value=store), patch.object(store, "close"):
        flush()
    assert not path.exists()
    assert store.conn.execute("SELECT superseded_by FROM chunks WHERE id='manual-old'").fetchone() == ("manual-new",)


def test_repeated_delivery_links_both_ids_once(waiting):
    store, path = waiting
    store_memory(store=store, embed_fn=None, chunk_id="manual-a", content="alpine trail", memory_type="note")
    line = b'{"content":"alpine trail","chunk_id":"manual-b","queue_id":"second-delivery"}\n'
    path.write_bytes(line)
    store_handler._flush_pending_stores(store, None)
    assert not path.exists()
    assert store.conn.execute("SELECT * FROM brainbar_deferred_receipts").fetchall() == [
        ("manual-b", "second-delivery", "manual-a")
    ]
    before = store.conn.execute("SELECT id,seen_count FROM chunks").fetchall()
    path.write_bytes(line)
    store_handler._flush_pending_stores(store, None)
    assert not path.exists()
    assert store.conn.execute("SELECT id,seen_count FROM chunks").fetchall() == before


@pytest.mark.parametrize("state", ["missing", "empty", "journal", "archived", "replaced", "receipt", "fold"])
def test_old_target_does_not_strand_replacement(waiting, state, caplog):
    store, path = waiting
    old = "manual-old"
    if state != "missing":
        store_memory(
            store,
            None,
            "first draft",
            "journal" if state == "journal" else "note" if state == "fold" else "learning",
            chunk_id=old,
        )
    if state == "archived":
        store.conn.execute("UPDATE chunks SET archived_at='2026-01-01'")
    if state == "replaced":
        store.conn.execute("UPDATE chunks SET superseded_by='manual-earlier'")
    if state == "receipt":
        store.conn.execute("CREATE TABLE brainbar_deferred_receipts(receipt_id PRIMARY KEY,queue_id UNIQUE,chunk_id)")
        store.conn.execute("INSERT INTO brainbar_deferred_receipts VALUES ('manual-link','q','manual-old')")
    target = {"empty": "", "receipt": "manual-link"}.get(state, old)
    item = dict(content="first draft" if state == "fold" else "next draft", chunk_id="manual-new", supersedes=target)
    path.write_text(json.dumps(item) + "\n")
    assert store_handler._flush_pending_stores(store, None) == 1
    assert not path.exists()
    rows = dict(store.conn.execute("SELECT id,superseded_by FROM chunks"))
    if state == "fold":
        assert rows == {old: None}
    else:
        assert "manual-new" in rows
        assert rows.get(old) == {"receipt": "manual-new", "replaced": "manual-earlier"}.get(state)
    if state == "journal":
        messages = [r.message for r in caplog.records if "Personal note retained" in r.message]
        assert messages == ["Personal note retained old_id=manual-old new_id=manual-new"]


def test_direct_commit_before_retirement(waiting):
    store, path = waiting
    store_memory(store, None, "first decision", "decision", chunk_id="manual-old")
    store_memory(store, None, "changed decision", "decision", chunk_id="manual-new")
    path.write_text('{"chunk_id":"manual-new","content":"changed decision","supersedes":"manual-old"}\n')
    assert store_handler._flush_pending_stores(store, None) == 1
    assert not path.exists()
    assert store.conn.execute("SELECT id,superseded_by,seen_count FROM chunks ORDER BY id").fetchall() == [
        ("manual-new", None, 1),
        ("manual-old", "manual-new", 1),
    ]


@pytest.mark.parametrize("reserved", [False, True])
def test_cli_commit_before_queue_removal(waiting, reserved):
    from brainlayer.cli import flush
    from brainlayer.drain import drain_once

    store, path = waiting
    item = {"content": "orchid"}
    if reserved:
        item["chunk_id"] = "manual-fixed"
    path.write_text(json.dumps(item) + "\n")
    unlink = Path.unlink

    def stop(target, *args, **kwargs):
        if target == path:
            raise SystemExit(73)
        return unlink(target, *args, **kwargs)

    with patch.object(Path, "unlink", stop), pytest.raises(SystemExit):
        flush(pending_only=True)
    assert path.exists()
    assert (
        drain_once(db_path=Path(store.db_path), queue_dir=path.parent / "queue", log_path=path.parent / "drain.log")
        == 1
    )
    assert store.conn.execute("SELECT json_extract(metadata,'$.brainbar_queue_id') FROM chunks").fetchone() == (
        CASES[0]["expected"],
    )
    store_handler._flush_pending_stores(store, None)
    assert not path.exists()
    assert store.conn.execute("SELECT content FROM chunks").fetchall() == [("orchid",)]
