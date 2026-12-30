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
    item = {"content": "orchid", "conversation_id": "garden"}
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


def test_flush_waiting_replays_in_order_and_leaves_active_note_for_embedding(waiting, capsys):
    from brainlayer.cli import flush
    from brainlayer.queue_io import enqueue_store
    from scripts.hotlane_brainbar_daemon import _run_split_cycle

    store, path = waiting
    first = dict(content="Ship the package to Lisbon", memory_type="decision", chunk_id="manual-a", queue_id="a")
    second = dict(first, content="Cancel the shipment", chunk_id="manual-b", queue_id="b", supersedes="manual-a")
    path.write_text("".join(json.dumps(dict(item, conversation_id="trip")) + "\n" for item in (first, second)))
    enqueue_store(content="Unrelated queue item", chunk_id="manual-c")
    flush()
    assert store.conn.execute(
        "SELECT id,status,superseded_by,conversation_id,position FROM chunks ORDER BY id"
    ).fetchall() == [
        ("manual-a", "superseded", "manual-b", "trip", 0),
        ("manual-b", "active", None, "trip", 1),
        ("manual-c", "active", None, None, None),
    ]
    assert not path.exists()
    assert "Processed 2 pending store(s); drained 1" in " ".join(capsys.readouterr().out.split())
    assert not store.conn.execute("SELECT chunk_id FROM chunk_vectors").fetchall()
    cycle = _run_split_cycle(
        db_path=Path(store.db_path),
        vector_store_cls=VectorStore,
        embed_fn=lambda _: [0.125] * 1024,
        recent_limit=0,
        backlog_batch=4,
        enrich_limit=0,
        enrich_since_hours=0,
    )
    assert cycle.embedded == 2
    assert store.conn.execute("SELECT chunk_id FROM chunk_vectors ORDER BY chunk_id").fetchall() == [
        ("manual-b",),
        ("manual-c",),
    ]


@pytest.mark.parametrize("route", ["flush", "replay"])
@pytest.mark.parametrize(
    "refusal",
    [
        "writer",
        "io",
        "disk",
        "protocol",
        "corrupt",
        "not-a-store",
        "schema-changed",
        "interrupted",
        "denied",
        "no-vector-extension",
    ],
)
def test_waiting_replacement_stays_behind_a_note_the_store_refused(waiting, monkeypatch, capsys, route, refusal):
    import apsw
    import typer

    from brainlayer import runtime_store
    from brainlayer import store as store_module
    from brainlayer.cli import flush
    from brainlayer.vector_store import WriterInUseError

    store, path = waiting
    first = dict(content="Paint the fence green", memory_type="decision", chunk_id="manual-a")
    items = [first, dict(first, content="Leave the fence bare", chunk_id="manual-b", supersedes="manual-a")]
    data = "".join(json.dumps(dict(item, conversation_id="fence")) + "\n" for item in items)
    path.write_text(data)

    module, name = (runtime_store, "open_writer_store") if route == "flush" else (store_module, "store_memory")
    real, calls = getattr(module, name), []

    def refuse_first(*args, **kwargs):
        calls.append(name)
        if len(calls) == 1:
            raise {
                "writer": WriterInUseError("another writer is using the store"),
                "io": apsw.IOError("disk I/O error"),
                "disk": OSError(28, "No space left on device"),
                "protocol": apsw.ProtocolError("locking protocol"),
                "corrupt": apsw.CorruptError("database disk image is malformed"),
                "not-a-store": apsw.NotADBError("file is not a database"),
                "schema-changed": apsw.SchemaChangeError("database schema has changed"),
                "interrupted": apsw.InterruptError("interrupted"),
                "denied": apsw.PermissionsError("access permission denied"),
                "no-vector-extension": apsw.ExtensionLoadingError("dlopen failed"),
            }[refusal]
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, refuse_first)
    if route == "flush":
        with pytest.raises(typer.Exit):
            flush()
        assert "2 pending store(s) retained" in " ".join(capsys.readouterr().out.split())
        flush_again = flush
    else:
        assert store_handler._flush_pending_stores(store, None) == 0

        def flush_again():
            assert store_handler._flush_pending_stores(store, None) == 2

    assert path.read_text() == data
    assert not store.conn.execute("SELECT id FROM chunks").fetchall()
    flush_again()
    assert not path.exists()
    assert store.conn.execute("SELECT id,status,superseded_by,position FROM chunks ORDER BY id").fetchall() == [
        ("manual-a", "superseded", "manual-b", 0),
        ("manual-b", "active", None, 1),
    ]


@pytest.mark.parametrize("failing_call", [1, 2])
def test_replacement_never_overtakes_a_note_the_embedder_failed_on(waiting, failing_call):
    store, path = waiting
    first = dict(content="Paint the fence green", memory_type="decision", chunk_id="manual-a", conversation_id="fence")
    items = [first, dict(first, content="Leave the fence bare", chunk_id="manual-b", supersedes="manual-a")]
    path.write_text("".join(json.dumps(item) + "\n" for item in items))
    calls = []

    def embed(text):
        calls.append(text)
        if len(calls) == failing_call:
            raise RuntimeError("Failed to embed query: out of memory")
        return [0.5] * 1024

    assert store_handler._flush_pending_stores(store, embed) == 2
    assert not path.exists()
    assert store.conn.execute("SELECT id,status,superseded_by,position FROM chunks ORDER BY id").fetchall() == [
        ("manual-a", "superseded", "manual-b", 0),
        ("manual-b", "active", None, 1),
    ]
    # The note without a vector is left for the pending-embed job.
    kept = {row[0] for row in store.conn.execute("SELECT chunk_id FROM chunk_vectors")}
    assert ("manual-a", "manual-b")[failing_call - 1] not in kept


@pytest.mark.parametrize("words", ["auto-tag-blocked", "database is locked", "busy", "sqlite prepare failed"])
def test_waiting_note_with_a_fault_of_its_own_holds_nothing_back(waiting, words):
    store, path = waiting
    items = [
        dict(content="Water the lemon tree", chunk_id="manual-a", entity_id=words),
        dict(content="Prune the fig tree", chunk_id="manual-b"),
    ]
    path.write_text("".join(json.dumps(item) + "\n" for item in items))
    assert store_handler._flush_pending_stores(store, None) == 1
    assert store.conn.execute("SELECT id FROM chunks").fetchall() == [("manual-b",)]
    assert [json.loads(line)["chunk_id"] for line in path.read_text().splitlines()] == ["manual-a"]


@pytest.mark.parametrize("pending_only", [False, True])
def test_flush_waiting_session(waiting, pending_only):
    from brainlayer.cli import flush

    store, path = waiting
    path.write_text('{"content":"cobalt","chunk_id":"manual-a","conversation_id":"palette"}\n')
    flush(pending_only=pending_only)
    assert not path.exists()
    if pending_only:
        assert not store.conn.execute("SELECT id FROM chunks").fetchall()
        (queued,) = (path.parent / "queue").glob("pending-*.jsonl")
        assert json.loads(queued.read_text())["conversation_id"] == "palette"
        flush()
    assert store.conn.execute("SELECT conversation_id,position FROM chunks").fetchall() == [("palette", 0)]


@pytest.mark.parametrize("route", ["replay", "flush", "pending-only"])
@pytest.mark.parametrize("folded", [False, True])
def test_flush_waiting_conflicting_legacy_reservation(waiting, route, folded, capsys):
    from brainlayer.cli import flush
    from brainlayer.pending_store import queue_id

    store, path = waiting
    first = dict(content="Use the central warehouse", memory_type="decision", project="lemon", chunk_id="manual-a")
    other = dict(first, chunk_id="manual-b", project="lime")
    assert queue_id(first, 0) == queue_id(other, 0)
    if folded:
        store_memory(store, None, **dict(first, chunk_id="manual-kept"))
    path.write_text(json.dumps(first) + "\n")
    assert store_handler._flush_pending_stores(store, None) == 1
    # A retry of the actual delivery, including a receipt for a merge, is safe.
    path.write_text(json.dumps(first) + "\n")
    assert store_handler._flush_pending_stores(store, None) == 1
    assert not path.exists()
    data = (json.dumps(other) + "\r\n").encode()
    path.write_bytes(data)
    if route == "replay":
        assert store_handler._flush_pending_stores(store, None) == 0
    else:
        flush(pending_only=route == "pending-only")
        output = " ".join(capsys.readouterr().out.split())
        assert "Processed 0" in output and "skipped 1" in output
    assert path.read_bytes() == data
    assert not list((path.parent / "queue").glob("*.jsonl"))
    assert store.conn.execute("SELECT project,seen_count FROM chunks").fetchall() == [("lemon", 2 if folded else 1)]


@pytest.mark.parametrize("pending_only", [False, True])
def test_flush_waiting_duplicate_survives_interrupted_cleanup(waiting, pending_only):
    from brainlayer.cli import flush
    from brainlayer.pending_store import delivered

    store, path = waiting
    store_memory(store, None, "Orchard gate", "decision", chunk_id="manual-kept")
    line = '{"content":"Orchard gate","memory_type":"decision","chunk_id":"manual-a","queue_id":"delivery"}\n'
    path.write_text(line)
    flush(pending_only=pending_only)
    if pending_only:
        (queued,) = (path.parent / "queue").glob("pending-*.jsonl")
        event = queued.read_bytes()
        flush()
        queued.write_bytes(event)  # Queue cleanup interrupted after the merge committed.
    assert not path.exists()
    path.write_text(line)  # Pending-file cleanup interrupted after delivery.
    flush()
    path.write_text('{"content":"Northern dock","chunk_id":"manual-b","supersedes":"manual-a"}\n')
    flush()
    assert delivered(store.conn.cursor(), "delivery") == "manual-kept"
    assert store.conn.execute("SELECT id,seen_count,superseded_by FROM chunks ORDER BY id").fetchall() == [
        ("manual-b", 1, None),
        ("manual-kept", 2, "manual-b"),
    ]


def test_flush_waiting_distinct_legacy_lines(waiting):
    from brainlayer.cli import flush

    store, path = waiting
    data = b'{"content":"orchid"}\n' * 2
    path.write_bytes(data)
    with VectorStore(path.with_name("control.db")) as control:
        assert store_handler._flush_pending_stores(control, None) == 2
        query = "SELECT id,seen_count,status FROM chunks ORDER BY id"
        expected = control.conn.execute(query).fetchall()
        assert len(expected) == 2
    path.write_bytes(data)
    flush()
    assert store.conn.execute(query).fetchall() == expected
    assert not path.exists()


@pytest.mark.parametrize(
    "pair",
    [
        [{"content": "orchid"}, {"content": "orchid"}],
        [
            {"content": "left", "chunk_id": "manual-a"},
            {"content": "right", "supersedes": "manual-a", "chunk_id": "manual-b"},
        ],
        [{"content": "left", "conversation_id": "pair"}, {"content": "right", "conversation_id": "pair"}],
    ],
)
def test_flush_waiting_migration_keeps_related_lines_together(waiting, pair, capsys):
    from brainlayer.cli import flush

    _, path = waiting
    original = "".join(json.dumps(item) + "\n" for item in pair)
    path.write_text(original + '{"content":"independent","chunk_id":"manual-c"}\n')
    flush(pending_only=True)
    assert path.read_text() == original
    (queued,) = (path.parent / "queue").glob("pending-*.jsonl")
    assert json.loads(queued.read_text())["chunk_id"] == "manual-c"
    output = " ".join(capsys.readouterr().out.split())
    assert "brainlayer flush" in output and "skipped 2" in output
