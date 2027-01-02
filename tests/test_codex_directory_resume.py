"""Persistence checks for invented Codex transcripts."""

import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

START = "2025-04-03T23:59:57Z"
LATER = "2025-04-04T00:00:03Z"
FIRST = "Describe how to grow rosemary in a small garden on a sheltered balcony."
SECOND = "Explain why the lighthouse lens focuses light into a narrow beam at sea."


def append_message(path, text, timestamp):
    record = {
        "type": "response_item",
        "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
    }
    if timestamp:
        record["timestamp"] = timestamp
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")


@pytest.fixture
def transcript(isolate_brainlayer_runtime_paths, tmp_path, monkeypatch):
    import brainlayer
    from brainlayer import index_new
    from brainlayer.embeddings import EmbeddedChunk
    from brainlayer.vector_store import VectorStore

    assert Path(brainlayer.__file__).resolve().parent == Path(__file__).resolve().parents[1] / "src/brainlayer"
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(tmp_path / "claims"))

    batches = []

    def embed(chunks, **kwargs):
        batches.append([chunk.content for chunk in chunks])
        return [EmbeddedChunk(chunk, [0.5] * 1024) for chunk in chunks]

    monkeypatch.setattr(index_new, "embed_chunks", embed)
    path = tmp_path / "inputs" / "invented.jsonl"
    path.parent.mkdir()
    meta = {"type": "session_meta", "timestamp": START, "payload": {"id": "invented", "timestamp": START}}
    path.write_text(json.dumps(meta) + "\n")
    append_message(path, FIRST, START)
    db = tmp_path / "test.db"
    VectorStore(db).close()
    return path, db, batches


def test_unchanged_with_peer_claim(transcript, monkeypatch):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.runtime_store import ReadonlyStore
    from brainlayer.vector_store import VectorStore, WriterInUseError

    path, db, batches = transcript
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    with ReadonlyStore(db) as reader:
        claim = reader._writer_pidfile_path()

    # Hold the real lock with an invented owner instead of probing another process.
    peer = 987654321
    monkeypatch.setattr(VectorStore, "_pid_is_alive", staticmethod(lambda pid: pid == peer))
    attempts = []
    acquire = VectorStore._acquire_writer_pidfile

    def counted(store):
        attempts.append(store.db_path)
        return acquire(store)

    with claim.open("x") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handle.write(f"{peer}\ndb_path={db.resolve()}\n")
        handle.flush()
        with pytest.raises(WriterInUseError, match="another writer"):
            VectorStore(db).close()
        monkeypatch.setattr(VectorStore, "_acquire_writer_pidfile", counted)
        assert ingest_codex_dir(path.parent, db, dry_run=True) == (1, 1)
        assert not attempts
        try:
            result = ingest_codex_dir(path.parent, db)
        except WriterInUseError as exc:
            pytest.fail(f"{len(attempts)} writer attempts on unchanged input: {exc}")
        assert result == (0, 0)
        assert not attempts
    assert batches == [[FIRST]]


@pytest.mark.parametrize("mismatch", [True, False])
def test_reader_failure_limits_migration(transcript, monkeypatch, mismatch):
    from brainlayer import runtime_store
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    events = []
    acquire = VectorStore._acquire_writer_pidfile

    def counted(store):
        events.append("writer")
        return acquire(store)

    def fail_reader(destination):
        assert destination == db
        events.append("reader")
        if not mismatch:
            raise OSError("invented read error")
        assert len(events) <= 3
        raise runtime_store.SchemaFingerprintMismatch(f"failure {len(events)}", actual_fingerprint="invented")

    monkeypatch.setattr(VectorStore, "_acquire_writer_pidfile", counted)
    monkeypatch.setattr(runtime_store, "ReadonlyStore", fail_reader)
    if mismatch:
        with pytest.raises(runtime_store.SchemaFingerprintMismatch, match="failure 3"):
            ingest_codex_dir(path.parent, db)
        assert events == ["reader", "writer", "reader"]
    else:
        with pytest.raises(OSError, match="invented read error"):
            ingest_codex_dir(path.parent, db)
        assert events == ["reader"]
    assert not batches


def test_older_destination_without_alias_table(transcript):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    with VectorStore(db) as store:
        store.conn.execute("DROP TABLE chunk_id_alias")

    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert batches == [[FIRST]]
    assert len(snapshot(db)) == 1


def test_missing_destination_stays_absent(transcript):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.runtime_store import SchemaFingerprintMismatch

    path, db, batches = transcript
    missing = db.with_name("missing.db")
    with pytest.raises(SchemaFingerprintMismatch, match="readonly database does not exist"):
        ingest_codex_dir(path.parent, missing)
    assert not missing.exists()
    assert not receipt(missing).exists()
    assert not batches


def test_directory_append(transcript):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript

    def rows():
        with VectorStore(db) as store:
            sql = "SELECT content, source, source_file, seen_count FROM chunks ORDER BY position"
            return list(store._read_cursor().execute(sql))

    assert ingest_codex_dir(path.parent, db) == (1, 1)
    expected = [(FIRST, "codex_cli", str(path), 1)]
    assert rows() == expected
    original = snapshot(db)
    append_message(path, SECOND, LATER)
    result = ingest_codex_dir(path.parent, db)
    repeated = ingest_codex_dir(path.parent, db)
    assert rows() == expected + [(SECOND, "codex_cli", str(path), 1)]
    assert result == (1, 1)
    assert repeated == (0, 0)
    assert batches == [[FIRST], [SECOND]]
    assert snapshot(db)[:1] == original


def snapshot(db):
    from brainlayer.vector_store import VectorStore

    with VectorStore(db) as store:
        return list(store._read_cursor().execute("SELECT * FROM chunks ORDER BY position"))


def receipt(db):
    return db.with_name(db.name + ".codex-import.json")


def test_ordinary_folder_ids_and_unchanged_reads(transcript, monkeypatch):
    import builtins

    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.runtime_store import ReadonlyStore

    path, db, batches = transcript
    neighbor = path.with_name("neighbor.jsonl")
    append_message(neighbor, SECOND, LATER)
    reads = []
    original_open = builtins.open

    def counted(file, *args, **kwargs):
        if file in (path, neighbor, str(path), str(neighbor)):
            reads.append(file)
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counted)
    assert ingest_codex_dir(path.parent, db) == (2, 2)
    assert path in reads and neighbor in reads
    reads.clear()
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    assert reads == [] and batches == [[FIRST], [SECOND]]
    with ReadonlyStore(db) as reader:
        assert list(reader.conn.execute("SELECT id, content, seen_count FROM chunks ORDER BY id")) == [
            (f"{path}:0", FIRST, 1),
            (f"{neighbor}:0", SECOND, 1),
        ]


def test_folder_cli_continues_after_failed_date_filter(transcript, monkeypatch):
    from typer.testing import CliRunner

    from brainlayer import cli, paths

    path, db, batches = transcript
    monkeypatch.setattr(paths, "DEFAULT_DB_PATH", db)
    path.with_name("broken.jsonl").symlink_to(path.with_suffix(".missing"))
    result = CliRunner().invoke(cli.app, ["ingest-codex", str(path.parent), "--since-days", "1"])
    assert batches == [[FIRST]]
    assert result.exit_code == 1
    assert "1 failed" in result.output.strip().splitlines()[-1]


@pytest.mark.parametrize(
    ("first", "repeat", "mechanism"),
    [
        (FIRST, FIRST.replace("grow ", "grow  "), "sha256"),
        (FIRST, FIRST.upper(), "sha256"),
        (f"{FIRST} {START}", f"{FIRST} {START[:-1]}", "simhash"),
    ],
    ids=["whitespace", "case", "near"],
)
def test_append_past_merged_original(transcript, caplog, first, repeat, mechanism):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.runtime_store import ReadonlyStore

    path, db, batches = transcript
    path.write_text(path.read_text().replace(FIRST, first))
    append_message(path, repeat, START)
    assert ingest_codex_dir(path.parent, db) == (1, 2)
    with ReadonlyStore(db) as reader:
        assert list(reader.conn.execute("SELECT old_chunk_id, canonical_chunk_id FROM chunk_id_alias")) == [
            (f"{path}:1", f"{path}:0")
        ]
        assert reader.conn.execute("SELECT mechanism FROM dedupe_audit").fetchone() == (mechanism,)
    original = snapshot(db)
    append_message(path, SECOND, LATER)
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    with ReadonlyStore(db) as reader:
        assert reader.conn.execute("SELECT id, content FROM chunks WHERE position=2").fetchone() == (
            f"{path}:2",
            SECOND,
        )
    assert snapshot(db)[:1] == original

    # Another duplicate candidate is not evidence that this original was stored.
    before = snapshot(db)
    path.write_text(path.read_text().replace(repeat, repeat + "!", 1))
    append_message(path, "What color is the plumage of a male blackbird?", LATER)
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    assert path.name in caplog.text and "stored Codex position" in caplog.text
    assert snapshot(db) == before
    assert batches == [[first, repeat], [SECOND]]


@pytest.mark.parametrize("replace", [True, False], ids=["replacement", "in-place"])
def test_restored_tail_at_same_size_and_time(transcript, replace):
    from brainlayer.ingest.codex import ingest_codex_dir

    path, db, batches = transcript
    append_message(path, SECOND, LATER)
    good = path.read_bytes()
    path.write_bytes(good[:-2] + b"!\n")
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    before = path.stat()
    restored = path.with_suffix(".new") if replace else path
    restored.write_bytes(good)
    os.utime(restored, ns=(before.st_atime_ns, before.st_mtime_ns))
    if replace:
        restored.replace(path)
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert (after.st_ino != before.st_ino) == replace
    assert after.st_ctime_ns != before.st_ctime_ns
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    assert batches == [[FIRST], [SECOND]]


def test_source_changes_during_import_with_mtime_restored(transcript, monkeypatch, caplog):
    from brainlayer import index_new
    from brainlayer.ingest.codex import ingest_codex_dir

    path, db, batches = transcript
    embed = index_new.embed_chunks
    before = path.stat()

    def replace_then_embed(*args, **kwargs):
        path.write_text(path.read_text().replace("rosemary", "tomatoes"))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert path.stat().st_ctime_ns != before.st_ctime_ns
        return embed(*args, **kwargs)

    monkeypatch.setattr(index_new, "embed_chunks", replace_then_embed)
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert not receipt(db).exists()
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    assert path.name in caplog.text and "stored Codex position" in caplog.text
    assert batches == [[FIRST]]


def test_upgrade_finished_receipt_once(transcript, monkeypatch):
    from brainlayer.ingest import codex

    path, db, batches = transcript
    run = codex.ingest_codex_dir
    assert run(path.parent, db) == (1, 1)
    original = snapshot(db)
    saved = json.loads(receipt(db).read_text())
    # 1.6.48 saved size, mtime, position, context and destination inode.
    receipt(db).write_text(json.dumps({key: value[:5] for key, value in saved.items()}))
    reads = []
    parse = codex.parse_codex_session
    monkeypatch.setattr(codex, "parse_codex_session", lambda p: reads.append(p) or parse(p))
    assert run(path.parent, db) == (1, 0)
    assert run(path.parent, db) == (0, 0)
    assert reads == [path] and batches == [[FIRST]]
    assert snapshot(db) == original


@pytest.mark.parametrize("cached", [False, True])
def test_folder_cli_counts_failures_and_continues(transcript, monkeypatch, caplog, cached):
    from typer.testing import CliRunner

    from brainlayer import cli, paths
    from brainlayer.ingest.codex import ingest_codex_dir

    path, db, batches = transcript
    monkeypatch.setattr(paths, "DEFAULT_DB_PATH", db)
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    path.write_text(path.read_text().replace(FIRST, SECOND))
    if cached:
        assert ingest_codex_dir(path.parent, db) == (0, 0)
        assert "blocked" in next(iter(json.loads(receipt(db).read_text()).values()))
        caplog.clear()
    path.with_name("broken.jsonl").write_text("[]\n")
    append_message(path.with_name("neighbor.jsonl"), SECOND, LATER)
    result = CliRunner().invoke(cli.app, ["ingest-codex", str(path.parent)])
    assert batches == [[FIRST], [SECOND]]
    assert "broken.jsonl" in caplog.text and path.name in caplog.text
    assert result.exit_code == 1, result.output
    assert "2 failed" in result.output.strip().splitlines()[-1]
    assert "✓" not in result.output and "Done" not in result.output


def test_folder_module_reports_failed_dry_run(transcript):
    path, db, _ = transcript
    path.with_name("broken.jsonl").write_text("[]\n")
    result = subprocess.run(
        [sys.executable, "-m", "brainlayer.ingest.codex", str(path.parent), "--db", str(db), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert "broken.jsonl" in result.stderr and path.name in result.stdout
    assert result.returncode == 1
    assert "1 failed" in result.stdout.strip().splitlines()[-1]


def test_zero_session_has_context(transcript):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.runtime_store import ReadonlyStore

    path, db, batches = transcript
    path.write_text(path.read_text().replace('"invented"', "0"))
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    with ReadonlyStore(db) as reader:
        assert reader.get_session_context("0") is not None
        assert reader.conn.execute("SELECT conversation_id FROM chunks").fetchone() == ("0",)
    assert next(iter(json.loads(receipt(db).read_text()).values()))[3] is not None
    assert batches == [[FIRST]]


def test_header_receipt(transcript, monkeypatch, caplog):
    from brainlayer.ingest import codex
    from brainlayer.runtime_store import ReadonlyStore
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    header = path.read_text().splitlines()[0] + "\n"
    path.write_text(header)
    parses = []
    parse = codex.parse_codex_session
    monkeypatch.setattr(codex, "parse_codex_session", lambda p: parses.append(p) or parse(p))
    run = codex.ingest_codex_dir
    first = run(path.parent, db)
    saved = receipt(db).read_bytes() if receipt(db).exists() else None
    repeat = run(path.parent, db)
    with ReadonlyStore(db) as reader:
        assert reader.get_session_context("invented") is None
        assert reader.conn.execute("SELECT count(*) FROM chunks").fetchone() == (0,)
    append_message(path, FIRST, START)
    added = run(path.parent, db)
    again = run(path.parent, db)
    print(first, repeat, added, again, "parses", len(parses), "batches", len(batches))
    assert (first, repeat, added, again) == ((1, 0), (0, 0), (1, 1), (0, 0))
    assert saved and parses == [path, path] and batches == [[FIRST]]
    path.write_text(header)
    assert run(path.parent, db) == (0, 0)
    assert "stored Codex position" in caplog.text
    replacement = db.with_name("other.db")
    VectorStore(replacement).close()
    receipt(replacement).write_bytes(saved)
    assert run(path.parent, replacement) == (1, 0)
    assert run(path.parent, replacement) == (0, 0)
    assert len(parses) == 4


def test_header_rejects_invalid_or_unstable_input(transcript, monkeypatch):
    from brainlayer.ingest import codex

    path, db, batches = transcript
    header = path.read_text().splitlines()[0] + "\n"
    run = codex.ingest_codex_dir
    path.write_text(header)
    assert run(path.parent, db, dry_run=True) == (1, 0)
    for invalid in ("", "{}", '{"type":"session_meta"}', header + "{", header + header):
        path.write_text(invalid)
        assert run(path.parent, db) == (1, 0)
        assert not receipt(db).exists()
    path.write_text(header)
    parse = codex.parse_codex_session

    def changing(p):
        result = yield from parse(p)
        append_message(p, FIRST, START)
        return result

    monkeypatch.setattr(codex, "parse_codex_session", changing)
    assert run(path.parent, db) == (1, 0)
    assert not receipt(db).exists() and not batches


def test_header_rechecks_replaced_store(transcript, monkeypatch):
    from brainlayer.ingest import codex
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    path.write_text(path.read_text().splitlines()[0] + "\n")
    run = codex.ingest_codex_dir
    assert run(path.parent, db) == (1, 0)
    replacement = db.with_name("other.db")
    VectorStore(replacement).close()
    receipt(replacement).write_bytes(receipt(db).read_bytes())
    parse = codex.parse_codex_session

    def failed(p):
        yield from parse(p)
        raise OSError("interrupted read")

    monkeypatch.setattr(codex, "parse_codex_session", failed)
    assert run(path.parent, replacement) == (0, 0)
    assert json.loads(receipt(replacement).read_text()) == {} and not batches


@pytest.mark.parametrize("fail_again", [False, True])
def test_retry_missing_context(transcript, monkeypatch, fail_again):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.runtime_store import ReadonlyStore, WriterRuntimeStore
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript

    def context():
        with ReadonlyStore(db) as reader:
            return reader.get_session_context("invented")

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted before context commit")

    with monkeypatch.context() as patch:
        patch.setattr(VectorStore, "store_session_context", interrupt)
        assert ingest_codex_dir(path.parent, db) == (0, 0)
        original = snapshot(db)
        assert len(original) == 1
        assert context() is None
        assert not receipt(db).exists()
        patch.setattr(WriterRuntimeStore, "upsert_chunks", lambda *a, **kw: pytest.fail("replayed committed chunks"))
        if fail_again:
            assert ingest_codex_dir(path.parent, db) == (0, 0)
            assert context() is None
            assert not receipt(db).exists()

    monkeypatch.setattr(WriterRuntimeStore, "upsert_chunks", lambda *a, **kw: pytest.fail("replayed committed chunks"))
    assert ingest_codex_dir(path.parent, db) == (1, 0)
    restored = context()
    assert restored is not None
    assert restored["started_at"] == START
    assert restored["project"] == "codex"
    assert json.loads(receipt(db).read_text())
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    assert snapshot(db) == original
    assert batches == [[FIRST]]


def test_existing_context_needs_no_writer(transcript, monkeypatch):
    from brainlayer.ingest.codex import ingest_codex_dir, ingest_codex_session
    from brainlayer.runtime_store import ReadonlyStore
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    assert ingest_codex_session(path, db) == 1
    with VectorStore(db) as store:
        store.store_session_context("invented", "garden", branch="herbs", pr_number=42)
        original = store.get_session_context("invented")

    monkeypatch.setattr(VectorStore, "_acquire_writer_pidfile", lambda self: pytest.fail("unexpected writer"))
    assert ingest_codex_dir(path.parent, db) == (1, 0)
    assert ingest_codex_dir(path.parent, db, project_override="changed") == (0, 0)
    with ReadonlyStore(db) as reader:
        assert reader.get_session_context("invented") == original
    assert batches == [[FIRST]]


def test_legacy_and_direct_control(transcript, monkeypatch):
    from brainlayer.ingest import codex

    path, db, batches = transcript
    assert codex.ingest_codex_session(path, db) == 1
    assert codex.ingest_codex_session(path, db) == 1
    assert batches == [[FIRST], [FIRST]]
    original = snapshot(db)
    assert not receipt(db).exists()
    assert codex.ingest_codex_dir(path.parent, db) == (1, 0)
    assert snapshot(db) == original
    assert batches == [[FIRST], [FIRST]]
    assert receipt(db).stat().st_mode & 0o777 == 0o600
    assert str(path) not in receipt(db).read_text()
    monkeypatch.setattr(codex, "parse_codex_session", lambda _: pytest.fail("reparsed unchanged file"))
    assert codex.ingest_codex_dir(path.parent, db) == (0, 0)


@pytest.mark.parametrize("truncate", [False, True])
def test_changed_prefix(transcript, caplog, truncate):
    from brainlayer.ingest.codex import ingest_codex_dir

    path, db, batches = transcript
    append_message(path, SECOND, LATER)
    assert ingest_codex_dir(path.parent, db) == (1, 2)
    original = snapshot(db)
    if truncate:
        path.write_text("")
    else:
        path.write_text(path.read_text().replace(FIRST, "An entirely different question about piano tuning."))
        append_message(path, "Describe a rare species of tropical butterfly in detail.", LATER)
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    assert "stored Codex position" in caplog.text
    assert "piano" not in caplog.text and FIRST not in caplog.text
    assert snapshot(db) == original
    assert batches == [[FIRST, SECOND]]
    assert "blocked" in next(iter(json.loads(receipt(db).read_text()).values()))


@pytest.mark.parametrize("whole", [True, False], ids=["whole-original", "inner-item"])
def test_list_item_inside_merged_original_is_not_stored(transcript, caplog, whole):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, _ = transcript
    item = "Restore every record of the invented seed catalogue."
    listed = f"{FIRST}\n\n1. Keep the invented garden plan private.\n\n2. {item}"
    encoded = json.dumps(FIRST)[1:-1]
    path.write_text(path.read_text().replace(encoded, json.dumps(listed)[1:-1]))
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    with VectorStore(db) as store:  # as releases before November wrote a merged note
        merged = f"[Merged duplicate originals]\n\n1. {listed}\n\n2. {listed.upper()}"
        store.conn.execute("UPDATE chunks SET content=?, seen_count=2", (merged,))
    original = snapshot(db)
    if not whole:
        path.write_text(path.read_text().replace(json.dumps(listed)[1:-1], item))
    append_message(path, SECOND, LATER)
    assert ingest_codex_dir(path.parent, db) == ((1, 1) if whole else (0, 0))
    assert ("stored Codex position" in caplog.text) is not whole
    assert snapshot(db)[:1] == original


def test_rejected_position_and_stale_receipt(transcript):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    append_message(path, '{"jsonrpc":"2.0","method":"invented"}', START)
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    append_message(path, SECOND, LATER)
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    with VectorStore(db) as store:
        ids = list(store._read_cursor().execute("SELECT id FROM chunks ORDER BY position"))
    assert ids == [(f"{path}:0",), (f"{path}:2",)]
    data = json.loads(receipt(db).read_text())
    next(iter(data.values()))[2] = 99
    receipt(db).write_text(json.dumps(data))
    assert ingest_codex_dir(path.parent, db) == (1, 0)
    assert batches == [[FIRST], [SECOND]]


@pytest.mark.parametrize("saved", [0, 1])
def test_partial_then_resume(transcript, monkeypatch, saved):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.runtime_store import WriterRuntimeStore

    path, db, batches = transcript
    append_message(path, SECOND, LATER)
    assert ingest_codex_dir(path.parent, db, dry_run=True) == (1, 2)
    assert not receipt(db).exists()
    write = WriterRuntimeStore.upsert_chunks

    def partial(self, rows, vectors, **kwargs):
        write(self, [rows[saved]], [vectors[saved]], **kwargs)
        raise RuntimeError("invented partial failure")

    with monkeypatch.context() as patch:
        patch.setattr(WriterRuntimeStore, "upsert_chunks", partial)
        assert ingest_codex_dir(path.parent, db) == (0, 0)
    assert not receipt(db).exists()
    original = snapshot(db)
    assert len(original) == 1
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert snapshot(db)[saved] == original[0]
    assert batches == [[FIRST, SECOND], [SECOND if saved == 0 else FIRST]]


def test_append_during_import(transcript, monkeypatch):
    from brainlayer import index_new
    from brainlayer.ingest.codex import ingest_codex_dir

    path, db, batches = transcript
    embed = index_new.embed_chunks

    def append_then_embed(*args, **kwargs):
        append_message(path, SECOND, LATER)
        return embed(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(index_new, "embed_chunks", append_then_embed)
        assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert not receipt(db).exists()
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert batches == [[FIRST], [SECOND]]


def test_merged_sighting_is_not_replayed(transcript):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    append_message(path, FIRST, START)
    assert ingest_codex_dir(path.parent, db) == (1, 2)
    with VectorStore(db) as store:
        aliases = list(store._read_cursor().execute("SELECT old_chunk_id FROM chunk_id_alias"))
    assert aliases == [(f"{path}:1",)]
    original = snapshot(db)
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    append_message(path, SECOND, LATER)
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert snapshot(db)[:1] == original
    assert batches == [[FIRST, FIRST], [SECOND]]


def test_receipt_context_repair(transcript, monkeypatch):
    from brainlayer.ingest import codex
    from brainlayer.runtime_store import WriterRuntimeStore
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    run = codex.ingest_codex_dir
    assert run(path.parent, db) == (1, 1)
    original = snapshot(db)
    # Simulate a receipt from before context validation.
    data = json.loads(receipt(db).read_text())
    receipt(db).write_text(json.dumps({k: v[:3] for k, v in data.items()}))
    with VectorStore(db) as store:
        store.conn.execute("DELETE FROM session_context")
    parses, writes = [], []
    parse = codex.parse_codex_session
    write = VectorStore.store_session_context

    def attempt(self, **kwargs):
        writes.append(kwargs["session_id"])
        if len(writes) == 1:
            raise RuntimeError("interruption")
        return write(self, **kwargs)

    monkeypatch.setattr(codex, "parse_codex_session", lambda p: parses.append(p) or parse(p))
    monkeypatch.setattr(VectorStore, "store_session_context", attempt)
    monkeypatch.setattr(WriterRuntimeStore, "upsert_chunks", lambda *a, **kw: pytest.fail("replayed chunks"))
    results = [run(path.parent, db), run(path.parent, db), run(path.parent, db)]
    print("repair", results, len(parses), len(writes), len(batches))
    assert results == [(0, 0), (1, 0), (0, 0)]
    assert parses == [path, path] and writes == ["invented", "invented"]
    with VectorStore(db) as store:
        assert store.get_session_context("invented")["started_at"] == START
        store.conn.execute("DELETE FROM session_context")
    assert run(path.parent, db) == (1, 0)
    assert run(path.parent, db) == (0, 0)
    assert len(parses) == len(writes) == 3
    assert snapshot(db) == original and batches == [[FIRST]]


def test_blocked_receipt(transcript, monkeypatch, caplog):
    from brainlayer.ingest import codex
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    run = codex.ingest_codex_dir
    assert run(path.parent, db) == (1, 1)
    receipt(db).unlink()
    with VectorStore(db) as store:
        store.conn.execute("UPDATE chunks SET content = ?", (FIRST + " ",))
    parses = []
    parse = codex.parse_codex_session
    monkeypatch.setattr(codex, "parse_codex_session", lambda p: parses.append(p) or parse(p))
    monkeypatch.setattr(VectorStore, "store_session_context", lambda *a, **kw: pytest.fail("replaced context"))
    assert run(path.parent, db) == (0, 0)
    caplog.clear()
    assert run(path.parent, db) == (0, 0)
    assert "stored Codex position" in caplog.text
    print("blocked", len(parses), len(batches))
    assert parses == [path]
    raw = receipt(db).read_text()
    assert "blocked" in raw and FIRST not in raw and str(path) not in raw
    append_message(path, SECOND, LATER)
    assert run(path.parent, db) == (0, 0)
    assert parses == [path, path]
    with VectorStore(db) as store:
        store.conn.execute("UPDATE chunks SET content = ?", (FIRST,))
    assert run(path.parent, db, project_override="other") == (1, 1)
    assert run(path.parent, db) == (0, 0)
    assert parses == [path] * 3 and batches == [[FIRST], [SECOND]]


def test_blocked_neighbor_and_replaced_store(transcript, caplog):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    path.write_text(path.read_text().replace(FIRST, SECOND))
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    neighbor = path.with_name("neighbor.jsonl")
    append_message(neighbor, FIRST + " Include examples.", START)
    caplog.clear()
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert "stored Codex position" in caplog.text
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    replacement = db.with_name("replacement.db")
    VectorStore(replacement).close()
    receipt(replacement).write_bytes(receipt(db).read_bytes())
    assert ingest_codex_dir(path.parent, replacement) == (2, 2)
    assert batches == [[FIRST], [FIRST + " Include examples."], [SECOND], [FIRST + " Include examples."]]


@pytest.mark.parametrize("change", ["version", "mask", "legacy"])
def test_blocked_stamp_change(transcript, monkeypatch, caplog, change):
    import brainlayer
    from brainlayer import number_mask
    from brainlayer.ingest import codex
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(db.parent / "missing"))
    monkeypatch.setenv(number_mask.SETTING, "off")
    run = codex.ingest_codex_dir
    assert run(path.parent, db) == (1, 1)
    receipt(db).unlink()
    with VectorStore(db) as store:
        store.conn.execute("UPDATE chunks SET content = ?", (SECOND,))
    parses = []
    parse = codex.parse_codex_session
    monkeypatch.setattr(codex, "parse_codex_session", lambda p: parses.append(p) or parse(p))
    assert run(path.parent, db) == (0, 0)
    if change == "version":
        monkeypatch.setattr(brainlayer, "__version__", "99.0.0")
    elif change == "mask":
        monkeypatch.setenv(number_mask.SETTING, "labelled")
    else:
        data = json.loads(receipt(db).read_text())
        del next(iter(data.values()))["stamp"][5:]
        receipt(db).write_text(json.dumps(data))
    assert run(path.parent, db) == (0, 0)
    assert parses == [path, path]
    caplog.clear()
    assert run(path.parent, db) == (0, 0)
    assert "stored Codex position" in caplog.text
    assert parses == [path, path] and batches == [[FIRST]]
    stamp = next(iter(json.loads(receipt(db).read_text()).values()))["stamp"]
    assert stamp[5:] == [brainlayer.__version__, change == "mask"]


def test_numeric_session_receipt(transcript, monkeypatch):
    from brainlayer.ingest import codex

    path, db, batches = transcript
    path.write_text(path.read_text().replace('"invented"', "12345"))
    assert codex.ingest_codex_dir(path.parent, db) == (1, 1)
    saved = next(iter(json.loads(receipt(db).read_text()).values()))
    assert isinstance(saved, list) and saved[3][1] == codex._digest("12345")
    monkeypatch.setattr(codex, "parse_codex_session", lambda _: pytest.fail("reparsed numeric session"))
    assert codex.ingest_codex_dir(path.parent, db) == (0, 0)
    assert batches == [[FIRST]]
