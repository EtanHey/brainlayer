import json

import apsw
import pytest

from brainlayer import dedupe, drain
from brainlayer.vector_store import VectorStore

WHEN = "2026-12-22T00:00:00Z"
TEXT = "bright green fields over distant rocky mountain ridges " * 20


def watcher(chunk_id, content=TEXT):
    return dict(kind="watcher_chunk", chunk_id=chunk_id, content=content, created_at=WHEN)


@pytest.fixture
def queue(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    VectorStore(db).close()
    directory = tmp_path / "queue"
    directory.mkdir()
    monkeypatch.setattr(drain, "_embedding_enabled", lambda: False)
    monkeypatch.setattr(drain, "_sleep", lambda _: None)
    monkeypatch.setattr(drain, "_drain_busy_timeout_ms", lambda: 1)

    def run(*events):
        if events:
            (directory / "batch.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        return drain.drain_once(
            db_path=db, queue_dir=directory, log_path=tmp_path / "log", pause_sentinel_path=tmp_path / "pause"
        )

    return db, run


@pytest.mark.parametrize("change", ["exact", "near", "archive", "merge"])
def test_concurrent_commit_after_probe(queue, monkeypatch, change):
    db, run = queue
    if change in ("archive", "merge"):
        assert run(watcher("original")) == 1
    probe = drain._probe_duplicates

    def gate(conn, events):
        result = probe(conn, events)
        assert conn.txn_state("main") == apsw.SQLITE_TXN_NONE
        with drain._open_connection(db) as other:
            if change == "archive":
                other.execute("UPDATE chunks SET archived_at='gone' WHERE id='original'")
            elif change == "merge":
                dedupe.merge_existing_chunk_content(
                    other,
                    chunk_id="original",
                    incoming={
                        "content": "unrelated violet fog slowly blankets silent woodland trails " * 100,
                        "created_at": WHEN,
                    },
                )
            else:
                drain._apply_watcher(other, watcher("original", TEXT + ("blue" if change == "near" else "")))
        return result

    monkeypatch.setattr(drain, "_probe_duplicates", gate)
    assert run(watcher("incoming")) == 1
    c = apsw.Connection(str(db))
    ids = list(c.execute("SELECT id FROM chunks ORDER BY id"))
    if change in ("exact", "near"):
        assert ids == [("original",)]
        assert c.execute("SELECT mechanism FROM dedupe_audit").fetchone() == (
            "sha256" if change == "exact" else "simhash",
        )
    else:
        assert ids == [("incoming",), ("original",)]


def test_same_file_sees_new_winner_and_moves_hash(queue):
    db, run = queue
    assert run(watcher("one"), watcher("two"), watcher("one", "different"), watcher("three")) == 4
    c = apsw.Connection(str(db))
    assert c.execute("SELECT canonical_chunk_id FROM chunk_id_alias WHERE old_chunk_id='two'").fetchone() == ("one",)
    assert "different" in c.execute("SELECT content FROM chunks WHERE id='one'").fetchone()[0]


def test_busy_next_drain_probes_again(queue, monkeypatch):
    db, run = queue
    lock = apsw.Connection(str(db))
    probe = drain._probe_duplicates
    calls = []

    def gate(conn, events):
        result = probe(conn, events)
        calls.append(result[1][0].hit)
        if len(calls) == 1:
            lock.execute("BEGIN IMMEDIATE")
        return result

    monkeypatch.setattr(drain, "_probe_duplicates", gate)
    assert run(watcher("incoming")) == 0
    drain._apply_watcher(lock, watcher("original"))
    lock.execute("COMMIT")
    assert run() == 1
    assert calls == [None, dedupe.DuplicateHit("original", "sha256", 0)]


def test_lookup_uses_hash_index_and_fetches_only_competitive_text(queue):
    db, _ = queue
    c = apsw.Connection(str(db))
    fields = dedupe.compute_dedupe_fields(TEXT, WHEN)
    c.execute(
        "INSERT INTO chunks(id,content,metadata,source_file,created_at,simhash,simhash_band_0) VALUES('far','irrelevant','{}','test',?,?,?)",
        (WHEN, f"{int(fields.simhash, 16) ^ 65535:016x}", fields.bands[0]),
    )
    sql = []
    c.set_exec_trace(lambda cur, q, args: sql.append(" ".join(q.split())) or True)
    assert dedupe.find_duplicate(c, chunk_id="new", content=TEXT, created_at=WHEN)[0] is None
    assert any("INDEXED BY idx_chunks_dedupe_hash" in q for q in sql)
    assert not any("SELECT content FROM chunks" in q or "simhash, content" in q for q in sql)


def test_missing_schema_retry_probes_again(queue, monkeypatch):
    _, run = queue
    original = drain._probe_duplicates
    calls = []

    def gate(conn, events):
        result = original(conn, events)
        calls.append(result[1][0])
        if len(calls) == 1:
            raise apsw.SQLError("no such table: chunks")
        return result

    monkeypatch.setattr(drain, "_probe_duplicates", gate)
    assert run(dict(kind="store_memory", chunk_id="new", memory_type="note", content=TEXT, created_at=WHEN)) == 1
    assert len(calls) == 2
    assert calls[0] is not calls[1]


def test_unrelated_watcher_searches_finish_before_lock(queue, monkeypatch):
    _, run = queue
    original = drain.find_duplicate
    states = []

    def trace(conn, **kwargs):
        states.append(conn.txn_state("main"))
        return original(conn, **kwargs)

    monkeypatch.setattr(drain, "find_duplicate", trace)
    assert run(watcher("first"), watcher("other", "other words")) == 2
    assert states == [apsw.SQLITE_TXN_READ, apsw.SQLITE_TXN_READ]


def test_same_file_rechecks_moved_winner_before_folding_later_notes(queue):
    db, run = queue
    assert run(watcher("old", "original words"), watcher("other", "other text")) == 2
    assert (
        run(
            watcher("old", "changed"),
            watcher("second", "original words"),
            watcher("alias", "other text"),
            watcher("alias", "original words"),
        )
        == 4
    )
    c = apsw.Connection(str(db))
    assert c.execute("SELECT content FROM chunks WHERE id='second'").fetchone() == ("original words",)
    assert list(
        c.execute("SELECT chunk_id_kept, mechanism FROM dedupe_audit WHERE chunk_id_dropped='alias' ORDER BY rowid")
    ) == [("other", "sha256"), ("other", "alias")]


@pytest.mark.parametrize("action", ["supersede", "rewind"])
def test_same_file_retirement_invalidates_winner(queue, action):
    db, run = queue
    original = dict(watcher("old"), source_file="fixture", conversation_id="chat", source_end_offset=90, queued_at=10)
    assert run(original) == 1
    if action == "supersede":
        retire = dict(
            kind="store_memory",
            chunk_id="new",
            content="replacement",
            memory_type="note",
            supersedes="old",
            created_at=WHEN,
        )
    else:
        retire = dict(
            kind="rewind_archive",
            source_file="fixture",
            conversation_id="chat",
            old_offset=100,
            new_offset=50,
            rewind_detected_at=20,
        )
    assert run(retire, watcher("later")) == 2
    c = apsw.Connection(str(db))
    assert c.execute(
        "SELECT id FROM chunks WHERE id='later' AND superseded_by IS NULL AND archived_at IS NULL"
    ).fetchone() == ("later",)


def test_same_file_shared_band_finds_near_twin(queue):
    db, run = queue
    assert run(watcher("first"), watcher("second", TEXT + "blue")) == 2
    c = apsw.Connection(str(db))
    assert list(c.execute("SELECT id FROM chunks")) == [("first",)]
    assert c.execute("SELECT mechanism FROM dedupe_audit").fetchone() == ("simhash",)


def test_same_file_repeated_id_uses_first_alias(queue):
    db, run = queue
    assert run(watcher("k", "orchard"), watcher("m", "lighthouse")) == 2
    assert run(watcher("x", "orchard"), watcher("x", "lighthouse")) == 2
    c = apsw.Connection(str(db))
    assert list(c.execute("SELECT chunk_id_kept FROM dedupe_audit WHERE chunk_id_dropped='x' ORDER BY rowid")) == [
        ("k",),
        ("k",),
    ]


def test_same_file_existing_alias_sees_reactivated_target(queue):
    db, run = queue
    target = dict(watcher("target", "orchard"), source_end_offset=100, source_file="fixture")
    assert run(target, watcher("alias", "orchard")) == 2
    c = apsw.Connection(str(db))
    c.execute("UPDATE chunks SET archived_at='gone' WHERE id='target'")
    assert run(target, watcher("alias", "lighthouse")) == 2
    assert list(c.execute("SELECT id FROM chunks WHERE archived_at IS NULL")) == [("target",)]


def test_near_lookup_preserves_different_numbers(queue):
    db, run = queue
    prefix = "orchard " * 20
    left, right = prefix + "1", prefix + "2"
    assert dedupe.hamming_distance(dedupe.simhash64(left), dedupe.simhash64(right)) <= dedupe.SIMHASH_THRESHOLD
    assert run(watcher("one", left)) == 1
    assert run(watcher("two", right)) == 1
    assert list(apsw.Connection(str(db)).execute("SELECT id FROM chunks ORDER BY id")) == [("one",), ("two",)]


def test_near_lookup_tie_prefers_oldest(queue):
    db, run = queue
    assert run(watcher("a", TEXT + "blue")) == 1
    c = apsw.Connection(str(db))
    c.execute("""INSERT INTO chunks(id,content,metadata,source_file,created_at,content_type,simhash,simhash_band_0,simhash_band_1,simhash_band_2,simhash_band_3)
        SELECT 'z',content,metadata,source_file,'2026-12-21',content_type,simhash,simhash_band_0,simhash_band_1,simhash_band_2,simhash_band_3 FROM chunks WHERE id='a'""")
    assert run(watcher("incoming")) == 1
    assert c.execute("SELECT chunk_id_kept FROM dedupe_audit").fetchone() == ("z",)
