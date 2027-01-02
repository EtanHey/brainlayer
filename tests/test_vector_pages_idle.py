"""Idle page learning on a single invented block, without a running helper."""

import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import apsw
import pytest
import sqlite_vec

import brainlayer
from brainlayer import brainbar_hybrid_helper as helper_module
from brainlayer import vector_pages as pages
from brainlayer.mcp import _shared


@pytest.fixture
def idle(tmp_path, monkeypatch):
    assert Path(brainlayer.__file__).resolve().parent == Path(__file__).resolve().parents[1] / "src/brainlayer"
    if not pages._learning_supported():
        pytest.skip("Requires read-only WAL learning")
    monkeypatch.setattr(pages, "_pages", None)
    monkeypatch.setattr(pages, "_refusals", set())
    path = tmp_path / "invented.db"
    writer = apsw.Connection(str(path))
    writer.pragma("journal_mode", "wal")
    writer.pragma("wal_autocheckpoint", 0)
    writer.execute("CREATE TABLE notes(id INTEGER PRIMARY KEY)")
    reader = apsw.Connection(str(path), flags=apsw.SQLITE_OPEN_READONLY)
    for conn in (writer, reader):
        conn.enable_load_extension(True)
        conn.load_extension(sqlite_vec.loadable_path())
        conn.enable_load_extension(False)
    helper = helper_module.HybridSearchHelper(tmp_path / "unused.sock", path)
    helper._next_learning = 0
    looks = []

    def cursor():
        looks.append(1)
        return reader.cursor()

    monkeypatch.setattr(_shared, "_get_search_vector_store", lambda: SimpleNamespace(_read_cursor=cursor))
    try:
        yield helper, writer, reader, looks
    finally:
        reader.close()
        writer.close()


def _populate(writer):
    writer.execute("CREATE VIRTUAL TABLE chunk_vectors USING vec0(chunk_id TEXT PRIMARY KEY, embedding FLOAT[1024])")
    with writer:
        writer.executemany("INSERT INTO chunk_vectors VALUES (?, ?)", [(str(i), bytes([i]) * 4096) for i in range(4)])
    writer.wal_checkpoint(mode=apsw.SQLITE_CHECKPOINT_TRUNCATE)


def test_fresh_store_waits_quietly_but_incomplete_layout_warns(idle, caplog):
    helper, writer, reader, looks = idle
    helper._learn_vector_pages()
    helper._learn_vector_pages()
    assert len(looks) == 1 and pages.read(reader.cursor(), ["2"]) == {}
    assert "layout" not in caplog.text
    writer.execute("CREATE TABLE chunk_vectors(id INTEGER)")
    assert pages.learn_idle(reader.cursor(), 1) == (0, False)
    assert "(layout)" in caplog.text


def test_search_cut_resumes_in_next_free_gap_then_sleeps(idle, monkeypatch):
    helper, writer, reader, looks = idle
    _populate(writer)
    helper._learn_vector_pages()
    assert pages.read(reader.cursor(), ["2"]) == {"2": bytes([2]) * 4096}
    monkeypatch.setattr(pages, "_MAX_FRAMES", 2)
    for i in range(5):
        writer.execute("INSERT INTO notes VALUES (?)", (i,))
    assert pages.read(reader.cursor(), ["2"]) == {}
    assert pages._pages.cut
    helper._server = object()
    monkeypatch.setattr(helper_module, "select", SimpleNamespace(select=lambda *_: ([1], [], [])))
    helper._learn_vector_pages()
    assert len(looks) == 1
    helper._server = None
    helper._learn_vector_pages()
    assert pages._pages.settled == 2
    helper._learn_vector_pages()
    assert pages._pages.settled == 4
    helper._learn_vector_pages()
    assert pages.read(reader.cursor(), ["2"]) == {"2": bytes([2]) * 4096}
    helper._learn_vector_pages()
    assert len(looks) == 4


def test_follow_failure_defers_block_until_next_pass(idle, monkeypatch, caplog):
    helper, writer, reader, looks = idle
    _populate(writer)

    def broken(*args):
        raise RuntimeError("invented")

    with monkeypatch.context() as patch:
        patch.setattr(pages, "_follow", broken)
        helper._learn_vector_pages()
        helper._learn_vector_pages()
        assert len(looks) == 1 and pages.read(reader.cursor(), ["2"]) == {}
        assert list(pages._pages.todo) == [1]
        assert "RuntimeError" in caplog.text
    assert pages.learn_idle(reader.cursor(), 1) == (1, False)
    assert pages.read(reader.cursor(), ["2"]) == {"2": bytes([2]) * 4096}


def test_follow_warnings_track_block_and_reason_until_success_or_log_restart(idle, monkeypatch, caplog):
    helper, writer, reader, looks = idle
    _populate(writer)
    writer.execute("INSERT INTO notes VALUES (1)")
    attempts = []
    follow = pages._follow

    def fail(error=IndexError):
        def broken(conn, state, block):
            attempts.append(block)
            raise error()

        monkeypatch.setattr(pages, "_follow", broken)
        helper._next_learning = 0
        helper._learn_vector_pages()
        helper._learn_vector_pages()  # still asleep

    def warnings():
        return [r.args for r in caplog.records if r.name == pages.__name__ and "deferred block" in r.msg]

    for _ in range(11):
        fail()
    print(f"due looks={len(looks)} attempts={len(attempts)} warnings={len(warnings())}")
    assert len(looks) == 11 and attempts == [1] * 11
    assert len(warnings()) == 1
    fail(ValueError)
    fail()
    assert warnings() == [(1, "IndexError"), (1, "ValueError")]

    old_salt = pages._pages.salt
    writer.wal_checkpoint(mode=apsw.SQLITE_CHECKPOINT_TRUNCATE)
    writer.execute("INSERT INTO notes VALUES (2)")
    fail()
    fail()
    assert pages._pages.salt != old_salt
    assert warnings()[2:] == [(1, "IndexError")]

    monkeypatch.setattr(pages, "_follow", follow)
    assert pages.learn_idle(reader.cursor(), 1) == (1, False)
    assert pages.read(reader.cursor(), ["2"]) == {"2": bytes([2]) * 4096}
    with monkeypatch.context() as patch:
        patch.setattr(pages, "_file_pages", lambda *_: b"")
        assert pages.read(reader.cursor(), ["2"]) == {}  # invalidated, needs learning again
    fail()
    pages._pages.todo.append(2)  # simulate a second queued block without another 4 MiB blob
    fail()
    fail()
    assert attempts[-3:] == [1, 1, 2]
    assert warnings()[3:] == [(1, "IndexError"), (2, "IndexError")]


def test_matched_idle_look(idle, monkeypatch):
    helper, writer, reader, looks = idle
    _populate(writer)
    helper._learn_vector_pages()
    assert len(pages._pages.blocks) == 1
    statements = []
    reader.set_exec_trace(lambda _, sql, bindings: statements.append(sql) or True)
    monkeypatch.setattr(pages, "_follow", lambda *_: pytest.fail("repeated block"))
    helper._next_learning = 0
    tracemalloc.start()
    try:
        start = time.perf_counter_ns()
        helper._learn_vector_pages()
        elapsed = time.perf_counter_ns() - start
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    print(f"one due idle look: {len(statements)} SQL, 0 follows, {elapsed} ns, {current} retained, {peak} peak bytes")
    assert len(looks) == 2 and statements


@pytest.mark.parametrize("failure", ["unpublished", "reader"])
def test_cut_does_not_spin_when_learning_cannot_progress(idle, monkeypatch, caplog, failure):
    helper, writer, reader, looks = idle
    _populate(writer)
    helper._learn_vector_pages()
    monkeypatch.setattr(pages, "_MAX_FRAMES", 2)
    for i in range(5):
        writer.execute("INSERT INTO notes VALUES (?)", (i,))
    if failure == "unpublished":
        monkeypatch.setattr(pages, "_published", lambda conn: (b"", 0))
    assert pages.read(reader.cursor(), ["2"]) == {}
    assert pages._pages.cut

    def unavailable():
        looks.append(1)
        raise OSError("invented reader failure")

    if failure == "reader":
        monkeypatch.setattr(_shared, "_get_search_vector_store", unavailable)
    helper._learn_vector_pages()
    assert len(looks) == 2
    assert ("OSError" in caplog.text) == (failure == "reader")
    for _ in range(3):
        assert pages.read(reader.cursor(), ["2"]) == {}
        helper._learn_vector_pages()
    assert len(looks) == 2
