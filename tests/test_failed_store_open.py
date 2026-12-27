"""A failed constructor must release its own connection even with a live traceback."""

import signal
import subprocess
import sys
from contextlib import closing

import apsw
import pytest

from brainlayer import vector_store as vs
from brainlayer.runtime_store import open_writer_store
from brainlayer.vector_store import VectorStore, temporary_write_busy_timeout_ms


def _writer_available(db):
    code = """
import apsw, sys
conn = apsw.Connection(sys.argv[1])
try:
    conn.execute("BEGIN IMMEDIATE")
except apsw.BusyError:
    print("busy")
else:
    print("free")
"""
    return subprocess.check_output([sys.executable, "-c", code, str(db)], text=True, timeout=10).strip() == "free"


@pytest.mark.parametrize("failure", ["statement", "commit", "busy", "interrupt", "audit"])
def test_failed_attempt_releases_before_backoff_or_raise(tmp_path, monkeypatch, failure):
    db = tmp_path / "scratch.db"
    original = VectorStore._init_db
    attempts = []
    pidfiles = []
    outcomes = []
    error = {"busy": apsw.BusyError, "interrupt": KeyboardInterrupt, "commit": apsw.ConstraintError}.get(
        failure, apsw.SQLError
    )

    if failure == "interrupt":
        VectorStore(db).close()  # Seed the ledger before the interrupted transaction rolls back.
    if failure == "commit":
        configure = vs._configure_writer_pragmas

        def enable_fk(conn):
            configure(conn)
            conn.execute("PRAGMA foreign_keys=ON")

        monkeypatch.setattr(vs, "_configure_writer_pragmas", enable_fk)

    def fail(store):
        original(store)
        attempts.append(store.conn)
        pidfiles.append(store._writer_pidfile_path())
        if failure == "commit":
            store.conn.execute("PRAGMA defer_foreign_keys=ON")
            store.conn.execute("CREATE TABLE parent(id PRIMARY KEY)")
            store.conn.execute("CREATE TABLE child(id REFERENCES parent)")
            store.conn.execute("INSERT INTO child VALUES (1)")
            return
        if failure == "audit":

            def reject_rollback(cursor, sql, bindings):
                if sql == "ROLLBACK":
                    raise OSError("rollback unavailable")
                return True

            store.conn.set_exec_trace(reject_rollback)
        if failure in ("busy", "interrupt"):
            raise error("injected")
        store.conn.execute("SELECT * FROM missing_table")

    def check():
        outcomes.append(_writer_available(db))
        with pytest.raises(apsw.ConnectionClosedError):
            attempts[-1].cursor()

    monkeypatch.setattr(VectorStore, "_init_db", fail)
    monkeypatch.setattr(VectorStore, "_INIT_MAX_RETRIES", 2)
    monkeypatch.setattr(vs, "_sleep", lambda delay: check())
    with pytest.raises(error) as caught:
        VectorStore(db)
    if failure == "commit":
        assert "FOREIGN KEY" in str(caught.value)
        assert any(frame.name == "_record_runtime_ddl_success" for frame in caught.traceback)
    check()
    assert len(attempts) == (2 if failure == "busy" else 1)
    assert all(outcomes)
    assert not pidfiles[-1].exists()
    assert not VectorStore._INIT_DB_LOCKS[db.resolve()].locked()
    with closing(apsw.Connection(str(db))) as conn:
        if failure == "interrupt":
            assert conn.execute("SELECT count(*) FROM migration_events WHERE status='failure'").fetchone() == (0,)
        elif failure != "audit":
            assert conn.execute("SELECT count(*) FROM migration_events WHERE status='failure'").fetchone()[0] == len(
                attempts
            )


def test_failed_open_preserves_sibling_transaction(tmp_path, monkeypatch):
    db = tmp_path / "siblings.db"
    monkeypatch.setattr(VectorStore, "_INIT_MAX_RETRIES", 1)
    monkeypatch.setattr(vs, "_sleep", lambda delay: None)
    with VectorStore(db) as sibling, temporary_write_busy_timeout_ms(1):
        # A healthy reopen can share the snapshot. Force a real schema repair.
        sibling.conn.execute("DROP INDEX idx_chunk_tags_tag")
        sibling.conn.execute("BEGIN IMMEDIATE; CREATE TABLE pending(value); INSERT INTO pending VALUES(42)")
        with pytest.raises(apsw.BusyError):
            VectorStore(db)
        assert not _writer_available(db)
        assert VectorStore._PIDFILE_REFS[sibling._writer_pidfile_path()] == 1
        sibling.conn.execute("COMMIT")
    with closing(apsw.Connection(str(db))) as conn:
        assert conn.execute("SELECT value FROM pending").fetchone() == (42,)


@pytest.mark.parametrize("mode", ["runtime", "legacy", "readonly"])
def test_interrupted_open_releases_handle_and_pidfile(tmp_path, monkeypatch, mode):
    db = tmp_path / "interrupt.db"
    with VectorStore(db) as seed:
        pidfile = seed._writer_pidfile_path()
    handles = []
    interrupt = SystemExit("interrupted")

    def stop(conn):
        handles.append(conn)
        raise interrupt

    monkeypatch.setenv("BRAINLAYER_RUNTIME_STORE", mode)
    monkeypatch.setattr(vs, "_configure_reader_pragmas", stop)
    with pytest.raises(SystemExit) as caught:
        if mode == "readonly":
            VectorStore(db, readonly=True)
        else:
            open_writer_store(db, on_connection=stop)
    assert caught.value is interrupt
    assert not pidfile.exists()
    with pytest.raises(apsw.ConnectionClosedError):
        handles[0].cursor()


def test_broken_reporting_still_rolls_back_and_preserves_error(tmp_path, monkeypatch):
    db = tmp_path / "reporting.db"
    events = []
    original = VectorStore._init_db
    primary = ValueError("original")

    def fail(store):
        original(store)
        store.conn.set_exec_trace(lambda cursor, sql, bindings: events.append(sql) or True)
        raise primary

    def telemetry(store, outcome, *, error):
        events.append((outcome, error, store.conn.in_transaction))
        raise OSError("telemetry")

    def audit(store, exc, *, retryable):
        events.append((exc, retryable, store.conn.in_transaction))
        raise OSError("audit")

    monkeypatch.setattr(VectorStore, "_init_db", fail)
    monkeypatch.setattr(VectorStore, "_finish_init_writer_telemetry", telemetry)
    monkeypatch.setattr(VectorStore, "_record_runtime_ddl_failure", audit)
    with pytest.raises(ValueError, match="^original$") as caught:
        VectorStore(db)
    assert caught.value is primary
    assert caught.traceback[-1].name == "fail"
    assert events == [("error", "ValueError: original", True), (primary, False, True), "ROLLBACK"]
    assert _writer_available(db)


@pytest.mark.parametrize("error", [apsw.BusyError, ValueError])
@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
def test_stop_during_failure_record_aborts_open(tmp_path, monkeypatch, error, stop):
    db = tmp_path / "stop.db"
    original = VectorStore._init_db
    attempts = []

    def fail(store):
        original(store)
        attempts.append((store.conn, store._writer_pidfile_path()))
        raise error("first error")

    def interrupt(audit, *, status, **kwargs):
        assert status == "failure"
        if stop is KeyboardInterrupt:
            signal.raise_signal(signal.SIGINT)
        raise SystemExit

    monkeypatch.setattr(VectorStore, "_init_db", fail)
    monkeypatch.setattr(VectorStore, "_INIT_MAX_RETRIES", 2)
    monkeypatch.setattr(vs, "_sleep", lambda delay: pytest.fail("retried after stop"))
    monkeypatch.setattr(vs.RuntimeDDLAudit, "_insert", interrupt)
    with pytest.raises(stop):
        VectorStore(db)
    [(conn, pidfile)] = attempts
    assert not pidfile.exists()
    with pytest.raises(apsw.ConnectionClosedError):
        conn.cursor()
    assert _writer_available(db)


def test_failed_repair_forces_close_before_releasing_pidfile(tmp_path, monkeypatch):
    db = tmp_path / "repair.db"
    closes = []

    def repair(store, *, rebuild_trigram):
        nonlocal conn, pidfile
        conn = store.conn
        pidfile = store._writer_pidfile_path()
        conn.execute("BEGIN IMMEDIATE")
        store.conn = FailingClose()
        raise ValueError("repair failed")

    class FailingClose:
        def __getattr__(self, name):
            return getattr(conn, name)

        def close(self, *, force=False):
            closes.append((force, pidfile.exists()))
            if not force:
                raise OSError("plain close failed")
            conn.close(force=True)

    conn = pidfile = None
    monkeypatch.setenv("BRAINLAYER_REPAIR", "1")
    monkeypatch.setattr(VectorStore, "repair_fts", repair)
    with pytest.raises(ValueError, match="repair failed"):
        VectorStore(db)
    assert closes == [(False, True), (True, True)]
    assert not pidfile.exists()
    with pytest.raises(apsw.ConnectionClosedError):
        conn.cursor()
    assert _writer_available(db)
