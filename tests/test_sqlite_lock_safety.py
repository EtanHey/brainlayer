"""Nothing BrainLayer does in a writer process may drop the locks SQLite holds for that process.

The locks are read from the kernel by an outside process, not inferred from what a second writer
manages to do: SQLite 3.51 and later refuse to delete a live WAL after this mistake, so on those
versions the outcome looks fine while the lock is already gone.
"""

from __future__ import annotations

import importlib.util
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import apsw
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVED = "Session ownership preserves this exact original text for retrieval and conversation provenance."
# Byte offsets from SQLite's os_unix.c: SHARED_FIRST/SHARED_SIZE, and WAL_WRITE_LOCK in the -shm.
PROBE = """
import errno, fcntl, sys

def held(path, start, length):
    with open(path, "r+b") as handle:
        try:
            fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB, length, start)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            return True
        return False

print(held(sys.argv[1], 0x40000002, 510), held(sys.argv[1] + "-shm", 120, 1))
"""

SECOND_WRITER = """
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1], timeout=30, isolation_level=None)
print(sqlite3.sqlite_version)
conn.execute("INSERT INTO t VALUES ('theirs')")
conn.close()
"""


def held_locks(db_path: Path) -> tuple[bool, bool]:
    """(database file SHARED, WAL write) as an outside process finds them."""
    out = subprocess.run([sys.executable, "-c", PROBE, str(db_path)], capture_output=True, text=True, check=True).stdout
    shared, write = out.split()
    return shared == "True", write == "True"


@pytest.fixture
def writer(tmp_path):
    db_path = tmp_path / "store.db"
    conn = apsw.Connection(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL").fetchone()
    conn.execute("CREATE TABLE t(a)")
    yield db_path, conn
    conn.close()


def test_the_probe_sees_the_locks_and_their_loss(writer):
    db_path, conn = writer
    assert held_locks(db_path) == (True, False)
    conn.execute("BEGIN IMMEDIATE")
    assert held_locks(db_path) == (True, True)
    db_path.open("rb").close()
    assert held_locks(db_path) == (False, True)
    Path(f"{db_path}-shm").open("rb").close()
    assert held_locks(db_path) == (False, False)


@pytest.fixture
def telemetry(monkeypatch, tmp_path):
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY", "1")
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_PATH", str(tmp_path / "telemetry.jsonl"))
    monkeypatch.setenv("BRAINLAYER_WRITER_HEARTBEAT_DIR", str(tmp_path / "heartbeats"))


def test_the_probe_reports_only_contention_as_a_held_lock(writer):
    db_path, _conn = writer
    broken = "import fcntl\ndef lockf(*_args): raise OSError(22, 'not contention')\nfcntl.lockf = lockf\n"
    done = subprocess.run([sys.executable, "-c", broken + PROBE, str(db_path)], capture_output=True, text=True)
    assert done.returncode != 0 and "not contention" in done.stderr and done.stdout == ""


def test_a_writer_span_keeps_the_locks(writer, telemetry):
    from brainlayer.writer_telemetry import start_writer_span

    db_path, conn = writer
    span = start_writer_span(conn, db_path=db_path, producer="test", lane="test", operation="write")
    conn.execute("BEGIN IMMEDIATE")
    assert span.wal_frames_before > 0
    assert held_locks(db_path) == (True, True)
    span.finish("committed")
    assert held_locks(db_path) == (True, True)
    conn.execute("COMMIT")


def test_two_processes_that_both_write_keep_every_row(writer, telemetry):
    """The damage itself. Only a second process on SQLite before 3.51 does it; the lock tests fail on any version."""
    from brainlayer.writer_telemetry import start_writer_span

    db_path, conn = writer
    wal = Path(f"{db_path}-wal")
    live = wal.stat().st_ino
    for number in range(5):
        span = start_writer_span(conn, db_path=db_path, producer="test", lane="test", operation="write")
        conn.execute("INSERT INTO t VALUES ('ours')")
        span.finish("committed")
        version = subprocess.run(
            [sys.executable, "-c", SECOND_WRITER, str(db_path)], capture_output=True, text=True, check=True
        ).stdout.strip()
        kept = wal.exists() and wal.stat().st_ino == live
        assert kept, f"round {number}: the second process (SQLite {version}) removed the WAL this one is writing to"
    fresh = sqlite3.connect(db_path)
    assert fresh.execute("SELECT a, count(*) FROM t GROUP BY a ORDER BY a").fetchall() == [("ours", 5), ("theirs", 5)]
    assert fresh.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    fresh.close()


@pytest.mark.parametrize("page_size", [512, 4096, 65536])
def test_wal_frames_are_counted_from_the_wal_header(tmp_path, page_size):
    from brainlayer.writer_telemetry import _wal_metrics

    db_path = tmp_path / "store.db"
    assert _wal_metrics(db_path) == (0, 0)
    # sqlite3, not apsw: vector_store installs an apsw hook that turns WAL on before a page size can be set.
    conn = sqlite3.connect(db_path)
    conn.execute(f"PRAGMA page_size={page_size}")
    conn.execute("PRAGMA journal_mode=WAL").fetchone()
    conn.execute("CREATE TABLE t(a)")
    size, frames = _wal_metrics(db_path)
    assert frames > 0 and size == 32 + frames * (page_size + 24)
    conn.close()


def archive_entry(tmp_path):
    return {
        "type": "assistant",
        "message": {"role": "assistant", "content": ARCHIVED},
        "timestamp": "2026-12-24T12:00:00Z",
        "_source_file": str(tmp_path / "projects/alpha/session.jsonl"),
        "_line_end_offset": 456,
        "_archive_reconciliation": True,
    }


def test_an_archive_reread_keeps_the_direct_writers_locks(tmp_path):
    """sqlite3 and apsw are separate SQLite libraries: closing one connection drops the other's locks."""
    from brainlayer.vector_store import VectorStore
    from brainlayer.watcher_bridge import create_flush_callback

    db_path = tmp_path / "store.db"
    with VectorStore(db_path) as store:
        assert create_flush_callback(db_path, arbitrated=False)([archive_entry(tmp_path)]) == {
            archive_entry(tmp_path)["_source_file"]: 456
        }
        assert held_locks(db_path)[0]
        store.conn.execute("BEGIN IMMEDIATE")
        assert held_locks(db_path) == (True, True)
        store.conn.execute("ROLLBACK")


@pytest.mark.parametrize("failure", ["interrupt before COMMIT", "ROLLBACK fails"])
def test_an_archive_reread_never_confirms_its_own_uncommitted_row(tmp_path, monkeypatch, failure):
    """The reread shares the writer's connection, so it also sees what that connection has not committed."""
    from brainlayer import drain
    from brainlayer.watcher_bridge import create_flush_callback

    db_path = tmp_path / "store.db"
    entry = archive_entry(tmp_path)
    flush = create_flush_callback(db_path, arbitrated=False)
    held = []

    def fail(conn, *_args):
        held.append(conn)
        if failure == "interrupt before COMMIT":
            raise KeyboardInterrupt
        conn.authorizer = lambda op, first, *_rest: (
            apsw.SQLITE_DENY if (op, first) == (apsw.SQLITE_TRANSACTION, "ROLLBACK") else apsw.SQLITE_OK
        )
        raise OSError("liveness write failed")

    with monkeypatch.context() as patch:
        patch.setattr(drain, "_record_watcher_liveness", fail)
        with pytest.raises((KeyboardInterrupt, OSError)):
            flush([entry])
    held[0].authorizer = None
    assert held[0].in_transaction and held[0].execute("SELECT count(*) FROM chunks").fetchone() == (1,)
    with pytest.raises(OSError, match="checkpoint held"):
        flush([entry])
    held.clear()
    flush.close()
    fresh = apsw.Connection(str(db_path))
    assert fresh.execute("SELECT count(*) FROM chunks").fetchone() == (0,)
    fresh.close()


def test_the_rehearsal_snapshot_keeps_the_direct_writers_locks(tmp_path):
    from brainlayer.vector_store import VectorStore

    spec = importlib.util.spec_from_file_location("rehearse_1661_locks", ROOT / "scripts/rehearse_1661.py")
    rehearsal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rehearsal)
    db_path = tmp_path / "store.db"
    with VectorStore(db_path):
        summary, rows = rehearsal.snapshot(db_path)
        assert held_locks(db_path)[0]
    assert (summary["integrity"], summary["foreign_keys"], summary["count"], rows) == ([("ok",)], [], 0, [])


@pytest.mark.parametrize(
    "read",
    [
        "open(path, 'rb').close()",
        "os.close(os.open(path, os.O_RDONLY))",
        "Path(path).read_bytes()",
        "shutil.copyfile(path, path + '.copy')",
        "open(path + '-shm', 'rb').close()",
        "os.symlink(path, path + '.link'); open(path + '.link', 'rb').close()",
        "os.symlink(path + '-shm', path + '.link'); open(path + '.link', 'rb').close()",
    ],
)
def test_the_suite_catches_a_raw_read_added_to_product_code(writer, read):
    from tests.conftest import _SqliteLockGuard

    db_path, _conn = writer
    scope = {"os": __import__("os"), "Path": Path, "shutil": shutil, "path": str(db_path)}
    exec(  # skipcq: PYL-W0122 - gives the read a src/ file name, which is what the guard looks at
        compile(f"try:\n    {read}\nexcept Exception:\n    pass", str(ROOT / "src/brainlayer/added.py"), "exec"), scope
    )
    hits, _SqliteLockGuard.hits[:] = list(_SqliteLockGuard.hits), []
    assert len(hits) == 1 and "src/brainlayer/added.py:2" in hits[0]


def test_the_guard_allows_what_cannot_drop_a_lock(writer, tmp_path):
    from tests.conftest import _SqliteLockGuard

    db_path, _conn = writer
    other = tmp_path / "closed.db"
    other.write_bytes(b"x")
    Path(f"{other}-shm").write_bytes(b"x")
    code = "os.stat(path); open(path + '-wal', 'rb').close(); open(other, 'rb').close()"
    exec(  # skipcq: PYL-W0122 - gives the read a src/ file name, which is what the guard looks at
        compile(code, str(ROOT / "src/brainlayer/added.py"), "exec"),
        {"os": __import__("os"), "path": str(db_path), "other": str(other)},
    )
    db_path.open("rb").close()  # a test may; only product code is held to it
    assert _SqliteLockGuard.hits == []


def test_the_guard_ignores_an_open_file_that_is_not_a_database(tmp_path):
    from tests.conftest import _SqliteLockGuard

    path = tmp_path / "notes"
    Path(f"{path}-shm").touch()
    with path.open("wb"):
        exec(  # skipcq: PYL-W0122 - gives the read a src/ file name, which is what the guard looks at
            compile("open(path, 'rb').close()", str(ROOT / "src/brainlayer/added.py"), "exec"), {"path": str(path)}
        )
    hits, _SqliteLockGuard.hits[:] = list(_SqliteLockGuard.hits), []
    assert hits == []


@pytest.fixture(scope="module")
def raw_open_during_setup():
    from tests.conftest import _SqliteLockGuard

    _SqliteLockGuard.hits.append("module setup")


def test_a_raw_open_during_setup_is_still_reported(raw_open_during_setup):
    from tests.conftest import _SqliteLockGuard

    hits, _SqliteLockGuard.hits[:] = list(_SqliteLockGuard.hits), []
    assert hits == ["module setup"]


@pytest.mark.parametrize(("test_body", "status"), [("pass", 1), ("raise KeyboardInterrupt", 2)])
def test_a_raw_open_after_the_last_test_fails_the_session(tmp_path, test_body, status):
    """No later test is left to report it, so the end of the session does; an earlier failure keeps its status."""
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_probe.py").write_text(
        f"""
import apsw, pytest

@pytest.fixture(scope="session")
def closes_a_raw_handle_last(tmp_path_factory):
    yield
    path = str(tmp_path_factory.mktemp("store") / "store.db")
    conn = apsw.Connection(path)
    conn.execute("PRAGMA journal_mode=WAL").fetchone()
    conn.execute("CREATE TABLE t(a)")
    exec(compile("open(path, 'rb').close()", {str(ROOT / "src/brainlayer/added.py")!r}, "exec"), {{"path": path}})
    conn.close()

def test_passing(closes_a_raw_handle_last):
    {test_body}
"""
    )
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-q", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == status, done.stdout + done.stderr
    assert "src/brainlayer/added.py:1 opened" in done.stdout
