"""SQLite integrity and routed FTS health checks against scratch databases."""

import sqlite3
from pathlib import Path

import pytest

from brainlayer import backup_daily, chunk_origin_wipe, paths
from brainlayer.vector_store import VectorStore


@pytest.fixture(autouse=True)
def isolated_account(tmp_path, monkeypatch):
    account = tmp_path / "account"
    canonical = account / "canonical.db"
    monkeypatch.setattr(chunk_origin_wipe, "account_home", lambda: account)
    monkeypatch.setattr(chunk_origin_wipe, "live_canonical_db_path", lambda: canonical)
    monkeypatch.setattr(paths, "get_canonical_db_path", lambda: canonical)
    monkeypatch.setattr(paths, "resolve_db_path", lambda: canonical)


@pytest.mark.parametrize("folder", ["stage#1", "stage?1", "stage%20one"])
@pytest.mark.parametrize("relative", [False, True])
def test_pragma_target(tmp_path, monkeypatch, folder, relative):
    monkeypatch.chdir(tmp_path)
    db = tmp_path / folder / "sample.db"
    db.parent.mkdir()
    connect = sqlite3.connect
    conn = connect(db)
    conn.execute("CREATE TABLE sample(value)")
    conn.close()
    opened = []

    def capture(*args, **kwargs):
        connection = connect(*args, **kwargs)
        opened.append(Path(connection.execute("PRAGMA database_list").fetchone()[2]))
        return connection

    monkeypatch.setattr(sqlite3, "connect", capture)
    target = db.relative_to(tmp_path) if relative else db
    assert backup_daily._sqlite_pragma_check(target, "integrity_check") == "ok"
    assert (opened, [p for p in tmp_path.iterdir() if p.name.startswith("stage")]) == ([db], [db.parent])


@pytest.mark.parametrize("pragma", ["quick_check", "integrity_check"])
def test_optional_pragma_target(tmp_path, monkeypatch, pragma):
    monkeypatch.setattr(backup_daily, "_configured_sqlite_check_timeout_seconds", lambda: 5)
    folder = tmp_path / "stage#1?%20"
    folder.mkdir()
    db = folder / "sample.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE sample(value)")
    conn.close()
    assert backup_daily._optional_sqlite_pragma_check(db, pragma) == "ok"
    assert not (tmp_path / "stage").exists()
    db.write_bytes(b"invalid sqlite header" * 10)
    with pytest.raises(RuntimeError, match="file is not a database"):
        backup_daily._optional_sqlite_pragma_check(db, pragma)


def test_optional_pragma_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(backup_daily, "_configured_sqlite_check_timeout_seconds", lambda: 5)
    with pytest.raises(RuntimeError, match="unable to open database file"):
        backup_daily._optional_sqlite_pragma_check(tmp_path / "missing#1", "quick_check")
    assert not (tmp_path / "missing").exists() and not (tmp_path / "missing#1").exists()


def test_optional_pragma_limits(tmp_path, monkeypatch):
    db = tmp_path / "missing"
    monkeypatch.setattr(backup_daily, "_configured_sqlite_check_timeout_seconds", lambda: 0)
    assert backup_daily._optional_sqlite_pragma_check(db, "quick_check") == "skipped"
    monkeypatch.setattr(backup_daily, "_configured_sqlite_check_timeout_seconds", lambda: 5)
    with pytest.raises(ValueError, match="unsupported SQLite check"):
        backup_daily._optional_sqlite_pragma_check(db, "journal_mode")

    def timeout(command, **kwargs):
        assert kwargs["timeout"] == 5
        raise backup_daily.subprocess.TimeoutExpired(command, 5)

    monkeypatch.setattr(backup_daily.subprocess, "run", timeout)
    assert backup_daily._optional_sqlite_pragma_check(db, "quick_check") == "timeout"


def test_missing_pragma_target(tmp_path):
    db = tmp_path / "missing#file"
    with pytest.raises(sqlite3.OperationalError):
        backup_daily._sqlite_pragma_check(db, "quick_check")
    assert not db.exists() and not (tmp_path / "missing").exists()


def test_pragma_guards(tmp_path, monkeypatch):
    db = tmp_path / "ordinary.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE sample(value)")
    conn.executemany("INSERT INTO sample VALUES (?)", ((i,) for i in range(10000)))
    conn.commit()
    conn.close()

    def stop():
        raise RuntimeError("capacity")

    with pytest.raises(RuntimeError, match="capacity"):
        backup_daily._sqlite_pragma_check(db, "integrity_check", capacity_check=stop)
    monkeypatch.setattr(backup_daily, "_backup_interrupt", RuntimeError("interrupted"))
    with pytest.raises(RuntimeError, match="interrupted"):
        backup_daily._sqlite_pragma_check(db, "quick_check")


@pytest.fixture
def store(tmp_path):
    writer = VectorStore(tmp_path / "scratch.db")
    try:
        yield writer
    finally:
        writer.close()


@pytest.mark.parametrize("empty", ["knowledge", "operational"])
def test_fresh_health(store, empty):
    other = "knowledge" if empty == "operational" else "operational"
    store.conn.execute(
        """INSERT INTO chunks(id, content, metadata, source_file, project, content_type, char_count, source, content_class)
           VALUES ('kept', 'text', '{}', 'sample', 'sample', 'assistant_text', 4, 'test', ?)""",
        (other,),
    )
    table = "chunks_fts" if empty == "knowledge" else "chunks_fts_operational"
    reader = VectorStore(store.db_path, readonly=True)
    try:
        matched = reader.check_fts5_health(auto_rebuild=False)
        assert matched["synced"] and matched["desync_pct"] == 0
        store.conn.execute(f"INSERT INTO {table}(content, chunk_id) VALUES ('extra', 'orphan')")
        assert reader.check_fts5_health(auto_rebuild=False) == matched
        result = reader.check_fts5_health(cache_ttl_seconds=0, auto_rebuild=False)
        assert not result["synced"]
        assert result["severity"] == "emergency" and not result["rebuild_triggered"]
        assert result[f"{empty}_desync_pct"] == result["desync_pct"] == 100.0
        assert result[f"{other}_desync_pct"] == 0
        assert reader.check_fts5_health(cache_ttl_seconds=0) == result
        assert store.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (1,)
    finally:
        reader.close()
    repaired = store.check_fts5_health(cache_ttl_seconds=0)
    assert repaired["rebuild_triggered"] and repaired["synced"]
    assert store.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)


@pytest.mark.parametrize(
    "expected, actual, severity, drift",
    [
        (0, 0, "info", 0),
        (100, 99, "info", 1),
        (100, 95, "warning", 5),
        (100, 80, "critical", 20),
        (3, 2, "emergency", 33.33),
    ],
)
def test_thresholds(store, monkeypatch, expected, actual, severity, drift):
    monkeypatch.setattr(store, "_get_fts5_health_counts", lambda: (expected, actual, 0, 0))
    result = store.check_fts5_health(cache_ttl_seconds=0, auto_rebuild=False)
    assert result["severity"] == severity
    assert result["desync_pct"] == drift
    assert result["synced"] == (drift <= 1)
