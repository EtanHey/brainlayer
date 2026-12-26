from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import apsw
import pytest


def _configure_paths(monkeypatch, tmp_path: Path, *, enabled: bool = True) -> tuple[Path, Path]:
    log_path = tmp_path / "logs" / "writer-telemetry.jsonl"
    heartbeat_dir = tmp_path / "heartbeats"
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY", "1" if enabled else "0")
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_PATH", str(log_path))
    monkeypatch.setenv("BRAINLAYER_WRITER_HEARTBEAT_DIR", str(heartbeat_dir))
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_MAX_BYTES", "1048576")
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_BACKUPS", "2")
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_HEARTBEAT_INTERVAL_MS", "10")
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_FTS_SAMPLE_TTL_SECONDS", "0")
    return log_path, heartbeat_dir


def _events(log_path: Path) -> list[dict]:
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]


def _strict_summary(path: Path) -> dict:
    def reject_constant(value):
        raise ValueError(f"non-JSON numeric constant: {value}")

    return json.loads(path.read_text(), parse_constant=reject_constant)


def test_sql_fingerprint_is_stable_and_does_not_expose_literals():
    from brainlayer.writer_telemetry import fingerprint_sql

    first = fingerprint_sql(" INSERT  INTO chunks(content) VALUES ('private-one') ")
    second = fingerprint_sql("INSERT INTO chunks(content)\nVALUES ('private-two')")

    assert first.digest == second.digest
    assert first.normalized == "INSERT INTO chunks(content) VALUES (?)"
    assert "private" not in first.normalized


def test_append_event_rotates_at_configured_size(tmp_path, monkeypatch):
    from brainlayer.writer_telemetry import append_event

    log_path, _heartbeat_dir = _configure_paths(monkeypatch, tmp_path)
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_MAX_BYTES", "180")

    assert append_event({"event": "one", "payload": "x" * 120}) is True
    assert append_event({"event": "two", "payload": "y" * 120}) is True

    assert log_path.exists()
    assert log_path.with_name("writer-telemetry.jsonl.1").exists()
    assert json.loads(log_path.read_text(encoding="utf-8"))["event"] == "two"


def test_append_event_is_fail_open_when_sink_is_unwritable(tmp_path, monkeypatch):
    from brainlayer.writer_telemetry import append_event

    blocker = tmp_path / "not-a-directory"
    blocker.write_text("block", encoding="utf-8")
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY", "1")
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_PATH", str(blocker / "writer-telemetry.jsonl"))

    assert append_event({"event": "must-not-break-writer"}) is False


def test_writer_span_emits_start_end_metrics_and_clears_heartbeat(tmp_path, monkeypatch):
    from brainlayer.writer_telemetry import writer_span

    log_path, heartbeat_dir = _configure_paths(monkeypatch, tmp_path)
    db_path = tmp_path / "brainlayer.db"
    conn = apsw.Connection(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY, content TEXT)")
    conn.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(content)")

    with writer_span(
        conn,
        db_path=db_path,
        producer="index",
        lane="batch",
        operation="upsert_chunks",
        rows_planned=1,
    ) as span:
        heartbeat_files = list(heartbeat_dir.glob("writer-txn-*.json"))
        assert len(heartbeat_files) == 1
        active = json.loads(heartbeat_files[0].read_text(encoding="utf-8"))
        assert active["active_transactions"][0]["producer"] == "index"
        assert active["active_transactions"][0]["txn_started_monotonic"] > 0

        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO chunks VALUES (?, ?)", ("one", "hello"))
        conn.execute("INSERT INTO chunks_fts(content) VALUES (?)", ("hello",))
        conn.execute("COMMIT")
        span.commit(rows_touched=1)

    assert list(heartbeat_dir.glob("writer-txn-*.json")) == []
    events = _events(log_path)
    assert [event["event"] for event in events] == ["txn_started", "txn_finished"]
    finished = events[-1]
    assert finished["producer"] == "index"
    assert finished["lane"] == "batch"
    assert finished["operation"] == "upsert_chunks"
    assert finished["outcome"] == "commit"
    assert finished["duration_ms"] >= 0
    assert finished["rows_planned"] == 1
    assert finished["rows_touched"] >= 1
    assert finished["executor_pid"] > 0
    assert finished["wal_bytes_before"] >= 0
    assert finished["wal_bytes_after"] >= 0
    assert finished["wal_frames_before"] >= 0
    assert finished["wal_frames_after"] >= 0
    assert "chunks_fts" in finished["fts_segments"]
    assert any(statement["normalized_sql"].startswith("INSERT INTO chunks") for statement in finished["statements"])
    assert all(statement["max_duration_ms"] >= 0 for statement in finished["statements"])


def kernel_says_store_is_open(db_path) -> bool:
    """Ask the kernel, from another process, for the lock SQLite holds on an open store.

    What follows from a lost lock depends on the SQLite version; the lock itself does not.
    """
    code = (
        "import fcntl, os, struct, sys\n"
        "fd = os.open(sys.argv[1], os.O_RDWR)\n"
        "mac = sys.platform == 'darwin'\n"
        "layout, kind = ('qqihh', 3) if mac else ('hhqqi4x', 0)\n"
        "shared = (0x40000002, 510)\n"  # SQLite's SHARED range
        "want = (*shared, 0, fcntl.F_WRLCK, 0) if mac else (fcntl.F_WRLCK, 0, *shared, 0)\n"
        "answer = struct.unpack(layout, fcntl.fcntl(fd, fcntl.F_GETLK, struct.pack(layout, *want)))\n"
        "print('free' if answer[kind] == fcntl.F_UNLCK else 'held')\n"
    )
    asked = subprocess.run([sys.executable, "-c", code, str(db_path)], capture_output=True, text=True, check=True)
    return asked.stdout.strip() == "held"


def test_measuring_the_wal_keeps_the_open_transaction_exclusive(tmp_path):
    """Closing any descriptor on the database file drops SQLite's own locks on it."""
    from brainlayer.writer_telemetry import _wal_metrics

    db_path = tmp_path / "store.db"
    conn = apsw.Connection(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t(a)")
    assert kernel_says_store_is_open(db_path)
    size, frames = _wal_metrics(db_path)
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    assert frames > 0 and size == 32 + frames * (page_size + 24)
    assert kernel_says_store_is_open(db_path)

    conn.execute("BEGIN IMMEDIATE")
    write = "import sqlite3, sys; c = sqlite3.connect(sys.argv[1], timeout=0); c.execute('INSERT INTO t VALUES(1)'); c.commit()"
    # The first outsider is refused either way, but on leaving it would delete the live WAL.
    for _ in range(2):
        command = [sys.executable, "-c", write, str(db_path)]
        outsider = subprocess.run(command, capture_output=True, text=True, check=False)
        assert "database is locked" in outsider.stderr
    conn.execute("COMMIT")
    assert conn.execute("SELECT count(*) FROM t").fetchone() == (0,)
    conn.close()
    assert not kernel_says_store_is_open(db_path)  # the question can be answered with no


def test_finishing_span_wins_race_with_stale_heartbeat_flush(tmp_path, monkeypatch):
    import brainlayer.writer_telemetry as writer_telemetry

    _log_path, heartbeat_dir = _configure_paths(monkeypatch, tmp_path)
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_HEARTBEAT_INTERVAL_MS", "1000")
    db_path = tmp_path / "brainlayer.db"
    conn = apsw.Connection(str(db_path))
    conn.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY)")
    span = writer_telemetry.start_writer_span(
        conn,
        db_path=db_path,
        producer="index",
        lane="batch",
        operation="upsert_chunks",
    )
    heartbeat_path = next(heartbeat_dir.glob("writer-txn-*.json"))
    stale_flush_entered = threading.Event()
    release_stale_flush = threading.Event()
    finish_returned = threading.Event()
    original_atomic_write = writer_telemetry._atomic_write_json

    def delayed_atomic_write(path, payload):
        stale_flush_entered.set()
        assert release_stale_flush.wait(3.0)
        return original_atomic_write(path, payload)

    monkeypatch.setattr(writer_telemetry, "_atomic_write_json", delayed_atomic_write)
    stale_flush = threading.Thread(target=writer_telemetry._flush_heartbeat, args=(heartbeat_path,))
    stale_flush.start()
    assert stale_flush_entered.wait(1.0)

    def finish_span() -> None:
        span.finish("commit")
        finish_returned.set()

    finisher = threading.Thread(target=finish_span)
    finisher.start()
    finish_returned.wait(0.1)
    release_stale_flush.set()
    stale_flush.join(timeout=3.0)
    finisher.join(timeout=3.0)

    assert not stale_flush.is_alive()
    assert not finisher.is_alive()
    assert not heartbeat_path.exists()
    conn.close()


def test_writer_span_records_rollback_without_masking_writer_result(tmp_path, monkeypatch):
    from brainlayer.writer_telemetry import writer_span

    log_path, heartbeat_dir = _configure_paths(monkeypatch, tmp_path)
    db_path = tmp_path / "brainlayer.db"
    conn = apsw.Connection(str(db_path))
    conn.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY)")

    with writer_span(
        conn,
        db_path=db_path,
        producer="mcp",
        lane="interactive",
        operation="store_memory",
    ) as span:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO chunks VALUES ('rolled-back')")
        conn.execute("ROLLBACK")
        span.rollback(error="synthetic")

    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone() == (0,)
    assert list(heartbeat_dir.glob("writer-txn-*.json")) == []
    finished = _events(log_path)[-1]
    assert finished["outcome"] == "rollback"
    assert finished["error"] == "synthetic"


def test_writer_span_is_noop_when_disabled(tmp_path, monkeypatch):
    from brainlayer.writer_telemetry import writer_span

    log_path, heartbeat_dir = _configure_paths(monkeypatch, tmp_path, enabled=False)
    db_path = tmp_path / "brainlayer.db"
    conn = apsw.Connection(str(db_path))
    conn.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY)")

    with writer_span(
        conn,
        db_path=db_path,
        producer="index",
        lane="batch",
        operation="upsert_chunks",
    ) as span:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO chunks VALUES ('one')")
        conn.execute("COMMIT")
        span.commit(rows_touched=1)

    assert not log_path.exists()
    assert not heartbeat_dir.exists()


def test_writer_span_preserves_existing_exec_trace(tmp_path, monkeypatch):
    from brainlayer.writer_telemetry import writer_span

    _configure_paths(monkeypatch, tmp_path)
    db_path = tmp_path / "brainlayer.db"
    conn = apsw.Connection(str(db_path))
    conn.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY)")
    traced: list[str] = []

    def trace(_cursor, statement, _bindings):
        traced.append(str(statement))
        return True

    conn.setexectrace(trace)
    with writer_span(
        conn,
        db_path=db_path,
        producer="index",
        lane="batch",
        operation="upsert_chunks",
    ) as span:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO chunks VALUES ('one')")
        conn.execute("COMMIT")
        span.commit(rows_touched=1)

    assert any("INSERT INTO chunks" in statement for statement in traced)
    assert conn.getexectrace() is trace


def test_fts_sampling_skips_missing_shadow_tables_without_sqlite_errors(tmp_path, monkeypatch, caplog):
    import brainlayer.vector_store  # noqa: F401 - installs the production APSW log callback
    from brainlayer.writer_telemetry import writer_span

    _configure_paths(monkeypatch, tmp_path)
    db_path = tmp_path / "empty.db"
    conn = apsw.Connection(str(db_path))

    with writer_span(
        conn,
        db_path=db_path,
        producer="vector_store",
        lane="maintenance",
        operation="init",
    ) as span:
        conn.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY)")
        span.complete()

    assert "no such table" not in caplog.text.lower()


def test_daily_summary_survives_raw_rotation_and_keeps_seven_complete_days(tmp_path, monkeypatch):
    from brainlayer.writer_telemetry import append_event

    log_path, _ = _configure_paths(monkeypatch, tmp_path)
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_MAX_BYTES", "300")
    for day in range(1, 10):
        for duration in (10, 100, 1000):
            assert append_event(
                {
                    "event": "txn_finished",
                    "finished_at": f"2026-10-{day:02}T12:00:00+00:00",
                    "producer": "drain",
                    "lane": "realtime",
                    "outcome": "commit",
                    "duration_ms": duration,
                    "lock_wait_ms": 2,
                    "lock_held_ms": duration - 2,
                }
            )
    summaries = sorted(log_path.parent.glob("writer-telemetry-summary-*.json"))
    assert len(summaries) == 8  # current UTC day plus seven complete dates
    assert summaries[0].name == "writer-telemetry-summary-2026-10-02.json"
    for path in summaries:
        summary = json.loads(path.read_text())
        group = summary["groups"]["drain|realtime|commit"]
        assert group["count"] == 3
        assert group["duration_ms"]["max"] == 1000
        assert group["duration_ms"]["sum"] == 1110
        assert sum(group["lock_held_ms"]["histogram"].values()) == 3
        assert path.stat().st_size < 65536
    assert len(list(log_path.parent.glob("writer-telemetry.jsonl*"))) <= 3


@pytest.mark.parametrize(
    "summary",
    [
        "not-json",
        "[]",
        "{}",
        '{"groups": []}',
        '{"groups": null}',
        '{"schema_version": 1, "groups": {"drain|realtime|commit": []}}',
    ],
)
def test_rollup_recovers_malformed_summary_without_losing_raw_append(tmp_path, monkeypatch, summary):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    log.parent.mkdir(parents=True)
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    target.write_text(summary)
    event = {
        "event": "txn_finished",
        "finished_at": "2026-10-23T12:00:00+00:00",
        "producer": "drain",
        "lane": "realtime",
        "outcome": "commit",
        "duration_ms": 10,
    }
    assert append_event(event) is True
    assert _events(log)[-1]["duration_ms"] == 10
    assert json.loads(target.read_text())["groups"]["drain|realtime|commit"]["duration_ms"]["count"] == 1


@pytest.mark.parametrize("failure", ["read", "read-eio", "write"])
def test_derived_summary_io_failure_does_not_deny_successful_raw_append(tmp_path, monkeypatch, failure):
    import brainlayer.writer_telemetry as telemetry

    log, _ = _configure_paths(monkeypatch, tmp_path)
    log.parent.mkdir(parents=True)
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    stored = '{"schema_version":1,"groups":{"drain|realtime|commit":{"count":7}}}'
    target.write_text(stored)
    original = Path.read_text

    def read(path, *args, **kwargs):
        if path == target:
            if failure == "read-eio":
                raise OSError(5, "disposable summary I/O failure")
            raise PermissionError("disposable summary read failure")
        return original(path, *args, **kwargs)

    if failure.startswith("read"):
        monkeypatch.setattr(Path, "read_text", read)
    else:
        monkeypatch.setattr(telemetry, "_atomic_write_json", lambda *_: False)
    assert telemetry.append_event({"event": "txn_finished", "finished_at": "2026-10-23T12:00:00+00:00"}) is True
    assert _events(log)[-1]["event"] == "txn_finished"
    assert original(target) == stored


@pytest.mark.parametrize("finished_at", ["invalid", "2026-99-99", 42, ["2026-10-23"], {"date": "2026-10-23"}])
def test_invalid_rollup_timestamp_preserves_raw_append_and_existing_summaries(tmp_path, monkeypatch, finished_at):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    log.parent.mkdir(parents=True)
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    stored = '{"schema_version":2,"groups":[],"future":"preserve these bytes"}'
    target.write_text(stored)
    event = {"event": "txn_finished", "finished_at": finished_at, "duration_ms": 10}
    result = append_event(event)
    assert _events(log)[-1]["finished_at"] == finished_at
    assert result is True
    assert target.read_text() == stored
    assert list(log.parent.glob("writer-telemetry-summary-*.json")) == [target]


@pytest.mark.parametrize("value", [10**400, -(10**400), True], ids=["oversized", "negative", "boolean"])
def test_invalid_incoming_metric_is_absent_without_denying_raw_append(tmp_path, monkeypatch, value):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    result = append_event({"event": "txn_finished", "finished_at": "2026-10-23T12:00:00+00:00", "duration_ms": value})
    assert _events(log)[-1]["duration_ms"] == value
    assert result is True
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    assert json.loads(target.read_text())["groups"]["unknown|unknown|unknown"] == {"count": 1}


def test_rollup_retention_preserves_unknown_names_and_prunes_only_old_dated_summaries(tmp_path, monkeypatch):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    log.parent.mkdir(parents=True)
    unknown = log.with_name("writer-telemetry-summary-xxxx-xx-xx.json")
    unknown.write_text("private unrelated bytes")
    old = log.with_name("writer-telemetry-summary-2026-10-01.json")
    old.write_text('{"schema_version":1,"groups":{}}')
    assert append_event({"event": "txn_finished", "finished_at": "2026-10-23T12:00:00+00:00"}) is True
    assert unknown.read_text() == "private unrelated bytes"
    assert not old.exists()


@pytest.mark.parametrize(
    "group",
    [
        {"count": "invalid"},
        {"count": 1, "duration_ms": {"count": "invalid", "sum": 0, "max": 0, "histogram": {}}},
        {"count": 1, "duration_ms": {"count": 1, "sum": 0, "max": 0, "histogram": []}},
    ],
)
def test_rollup_validates_group_and_metric_shapes(tmp_path, monkeypatch, group):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    log.parent.mkdir(parents=True)
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    target.write_text(json.dumps({"schema_version": 1, "groups": {"drain|realtime|commit": group}}))
    assert append_event(
        {
            "event": "txn_finished",
            "finished_at": "2026-10-23T12:00:00+00:00",
            "producer": "drain",
            "lane": "realtime",
            "outcome": "commit",
            "duration_ms": 10,
        }
    )
    assert json.loads(target.read_text())["groups"]["drain|realtime|commit"]["duration_ms"]["count"] == 1


def test_rollup_preserves_unsupported_summary_schema(tmp_path, monkeypatch):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    log.parent.mkdir(parents=True)
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    original = '{"schema_version":2,"groups":[],"future":"preserve these bytes"}'
    target.write_text(original)
    assert append_event({"event": "txn_finished", "finished_at": "2026-10-23T12:00:00+00:00"})
    assert target.read_text() == original


@pytest.fixture
def finite_integer_digit_limit():
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(640)
    try:
        yield 640
    finally:
        sys.set_int_max_str_digits(previous)
        assert sys.get_int_max_str_digits() == previous


@pytest.mark.parametrize("schema_version", [1, 2])
def test_rollup_preserves_undecodable_integer_summary_and_raw_append_truth(
    tmp_path, monkeypatch, schema_version, finite_integer_digit_limit
):
    from brainlayer.writer_telemetry import append_event

    limit = finite_integer_digit_limit
    digits = "1" + "0" * limit
    print(f"integer_digit_limit={limit} fixture_digits={len(digits)} schema_version={schema_version}")
    stored = (
        '{"schema_version":'
        + str(schema_version)
        + ',"groups":{"drain|realtime|commit":{"count":1,"duration_ms":{"count":1,"sum":'
        + digits
        + ',"max":10,"histogram":{"4":1}}}}}'
    )
    with pytest.raises(ValueError) as error:
        json.loads(stored)
    assert not isinstance(error.value, json.JSONDecodeError)
    log, _ = _configure_paths(monkeypatch, tmp_path)
    log.parent.mkdir(parents=True)
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    target.write_text(stored)
    event = {
        "event": "txn_finished",
        "finished_at": "2026-10-23T12:00:00+00:00",
        "producer": "drain",
        "lane": "realtime",
        "outcome": "commit",
        "duration_ms": 10,
    }
    results = []
    for count in (1, 2):
        results.append(append_event(event))
        raw = _events(log)
        assert len(raw) == count
        assert all(item["duration_ms"] == 10 for item in raw)
        assert target.read_bytes() == stored.encode()
    assert results == [True, True]
    assert sys.get_int_max_str_digits() == limit


@pytest.mark.parametrize("field", ["sum", "max"])
@pytest.mark.parametrize("oversized", [10**400, -(10**400)], ids=["positive", "negative"])
def test_rollup_rebuilds_oversized_stored_numbers_and_keeps_raw_append_truth(tmp_path, monkeypatch, field, oversized):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    log.parent.mkdir(parents=True)
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    metric = {"count": 1, "sum": 10, "max": 10, "histogram": {"4": 1}}
    metric[field] = oversized
    target.write_text(
        json.dumps({"schema_version": 1, "groups": {"drain|realtime|commit": {"count": 1, "duration_ms": metric}}})
    )
    event = {
        "event": "txn_finished",
        "finished_at": "2026-10-23T12:00:00+00:00",
        "producer": "drain",
        "lane": "realtime",
        "outcome": "commit",
        "duration_ms": 10,
    }
    first = append_event(event)
    assert len(_events(log)) == 1
    assert _events(log)[0]["duration_ms"] == 10
    assert first is True
    assert json.loads(target.read_text())["groups"]["drain|realtime|commit"]["duration_ms"] == {
        "count": 1,
        "sum": 10,
        "max": 10,
        "histogram": {"4": 1},
    }
    assert append_event(event) is True
    assert len(_events(log)) == 2
    assert json.loads(target.read_text())["groups"]["drain|realtime|commit"]["duration_ms"] == {
        "count": 2,
        "sum": 20,
        "max": 10,
        "histogram": {"4": 2},
    }


@pytest.mark.parametrize("kind", [[], {"unsupported": "kind"}])
def test_nonstring_event_kind_keeps_raw_receipt_and_skips_rollup(tmp_path, monkeypatch, kind):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    result = append_event({"event": kind, "finished_at": "2026-10-23T12:00:00+00:00", "duration_ms": 10})
    assert _events(log)[0]["event"] == kind
    assert result is True
    assert not list(log.parent.glob("writer-telemetry-summary-*.json"))


@pytest.mark.parametrize("value", [1e308, 10**308], ids=["float", "integer"])
def test_cumulative_overflow_omits_only_the_measurement_and_keeps_strict_summary(tmp_path, monkeypatch, value):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    event = {"event": "txn_finished", "finished_at": "2026-10-23T12:00:00+00:00", "duration_ms": value}
    assert append_event(event) is True
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    before = _strict_summary(target)["groups"]["unknown|unknown|unknown"]["duration_ms"]
    assert before == {"count": 1, "sum": value, "max": value, "histogram": {"31": 1}}
    assert append_event(event) is True
    assert len(_events(log)) == 2
    group = _strict_summary(target)["groups"]["unknown|unknown|unknown"]
    assert group["count"] == 2
    assert group["duration_ms"] == before
    assert append_event({**event, "duration_ms": 16}) is True
    group = _strict_summary(target)["groups"]["unknown|unknown|unknown"]
    assert group["count"] == 3
    assert group["duration_ms"] == {"count": 2, "sum": value + 16, "max": value, "histogram": {"31": 1, "4": 1}}


@pytest.mark.parametrize("watermarks", [None, [], "invalid"])
def test_malformed_watermark_container_keeps_raw_truth_and_other_group_state(tmp_path, monkeypatch, watermarks):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    log.parent.mkdir(parents=True)
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    target.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "groups": {
                    "drain|realtime|commit": {
                        "count": 4,
                        "watermarks": watermarks,
                        "duration_ms": {"count": 1, "sum": 10, "max": 10, "histogram": {"4": 1}},
                    }
                },
            }
        )
    )
    result = append_event(
        {
            "event": "txn_finished",
            "finished_at": "2026-10-23T12:00:00+00:00",
            "producer": "drain",
            "lane": "realtime",
            "outcome": "commit",
            "committed_at": 30,
        }
    )
    assert _events(log)[0]["committed_at"] == 30
    assert result is True
    group = _strict_summary(target)["groups"]["drain|realtime|commit"]
    assert group == {
        "count": 5,
        "watermarks": {"committed_at": 30},
        "duration_ms": {"count": 1, "sum": 10, "max": 10, "histogram": {"4": 1}},
    }


@pytest.mark.parametrize("field", ["committed_at", "oldest_ingest_observed_at", "oldest_queued_at"])
@pytest.mark.parametrize("invalid", [None, "invalid", [], True, float("nan"), float("inf"), 10**400])
def test_invalid_stored_watermark_preserves_valid_peers_and_min_max(tmp_path, monkeypatch, field, invalid):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    log.parent.mkdir(parents=True)
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    watermarks = {"committed_at": 40, "oldest_ingest_observed_at": -5, "oldest_queued_at": 10}
    watermarks[field] = invalid
    target.write_text(
        json.dumps({"schema_version": 1, "groups": {"unknown|unknown|unknown": {"count": 4, "watermarks": watermarks}}})
    )
    incoming = {"committed_at": 30, "oldest_ingest_observed_at": 20, "oldest_queued_at": 8}
    result = append_event({"event": "txn_finished", "finished_at": "2026-10-23T12:00:00+00:00", **incoming})
    assert _events(log)[0][field] == incoming[field]
    assert result is True
    group = _strict_summary(target)["groups"]["unknown|unknown|unknown"]
    expected = {"committed_at": 40, "oldest_ingest_observed_at": -5, "oldest_queued_at": 8}
    expected[field] = incoming[field]
    assert group == {"count": 5, "watermarks": expected}


@pytest.mark.parametrize("field", ["committed_at", "oldest_ingest_observed_at", "oldest_queued_at"])
@pytest.mark.parametrize("invalid", [None, "invalid", True, float("nan"), float("inf"), 10**400, -(10**400)])
def test_invalid_incoming_watermark_is_absent_and_keeps_raw_truth(tmp_path, monkeypatch, field, invalid):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    result = append_event({"event": "txn_finished", "finished_at": "2026-10-23T12:00:00+00:00", field: invalid})
    assert json.dumps(_events(log)[0][field]) == json.dumps(invalid)
    assert result is True
    target = log.with_name("writer-telemetry-summary-2026-10-23.json")
    group = _strict_summary(target)["groups"]["unknown|unknown|unknown"]
    assert group["count"] == 1
    assert field not in group.get("watermarks", {})


@pytest.mark.parametrize("failure", [RuntimeError("derived failure"), KeyboardInterrupt(), SystemExit(7)])
def test_derived_failure_boundary_preserves_raw_receipt_without_suppressing_interruptions(
    tmp_path, monkeypatch, failure
):
    import brainlayer.writer_telemetry as telemetry

    log, _ = _configure_paths(monkeypatch, tmp_path)
    log.parent.mkdir(parents=True)
    summary = log.with_name("writer-telemetry-summary-2026-10-23.json")
    preserved = b'{"schema_version":1,"groups":{"unrelated":{"count":9}}}'
    summary.write_bytes(preserved)

    def fail_rollup(*_args):
        raise failure

    monkeypatch.setattr(telemetry, "_rollup", fail_rollup)
    event = {"event": "txn_finished", "finished_at": "2026-10-23T12:00:00+00:00"}
    if isinstance(failure, Exception):
        result = telemetry.append_event(event)
    else:
        with pytest.raises(type(failure)):
            telemetry.append_event(event)
    expected = {"schema_version": 1, **event}
    assert log.read_bytes() == (json.dumps(expected, sort_keys=True, separators=(",", ":")) + "\n").encode()
    assert summary.read_bytes() == preserved
    if isinstance(failure, Exception):
        assert result is True


def test_preappend_serialization_failure_still_reports_no_receipt(tmp_path, monkeypatch):
    from brainlayer.writer_telemetry import append_event

    log, _ = _configure_paths(monkeypatch, tmp_path)
    assert append_event({"event": object()}) is False
    assert not log.exists()


def test_fingerprint_cache_bounds_and_immutable_results():
    from brainlayer import writer_telemetry as telemetry

    cache = telemetry._cached_fingerprint
    cache.cache_clear()
    for index in range(300):
        telemetry.fingerprint_sql(f"SELECT {index}")
    assert cache.cache_info().currsize == 256
    before = cache.cache_info()
    sql = "SELECT '" + "x" * 4096 + "'"
    assert telemetry.fingerprint_sql(sql).normalized == "SELECT ?"
    assert cache.cache_info() == before

    result = telemetry.fingerprint_sql("SELECT 299")
    with pytest.raises(AttributeError):
        result.normalized = "changed"
    assert not hasattr(result, "__dict__")
    assert telemetry.fingerprint_sql("SELECT 299").normalized == "SELECT ?"


def test_cached_and_uncached_trace_log_rows_match(tmp_path, monkeypatch):
    from brainlayer import writer_telemetry as telemetry

    log_path, _ = _configure_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(telemetry, "_utc_now", lambda: "2026-12-25T00:00:00+00:00")
    monkeypatch.setattr(telemetry, "_MONOTONIC", lambda: 42.0)
    monkeypatch.setattr(telemetry.uuid, "uuid4", lambda: telemetry.uuid.UUID(int=1))
    conn = apsw.Connection(":memory:")
    telemetry._cached_fingerprint.cache_clear()
    for fingerprint in (telemetry._compute_fingerprint, telemetry.fingerprint_sql):
        monkeypatch.setattr(telemetry, "fingerprint_sql", fingerprint)
        with telemetry.writer_span(
            conn, db_path=tmp_path / "test.db", producer="test", lane="test", operation="save", sample_fts=False
        ) as span:
            for sql in ("SELECT 'first', 42 /* comment */", "SELECT 'second', 12 -- comment") * 2:
                span._trace({"code": apsw.SQLITE_TRACE_STMT, "id": 1, "sql": sql})
                span._trace({"code": apsw.SQLITE_TRACE_PROFILE, "id": 1, "sql": sql, "nanoseconds": 1234})
    conn.close()
    first, second = [row for row in _events(log_path) if row["event"] == "txn_finished"]
    assert first["statements"][0]["count"] == 4
    assert first == second


def _test_span(conn, tmp_path, operation="save", *, sample_fts=False):
    from brainlayer.writer_telemetry import writer_span

    return writer_span(
        conn, db_path=tmp_path / "test.db", producer="test", lane="test", operation=operation, sample_fts=sample_fts
    )


def test_finished_listeners_stop_on_reused_connection(tmp_path, monkeypatch):
    from brainlayer import writer_telemetry as telemetry

    log_path, _ = _configure_paths(monkeypatch, tmp_path)
    calls = []
    trace = telemetry._WriterSpan._trace

    def counted(self, event):
        calls.append(event["code"])
        trace(self, event)

    monkeypatch.setattr(telemetry._WriterSpan, "_trace", counted)
    conn = apsw.Connection(":memory:")
    after = {}
    for index in range(1, 51):
        with _test_span(conn, tmp_path, sample_fts=True):
            conn.execute("SELECT 1").fetchall()
        if index in (1, 5, 50):
            calls.clear()
            conn.execute("SELECT 2").fetchall()
            after[index] = len(calls)
    conn.close()
    finished = [row for row in _events(log_path) if row["event"] == "txn_finished"]
    assert len(finished) == 50
    for row in finished:
        # With zero TTL the final FTS schema probe has always counted alongside the user query.
        assert sorted(s["count"] for s in row["statements"]) == [1, 1]
    assert after == {1: 0, 5: 0, 50: 0}


@pytest.mark.parametrize("outer_first", [False, True])
def test_only_finishing_trace_is_removed(tmp_path, monkeypatch, outer_first):
    log_path, _ = _configure_paths(monkeypatch, tmp_path)
    conn = apsw.Connection(":memory:")
    external = []
    conn.trace_v2(apsw.SQLITE_TRACE_STMT, lambda event: external.append(event["sql"]), id="other")
    with _test_span(conn, tmp_path, "outer") as outer:
        conn.execute("SELECT 1").fetchall()
        with _test_span(conn, tmp_path, "inner") as inner:
            conn.execute("SELECT 2").fetchall()
            (outer if outer_first else inner).finish("completed")
            conn.execute("SELECT 3").fetchall()
    conn.execute("SELECT 4").fetchall()
    conn.close()
    assert external == ["SELECT 1", "SELECT 2", "SELECT 3", "SELECT 4"]
    rows = [row for row in _events(log_path) if row["event"] == "txn_finished"]
    assert len(rows) == 2
    assert {row["operation"]: row["statements"][0]["count"] for row in rows} == (
        {"outer": 2, "inner": 2} if outer_first else {"outer": 3, "inner": 1}
    )


def test_trace_cleanup_on_exception_and_closed_connection(tmp_path, monkeypatch, caplog):
    from brainlayer import writer_telemetry as telemetry

    log_path, _ = _configure_paths(monkeypatch, tmp_path)
    telemetry._warn_trace_removal_failed.cache_clear()
    conn = apsw.Connection(":memory:")
    with pytest.raises(RuntimeError, match="aborted"), _test_span(conn, tmp_path) as span:
        conn.execute("SELECT 1").fetchall()
        raise RuntimeError("aborted")
    conn.execute("SELECT 2").fetchall()
    assert [s["count"] for s in span._statements.values()] == [1]
    with _test_span(conn, tmp_path):
        conn.close()
    assert [row["outcome"] for row in _events(log_path) if row["event"] == "txn_finished"] == ["error", "completed"]
    # A normal close must not use up the one warning about a real failure.
    assert "Writer trace removal failed" not in caplog.text


def test_trace_removal_failure_warns_once_and_preserves_writer_result(tmp_path, monkeypatch, caplog):
    from brainlayer import writer_telemetry as telemetry

    class BrokenRemoval(apsw.Connection):
        def trace_v2(self, mask, callback, *, id):
            if callback is None:
                raise ValueError("private detail")
            super().trace_v2(mask, callback, id=id)

    log_path, _ = _configure_paths(monkeypatch, tmp_path)
    telemetry._warn_trace_removal_failed.cache_clear()
    conn = BrokenRemoval(":memory:")
    for _ in range(2):
        with _test_span(conn, tmp_path):
            conn.execute("SELECT 1").fetchall()
    conn.close()
    telemetry._warn_trace_removal_failed.cache_clear()
    assert caplog.text.count("Writer trace removal failed") == 1
    assert "private detail" not in caplog.text
    assert [row["outcome"] for row in _events(log_path) if row["event"] == "txn_finished"] == ["completed"] * 2
