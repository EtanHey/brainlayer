import json
import sqlite3
import time
from datetime import UTC, datetime, timedelta

import pytest

from brainlayer import health_check


@pytest.mark.parametrize("expired", [True, False])
def test_project_deadline(tmp_path, monkeypatch, expired):
    db = tmp_path / "fixture.db"
    now = datetime(2027, 1, 2, 12, tzinfo=UTC)
    with sqlite3.connect(db) as conn:
        conn.executescript(
            "CREATE TABLE chunks(project, created_at TEXT); CREATE INDEX idx_chunks_created ON chunks(created_at);"
        )
        conn.executemany("INSERT INTO chunks VALUES (?, ?)", [("a/b", now.isoformat())] * 1000)
    state = {}
    ticks = iter([1] if expired else [0, 1])
    with monkeypatch.context() as patch:
        if expired:
            patch.setattr(sqlite3, "connect", lambda *a, **kw: pytest.fail("opened after deadline"))
        assert health_check.project_note(db, state, now, deadline=1, clock=lambda: next(ticks)) == (
            "Unusual projects in 24h: unavailable",
            [],
        )
    assert not state
    assert health_check.project_note(db, state, now, deadline=1, clock=lambda: 0) == (
        "Unusual projects in 24h: 1 names, 1000 notes",
        [],
    )


def test_daily_project_note(tmp_path):
    db = tmp_path / "fixture.db"
    now = datetime(2027, 1, 2, 12, tzinfo=UTC)
    names = ["-home-guest-other", "repo--worktrees-x", "t3-abcd1234", "2027-01-01-private", "a/b", "a/b"]
    with sqlite3.connect(db) as conn:
        conn.executescript(
            "CREATE TABLE chunks(project, created_at TEXT); CREATE INDEX idx_chunks_created ON chunks(created_at);"
        )
        conn.executemany(
            "INSERT INTO chunks VALUES (?, ?)",
            ((name, now.isoformat()) for name in names + [None, "t3-scratch"] + ["normal"] * 64992),
        )
        conn.execute("INSERT INTO chunks VALUES ('old/path', '2027-01-01T11:59:59Z')")
        conn.execute("INSERT INTO chunks VALUES ('future/path', '2027-01-02T12:00:01Z')")
    state = {}

    def check(at, private=False):
        return health_check.project_note(db, state, at, private=private, deadline=time.monotonic() + 1)

    start = time.monotonic()
    assert check(now) == ("Unusual projects in 24h: 5 names, 6 notes", [])
    print(f"65000 recent rows: {time.monotonic() - start:.4f}s")
    assert "private" not in json.dumps(state)
    note, private = check(now, True)
    assert "2027-01-01-private" in private
    result = health_check.HealthCheckResult(checked_at=now.isoformat(), ok=True)
    result.project_name_note, result.private_project_names = note, private
    assert "2027-01-01-private" not in json.dumps(result.to_dict())
    with sqlite3.connect(db) as conn:
        conn.execute("DROP INDEX idx_chunks_created")
    assert check(now + timedelta(minutes=5)) == check(now)
    assert "unavailable" in check(now + timedelta(days=1))[0]


def test_only_private_text_shows_names(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from brainlayer.cli import app

    def run(config):
        result = health_check.HealthCheckResult(checked_at="now", ok=True)
        result.project_name_note = "Unusual projects in 24h: 2 names, 3 notes"
        if config.private_projects:
            result.private_project_names = ["a/private", "b/secret\nsecond line"]
        return result

    monkeypatch.setattr(health_check, "run_health_check", run)
    for flags in ([], ["--private"], ["--json"], ["--json", "--private"]):
        result = CliRunner().invoke(app, ["health-check", "--db", str(tmp_path / "db"), *flags])
        assert result.exit_code == 0, result.output
        assert "2 names, 3 notes" in result.output
        assert ("a/private" in result.output) == (flags == ["--private"])
        assert "secret\nsecond" not in result.output
