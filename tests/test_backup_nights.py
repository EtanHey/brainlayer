"""Six nights of the transcript backup, from a made-up home with every source to a full restore.

Only the clock and Drive are fake: the installed entry point runs, and the check reads its file.
"""

# ruff: noqa: F401, F811  (home and job are imported fixtures)
import os
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brainlayer import backup_sources, jsonl_backup, session_coverage
from tests._clock import patch_clock
from tests.test_session_sources import (
    ADDED_SESSIONS,
    DAY,
    HOUR,
    archived,
    home,
    job,
    old_files,
    put,
    rows_of,
    tool_with_open_store,
)

# One file for each of the first twelve rows.
ORIGINAL_SESSIONS = (
    ".claude/projects/repo/s.jsonl",
    ".claude-archive/repo/s.jsonl",
    ".codex/sessions/2026/01/02/rollout-z.jsonl",
    ".cursor/sessions/s.jsonl",
    ".cursor/projects/repo/agent-transcripts/s.jsonl",
    ".cursor/acp-sessions/s.json",
    ".cursor/plans/p.md",
    ".gemini/sessions/s.jsonl",
    ".gemini/antigravity-cli/conversations/c.db",
    ".gemini/antigravity-cli/implicit/i.pb",
    ".gemini/antigravity-cli/brain/s/.system_generated/logs/t.jsonl",
    ".gemini/antigravity-cli/cache/projects.json",
)
SECRET = b"fake-login-secret-0123456789"
PROVIDER = ".t3/userdata/providers/antigravity/p1"


@pytest.fixture
def night(job, monkeypatch):
    """Run the job as on night ``number`` and return its exit code and the words of the check."""
    clock = {"offset": 0.0}
    real_time = time.time
    for module in (jsonl_backup, session_coverage):
        patch_clock(monkeypatch, module, time=lambda: real_time() + clock["offset"])

    def run(number: int, write=None) -> tuple[int, list[str]]:
        clock["offset"] = (number - 1) * float(DAY)
        if write:
            write(f"INSERT INTO messages VALUES ('night {number}')")
        monkeypatch.setattr(jsonl_backup, "_today", lambda: f"2030-01-{number:02}")
        code = jsonl_backup.main()
        now = datetime.now(UTC) + timedelta(seconds=clock["offset"])
        document, due = session_coverage.read_nightly(session_coverage.coverage_path(), job.log)
        red, _notes = session_coverage.judge(document, now=now, due=due)
        return code, red

    return run


def test_a_rotated_session_still_retries_on_empty_nights(home, job, night):
    put(home, ".grok/sessions/a.jsonl")
    assert night(1) == (0, [])
    rotated = put(home, ".grok/sessions/b.jsonl", b"only in this archive")
    job.fail_on = "2030-01-02"
    assert night(2)[0] == 1
    bundle = job.staging / "claude-jsonl-2030-01-02.tar.gz"
    packed = bundle.read_bytes()
    rotated.unlink()

    code, red = night(4)
    assert code == 0 and job.nightly_rows()[-1]["status"] == "no-op"
    assert job.coverage()["backlog"]["archives_not_sent"] == 1
    assert "finished archives not sent yet: 1" in red
    job.fail_on = None
    assert night(5) == (0, [])
    assert job.kept[bundle.name].read_bytes() == packed
    assert job.backlog_rows()[-1]["resumed"] is True
    assert job.coverage()["backlog"]["archives_not_sent"] == 0
    assert night(6) == (0, [])
    assert len(job.names) == 2


def mixed_store(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript("CREATE TABLE messages (body TEXT); CREATE TABLE AuthTokens (value TEXT)")
        connection.execute("INSERT INTO messages VALUES ('a talk')")
        connection.execute("INSERT INTO AuthTokens VALUES (?)", (SECRET.decode(),))
        connection.commit()
    os.utime(path, (time.time() - HOUR,) * 2)
    return path


def test_six_nights_with_a_busy_store_a_failed_upload_and_a_wrong_checksum_restore_whole(
    home,
    job,
    night,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "300000")
    monkeypatch.setattr(jsonl_backup, "BACKLOG_PARTS_PER_RUN", 1)
    sessions = [put(home, relative) for relative in (*ORIGINAL_SESSIONS, *ADDED_SESSIONS.values())]
    mixed = mixed_store(home / PROVIDER / "conversations/mixed.db")
    locked = put(home, ".grok/sessions/locked.jsonl", b'{"role": "user"}\n', age=3 * DAY)
    locked.chmod(0)
    # More than one part of old files; the newest of them goes with the first night.
    old = old_files(home, f"{PROVIDER}/old", 6, first_age=10 * DAY, size=100_000)
    busy = home / PROVIDER / "conversations/busy.db"
    unreadable = "could not be checked: grok 1"

    with tool_with_open_store(busy) as execute:
        execute("CREATE TABLE messages (body TEXT)")

        def write(statement: str) -> None:
            """The tool writes just before the run, in the night's own time."""
            execute(statement)
            os.utime(f"{busy}-wal", (jsonl_backup.time.time(),) * 2)

        # Night 1: every source goes, the first part of old files is refused by Drive.
        job.fail_on = jsonl_backup.BACKLOG_PREFIX
        assert night(1, write) == (0, [unreadable, "finished sessions in no archive: grok"])
        assert job.nightly_rows()[-1]["left_out"] == {"grok": {"cannot be read": 1}}
        assert job.nightly_rows()[-1]["login_tables_left_out"] == 1
        assert job.coverage()["login_tables_left_out"] == {"t3 provider antigravity": 1}
        [parked] = job.staging.glob(f"{jsonl_backup.BACKLOG_PREFIX}*.tar.gz")

        # Night 2: Drive refuses the nightly archive.
        job.fail_on = "claude-jsonl-"
        code, red = night(2, write)
        assert (code, red) == (1, [unreadable, "finished sessions in no archive: grok"])
        assert "2030-01-01" in job.recorded()[busy.as_posix()], "nothing counts that did not arrive"

        # Night 3: it arrives with other bytes than were sent. The refused old part is still here.
        job.fail_on, job.wrong_checksum = None, True
        code, red = night(3, write)
        assert (code, red) == (1, [unreadable, "finished archives not sent yet: 3"])
        assert job.nightly_rows()[-1]["error"] == "Drive's checksum of the uploaded archive is wrong"
        assert "2030-01-01" in job.recorded()[busy.as_posix()]
        assert parked.exists()

        # Night 4: Drive is well again, and the file can be read.
        job.wrong_checksum = False
        locked.chmod(0o600)
        assert night(4, write) == (0, [])
        # Night 5: only the store in use has changed. The last old file goes up with it.
        assert night(5, write) == (0, [])
        assert job.nightly_rows()[-1]["bundled_file_count"] == 2
        # Night 6: nothing has changed.
        assert night(6) == (0, [])
        assert job.nightly_rows()[-1]["status"] == "no-op"

        coverage = job.coverage()
        assert coverage["backlog"]["files_waiting"] == coverage["backlog"]["archives_not_sent"] == 0
        on_disk = {tool: row["on_disk"] for tool, row in coverage["tools"].items()}
        assert on_disk == {tool: row["in_backup"] for tool, row in coverage["tools"].items()}
        assert sum(on_disk.values()) == len(sessions) + len(old) + 3

    # Restore: for every file, the archive that the record names, read from what Drive holds.
    recorded = job.recorded()
    restored = {}
    for path, archive in recorded.items():
        members = archived_on_drive(job, archive)
        [name] = [name for name in members if member_path(home, name) == path]
        restored[path] = members[name]
    for path in [*sessions, *old, locked]:
        content = restored.pop(path.as_posix())
        if path.name.endswith(backup_sources.SQLITE_SUFFIXES):
            assert rows_of(content, "messages", tmp_path) == [(path.relative_to(home).as_posix(),)]
        else:
            assert content == path.read_bytes()
    assert rows_of(restored.pop(busy.as_posix()), "messages", tmp_path) == [(f"night {n}",) for n in range(1, 6)]
    assert rows_of(restored[mixed.as_posix()], "messages", tmp_path) == [("a talk",)]
    assert rows_of(restored.pop(mixed.as_posix()), "AuthTokens", tmp_path) == []
    assert restored == {}
    assert SECRET in mixed.read_bytes(), "the tool's own store is not touched"
    assert not [name for name in job.kept if SECRET in b"".join(archived_on_drive(job, name).values())]


def member_path(home: Path, member: str) -> str:
    index, _, relative = member.removeprefix("source-").partition("/")
    return (backup_sources.source_roots(home)[int(index)].path / relative).as_posix()


def archived_on_drive(job, name: str) -> dict[str, bytes]:
    return archived(job.kept[name])
