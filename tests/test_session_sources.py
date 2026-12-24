"""The transcript backup takes every agent tool's sessions, no login file, and old files in bounded parts."""

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tarfile
import time
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brainlayer import backup_sources, disk_space, jsonl_backup

APP_SUPPORT = "Library/Application Support"
HOUR, DAY = 3600, 24 * 3600
GIB = 1024**3
ORIGINAL_ROWS = 12

# One session file per source that the first twelve rows (the old hand-kept list) never matched.
ADDED_SESSIONS = {
    "t3 provider antigravity transcript": ".t3/userdata/providers/antigravity/p1/brain/s/.system_generated/logs/t.jsonl",
    "t3 provider antigravity store": ".t3/userdata/providers/antigravity/p1/conversations/c.db",
    "t3 provider antigravity implicit": ".t3/userdata/providers/antigravity/p1/implicit/i.pb",
    "t3 provider nobody listed": ".t3/userdata/providers/newprovider/home/sessions/a.jsonl",
    "codex compressed": ".codex/sessions/2026/01/02/rollout-a.jsonl.zst",
    "codex archived": ".codex/archived_sessions/rollout-b.jsonl",
    "codex archived compressed": ".codex/archived_sessions/rollout-c.jsonl.zst",
    "claude second account": ".claude-secondary/projects/repo/s.jsonl",
    "another claude account": ".claude-work/projects/repo/s.jsonl",
    "another codex account": ".codex-work/sessions/2026/01/02/rollout-d.jsonl",
    "cursor chats": ".cursor/chats/ws/chat/store.db",
    "cursor chat details": ".cursor/chats/ws/chat/meta.json",
    "cursor project databases": ".cursor/projects/repo/agent/state.db",
    "grok transcript": ".grok/sessions/s/log.jsonl",
    "grok store": ".grok/sessions/s/s.sqlite",
    "gemini cli chats": ".gemini/tmp/project/chats/session-1.json",
    "gemini cli log": ".gemini/tmp/project/chats/session-2.jsonl",
    "antigravity app": ".gemini/antigravity/conversations/c.db",
    "antigravity app notes": ".gemini/antigravity/brain/s/plan.md",
    "claude desktop": f"{APP_SUPPORT}/Claude/local-agent-mode-sessions/a/b/audit.jsonl",
    "codex app": ".codex/sqlite/codex.db",
    "claude prompt history": ".claude/history.jsonl",
    "codex prompt history": ".codex/history.jsonl",
    "zed": f"{APP_SUPPORT}/Zed/threads/threads.db",
    "opencode": ".local/share/opencode/opencode.db",
    "opencode parts": ".local/share/opencode/storage/message/s/m.json",
    "kiro": ".kiro/sessions/cli/s.jsonl",
    "kiro store": f"{APP_SUPPORT}/kiro-cli/data.sqlite3",
}
LOGIN_FILES = ("oauth_creds.json", "auth.json", ".env", "google_accounts.json", "mcp_config.json", "mcp-auth.json")


def put(home: Path, relative: str, content: bytes | None = None, *, age: float = HOUR) -> Path:
    path = home / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if content is None and path.name.endswith(backup_sources.SQLITE_SUFFIXES):
        path.unlink(missing_ok=True)
        with closing(sqlite3.connect(path)) as connection:
            connection.execute("CREATE TABLE messages (body TEXT)")
            connection.execute("INSERT INTO messages VALUES (?)", (relative,))
            connection.commit()
    else:
        path.write_bytes(relative.encode() if content is None else content)
    os.utime(path, (time.time() - age, time.time() - age))
    return path


def archived(archive: Path) -> dict[str, bytes]:
    with tarfile.open(archive, "r:gz") as tar:
        return {member.name: tar.extractfile(member).read() for member in tar.getmembers() if member.isfile()}


class FakeDrive:
    """Keeps every uploaded archive's bytes by object id."""

    def __init__(self, monkeypatch):
        self.names: list[str] = []
        self.md5: dict[str, str] = {}
        self.fail_on: str | None = None
        drive = jsonl_backup.backup_daily
        monkeypatch.setattr(drive, "get_drive_credentials", lambda *a, **k: object())
        monkeypatch.setattr(drive, "build_drive_service", lambda *a, **k: object())
        monkeypatch.setattr(drive, "ensure_drive_folder_chain", lambda *a, **k: "folder")
        monkeypatch.setattr(drive, "verify_drive_upload", lambda *a, **k: None)
        monkeypatch.setattr(drive, "upload_file_to_drive_raw", self.upload)
        monkeypatch.setattr(jsonl_backup, "_list_surviving_archives", lambda *a, **k: dict(self.md5))

    def upload(self, path, folder_id, credentials, **kwargs):
        name = Path(path).name
        if self.fail_on and self.fail_on in name:
            raise RuntimeError("upload refused")
        self.names.append(name)
        md5 = hashlib.md5(Path(path).read_bytes()).hexdigest()
        self.md5[f"id-{len(self.names)}"] = md5
        return {"id": f"id-{len(self.names)}", "name": name, "size": str(Path(path).stat().st_size), "md5Checksum": md5}


@pytest.fixture
def home(monkeypatch) -> Path:
    return Path(os.environ["HOME"])


@pytest.fixture
def job(tmp_path, monkeypatch):
    """The installed entry point, with a fake Drive and a disk that has room."""
    drive = FakeDrive(monkeypatch)
    drive.staging = tmp_path / "staging"
    drive.state = tmp_path / "state" / "jsonl-backup-state.json"
    drive.log = tmp_path / "logs" / "jsonl-backup.log"
    monkeypatch.setenv("BRAINLAYER_JSONL_BACKUP_STAGING_DIR", str(drive.staging))
    monkeypatch.setenv("BRAINLAYER_JSONL_BACKUP_STATE_PATH", str(drive.state))
    monkeypatch.setenv("BRAINLAYER_JSONL_BACKUP_LOG_PATH", str(drive.log))
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
    drive.space = disk_space.DiskSpace(500 * GIB, 500 * GIB, 0, "test", "now")
    monkeypatch.setattr(disk_space, "measure_disk_space", lambda *a, **k: drive.space)

    def rows(log: Path) -> list[dict]:
        if not log.exists():
            return []
        return [row for row in map(json.loads, log.read_text().splitlines()) if "attempted_at" in row]

    drive.nightly_rows = lambda: rows(drive.log)
    drive.backlog_rows = lambda: rows(jsonl_backup.backlog_log_path(drive.log))
    drive.coverage = lambda: json.loads((drive.state.parent / "session-coverage.json").read_text())
    drive.stored = lambda: {
        name: content for path in drive.staging.glob("*.tar.gz") for name, content in archived(path).items()
    }
    return drive


@pytest.mark.parametrize("source", ADDED_SESSIONS)
def test_the_old_list_misses_each_source_and_the_job_archives_its_exact_bytes(source, home, job):
    path = put(home, ADDED_SESSIONS[source])

    old_list = backup_sources.source_roots(home)[:ORIGINAL_ROWS]
    assert jsonl_backup._discover_jsonl_candidates(old_list) == []

    assert jsonl_backup.main() == 0

    assert list(job.stored().values()) == [path.read_bytes()]


def test_the_job_reads_the_shared_table_and_keeps_no_list_of_its_own(home, job, monkeypatch):
    """Rejects a job that goes back to a private list: only the shared table knows this tool."""
    put(home, ".newagent/sessions/a.jsonl", b"{}\n")
    row = backup_sources.BackupSourceRoot(home / ".newagent", tool="newagent", added=True)
    monkeypatch.setattr(backup_sources, "source_roots", lambda home=None: [row])

    jsonl_backup.main()

    assert job.stored() == {"source-0/sessions/a.jsonl": b"{}\n"}


def test_rows_keep_their_place_because_archives_name_them_by_position():
    tools = [root.tool for root in backup_sources.source_roots(Path("/home/someone"))]

    assert tools == [
        "claude",
        "claude archive",
        "codex",
        "cursor sessions",
        "cursor transcripts",
        "cursor acp sessions",
        "cursor plans",
        "gemini sessions",
        "antigravity cli conversations",
        "antigravity cli implicit",
        "antigravity cli brain",
        "antigravity cli cache",
        "t3 provider",
        "codex compressed",
        "codex archived",
        "claude second account",
        "other account",
        "cursor chats",
        "cursor project databases",
        "grok",
        "gemini cli chats",
        "antigravity app",
        "claude desktop",
        "codex app",
        "prompt history",
        "zed",
        "opencode",
        "kiro",
    ], "append a new row at the end: a row that moves makes every old archive name the wrong tool"


def test_no_login_file_enters_an_archive(home, job, tmp_path):
    secret = b'{"refresh_token": "fake-login-secret"}'
    sessions = [put(home, relative) for relative in ADDED_SESSIONS.values()]
    folders = {path.parent for path in sessions} | {path.parent.parent for path in sessions}
    for folder in folders:
        for name in LOGIN_FILES:
            put(folder, name, secret)
    # A link with an innocent name to a login file is still a login file.
    target = put(tmp_path, "elsewhere/oauth_creds.json", secret)
    (home / ".gemini/tmp/project/chats/session-9.json").symlink_to(target)

    jsonl_backup.main()

    stored = job.stored()
    assert len(stored) == len(sessions)
    assert not [name for name in stored if Path(name).name in LOGIN_FILES]
    assert secret not in stored.values()


@pytest.mark.parametrize(
    ("store", "table"),
    [
        (".local/share/opencode/opencode.db", "account"),
        (f"{APP_SUPPORT}/kiro-cli/data.sqlite3", "auth_kv"),
        (".t3/userdata/providers/kiro/home/data.sqlite3", "auth_kv"),
    ],
)
def test_a_store_that_also_holds_login_rows_is_held_back_until_it_is_clean(home, job, store, table):
    path = put(home, store)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(f"CREATE TABLE {table} (token TEXT)")
        connection.execute(f"INSERT INTO {table} VALUES ('fake-login-secret')")
        connection.commit()
    os.utime(path, (time.time() - HOUR,) * 2)

    jsonl_backup.main()

    assert job.stored() == {}
    assert job.nightly_rows()[-1]["held_back_login_file_count"] == 1
    assert len(job.coverage()["decision_pending"]) == 1

    with closing(sqlite3.connect(path)) as connection:
        connection.execute(f"DELETE FROM {table}")
        connection.commit()
    os.utime(path, (time.time() - HOUR,) * 2)
    jsonl_backup.main()
    assert len(job.stored()) == 1


def test_two_accounts_sharing_one_folder_are_archived_once_and_counted_on_both_lines(home, job):
    session = put(home, ".claude/projects/repo/s.jsonl")
    (home / ".claude-secondary").mkdir()
    (home / ".claude-secondary/projects").symlink_to(home / ".claude/projects")

    jsonl_backup.main()

    assert job.stored() == {"source-0/repo/s.jsonl": session.read_bytes()}
    coverage = job.coverage()
    assert coverage["second_claude_account_is_link"] == "yes"
    assert coverage["tools"]["claude"] == {"on_disk": 1, "in_backup": 1}
    assert coverage["tools"]["claude second account"] == {"on_disk": 1, "in_backup": 1}


def test_a_transcript_codex_compresses_is_archived_again_under_its_own_name(home, job, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_JSONL_FOREVER", "1")
    plain = put(home, ".codex/sessions/2026/r.jsonl", b"plain\n")
    jsonl_backup.main()
    plain.unlink()
    put(home, ".codex/sessions/2026/r.jsonl.zst", b"\x28\xb5\x2f\xfdcompressed")

    monkeypatch.setattr(jsonl_backup, "_today", lambda: "2030-01-02")
    jsonl_backup.main()

    assert job.stored() == {
        "source-2/2026/r.jsonl": b"plain\n",
        "source-13/2026/r.jsonl.zst": b"\x28\xb5\x2f\xfdcompressed",
    }
    row = job.nightly_rows()[-1]
    assert row["verified"] is True and row["content_verified_file_count"] == 1
    # The forever copy keeps the whole suffix, so a restore knows the bytes are compressed lines.
    assert job.names[-1] == hashlib.sha256(b"\x28\xb5\x2f\xfdcompressed").hexdigest() + ".jsonl.zst"


_TOOL = """
import sqlite3, sys
connection = sqlite3.connect(sys.argv[1], isolation_level=None)
for line in sys.stdin:
    connection.execute(line).fetchall()
    print("done", flush=True)
"""


@contextmanager
def tool_with_open_store(path: Path):
    """The agent tool: its own process, with its store open while the backup reads the file."""
    command = [sys.executable, "-c", _TOOL, str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as tool:

        def execute(statement: str) -> None:
            tool.stdin.write(statement + "\n")
            tool.stdin.flush()
            assert tool.stdout.readline() == "done\n"

        execute("PRAGMA journal_mode=WAL")
        yield execute


def test_login_rows_still_in_the_wal_hold_a_store_back_and_the_check_leaves_no_file(home, tmp_path):
    path = home / "store.db"
    with tool_with_open_store(path) as execute:
        execute("CREATE TABLE auth_kv (token TEXT)")
        execute("PRAGMA wal_checkpoint(TRUNCATE)")
        assert backup_sources.holds_login_data(path, ("auth_kv",)) is False
        execute("INSERT INTO auth_kv VALUES ('fake-login-secret')")
        before = sorted(home.glob("store.db*"))
        assert backup_sources.holds_login_data(path, ("auth_kv",), tmp_path) is True
        assert sorted(home.glob("store.db*")) == before and not list(tmp_path.glob(".login-check-*"))
    path.write_bytes(b"not a database")
    assert backup_sources.holds_login_data(path, ("auth_kv",)) is True


@pytest.mark.parametrize("name", [".grok/sessions/s/s.sqlite", ".cursor/chats/w/c/store.db"])
def test_a_store_and_its_sidecars_are_one_unit_that_restores_every_row(home, job, tmp_path, name):
    path = home / name
    path.parent.mkdir(parents=True)
    with tool_with_open_store(path) as execute:
        execute("CREATE TABLE messages (body TEXT)")
        execute("INSERT INTO messages VALUES ('only in the WAL')")
        for part in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
            os.utime(part, (time.time() - HOUR,) * 2)
        jsonl_backup.main()
        stored = job.stored()

    assert len(stored) == 3
    restored = tmp_path / "restored"
    restored.mkdir()
    for member, content in stored.items():
        (restored / Path(member).name).write_bytes(content)
    with closing(sqlite3.connect(restored / path.name)) as copy:
        assert copy.execute("SELECT body FROM messages").fetchall() == [("only in the WAL",)]


def old_files(home: Path, folder: str, count: int, *, first_age: float, size: int = 100) -> list[Path]:
    return [
        put(home, f"{folder}/s{number}.jsonl", bytes([65 + number]) * size, age=first_age + number * DAY)
        for number in range(count)
    ]


def test_old_files_go_up_after_the_nightly_files_newest_first_with_t3_before_all_others(home, job, monkeypatch):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "200")
    grok = old_files(home, ".grok/sessions", 6, first_age=10 * DAY)
    t3 = old_files(home, ".t3/userdata/providers/antigravity/p/logs", 6, first_age=20 * DAY)
    tonight = put(home, ".claude/projects/repo/tonight.jsonl")

    assert jsonl_backup.main() == 0

    nightly, *parts = [
        {Path(name).name if "source-0" in name else name for name in archived(path)}
        for path in sorted(job.staging.glob("*.tar.gz"), key=lambda path: path.stat().st_mtime_ns)
    ]
    # Tonight's run has tonight's file and the newest finished file of each new source, nothing more.
    assert nightly == {
        tonight.name,
        "source-19/sessions/s0.jsonl",
        "source-12/antigravity/p/logs/s0.jsonl",
    }
    assert parts == [
        {"source-12/antigravity/p/logs/s1.jsonl", "source-12/antigravity/p/logs/s2.jsonl"},
        {"source-12/antigravity/p/logs/s3.jsonl", "source-12/antigravity/p/logs/s4.jsonl"},
        {"source-12/antigravity/p/logs/s5.jsonl", "source-19/sessions/s1.jsonl"},
    ]
    row = job.nightly_rows()[-1]
    assert row["backlog_remaining_file_count"] == 10 and row["backlog_remaining_bytes"] == 1000
    assert [row["backlog_remaining_file_count"] for row in job.backlog_rows()] == [8, 6, 4]
    assert job.coverage()["backlog"] == {"files_waiting": 4, "runs_without_progress": 0, "problem": None}

    monkeypatch.setattr(jsonl_backup, "_today", lambda: "2030-01-02")
    jsonl_backup.main()

    assert job.nightly_rows()[-1]["backlog_remaining_file_count"] == 3
    assert job.coverage()["backlog"]["files_waiting"] == 0
    assert set(job.stored().values()) == {path.read_bytes() for path in [*grok, *t3, tonight]}
    assert len(job.stored()) == 13, "no file may be archived twice"


def test_a_backlog_archive_is_never_mistaken_for_a_nightly_one():
    """Drive retention counts dated archives; a backlog part must not push a night out of its window."""
    prefix = jsonl_backup.JSONL_RETENTION.filename_prefix

    def date_of(name: str):
        return jsonl_backup.backup_daily._parse_snapshot_date(name, prefix=prefix, suffix=".tar.gz")

    assert date_of(f"{prefix}2026-12-25.tar.gz") is not None
    assert date_of(f"{prefix}backlog-2026-12-25-051000000000-1.tar.gz") is None


def test_a_failed_backlog_part_leaves_the_nightly_result_and_its_files_alone(home, job, monkeypatch):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "100")
    old_files(home, ".grok/sessions", 4, first_age=10 * DAY)
    job.fail_on = "backlog"

    for run in range(1, 4):
        monkeypatch.setattr(jsonl_backup, "_today", lambda run=run: f"2030-01-0{run}")
        assert jsonl_backup.main() == 0
        if run == 1:
            assert job.nightly_rows()[-1]["uploaded"] is True
            assert job.coverage()["backlog"] == {
                "files_waiting": 3,
                "runs_without_progress": 1,
                "problem": "stopped by RuntimeError",
            }
        # The unrecorded partial is removed, or each failing night would keep another copy.
        assert not list(job.staging.glob("*backlog*"))
    assert job.nightly_rows()[-1]["verified"] is True


def test_a_backlog_part_waits_when_the_disk_has_no_room(home, job):
    old_files(home, ".grok/sessions", 3, first_age=10 * DAY)
    job.space = disk_space.DiskSpace(20 * GIB, 20 * GIB, 0, "test", "now")

    assert jsonl_backup.main() == 0

    assert job.nightly_rows()[-1]["uploaded"] is True
    assert not list(job.staging.glob("*backlog*"))
    assert job.coverage()["backlog"]["files_waiting"] == 2
    assert job.coverage()["backlog"]["problem"] == "not enough free disk space for the next part"


@pytest.mark.parametrize("timeout, expected_parts", [("7200", 1), ("600", 0)])
def test_the_backlog_starts_only_with_time_left_in_the_jobs_own_limit(home, job, monkeypatch, timeout, expected_parts):
    monkeypatch.setenv(jsonl_backup.backup_daily.BACKUP_TIMEOUT_ENV, timeout)
    old_files(home, ".grok/sessions", 3, first_age=10 * DAY)

    assert jsonl_backup.main() == 0

    assert len(job.backlog_rows()) == expected_parts


def test_the_nightly_logs_last_row_stays_the_nightly_run(home, job):
    from brainlayer.health_check import inspect_jsonl_backup_health

    old_files(home, ".grok/sessions", 3, first_age=10 * DAY)
    jsonl_backup.main()

    assert job.backlog_rows(), "this proves nothing unless a part went up"
    last = json.loads(job.log.read_text().splitlines()[-1])
    assert "backlog" not in last["archive"]
    _, issue = inspect_jsonl_backup_health(job.log, now=datetime.now(UTC), max_age_seconds=DAY)
    assert issue is None


def test_coverage_that_cannot_be_saved_raises_an_alert_and_leaves_the_backup_result_alone(home, job, monkeypatch):
    from brainlayer import session_coverage
    from brainlayer.job_alerts import active_alerts

    put(home, ".claude/projects/repo/s.jsonl")

    def full_disk(*args):
        raise OSError("no space at /secret/path")

    with monkeypatch.context() as broken:
        broken.setattr(session_coverage, "write", full_disk)
        assert jsonl_backup.main() == 0
    assert active_alerts()["session-coverage"] == "Session coverage could not be saved (OSError)"

    assert jsonl_backup.main() == 0
    assert "session-coverage" not in active_alerts()
