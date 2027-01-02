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
from types import SimpleNamespace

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
    "grok session metadata": ".grok/agent-host-daemon/sessions/s/meta.json",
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
    "antigravity prompt history": ".gemini/antigravity-cli/history.jsonl",
    "antigravity conversation summaries": ".gemini/antigravity-cli/conversation_summaries.db",
    "zed": f"{APP_SUPPORT}/Zed/threads/threads.db",
    "opencode": ".local/share/opencode/opencode.db",
    "opencode parts": ".local/share/opencode/storage/message/s/m.json",
    "kiro": ".kiro/sessions/cli/s.jsonl",
    "kiro store": f"{APP_SUPPORT}/kiro-cli/data.sqlite3",
    "claude transcripts": ".claude/transcripts/s.jsonl",
    "claude transcripts of another account": ".claude-work/transcripts/s.jsonl",
    "vs code chat": f"{APP_SUPPORT}/Code/User/workspaceStorage/ws/chatSessions/s.json",
    "vs code chat as lines": f"{APP_SUPPORT}/Code/User/workspaceStorage/ws/chatSessions/s.jsonl",
    "vs code chat without a folder": f"{APP_SUPPORT}/Code/User/globalStorage/emptyWindowChatSessions/s.json",
    "vs code insiders chat": f"{APP_SUPPORT}/Code - Insiders/User/workspaceStorage/ws/chatSessions/s.json",
    "vscodium chat": f"{APP_SUPPORT}/VSCodium/User/workspaceStorage/ws/chatSessions/s.json",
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


def rows_of(store: Path | bytes, table: str, scratch: Path) -> list[tuple]:
    """Restore a store from an archive, or read one on disk, and return a table's rows."""
    if isinstance(store, bytes):
        path = scratch / f"restored-{hashlib.sha256(store).hexdigest()[:12]}.db"
        path.write_bytes(store)
        store = path
    with closing(sqlite3.connect(store)) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        return connection.execute(f"SELECT * FROM {table}").fetchall()


def archived(archive: Path) -> dict[str, bytes]:
    with tarfile.open(archive, "r:gz") as tar:
        return {member.name: tar.extractfile(member).read() for member in tar.getmembers() if member.isfile()}


class FakeDrive:
    """Keeps a copy of every uploaded archive by name, and its checksum by object id."""

    def __init__(self, monkeypatch, folder: Path):
        self.folder = folder
        self.folder.mkdir()
        self.kept: dict[str, Path] = {}
        self.wrong_checksum = False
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
        content = Path(path).read_bytes()
        if self.wrong_checksum:
            content = content[:-1]
        self.kept[name] = self.folder / name
        self.kept[name].write_bytes(content)
        md5 = hashlib.md5(content).hexdigest()
        self.md5[f"id-{len(self.names)}"] = md5
        return {"id": f"id-{len(self.names)}", "name": name, "size": str(Path(path).stat().st_size), "md5Checksum": md5}


@pytest.fixture
def home(monkeypatch) -> Path:
    return Path(os.environ["HOME"])


@pytest.fixture
def job(tmp_path, monkeypatch):
    """The installed entry point, with a fake Drive and a disk that has room."""
    drive = FakeDrive(monkeypatch, tmp_path / "drive")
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
    drive.recorded = lambda: {
        path: entry["archive"] for path, entry in json.loads(drive.state.read_text())["files"].items()
    }
    drive.archives = lambda: sorted(drive.staging.glob("*.tar.gz"), key=lambda path: path.stat().st_mtime_ns)
    # Oldest first, so the newest copy of a file wins; a folder lists its files in any order.
    drive.stored = lambda: {name: content for path in drive.archives() for name, content in archived(path).items()}
    return drive


@pytest.mark.parametrize("source", ADDED_SESSIONS)
def test_the_old_list_misses_each_source_and_the_job_archives_it(source, home, job, tmp_path):
    path = put(home, ADDED_SESSIONS[source])

    old_list = backup_sources.source_roots(home)[:ORIGINAL_ROWS]
    assert jsonl_backup._discover_jsonl_candidates(old_list) == []

    assert jsonl_backup.main() == 0

    [stored] = job.stored().values()
    if path.name.endswith(backup_sources.SQLITE_SUFFIXES):
        assert rows_of(stored, "messages", tmp_path) == [(ADDED_SESSIONS[source],)]
    else:
        assert stored == path.read_bytes()


def test_antigravitys_history_and_summaries_are_in_the_archive_and_counted_as_backed_up(home, job, tmp_path):
    history, summaries = (
        put(home, ADDED_SESSIONS[f"antigravity {name}"]) for name in ("prompt history", "conversation summaries")
    )

    assert jsonl_backup.main() == 0

    stored = {Path(member).name: content for member, content in job.stored().items()}
    assert stored.keys() == {history.name, summaries.name}
    assert stored[history.name] == history.read_bytes()
    assert rows_of(stored[summaries.name], "messages", tmp_path) == rows_of(summaries, "messages", tmp_path) != []
    tools = job.coverage()["tools"]
    assert tools["prompt history"] == tools["antigravity cli summaries"] == {"on_disk": 1, "in_backup": 1}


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
        "claude transcripts",
        "editor chats",
        "antigravity cli summaries",
        "t3 database",
        "t3 attachments",
        "cursor app database",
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


def test_a_store_in_an_old_row_keeps_its_raw_files(home, job, tmp_path):
    """The first twelve rows keep their contract: the database, its WAL and its shared-memory file, byte for byte."""
    path = home / ".gemini/antigravity-cli/conversations/c.db"
    path.parent.mkdir(parents=True)
    with tool_with_open_store(path) as execute:
        execute("CREATE TABLE messages (body TEXT)")
        execute("INSERT INTO messages VALUES ('only in the WAL')")
        parts = (path, Path(f"{path}-wal"), Path(f"{path}-shm"))
        for part in parts:
            os.utime(part, (time.time() - HOUR,) * 2)
        jsonl_backup.main()
        stored = job.stored()
        assert stored == {f"source-8/{part.name}": part.read_bytes() for part in parts}

    restored = tmp_path / "restored"
    restored.mkdir()
    for member, content in stored.items():
        (restored / Path(member).name).write_bytes(content)
    assert rows_of(restored / path.name, "messages", tmp_path) == [("only in the WAL",)]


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
        {Path(name).name if "source-0" in name else name for name in archived(path)} for path in job.archives()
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
    backlog = job.coverage()["backlog"]
    assert (backlog["files_waiting"], backlog["runs_without_progress"], backlog["problem"]) == (4, 0, None)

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


def test_a_failed_backlog_part_leaves_the_nightly_result_alone_and_the_next_run_sends_it(home, job, monkeypatch):
    """Deleting the archive would destroy what may be the only copy of a file that is gone by tomorrow."""
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "100")
    files = old_files(home, ".grok/sessions", 4, first_age=10 * DAY)
    job.fail_on = "backlog"

    assert jsonl_backup.main() == 0

    assert job.nightly_rows()[-1]["uploaded"] is True
    backlog = job.coverage()["backlog"]
    assert (backlog["files_waiting"], backlog["runs_without_progress"]) == (3, 1)
    assert backlog["problem"] == "stopped by RuntimeError"
    [kept] = job.staging.glob("*backlog*")
    [member] = archived(kept)
    assert job.backlog_rows()[-1]["kept"] is True
    gone = home / ".grok" / member.partition("/")[2]
    content = gone.read_bytes()
    gone.unlink()

    job.fail_on = None
    monkeypatch.setattr(jsonl_backup, "_today", lambda: "2030-01-02")
    assert jsonl_backup.main() == 0

    assert kept.name in job.names and archived(kept)[member] == content
    assert job.backlog_rows()[1]["resumed"] is True
    assert set(job.stored().values()) == {content, *(path.read_bytes() for path in files if path != gone)}
    assert job.coverage()["backlog"]["archives_not_sent"] == 0


def test_an_old_archive_sent_late_never_replaces_the_record_of_a_newer_one(home, job, monkeypatch):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "100")
    old_files(home, ".grok/sessions", 2, first_age=10 * DAY)
    job.fail_on = "backlog"
    jsonl_backup.main()
    [kept] = job.staging.glob("*backlog*")
    [member] = archived(kept)
    changed = put(home, f".grok/{member.partition('/')[2]}", b"written since")

    job.fail_on = None
    monkeypatch.setattr(jsonl_backup, "_today", lambda: "2030-01-02")
    jsonl_backup.main()

    assert kept.name in job.names
    assert job.recorded()[changed.as_posix()] == "claude-jsonl-2030-01-02.tar.gz"
    assert job.coverage()["tools"]["grok"] == {"on_disk": 2, "in_backup": 2}


def test_unsent_archives_never_fill_the_disk(home, job, monkeypatch):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "100")
    old_files(home, ".grok/sessions", 9, first_age=10 * DAY)
    job.fail_on = "backlog"

    for night in range(1, 7):
        monkeypatch.setattr(jsonl_backup, "_today", lambda night=night: f"2030-01-0{night}")
        assert jsonl_backup.main() == 0
        assert len(list(job.staging.glob("*backlog*"))) == min(night, jsonl_backup.BACKLOG_MAX_UNSENT_PARTS)
    assert job.coverage()["backlog"]["problem"] == "3 finished archives are not sent yet"


def test_a_part_that_can_never_be_sent_does_not_hold_up_the_files_behind_it(home, job, monkeypatch):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "100")
    old_files(home, ".grok/sessions", 5, first_age=10 * DAY)
    job.fail_on = "backlog"
    jsonl_backup.main()
    [stuck] = job.staging.glob("*backlog*")

    job.fail_on = stuck.name
    monkeypatch.setattr(jsonl_backup, "_today", lambda: "2030-01-02")
    jsonl_backup.main()

    assert len(set(job.stored())) == 5 and job.coverage()["backlog"]["files_waiting"] == 0
    assert stuck.exists() and job.coverage()["backlog"]["archives_not_sent"] == 1


def test_a_file_in_use_does_not_hold_up_the_files_behind_it(home, job, monkeypatch):
    """The newest waiting file comes first; while its tool writes it, the parts take the ones after it."""
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "100")
    put(home, ".t3/userdata/providers/busy/log.jsonl", b"b" * 101, age=5)
    old_files(home, ".grok/sessions", 3, first_age=10 * DAY)

    jsonl_backup.main()

    assert len([name for name in job.stored() if name.startswith("source-19/")]) == 3
    assert job.backlog_rows()[0]["left_out"] == {"t3 provider busy": {"in use": 1}}


def test_a_unit_larger_than_a_part_goes_alone_with_its_size_in_the_log(home, job, monkeypatch):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "100")
    put(home, ".grok/sessions/small-new.jsonl", b"n" * 10, age=10 * DAY)
    put(home, ".grok/sessions/large.jsonl", b"l" * 500, age=11 * DAY)
    put(home, ".grok/sessions/small-old.jsonl", b"o" * 10, age=12 * DAY)

    jsonl_backup.main()

    large, small = job.backlog_rows()
    assert (large["bundled_file_count"], large["bundled_source_bytes"], large["larger_than_one_part"]) == (1, 500, True)
    assert (small["bundled_source_bytes"], small["larger_than_one_part"]) == (10, False)


@pytest.mark.parametrize(
    "room",
    [0, 1_310_720, 2 * 1024**2, None, "available"],
    ids=["none", "snapshot", "overhead", "during-write", "available"],
)
def test_a_backlog_part_waits_when_the_disk_has_no_room(home, job, room, monkeypatch):
    put(home, ".codex/sessions/new.jsonl.zst", age=5 * DAY)
    put(home, ".codex/sessions/one.jsonl.zst", os.urandom(1024**2), age=10 * DAY)

    def space(*args, **kwargs):
        remaining = room
        if remaining == "available":
            return disk_space.DiskSpace(20 * GIB, 20 * GIB, 0, "test", "now")
        if remaining is None:
            growing = any(p.stat().st_size > 100_000 for p in job.staging.glob(".*backlog*.tmp"))
            remaining = 0 if growing else GIB
        return disk_space.DiskSpace(100 * GIB, 2 * GIB + remaining, 98 * GIB - remaining, "test", "now")

    monkeypatch.setattr(disk_space, "measure_disk_space", space)

    assert jsonl_backup.main() == 0

    assert job.nightly_rows()[-1]["uploaded"] is True
    assert not list(job.staging.glob("*backlog*"))
    assert job.coverage()["backlog"]["files_waiting"] == 1
    assert job.coverage()["backlog"]["problem"] == "not enough free disk space for the next part"


@pytest.mark.parametrize("timeout, expected_parts", [("7200", 1), ("600", 0)])
def test_the_backlog_starts_only_with_time_left_in_the_jobs_own_limit(home, job, monkeypatch, timeout, expected_parts):
    monkeypatch.setenv(jsonl_backup.backup_daily.BACKUP_TIMEOUT_ENV, timeout)
    old_files(home, ".grok/sessions", 3, first_age=10 * DAY)

    assert jsonl_backup.main() == 0

    assert len(job.backlog_rows()) == expected_parts


@pytest.mark.parametrize(
    "hour, limit, least, most",
    [
        (6, "7200", 3600, 4500),
        (19, "7200", 3600, 4500),
        (20, "7200", 2640, 2700),
        (23, "7200", 2640, 2700),
        (5, "7200", 2640, 2700),
        (14, "3600", 3240, 3300),
    ],
)
def test_time_for_the_parts_after_the_nightly_run(home, job, monkeypatch, hour, limit, least, most):
    """An hour by day for a large weekly copy, no more than before at night, and never past the job's own limit."""
    given, drain = [], jsonl_backup._drain_backlog

    def watch(*args, seconds, **kwargs):
        given.append(seconds)
        return drain(*args, seconds=seconds, **kwargs)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return super().now(tz).replace(hour=hour)

    monkeypatch.setattr(jsonl_backup, "_drain_backlog", watch)
    monkeypatch.setattr(jsonl_backup, "dt", SimpleNamespace(**(vars(jsonl_backup.dt) | {"datetime": Clock})))
    monkeypatch.setenv(jsonl_backup.backup_daily.BACKUP_TIMEOUT_ENV, limit)

    assert jsonl_backup.main() == 0

    assert len(given) == 1 and least <= given[0] <= most


def test_the_nightly_logs_last_row_stays_the_nightly_run(home, job):
    from brainlayer.health_check import inspect_jsonl_backup_health

    old_files(home, ".grok/sessions", 3, first_age=10 * DAY)
    jsonl_backup.main()

    assert job.backlog_rows(), "this proves nothing unless a part went up"
    last = json.loads(job.log.read_text().splitlines()[-1])
    assert "backlog" not in last["archive"]
    _, issue = inspect_jsonl_backup_health(job.log, now=datetime.now(UTC), max_age_seconds=DAY)
    assert issue is None


def test_coverage_that_cannot_be_saved_raises_an_alert_and_leaves_the_backup_result_alone(
    home, job, monkeypatch, tmp_path
):
    import errno
    from types import SimpleNamespace

    from brainlayer import session_coverage
    from brainlayer.health_check import HealthCheckConfig, run_health_check
    from brainlayer.health_verdict import GREEN, RED
    from brainlayer.job_alerts import active_alerts
    from tests.test_stability_health_check import _make_db, _ok_canary

    put(home, ".claude/projects/repo/s.jsonl")
    path = session_coverage.coverage_path()
    config = HealthCheckConfig(
        db_path=tmp_path / "fixture.db",
        state_path=tmp_path / "health.json",
        session_coverage_path=path,
        jsonl_backup_log_path=job.log,
        source_jsonl_globs=[],
    )
    _make_db(config.db_path, total=1, vector_rows=1)

    def sweep():
        run_health_check(
            config,
            ps_output_fn=lambda: "",
            socket_request_fn=_ok_canary,
            command_runner=lambda args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        )
        return json.loads(config.state_path.read_text())["verdict"]["checks"]["transcripts"]["state"]

    assert jsonl_backup.main() == 0
    first = job.coverage()
    assert sweep() == GREEN
    gap = put(home, ".another/sessions/a.jsonl")
    write = session_coverage.write
    pending = []

    def full_disk(target, document):
        if target == path:
            pending.append((document["uncovered"], session_coverage.read_nightly(path, job.log)))
            raise OSError(errno.ENOSPC, "no space at /secret/path")
        write(target, document)

    with monkeypatch.context() as broken:
        broken.setattr(session_coverage, "write", full_disk)
        assert jsonl_backup.main() == 0
    assert active_alerts()["session-coverage"] == "Session coverage could not be saved (OSError)"
    assert pending == [({".another": 1}, (first, True))]
    assert job.coverage() == first
    assert sweep() == RED
    assert first["run_id"] == job.nightly_rows()[0]["run_id"] != job.nightly_rows()[1]["run_id"]

    gap.unlink()
    assert jsonl_backup.main() == 0
    assert "session-coverage" not in active_alerts()
    assert job.coverage()["run_id"] == job.nightly_rows()[-1]["run_id"]
    assert sweep() == GREEN


def test_grok_metadata_keeps_the_old_archive_layout(home, job):
    old = put(home, ".grok/sessions/s/log.jsonl")
    meta = put(home, ADDED_SESSIONS["grok session metadata"], b'{"title":"invented"}')
    put(home, ".grok/agent-host-daemon/sessions/s/access-token.json")
    assert jsonl_backup.main() == 0
    assert job.stored() == {
        "source-19/sessions/s/log.jsonl": old.read_bytes(),
        "source-19/agent-host-daemon/sessions/s/meta.json": meta.read_bytes(),
    }
    assert job.coverage()["tools"]["grok"]["in_backup"] == 2


def test_one_night_separates_pending_files_from_unknown_sessions(home, job):
    for relative in (
        ".t3/userdata/attachments/thread/a.jsonl",
        ".t3/dev/app.sqlite",
        f"{APP_SUPPORT}/Cursor/User/globalStorage/conversation-search.db",
        ".t3/userdata/device/agent-device/sessions/a.json",
        ".agent-device/metro-sessions/t3-0123456789abcdef01234567.json",
        f"{APP_SUPPORT}/Cursor/molten/sessions/a.json",
        f"{APP_SUPPORT}/Cursor/dune-reliability/sessions/a.json",
        ADDED_SESSIONS["grok session metadata"],
        ADDED_SESSIONS["antigravity prompt history"],
        ADDED_SESSIONS["antigravity conversation summaries"],
    ):
        put(home, relative)
    assert jsonl_backup.main() == 0
    report = job.coverage()
    assert report["uncovered"] == {}
    assert set(report["decision_pending"]) == {
        "t3 development database",
        "cursor conversation search",
        "cursor cloud chats",
    }
    assert len(job.stored()) == 4
    assert report["tools"]["t3 attachments"]["in_backup"] == 1
    put(home, ".t3/userdata/attachments-wal/sessions/a.jsonl")
    put(home, ".newagent/sessions/a.jsonl")
    assert jsonl_backup.main() == 0
    assert job.coverage()["uncovered"] == {".t3": 1, ".newagent": 1}
