"""Another tool's SQLite store goes into the archive as one clean copy, and one bad file never costs the night."""

# ruff: noqa: F401, F811  (home and job are imported fixtures)
import gzip
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from brainlayer import backup_sources, jsonl_backup, session_stores
from brainlayer.backup_daily import BackupTimeoutError
from tests.test_session_sources import (
    APP_SUPPORT,
    DAY,
    HOUR,
    LOGIN_FILES,
    archived,
    home,
    job,
    put,
    rows_of,
    tool_with_open_store,
)

SECRET = "made-up-login-value"
NIGHT_TWO = "2030-01-02"


def next_night(monkeypatch, date: str = NIGHT_TWO) -> None:
    monkeypatch.setattr(jsonl_backup, "_today", lambda: date)


def add_rows(path: Path, table: str, *values: str, columns: str = "body TEXT") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(f'CREATE TABLE IF NOT EXISTS "{table}" ({columns})')
        connection.executemany(f'INSERT INTO "{table}" VALUES (?)', [(value,) for value in values])
        connection.commit()


def test_rows_only_in_the_wal_are_there_after_a_restore_and_the_live_files_are_untouched(home, job, tmp_path):
    path = home / ".grok/sessions/s/s.sqlite"
    path.parent.mkdir(parents=True)
    with tool_with_open_store(path) as execute:
        execute("CREATE TABLE messages (body TEXT)")
        execute("INSERT INTO messages VALUES ('only in the WAL')")
        beside = {part: part.read_bytes() for part in path.parent.iterdir()}
        assert jsonl_backup.main() == 0
        assert {part: part.read_bytes() for part in path.parent.iterdir()} == beside

    assert list(job.stored()) == ["source-19/sessions/s/s.sqlite"], "one file, no log beside it"
    assert rows_of(job.stored()["source-19/sessions/s/s.sqlite"], "messages", tmp_path) == [("only in the WAL",)]


_WRITER = """
import sqlite3, sys, time
connection = sqlite3.connect(sys.argv[1], isolation_level=None, timeout=30)
connection.execute("PRAGMA journal_mode=WAL")
connection.execute("CREATE TABLE messages (body TEXT)")
number = 0
while True:
    connection.execute("INSERT INTO messages VALUES (?)", (str(number),))
    number += 1
    if number == 50:
        print("writing", flush=True)
    time.sleep(0.02)
"""


def test_a_store_its_tool_writes_all_the_time_is_archived_and_opens(home, job, tmp_path):
    path = home / ".grok/sessions/s/s.sqlite"
    path.parent.mkdir(parents=True)
    put(home, ".claude/projects/repo/s.jsonl")
    with subprocess.Popen([sys.executable, "-c", _WRITER, str(path)], stdout=subprocess.PIPE, text=True) as tool:
        try:
            assert tool.stdout.readline() == "writing\n"
            assert jsonl_backup.main() == 0
        finally:
            tool.kill()

    stored = job.stored()
    assert set(stored) == {"source-0/repo/s.jsonl", "source-19/sessions/s/s.sqlite"}
    rows = [int(body) for (body,) in rows_of(stored["source-19/sessions/s/s.sqlite"], "messages", tmp_path)]
    assert len(rows) >= 50 and rows == list(range(len(rows))), "a state the store really had, no row missing between"


def test_a_store_in_daily_use_is_archived_every_night_it_changed_and_no_other(home, job, tmp_path, monkeypatch):
    path = home / ".cursor/chats/ws/chat/store.db"
    counts = []
    for night, bodies in enumerate([["one"], ["two"], [], ["three"]], start=1):
        next_night(monkeypatch, f"2030-01-0{night}")
        if bodies:
            add_rows(path, "messages", *bodies)  # Written a moment before the job runs.
        assert jsonl_backup.main() == 0
        counts.append(job.nightly_rows()[-1].get("bundled_file_count", 0))
        assert job.coverage()["tools"]["cursor chats"] == {"on_disk": 1, "in_backup": 1}

    assert counts == [1, 1, 0, 1], "an unchanged store is not sent again"
    newest = archived(job.staging / "claude-jsonl-2030-01-04.tar.gz")["source-17/ws/chat/store.db"]
    assert rows_of(newest, "messages", tmp_path) == [("one",), ("two",), ("three",)]


def test_a_store_written_while_it_is_copied_is_copied_again(home, job, tmp_path, monkeypatch):
    path = home / ".grok/s.sqlite"
    add_rows(path, "messages", "early")
    copy, copied = session_stores._copy_file, []

    def written_meanwhile(source: Path, target: Path) -> None:
        copy(source, target)
        copied.append(source.name)
        if len(copied) == 1:
            add_rows(path, "messages", "meanwhile")

    monkeypatch.setattr(session_stores, "_copy_file", written_meanwhile)
    jsonl_backup.main()

    [stored] = job.stored().values()
    assert rows_of(stored, "messages", tmp_path) == [("early",), ("meanwhile",)]


def test_a_store_written_after_its_copy_does_not_count_and_goes_again(home, job, tmp_path, monkeypatch):
    path = home / ".grok/s.sqlite"
    add_rows(path, "messages", "early")
    bundle = jsonl_backup.create_jsonl_bundle_with_digests

    def written_after(*args, **kwargs):
        made = bundle(*args, **kwargs)
        add_rows(path, "messages", "after")
        return made

    with monkeypatch.context() as patch:
        patch.setattr(jsonl_backup, "create_jsonl_bundle_with_digests", written_after)
        jsonl_backup.main()
    assert job.coverage()["tools"]["grok"] == {"on_disk": 1, "in_backup": 0}

    next_night(monkeypatch)
    jsonl_backup.main()
    stored = archived(job.staging / f"claude-jsonl-{NIGHT_TWO}.tar.gz")["source-19/s.sqlite"]
    assert rows_of(stored, "messages", tmp_path) == [("early",), ("after",)]


def test_a_store_that_opens_but_fails_the_check_is_named_and_not_archived(home, job, tmp_path):
    """Two rows of a page in the wrong order: every read and the rewrite still work, only the check can tell."""
    path = home / ".grok/s.sqlite"
    add_rows(path, "messages", "one", "two")
    content = bytearray(path.read_bytes())
    page = int.from_bytes(content[16:18], "big")  # The table's only page is the second one.
    first, second = slice(page + 8, page + 10), slice(page + 10, page + 12)
    content[first], content[second] = content[second], content[first]
    path.write_bytes(content)
    with closing(sqlite3.connect(path)) as connection:
        assert len(connection.execute("SELECT body FROM messages").fetchall()) == 2
        connection.execute("VACUUM INTO ?", (str(tmp_path / "rewritten.db"),))

    assert jsonl_backup.main() == 0
    assert job.stored() == {}
    assert job.coverage()["unchecked"] == {"grok": 1}


def test_a_store_reached_through_a_link_keeps_the_rows_of_its_wal(home, job, tmp_path):
    target = home / "elsewhere/real.db"
    target.parent.mkdir()
    link = home / ".grok/linked.db"
    link.parent.mkdir()
    link.symlink_to(target)
    with tool_with_open_store(target) as execute:
        execute("CREATE TABLE messages (body TEXT)")
        execute("INSERT INTO messages VALUES ('in the log of the target')")
        jsonl_backup.main()

    assert rows_of(job.stored()["source-19/linked.db"], "messages", tmp_path) == [("in the log of the target",)]


@pytest.mark.parametrize(
    ("relative", "fault", "reason"),
    [
        (".grok/sessions/s.sqlite", "permission", "cannot be read"),
        (".grok/sessions/s.sqlite", "damaged", "damaged, or not a database"),
        (".grok/sessions/s.sqlite", "changing", "kept changing while it was copied"),
        (".grok/sessions/s.sqlite", "no room", "no free disk space for a copy"),
        (".grok/sessions/a.jsonl", "permission", "cannot be read"),
        (".cursor/sessions/a.jsonl", "permission", "cannot be read"),
    ],
)
def test_one_bad_file_or_store_in_any_row_never_costs_another_tool_its_night(
    home, job, monkeypatch, relative, fault, reason
):
    bad = put(home, relative)
    good = [put(home, ".claude/projects/repo/s.jsonl"), put(home, ".grok/sessions/other/b.jsonl")]
    if fault == "permission":
        bad.chmod(0)
    elif fault == "damaged":
        bad.write_bytes(b"SQLite format 3\0" + b"junk" * 500)
    elif fault == "changing":
        monkeypatch.setattr(session_stores, "_copy_once", lambda *args, **kwargs: False)
        monkeypatch.setattr(session_stores, "_WAITS", (0, 0))
    elif fault == "no room":
        monkeypatch.setattr(session_stores, "FREE_FLOOR_BYTES", 2**62)

    assert jsonl_backup.main() == 0

    assert set(job.stored().values()) == {path.read_bytes() for path in good}
    tool = "cursor sessions" if ".cursor" in relative else "grok"
    row = job.nightly_rows()[-1]
    assert row["uploaded"] is True and row["left_out"] == {tool: {reason: 1}}
    assert bad.as_posix() not in json.loads(job.state.read_text())["files"]
    assert bad.name not in json.dumps(row), "a log row names tools, not files"
    coverage = job.coverage()
    if reason in ("cannot be read", "damaged, or not a database"):
        assert coverage["unchecked"] == {tool: 1}
    else:
        assert coverage["left_for_later"] == {reason: {tool: 1}}


@pytest.mark.parametrize("relative", [".claude/projects/repo/busy.jsonl", ".gemini/antigravity-cli/conversations/c.db"])
def test_a_file_rewritten_during_the_run_does_not_fail_the_night_and_goes_again(home, job, monkeypatch, relative):
    busy = put(home, relative)
    other = put(home, ".codex/sessions/2026/r.jsonl")
    real = jsonl_backup.create_jsonl_bundle_with_digests

    def then_rewritten(*args, **kwargs):
        bundle = real(*args, **kwargs)
        busy.write_bytes(b"other bytes of the same file")
        return bundle

    with monkeypatch.context() as during:
        during.setattr(jsonl_backup, "create_jsonl_bundle_with_digests", then_rewritten)
        assert jsonl_backup.main() == 0

    assert set(json.loads(job.state.read_text())["files"]) == {other.as_posix()}
    os.utime(busy, (time.time() - HOUR,) * 2)
    next_night(monkeypatch)
    assert jsonl_backup.main() == 0
    assert busy.read_bytes() in job.stored().values()
    assert busy.as_posix() in json.loads(job.state.read_text())["files"]


def test_a_raw_store_whose_log_disappears_halfway_is_not_called_backed_up(home, job, monkeypatch):
    """The old rows keep raw files, so the database without the log that held its rows is only half a copy."""
    path = home / ".gemini/antigravity-cli/conversations/c.db"
    path.parent.mkdir(parents=True)
    with tool_with_open_store(path) as execute:
        execute("CREATE TABLE messages (body TEXT)")
        execute("INSERT INTO messages VALUES ('row')")
        for part in path.parent.iterdir():
            os.utime(part, (time.time() - HOUR,) * 2)
        Path(f"{path}-wal").chmod(0)
        assert jsonl_backup.main() == 0
        assert path.as_posix() not in json.loads(job.state.read_text())["files"]
        assert job.coverage()["tools"]["antigravity cli conversations"]["in_backup"] == 0
        Path(f"{path}-wal").chmod(0o600)


@pytest.mark.parametrize(
    ("store", "table"),
    [
        (".grok/kv.db", "auth_kv"),
        (".grok/grok.sqlite", "auth_tokens"),
        (".cursor/chats/ws/chat/store.db", "account"),
        (".codex/state_5.sqlite", "auth_kv"),
        (".t3/userdata/providers/kiro/home/data.sqlite3", "auth_sessions"),
        (".t3/userdata/providers/kiro/home/data.sqlite3", "tokens"),
        (".t3/userdata/providers/kiro/home/data.sqlite3", "ACCOUNT"),
        (".local/share/opencode/opencode.db", "control_account"),
        (f"{APP_SUPPORT}/kiro-cli/data.sqlite3", "OAuthTokens"),
        (f"{APP_SUPPORT}/Zed/threads/threads.db", "api_keys"),
        (".gemini/antigravity/conversations/c.db", "userCredentials"),
        (".gemini/antigravity/conversations/d.db", "login"),
        (".grok/a.db", "client-secrets"),
        (".grok/b.db", "session_cookies"),
        (".grok/c.db", "passwords"),
    ],
)
def test_login_tables_are_empty_in_the_copy_and_the_chats_beside_them_are_kept(home, job, tmp_path, store, table):
    path = home / store
    add_rows(path, "messages", "a chat")
    add_rows(path, table, *[f"{SECRET}-{number}" for number in range(300)])
    live = path.read_bytes()

    assert jsonl_backup.main() == 0

    assert path.read_bytes() == live, "the tool's own store is never changed"
    [content] = job.stored().values()
    assert rows_of(content, "messages", tmp_path) == [("a chat",)]
    assert rows_of(content, f'"{table}"', tmp_path) == []
    for archive in job.staging.glob("*.tar.gz"):
        assert SECRET.encode() not in gzip.decompress(archive.read_bytes()), "not in a free page either"
    assert job.nightly_rows()[-1]["login_tables_left_out"] == 1
    [left_out] = job.coverage()["login_tables_left_out"].values()
    assert left_out == 1


def test_login_rows_deleted_or_still_in_the_log_do_not_reach_the_archive(home, job):
    path = home / ".grok/kv.db"
    path.parent.mkdir()
    with tool_with_open_store(path) as execute:
        execute("PRAGMA secure_delete=OFF")
        execute("CREATE TABLE auth_kv (value TEXT)")
        execute("CREATE TABLE messages (body TEXT)")
        execute(f"INSERT INTO messages VALUES ('{SECRET}')")
        execute("DELETE FROM messages")
        execute(f"INSERT INTO auth_kv VALUES ('{SECRET}')")
        assert SECRET.encode() in Path(f"{path}-wal").read_bytes(), "this proves nothing unless the log has it"
        jsonl_backup.main()

    [content] = job.stored().values()
    assert SECRET.encode() not in content


@pytest.mark.parametrize("table", ["authors", "tokenizer_config", "message_account_ids_seen", "sessions", "keys"])
def test_which_table_names_count_as_logins_goes_by_whole_words(home, job, table):
    path = home / ".grok/grok.sqlite"
    add_rows(path, table, "kept")
    jsonl_backup.main()

    expected = 1 if "account" in table else 0  # A whole word in the name is enough, or a login could stay.
    assert job.nightly_rows()[-1]["login_tables_left_out"] == expected


def test_a_store_whose_login_table_cannot_be_removed_is_held_back_and_named(home, job):
    path = home / ".grok/kv.db"
    add_rows(path, "messages", "a chat")
    with closing(sqlite3.connect(path)) as connection:
        # A table of an extension nobody else has: SQLite can neither read it nor drop it.
        connection.execute("PRAGMA writable_schema=ON")
        connection.execute(
            "INSERT INTO sqlite_master VALUES ('table','auth_kv','auth_kv',0,"
            "'CREATE VIRTUAL TABLE auth_kv USING extension_of_the_tool(value)')"
        )
        connection.commit()
    other = put(home, ".grok/sessions/a.jsonl")

    assert jsonl_backup.main() == 0

    assert list(job.stored().values()) == [other.read_bytes()]
    assert job.nightly_rows()[-1]["left_out"] == {"grok": {"its logins could not be removed": 1}}
    assert job.coverage()["unchecked"] == {"grok": 1}


LOGIN_NAMES = (
    *LOGIN_FILES,
    "access_token.json",
    "session_token.json",
    "auth-tokens.json",
    "secrets.json",
    "service_account.json",
    "api_key.json",
    "login.json",
    "auth_state.json",
    "auth.jsonl",
    "accessToken.json",
    "credentials",
)


def test_login_names_stay_out_of_the_added_rows_and_are_counted(home, job):
    kept = [
        put(home, ".kiro/sessions/cli/how-the-tokenizer-works.json"),
        put(home, ".kiro/sessions/cli/login-page-redesign.json"),
        put(home, ".kiro/sessions/cli/0b5d.json"),
    ]
    for name in LOGIN_NAMES:
        put(home, f".kiro/sessions/cli/{name}", SECRET.encode())

    jsonl_backup.main()

    assert set(job.stored().values()) == {path.read_bytes() for path in kept}
    matched = sum(name.endswith((".json", ".jsonl")) for name in LOGIN_NAMES)
    assert job.nightly_rows()[-1]["left_out_by_name"] == {"kiro": matched}
    assert job.coverage()["left_out_by_name"] == {"kiro": matched}


OLD_ROW_FILES = (
    ".cursor/sessions/a.jsonl",
    ".cursor/sessions/a.json",
    ".cursor/sessions/config.json",
    ".cursor/projects/r/agent-transcripts/a.json",
    ".cursor/projects/r/agent-transcripts/a.jsonl",
    ".cursor/projects/r/agent-transcripts/user-settings-chat.json",
    ".cursor/projects/r/agent-transcripts/fix-the-oauth-token-refresh.json",
    ".cursor/acp-sessions/s/meta.json",
    ".cursor/plans/p.md",
    ".gemini/sessions/a.jsonl",
    ".gemini/antigravity-cli/conversations/c.db",
    ".gemini/antigravity-cli/implicit/a.pb",
    ".gemini/antigravity-cli/brain/s/.system_generated/a.jsonl",
    ".gemini/antigravity-cli/brain/s/.system_generated/a.png",
    ".gemini/antigravity-cli/brain/s/.system_generated/config.json",
    ".gemini/antigravity-cli/brain/s/.tempmediaStorage/a.jpg",
    ".gemini/antigravity-cli/cache/projects.json",
)


def test_the_old_rows_still_take_every_file_they_took_before_except_exact_login_names(home, job):
    paths = [put(home, relative) for relative in OLD_ROW_FILES]
    put(home, ".cursor/sessions/auth.json", SECRET.encode())
    put(home, ".cursor/acp-sessions/s/mcp-auth.json", SECRET.encode())

    jsonl_backup.main()

    assert sorted(job.stored().values()) == sorted(path.read_bytes() for path in paths)
    assert job.coverage()["left_out_by_name"] == {"cursor sessions": 1, "cursor acp sessions": 1}


def test_a_link_out_of_the_home_folder_is_not_followed_but_counted(home, job, tmp_path):
    outside = put(tmp_path, "outside/s.jsonl")
    (home / ".grok").mkdir()
    (home / ".grok/linked.jsonl").symlink_to(outside)
    inside = put(home, "inside/s.jsonl")
    (home / ".grok/fine.jsonl").symlink_to(inside)
    logins = put(home, ".ssh/notes.jsonl", SECRET.encode())
    (home / ".grok/innocent.jsonl").symlink_to(logins)

    jsonl_backup.main()

    assert list(job.stored().values()) == [inside.read_bytes()]
    assert job.coverage()["links_outside_home"] == {"grok": 1}
    assert job.coverage()["left_out_by_name"] == {"grok": 1}


def test_a_wrong_checksum_turns_the_run_red_and_the_files_are_sent_again(home, job, monkeypatch):
    path = put(home, ".grok/sessions/a.jsonl")
    with monkeypatch.context() as broken:
        broken.setattr(
            jsonl_backup.backup_daily,
            "upload_file_to_drive_raw",
            lambda *args, **kwargs: {**job.upload(*args, **kwargs), "md5Checksum": "0" * 32},
        )
        assert jsonl_backup.main() == 1

    row = job.nightly_rows()[-1]
    assert (row["status"], row["uploaded"], row["verified"]) == ("failed", False, False)
    assert path.as_posix() not in json.loads(job.state.read_text())["files"]
    assert job.coverage()["tools"]["grok"] == {"on_disk": 1, "in_backup": 0}

    next_night(monkeypatch)
    assert jsonl_backup.main() == 0
    assert job.coverage()["tools"]["grok"] == {"on_disk": 1, "in_backup": 1}


@pytest.mark.parametrize("change", ["archive gone from Drive", "other bytes, same time and size"])
def test_a_file_stops_counting_when_the_evidence_for_it_is_gone(home, job, monkeypatch, change):
    path = put(home, ".grok/sessions/a.jsonl", b"aaa")
    jsonl_backup.main()
    assert job.coverage()["tools"]["grok"]["in_backup"] == 1

    if change == "archive gone from Drive":
        job.md5 = {"another": "archive"}
    else:
        info = path.stat()
        path.write_bytes(b"bbb")
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    job.fail_on = "claude"  # The repair fails too, so nothing may count.
    next_night(monkeypatch)
    assert jsonl_backup.main() == 1
    assert job.coverage()["tools"]["grok"] == {"on_disk": 1, "in_backup": 0}


def test_a_second_run_on_one_date_keeps_the_archive_drive_never_confirmed(home, job, monkeypatch):
    first = put(home, ".grok/sessions/a.jsonl")
    content = first.read_bytes()
    job.fail_on = "claude"
    assert jsonl_backup.main() == 1
    first.unlink()
    second = put(home, ".grok/sessions/b.jsonl")

    job.fail_on = None
    assert jsonl_backup.main() == 0

    assert {data for path in job.kept.values() for data in archived(path).values()} == {content, second.read_bytes()}
    assert len(job.names) == 2, "both archives are on Drive"


def test_a_changed_store_too_large_for_the_nightly_archive_goes_up_after_it(home, job, tmp_path, monkeypatch):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "20000")
    path = home / ".grok/grok.sqlite"
    add_rows(path, "messages", "x" * 30_000)
    jsonl_backup.main()
    state = json.loads(job.state.read_text())
    state["files"][path.as_posix()]["archived_at"] -= DAY
    job.state.write_text(json.dumps(state))
    add_rows(path, "messages", "new")
    note = put(home, ".claude/projects/repo/s.jsonl")

    next_night(monkeypatch)
    assert jsonl_backup.main() == 0

    assert list(archived(job.staging / f"claude-jsonl-{NIGHT_TWO}.tar.gz").values()) == [note.read_bytes()]
    assert job.backlog_rows()[-1]["larger_than_one_part"] is True
    assert job.coverage()["tools"]["grok"] == {"on_disk": 1, "in_backup": 1}


def test_the_time_limit_stops_a_long_statement_in_a_store_and_is_not_mistaken_for_a_bad_file(tmp_path):
    previous = signal.signal(signal.SIGALRM, jsonl_backup._raise_backup_timeout)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        started = time.monotonic()
        with pytest.raises(BackupTimeoutError), session_stores._source_errors():
            with closing(session_stores._connect(tmp_path / "any.db")) as connection:
                connection.execute("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT max(x) FROM n")
        assert time.monotonic() - started < 10
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize("place", ["listing", "copying a store", "reading a file", "comparing with the state"])
def test_the_time_limit_ends_the_run_wherever_it_falls(home, job, monkeypatch, place):
    put(home, ".grok/sessions/s.sqlite")
    put(home, ".grok/sessions/a.jsonl")

    def out_of_time(*args, **kwargs):
        raise BackupTimeoutError("time limit")

    if place == "comparing with the state":
        jsonl_backup.main()
        next_night(monkeypatch)
        monkeypatch.setattr(jsonl_backup, "_source_sha256", out_of_time)
    elif place == "listing":
        monkeypatch.setattr(backup_sources, "live_stat", out_of_time)
    elif place == "copying a store":
        monkeypatch.setattr(session_stores, "_copy_once", out_of_time)
    else:
        monkeypatch.setattr(jsonl_backup, "_add_plain_member", out_of_time)

    assert jsonl_backup.main() == 124


def test_cleanup_keeps_and_names_unmarked_folders(home, job, capsys):
    files = [
        put(job.staging, ".store-manual/only-archive.tar.gz"),
        put(job.staging, ".coverage-manual/only-note"),
        put(job.staging, ".store-old/raw.db"),
    ]
    for path in files:
        os.utime(path.parent, (time.time() - 2 * DAY,) * 2)

    assert jsonl_backup.main() == 0
    assert all(path.is_file() for path in files)
    errors = capsys.readouterr().err
    assert all(path.parent.name in errors for path in files)


def test_only_owned_copy_folders_are_removed_even_when_fresh(tmp_path, capsys):
    import fcntl

    for age, name in ((2 * DAY, ".store-old"), (HOUR, ".store-abc123_x"), (2 * DAY, ".store-1234abcd")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "raw.db").write_bytes(b"copy")
        os.utime(folder, (time.time() - age,) * 2)
    (tmp_path / ".store-1234abcd" / "other").touch()
    chat = tmp_path / ".store-chat-abc123_x"
    chat.mkdir()
    (chat / session_stores._OWNER).write_bytes(session_stores._owner(chat, chat.lstat()))
    (chat / "raw.db").write_bytes(b"private")
    (tmp_path / ".store-symlink0").symlink_to(tmp_path / ".store-old", target_is_directory=True)
    nested = tmp_path / "other" / ".store-1234abcd"
    nested.mkdir(parents=True)
    with (tmp_path / ".jsonl-backup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jsonl_backup._cleanup_stale_staging_temps(tmp_path)
        assert (chat / "raw.db").exists()

    jsonl_backup._cleanup_stale_staging_temps(tmp_path)

    assert not chat.exists()
    assert (tmp_path / ".store-abc123_x" / "raw.db").exists()
    assert nested.exists() and (tmp_path / ".store-symlink0").is_symlink()
    assert (tmp_path / ".store-old" / "raw.db").exists()
    assert (tmp_path / ".store-1234abcd" / "other").exists()
    warnings = capsys.readouterr().err
    assert all(name in warnings for name in (".store-old", ".store-symlink0", ".store-1234abcd"))


def test_other_owner_and_linked_files_are_left_and_named(tmp_path, monkeypatch, capsys):
    other = tmp_path / ".store-abcdefgh"
    linked = tmp_path / ".store-01234567"
    other.mkdir()
    linked.mkdir()
    (other / "raw.db").write_bytes(b"keep")
    (linked / "raw.db").symlink_to(other / "raw.db")
    (other / session_stores._OWNER).write_bytes(session_stores._owner(other, other.lstat()))
    for path in (other, linked):
        os.utime(path, (time.time() - 2 * DAY,) * 2)
    original, inode = os.fstat, other.stat().st_ino

    def foreign(fd):
        info = original(fd)
        return os.stat_result((*info[:4], info.st_uid + 1, *info[5:])) if info.st_ino == inode else info

    monkeypatch.setattr(os, "fstat", foreign)
    jsonl_backup._cleanup_stale_staging_temps(tmp_path)
    assert (linked / "raw.db").is_symlink() and (other / "raw.db").read_bytes() == b"keep"
    errors = capsys.readouterr().err
    assert f"{other.name} (foreign owner)" in errors and linked.name in errors


@pytest.mark.parametrize("marker", [None, b"", b".store-chat-1234", b"another folder"])
def test_an_empty_folder_of_a_killed_run_does_not_stop_the_stores(home, job, marker):
    """Killed between making the folder and its marker, or between removing them. Other content stays."""
    folder = job.staging / ".store-chat-1234abcd"
    folder.mkdir(parents=True)
    if marker is not None:
        (folder / session_stores._OWNER).write_bytes(marker)
    put(home, ".grok/sessions/s.sqlite")
    assert jsonl_backup.main() == 0
    assert folder.exists() is (marker == b"another folder")
    assert bool(job.nightly_rows()[-1].get("left_out")) is (marker == b"another folder")


def test_an_owned_copy_that_cannot_be_removed_stops_stores_but_not_plain_files(home, job, monkeypatch, capsys):
    folder = job.staging / ".store-chat-1234abcd"
    folder.mkdir(parents=True)
    (folder / session_stores._OWNER).write_bytes(session_stores._owner(folder, folder.lstat()))
    (folder / "raw.db").write_bytes(b"invented-token-leftover")
    put(home, ".grok/sessions/s.sqlite")
    put(home, ".grok/sessions/a.jsonl")
    original = os.unlink

    def refuse(path, *args, **kwargs):
        if Path(path).name == "raw.db":
            raise PermissionError("invented refusal")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", refuse)
    monkeypatch.setattr(session_stores, "clean_copy", lambda *a, **k: pytest.fail("started a new store"))
    assert jsonl_backup.main() == 0
    assert list(job.stored().values()) == [b".grok/sessions/a.jsonl"]
    assert "leftover" in str(job.nightly_rows()[-1]["left_out"])
    assert ".store-chat-1234abcd" in capsys.readouterr().err


@pytest.mark.parametrize(("prefix", "database"), [(".store-", "clean.db"), (".coverage-", "store.db")])
def test_only_old_intact_copy_folders_are_removed(home, job, monkeypatch, capsys, prefix, database):
    job.staging.mkdir()
    with monkeypatch.context() as interrupted:
        interrupted.setattr(session_stores, "remove_copy", lambda path: None)
        folders = {}
        for case in ("old", "recent", "note", "link", "wrong marker", "nested"):
            with session_stores._copy_folder(job.staging, prefix) as folder:
                folders[case] = folder
                (folder / database).write_bytes(b"private copy")
    (folders["note"] / "note").write_bytes(b"keep")
    (folders["link"] / f"{database}-wal").symlink_to(folders["note"] / "note")
    (folders["nested"] / f"{database}-shm").mkdir()
    marker = session_stores._OWNER
    (folders["wrong marker"] / marker).write_bytes((folders["old"] / marker).read_bytes())
    for case, folder in folders.items():
        if case != "recent":
            os.utime(folder, (time.time() - 2 * DAY,) * 2)

    assert jsonl_backup.main() == 0
    assert not folders.pop("old").exists()
    errors = capsys.readouterr().err
    for folder in folders.values():
        assert (folder / database).read_bytes() == b"private copy"
        assert folder.name in errors
    assert (folders["note"] / "note").read_bytes() == b"keep"


def test_same_name_receipt_does_not_hide_a_failed_replacement(home, job, monkeypatch):
    put(home, ".grok/sessions/a.jsonl")
    assert jsonl_backup.main() == 0
    original = job.names[0]
    second = put(home, ".grok/sessions/b.jsonl", b"last copy")
    job.fail_on = original
    assert jsonl_backup.main() == 1
    second.unlink()
    assert job.coverage()["backlog"]["archives_not_sent"] == 1

    next_night(monkeypatch, "2031-01-01")
    job.fail_on = None
    assert jsonl_backup.main() == 0
    assert job.names == [original, original]
    assert list(archived(job.kept[original]).values()) == [b"last copy"]
    assert job.coverage()["backlog"]["archives_not_sent"] == 0


def test_a_retry_cannot_roll_back_a_newer_copy_with_the_same_mtime(home, job, monkeypatch):
    path = put(home, ".grok/sessions/s.jsonl", b"old")
    job.fail_on = "claude"
    assert jsonl_backup.main() == 1
    before = path.stat()
    path.write_bytes(b"new")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    job.fail_on = None
    next_night(monkeypatch)
    assert jsonl_backup.main() == 0
    assert len(job.names) == 2
    assert job.recorded()[str(path)] == f"claude-jsonl-{NIGHT_TWO}.tar.gz"


def test_a_local_only_archive_is_not_sent_on_an_empty_night(home, job, monkeypatch):
    path = put(home, ".grok/sessions/s.jsonl")
    result = jsonl_backup.run_backup(staging_dir=job.staging, state_path=job.state, log_path=job.log, upload=False)
    path.unlink()
    next_night(monkeypatch)
    assert jsonl_backup.main() == 0
    assert job.names == []
    assert Path(result["archive"]).is_file()
    assert job.coverage()["backlog"]["archives_not_sent"] == 0


def test_a_local_only_run_cannot_overwrite_a_pending_night(home, job):
    first = put(home, ".grok/sessions/a.jsonl")
    job.fail_on = "claude"
    assert jsonl_backup.main() == 1
    [pending] = job.archives()
    packed = pending.read_bytes()
    first.unlink()
    put(home, ".grok/sessions/b.jsonl")
    with pytest.raises(FileExistsError, match="pending"):
        jsonl_backup.run_backup(staging_dir=job.staging, state_path=job.state, log_path=job.log, upload=False)
    assert pending.read_bytes() == packed


def test_a_copy_of_an_empty_or_unusual_store_keeps_what_it_has(tmp_path):
    empty = tmp_path / "empty.db"
    empty.touch()
    with session_stores.clean_copy(empty, tmp_path) as copy:
        assert (copy.size, copy.login_tables, copy.login_values) == (0, (), 0)

    path = tmp_path / "full.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            "PRAGMA user_version=7;"
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, body TEXT);"
            "INSERT INTO messages VALUES (41, 'hello world');"
            "CREATE VIRTUAL TABLE search USING fts5(body);"
            "INSERT INTO search VALUES ('hello world');"
            "CREATE VIEW recent AS SELECT * FROM messages;"
            "CREATE TRIGGER t AFTER INSERT ON messages BEGIN SELECT 1; END;"
        )
    with session_stores.clean_copy(path, tmp_path) as copy, closing(sqlite3.connect(copy.path)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (7,)
        assert connection.execute("SELECT * FROM recent").fetchall() == [(41, "hello world")]
        assert connection.execute("SELECT count(*) FROM search WHERE search MATCH 'hello'").fetchone() == (1,)
    assert not list(tmp_path.glob(".store-*"))


def test_a_file_put_back_with_an_older_date_is_recorded_and_not_sent_every_night(home, job, monkeypatch):
    path = put(home, ".claude/projects/repo/s.jsonl", b"new\n", age=HOUR)
    jsonl_backup.main()
    put(home, ".claude/projects/repo/s.jsonl", b"restored\n", age=5 * DAY)
    next_night(monkeypatch)
    jsonl_backup.main()

    assert job.recorded()[path.as_posix()] == f"claude-jsonl-{NIGHT_TWO}.tar.gz"
    assert job.coverage()["tools"]["claude"] == {"on_disk": 1, "in_backup": 1}
    next_night(monkeypatch, "2030-01-03")
    jsonl_backup.main()
    assert len(job.names) == 2


def test_an_emptied_drive_folder_counts_on_the_same_night_even_if_nothing_can_be_sent(home, job, monkeypatch):
    put(home, ".claude/projects/repo/s.jsonl")
    jsonl_backup.main()
    job.md5.clear()
    job.fail_on = "claude-jsonl-"
    next_night(monkeypatch)

    assert jsonl_backup.main() == 1
    assert job.coverage()["tools"]["claude"] == {"on_disk": 1, "in_backup": 0}


def test_resuming_an_older_archive_preserves_tonights_damage_reason(home, job, monkeypatch):
    path = put(home, ".grok/sessions/s.sqlite")
    job.fail_on = "claude"
    assert jsonl_backup.main() == 1
    path.write_bytes(b"SQLite format 3\0" + b"junk" * 500)
    next_night(monkeypatch)
    job.fail_on = None
    assert jsonl_backup.main() == 0
    assert job.backlog_rows()[-1]["resumed"] is True
    assert job.coverage()["unchecked"] == {"grok": 1}


def test_orphan_marker_cannot_claim_a_new_archive_for_the_same_date(home, job, monkeypatch):
    next_night(monkeypatch)
    job.staging.mkdir()
    archive = job.staging / f"claude-jsonl-{NIGHT_TWO}.tar.gz"
    orphan = jsonl_backup._pending_marker(archive, "a" * 64)
    orphan.touch()
    unrelated = jsonl_backup._pending_marker(archive, "b" * 64)
    unrelated.write_bytes(b"keep")
    put(home, ".grok/sessions/a.jsonl")
    assert jsonl_backup.main() == 0
    assert not orphan.exists()
    assert unrelated.read_bytes() == b"keep"
    assert archive.is_file() and job.names == [archive.name]
    assert job.coverage()["backlog"]["archives_not_sent"] == 0


def test_quiet_night_clears_only_the_orphan_marker_beside_a_proven_archive(home, job, monkeypatch):
    put(home, ".grok/sessions/a.jsonl")
    assert jsonl_backup.main() == 0
    archive = job.staging / job.names[0]
    current = jsonl_backup._pending_marker(archive, jsonl_backup._sha256_file(archive))
    current.touch()
    orphan = jsonl_backup._pending_marker(archive, "a" * 64)
    orphan.touch()

    next_night(monkeypatch)
    assert jsonl_backup.main() == 0
    assert not orphan.exists()
    assert current.exists()
    assert job.names == [archive.name]
    assert job.coverage()["backlog"]["archives_not_sent"] == 0
