"""No session is left out without a word: in use, oddly named, hidden, waiting for ever, or beside a login."""

# ruff: noqa: F401, F811  (home, job and night are imported fixtures)
import gzip
import json
import os
import shutil
import sqlite3
import tarfile
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brainlayer import backup_sources, jsonl_backup, session_coverage, session_stores
from tests.test_backup_nights import night
from tests.test_session_coverage import APP_SUPPORT, LINE, measured, notes, red, state_of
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

SECRET = "made-up-login-value"
GEMINI_CHAT = ADDED_SESSIONS["gemini cli chats"]  # Its third folder has the project's name.
GEMINI_PROJECT = str(Path(GEMINI_CHAT).parents[1])


def said(job, days: float = 0) -> tuple[list[str], list[str]]:
    return session_coverage.judge(job.coverage(), now=datetime.now(UTC) + timedelta(days=days))


# 1. A folder's name


@pytest.mark.parametrize("name", ["skills", "plugins", "cache", "worktrees", "extensions", "node_modules"])
@pytest.mark.parametrize(
    "path",
    [
        GEMINI_CHAT.replace("project", "{}"),
        ".grok/sessions/{}/a.jsonl",
        ".cursor/chats/{}/c/store.db",
        ".codex/archived_sessions/{}/rollout-a.jsonl",
    ],
)
def test_a_session_is_archived_whatever_its_project_is_called(home, job, path, name):
    put(home, path.format(name))

    jsonl_backup.main()

    assert len(job.stored()) == 1
    assert said(job)[0] == []


def test_what_a_folder_name_still_leaves_out_is_counted_by_the_job_and_by_the_check(home, job):
    for relative in (".grok/plugins/p/a.jsonl", ".grok/skills/s/b.jsonl", ".cursor/projects/r/cache/c.db"):
        put(home, relative)

    jsonl_backup.main()

    counts = {"grok": 2, "cursor project databases": 1}
    assert job.stored() == {}
    assert job.nightly_rows()[-1]["left_out_by_folder"] == job.coverage()["left_out_by_folder"] == counts


def test_the_search_skips_the_same_folders_as_the_job(home):
    put(home, ".newagent/plugins/p/sessions/example.jsonl")
    assert red(measured(home)) == []
    put(home, ".newagent/sessions/plugins/a.jsonl")
    assert red(measured(home)) == ["not in the backup: .newagent 1"]


# 2. In use at every run


def test_a_transcript_in_use_every_night_is_archived_and_again_once_it_grew(home, job, night):
    path = put(home, ".claude/projects/repo/long.jsonl", b"")
    sizes = []
    for number in range(1, 8):
        with path.open("ab") as handle:  # The tool is halfway through a line when the job reads the file.
            handle.write(b'{"role": "user", "night": %d}\n{"role": "assistant", "text": "half' % number)
        os.utime(path, (time.time() + (number - 1) * DAY - 60,) * 2)
        assert night(number) == (0, [])
        newest = archived(job.kept[job.names[-1]])["source-0/repo/long.jsonl"] if job.names else b""
        assert path.read_bytes().startswith(newest)
        sizes.append(len(newest))
        with path.open("ab") as handle:
            handle.write(b' written"}\n')
    assert sizes[1] and sizes == sorted(sizes) and len(set(sizes)) == 4, "every second night, and more each time"

    os.utime(path, (time.time() + 7 * DAY - HOUR,) * 2)
    assert night(8) == (0, [])
    whole = archived(job.kept[job.names[-1]])["source-0/repo/long.jsonl"]
    assert whole == path.read_bytes() and all(map(json.loads, whole.splitlines()))


def test_a_file_in_use_that_could_not_be_sent_is_tried_every_night_and_red_after_three(home, job, night):
    path = home / ".claude/projects/repo/long.jsonl"

    def in_use(number: int) -> tuple[int, list[str]]:
        put(home, ".claude/projects/repo/long.jsonl")
        os.utime(path, (time.time() + (number - 1) * DAY - 60,) * 2)
        code, lines = night(number)
        # The archives here carry the real clock, so night 3 also calls them two days old and not sent.
        return code, [line for line in lines if not line.startswith("finished archives not sent yet")]

    job.fail_on = "claude-jsonl-"
    assert in_use(1) == (0, []), "in use for the first time: it can wait for a night"
    assert in_use(2) == (1, [])
    assert in_use(3) == (1, ["in no archive for three nights: claude 1"])
    job.fail_on = None
    assert in_use(4) == (0, [])
    assert job.coverage()["tools"]["claude"] == {"on_disk": 1, "in_backup": 1}


def test_a_waiting_file_that_is_in_use_every_night_goes_up_too(home, job, night, monkeypatch):
    """It has no room in the nightly archive, so only the parts for old files can take it."""
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "100")
    path = put(home, ".grok/sessions/large.jsonl", b"l" * 500)

    for number in (1, 2):
        assert job.names == []
        os.utime(path, (time.time() + (number - 1) * DAY - 60,) * 2)
        night(number)

    assert list(archived(job.kept[job.names[-1]]).values()) == [path.read_bytes()]


def test_a_raw_store_taken_while_in_use_restores_with_its_rows(home, job, night, tmp_path):
    path = home / ".gemini/antigravity-cli/conversations/c.db"
    path.parent.mkdir(parents=True)
    with tool_with_open_store(path) as execute:
        execute("CREATE TABLE messages (body TEXT)")
        for number in (1, 2):
            execute(f"INSERT INTO messages VALUES ('night {number}')")
            os.utime(f"{path}-wal", (time.time() + (number - 1) * DAY - 60,) * 2)
            assert night(number) == (0, [])
        for name, content in archived(job.kept[job.names[-1]]).items():
            (tmp_path / Path(name).name).write_bytes(content)
    assert rows_of(tmp_path / path.name, "messages", tmp_path) == [("night 1",), ("night 2",)]


@pytest.mark.parametrize("relative", [".claude/projects/r/a.jsonl", ".grok/sessions/a.jsonl"])
def test_any_listed_file_with_no_archive_for_three_nights_is_red(home, tmp_path, relative):
    memory, start = tmp_path / "memory.json", time.time()
    lines = []
    for number in range(3):
        put(home, relative, age=60 - number * DAY)
        document = measured(home, memory_path=memory, now=start + number * DAY)
        lines.append([line for line in red(document) if "three nights" in line])
    tool = "claude" if ".claude" in relative else "grok"
    assert lines == [[], [], [f"in no archive for three nights: {tool} 1"]]


# 3. A folder that cannot be listed


def test_denied_parent_does_not_stop_the_night(home, job, monkeypatch, tmp_path):
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "alerts.json"))
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    put(home, ".local/share/opencode/storage/session/a.json")
    put(home, ".grok/sessions/a.jsonl", b"still readable")
    parent = home / ".local/share"
    parent.chmod(0)
    try:
        assert jsonl_backup.main() == 0
        assert list(job.stored().values()) == [b"still readable"]
        assert job.coverage()["unchecked"] == {"opencode": 1}
        assert "could not be checked: opencode 1" in said(job)[0]
    finally:
        parent.chmod(0o700)


def make_deep_tree(request, folder, component):
    leaf = folder.joinpath(*([component] * (session_coverage.MAX_DEPTH + 1)))
    leaf.mkdir(parents=True)

    def cleanup():
        # Recursive rmtree can hold more open directories than the process allows.
        shutil.rmtree(leaf)
        for parent in leaf.parents:
            if parent == folder:
                break
            parent.rmdir()

    request.addfinalizer(cleanup)
    return leaf


@pytest.mark.parametrize("tool", [".config", ".other"])
def test_shared_denials_and_depth_limits_count_for_three_nights(home, job, night, tool, request):
    folder = home / tool
    below = make_deep_tree(request, folder, "s") if tool == ".other" else folder / "agent"
    put(home, str((below / "sessions/a.jsonl").relative_to(home)))
    if tool != ".other":
        folder.chmod(0)
    try:
        assert night(1) == (0, [])
        assert tool in job.coverage()["incomplete"]
        assert night(2) == (0, [])
        assert night(3) == (0, [f"not searched to the end for three nights: {tool}"])
    finally:
        folder.chmod(0o700)
    if tool != ".other":
        assert night(4)[1] == []
        assert "new and in no backup, red tomorrow if it stays: agent 1" in said(job, 3)[1]
        assert night(5)[1] == ["not in the backup: agent 1"]
        assert tool not in job.coverage()["nights_unfinished"]


@pytest.mark.parametrize("replace_file", [False, True])
def test_first_report_checks_bytes_changed_during_upload(home, job, monkeypatch, replace_file):
    source = put(home, ".grok/sessions/a.jsonl", b"one", age=3 * DAY)
    original = source.stat()

    def rewrite(*args, **kwargs):
        receipt = job.upload(*args, **kwargs)
        if replace_file:
            source.unlink()
        source.write_bytes(b"two")
        os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
        return receipt

    monkeypatch.setattr(jsonl_backup.backup_daily, "upload_file_to_drive_raw", rewrite)
    assert jsonl_backup.main() == 0
    assert list(job.stored().values()) == [b"one"]
    assert job.coverage()["tools"]["grok"] == {"on_disk": 1, "in_backup": 0}
    assert said(job)[0] == ["finished sessions in no archive: grok"]


@pytest.mark.parametrize("wal", [False, True])
def test_discovery_connects_only_to_private_copies(home, job, monkeypatch, wal):
    path = home / ".newagent/data.db"
    path.parent.mkdir()
    opened = []
    connect = sqlite3.connect

    def record(database, *args, **kwargs):
        opened.append(Path(database).resolve())
        return connect(database, *args, **kwargs)

    def discover():
        monkeypatch.setattr(sqlite3, "connect", record)
        assert jsonl_backup.main() == 0
        assert said(job)[0] == ["not in the backup: .newagent 1"]
        assert opened and all(p.is_relative_to(job.staging.resolve()) for p in opened)

    if wal:
        with tool_with_open_store(path) as execute:
            execute("CREATE TABLE conversations (body TEXT)")
            execute("INSERT INTO conversations VALUES ('hello')")
            discover()
    else:
        with closing(connect(path)) as connection:
            connection.executescript("CREATE TABLE conversations (body TEXT); INSERT INTO conversations VALUES ('hi')")
        discover()


@pytest.mark.parametrize("mode", [0, 0o400], ids=["no permission", "names only"])
@pytest.mark.parametrize(
    ("folder", "tool"),
    [
        (".claude/projects/-r", "claude"),
        (".claude/projects", "claude"),
        (".claude-secondary/projects/-r", "claude second account"),
        (".claude-work/projects/-r", "other account .claude-work"),
        (".cursor/projects/r", "cursor transcripts"),
        (GEMINI_PROJECT, "gemini cli chats"),
        (".t3/userdata/providers/new/home", "t3 provider new"),
        (f"{APP_SUPPORT}/Code/User/workspaceStorage/ws", "editor chats Code"),
    ],
)
def test_a_folder_below_a_listed_row_that_cannot_be_listed_is_red_by_tool(home, folder, tool, mode):
    hidden = home / folder
    put(home, f"{folder}/a.jsonl")
    hidden.chmod(mode)
    try:
        assert red(measured(home)) == [f"could not be checked: {tool} 1"]
    finally:
        hidden.chmod(0o700)


def test_a_hidden_folder_that_nothing_connects_with_sessions_is_only_a_note(home):
    hidden = home / f"{APP_SUPPORT}/Game/saves"
    hidden.mkdir(parents=True)
    hidden.chmod(0)
    try:
        document = measured(home)
    finally:
        hidden.chmod(0o700)
    assert red(document) == []
    assert notes(document) == ["could not be searched to the end: Game"]


# 4. A second run on one date


@pytest.mark.parametrize("listing", ["archive gone", "other archive under its id", "failed"])
def test_a_second_run_never_replaces_an_archive_drive_does_not_have_tonight(home, job, monkeypatch, listing):
    first = put(home, ".grok/sessions/a.jsonl", b"the only copy")
    assert jsonl_backup.main() == 0
    first.unlink()
    second = put(home, ".grok/sessions/b.jsonl")
    with monkeypatch.context() as patch:
        if listing == "failed":

            def refused(*args, **kwargs):
                raise RuntimeError("listing refused")

            patch.setattr(jsonl_backup, "_list_surviving_archives", refused)
        else:
            job.md5 = {} if listing == "archive gone" else dict.fromkeys(job.md5, "other bytes")
        assert jsonl_backup.main() == 0
    jsonl_backup.main()

    assert set(job.stored().values()) == {b"the only copy", second.read_bytes()}
    assert len(job.names) == 3 and jsonl_backup.unsent_parts(job.staging, json.loads(job.state.read_text())) == []


def test_a_second_run_reuses_the_name_of_an_archive_drive_still_has(home, job):
    put(home, ".grok/sessions/a.jsonl")
    jsonl_backup.main()
    put(home, ".grok/sessions/b.jsonl")
    jsonl_backup.main()

    assert len(list(job.staging.glob("*.tar.gz"))) == 1


# 5. Drive cannot be listed


def test_a_failed_listing_is_said_with_its_date_red_after_three_nights_and_proves_nothing(
    home, job, night, monkeypatch
):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "100")
    monkeypatch.setattr(jsonl_backup, "BACKLOG_PARTS_PER_RUN", 1)
    old_files(home, ".grok/sessions", 8, first_age=10 * DAY)
    night(1)
    assert night(2) == (0, [])
    waiting, sent = job.coverage()["backlog"]["files_waiting"], len(job.names)
    listed_on = job.coverage()["drive_listed_at"][:10]
    line = f"counted by the Drive listing of {listed_on}, the last one that worked"

    def refused(*args, **kwargs):
        raise RuntimeError("listing refused")

    with monkeypatch.context() as patch:
        patch.setattr(jsonl_backup, "_list_surviving_archives", refused)
        assert night(3) == (0, [])
        assert line in said(job, days=2)[1]
        assert job.nightly_rows()[-1]["already_covered_files"] == 0, "everything is sent again"
        assert len(job.names) == sent + 1, "and no part of old files is"
        backlog = job.coverage()["backlog"]
        # The nightly run takes one of them, as every night.
        assert (backlog["files_waiting"], backlog["problem"]) == (waiting - 1, "Drive could not be listed")
        assert night(4) == (0, [])
        reds = [night(number)[1] for number in (5, 6)]
        assert line not in reds[0] and line in reds[1]
    assert night(7) == (0, [])
    assert "Drive" not in json.dumps(said(job, days=6))


def test_a_drive_that_was_never_listed_is_red_at_once(home):
    document = measured(home)
    document["drive_listing_failed"] = True
    assert red(document) == ["Drive could not be listed, so no file counts as backed up"]


# 6. The search never reaches an old file


@pytest.mark.parametrize("age", [27, 29.5], ids=["still recent when its turn comes", "over a month old by then"])
def test_new_files_every_night_never_keep_the_search_from_an_old_one(home, tmp_path, monkeypatch, age):
    monkeypatch.setattr(session_coverage, "MAX_PEEKS_PER_TOOL", 10)
    start, memory = time.time(), tmp_path / "memory.json"
    for number in range(12):  # As old as the transcript, and just as unknown.
        put(home, f".newagent/early/{number}.jsonl", b'{"event": "x"}\n', age=age * DAY + 1 + number)
    put(home, ".newagent/history.jsonl", LINE, age=age * DAY)

    seen = []
    for number in range(5):
        for file in range(10):
            put(home, f".newagent/log/{number}-{file}.jsonl", b'{"event": "x"}\n', age=60 - number * DAY)
        document = measured(home, memory_path=memory, now=start + number * DAY)
        seen.append(red(document))
        assert seen[-1] or document["unread"] or document["new_uncovered"]
        if number == 2:
            assert "new and in no backup, red tomorrow if it stays: .newagent 1" in notes(document)

    assert seen[2] == []
    assert seen[3] == seen[4] == ["not in the backup: .newagent 1"]


def test_if_time_runs_out_the_files_that_waited_longest_of_every_tool_have_had_their_turn(home):
    search = session_coverage._Search(home, set(), (), 1000.0, session_coverage._Memory(), home)
    files = [(f"{tool}-{number}", tool, number) for tool in ("a", "b") for number in range(501)]
    search.memory.waiting = {"a-500": 1.0, "b-500": 2.0}
    search.to_read = [session_coverage._Unread(path, tool, changed, path) for path, tool, changed in files]

    order = [item.path for item, has_turn in search._in_turn() if has_turn]

    assert len(order) == 1000 and order[0] == "a-500" and order[250] == "b-500"


# 7. Login tables are emptied, not dropped


def clean(folder: Path, script: str) -> tuple[bytes, session_stores.CleanCopy]:
    with closing(sqlite3.connect(folder / "live.db")) as connection:
        connection.executescript(script)
    with session_stores.clean_copy(folder / "live.db", folder) as copy:
        return copy.path.read_bytes(), copy


def opened(content: bytes, folder: Path) -> sqlite3.Connection:
    (folder / "restored.db").write_bytes(content)
    connection = sqlite3.connect(folder / "restored.db")
    assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    return connection


def test_views_triggers_and_links_that_name_a_login_table_still_work(tmp_path):
    content, copy = clean(
        tmp_path,
        f"""
        CREATE TABLE account (id INTEGER PRIMARY KEY, token TEXT);
        CREATE INDEX by_token ON account(token);
        CREATE TABLE chats (id INTEGER PRIMARY KEY, account INTEGER REFERENCES account(id) ON DELETE CASCADE, body);
        INSERT INTO account VALUES (1, '{SECRET}');
        INSERT INTO chats VALUES (7, 1, 'a chat');
        CREATE VIEW mine AS SELECT chats.body FROM chats LEFT JOIN account ON account.id = chats.account;
        CREATE TRIGGER signed_out AFTER DELETE ON account BEGIN DELETE FROM chats; END;
        CREATE TRIGGER used AFTER INSERT ON chats BEGIN UPDATE account SET token = token WHERE id = NEW.account; END;
        ANALYZE;
        """,
    )
    assert SECRET.encode() not in content
    assert copy.login_tables == ("account",)
    with closing(opened(content, tmp_path)) as store:
        assert store.execute("SELECT * FROM chats").fetchall() == [(7, 1, "a chat")]
        assert store.execute("SELECT body FROM mine").fetchall() == [("a chat",)]
        store.execute("INSERT INTO chats VALUES (8, NULL, 'another')")
        store.execute("INSERT INTO account VALUES (2, 'new')")
        store.execute("DELETE FROM account")
        assert store.execute("SELECT count(*) FROM chats").fetchone() == (0,), "both triggers are back"


@pytest.mark.parametrize(("module", "row_id"), [("fts5", "rowid"), ("fts4", "docid")])
def test_a_search_index_keeps_no_word_of_an_emptied_table(tmp_path, module, row_id):
    content, copy = clean(
        tmp_path,
        f"""
        CREATE TABLE account (id INTEGER PRIMARY KEY, token TEXT);
        INSERT INTO account VALUES (1, 'secretword');
        CREATE VIRTUAL TABLE finder USING {module}(token, content='account');
        INSERT INTO finder({row_id}, token) VALUES (1, 'secretword');
        CREATE VIRTUAL TABLE login_search USING {module}(body);
        INSERT INTO login_search VALUES ('otherword');
        CREATE VIRTUAL TABLE chat_search USING {module}(body);
        INSERT INTO chat_search VALUES ('hello world');
        """,
    )
    assert b"secretword" not in content and b"otherword" not in content
    assert copy.login_tables == ("account", "login_search")
    with closing(opened(content, tmp_path)) as store:
        assert store.execute("SELECT count(*) FROM chat_search WHERE chat_search MATCH 'hello'").fetchone() == (1,)
        store.execute("INSERT INTO login_search VALUES ('usable')")
        assert store.execute("SELECT count(*) FROM login_search WHERE login_search MATCH 'usable'").fetchone() == (1,)


# 8. Login values in other tables


def test_login_values_are_replaced_and_everything_else_is_kept(tmp_path):
    content, copy = clean(
        tmp_path,
        f"""
        CREATE TABLE users (id INTEGER, refresh_token TEXT UNIQUE, apiKey TEXT, tokens TEXT, token_count TEXT,
                            cookie BLOB, id_token INTEGER, password_hint TEXT);
        INSERT INTO users VALUES (1, '{SECRET}-1', '{SECRET}-2', '70', '80', CAST('{SECRET}-3' AS BLOB), 5, 'pet'),
                                 (2, '{SECRET}-4', NULL, '71', '81', NULL, 6, ''), (3, '', '', '', '', '', 7, '');
        CREATE INDEX by_token ON users(refresh_token);
        CREATE TABLE sessions (session_token TEXT PRIMARY KEY, title TEXT) WITHOUT ROWID;
        CREATE TABLE messages (session_token TEXT REFERENCES sessions, body TEXT);
        INSERT INTO sessions VALUES ('{SECRET}-5', 'one'), ('{SECRET}-6', 'two');
        INSERT INTO messages VALUES ('{SECRET}-5', 'in one'), ('{SECRET}-6', 'in two, about my access token');
        CREATE TRIGGER tidy AFTER UPDATE ON users BEGIN DELETE FROM messages; END;
        CREATE TABLE notes (password TEXT);
        INSERT INTO notes VALUES ('findable');
        CREATE VIRTUAL TABLE finder USING fts5(password, content='notes');
        INSERT INTO finder(finder) VALUES ('rebuild');
        ANALYZE;
        """,
    )
    assert SECRET.encode() not in content and b"findable" not in content
    assert (copy.login_tables, copy.login_values) == ((), 9)
    with closing(opened(content, tmp_path)) as store:
        rows = store.execute("SELECT id, tokens, token_count, id_token, password_hint FROM users").fetchall()
        assert rows == [(1, "70", "80", 5, "pet"), (2, "71", "81", 6, ""), (3, "", "", 7, "")]
        joined = "SELECT title, body FROM sessions JOIN messages USING (session_token) ORDER BY title"
        assert store.execute(joined).fetchall() == [("one", "in one"), ("two", "in two, about my access token")]


def test_login_values_in_any_encoding_and_a_strict_table_are_replaced_too(tmp_path):
    content, copy = clean(
        tmp_path,
        """
        CREATE TABLE users (access_token TEXT, cookie BLOB) STRICT;
        INSERT INTO users VALUES (CAST(x'ff736563726574' AS TEXT), x'ff736563726574');
        CREATE TABLE kv (key TEXT, value TEXT);
        INSERT INTO kv VALUES (CAST(x'ff6b6579' AS TEXT), 'kept');
        """,
    )
    assert copy.login_values == 2 and b"secret" not in content and b"kept" in content


def test_a_utf16_store_loses_its_login_values_too(tmp_path):
    content, copy = clean(
        tmp_path,
        "PRAGMA encoding='UTF-16le'; CREATE TABLE kv (key TEXT, value TEXT);"
        "INSERT INTO kv VALUES ('auth/accessToken', 'secret'), ('theme', 'kept');",
    )
    assert copy.login_values == 1
    assert "secret".encode("utf-16le") not in content and "kept".encode("utf-16le") in content


def test_a_store_without_a_login_is_left_as_it_is(tmp_path):
    """Its triggers are not made again either, so one that this SQLite cannot make holds no chat back."""
    statements = []
    with closing(sqlite3.connect(tmp_path / "live.db", isolation_level=None)) as connection:
        connection.executescript(
            "CREATE TABLE messages (body TEXT, password TEXT); INSERT INTO messages VALUES ('a chat', NULL);"
            "CREATE TRIGGER seen AFTER INSERT ON messages BEGIN SELECT 1; END;"
        )
        connection.set_trace_callback(statements.append)
        assert session_stores._remove_logins(connection) == ([], 0)
        assert connection.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall() == [("seen",)]
    assert "ROLLBACK" in statements and not [line for line in statements if line.startswith("CREATE")]


@pytest.mark.parametrize(
    ("key", "login"),
    [
        ("cursorAuth/accessToken", True),
        ("cursorAuth/refreshToken", True),
        ("openai-api-key", True),
        ("github.auth_token.default", True),
        ("PASSWORD", True),
        ("usage/tokens", False),
        ("token_count", False),
        ("composerData:0b5d", False),
        ("How do I store an access token", False),
        ("a/" * 80 + "access_token", False),
        ("theme", False),
    ],
)
def test_the_key_of_a_settings_row_decides_about_its_value(tmp_path, key, login):
    path = tmp_path / "live.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE ItemTable (key TEXT PRIMARY KEY, value BLOB)")
        connection.execute("INSERT INTO ItemTable VALUES (?, 'the value')", (key,))
        connection.commit()
    with session_stores.clean_copy(path, tmp_path) as copy:
        assert copy.login_values == login
        [(_, value)] = rows_of(copy.path, "ItemTable", tmp_path)
        assert (value == "the value") is not login


def test_login_values_are_counted_per_tool_and_their_bytes_reach_no_archive(home, job):
    path = put(home, ".grok/users.db")
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE users (id INTEGER, refresh_token TEXT)")
        connection.execute("INSERT INTO users VALUES (1, ?)", (SECRET,))
        connection.commit()

    jsonl_backup.main()

    assert job.nightly_rows()[-1]["login_values_left_out"] == 1
    assert job.coverage()["login_values_left_out"] == {"grok": 1}
    [archive] = job.kept.values()
    assert SECRET.encode() not in gzip.decompress(archive.read_bytes())


# 9. A database in a format of its own


@pytest.mark.parametrize("log", [False, True])
def test_an_unlisted_apps_own_format_is_a_note_and_red_only_below_a_folder_of_sessions(home, log):
    put(home, f"{APP_SUPPORT}/Launcher/data.sqlite", b"encrypted bytes, not a store")
    if log:
        put(home, f"{APP_SUPPORT}/Launcher/data.sqlite-wal", b"encrypted too")
    document = measured(home)
    assert red(document) == []
    assert notes(document) == ["databases in a format of their own, not looked into: Launcher 1"]

    put(home, f"{APP_SUPPORT}/Launcher/chats/data.sqlite", b"encrypted bytes, not a store")
    assert red(measured(home)) == ["not in the backup: Launcher 1"]


# 10. A known gap goes by its file


@pytest.mark.parametrize("end", ["listed and archived", "gone", "excepted", "nothing"])
def test_a_known_gap_ends_with_its_file_although_the_tool_is_never_searched_to_the_end(home, tmp_path, end, request):
    make_deep_tree(request, home / ".newagent", "d")
    path = put(home, ".newagent/sessions/a.jsonl")
    memory = tmp_path / "memory.json"
    known = ["not in the backup: .newagent 1"]
    assert red(measured(home, memory_path=memory)) == known

    files, options = None, {}
    if end == "listed and archived":
        row = backup_sources.BackupSourceRoot(home / ".newagent/sessions", tool="newagent", added=True, home=home)
        files, options = state_of(path), {"roots": [*backup_sources.source_roots(home), row]}
    elif end == "gone":
        path.unlink()
    elif end == "excepted":
        exception = session_coverage.CoverageException(".newagent/sessions", "a made-up reason")
        options = {"exceptions": [*session_coverage.EXCEPTIONS, exception]}
    document = measured(home, files, memory_path=memory, **options)

    assert document["incomplete"] == [".newagent"], "this proves nothing unless the search is partial"
    assert red(document) == (known if end == "nothing" else [])


# 11. A tool folder on another disk


def test_a_tool_folder_linked_to_another_disk_is_a_note(home, tmp_path):
    sessions = tmp_path / "disk/grok/sessions"
    sessions.mkdir(parents=True)
    (sessions / "a.jsonl").write_bytes(LINE)
    (home / ".grok").symlink_to(tmp_path / "disk/grok")

    document = measured(home)

    assert red(document) == []
    assert notes(document) == ["links out of the home folder, not followed: grok 1"]


# 12. A part that failed its own check


def test_an_archive_damaged_after_bundling_is_not_accepted_by_a_later_night(home, job, monkeypatch):
    """Its gzip and tar are in order; only the digest that the job wrote beside each file can tell."""
    files = old_files(home, ".grok/sessions", 3, first_age=10 * DAY)
    job.fail_on = "backlog"
    jsonl_backup.main()
    [part] = job.staging.glob("*backlog*")
    changed, content = part.with_name("changed.tar.gz"), part.with_name("member")
    with tarfile.open(part, "r:gz") as before, tarfile.open(changed, "w:gz") as after:
        for member in before.getmembers():
            content.write_bytes(b"X" + before.extractfile(member).read()[1:])
            with content.open("rb") as handle:
                after.addfile(member, handle)
    changed.replace(part)

    job.fail_on = None
    monkeypatch.setattr(jsonl_backup, "_today", lambda: "2030-01-02")
    jsonl_backup.main()
    assert part.name not in job.names, "Drive never gets it"
    assert [path.name for path in jsonl_backup.failed_parts(job.staging)] == [f"{part.name}.failed"], "and it is kept"
    assert said(job)[0] == ["archives set aside because they failed their own check: 1"]

    monkeypatch.setattr(jsonl_backup, "_today", lambda: "2030-01-03")
    jsonl_backup.main()
    assert {path.read_bytes() for path in files} <= set(job.stored().values()), "its files went into another part"
    assert job.coverage()["tools"]["grok"] == {"on_disk": 3, "in_backup": 3}


# 13. Several large stores


def test_old_files_and_every_large_store_get_their_turn(home, job, night, monkeypatch):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "20000")
    stores = [home / f".grok/large-{number}.sqlite" for number in range(4)]

    def grow(number: int) -> None:
        for path in stores:
            path.parent.mkdir(exist_ok=True)
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("CREATE TABLE IF NOT EXISTS messages (body TEXT)")
                connection.execute("INSERT INTO messages VALUES (?)", (f"{number}" * 30_000,))
                connection.commit()
            os.utime(path, (time.time() + (number - 1) * DAY - HOUR,) * 2)

    for number in (1, 2):
        grow(number)
        night(number)
    old = old_files(home, ".grok/sessions", 8, first_age=20 * DAY, size=9_000)

    waiting = []
    for number in range(3, 7):
        grow(number)
        _, reds = night(number)
        assert not [line for line in reds if "three nights" in line], f"night {number}: {reds}"
        recorded = job.recorded()
        waiting.append(sum(path.as_posix() not in recorded for path in old))
    assert waiting[0] == 5 and waiting[-1] == 0, waiting  # One part of two a night, and tonight's newest.


@pytest.mark.parametrize("after_receipt", [False, True])
def test_timeout_keeps_the_last_completed_measurement_and_its_age(home, job, monkeypatch, after_receipt):
    put(home, ".grok/sessions/a.jsonl")
    assert jsonl_backup.main() == 0
    first = job.coverage()
    run = jsonl_backup.run_backup

    def timeout(**settings):
        if after_receipt:
            run(**settings)
        raise jsonl_backup.backup_daily.BackupTimeoutError("time limit")

    monkeypatch.setattr(jsonl_backup, "run_backup", timeout)
    assert jsonl_backup.main() == 124
    document, due = session_coverage.read_nightly(session_coverage.coverage_path(), job.log)
    assert due and document == first
    measured_at = datetime.fromisoformat(first["measured_at"])
    assert session_coverage.judge(document, now=measured_at + timedelta(hours=24), due=due)[0] == []
    assert session_coverage.judge(document, now=measured_at + timedelta(hours=55), due=due)[0] == [
        "session coverage was last measured 55 hours ago"
    ]
