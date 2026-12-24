"""The coverage check names every agent tool whose sessions the backup does not take."""

import json
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import session_coverage
from brainlayer.backup_sources import BackupSourceRoot, source_roots
from brainlayer.badge_state import DATA_LOSS_CODES
from brainlayer.health_check import HealthCheckConfig, run_health_check
from brainlayer.health_facts import classify_issues, codes_by_check
from brainlayer.health_verdict import GREEN, RED, Facts, evaluate
from brainlayer.session_coverage import CoverageException, PendingDecision

APP_SUPPORT = "Library/Application Support"
DAY = 24 * 3600
NOW = datetime.now(UTC)
LINE = b'{"role": "user", "content": "private words"}\n'


@pytest.fixture
def home() -> Path:
    return Path(os.environ["HOME"])


def put(home: Path, relative: str, content: bytes = LINE, *, age: float = 3600) -> Path:
    path = home / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    os.utime(path, (time.time() - age, time.time() - age))
    return path


def store(home: Path, relative: str, *tables: str, rows: bool = True) -> Path:
    path = home / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        for table in tables:
            connection.execute(f"CREATE TABLE {table} (body TEXT)")
            if rows:
                connection.execute(f"INSERT INTO {table} VALUES ('private words')")
        connection.commit()
    return path


def state_of(*paths: Path) -> dict:
    """The backup job's record after it archived these files."""
    return {
        path.as_posix(): {"mtime": path.stat().st_mtime, "size": path.stat().st_size, "archive_id": "id-1"}
        for path in paths
    }


def measured(home: Path, state: dict | None = None, **options) -> dict:
    document = session_coverage.measure(state or {}, home=home, **options)
    document["backlog"] = session_coverage.backlog_progress(None, waiting=0, parts=0, problem=None)
    return document


def red(document: dict) -> list[str]:
    return session_coverage.judge(document, now=datetime.now(UTC))[0]


def notes(document: dict) -> list[str]:
    return session_coverage.judge(document, now=datetime.now(UTC))[1]


def test_a_tool_nobody_listed_turns_the_row_red_by_name_until_the_table_has_it(home):
    path = put(home, ".newagent/sessions/a.jsonl")

    assert red(measured(home)) == ["not in the backup: .newagent 1"]

    table = [*source_roots(home), BackupSourceRoot(home / ".newagent", tool="newagent", added=True)]
    assert red(measured(home, state_of(path), roots=table)) == []


def test_a_new_t3_provider_turns_the_row_red_by_name_on_a_table_without_t3(home):
    put(home, ".t3/userdata/providers/brandnew/home/sessions/a.jsonl")
    without_t3 = [root for root in source_roots(home) if root.tool != "t3 provider"]

    assert red(measured(home, roots=without_t3)) == ["not in the backup: t3 provider brandnew 1"]
    # The table's T3 row matches any provider, so the usual formats are covered from the first night.
    document = measured(home)
    assert red(document) == []
    assert document["tools"]["t3 provider brandnew"] == {"on_disk": 1, "in_backup": 0}


def test_a_new_t3_provider_with_a_format_the_table_does_not_match_turns_the_row_red(home):
    put(home, ".t3/userdata/providers/brandnew/chats/a.ndjson")

    assert red(measured(home)) == ["not in the backup: t3 provider brandnew 1"]


@pytest.mark.parametrize(
    "relative, name",
    [
        (".config/newagent/chats/a.jsonl", "newagent"),
        (".local/share/newagent/transcripts/a.jsonl", "newagent"),
        (f"{APP_SUPPORT}/New Agent/conversations/a.json", "New Agent"),
        (f"{APP_SUPPORT}/New Agent/logs/a.jsonl", "New Agent"),  # found by what its lines look like
        (".newagent/deep/er/threads/a.pb", ".newagent"),
    ],
)
def test_the_search_covers_every_place_agent_tools_keep_sessions(home, relative, name):
    put(home, relative)

    assert red(measured(home)) == [f"not in the backup: {name} 1"]


@pytest.mark.parametrize("tables", [("conversations",), ("messages", "sessions"), ("cursorDiskKV",)])
def test_a_database_that_holds_conversations_is_found_by_its_tables(home, tables):
    store(home, f"{APP_SUPPORT}/New Agent/data.sqlite", *tables)

    assert red(measured(home)) == ["not in the backup: New Agent 1"]


def test_files_that_are_not_sessions_do_not_turn_the_row_red(home):
    put(home, f"{APP_SUPPORT}/Editor/telemetry.jsonl", b'{"event": "opened"}\n')
    put(home, f"{APP_SUPPORT}/Editor/session.json")
    store(home, f"{APP_SUPPORT}/Editor/app.db", "settings")
    store(home, f"{APP_SUPPORT}/Editor/unused.vscdb", "cursorDiskKV", rows=False)
    put(home, ".newagent/sessions/auth.json")
    put(home, ".newagent/node_modules/pkg/sessions/a.jsonl")
    put(home, ".oldagent/sessions/a.jsonl", age=60 * DAY)

    assert red(measured(home)) == []


def test_an_exception_silences_a_tool_only_with_a_written_reason(home):
    put(home, ".newagent/sessions/a.jsonl")

    document = measured(home, exceptions=[CoverageException(".newagent", "test data of another project")])
    assert red(document) == []
    for blank in ("", "   "):
        with pytest.raises(ValueError, match="needs a written reason"):
            CoverageException(".newagent", blank)


def test_the_written_exceptions_never_hide_a_source_the_backup_takes(home):
    """An exception is for what the table leaves out; one that matches a covered file would lie."""
    from tests.test_session_sources import ADDED_SESSIONS

    search = session_coverage._Search(home, set(), session_coverage.EXCEPTIONS, 0)
    for relative in ADDED_SESSIONS.values():
        assert not search.excepted(relative), relative


def test_a_finished_session_in_no_archive_turns_the_row_red(home):
    older = put(home, ".grok/sessions/a.jsonl", age=9 * DAY)
    newest = put(home, ".grok/sessions/b.jsonl", age=3 * DAY)
    put(home, ".grok/sessions/today.jsonl")

    assert red(measured(home, state_of(older))) == ["finished sessions in no archive: grok"]
    assert red(measured(home, state_of(newest))) == []
    # Changed after it was archived: the archive has other bytes.
    state = state_of(newest)
    state[newest.as_posix()]["size"] += 1
    assert red(measured(home, state)) == ["finished sessions in no archive: grok"]


@pytest.mark.parametrize(
    "relative, name",
    [
        (".t3/userdata/statev2.sqlite", "t3 database"),
        (f"{APP_SUPPORT}/Cursor/User/globalStorage/state.vscdb", "cursor app database"),
    ],
)
def test_a_store_waiting_for_a_decision_is_said_out_loud_and_never_silently_green(home, relative, name):
    store(home, relative, "messages", "sessions", "cursorDiskKV")

    document = measured(home)
    assert red(document) == []
    assert [note for note in notes(document) if note.startswith(f"not covered, decision pending: {name} (")]
    # Not known by anyone, the same file is an unlisted source.
    assert red(measured(home, pending=[]))


def test_a_finished_store_held_back_for_its_login_rows_is_a_decision_not_a_failed_backup(home):
    held = store(home, ".local/share/opencode/opencode.db", "message", "session", "account")
    os.utime(held, (time.time() - 5 * DAY,) * 2)

    document = measured(home)
    assert document["tools"]["opencode"] == {"on_disk": 1, "in_backup": 0}
    assert red(document) == []
    assert [note for note in notes(document) if note.startswith("not covered, decision pending: opencode database (")]


def test_the_report_has_one_line_per_source_and_only_names_integers_and_yes_or_no(home):
    archived = [
        put(home, ".claude/projects/secret-project/secret-name.jsonl"),
        put(home, ".codex/sessions/2026/secret-name.jsonl"),
        put(home, ".codex/sessions/2026/secret-name-2.jsonl.zst"),
    ]
    put(home, ".codex/sessions/2026/secret-name-3.jsonl.zst")
    put(home, ".codex/archived_sessions/secret-name.jsonl")
    put(home, ".claude-secondary/projects/secret-project/secret-name.jsonl")
    put(home, ".claude-work/projects/secret-project/secret-name.jsonl")
    put(home, ".newagent/sessions/secret-name.jsonl")

    document = measured(home, state_of(*archived))

    assert document["tools"] == {
        "claude": {"on_disk": 1, "in_backup": 1},
        "claude second account": {"on_disk": 1, "in_backup": 0},
        "other account .claude-work": {"on_disk": 1, "in_backup": 0},
        "codex": {"on_disk": 1, "in_backup": 1},
        "codex compressed": {"on_disk": 2, "in_backup": 1},
        "codex archived": {"on_disk": 1, "in_backup": 0},
    }
    assert all(type(count) is int for row in document["tools"].values() for count in row.values())
    assert document["second_claude_account_is_link"] == "no"
    lines = session_coverage.coverage_lines(document)
    assert "sessions: codex compressed: 2 on disk, 1 in the backup" in lines
    assert "sessions: second Claude account is a link: no" in lines
    for text in (json.dumps(document), *lines, *red(document), *notes(document)):
        assert "secret" not in text and "private words" not in text and str(home) not in text
        assert "sessions/" not in text and "projects/" not in text


def test_absent_sources_are_printed_as_zero_and_an_absent_second_account_as_absent(home):
    document = measured(home)

    assert document["tools"] == {
        name: {"on_disk": 0, "in_backup": 0}
        for name in ("claude", "claude second account", "codex", "codex compressed", "codex archived")
    }
    assert document["second_claude_account_is_link"] == "absent"


def test_waiting_old_files_are_a_note_until_three_runs_move_none_of_them(home):
    document = measured(home)
    progress = None
    for run in range(1, 4):
        progress = session_coverage.backlog_progress(
            {"backlog": progress}, waiting=7, parts=0, problem="not enough free disk space for the next part"
        )
        document["backlog"] = progress
        sentence = "7 older files wait for their first archive (not enough free disk space for the next part)"
        assert sentence in (red(document) if run == 3 else notes(document))
    assert session_coverage.backlog_progress({"backlog": progress}, waiting=5, parts=1, problem=None) == {
        "files_waiting": 5,
        "runs_without_progress": 0,
        "problem": None,
    }


def test_an_old_damaged_or_failed_measurement_is_red_and_none_yet_is_said(home, tmp_path):
    path = tmp_path / "session-coverage.json"
    assert session_coverage.read(path) is None
    assert session_coverage.judge(None, now=NOW) == ([], []), "a new install has no alert before its first night"
    assert session_coverage.coverage_lines(None) == [
        "sessions: not measured yet; the next transcript backup measures them"
    ]

    session_coverage.write(path, measured(home, now=time.time() - 55 * 3600))
    assert red(session_coverage.read(path)) == ["session coverage was last measured 55 hours ago"]
    for damaged in ("{", "[]", '{"schema_version": 1}'):
        path.write_text(damaged)
        assert red(session_coverage.read(path))
    session_coverage.write(path, session_coverage.not_measured(PermissionError("/secret/path")))
    assert red(session_coverage.read(path)) == ["session coverage could not be measured (PermissionError)"]


def test_the_health_sweep_reads_the_file_and_names_the_tool(home, tmp_path):
    from tests.test_stability_health_check import _make_db, _ok_canary

    put(home, ".newagent/sessions/a.jsonl")
    store(home, ".t3/userdata/statev2.sqlite", "messages", "sessions")
    store(home, f"{APP_SUPPORT}/Cursor/User/globalStorage/state.vscdb", "cursorDiskKV")
    path = tmp_path / "session-coverage.json"
    session_coverage.write(path, measured(home))

    _make_db(tmp_path / "fixture.db", total=1, vector_rows=1)
    result = run_health_check(
        HealthCheckConfig(
            db_path=tmp_path / "fixture.db",
            state_path=tmp_path / "health.json",
            session_coverage_path=path,
            job_alert_path=tmp_path / "alerts.json",
            source_jsonl_globs=[],
        ),
        ps_output_fn=lambda: "",
        socket_request_fn=_ok_canary,
        command_runner=lambda args: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    issues = [issue for issue in result.issues if issue.code == session_coverage.GAP_CODE]
    assert [(issue.severity, issue.message) for issue in issues] == [("critical", "not in the backup: .newagent 1")]
    assert result.to_dict()["session_coverage"]["tools"]["codex"] == {"on_disk": 0, "in_backup": 0}
    assert codes_by_check(result).get("transcripts") and session_coverage.GAP_CODE in DATA_LOSS_CODES
    _, shown, context = classify_issues(result)
    assert ".newagent 1" in context["transcripts"]
    (note,) = [note for note in shown if note.code == "session_coverage"]
    assert "t3 database" in note.message and "cursor app database" in note.message


def test_a_gap_makes_a_fresh_transcript_backup_red_and_a_closed_gap_green_again():
    fresh = Facts(now=NOW, transcripts_verified_at=NOW - timedelta(hours=2))
    assert evaluate(fresh).check("transcripts").state == GREEN

    gap = evaluate(replace(fresh, transcripts_uncovered=True, check_notes={"transcripts": "not in the backup: x 1"}))
    check = gap.check("transcripts")
    assert gap.dot == RED and check.state == RED
    assert check.note == "some sessions are not backed up; not in the backup: x 1"

    later = replace(fresh, now=NOW + timedelta(minutes=5))
    held = evaluate(later, gap.state)
    assert held.check("transcripts").state == RED
    assert "no measurement this check; the last known gap holds" in held.check("transcripts").note
    closed = replace(later, transcripts_uncovered=False)
    assert evaluate(closed, held.state).check("transcripts").state == GREEN


def test_a_mac_that_slept_gets_no_grace_for_a_gap():
    """Late is excused after a sleep; left out is not."""
    copied = NOW - timedelta(hours=50)
    before = evaluate(Facts(now=NOW, transcripts_verified_at=copied))
    woke = Facts(now=NOW + timedelta(hours=8), transcripts_verified_at=copied)

    assert evaluate(woke, before.state).check("transcripts").state != RED, "the grace this test is about"
    assert evaluate(replace(woke, transcripts_uncovered=True), before.state).check("transcripts").state == RED


def test_pending_decision_and_exception_lists_are_short_and_explained():
    assert all(item.reason.strip() for item in (*session_coverage.EXCEPTIONS, *session_coverage.PENDING))
    assert isinstance(session_coverage.PENDING[0], PendingDecision)


@pytest.mark.parametrize("rows", [True, False])
def test_a_table_name_from_another_tools_store_is_only_ever_a_name(home, rows):
    """The names come from the other tool's file, so one written as SQL must stay a quoted name."""
    path = home / f"{APP_SUPPORT}/Editor/state.vscdb"
    path.parent.mkdir(parents=True)
    hostile = 'x" WHERE 0 UNION SELECT 1 -- chat'
    quoted = hostile.replace('"', '""')
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(f'CREATE TABLE "{quoted}" (body TEXT)')
        if rows:
            connection.execute(f'INSERT INTO "{quoted}" VALUES (1)')
        connection.commit()
    assert session_coverage._peek_store(path) is rows


def test_a_lost_measurement_does_not_clear_a_known_gap(home, tmp_path):
    """Red leaves only on evidence. The file going missing is not evidence that the gap closed."""
    from tests.test_stability_health_check import _make_db, _ok_canary

    lost = put(home, ".newagent/sessions/a.jsonl")
    path, receipts = tmp_path / "session-coverage.json", tmp_path / "jsonl-backup.log"
    _make_db(tmp_path / "fixture.db", total=1, vector_rows=1)
    receipts.write_text(json.dumps({"attempted_at": NOW.isoformat(), "status": "created", "verified": True}) + "\n")

    def sweep() -> str:
        run_health_check(
            HealthCheckConfig(
                db_path=tmp_path / "fixture.db",
                state_path=tmp_path / "health.json",
                session_coverage_path=path,
                jsonl_backup_log_path=receipts,
                job_alert_path=tmp_path / "alerts.json",
                source_jsonl_globs=[],
            ),
            ps_output_fn=lambda: "",
            socket_request_fn=_ok_canary,
            command_runner=lambda args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        )
        return json.loads((tmp_path / "health.json").read_text())["verdict"]["checks"]["transcripts"]["state"]

    assert sweep() == GREEN, "a new install, before its first measurement"
    session_coverage.write(path, measured(home))
    assert sweep() == RED
    path.unlink()
    assert [sweep() for _ in range(3)] == [RED] * 3, "nothing was measured since the gap"
    table = [*source_roots(home), BackupSourceRoot(home / ".newagent", tool="newagent", added=True)]
    session_coverage.write(path, measured(home, state_of(lost), roots=table))
    assert sweep() == GREEN
