"""The coverage check names every agent tool whose sessions the backup does not take."""

import hashlib
import json
import os
import sqlite3
import time
from contextlib import ExitStack, closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import session_coverage
from brainlayer.backup_sources import BackupSourceRoot, source_roots
from brainlayer.badge_state import DATA_LOSS_CODES
from brainlayer.health_check import HealthCheckConfig, run_health_check
from brainlayer.health_facts import classify_issues, codes_by_check, missing_sessions
from brainlayer.health_verdict import GREEN, RED, UNOBSERVED, Facts, evaluate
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
        path.as_posix(): {
            "mtime": path.stat().st_mtime,
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "archive": "a.tar.gz",
            "archive_id": "id-1",
            "archive_md5": "md5-1",
        }
        for path in paths
    }


def measured(home: Path, files: dict | None = None, *, drive=None, receipts=None, **options) -> dict:
    state = {
        "files": files or {},
        "drive_listing": {"id-1": "md5-1"} if drive is None else drive,
        "drive_archives": {"a.tar.gz": {"archive_id": "id-1", "verified": True}} if receipts is None else receipts,
    }
    document = session_coverage.measure(state, home=home, **options)
    document["backlog"] = session_coverage.backlog_progress(None, waiting=0, parts=0, problem=None)
    return document


def red(document: dict) -> list[str]:
    return session_coverage.judge(document, now=datetime.now(UTC))[0]


def notes(document: dict) -> list[str]:
    return session_coverage.judge(document, now=datetime.now(UTC))[1]


@pytest.mark.parametrize(
    "content",
    [
        b'{"app":{"platform":"ios","hostedLocally":true}}',
        b'{"turns":[{"speaker":"human","text":"What is two plus two?"},{"speaker":"assistant","text":"Four."}]}',
        json.dumps({"query": "a long sentence " * 20}).encode(),
        b'{"query":"What%20is%20two%20plus%20two%3F","reply":"It%20is%20four."}',
        rb'{"query":"hello\u0020world"}',
    ],
)
def test_first_night_boundary_and_rotation(home, tmp_path, monkeypatch, content):
    memory = tmp_path / "memory.json"
    start = time.time()

    def night(seconds):
        when = start + seconds
        doc = measured(home, memory_path=memory, now=when)
        return session_coverage.judge(doc, now=datetime.fromtimestamp(when, UTC))

    assert night(-DAY) == ([], [])
    monkeypatch.setattr(session_coverage, "MAX_PEEKS_PER_TOOL", 0)
    original = put(home, ".newtool/sessions/a.json", content)
    note = "new and in no backup, red tomorrow if it stays: .newtool 1"
    assert night(0) == ([], [note])
    boundary = DAY - session_coverage.NIGHT_TOLERANCE_SECONDS
    assert night(boundary - 1) == ([], [note])
    original.unlink()
    put(home, ".newtool/sessions/b.pb")
    assert night(boundary) == (["not in the backup: .newtool 1"], [])
    for i in range(9):
        put(home, f".newtool/sessions/{i}.json", b'{"id":1}')
    assert night(2 * DAY) == (["not in the backup: .newtool 10"], [])


@pytest.mark.parametrize("change", ["lost", "broken", "legacy", "rollback", "missing time"])
def test_first_night_cannot_restart(home, tmp_path, change):
    memory = tmp_path / "memory.json"
    start = time.time()
    measured(home, memory_path=memory, now=start - DAY)
    file = put(home, ".newtool/history/a.jsonl")
    first = measured(home, memory_path=memory, now=start)
    assert first["uncovered"] == {".newtool": 1}
    assert not red(first) and notes(first)
    measured(home, memory_path=memory, now=start + 3600)
    if change == "lost":
        memory.unlink()
    elif change == "broken":
        memory.write_text("{")
    elif change == "legacy":
        memory.write_text(json.dumps({"gaps": json.loads(memory.read_text())["gaps"]}))
        file.unlink()
        put(home, ".newtool/sessions/b.json")
    elif change == "missing time":
        data = json.loads(memory.read_text())
        data["gap_since"] = {}
        memory.write_text(json.dumps(data))
    for elapsed in (1800 if change == "rollback" else 5400, 7200):
        assert red(measured(home, memory_path=memory, now=start + elapsed)) == ["not in the backup: .newtool 1"]


def test_first_night_partial_search_keeps_the_clock(home, tmp_path):
    memory = tmp_path / "memory.json"
    now = time.time()
    measured(home, memory_path=memory, now=now - DAY)
    put(home, ".newtool/sessions/a.json")
    assert not red(measured(home, memory_path=memory, now=now))
    late = measured(home, memory_path=memory, now=now + DAY, max_seconds=-1)
    assert red(late) == ["not in the backup: .newtool 1"]


def test_first_night_rotation_while_waiting_for_a_turn(home, tmp_path, monkeypatch):
    memory = tmp_path / "memory.json"
    now = time.time()
    measured(home, memory_path=memory, now=now - DAY)
    old = put(home, ".newtool/history/a.jsonl")
    assert not red(measured(home, memory_path=memory, now=now))
    old.unlink()
    put(home, ".newtool/history/b.jsonl")
    with monkeypatch.context() as limited:
        limited.setattr(session_coverage, "MAX_PEEKS_PER_TOOL", 0)
        assert measured(home, memory_path=memory, now=now + DAY)["unread"] == {".newtool": 1}
    assert red(measured(home, memory_path=memory, now=now + 2 * DAY)) == ["not in the backup: .newtool 1"]


def after_listing(monkeypatch, home, *paths, failure=None):
    original = session_coverage.iter_source_files
    calls = []
    clock = SimpleNamespace(monotonic=lambda: 0, time=time.time)
    monkeypatch.setattr(session_coverage, "time", clock)

    def listing(roots, skipped):
        calls.append(skipped)
        yield from original(roots, skipped)
        if len(calls) == 1:
            for path in paths:
                path() if callable(path) else put(home, path, age=0)
        elif failure == "denied":
            skipped.unreadable_roots.add("claude")
        elif failure == "expired":
            clock.monotonic = lambda: session_coverage.MAX_SCAN_SECONDS + 1
        elif failure == "error":
            raise OSError("listing failed")

    monkeypatch.setattr(session_coverage, "iter_source_files", listing)
    return calls


def test_created_during_search_keeps_only_real_gaps(home, monkeypatch):
    memory = home / "memory.json"
    old = put(home, ".old/sessions/a.jsonl")
    assert measured(home, memory_path=memory)["uncovered"] == {".old": 1}
    os.utime(old, (1, 1))  # Only the previous night's record can keep this gap.
    before = put(home, ".claude/projects/p/before.jsonl")
    initial_tools = measured(home, state_of(before))["tools"]
    calls = after_listing(monkeypatch, home, ".claude/transcripts/new.jsonl", ".new/sessions/new.jsonl")
    report = measured(home, state_of(before), memory_path=memory)
    assert report["uncovered"] == {".new": 1, ".old": 1}
    assert report["tools"] == initial_tools
    assert len(calls) == 2


def test_link_to_logins_created_during_search_is_no_gap(home, monkeypatch):
    """The second listing also knows what the backup leaves out on purpose."""
    target = put(home, ".ssh/notes.jsonl", age=0)
    link = home / ".codex/archived_sessions/link.jsonl"

    def create():
        link.parent.mkdir(parents=True)
        link.symlink_to(target)

    calls = after_listing(monkeypatch, home, create)
    assert measured(home)["uncovered"] == {}
    assert len(calls) == 2


def test_created_during_search_needs_no_read_turn(home, monkeypatch):
    monkeypatch.setattr(session_coverage, "MAX_PEEKS_PER_TOOL", 0)
    after_listing(monkeypatch, home, ".claude/projects/p/new.jsonl")
    report = measured(home)
    assert report["unread"] == report["unchecked"] == report["uncovered"] == {}


@pytest.mark.parametrize("failure", ["denied", "expired", "error"])
def test_created_during_search_stays_red_on_incomplete_listing(home, monkeypatch, failure):
    calls = after_listing(monkeypatch, home, ".claude/transcripts/new.jsonl", failure=failure)
    assert measured(home)["uncovered"] == {".claude": 1}
    assert len(calls) == 2


def test_no_candidates_need_no_second_listing(home, monkeypatch):
    put(home, ".claude/projects/p/existing.jsonl")
    calls = after_listing(monkeypatch, home)
    assert measured(home)["uncovered"] == {}
    assert len(calls) == 1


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


SHA = "0123456789abcdef0123456789abcdef01234567"
T3_COPY = f".t3/source/{SHA}"
TOKENLAYER = ".config/tokenlayer"
TOKENLAYER_BACKUP = f"{TOKENLAYER}/backups/after-merge-20261212T051933Z"
CODEX_RUNTIME = f"{APP_SUPPORT}/Codex/artifact-sessions/runtime-generations/generation-Ab1Cd2"
# What the first night on a real Mac called sessions, one file of each kind.
NOT_SESSIONS = (
    f"{T3_COPY}/apps/server/src/orchestration-v2/testkit/fixtures/a.ndjson",
    f"{T3_COPY}/evals/mcp-tool-use/cases/a.ndjson",
    f"{T3_COPY}/.repos/effect/packages/chat/slack/package.json",
    f"{TOKENLAYER}/app/{SHA}/tests/fixtures/cursor/native.jsonl",
    f"{TOKENLAYER}/ratchet-live/tests/fixtures/cursor/native.jsonl",
    f"{TOKENLAYER_BACKUP}/ratchet-live/tests/fixtures/cursor/native.jsonl",
    f"{CODEX_RUNTIME}/runtime/node_modules/@scope/package/package.json",
    ".local/share/skill-creator-evals/run/sessions/a.jsonl",
    f"{APP_SUPPORT}/Grok Bot/dune-reliability/sessions/a.clean.json",
    f"{APP_SUPPORT}/FaceTime/Chats/calls.json",
    ".codex/.tmp/marketplaces/a/plugin/threads/checks.json",
    ".t3/fixture-scratch/sessions/a.jsonl",
    ".vlv/voicelayer-run-tests.3859/sessions/a.jsonl",
)


@pytest.mark.parametrize("relative", NOT_SESSIONS)
def test_copies_test_runs_and_app_records_are_left_out(home, relative):
    put(home, relative)

    assert red(measured(home)) == []


def test_a_codex_thread_store_waits_for_a_decision_also_when_it_cannot_be_read(home, tmp_path):
    path = put(home, ".codex/thread_history_1.sqlite", b"SQLite format 3\0" + b"damaged" * 1000)
    memory = tmp_path / "memory.json"
    assert red(measured(home, pending=[], memory_path=memory)) == ["could not be checked: .codex 1"]

    document = measured(home, memory_path=memory)
    assert red(document) == []
    assert list(document["decision_pending"]) == ["codex thread history"]
    assert path.as_posix() not in memory.read_text()


def test_attachments_are_reported_with_the_pending_t3_decision(home, tmp_path):
    put(home, ".t3/userdata/attachments/thread/a.jsonl")
    memory = tmp_path / "memory.json"
    assert red(measured(home, pending=[], memory_path=memory)) == ["not in the backup: .t3 1"]

    document = measured(home, memory_path=memory)
    assert red(document) == []
    assert list(document["decision_pending"]) == ["t3 attachments"]


@pytest.mark.parametrize(
    "relative, name",
    [
        (".t3/source/sessions/a.jsonl", ".t3"),
        (f".t3/source/{SHA[:12]}/sessions/a.jsonl", ".t3"),
        (f".t3/source/notes-{SHA}/sessions/a.jsonl", ".t3"),
        (f".t3/{SHA}/sessions/a.jsonl", ".t3"),
        (f"{TOKENLAYER}/sessions/a.jsonl", "tokenlayer"),
        (f"{TOKENLAYER}/app/sessions/a.jsonl", "tokenlayer"),
        (f"{TOKENLAYER}/app/{SHA}/sessions/a.jsonl", "tokenlayer"),
        (f"{TOKENLAYER}/app/notes/tests/a.jsonl", "tokenlayer"),
        (f"{TOKENLAYER}/ratchet-live/tests/sessions/a.jsonl", "tokenlayer"),
        (f"{TOKENLAYER}/ratchet-live/sessions/a.jsonl", "tokenlayer"),
        (f"{TOKENLAYER}/backups/sessions/a.jsonl", "tokenlayer"),
        (f"{TOKENLAYER_BACKUP}/sessions/a.jsonl", "tokenlayer"),
        (f"{TOKENLAYER}/backups/saved/ratchet-live/recordings/a.jsonl", "tokenlayer"),
        (f"{TOKENLAYER_BACKUP}x/ratchet-live/sessions/a.jsonl", "tokenlayer"),
        (f"{TOKENLAYER}/backups/after-merge-2026121xT051933Z/ratchet-live/sessions/a.jsonl", "tokenlayer"),
        (f"{APP_SUPPORT}/Codex/artifact-sessions/a.json", "Codex"),
        (f"{APP_SUPPORT}/Codex/artifact-sessions/runtime-generations/a.json", "Codex"),
        (f"{CODEX_RUNTIME}/a.json", "Codex"),
        (f"{CODEX_RUNTIME}/runtime/sessions/a.json", "Codex"),
        (f"{APP_SUPPORT}/FaceTime Agent/sessions/a.json", "FaceTime Agent"),
        (".codex/.tmp/sessions/a.jsonl", ".codex"),
        (".codex/marketplaces/sessions/a.jsonl", ".codex"),
        (".codex/thread_history_1.jsonl", ".codex"),
        (".local/share/skill-creator/sessions/a.jsonl", "skill-creator"),
        (".local/share/skill-creator-evals-app/sessions/a.jsonl", "skill-creator-evals-app"),
        (f"{APP_SUPPORT}/Grok Bot/sessions/a.json", "Grok Bot"),
        (f"{APP_SUPPORT}/Grok Bot/dune/sessions/a.json", "Grok Bot"),
        (".t3/userdata/sessions/a.jsonl", ".t3"),
    ],
)
def test_a_session_beside_a_left_out_copy_is_still_found(home, relative, name):
    for left_out in NOT_SESSIONS:
        put(home, left_out)
    put(home, relative)

    assert red(measured(home)) == [f"not in the backup: {name} 1"]


@pytest.mark.parametrize(
    "relative, name",
    [
        (".codex/thread_history_other/sessions/real.sqlite", ".codex"),
        (".t3/userdata/state-old/sessions/real.sqlite", ".t3"),
        (".claude/notes/sessions/a.json", ".claude"),
        (".claude/sessions/saved/a.json", ".claude"),
        (".claude/notes/projects/sessions/a.json", ".claude"),
        (f"{TOKENLAYER}/backups/after-merge-2026/212T051933Z/ratchet-live/tests/sessions/a.jsonl", "tokenlayer"),
        (
            f"{APP_SUPPORT}/Codex/artifact-sessions/runtime-generations/generation-Ab/Cd2/runtime/node_modules/a.json",
            "Codex",
        ),
    ],
)
def test_a_wildcard_does_not_reach_into_the_folders_below(home, relative, name):
    put(home, relative)

    document = measured(home)
    assert red(document) == [f"not in the backup: {name} 1"]
    assert document["decision_pending"] == {}


@pytest.mark.parametrize(
    "pattern",
    [
        item.pattern
        for item in (*session_coverage.EXCEPTIONS, *session_coverage.PENDING)
        if set("*?") & set(item.pattern) and "**" not in item.pattern
    ],
)
def test_no_written_pattern_with_a_wildcard_matches_across_a_folder(home, pattern):
    search = session_coverage._Search(
        home, set(), [CoverageException(pattern, "test")], 0, session_coverage._Memory(), home / "scratch"
    )
    relative = pattern.replace("[0-9a-f]", "a")
    assert search.excepted(relative.replace("*", "a").replace("?", "a"))
    for place, letter in enumerate(relative):
        if letter in "*?":
            crossing = relative[:place] + ("a/b" if letter == "*" else "/") + relative[place + 1 :]
            assert not search.excepted(crossing.replace("*", "a").replace("?", "a")), crossing


@pytest.mark.parametrize(
    "relative",
    [
        ".claude/sessions/1.json",
        ".claude/projects/sessions.json",
        ".claude-work/projects/repo/s/subagents/sessions/agent.meta.json",
        f"{APP_SUPPORT}/Claude/sessions.json",
        f"{APP_SUPPORT}/Claude/local-agent-mode-sessions/a/b/label.json",
    ],
)
def test_claudes_window_lists_and_labels_stay_left_out_at_every_depth_they_are_written(home, relative):
    put(home, relative)

    assert red(measured(home)) == []


def test_the_written_exceptions_never_hide_a_source_the_backup_takes(home):
    """An exception is for what the table leaves out; one that matches a covered file would lie."""
    from tests.test_session_sources import ADDED_SESSIONS

    search = session_coverage._Search(
        home, set(), session_coverage.EXCEPTIONS, 0, session_coverage._Memory(), home / "scratch"
    )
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
        (".t3/dev/app.sqlite", "t3 development database"),
        (f"{APP_SUPPORT}/Cursor/User/globalStorage/conversation-search.db", "cursor conversation search"),
        (f"{APP_SUPPORT}/Cursor/molten/sessions/a.json", "cursor cloud chats"),
        pytest.param(".t3/userdata/statev2.sqlite", "t3 database", id="t3-same-as-in-1.6.36"),
        pytest.param(
            f"{APP_SUPPORT}/Cursor/User/globalStorage/state.vscdb", "cursor app database", id="cursor-same-as-in-1.6.36"
        ),
        pytest.param(".codex/thread_history_1.sqlite", "codex thread history", id="codex-new-after-1.6.36"),
    ],
)
def test_a_store_waiting_for_a_decision_is_said_out_loud_and_never_silently_green(home, relative, name):
    store(home, relative, "messages", "sessions", "cursorDiskKV")

    document = measured(home)
    assert red(document) == []
    assert [note for note in notes(document) if note.startswith(f"not covered, decision pending: {name} (")]
    # Not known by anyone, the same file is an unlisted source.
    assert red(measured(home, pending=[]))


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
    moved = session_coverage.backlog_progress({"backlog": progress}, waiting=5, parts=1, problem=None)
    assert (moved["files_waiting"], moved["runs_without_progress"], moved["problem"]) == (5, 0, None)


def test_an_old_damaged_or_failed_measurement_is_red_and_none_yet_is_said(home, tmp_path):
    path = tmp_path / "session-coverage.json"
    assert session_coverage.read(path) is None
    assert session_coverage.judge(None, now=NOW) == ([], []), "a new install has no alert before its first night"
    assert session_coverage.judge(None, now=NOW, due=True)[0], "after a night that measures, a missing file is red"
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
    assert context["transcripts"].endswith("not in the backup: another tool 1")
    assert ".newagent" not in context["transcripts"], "the folder's name stays on this Mac"
    (note,) = [note for note in shown if note.code == "session_coverage"]
    assert "t3 database" in note.message and "cursor app database" in note.message


def test_a_gap_makes_a_fresh_transcript_backup_red_and_a_closed_gap_green_again():
    fresh = Facts(now=NOW, transcripts_verified_at=NOW - timedelta(hours=2))
    assert evaluate(fresh).check("transcripts").state == GREEN

    missing = {"files": 1, "tools": ["Codex"]}
    note = {"transcripts": "not in the backup: x 1"}
    gap = evaluate(replace(fresh, transcripts_uncovered=True, transcripts_missing=missing, check_notes=note))
    check = gap.check("transcripts")
    assert gap.dot == RED and check.state == RED
    assert check.note == "some sessions are not backed up; not in the backup: x 1"

    later = replace(fresh, now=NOW + timedelta(minutes=5))
    held = evaluate(later, gap.state)
    assert held.check("transcripts").state == RED
    assert "no measurement this check; the last known gap holds" in held.check("transcripts").note
    closed = replace(later, transcripts_uncovered=False)
    assert evaluate(closed, held.state).check("transcripts").state == GREEN


def test_the_verdict_tells_a_late_copy_from_files_in_no_backup():
    """The card said the copy was late while it was two hours old: the check now carries which it is."""
    missing = {"files": 12, "tools": ["Codex", "Cursor"]}
    gap = Facts(
        now=NOW,
        transcripts_verified_at=NOW - timedelta(hours=2),
        transcripts_uncovered=True,
        transcripts_missing=missing,
    )
    first = evaluate(gap)
    check = first.check("transcripts").to_dict()
    assert check["state"] == RED and check["age_s"] == 2 * 3600
    assert check["gap"] == {"late": False, **missing}

    late = evaluate(replace(gap, transcripts_verified_at=NOW - timedelta(hours=60)))
    assert late.check("transcripts").to_dict()["gap"] == {"late": True, **missing}
    amber = evaluate(replace(gap, transcripts_verified_at=NOW - timedelta(hours=31)))
    assert amber.check("transcripts").to_dict()["gap"]["late"] is False, "past the amber line is not late yet"

    unmeasured = replace(gap, now=NOW + timedelta(minutes=5), transcripts_uncovered=UNOBSERVED)
    held = evaluate(unmeasured, first.state).check("transcripts").to_dict()
    assert held["state"] == RED and held["gap"] == {"late": False, "files": None, "tools": []}
    closed = evaluate(replace(gap, transcripts_uncovered=False)).check("transcripts").to_dict()
    assert closed["state"] == GREEN and "gap" not in closed


def test_the_gap_names_the_files_and_tools_only_when_files_are_missing(home):
    clean = measured(home)
    waiting = {**clean["backlog"], "files_waiting": 7}
    stuck = {**waiting, "runs_without_progress": session_coverage.STUCK_RUNS}

    def missing(**changes):
        return missing_sessions({**clean, **changes})

    assert missing(uncovered={".newagent": 2}, overdue={"codex": 3}) == {"files": 5, "tools": ["Codex", "another tool"]}
    assert missing(overdue={"codex": 3}, stale=["codex"]) == {"files": 3, "tools": ["Codex"]}
    assert missing(uncovered={".newagent": 2}, stale=["codex"]) == {"files": None, "tools": ["Codex", "another tool"]}
    assert missing(backlog=stuck) == {"files": 7, "tools": []}
    assert missing(overdue={"codex": 3}, backlog=stuck) == {"files": 3, "tools": ["Codex"]}, "the 7 carry no tool"
    assert missing(backlog={**waiting, "runs_without_progress": 0}) is None, "a line that moves is no gap"
    assert missing(unchecked={"codex": 4}, drive_listing_failed=True) is None, "not checked is not missing"
    assert missing(uncovered={"codex": 1}, error="OSError") is None
    assert missing(overdue="damaged") is None
    assert missing_sessions(None) is None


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
def test_a_table_name_from_another_tools_store_is_only_ever_a_name(home, rows, tmp_path, monkeypatch):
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
    connect = sqlite3.connect

    def private_copy(database, *args, **kwargs):
        assert Path(database).resolve().is_relative_to(tmp_path.resolve())
        assert not Path(database).samefile(path)
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", private_copy)
    assert session_coverage._peek_store(path, tmp_path) is rows


def test_discovery_copy_limit_includes_plain_stores_and_journals(home, tmp_path, monkeypatch):
    path = store(home, ".newagent/data.db", "conversations")
    monkeypatch.setattr(session_coverage, "MAX_STORE_COPY_BYTES", path.stat().st_size - 1)
    assert red(measured(home, scratch=tmp_path)) == ["could not be checked: .newagent 1"]
    monkeypatch.setattr(session_coverage, "MAX_STORE_COPY_BYTES", path.stat().st_size)
    Path(f"{path}-journal").write_bytes(b"x")
    assert red(measured(home, scratch=tmp_path)) == ["could not be checked: .newagent 1"]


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


def test_a_measurement_that_never_came_is_red_from_the_first_night_that_owes_one(home, tmp_path):
    """Green is allowed only until a nightly run of the version that measures coverage is in the log."""
    from tests.test_stability_health_check import _make_db, _ok_canary

    path, receipts = tmp_path / "session-coverage.json", tmp_path / "jsonl-backup.log"
    _make_db(tmp_path / "fixture.db", total=1, vector_rows=1)
    row = {"attempted_at": NOW.isoformat(), "status": "created", "verified": True}

    def sweep(**extra) -> tuple[str, list[str]]:
        receipts.write_text(json.dumps({**row, **extra}) + "\n")
        result = run_health_check(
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
        checks = json.loads((tmp_path / "health.json").read_text())["verdict"]["checks"]
        return checks["transcripts"]["state"], [i.message for i in result.issues if i.code == session_coverage.GAP_CODE]

    assert sweep() == (GREEN, []), "the version before this one never wrote a measurement"
    owed = {session_coverage.DUE_FIELD: 1}
    assert sweep(**owed) == (RED, ["session coverage was never measured, though the transcript backup ran"])
    path.write_text("not json")
    assert sweep(**owed)[0] == RED
    session_coverage.write(path, measured(home))
    assert sweep(**owed) == (GREEN, [])
    # Even an abandoned marker from a killed job is no reason to accept a previous report.
    run_id = "1" * 32
    session_coverage._marker(receipts, run_id).touch()
    assert sweep(**owed, run_id=run_id)[0] == RED
    session_coverage.write(path, {**measured(home), "run_id": run_id})
    assert sweep(**owed, run_id=run_id) == (GREEN, [])


def test_a_first_measurement_that_is_running_is_said_and_one_that_never_finished_is_red(home, tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_JSONL_BACKUP_STATE_PATH", str(tmp_path / "state.json"))
    session_coverage.announce_first_measurement()
    document = session_coverage.read(session_coverage.coverage_path())

    assert not session_coverage.is_measurement(document)
    now = datetime.now(UTC)
    assert session_coverage.judge(document, now=now, due=True) == (
        [],
        ["the first session coverage measurement is running"],
    )
    assert session_coverage.judge(document, now=now + timedelta(hours=5), due=True)[0] == [
        "the first session coverage measurement never finished"
    ]
    # A real measurement is never replaced by the announcement.
    session_coverage.write(session_coverage.coverage_path(), measured(home))
    session_coverage.announce_first_measurement()
    assert session_coverage.is_measurement(session_coverage.read(session_coverage.coverage_path()))


@pytest.mark.parametrize("fault", ["store without permission", "damaged store", "transcript"])
def test_an_unlisted_file_that_cannot_be_read_is_red_by_tool_name(home, fault):
    if fault == "transcript":
        path = put(home, ".newagent/history/a.jsonl")
    else:
        path = store(home, ".newagent/data.db", "conversations")
    if fault == "damaged store":
        path.write_bytes(b"SQLite format 3\0" + b"junk" * 500)
    else:
        path.chmod(0)

    assert red(measured(home)) == ["could not be checked: .newagent 1"]


@pytest.mark.parametrize("fault", ["without permission", "damaged", "reported by the job"])
def test_a_listed_store_that_cannot_be_read_is_red_until_an_archive_has_it(home, tmp_path, fault):
    path = store(home, ".grok/sessions/s.sqlite", "messages")
    memory = tmp_path / "memory.json"
    left_out = {path.as_posix(): "damaged, or not a database"} if fault == "reported by the job" else {}
    if fault == "without permission":
        path.chmod(0)
    elif fault == "damaged":
        path.write_bytes(b"junk" * 500)

    assert red(measured(home, left_out=left_out, memory_path=memory)) == ["could not be checked: grok 1"]
    # A night on which the job did not get to this store proves nothing about it.
    assert red(measured(home, memory_path=memory)) == ["could not be checked: grok 1"]
    path.chmod(0o600)
    assert "could not be checked: grok 1" not in red(measured(home, state_of(path), memory_path=memory))


def test_rows_that_are_still_in_the_wal_are_seen(home):
    from tests.test_session_sources import tool_with_open_store

    path = home / ".newagent/data.db"
    path.parent.mkdir()
    with tool_with_open_store(path) as execute:
        execute("CREATE TABLE conversations (body TEXT)")
        execute("INSERT INTO conversations VALUES ('hello')")
        beside = sorted(path.parent.iterdir())
        assert red(measured(home)) == ["not in the backup: .newagent 1"]
        assert sorted(path.parent.iterdir()) == beside


def test_a_folder_with_more_files_than_one_night_looks_into_gets_a_verdict_within_a_few_nights(
    home, tmp_path, monkeypatch
):
    monkeypatch.setattr(session_coverage, "MAX_PEEKS_PER_TOOL", 20)
    put(home, ".newagent/history/between.jsonl", age=9 * DAY)
    for number in range(45):  # Older ones too, so that the first night reaches it from neither end.
        put(home, f".newagent/log/{number}.jsonl", b'{"event": "x"}\n', age=3600 + number + (number % 2) * 10 * DAY)
    memory = tmp_path / "memory.json"

    first = measured(home, memory_path=memory)
    assert red(first) == [], "hundreds of ordinary log files are not a fault"
    assert notes(first) == ["files the next nights still have to look into: .newagent 26"]
    # Its own tool writes to the newest files all day; that must not keep the older ones out of reach.
    for number in range(20):
        put(home, f".newagent/log/{number}.jsonl", b'{"event": "y"}\n')
    found = measured(home, memory_path=memory)
    assert not red(found)
    assert "new and in no backup, red tomorrow if it stays: .newagent 1" in notes(found)
    assert red(measured(home, memory_path=memory, now=time.time() + DAY)) == ["not in the backup: .newagent 1"]


@pytest.mark.parametrize("partial", ["out of time", "too many files", "folder cannot be listed", "file cannot be read"])
def test_a_search_that_did_not_see_everything_never_clears_a_known_gap(home, tmp_path, monkeypatch, partial):
    folder = ".newagent/history" if partial != "folder cannot be listed" else ".newagent/sessions"
    lost = put(home, f"{folder}/a.jsonl")
    memory = tmp_path / "memory.json"
    known = "not in the backup: .newagent 1"
    assert red(measured(home, memory_path=memory)) == [known]

    options = {"max_seconds": -1} if partial == "out of time" else {}
    if partial == "too many files":
        monkeypatch.setattr(session_coverage, "MAX_PEEKS_PER_TOOL", 0)
        os.utime(lost)
    elif partial == "folder cannot be listed":
        lost.parent.chmod(0)
    elif partial == "file cannot be read":
        lost.chmod(0)
    try:
        assert known in red(measured(home, memory_path=memory, **options))
    finally:
        lost.parent.chmod(0o700)
        lost.chmod(0o600)

    monkeypatch.undo()
    lost.unlink()
    assert red(measured(home, memory_path=memory)) == []


def test_a_session_folder_that_cannot_be_listed_is_red_and_a_search_cut_off_for_three_nights_too(home, tmp_path):
    hidden = put(home, ".newagent/sessions/a.jsonl").parent
    hidden.chmod(0)
    try:
        assert red(measured(home)) == ["could not be checked: .newagent 1"]
    finally:
        hidden.chmod(0o700)
    (hidden / "a.jsonl").unlink()

    memory, start = tmp_path / "memory.json", time.time()

    def check(elapsed, nights):
        now = start + elapsed
        document = measured(home, memory_path=memory, max_seconds=-1, now=now)
        assert document["nights_unfinished"][".newagent"] == nights
        return session_coverage.judge(document, now=datetime.fromtimestamp(now, UTC))[0]

    for elapsed in (0, 60, 120):
        assert check(elapsed, 1) == []
    assert check(DAY, 2) == []
    assert check(session_coverage.THREE_NIGHTS_SECONDS - 1, 2) == []
    assert "not searched to the end for three nights: .newagent" in check(session_coverage.THREE_NIGHTS_SECONDS, 3)


def test_old_unfinished_run_counts_have_no_age_and_a_complete_search_resets_the_clock(home, tmp_path):
    (home / ".newagent").mkdir()
    memory, start = tmp_path / "memory.json", time.time()
    memory.write_text(json.dumps({"unfinished": {".newagent": 99}}))
    first = measured(home, memory_path=memory, max_seconds=-1, now=start)
    assert red(first) == []
    assert first["nights_unfinished"][".newagent"] == 1
    assert ".newagent" not in measured(home, memory_path=memory, now=start + DAY)["nights_unfinished"]
    again = measured(home, memory_path=memory, max_seconds=-1, now=start + 3 * DAY)
    assert again["nights_unfinished"][".newagent"] == 1


def test_deep_session_beside_an_exempt_copy_is_found_and_the_search_finishes(home):
    put(home, ".t3/fixture-scratch-old/" + "sub/" * 32 + "sessions/a.jsonl")
    document = measured(home)
    assert document["uncovered"] == {".t3": 1}
    assert document["incomplete"] == []


@pytest.mark.parametrize("too_long", ["folder", "file"])
def test_overlong_session_path_leaves_search_unfinished_for_three_nights(home, tmp_path, too_long):
    tool = home / ".foo"
    tool.mkdir()
    limit = os.pathconf(tool, "PC_PATH_MAX")
    # Relative operations also let us remove the tree when its absolute path is too long to open.
    with ExitStack() as cleanup:
        parent = os.open(tool, os.O_RDONLY)
        cleanup.callback(os.close, parent)
        length = len(os.fsencode(tool))
        depth = max(18, limit // 58 + 1) if too_long == "folder" else (limit - length - 1) // 58
        for _ in range(depth):
            name = "d" * 57
            os.mkdir(name, dir_fd=parent)
            cleanup.callback(os.rmdir, name, dir_fd=parent)
            parent = os.open(name, os.O_RDONLY, dir_fd=parent)
            cleanup.callback(os.close, parent)
            length += 58
        leaf = "s" * 60 + ".jsonl"
        assert (length >= limit) == (too_long == "folder")
        assert length + 1 + len(leaf) >= limit
        with os.fdopen(os.open(leaf, os.O_CREAT | os.O_WRONLY, dir_fd=parent), "wb") as handle:
            cleanup.callback(os.unlink, leaf, dir_fd=parent)
            handle.write(LINE)

        start = time.time()
        for night in range(1, 4):
            now = start + (night - 1) * DAY
            document = measured(home, memory_path=tmp_path / "memory.json", now=now)
            assert document["incomplete"] == [".foo"]
            assert document["nights_unfinished"] == {".foo": night}
            faults = session_coverage.judge(document, now=datetime.fromtimestamp(now, UTC))[0]
            assert faults == (["not searched to the end for three nights: .foo"] if night == 3 else [])


def test_clock_rollback_restarts_an_unfinished_search_from_now(home, tmp_path):
    (home / ".foo").mkdir()
    memory, start = tmp_path / "memory.json", time.time()
    for now in (start + 365 * DAY, start):
        document = measured(home, memory_path=memory, now=now, max_seconds=-1)
        assert document["nights_unfinished"][".foo"] == 1
    now = start + session_coverage.THREE_NIGHTS_SECONDS
    document = measured(home, memory_path=memory, now=now, max_seconds=-1)
    assert document["nights_unfinished"][".foo"] == 3


def test_a_file_counts_only_with_a_matching_receipt_and_an_archive_drive_still_has(home):
    path = put(home, ".grok/sessions/a.jsonl", age=3 * DAY)
    files = state_of(path)

    def in_backup(**options) -> int:
        return measured(home, files, **options)["tools"]["grok"]["in_backup"]

    assert in_backup() == 1
    assert in_backup(drive={}) == 0, "the archive is gone from Drive"
    assert in_backup(drive={"id-1": "other bytes"}) == 0
    assert in_backup(receipts={"a.tar.gz": {"archive_id": "id-1", "verified": False}}) == 0
    # An archive from before receipts were kept: its recorded checksum has to match the live one.
    assert in_backup(receipts={}) == 1
    del files[path.as_posix()]["archive_md5"]
    assert in_backup(receipts={}) == 0


def test_a_listed_store_with_no_archive_for_three_nights_is_red_also_when_in_daily_use(home, tmp_path):
    path = store(home, ".grok/sessions/s.sqlite", "messages")
    memory, start = tmp_path / "memory.json", time.time()

    def night(number: int, files: dict | None = None) -> list[str]:
        os.utime(path, (start + number * DAY,) * 2)
        document = measured(home, files, memory_path=memory, now=start + number * DAY + 60)
        when = datetime.fromtimestamp(start + number * DAY + 60, UTC)
        return [line for line in session_coverage.judge(document, now=when)[0] if "three nights" in line]

    overdue = ["in no archive for three nights: grok 1"]
    assert [night(0), night(1), night(2)] == [[], [], overdue]
    # Archived every night, and written to again before the measurement: that is a covered store.
    archived = state_of(path)
    archived[path.as_posix()].update({"mtime": start + 2.9 * DAY, "archived_at": start + 3 * DAY})
    assert night(3, archived) == []
    assert [night(4, archived), night(5, archived)] == [[], overdue]


def test_what_the_names_and_login_tables_and_links_leave_out_is_shown_per_tool(home, tmp_path):
    outside = put(tmp_path, "elsewhere/s.jsonl")
    put(home, ".grok/sessions/s1/access-token.jsonl")
    put(home, ".grok/sessions/s1/auth.json")
    (home / ".grok/sessions/linked.jsonl").symlink_to(outside)
    put(home, ".newagent/sessions/credentials.json")
    db = store(home, ".local/share/opencode/opencode.db", "message")
    files = state_of(db)
    files[db.as_posix()].update({"login_tables": ["account", "chat_accounts"], "login_values": 3})
    put(home, ".grok/plugins/some/example.jsonl")

    document = measured(home, files)

    assert red(document) == []
    lines = session_coverage.coverage_lines(document)
    assert "sessions: files left out because their name says logins or settings: .newagent 1, grok 2" in lines
    assert "sessions: login tables emptied in the archived stores: opencode 2" in lines
    assert "sessions: emptied login tables of opencode: account, chat_accounts" in lines
    assert "sessions: login values left out of other tables: opencode 3" in lines
    assert "sessions: files left out because a folder's name says packages, caches or examples: grok 1" in lines
    assert "links out of the home folder, not followed: grok 1" in notes(document)
    assert "emptied as login tables, though the name says chats: opencode chat_accounts" in notes(document)
    assert "sessions: links out of the home folder, not followed: grok 1" in lines


def test_a_finished_archive_drive_never_confirmed_is_red_after_three_nights(home):
    document = measured(home)
    made = time.time()
    document["backlog"] = session_coverage.backlog_progress(None, waiting=0, parts=0, problem="x", unsent=[made])
    now = datetime.now(UTC)
    assert session_coverage.judge(document, now=now) == ([], ["finished archives not sent yet: 1"])
    document["measured_at"] = (now + timedelta(days=2)).isoformat()
    assert session_coverage.judge(document, now=now + timedelta(days=2))[0] == ["finished archives not sent yet: 1"]


@pytest.mark.parametrize("relative", [".bun-crash", ".bun/.bun-crash"])
def test_a_denied_private_folder_stays_a_note(home, tmp_path, relative):
    folder = home / relative
    folder.mkdir(parents=True)
    folder.chmod(0)
    tool = relative.split("/")[0]
    try:
        for _ in range(30):
            document = measured(home, memory_path=tmp_path / "memory.json")
            assert red(document) == []
            assert f"could not be searched to the end: {tool}" in notes(document)
            assert tool not in document["nights_unfinished"]
    finally:
        folder.chmod(0o700)


def test_a_denied_folder_inside_a_source_row_is_red_without_a_session_name(home):
    folder = put(home, ".grok/work/a.jsonl").parent
    folder.chmod(0)
    try:
        assert "could not be checked: grok 1" in red(measured(home))
    finally:
        folder.chmod(0o700)


@pytest.mark.parametrize(
    "folder, similar",
    [
        (T3_COPY, f".t3/source/{SHA}x"),
        (".t3/fixture-scratch", ".t3/fixture-scratch-old"),
        (".vlv/voicelayer-run-tests.3859", ".vlv/voicelayer-run-tests-old.3859"),
        (".codex/.tmp/marketplaces", ".codex/.tmp/marketplaces-old"),
        (f"{TOKENLAYER}/app/{SHA}/tests", f"{TOKENLAYER}/app/{SHA}/tests-old"),
        (f"{TOKENLAYER}/ratchet-live/tests/fixtures", f"{TOKENLAYER}/ratchet-live/tests/fixtures-old"),
        (f"{TOKENLAYER_BACKUP}/ratchet-live", f"{TOKENLAYER_BACKUP}/ratchet-live-old"),
        (f"{APP_SUPPORT}/FaceTime", f"{APP_SUPPORT}/FaceTime Agent"),
    ],
)
def test_only_the_named_copy_is_exempt_even_below_the_depth_limit(home, folder, similar):
    put(home, f"{folder}/sessions/copy.jsonl")
    put(home, folder + "/s" * (session_coverage.MAX_DEPTH + 1) + "/sessions/deep.jsonl")
    assert red(measured(home)) == []
    put(home, f"{Path(folder).parent}/sessions/beside.jsonl")
    put(home, f"{similar}/sessions/other.jsonl")
    document = measured(home)
    assert sum(document["uncovered"].values()) == 2
    assert document["incomplete"] == []


@pytest.mark.parametrize(
    "relative",
    [
        ".grok/agent-host-daemon/sessions/a.json",
        ".gemini/antigravity-cli/other.jsonl",
        ".t3/userdata/device/other/sessions/a.json",
        ".t3/dev/sessions/a.jsonl",
        f"{APP_SUPPORT}/Cursor/sessions/a.json",
    ],
)
def test_possible_sessions_remain_visible(home, relative):
    put(home, relative)
    assert sum(measured(home)["uncovered"].values()) == 1


@pytest.mark.parametrize("suffix", ["jsonl", "sqlite"])
def test_a_file_gone_at_digest_time_is_neither_on_disk_nor_missing(home, monkeypatch, suffix):
    path = put(home, f".grok/sessions/finished.{suffix}", age=3 * DAY)
    files = state_of(path)
    original = Path.open

    def disappear(target, *args, **kwargs):
        if target == path:
            path.unlink(missing_ok=True)
        return original(target, *args, **kwargs)

    monkeypatch.setattr(Path, "open", disappear)
    document = measured(home, files)
    assert not path.exists()
    assert "grok" not in document["tools"]
    assert red(document) == []


def test_only_timeouts_can_skip_a_report_after_a_failed_run(home, tmp_path):
    log = tmp_path / "nightly.log"
    report = tmp_path / "report.json"
    first = {session_coverage.DUE_FIELD: 1, "run_id": "a" * 32}
    failure = {**first, "run_id": "b" * 32, "status": "failed", "error": "timed out after 7200s"}
    document = {**measured(home), "run_id": first["run_id"]}
    session_coverage.write(report, document)
    log.write_text(json.dumps(first) + "\n" + json.dumps(failure) + "\n")
    assert session_coverage.read_nightly(report, log) == (document, True)
    ordinary = {**failure, "run_id": "c" * 32, "traceback": "ordinary failure"}
    log.write_text(json.dumps(ordinary) + "\n" + json.dumps(failure) + "\n")
    latest, due = session_coverage.read_nightly(report, log)
    assert due and "no report" in latest["error"]


def test_metro_exception_clears_a_remembered_gap(home, tmp_path):
    memory = tmp_path / "memory.json"
    helper = put(home, ".agent-device/metro-sessions/t3-0123456789abcdef01234567.json", b'{"app":{"platform":"ios"}}')
    assert measured(home, exceptions=[], memory_path=memory)["uncovered"] == {".agent-device": 1}
    os.utime(helper, (1, 1))  # Only the previous night's record can keep this gap.
    assert red(measured(home, memory_path=memory)) == []
    assert helper.as_posix() not in memory.read_text()


def test_agent_device_conversation_outside_metro_still_counts(home):
    put(home, ".agent-device/logs/x/chat.jsonl", LINE * 2)
    assert measured(home)["uncovered"] == {".agent-device": 1}


@pytest.mark.parametrize(
    "folder",
    [
        ".t3/userdata/device/agent-device/sessions",
        ".agent-device/metro-sessions",
        f"{APP_SUPPORT}/Cursor/dune-reliability",
    ],
)
def test_device_and_cursor_records_have_narrow_exceptions(home, folder):
    put(home, f"{folder}/a.jsonl")
    assert red(measured(home, exceptions=[]))
    assert red(measured(home)) == []
    put(home, f"{folder}-new/a.jsonl")
    put(home, ".newagent/sessions/a.jsonl")
    assert sum(measured(home)["uncovered"].values()) == 2
    assert red(measured(home))
