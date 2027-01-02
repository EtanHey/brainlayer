"""What BrainLayer tells the menu, the report and the copied text about missing session files.

Everything goes the way it goes on a Mac: a measurement, the health result, the verdict, badge-state.json. The
tests look at that file's own words, so they also run on the code from before, and fail there.
"""

import json
import os
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brainlayer import session_coverage
from brainlayer.badge_state import build_badge_state_document
from brainlayer.health_check import HealthCheckResult, HealthIssue
from brainlayer.health_facts import classify_issues, missing_sessions
from brainlayer.health_verdict import GREEN, RED, UNOBSERVED, Facts, evaluate

NOW = datetime.now(UTC)
UNSURE = "it could not be confirmed that every session is backed up"
MISSING = "some sessions are not backed up"
NOTHING = {"files": None, "tools": []}


def measurement(home: Path, **changes) -> dict:
    document = session_coverage.measure({}, home=home, scratch=home)
    document["backlog"] = session_coverage.backlog_progress(None, waiting=0, parts=0, problem=None)
    # One clock for the whole file: a suite that reaches it minutes after the import must not age the documents.
    return {**document, "measured_at": NOW.isoformat(), **changes}


@pytest.fixture
def clean() -> dict:
    return measurement(Path(os.environ["HOME"]))


def badge(document: dict | None, *, copy_hours: float | None = 2, measured: bool = True, prior=None, now=NOW) -> dict:
    """badge-state.json for this measurement, with a transcript copy that old."""
    red, notes = session_coverage.judge(document, now=now, due=True)
    result = HealthCheckResult(checked_at=now.isoformat(), ok=not red)
    result.session_coverage, result.session_coverage_notes = document, notes
    if red:
        result.issues.append(HealthIssue(session_coverage.GAP_CODE, "critical", "; ".join(red)))
    _, shown, context = classify_issues(result, now=now)
    facts = Facts(
        now=now,
        transcripts_verified_at=None if copy_hours is None else now - timedelta(hours=copy_hours),
        transcripts_uncovered=bool(red) if measured else UNOBSERVED,
        transcripts_missing=missing_sessions(document, now=now),
        check_notes=context,
        notes=shown,
    )
    verdict = evaluate(facts, prior)
    assert build_badge_state_document(result, now=now)["alerts"], "the file an older or failed verdict leaves"
    return {
        "verdict": build_badge_state_document(result, now=now, verdict=verdict),
        "without": build_badge_state_document(result, now=now),
        "state": verdict.state,
    }


def transcripts(files: dict) -> dict:
    (check,) = [item for item in files["verdict"]["verdict"]["checks"] if item["name"] == "transcripts"]
    return check


# 1: names


def test_first_night_group_private_folders_only_after_deciding_which_are_red(clean):
    doc = {**clean, "uncovered": {".alice": 2}, "new_uncovered": {".alice": 2}}
    files = badge(doc)
    assert transcripts(files)["state"] == GREEN
    assert missing_sessions(doc, now=NOW) is None
    note = "new and in no backup, red tomorrow if it stays: another tool 2"
    assert note in json.dumps(files["verdict"])
    pending = session_coverage.PENDING[0]
    doc["decision_pending"] = {pending.name: pending.reason}
    (notice,) = [n for n in badge(doc)["verdict"]["verdict"]["notes"] if n["code"] == "session_coverage"]
    assert notice["message"] == f"not covered, decision pending: {pending.name} ({pending.reason}); {note}"
    doc["uncovered"][".bob"] = 3
    files = badge(doc)
    assert transcripts(files)["gap"] == {"late": False, "files": 3, "tools": ["another tool"]}
    assert note in json.dumps(files["verdict"])
    assert "alice" not in json.dumps(files) and "bob" not in json.dumps(files)
    del doc["new_uncovered"]
    assert transcripts(badge(doc))["gap"]["files"] == 5


def test_an_account_named_folder_is_found_but_its_name_stays_here(clean):
    home = Path(os.environ["HOME"])
    path = home / ".alice@example.test/sessions/sample.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text('{"role":"user","content":"synthetic"}\n')
    os.utime(path, (NOW.timestamp() - 3600,) * 2)
    document = measurement(home)
    assert document["uncovered"] == {".alice@example.test": 1}, "this Mac's own check still names it"
    assert "not in the backup: .alice@example.test 1" in session_coverage.judge(document, now=NOW)[0]

    files = badge(document)
    assert transcripts(files)["gap"] == {"late": False, "files": 1, "tools": ["another tool"]}
    assert transcripts(files)["note"] == f"{MISSING}; not in the backup: another tool 1"
    assert "alice" not in json.dumps([files["verdict"], files["without"]])


@pytest.mark.parametrize(
    "key",
    [
        "/Notes/alice/file.jsonl",
        ".alice",
        "alice",
        "claude-alice",
        ".codex-alice",
        "other account .claude-alice",
        "Alice",
    ],
)
@pytest.mark.parametrize(
    "field",
    ["uncovered", "overdue", "unchecked", "unread", "not_sqlite", "links_outside_home", "stale", "incomplete"]
    + ["nights_unfinished", "left_for_later", "login_table_names", "decision_pending"],
)
def test_no_part_of_the_report_carries_an_unlisted_name(clean, field, key):
    value = {
        "stale": [key],
        "incomplete": [key],
        "nights_unfinished": {key: 5},
        "left_for_later": {key: {key: 2}},
        "login_table_names": {key: [key + " chats"]},
        "decision_pending": {key: key},
    }.get(field, {key: 2})
    files = badge({**clean, field: value})
    assert "alice" not in json.dumps([files["verdict"], files["without"]]).lower()


def test_an_error_text_and_a_backlog_problem_are_not_repeated(clean):
    stuck = {**clean["backlog"], "files_waiting": 7, "runs_without_progress": 3, "problem": "/Notes/alice/x"}
    for document in ({**clean, "error": "/Notes/alice/x"}, {**clean, "backlog": stuck}):
        files = badge(document)
        assert "alice" not in json.dumps([files["verdict"], files["without"]])
        assert transcripts(files)["state"] == RED


def test_every_source_we_know_has_its_product_name_and_a_provider_folder_only_ours(clean):
    from brainlayer.backup_sources import source_roots
    from brainlayer.public_coverage import ANOTHER_TOOL, PUBLIC_TOOLS, public_tool

    names = {root.tool: public_tool(root.tool) for root in source_roots(Path("/x"))}
    unnamed = {tool for tool, name in names.items() if name == ANOTHER_TOOL}
    assert unnamed == {"other account", "prompt history", "editor chats"}, "these are no product of their own"
    assert public_tool("t3 provider alice") == "T3 Code" and public_tool(".codex") == "Codex"
    assert public_tool(None) == public_tool(["x"]) == public_tool("") == ANOTHER_TOOL
    swift = Path(__file__).parents[1] / "brain-bar/Sources/BrainBar/BrainBarStatusVerdict.swift"
    (listed,) = re.findall(r"publicTools = \[([^\]]*)\]", swift.read_text(encoding="utf-8"))
    assert tuple(re.findall(r'"([^"]+)"', listed)) == PUBLIC_TOOLS, "BrainBar accepts exactly these names"


def folders_on_disk() -> dict[str, str]:
    """Every tool folder a row of the table lies in, by the name ``session_coverage`` gives it: {folder: row's tool}."""
    from brainlayer.backup_sources import source_roots

    home, found = Path("/x"), {}
    containers = [home / part for part in (".config", ".local/share", "Library/Application Support")]
    for root in source_roots(home):
        for glob in root.include_globs:
            path = root.path / glob
            container = next((c for c in containers if c in path.parents), home)
            found.setdefault(path.relative_to(container).parts[0], root.tool)
    return found


def test_every_folder_of_a_listed_tool_has_its_product_name():
    from brainlayer.public_coverage import ANOTHER_TOOL, PUBLIC_TOOLS, public_tool

    folders = folders_on_disk()
    assert {".claude", ".claude-archive", ".codex", ".t3", "Claude", "Codex", "Zed", "opencode", "kiro-cli"} <= set(
        folders
    )
    unnamed = {name for name in folders if public_tool(name) == ANOTHER_TOOL}
    accounts, editors = {".claude-*", ".codex-*"}, {"Code", "Code - Insiders", "VSCodium", "Windsurf"}
    assert unnamed == accounts | editors, "an account's folder is private, and these editors are not on the list"
    assert [public_tool(name) for name in PUBLIC_TOOLS] == list(PUBLIC_TOOLS)
    assert public_tool("editor chats Cursor") == "Cursor" and public_tool("editor chats Code") == ANOTHER_TOOL


@pytest.mark.parametrize(
    ("folder", "name"), [(".claude-archive", "Claude"), ("Library/Application Support/kiro-cli", "Kiro")]
)
def test_a_new_kind_of_file_in_a_known_folder_names_its_product(clean, folder, name):
    path = Path.home() / folder / "sessions/sample.ndjson"
    path.parent.mkdir(parents=True)
    path.write_text('{"role":"user","content":"synthetic"}\n')
    os.utime(path, (NOW.timestamp() - 3600,) * 2)
    assert transcripts(badge(measurement(Path.home())))["gap"] == {"late": False, "files": 1, "tools": [name]}


def test_a_name_that_only_begins_like_a_known_one_is_not_known():
    from brainlayer.public_coverage import ANOTHER_TOOL, public_tool

    names = ["claude-archive-alice", "kiro-cli alice", "my codex", "codex2", "t3 code alice", ".claude-secondary2"]
    assert [public_tool(name) for name in names] == [ANOTHER_TOOL] * len(names)


# 2: an old measurement


@pytest.mark.parametrize("copy_hours", [2, None])
def test_an_old_measurement_states_no_count_anywhere(clean, copy_hours):
    old = {**clean, "uncovered": {"codex": 4}, "measured_at": (NOW - timedelta(hours=120)).isoformat()}
    files = badge(old, copy_hours=copy_hours)
    check = transcripts(files)
    assert check["state"] == RED and check["gap"] == {"late": False, **NOTHING}
    assert check["note"].startswith(UNSURE), check["note"]
    assert "was last measured 120 hours ago" in check["note"]
    assert MISSING not in check["note"] and "codex" not in check["note"].lower()


def test_the_limit_is_the_one_the_judge_has(clean):
    def gap(hours: float) -> dict:
        at = (NOW - timedelta(hours=hours)).isoformat()
        return transcripts(badge({**clean, "uncovered": {"codex": 4}, "measured_at": at}))["gap"]

    limit = session_coverage.MAX_AGE_HOURS
    assert gap(limit - 0.1) == {"late": False, "files": 4, "tools": ["Codex"]}
    assert gap(limit + 0.1) == {"late": False, **NOTHING}
    assert gap(-30) == {"late": False, **NOTHING}, "a date in the future proves nothing"


@pytest.mark.parametrize(("ahead", "proven"), [(0, True), (299, True), (301, False), (1800, False), (3600, False)])
def test_a_date_ahead_is_accepted_for_five_minutes(clean, ahead, proven):
    at = (NOW + timedelta(seconds=ahead)).isoformat()
    document = {**clean, "uncovered": {"codex": 4}, "measured_at": at}
    assert missing_sessions(document, now=NOW) == ({"files": 4, "tools": ["Codex"]} if proven else None)
    result = HealthCheckResult(checked_at=NOW.isoformat(), ok=False, session_coverage=document)
    result.issues.append(HealthIssue(session_coverage.GAP_CODE, "critical", "x"))
    said = "not in the backup: Codex 4" if proven else "session coverage has a date in the future"
    assert classify_issues(result, now=NOW)[2]["transcripts"] == said


@pytest.mark.parametrize("hours", [2, 120])
def test_a_store_nobody_decided_about_keeps_its_note_at_any_age(clean, hours):
    name = "t3 database of the first version"
    pending = {item.name: item.reason for item in session_coverage.PENDING if item.name == name}
    at = (NOW - timedelta(hours=hours)).isoformat()
    files = badge({**clean, "uncovered": {"codex": 4}, "measured_at": at, "decision_pending": pending})
    (note,) = [n for n in files["verdict"]["verdict"]["notes"] if n["code"] == "session_coverage"]
    assert note["message"] == f"not covered, decision pending: {name} ({pending[name]})"
    assert "session_coverage" in [alert["code"] for alert in files["verdict"]["alerts"]["active"]]


def test_a_failed_or_missing_measurement_says_the_same_as_the_card(clean):
    failed = badge(session_coverage.not_measured(PermissionError("/x")))
    first = badge({**clean, "uncovered": {"codex": 4}})
    later = NOW + timedelta(minutes=5)
    held = evaluate(Facts(now=later, transcripts_verified_at=NOW - timedelta(hours=2)), first["state"])
    for check in (transcripts(failed), held.check("transcripts").to_dict()):
        assert check["state"] == RED and check["gap"] == {"late": False, **NOTHING}
        assert check["note"].startswith(UNSURE) and MISSING not in check["note"]


# 3: odd numbers


@pytest.mark.parametrize("number", [1e309, float("nan"), 2**64, 10_000_001, -1, 1.5, True, "4", None, [4]])
def test_a_number_that_is_no_count_leaves_only_this_detail_unconfirmed(clean, number):
    for field in ("uncovered", "overdue"):
        files = badge({**clean, field: {"codex": number, "cursor chats": 2}})
        check = transcripts(files)
        assert check["state"] == RED and check["gap"] == {"late": False, **NOTHING}, field
        assert check["note"].startswith(UNSURE), check["note"]
        assert len(files["verdict"]["verdict"]["checks"]) > 5
    json.loads(json.dumps(files, allow_nan=False))


def test_zero_is_left_out_and_a_missing_key_confirms_nothing(clean):
    files = badge({**clean, "uncovered": {"codex": 0, "cursor chats": 1}})
    assert transcripts(files)["gap"] == {"late": False, "files": 1, "tools": ["Cursor"]}
    assert transcripts(files)["note"] == f"{MISSING}; not in the backup: Cursor 1"
    assert transcripts(badge({**clean, "uncovered": {"codex": 0}}))["gap"] == {"late": False, **NOTHING}
    for key in ("uncovered", "overdue", "stale", "backlog", "measured_at"):
        broken = {k: v for k, v in {**clean, "uncovered": {"codex": 4}}.items() if k != key}
        assert transcripts(badge(broken))["gap"] == {"late": False, **NOTHING}, key


# 4: no verified copy


def test_late_needs_an_age_and_no_copy_is_said_as_what_it_is(clean):
    gone = {**clean, "uncovered": {"codex": 4}}
    never = transcripts(badge(gone, copy_hours=None))
    assert never["state"] == RED and never["age_s"] is None
    assert never["gap"] == {"late": False, "files": 4, "tools": ["Codex"]} and never["cause"] == "no_copy"
    assert transcripts(badge(gone, copy_hours=60))["gap"]["late"] is True
    assert "cause" not in transcripts(badge(gone, copy_hours=60))

    alone = evaluate(Facts(now=NOW, transcripts_verified_at=None)).check("transcripts").to_dict()
    assert alone["state"] == RED and alone["cause"] == "no_copy" and "gap" not in alone
    assert "no verified copy on record" in alone["note"]
    unread = replace(Facts(now=NOW), transcripts_uncovered=True)
    assert "cause" not in evaluate(unread).check("transcripts").to_dict(), "receipts nobody could read prove no absence"
    assert evaluate(Facts(now=NOW, transcripts_verified_at=NOW)).check("transcripts").state == GREEN
