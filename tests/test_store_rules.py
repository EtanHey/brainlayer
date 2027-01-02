"""T3's database and Cursor's state file: the conversations come back, and nothing else is in the archive.

Every store here is invented. T3's tables are the ones in T3 Code's own migrations.
"""

# ruff: noqa: F401, F811  (home and job are imported fixtures)
import gzip
import itertools
import json
import os
import sqlite3
import time
from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from brainlayer import jsonl_backup, session_coverage, session_stores, store_rules
from brainlayer.store_rules import CURSOR_RULES, PLAIN, SCRUBBED, T3_RULES, TOOL_DATA, Needed
from tests.test_backup_nights import night
from tests.test_session_sources import APP_SUPPORT, DAY, archived, home, job, put, rows_of, tool_with_open_store

T3 = ".t3/userdata/statev2.sqlite"
CURSOR = f"{APP_SUPPORT}/Cursor/User/globalStorage/state.vscdb"
T3_MEMBER, CURSOR_MEMBER = "source-31/statev2.sqlite", "source-33/state.vscdb"
SCHEMA = (Path(__file__).parent / "fixtures/session_stores/t3_statev2_schema.sql").read_text()
V2 = "orchestration_v2_projection_"
CURSOR_SCHEMA = """
CREATE TABLE ItemTable (key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB);
CREATE TABLE cursorDiskKV (key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB);
CREATE TABLE composerHeaders (composerId TEXT PRIMARY KEY, workspaceId TEXT, value TEXT);
"""


@pytest.fixture(autouse=True)
def next_date(monkeypatch):
    dates = (f"2030-01-{day:02}" for day in itertools.count(1))
    monkeypatch.setattr(jsonl_backup, "_today", lambda: next(dates))


# --- Invented conversations, written by hand: a field that is missing in the rules is missing in the copy ---

CONTEXT = {
    "version": 1,
    "guest": {"name": "Ann", "text": "I hear it too"},
    "records": [
        {"kind": "terminal", "contextId": "c1", "terminalLabel": "zsh", "lineStart": 1, "text": "$ boil\n100 C"},
        {"kind": "element", "selector": "#kettle", "htmlPreview": "<b>hot</b>", "source": {"fileName": "k.tsx"}},
        {"kind": "comment", "filePath": "k.py", "comment": "Too hot", "diff": "-cold\n+hot"},
    ],
}
ITEM = {"threadId": "t1", "runId": "r1", "nodeId": "n1", "ordinal": 1, "status": "completed", "title": "A step"}
ITEMS = [
    {
        "type": "user_message",
        "messageId": "m1",
        "text": "Why does the kettle whistle? \U0001fad6 \u05e9\u05dc\u05d5\u05dd",
        "inputIntent": "new_turn",
        "context": CONTEXT,
        "attachments": [{"type": "image", "id": "a1", "name": "kettle.png", "mimeType": "image/png", "sizeBytes": 9}],
    },
    {"type": "assistant_message", "messageId": "m2", "text": "Steam meets a small hole.", "phase": "final"},
    {"type": "reasoning", "text": "Think about steam."},
    {"type": "notification", "outcome": "done", "summary": "The test ran", "detail": "12 passed"},
    {"type": "proposed_plan", "planId": "p1", "markdown": "# Plan\n1. Boil"},
    {"type": "todo_list", "planId": "p1", "steps": [{"id": "s1", "text": "Boil", "status": "pending"}]},
    {
        "type": "user_input_request",
        "requestId": "q1",
        "questions": [{"id": "drink", "question": "Tea or coffee?", "options": [{"label": "Tea"}]}],
        "questionAnswer": {"requestId": "q1", "answers": {"drink": ["Tea"]}},
    },
    {"type": "approval_request", "requestId": "q2", "requestKind": "command", "prompt": "boil", "reason": "water"},
    {
        "type": "file_change",
        "fileName": "kettle.py",
        "additions": 1,
        "deletions": 2,
        "diffStr": "-cold\n+hot",
        "changes": [{"operation": "edit", "path": "kettle.py"}],
    },
    {"type": "command_execution", "input": "boil --now", "output": "whistle", "exitCode": 0},
    {"type": "file_search", "pattern": "steam", "results": [{"fileName": "k.py", "line": 3, "preview": "steam = 1"}]},
    {"type": "web_search", "patterns": ["kettle"], "results": [{"title": "Kettles", "url": "https://example.org"}]},
    {"type": "dynamic_tool", "toolName": "thermometer", "input": {"query": "spout"}, "output": [{"text": "100 C"}]},
    {"type": "subagent", "subagentId": "s1", "prompt": "Measure it", "result": "It is hot", "childThreadId": "t2"},
    {"type": "run_interrupt_request", "message": "Stop"},
    {"type": "run_interrupt_result", "message": "Stopped"},
    {"type": "system_notice", "message": "A new model answers", "level": "info"},
    {"type": "error", "failure": {"class": "provider", "message": "No water", "code": "E1"}},
    {"type": "compaction", "driver": "codex", "summary": "They spoke about steam."},
    {"type": "handoff", "contextHandoffId": "h1", "strategy": "summary", "summary": "Steam so far"},
    {"type": "fork", "source": {"type": "run", "threadId": "t1", "runId": "r1"}, "targetThreadId": "t2"},
    {"type": "thread_created", "targetThreadId": "t2", "targetModel": "a-model"},
]
CONVERSATION = {
    f"{V2}threads": [{"id": "t1", "projectId": "p1", "title": "Kettles", "modelSelection": {"model": "a-model"}}],
    f"{V2}messages": [
        {"id": "m1", "threadId": "t1", "role": "user", "text": ITEMS[0]["text"], "context": ITEMS[0]["context"]},
        {"id": "m2", "threadId": "t1", "role": "assistant", "text": ITEMS[1]["text"]},
    ],
    f"{V2}turn_items": [{"id": f"i{number}", **ITEM, **item} for number, item in enumerate(ITEMS)],
    f"{V2}plans": [
        {"id": "p1", "threadId": "t1", "kind": "proposed_plan", "markdown": "# Plan\n1. Boil"},
        {"id": "p2", "kind": "todo_list", "explanation": "Water first", "steps": [{"id": "s1", "text": "Boil"}]},
    ],
    f"{V2}runs": [
        {
            "id": "r1",
            "threadId": "t1",
            "output": {"submittedAt": "now", "value": {"summary": "It is hot", "passed": True}},
        }
    ],
    f"{V2}subagents": [
        {
            "id": "s1",
            "threadId": "t1",
            "prompt": "Measure it",
            "result": "It is hot",
            "workflow": {"name": "tea", "agents": [{"index": 0, "prompt": "Pour", "result": "Poured"}]},
        }
    ],
    f"{V2}context_handoffs": [
        {
            "id": "h1",
            "summaryText": "Steam so far",
            "history": {"coverage": "full", "messages": [{"role": "user", "text": "Why?"}]},
        }
    ],
    "projection_projects": [None],
    "projection_threads": [None],
    "projection_thread_messages": [[{"type": "image", "id": "a0", "name": "first.png"}]],
}
BUBBLE = {
    "_v": 3,
    "type": 1,
    "bubbleId": "b1",
    "text": "Why does the kettle whistle?",
    "thinking": {"text": "Steam."},
    "codeBlocks": [{"content": "boil()", "languageId": "python"}],
    "toolFormerData": {"name": "run", "params": '{"command":"boil"}', "result": '{"output":"whistle"}'},
}
CURSOR_CONVERSATION = {
    "composerData:c1": {"composerId": "c1", "name": "Kettles", "fullConversationHeadersOnly": [{"bubbleId": "b1"}]},
    # An older version, with its messages inside.
    "composerData:c0": {"composerId": "c0", "conversation": [BUBBLE], "conversationMap": {"b1": BUBBLE}},
    "composerConvHeaders:c1": [{"bubbleId": "b1", "type": 1}],
    "bubbleId:c1:b1": BUBBLE,
}


def columns_of(connection: sqlite3.Connection, table: str) -> list[tuple[str, str]]:
    """Name and type. The type of a row number, which takes no text, is "row number"."""
    return [
        (name, "row number" if key and declared == "INTEGER" else declared)
        for _, name, declared, _, _, key in connection.execute(f"PRAGMA table_info({table})")
    ]


def insert(connection: sqlite3.Connection, table: str, values: Mapping[str, object]) -> None:
    connection.execute(
        f"INSERT INTO {table} ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})", [*values.values()]
    )


def make_t3(path: Path) -> Path:
    """A T3 database with one invented conversation, every column of its rows filled."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(SCHEMA)
        for table, payloads in CONVERSATION.items():
            for number, payload in enumerate(payloads):
                row = {
                    name: number + 1 if "INT" in declared else f"{name} {number}"
                    for name, declared in columns_of(connection, table)
                }
                if kind := T3_RULES.tables[table].kind_column:
                    row[kind] = payload[kind]
                if table == "projection_thread_messages":
                    row |= {"text": "The first version's words", "context_json": json.dumps(CONTEXT)}
                for name in T3_RULES.tables[table].json_columns:
                    if name != "context_json":
                        row[name] = json.dumps(payload, ensure_ascii=False)
                insert(connection, table, row)
        connection.commit()
    return path


def make_cursor(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(CURSOR_SCHEMA)
        for key, value in CURSOR_CONVERSATION.items():
            insert(connection, "cursorDiskKV", {"key": key, "value": json.dumps(value).encode()})
        connection.commit()
    return path


def conversation_rows(store: Path, rules: store_rules.StoreRules) -> dict[str, list[tuple]]:
    """Every row of every conversation table: its named columns, and its JSON read."""
    found = {}
    with closing(sqlite3.connect(store)) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        there = set(session_stores._ordinary_tables(connection, "main"))
        for table, rule in rules.tables.items():
            if table not in there and not rules.needs(table):
                continue
            columns = sorted(rule.columns | set(rule.json_columns))
            found[table] = [
                tuple(json.loads(value) if name in rule.json_columns else value for name, value in zip(columns, row))
                for row in connection.execute(f"SELECT {', '.join(columns)} FROM {table} ORDER BY rowid")
            ]
    return found


def restored(member: bytes, folder: Path) -> Path:
    """What a person does: unpack the archive into an empty folder and open the file."""
    folder.mkdir()
    path = folder / "restored.sqlite"
    path.write_bytes(member)
    return path


def copied(store: Path, scratch: Path, rules: store_rules.StoreRules | None, **options):
    scratch.mkdir(exist_ok=True)
    with session_stores.clean_copy(store, scratch, rules=rules, **options) as copy:
        return copy, copy.path.read_bytes()


STORES = pytest.mark.parametrize(
    "relative, make, rules, member",
    [(T3, make_t3, T3_RULES, T3_MEMBER), (CURSOR, make_cursor, CURSOR_RULES, CURSOR_MEMBER)],
    ids=["t3", "cursor"],
)


@STORES
def test_every_conversation_row_comes_back_from_the_archive(home, job, tmp_path, relative, make, rules, member):
    live = make(home / relative)
    before = live.read_bytes()

    assert jsonl_backup.main() == 0

    assert live.read_bytes() == before
    back = restored(job.stored()[member], tmp_path / "empty")
    rows = conversation_rows(live, rules)
    assert all(rows.values()), "the invented store has rows in every conversation table"
    assert conversation_rows(back, rules) == rows


@pytest.mark.parametrize("table", CONVERSATION)
def test_the_comparison_fails_when_a_table_a_column_or_a_kind_of_row_is_lost(tmp_path, table):
    """The failing case of the test above, for each T3 table."""
    live = make_t3(tmp_path / "live.sqlite")
    rows = conversation_rows(live, T3_RULES)
    rule = T3_RULES.tables[table]

    def comes_back(rules, name: str) -> bool:
        back = restored(copied(live, tmp_path / "scratch", rules)[1], tmp_path / name)
        try:
            return conversation_rows(back, T3_RULES) == rows
        except sqlite3.OperationalError:  # No such table, or no such column.
            return False

    def with_rule(changed) -> store_rules.StoreRules:
        return replace(T3_RULES, tables={**T3_RULES.tables, table: changed})

    assert comes_back(T3_RULES, "all")
    without = {name: rule_ for name, rule_ in T3_RULES.tables.items() if name != table}
    assert not comes_back(replace(T3_RULES, tables=without), "no-table")
    assert not comes_back(with_rule(replace(rule, columns=rule.columns - {min(rule.columns)})), "no-column")
    if rule.kind_column:
        for kind, fields in rule.json_columns["payload_json"].items():
            kinds = {name: kept for name, kept in rule.json_columns["payload_json"].items() if name != kind}
            assert not comes_back(with_rule(replace(rule, json_columns={"payload_json": kinds})), f"no-{kind}")


@pytest.mark.parametrize("kind", ["composerData", "composerConvHeaders", "bubbleId"])
def test_the_comparison_fails_when_a_cursor_kind_or_field_is_lost(tmp_path, kind):
    """The failing case for Cursor: each kind of key, and each field the invented chat has in it."""
    live = make_cursor(tmp_path / "live.vscdb")
    rows = conversation_rows(live, CURSOR_RULES)
    rule = CURSOR_RULES.tables["cursorDiskKV"]
    # Nothing has to be there: a chat that has a field and whose rule does not is the case here.
    kinds = {
        kind: replace(
            fields,
            one_of=(),
            rule={
                name: replace(kept, may_be_missing=True) if isinstance(kept, Needed) else kept
                for name, kept in fields.rule.items()
            },
        )
        for kind, fields in rule.json_columns["value"].items()
    }

    def comes_back(kinds, name: str) -> bool:
        rules = replace(CURSOR_RULES, tables={"cursorDiskKV": replace(rule, json_columns={"value": kinds})})
        back = restored(copied(live, tmp_path / "scratch", rules)[1], tmp_path / name)
        return conversation_rows(back, CURSOR_RULES) == rows

    assert comes_back(kinds, "all")
    assert not comes_back({name: fields for name, fields in kinds.items() if name != kind}, "no-kind")
    values = [value for key, value in CURSOR_CONVERSATION.items() if key.startswith(f"{kind}:")]
    used = {name for value in values for entry in (value if isinstance(value, list) else [value]) for name in entry}
    assert len(used) >= 2
    for field in used:
        fields = replace(kinds[kind], rule={name: kept for name, kept in kinds[kind].rule.items() if name != field})
        assert not comes_back({**kinds, kind: fields}, f"no-{field}"), field


# --- Sign-ins planted everywhere ---


class Planter:
    """Hands out made-up sign-ins and remembers where each one went."""

    def __init__(self):
        self.places: dict[str, str] = {}

    def __call__(self, place: str) -> str:
        secret = f"planted-sign-in-{len(self.places):05}-x"
        self.places[secret] = place
        return secret

    def found_in(self, *contents: bytes) -> list[str]:
        return [place for secret, place in self.places.items() if any(secret.encode() in c for c in contents)]


def filled(rule, plant: Planter, place: str, *, known_only=False):
    """A value with every field of a rule, and at every level the sign-ins that do not belong there."""
    if isinstance(rule, Needed):
        value = filled(rule.rule, plant, place, known_only=known_only)
        return [value] if list in (rule.shape if isinstance(rule.shape, tuple) else (rule.shape,)) else value
    if rule is PLAIN:
        return "words"
    if rule is store_rules._GONE:
        return plant(place)
    if not isinstance(rule, Mapping):
        value = {
            "output": f"words\nAuthorization: Bearer {plant(f'{place} in a header')}",
            "headers": {"cookie": plant(f"{place}.headers")},
            "aFieldOfTomorrow": [plant(f"{place}.aFieldOfTomorrow")],
        }
        return json.dumps(value) if rule is TOOL_DATA else value
    value = {name: filled(kept, plant, f"{place}.{name}", known_only=known_only) for name, kept in rule.items()}
    if known_only or "*" in rule:
        return value  # Any name is the id of a question or a message here.
    for name in ("accessToken", "secret", "aFieldOfTomorrow", "blobEncryptionKey"):
        value[name] = plant(f"{place}.{name}")
    value["guestShare"] = {"nested": [{"token": plant(f"{place}.guestShare")}]}
    # An object where the rule knows a plain word.
    if plain := [name for name, kept in rule.items() if kept is PLAIN and name != "*"]:
        value[plain[-1]] = {"token": plant(f"{place}.{plain[-1]} as an object")}
    return value


@STORES
def test_all_deliberately_omitted_fields_are_quiet(tmp_path, relative, make, rules, member):
    source = make(tmp_path / relative)
    plant = Planter()
    with closing(sqlite3.connect(source)) as db:
        for table, rule in rules.tables.items():
            for column, kinds in rule.json_columns.items():
                for kind, fields in kinds.items():
                    value = json.dumps(filled(fields, plant, table, known_only=True))
                    if rule.kind_column:
                        suffix = ":%" if rule.kind_ends_at else ""
                        db.execute(
                            f"UPDATE {table} SET {column} = ? WHERE {rule.kind_column} LIKE ?", (value, kind + suffix)
                        )
                    else:
                        db.execute(f"UPDATE {table} SET {column} = ?", (value,))
        db.commit()
    result, content = copied(source, tmp_path / "work", rules)
    assert not result.new_names
    assert not plant.found_in(content)


def plant_t3(path: Path, plant: Planter) -> Path:
    """The real tables, each with a row that has a sign-in in every place that is not a conversation's."""
    make_t3(path)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA ignore_check_constraints=ON")
        connection.execute("CREATE TABLE a_table_of_tomorrow (words TEXT, token TEXT)")
        connection.execute(f"ALTER TABLE {V2}messages ADD COLUMN a_column_of_tomorrow TEXT")
        tables = [name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for table in tables:
            if "_search" in table:
                continue
            rule = T3_RULES.tables.get(table)
            kinds = [""]
            if rule and rule.kind_column:
                kinds = [*rule.kinds, "a_kind_of_tomorrow"]
                if table == f"{V2}turn_items":
                    kinds += ["secret_request", "link_request"]
            for kind in kinds:
                row = {}
                for name, declared in columns_of(connection, table):
                    place = f"{table}.{name} {kind}".strip()
                    if rule and name == rule.kind_column:
                        row[name] = kind
                    elif rule and name in rule.json_columns:
                        if (fields := rule.json_columns[name].get(kind)) is None:
                            row[name] = plant(place)
                        else:
                            row[name] = json.dumps(filled(fields, plant, place))
                    elif rule and name in rule.columns:
                        row[name] = 900 + len(plant.places) if "INT" in declared else f"word {len(plant.places)}"
                    elif declared == "row number":
                        row[name] = 900
                    else:
                        row[name] = plant(place)
                insert(connection, table, row)
        for table in ("orchestration_v2_message_search", "orchestration_v2_message_cjk_search"):
            connection.execute(f"INSERT INTO {table}(rowid, text) VALUES (1, ?)", (plant(table),))
        # A webhook's address that was deleted: SQLite leaves its bytes in the file.
        connection.execute("CREATE TABLE padding (words TEXT)")
        connection.execute("INSERT INTO padding VALUES (?)", (plant("a deleted row"),))
        connection.commit()
        connection.execute("PRAGMA secure_delete = OFF").close()  # Ubuntu's SQLite wipes deleted rows by default.
        connection.execute("DELETE FROM padding")
        connection.commit()
    return path


def plant_cursor(path: Path, plant: Planter) -> Path:
    make_cursor(path)
    with closing(sqlite3.connect(path)) as connection:
        for key in (
            "cursorAuth/accessToken",
            "cursorAuth/refreshToken",
            "cursorAuth/cachedEmail",
            "secret://x",
            "plain",
        ):
            insert(connection, "ItemTable", {"key": key, "value": plant(f"ItemTable {key}")})
        insert(
            connection,
            "composerHeaders",
            dict.fromkeys(("composerId", "workspaceId", "value"), plant("composerHeaders")),
        )
        kinds = CURSOR_RULES.tables["cursorDiskKV"].json_columns["value"]
        for kind, fields in kinds.items():
            value = json.dumps(filled(fields, plant, kind))
            insert(connection, "cursorDiskKV", {"key": f"{kind}:planted", "value": value.encode()})
        left_out = [name.split(": ")[1] for name in CURSOR_RULES.left_out if ": " in name]
        for kind in [*left_out, "kindOfTomorrow"]:
            insert(connection, "cursorDiskKV", {"key": f"{kind}:{plant(kind)}", "value": plant(kind)})
        insert(connection, "cursorDiskKV", {"key": plant("a key without a kind"), "value": plant("its value")})
        insert(connection, "cursorDiskKV", {"key": plant("a sign-in as the kind") + ":x", "value": b"1"})
        insert(connection, "cursorDiskKV", {"key": "bubbleId:empty", "value": None})
        connection.commit()
    return path


PLANTED = pytest.mark.parametrize(
    "relative, make, rules, member",
    [(T3, plant_t3, T3_RULES, T3_MEMBER), (CURSOR, plant_cursor, CURSOR_RULES, CURSOR_MEMBER)],
    ids=["t3", "cursor"],
)


@PLANTED
def test_no_planted_sign_in_is_in_anything_that_leaves_the_mac(
    home, job, tmp_path, monkeypatch, relative, make, rules, member
):
    monkeypatch.setenv("BRAINLAYER_JSONL_FOREVER", "1")  # The second way a file goes to Drive.
    plant = Planter()
    live = make(home / relative, plant)
    in_live_file = plant.found_in(live.read_bytes())
    assert len(in_live_file) > 50
    if relative == T3:
        assert "a deleted row" in in_live_file
        tables = {place.partition(".")[0] for place in in_live_file}
        # Every table of T3, but for the migration table, which T3's library makes, and one of bare numbers.
        assert (set(T3_RULES.tables) | T3_RULES.left_out) - tables == {
            "effect_sql_migrations",
            "orchestration_v2_turn_item_positions",
            *(name for name in T3_RULES.left_out if ": " in name),
        }

    assert jsonl_backup.main() == 0

    sent = [path.read_bytes() for path in job.kept.values()]
    unpacked = [gzip.decompress(content) for content in sent if content[:2] == b"\x1f\x8b"]
    assert len(sent) == 2 and len(unpacked) == 1
    assert b"SQLite format 3" in unpacked[0]
    assert plant.found_in(*sent, *unpacked, job.stored()[member]) == []
    # What the job writes down about it, for the log and the health check.
    written = [path.read_bytes() for folder in (job.state.parent, job.log.parent) for path in folder.iterdir()]
    assert plant.found_in(*written) == []
    # The conversations beside them are there.
    kept = conversation_rows(
        restored(job.stored()[member], tmp_path / "empty"),
        replace(rules, tables={name: replace(rule, json_columns={}) for name, rule in rules.tables.items()}),
    )
    assert all(kept.values())


@PLANTED
def test_the_search_finds_them_in_a_copy_made_by_looking_for_sign_ins(
    tmp_path, monkeypatch, relative, make, rules, member
):
    """The failing case of the test above: the copy the other tools' stores get, and one that keeps all fields."""
    plant = Planter()
    live = make(tmp_path / "live.sqlite", plant)

    assert len(plant.found_in(copied(live, tmp_path / "scratch", None)[1])) > 50

    monkeypatch.setattr(store_rules._Judge, "kept", lambda self, value, rule: value)
    assert plant.found_in(copied(live, tmp_path / "scratch", rules)[1])


def test_what_nobody_knows_is_counted_and_named_but_never_by_its_value(home, job):
    plant = Planter()
    plant_t3(home / T3, plant)
    plant_cursor(home / CURSOR, plant)

    jsonl_backup.main()

    document = job.coverage()
    assert document["new_in_stores"] == {
        "t3 database": [
            "a_table_of_tomorrow",
            f"{V2}context_handoffs: 5 unknown JSON fields",
            f"{V2}messages.a_column_of_tomorrow",
            f"{V2}messages: 5 unknown JSON fields",
            f"{V2}plans: 5 unknown JSON fields",
            f"{V2}plans: a_kind_of_tomorrow",
            f"{V2}runs: 5 unknown JSON fields",
            f"{V2}subagents: 5 unknown JSON fields",
            f"{V2}threads: 5 unknown JSON fields",
            f"{V2}turn_items: 5 unknown JSON fields",
            f"{V2}turn_items: a_kind_of_tomorrow",
            "projection_thread_messages: 5 unknown JSON fields",
        ],
        "cursor app database": [
            "cursorDiskKV: (no plain name)",
            "cursorDiskKV: 5 unknown JSON fields",
            "cursorDiskKV: kindOfTomorrow",
        ],
    }
    left = document["not_copied"]
    assert left["t3 database"]["auth_sessions"] == left["t3 database"]["scheduled_tasks"] == 1
    assert left["t3 database"][f"{V2}turn_items: secret_request"] == 1
    assert left["cursor app database"]["ItemTable"] == 5
    assert left["cursor app database"]["cursorDiskKV: (no kind)"] == 1
    assert left["cursor app database"]["cursorDiskKV: bubbleId without content"] == 1
    assert left["cursor app database"]["cursorDiskKV: bubbleId values taken out"] > 10
    _, notes = session_coverage.judge(document, now=session_coverage.datetime.now(session_coverage.UTC))
    assert any("a_table_of_tomorrow" in note for note in notes)
    assert any("cursor app database" in note and "cursorDiskKV: 5 unknown JSON fields" in note for note in notes)
    assert any("ItemTable 5" in line for line in session_coverage.coverage_lines(document))


def test_a_t3_store_from_before_2_january_keeps_its_table_of_positions(tmp_path):
    """T3 removed the table (migration 194). Both shapes are copied, and the steps have the order themselves."""
    live, positions = make_t3(tmp_path / "live.sqlite"), "orchestration_v2_turn_item_positions"
    now = conversation_rows(restored(copied(live, tmp_path / "scratch", T3_RULES)[1], tmp_path / "now"), T3_RULES)
    assert positions not in now and "ordinal" in T3_RULES.tables[f"{V2}turn_items"].columns
    with closing(sqlite3.connect(live)) as connection:
        connection.execute(f"CREATE TABLE {positions} (thread_id TEXT, turn_item_id TEXT, ordinal INTEGER)")
        connection.execute(f"INSERT INTO {positions} VALUES ('t', 'i', 1000001)")
        connection.commit()
    before = restored(copied(live, tmp_path / "scratch", T3_RULES)[1], tmp_path / "before")
    assert conversation_rows(before, T3_RULES) == {**now, positions: [(1000001, "t", "i")]}


def test_only_the_table_of_positions_can_be_gone():
    assert [name for name in T3_RULES.tables if not T3_RULES.needs(name)] == ["orchestration_v2_turn_item_positions"]
    assert all(CURSOR_RULES.needs(name) for name in CURSOR_RULES.tables)


def test_every_table_of_the_t3_source_is_known(tmp_path):
    copy, _ = copied(make_t3(tmp_path / "live.sqlite"), tmp_path / "scratch", T3_RULES)
    assert copy.new_names == ()
    with closing(sqlite3.connect(tmp_path / "live.sqlite")) as connection:
        tables = set(session_stores._ordinary_tables(connection, "main"))
    assert tables <= set(T3_RULES.tables) | T3_RULES.left_out
    assert not set(T3_RULES.tables) & T3_RULES.left_out


# --- The live file, the disk, a changed app ---


def test_rows_still_in_the_write_ahead_file_are_copied_and_the_live_files_stay_as_they_are(home, job, tmp_path):
    live = make_t3(home / T3)
    with tool_with_open_store(live) as execute:
        execute(f"UPDATE {V2}plans SET status = 'only in the write-ahead file'")
        beside = {path.name: path.read_bytes() for path in live.parent.iterdir()}
        assert f"{live.name}-wal" in beside
        assert jsonl_backup.main() == 0
        assert {path.name: path.read_bytes() for path in live.parent.iterdir()} == beside

    rows = conversation_rows(restored(job.stored()[T3_MEMBER], tmp_path / "empty"), T3_RULES)
    assert "only in the write-ahead file" in rows[f"{V2}plans"][0]


@pytest.mark.parametrize(
    "change",
    [f"ALTER TABLE {V2}messages RENAME TO messages_v3", f"ALTER TABLE {V2}messages RENAME COLUMN payload_json TO body"],
)
def test_a_t3_that_moved_its_conversations_is_left_out_and_red_and_costs_no_other_file(home, job, change):
    with closing(sqlite3.connect(make_t3(home / T3))) as connection:
        connection.execute(change)
        connection.commit()
    put(home, ".claude/projects/repo/s.jsonl")

    assert jsonl_backup.main() == 0

    assert list(job.stored()) == ["source-0/repo/s.jsonl"]
    problems, _ = session_coverage.judge(job.coverage(), now=session_coverage.datetime.now(session_coverage.UTC))
    assert problems == ["could not be checked: t3 database 1"]


def test_the_copy_stops_where_its_room_ends(tmp_path):
    live = make_t3(tmp_path / "live.sqlite")
    with pytest.raises(session_stores.LeftOut, match=session_stores.NO_ROOM):
        copied(live, tmp_path / "scratch", T3_RULES, room=lambda: 32 * 1024)
    assert list((tmp_path / "scratch").iterdir()) == []


def test_the_time_limit_inside_a_row_stops_the_job_and_is_no_damage(tmp_path, monkeypatch):
    def limit(*_):
        raise session_stores.BackupTimeoutError("time")

    monkeypatch.setattr(store_rules._Judge, "kept", limit)
    with pytest.raises(session_stores.BackupTimeoutError):
        copied(make_t3(tmp_path / "live.sqlite"), tmp_path / "scratch", T3_RULES)


# --- When it counts as backed up, and the order of the first nights ---


def test_neither_store_counts_as_backed_up_before_a_run_has_sent_it(home, job):
    make_t3(home / T3)
    make_cursor(home / CURSOR)
    tools = ("t3 database", "cursor app database")

    before = session_coverage.measure({"files": {}, "drive_listing": {}, "drive_archives": {}}, home=home)
    assert [before["tools"][tool] for tool in tools] == [{"on_disk": 1, "in_backup": 0}] * 2

    job.fail_on = ".tar.gz"
    jsonl_backup.main()
    assert [job.coverage()["tools"][tool]["in_backup"] for tool in tools] == [0, 0]

    job.fail_on = None
    assert jsonl_backup.main() == 0
    assert [job.coverage()["tools"][tool]["in_backup"] for tool in tools] == [1, 1]


def test_attachments_go_up_as_they_are_in_parts_and_before_a_large_t3_store(home, job, monkeypatch):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, "300")
    pictures = {
        f"source-32/{name}": put(home, f".t3/userdata/attachments/{name}", name.encode() * 20, age=(9 + number) * DAY)
        for number, name in enumerate(("a.png", "b.jpg", "c.html", "sub/d.pdf"))
    }
    live = make_t3(home / T3)
    os.utime(live, (time.time() - 3 * DAY,) * 2)

    jsonl_backup.main()

    order = [set(archived(path)) for path in job.archives()]
    assert T3_MEMBER not in set().union(*order[:-1]) and order[-1] == {T3_MEMBER}
    assert {name: content for name, content in job.stored().items() if name in pictures} == {
        name: path.read_bytes() for name, path in pictures.items()
    }


# --- T3's database once a week, by a moved clock ---


@pytest.fixture
def week(home, job, night, monkeypatch):
    """T3 is used every day. ``day(n)`` runs that night's job and says what it sent, and what the check says."""
    live = make_t3(home / T3)

    def day(number: int) -> tuple[set[str], list[str], list[str]]:
        def use_t3(_statement: str) -> None:
            with closing(sqlite3.connect(live)) as connection:
                connection.execute(f"UPDATE {V2}plans SET status = 'day {number}'")
                connection.commit()
            os.utime(live, (jsonl_backup.time.time(),) * 2)

        before = set(job.kept)
        _, red = night(number + 1, use_t3)
        now = session_coverage.datetime.fromtimestamp(jsonl_backup.time.time(), session_coverage.UTC)
        _, notes = session_coverage.judge(job.coverage(), now=now)
        sent = {member for name in set(job.kept) - before for member in archived(job.kept[name])}
        return sent, red, [note for note in notes if note.startswith("weekly")]

    return day


SIZES = pytest.mark.parametrize("part_bytes", ["1000000000", "1000"], ids=["in the nightly archive", "in its own part"])


@SIZES
def test_five_verified_weekly_copies_get_one_owner_note(job, week, monkeypatch, part_bytes):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, part_bytes)

    def notes():
        now = session_coverage.datetime.fromtimestamp(jsonl_backup.time.time(), session_coverage.UTC)
        return [line for line in session_coverage.judge(job.coverage(), now=now)[1] if "owner's yes" in line]

    for day in (0, 7, 14, 21):
        assert week(day)[0] == {T3_MEMBER}
        assert not notes()
    assert week(28)[0] == {T3_MEMBER}
    size = sum(len(archived(path)[T3_MEMBER]) for path in job.kept.values())
    assert notes() == [
        f"T3 has 5 weekly copies ({size} bytes before compression). An old one goes only with the owner's yes."
    ]
    del job.md5["id-1"]
    week(29)
    assert not notes()


def test_opt_in_cleanup_keeps_chat_archives_and_unknown_contents(home, job, week, monkeypatch):
    week(0)
    monkeypatch.setenv("BRAINLAYER_JSONL_BACKUP_RETENTION", "1")
    monkeypatch.setattr(jsonl_backup, "JSONL_RETENTION", replace(jsonl_backup.JSONL_RETENTION, keep_latest=1))
    put(home, ".grok/sessions/plain.jsonl")
    removed = []

    class Drive:
        def files(self):
            return self

        def list(self, **kwargs):
            return self

        def execute(self):
            files = [{"id": f"id-{i}", "name": name} for i, name in enumerate(job.names, 1)]
            return {"files": [*files, {"id": "unknown", "name": "claude-jsonl-2026-01-01.tar.gz"}]}

        def update(self, fileId, **kwargs):
            removed.append(fileId)
            return self

    monkeypatch.setattr(jsonl_backup.backup_daily, "build_drive_service", Drive)
    week(1)
    assert removed == []
    week(7)
    assert removed == ["id-2"]


@SIZES
def test_t3_goes_up_on_day_7_and_not_on_days_1_to_6(home, job, week, monkeypatch, tmp_path, part_bytes):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, part_bytes)
    assert week(0) == ({T3_MEMBER}, [], [])
    for number in range(1, 7):
        assert week(number) == (set(), [], []), f"day {number}"
        assert job.coverage()["tools"]["t3 database"] == {"on_disk": 1, "in_backup": 1}
    assert week(7) == ({T3_MEMBER}, [], [])
    rows = conversation_rows(restored(job.stored()[T3_MEMBER], tmp_path / "empty"), T3_RULES)
    assert "day 7" in rows[f"{V2}plans"][0]
    for number in range(8, 14):
        assert week(number) == (set(), [], []), f"day {number}"
    assert week(14) == ({T3_MEMBER}, [], [])


@SIZES
def test_a_failed_day_7_is_named_and_tries_again_on_day_8_and_the_week_starts_there(
    home, job, week, monkeypatch, part_bytes
):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, part_bytes)
    week(0)
    sent_on = job.coverage()["weekly"]["t3 database"]["sent_at"][:10]
    job.fail_on = "claude-jsonl-"
    sent, red, notes = week(7)
    # Both nightly and backlog archives wait on disk with the real clock's file time, a week back.
    red.remove("finished archives not sent yet: 1")
    assert (sent, red) == (set(), [])
    assert notes == [f"weekly copy did not go up, the next run tries again: t3 database, last sent {sent_on}"]
    job.fail_on = None
    assert week(8) == ({T3_MEMBER}, [], [])
    assert [week(number)[0] for number in range(9, 15)] == [set()] * 6
    assert week(15)[0] == {T3_MEMBER}


def test_a_store_that_cannot_be_copied_is_named_and_red_only_when_it_is_really_late(home, job, week, monkeypatch):
    week(0)
    sent_on = job.coverage()["weekly"]["t3 database"]["sent_at"][:10]
    copy_once = session_stores._copy_once
    monkeypatch.setattr(session_stores, "_WAITS", (0.0,))
    monkeypatch.setattr(session_stores, "_copy_once", lambda *_: False)
    for number in (7, 8):
        sent, red, notes = week(number)
        assert (sent, red, len(notes)) == (set(), [], 1)
        assert job.coverage()["left_for_later"] == {session_stores.CHANGING: {"t3 database": 1}}
        assert job.coverage()["tools"]["t3 database"]["in_backup"] == 1
    assert week(9)[1:] == ([f"weekly copy is due: t3 database, last sent {sent_on}"], [])
    assert job.coverage()["tools"]["t3 database"]["in_backup"] == 0
    monkeypatch.setattr(session_stores, "_copy_once", copy_once)
    assert week(10) == ({T3_MEMBER}, [], [])


def test_a_mac_that_was_off_catches_up_on_its_first_night(week):
    week(0)
    assert week(12) == ({T3_MEMBER}, [], [])
    assert week(18)[0] == set()
    assert week(19)[0] == {T3_MEMBER}


def test_a_run_by_hand_can_ask_for_t3_before_its_week_is_over(week, monkeypatch):
    week(0)
    monkeypatch.setenv(jsonl_backup.WEEKLY_NOW_ENV, "1")
    assert week(3)[0] == {T3_MEMBER}
    monkeypatch.delenv(jsonl_backup.WEEKLY_NOW_ENV)
    assert week(9)[0] == set(), "the week starts at the last good upload"
    assert week(10)[0] == {T3_MEMBER}


def test_a_copy_that_is_gone_from_drive_is_replaced_the_night_after_it_was_missed(job, week):
    week(0)
    job.md5.clear()
    week(2)
    assert week(3)[0] == {T3_MEMBER}
    assert week(4)[0] == set()


def test_a_new_attachment_and_a_changed_cursor_store_do_not_wait_for_the_week(home, week):
    cursor = make_cursor(home / CURSOR)
    first = {T3_MEMBER, CURSOR_MEMBER}
    assert week(0)[0] == first
    put(home, ".t3/userdata/attachments/new.png", b"new")
    assert week(1)[0] == {"source-32/new.png"}
    with closing(sqlite3.connect(cursor)) as connection:
        connection.execute("DELETE FROM ItemTable")
        insert(connection, "cursorDiskKV", {"key": "bubbleId:c1:b2", "value": json.dumps(BUBBLE).encode()})
        connection.commit()
    assert week(2)[0] == {CURSOR_MEMBER}
    assert week(3)[0] == set()
