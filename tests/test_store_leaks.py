"""What the review of the T3 and Cursor copies found: each way out, each silent loss, repeated on invented stores."""

# ruff: noqa: F401, F811  (home, job, night and week are imported fixtures)
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import backup_sources, disk_space, jsonl_backup, session_coverage, session_stores, store_rules
from tests.test_backup_nights import night
from tests.test_session_sources import DAY, GIB, HOUR, archived, home, job, put
from tests.test_store_rules import (
    CURSOR,
    CURSOR_MEMBER,
    T3,
    T3_MEMBER,
    T3_RULES,
    V2,
    conversation_rows,
    copied,
    insert,
    make_cursor,
    make_t3,
    next_date,
    restored,
    week,
)
from tests.test_store_rules import CURSOR_RULES as CURSOR_ONLY

SIGN_IN = "planted-sign-in-0001-x"
ATTACHMENTS = ".t3/userdata/attachments"


@pytest.mark.parametrize("unreadable", [False, True])
def test_an_attachment_that_becomes_a_database_after_it_was_found_is_left_out(home, job, monkeypatch, unreadable):
    store = make_t3(home / T3)
    picture = put(home, f"{ATTACHMENTS}/chat.png", b"a picture", age=2 * HOUR)
    put(home, f"{ATTACHMENTS}/chat.txt", b"an attachment", age=2 * HOUR)
    if unreadable:  # The look at its first bytes failed once.
        picture.write_bytes(store.read_bytes())
        os.utime(picture, (time.time() - 2 * HOUR,) * 2)
        monkeypatch.setattr(backup_sources, "_is_own_file", lambda *args: True)
    else:
        found = jsonl_backup._discover_jsonl_candidates

        def then_changed(*args, **kwargs):
            candidates = found(*args, **kwargs)
            picture.write_bytes(store.read_bytes())
            return candidates

        monkeypatch.setattr(jsonl_backup, "_discover_jsonl_candidates", then_changed)
    jsonl_backup.main()
    assert "source-32/chat.txt" in job.stored() and "source-32/chat.png" not in job.stored()
    assert session_stores.HIDDEN_STORE in str(job.nightly_rows()[-1]["left_out"])


def test_an_attachment_that_becomes_a_database_before_the_second_upload_does_not_go_up(home, job, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_JSONL_FOREVER", "1")
    store = make_t3(home / "a-database")
    picture = put(home, f"{ATTACHMENTS}/chat.png", b"a picture", age=2 * HOUR)
    put(home, f"{ATTACHMENTS}/chat.txt", b"an attachment", age=2 * HOUR)
    upload = jsonl_backup._upload_forever_files

    def changed_before(candidates, **kwargs):
        picture.write_bytes(store.read_bytes())
        return upload(candidates, **kwargs)

    monkeypatch.setattr(jsonl_backup, "_upload_forever_files", changed_before)
    assert jsonl_backup.main() == 0
    sent = [path.read_bytes() for path in job.kept.values()]
    assert b"an attachment" in sent and not any(content.startswith(b"SQLite format 3") for content in sent)
    # An archive that is taken up again on a later night keeps the rule of its row.
    [archive] = job.archives()
    sources = jsonl_backup._read_bundle(archive, backup_sources.source_roots(home)).sources
    assert len(sources) == 2 and all(source.own_files for source in sources)


def change(store: Path, *statements: str) -> Path:
    with closing(sqlite3.connect(store)) as connection:
        for statement in statements:
            connection.execute(statement)
        connection.commit()
    return store


def sent(job) -> bytes:
    """Every byte of every member that went up."""
    return b"".join(name.encode() + body for path in job.kept.values() for name, body in archived(path).items())


def judged(job) -> tuple[list[str], list[str]]:
    now = session_coverage.datetime.fromtimestamp(time.time(), session_coverage.UTC)
    return session_coverage.judge(job.coverage(), now=now)


# --- 1. Links ---


@pytest.fixture
def signed_in_cursor(home) -> Path:
    store = make_cursor(home / CURSOR)
    return change(store, f"INSERT INTO ItemTable VALUES ('cursorAuth/accessToken', '{SIGN_IN}')")


def _link(home: Path, store: Path) -> None:
    (home / ATTACHMENTS / "chat.png").symlink_to(store)


def _hard_link(home: Path, store: Path) -> None:
    os.link(store, home / ATTACHMENTS / "chat.png")


def _linked_folder(home: Path, store: Path) -> None:
    (home / ATTACHMENTS / "more").symlink_to(store.parent, target_is_directory=True)


def _linked_root(home: Path, store: Path) -> None:
    (home / ATTACHMENTS / "chat.txt").unlink()
    (home / ATTACHMENTS).rmdir()
    (home / ATTACHMENTS).symlink_to(store.parent, target_is_directory=True)


def _linked_log(home: Path, store: Path) -> None:
    log = Path(f"{store}-wal")
    log.write_text(SIGN_IN)
    (home / ATTACHMENTS / "chat.png").symlink_to(log)
    os.link(log, home / ATTACHMENTS / "chat.jpg")


def _copy_of_a_store(home: Path, store: Path) -> None:
    (home / ATTACHMENTS / "chat.png").write_bytes(store.read_bytes())


def _link_in_a_session_folder(home: Path, store: Path) -> None:
    folder = home / ".claude/projects/repo"
    folder.mkdir(parents=True)
    (folder / "s.jsonl").symlink_to(store)


@pytest.mark.parametrize(
    "way",
    [_link, _hard_link, _linked_folder, _linked_root, _linked_log, _copy_of_a_store, _link_in_a_session_folder],
)
def test_no_file_beside_the_chats_carries_a_store_out_as_it_is(home, job, signed_in_cursor, way):
    put(home, f"{ATTACHMENTS}/chat.txt", b"an attachment", age=2 * HOUR)
    beside = signed_in_cursor.parent / "storage.json"
    beside.write_text(SIGN_IN)
    way(home, signed_in_cursor)
    for path in (signed_in_cursor, beside, *(home / ATTACHMENTS).iterdir()):
        os.utime(path, (time.time() - 2 * HOUR,) * 2)

    assert jsonl_backup.main() == 0

    assert SIGN_IN.encode() not in sent(job)
    assert CURSOR_MEMBER in job.stored(), "the store's own row comes first"
    if way is not _linked_root:
        assert job.stored()["source-32/chat.txt"] == b"an attachment"
    assert any("links and databases" in note for note in judged(job)[1])


# --- 2. The source's own words in the schema ---


@pytest.mark.parametrize(
    "make, rules, change_to",
    [
        (make_cursor, CURSOR_ONLY, f"ALTER TABLE ItemTable ADD COLUMN later TEXT DEFAULT '{SIGN_IN}'"),
        (make_cursor, CURSOR_ONLY, f"ALTER TABLE cursorDiskKV ADD COLUMN later TEXT DEFAULT '{SIGN_IN}'"),
        (make_cursor, CURSOR_ONLY, f'CREATE TABLE "{SIGN_IN}" (words TEXT)'),
        (make_cursor, CURSOR_ONLY, f"CREATE TABLE later (words TEXT CHECK (words != '{SIGN_IN}'))"),
        (make_t3, T3_RULES, f"ALTER TABLE auth_sessions ADD COLUMN later TEXT DEFAULT '{SIGN_IN}'"),
        (make_t3, T3_RULES, f"ALTER TABLE {V2}messages ADD COLUMN later TEXT DEFAULT '{SIGN_IN}'"),
        (make_t3, T3_RULES, f'ALTER TABLE {V2}messages ADD COLUMN "{SIGN_IN}" TEXT'),
    ],
)
def test_nothing_of_the_sources_own_schema_is_in_the_copy(tmp_path, make, rules, change_to):
    live = change(make(tmp_path / "live.db"), change_to)
    assert SIGN_IN.encode() in live.read_bytes()

    _, content = copied(live, tmp_path / "scratch", rules)

    assert SIGN_IN.encode() not in content
    with closing(sqlite3.connect(restored(content, tmp_path / "empty"))) as connection:
        tables = {name for (name,) in connection.execute("SELECT name FROM sqlite_master")}
        # The invented store has T3's shape since 2 January, without the table that can be gone.
        assert tables == set(filter(rules.needs, rules.tables)), "only conversations, and no index or trigger"
        for table in tables:
            rule = rules.tables[table]
            columns = {name for _, name, *_ in connection.execute(f"PRAGMA table_info({table})")}
            assert columns == rule.columns | set(rule.json_columns)


# --- 3. Free-form fields ---

HEADERS = [
    {"headers": {"authorization": f"Bearer {SIGN_IN}"}, "output": "whistle"},
    {"output": "whistle", "fieldOfTomorrow": {"deep": [SIGN_IN]}},
    {"output": f"> GET /tea\n> Authorization: Bearer {SIGN_IN}\n> Accept: tea\nwhistle"},
    {"output": f"> Cookie: session={SIGN_IN}; a=b\nwhistle"},
    {"output": f'{{"xApiKey": "{SIGN_IN}", "text": "whistle"}}'},
    {"output": f"whistle, X-Api-Key: {SIGN_IN}"},
    [{"type": "text", "text": "whistle"}, {"name": "authorization", "value": SIGN_IN}],
]


@pytest.mark.parametrize("place", ["params", "rawArgs", "result", "error", "toolResults"])
@pytest.mark.parametrize("value", HEADERS, ids=range(len(HEADERS)))
def test_a_header_inside_a_cursor_tool_call_stays_out_and_its_words_stay_in(tmp_path, place, value):
    live = make_cursor(tmp_path / "live.db")
    bubble = {"bubbleId": "b9", "text": "", "toolFormerData": {"name": "run", "params": "{}"}}
    if place == "toolResults":
        bubble["toolResults"] = [value]
    else:
        bubble["toolFormerData"][place] = json.dumps(value)
    with closing(sqlite3.connect(live)) as connection:
        insert(connection, "cursorDiskKV", {"key": "bubbleId:c1:b9", "value": json.dumps(bubble).encode()})
        connection.commit()

    _, content = copied(live, tmp_path / "scratch", CURSOR_ONLY)

    assert SIGN_IN.encode() not in content
    kept = change(restored(content, tmp_path / "empty"), "DELETE FROM cursorDiskKV WHERE key != 'bubbleId:c1:b9'")
    [(_, back)] = conversation_rows(kept, CURSOR_ONLY)["cursorDiskKV"]
    assert "whistle" in json.dumps(back[place] if place == "toolResults" else back["toolFormerData"][place])


@pytest.mark.parametrize("place", ["input", "output"])
@pytest.mark.parametrize("value", HEADERS, ids=range(len(HEADERS)))
def test_a_header_inside_a_t3_tool_call_stays_out_and_its_words_stay_in(tmp_path, place, value):
    live = make_t3(tmp_path / "live.db")
    with closing(sqlite3.connect(live)) as connection:
        connection.execute(
            f"UPDATE {V2}turn_items SET payload_json = json_set(payload_json, '$.{place}', json(?)) "
            "WHERE type = 'dynamic_tool'",
            (json.dumps(value),),
        )
        connection.commit()

    copy, content = copied(live, tmp_path / "scratch", T3_RULES)

    assert SIGN_IN.encode() not in content
    rows = conversation_rows(restored(content, tmp_path / "empty"), T3_RULES)[f"{V2}turn_items"]
    assert "whistle" in json.dumps([row for row in rows if "dynamic_tool" in row])
    assert any("dynamic_tool" in name for name in copy.not_copied), "what was taken out is counted"


def test_what_t3_adds_to_a_message_goes_by_name_too(tmp_path):
    context = {
        "version": 1,
        "guest": {"name": "Ann", "text": "Why?", "shareId": SIGN_IN},
        "records": [
            {"kind": "terminal", "contextId": "c1", "label": "zsh", "text": f"$ boil\nAuthorization: Bearer {SIGN_IN}"},
            {"kind": "kindOfTomorrow", "contextId": "c2", "label": "new", "payload": {"token": SIGN_IN}},
        ],
    }
    live = make_t3(tmp_path / "live.db")
    with closing(sqlite3.connect(live)) as connection:
        for table, column in (
            (f"{V2}messages", "payload_json"),
            (f"{V2}turn_items", "payload_json"),
            ("projection_thread_messages", "context_json"),
        ):
            put_in = "json(?)" if column == "context_json" else f"json_set({column}, '$.context', json(?))"
            where = " WHERE type = 'user_message'" if table.endswith("turn_items") else ""
            connection.execute(f"UPDATE {table} SET {column} = {put_in}{where}", (json.dumps(context),))
        connection.commit()

    _, content = copied(live, tmp_path / "scratch", T3_RULES)

    assert SIGN_IN.encode() not in content
    assert content.count(b"$ boil") >= 3 and content.count(b"Ann") >= 3


def test_a_key_a_person_typed_or_a_command_printed_is_still_there(tmp_path):
    """The limit the docs name in one sentence, so nobody reads the copy as clean."""
    live = make_t3(tmp_path / "live.db")
    change(
        live,
        f"UPDATE {V2}messages SET payload_json = json_set(payload_json, '$.text', 'my key is {SIGN_IN}')",
        f"UPDATE {V2}turn_items SET payload_json = json_set(payload_json, '$.output', '{SIGN_IN}-printed') "
        "WHERE type = 'command_execution'",
    )
    _, content = copied(live, tmp_path / "scratch", T3_RULES)
    assert f"my key is {SIGN_IN}".encode() in content and f"{SIGN_IN}-printed".encode() in content


def test_scrubbing_line_by_line_takes_out_what_a_look_at_the_whole_text_does():
    made_up = "aB3dE6gH9jK2mN5pQ8rS1tU4vW7xY0z"
    lines = ["the kettle whistles"] * 9
    for place, line in ((0, made_up * 2), (3, '"token":'), (4, f'   "{made_up}"'), (8, f"api_key={made_up}")):
        lines[place] = line
    lines[6] = "a/path/to/some/file/of/this/project.py and a-name-made-of-many-plain-words"

    text, removed = store_rules.scrub("\n".join(lines))

    assert removed == 3 and made_up not in text
    assert text.split("\n")[1:3] == lines[1:3] and text.split("\n")[5:8] == lines[5:8]


# --- 4. Chats that cannot be read ---

ITEM_TEXT = f"UPDATE {V2}turn_items SET payload_json = json_remove(payload_json, '$.%s') WHERE type = '%s'"
HANDOFF = f"UPDATE {V2}context_handoffs SET payload_json = %s"
MESSAGE = f"UPDATE {V2}messages SET payload_json = %s WHERE message_id = 'message_id 0'"
T3_FAULTS = {
    "a message is no JSON": f"UPDATE {V2}messages SET payload_json = '{{broken' WHERE message_id = 'message_id 1'",
    "a step is no JSON": f"UPDATE {V2}turn_items SET payload_json = 'x' WHERE type = 'reasoning'",
    "a message is empty": f"UPDATE {V2}messages SET payload_json = '' WHERE message_id = 'message_id 1'",
    "a message is a list": f"UPDATE {V2}messages SET payload_json = '[]' WHERE message_id = 'message_id 1'",
    "the text has another name": f"UPDATE {V2}messages SET payload_json = "
    "json_remove(json_set(payload_json, '$.body', 'words'), '$.text')",
    "the text is an object": f"UPDATE {V2}messages SET payload_json = json_set(payload_json, '$.text', json('{{}}'))",
    "an answer without its text": ITEM_TEXT % ("text", "assistant_message"),
    "a command without its input": ITEM_TEXT % ("input", "command_execution"),
    "a plan without its text": f"UPDATE {V2}plans SET payload_json = json_remove(payload_json, '$.markdown')",
    "a summary without its text": f"UPDATE {V2}context_handoffs SET payload_json = "
    "json_remove(payload_json, '$.summaryText')",
    "the plans are gone": f"DROP TABLE {V2}plans",
    "the first version's messages are gone": "DROP TABLE projection_thread_messages",
    "a kept column is gone": f"ALTER TABLE {V2}threads RENAME COLUMN title TO heading",
    "the first version's text is gone": "ALTER TABLE projection_thread_messages RENAME COLUMN text TO body",
    # Messages inside other values.
    "a handed-over message without its text": HANDOFF % "json_remove(payload_json, '$.history.messages[0].text')",
    "a handed-over message is a word": HANDOFF % "json_set(payload_json, '$.history.messages[0]', 'words')",
    "the handed-over messages have another name": HANDOFF % "json_remove(payload_json, '$.history.messages')",
    "the history is a list": HANDOFF % "json_set(payload_json, '$.history', json('[]'))",
    "a guest's message without its text": MESSAGE % "json_remove(payload_json, '$.context.guest.text')",
    "what is attached to a message is a list": MESSAGE % "json_set(payload_json, '$.context', json('[]'))",
    "a notification without its words": MESSAGE % "json_set(payload_json, '$.notification', json('{}'))",
    "a guest's first-version message without its text": "UPDATE projection_thread_messages SET context_json = "
    "json_remove(context_json, '$.guest.text')",
    "a question without its words": ITEM_TEXT % ("questions[0].question", "user_input_request"),
    "an answer is a list": f"UPDATE {V2}turn_items SET payload_json = json_set(payload_json, '$.questionAnswer', "
    "json('[]')) WHERE type = 'user_input_request'",
    "a command's output is an object": f"UPDATE {V2}turn_items SET payload_json = "
    "json_set(payload_json, '$.output', json('{}')) WHERE type = 'command_execution'",
    "a sub-agent's agents are an object": f"UPDATE {V2}subagents SET payload_json = "
    "json_set(payload_json, '$.workflow.agents', json('{}'))",
}
OLD_CHAT = "UPDATE cursorDiskKV SET value = %s WHERE key = 'composerData:c0'"
CURSOR_FAULTS = {
    "a message is no JSON": "UPDATE cursorDiskKV SET value = 'x' WHERE key LIKE 'bubbleId:%'",
    "the text has another name": "UPDATE cursorDiskKV SET value = json_remove(CAST(value AS TEXT), '$.text') "
    "WHERE key LIKE 'bubbleId:%'",
    "a chat without its id": "UPDATE cursorDiskKV SET value = '{}' WHERE key LIKE 'composerData:%'",
    "the values have another name": "ALTER TABLE cursorDiskKV RENAME COLUMN value TO body",
    "the messages inside a chat are an object": OLD_CHAT
    % "json_set(CAST(value AS TEXT), '$.conversation', json('{}'))",
    "a message inside a chat is a word": OLD_CHAT % "json_set(CAST(value AS TEXT), '$.conversation[0]', 'words')",
    "the messages by id are a list": OLD_CHAT % "json_set(CAST(value AS TEXT), '$.conversationMap', json('[]'))",
    "a message by id is a word": OLD_CHAT % "json_set(CAST(value AS TEXT), '$.conversationMap.b1', 'words')",
    "the messages inside a chat have another name": OLD_CHAT
    % "json_remove(json_set(CAST(value AS TEXT), '$.chat', 'words'), '$.conversation', '$.conversationMap')",
    "the order of a chat is an object": "UPDATE cursorDiskKV SET value = "
    "json_set(CAST(value AS TEXT), '$.fullConversationHeadersOnly', json('{}')) WHERE key = 'composerData:c1'",
}


@pytest.mark.parametrize(
    "relative, make, member, tool, fault",
    [(T3, make_t3, T3_MEMBER, "t3 database", fault) for fault in T3_FAULTS.values()]
    + [(CURSOR, make_cursor, CURSOR_MEMBER, "cursor app database", fault) for fault in CURSOR_FAULTS.values()],
    ids=[f"t3-{name}" for name in T3_FAULTS] + [f"cursor-{name}" for name in CURSOR_FAULTS],
)
def test_a_store_whose_chats_cannot_be_read_is_red_and_its_last_copy_stays(
    home, job, monkeypatch, relative, make, member, tool, fault
):
    live = make(home / relative)
    assert jsonl_backup.main() == 0
    good = job.stored()[member]
    entry = json.loads(job.state.read_text())["files"][live.as_posix()]
    assert judged(job)[0] == []
    change(live, fault)
    put(home, ".claude/projects/repo/s.jsonl")
    monkeypatch.setenv(jsonl_backup.WEEKLY_NOW_ENV, "1")

    assert jsonl_backup.main() == 0

    assert judged(job)[0] == [f"could not be checked: {tool} 1"]
    assert "source-0/repo/s.jsonl" in job.stored(), "no other file pays for it"
    assert job.stored()[member] == good
    assert json.loads(job.state.read_text())["files"][live.as_posix()] == entry


@pytest.mark.parametrize("place", ["$.conversation[0]", "$.conversationMap.b1"], ids=["in a list", "by id"])
def test_an_older_cursor_chat_whose_messages_lost_their_text_is_red_until_they_are_back(home, job, tmp_path, place):
    live = make_cursor(home / CURSOR)
    assert jsonl_backup.main() == 0
    good = job.stored()[CURSOR_MEMBER]
    entry = json.loads(job.state.read_text())["files"][live.as_posix()]
    text = "Why does the kettle whistle?"
    change(live, OLD_CHAT % f"json_remove(json_set(CAST(value AS TEXT), '{place}.body', '{text}'), '{place}.text')")

    for _ in range(2):
        assert jsonl_backup.main() == 0
        assert judged(job)[0] == ["could not be checked: cursor app database 1"]
        assert job.stored()[CURSOR_MEMBER] == good
        assert json.loads(job.state.read_text())["files"][live.as_posix()] == entry

    change(live, OLD_CHAT % f"json_set(CAST(value AS TEXT), '{place}.text', '{text} It is steam.')")
    assert jsonl_backup.main() == 0
    assert judged(job)[0] == []
    assert b"It is steam." in job.stored()[CURSOR_MEMBER], "the next night tries again"


def test_a_cursor_chat_without_a_message_yet_is_no_fault(tmp_path):
    live = make_cursor(tmp_path / "live.db")
    empty = {"composerId": "c9", "conversation": [], "conversationMap": {}, "fullConversationHeadersOnly": []}
    with closing(sqlite3.connect(live)) as connection:
        insert(connection, "cursorDiskKV", {"key": "composerData:c9", "value": json.dumps(empty).encode()})
        insert(
            connection, "cursorDiskKV", {"key": "composerData:c8", "value": b'{"composerId":"c8","conversation":null}'}
        )
        connection.commit()
    _, content = copied(live, tmp_path / "scratch", CURSOR_ONLY)
    assert conversation_rows(restored(content, tmp_path / "empty"), CURSOR_ONLY) == conversation_rows(live, CURSOR_ONLY)


# --- 5. A clock that ran ahead ---


@pytest.mark.parametrize("part_bytes", ["1000000000", "1000"], ids=["in the nightly archive", "in its own part"])
def test_a_copy_dated_in_the_future_is_due_now_and_is_said(job, week, monkeypatch, part_bytes):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, part_bytes)
    assert week(0)[0] == week(80)[0] == {T3_MEMBER}

    assert week(2)[0] == {T3_MEMBER}
    said = [note for note in judged(job)[1] if "in the future" in note]
    assert len(said) == 1 and "t3 database" in said[0]

    assert week(3) == (set(), [], [])
    assert not [note for note in judged(job)[1] if "in the future" in note]
    assert week(9)[0] == {T3_MEMBER}


def test_a_copy_dated_in_the_future_that_cannot_be_replaced_becomes_red(job, week):
    week(0)
    week(80)
    job.fail_on = "claude-jsonl-"
    late = [red for day in (2, 3, 4) for red in week(day)[1] if red.startswith("weekly copy is due")]
    assert len(late) == 1


# --- 6. A real copy of a large store ---


@pytest.fixture
def no_clone(monkeypatch):
    """A disk that cannot clone, and the full copies that were started."""
    copies = []
    copyfile = session_stores.shutil.copyfile

    def full_copy(source, target, **options):
        if Path(target).name.startswith("raw.db"):
            copies.append(Path(target).name)
        return copyfile(source, target, **options)

    monkeypatch.setattr(session_stores.shutil, "copyfile", full_copy)
    monkeypatch.setattr(session_stores, "_CLONE_BYTES", 1)
    failed = SimpleNamespace(run=lambda *a, **k: SimpleNamespace(returncode=1))
    monkeypatch.setattr(session_stores, "subprocess", failed, raising=False)
    monkeypatch.setattr(session_stores, "_clone", lambda *a: False, raising=False)
    monkeypatch.setattr(session_stores, "clones_here", lambda *a: True, raising=False)
    return copies


@pytest.mark.parametrize("part_bytes", ["1000000000", "1000"], ids=["in the nightly archive", "in its own part"])
def test_no_full_copy_is_started_below_the_floor(home, job, monkeypatch, no_clone, part_bytes):
    monkeypatch.setenv(jsonl_backup.BACKLOG_PART_BYTES_ENV, part_bytes)
    live = make_t3(home / T3)
    put(home, ".claude/projects/repo/s.jsonl")
    just_over = 45 * GIB + live.stat().st_size - 1
    job.space = disk_space.DiskSpace(just_over, just_over, 0, "test", "now")

    jsonl_backup.main()

    assert no_clone == []
    assert T3_MEMBER not in job.stored() and "source-0/repo/s.jsonl" in job.stored()
    assert any(session_stores.NO_ROOM in note and "t3 database 1" in note for note in judged(job)[1])

    job.space = disk_space.DiskSpace(500 * GIB, 500 * GIB, 0, "test", "now")
    assert jsonl_backup.main() == 0
    assert no_clone and T3_MEMBER in job.stored(), "the next night, with room, it goes"


def test_the_room_is_measured_again_after_a_full_copy(home, job, monkeypatch, no_clone):
    make_t3(home / T3)

    def measured(*_args, **_options):
        free = 45 * GIB + 4096 if no_clone else 500 * GIB
        return disk_space.DiskSpace(free, free, 0, "test", "now")

    monkeypatch.setattr(disk_space, "measure_disk_space", measured)
    jsonl_backup.main()
    assert no_clone and T3_MEMBER not in job.stored()
    assert any(session_stores.NO_ROOM in note for note in judged(job)[1])


@pytest.mark.skipif(session_stores.sys.platform != "darwin", reason="clones are an APFS thing")
def test_where_no_clone_is_possible_nothing_is_copied_behind_our_back(tmp_path):
    """``cp -c`` makes a full copy there and reports success; this has to say no."""
    source = tmp_path / "source"
    source.write_bytes(b"x")
    assert session_stores._clone(source, tmp_path / "cloned") and (tmp_path / "cloned").read_bytes() == b"x"
    assert not session_stores._clone(source, Path("/dev/x"))
    assert not session_stores._clone(source, tmp_path / "cloned"), "never over a file that is there"


# --- The words of the check ---


def test_the_check_does_not_call_a_part_copy_backed_up_chats(home, job):
    make_t3(home / T3)
    make_cursor(home / CURSOR)
    jsonl_backup.main()
    lines = [line for line in session_coverage.coverage_lines(job.coverage()) if " on disk" in line]
    for tool in ("t3 database", "cursor app database"):
        [line] = [line for line in lines if f" {tool}: " in line]
        assert "1 on disk, 1 with a part copy on Drive" in line and "in the backup" not in line
    assert "sessions: codex: 0 on disk, 0 in the backup" in lines
