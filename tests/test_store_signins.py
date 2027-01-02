"""Only invented stores and invented sign-ins."""

# ruff: noqa: F401, F811  (home and job are imported fixtures)
import base64
import json
import multiprocessing
import os
import random
import re
import signal
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import replace
from urllib.parse import quote, quote_plus

import pytest

from brainlayer import jsonl_backup, session_stores, store_rules
from brainlayer.store_rules import CURSOR_RULES, REMOVED, T3_RULES
from tests._clock import patch_clock
from tests.test_session_sources import home, job
from tests.test_store_leaks import change, sent
from tests.test_store_rules import CURSOR, CURSOR_MEMBER, V2, copied, make_cursor, make_t3

VALUE = "invented-token-teakettle"


class FlatSignIns:
    """Reference from fc04f58b5, before factoring the search."""

    def __init__(self, values: list[str]):
        groups: dict[str, set[str]] = defaultdict(set)
        short: set[str] = set()
        for text in values:
            value = store_rules._signin_value(text)
            # Apply the original length to every spelling, even when encoding makes it longer.
            if isinstance(value, str) and len(value) < 16:
                if len(value) >= 8:
                    short.update(store_rules._forms(value))
                continue
            for item in store_rules._strings(value):
                for form in store_rules._forms(item):
                    groups[form[:16]].add(form)
        self.forms = {prefix: sorted(items, key=len, reverse=True) for prefix, items in groups.items()}
        patterns = list(map(re.escape, groups))
        self.short = None
        if short:
            alternatives = "|".join(map(re.escape, sorted(short, key=len, reverse=True)))
            self.short = re.compile(rf"(?<![\w-])(?:{alternatives})(?![\w-])")
            patterns.append(self.short.pattern)
        self.pattern = re.compile("|".join(patterns)) if patterns else None
        self.matched = False

    def text(self, text: str) -> str:
        if not self.pattern:
            return text
        parts = []
        start = at = 0
        while match := self.pattern.search(text, at):
            pos = match.start()
            for form in self.forms.get(match[0], ()):
                if text.startswith(form, pos) or (len(text) - pos < len(form) and form.startswith(text[pos:])):
                    end = pos + len(form)
                    break
            else:
                # The long prefix may also start a complete, bounded short form.
                if not self.short or not (bounded := self.short.match(text, pos)):
                    at = pos + 1
                    continue
                end = bounded.end()
            parts.extend((text[start:pos], REMOVED))
            start = at = end
            self.matched = True
        return "".join([*parts, text[start:]]) if parts else text

    def clean(self, value):
        if not self.pattern:
            return value
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, bytes):
            return self.text(value.decode(errors="surrogateescape")).encode(errors="surrogateescape")
        if isinstance(value, list):
            return [self.clean(item) for item in value]
        if isinstance(value, dict):
            after = {self.text(key): self.clean(item) for key, item in value.items()}
            if len(after) != len(value):
                raise store_rules.Unreadable("duplicate map key after cleaning")
            return after
        return value


def test_search_matches_flat_reference():
    rng = random.Random(655)
    values = ["abc.def?", "abc.def?/+", "abc.def?/+abcd", 'é漢字[|]"\\/', VALUE, VALUE + "more", "abc.def?/+abcd-long"]
    forms = sorted({form for value in values for form in store_rules._forms(value)})
    for group in ([], values[:1], values[-1:], values):
        old, new = FlatSignIns(group), store_rules.SignIns(iter(group))
        for i in range(500):
            form = rng.choice(forms if group == values or not group else sorted(set(store_rules._forms(group[0]))))
            before = rng.choice(["", "the middle ", "é", "-", "_", "🫖 ", VALUE + " "])
            after = rng.choice(["", "-", "x", " end", " " + rng.choice(forms)])
            text = before + (form[: rng.randrange(len(form) + 1)] if i % 3 == 0 else form + after)
            old.matched = new.matched = False
            assert (new.text(text), new.matched) == (old.text(text), old.matched)
        for search in (old, new):
            if group:
                with pytest.raises(store_rules.Unreadable, match="duplicate map key after cleaning"):
                    search.clean({group[0]: 1, REMOVED: 2})


def test_long_prefix_wins_even_when_a_short_spelling_extends_it():
    short = "teakettle1234"
    encoded = base64.b64encode(short.encode()).decode()
    prefix = encoded[:16]
    search = store_rules.SignIns(iter([short, prefix]))
    assert search.text(encoded) == REMOVED + encoded[16:]
    # If the long value fails, the bounded short spelling still counts.
    search = store_rules.SignIns(iter([short, prefix + "other"]))
    assert search.text(encoded) == REMOVED
    assert search.text("-" + encoded) == "-" + encoded


def test_search_factors_shared_starts():
    search = store_rules.SignIns(iter(f"{letter}shared{i:05}" for letter in "ab" for i in range(1500)))
    assert search.pattern.pattern.count("shared") <= 2
    assert search.short.pattern.count("shared") <= 2
    tail = " ordinary chat" * 10000
    assert search.text("ashared00000" + tail) == REMOVED + tail


def test_a_sign_in_of_digits_is_also_found_as_a_json_number():
    digits = "9182736455463728190"
    search = store_rules.SignIns(iter([digits, "1767312345678"]))
    value = {"id": int(digits), "near": int(digits) - 10**9, "at": 1767312345678, "ok": True, "share": 0.1 + 0.2}
    assert search.clean([value]) == [{**value, "id": REMOVED}]
    assert search.matched


def no_trace(folder, *values):
    for path in folder.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert not any(value.encode() in content for value in values), path.name


def test_signin_in_t3_columns_messages_tools_and_attachments(tmp_path):
    source = make_t3(tmp_path / "source")
    change(
        source,
        f"INSERT INTO workflow_hooks VALUES ('tea', '{VALUE}')",
        f"UPDATE projection_projects SET title = 'title {VALUE}'",
        f"UPDATE projection_thread_messages SET text = CAST('old {VALUE}' AS BLOB)",
        f"UPDATE {V2}messages SET payload_json = json_set(payload_json, '$.text', 'message {VALUE}')",
        f"UPDATE {V2}turn_items SET payload_json = json_set(payload_json, '$.attachments[0].name', 'file {VALUE}') "
        "WHERE type = 'user_message'",
        f"UPDATE {V2}turn_items SET payload_json = json_set(payload_json, '$.input.query', 'input {VALUE}', "
        f"'$.output[0].text', 'output {VALUE}') WHERE type = 'dynamic_tool'",
        f"ALTER TABLE projection_projects ADD COLUMN future TEXT DEFAULT 'future {VALUE}'",
    )
    original = T3_RULES.tables["projection_projects"]
    future = replace(original, columns=original.columns | {"future"})
    rules = replace(T3_RULES, tables={**T3_RULES.tables, "projection_projects": future})
    scratch = tmp_path / "work"
    scratch.mkdir()
    with session_stores.clean_copy(source, scratch, rules=rules) as copy:
        no_trace(scratch, VALUE)
        content = copy.path.read_bytes()
        for word in ("title", "old", "message", "file", "input", "output", "future"):
            assert f"{word} {REMOVED}".encode() in content
    no_trace(scratch, VALUE)


def signed_cursor(path):
    source = make_cursor(path)
    with closing(sqlite3.connect(source)) as db:
        db.execute("INSERT INTO ItemTable VALUES ('cursorAuth/accessToken', ?)", (json.dumps([{"a": VALUE}]).encode(),))
        db.execute(
            "INSERT INTO cursorDiskKV VALUES (?, ?)",
            (f"bubbleId:{VALUE}", json.dumps({"bubbleId": "b", "text": f"bubble {VALUE} twice {VALUE}"}).encode()),
        )
        db.execute(
            "INSERT INTO cursorDiskKV VALUES ('composerConvHeaders:new', ?)", (json.dumps([{"bubbleId": VALUE}]),)
        )
        db.execute(
            "INSERT INTO cursorDiskKV VALUES ('composerData:new', ?)",
            (json.dumps({"composerId": "c", "conversationMap": {VALUE: {"text": "tea"}}}),),
        )
        db.commit()
    return source


@pytest.mark.parametrize("field", ["blobEncryptionKey", "speculativeSummarizationEncryptionKey", "accessToken"])
def test_cursor_composer_signin_repeated_in_a_message(tmp_path, field):
    source = make_cursor(tmp_path / "source")
    with closing(sqlite3.connect(source)) as db:
        data = {"composerId": "c", field: VALUE, "conversation": [{"text": f"message {VALUE}"}]}
        db.execute("INSERT INTO cursorDiskKV VALUES ('composerData:private', ?)", (json.dumps(data).encode(),))
        db.commit()
    _, content = copied(source, tmp_path / "work", CURSOR_RULES)
    assert VALUE.encode() not in content
    assert b"message [removed]" in content


def test_uncheckable_cursor_setting_is_red_and_never_archived(home, job):
    change(make_cursor(home / CURSOR), "INSERT INTO ItemTable VALUES ('cursorAuth/accessToken', 12345678901234567)")
    assert jsonl_backup.main() == 0
    assert CURSOR_MEMBER not in job.stored()
    assert job.coverage()["unchecked"] == {"cursor app database": 1}


def test_short_plain_signin_in_chat(tmp_path):
    source = change(
        make_t3(tmp_path / "source"),
        "INSERT INTO workflow_hooks VALUES ('test', 'invented-abc')",
        "INSERT INTO workflow_hooks VALUES ('tiny', 'abcdefg')",
        "UPDATE projection_thread_messages SET text = 'message invented-abc invented-abc_more x-invented-abc abcdefg'",
    )
    _, content = copied(source, tmp_path / "work", T3_RULES)
    assert b"message [removed] invented-abc_more x-invented-abc abcdefg" in content


@pytest.mark.parametrize("cursor", [False, True])
def test_ordinary_chat_survives_signin_settings(tmp_path, cursor):
    lines = [
        line
        for n in range(50)
        for line in (
            f"click the client link and decline one-time-token in project {n}",
            f"לקוח {n} פעיל active interactive example@example.invalid",
            f"if (client.active) project.click({n})",
            f"/projects/cli/active/client-{n}/one-time-token",
        )
    ]
    message = " | ".join(lines)
    source = (make_cursor if cursor else make_t3)(tmp_path / "source")
    with closing(sqlite3.connect(source)) as db:
        if cursor:
            db.executemany(
                "INSERT INTO ItemTable VALUES (?, ?)",
                [
                    ("cursorAuth/plan", "pro"),
                    ("cursorAuth/signupKind", "active"),
                    ("cursorAuth/membershipType", "one-time-token-plan"),
                    ("cursorAuth/email", "example@example.invalid"),
                    ("cursorAuth/accessToken", VALUE),
                    ("cursorAuth/future", "invented-long-value"),
                    ("cursorAuth/other", "ordinary phrase here"),
                    ("cursorAuth/deviceKey", "invented-abc"),
                ],
            )
            text = message + f" {VALUE} invented-long-value ordinary phrase here invented-abc one-time-token-plan"
            db.execute(
                "INSERT INTO cursorDiskKV VALUES ('bubbleId:ordinary', ?)",
                (json.dumps({"bubbleId": "ordinary", "text": text}),),
            )
            expected = message + " [removed] [removed] ordinary phrase here [removed] one-time-token-plan"
        else:
            db.executemany(
                "INSERT INTO auth_sessions(session_id,subject,role,method,issued_at,expires_at) "
                "VALUES (?, ?, 'user', 'browser', 'today', 'tomorrow')",
                [("first", "cli"), ("second", "one-time-token")],
            )
            db.execute("UPDATE projection_thread_messages SET text = ?", (message,))
            expected = message
        db.commit()
    with session_stores.clean_copy(source, tmp_path, rules=CURSOR_RULES if cursor else T3_RULES) as copy:
        with closing(sqlite3.connect(copy.path)) as db:
            if cursor:
                row = db.execute("SELECT value FROM cursorDiskKV WHERE key = 'bubbleId:ordinary'").fetchone()
                actual = json.loads(row[0])["text"]
            else:
                actual = db.execute("SELECT text FROM projection_thread_messages").fetchone()[0]
            assert actual.encode() == expected.encode()


def test_encoded_short_signin_boundaries():
    token = "invented-abc"
    for form in (token, base64.b64encode(token.encode()).decode()):
        signs = store_rules.SignIns(iter([token]))
        assert signs.text(f"({form}) ש{form} {form}7") == f"([removed]) ש{form} {form}7"


def test_long_prefix_cannot_hide_encoded_short_token():
    token = "invented-abc"
    encoded = base64.b64encode(token.encode()).decode()
    signs = store_rules.SignIns(iter([token, encoded + "-longer"]))
    assert signs.text(f"({encoded}) {encoded}-longer") == "([removed]) [removed]"


@pytest.mark.parametrize("cursor", [False, True])
def test_unknown_json_fields_counted_without_names(tmp_path, cursor):
    source = (make_cursor if cursor else make_t3)(tmp_path / "source")
    rules = CURSOR_RULES if cursor else T3_RULES
    table, column = ("cursorDiskKV", "value") if cursor else (f"{V2}threads", "payload_json")
    before, original = copied(source, tmp_path / "work", rules)
    where = " WHERE key = 'bubbleId:c1:b1'" if cursor else ""
    change(
        source,
        f"UPDATE {table} SET {column} = CAST(json_set({column}, '$.privateName', 'hidden', '$.another', 2) "
        f"AS {'BLOB' if cursor else 'TEXT'}){where}",
    )
    after, content = copied(source, tmp_path / "work", rules)
    assert content == original
    assert set(after.new_names) - set(before.new_names) == {f"{table}: 2 unknown JSON fields"}


def test_known_omissions_and_arbitrary_tool_keys_are_quiet(tmp_path):
    source = change(
        make_t3(tmp_path / "source"),
        f"UPDATE {V2}threads SET payload_json = json_set(payload_json, '$.modelSelection.instanceId', 'private', "
        "'$.modelSelection.options', json_object('private', 1), '$.runtimeMode', 'private')",
        f"UPDATE {V2}messages SET payload_json = json_set(payload_json, '$.context.guest.shareId', 'private', "
        "'$.context.records[0].payload', json_object('private', 1)) WHERE json_extract(payload_json, '$.context') IS NOT NULL",
        f"UPDATE {V2}turn_items SET payload_json = json_set(payload_json, '$.input.env', 'private', "
        "'$.input.timeout', 10, '$.output', '{\"oddKey\":1}') WHERE type = 'dynamic_tool'",
        f"UPDATE {V2}turn_items SET payload_json = json_set(payload_json, '$.failure.verificationUrl', 'private') "
        "WHERE type = 'error'",
        f"UPDATE {V2}turn_items SET payload_json = json_set(payload_json, '$.questionAnswer.questionTextById', "
        "json_object('q', 'private')) WHERE type = 'user_input_request'",
    )
    cursor = change(
        make_cursor(tmp_path / "cursor"),
        "UPDATE cursorDiskKV SET value = json_set(value, '$.blobEncryptionKey', 'private', "
        "'$.speculativeSummarizationEncryptionKey', 'private') WHERE key LIKE 'composerData:%'",
    )
    for store, rules in ((source, T3_RULES), (cursor, CURSOR_RULES)):
        result, content = copied(store, tmp_path / "work", rules)
        assert b"private" not in content
        assert not result.new_names


def test_one_unknown_map_in_a_thousand_rows(tmp_path):
    source = make_cursor(tmp_path / "source")
    with closing(sqlite3.connect(source)) as db:
        value = json.dumps({"bubbleId": "b", "text": "tea", "privateName": {"nested": 1}})
        db.executemany("INSERT INTO cursorDiskKV VALUES (?, ?)", ((f"bubbleId:{i}", value) for i in range(1000)))
        db.commit()
    result, content = copied(source, tmp_path / "work", CURSOR_RULES)
    assert result.new_names == ("cursorDiskKV: 1 unknown JSON field",)
    assert b"privateName" not in content


def test_unknown_auth_setting_filters_each_string(tmp_path):
    source = make_cursor(tmp_path / "source")
    with closing(sqlite3.connect(source)) as db:
        ordinary = "example@example.invalid ordinary phrase here invented-abc"
        setting = {
            "user": {"email": "example@example.invalid"},
            "values": ["ordinary phrase here", "invented-abc", VALUE],
        }
        db.execute("INSERT INTO ItemTable VALUES ('cursorAuth/session', ?)", (json.dumps(setting),))
        bubble = {"bubbleId": "b", "text": f"{ordinary} {VALUE}"}
        db.execute("INSERT INTO cursorDiskKV VALUES ('bubbleId:extra', ?)", (json.dumps(bubble),))
        db.commit()
    _, content = copied(source, tmp_path / "work", CURSOR_RULES)
    assert VALUE.encode() not in content
    assert f"{ordinary} [removed]".encode() in content


def test_unknown_auth_keeps_matching_long_digits(tmp_path):
    source = change(
        make_cursor(tmp_path / "source"),
        "INSERT INTO ItemTable VALUES ('cursorAuth/session', '12345678901234567890')",
        """INSERT INTO cursorDiskKV VALUES ('bubbleId:n', '{"bubbleId":"n","text":"digits 12345678901234567890"}')""",
    )
    _, content = copied(source, tmp_path / "work", CURSOR_RULES)
    assert b"digits [removed]" in content


def test_handoff_keeps_attached_comments(tmp_path):
    source = change(
        make_t3(tmp_path / "source"),
        f"UPDATE {V2}context_handoffs SET payload_json = json_set(payload_json, "
        "'$.history.messages[0].attachedComments', 'Please rename this', "
        "'$.history.messages[0].attachedExcerpts', 'private terminal output')",
    )
    result, content = copied(source, tmp_path / "work", T3_RULES)
    assert b"Please rename this" in content
    assert b"private terminal output" not in content
    assert not result.new_names


def test_signin_in_cursor_key_bubble_header_and_map(tmp_path):
    source = signed_cursor(tmp_path / "source")
    _, content = copied(source, tmp_path / "work", CURSOR_RULES)
    assert VALUE.encode() not in content
    assert content.count(REMOVED.encode()) == 5
    assert b"bubble [removed] twice [removed]" in content
    no_trace(tmp_path / "work", VALUE)


def test_no_signin_in_archive_logs_or_state(home, job, capsys):
    signed_cursor(home / CURSOR)
    assert jsonl_backup.main() == 0
    assert b"bubble [removed] twice [removed]" in job.stored()[CURSOR_MEMBER]
    assert VALUE.encode() not in sent(job)
    assert VALUE not in str(capsys.readouterr())
    for folder in (job.staging, job.folder, job.log.parent, job.state.parent):
        no_trace(folder, VALUE)


def test_signin_forms_longest_first_floor_and_cut(tmp_path):
    source = make_cursor(tmp_path / "source")
    value = VALUE + ' /+?"é'
    forms = [
        value,
        json.dumps(value)[1:-1],
        quote(value, safe=""),
        quote_plus(value),
        base64.b64encode(value.encode()).decode(),
        base64.urlsafe_b64encode(value.encode()).decode().rstrip("="),
        value[:18],
    ]
    with closing(sqlite3.connect(source)) as db:
        db.execute("INSERT INTO ItemTable VALUES ('secret://tea', ?)", (json.dumps([value, VALUE, "kettle"]),))
        for number, form in enumerate(forms):
            bubble = {"bubbleId": "b", "text": f"kettle {form}"}
            db.execute("INSERT INTO cursorDiskKV VALUES (?, ?)", (f"bubbleId:test{number}", json.dumps(bubble)))
        db.commit()
    _, content = copied(source, tmp_path / "work", CURSOR_RULES)
    assert content.count(b'"text":"kettle [removed]"') == len(forms)
    assert not any(form.encode() in content for form in forms)


@pytest.mark.parametrize(
    "damage",
    [
        "DROP TABLE ItemTable",
        "ALTER TABLE ItemTable RENAME COLUMN value TO other",
        "INSERT INTO ItemTable VALUES ('cursorAuth/password', x'ff')",
    ],
)
def test_unreadable_signin_source_leaves_no_copy(tmp_path, damage, capsys):
    source = change(signed_cursor(tmp_path / "source"), damage)
    with pytest.raises(session_stores.LeftOut, match="sign-in") as failure:
        copied(source, tmp_path / "work", CURSOR_RULES)
    assert VALUE not in str(failure.value) + str(capsys.readouterr())
    assert not list((tmp_path / "work").iterdir())


def test_failure_mid_copy_leaves_no_bytes(tmp_path, monkeypatch):
    source = signed_cursor(tmp_path / "source")
    original = store_rules._Judge.kept

    def fail(self, *args):
        result = original(self, *args)
        if isinstance(result, str) and "twice" in result:
            raise session_stores.BackupTimeoutError("invented timeout")
        return result

    monkeypatch.setattr(store_rules._Judge, "kept", fail)
    with pytest.raises(session_stores.BackupTimeoutError):
        copied(source, tmp_path / "work", CURSOR_RULES)
    no_trace(tmp_path / "work", VALUE)


def _die_before_raw_unlink(source, scratch):
    import fcntl

    original = session_stores._copy_by_rules

    def stop(*args):
        original(*args)
        os.kill(os.getpid(), signal.SIGKILL)

    session_stores._copy_by_rules = stop
    with (scratch / ".jsonl-backup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        copied(source, scratch, CURSOR_RULES)


def test_next_start_removes_bytes_left_by_kill_before_work(tmp_path):
    source = signed_cursor(tmp_path / "source")
    scratch = tmp_path / "work"
    scratch.mkdir()
    child = multiprocessing.get_context("spawn").Process(target=_die_before_raw_unlink, args=(source, scratch))
    child.start()
    child.join(20)
    if child.is_alive():
        child.kill()
        child.join()
        pytest.fail("copy did not reach the intended stop")
    assert child.exitcode == -signal.SIGKILL
    [raw] = scratch.glob(".store-*/raw.db")
    assert VALUE.encode() in raw.read_bytes()
    assert VALUE.encode() not in raw.with_name("clean.db").read_bytes()

    @jsonl_backup._serialized_by_staging_dir
    def next_run(*, staging_dir):
        no_trace(staging_dir, VALUE)
        copied(source, staging_dir, CURSOR_RULES)

    next_run(staging_dir=scratch)
    no_trace(scratch, VALUE)


def test_count_kept_rows_once_even_with_multiple_hits(tmp_path, capsys):
    source = signed_cursor(tmp_path / "source")
    change(
        source,
        f"INSERT INTO cursorDiskKV VALUES ('other:skip', '{VALUE}')",
        f"""INSERT INTO cursorDiskKV VALUES ('bubbleId:drop', '{{"bubbleId":"b","text":"tea","unknown":"{VALUE}"}}')""",
    )
    scratch = tmp_path / "work"
    scratch.mkdir()
    counts = session_stores.count_signins(source, scratch, CURSOR_RULES, seconds=10)
    assert counts == {"finished": {"cursorDiskKV": {"rows": 8, "matched_rows": 3}}, "timed_out": False}
    assert VALUE not in str(capsys.readouterr())
    no_trace(scratch, VALUE)
    assert session_stores.count_signins(source, scratch, CURSOR_RULES, seconds=0) == {"finished": {}, "timed_out": True}


def test_deadline_reports_only_whole_tables(tmp_path, monkeypatch):
    source = make_t3(tmp_path / "source")
    scratch = tmp_path / "work"
    scratch.mkdir()
    original = session_stores.JsonKeeper.__call__
    now = 0

    def expire_during_messages(self, table, *args):
        nonlocal now
        if table == f"{V2}messages":
            now = 10
        return original(self, table, *args)

    monkeypatch.setattr(session_stores.JsonKeeper, "__call__", expire_during_messages)
    patch_clock(monkeypatch, session_stores, monotonic=lambda: now)
    counts = session_stores.count_signins(source, scratch, T3_RULES, seconds=5)
    assert counts == {"finished": {f"{V2}threads": {"rows": 1, "matched_rows": 0}}, "timed_out": True}
    assert not list(scratch.glob(".store-*"))
