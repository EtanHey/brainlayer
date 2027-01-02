"""The record of agents' questions: off by default, cleaned before a byte is written, never in the way.

Every key, password and number here is invented; the long ones are put together at run time.
"""

import asyncio
import contextlib
import errno
import fcntl
import hashlib
import importlib.util
import json
import logging
import multiprocessing
import os
import re
import socket
import stat
import subprocess
import sys
import threading
import time
from datetime import date, datetime, timedelta
from multiprocessing import resource_tracker
from pathlib import Path
from types import SimpleNamespace

import apsw
import pytest
from typer.testing import CliRunner

from brainlayer import brainbar_hybrid_helper, health_check, question_record, session_coverage
from brainlayer.backup_sources import iter_source_files, source_roots
from brainlayer.brainbar_hybrid_helper import HybridSearchHelper
from brainlayer.cli import app
from brainlayer.embed_service import HEALTH_CANARY_QUERY
from brainlayer.question_record import FILTERS, QuestionRecord
from brainlayer.watcher import JSONLWatcher, default_watch_roots
from tests._clock import patch_clock
from tests.test_secret_scrub_golden import _expand as written_out

FIXTURES = Path(__file__).parent / "fixtures"
TODAY = date.today()
NOTE_TEXT = "the words of a note"
NOTES = [f"manual-{number:016x}" for number in (1, 2)]
ANSWER = {
    "ok": True,
    "text": NOTE_TEXT,
    "metadata": {
        "ms": {"t": 12.5},
        "structuredContent": {
            "query": "q",
            "total": 2,
            "results": [{"chunk_id": note, "snippet": NOTE_TEXT} for note in NOTES],
        },
    },
}


def search(query="where is the harbour plan", **arguments):
    return {"method": "brain_search", "arguments": {"query": query, "num_results": 5, "source": "all", **arguments}}


class Today(date):
    @classmethod
    def today(cls):
        return TODAY


@pytest.fixture(autouse=True)
def one_day_long(monkeypatch):
    """A suite that runs over midnight keeps the day this file was loaded on, the last day of the switch."""
    monkeypatch.setattr(question_record, "date", Today)


@pytest.fixture(autouse=True)
def no_model_files_check(monkeypatch):
    """A helper checks the model's files on a thread after its first answer. Its late log line is not the recorder's."""
    monkeypatch.setattr("brainlayer.bge_folder.check_weights", lambda: None)


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    path = tmp_path / "brainlayer.env"
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(path))
    return path


@pytest.fixture
def switched_on(env_file):
    switch(env_file, "on")


def switch(env_file, to):
    time.sleep(0.02)  # On some systems the time of a file is up to a clock tick behind.
    env_file.write_text(f"BRAINLAYER_RECORD_QUESTIONS={to}\nBRAINLAYER_RECORD_QUESTIONS_UNTIL={TODAY}\n")


@pytest.fixture
def db_path(tmp_path):
    (tmp_path / "data").mkdir()
    return tmp_path / "data" / "brainlayer.db"


def rows(db_path):
    path = db_path.parent / "question-record" / "questions.ndjson"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def ask(record, *requests, answer=ANSWER):
    for request in requests:
        record.offer(request, answer)
    record._waiting.join()


def counts(db_path):
    found = question_record.status(db_path)
    totals = {"written": found["written"], "without_row": found["without_row"]["total"]}
    return {name: n for name, n in totals.items() if n}


def files(db_path):
    return {path.name: path.read_bytes() for path in (db_path.parent / "question-record").iterdir()}


# 1. Cleaned before it is written


# Invented values, put together here so that no scanner takes the file for a leak.
SHORT, WORDS, LETTERS = "hunter" + "2", "quiet winter " + "harbour", "qwhzxk" + "vbnmlp"
MIXED = "Synth3tic" + "Passw0rdAbcdEfghIj!@#$syntheticTail"
RANDOM = "".join(chr(97 + i * 7 % 26) + str(i * 3 % 10) + chr(65 + i * 11 % 26) for i in range(10))
PEM = "syntheticPemLine" + "One0123"
ID, ACCOUNT = "123456" + "782", "12-345-" + "678901"

# The rule has two lists (question_record.py). A word for a real secret or a personal number, anywhere: the
# whole row goes, also when the question only asks about the topic. A word that is ordinary in our work
# (token, key, code, ID, bearer): the row goes when a sign, a line end, a quote or something that looks like
# a value follows, or when the question ends in the word and a filter is set. All of them count as private.

# (a question that gives a value away, the parts of it that may be nowhere in the record)
GIVES = [
    (f"password: {SHORT} for the test box", [SHORT]),
    (f"the password is {SHORT}", [SHORT]),
    (f"the password is {WORDS}", ["quiet", "winter", "harbour"]),
    (f"DB_PASSWORD='{WORDS}' was it changed", ["quiet", "harbour"]),
    (f"password: '{WORDS}", ["quiet", "winter", "harbour"]),  # No closing quote.
    (f'password "{WORDS}', ["quiet", "winter", "harbour"]),
    (f"password:\n{WORDS}", ["quiet", "harbour"]),
    (f"the password\n{WORDS}", ["quiet", "harbour"]),
    (f"password - {WORDS}", ["quiet", "harbour"]),
    (f"the password for the test box is {WORDS}", ["quiet", "harbour"]),
    (f"password (test box): {WORDS}", ["quiet", "harbour"]),
    (f"the password was changed to {SHORT}", [SHORT]),
    (f"log in with password {SHORT}", [SHORT]),
    (f"**Password**: {WORDS}", ["quiet", "harbour"]),
    (f"pass\u200bword: {WORDS}", ["quiet", "harbour"]),
    (f"password\uff1a{WORDS}", ["quiet", "harbour"]),
    (f'{{"password": "{MIXED}"}}', [MIXED, "syntheticTail"]),
    (f'"{{\\"password\\": \\"{WORDS}\\"}}"', ["quiet", "harbour"]),
    (f"passphrase = {WORDS}", ["quiet", "harbour"]),
    (f"token: {LETTERS}", [LETTERS]),
    (f"token {LETTERS} does not work", [LETTERS]),
    (f"API_KEY_PROD={LETTERS}", [LETTERS]),
    (f"apiKey: {LETTERS}", [LETTERS]),
    (f"client secret is {LETTERS}", [LETTERS]),
    ("the code is 4821", ["4821"]),
    ("login code 482913 expired", ["482913"]),
    ("claude code 482913", ["482913"]),
    (f"Authorization: Bearer {SHORT}{SHORT}", [SHORT]),
    (f"bearer {LETTERS}", [LETTERS]),
    (f"סיסמה: {SHORT}", [SHORT]),
    (f"הסיסמה שלי היא {WORDS}", ["quiet", "harbour"]),
    ("הקוד הוא 4821", ["4821"]),
    ("קוד 482913 לא עובד", ["482913"]),
    (f"הטוקן:\n{LETTERS}", [LETTERS]),
    (f"clone https://demo:{SHORT}@example.invalid/x.git", [SHORT]),
    ("-----BEGIN SYNTHETIC " + f"PRIVATE KEY-----\n{PEM}\nand more", [PEM]),
    (f"ID {ID}", [ID]),
    (f"ID\n{ID}", [ID]),
    (f"his ID number is\n\n{ID}", [ID]),
    (f"ת.ז\n{ID}", [ID]),
    (f"bank account:\n{ACCOUNT}", [ACCOUNT, "678901"]),
    (f"חשבון בנק\n{ACCOUNT}", [ACCOUNT, "678901"]),
    ("password is 'new", ["'new"]),
    ("password\nnew", ["\nnew"]),
    ("ססמה: ענן כחול", ["ענן", "כחול"]),
    ("סיסמה: 'סלע לבן", ["סלע", "לבן"]),
    ("מספר חשבון\n557788", ["557788"]),
    ("token:\ncedar grove", ["cedar", "grove"]),
    ("the token\ncedar grove", ["cedar", "grove"]),
    ("the token\u2028cedar grove", ["cedar", "grove"]),
    ('the token "cedar grove"', ["cedar", "grove"]),
    ("the key - cedar grove", ["cedar", "grove"]),
    ("TOKEN_TEST=cedar", ["cedar"]),
    ("sessionId: cedar", ["cedar"]),
    ("the code? cedar grove", ["cedar", "grove"]),
    ("הקוד\nארז ירוק", ["ארז", "ירוק"]),
    (f"the token for the test box is now {LETTERS}", [LETTERS]),
    ("token value: 4821", ["4821"]),
    ("the code for the test box: 4821", ["4821"]),
]
# Questions that name a word of the first list and give nothing away. They go too.
TOPICS = [
    "where is the password policy",
    "where do we rotate the password",
    "do we keep the Passwort in 1Password",
    "how does secret_scrub.py:116 treat a short value",
    "how are ID numbers masked in the store",
    "which bank account formats does the mask know",
    "איפה מחליפים סיסמה",
    "איפה שומרים את הסיסמאות",
    *("dbPasswd", "the pass phrase", "passcodes", "two PINs", "a pin code", "credentials", "apiKey", "API-keys"),
    *("private_key", "identity number", "his passport", "myBankAccount", "accountNumber", "IBANs"),
    *("credit-card", "CVV2", "ססמא", "הססמת", "סודות", "הקוד הסודי", "תעודות זהות", 'הת"ז', "ת״ז", "בדרכון"),
    *("חשבון הבנק", "מספרי חשבון", "מס' חשבון", "כרטיסי אשראי", "מפתח פרטי"),
]
ABOUT = [
    "why the token is not accepted",
    "how did we decide the token budget for briefs",
    "how did we fix the token count",
    "which key decisions did we take on search",
    "which key indexes notes",
    "why is the primary key not unique",
    "does the cache key vary",
    "a key-value store for the watcher",
    "claude code hooks: which run first",
    "claude code 2.1.30 changed hooks",
    "exit code 75 from the test slot",
    "why did exit code 42 recur",
    "code review of the recorder",
    "bearer token authentication in the bridge",
    "ID of the note about harbour",
    "why was the model pinned with valid numbers",
    "למה עברנו לגיבוי יומי",
    "מתי בנינו את האינדקס",
    "איך מסודר היסוד של המאגר",
    "BrainBarHybridSingleFlightTests flaky",
    "com.brainlayer.throughput-watchdog.plist",
    "brainbar_hybrid_helper._MAX_BATCH_HELD_SECONDS why 5",
    "commit b5ee2aba8f00d1234567890abcdef1234567890a",
]
ABOUT_AT_THE_END = ["what is a token?", "איך סופרים טוקנים", "מה השתנה בקוד"]


def removed_by(before, after, marker):
    """What the checked-in ``after`` of a fixture has a marker for in ``before``."""
    pattern = "(.+?)".join(map(re.escape, re.split(marker, after)))
    parts = [part.strip('"') for part in re.fullmatch(pattern, before, re.DOTALL).groups()]
    # The same words can be a password in one place and a plain name in another, which stays.
    return [part for part in parts if part not in after]


def planted():
    """(question, the secrets in it): ``GIVES`` and the fixtures. The checked-in files say what is one, no scrubber."""
    for case in json.loads((FIXTURES / "secret_scrub/golden.json").read_text())["cases"]:
        before, after = (written_out(case[name]) for name in ("input", "expected_text"))
        if len(before) < 7_000:  # The recorder takes no longer ones.
            yield before, removed_by(before, after, r"\[REDACTED:\w+\]")
    for case in json.loads((FIXTURES / "personal_numbers/golden.json").read_text())["cases"]:
        # A number that JSON holds bare gets quotes with its marker.
        yield case["input"], removed_by(case["input"], case["output"], r'"\[personal-number\]"|\[personal-number\]')
    yield from GIVES
    yield f"what is {RANDOM} for", [RANDOM]


def everything_kept(monkeypatch, caplog, db_path, record):
    """Ask every planted question, in the question and in every filter: [(what came out for it, its secrets)].

    What comes out is every byte handed to the system, the rows as a reader sees them, the log and the status.
    """
    kept, real_write = [], os.write

    def write(fd, data):
        # A lock that an earlier test left behind can be cleared away on this thread. That line is Python's.
        python_only = fd == resource_tracker._resource_tracker._fd
        if threading.current_thread().name == "question-record" and not python_only:
            # The row's number and its time are ours, and can look like part of an invented number.
            kept.append(re.sub(r'"n":\d+,"asked_at":"[^"]*",', "", bytes(data).decode()))
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", write)
    found = []
    with caplog.at_level(logging.DEBUG):
        for text, secrets in planted():
            kept.clear()
            ask(record, search(text), *[search("an ordinary question", **{name: text}) for name in FILTERS])
            # A JSON text escapes quotes and Hebrew, so look at the values too.
            values = [str(value) for line in kept for value in walk(json.loads(line))]
            found.append(("\n".join([*kept, *values]), secrets))
    shown = [CliRunner().invoke(app, ["questions-record", "status", *more]).output for more in ([], ["--json"])]
    # Exempt only the configured day, once in each format. A second date can be a leak.
    shown[0] = shown[0].replace(f"Last day: {TODAY}\n", "", 1)
    shown[1] = shown[1].replace(f'"last_day": "{TODAY}"', "", 1)
    found.append(("\n".join([caplog.text, *shown]), [secret for _, secrets in found for secret in secrets]))
    return found


def walk(value):
    if isinstance(value, dict):
        for inner in value.values():
            yield from walk(inner)
    else:
        yield value


def leaks(found):
    return [secret for text, secrets in found for secret in secrets if secret in text]


def test_no_planted_secret_is_ever_written_logged_or_shown(monkeypatch, caplog, db_path, switched_on):
    monkeypatch.setenv("BRAINLAYER_DB", str(db_path))
    record = QuestionRecord(db_path)
    found = everything_kept(monkeypatch, caplog, db_path, record)
    record._hourly()
    assert len(found) > 400 and len(found[-1][1]) > 250
    assert leaks(found) == []
    seen = counts(db_path)
    assert seen["written"] > 200 and seen["without_row"] > 200
    assert seen["written"] + seen["without_row"] == (len(found) - 1) * (1 + len(FILTERS))  # None failed.


def test_a_lock_left_by_another_test_is_not_taken_for_a_row(monkeypatch, caplog, db_path, switched_on):
    monkeypatch.setenv("BRAINLAYER_DB", str(db_path))
    real_row = question_record._row

    def row_after_clearing_a_lock(asked):
        lock = multiprocessing.get_context("spawn").Lock()
        del lock
        return real_row(asked)

    monkeypatch.setattr(question_record, "_row", row_after_clearing_a_lock)
    monkeypatch.setitem(globals(), "planted", lambda: [("an ordinary question", [])])
    found = everything_kept(monkeypatch, caplog, db_path, QuestionRecord(db_path))
    assert "an ordinary question" in found[0][0] and "UNREGISTER" not in found[0][0]


FAULTS = ["not cleaned", "cleaned after writing", "only the question cleaned", "labels not looked for"]


@pytest.mark.parametrize("fault", FAULTS)
def test_the_leak_check_notices_a_broken_cleaning_step(monkeypatch, caplog, db_path, switched_on, fault):
    real_row, real_append = question_record._row, QuestionRecord._append
    monkeypatch.setenv("BRAINLAYER_DB", str(db_path))
    if fault == "only the question cleaned":
        monkeypatch.setattr(
            question_record, "_row", lambda asked: {**real_row({**asked, "filters": {}}), "filters": asked["filters"]}
        )
    elif fault == "labels not looked for":
        monkeypatch.setattr(question_record, "is_private", lambda text: False, raising=False)
    else:
        monkeypatch.setattr(question_record, "_row", lambda asked: asked)
    if fault == "cleaned after writing":

        def append_then_clean(self, row):
            real_append(self, row)
            path = db_path.parent / "question-record" / "questions.ndjson"
            lines = path.read_text().splitlines(keepends=True)
            try:
                cleaned = json.dumps(real_row(json.loads(lines[-1]))) + "\n"
            except getattr(question_record, "_Private", ValueError):
                cleaned = ""
            path.write_text("".join(lines[:-1]) + cleaned)

        monkeypatch.setattr(QuestionRecord, "_append", append_then_clean)
    some = [case for case in planted() if case[1]][::20] + GIVES[:5]
    monkeypatch.setitem(globals(), "planted", lambda: some)
    assert leaks(everything_kept(monkeypatch, caplog, db_path, QuestionRecord(db_path)))


@pytest.mark.parametrize("question, parts", GIVES)
def test_a_question_that_gives_a_value_is_not_kept_at_all(question, parts, db_path, switched_on):
    assert all(part in question for part in parts)
    record = QuestionRecord(db_path)
    ask(record, search(question), search("an ordinary question", tag=question))
    assert record._pending.total() == 2 and not counts(db_path)
    assert rows(db_path) == []


@pytest.mark.parametrize("question", TOPICS)
def test_a_question_that_names_a_secret_is_not_kept_either(question, db_path, switched_on):
    record = QuestionRecord(db_path)
    ask(record, search(question), search("an ordinary question", tag=question))
    assert (record._pending.total(), rows(db_path)) == (2, [])


@pytest.mark.parametrize("question", [*ABOUT, *ABOUT_AT_THE_END])
def test_an_ordinary_question_stays_as_asked(question, db_path, switched_on):
    ask(QuestionRecord(db_path), search(question, date_from="2026-12-20"), search(question, project="brainlayer"))
    kept = [question] if question in ABOUT_AT_THE_END else [question] * 2
    assert [row["query"] for row in rows(db_path)] == kept


@pytest.mark.parametrize(
    "question, filters",
    [
        ("vault password", {"tag": "amber meadow"}),
        ("הסיסמה", {"tag": "ענן כחול"}),
        ("my ID", {"tag": "554433221"}),
        ("what was his ID", {"tag": ID}),
        ("the ID of the guest", {"tag": ID}),
        ("which token", {"project": "amber meadow"}),
        ("the recovery code?", {"importance_min": 5, "content_class": "amber meadow"}),
        ("the key", {"date_from": "amber meadow"}),
        ("an ordinary question", {"tag": "secret='blue pond"}),
    ],
)
def test_a_label_in_the_question_and_its_value_in_a_filter_is_not_written(question, filters, db_path, switched_on):
    record = QuestionRecord(db_path)
    ask(record, search(question, **filters))
    assert (record._pending.total(), rows(db_path)) == (1, [])


def test_a_failed_cleaning_step_writes_nothing_and_is_counted(monkeypatch, caplog, db_path, switched_on):
    def fail(text):
        raise ValueError(f"cannot clean {text}")

    monkeypatch.setattr(question_record, "clean", fail)
    record = QuestionRecord(db_path)
    ask(record, search("harbour plan"), search("harbour plan two"))
    assert rows(db_path) == []
    assert record._pending == {"answered|1-2|no": 2} and not counts(db_path)
    assert [entry.getMessage() for entry in caplog.records] == ["question record: ValueError"]


def test_personal_numbers_go_even_while_the_store_keeps_them(monkeypatch, db_path, switched_on):
    monkeypatch.setenv("BRAINLAYER_MASK_PERSONAL_NUMBERS", "off")
    record = QuestionRecord(db_path)
    ask(record, search(f"ID {ID}"))
    assert record._pending.total() == 1


def test_only_what_has_the_shape_of_a_note_id_is_kept_as_one(db_path, switched_on):
    good = [
        *NOTES,
        "brainbar-0a1b2c3d-4e5",
        "rt-971c792c-f1933e1e0fdf7070",
        "rt2-0123456789ab-0123456789abcdef",
        "/Notes/demo/deep/0a1b.jsonl:204",
    ]
    bad = [f"password {SHORT}", LETTERS, f"/x/password={SHORT}.jsonl:1", f"/x/password-{SHORT}/a.jsonl:1", ID, None]
    found = {"results": [{"chunk_id": one} for one in [*good, *bad]]}
    ask(QuestionRecord(db_path), search(), answer={"ok": True, "metadata": {"structuredContent": found}})
    (row,) = rows(db_path)
    assert (row["returned"], row["ids"], row["ids_left_out"]) == (len(good) + len(bad), good, len(bad))


# 2. The switch


@pytest.mark.parametrize(
    "lines, state",
    [
        (None, "off"),
        ("", "off"),
        ("BRAINLAYER_RECORD_QUESTIONS_UNTIL={today}", "off"),
        ("BRAINLAYER_RECORD_QUESTIONS=on", "no last day"),
        ("BRAINLAYER_RECORD_QUESTIONS=on\nBRAINLAYER_RECORD_QUESTIONS_UNTIL=soon", "no last day"),
        ("BRAINLAYER_RECORD_QUESTIONS=on\nBRAINLAYER_RECORD_QUESTIONS_UNTIL=2099-02-30", "no last day"),
        ("BRAINLAYER_RECORD_QUESTIONS=on\nBRAINLAYER_RECORD_QUESTIONS_UNTIL=20991231", "no last day"),
        ("BRAINLAYER_RECORD_QUESTIONS=onn\nBRAINLAYER_RECORD_QUESTIONS_UNTIL={today}", "off"),
        ("BRAINLAYER_RECORD_QUESTIONS=on\nBRAINLAYER_RECORD_QUESTIONS_UNTIL={yesterday}", "ended"),
        ("BRAINLAYER_RECORD_QUESTIONS=on\nBRAINLAYER_RECORD_QUESTIONS_UNTIL={today}", "recording"),
        ("export BRAINLAYER_RECORD_QUESTIONS='on'\nBRAINLAYER_RECORD_QUESTIONS_UNTIL=\"{tomorrow}\"", "recording"),
    ],
)
def test_records_only_with_the_switch_and_a_last_day_to_come(env_file, db_path, lines, state):
    if lines is not None:
        day = timedelta(days=1)
        env_file.write_text(lines.format(today=TODAY, yesterday=TODAY - day, tomorrow=TODAY + day))
    ask(QuestionRecord(db_path), search())
    assert len(rows(db_path)) == (state == "recording")
    assert (db_path.parent / "question-record").exists() == (state == "recording")
    assert question_record.status(db_path)["state"] == state


def test_the_env_file_is_followed_without_a_restart_and_wins_over_the_environment(env_file, db_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_RECORD_QUESTIONS", "on")
    monkeypatch.setenv("BRAINLAYER_RECORD_QUESTIONS_UNTIL", str(TODAY))
    record = QuestionRecord(db_path)
    ask(record, search("no file, so nobody can say since when"))
    env_file.write_text("")
    ask(record, search("by the environment"))
    env_file.write_text("BRAINLAYER_RECORD_QUESTIONS=off\n")
    ask(record, search("switched off"))
    env_file.write_text("BRAINLAYER_RECORD_QUESTIONS=on\n")
    ask(record, search("on again"))
    assert [row["query"] for row in rows(db_path)] == ["by the environment", "on again"]


def test_an_env_file_that_cannot_be_read_records_nothing(env_file, db_path, monkeypatch, caplog):
    monkeypatch.setenv("BRAINLAYER_RECORD_QUESTIONS", "on")
    monkeypatch.setenv("BRAINLAYER_RECORD_QUESTIONS_UNTIL", str(TODAY))
    env_file.mkdir()
    ask(QuestionRecord(db_path), search(), search())
    assert rows(db_path) == []
    assert len(caplog.records) == 1
    assert question_record.status(db_path)["state"].startswith("off: the env file cannot be read")


@pytest.fixture
def busy_folder(db_path, monkeypatch):
    """Another helper has the folder. ``reached`` is set once the writer waits for it."""
    real, reached, held = fcntl.flock, threading.Event(), []

    def take():
        held.append(os.open(db_path.parent / "question-record", os.O_RDONLY))
        real(held[0], fcntl.LOCK_EX)

        def flock(fd, how):
            reached.set()
            return real(fd, how)

        monkeypatch.setattr(question_record.fcntl, "flock", flock)

    yield SimpleNamespace(take=take, reached=reached, free=lambda: real(held[0], fcntl.LOCK_UN))
    for fd in held:
        os.close(fd)


class Tomorrow(date):
    @classmethod
    def today(cls):
        return TODAY + timedelta(days=1)


def come_to_the_end(end, env_file, monkeypatch):
    if end == "midnight":
        monkeypatch.setattr(question_record, "date", Tomorrow)
    else:
        switch(env_file, "off")
    if end == "off and on again":
        switch(env_file, "on")


ENDS = pytest.mark.parametrize("end", ["switched off", "off and on again", "midnight"])


@ENDS
def test_a_question_that_waits_for_the_folder_is_not_written_after_the_end(
    end, env_file, switched_on, db_path, busy_folder, monkeypatch
):
    record = QuestionRecord(db_path)
    ask(record, search("before"), search(_unrecorded=True))
    before = files(db_path)
    busy_folder.take()
    record.offer(search("waiting"), ANSWER)
    record.offer(search(_unrecorded=True), ANSWER)
    assert busy_folder.reached.wait(10)
    come_to_the_end(end, env_file, monkeypatch)
    busy_folder.free()
    record._waiting.join()
    assert files(db_path) == before


@ENDS
@pytest.mark.parametrize("step", ["_read_periods", "_write_all"])
def test_the_counts_are_not_replaced_after_the_end(step, end, env_file, switched_on, db_path, monkeypatch):
    record, real = QuestionRecord(db_path), getattr(question_record, step)
    ask(record, search("before"), search(_unrecorded=True))
    before = files(db_path)

    def and_then_it_ends(*given):
        found = real(*given)
        come_to_the_end(end, env_file, monkeypatch)
        return found

    monkeypatch.setattr(question_record, step, and_then_it_ends)
    ask(record, *[search(_unrecorded=True)] * 4)
    record._hourly()
    assert files(db_path) == before  # No new counts and no temporary file.


@ENDS
def test_a_torn_row_is_not_cut_off_after_the_end(end, env_file, switched_on, db_path, monkeypatch):
    ask(QuestionRecord(db_path), search("before"))
    with open(db_path.parent / "question-record/questions.ndjson", "a") as file:
        file.write('{"n":2,"query":"half a')
    before, real = files(db_path), getattr(question_record, "_whole_rows", None)

    def and_then_it_ends(fd):
        found = real(fd)
        come_to_the_end(end, env_file, monkeypatch)
        return found

    monkeypatch.setattr(question_record, "_whole_rows", and_then_it_ends, raising=False)
    ask(QuestionRecord(db_path), search("after a long look through the file"))
    assert files(db_path) == before


@pytest.mark.parametrize("how", ["written", "moved in with an old date"])
def test_a_search_that_began_while_it_was_off_is_not_recorded(how, helper, env_file, db_path, monkeypatch):
    switch(env_file, "off")

    def switched_on_meanwhile(request):
        switch(env_file, "on")
        if how != "written":
            os.utime(env_file, (1_000_000_000, 1_000_000_000))
        return ANSWER

    with monkeypatch.context() as patch:
        patch.setattr(helper, "_handle_request", switched_on_meanwhile)
        reply_of(helper, search("asked while it was off"))
    reply_of(helper, search("asked after"))
    helper._question_record._waiting.join()
    assert [row["query"] for row in rows(db_path)] == ["asked after"]


def test_what_waited_while_it_was_off_is_not_recorded_or_counted_later(env_file, db_path, monkeypatch):
    switch(env_file, "off")
    at_work, go_on, real_read = threading.Event(), threading.Event(), question_record._Settings.read

    def read(self):
        if threading.current_thread().name == "question-record":
            at_work.set()
            go_on.wait(10)
        return real_read(self)

    monkeypatch.setattr(question_record._Settings, "read", read)
    record = QuestionRecord(db_path)
    for _ in range(question_record.MAX_WAITING + 10):  # The last ones find the queue full.
        record.offer(search("asked while it was off"), ANSWER)
    switch(env_file, "on")
    go_on.set()
    record._waiting.join()
    assert list(db_path.parent.iterdir()) == []
    ask(record, search("asked after"))
    assert [row["query"] for row in rows(db_path)] == ["asked after"]
    assert counts(db_path) == {"written": 1}


def test_a_count_that_could_not_be_written_is_forgotten_with_the_next_change(
    db_path, env_file, switched_on, monkeypatch
):
    record = QuestionRecord(db_path)
    with monkeypatch.context() as patch:
        no_space(patch, None)
        ask(record, search("one"), search("two"))
    switch(env_file, "on")
    ask(record, search("three"))
    assert counts(db_path) == {"written": 1}


def test_a_file_from_the_future_records_nothing(env_file, switched_on, db_path):
    os.utime(env_file, (time.time() + 60,) * 2)
    ask(QuestionRecord(db_path), search())
    assert list(db_path.parent.iterdir()) == []


def test_no_folder_is_made_for_a_question_that_was_waiting_at_the_end(env_file, switched_on, db_path, monkeypatch):
    at_work, go_on, real_row = threading.Event(), threading.Event(), question_record._row

    def row(asked):
        at_work.set()
        return go_on.wait(10) and real_row(asked)

    monkeypatch.setattr(question_record, "_row", row)
    record = QuestionRecord(db_path)
    record.offer(search("being cleaned"), ANSWER)
    record.offer(search("in the queue"), ANSWER)
    assert at_work.wait(10)
    switch(env_file, "off")
    go_on.set()
    record._waiting.join()
    assert list(db_path.parent.iterdir()) == []


def test_while_it_is_off_nothing_is_kept_for_later(env_file, db_path, caplog):
    record = QuestionRecord(db_path)
    ask(record, search("harbour plan"), search("harbour " * 1_001), search(_unrecorded=True))
    assert (record._waiting.qsize(), dict(record._pending)) == (0, {})
    assert caplog.records == []
    switch(env_file, "on")
    ask(record, search("on again"))
    assert counts(db_path) == {"written": 1}


# 4. Never in the way


@pytest.fixture
def helper(tmp_path, db_path, monkeypatch):
    helper = HybridSearchHelper(tmp_path / "h.sock", db_path)
    monkeypatch.setattr(helper, "_handle_request", lambda request: ANSWER)
    return helper


def reply_of(helper, request):
    ours, theirs = socket.socketpair()
    with ours, theirs:
        ours.settimeout(5)
        helper._answer(theirs, request)
        theirs.shutdown(socket.SHUT_WR)
        return b"".join(iter(lambda: ours.recv(65536), b""))


def test_the_answer_leaves_first_and_is_the_same_byte_for_byte(helper, db_path, env_file, monkeypatch):
    off = reply_of(helper, search())
    switch(env_file, "on")
    go_on, sent_before = threading.Event(), []
    real_row, real_offer = question_record._row, QuestionRecord.offer
    monkeypatch.setattr(question_record, "_row", lambda asked: go_on.wait(10) and real_row(asked))

    ours, theirs = socket.socketpair()

    def offer(self, *taken):
        sent_before.append(ours.recv(65536))
        real_offer(self, *taken)

    monkeypatch.setattr(QuestionRecord, "offer", offer)
    with ours, theirs:
        ours.settimeout(5)
        helper._answer(theirs, search())
    assert sent_before == [off]  # The client had all of it before the recorder was called.
    monkeypatch.setattr(QuestionRecord, "offer", real_offer)
    started = time.monotonic()
    assert {reply_of(helper, search()) for _ in range(question_record.MAX_WAITING + 10)} == {off}
    assert time.monotonic() - started < 5  # The writer was held the whole time.
    assert rows(db_path) == []
    go_on.set()
    helper._question_record._waiting.join()
    ask(helper._question_record, search())
    # The one being written, MAX_WAITING in the queue and the one after; the other 10 found it full.
    helper._question_record._hourly()
    assert counts(db_path) == {"written": question_record.MAX_WAITING + 2, "without_row": 10}


def test_settings_that_cannot_be_read_hold_no_search(helper, db_path, switched_on, monkeypatch):
    """A disk that hangs: neither this answer nor the next one waits for it."""
    go_on, read_on, real_read = threading.Event(), set(), question_record._Settings.read

    def read(self):
        read_on.add(threading.current_thread().name)
        go_on.wait(10)
        return real_read(self)

    monkeypatch.setattr(question_record._Settings, "read", read)
    started = time.monotonic()
    assert reply_of(helper, search("first")) == reply_of(helper, search("second"))
    assert time.monotonic() - started < 5
    go_on.set()
    helper._question_record._waiting.join()
    assert read_on == {"question-record"}
    assert [row["query"] for row in rows(db_path)] == ["first", "second"]


def no_space(monkeypatch, folder):
    def write(fd, data):
        raise OSError(errno.ENOSPC, f"no space for {data!r}")

    monkeypatch.setattr(question_record.os, "write", write)


def half_a_line(monkeypatch, folder):
    real = os.write
    monkeypatch.setattr(question_record.os, "write", lambda fd, data: real(fd, data[: len(data) // 2]))


def no_parent(monkeypatch, folder):
    folder.parent.rename(folder.parent.with_name("gone"))


def linked_folder(monkeypatch, folder):
    folder.parent.with_name("elsewhere").mkdir(mode=0o700)
    folder.symlink_to(folder.parent.with_name("elsewhere"))


def linked_file(monkeypatch, folder):
    folder.mkdir(mode=0o700)
    (folder / "questions.ndjson").symlink_to(folder.parent / "victim")


def second_name(monkeypatch, folder):
    folder.mkdir(mode=0o700)
    (folder / "questions.ndjson").touch(mode=0o600)
    os.link(folder / "questions.ndjson", folder.parent / "second")


def open_to_others(monkeypatch, folder):
    folder.mkdir()
    folder.chmod(0o755)


def readable_file(monkeypatch, folder):
    folder.mkdir(mode=0o700)
    (folder / "questions.ndjson").touch()
    (folder / "questions.ndjson").chmod(0o644)


def a_pipe(monkeypatch, folder):
    folder.mkdir(mode=0o700)
    os.mkfifo(folder / "questions.ndjson", 0o600)


@pytest.mark.parametrize(
    "trouble",
    [no_space, half_a_line, no_parent, linked_folder, linked_file, second_name, open_to_others, readable_file, a_pipe],
)
def test_trouble_with_the_file_costs_the_question_and_one_log_line(
    trouble, helper, db_path, switched_on, monkeypatch, caplog
):
    (db_path.parent / "victim").touch(mode=0o600)  # Private, so only the link itself is wrong.
    trouble(monkeypatch, db_path.parent / "question-record")
    expected = json.dumps(ANSWER, separators=(",", ":")).encode() + b"\n"
    for _ in range(3):
        assert reply_of(helper, search("harbour plan")) == expected
        helper._question_record._waiting.join()
    monkeypatch.undo()
    lines = [entry.getMessage() for entry in caplog.records]
    assert lines and len(lines) == len(set(lines)) <= 2  # The question's, and the counts file's if it failed too.
    assert "harbour" not in caplog.text
    for path in db_path.parent.parent.rglob("*"):
        assert not path.is_file() or path.name == "brainlayer.env" or b"harbour" not in path.read_bytes()


def test_a_question_that_cannot_be_taken_never_raises_into_the_search(db_path, switched_on, caplog):
    record = QuestionRecord(db_path)
    record.offer(search("harbour " * 1_001), ANSWER)  # Too long.
    record.offer(search("harbour plan"), {"ok": True, "metadata": {"structuredContent": {"results": ["harbour"]}}})
    record.offer({"method": "brain_search", "arguments": ["harbour"]}, ANSWER)
    ask(record, search("a plain one"))
    assert [row["query"] for row in rows(db_path)] == ["a plain one"]
    assert counts(db_path) == {"written": 1}
    assert record._pending == {"answered|1-2|no": 2, "not known|not known|not known": 1}
    assert "harbour" not in caplog.text
    assert {entry.threadName for entry in caplog.records} == {"question-record"}  # A log is a file too.


def test_failed_writes_wait_in_the_pool_until_the_next_hour(db_path, switched_on, monkeypatch):
    record = QuestionRecord(db_path)
    with monkeypatch.context() as patch:
        no_space(patch, None)
        ask(record, search("one"), search("two"))
    ask(record, search("three"))
    assert counts(db_path) == {"written": 1}
    ask(record, *[search(_unrecorded=True)] * 3)
    record._hourly()
    assert counts(db_path) == {"written": 1, "without_row": 5}


# 5. The file


def test_the_folder_and_the_file_are_private_from_the_first_byte(db_path, switched_on, monkeypatch):
    seen, real_open = [], os.open

    def spy(path, flags, mode=0o777, **where):
        fd = real_open(path, flags, mode, **where)
        if threading.current_thread().name == "question-record":
            seen.append((str(path), stat.S_IMODE(os.fstat(fd).st_mode)))
        return fd

    monkeypatch.setattr(question_record.os, "open", spy)
    before = os.umask(0)
    try:
        ask(QuestionRecord(db_path), search(), search(**{question_record.UNRECORDED: True}))
    finally:
        os.umask(before)
    folder = db_path.parent / "question-record"
    assert {mode for path, mode in seen if path == str(folder)} == {0o700}
    assert {mode for path, mode in seen if path != str(folder)} == {0o600}
    assert {path.name for path in folder.iterdir()} == {"questions.ndjson"}


@pytest.mark.parametrize("whole", [0, 1])
def test_the_next_row_is_whole_after_a_crash_in_the_middle_of_one(whole, db_path, switched_on):
    for _ in range(whole):
        ask(QuestionRecord(db_path), search("before the crash"))
    path = db_path.parent / "question-record" / "questions.ndjson"
    path.parent.mkdir(mode=0o700, exist_ok=True)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "w") as file:
        file.write('{"n":2,"asked_at":"2026-12-29T10:00:00+02:00","query":"half a')
    assert question_record.status(db_path)["written"] == whole
    record = QuestionRecord(db_path)
    ask(record, search("after the crash"), search("and one more"))
    expected = ["before the crash"] * whole + ["after the crash", "and one more"]
    assert [(row["n"], row["query"]) for row in rows(db_path)] == list(enumerate(expected, 1))
    assert counts(db_path) == {"written": whole + 2}
    assert record._pending == {"not known|not known|not known": 1}


def test_it_stops_at_its_size_limit_and_counts(db_path, switched_on, monkeypatch):
    assert question_record.MAX_BYTES == 50_000_000
    record = QuestionRecord(db_path)
    ask(record, search())
    path = db_path.parent / "question-record" / "questions.ndjson"
    monkeypatch.setattr(question_record, "MAX_BYTES", path.stat().st_size * 2 + 5)
    ask(record, search(), search(), search())
    assert counts(db_path) == {"written": 2}
    assert record._pending == {"answered|1-2|no": 2}
    assert path.stat().st_size <= question_record.MAX_BYTES


def test_no_backup_and_no_watcher_takes_it(switched_on):
    home = Path(os.environ["HOME"])
    store = home / ".local/share/brainlayer"
    store.mkdir(parents=True, exist_ok=True)
    ask(QuestionRecord(store / "brainlayer.db"), search('{"role": "user", "content": "x"}'))
    assert len(rows(store / "brainlayer.db")) == 1
    session = home / ".claude/projects/demo/session.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text('{"type": "user"}\n')

    backed_up = [str(source.path) for source in iter_source_files(source_roots(home))]
    assert backed_up == [str(session)]
    watcher = JSONLWatcher(
        watch_roots=default_watch_roots(home=home), registry_path=home / "offsets.json", on_flush=lambda entries: None
    )
    assert watcher._discover_jsonl_files() == [str(session)]
    # The nightly search for agent tools the backup misses must not turn red over it either.
    assert "brainlayer" not in str(session_coverage.measure({}, home=home)["uncovered"])


@pytest.mark.skipif(sys.platform != "darwin", reason="Time Machine")
def test_time_machine_leaves_it_out(db_path, switched_on):
    ask(QuestionRecord(db_path), search())
    folder = db_path.parent / "question-record"
    said = subprocess.run(["/usr/bin/xattr", "-px", "com.apple.metadata:com_apple_backup_excludeItem", folder],
                          capture_output=True, text=True, check=True).stdout  # fmt: skip
    assert b"com.apple.backupd" in bytes.fromhex(said)


# 6. Only real work


@pytest.mark.parametrize(
    "request_",
    [
        search(_unrecorded=True),
        search(HEALTH_CANARY_QUERY, num_results=1),
        search("BrainLayer harness convergence probe"),
    ],
    ids=["marked", "health check", "harness probe"],
)
def test_measuring_runs_and_the_health_check_are_left_out_and_counted(request_, db_path, switched_on):
    record = QuestionRecord(db_path)
    ask(record, request_)
    assert record._pending == {"answered|1-2|no": 1} and not counts(db_path)


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(f"{path.stem}_of_record", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_what_the_harness_probe_lets_an_agent_ask_is_left_out(db_path, switched_on):
    record = QuestionRecord(db_path)
    ask(record, search(script("harness_probe_contract.py").QUERY))
    assert record._pending == {"answered|1-2|no": 1} and not counts(db_path)


def test_the_transport_smoke_sends_the_mark(monkeypatch, tmp_path):
    smoke, asked = script("smoke/repogolem_mcp_transport_smoke.py"), {}

    @contextlib.asynccontextmanager
    async def client(server):
        yield None, None

    class Session:
        def __init__(self, *_):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def initialize(self):
            pass

        async def list_tools(self):
            return SimpleNamespace(tools=[SimpleNamespace(name=name) for name in ("brain_search", "brain_store")])

        async def call_tool(self, name, arguments, meta=None):
            asked[name] = meta
            return SimpleNamespace(content=[], is_error=False)

    monkeypatch.setattr(smoke, "stdio_client", client)
    monkeypatch.setattr(smoke, "ClientSession", Session)
    result = asyncio.run(smoke.smoke_context("demo", cwd=tmp_path, timeout=5, live_store=False))
    assert result["status"] == "PASS"
    assert asked["brain_search"] == {"brainlayer/unrecorded": True}


def test_the_health_check_sends_the_mark_whatever_word_it_asks(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(health_check, "_brainbar_request", lambda path, request, timeout: sent.append(request) or {})
    health_check.send_brainbar_search_canary(tmp_path / "b.sock", "harbour", 1.0)
    assert sent[0]["params"]["arguments"] == {"query": "harbour", "num_results": 1}
    assert sent[0]["params"].get("_meta") == {"brainlayer/unrecorded": True, "brainlayer/timing": True}


def test_the_mark_never_reaches_the_search(tmp_path, monkeypatch):
    asked = []

    async def brain_search(**arguments):
        asked.append(arguments)
        return [], {"total": 0, "results": []}

    monkeypatch.setattr("brainlayer.mcp.search_handler._brain_search", brain_search)
    helper = HybridSearchHelper(tmp_path / "h.sock", tmp_path / "t.db")
    for request in (search(), search(_unrecorded=True)):
        helper._handle_request(request)
    assert asked[0] == asked[1]


def test_a_test_cannot_write_beside_the_real_store(switched_on, caplog):
    real = Path(os.environ["BRAINLAYER_TEST_PROTECTED_HOME"]) / ".local/share/brainlayer/brainlayer.db"
    ask(QuestionRecord(real), search())
    assert [entry.getMessage() for entry in caplog.records] == ["question record: RuntimeError"]
    with pytest.raises(RuntimeError, match="during pytest"):
        question_record.folder_of(real)


@pytest.mark.parametrize("method", ["status", "embed_query", "embed_passages"])
def test_other_requests_are_not_questions(method, db_path, switched_on):
    ask(QuestionRecord(db_path), {"method": method, "query": "x"}, ValueError("bad json"), None)
    assert question_record.status(db_path)["written"] == 0
    assert counts(db_path) == {}


# The row


def test_a_row_holds_what_the_rules_name_and_nothing_of_a_note(db_path, switched_on):
    ask(
        QuestionRecord(db_path),
        search("harbour plan", project="demo", tag="t", importance_min=7, date_from="2026-12-20", detail="full"),
    )
    cut = {**ANSWER, "metadata": {**ANSWER["metadata"], "ms": {"ftsInterrupted": 1}}}
    ask(QuestionRecord(db_path), search("second"), answer=cut)  # A new helper goes on counting.
    first, second = rows(db_path)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", first.pop("asked_at"))
    assert first == {
        "n": 1,
        "query": "harbour plan",
        "filters": {"project": "demo", "tag": "t", "importance_min": 7, "date_from": "2026-12-20"},
        "returned": 2,
        "returned_known": True,
        "ids": NOTES,
        "ids_left_out": 0,
        "answer": "answered",
        "cut": False,
        "degraded": False,
        "describes": "the search helper's answer; whether it reached the agent is not known",
    }
    assert (second["n"], second["cut"], second.get("answer"), second.get("degraded")) == (2, True, "answered", False)
    assert NOTE_TEXT not in (db_path.parent / "question-record/questions.ndjson").read_text()


def structured(**found):
    return {"ok": True, "metadata": {"structuredContent": {"results": [], "total": 0, **found}}}


@pytest.mark.parametrize(
    "answer, expected",
    [
        (structured(), (0, False, "answered")),
        ({"ok": True, "text": "words only", "metadata": {}}, (None, False, "answered")),
        ({"ok": False, "error": "SQLError"}, (None, None, "failed")),
        # A refused request. Its text is not read: it can say anything, also "timeout".
        ({"ok": True, "isError": True, "text": "a timeout", "metadata": {"ms": {}}}, (None, None, "failed")),
    ],
)
def test_a_number_that_is_not_known_is_never_a_zero(answer, expected, db_path, switched_on):
    ask(QuestionRecord(db_path), search(), answer=answer)
    (row,) = rows(db_path)
    assert (row["returned"], row["cut"], row.get("answer")) == expected
    assert row.get("returned_known") == (expected[0] is not None)


# Every route of the search, through the helper as BrainBar asks it. The answers below are written down as
# expected on the wire, independently of the outcomes recorded for each lookup.

FOUND = [
    {
        "project": "demo",
        "intent": "deciding",
        "importance": 8,
        "created_at": "2026-12-20T10:00:00Z",
        "content_type": "note",
        "source_file": "/demo/harbour.md",
        "tags": ["harbour"],
    },
    {"project": "demo", "intent": "debugging", "importance": 4},
]


class NotesStore:
    """Just enough of a store. ``faults`` names the calls that raise."""

    def __init__(self, hits, faults):
        self.timeline_error = faults.get("timeline")
        self.hits = hits
        for name in ("hybrid_search", "get_file_regression"):
            if name in faults:
                setattr(self, name, raising(faults[name]))

    def has_chunks(self):
        return True

    def hybrid_search(self, **_):
        return {
            "ids": [NOTES[: self.hits]],
            "documents": [[NOTE_TEXT] * self.hits],
            "metadatas": [FOUND[: self.hits]],
            "distances": [[0.25, None][: self.hits]],
        }

    def enrich_results_with_session_context(self, results):
        return results

    def get_file_timeline(self, *_, **__):
        if self.timeline_error:  # Recall reads the timeline again.
            error, self.timeline_error = self.timeline_error, None
            raise error
        return []

    def get_file_regression(self, *_, **__):
        return {"timeline": [], "last_success": None, "changes_after": []}


def raising(error):
    def fail(*_, **__):
        raise error

    return fail


def says(text, found=None, error=False):
    """The helper's answer, byte for byte, without its timings."""
    reply = {"ok": True, "text": text, "metadata": {"ms": {}}}
    if found is not None:
        reply["metadata"]["structuredContent"] = found
    if error:
        reply["isError"] = True
    return json.dumps(reply, separators=(",", ":")).encode() + b"\n"


LINES = f"- [2026-12-20] (demo) **{NOTE_TEXT}**", f"- (demo) {NOTE_TEXT}"
RECALL, THINK, CONTEXT = "history of harbour", "how did i build the harbour", "where was i with the harbour"
FILE, BROKEN, RANKED = "harbour.py", "harbour.py broken", "harbour plan"
NO_CONTEXT = "No recent session context available."
NO_RECALL, NO_THINK = "No recall data found for '{}'.", "No relevant memories found."
FACT = {"relation": "has", "source": "Harbour", "target": "a plan", "description": "", "score": 0.5}
FACTS = '## Search results for "harbour plan" - 0 of 0 shown\n\n### KG Facts for Harbour\n- Harbour has a plan'
KG_REASON = "embedding_or_model"


def recalled(target):
    return f"## Recall: {target}\n\n\n### Related Knowledge\n{LINES[0]}\n{LINES[1]}"


def thought(query):
    return (
        f"## Relevant Memories for: {query}\n\n### Decisions & Design\n{LINES[0]}\n"
        f"\n### Related Bugs & Fixes\n{LINES[1]}\n\n*2 memories retrieved*"
    )


def memory(which, **more):
    found = FOUND[which]
    item = {"content": NOTE_TEXT, "intent": found["intent"], "importance": found["importance"], "project": "demo"}
    return {**item, **more, **({} if which else {"date": "2026-12-20"})}


def recall_found(*chunks):
    return {"target": RECALL, "file_history": [], "related_chunks": list(chunks), "session_summaries": []}


def think_found(decisions=(), bugs=()):
    total = len(decisions) + len(bugs)
    parts = {"decisions": list(decisions), "patterns": [], "bugs": list(bugs), "context": []}
    return {"query": THINK, "total": total, **parts}


def ranked_found(results=(), mode="hybrid", **more):
    return {"query": RANKED, "total": len(results), "results": list(results), "search_mode": mode, **more}


HITS = [
    {
        "chunk_id": NOTES[0],
        "score": 0.75,
        "project": "demo",
        "date": "2026-12-20",
        "source_file": "/demo/harbour.md",
        "importance": 8,
        "tags": ["harbour"],
        "snippet": NOTE_TEXT,
    },
    {
        "chunk_id": NOTES[1],
        "score": 0,
        "project": "demo",
        "source_file": "unknown",
        "importance": 4,
        "snippet": NOTE_TEXT,
    },
]
HITS_TEXT = (
    f'## Search results for "harbour plan" - 2 of 2 shown\n\n### 1. {NOTE_TEXT}\n- Source: harbour.md\n'
    f"- Date: 2026-12-20\n- Preview: {NOTE_TEXT}\n\n### 2. {NOTE_TEXT}\n- Source: unknown\n"
    f"- Date: unknown\n- Preview: {NOTE_TEXT}"
)


def fallback(reason):
    return f"Search mode: FTS fallback ({reason}); vector embedding was skipped."


def fallback_found(reason, results=(), **more):
    return ranked_found(results, "fts_fallback", fallback_reason=reason, degraded=True, **more)


FULL, STOPPED = RuntimeError("disk is full"), apsw.InterruptError("interrupted")
LATE, NO_MODEL = TimeoutError("timed out"), RuntimeError("no model")
WITH_FACTS = {"kg_degraded": True, "kg_degrade_reason": KG_REASON, "entity": "Harbour", "facts": [FACT]}
# What the row says: (how many notes, the state, cut by the clock, without the vector half)
ALL, NONE = (2, "answered", False, False), (0, "answered", False, False)
FAILED, TIMED_OUT = (None, "failed", None, None), (None, "timed out", True, None)

NO_ACTIVITY = "Could not read recent activity. Try again for the full answer."
NO_HISTORY = "Could not read the file's full history. Try again for the full answer."
NO_REGRESSION = "Could not check the file for regressions. Try again for the full answer."
NO_NOTES = "Could not retrieve related notes. Try again for the full answer."

# (the question, how many notes match, what goes wrong, the answer, the row)
ROUTES = {
    "recall": (
        RECALL,
        2,
        {},
        says(recalled(RECALL), recall_found(memory(0), memory(1))),
        ALL,
    ),
    "recall, no notes": (RECALL, 0, {}, says(NO_RECALL.format(RECALL), recall_found()), NONE),
    "recall, failed": (RECALL, 2, {"hybrid_search": FULL}, says("Recall error: disk is full", error=True), FAILED),
    "recall, stopped": (
        RECALL,
        2,
        {"hybrid_search": STOPPED},
        says("Recall error: interrupted", error=True),
        TIMED_OUT,
    ),
    "think": (
        THINK,
        2,
        {},
        says(
            thought(THINK),
            think_found(
                [memory(0, content_type="note", tags=["harbour"])],
                [memory(1, content_type="", tags=[])],
            ),
        ),
        ALL,
    ),
    "think, no notes": (THINK, 0, {}, says(NO_THINK, think_found()), NONE),
    "think, failed": (THINK, 2, {"model": NO_MODEL}, says("Think error: no model", error=True), FAILED),
    "think, timed out": (THINK, 2, {"hybrid_search": LATE}, says("Think error: timed out", error=True), TIMED_OUT),
    # Two lookups as one text. The recorder sees their typed outcomes independently.
    "context and think": (CONTEXT, 2, {}, says(f"{NO_CONTEXT}\n{thought(CONTEXT)}"), ALL),
    "context and think, no notes": (CONTEXT, 0, {}, says(f"{NO_CONTEXT}\n{NO_THINK}"), NONE),
    "context failed, think": (
        CONTEXT,
        2,
        {"current_context": FULL},
        says(f"{thought(CONTEXT)}\n{NO_ACTIVITY}"),
        FAILED,
    ),
    "context, think failed": (CONTEXT, 2, {"model": NO_MODEL}, says(f"{NO_CONTEXT}\n{NO_NOTES}"), FAILED),
    "context, think timed out": (CONTEXT, 2, {"hybrid_search": LATE}, says(f"{NO_CONTEXT}\n{NO_NOTES}"), TIMED_OUT),
    "context and think failed": (
        CONTEXT,
        2,
        {"current_context": FULL, "model": NO_MODEL},
        says("Current context error: disk is full", error=True),
        FAILED,
    ),
    "file and recall": (FILE, 2, {}, says(recalled(FILE)), ALL),
    "file and recall, no notes": (FILE, 0, {}, says(NO_RECALL.format(FILE)), NONE),
    "file failed, recall": (FILE, 2, {"timeline": FULL}, says(f"{recalled(FILE)}\n{NO_HISTORY}"), FAILED),
    "file, recall failed": (FILE, 2, {"hybrid_search": FULL}, says(NO_NOTES), FAILED),
    "file, recall stopped": (FILE, 2, {"hybrid_search": STOPPED}, says(NO_NOTES), TIMED_OUT),
    "file and recall failed": (
        FILE,
        2,
        {"timeline": FULL, "model": NO_MODEL},
        says("File timeline error: disk is full", error=True),
        FAILED,
    ),
    "regression and recall": (BROKEN, 2, {}, says(recalled(FILE)), ALL),
    "regression and recall, no notes": (BROKEN, 0, {}, says(NO_RECALL.format(FILE)), NONE),
    "regression failed, recall": (
        BROKEN,
        2,
        {"get_file_regression": FULL},
        says(f"{recalled(FILE)}\n{NO_REGRESSION}"),
        FAILED,
    ),
    "regression, recall failed": (BROKEN, 2, {"model": NO_MODEL}, says(NO_NOTES), FAILED),
    "regression and recall failed": (
        BROKEN,
        2,
        {"get_file_regression": FULL, "model": NO_MODEL},
        says("Regression error: disk is full", error=True),
        FAILED,
    ),
    "ranked": (RANKED, 2, {}, says(HITS_TEXT, ranked_found(HITS)), ALL),
    "ranked, no notes": (RANKED, 0, {}, says("No results found.", ranked_found()), NONE),
    "ranked, failed": (
        RANKED,
        2,
        {"hybrid_search": FULL},
        says("Search error (query='harbour plan...'): disk is full", error=True),
        FAILED,
    ),
    "ranked, stopped": (
        RANKED,
        2,
        {"hybrid_search": STOPPED},
        says("Search error (query='harbour plan...'): interrupted", error=True),
        TIMED_OUT,
    ),
    "ranked, broken model": (
        RANKED,
        2,
        {"model": NO_MODEL},
        says(
            f"{HITS_TEXT}\n\n{fallback('embed_error:RuntimeError')}",
            fallback_found("embed_error:RuntimeError", HITS),
        ),
        (2, "answered", False, True),
    ),
    "ranked, busy model, no notes": (
        RANKED,
        0,
        {"busy": True},
        says(f"No results found. {fallback('embed_busy')}", fallback_found("embed_busy")),
        (0, "answered", False, True),
    ),
    "ranked, late model, no notes but facts": (
        RANKED,
        0,
        {"late": True, "facts": [FACT]},
        says(
            f"{FACTS}\n⚠ KG search degraded — reason={KG_REASON}\n{fallback('embed_timeout')}",
            fallback_found("embed_timeout", **WITH_FACTS),
        ),
        (0, "answered", True, True),
    ),
    "ranked, late model, then failed": (
        RANKED,
        2,
        {"late": True, "hybrid_search": FULL},
        says("Search error (query='harbour plan...'): disk is full", error=True),
        (None, "failed", True, None),
    ),
    "ranked, failed but facts": (
        RANKED,
        2,
        {"hybrid_search": FULL, "facts": [FACT]},
        says(
            f"{FACTS}\n⚠ KG search degraded — reason={KG_REASON} — showing SQL-only results",
            {"query": RANKED, "total": 0, "results": [], **WITH_FACTS},
        ),
        FAILED,
    ),
    "no answer at all": (RANKED, 2, {"expand": LATE}, b'{"ok":false,"error":"TimeoutError"}\n', TIMED_OUT),
}


@pytest.fixture
def ask_route(tmp_path, db_path, switched_on, monkeypatch):
    """Ask the helper one question of ``ROUTES``: (its answer's bytes without the timings, the row)."""
    from brainlayer import engine
    from brainlayer.mcp import search_handler

    def ask_one(query, hits, faults, *, private=False):
        store = NotesStore(hits, faults)
        model = SimpleNamespace(embed_query=lambda text: time.sleep(0.3 if "late" in faults else 0) or [0.0])
        entities = [{"id": "e1", "name": "Harbour"}] if "facts" in faults else []
        for name, stand_in in {
            "_get_vector_store": lambda: store,
            "_get_embedding_model": raising(faults["model"]) if "model" in faults else lambda: model,
            "_expanded_fts_query": raising(faults["expand"]) if "expand" in faults else lambda query, store: None,
            "_detect_entities": lambda query, store: entities,
            "_kg_facts_sql": lambda *_, **__: faults["facts"],
        }.items():
            monkeypatch.setattr(search_handler, name, stand_in)
        if "busy" in faults:
            monkeypatch.setattr(search_handler, "_EMBED_IN_FLIGHT", SimpleNamespace(acquire=lambda blocking: False))
        if "late" in faults:
            monkeypatch.setenv("BRAINLAYER_EMBED_TIMEOUT_MS", "20")
        no_sessions = lambda **_: engine.CurrentContext()  # noqa: E731
        failing = "current_context" in faults
        monkeypatch.setattr(engine, "current_context", raising(faults["current_context"]) if failing else no_sessions)
        monkeypatch.delenv("AXIOM_TOKEN", raising=False)

        helper = HybridSearchHelper(tmp_path / "h.sock", db_path)
        reply = reply_of(helper, search(query, consumer="orchestrator"))
        helper._question_record._waiting.join()
        if private:
            assert json.loads(reply)["ok"] and not rows(db_path)
            return reply, None
        (row,) = rows(db_path)
        return re.sub(rb'"ms":\{[^{}]*\}', b'"ms":{}', reply), row

    return ask_one


def test_file_history_still_precedes_related_notes(ask_route, monkeypatch):
    edit = {"action": "edit", "timestamp": "2026-12-20", "project": "demo"}
    monkeypatch.setattr(NotesStore, "get_file_timeline", lambda *_, **__: [edit])
    expected = (
        "## File Timeline: harbour.py\n\nFound 1 interactions:\n\n### File History\n"
        "1. **edit** `harbour.py` at 2026-12-20 (session: ?, project: demo)\n"
        "## Recall: harbour.py\n\n"
        f"\n### Related Knowledge\n{LINES[0]}\n{LINES[1]}"
    )
    assert ask_route(FILE, 2, {})[0] == says(expected)


def test_what_broke_starts_with_notes_when_regression_history_is_empty(monkeypatch):
    from brainlayer.mcp import search_handler

    store = NotesStore(2, {})
    model = SimpleNamespace(embed_query=lambda text: [0.0])
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: model)
    # Longer queries require an explicit path to select file search.
    answer = asyncio.run(
        search_handler._brain_search(
            query="what broke in harbour.py", file_path=FILE, consumer="orchestrator", allow_helper_route=False
        )
    )
    assert [part.text for part in answer] == [recalled(FILE)]


@pytest.mark.parametrize("route", ROUTES)
def test_the_answer_of_every_route_is_the_same_byte_for_byte(route, ask_route):
    query, hits, faults, expected, _ = ROUTES[route]
    assert ask_route(query, hits, faults)[0] == expected


@pytest.mark.parametrize("route", ROUTES)
def test_the_row_of_every_route_says_how_its_lookups_ended(route, ask_route):
    query, hits, faults, _, expected = ROUTES[route]
    row = ask_route(query, hits, faults)[1]
    assert (row["returned"], sorted(row["ids"])) == (expected[0], NOTES[: expected[0] or 0])
    assert (row["returned"], row.get("answer"), row["cut"], row.get("degraded")) == expected
    assert row.get("returned_known") == (expected[0] is not None)


def test_the_time_is_when_the_question_came(helper, db_path, switched_on, env_file, monkeypatch):
    # Recording only admits questions that arrived after the last settings change.
    settings = env_file.stat()
    came = int(max(settings.st_mtime, settings.st_ctime)) + 1
    now = came
    patch_clock(monkeypatch, brainbar_hybrid_helper, time=lambda: now)

    def slow(request):
        nonlocal now
        now += 2
        return ANSWER

    monkeypatch.setattr(helper, "_handle_request", slow)
    reply_of(helper, search())
    helper._question_record._waiting.join()
    assert datetime.fromisoformat(rows(db_path)[0]["asked_at"]).timestamp() == came


def test_one_question_is_one_line_for_every_reader(db_path, switched_on):
    asked = "one\u2028two\x85three\nארבע \ud800"
    ask(QuestionRecord(db_path), search(asked))
    assert [row["query"] for row in rows(db_path)] == [asked]


# 7. The status


def test_status_shows_the_counts_and_never_a_question(db_path, switched_on, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_DB", str(db_path))
    ask(QuestionRecord(db_path), search("harbour plan"), search(_unrecorded=True))
    shown = CliRunner().invoke(app, ["questions-record", "status"])
    assert shown.exit_code == 0
    assert "Recording questions: recording" in shown.output
    assert f"Last day: {TODAY}" in shown.output
    assert "Written 1, without a row 0" in shown.output
    assert "harbour" not in shown.output
    as_json = json.loads(CliRunner().invoke(app, ["questions-record", "status", "--json"]).output)
    assert (as_json["written"], as_json["without_row"]["total"], as_json["problem"]) == (1, 0, None)


def test_status_makes_nothing_and_names_a_folder_it_cannot_trust(db_path, env_file):
    assert question_record.status(db_path)["state"] == "off"
    assert list(db_path.parent.iterdir()) == []
    open_to_others(None, db_path.parent / "question-record")
    assert question_record.status(db_path)["problem"] == "not private"


def test_private_search_leaves_no_folder(db_path, switched_on):
    ask(QuestionRecord(db_path), search(TOPICS[0], project="invented-orchard"))
    assert not (db_path.parent / "question-record").exists()


def test_private_diagnostics_match_ordinary(ask_route, monkeypatch, caplog):
    monkeypatch.setenv("BRAINLAYER_SEARCH_PROFILE", "1")

    def events(query, private):
        caplog.clear()
        with caplog.at_level(logging.INFO):
            ask_route(query, 2, {}, private=private)
        shape = []
        for entry in caplog.records:
            if entry.name == "brainlayer.search_profile":
                event = json.loads(entry.getMessage())
                shape.append((event["scope"], event["step"], sorted(event)))
            else:
                shape.append((entry.name, entry.levelno, entry.msg))
        assert any(len(fields) and isinstance(fields, list) for _, _, fields in shape)
        return shape

    private = events("password orchard", True)
    assert not re.search(r"password|orchard|private", caplog.text, re.I)
    assert private == events("harbours orchard", False)


def ends(db_path):
    return db_path.parent / "question-record" / "without-row.json"


@pytest.mark.parametrize("reason", ["private", "left out", "too long", "dropped", "over limit"])
def test_no_row_changes_no_file(reason, db_path, switched_on, monkeypatch):
    record = QuestionRecord(db_path)
    ask(record, search())
    folder = ends(db_path).parent

    def snapshot():
        return files(db_path), {p: (p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in [folder, *folder.iterdir()]}

    before = snapshot()
    if reason == "dropped":
        with monkeypatch.context() as patch:
            patch.setattr(record._waiting, "put_nowait", raising(question_record.queue.Full()))
            record.offer(search(), ANSWER)
        record._take(*record._missed)
        assert record._pending == {"answered|1-2|no": 1}
    elif reason == "over limit":
        monkeypatch.setattr(question_record, "MAX_BYTES", (folder / "questions.ndjson").stat().st_size + 5)
        ask(record, search())
    else:
        requests = {"private": search(TOPICS[0]), "left out": search(_unrecorded=True), "too long": search("x" * 8001)}
        ask(record, requests[reason])
    assert snapshot() == before


def test_writer_reschedules_after_clock_set_back(monkeypatch, db_path):
    record = QuestionRecord(db_path)
    now = datetime.combine(TODAY, datetime.min.time()).timestamp() + 3599
    patch_clock(monkeypatch, question_record, time=lambda: now)
    waits = []

    def get(timeout):
        nonlocal now
        waits.append(timeout)
        if len(waits) == 2:
            raise StopIteration
        now -= 86400
        raise question_record.queue.Empty

    monkeypatch.setattr(record._waiting, "get", get)
    monkeypatch.setattr(record, "_hourly", lambda: pytest.fail("early publication"))
    with pytest.raises(StopIteration):
        record._run()
    assert waits == [1, 1]


def test_same_endings_same_files_and_status(db_path, switched_on, monkeypatch):
    now = time.time() + 2
    patch_clock(monkeypatch, question_record, time=lambda: now)

    def run(name, fifth):
        nonlocal now
        path = db_path.parent / name / db_path.name
        path.parent.mkdir()
        record = QuestionRecord(path)
        ask(record, search(), search(TOPICS[0]), search(_unrecorded=True), search("x" * 8001))
        ask(record, search(_unrecorded=True), answer={"ok": False})
        record._hourly()
        assert counts(path) == {"written": 1}

        def snapshot():
            status = question_record.status(path)
            status.pop("file")
            assert not {"private", "left_out", "dropped", "failed", "over_limit"} & status.keys()
            return files(path), json.dumps(status)

        before = snapshot()
        ask(record, fifth)
        assert snapshot() == before
        now += 3600
        record._hourly()
        assert counts(path) == {"written": 1, "without_row": 5}
        assert json.loads(ends(path).read_bytes())[0]["counts"] == {
            "answered|1-2|no": 4,
            "failed|not known|not known": 1,
        }
        return before, snapshot()

    private = run("first", search(TOPICS[0]))
    now -= 3600
    assert private == run("second", search(_unrecorded=True))


def test_both_legacy_files_are_read_only(db_path, switched_on):
    folder = ends(db_path).parent
    folder.mkdir(mode=0o700)
    legacy = {
        "counts.json": b'{"private":1,"left_out":2,"failed":3,"dropped":4,"over_limit":5}\n',
        "private-ends.json": b'[{"from":"2026-01-01","to":"2026-01-01","counts":{"answered|none|no":5}}]',
    }
    for name, data in legacy.items():
        (folder / name).touch(mode=0o600)
        (folder / name).write_bytes(data)
    times = {name: (folder / name).stat().st_mtime_ns for name in legacy}
    record = QuestionRecord(db_path)
    ask(record, *[search(_unrecorded=True)] * 5)
    record._hourly()
    assert {name: (folder / name).stat().st_mtime_ns for name in legacy} == times
    assert {name: (folder / name).read_bytes() for name in legacy} == legacy
    group = question_record.status(db_path)["without_row"]
    assert group["total"] == 25 and group["empty"] == 5
    assert group["endings"]["not known"] == 15 and group["endings"]["answered"] == 10


def test_private_existing_files_unchanged(db_path, switched_on):
    record = QuestionRecord(db_path)
    ask(record, search(), search(_unrecorded=True))
    ask(record, *[search(TOPICS[0])] * 5)
    record._hourly()
    folder = ends(db_path).parent

    def snapshot():
        return files(db_path), {p: p.stat().st_mtime_ns for p in [folder, *folder.iterdir()]}

    before = snapshot()
    ask(record, *[search(TOPICS[0])] * 6)
    assert snapshot() == before


def test_private_closed_counts(db_path, switched_on, caplog, monkeypatch):
    record = QuestionRecord(db_path)
    for n, degraded, cut in [(0, False, False), (2, True, False), (3, False, True), (6, False, False)]:
        record.offer(
            search(TOPICS[0]),
            {"ok": True},
            lookups=[
                question_record.Lookup(
                    question_record.State.FALLBACK if degraded else question_record.State.ANSWERED, NOTES[:1] * n, cut
                )
            ],
        )
    record.offer(search(TOPICS[0]), {}, lookups=[question_record.failed_lookup(TimeoutError(TOPICS[0]))])
    record._waiting.join()
    record._take(time.time(), dict(query=TOPICS[0], filters={}, answer=WORDS, cut=WORDS, returned=WORDS))
    monkeypatch.setattr(question_record, "_ending_key", raising(ValueError(TOPICS[0])), raising=False)
    ask(record, search(TOPICS[0]))
    assert not caplog.records and not ends(db_path).parent.exists()
    assert record._pending == {
        "answered|none|no": 1,
        "fallback|1-2|no": 1,
        "answered|3-5|yes": 1,
        "answered|more|no": 1,
        "timed out|not known|yes": 1,
        "not known|not known|not known": 2,
    }


def test_private_full_hour(db_path, switched_on, monkeypatch):
    record = QuestionRecord(db_path)
    path = ends(db_path)
    yesterday = TODAY - timedelta(days=1)
    monkeypatch.setitem(globals(), "TODAY", yesterday)
    monkeypatch.setattr(record._settings, "read", lambda: (True, TODAY, 0))
    for _ in range(4):
        record.offer(search(TOPICS[0]), ANSWER, datetime.combine(yesterday, datetime.min.time()).timestamp())
    record._waiting.join()
    record._hourly()
    assert not path.exists()
    monkeypatch.setitem(globals(), "TODAY", yesterday + timedelta(days=1))
    ask(record, *[search(TOPICS[0])] * 3)
    record._hourly()
    assert json.loads(path.read_bytes()) == [
        {"from": str(yesterday), "to": str(TODAY), "counts": {"answered|1-2|no": 7}}
    ]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    before = path.read_bytes()
    os.utime(path, (1, 1))
    restarted = QuestionRecord(db_path)
    restarted._hourly()
    assert path.stat().st_mtime > 1 and path.read_bytes() == before
    ask(restarted, *[search(TOPICS[0])] * 5)
    restarted._hourly()
    assert counts(db_path) == {"without_row": 12}


def test_private_every_addition_waits_for_five(db_path, switched_on):
    record = QuestionRecord(db_path)
    ask(record, *[search(TOPICS[0])] * 5)
    record._hourly()
    path = ends(db_path)
    before = path.read_bytes()
    os.utime(path, (1, 1))
    ask(record, search(TOPICS[0]))
    record._hourly()
    assert path.stat().st_mtime > 1 and path.read_bytes() == before
    ask(record, *[search(TOPICS[0])] * 4)
    record._hourly()
    assert counts(db_path) == {"without_row": 10}


@pytest.mark.parametrize("change", ["off", "on", "expired"])
def test_private_switch(db_path, switched_on, env_file, change, monkeypatch):
    record = QuestionRecord(db_path)
    ask(record, *[search(TOPICS[0])] * 5)
    if change == "expired":
        monkeypatch.setitem(globals(), "TODAY", TODAY + timedelta(days=1))
    else:
        env_file.write_text(
            f"BRAINLAYER_RECORD_QUESTIONS={change}\nBRAINLAYER_RECORD_QUESTIONS_UNTIL={TODAY}\n# changed"
        )
    record._hourly()
    assert not ends(db_path).parent.exists() and not record._pending


def test_private_status(db_path, switched_on, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_DB", str(db_path))
    record = QuestionRecord(db_path)
    ends(db_path).parent.mkdir(mode=0o700)
    old = ends(db_path).with_name("counts.json")
    old.touch(mode=0o600)
    old.write_text('{"private": 17}')
    assert question_record.status(db_path)["problem"] is None
    ask(record, *[search(TOPICS[0])] * 5, answer={"ok": True, "metadata": {"structuredContent": {"results": []}}})
    assert counts(db_path) == {"without_row": 17}
    record._hourly()
    assert old.read_bytes() == b'{"private": 17}'
    cli = CliRunner()
    cmd = ["questions-record", "status"]
    shown = cli.invoke(app, cmd).output
    assert "5 answered, 0 fallback, 0 failed, 0 timed out" in shown and "5 found nothing" in shown
    found = json.loads(cli.invoke(app, [*cmd, "--json"]).output)
    assert found["without_row"]["total"] == 22 and found["without_row"]["endings"]["answered"] == 5
    assert "up to an hour" in found["notice"] and "fewer than five" in shown
    ends(db_path).write_text('[{"counts":{"invented":23}}]')
    record._hourly()
    assert "invented" in ends(db_path).read_text()
    assert counts(db_path) == {"without_row": 17}
    warning = "Counts cannot be read"
    for args in (cmd, [*cmd, "--json"]):
        output = cli.invoke(app, args).output
        assert warning in output and "invented" not in output and "private-ends.json" not in output
    assert json.loads(output)["problem"] == warning


def test_private_documentation():
    root = Path(__file__).parents[1]
    assert "without-row.json" in (root / "docs/configuration.md").read_text()
    assert "without-row.json" in (root / "CHANGELOG.md").read_text()


def test_private_writer_wakes_on_the_hour_even_when_idle(monkeypatch, db_path, switched_on):
    record = QuestionRecord(db_path)
    now = datetime.combine(TODAY, datetime.min.time()).timestamp() + 3599.5
    patch_clock(monkeypatch, question_record, time=lambda: now)
    calls = []

    def get(timeout):
        nonlocal now
        if calls:
            assert timeout == 3600
            raise StopIteration
        assert timeout == 0.5
        now += timeout
        raise question_record.queue.Empty

    monkeypatch.setattr(record._waiting, "get", get)
    monkeypatch.setattr(record, "_hourly", lambda: calls.append(now))
    with pytest.raises(StopIteration):
        record._run()
    assert calls == [now]


def test_private_fifth_crash_and_two_writers(db_path, switched_on, monkeypatch):
    path = ends(db_path)
    first, second = QuestionRecord(db_path), QuestionRecord(db_path)
    ask(first, *[search(TOPICS[0])] * 4)
    first._hourly()
    assert not path.exists()
    ask(first, search(TOPICS[0]))
    first._hourly()
    before = path.read_bytes()
    assert json.loads(before)[0]["counts"] == {"answered|1-2|no": 5}
    ask(first, *[search(TOPICS[0])] * 5)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", raising(OSError("crash")))
        first._hourly()
    assert path.read_bytes() == before and first._pending.total() == 5
    path.with_name(".without-row.json.new").write_text("interrupted")
    ask(second, *[search(TOPICS[0])] * 5)
    barrier = threading.Barrier(2)
    real = fcntl.flock

    def lock(fd, how):
        assert how == fcntl.LOCK_EX
        barrier.wait(5)
        real(fd, how)

    monkeypatch.setattr(fcntl, "flock", lock)
    worker = threading.Thread(target=first._hourly)
    worker.start()
    second._hourly()
    worker.join(10)
    assert not worker.is_alive()
    assert json.loads(path.read_bytes())[0]["counts"] == {"answered|1-2|no": 15}


def test_private_switch_before_replace(db_path, env_file, switched_on, monkeypatch):
    record = QuestionRecord(db_path)
    ask(record, *[search(TOPICS[0])] * 5)
    original = question_record._write_all

    def change(fd, data):
        original(fd, data)
        env_file.write_text("BRAINLAYER_RECORD_QUESTIONS=off")

    monkeypatch.setattr(question_record, "_write_all", change)
    record._hourly()
    assert files(db_path) == {} and not record._pending


def test_private_bad_outcomes_are_counted_without_logging(db_path, switched_on, caplog):
    record = QuestionRecord(db_path)
    ask(record, search(TOPICS[0]), answer={"ok": True, "metadata": {"structuredContent": {"results": [WORDS]}}})
    record.offer(search(TOPICS[0]), ANSWER, lookups=[question_record.Lookup(WORDS)])
    record.offer(search(TOPICS[0] * 8001), ANSWER)
    record._waiting.join()
    assert not caplog.records and not ends(db_path).parent.exists()
    assert record._pending == {"not known|not known|not known": 2, "answered|1-2|no": 1}


def test_ordinary_row_bytes(db_path, switched_on):
    record = QuestionRecord(db_path)
    arrived = int(time.time()) + 2
    record.offer(search("harbour plan", project="orchard"), ANSWER, arrived)
    record._waiting.join()
    stamp = datetime.fromtimestamp(arrived).astimezone().isoformat(timespec="seconds")
    expected = (
        f'{{"n":1,"asked_at":"{stamp}","query":"harbour plan","filters":{{"project":"orchard"}},'
        '"returned":2,"returned_known":true,"ids":["manual-0000000000000001","manual-0000000000000002"],'
        '"ids_left_out":0,"answer":"answered","cut":false,"degraded":false,'
        '"describes":"the search helper\'s answer; whether it reached the agent is not known"}\n'
    )
    assert files(db_path) == {"questions.ndjson": expected.encode()}


def assert_only_private_totals(db_path, n):
    expected = [
        {"from": str(TODAY), "to": str(TODAY), "counts": {"answered|1-2|no": n, "failed|not known|not known": n}}
    ]
    assert files(db_path) == {"without-row.json": json.dumps(expected, sort_keys=True).encode()}


def test_private_table_keeps_only_counts(db_path, switched_on, caplog):
    record = QuestionRecord(db_path)
    questions = [q for q, _ in GIVES] + TOPICS
    with caplog.at_level(logging.DEBUG):
        for q in questions:
            request = search(q, **dict.fromkeys(FILTERS, "invented-orchard"), session="invented-session")
            ask(record, request)
            record.offer(request, {"ok": False, "error": q}, lookups=[question_record.failed_lookup(ValueError(q))])
            record._waiting.join()
        record._hourly()
    assert_only_private_totals(db_path, len(questions))
    assert not caplog.records
    found = question_record.status(db_path)
    assert found["without_row"]["total"] == 2 * len(questions)
    assert not leaks(
        [(json.dumps(found, ensure_ascii=False), [*NOTES, "invented-orchard", "invented-session", *questions])]
    )


@pytest.mark.parametrize(
    "leak",
    [
        TOPICS[0],
        len(TOPICS[0]),
        "importance_min",
        NOTES[0],
        "14:57:00",
        hashlib.sha256(TOPICS[0].encode()).hexdigest(),
        "invented-session",
        f"error reading {TOPICS[0]}",
    ],
)
def test_private_check_detects_each_leak(db_path, switched_on, leak):
    record = QuestionRecord(db_path)
    for answer in (ANSWER, {"ok": False}):
        ask(record, *[search(TOPICS[0])] * 5, answer=answer)
    record._hourly()
    assert_only_private_totals(db_path, 5)
    path = ends(db_path)
    periods = json.loads(path.read_bytes())
    periods[0]["extra"] = leak
    path.write_text(json.dumps(periods))
    with pytest.raises(AssertionError):
        assert_only_private_totals(db_path, 5)


@pytest.mark.parametrize("fault", ["symlink", "hardlink", "permissions", "truncated", "duplicate", "unknown"])
def test_private_unsafe_or_broken_file_stays_untouched(db_path, switched_on, fault):
    path = ends(db_path)
    record = QuestionRecord(db_path)
    ask(record, *[search(TOPICS[0])] * 5)
    record._hourly()
    if fault == "symlink":
        other = path.rename(path.with_name("other"))
        path.symlink_to(other)
    elif fault == "hardlink":
        os.link(path, path.with_name("other"))
    elif fault == "permissions":
        path.chmod(0o644)
    elif fault == "truncated":
        path.write_bytes(path.read_bytes()[:-1])
    elif fault == "duplicate":
        path.write_text(path.read_text().replace('"counts":', '"counts": {}, "counts":'))
    else:
        path.write_text(path.read_text().replace("answered", "invented"))
    before = path.read_bytes(), path.lstat().st_ino
    ask(record, *[search(TOPICS[0])] * 5)
    record._hourly()
    assert before == (path.read_bytes(), path.lstat().st_ino)
    assert record._pending.total() == 5
    found = question_record.status(db_path)
    assert found["without_row"]["total"] == 0 and found["problem"] == "Counts cannot be read"


def test_private_clock_moves_back(db_path, switched_on, monkeypatch):
    record = QuestionRecord(db_path)
    ask(record, *[search(TOPICS[0])] * 5)
    monkeypatch.setitem(globals(), "TODAY", TODAY - timedelta(days=1))
    record._hourly()
    assert json.loads(ends(db_path).read_bytes()) == [
        {"from": str(TODAY), "to": str(TODAY), "counts": {"answered|1-2|no": 5}}
    ]
    ask(record, *[search(TOPICS[0])] * 5)
    record._hourly()
    assert counts(db_path) == {"without_row": 10}


def test_private_existing_period_waits_for_five_on_a_new_day(db_path, switched_on, monkeypatch):
    record = QuestionRecord(db_path)
    today = TODAY
    monkeypatch.setitem(globals(), "TODAY", today - timedelta(days=1))
    ask(record, *[search(TOPICS[0])] * 5)
    record._hourly()
    monkeypatch.setitem(globals(), "TODAY", today)
    path = ends(db_path)
    os.utime(path, (1, 1))
    ask(record, *[search(TOPICS[0])] * 4)
    record._hourly()
    assert path.stat().st_mtime > 1 and counts(db_path) == {"without_row": 5}
    ask(record, search(TOPICS[0]))
    record._hourly()
    assert len(json.loads(path.read_bytes())) == 2 and counts(db_path) == {"without_row": 10}
    before = path.read_bytes(), path.stat().st_ino
    monkeypatch.setitem(globals(), "TODAY", today + timedelta(days=1))
    record._hourly()
    assert before == (path.read_bytes(), path.stat().st_ino)
