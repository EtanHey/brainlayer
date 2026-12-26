"""The record of agents' questions: off by default, cleaned before a byte is written, never in the way.

Every key, password and number here is invented; the long ones are put together at run time.
"""

import errno
import json
import logging
import os
import re
import socket
import stat
import subprocess
import sys
import threading
import time
from datetime import date, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from brainlayer import question_record, session_coverage
from brainlayer.backup_sources import iter_source_files, source_roots
from brainlayer.brainbar_hybrid_helper import HybridSearchHelper
from brainlayer.cli import app
from brainlayer.embed_service import HEALTH_CANARY_QUERY
from brainlayer.pipeline.secret_scrub import scrub_secrets
from brainlayer.question_record import FILTERS, QuestionRecord
from brainlayer.watcher import JSONLWatcher, default_watch_roots

FIXTURES = Path(__file__).parent / "fixtures"
TODAY = date.today()
NOTE_TEXT = "the words of a note"
ANSWER = {
    "ok": True,
    "text": NOTE_TEXT,
    "metadata": {
        "ms": {"t": 12.5},
        "structuredContent": {
            "query": "q",
            "total": 2,
            "results": [{"chunk_id": "note-1", "snippet": NOTE_TEXT}, {"chunk_id": "note-2", "snippet": NOTE_TEXT}],
        },
    },
}


def search(query="where is the harbour plan", **arguments):
    return {"method": "brain_search", "arguments": {"query": query, "num_results": 5, "source": "all", **arguments}}


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    path = tmp_path / "brainlayer.env"
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(path))
    return path


@pytest.fixture
def switched_on(env_file):
    env_file.write_text(f"BRAINLAYER_RECORD_QUESTIONS=on\nBRAINLAYER_RECORD_QUESTIONS_UNTIL={TODAY}\n")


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
    return {name: found[name] for name in ("written", "dropped", "failed", "left_out", "over_limit") if found[name]}


# 1. Cleaned before it is written


def planted():
    """(question, the secrets in it) from every existing fixture, plus what the store's scrubber leaves in."""
    for case in json.loads((FIXTURES / "secret_scrub/golden.json").read_text())["cases"]:
        found = scrub_secrets(case["input"])
        secrets = [one.original for one in found.redactions]
        # The same words can be a password in one place and a plain name in another, which stays.
        secrets = [secret for secret in secrets if secret not in case["expected_text"]]
        secrets += [one.value for one in found.quarantine if not question_record._is_name(one.value)]
        yield case["input"], secrets
    for case in json.loads((FIXTURES / "personal_numbers/golden.json").read_text())["cases"]:
        kept = case["output"]
        numbers = re.findall(r"\d[\d -]{3,}\d", case["input"])
        # One invented number is also how the time asked and the last day can begin.
        yield case["input"], [number for number in numbers if number not in kept and number != "2026-12-2"]
    short, words = "hunter" + "2", "quiet winter " + "harbour"
    mixed = "Synth3tic" + "Passw0rdAbcdEfghIj!@#$syntheticTail"
    bare = "".join(chr(97 + i * 7 % 26) + str(i * 3 % 10) + chr(65 + i * 11 % 26) for i in range(10))
    yield f"password: {short} for the test box", [short]
    yield f"the password is {short}", [short]
    yield f"DB_PASSWORD='{words}' was it changed", [words]
    yield f'{{"password": "{mixed}"}}', [mixed, "syntheticTail"]
    yield f"סיסמה: {short}", [short]
    yield f"clone https://demo:{short}@example.invalid/x.git", [short]
    yield f"Authorization: Bearer {short}{short}", [short]
    yield f"what is {bare} for", [bare]
    pem = "syntheticPemLine" + "One0123"
    yield "-----BEGIN SYNTHETIC " + f"PRIVATE KEY-----\n{pem}\nand more", [pem]


def everything_kept(monkeypatch, caplog, db_path, record):
    """Ask every planted question, in the question and in every filter: [(what came out for it, its secrets)].

    What comes out is every byte handed to the system, the rows as a reader sees them, the log and the status.
    """
    kept, real_write = [], os.write

    def write(fd, data):
        if threading.current_thread().name == "question-record":
            kept.append(bytes(data).decode())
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
    found = everything_kept(monkeypatch, caplog, db_path, QuestionRecord(db_path))
    assert len(found) > 400 and len(found[-1][1]) > 250
    assert leaks(found) == []
    # Cleaned, not thrown away. A few cases hold a label whose number is only found in the whole row.
    assert question_record.status(db_path)["written"] > 0.97 * (len(found) - 1) * (1 + len(FILTERS))


@pytest.mark.parametrize("fault", ["not cleaned", "cleaned after writing", "only the question cleaned"])
def test_the_leak_check_notices_a_broken_cleaning_step(monkeypatch, caplog, db_path, switched_on, fault):
    real_row, real_append = question_record._row, QuestionRecord._append
    monkeypatch.setenv("BRAINLAYER_DB", str(db_path))
    if fault == "only the question cleaned":
        monkeypatch.setattr(
            question_record, "_row", lambda asked: {**asked, "query": question_record.clean(asked["query"])}
        )
    else:
        monkeypatch.setattr(question_record, "_row", lambda asked: asked)
    if fault == "cleaned after writing":

        def append_then_clean(self, folder, row):
            real_append(self, folder, row)
            path = db_path.parent / "question-record" / "questions.ndjson"
            lines = path.read_text().splitlines(keepends=True)
            last = json.loads(lines[-1])
            try:
                cleaned = json.dumps(real_row(last), ensure_ascii=False) + "\n"
            except ValueError:
                cleaned = ""
            path.write_text("".join(lines[:-1]) + cleaned)

        monkeypatch.setattr(QuestionRecord, "_append", append_then_clean)
    some = [case for case in planted() if case[1]][::20]
    monkeypatch.setitem(globals(), "planted", lambda: some)
    assert leaks(everything_kept(monkeypatch, caplog, db_path, QuestionRecord(db_path)))


def test_a_failed_cleaning_step_writes_nothing_and_is_counted(monkeypatch, caplog, db_path, switched_on):
    def fail(text):
        raise ValueError(f"cannot clean {text}")

    monkeypatch.setattr(question_record, "clean", fail)
    ask(QuestionRecord(db_path), search("harbour plan"), search("harbour plan two"))
    assert rows(db_path) == []
    assert counts(db_path) == {"failed": 2}
    assert [entry.getMessage() for entry in caplog.records] == ["question record: ValueError"]


def test_a_label_in_the_question_and_its_number_in_a_filter_is_not_written(db_path, switched_on):
    ask(QuestionRecord(db_path), search("what was his ID", tag="123456" + "782"))
    assert rows(db_path) == []
    assert counts(db_path) == {"failed": 1}


def test_personal_numbers_go_even_while_the_store_keeps_them(monkeypatch, db_path, switched_on):
    monkeypatch.setenv("BRAINLAYER_MASK_PERSONAL_NUMBERS", "off")
    ask(QuestionRecord(db_path), search("ID " + "123456782"))
    assert rows(db_path)[0]["query"] == "ID [personal-number]"


@pytest.mark.parametrize(
    "query",
    [
        "BrainBarHybridSingleFlightTests flaky",
        "com.brainlayer.throughput-watchdog.plist",
        "brainbar_hybrid_helper._MAX_BATCH_HELD_SECONDS why 5",
        "commit b5ee2aba8f00d1234567890abcdef1234567890a",
        "how did we decide the token budget for briefs",
        "למה עברנו לגיבוי יומי",
    ],
)
def test_ordinary_questions_stay_as_asked(query):
    assert question_record.clean(query) == query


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
    env_file.write_text(f"BRAINLAYER_RECORD_QUESTIONS=on\nBRAINLAYER_RECORD_QUESTIONS_UNTIL={TODAY}\n")
    go_on, sent_before = threading.Event(), []
    real_row, real_offer = question_record._row, QuestionRecord.offer
    monkeypatch.setattr(question_record, "_row", lambda asked: go_on.wait(10) and real_row(asked))

    ours, theirs = socket.socketpair()

    def offer(self, request, response):
        sent_before.append(ours.recv(65536))
        real_offer(self, request, response)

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
    assert counts(db_path) == {"written": question_record.MAX_WAITING + 2, "dropped": 10}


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
    assert counts(db_path) == {"written": 1, "failed": 3}
    assert "harbour" not in caplog.text


def test_counts_that_could_not_be_written_come_with_the_next_question(db_path, switched_on, monkeypatch):
    record = QuestionRecord(db_path)
    with monkeypatch.context() as patch:
        no_space(patch, None)
        ask(record, search("one"), search("two"))
    ask(record, search("three"))
    assert counts(db_path) == {"written": 1, "failed": 2}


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
    assert {path.name for path in folder.iterdir()} == {"questions.ndjson", "counts.json"}


def test_it_stops_at_its_size_limit_and_counts(db_path, switched_on, monkeypatch):
    assert question_record.MAX_BYTES == 50_000_000
    record = QuestionRecord(db_path)
    ask(record, search())
    path = db_path.parent / "question-record" / "questions.ndjson"
    monkeypatch.setattr(question_record, "MAX_BYTES", path.stat().st_size * 2 + 5)
    ask(record, search(), search(), search())
    assert counts(db_path) == {"written": 2, "over_limit": 2}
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
    "request_", [search(_unrecorded=True), search(HEALTH_CANARY_QUERY, num_results=1)], ids=["marked", "health check"]
)
def test_measuring_runs_and_the_health_check_are_left_out_and_counted(request_, db_path, switched_on):
    ask(QuestionRecord(db_path), request_)
    assert counts(db_path) == {"left_out": 1}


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
    ask(QuestionRecord(db_path), search("third"), answer={"ok": False, "error": "TimeoutError"})
    first, second, third = rows(db_path)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", first.pop("asked_at"))
    assert first == {
        "n": 1,
        "query": "harbour plan",
        "filters": {"project": "demo", "tag": "t", "importance_min": 7, "date_from": "2026-12-20"},
        "returned": 2,
        "ids": ["note-1", "note-2"],
        "cut": False,
    }
    assert (second["n"], second["cut"]) == (2, True)
    assert (third["n"], third["returned"], third["ids"]) == (3, None, [])
    assert NOTE_TEXT not in (db_path.parent / "question-record/questions.ndjson").read_text()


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
    assert "Written 1, dropped 0, failed 0, left out 1, over the size limit 0" in shown.output
    assert "harbour" not in shown.output
    as_json = json.loads(CliRunner().invoke(app, ["questions-record", "status", "--json"]).output)
    assert (as_json["written"], as_json["left_out"], as_json["problem"]) == (1, 1, None)


def test_status_makes_nothing_and_names_a_folder_it_cannot_trust(db_path, env_file):
    assert question_record.status(db_path)["state"] == "off"
    assert list(db_path.parent.iterdir()) == []
    open_to_others(None, db_path.parent / "question-record")
    assert question_record.status(db_path)["problem"] == "not private"
