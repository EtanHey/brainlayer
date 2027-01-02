"""Labelled personal numbers in stored text. Every number here is synthetic."""

import asyncio
import hashlib
import importlib.util
import io
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import brainlayer.number_mask as number_mask
from brainlayer.chunk_write import (
    canonical_content_hash,
    insert_canonical_chunk,
    prepare_canonical_insert,
    scrub_chunk_values,
)
from brainlayer.dedupe import compute_dedupe_fields, normalized_exact_hash
from brainlayer.drain import (
    _apply_enrichment,
    _apply_event,
    _apply_hook,
    _apply_store,
    _ensure_watcher_liveness_schema,
)
from brainlayer.hooks.indexer import RealtimeIndexer
from brainlayer.index_new import index_chunks_to_sqlite
from brainlayer.personal_numbers import PersonalNumberFilter
from brainlayer.pipeline.chunk import Chunk
from brainlayer.pipeline.classify import ContentType, ContentValue
from brainlayer.pipeline.secret_scrub import scrub_for_storage, scrub_tags
from brainlayer.store import store_memory
from brainlayer.vector_store import VectorStore
from brainlayer.watcher_bridge import create_flush_callback

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/personal_numbers"
GOLDEN, ENV_FILES, TAG_LISTS = (
    json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))["cases"]
    for name in ("golden", "env_file", "tags")
)
POINTERS = json.loads((FIXTURES / "pointer_fields.json").read_text(encoding="utf-8"))
WRITERS = json.loads((FIXTURES / "writers.json").read_text(encoding="utf-8"))
MARK = "[personal-number]"
ID = "123456782"
ACCOUNT = "12345678"
BODY = f"סיכום השיחה על הטופס של דוגמה: ת.ז {ID} והמשך הטקסט על הפגישה הבאה בלשכה. Bank account {ACCOUNT} is on file."
MASKED = BODY.replace(ID, MARK).replace(ACCOUNT, MARK)
WHEN = "2026-10-01T00:00:00Z"


@pytest.fixture
def on(monkeypatch):
    # An env file beats the environment, so an exported one could keep the mask off.
    monkeypatch.delenv("BRAINLAYER_ENV_FILE", raising=False)
    monkeypatch.setenv(number_mask.SETTING, "labelled")


@pytest.fixture
def store(tmp_path):
    db = VectorStore(tmp_path / "synthetic.db")
    _ensure_watcher_liveness_schema(db.conn)
    yield db
    db.close()


def load_hook(name, folder="hooks"):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cells(conn):
    """Every stored text cell, including search copies, by table."""
    for (table,) in list(conn.execute("SELECT name FROM sqlite_master WHERE type='table'")):
        if not table.startswith(("chunk_vectors", "vec_", "kg_vec_")):
            for row in conn.execute('SELECT * FROM "' + table.replace('"', '""') + '"'):
                yield from ((table, value) for value in row if isinstance(value, str))


# ── The rule ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", GOLDEN, ids=[case["name"] for case in GOLDEN])
def test_golden(case):
    masked = number_mask.mask_labelled_numbers(case["input"])
    assert masked == case["output"]
    assert number_mask.mask_labelled_numbers(masked) == masked


@pytest.mark.parametrize("case", GOLDEN, ids=[case["name"] for case in GOLDEN])
def test_off_returns_the_same_text(case, monkeypatch):
    monkeypatch.setenv(number_mask.SETTING, "off")
    text = case["input"]
    assert number_mask.mask_for_storage(text) is text
    assert number_mask.mask_value_for_storage(text) is text
    assert scrub_for_storage(text)[0] == text


def test_the_quick_check_never_hides_a_match():
    for case in GOLDEN:
        if case["input"] != case["output"]:
            assert number_mask._FOUR_DIGITS.search(case["input"]) and number_mask._LABEL_HINT.search(case["input"])


@pytest.mark.parametrize("bank", ["bank", "my Bank", "bank's", "banks", "branch", "בנק", "הבנק", "סניף"])
@pytest.mark.parametrize("site", ["X", "GitHub", "x.com", "Stack Overflow"])
def test_a_bank_word_beside_a_site_is_never_a_public_profile(bank, site):
    gaps = [
        " ",
        "  ",
        " " * 9,
        " " * 80,
        "\t",
        "\u00a0",
        "\u2003 ",
        "-",
        " - ",
        " \u2013 ",
        ": ",
        " (",
        ", ",
        "\u200f ",
        "\r",
    ]
    for gap in gaps:
        for account in ("account", "user account:", "account number"):
            text = f"{bank}{gap}{site} {account} "
            assert number_mask.mask_labelled_numbers(text + "1234567") == text + MARK, repr(text)
    public = f"my {site} account 1234567"
    assert number_mask.mask_labelled_numbers(public) == public


def test_values_keep_their_type_and_stay_json(on):
    value = {"account_number": 12345678, "notes": [f"ת.ז {ID}"], "count": 12345678}
    masked = {"account_number": MARK, "notes": [f"ת.ז {MARK}"], "count": 12345678}
    assert number_mask.mask_value_for_storage(value) == masked
    assert json.loads(number_mask.mask_value_for_storage(json.dumps(value))) == masked
    not_a_number = number_mask.mask_value_for_storage('{"a": NaN, "note": "passport %s"}' % ID)
    assert json.loads(not_a_number)["note"] == f"passport {MARK}"
    assert number_mask.mask_value_for_storage(None) is None
    assert number_mask.mask_value_for_storage(12345678) == 12345678


def test_json_keys_stay_so_no_value_is_lost(on):
    value = {f"passport {ID}": "a", "passport 000000000": "b", "account_number": ACCOUNT}
    masked = {**value, "account_number": MARK}
    assert number_mask.mask_value_for_storage(value) == masked
    assert json.loads(number_mask.mask_value_for_storage(json.dumps(value, indent=2))) == masked


@pytest.mark.parametrize("case", POINTERS["cases"], ids=[case["name"] for case in POINTERS["cases"]])
def test_metadata_keeps_its_pointers(case, on, store):
    assert POINTERS["fields"] == sorted(number_mask.POINTER_FIELDS)
    assert number_mask.mask_metadata_for_storage(case["input"]) == case["output"]
    assert json.loads(number_mask.mask_metadata_for_storage(json.dumps(case["input"]))) == case["output"]
    insert_canonical_chunk(store.conn, {"id": "a", "content": "text", "metadata": case["input"]})
    assert json.loads(store.conn.execute("SELECT metadata FROM chunks").fetchone()[0]) == case["output"]


def test_closing_a_bracket_does_not_copy_the_open_ones():
    numbers = PersonalNumberFilter(readable_json=True)
    numbers.mask("[[")
    still_open = numbers._open
    assert numbers.mask("]") == "]"
    assert numbers._open is still_open and len(still_open) == 1


# ── The setting ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "value,expected",
    [("labelled", True), (" Labelled ", True), ("", False), ("off", False), ("0", False), ("1", False), ("all", False)],
)
def test_only_labelled_turns_it_on(monkeypatch, value, expected):
    monkeypatch.setenv(number_mask.SETTING, value)
    assert number_mask.enabled() is expected


class TestAnExportedEnvFile:
    """A file the shell exported must not decide what these tests see."""

    @pytest.fixture(scope="class", autouse=True, params=["labelled", "off"])
    @classmethod
    def exported(cls, request, tmp_path_factory):
        env_file = tmp_path_factory.mktemp("exported") / "brainlayer.env"
        env_file.write_text(f"{number_mask.SETTING}={request.param}\n")
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("BRAINLAYER_ENV_FILE", str(env_file))
            yield str(env_file)

    @pytest.mark.parametrize("value,expected", [("labelled", True), ("off", False)])
    def test_is_hidden_from_every_test(self, value, expected, monkeypatch):
        monkeypatch.setenv(number_mask.SETTING, value)
        assert number_mask.effective_setting() == (expected, "environment")

    def test_does_not_beat_the_on_fixture(self, exported, monkeypatch, request):
        monkeypatch.setenv("BRAINLAYER_ENV_FILE", exported)
        request.getfixturevalue("on")
        assert number_mask.effective_setting() == (True, "environment")


def test_off_without_any_setting(monkeypatch, tmp_path):
    monkeypatch.delenv(number_mask.SETTING, raising=False)
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(tmp_path / "absent.env"))
    assert number_mask.enabled() is False


@pytest.mark.parametrize("case", ENV_FILES, ids=[case["name"] for case in ENV_FILES])
def test_the_env_file_wins_exactly_as_the_launcher_reads_it(case, monkeypatch, tmp_path):
    """The same cases run in PersonalNumberMaskTests.swift."""
    env_file = tmp_path / "brainlayer.env"
    env_file.write_text(case["file"], newline="")
    inherited = {} if case.get("inherited") is None else {number_mask.SETTING: case["inherited"]}
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(env_file))
    monkeypatch.delenv(number_mask.SETTING)
    for name, value in inherited.items():
        monkeypatch.setenv(name, value)
    assert number_mask.enabled() is case["enabled"]

    launched = subprocess.run(
        [ROOT / "scripts/launchd/brainlayer-env-run.sh", "/usr/bin/printenv", number_mask.SETTING],
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "BRAINLAYER_ENV_FILE": str(env_file), **inherited},
        capture_output=True,
        text=True,
    )
    assert number_mask._is_labelled(launched.stdout.removesuffix("\n")) is case["enabled"], launched.stderr


def test_an_unreadable_env_file_is_logged_and_leaves_the_environment_in_charge(on, monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(tmp_path))
    with caplog.at_level(logging.WARNING):
        assert number_mask.effective_setting() == (True, "environment")
    assert "Could not read the env file" in caplog.text


@pytest.mark.parametrize(
    "file,etime,expected",
    [
        ("labelled", "01:00", ("labelled", "env file", False)),
        ("labelled", "2-03:04:05", ("labelled", "env file", True)),
        ("off", "03:04:05", ("off", "env file", True)),
        # The file may have named the setting when BrainBar started.
        (None, "03:04:05", ("off", "environment", True)),
        (None, "01:00", ("off", "environment", False)),
    ],
)
def test_doctor_shows_the_setting_and_when_brainbar_is_behind(file, etime, expected, monkeypatch, tmp_path):
    from brainlayer.doctor import DoctorResult, _check_personal_number_mask

    env_file = tmp_path / "brainlayer.env"
    env_file.write_text("SYNTHETIC_OTHER=kept-out\n" + (f"{number_mask.SETTING}={file}\n" if file else ""))
    changed = env_file.stat().st_mtime - 600
    os.utime(env_file, (changed, changed))
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(env_file))
    listing = f"   {etime} /Applications/BrainBar.app/Contents/MacOS/BrainBarDaemon\n 9-00:00:00 /sbin/launchd\n"
    result = DoctorResult(checked_at="", ok=True, exit_code=0)
    _check_personal_number_mask(result, lambda _args: SimpleNamespace(returncode=0, stdout=listing))
    value, source, behind = expected
    assert result.personal_number_mask == {"value": value, "source": source, "brainbar_restart_needed": behind}
    assert [issue.code for issue in result.issues] == ["personal_number_mask_restart"] * behind
    assert "kept-out" not in json.dumps(result.to_dict())


@pytest.mark.parametrize("missing", ["file", "listing"])
def test_doctor_says_unknown_when_it_cannot_tell(missing, monkeypatch, tmp_path):
    from brainlayer.doctor import DoctorResult, _check_personal_number_mask

    env_file = tmp_path / "brainlayer.env"
    if missing == "listing":
        env_file.write_text(f"{number_mask.SETTING}=labelled\n")
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(env_file))
    result = DoctorResult(checked_at="", ok=True, exit_code=0)
    _check_personal_number_mask(result, lambda _args: SimpleNamespace(returncode=1, stdout=""))
    assert result.personal_number_mask["brainbar_restart_needed"] == "unknown"
    assert not result.issues


# ── Every write path ────────────────────────────────────────────────────────


def entry(path, text=BODY, offset=100):
    return {
        "type": "assistant",
        "timestamp": WHEN,
        "sessionId": "synthetic",
        "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
        "_source_file": str(path),
        "_line_end_offset": offset,
    }


def chunk(text=BODY, **metadata):
    return Chunk(
        content=text,
        content_type=ContentType.ASSISTANT_TEXT,
        value=ContentValue.HIGH,
        metadata={"created_at": WHEN, **metadata},
        char_count=len(text),
    )


def queue_events(queue):
    return [json.loads(line) for path in sorted(queue.glob("*.jsonl")) for line in path.read_text().splitlines()]


def write(writer, store, tmp_path, monkeypatch, text=BODY):
    """Send ``text`` through one real writer."""
    session = tmp_path / "projects" / "-synthetic" / "synthetic.jsonl"
    session.parent.mkdir(parents=True, exist_ok=True)
    session.touch()
    monkeypatch.setenv("BRAINLAYER_DB", str(store.db_path))
    if writer == "watcher":
        assert create_flush_callback(Path(store.db_path), arbitrated=False)([entry(session, text)]) == 1
    elif writer == "watcher-queue":
        queue = tmp_path / "queue"
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
        assert create_flush_callback(Path(store.db_path), arbitrated=True)([entry(session, text)]) == 1
        for event in queue_events(queue):
            _apply_event(store.conn, event)
    elif writer == "index":
        index_chunks_to_sqlite([chunk(text)], str(session), store=store, db_path=store.db_path, defer_embedding=True)
    elif writer == "t3":
        from brainlayer.ingest.t3 import _index_chunks

        _index_chunks([chunk(text, chunk_id="t3:a:b:0")], source_file="t3", project=None, db_path=store.db_path)
    elif writer == "store":
        store_memory(store, None, text, "note", tags=[f"passport {ID}"], function_name=f"passport {ID}")
    elif writer == "digest":
        from brainlayer.pipeline.digest import digest_content

        digest_content(text, store, lambda _text: [0.0] * 1024, title=f"passport {ID}")
    elif writer == "drain-store":
        event = {"chunk_id": "s", "content": text, "tags": [f"passport {ID}"], "metadata": {"account_number": ACCOUNT}}
        _apply_store(store.conn, event)
    elif writer == "drain-hook":
        _apply_hook(store.conn, {"chunk_id": "h", "session_id": "synthetic", "content": text})
    elif writer == "stop":
        hook = load_hook("brainbar-stop-index")
        monkeypatch.delenv("BRAINLAYER_HOOKS_DISABLED", raising=False)
        monkeypatch.delenv("CLAUDE_NON_INTERACTIVE", raising=False)
        monkeypatch.setattr(hook, "PENDING_DIR", tmp_path / "pending")
        queue = tmp_path / "hook-queue"
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
        payload = json.dumps({"session_id": "synthetic", "last_assistant_message": text})
        monkeypatch.setattr(hook.sys, "stdin", io.StringIO(payload))
        if result := hook.main():
            return result
        (note,) = queue.glob("*.jsonl")
        event = json.loads(note.read_text())
        assert event["content"] == "Assistant: " + (MASKED if number_mask.enabled() else BODY)
        _apply_hook(store.conn, event)
    elif writer == "prompt":
        store.conn.execute("CREATE TABLE IF NOT EXISTS injection_events(session_id, query, chunk_ids, token_count)")
        load_hook("brainlayer-prompt-search").record_injection_event(str(store.db_path), "synthetic", text, [], 0)
    elif writer == "postcompact":
        hook = load_hook("brainbar-postcompact")
        payload = json.dumps({"session_id": "synthetic", "compact_summary": text, "trigger": f"passport {ID}"})
        monkeypatch.setattr(hook.sys, "stdin", io.StringIO(payload))
        hook.main()
    elif writer == "chapter":
        indexer = RealtimeIndexer(db_path=str(store.db_path))
        try:
            assert indexer.record_chapter("synthetic", text, f"passport {ID}") is not None
        finally:
            indexer._db.close()
    elif writer == "t3-title":
        from brainlayer.t3_thread_tables import T3ThreadCatalogEntry, plan_t3_thread_rows, write_t3_thread_rows

        entry_ = T3ThreadCatalogEntry("t", "synthetic", text, None, None, None, WHEN, None, None)
        cursor = store.conn.cursor()
        write_t3_thread_rows(cursor, plan_t3_thread_rows(cursor, [entry_]))
    elif writer == "git":
        from brainlayer import git_learning

        commit = {"commit_hash": "a", "message": text, "author": "x", "committed_at": 1.0, "files": []}
        monkeypatch.setattr(git_learning, "_iter_commits", lambda _repo, _since: [commit])
        assert git_learning.learn_git_history(store, [tmp_path])["learned"] == 1
    elif writer == "entity":
        for _ in range(2):  # The second one updates the row.
            store.upsert_entity("p", "person", "Synthetic", metadata={"note": f"passport {ID}"}, description=text)
        store.upsert_entity("q", "person", "Other")
        store.add_relation("r", "p", "q", "knows", properties={"note": f"passport {ID}"}, fact=f"passport {ID}")
        store.link_entity_chunk("p", "e", context=f"passport {ID}")
    elif writer == "agent":
        from brainlayer.pipeline import agent_enrichment

        store.upsert_entity("o", "agent", "Other")
        agent = {"description": text, "relations": [{"target": "Other", "type": "uses", "description": f"ID {ID}"}]}
        monkeypatch.setattr(agent_enrichment, "load_registry", lambda: {"synthetic": agent})
        for _ in range(2):
            agent_enrichment.enrich_agents(str(store.db_path))
    elif writer == "code":
        from brainlayer.pipeline.code_intelligence import _upsert_project

        project = {"name": "synthetic", "repo_dir": "/d", "language": "x", "package_manager": "x", "config_file": "x"}
        stats = dict.fromkeys(["entities_updated", "entities_created", "relations_added", "relations_expired"], 0)
        conn = sqlite3.connect(store.db_path)
        for _ in range(2):
            _upsert_project(conn, {**project, "description": text, "version": f"ID {ID}"}, stats, False, WHEN, WHEN)
        conn.commit()
        conn.close()
    elif writer == "notes":
        store.set_agent_profile("a", {}, notes=text)
        store.record_event("e", "archive", reason=text)
        store.store_operations([{"id": "o", "session_id": "synthetic", "summary": text, "outcome": f"ID {ID}"}])
    else:
        insert_canonical_chunk(store.conn, {"id": "e", "content": "synthetic row"})
        fields = {"summary": text, "tags": [f"passport {ID}"], "key_facts": [text], "resolved_queries": [text]}
        if writer == "enrichment":
            store.update_enrichment("e", **fields)
            store.update_reenrichment_preview("e", summary_v2=text)
        elif writer == "session-enrichment":
            store.upsert_session_enrichment(
                {"session_id": "synthetic", "session_summary": text, "learnings": [text], "mistakes": text}
            )
        elif writer == "replay-enrichment":
            from brainlayer.enrichment_replay import _apply_enrichment as replay

            replay(store, {"id": "e", "content": "synthetic row"}, {**fields, "entities": [{"name": text}]})
        elif writer == "drain-enrichment":
            _apply_enrichment(store.conn, {"chunk_id": "e", "enrichment": fields, "entities": [{"name": text}]})
        else:
            assert writer == "update"
            from brainlayer.mcp import store_handler

            embedded = []
            model = SimpleNamespace(embed_query=lambda body: embedded.append(body) or [0.0] * 1024)
            monkeypatch.setattr(store_handler, "_get_vector_store", lambda: store)
            monkeypatch.setattr(store_handler, "_get_embedding_model", lambda: model)
            asyncio.run(store_handler._brain_update("update", "e", content=text, tags=[f"passport {ID}"]))
            # The vector describes the stored text.
            assert embedded == [store.conn.execute("SELECT content FROM chunks").fetchone()[0]]


CHUNK_WRITERS = ["watcher", "watcher-queue", "index", "t3", "store", "digest", "drain-store", "drain-hook", "stop"]
OTHER_WRITERS = [
    "prompt",
    "postcompact",
    "chapter",
    "enrichment",
    "drain-enrichment",
    "replay-enrichment",
    "session-enrichment",
    "update",
    "t3-title",
    "git",
    "entity",
    "agent",
    "code",
    "notes",
]


@pytest.mark.parametrize("writer", CHUNK_WRITERS + OTHER_WRITERS)
def test_every_writer_masks_when_on(writer, on, store, tmp_path, monkeypatch):
    write(writer, store, tmp_path, monkeypatch)
    stored = list(cells(store.conn))
    assert MASKED in {value.removeprefix("Assistant: ") for _, value in stored}
    leaked = {table for table, value in stored if ID in value or ACCOUNT in value}
    assert not leaked
    assert not any(number_mask.MASKED_FIELDS_KEY in value for _, value in stored)


@pytest.mark.parametrize("writer", CHUNK_WRITERS + OTHER_WRITERS)
def test_every_writer_keeps_the_text_when_off(writer, store, tmp_path, monkeypatch):
    def fail(_text, **_options):
        raise AssertionError("the mask ran while off")

    monkeypatch.setattr(number_mask, "mask_labelled_numbers", fail)
    write(writer, store, tmp_path, monkeypatch)
    stored = list(cells(store.conn))
    assert BODY in {value.removeprefix("Assistant: ") for _, value in stored}
    assert not any(number_mask.MASKED_FIELDS_KEY in value or MARK in value for _, value in stored)


@pytest.mark.parametrize("writer", CHUNK_WRITERS + OTHER_WRITERS)
def test_each_path_masks_the_body_once(writer, on, store, tmp_path, monkeypatch):
    seen = []
    real = number_mask.mask_labelled_numbers

    def count(text, **options):
        body = text.removeprefix("Assistant: ")
        if body in (BODY, MASKED):
            seen.append(body)
        return real(text, **options)

    monkeypatch.setattr(number_mask, "mask_labelled_numbers", count)
    write(writer, store, tmp_path, monkeypatch)
    # Enrichment stores the body in several fields: each is masked once, lists as one JSON value.
    # The entity, agent and code writers each write twice, and notes writes three rows.
    many = {"enrichment": 2, "replay-enrichment": 2, "session-enrichment": 2, "drain-enrichment": 0}
    expected = {**many, "entity": 2, "agent": 2, "code": 2, "notes": 3}.get(writer, 1)
    assert seen == [BODY] * expected


@pytest.mark.parametrize(
    "labels, chosen, expected",
    [
        ([f"passport {ID}", "plain"], [1, 1], [f"passport {MARK}", "plain"]),
        # The label and its number stand side by side only once "plain" is left out.
        (["passport", "plain", ID], [1, 0, 1], ["passport", MARK]),
        (["passport", "plain", ID], [1, 1, 1], ["passport", "plain", ID]),
        (["passport", ID], [0, 1], [ID]),
    ],
)
def test_the_classify_script_masks_the_labels_it_chose(labels, chosen, expected, on, store, tmp_path, monkeypatch):
    script = load_hook("classify-all", "scripts")
    (tmp_path / "training-meta.json").write_text(json.dumps({"active_labels": labels}))
    model = SimpleNamespace(predict=lambda texts: [chosen for _ in texts])
    setfit = SimpleNamespace(SetFitModel=SimpleNamespace(from_pretrained=lambda _path: model))
    monkeypatch.setitem(sys.modules, "setfit", setfit)
    monkeypatch.setattr(script, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(script, "DB_PATH", store.db_path)
    insert_canonical_chunk(store.conn, {"id": "a", "content": "synthetic row"})
    script.main()
    assert stored_tags(store) == expected


def test_queue_event_carries_the_mark_only_when_on(store, tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "off"))
    flush = create_flush_callback(Path(store.db_path), arbitrated=True)
    flush([entry(tmp_path / "synthetic.jsonl")])
    (event,) = queue_events(tmp_path / "off")
    assert BODY in json.dumps(event, ensure_ascii=False) and number_mask.MASKED_FIELDS_KEY not in json.dumps(event)

    monkeypatch.setenv(number_mask.SETTING, "labelled")
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "on"))
    flush([entry(tmp_path / "synthetic.jsonl")])
    (event,) = queue_events(tmp_path / "on")
    assert ID not in json.dumps(event) and number_mask.MASKED_FIELDS_KEY in json.dumps(event)


@pytest.mark.parametrize("tail", ["", "-queued"])
def test_legacy_watcher_suffix_is_replaced_after_masking(on, store, tail):
    from brainlayer.dedupe import _legacy_hash

    old = _legacy_hash(BODY)[:16]
    assert old != normalized_exact_hash(BODY)[:16]
    event = {"kind": "watcher_chunk", "content": BODY, "chunk_id": f"rt-12345678-{old}{tail}", "created_at": WHEN}
    _apply_event(store.conn, event)
    expected = f"rt-12345678-{normalized_exact_hash(MASKED)[:16]}{tail}"
    assert store.conn.execute("SELECT id, content FROM chunks").fetchall() == [(expected, MASKED)]


def test_an_event_queued_before_the_setting_is_masked_by_the_drain(store, tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    create_flush_callback(Path(store.db_path), arbitrated=True)([entry(tmp_path / "synthetic.jsonl")])
    monkeypatch.setenv(number_mask.SETTING, "labelled")
    (event,) = queue_events(tmp_path / "queue")
    _apply_event(store.conn, event)
    assert store.conn.execute("SELECT content FROM chunks").fetchall() == [(MASKED,)]


# "insert into DB" is prose in a docstring.
TEXT_WRITE = re.compile(
    r"\b(?:INSERT(?:\s+OR\s+\w+)?\s+INTO|REPLACE\s+INTO|UPDATE(?:\s+OR\s+\w+)?(?=\s+\S+[\"\s]+SET\b))"
    r"\s+[\"'`\[\\]*(?!DB\b)(\{?\w+\}?)",
    re.IGNORECASE,
)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE chunks SET tags = ?",
        "update chunks set tags=? where id=?",
        'insert or ignore into "chunks" (id) values (?)',
        'UPDATE \\"chunks\\" SET tags = ?',
        "replace into [chunks] values (?)",
        "Update `chunks`\n   Set tags = ?",
    ],
)
def test_the_writer_search_reads_any_case_and_quoted_names(statement):
    assert TEXT_WRITE.findall(statement) == ["chunks"]


def test_every_table_a_file_writes_has_a_decision():
    """A new write fails here until writers.json says whether it masks. It counts per file and table."""
    found = {}
    for folder, pattern in WRITERS["scanned"].items():
        for path in sorted((ROOT / folder).rglob(pattern)):
            for table in TEXT_WRITE.findall(path.read_text(encoding="utf-8")):
                if not re.fullmatch(WRITERS["search_copies_and_bookkeeping"], table):
                    key = f"{path.relative_to(ROOT)} {table}"
                    found[key] = found.get(key, 0) + 1
    decided = {key: value["statements"] for key, value in WRITERS["decisions"].items()}
    assert found == decided, "decide whether each new write masks labelled numbers, then record it in writers.json"
    assert {value["decision"].split(":")[0] for value in WRITERS["decisions"].values()} <= set(WRITERS["meaning"])


# ── When the mask fails ─────────────────────────────────────────────────────


@pytest.fixture
def broken(on, monkeypatch):
    def fail(_text, **_options):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(number_mask, "mask_labelled_numbers", fail)


@pytest.mark.parametrize(
    "writer", [w for w in CHUNK_WRITERS + OTHER_WRITERS if w not in ("stop", "prompt", "postcompact", "chapter")]
)
def test_a_failing_mask_raises_and_stores_nothing(writer, broken, store, tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="synthetic failure"):
        write(writer, store, tmp_path, monkeypatch)
    assert not [table for table, value in cells(store.conn) if ID in value or ACCOUNT in value]


@pytest.mark.parametrize("writer", ["postcompact", "chapter"])
def test_a_chapter_the_mask_failed_on_is_kept_without_its_text(writer, broken, store, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    with caplog.at_level(logging.WARNING):
        write(writer, store, tmp_path, monkeypatch)
    (line,) = [record.getMessage() for record in caplog.records if "number mask failed" in record.getMessage()]
    assert "RuntimeError" in line and ID not in caplog.text and ACCOUNT not in caplog.text
    rows = store.conn.execute("SELECT session_id, chapter_index, compact_summary, trigger FROM chapters").fetchall()
    assert rows == [("synthetic", 0, "[summary withheld: the number mask failed]", "unknown")]
    assert not queue_events(tmp_path / "queue")


def test_a_turn_the_mask_failed_on_leaves_only_a_refusal(broken, store, tmp_path, monkeypatch, caplog):
    with caplog.at_level(logging.WARNING):
        assert write("stop", store, tmp_path, monkeypatch) == 1
    assert "RuntimeError" in caplog.text and ID not in caplog.text and ACCOUNT not in caplog.text
    assert "refused turn" in caplog.text
    assert not list((tmp_path / "hook-queue").glob("*"))
    assert not list(store.conn.execute("SELECT 1 FROM chunks"))


def test_prompt_telemetry_the_mask_failed_on_is_dropped_with_a_line(broken, store, tmp_path, monkeypatch, capsys):
    write("prompt", store, tmp_path, monkeypatch)
    logged = capsys.readouterr().err
    assert "number mask failed (RuntimeError)" in logged and ID not in logged and ACCOUNT not in logged
    assert not list(store.conn.execute("SELECT 1 FROM injection_events"))


# ── Merging, hashes and search ──────────────────────────────────────────────


@pytest.mark.parametrize("route", ["same row again", "same text, new id", "changed text"])
def test_tags_are_masked_on_every_merge_route(route, on, store):
    event = {"kind": "watcher_chunk", "chunk_id": "a", "content": "A synthetic body.", "created_at": WHEN}
    again = {"same row again": {}, "same text, new id": {"chunk_id": "b"}, "changed text": {"content": "Another body."}}
    _apply_event(store.conn, event)
    _apply_event(store.conn, {**event, **again[route], "tags": [f"passport {ID}"]})
    assert json.loads(store.conn.execute("SELECT tags FROM chunks").fetchone()[0]) == [f"passport {MARK}"]
    assert ID not in json.dumps([value for _, value in cells(store.conn)])


def test_a_masked_t3_title_is_not_rewritten_on_reread(on, store, tmp_path, monkeypatch):
    from brainlayer.t3_thread_tables import T3ThreadCatalogEntry, count_changes, plan_t3_thread_rows

    write("t3-title", store, tmp_path, monkeypatch)
    entry_ = T3ThreadCatalogEntry("t", "synthetic", BODY, None, None, None, WHEN, None, None)
    cursor = store.conn.cursor()
    assert count_changes(cursor, plan_t3_thread_rows(cursor, [entry_])) == 0


@pytest.mark.parametrize("writer", ["index", "t3", "drain-store", "drain-hook"])
def test_a_reread_under_the_same_id_keeps_a_row_masked_at_rest(writer, store, tmp_path, monkeypatch):
    """The at-rest run changes text in place and keeps every id, so a reread finds its own row."""
    write(writer, store, tmp_path, monkeypatch)
    ((row_id, content),) = store.conn.execute("SELECT id, content FROM chunks").fetchall()
    masked = content.replace(ID, MARK).replace(ACCOUNT, MARK)
    fields = compute_dedupe_fields(masked, WHEN)
    store.conn.execute(
        "UPDATE chunks SET content = ?, content_hash = ?, dedupe_hash = ? WHERE id = ?",
        (masked, canonical_content_hash(masked), fields.dedupe_hash, row_id),
    )
    monkeypatch.setenv(number_mask.SETTING, "labelled")
    write(writer, store, tmp_path, monkeypatch)
    assert store.conn.execute("SELECT id, content FROM chunks").fetchall() == [(row_id, masked)]


@pytest.mark.parametrize("writer", ["watcher", "watcher-queue"])
def test_a_masked_reread_merges_with_a_row_masked_at_rest(writer, on, store, tmp_path, monkeypatch):
    """The at-rest run masks in place, so the row keeps the id made from the unmasked text."""
    fields = compute_dedupe_fields(MASKED, WHEN)
    old_id = "rt-old-" + normalized_exact_hash(BODY)[:16]
    session = tmp_path / "projects" / "-synthetic" / "synthetic.jsonl"
    write(writer, store, tmp_path, monkeypatch)
    row = store.conn.execute("SELECT id, project, content_type FROM chunks").fetchone()
    store.conn.execute("DELETE FROM chunks")
    insert_canonical_chunk(
        store.conn,
        {
            "id": old_id,
            "content": MASKED,
            "project": row[1],
            "content_type": row[2],
            "created_at": WHEN,
            "source": "realtime_watcher",
            "source_file": str(session),
            "dedupe_hash": fields.dedupe_hash,
            "simhash": fields.simhash,
            **{f"simhash_band_{i}": band for i, band in enumerate(fields.bands)},
        },
    )
    assert old_id != row[0]
    write(writer, store, tmp_path / "again", monkeypatch)
    assert store.conn.execute("SELECT id, content FROM chunks").fetchall() == [(old_id, MASKED)]


@pytest.mark.parametrize("writer", ["watcher", "watcher-queue", "index", "t3", "drain-store", "drain-hook"])
def test_reading_the_same_text_twice_stores_one_row(writer, on, store, tmp_path, monkeypatch):
    write(writer, store, tmp_path, monkeypatch)
    write(writer, store, tmp_path, monkeypatch)
    assert store.conn.execute("SELECT content FROM chunks").fetchall() == [(MASKED,)]


def test_t3_reread_of_a_masked_row_writes_nothing(on, store):
    from brainlayer.ingest.t3 import _index_chunks

    args = {"source_file": "t3", "project": None, "db_path": store.db_path}
    assert _index_chunks([chunk(chunk_id="t3:a:b:0")], **args) == 1
    assert _index_chunks([chunk(chunk_id="t3:a:b:0")], **args) == 0


def test_t3_ids_and_ownership_ignore_the_mask(monkeypatch):
    from brainlayer.ingest.t3 import _storage_safe_identity
    from brainlayer.ingest.t3_ownership import normalized_message_text

    raw = f"t3:ID {ID}:message:0"
    monkeypatch.setenv(number_mask.SETTING, "labelled")
    assert _storage_safe_identity(raw, digest_of=raw) == raw
    # Ownership compares a T3 message with stored rows, which are masked.
    assert normalized_message_text(BODY) == normalized_message_text(MASKED)


def test_hashes_describe_the_masked_text(on, store):
    stale = compute_dedupe_fields(BODY, WHEN)
    row = insert_canonical_chunk(
        store.conn,
        {"id": "a", "content": BODY, "created_at": WHEN, "dedupe_hash": stale.dedupe_hash, "char_count": len(BODY)},
    )
    assert row["content"] == MASKED and row["char_count"] == len(MASKED)
    assert row["dedupe_hash"] == compute_dedupe_fields(MASKED, WHEN).dedupe_hash
    assert ID not in row["preview_text"]
    assert number_mask.MASKED_FIELDS_KEY not in prepare_canonical_insert({"id": "b", "content": BODY})


def test_identifiers_paths_and_hashes_are_never_masked(on):
    values = {
        "id": f"ID {ID}",
        "content": "text",
        "source_file": f"/tmp/passport {ID}.jsonl",
        "source_uri": f"passport {ID}",
        "project": f"account {ACCOUNT}",
        "content_hash": f"ID {ID}",
    }
    assert {**values, number_mask.MASKED_FIELDS_KEY: ["content"]} == scrub_chunk_values(values)


def test_hebrew_beside_a_masked_number_is_searchable(on, store):
    body = json.dumps({"note": f"הטופס של דוגמה ת.ז {ID} בלשכה"}, ensure_ascii=False)
    insert_canonical_chunk(store.conn, {"id": "a", "content": body})
    for word in ("הטופס", "דוגמה", "בלשכה"):
        hits = store.conn.execute("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?", (f'"{word}"',))
        assert hits.fetchone()[0] == 1, word
    (content,) = store.conn.execute("SELECT content FROM chunks").fetchone()
    assert json.loads(content) == {"note": f"הטופס של דוגמה ת.ז {MARK} בלשכה"}


def test_shared_scrub_helpers_mask_after_credentials(on):
    token = "ghp_" + "0" * 36
    content, metadata = scrub_for_storage(f"{token} passport {ID}")
    assert token not in content and content.endswith(f"passport {MARK}")
    assert metadata["secret_scrub_redactions"]
    assert scrub_tags([f"passport {ID}", 5])[0] == [f"passport {MARK}", 5]


# ── Tags ────────────────────────────────────────────────────────────────────


def stored_tags(store):
    ((tags,),) = store.conn.execute("SELECT tags FROM chunks").fetchall()
    return json.loads(tags) if tags else []


@pytest.mark.parametrize("route", ["drain-store", "watcher", "insert", "insert json", "enrichment", "drain-enrichment"])
def test_a_tag_list_is_masked_as_one_list(route, on, store):
    """The same cases run in PersonalNumberMaskTests.swift."""
    for case in TAG_LISTS:
        tags = case["input"]
        store.conn.execute("DELETE FROM chunks")
        if route == "drain-store":
            _apply_store(store.conn, {"chunk_id": "a", "content": "synthetic row", "tags": tags})
        elif route == "watcher":
            event = {"kind": "watcher_chunk", "chunk_id": "a", "content": "synthetic row", "created_at": WHEN}
            _apply_event(store.conn, {**event, "tags": tags})
        elif route.startswith("insert"):
            given = json.dumps(tags) if route == "insert json" else tags
            insert_canonical_chunk(store.conn, {"id": "a", "content": "synthetic row", "tags": given})
        else:
            insert_canonical_chunk(store.conn, {"id": "a", "content": "synthetic row"})
            if route == "enrichment":
                store.update_enrichment("a", tags=tags)
            else:
                _apply_enrichment(store.conn, {"chunk_id": "a", "enrichment": {"tags": tags}})
        assert stored_tags(store) == case["output"], case["name"]


def queued(route, tags, folder, monkeypatch):
    """Queue ``tags`` through one real writer and return the one event in its file."""
    from brainlayer import queue_io
    from brainlayer.mcp import store_handler

    if route == "store":
        queue_io.enqueue_store(content="synthetic row", chunk_id="a", tags=tags, queue_dir=folder)
    elif route == "watcher":
        event = {"chunk_id": "a", "content": "synthetic row", "metadata": {}, "source_file": "s", "created_at": WHEN}
        optional = dict.fromkeys(["project", "content_type", "value_type", "sender", "conversation_id"])
        queue_io.enqueue_watcher_chunk(**event, **optional, tags=tags, numbers_masked=[], queue_dir=folder)
    elif route == "enrichment":
        queue_io.enqueue_enrichment_updates([{"chunk_id": "a", "enrichment": {"tags": tags}}], queue_dir=folder)
    else:

        def full(*_args, **_options):
            raise OSError("synthetic full disk")

        folder.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(queue_io, "enqueue_jsonl", full)
        monkeypatch.setattr(store_handler, "_get_pending_store_path", lambda: folder / "pending-stores.jsonl")
        store_handler._queue_store({"content": "synthetic row", "chunk_id": "a", "tags": tags})
    (event,) = queue_events(folder)
    return event


QUEUES = ["store", "watcher", "enrichment", "fallback"]


@pytest.mark.parametrize("route", QUEUES)
def test_a_queue_file_holds_masked_tags(route, on, store, tmp_path, monkeypatch):
    for index, case in enumerate(TAG_LISTS):
        event = queued(route, case["input"], tmp_path / str(index), monkeypatch)
        tags = event["enrichment"]["tags"] if route == "enrichment" else event["tags"]
        assert tags == case["output"], case["name"]
        marked = "tags" in event.get(number_mask.MASKED_FIELDS_KEY, [])
        assert marked == (route in ("store", "watcher") and bool(case["input"])), case["name"]
        if route == "fallback":
            continue
        # The drain stores what the file holds: a second pass must not reach further.
        store.conn.execute("DELETE FROM chunks")
        if route == "enrichment":
            insert_canonical_chunk(store.conn, {"id": "a", "content": "synthetic row"})
        _apply_event(store.conn, event)
        assert stored_tags(store) == case["output"], case["name"]


@pytest.mark.parametrize("route", QUEUES)
def test_a_queue_file_is_unchanged_when_off(route, tmp_path, monkeypatch):
    event = queued(route, ["passport", ID], tmp_path / "queue", monkeypatch)
    assert (event["enrichment"] if route == "enrichment" else event)["tags"] == ["passport", ID]
    assert "tags" not in event.get(number_mask.MASKED_FIELDS_KEY, [])


@pytest.mark.parametrize("route", QUEUES)
def test_raw_tags_are_never_queued_when_the_mask_fails(route, broken, tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="synthetic failure"):
        queued(route, ["passport", ID], tmp_path / "queue", monkeypatch)
    assert not [path for path in tmp_path.rglob("*.jsonl") if ID in path.read_text()]


@pytest.mark.parametrize("route", ["store", "watcher", "fallback"])
def test_a_credential_in_a_queued_tag_is_still_counted(route, on, store, tmp_path, monkeypatch):
    token = "ghp_" + "0" * 36
    event = queued(route, ["passport", ID, token], tmp_path / "queue", monkeypatch)
    assert token not in json.dumps(event)
    if route == "fallback":
        assert event["secret_scrub_redactions"] == ["github"]
        return
    assert event["metadata"]["secret_scrub_redactions"] == ["github"]
    _apply_event(store.conn, event)
    ((metadata,),) = store.conn.execute("SELECT metadata FROM chunks").fetchall()
    assert json.loads(metadata)["secret_scrub_redactions"]


def test_the_drain_trusts_a_true_marker_only(on, store):
    for marked, expected in ((["content"], MARK), (["content", "tags"], ID)):
        store.conn.execute("DELETE FROM chunks")
        event = {"chunk_id": "a", "content": "synthetic row", "tags": ["passport", ID]}
        _apply_store(store.conn, {**event, number_mask.MASKED_FIELDS_KEY: marked})
        assert stored_tags(store) == ["passport", expected]


@pytest.mark.parametrize("as_text", [False, True])
def test_session_topic_tags_are_masked_as_one_list(as_text, on, store):
    for case in TAG_LISTS:
        tags = json.dumps(case["input"]) if as_text else case["input"]
        store.upsert_session_enrichment({"session_id": "synthetic", "topic_tags": tags})
        ((stored,),) = store.conn.execute("SELECT topic_tags FROM session_enrichments").fetchall()
        assert (json.loads(stored) if stored else []) == case["output"], case["name"]


def test_a_masked_number_item_becomes_text_and_the_others_keep_their_type(on):
    tags = ["passport", int(ID), 7, 1.5, True, None, "plain"]
    assert number_mask.mask_tags_for_storage(tags) == ["passport", MARK, 7, 1.5, True, None, "plain"]


def test_an_update_masks_the_tag_list(on, store, monkeypatch):
    from brainlayer.mcp import store_handler

    insert_canonical_chunk(store.conn, {"id": "a", "content": "synthetic row"})
    monkeypatch.setattr(store_handler, "_get_vector_store", lambda: store)
    asyncio.run(store_handler._brain_update("update", "a", tags=["note", "passport", ID]))
    assert stored_tags(store) == ["note", "passport", MARK]


def test_scrub_tags_masks_the_list_and_keeps_what_it_found(on):
    token = "ghp_" + "0" * 36
    tags, found = scrub_tags(["passport", ID, token, 5, None])
    assert tags[:2] == ["passport", MARK] and tags[3:] == [5, None] and token not in tags[2]
    assert found["secret_scrub_redactions"]


@pytest.mark.parametrize("setting", ["labelled", "off"])
def test_a_tag_list_with_nothing_to_mask_is_not_rewritten(setting, monkeypatch):
    monkeypatch.setenv(number_mask.SETTING, setting)
    text = '[ "bank account","2026" ,"caf\\u00e9",  "\u05d0", "passport","note","%s"]' % ID
    assert scrub_for_storage(text)[0] == text
    row = scrub_chunk_values({"tags": text})
    assert json.loads(row["tags"]) == json.loads(text)
    tags = ["passport", "note", ID, ID]
    assert scrub_tags(tags)[0] == tags
    if setting == "off":
        assert scrub_tags(["passport", ID])[0] == ["passport", ID]
    assert scrub_for_storage(f"passport {ID}", numbers=False)[0] == f"passport {ID}"


def test_a_timestamp_is_never_a_labelled_number(on):
    now = datetime.now(timezone.utc).isoformat()
    metadata = {
        "created_at": now,
        "ingest_queued_at": 1790000000.25,
        "session_id": "0190a1b2-0000-7000-8000-123456782000",
    }
    assert number_mask.mask_value_for_storage(metadata) == metadata


# ── Row ids and id_digest never leak a masked personal number (#2058) ───────


def _run_stop_hook(tmp_path, monkeypatch, *, session_id, text, cwd="/work/demo"):
    hook = load_hook("brainbar-stop-index")
    monkeypatch.delenv("BRAINLAYER_HOOKS_DISABLED", raising=False)
    monkeypatch.delenv("CLAUDE_NON_INTERACTIVE", raising=False)
    monkeypatch.setattr(hook, "PENDING_DIR", tmp_path / "pending")
    queue = tmp_path / "stop-queue"
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
    payload = json.dumps({"session_id": session_id, "last_assistant_message": text, "cwd": cwd})
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(payload))
    assert hook.main() is None
    (note,) = sorted(queue.glob("*.jsonl"))
    return json.loads(note.read_text(encoding="utf-8"))


@pytest.mark.parametrize("route", ["stop", "direct", "drain"])
@pytest.mark.parametrize("suffix", ["ordinary text", "ghp_" + "0" * 36], ids=["plain", "credential"])
def test_mask_off_keeps_original_turn_identity(route, suffix, store, tmp_path, monkeypatch):
    monkeypatch.setenv(number_mask.SETTING, "off")
    session = "identity-test"
    text = f"Please keep the original identity of this synthetic turn with {suffix}"
    raw = f"Assistant: {text}"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    expected = f"rt-identity-{digest}"
    if route == "stop":
        event = _run_stop_hook(tmp_path, monkeypatch, session_id=session, text=text)
        assert (event["chunk_id"], event["content_hash"]) == (expected, digest)
        _apply_hook(store.conn, event)
    elif route == "direct":
        store.conn.execute("ALTER TABLE chunks ADD COLUMN chunk_id TEXT")
        store.conn.execute("ALTER TABLE chunks ADD COLUMN session_id TEXT")
        indexer = RealtimeIndexer(db_path=str(store.db_path), queue_dir=str(tmp_path / "queue"))
        try:
            assert indexer.index_response(session, text, "/work/demo") == expected
        finally:
            indexer.close()
    else:
        # 1.6.55 RealtimeIndexer queued the raw body and its digest.
        _apply_hook(store.conn, {"session_id": session, "content": raw, "content_hash": digest})
    row = store.conn.execute("SELECT id, metadata, content FROM chunks").fetchone()
    assert (row[0], json.loads(row[1])["id_digest"]) == (expected, digest)
    assert row[2] == scrub_for_storage(raw)[0]


def test_mask_off_stop_replaces_a_lone_surrogate_before_hashing(store, tmp_path, monkeypatch):
    monkeypatch.setenv(number_mask.SETTING, "off")
    event = _run_stop_hook(tmp_path, monkeypatch, session_id="surrogate", text=BODY + "\ud800")
    _apply_hook(store.conn, event)
    raw = f"Assistant: {BODY}\ufffd"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    assert (event["content"], event["content_hash"]) == (raw, digest)
    assert store.conn.execute("SELECT id, content FROM chunks").fetchall() == [(f"rt-surrogat-{digest}", raw)]


def test_masked_stop_uses_sqlite_text_for_identity(on, store, tmp_path, monkeypatch):
    text = BODY + "\ud800"
    event = _run_stop_hook(tmp_path, monkeypatch, session_id="surrogate", text=text)
    _apply_hook(store.conn, event)
    row_id, content, metadata = store.conn.execute("SELECT id, content, metadata FROM chunks").fetchone()
    assert content == f"Assistant: {MASKED}\\ud800"
    digest = hashlib.sha256(content.encode()).hexdigest()[:16]
    assert event["content_hash"] == json.loads(metadata)["id_digest"] == digest
    assert event["chunk_id"] == row_id == f"rt-surrogat-{digest}"


def _store_turn_for_hash_audit(route, number, tmp_path, monkeypatch):
    """Store one synthetic turn carrying an 8-digit account number and return (row_dict, content)."""
    session_id = "sess-2058-audit"
    text = (
        f"Please note Bank account {number} is on file for this synthetic verification test "
        "covering masked personal numbers in stored turns."
    )
    raw_turn = f"Assistant: {text}"
    raw_digest = hashlib.sha256(raw_turn.encode()).hexdigest()[:16]
    run_dir = tmp_path / f"{route}-{number}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if route == "indexer-direct":
        db_path = run_dir / "direct.db"
        indexer = RealtimeIndexer(db_path=str(db_path), queue_dir=str(run_dir / "queue"))
        try:
            assert indexer.index_response(session_id, text, "/work/demo") is not None
        finally:
            indexer.close()
        with sqlite3.connect(db_path) as conn:
            cols = [info[1] for info in conn.execute("PRAGMA table_info(chunks)")]
            values = conn.execute("SELECT * FROM chunks").fetchone()
        return dict(zip(cols, values, strict=True))

    db = VectorStore(run_dir / "store.db")
    _ensure_watcher_liveness_schema(db.conn)
    try:
        if route == "stop":
            event = _run_stop_hook(run_dir, monkeypatch, session_id=session_id, text=text)
            _apply_hook(db.conn, event)
        elif route == "indexer-queue":
            queue = run_dir / "indexer-queue"
            indexer = RealtimeIndexer(db_path=str(db.db_path), queue_dir=str(queue))
            try:
                assert indexer.index_response(session_id, text, "/work/demo") is None
            finally:
                indexer.close()
            (event,) = queue_events(queue)
            assert number not in json.dumps(event)
            _apply_hook(db.conn, event)
        elif route == "drain-hook-unmasked":
            event = {
                "kind": "hook_chunk",
                "session_id": session_id,
                "chunk_id": f"rt-{session_id[:8]}-{raw_digest}",
                "content": raw_turn,
                "content_hash": raw_digest,
                "project": "demo",
                "source_file": "realtime-hook",
                "created_at": WHEN,
            }
            _apply_hook(db.conn, event)
        elif route == "drain-hook-legacy-masked":
            event = {
                "kind": "hook_chunk",
                "session_id": session_id,
                "chunk_id": f"rt-{session_id[:8]}-{raw_digest}",
                "content": raw_turn.replace(number, MARK),
                "content_hash": raw_digest,
                "project": "demo",
                "source_file": "realtime-hook",
                "created_at": WHEN,
                number_mask.MASKED_FIELDS_KEY: ["content"],
            }
            _apply_hook(db.conn, event)
        elif route == "drain-watcher-unmasked":
            queue = run_dir / "watcher-queue"
            monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
            monkeypatch.setenv(number_mask.SETTING, "off")
            session_file = run_dir / "projects" / "-synthetic" / "synthetic.jsonl"
            session_file.parent.mkdir(parents=True, exist_ok=True)
            session_file.touch()
            assert create_flush_callback(Path(db.db_path), arbitrated=True)([entry(session_file, text)]) == 1
            monkeypatch.setenv(number_mask.SETTING, "labelled")
            (event,) = queue_events(queue)
            _apply_event(db.conn, event)
        else:
            raise AssertionError(route)

        cols = [info[1] for info in db.conn.execute("PRAGMA table_info(chunks)")]
        values = db.conn.execute("SELECT * FROM chunks").fetchone()
        return dict(zip(cols, values, strict=True))
    finally:
        db.close()


def _row_hashes(row):
    hashes = set()
    for column in ("id", "chunk_id", "brick_id"):
        value = row.get(column)
        if isinstance(value, str) and "-" in value:
            hashes.add(value.rsplit("-", 1)[-1])
    for column in ("content_hash", "dedupe_hash"):
        value = row.get(column)
        if isinstance(value, str) and value:
            hashes.add(value)
    raw_meta = row.get("metadata")
    if isinstance(raw_meta, str) and raw_meta:
        meta = json.loads(raw_meta)
        if isinstance(meta, dict) and isinstance(meta.get("id_digest"), str):
            hashes.add(meta["id_digest"])
    return hashes


@pytest.mark.parametrize(
    "route",
    [
        "stop",
        "indexer-direct",
        "indexer-queue",
        "drain-hook-unmasked",
        "drain-hook-legacy-masked",
        "drain-watcher-unmasked",
    ],
)
def test_a_masked_turn_number_cannot_be_guessed_from_any_stored_hash(route, on, tmp_path, monkeypatch):
    secret = "23456789"
    row = _store_turn_for_hash_audit(route, secret, tmp_path, monkeypatch)
    masked_content = row["content"]
    assert MARK in masked_content and secret not in masked_content

    kept_hashes = _row_hashes(row)
    assert kept_hashes

    # Try candidates around and including the real 8-digit number against every hash kept in the row.
    for candidate in range(int(secret) - 1000, int(secret) + 1000):
        guess = masked_content.replace(MARK, f"{candidate:08d}", 1)
        full_sha = hashlib.sha256(guess.encode("utf-8", "surrogatepass")).hexdigest()
        exact = normalized_exact_hash(guess)
        candidate_hashes = {full_sha, full_sha[:16], canonical_content_hash(guess), exact, exact[:16]}
        assert kept_hashes.isdisjoint(candidate_hashes), (route, candidate)

    # A different 8-digit number produces the exact same hashes, proving zero dependence on the digits.
    other = _store_turn_for_hash_audit(route, "87654321", tmp_path, monkeypatch)
    assert _row_hashes(other) == kept_hashes
    for column in ("id", "chunk_id", "brick_id", "content_hash", "dedupe_hash", "simhash"):
        if column in row:
            assert other[column] == row[column], (route, column)


@pytest.mark.parametrize("order", ["direct-then-queue", "queue-then-direct", "indexer-queue-and-stop"])
def test_storing_a_masked_turn_directly_and_through_the_queue_gives_one_row(order, on, store, tmp_path, monkeypatch):
    session_id = "sess-2058-dedup"
    text = "Please note Bank account 23456789 is on file for this synthetic test."
    cwd = "/work/demo"

    if order in ("direct-then-queue", "queue-then-direct"):
        # Enable RealtimeIndexer's direct-write path on the same chunks table that drain writes to.
        store.conn.execute("ALTER TABLE chunks ADD COLUMN chunk_id TEXT")
        store.conn.execute("ALTER TABLE chunks ADD COLUMN session_id TEXT")

    def write_direct():
        indexer = RealtimeIndexer(db_path=str(store.db_path), queue_dir=str(tmp_path / "fallback"))
        try:
            return indexer.index_response(session_id, text, cwd)
        finally:
            indexer.close()

    def write_stop_queue():
        event = _run_stop_hook(tmp_path / "stop", monkeypatch, session_id=session_id, text=text, cwd=cwd)
        _apply_hook(store.conn, event)
        return event["chunk_id"]

    if order == "direct-then-queue":
        direct_id = write_direct()
        queued_id = write_stop_queue()
        assert direct_id == queued_id
    elif order == "queue-then-direct":
        queued_id = write_stop_queue()
        assert write_direct() is None  # INSERT OR IGNORE hits the same primary key.
    else:
        queue = tmp_path / "idx-queue"
        indexer = RealtimeIndexer(db_path=str(store.db_path), queue_dir=str(queue))
        try:
            assert indexer.index_response(session_id, text, cwd) is None
        finally:
            indexer.close()
        (idx_event,) = queue_events(queue)
        stop_event = _run_stop_hook(tmp_path / "stop", monkeypatch, session_id=session_id, text=text, cwd=cwd)
        assert idx_event["chunk_id"] == stop_event["chunk_id"]
        assert idx_event["content_hash"] == stop_event["content_hash"]
        _apply_hook(store.conn, idx_event)
        _apply_hook(store.conn, stop_event)

    rows = store.conn.execute("SELECT id, content, metadata FROM chunks").fetchall()
    assert len(rows) == 1
    row_id, content, metadata = rows[0]
    expected_digest = hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    assert "23456789" not in content and MARK in content
    assert row_id == f"rt-{session_id[:8]}-{expected_digest}"
    assert json.loads(metadata)["id_digest"] == expected_digest


def test_a_masked_turn_stored_before_the_change_keeps_its_id_and_merges(on, store, tmp_path, monkeypatch):
    session_id = "sess-2058-legacy"
    text = "Please note Bank account 23456789 is on file for this synthetic test."
    raw_turn = f"Assistant: {text}"
    masked_turn = raw_turn.replace("23456789", MARK)
    raw_digest = hashlib.sha256(raw_turn.encode()).hexdigest()[:16]
    old_id = f"rt-{session_id[:8]}-{raw_digest}"

    # 1. Canonical VectorStore row created before this change (old raw-hash id, masked content).
    insert_canonical_chunk(
        store.conn,
        {
            "id": old_id,
            "content": masked_turn,
            "metadata": {"session_id": session_id, "id_digest": raw_digest},
            "source_file": "realtime-hook",
            "project": "demo",
            "content_type": "assistant_text",
            "value_type": "high",
            "source": "realtime",
            "created_at": WHEN,
            "conversation_id": session_id,
            number_mask.MASKED_FIELDS_KEY: ["content"],
        },
    )
    event = _run_stop_hook(tmp_path / "stop", monkeypatch, session_id=session_id, text=text, cwd="/work/demo")
    assert event["chunk_id"] != old_id
    _apply_hook(store.conn, event)
    assert store.conn.execute("SELECT id, content, seen_count FROM chunks").fetchall() == [(old_id, masked_turn, 2)]

    # A 1.6.55 Stop line carries masked text but still names the raw turn.
    _apply_hook(store.conn, {**event, "chunk_id": old_id, "content_hash": raw_digest})
    assert store.conn.execute("SELECT id, content, seen_count FROM chunks").fetchall() == [(old_id, masked_turn, 3)]

    # 2. Standalone RealtimeIndexer DB row created before this change (old raw-hash chunk_id, masked content).
    direct_db = tmp_path / "direct-legacy.db"
    indexer = RealtimeIndexer(db_path=str(direct_db), queue_dir=str(tmp_path / "q"))
    try:
        indexer._insert_realtime_chunk(
            chunk_id=old_id,
            session_id=session_id,
            content=masked_turn,
            id_digest=raw_digest,
            project="demo",
            source_file="/work/demo",
            created_at=WHEN,
            numbers_masked=["content"],
        )
        indexer._db.commit()
        assert indexer.index_response(session_id, text, "/work/demo") is None
    finally:
        indexer.close()
    with sqlite3.connect(direct_db) as conn:
        assert conn.execute("SELECT chunk_id, content FROM chunks").fetchall() == [(old_id, masked_turn)]


def test_realtime_indexer_refuses_to_store_or_queue_when_mask_fails(broken, tmp_path):
    text = "Please note Bank account 23456789 is on file for this synthetic test."
    queue = tmp_path / "queue"
    db_path = tmp_path / "direct.db"
    indexer = RealtimeIndexer(db_path=str(db_path), queue_dir=str(queue))
    try:
        with pytest.raises(RuntimeError, match="synthetic failure"):
            indexer.index_response("sess-2058-fail", text, "/work/demo")
    finally:
        indexer.close()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
    assert not list(queue.glob("*"))
