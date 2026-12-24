"""Labelled personal numbers in stored text. Every number here is synthetic."""

import asyncio
import importlib.util
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import brainlayer.number_mask as number_mask
from brainlayer.chunk_write import insert_canonical_chunk, prepare_canonical_insert, scrub_chunk_values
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
from brainlayer.pipeline.chunk import Chunk
from brainlayer.pipeline.classify import ContentType, ContentValue
from brainlayer.pipeline.secret_scrub import scrub_for_storage, scrub_tags
from brainlayer.store import store_memory
from brainlayer.vector_store import VectorStore
from brainlayer.watcher_bridge import create_flush_callback

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests/fixtures/personal_numbers/golden.json").read_text(encoding="utf-8"))["cases"]
MARK = "[personal-number]"
ID = "123456782"
ACCOUNT = "12345678"
BODY = f"סיכום השיחה על הטופס של דוגמה: ת.ז {ID} והמשך הטקסט על הפגישה הבאה בלשכה. Bank account {ACCOUNT} is on file."
MASKED = BODY.replace(ID, MARK).replace(ACCOUNT, MARK)
WHEN = "2026-10-01T00:00:00Z"


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(number_mask.SETTING, "labelled")


@pytest.fixture
def store(tmp_path):
    db = VectorStore(tmp_path / "synthetic.db")
    _ensure_watcher_liveness_schema(db.conn)
    yield db
    db.close()


def load_hook(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "hooks" / f"{name}.py")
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


def test_values_keep_their_type_and_stay_json(on):
    value = {"account_number": 12345678, "notes": [f"ת.ז {ID}"], "count": 12345678}
    masked = {"account_number": MARK, "notes": [f"ת.ז {MARK}"], "count": 12345678}
    assert number_mask.mask_value_for_storage(value) == masked
    assert json.loads(number_mask.mask_value_for_storage(json.dumps(value))) == masked
    not_a_number = number_mask.mask_value_for_storage('{"a": NaN, "note": "passport %s"}' % ID)
    assert json.loads(not_a_number)["note"] == f"passport {MARK}"
    assert number_mask.mask_value_for_storage(None) is None
    assert number_mask.mask_value_for_storage(12345678) == 12345678


# ── The setting ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "value,expected",
    [("labelled", True), (" Labelled ", True), ("", False), ("off", False), ("0", False), ("1", False), ("all", False)],
)
def test_only_labelled_turns_it_on(monkeypatch, value, expected):
    monkeypatch.setenv(number_mask.SETTING, value)
    assert number_mask.enabled() is expected


def test_off_without_any_setting(monkeypatch, tmp_path):
    monkeypatch.delenv(number_mask.SETTING, raising=False)
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(tmp_path / "absent.env"))
    assert number_mask.enabled() is False


@pytest.mark.parametrize(
    "text,expected",
    [
        ("BRAINLAYER_MASK_PERSONAL_NUMBERS=labelled\n", True),
        ('export BRAINLAYER_MASK_PERSONAL_NUMBERS="labelled"\n', True),
        ("# BRAINLAYER_MASK_PERSONAL_NUMBERS=labelled\n", False),
        ("BRAINLAYER_MASK_PERSONAL_NUMBERS=labelled\nBRAINLAYER_MASK_PERSONAL_NUMBERS=off\n", False),
        ("BRAINLAYER_MASK_PERSONAL_NUMBERS=$(echo labelled)\n", False),
        ("OTHER=labelled\n", False),
    ],
)
def test_env_file_is_read_when_the_environment_is_silent(monkeypatch, tmp_path, text, expected):
    number_mask._cached_env_file_setting.cache_clear()
    env_file = tmp_path / "brainlayer.env"
    env_file.write_text(text)
    monkeypatch.delenv(number_mask.SETTING, raising=False)
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(env_file))
    assert number_mask.enabled() is expected
    monkeypatch.setenv(number_mask.SETTING, "off")
    assert number_mask.enabled() is False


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
        monkeypatch.setattr(hook, "QUEUE_DIR", tmp_path / "hook-queue")
        payload = json.dumps({"session_id": "synthetic", "last_assistant_message": text})
        monkeypatch.setattr(hook.sys, "stdin", io.StringIO(payload))
        hook.main()
    elif writer == "prompt":
        store.conn.execute("CREATE TABLE IF NOT EXISTS injection_events(session_id, query, chunk_ids, token_count)")
        load_hook("brainlayer-prompt-search").record_injection_event(str(store.db_path), "synthetic", text, [], 0)
    elif writer == "postcompact":
        hook = load_hook("brainbar-postcompact")
        payload = json.dumps({"session_id": "synthetic", "compact_summary": text})
        monkeypatch.setattr(hook.sys, "stdin", io.StringIO(payload))
        hook.main()
    elif writer == "chapter":
        indexer = RealtimeIndexer(db_path=str(store.db_path))
        try:
            assert indexer.record_chapter("synthetic", text, "auto") is not None
        finally:
            indexer._db.close()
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
    def fail(_text):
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

    def count(text):
        body = text.removeprefix("Assistant: ")
        if body in (BODY, MASKED):
            seen.append(body)
        return real(text)

    monkeypatch.setattr(number_mask, "mask_labelled_numbers", count)
    write(writer, store, tmp_path, monkeypatch)
    # Enrichment stores the body in several fields: each is masked once, lists as one JSON value.
    expected = {"enrichment": 2, "replay-enrichment": 2, "session-enrichment": 2, "drain-enrichment": 0}.get(writer, 1)
    assert seen == [BODY] * expected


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


def test_an_event_queued_before_the_setting_is_masked_by_the_drain(store, tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    create_flush_callback(Path(store.db_path), arbitrated=True)([entry(tmp_path / "synthetic.jsonl")])
    monkeypatch.setenv(number_mask.SETTING, "labelled")
    (event,) = queue_events(tmp_path / "queue")
    _apply_event(store.conn, event)
    assert store.conn.execute("SELECT content FROM chunks").fetchall() == [(MASKED,)]


# ── Merging, hashes and search ──────────────────────────────────────────────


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
    assert scrub_for_storage(f"passport {ID}", numbers=False)[0] == f"passport {ID}"


def test_a_timestamp_is_never_a_labelled_number(on):
    now = datetime.now(timezone.utc).isoformat()
    metadata = {
        "created_at": now,
        "ingest_queued_at": 1790000000.25,
        "session_id": "0190a1b2-0000-7000-8000-123456782000",
    }
    assert number_mask.mask_value_for_storage(metadata) == metadata
