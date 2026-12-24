"""Masking chosen stored values in place: synthetic values on synthetic stores only."""

import fcntl
import json
import random
import signal
import string
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from typer.testing import CliRunner

from brainlayer import mask_at_rest as mask
from brainlayer.cli import app
from brainlayer.scrub_at_rest import ScrubAtRestError
from brainlayer.vector_store import VectorStore, serialize_f32
from tests.test_scrub_at_rest_command import live_guard  # noqa: F401

FTS = ("chunks_fts", "chunks_fts_trigram", "chunks_fts_operational")
APPROVAL = "owner, 24 Dec, made-up test note"


def made_up(seed: int, length: int = 40, prefix: str = "") -> str:
    """A credential-shaped string. Built at run time, so none is written in this file."""
    rng = random.Random(seed)
    while True:
        value = prefix + "".join(rng.choices(string.ascii_letters + string.digits, k=length))
        if mask._is_credential(value, "api_key", "google" if prefix else "assignment"):
            return value


VALUE = made_up(1)
SLASHED = made_up(2, prefix="1//0")


def fake_embed(texts):
    return [[float(len(text) % 7 + 1), float(text.count("[REDACTED:"))] + [0.5] * 1022 for text in texts]


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_STAGING_DIR", str(tmp_path / "backups"))
    monkeypatch.setattr(mask, "_embed", fake_embed)
    store = VectorStore(tmp_path / "copy.db")
    store.conn.execute(
        "CREATE TABLE injection_events(id INTEGER PRIMARY KEY, session_id TEXT, query TEXT, chunk_ids TEXT)"
    )
    # BrainBar owns this trigger; masking must neither depend on it nor run it.
    store.conn.execute(
        "CREATE TRIGGER chunks_preview_text_update AFTER UPDATE OF content, summary ON chunks BEGIN "
        "UPDATE chunks SET preview_text = substr(new.content, 1, 220) WHERE rowid = new.rowid; END"
    )
    yield store
    store.close()


def add(db, chunk_id, content, vector=False, **columns):
    row = {"id": chunk_id, "content": content, "metadata": "{}", "source_file": "fixture", **columns}
    row.setdefault("created_at", "2026-03-01")
    db.conn.execute(f"INSERT INTO chunks({','.join(row)}) VALUES({','.join('?' * len(row))})", tuple(row.values()))
    if vector:
        db._upsert_chunk_vector(db.conn, chunk_id, [1.0] * 1024)


def add_query(db, text):
    db.conn.execute("INSERT INTO injection_events(query) VALUES(?)", (text,))


def queries(db):
    return [row[0] for row in db.conn.execute("SELECT query FROM injection_events ORDER BY id")]


def files(db):
    folder = db.db_path.parent
    return SimpleNamespace(plan=folder / "run.plan.json", undo=folder / "run.undo.json")


def prepare(db):
    at = files(db)
    return at, mask.prepare(db.db_path, at.plan)


def apply(db, at, rows, **options):
    return mask.apply_plan(db.db_path, at.plan, at.undo, apply=True, expect_rows=rows, **options)


def undo(db, at, rows, **options):
    return mask.undo(db.db_path, at.undo, apply=True, expect_rows=rows, **options)


def run(db, **options):
    at, summary = prepare(db)
    return at, summary, apply(db, at, summary["rows"], **options)


def dump(db):
    """Every stored value, vectors included."""
    names = [r[1] for r in db.conn.execute("PRAGMA table_list") if r[2] != "shadow"]
    return {
        name: sorted(map(repr, db.conn.execute(f'SELECT * FROM "{name}"')))
        for name in names
        if not name.startswith("sqlite_") and "vector_chunks" not in name
    }


def one(db, sql, *params):
    return db.conn.execute(sql, params).fetchone()[0]


def content(db, chunk_id):
    return one(db, "SELECT content FROM chunks WHERE id=?", chunk_id)


def outside(code, *args):
    """Run in another process: two SQLite libraries in one process do not lock each other out."""
    return subprocess.Popen([sys.executable, "-c", code, *map(str, args)], stderr=subprocess.PIPE)


def outside_ok(code, *args):
    done = outside(code, *args)
    message = done.communicate(timeout=60)[1].decode()[-800:]
    assert done.returncode == 0, message


# ── Choosing and finding ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text,chosen",
    [
        ("api_key = {v}", True),
        ('{{"access_token": "{v}"}}', True),
        (r"{{\"client_secret\": \"{v}\"}}", True),
        ("the value {v} has no label", False),
        ("cache_key = {v}", False),
        ("access_token_hash = {v}", False),
        ("session_id_token = {v}", False),
        ("key-ish note: {v}", False),
        ("api_key = example{v}", False),
        ("api_key = " + "a1" * 20, False),
    ],
)
def test_only_strongly_labelled_values_are_chosen(text, chosen):
    found = mask.select_credentials(text.format(v=VALUE))
    assert [item.value for item in found] == ([VALUE] if chosen else [])


def test_a_provider_token_needs_a_label_too():
    token = made_up(4, 36, "ghp_")
    assert mask.scrub_secrets(f"blob = {token}").redactions
    assert not mask.select_credentials(f"blob = {token}")
    assert [item.value for item in mask.select_credentials(f"blob = {token}; my_token = {VALUE}")] == [VALUE]
    assert [item.value for item in mask.select_credentials(f"my_token = {token}")] == [token]


def test_the_quick_filter_never_hides_a_choice(monkeypatch):
    samples = [
        made_up(3, 24, "sk_live_"),
        made_up(4, 36, "ghp_"),
        made_up(5, 20, "ctx7sk-"),
        SLASHED,
        VALUE,
    ]
    texts = [f"my-token: '{value}'" for value in samples]
    texts.append("EXA_API_KEY=0f1e2d3c-1234-5678-9abc-def012345678")
    quick = [mask.select_credentials(text) for text in texts]
    monkeypatch.setattr(mask, "_VALUE_AFTER_SEPARATOR", mask.re.compile(""))
    monkeypatch.setattr(mask, "_LABELLED_VALUE", mask.re.compile("(?s)^.*$"))
    assert quick == [mask.select_credentials(text + " A1----") for text in texts]
    assert all(len(found) == 1 for found in quick)


@pytest.mark.parametrize(
    "place",
    [
        "Bearer {raw}",
        "the token is {raw}.",
        "prefix{raw} suffix",
        "{json} end",
        "{nested} end",
        "https://x.test/?t={url}&n=1",
        "https://x.test/?t={url_lower} end",
        "https://x.test/?t={url_twice} end",
        "unicode escape {escaped} end",
    ],
)
def test_a_chosen_value_is_masked_in_every_form(db, place):
    url = quote(SLASHED, safe="")
    forms = {
        "raw": SLASHED,
        "json": SLASHED.replace("/", r"\/"),
        "nested": SLASHED.replace("/", r"\\\/"),
        "url": url,
        "url_lower": url.replace("%2F", "%2f"),
        "url_twice": quote(url, safe=""),
        "escaped": SLASHED.replace("/", r"\u002f"),
    }
    add(db, "labelled", f"refresh_token: {SLASHED}")
    add(db, "elsewhere", place.format(**forms))
    run(db)
    assert content(db, "elsewhere") == place.format(**dict.fromkeys(forms, "[REDACTED:google_oauth_refresh]"))


def test_no_tail_is_left_when_a_chosen_value_starts_a_longer_secret(db):
    add(db, "a", f"api_key: {VALUE}")
    add(db, "b", f"auth_blob_access = {VALUE + made_up(6)}")
    run(db)
    assert content(db, "b") == "auth_blob_access = [REDACTED:assignment]"


def test_verify_knows_a_value_that_starts_with_another(db):
    longer = VALUE + "-" + made_up(9)
    add(db, "short", f"api_key={VALUE}")
    add(db, "long", f"api_key={longer}")
    at, summary, _ = run(db)
    assert summary["values"] == 2
    result = mask.verify(db.db_path, at.undo)
    assert result["clean"] and result["values_checked"] == 2


@pytest.mark.parametrize("kept", [7, 8, 20, len(SLASHED) - 1])
def test_a_cut_off_start_is_masked_in_previews_and_queries(db, kept):
    lead = "x " * 90
    start = SLASHED[:kept]
    add(db, "c", f"{lead}refresh_token: {SLASHED} end", preview_text=lead + start)
    add_query(db, "y " * 400 + start)
    add_query(db, "z " + start.replace("/", r"\/"))
    at, summary, _ = run(db)
    preview = one(db, "SELECT preview_text FROM chunks")
    if kept < 8:
        assert preview == lead + start and summary["cut_places"] == 0
        return
    marker = "[REDACTED:google_oauth_refresh]"
    assert preview == lead + marker
    assert queries(db) == ["y " * 400 + marker, "z " + marker]
    assert mask.verify(db.db_path, at.undo)["clean"]


def test_plan_holds_no_value_and_is_private(db):
    add(db, "c", f"api_key={VALUE} and refresh_token={SLASHED}", tags=json.dumps(["x", VALUE]))
    at, summary = prepare(db)
    text = at.plan.read_text() + json.dumps(summary)
    for value in (VALUE, SLASHED):
        assert not any(value[start : start + 6] in text for start in range(len(value) - 5))
    assert at.plan.stat().st_mode & 0o777 == 0o600
    assert summary["values"] == 2


def test_every_row_is_read_when_pages_are_small_or_interrupted(db, monkeypatch):
    for index in range(9):
        add(db, f"c{index}", f"note {index} {VALUE}")
    add(db, "z", f"api_key={VALUE}")
    interrupted = []

    class Impatient:
        """The first read of every page is cut off, as a read past the limit would be."""

        def __init__(self, conn):
            self.conn = conn

        def __getattr__(self, name):
            return getattr(self.conn, name)

        def execute(self, sql, params=()):
            if "LIMIT ?" in sql and params[-1] > 2:
                interrupted.append(params[-1])
                raise mask.apsw.InterruptError("read limit")
            return self.conn.execute(sql, params)

    timing = {}
    pages = list(mask._pages(Impatient(db.conn), "chunks", ["id", "content"], ["_rowid_"], timing))
    assert interrupted and max(map(len, pages)) <= 2
    assert sorted(texts[0] for page in pages for _, texts in page) == [f"c{i}" for i in range(9)] + ["z"]


def test_a_read_past_the_limit_is_cut_off(db, monkeypatch):
    add(db, "c", f"api_key={VALUE}")
    monkeypatch.setattr(mask, "PAGE_LIMIT_SECONDS", -1.0)
    monkeypatch.setattr(mask, "PAGE_LIMIT_CHECK_STEPS", 1)
    with pytest.raises(ScrubAtRestError) as refused:
        prepare(db)
    assert refused.value.reason == "read-limit"


def test_a_value_in_an_id_blocks_the_run(db):
    add(db, "c", f"api_key={VALUE}")
    add(db, f"note-{VALUE}", "ordinary")
    at, summary = prepare(db)
    assert summary["blocked_places_by_column"]["chunks.id"] == 1
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])
    assert refused.value.reason == "blocked-places"


# ── Applying ────────────────────────────────────────────────────────────


def test_every_copy_changes_together_and_nothing_else_does(db):
    from brainlayer.pipeline.secret_scrub import scrub_secrets
    from brainlayer.scrub_at_rest import _content_fields

    old = f"note api_key={VALUE} about widgets"
    tags = json.dumps(["deploy", VALUE])
    add(db, "c", old, vector=True, summary=f"uses {VALUE} here", tags=tags, preview_text="kept as is")
    add(db, "other", "ordinary widgets text", vector=True)
    pointers = list(db.conn.execute("SELECT * FROM chunk_fts_rowids ORDER BY chunk_id"))
    untouched = repr(list(db.conn.execute("SELECT * FROM chunks WHERE id='other'")))
    at, _, report = run(db)

    new = "note api_key=[REDACTED:assignment] about widgets"
    row = db.conn.execute("SELECT content,summary,tags,preview_text FROM chunks WHERE id='c'").fetchone()
    assert row == (new, "uses [REDACTED:assignment] here", '["deploy", "[REDACTED:assignment]"]', "kept as is")
    fields = _content_fields(new, "2026-03-01")
    assert db.conn.execute(f"SELECT {','.join(fields)} FROM chunks WHERE id='c'").fetchone() == tuple(fields.values())
    # A second reading of the same session is scrubbed to the same hash, so it merges.
    assert _content_fields(scrub_secrets(old).text, None)["content_hash"] == fields["content_hash"]
    for table in FTS[:2]:
        assert db.conn.execute(f"SELECT content,summary,tags FROM {table} WHERE chunk_id='c'").fetchone() == row[:3]
        assert one(db, f"SELECT count(*) FROM {table} WHERE {table} MATCH ?", f'"{VALUE}"') == 0
        assert one(db, f"SELECT count(*) FROM {table} WHERE {table} MATCH 'widgets'") == 2
    assert sorted(r[0] for r in db.conn.execute("SELECT tag FROM chunk_tags")) == ["[REDACTED:assignment]", "deploy"]
    assert list(db.conn.execute("SELECT * FROM chunk_fts_rowids ORDER BY chunk_id")) == pointers
    assert repr(list(db.conn.execute("SELECT * FROM chunks WHERE id='other'"))) == untouched
    assert report["complete"] and report["committed"] and at.undo.stat().st_mode & 0o777 == 0o600
    assert mask.verify(db.db_path, at.undo)["clean"]


def test_both_vectors_are_replaced_and_found_by_meaning(db):
    add(db, "c", f"api_key={VALUE}", vector=True)
    add(db, "no-vector", f"password={VALUE}")
    add(db, "other", "ordinary", vector=True)
    _, _, report = run(db)
    vector = serialize_f32(fake_embed(["api_key=[REDACTED:assignment]"])[0])
    assert (report["vectors_replaced"], report["vectors_removed"]) == (1, 0)
    assert bytes(one(db, "SELECT embedding FROM chunk_vectors WHERE chunk_id='c'")) == vector
    binary = one(db, "SELECT embedding FROM chunk_vectors_binary WHERE chunk_id='c'")
    assert bytes(binary) == bytes(one(db, "SELECT vec_quantize_binary(?)", vector))
    assert one(db, "SELECT chunk_id FROM chunk_vectors WHERE embedding MATCH ? AND k=1", vector) == "c"
    assert one(db, "SELECT count(*) FROM chunk_vectors WHERE chunk_id='no-vector'") == 0


def test_dropped_vectors_leave_a_gap_the_pending_job_fills(db):
    from brainlayer.reembed_backfill import fetch_unvectored_batch

    add(db, "c", f"api_key={VALUE}", vector=True)
    before = dump(db)
    at, summary, report = run(db, drop_vectors=True)
    assert report["vectors_removed"] == 1
    assert [chunk.chunk_id for chunk in fetch_unvectored_batch(db, batch_size=5)] == ["c"]
    assert one(db, "SELECT count(*) FROM chunk_vectors_binary") == 0
    undo(db, at, summary["rows"])
    assert bytes(one(db, "SELECT embedding FROM chunk_vectors")) == serialize_f32([1.0] * 1024)
    assert dump(db)["chunk_vectors_binary"] == before["chunk_vectors_binary"]


def test_failed_embedding_refuses_before_anything_is_written(db, monkeypatch):
    def fail(texts):
        raise RuntimeError(texts[0])

    add(db, "c", f"api_key={VALUE}", vector=True)
    at, summary = prepare(db)
    before = dump(db)
    monkeypatch.setattr(mask, "_embed", fail)
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])
    assert refused.value.reason == "embedding-failed" and not at.undo.exists() and dump(db) == before


def test_a_row_changed_after_the_scan_is_skipped_with_its_copies(db):
    add(db, "changed", f"api_key={VALUE} one", vector=True)
    add(db, "same", f"api_key={VALUE} two")
    at, summary = prepare(db)
    db.conn.execute("UPDATE chunks SET content=? WHERE id='changed'", (f"api_key={VALUE} edited",))
    report = apply(db, at, summary["rows"])
    assert content(db, "changed") == f"api_key={VALUE} edited"
    assert content(db, "same") == "api_key=[REDACTED:assignment] two"
    assert report["skipped_rows"] == {"chunks": 1, "chunks_fts": 1, "chunks_fts_trigram": 1}
    left = mask.verify(db.db_path, at.undo)
    assert not report["complete"] and not left["clean"] and left["places_left"]["chunks.content"] == 1


def test_a_chunk_and_its_search_copy_never_part(db):
    add(db, "c", f"api_key={VALUE} text", summary=f"about {VALUE} too")
    at, summary = prepare(db)
    db.conn.execute("UPDATE chunks_fts SET summary='drifted' WHERE chunk_id='c'")
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])
    assert refused.value.reason == "nothing-to-change"
    assert VALUE in content(db, "c") and VALUE in one(db, "SELECT content FROM chunks_fts_trigram")


def test_search_copies_that_moved_are_still_found(db):
    add(db, "c", f"api_key={VALUE} text")
    at, summary = prepare(db)
    add(db, "later", "ordinary")
    db.conn.execute("UPDATE chunks SET tags='[\"new\"]' WHERE id='c'")  # rewrites its search copies at new rows
    assert apply(db, at, summary["rows"])["complete"]
    assert mask.verify(db.db_path, at.undo)["clean"]


def test_a_writer_during_the_transaction_waits_and_is_kept(db, monkeypatch):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    real, seen = mask._write_undo, {}
    insert = (
        "import sqlite3, sys; c = sqlite3.connect(sys.argv[1], timeout=float(sys.argv[3])); "
        "c.execute('INSERT INTO injection_events(query) VALUES(?)', (sys.argv[2],)); c.commit()"
    )

    def during(path, text):
        impatient = outside(insert, db.db_path, "impatient", 0)
        seen["impatient"] = b"locked" in impatient.communicate(timeout=60)[1]
        seen["patient"] = outside(insert, db.db_path, "patient", 30)
        with pytest.raises(subprocess.TimeoutExpired):
            seen["patient"].wait(1)  # still waiting for this transaction
        real(path, text)

    monkeypatch.setattr(mask, "_write_undo", during)
    assert apply(db, at, summary["rows"])["complete"]
    assert seen["patient"].wait(60) == 0
    assert seen["impatient"] and queries(db) == ["patient"]


def test_replaced_store_files_abort_everything(db, monkeypatch):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    before = dump(db)
    real = mask._write_undo

    def replaced(path, text):
        real(path, text)
        monkeypatch.setattr(mask, "_wal_files", lambda path: [1, 1])

    monkeypatch.setattr(mask, "_write_undo", replaced)
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])
    assert refused.value.reason == "store-files-replaced" and refused.value.outcome["committed"] is False
    assert dump(db) == before


@pytest.mark.parametrize("trap", ["row", "insert", "trigger"])
def test_a_write_outside_the_plan_aborts_everything(db, monkeypatch, trap):
    add(db, "c", f"api_key={VALUE}")
    add(db, "other", "ordinary")
    at, summary = prepare(db)
    before = dump(db)
    real = mask._write_row

    def write(conn, watch, *rest):
        if trap == "row":
            conn.execute("UPDATE chunks SET importance=1 WHERE id='other'")
        elif trap == "insert":
            conn.execute("INSERT INTO injection_events(query) VALUES('x')")
        else:
            conn.config(mask.apsw.SQLITE_DBCONFIG_ENABLE_TRIGGER, 1)
        real(conn, watch, *rest)

    monkeypatch.setattr(mask, "_write_row", write)
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])
    assert refused.value.reason == "unexpected-write" and refused.value.outcome["committed"] is False
    assert dump(db) == before and not at.undo.exists()


def test_text_that_is_not_valid_utf8_survives_masking_and_undo(db):
    raw = b"api_key=" + VALUE.encode() + b" \xff\xfe tail"
    db.conn.execute("INSERT INTO injection_events(query) VALUES(CAST(? AS TEXT))", (raw,))
    at, summary, _ = run(db)
    query = "SELECT CAST(query AS BLOB) FROM injection_events"
    assert bytes(one(db, query)) == b"api_key=[REDACTED:assignment] \xff\xfe tail"
    undo(db, at, summary["rows"])
    assert bytes(one(db, query)) == raw


KILL = """
import os, signal, sys
from pathlib import Path
from brainlayer import mask_at_rest as mask
die = lambda: os.kill(os.getpid(), signal.SIGKILL)
real_undo, real_checkpoint, calls = mask._write_undo, mask._checkpoint, []
def write_undo(path, text):
    real_undo(path, text)
    if sys.argv[4] == "before": die()
def checkpoint(store):
    calls.append(1)
    if len(calls) == 2: die()
    real_checkpoint(store)
mask._write_undo, mask._checkpoint = write_undo, checkpoint
db, plan, undo = map(Path, sys.argv[1:4])
mask.apply_plan(db, plan, undo, apply=True, expect_rows=int(sys.argv[5]))
"""


@pytest.mark.parametrize("moment", ["before", "after"])
def test_killed_around_the_commit(db, moment):
    add(db, "c", f"api_key={VALUE} text")
    at, summary = prepare(db)
    before = dump(db)
    db.close()
    args = [db.db_path, at.plan, at.undo, moment, summary["rows"]]
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(KILL), *map(str, args)], capture_output=True)
    assert done.returncode == -signal.SIGKILL, done.stderr.decode()[-500:]
    again = VectorStore(db.db_path)
    try:
        assert one(again, "PRAGMA integrity_check") == "ok"
        masked = moment == "after"
        assert (VALUE not in content(again, "c")) is masked
        # The undo file was on disk before the commit, and is safe to use in both cases.
        result = undo(again, at, summary["rows"])
        assert sum(result["rows"].values()) == (summary["rows"] if masked else 0)
        assert result["already_original_rows"] == (0 if masked else summary["rows"]) and result["complete"]
        assert dump(again) == before
    finally:
        again.close()


# ── Undo ────────────────────────────────────────────────────────────────


def test_undo_restores_exactly_and_newer_rows_survive(db):
    tags = json.dumps([VALUE])
    add(db, "c", f"api_key={VALUE} about widgets", vector=True, summary=f"uses {VALUE} here", tags=tags)
    add(db, "op", f"password: {VALUE} op", content_class="operational")
    add_query(db, f"find {VALUE} now")
    before = dump(db)
    at, summary, _ = run(db)
    assert dump(db) != before

    add(db, "newer", "written after the masking", vector=True)
    add_query(db, "newer query")
    assert mask.undo(db.db_path, at.undo)["would_change_rows"]["chunks"] == 2  # a dry run by default
    assert VALUE not in content(db, "c")
    result = undo(db, at, summary["rows"])
    assert result["complete"] and result["vectors_restored"] == 1

    assert content(db, "newer") == "written after the masking"
    assert one(db, "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'masking'") == 1
    assert one(db, "SELECT count(*) FROM chunk_vectors WHERE chunk_id='newer'") == 1
    assert one(db, "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?", f'"{VALUE}"') == 1
    db.conn.execute("DELETE FROM chunks WHERE id='newer'")
    db._delete_chunk_vector(db.conn, "newer")
    db.conn.execute("DELETE FROM injection_events WHERE query='newer query'")
    after = dump(db)
    assert {name for name in before if after[name] != before[name]} == set()
    assert at.undo.exists()  # never removed by itself


def test_undo_leaves_a_row_that_was_edited_after_the_masking(db):
    add(db, "edited", f"api_key={VALUE} one")
    add(db, "same", f"api_key={VALUE} two")
    at, summary, _ = run(db)
    db.conn.execute("UPDATE chunks SET content='rewritten by hand' WHERE id='edited'")
    result = undo(db, at, summary["rows"])
    assert result["skipped_rows"] == {"chunks": 1, "chunks_fts": 1, "chunks_fts_trigram": 1}
    assert content(db, "edited") == "rewritten by hand" and content(db, "same") == f"api_key={VALUE} two"


def test_undo_finds_chunks_after_their_rows_were_renumbered(db):
    add(db, "c", f"api_key={VALUE}")
    at, summary, _ = run(db)
    db.conn.execute("UPDATE chunks SET _rowid_ = _rowid_ + 100")  # as a VACUUM may do
    assert undo(db, at, summary["rows"])["complete"]
    assert content(db, "c") == f"api_key={VALUE}"


# ── The other rollbacks in the store ────────────────────────────────────


def test_index_repair_rollback_brings_no_value_back(db):
    add(db, "c", f"api_key={VALUE} text")
    # A second, stale document: the repair deletes it and keeps its text for a rollback.
    db.conn.execute("INSERT INTO chunks_fts(content,chunk_id) VALUES(?,'c')", (f"stale copy of {VALUE} here",))
    code = "import sys; from brainlayer.index_completeness import "
    outside_ok(code + "repair_index_completeness as f; f(sys.argv[1], git_sha='0' * 40, apply=True)", db.db_path)
    assert one(db, "SELECT count(*) FROM index_completeness_preimage WHERE instr(payload,?)", VALUE)
    at, summary, _ = run(db)
    assert summary["rows_by_table"]["index_completeness_preimage"]
    outside_ok(code + "rollback_repair as f; f(sys.argv[1])", db.db_path)
    stale = "stale copy of [REDACTED:assignment] here"
    assert one(db, "SELECT count(*) FROM chunks_fts WHERE content=?", stale) == 1
    assert mask.verify(db.db_path, at.undo)["clean"]


def test_duplicate_merge_rollback_brings_no_value_back(db):
    text = "the same memory text in both rows"
    add(db, "rich", text, conversation_id="s", key_facts="[]", tags="[]", intent="i", importance=5)
    add(db, "poor", text, conversation_id="s", summary=f"api_key={VALUE}")
    code = "import sys; from brainlayer.dedupe_merge import "
    outside_ok(code + "merge_duplicates as f; f(sys.argv[1], git_sha='0' * 40, apply=True)", db.db_path)
    kept = [r[0] for r in db.conn.execute("SELECT id FROM dedupe_merge_preimage WHERE instr(summary,?)", (VALUE,))]
    assert kept
    db.conn.execute("UPDATE chunks SET summary='gone from here'")
    at, summary, _ = run(db)
    assert summary["rows_by_table"] == {"dedupe_merge_preimage": len(kept)}
    outside_ok(code + "rollback_migration as f; f(sys.argv[1])", db.db_path)
    assert one(db, "SELECT summary FROM chunks WHERE id=?", kept[0]) == "api_key=[REDACTED:assignment]"
    assert mask.verify(db.db_path, at.undo)["clean"]


# ── Refusals ────────────────────────────────────────────────────────────


def test_apply_is_a_dry_run_unless_told(db):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    before = dump(db)
    result = mask.apply_plan(db.db_path, at.plan, at.undo)
    assert result["dry_run"] and sum(result["would_change_rows"].values()) == summary["rows"]
    assert dump(db) == before and not at.undo.exists()


@pytest.mark.parametrize("rows", [None, 0, 99])
def test_apply_needs_the_expected_row_total(db, rows):
    add(db, "c", f"api_key={VALUE}")
    at, _ = prepare(db)
    before = dump(db)
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, rows)
    assert refused.value.reason.startswith("expected-row-count") and dump(db) == before


def test_a_plan_for_another_file_is_refused(db, tmp_path):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    db.conn.execute("VACUUM INTO ?", (str(tmp_path / "twin.db"),))
    with pytest.raises(ScrubAtRestError) as refused:
        mask.apply_plan(tmp_path / "twin.db", at.plan, at.undo, apply=True, expect_rows=summary["rows"])
    assert refused.value.reason == "plan-db-mismatch"


@pytest.mark.parametrize("place,refuses", [("seen", True), ("ignored", False), (".git", True)])
def test_undo_file_is_refused_where_git_could_pick_it_up(db, tmp_path, place, refuses):
    repo = tmp_path / "repo"
    (repo / "seen").mkdir(parents=True)
    (repo / "ignored").mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=mask.maintenance._clean_git_env())
    (repo / ".gitignore").write_text("ignored/\n")
    add(db, "c", f"api_key={VALUE}")
    at, _ = prepare(db)
    at.undo = repo / place / "undo.json"
    if not refuses:
        assert mask.apply_plan(db.db_path, at.plan, at.undo)["dry_run"]
        return
    with pytest.raises(ScrubAtRestError) as refused:
        mask.apply_plan(db.db_path, at.plan, at.undo)
    assert refused.value.reason == "undo-path-not-ignored"


def test_verify_fails_when_it_cannot_know_a_value(db):
    add(db, "c", f"api_key={VALUE}")
    add(db, "gone", f"api_key={made_up(9)}")
    at, summary = prepare(db)
    db.conn.execute("UPDATE chunks SET content='edited' WHERE id='gone'")
    apply(db, at, summary["rows"])
    left = mask.verify(db.db_path, at.undo)
    assert left["values_not_in_undo_file"] == 1 and not left["clean"]


@pytest.mark.parametrize("approval", [None, "", "yes"])
@pytest.mark.parametrize("command", ["apply", "undo"])
def test_the_live_store_needs_a_named_approval(db, live_guard, command, approval):  # noqa: F811
    add(db, "k", f"api_key={VALUE}")
    at, summary = prepare(db)
    if command == "undo":
        at.undo.write_text(json.dumps({"format": mask.UNDO_FORMAT, "rows": []}))
        at.undo.chmod(0o600)
    before = dump(db)
    with pytest.raises(ScrubAtRestError) as refused:
        if command == "apply":
            apply(db, at, summary["rows"], live_approval=approval)
        else:
            undo(db, at, 0, live_approval=approval)
    assert refused.value.reason == "live-approval-required"
    assert live_guard.events == [] and dump(db) == before


def test_a_live_run_stops_services_holds_both_locks_and_resumes(db, live_guard, monkeypatch, tmp_path):  # noqa: F811
    add(db, "k", f"api_key={VALUE}")
    at, summary = prepare(db)
    real, held = mask._write_undo, {}

    def during(path, text):
        held["stopped"] = bool(live_guard.loaded) and not any(live_guard.loaded.values())
        for name in (tmp_path / "backups/.backup.lock", db.db_path.parent / ".maintenance.lock"):
            with open(name, "a+b") as lock, pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held["locks"] = True
        real(path, text)

    monkeypatch.setattr(mask, "_write_undo", during)
    result = apply(db, at, summary["rows"], live_approval=APPROVAL)
    assert result["complete"] and held == {"stopped": True, "locks": True}
    assert json.loads(at.undo.read_text())["approval"] == APPROVAL
    stopped = {e[1] for e in live_guard.events if e[0] == "stop"}
    assert stopped and stopped - {"enrichment"} == {e[1] for e in live_guard.events if e[0] == "resume"}


def test_a_live_run_without_a_verified_backup_is_refused(db, live_guard):  # noqa: F811
    add(db, "k", f"api_key={VALUE}")
    at, summary = prepare(db)
    live_guard.backup.unlink()
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"], live_approval=APPROVAL)
    assert refused.value.reason == "verified-backup-required" and live_guard.events == []


def test_a_running_backup_refuses_before_any_service_stops(db, live_guard, tmp_path):  # noqa: F811
    add(db, "k", f"api_key={VALUE}")
    at, summary = prepare(db)
    (tmp_path / "backups").mkdir()
    with open(tmp_path / "backups/.backup.lock", "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ScrubAtRestError) as refused:
            apply(db, at, summary["rows"], live_approval=APPROVAL)
    assert refused.value.reason == "backup-running" and live_guard.events == []


def test_command_line_round_trip_prints_no_value(db):
    add(db, "c", f"api_key={VALUE}")
    add_query(db, VALUE)
    at = files(db)
    out = []

    def cli(*args, code=0):
        result = CliRunner().invoke(app, ["mask-at-rest", *map(str, args)])
        out.append(result.output)
        assert result.exit_code == code, result.output
        return json.loads(result.stdout.strip().splitlines()[-1])

    base = ["--db", db.db_path]
    rows = cli("prepare", *base, "--plan", at.plan)["rows"]
    write = ["--undo-file", at.undo, "--apply", "--expect-rows"]
    assert cli("apply", *base, "--plan", at.plan, "--undo-file", at.undo)["dry_run"]
    assert cli("apply", *base, "--plan", at.plan, *write, rows + 1, code=1)["committed"] is False
    assert cli("apply", *base, "--plan", at.plan, *write, rows)["committed"]
    assert "HOLDS THE OLD VALUES" in out[-1]
    assert cli("verify", *base, "--undo-file", at.undo)["clean"]
    assert cli("undo", *base, *write, rows)["complete"]
    assert not cli("verify", *base, "--undo-file", at.undo, code=1)["clean"]
    assert VALUE[:8] not in "".join(out)
