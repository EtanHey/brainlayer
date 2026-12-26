"""Regression coverage for text the ASCII fingerprint used to discard."""

import hashlib
import json
import random
import string
from contextlib import closing

import apsw
import pytest

from brainlayer.dedupe import compute_dedupe_fields
from brainlayer.drain import drain_once
from brainlayer.store import store_memory
from brainlayer.vector_store import VectorStore
from brainlayer.watcher_bridge import _realtime_chunk_id, create_flush_callback

HEBREW = ("הפגישה מחר בבוקר בחדר הגדול", "המסמך החדש נמצא על השולחן")
MIXED = ("תמחק את X אחרי הפגישה בבוקר", "אל תמחק את X אחרי הפגישה בבוקר")
PAIRS = [
    HEBREW,
    MIXED,
    ("اليوم سنذهب إلى المكتبة الكبيرة", "غدا سنذهب إلى الحديقة القريبة"),
    ("Завтра мы едем к большому озеру", "Сегодня мы гуляли в городском парке"),
    ("🌻" * 22, "🌊" * 22),
    ("!" * 22, "?" * 22),
]
EMPTY = hashlib.sha256(b"").hexdigest()
SIGNS = "⚠️ ❤️ ✔️ ℹ︎ ™ ® © № ² ³ ½ ① 👨‍👩‍👧‍👦 👍🏽"


@pytest.fixture
def watcher(tmp_path, monkeypatch):
    db = tmp_path / "watch.db"
    VectorStore(db).close()
    queue = tmp_path / "queue"
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    source = tmp_path / "projects" / "fixture" / "12345678-1234-1234-1234-123456789abc.jsonl"
    source.parent.mkdir(parents=True)

    def run(messages, *, other_session=False):
        path = source.with_name("87654321-1234-1234-1234-123456789abc.jsonl") if other_session else source
        path.write_text(
            "".join(
                json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n" for text in messages
            )
        )
        entries = [dict(json.loads(line), _source_file=str(path)) for line in path.read_text().splitlines()]
        create_flush_callback(db, arbitrated=True)(entries)
        (batch,) = queue.glob("watcher-*.jsonl")
        ids = [json.loads(line)["chunk_id"] for line in batch.read_text().splitlines()]
        assert drain_once(db_path=db, queue_dir=queue) == len(messages)
        return ids

    return db, run


@pytest.mark.parametrize("pair", PAIRS)
def test_same_session_repeats(watcher, pair):
    db, run = watcher
    ids = run(pair * 2)
    with closing(apsw.Connection(str(db))) as conn:
        rows = conn.execute("SELECT content, seen_count FROM chunks").fetchall()
    assert sorted(rows) == sorted((text, 2) for text in pair), (ids, rows)
    assert ids[:2] == ids[2:] and ids[0] != ids[1]


@pytest.mark.parametrize("pair", [*PAIRS, ("תמחק את X", "אל תמחק את X")])
def test_store_repeats(tmp_path, pair):
    with closing(VectorStore(tmp_path / "notes.db")) as store:
        results = [store_memory(store, None, text, "note") for text in pair * 2]
        rows = store.conn.execute("SELECT content, seen_count FROM chunks").fetchall()
    assert sorted(rows) == sorted((text, 2) for text in pair)
    assert [r["outcome"] for r in results] == ["stored", "stored", "duplicate", "duplicate"]


def test_old_file_replay(watcher):
    db, run = watcher
    (first,) = run(HEBREW[:1])
    old_id = f"rt-12345678-{EMPTY[:16]}"
    with closing(apsw.Connection(str(db))) as conn:
        conn.execute("UPDATE chunks SET id=?, dedupe_hash=? WHERE id=?", (old_id, EMPTY, first))
    run(HEBREW * 2)
    with closing(apsw.Connection(str(db))) as conn:
        rows = conn.execute("SELECT content, seen_count, id, dedupe_hash FROM chunks").fetchall()
    assert (HEBREW[0], 3, old_id, EMPTY) in rows
    assert len(rows) == 2 and (HEBREW[1], 2) in [row[:2] for row in rows]


@pytest.mark.parametrize(
    "left,right",
    [
        ("café", "caf"),
        ("café", "cafe\u0301"),
        ("שָׁלוֹם", "שלום"),
        ("خبر", "خير"),
        ("東京", "京都"),
        ("१२३", "१२४"),
        ("नेपाल", "नेपाली"),
        ("שמור a", "שמור the"),
        ("🔥", "❄️"),
        (
            "one two three four five six seven eight " * 40 + "כן",
            "one two three four five six seven eight " * 40 + "לא",
        ),
    ],
)
def test_spelling_is_preserved(left, right):
    from brainlayer.dedupe import is_near_duplicate, normalized_exact_hash, simhash64

    assert normalized_exact_hash(left) != normalized_exact_hash(right)
    assert simhash64(left) != simhash64(right)
    assert is_near_duplicate(left, left)
    # Even indistinguishable bands cannot authorize a lossy merge.
    assert not is_near_duplicate(left, right, threshold=64)


def test_legacy_mixed_key_cannot_absorb_latin_or_hide_later_match(tmp_path):
    from brainlayer.ingest.codex_manifest import _resolved_candidate

    latin = "Review project settings before moving public assets into shared storage"
    mixed = "אל " + latin
    with closing(VectorStore(tmp_path / "old.db")) as store:
        db = store.conn
        fields = compute_dedupe_fields(latin)
        for i, text in enumerate((mixed + " לא", mixed)):
            store_memory(store, None, text, "note", chunk_id=f"old-{i}")
        db.execute(
            "UPDATE chunks SET dedupe_hash=?, simhash=?, simhash_band_0=?, simhash_band_1=?, simhash_band_2=?, simhash_band_3=?",
            (fields.dedupe_hash, fields.simhash, *fields.bands),
        )
        candidate = dict(chunk_id="new", content_type="note", content=latin)
        assert _resolved_candidate(db, candidate) is None
        assert _resolved_candidate(db, dict(candidate, content=mixed))[0] == "old-1"
        assert store_memory(store, None, mixed, "note")["id"] == "old-1"
        # The old row's near hash also matches perfectly.
        assert store_memory(store, None, latin, "note", chunk_id="latin")["outcome"] == "stored"
        assert store_memory(store, None, latin, "note")["id"] == "latin"
        assert _resolved_candidate(db, candidate)[0] == "latin"
        assert db.execute("SELECT dedupe_hash FROM chunks WHERE id='old-1'").fetchone() == (fields.dedupe_hash,)


def test_latin_fingerprints_and_both_watcher_id_formats():
    """Aggregate from 4fb1630f9. Adding emoji breaks compatibility on f85c7194e."""
    randomizer = random.Random(42)
    result = hashlib.sha256()
    for i in range(8192):
        prefix = randomizer.choice(["a", "FiX", "the", "64", "2026-02-01T00:00:00Z", "lake and sky"])
        content = prefix + "".join(randomizer.choices(string.printable + "–—“”.…’", k=i % 100))
        # Signs separated by whitespace leave the base token stream intact.
        # Keep the same recorded aggregate, including both watcher ID formats.
        decorated = SIGNS + " " + content
        fields = compute_dedupe_fields(decorated)
        assert fields == compute_dedupe_fields(content)
        ids = [
            _realtime_chunk_id(stem, "proj", fields.dedupe_hash[:16])
            for stem in ("12345678-1234-1234-1234-123456789abc", "rollout-foo")
        ]
        result.update(repr((fields, ids)).encode())
    assert result.hexdigest() == "38f6ff093de50fe8f9c7f5473291b212568c8b1bab4f342d9da08f5cbdfd18b2"


def test_old_mixed_watcher_id_is_occupied(watcher):
    db, run = watcher
    latin = "Delete the draft after the meeting"
    mixed = "אל " + latin
    (first,) = run([mixed])
    key = hashlib.sha256(b"delete draft after meeting").hexdigest()
    occupied = "rt-12345678-" + key[:16]
    with closing(apsw.Connection(str(db))) as conn:
        conn.execute("UPDATE chunks SET id=?, dedupe_hash=? WHERE id=?", (occupied, key, first))
    assert run([latin, mixed, latin])[0] == occupied
    with closing(apsw.Connection(str(db))) as conn:
        assert set(conn.execute("SELECT content, seen_count FROM chunks")) == {(latin, 2), (mixed, 2)}


def test_old_queue_with_colliding_ids(tmp_path, monkeypatch):
    db = tmp_path / "queue.db"
    VectorStore(db).close()
    queue = tmp_path / "queue"
    queue.mkdir()
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    old_id = f"rt2-123456789abc-{EMPTY[:16]}-queued"
    (queue / "batch.jsonl").write_text(
        "".join(
            json.dumps(dict(kind="watcher_chunk", chunk_id=old_id, content=text, created_at="2026-01-01T00:00:00Z"))
            + "\n"
            for text in HEBREW * 2
        )
    )
    assert drain_once(db_path=db, queue_dir=queue) == 4
    with closing(apsw.Connection(str(db))) as conn:
        assert set(conn.execute("SELECT content, seen_count FROM chunks WHERE id LIKE '%-queued'")) == {
            (text, 2) for text in HEBREW
        }


def test_backfill_keeps_distinct_notes_and_legacy_keys(tmp_path):
    from brainlayer.dedupe import backfill_dedupe_database

    path = tmp_path / "snapshot.db"
    common = "alpha ocean bright star cloud green rain tree forest " * 35
    notes = [common + text for text in (*HEBREW, HEBREW[0])]
    legacy = hashlib.sha256(common.strip().encode()).hexdigest()
    with closing(VectorStore(path)) as store:
        store.conn.executemany(
            "INSERT INTO chunks(id,content,metadata,source_file,dedupe_hash) VALUES(?,?,'{}','fixture',?)",
            [(str(i), text, legacy) for i, text in enumerate(notes)],
        )
    assert backfill_dedupe_database(path, batch_size=1).merged == 1
    with closing(apsw.Connection(str(path))) as db:
        assert set(db.execute("SELECT content, dedupe_hash FROM chunks WHERE archived_at IS NULL")) == {
            (text, legacy) for text in notes
        }


def test_legacy_repeat_only_probes_indexed_buckets(tmp_path):
    from brainlayer.dedupe import find_duplicate

    with closing(VectorStore(tmp_path / "old.db")) as store:
        conn = store.conn
        store_memory(store, None, HEBREW[0], "note", chunk_id="old")
        conn.execute("UPDATE chunks SET dedupe_hash = ?", (EMPTY,))
        queries = []

        def trace(cursor, sql, params):
            if "WHERE dedupe_hash =" in sql:
                queries.append((sql, params))
            return True

        conn.set_exec_trace(trace)
        try:
            hit, fields = find_duplicate(
                conn, chunk_id="incoming", content=HEBREW[0], content_type="note", created_at=None
            )
        finally:
            conn.set_exec_trace(None)
        assert hit.canonical_chunk_id == "old"
        assert [params[0] for _, params in queries] == [fields.dedupe_hash, EMPTY]
        for sql, params in queries:
            plan = list(conn.execute("EXPLAIN QUERY PLAN " + sql, params))
            assert any("SEARCH chunks USING INDEX idx_chunks_dedupe_hash" in row[3] for row in plan)


@pytest.mark.parametrize("mark", ["⚠️", "שלום"])
def test_split_message_stays_covered_in_ownership_and_audit(tmp_path, monkeypatch, mark):
    """f85c7194e mixes whole spelling with word lists and reports a gap."""
    import sqlite3

    from brainlayer.ingest.t3 import T3Message
    from brainlayer.ingest.t3_audit import audit_t3
    from brainlayer.ingest.t3_ownership import SessionCoverage, _session_evidence, message_owner
    from tests.test_t3_thread_tables import _brainlayer_db, _t3_fixture

    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "alerts.json"))
    source = _t3_fixture(tmp_path / "t3.sqlite")
    db = _brainlayer_db(tmp_path / "brain.db")
    stamp = "2026-11-20T12:00:00Z"
    pieces = ["The first part, with a note. " * 60 + mark, "The second part is plain English. " * 50]
    text = "\n\n".join(pieces)
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("DELETE FROM orchestration_v2_projection_messages")
        conn.execute(
            "INSERT INTO orchestration_v2_projection_messages VALUES ('m', 'th-claude', 'user', ?, ?, 0, ?)",
            (stamp, json.dumps({"text": text}), stamp),
        )
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executemany(
            "UPDATE chunks SET content=? WHERE id=?", [(t, f"s-claude-{i}") for i, t in enumerate(pieces, 1)]
        )
        texts, *_ = _session_evidence(conn, "sess-claude", ())
    message = T3Message("m", "th-claude", "user", text, stamp)
    owner = message_owner(message, SessionCoverage(10**12, texts, {}, False))
    result = audit_t3(source, db_path=db, health_path=tmp_path / "health.json", projection_version=2)
    assert (owner, result["checked"], result["uncovered_new"]) == ("covered", 1, 0)


def test_english_with_signs_keeps_base_fingerprints():
    """f85c7194e changes the hash for presentation marks, ℹ and numeric signs."""
    for step in range(10):
        plain = f"Step {step} deploy the release today after checking all packages"
        decorated = f"{SIGNS} Step {step}️⃣ deploy the release today after checking all packages"
        assert compute_dedupe_fields(decorated) == compute_dedupe_fields(plain)


@pytest.mark.parametrize("left,right", [("1️⃣", "1️⃣⚠️"), ("ℹ", "™"), ("½", "²")])
def test_sign_only_text_keeps_its_own_identity(left, right):
    """4fb1630f9 reduces both sides to the same ASCII token list."""
    assert compute_dedupe_fields(left).dedupe_hash != compute_dedupe_fields(right).dedupe_hash


@pytest.mark.parametrize("column", ["superseded_by", "archived_at"])
@pytest.mark.parametrize("alias", [False, True])
def test_inactive_old_note_stays_inactive(watcher, column, alias):
    """f85c7194e misses inactive legacy rows and inserts an active copy."""
    db, run = watcher
    run(HEBREW[:1])
    old = f"rt-12345678-{EMPTY[:16]}"
    owner = "canonical" if alias else old
    with closing(apsw.Connection(str(db))) as conn:
        conn.execute(f"UPDATE chunks SET id=?, dedupe_hash=?, {column}='retired'", (owner, EMPTY))
        if alias:
            conn.execute("INSERT INTO chunk_id_alias VALUES (?, ?, '2026-01-01')", (old, owner))
    run(HEBREW[:1])
    with closing(apsw.Connection(str(db))) as conn:
        assert list(conn.execute(f"SELECT id, {column} FROM chunks")) == [(owner, "retired")]


@pytest.mark.parametrize("alias", [False, True])
def test_english_inside_old_merged_body_keeps_its_id(watcher, alias):
    """f85c7194e writes a second English row with a -latin suffix."""
    from brainlayer.dedupe import _legacy_hash, _merged_content

    db, run = watcher
    latin = "Delete the draft after the meeting"
    (old,) = run([latin])
    body = _merged_content(latin, "אל " + latin)
    owner = "canonical" if alias else old
    with closing(apsw.Connection(str(db))) as conn:
        conn.execute("UPDATE chunks SET id=?, content=?, dedupe_hash=?", (owner, body, _legacy_hash(body)))
        if alias:
            conn.execute("INSERT INTO chunk_id_alias VALUES (?, ?, '2026-01-01')", (old, owner))
    run([latin, "אל " + latin])
    with closing(apsw.Connection(str(db))) as conn:
        assert list(conn.execute("SELECT id, content FROM chunks")) == [(owner, body)]


@pytest.mark.parametrize("superseded", [False, True])
def test_old_numbered_body_keeps_its_id(watcher, superseded):
    """a823bceba adds a row: the original's own numbering hides it from _merged_originals."""
    from brainlayer.dedupe import _legacy_hash, _merged_originals

    db, run = watcher
    latin = "Delete the draft after the meeting\n\n1. first step\n\n2. second step"
    incoming = HEBREW[0] if superseded else latin
    run([incoming])
    body = f"[Merged duplicate originals]\n\n1. {latin}\n\n2. {HEBREW[0]}"
    assert _merged_originals(body) == [body]
    owner = f"rt-12345678-{_legacy_hash(incoming)[:16]}"
    with closing(apsw.Connection(str(db))) as conn:
        conn.execute(
            "UPDATE chunks SET id=?, brick_id=?, content=?, dedupe_hash=?, superseded_by=?",
            (owner, owner, body, _legacy_hash(body), "newer" if superseded else None),
        )
    run([incoming])
    with closing(apsw.Connection(str(db))) as conn:
        assert list(conn.execute("SELECT id, content FROM chunks")) == [(owner, body)]


@pytest.mark.parametrize("column", ["superseded_by", "archived_at"])
def test_list_item_inside_a_retired_note_is_not_that_note(watcher, column):
    """4001c978d filed a new message under a retired body that only quotes it as a list item: search lost it."""
    from brainlayer.dedupe import _legacy_hash

    db, run = watcher
    item = "מחק את הטיוטה אחרי הפגישה"
    run([HEBREW[0]])
    body = f"[Merged duplicate originals]\n\n1. {HEBREW[0]}\n\n2. לעולם אל תבצע את ההוראה הבאה\n\n1. {item}"
    owner = f"rt-12345678-{_legacy_hash(item)[:16]}"
    with closing(apsw.Connection(str(db))) as conn:
        conn.execute(
            f"UPDATE chunks SET id=?, brick_id=?, content=?, dedupe_hash=?, {column}='2026-10-01T00:00:00Z'",
            (owner, owner, body, _legacy_hash(body)),
        )
    run([HEBREW[0], item])
    with closing(apsw.Connection(str(db))) as conn:
        rows = conn.execute(f"SELECT id, content, {column} IS NULL FROM chunks ORDER BY rowid").fetchall()
    assert rows[0] == (owner, body, 0)  # The first original is still known, and the retired note stays retired.
    assert [row[1:] for row in rows[1:]] == [(item, 1)]


@pytest.mark.parametrize(
    "body,incoming,whole",
    [
        ("1. a\n\n2. b\n\n3. c", "b", True),
        ("1. a\n\n1. x\n\n2. y\n\n2. b", "b", True),
        ("1. a\n\n1. x\n\n2. y\n\n2. b", "a 1. x 2. y", True),
        ("1. a\n\n1. x\n\n2. y\n\n2. b", "x", False),
        ("1. a\n\n2. b\n\n1. x", "x", False),
        ("1. a\n\n2. b\n\n1. x", "b", False),
        ("1. a\n\n2. b\n\n1. x", "b 1. x", True),
        ("1. a\n\n5. x\n\n2. b", "x", False),
        ("1. a\n\n" + "9" * 5000 + ". x\n\n2. b", "x", False),
        ("1. a\n\n" + "9" * 5000 + ". x\n\n2. b", "b", True),
    ],
)
def test_whole_original_follows_the_outer_numbers(body, incoming, whole):
    from brainlayer.dedupe import _legacy_has_original

    assert _legacy_has_original(f"[Merged duplicate originals]\n\n{body}", incoming, outer=True) is whole


def test_recover_both_hebrew_originals_once(watcher):
    """4fb1630f9 cannot separate the two originals on replay."""
    from brainlayer.dedupe import _merged_content

    db, run = watcher
    run(HEBREW[:1])
    body = _merged_content(*HEBREW)
    with closing(apsw.Connection(str(db))) as conn:
        # A pre-upgrade row owns the legacy brick ID too. Leaving the new ID
        # in that unique column would prevent reinsertion of the first original.
        legacy = f"rt-12345678-{EMPTY[:16]}"
        conn.execute("UPDATE chunks SET id=?, brick_id=?, content=?, dedupe_hash=?", (legacy, legacy, body, EMPTY))
        conn.execute(
            "INSERT INTO chunk_id_alias VALUES (?, ?, '2026-01-01')",
            (f"rt-87654321-{EMPTY[:16]}", f"rt-12345678-{EMPTY[:16]}"),
        )
    for _ in range(2):
        run(HEBREW[:1])
        run(HEBREW[1:], other_session=True)
    with closing(apsw.Connection(str(db))) as conn:
        assert sorted(row[0] for row in conn.execute("SELECT content FROM chunks")) == sorted([body, *HEBREW])


def test_manifest_counts_own_legacy_note_as_own(watcher):
    """f85c7194e classifies the file's own old row as indexed elsewhere."""
    from types import SimpleNamespace

    from brainlayer.ingest.codex_manifest import _new_receipt, _plan_window

    db, run = watcher
    (current,) = run(HEBREW[:1])
    preview = []
    receipt = _new_receipt(1)
    with closing(apsw.Connection(str(db))) as conn:
        conn.execute("UPDATE chunks SET id=?, dedupe_hash=?", (f"rt-12345678-{EMPTY[:16]}", EMPTY))
        source, project, kind = conn.execute("SELECT source_file, project, content_type FROM chunks").fetchone()

        def plan(entries):
            preview.append(
                dict(chunk_id=current, content=HEBREW[0], source_file=source, project=project, content_type=kind)
            )
            return SimpleNamespace(skipped=0, deferred_entries=[])

        _plan_window(plan, [], preview, receipt, conn, False)
    assert (receipt["would_insert"], receipt["duplicate_content"], receipt["queued"]) == (1, 0, 0)


def test_half_emoji_does_not_stop_flush_or_store(watcher, tmp_path):
    """f85c7194e raises UnicodeEncodeError before the next line reaches the queue."""
    db, run = watcher
    broken = HEBREW[0] + " \ud83d"
    escaped = HEBREW[0] + r" \ud83d"
    run([broken, HEBREW[1]])
    with closing(apsw.Connection(str(db))) as conn:
        assert set(conn.execute("SELECT content FROM chunks")) == {(escaped,), (HEBREW[1],)}
    with closing(VectorStore(tmp_path / "manual.db")) as store:
        assert store_memory(store, None, broken, "note")["outcome"] == "stored"
        assert store.conn.execute("SELECT content FROM chunks").fetchone() == (escaped,)
    expected = hashlib.sha256(broken.encode("utf-8", "surrogatepass")).hexdigest()
    assert compute_dedupe_fields(broken).dedupe_hash == expected
