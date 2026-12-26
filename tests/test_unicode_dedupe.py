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


@pytest.fixture
def watcher(tmp_path, monkeypatch):
    db = tmp_path / "watch.db"
    VectorStore(db).close()
    queue = tmp_path / "queue"
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    source = tmp_path / "projects" / "fixture" / "12345678-1234-1234-1234-123456789abc.jsonl"
    source.parent.mkdir(parents=True)

    def run(messages):
        source.write_text(
            "".join(
                json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n" for text in messages
            )
        )
        entries = [dict(json.loads(line), _source_file=str(source)) for line in source.read_text().splitlines()]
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
    """Aggregate recorded from 4fb1630f9 before changing the tokenizer."""
    randomizer = random.Random(42)
    result = hashlib.sha256()
    for i in range(8192):
        prefix = randomizer.choice(["a", "FiX", "the", "64", "2026-02-01T00:00:00Z", "lake and sky"])
        content = prefix + "".join(randomizer.choices(string.printable + "–—“”.…’", k=i % 100))
        fields = compute_dedupe_fields(content)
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
