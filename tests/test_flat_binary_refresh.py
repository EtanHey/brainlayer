"""After a write the flat scan reads only what changed, and still answers exactly like sqlite-vec."""

import json
import random

import apsw
import numpy as np
import pytest
import sqlite_vec

from brainlayer import flat_binary, search_profile

CREATE = "CREATE VIRTUAL TABLE chunk_vectors_binary USING vec0(chunk_id TEXT PRIMARY KEY, embedding BIT[1024])"
INSERT = "INSERT INTO chunk_vectors_binary VALUES(?, vec_bit(?))"
DELETE = "DELETE FROM chunk_vectors_binary WHERE chunk_id=?"


def connect(path, flags=apsw.SQLITE_OPEN_READONLY):
    conn = apsw.Connection(str(path), flags=flags)
    conn.enable_load_extension(True)
    conn.load_extension(sqlite_vec.loadable_path())
    conn.enable_load_extension(False)
    return conn


class Store:
    """Invented fingerprints in a real vec0 table: one writing and one reading connection."""

    def __init__(self, path, rows=0, seed=7):
        self.path = path
        self.rng = np.random.default_rng(seed)
        self.names, self.made = [], 0
        self.writer = connect(path, apsw.SQLITE_OPEN_READWRITE | apsw.SQLITE_OPEN_CREATE)
        self.writer.pragma("journal_mode", "wal")
        self.writer.pragma("synchronous", "off")
        self.writer.execute("CREATE TABLE other(x)")
        self.writer.execute(CREATE)
        self.add(rows)
        self.reader = connect(path)

    def bits(self):
        # Only two bytes differ, so most distances are shared by many rows.
        value = bytearray(128)
        value[5], value[90] = self.rng.integers(0, 256, 2).tolist()
        return bytes(value)

    def add(self, count, bits=None):
        names = [f"n{self.made + i}" for i in range(count)]
        self.made += count
        with self.writer:
            self.writer.executemany(INSERT, [(name, bits or self.bits()) for name in names])
        self.names += names
        return names

    def drop(self, names):
        with self.writer:
            self.writer.executemany(DELETE, [(name,) for name in names])
        gone = set(names)
        self.names = [name for name in self.names if name not in gone]

    def replace(self, name, bits):
        with self.writer:
            self.writer.execute(DELETE, (name,))
            self.writer.execute(INSERT, (name, bits))

    def question(self):
        return np.where(np.unpackbits(np.frombuffer(self.bits(), np.uint8), bitorder="little"), 1, -1)

    def flat(self, k, question=None, reader=None):
        """The flat scan's answer, the rows it read for it, and why it fell back."""
        reader = reader or self.reader
        raw = (self.question() if question is None else question).astype(np.float32).tobytes()

        def lookup(nearest):
            return (None if nearest is None else [tuple(row) for row in json.loads(nearest(k))]), False

        with search_profile.collect() as stages:
            answer, _, _ = flat_binary.search(reader.cursor(), raw, lookup)
        return answer, stages.get("flatRows"), stages.get("flatFallback")

    def native(self, k, question, reader=None):
        raw = question.astype(np.float32).tobytes()
        return [
            (row, int(distance))
            for row, distance in (reader or self.reader).execute(
                """SELECT m.rowid, v.distance FROM (
                       SELECT chunk_id, distance FROM chunk_vectors_binary
                       WHERE embedding MATCH vec_quantize_binary(?) AND k=? ORDER BY distance
                   ) v CROSS JOIN chunk_vectors_binary_rowids m ON m.id=v.chunk_id""",
                (raw, k),
            )
        ]

    def check(self, k=400):
        question = self.question()
        answer, rows, fallback = self.flat(k, question)
        assert fallback is None
        assert answer == self.native(k, question)
        return rows


@pytest.fixture
def make(tmp_path):
    made = []

    def build(rows=0, name="store.db", **kwargs):
        made.append(Store(tmp_path / name, rows, **kwargs))
        return made[-1]

    flat_binary._snapshot = None
    yield build
    flat_binary._snapshot = None
    for store in made:
        store.reader.close()
        store.writer.close()


def pages_read(reader, act):
    reader.status(apsw.SQLITE_DBSTATUS_CACHE_MISS, True)
    act()
    return reader.status(apsw.SQLITE_DBSTATUS_CACHE_MISS)[0]


def test_one_added_row_reads_one_chunk_and_not_the_whole_table(make):
    store = make(12 * 1024 + 5)
    first = pages_read(store.reader, lambda: store.flat(50))
    assert first > 12 * 32  # every fingerprint: 32 pages for each full chunk
    store.add(1)
    assert pages_read(store.reader, lambda: store.flat(50)) < 90
    store.writer.execute("INSERT INTO other VALUES(1)")
    assert pages_read(store.reader, lambda: store.flat(50)) < 30
    assert store.check() == 0


def test_rows_read_after_each_kind_of_write(make):
    store = make(3 * 1024 + 5)
    assert store.check() == 3 * 1024 + 5
    assert store.check() == 0
    store.add(1)
    assert store.check() == 6
    store.replace("n9", store.bits())  # leaves a hole in the first chunk
    assert store.check() == 7
    store.drop(["n2000"])
    assert store.check() == 0
    store.drop(store.names[-1:])
    store.add(1)  # takes the slot that was just freed, under a new row id
    assert store.check() == 7
    store.add(1024)
    assert store.check() == 1031


@pytest.mark.parametrize("legacy", [False, True])
def test_a_thousand_questions_over_a_random_history_match_sqlite_vec(make, monkeypatch, legacy):
    if legacy:
        monkeypatch.delattr(np, "bitwise_count", raising=False)
    # Small blocks and an early split send every question through all scan threads.
    monkeypatch.setattr(flat_binary, "_BLOCK", 256)
    monkeypatch.setattr(flat_binary, "_PARALLEL_ROWS", 1024)
    store, rnd = make(2500), random.Random(3)
    asked = whole = went_back = newest = 0
    while asked < 1000:
        kind = rnd.choice(["add", "replace", "drop", "drop_newest", "chunk", "other", "nothing"])
        if kind == "add":
            store.add(rnd.randint(1, 5))
        elif kind == "replace":
            store.replace(rnd.choice(store.names), store.bits())
        elif kind == "drop":
            store.drop(rnd.sample(store.names, rnd.randint(1, 30)))
        elif kind == "drop_newest":
            # Empty whole chunks from the end, even when vec0 keeps them allocated.
            store.drop(store.names[-rnd.randint(1, 1100) :] if len(store.names) > 2200 else store.names[-3:])
        elif kind == "chunk":
            store.add(rnd.randint(200, 1300) if len(store.names) < 2700 else 1)
        elif kind == "other":
            store.writer.execute("INSERT INTO other VALUES(1)")
        assert len(store.names) < 4096  # so the largest k is more than there are rows
        rows = [store.check(k) for k in (50, 400, 4096)]
        asked += len(rows)
        assert rows[1:] == [0, 0]
        whole += rows[0] == len(store.names)
        # Count retreats of the last occupied chunk. sqlite-vec 0.1.6 retains empty chunks.
        last = store.writer.execute("SELECT max(chunk_id) FROM chunk_vectors_binary_rowids").fetchone()[0]
        went_back += last < newest
        newest = last
    assert asked == 1002
    assert whole == 1  # only the very first question read everything
    assert went_back > 2


def test_a_commit_in_the_middle_of_a_refresh_is_seen_whole_or_not_at_all(make, monkeypatch):
    store = make(1500)
    store.check()
    store.add(1)
    question = store.question()
    before = store.native(4096, question)
    directory, fired = flat_binary._directory, []

    def commit_after(conn):
        result = directory(conn)
        if not fired:
            fired.append(True)
            # Between the list of rows and the rows themselves: one goes, one
            # takes a freed slot of the chunk about to be read, one is replaced.
            store.drop([store.names[-1], "n3"])
            store.add(2)
            store.replace("n700", store.bits())
        return result

    monkeypatch.setattr(flat_binary, "_directory", commit_after)
    answer, rows, fallback = store.flat(4096, question)
    assert fired and fallback is None and rows < 1024
    assert answer == before
    after = store.native(4096, question)
    assert after != before
    assert store.flat(4096, question)[0] == after


def test_a_refresh_that_breaks_off_leaves_no_half_matrix(make, monkeypatch):
    store = make(1500)
    store.check()
    store.drop(["n3"])
    store.add(1)

    def broken(*_args):
        raise apsw.InterruptError

    with monkeypatch.context() as patch:
        patch.setattr(flat_binary, "_read_rows", broken)
        with pytest.raises(apsw.InterruptError):
            store.flat(50)
    assert flat_binary._snapshot is None
    assert store.reader.txn_state("main") == apsw.SQLITE_TXN_NONE
    assert store.check() == 1500


def test_a_copy_that_fails_its_own_check_is_read_again(make):
    store = make(1500)
    store.check()
    question = store.question()
    expected = store.native(50, question)
    rowids = flat_binary._snapshot.matrix.rowids
    rowids[rowids == expected[0][0]] = -1  # a row id that is in no table
    assert store.flat(50, question)[0::2] == (None, "mapping")
    # Nothing was written in between, so only the failed check can cause this full read.
    assert store.flat(50, question) == (expected, 1500, None)


def test_vacuum_and_a_rebuilt_table_with_the_same_ids_are_read_again(make):
    store = make(1500)
    store.check()
    store.writer.execute("VACUUM")
    assert store.check() == 1500
    ids = list(store.reader.execute("SELECT rowid, id FROM chunk_vectors_binary_rowids"))
    store.names, store.made = [], 0
    with store.writer:
        store.writer.execute("DROP TABLE chunk_vectors_binary")
        store.writer.execute(CREATE)
        store.add(1500)
    assert list(store.reader.execute("SELECT rowid, id FROM chunk_vectors_binary_rowids")) == ids
    assert store.check() == 1500


@pytest.mark.parametrize("old_reader", ["open", "closed"])
def test_another_file_under_the_same_path_never_gets_the_old_rows(make, tmp_path, old_reader, monkeypatch):
    from brainlayer.mcp import _shared
    from brainlayer.vector_store import VectorStore

    store, other = make(1200), make(1201, name="other.db", seed=8)
    for db in (store, other):
        db.writer.close()
        db.reader.close()
        # Give the synthetic vec0 fixture the runtime schema required by the pool.
        with VectorStore(db.path):
            pass
    monkeypatch.setenv("BRAINLAYER_DB", str(store.path))
    monkeypatch.setenv("BRAINLAYER_READ_POOL_SIZE", "1")
    _shared._close_search_vector_store()
    try:
        with _shared._search_store_checkout() as reader:
            store.reader = reader._get_read_conn()
            assert store.check() == 1200
        if old_reader == "closed":
            _shared._close_search_vector_store()
        for suffix in ("", "-wal", "-shm"):
            source = tmp_path / f"store.db{suffix}"
            if source.exists():
                source.rename(tmp_path / f"old.db{suffix}")
        other.path.rename(store.path)
        if old_reader == "open":
            assert store.flat(50)[0::2] == (None, "file")
        with _shared._search_store_checkout() as reader:
            store.reader = reader._get_read_conn()
            assert store.check() == 1201
    finally:
        _shared._close_search_vector_store()


@pytest.mark.parametrize("old_reader", ["closed", "gone"])
def test_a_reused_inode_number_without_the_old_reader_reads_everything(make, monkeypatch, old_reader):
    store, other = make(1200), make(1201, name="other.db", seed=8)
    # The new file got the inode number of the deleted one: both look the same.
    monkeypatch.setattr(flat_binary, "_identity", lambda _conn: ("store.db", 1, 2))
    store.check()
    store.reader.close()
    if old_reader == "gone":
        store.reader = other.reader
        assert flat_binary._snapshot.reader() is None
    assert other.check() == 1201


def test_growing_past_the_row_limit_falls_back_and_comes_back(make, monkeypatch):
    store = make(1100)
    monkeypatch.setattr(flat_binary, "_MAX_ROWS", 1101)
    store.check()
    store.add(1)
    assert store.check() == 77  # exactly at the limit
    extra = store.add(1)
    assert store.flat(50)[0::2] == (None, "capacity")
    store.drop(extra)
    assert store.check() == 1101


@pytest.mark.parametrize("change", ["added", "deleted"])
def test_running_out_of_room_reads_everything_once_and_then_refreshes(make, monkeypatch, change):
    monkeypatch.setattr(flat_binary, "_SPARE_ROWS", 10)
    store = make(1500)
    store.check()
    if change == "added":
        store.add(11)
    else:
        store.drop(store.names[:11])
    assert store.check() == len(store.names)
    store.add(1)
    assert store.check() < 500


def test_ids_that_could_come_back_are_never_refreshed(make, monkeypatch):
    store = make(1500)
    monkeypatch.setattr(flat_binary, "_mark", lambda _conn: None)
    store.check()
    store.add(1)
    assert store.check() == 1501


def test_another_reader_refreshes_what_the_first_one_loaded(make):
    store = make(1500)
    store.check()
    first, store.reader = store.reader, connect(store.path)
    store.add(1)
    assert store.check() == 477
    # A busy witness cannot say "nothing changed", so the change list is read.
    busy = store.reader
    busy.execute("BEGIN")
    busy.execute("SELECT count(*) FROM other").fetchall()
    store.reader = first
    assert store.check() == 0
    busy.execute("ROLLBACK")
    busy.close()


def test_sqlite_vec_refuses_to_change_a_fingerprint_in_place(make):
    """The refresh rests on this: a new fingerprint always comes with a new row id."""
    store = make(3)
    for change in (
        "UPDATE chunk_vectors_binary SET embedding=vec_bit(?) WHERE chunk_id='n1'",
        "UPDATE chunk_vectors_binary SET embedding=? WHERE chunk_id='n1'",
        "INSERT OR REPLACE INTO chunk_vectors_binary VALUES('n1', vec_bit(?))",
        "UPDATE chunk_vectors_binary SET chunk_id='n9' WHERE chunk_id='n1' AND ? IS NOT NULL",
    ):
        with pytest.raises(apsw.Error):
            store.writer.execute(change, (b"\xff" * 128,))
    top = "SELECT max(rowid) FROM chunk_vectors_binary_rowids"
    store.drop(["n2"])
    store.add(1)
    assert store.writer.execute(top).fetchone() == (4,)


def test_scan_threads_finish_before_a_failure_leaves_the_scan(make, monkeypatch):
    from threading import Event, current_thread

    monkeypatch.setattr(flat_binary, "_BLOCK", 256)
    monkeypatch.setattr(flat_binary, "_PARALLEL_ROWS", 1024)
    store, caller, failed, ended = make(1500), current_thread(), Event(), []
    hamming = flat_binary._hamming

    def one_fails(*args):
        if current_thread() is caller:
            failed.set()
            raise MemoryError
        assert failed.wait(5)
        result = hamming(*args)
        ended.append(True)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(flat_binary, "_hamming", one_fails)
        assert store.flat(50)[0::2] == (None, "MemoryError")
        assert len(ended) == 4  # 512 + 476 rows in blocks of 256, all done
    assert store.check() == 1500
