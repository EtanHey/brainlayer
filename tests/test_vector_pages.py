"""An exact vector is read from its own two pages, and is always the one sqlite-vec would give."""

import random
import re
import shutil
import socket
import sys
from pathlib import Path

import apsw
import numpy as np
import pytest
import sqlite_vec

from brainlayer.brainbar_hybrid_helper import HybridSearchHelper
from brainlayer.runtime_store import ReadonlyStore
from brainlayer.vector_store import VectorStore

NOTES = 3000  # two full blocks of 1,024 and a part of a third
BY_ID = "SELECT embedding FROM chunk_vectors WHERE chunk_id = ?"
INSERT = "INSERT INTO chunk_vectors VALUES(?, ?)"
UPDATE = "UPDATE chunk_vectors SET embedding = ? WHERE chunk_id = ?"
DELETE = "DELETE FROM chunk_vectors WHERE chunk_id = ?"


def _connect(path, flags, **more):
    conn = apsw.Connection(str(path), flags=flags, **more)
    conn.enable_load_extension(True)
    conn.load_extension(sqlite_vec.loadable_path())
    conn.enable_load_extension(False)
    conn.set_busy_timeout(5000)
    return conn


class Pair:
    """Invented vectors: one writer that never checkpoints by itself, one reader, and a second reader as referee."""

    def __init__(self, path):
        self.path = path
        self.rng = np.random.default_rng(3)
        self.writer = _connect(path, apsw.SQLITE_OPEN_READWRITE)
        self.writer.pragma("wal_autocheckpoint", 0)
        self.reader = _connect(path, apsw.SQLITE_OPEN_READONLY)
        self.referee = _connect(path, apsw.SQLITE_OPEN_READONLY)
        self.names = [f"n{i}" for i in range(NOTES)]
        self.made = NOTES

    def vector(self):
        return self.rng.standard_normal(1024, dtype=np.float32).tobytes()

    def add(self, count):
        names = [f"n{self.made + i}" for i in range(count)]
        self.made += count
        with self.writer:
            self.writer.executemany(INSERT, [(name, self.vector()) for name in names])
        self.names += names

    def drop(self, names):
        with self.writer:
            self.writer.executemany(DELETE, [(name,) for name in names])
        gone = set(names)
        self.names = [name for name in self.names if name not in gone]

    def update(self, names):
        with self.writer:
            self.writer.executemany(UPDATE, [(self.vector(), name) for name in names])

    def roll_back(self, names):
        """Its frames stay in the log, and the next write goes over them."""
        self.writer.pragma("cache_size", 5)
        self.writer.execute("BEGIN IMMEDIATE")
        self.writer.executemany(UPDATE, [(self.vector(), name) for name in names])
        self.writer.execute("ROLLBACK")

    def checkpoint(self, mode=apsw.SQLITE_CHECKPOINT_TRUNCATE):
        self.writer.set_busy_timeout(0)
        try:
            self.writer.wal_checkpoint(mode=mode)
        except apsw.BusyError:
            pass  # a reader still needs the log, as in real life

    def truth(self, name):
        row = self.referee.execute(BY_ID, (name,)).fetchone()
        return row and row[0]


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    path = tmp_path_factory.mktemp("pages") / "template.db"
    VectorStore(path).close()
    conn = _connect(path, apsw.SQLITE_OPEN_READWRITE)
    rng = np.random.default_rng(1)
    with conn:
        conn.executemany(
            INSERT, [(f"n{i}", rng.standard_normal(1024, dtype=np.float32).tobytes()) for i in range(NOTES)]
        )
    conn.wal_checkpoint(mode=apsw.SQLITE_CHECKPOINT_TRUNCATE)
    conn.close()
    return path


@pytest.fixture
def path(template, tmp_path):
    return shutil.copy(template, tmp_path / "pages.db")


@pytest.fixture
def pages():
    from brainlayer import vector_pages

    vector_pages._pages = None
    yield vector_pages
    vector_pages._pages = None


@pytest.fixture
def pair(path):
    made = Pair(path)
    yield made
    for conn in (made.reader, made.referee, made.writer):
        conn.close()


def _assert_sql_fallback(pages, store, wanted):
    from unittest import TestCase
    from unittest.mock import patch

    conn = store._read_cursor().get_connection()
    expected = [(key, conn.execute(BY_ID, (key,)).fetchone()[0]) for key in wanted]
    with patch.object(pages, "_published", wraps=pages._published) as publication:
        with TestCase().assertLogs(pages.__name__, level="WARNING") as logs:
            for _ in range(3):
                assert pages.learn(conn.cursor(), 0) == 0
                assert pages.read(conn.cursor(), wanted) == {}
                assert store._load_chunk_embedding_rows(wanted) == expected
        publication.assert_not_called()
    assert [record.getMessage() for record in logs.records] == [
        "Vector page learning unavailable. Using SQLite for exact vectors. "
        "Upgrade APSW and SQLite for reserve_bytes and read-only CHECKPOINT_NOOP."
    ]


@pytest.mark.parametrize("missing", ["noop", "reserve", "linked_sqlite"])
def test_unsupported_runtime_warns_once_and_keeps_sql_order(pages, path, monkeypatch, missing):
    from types import SimpleNamespace

    monkeypatch.setattr(pages, "_warned", False, raising=False)
    if missing == "noop":
        monkeypatch.setattr(pages, "_NOOP", None)
    elif missing == "reserve":
        monkeypatch.setattr(pages, "apsw", SimpleNamespace(Connection=object, sqlitelibversion=lambda: "3.55.0"))
    else:
        monkeypatch.setattr(apsw, "sqlitelibversion", lambda: "3.51.3")
    with ReadonlyStore(path) as store:
        _assert_sql_fallback(pages, store, ["n700", "n1", "n999"])


def _requires_sql_fallback():
    # Independent of the product gate so a mistaken disablement still fails the direct-read tests.
    return (
        not hasattr(apsw.Connection, "reserve_bytes")
        or not hasattr(apsw, "SQLITE_CHECKPOINT_NOOP")
        or tuple(map(int, apsw.apswversion().split(".")[:2])) < (3, 53)
        or tuple(map(int, apsw.sqlitelibversion().split(".")[:2])) < (3, 53)
    )


def _learn_all(pages, conn):
    if _requires_sql_fallback():
        pytest.skip("Direct page assertions require reserve_bytes and read-only CHECKPOINT_NOOP")
    total = 0
    while added := pages.learn(conn.cursor(), 1):
        total += added
    return total


def test_a_search_reads_a_few_pages_per_vector_once_the_helper_was_idle(path, tmp_path, monkeypatch):
    """Fails without the list: sqlite-vec walks the block's chain, hundreds of pages to a vector."""
    monkeypatch.setenv("BRAINLAYER_READ_MMAP_BYTES", "0")
    monkeypatch.setenv("BRAINLAYER_READ_CACHE_KB", "100")
    wanted = [f"n{i}" for i in range(500, 2000, 50)]
    with ReadonlyStore(path) as store:
        from brainlayer.mcp import _shared

        monkeypatch.setattr(_shared, "_get_search_vector_store", lambda: store)
        helper = HybridSearchHelper(tmp_path / "h.sock", path)
        helper._next_learning = 0.0
        for _ in range(20):
            helper._idle_tick()
        conn, direct = store._read_cursor().get_connection(), []
        if module := sys.modules.get("brainlayer.vector_pages"):
            real = module._file_pages
            monkeypatch.setattr(module, "_file_pages", lambda c, p, n: direct.append(n) or real(c, p, n))
        conn.status(apsw.SQLITE_DBSTATUS_CACHE_MISS, True)
        rows = store._load_chunk_embedding_rows(wanted)
        reads = conn.status(apsw.SQLITE_DBSTATUS_CACHE_MISS)[0] + sum(direct)
        assert rows == [(name, conn.execute(BY_ID, (name,)).fetchone()[0]) for name in wanted]
    if _requires_sql_fallback():
        assert not direct
    else:
        assert reads < 10 * len(wanted)


def test_the_list_is_the_one_sqlite_reports(pages, pair):
    pair.drop([f"n{i}" for i in range(1024)])  # the first block goes, its pages are used again
    pair.add(2500)
    pair.checkpoint()
    _learn_all(pages, pair.reader)
    chains = {}
    for path, page in pair.referee.execute(
        "SELECT path, pageno FROM dbstat WHERE name='chunk_vectors_vector_chunks00' AND pagetype='overflow' ORDER BY path"
    ):
        chains.setdefault(path.split("+")[0], []).append(page)
    blocks = [row[0] for row in pair.referee.execute("SELECT chunk_id FROM chunk_vectors_chunks ORDER BY 1")]
    assert sorted(pages._pages.blocks) == blocks and 1 not in blocks
    assert [pages._pages.blocks[block][1][:-1].tolist() for block in blocks] == [chains[key] for key in sorted(chains)]


def test_a_vector_still_in_the_log_is_left_to_sqlite(pages, pair):
    _learn_all(pages, pair.reader)
    assert pages.read(pair.reader.cursor(), ["n700"]) == {"n700": pair.truth("n700")}
    pair.update(["n700"])
    assert pages.read(pair.reader.cursor(), ["n700", "n300"]) == {"n300": pair.truth("n300")}
    pair.checkpoint()
    assert pages.read(pair.reader.cursor(), ["n700"]) == {"n700": pair.truth("n700")}


def test_pages_logged_over_a_rolled_back_write_are_noticed(pages, pair):
    """The frames of a rollback are written over, under the same salt and at the same place."""
    _learn_all(pages, pair.reader)
    pair.update(["n100"])
    pair.writer.pragma("cache_size", 5)
    pair.writer.execute("BEGIN IMMEDIATE")
    for i in range(1100, 1200):
        pair.writer.execute(UPDATE, (pair.vector(), f"n{i}"))
    pages.read(pair.reader.cursor(), ["n700"])
    assert len(pages._pages.recent) > 50, "the unfinished write must have reached the log"
    pair.writer.execute("ROLLBACK")
    pair.update(["n700"])
    assert "n700" not in pages.read(pair.reader.cursor(), ["n700"])


@pytest.mark.parametrize("log_in_use", [False, True])
def test_a_write_and_checkpoint_during_the_read_do_not_show(pages, pair, monkeypatch, log_in_use):
    _learn_all(pages, pair.reader)
    if log_in_use:
        pair.update(["n5"])
    old, read_log = pair.truth("n700"), pages._read_log

    def then_somebody_writes(*args):
        read_log(*args)
        pair.update(["n700"])
        pair.checkpoint(apsw.SQLITE_CHECKPOINT_PASSIVE)
        pair.checkpoint(apsw.SQLITE_CHECKPOINT_TRUNCATE)

    monkeypatch.setattr(pages, "_read_log", then_somebody_writes)
    assert pages.read(pair.reader.cursor(), ["n700"]) == {"n700": old}
    monkeypatch.setattr(pages, "_read_log", read_log)
    assert pair.truth("n700") != old
    assert pages.read(pair.reader.cursor(), ["n700"]).get("n700", pair.truth("n700")) == pair.truth("n700")


def test_a_block_deleted_and_used_again_gives_the_new_vectors(pages, pair):
    _learn_all(pages, pair.reader)
    first = [f"n{i}" for i in range(1024)]
    assert pages.read(pair.reader.cursor(), first[500:510])
    pair.drop(first)
    with pair.writer:
        pair.writer.executemany(INSERT, [(name, pair.vector()) for name in first])
    pair.checkpoint()
    for _ in range(2):
        found = pages.read(pair.reader.cursor(), first)
        assert all(found[name] == pair.truth(name) for name in found)
        _learn_all(pages, pair.reader)
    assert len(found) > 900


@pytest.mark.parametrize("change", ["vacuum", "ids given again", "file replaced", "unknown layout"])
def test_the_list_is_dropped_when_it_may_no_longer_fit(pages, pair, change, tmp_path):
    _learn_all(pages, pair.reader)
    reader = pair.reader
    if change == "vacuum":
        pair.writer.execute("VACUUM")
    elif change == "ids given again":
        pair.writer.execute("UPDATE sqlite_sequence SET seq = 1 WHERE name = 'chunk_vectors_chunks'")
    elif change == "unknown layout":
        pages._pages = None
        pair.writer.execute("UPDATE sqlite_sequence SET seq = seq")
        other = tmp_path / "other.db"
        reader = _connect(other, apsw.SQLITE_OPEN_READWRITE | apsw.SQLITE_OPEN_CREATE)
        reader.pragma("journal_mode", "wal")
        reader.execute("CREATE VIRTUAL TABLE chunk_vectors USING vec0(chunk_id TEXT PRIMARY KEY, embedding FLOAT[8])")
        reader.close()
        reader = _connect(other, apsw.SQLITE_OPEN_READONLY)
        assert pages.learn(reader.cursor(), 1) == 0
    else:
        other = tmp_path / "copy.db"
        pair.checkpoint()
        shutil.copy(pair.path, other)
        reader = _connect(other, apsw.SQLITE_OPEN_READONLY)
    assert pages.read(reader.cursor(), ["n700"]) == {}
    assert pages._pages is None
    if reader is not pair.reader:
        reader.close()


@pytest.mark.parametrize("seed", range(4))
def test_random_writes_never_change_an_answer(pages, pair, seed):
    rnd, known = random.Random(seed), 0
    held = _connect(pair.path, apsw.SQLITE_OPEN_READONLY)  # now and then keeps an old view, so the log stays
    pin = None
    ops = {
        "add": lambda: pair.add(rnd.choice((1, 40, 1100))),
        "drop": lambda: pair.drop(rnd.sample(pair.names, rnd.choice((1, 60)))),
        "drop a block": lambda: pair.drop(pair.names[:1024]) if len(pair.names) > 2500 else None,
        "update": lambda: pair.update(rnd.sample(pair.names, rnd.choice((1, 30)))),
        "roll back": lambda: pair.roll_back(rnd.sample(pair.names, rnd.choice((5, 80)))),
        "checkpoint": lambda: pair.checkpoint(
            rnd.choice((apsw.SQLITE_CHECKPOINT_PASSIVE, apsw.SQLITE_CHECKPOINT_TRUNCATE))
        ),
        "learn": lambda: pages.learn(pair.reader.cursor(), 0.01),
    }
    _learn_all(pages, pair.reader)
    for _ in range(40):
        if pin is None and rnd.random() < 0.2:
            pin = held.cursor()
            pin.execute("SELECT * FROM sqlite_schema")
        elif pin is not None and rnd.random() < 0.5:
            pin.close()
            pin = None
        ops[rnd.choice([*ops, "learn", "checkpoint"])]()
        sample = [*rnd.sample(pair.names, 25), "never there"]
        found = pages.read(pair.reader.cursor(), sample)
        known += len(found)
        assert found == {name: pair.truth(name) for name in found}
    if pin is not None:
        pin.close()
    held.close()
    assert known > 200


class Log:
    """SQLite's write-ahead log in small, to stop a writer at any point between two reads of the scan.

    Frames are (page, commit flag, salt, serial). A write starts after the last published frame,
    may repeat its commit frame to fill a disk sector, may roll back or be killed after its commit
    frame but before that is published, and leaves its frames behind. The log starts again under a new salt only when no reader needs it.
    """

    def __init__(self, rnd):
        self.rnd, self.frames, self.salt, self.published = rnd, [], 1, 0
        self.at, self.serial, self.pinned, self.busy, self.version = None, 0, None, 0.0, 0
        self.copies, self.page = 0, 0

    def step(self):
        if self.at is None:
            if self.published > 6 and self.pinned in (None, 0) and self.rnd.random() < 0.3:
                self.salt, self.published, self.version = self.salt + 1, 0, self.version + 1
            self.at = self.published
        self.serial += 1
        if self.copies:
            self.copies, commit = self.copies - 1, True
        else:
            self.page, commit = self.rnd.randrange(1, 60), self.rnd.random() < 0.4
            self.copies = self.rnd.choice((0, 0, 1, 2)) if commit else 0
        self.frames[self.at : self.at + 1] = [(self.page, commit, self.salt, self.serial)]
        self.at += 1
        done = commit and not self.copies
        if done and self.rnd.random() < 0.8:
            self.published, self.version = self.at, self.version + 1
        if done or self.rnd.random() < 0.15:
            self.at, self.copies = None, 0

    in_transaction = False

    def wal_checkpoint(self, _schema, mode):
        assert mode == getattr(apsw, "SQLITE_CHECKPOINT_NOOP", -1)
        return self.published, 0

    def pragma(self, name):
        assert name == "data_version"
        return self.version

    def read(self, _schema, which, offset, amount):
        assert which == 1
        while self.rnd.random() < self.busy:
            self.step()
        if amount == 32:
            return bool(self.frames), bytes(8) + (4096).to_bytes(4, "big") + bytes(4) + self.salt.to_bytes(
                8, "big"
            ) + bytes(8)
        index = (offset - 32) // 4120
        if index >= len(self.frames):
            return False, bytes(24)
        page, commit, salt, serial = self.frames[index]
        parts = ((page, 4), (int(commit), 4), (salt, 8), (serial, 8))
        return True, b"".join(value.to_bytes(size, "big") for value, size in parts)


def test_no_page_of_the_log_is_missed_whatever_writers_do_meanwhile(pages, monkeypatch):
    monkeypatch.setattr(pages, "_NOOP", getattr(apsw, "SQLITE_CHECKPOINT_NOOP", -1))
    settled = 0
    for seed in range(4000):
        log = Log(random.Random(seed))
        known = pages._Pages(("", 0, 0), 0, 0)
        for _ in range(12):
            for _ in range(log.rnd.choice((0, 1, 3, 12))):
                log.step()
            log.busy = log.rnd.choice((0.0, 0.3))
            published = pages._published(log)
            # The reader's view, and its data_version, are those of the moment it begins.
            log.pinned, view = log.published, [frame[0] for frame in log.frames[: log.published]]
            pages._read_log(log, known, published)
            log.pinned, log.busy = None, 0.0
            missed = [page for page in view if not known.in_log(page)]
            assert not missed, (seed, missed)
            settled += known.settled
    assert settled > 10_000


def test_a_scan_that_breaks_off_is_not_trusted_by_the_other_connection(pages):
    log, known = Log(random.Random(0)), pages._Pages(("", 0, 0), 0, 0)
    log.frames, log.published = [(page, True, 1, page) for page in (1, 2, 3)], 3
    other, reads = Log(random.Random(0)), []
    other.frames = log.frames

    def breaks_off(*args):
        reads.append(args)
        if len(reads) == 3:
            raise OSError("disk")
        return Log.read(other, *args)

    other.read = breaks_off
    pages._read_log(log, known, (b"", 0))
    with pytest.raises(OSError):
        pages._read_log(other, known, (b"", 0))
    pages._read_log(log, known, (b"", 0))  # nothing was published since it looked
    assert all(known.in_log(page) for page in (1, 2, 3))


class BreaksOff(apsw.VFSFile):
    """A disk that fails right after a commit's last frame, before SQLite can publish it."""

    before = None

    def xSectorSize(self):
        return 4096

    def xDeviceCharacteristics(self):
        return 0  # so SQLite repeats that frame to fill a sector

    def xWrite(self, data, offset):
        super().xWrite(data, offset)
        if BreaksOff.before and len(data) == 24 and data[4:8].strip(b"\0"):
            BreaksOff.before()
            raise apsw.IOError("broken off")


class BreaksOffVFS(apsw.VFS):
    def __init__(self):
        super().__init__("breaks-off", "")

    def xOpen(self, name, flags):
        return BreaksOff("", name, flags)


def test_failed_commits_of_the_same_vectors_are_not_taken_for_published_ones(pages, pair):
    """Three writers fail, the first and the third with the same bytes. Then one succeeds in their place."""
    _learn_all(pages, pair.reader)
    pair.update(["n10"])
    old, rows = pair.truth("n700"), [(pair.vector(), f"n{i}") for i in range(100, 145)]
    broken = BreaksOffVFS()  # noqa: F841 - it exists as long as this name does
    for count, reader in ((20, pair.reader), (45, None), (20, pair.referee)):
        writer = _connect(pair.path, apsw.SQLITE_OPEN_READWRITE, vfs="breaks-off")
        writer.pragma("synchronous", "FULL")
        writer.pragma("wal_autocheckpoint", 0)
        BreaksOff.before = lambda reader=reader: reader and pages.read(reader.cursor(), ["n700"])
        with pytest.raises(apsw.IOError), writer:
            writer.executemany(UPDATE, rows[:count])
        BreaksOff.before = None
        writer.close()
    pair.update(["n700"])
    assert pair.truth("n700") != old
    assert pages.read(pair.reader.cursor(), ["n700", "n300"]) == {"n300": pair.truth("n300")}


def test_only_sqlite_vec_writes_the_blocks():
    """The page list relies on it: a block row deleted and made again under its old id would go unnoticed.

    Finds statements that name the table. It cannot see one whose table name is wholly in a variable.
    """
    write = re.compile(
        r"(INSERT( OR \w+)? INTO|REPLACE INTO|UPDATE( OR \w+)?|DELETE FROM)[ \"\[]*[\w.{}\"\[]*_vector_chunks00"
        r"|blob_open ?\([^)]*_vector_chunks00",
        re.IGNORECASE,
    )

    def writes(text):
        return bool(write.search(re.sub(r"\s+", " ", text)))

    for example in (
        'f"DELETE FROM main.{table}_vector_chunks00 WHERE rowid=1"',
        "DELETE FROM     chunk_vectors_vector_chunks00",
        "INSERT OR REPLACE INTO chunk_vectors_vector_chunks00(rowid) VALUES(1)",
        'conn.blob_open("main", "chunk_vectors_vector_chunks00", "vectors", 1, True)',
    ):
        assert writes(example), example
    assert not writes("SELECT vectors FROM chunk_vectors_vector_chunks00 WHERE rowid = ?")
    root = Path(__file__).resolve().parents[1]
    code = [
        path
        for folder in ("src", "scripts", "hooks", "brain-bar/Sources")
        for path in (root / folder).rglob("*")
        if path.suffix in {".py", ".sh", ".sql", ".swift"}
    ]
    assert len(code) > 200
    assert [str(path) for path in code if writes(path.read_text(errors="replace"))] == []


def test_nothing_is_learned_while_a_search_waits(pages, tmp_path, monkeypatch):
    from brainlayer.mcp import _shared

    looks = []
    monkeypatch.setattr(_shared, "_get_search_vector_store", lambda: looks.append(1) or pytest.fail("a search waits"))
    helper = HybridSearchHelper(tmp_path / "h.sock", tmp_path / "none.db")
    helper._next_learning = 0.0
    monkeypatch.chdir(tmp_path)  # the whole path is too long for a socket's name
    with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as client:
        server.bind("h.sock")
        server.listen(1)
        client.connect("h.sock")
        helper._server = server
        helper._learn_vector_pages()
    assert looks == [] and helper._next_learning == 0.0


class CountingReader(apsw.Connection):
    frames = 0

    def read(self, schema, which, offset, amount):
        if which and amount == 24:
            self.frames += 1
        return super().read(schema, which, offset, amount)


@pytest.mark.parametrize("change", ["none", "write", "restart", "rollback"])
def test_long_log_resumes_at_idle_without_repeating_the_scan(pages, pair, monkeypatch, change):
    reader = CountingReader(str(pair.path), flags=apsw.SQLITE_OPEN_READONLY)
    reader.enable_load_extension(True)
    reader.load_extension(sqlite_vec.loadable_path())
    reader.enable_load_extension(False)
    _learn_all(pages, reader)
    monkeypatch.setattr(pages, "_MAX_FRAMES", 8)
    pair.update(pair.names[10:50])
    reader.frames = 0
    wanted = ["n20", "n700", "n900"]
    assert pages.read(reader.cursor(), wanted) == {}
    assert pages.read(reader.cursor(), wanted) == {}
    assert reader.frames == 0  # published count alone rules out finishing on this search
    assert pages.learn_idle(reader.cursor(), 1) == (0, True)
    assert pages._pages.settled == 8
    if change == "restart":
        pair.checkpoint()
        pair.update(["n700"])
    elif change == "write":
        pair.update(["n700"])
    elif change == "rollback":
        pair.roll_back(pair.names[80:85])
    reader.frames = 0
    found = pages.read(reader.cursor(), wanted)
    assert reader.frames < 8
    assert found == {key: pair.truth(key) for key in found}
    for _ in range(20):
        pages.learn(reader.cursor(), 1)
        found = pages.read(reader.cursor(), wanted)
        assert found == {key: pair.truth(key) for key in found}
        if "n900" in found:
            break
    assert "n900" in found
    reader.close()


def test_huge_unpublished_tail_costs_one_probe_until_publication(pages, pair, monkeypatch):
    _learn_all(pages, pair.reader)
    monkeypatch.setattr(pages, "_MAX_FRAMES", 8)
    pair.update(["n20"])
    pair.writer.pragma("cache_size", 5)
    pair.writer.execute("BEGIN IMMEDIATE")
    pair.writer.executemany(UPDATE, [(pair.vector(), name) for name in pair.names[100:200]])
    reader = CountingReader(str(pair.path), flags=apsw.SQLITE_OPEN_READONLY)
    reader.pragma("schema_version")
    assert pages.read(reader.cursor(), ["n700"]) == {}
    assert reader.frames == 9
    reader.frames = 0
    assert pages.read(reader.cursor(), ["n700"]) == {}
    assert pages.learn_idle(reader.cursor(), 1) == (0, False)
    assert reader.frames == 1
    assert not pages._pages.recent
    pair.writer.execute("ROLLBACK")
    pair.update(["n700"])
    assert pages.read(reader.cursor(), ["n700"]) == {}
    pair.checkpoint()
    pages.learn(reader.cursor(), 1)
    assert pages.read(reader.cursor(), ["n700"]) == {"n700": pair.truth("n700")}
    reader.close()


@pytest.mark.parametrize("all_logged", [True, False])
def test_helper_tries_each_block_once_per_pass(pages, pair, monkeypatch, tmp_path, all_logged):
    from brainlayer import brainbar_hybrid_helper
    from brainlayer.mcp import _shared

    if _requires_sql_fallback():
        pytest.skip("Needs direct reads")
    pair.update(["n2700", "n1700", "n700"] if all_logged else ["n2700"])
    monkeypatch.setattr(brainbar_hybrid_helper, "_LEARNING_SECONDS", 0)
    helper = HybridSearchHelper(tmp_path / "h.sock", pair.path)
    helper._next_learning = 0
    with ReadonlyStore(pair.path) as store:
        monkeypatch.setattr(_shared, "_get_search_vector_store", lambda: store)
        helper._learn_vector_pages()
        assert not pages._pages.blocks
        with monkeypatch.context() as patch:
            patch.setattr(pages, "_published", lambda conn: pytest.fail("empty list scanned the log"))
            assert pages.read(pair.reader.cursor(), ["n700"]) == {}
        assert helper._next_learning == 0
        helper._learn_vector_pages()
        assert helper._next_learning == 0
        helper._learn_vector_pages()
        assert helper._next_learning > 0
        assert set(pages._pages.blocks) == (set() if all_logged else {1, 2})


def test_lasting_refusals_warn_once_per_reason(pages, pair, monkeypatch, caplog):
    if _requires_sql_fallback():
        pytest.skip("Needs direct reads")
    monkeypatch.setattr(pages, "_refusals", set())
    for attr, value in [("_SUPPORTED", set()), ("_PAGE", 512), ("_SCHEMA", "")]:
        with monkeypatch.context() as patch:
            patch.setattr(pages, attr, value)
            for _ in range(2):
                assert pages.learn(pair.reader.cursor(), 1) == 0
    assert [record.getMessage() for record in caplog.records if record.name == pages.__name__] == [
        f"Vector page learning unavailable ({reason}). Using SQLite for exact vectors."
        for reason in ("version", "page_size", "layout")
    ]


def test_random_cuts_remember_only_published_pages(pages, monkeypatch):
    monkeypatch.setattr(pages, "_MAX_FRAMES", 3)
    monkeypatch.setattr(pages, "_NOOP", getattr(apsw, "SQLITE_CHECKPOINT_NOOP", -1))
    cuts = complete = 0
    for seed in range(200):
        log = Log(random.Random(seed))
        known = pages._Pages(("", 0, 0), 0, 0)
        for _ in range(30):
            for _ in range(log.rnd.randrange(10)):
                log.step()
            log.busy = 0.3
            published = pages._published(log)
            log.pinned = log.published
            view = {frame[0] for frame in log.frames[: log.published]}
            try:
                pages._read_log(log, known, published)
            except pages._ScanCut:
                cuts += 1
                assert not known.versions and not known.recent
            else:
                complete += 1
                assert all(known.in_log(page) for page in view)
            log.pinned = None
            log.busy = 0
    assert cuts and complete
