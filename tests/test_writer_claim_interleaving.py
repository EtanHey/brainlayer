"""Exercise the writer start lock without opening any database connections."""

import fcntl
import linecache
import multiprocessing
import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture
def synthetic_account(isolate_brainlayer_runtime_paths, monkeypatch, tmp_path):
    from brainlayer import chunk_origin_wipe

    monkeypatch.setattr(chunk_origin_wipe, "account_home", lambda: tmp_path / "account")
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(tmp_path / "claims"))
    from brainlayer import vector_store

    assert (
        Path(vector_store.__file__).resolve() == Path(__file__).resolve().parents[1] / "src/brainlayer/vector_store.py"
    )
    # Omit optional start metadata so the children don't query the process table.
    monkeypatch.setattr(vector_store.VectorStore, "_pid_start_time", staticmethod(lambda pid: None))
    return vector_store


def receive(pipe):
    if not pipe.poll(3):
        raise TimeoutError("writer handshake stalled")
    return pipe.recv()


def writer(module, database, pipe, pause):
    store = module.VectorStore.__new__(module.VectorStore)
    store._initialize_instance_state(database, readonly=False, create_parent=False)
    path = store._writer_pidfile_path()
    assert path.parent == (database.parent / "claims").resolve()
    real_open, real_flock = os.open, fcntl.flock
    locks = []

    def create(name, flags, *args, **kwargs):
        nonlocal pause
        fd = real_open(name, flags, *args, **kwargs)
        if pause and name == path and flags & os.O_EXCL and flags & os.O_CREAT:
            pause = False
            info = os.fstat(fd)
            assert os.path.samestat(info, path.stat()) and info.st_size == 0
            pipe.send(("created", fd, info.st_ino))
            command, other_pid = receive(pipe)
            assert command == "resume"
            # The parent holds B at a barrier until A exits. Avoid probing system PIDs.
            store._pid_is_alive = lambda pid: pid == other_pid
        return fd

    def lock(fd, operation):
        real_flock(fd, operation)
        info = os.fstat(fd)
        locks.append((fd, info.st_ino, info.st_nlink, operation))

    try:
        with patch.object(os, "open", create), patch.object(fcntl, "flock", lock):
            try:
                store._acquire_writer_pidfile()
            except module.WriterInUseError:
                assert not store._writer_pidfile_acquired
            else:
                assert store._writer_pidfile_acquired
                assert store._PIDFILE_REF_PIDS[path] == os.getpid()
        pipe.send(("result", store._writer_pidfile_acquired, locks))
        assert receive(pipe) == "release"
    finally:
        store._release_writer_pidfile()


def stop(child, pipe):
    try:
        if child.is_alive():
            pipe.send("release")
    except BrokenPipeError:
        pass
    finally:
        pipe.close()
        child.join(1)
        if child.is_alive():
            child.kill()
            child.join()
        assert child.exitcode == 0


def test_only_one_writer_claim(synthetic_account, tmp_path):
    # Fork inherits the isolated runtime and synthetic account in both children.
    ctx = multiprocessing.get_context("fork")
    database = tmp_path / "invented.db"
    database.touch()
    probe = synthetic_account.VectorStore.__new__(synthetic_account.VectorStore)
    probe.db_path = database
    path = probe._writer_pidfile_path()

    with ExitStack() as stack:

        def start(pause):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=writer, args=(synthetic_account, database, child, pause))
            process.start()
            child.close()
            stack.callback(stop, process, parent)
            return process, parent

        a, first = start(True)
        event, fd, inode = receive(first)
        assert event == "created"
        b, second = start(False)
        event, claimed_b, locks_b = receive(second)
        assert event == "result"
        replacement = path.stat()
        assert claimed_b and replacement.st_ino != inode
        assert probe._read_writer_pidfile(path) == b.pid
        first.send(("resume", b.pid))
        event, claimed_a, locks_a = receive(first)
        assert event == "result"
        assert a.is_alive() and b.is_alive()
        owner = probe._read_writer_pidfile(path)
        linked = path.stat().st_ino
        assert owner == b.pid and os.path.samestat(replacement, path.stat())
        first.send("release")
        a.join(2)
        assert a.exitcode == 0 and b.is_alive()
        assert os.path.samestat(replacement, path.stat())
        assert probe._read_writer_pidfile(path) == b.pid
        detail = (
            f"A created fd={fd} inode={inode}, B locks={locks_b}, A locks={locks_a}, "
            f"linked inode={linked} owner={'B' if owner == b.pid else 'A'}"
        )
    assert not (claimed_a and claimed_b), f"both writers claimed while overlapping: {detail}"


@pytest.fixture
def claimant(synthetic_account, tmp_path):
    store = synthetic_account.VectorStore.__new__(synthetic_account.VectorStore)
    store._initialize_instance_state(tmp_path / "trial.db", readonly=False, create_parent=False)
    try:
        yield store
    finally:
        store._release_writer_pidfile()


def assert_unclaimed(store):
    path = store._writer_pidfile_path()
    assert not store._writer_pidfile_acquired
    assert path not in store._PIDFILE_REFS
    assert path not in store._PIDFILE_REF_PIDS


@pytest.mark.parametrize("loss", ["gone", "replaced", "exists"])
def test_exhausted_claim(synthetic_account, claimant, loss):
    path = claimant._writer_pidfile_path()
    real_open = os.open
    attempts = []

    def contend(name, flags, *args, **kwargs):
        if name != path or not flags & os.O_EXCL:
            return real_open(name, flags, *args, **kwargs)
        attempts.append(len(attempts))
        if loss == "exists":
            path.touch()
        if loss == "replaced" and len(attempts) > 1:
            assert path.read_bytes() == b""
            path.unlink()
        fd = real_open(name, flags, *args, **kwargs)
        path.unlink()
        if loss == "replaced":
            path.touch()
        return fd

    with patch.object(os, "open", contend), pytest.raises(synthetic_account.WriterInUseError):
        claimant._acquire_writer_pidfile()
    assert len(attempts) == 4
    assert_unclaimed(claimant)
    if loss == "replaced":
        assert path.read_bytes() == b""


def test_interrupt_before_payload_write(claimant):
    path = claimant._writer_pidfile_path()
    with (
        patch.object(claimant, "_writer_pidfile_payload", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        claimant._acquire_writer_pidfile()
    assert_unclaimed(claimant)
    assert path.read_bytes() == b""
    claimant._acquire_writer_pidfile()
    assert claimant._read_writer_pidfile(path) == os.getpid()
    claimant._release_writer_pidfile()
    assert not path.exists()


def test_sibling_release_preserves_first_claim(claimant, monkeypatch):
    path = claimant._writer_pidfile_path()
    sibling = type(claimant).__new__(type(claimant))
    sibling._initialize_instance_state(claimant.db_path, readonly=False, create_parent=False)
    monkeypatch.setattr(sibling, "_pid_is_alive", lambda pid: pid == os.getpid())
    claimant._acquire_writer_pidfile()
    original = path.stat()
    try:
        sibling._acquire_writer_pidfile()
        assert claimant._PIDFILE_REFS[path] == 2
    finally:
        sibling._release_writer_pidfile()
    assert claimant._PIDFILE_REFS[path] == 1
    assert os.path.samestat(original, path.stat())
    assert claimant._read_writer_pidfile(path) == os.getpid()


# The code scan and the session finish write with sqlite3, without a VectorStore, under the same claim.

DEAD_PID = 99_999_999  # above every pid the system hands out


def scan_claim(database):
    from brainlayer.pipeline.code_intelligence import _code_intelligence_writer_lock

    return _code_intelligence_writer_lock(database, dry_run=False)


@contextmanager
def store_claim(module, database):
    store = module.VectorStore.__new__(module.VectorStore)
    store._initialize_instance_state(database, readonly=False, create_parent=False)
    store._acquire_writer_pidfile()
    try:
        yield
    finally:
        store._release_writer_pidfile()


def take(module, database, kind):
    return scan_claim(database) if kind == "scan" else store_claim(module, database)


def held_claim(module, database, path, pipe, kind, boundary):
    """Claim once, stopping at `boundary` until the parent has run the other writer."""
    real_open, real_kill = os.open, os.kill

    def wait_here():
        nonlocal boundary
        boundary = None
        pipe.send("paused")
        assert receive(pipe) == "resume"

    def create(name, flags, *args, **kwargs):
        fd = real_open(name, flags, *args, **kwargs)
        if boundary == "created" and name == path and flags & os.O_EXCL:
            wait_here()
        return fd

    def probe(pid, signal):
        if boundary == "stale" and pid == DEAD_PID:
            wait_here()
        real_kill(pid, signal)

    with patch.object(os, "open", create), patch.object(os, "kill", probe):
        try:
            with take(module, database, kind):
                pipe.send(True)
                assert receive(pipe) == "release"
        except RuntimeError as error:
            assert "writer" in str(error)
            pipe.send(False)
            assert receive(pipe) == "release"


@pytest.fixture
def claim_file(synthetic_account, tmp_path):
    database = tmp_path / "invented.db"
    database.touch()
    probe = synthetic_account.VectorStore.__new__(synthetic_account.VectorStore)
    probe.db_path = database
    path = probe._writer_pidfile_path()
    path.parent.mkdir()
    return database, path


@pytest.mark.parametrize("boundary", ["created", "stale"])
@pytest.mark.parametrize("first,second", [("scan", "store"), ("scan", "scan"), ("store", "scan")])
def test_scan_and_store_never_both_claim(synthetic_account, claim_file, boundary, first, second):
    ctx = multiprocessing.get_context("fork")
    database, path = claim_file
    if boundary == "stale":
        path.write_text(f"{DEAD_PID}\n")
    with ExitStack() as stack:

        def start(kind, stop_at):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=held_claim, args=(synthetic_account, database, path, child, kind, stop_at))
            process.start()
            child.close()
            stack.callback(stop, process, parent)
            return process, parent

        a, pipe_a = start(first, boundary)
        assert receive(pipe_a) == "paused"
        b, pipe_b = start(second, None)
        claimed_b = receive(pipe_b)
        pipe_a.send("resume")
        claimed_a = receive(pipe_a)
        assert claimed_a + claimed_b == 1, f"{first} claimed={claimed_a}, {second} claimed={claimed_b}"
        assert int(path.read_text().splitlines()[0]) == (a.pid if claimed_a else b.pid)
    assert not path.exists()


def race(module, database, path, kind, side, barrier, owned):
    for turn in range(len(owned) // 2):
        if side == 0:
            # What an ended or interrupted writer can leave behind.
            leftover = [None, "", f"{DEAD_PID}\n"][turn % 3]
            if leftover is not None:
                path.write_text(leftover)
        barrier.wait(10)
        try:
            with take(module, database, kind):
                owned[2 * turn + side] = 1
                barrier.wait(10)  # hold it until the other one has its answer
        except RuntimeError:
            barrier.wait(10)
        barrier.wait(10)


@pytest.mark.parametrize("kinds", [("store", "scan"), ("scan", "scan")])
def test_processes_starting_together_never_share_the_store(synthetic_account, claim_file, kinds):
    ctx = multiprocessing.get_context("fork")
    database, path = claim_file
    turns = 150
    barrier, owned = ctx.Barrier(2), ctx.Array("b", 2 * turns)
    children = [
        ctx.Process(target=race, args=(synthetic_account, database, path, kind, side, barrier, owned))
        for side, kind in enumerate(kinds)
    ]
    for child in children:
        child.start()
    for child in children:
        child.join(60)
        if child.is_alive():
            child.kill()
            child.join()
    assert [child.exitcode for child in children] == [0, 0]
    owners = [owned[2 * turn] + owned[2 * turn + 1] for turn in range(turns)]
    assert owners.count(2) == 0, f"two owners in {owners.count(2)} of {turns} starts"
    assert owners.count(1) > turns / 2


def test_scan_shares_its_claim_with_a_store_opened_inside(claimant):
    path = claimant._writer_pidfile_path()
    with scan_claim(claimant.db_path):
        ours = path.stat()
        claimant._acquire_writer_pidfile()
        claimant._release_writer_pidfile()
        assert os.path.samestat(ours, path.stat())
        with pytest.raises(RuntimeError, match="another writer is using"):
            with scan_claim(claimant.db_path):
                pass
        assert os.path.samestat(ours, path.stat())
    assert not path.exists()
    assert_unclaimed(claimant)


def test_scan_refuses_while_this_process_has_the_store_open(claimant):
    # sqlite3 and APSW do not see each other's locks in one process.
    claimant._acquire_writer_pidfile()
    path = claimant._writer_pidfile_path()
    with pytest.raises(RuntimeError, match=f"another writer is using .*pid {os.getpid()}"):
        with scan_claim(claimant.db_path):
            pass
    assert claimant._PIDFILE_REFS[path] == 1
    assert claimant._read_writer_pidfile(path) == os.getpid()


def test_scan_claim_opens_no_database(claimant, monkeypatch):
    import sqlite3

    import apsw

    def refuse(*args, **kwargs):
        raise AssertionError("the claim opened a database")

    monkeypatch.setattr(sqlite3, "connect", refuse)
    monkeypatch.setattr(apsw, "Connection", refuse)
    with scan_claim(claimant.db_path):
        assert claimant._writer_pidfile_path().exists()
    assert not claimant.db_path.exists()


@pytest.mark.parametrize("extra", ["", "start_time=then\n", "start_time=then\ndb_path={database}\n"])
def test_scan_understands_claims_of_1_6_48(synthetic_account, claim_file, monkeypatch, extra):
    database, path = claim_file
    alive = os.getppid()
    monkeypatch.setattr(synthetic_account.VectorStore, "_pid_start_time", staticmethod(lambda pid: "then"))
    record = f"{alive}\n{extra.format(database=database.resolve())}"
    path.write_text(record)
    with pytest.raises(RuntimeError, match=f"another writer is using .*pid {alive}"):
        with scan_claim(database):
            pass
    assert path.read_text() == record

    path.write_text(record.replace(str(alive), str(DEAD_PID), 1))
    with scan_claim(database):
        # Line 1 the pid, then key=value lines: both 1.6.48 readers skip a key they do not know.
        assert path.read_text().splitlines()[:2] == [str(os.getpid()), "start_time=then"]
    assert not path.exists()


def test_interrupt_anywhere_leaves_no_claim(synthetic_account, claimant):
    """Ctrl-C at every single point where Python looks for one: a function's start, a C call's end."""
    path = claimant._writer_pidfile_path()
    source = synthetic_account.__file__
    step = 0
    while True:
        step += 1
        assert step < 1000
        seen = 0
        where = ""

        def interrupt(frame, event, arg):
            nonlocal seen, where
            if frame.f_code.co_filename != source or event not in ("call", "c_return"):
                return
            seen += 1
            if seen == step:
                sys.setprofile(None)
                where = f"{frame.f_code.co_name}:{frame.f_lineno} {event} {getattr(arg, '__name__', '')}"
                raise KeyboardInterrupt

        previous = sys.getprofile()
        try:
            sys.setprofile(interrupt)
            with scan_claim(claimant.db_path):
                pass
        except KeyboardInterrupt:
            pass
        finally:
            sys.setprofile(previous)
        if not where:
            break
        # An empty file names nobody; the next writer clears it.
        assert not path.exists() or path.read_bytes() == b"", where
        assert path not in claimant._PIDFILE_REFS, where
        with scan_claim(claimant.db_path):
            assert claimant._read_writer_pidfile(path) == os.getpid()
        assert not path.exists(), where
    assert step > 50


def test_interrupted_refusal_keeps_the_owners_claim(claim_file):
    database, path = claim_file
    path.write_text(f"{os.getppid()}\n")
    ours = path.stat()
    with patch.object(os, "kill", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
        with scan_claim(database):
            pass
    assert os.path.samestat(ours, path.stat())
    assert path.read_text() == f"{os.getppid()}\n"


RELEASE = {"_release_writer_pidfile", "_drop_pidfile_claim", "_settle_pidfile_claim", "_unlink_owned_writer_pidfile"}


@pytest.mark.parametrize("points", ["signal", "line"])
@pytest.mark.parametrize("kind", ["store", "scan"])
def test_interrupted_release_keeps_a_siblings_claim(synthetic_account, claimant, points, kind):
    """A repeated release gives one claim back once, wherever the first try stopped.

    `signal` stops where Python looks for Ctrl-C, `line` before every line of the release.
    """
    path = claimant._writer_pidfile_path()
    source = synthetic_account.__file__
    step = 0
    while True:
        step += 1
        assert step < 1000
        seen = 0
        where = ""

        def stop(frame, what):
            nonlocal seen, where
            seen += 1
            if seen == step:
                sys.setprofile(None)
                sys.settrace(None)
                where = f"{frame.f_code.co_name}:{frame.f_lineno} {what}"
                raise KeyboardInterrupt

        def profiler(frame, event, arg):
            if frame.f_code.co_filename == source and event in ("call", "c_return"):
                stop(frame, event)

        def tracer(frame, event, arg):
            if frame.f_code.co_filename != source or frame.f_code.co_name not in RELEASE:
                return None
            # Leaving a `with` and the bare `try:` run nothing, and Python would skip the lock's release there.
            # No signal lands on them.
            if event == "line" and not linecache.getline(source, frame.f_lineno).lstrip().startswith(("with ", "try:")):
                stop(frame, event)
            return tracer

        other = type(claimant).__new__(type(claimant))
        other._initialize_instance_state(claimant.db_path, readonly=False, create_parent=False)
        scan = scan_claim(claimant.db_path) if kind == "scan" else None
        if scan is not None:
            scan.__enter__()
        claimant._acquire_writer_pidfile()
        ours = path.stat()
        previous = sys.getprofile(), sys.gettrace()
        try:
            if points == "signal":
                sys.setprofile(profiler)
            else:
                sys.settrace(tracer)
            if scan is not None:
                scan.__exit__(None, None, None)
            else:
                other._acquire_writer_pidfile()
                other._release_writer_pidfile()
        except KeyboardInterrupt:
            assert not claimant._PIDFILE_REFS_LOCK.locked(), where
            other._release_writer_pidfile()  # as _guard_open and the exit list do
        finally:
            sys.setprofile(previous[0])
            sys.settrace(previous[1])
        assert path.exists() and os.path.samestat(ours, path.stat()), where
        assert claimant._PIDFILE_REFS[path] == 1, where
        claimant._release_writer_pidfile()
        assert not path.exists(), where
        if not where:
            break
    assert step > 10
