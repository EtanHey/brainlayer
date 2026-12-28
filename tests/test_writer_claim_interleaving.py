"""Exercise the writer start lock without opening any database connections."""

import fcntl
import multiprocessing
import os
from contextlib import ExitStack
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
