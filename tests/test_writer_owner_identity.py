"""A living owner stays the owner when its reader runs in another time zone or language."""

import json
import os
import subprocess
import sys
import textwrap
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

ZONES = [("Pacific/Kiritimati", "C"), ("Asia/Tokyo", "ja_JP.UTF-8")]
mac_only = pytest.mark.skipif(sys.platform != "darwin", reason="/proc start times know no zone or language")

CLAIM = """
    import sys
    from pathlib import Path
    from brainlayer.vector_store import VectorStore
    store = VectorStore.__new__(VectorStore)
    store._initialize_instance_state(Path(sys.argv[1]), readonly=False, create_parent=False)
    store._acquire_writer_pidfile()
    print("held", flush=True)
    sys.stdin.readline()
    store._release_writer_pidfile()
"""
HOLD = """
    import json, sys
    from brainlayer import maintenance
    print(json.dumps(maintenance._hold_owner_identity()), flush=True)
    sys.stdin.readline()
"""


@contextmanager
def program(source, *args, zone="UTC", language="C"):
    """A real second program under its own zone and language; yields it with its first line."""
    env = {**os.environ, "TZ": zone, "LC_ALL": language, "PYTHONUTF8": "1"}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    command = [sys.executable, "-c", textwrap.dedent(source), *map(str, args)]
    child = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        yield child, child.stdout.readline().strip()
    finally:
        child.communicate("\n", timeout=30)


@pytest.fixture
def store(isolate_brainlayer_runtime_paths, monkeypatch, tmp_path):
    from brainlayer.vector_store import VectorStore

    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(tmp_path / "claims"))
    claimant = VectorStore.__new__(VectorStore)
    claimant._initialize_instance_state(tmp_path / "trial.db", readonly=False, create_parent=False)
    yield claimant
    claimant._release_writer_pidfile()


@pytest.mark.parametrize("zone,language", ZONES)
def test_owner_in_another_zone_or_language_is_alive(store, zone, language):
    path = store._writer_pidfile_path()
    with program(CLAIM, store.db_path, zone=zone, language=language) as (child, said):
        assert said == "held"
        record = path.read_bytes()
        with pytest.raises(RuntimeError, match=f"another writer is using .*pid {child.pid}"):
            store._acquire_writer_pidfile()
        assert path.read_bytes() == record


@mac_only
def test_claim_keeps_the_old_lines_and_adds_the_kernels(store):
    with program(CLAIM, store.db_path) as (child, said):
        assert said == "held"
        lines = store._writer_pidfile_path().read_text().splitlines()
    # Lines 1 to 3 are what 1.6.48 and 1.6.49 write and read.
    assert lines[0] == str(child.pid)
    assert lines[1].startswith("start_time=") and lines[2] == f"db_path={store.db_path.resolve()}"
    seconds = int(lines[3].removeprefix("kernel_start=kernel:").partition(":")[0])
    shown = time.strptime(lines[1].removeprefix("start_time="), "%a %b %d %H:%M:%S %Y")
    assert time.gmtime(seconds)[:6] == shown[:6]


def test_old_claim_shape_is_read_as_before(store):
    path = store._writer_pidfile_path()
    path.parent.mkdir()
    with program("print('up', flush=True); input()") as (child, said):
        assert said == "up"
        start = store._pid_start_time(child.pid)
        path.write_text(f"{child.pid}\nstart_time={start}\ndb_path={store.db_path.resolve()}\n")
        with pytest.raises(RuntimeError, match=f"another writer is using .*pid {child.pid}"):
            store._acquire_writer_pidfile()


@pytest.mark.parametrize(
    "line", ["start_time=Thu Jan 1 00:00:01 2026", pytest.param("kernel_start=kernel:1:1", marks=mac_only)]
)
def test_reused_pid_is_dead_by_either_line(store, line):
    path = store._writer_pidfile_path()
    path.parent.mkdir()
    with program("print('up', flush=True); input()") as (child, said):
        assert said == "up"
        path.write_text(f"{child.pid}\n{line}\n")
        store._acquire_writer_pidfile()
        assert store._read_writer_pidfile(path) == os.getpid()


@mac_only
def test_long_store_path_does_not_cut_the_kernel_line(store, tmp_path):
    deep = tmp_path
    while len(str(deep)) < 520:
        deep = deep / ("d" * 100)
    deep.mkdir(parents=True)
    store.db_path = deep / "trial.db"
    with program(CLAIM, store.db_path, zone="Pacific/Kiritimati") as (child, said):
        assert said == "held"
        with pytest.raises(RuntimeError, match=f"another writer is using .*pid {child.pid}"):
            store._acquire_writer_pidfile()


@pytest.mark.parametrize("reused", [False, pytest.param(True, marks=mac_only)])
def test_watchdog_hold_owner_is_known_in_another_zone(tmp_path, reused):
    """The hold's owner runs in one zone; maintenance and the installer both read it in ours."""
    from brainlayer import maintenance
    from tests.test_fleet_watchdog import InstallerHarness

    harness = InstallerHarness(tmp_path)
    assert harness.run("fleet-watchdog").process.returncode == 0
    marker = harness.home / ".local/share/brainlayer/fleet-watchdog-hold.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    with program(HOLD, zone="Pacific/Kiritimati", language="ja_JP.UTF-8") as (child, said):
        record = json.loads(said)
        assert record["pid"] == child.pid and record["pid_start_time"]
        if reused:
            record["pid_kernel_start"] = "kernel:1:1"
        marker.write_text(json.dumps(record))
        assert maintenance._watchdog_hold_owner_alive(marker) is not reused
        result = harness.run("fleet-watchdog-resume")
    assert result.process.returncode and not result.commands
    assert ("brainlayer health-check --heal" if reused else "wait for it to finish") in result.process.stderr


def test_missing_process_library_leaves_the_ps_line(monkeypatch):
    from brainlayer import process_start

    def missing(name):
        raise OSError(name)

    monkeypatch.setattr(process_start.sys, "platform", "darwin")
    monkeypatch.setattr(process_start.ctypes, "CDLL", missing)
    assert process_start.kernel_start_time(1) is None
