"""Force overlap through normal runners; no timing-based race assertions."""

from __future__ import annotations

import hashlib
import os
import selectors
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from tests.test_full_suite_receipt import ROOT, calls, git, receipts, run
from tests.test_full_suite_receipt import lane as lane  # explicit fixture re-export for pytest collection


def commit(repo: Path) -> None:
    git(repo, "add", ".")
    git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.test",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-qm",
        "proof fixture",
    )


class Runners:
    def __init__(self, lane):
        self.repo, self.env = lane
        self.processes = []
        self.output = []
        self.threads = []
        self.fds = []
        self.closed = False
        for name in ("events", "release"):
            path = self.repo.parent / name
            os.mkfifo(path)
            self.fds.append(os.open(path, os.O_RDWR | os.O_NONBLOCK))
            self.env["SUITE_" + name.upper()] = str(path)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.fds[0], selectors.EVENT_READ)

    def start(self, root=None, **changes):
        child = subprocess.Popen(
            ["bash", str((root or self.repo) / "scripts/run_tests.sh")],
            env={**self.env, **changes},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        index = len(self.processes)
        self.processes.append(child)
        self.output.append([])

        def read():
            for line in child.stdout:
                self.output[index].append(line)
                if "WAIT: equivalent full-suite producer" in line:
                    os.write(self.fds[0], b"wait\n")

        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        self.threads.append(thread)
        return child

    def unit(self):
        assert self.selector.select(timeout=15), "unit did not reach rendezvous: " + str(self.output)
        assert os.read(self.fds[0], 5) == b"unit\n"

    def overlap(self):
        # Old code reaches a second unit; coordinated code positively reports
        # its blocked lock attempt. Wait for either event, without releasing the producer.
        assert self.selector.select(timeout=15), self.output
        event = os.read(self.fds[0], 5)
        assert event in (b"unit\n", b"wait\n"), (event, self.output)
        return event.strip().decode()

    def release(self, count=1):
        os.write(self.fds[1], b"x" * count)

    def finish(self):
        codes = [child.wait(timeout=20) for child in self.processes]
        for thread in self.threads[: len(self.processes)]:
            thread.join(timeout=2)
        return codes

    def close(self):
        if self.closed:
            return
        self.closed = True
        for child in self.processes:
            # Reap descendants from this test only, including an orphaned unit
            # after the intentional producer-death case.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=5)
        for thread in self.threads:
            thread.join(timeout=2)
        self.selector.close()
        for fd in self.fds:
            os.close(fd)


@pytest.fixture
def runners(lane):
    group = Runners(lane)
    try:
        yield group
    finally:
        group.close()


def test_overlapping_equivalent_callers_execute_full_pytest_once(lane, runners):
    runners.start()
    runners.unit()
    runners.start()
    event = runners.overlap()
    runners.release(2 if event == "unit" else 1)
    assert runners.finish() == [0, 0], runners.output
    assert calls(lane) == ["full"], runners.output
    assert all("PASS: pytest MCP tool registration" in "".join(out) for out in runners.output)
    assert len(receipts(lane)) == 1


def test_overlapping_detached_worktree_shares_producer(lane, runners):
    other = lane[0].parent / "detached"
    git(lane[0], "worktree", "add", "--detach", str(other), "HEAD")
    try:
        runners.start()
        runners.unit()
        runners.start(root=other)
        assert runners.overlap() == "wait"
        runners.release()
        assert runners.finish() == [0, 0], runners.output
        assert calls(lane) == ["full"]
    finally:
        runners.close()
        git(lane[0], "worktree", "remove", str(other))


def test_tree_changed_while_waiting_executes_without_reuse(lane, runners):
    runners.start()
    runners.unit()
    runners.start()
    assert runners.overlap() == "wait"
    (lane[0] / "changed.txt").write_text("changed while waiting")
    commit(lane[0])
    runners.release()
    runners.unit()
    assert not receipts(lane)
    runners.release()
    assert runners.finish() == [0, 0], runners.output
    assert calls(lane) == ["full", "full"]
    assert not receipts(lane)


@pytest.mark.parametrize(
    ("other_version", "rejection"),
    [(False, None), (True, None), (False, "dirty"), (False, "ci"), (False, "public-cache")],
    ids=["aliases", "different-binaries", "dirty", "ci", "public-cache"],
)
def test_two_interpreter_executables_in_one_bin(lane, other_version, rejection):
    repo, env = lane
    directory = repo.parent / "bin"
    directory.mkdir()
    (directory / "python3").symlink_to(sys.executable)
    other = sys.executable
    if other_version:
        other = shutil.which("python3.13" if sys.version_info.minor != 13 else "python3.12")
        if other is None or Path(other).resolve() == Path(sys.executable).resolve():
            pytest.skip("second Python binary is unavailable")
    (directory / "other-python").symlink_to(other)
    launcher = directory / "pytest"
    launcher.write_text(f"#!{directory / 'other-python'}\nimport pytest, sys\nsys.exit(pytest.main(sys.argv[1:]))\n")
    launcher.chmod(0o755)
    env["PATH"] = str(directory) + os.pathsep + env["PATH"]
    # Moving the two executable symlinks outside the venv removes pyvenv.cfg
    # discovery; explicitly give both the same installed pytest dependencies.
    env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if "site-packages" in path)
    env["SUITE_EXECUTABLE"] = str(repo.parent / "executable")
    if rejection == "dirty":
        (repo / "untracked").touch()
    elif rejection == "ci":
        env["CI"] = "1"
    elif rejection == "public-cache":
        cache = repo.parent / "shared-cache"
        cache.mkdir()
        cache.chmod(0o755)
        env["BRAINLAYER_PREPUSH_CACHE_DIR"] = str(cache)
    output = run(lane)
    assert Path(env["SUITE_EXECUTABLE"]).read_text() == str(directory / "python3")
    if rejection:
        assert "REUSE:" not in output
        assert not receipts(lane)
        if rejection == "public-cache":
            assert not list(cache.glob("*.json"))
    else:
        assert "REUSE:" in run(lane)


@pytest.mark.parametrize("length", [0, 8])
def test_interrupted_key_creation_recovers(lane, length):
    common = git(lane[0], "rev-parse", "--path-format=absolute", "--git-common-dir")
    directory = Path(lane[1]["HOME"]) / ".cache/brainlayer/suite-keys"
    directory.mkdir(parents=True, mode=0o700)
    key = directory / hashlib.sha256(common.encode()).hexdigest()
    key.touch(mode=0o600)
    key.write_bytes(b"x" * length)
    run(lane)
    assert len(key.read_bytes()) == 32
    assert "REUSE:" in run(lane)
    assert calls(lane) == ["full"]


@pytest.mark.parametrize("kind", ["public", "broken-symlink"])
def test_key_recovery_does_not_replace_untrusted_paths(lane, kind):
    common = git(lane[0], "rev-parse", "--path-format=absolute", "--git-common-dir")
    directory = Path(lane[1]["HOME"]) / ".cache/brainlayer/suite-keys"
    directory.mkdir(parents=True, mode=0o700)
    key = directory / hashlib.sha256(common.encode()).hexdigest()
    if kind == "public":
        key.touch(mode=0o644)
    else:
        key.symlink_to(directory / "missing")
    run(lane)
    assert not receipts(lane)
    if kind == "public":
        assert key.read_bytes() == b""
    else:
        assert key.is_symlink()
        assert not (directory / "missing").exists()


def test_selected_deadline_is_not_nested_by_coordination(lane):
    shutil.copy(ROOT / "scripts/ci/run_with_deadline.py", lane[0] / "scripts/ci/run_with_deadline.py")
    commit(lane[0])
    lane[1]["BRAINLAYER_PREPUSH_SELECT_BUDGET"] = "1"
    first = run(lane)
    second = run(lane)
    assert first.count("selected suite budget") == second.count("selected suite budget") == 1
    assert "REUSE:" in second
    assert calls(lane) == ["full"]


def test_failed_producer_releases_waiter(lane, runners):
    runners.env["SUITE_FAIL_FIRST"] = "1"
    runners.start()
    runners.unit()
    runners.start()
    assert runners.overlap() == "wait"
    runners.release()
    runners.unit()
    assert not receipts(lane)
    runners.release()
    assert runners.finish() == [1, 0], runners.output
    assert calls(lane) == ["full", "full"]
    assert len(receipts(lane)) == 1


def test_dead_gate_does_not_leave_child_holding_lease(lane, runners):
    orphan_release = lane[0].parent / "orphan-release"
    os.mkfifo(orphan_release)
    runners.fds.append(os.open(orphan_release, os.O_RDWR | os.O_NONBLOCK))
    orphan_pid = lane[0].parent / "orphan-pid"
    # Keep both callers' environments identical so they contend for one lease.
    runners.env.update(SUITE_RELEASE_FIRST=str(orphan_release), SUITE_UNIT_PID=str(orphan_pid))
    producer = runners.start()
    runners.unit()
    unit_pid = int(orphan_pid.read_text())
    runners.start()
    assert runners.overlap() == "wait"
    # Kill just the gate owner. Its blocked real pytest is still alive; it must
    # not retain fd 9 or prevent the surviving waiter from becoming producer.
    producer.kill()
    runners.unit()
    os.kill(unit_pid, 0)  # The survivor entered while the orphan is still alive.
    assert not receipts(lane)
    # Only the survivor reads this latch. Group termination is asynchronous and
    # cannot safely stop an orphan from consuming a shared release token.
    runners.release()
    assert runners.finish() == [-signal.SIGKILL, 0], runners.output
    os.kill(unit_pid, 0)  # Keep the orphan blocked until fixture teardown.
    assert calls(lane) == ["full", "full"]
    assert len(receipts(lane)) == 1


def test_independent_contexts_do_not_serialize(lane, runners):
    runners.start(CONTEXT_VARIANT="one")
    runners.unit()
    runners.start(CONTEXT_VARIANT="two")
    assert runners.overlap() == "unit"
    runners.release(2)
    assert runners.finish() == [0, 0], runners.output
    assert calls(lane) == ["full", "full"]
    assert len(receipts(lane)) == 2


def test_lease_spans_failing_ancillary_gate(lane, runners):
    repo, env = lane
    directory = repo / "tests/regression"
    directory.mkdir()
    env["TAIL_COUNT"] = str(repo.parent / "tail-count")
    (directory / "gate.sh").write_text("""echo tail >> "$TAIL_COUNT"
if [ "$(wc -l < "$TAIL_COUNT" | tr -d ' ')" = 1 ]; then
  echo tail > "$SUITE_EVENTS"
  dd bs=1 count=1 < "$SUITE_RELEASE" >/dev/null 2>&1
  exit 1
fi
""")
    commit(repo)
    runners.start()
    runners.unit()
    runners.start()
    assert runners.overlap() == "wait"
    runners.release()
    assert runners.selector.select(timeout=15), runners.output
    assert os.read(runners.fds[0], 5) == b"tail\n"
    assert not receipts(lane)
    runners.release()  # First producer fails only after the ancillary latch.
    runners.unit()
    assert not receipts(lane)
    runners.release()
    assert runners.finish() == [1, 0], runners.output
    assert calls(lane) == ["full", "full"]
    assert len(receipts(lane)) == 1


def add_source(lane):
    repo, env = lane
    source = repo / "src/brainlayer"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text('VALUE = "fixture"\n')
    env["PYTHONPATH"] = str(repo / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["IMPORT_LOG"] = str(repo.parent / "imports")
    commit(repo)
    return source / "__init__.py"


def test_actual_checkout_import_resolution(lane):
    source = add_source(lane)
    run(lane)
    assert "REUSE:" in run(lane)
    assert Path(lane[1]["IMPORT_LOG"]).read_text().splitlines() == [str(source)]
    foreign = lane[0].parent / "foreign/brainlayer"
    foreign.mkdir(parents=True)
    (foreign / "__init__.py").write_text('VALUE = "foreign"\n')
    output = run(lane, PYTHONPATH=str(foreign.parent))
    assert "Python does not resolve BrainLayer from this checkout" in output
    assert "REUSE:" not in output
    assert calls(lane) == ["full", "full"]
    assert Path(lane[1]["IMPORT_LOG"]).read_text().splitlines() == [str(source), str(foreign / "__init__.py")]


def test_normal_uv_runner_imports_checkout_and_reuses(lane):
    if not shutil.which("uv"):
        pytest.skip("uv not installed")
    source = add_source(lane)
    repo, env = lane
    (repo / "pyproject.toml").write_text("""[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"
[project]
name = "brainlayer-receipt-fixture"
version = "0.0.0"
requires-python = ">=3.11"
[project.optional-dependencies]
dev = ["pytest", "pytest-timeout"]
[tool.setuptools.packages.find]
where = ["src"]
""")
    synced = subprocess.run(
        ["uv", "sync", "--extra", "dev", "--python", sys.executable],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert synced.returncode == 0, synced.stdout + synced.stderr
    commit(repo)  # Includes uv.lock; normal uv invocation must keep a clean tree.
    env["BRAINLAYER_USE_UV"] = "1"
    # The editable installation, rather than PYTHONPATH, must resolve this checkout.
    env.pop("PYTHONPATH", None)
    run(lane)
    assert "REUSE:" in run(lane)
    assert calls(lane) == ["full"]
    assert Path(env["IMPORT_LOG"]).read_text().splitlines() == [str(source)]


@pytest.mark.parametrize(("mode", "expected"), [("already-nine", "context held"), ("dup-fails", "uncacheable absent")])
def test_gate_exec_only_advertises_an_inherited_lock(tmp_path, mode, expected):
    runner = tmp_path / "scripts" / "run_tests.sh"
    runner.parent.mkdir()
    runner.write_text('if { true <&9; } 2>/dev/null; then fd=held; else fd=absent; fi\necho "$3 $fd"\n')
    program = """
import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, sys.argv[1])
import full_suite_receipt as receipt

root = Path(sys.argv[2])
mode = sys.argv[3]
if mode == "already-nine":
    # Make 9 the next free descriptor in this isolated process.
    while True:
        fd = os.open(os.devnull, os.O_RDONLY)
        if fd >= 9:
            assert fd == 9
            os.close(fd)
            break
with patch.object(receipt, "context", return_value=("tree", root / "context.json", None)):
    if mode == "dup-fails":
        with patch.object(os, "dup2", side_effect=OSError("injected dup failure")):
            receipt.enter_gate(root, ["pytest"], "")
    else:
        receipt.enter_gate(root, ["pytest"], "")
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(ROOT / "scripts" / "ci"), str(tmp_path), mode],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines()[-1] == expected
