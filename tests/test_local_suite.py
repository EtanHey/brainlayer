"""Exercise the local gate with invented tests and a real runner, without touching the owner's cache."""

import hmac
import json
import os
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = ["observability_backup", "ingest_coverage_replay", "arbitration", "maintenance_calendar"]
ISOLATED = ["eval_framework", "follow_up_rewrite", "prompt_classification"]
PARAMS = ["a b", "c::d"]


def _clean_git_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


# The miniature checkout has no private key. Simulate the machine and serialize the
# process boundary, keeping real pytest, selection, receipts, and the public shell gate.
DRIVER = """
import os
import time
from pathlib import Path
from types import SimpleNamespace
import receipt_impl
receipt_impl.key_for = lambda common: bytes(32)
try:
    import local_suite
except ModuleNotFoundError as exc:
    if exc.name != "local_suite":
        raise
else:
    local_suite.capable_mac = lambda: True
    def clock():
        if Path("../supervisor").exists():
            os._exit(43)
        return time.monotonic() + (6000 if Path("../stuck").exists() else 0)
    local_suite.time = SimpleNamespace(monotonic=clock, sleep=time.sleep)
    launch = local_suite.run_jobs
    def serial(jobs, *args):
        for job in jobs:
            result = launch([job], *args)
            # A sibling still owns its temporary bundle at this part's sessionfinish.
            if job[0] == "part-2" and Path("Transient.app").exists():
                Path("Transient.app").rmdir()
            if result:
                return result
        return 0
    local_suite.run_jobs = serial
raise SystemExit(receipt_impl.main())
"""

HOOKS = r"""
import json, os, sys
from pathlib import Path
import pytest

out = Path(__file__).resolve().parents[2]

def record(event):
    with (out / "events").open("a") as f:
        print(event, file=f)

def pytest_configure(config):
    assert config.getoption("timeout") == 300
    assert config.getoption("timeout_method") == "thread"
    assert Path(sys.executable).samefile((out / "python").read_text())
    record("start")

def pytest_runtest_logfinish(nodeid):
    record(nodeid)

def pytest_sessionstart(session):
    global part
    part = session.config.getoption("--suite-part", default=None)

def pytest_runtest_logstart(nodeid):
    if part:
        (out / f"expected-{part[0]}").write_text(nodeid)

def fault(config):
    part = config.getoption("--suite-part", default=None)
    if part == (2, 4) and (out / "fault").is_file():
        return (out / "fault").read_text()

def pytest_runtest_setup(item):
    mode = fault(item.config)
    if mode == "fail":
        pytest.fail("invented assertion")
    if mode == "crash":
        os._exit(42)
    if mode == "exit-five":
        pytest.exit("assigned but stopped", returncode=5)
    if mode == "partial":
        pytest.exit("early success", returncode=0)
    if mode in ("stuck", "supervisor"):
        import signal, subprocess
        fd = os.open(out / "live", os.O_WRONLY)
        subprocess.Popen(["sleep", "120"], pass_fds=(fd,))
        (out / mode).touch()
        signal.pause()

@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    mode = fault(session.config)
    if mode in ("missing", "equal", "lost", "duplicate"):
        path = session.config.getoption("--suite-receipt")
        data = json.loads(path.read_text())
        ran = data["ran"]
        if mode == "missing":
            path.unlink()
            return
        if mode == "equal":
            ran[1] = ran[0]
        if mode == "lost":
            ran.pop()
        if mode == "duplicate":
            ran.append(ran[0])
        path.write_text(json.dumps(data))
"""


def fixture(folder, *, extra="", hygiene=False):
    repo = folder / "repo"
    ci = repo / "scripts/ci"
    ci.mkdir(parents=True)
    tests = repo / "tests"
    (tests / "regression").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/run_tests.sh", repo / "scripts")
    shutil.copy(ROOT / "scripts/ci/run_with_deadline.py", ci)
    shutil.copy(ROOT / "scripts/ci/full_suite_receipt.py", ci / "receipt_impl.py")
    (ci / "full_suite_receipt.py").write_text(DRIVER)
    for name in ("suite_parts.py", "suite_times.json", "suite_part_plugin.py", "local_suite.py", "local_collection.py"):
        if (ROOT / "scripts/ci" / name).exists():
            shutil.copy(ROOT / "scripts/ci" / name, ci)
    (repo / ".gitignore").write_text(".build.noindex/\n__pycache__/\n.pytest_cache/\n")
    (repo / "pytest.ini").write_text("[pytest]\nmarkers =\n live\n integration\n embedding_model\n")
    (folder / "python").write_text(sys.executable)
    (tests / "conftest.py").write_text(HOOKS + extra)
    if hygiene:
        (tests / "conftest.py").rename(tests / "probe.py")
        (tests / "__init__.py").touch()
        for helper in ("conftest.py", "calendar_clock.py", "_clock.py"):
            shutil.copy(ROOT / "tests" / helper, tests)
        with (tests / "conftest.py").open("a") as plugin:
            plugin.write('\npytest_plugins = ["tests.probe"]\n')
    shutil.copy(ROOT / "scripts/check_stray_apps.py", repo / "scripts")
    (tests / "test_think_recall_integration.py").write_text("class TestMCPToolCount:\n    def test_check(self): pass\n")
    for name in FILES:
        (tests / f"test_{name}.py").write_text(
            "import pytest\n"
            f"@pytest.mark.parametrize('value', {PARAMS!r})\ndef test_many(value): pass\n"
            "@pytest.mark.skip\ndef test_skip(): pass\n"
            "@pytest.mark.live\ndef test_live(): assert False\n"
            "@pytest.mark.integration\ndef test_integration(): assert False\n"
            "@pytest.mark.embedding_model\ndef test_model(): assert False\n"
        )
    for name in ISOLATED:
        (tests / f"test_{name}.py").write_text("def test_alone(): pass\n")
    for name in ("engine", "vector_store"):
        (tests / f"test_{name}.py").write_text("raise AssertionError('real DB file collected')\n")
    (tests / "regression/probe.sh").write_text("echo shell >> ../events\n")
    (tests / "probe.test.ts").touch()
    bun = folder / "bun"
    bun.write_text("#!/bin/sh\necho bun >> ../events\n")
    bun.chmod(0o755)
    env = {
        "HOME": str(folder / "home"),
        "TMPDIR": str(folder),
        "PATH": os.pathsep.join([str(folder), str(Path(sys.executable).parent), os.environ["PATH"]]),
        "BRAINLAYER_USE_UV": "0",
        "BRAINLAYER_PREPUSH": "1",
        "BRAINLAYER_PREPUSH_SCOPE": "full",
        "BRAINLAYER_PREPUSH_CACHE_DIR": str(folder / "cache"),
    }
    for args in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-qm", "fixture"]):
        subprocess.run(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.test"]
            + ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
            cwd=repo,
            env=_clean_git_env(),
            check=True,
        )
    if hygiene:
        env["PYTHONPATH"] = os.pathsep.join((str(repo), str(ROOT / "src")))
    return repo, env


def gate(lane, **overrides):
    repo, env = lane
    start = time.monotonic()
    load = os.getloadavg()
    result = subprocess.run(
        ["bash", "scripts/run_tests.sh"],
        cwd=repo,
        env={**env, **overrides},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
    )
    events = repo.parent / "events"
    lines = events.read_text().splitlines() if events.exists() else []
    events.write_text("")
    print(
        f"{time.monotonic() - start:.2f}s load={load} rc={result.returncode} starts={lines.count('start')} events={len(lines)}",
        flush=True,
    )
    return result, lines


def test_full_and_tag(tmp_path):
    lane = fixture(tmp_path)
    cold, first = gate(lane)
    assert cold.returncode == 0, cold.stdout
    [receipt] = (tmp_path / "cache").glob("*.json")
    assert json.loads(receipt.read_text())["payload"]["parts"] == 4
    hit, again = gate(
        lane,
        BRAINLAYER_PREPUSH_SCOPE="changed-only",
        BRAINLAYER_PREPUSH_TAG="v1",
        BRAINLAYER_CHANGED_FILES="docs/example.md",
    )
    assert hit.returncode == 0 and "REUSE:" in hit.stdout, hit.stdout
    registration = "tests/test_think_recall_integration.py::TestMCPToolCount::test_check"
    tail = ["start", registration, "start", *(f"tests/test_{name}.py::test_alone" for name in ISOLATED), "bun", "shell"]
    assert again == tail and first[-len(tail) :] == tail
    expected = [registration]
    for name in FILES:
        expected.extend(f"tests/test_{name}.py::test_many[{p}]" for p in PARAMS)
        expected.append(f"tests/test_{name}.py::test_skip")
    assert sorted(first[: -len(tail)]) == sorted(expected + ["start"] * 5), first
    assert "13 tests in 4 parts" in cold.stdout
    assert not list((lane[0] / ".build.noindex/pytest").glob("parts-*"))


def assert_failure_logs(repo, output):
    [directory] = (repo / ".build.noindex/pytest").glob("parts-*")
    assert f"Logs kept in {directory}" in output
    assert (directory / "collection.log").stat().st_size
    for part in range(1, 5):
        log = directory / f"part-{part}.log"
        prefix = f"part-{part} last test started: "
        if log.exists():
            assert log.stat().st_size
            assert prefix + (repo.parent / f"expected-{part}").read_text() in output
        else:
            assert prefix + "(none)" in output


@pytest.mark.parametrize("marker", ["one_file", "nothing_selected"])
def test_empty_parts(tmp_path, marker):
    lane = fixture(tmp_path)
    path = lane[0] / "tests" / f"test_{FILES[0]}.py"
    with path.open("a") as test:
        test.write(
            """
@pytest.mark.one_file
def test_selected(): pass
"""
        )
    result, _ = gate(lane, BRAINLAYER_PYTEST_MARK_EXPR=marker)
    if marker == "one_file":
        assert result.returncode == 0, result.stdout
        assert "Verified 1 tests in 4 parts" in result.stdout
    else:
        assert result.returncode != 0
        assert not list((tmp_path / "cache").glob("*.json"))


FAULTS = [
    ("exit-five", ["part-2 exited 5"]),
    ("fail", ["part-2 exited 1", "invented assertion"]),
    ("crash", ["part-2 exited 42"]),
    ("missing", ["part-2 returned success without evidence"]),
    ("partial", ["collected tests ran in no part"]),
    ("lost", ["collected tests ran in no part"]),
    ("duplicate", ["tests ran more than once"]),
    ("equal", ["ran in no part", "[c::d]", "tests ran more than once", "[a b]"]),
    ("stuck", ["part-2 exceeded full-suite deadline"]),
    ("supervisor", ["FAIL (43): pytest unit suite"]),
]


@pytest.mark.parametrize(("mode", "messages"), FAULTS)
def test_failed_part_blocks_publication(tmp_path, mode, messages):
    lane = fixture(tmp_path)
    (tmp_path / "fault").write_text(mode)
    os.mkfifo(tmp_path / "live")
    with open(
        tmp_path / "live", "rb", buffering=0, opener=lambda path, flags: os.open(path, flags | os.O_NONBLOCK)
    ) as pipe:
        result, events = gate(lane)
        assert result.returncode != 0, result.stdout
        for message in messages:
            assert message in result.stdout, result.stdout
        if mode in ("stuck", "supervisor"):
            assert (tmp_path / mode).exists()
            assert select.select([pipe], [], [], 3)[0] and pipe.read(1) == b"", "worker descendant still alive"
    assert events[-2:] == ["bun", "shell"]
    assert not list((tmp_path / "cache").glob("*.json"))
    assert "receipt: recorded" not in result.stdout
    assert_failure_logs(lane[0], result.stdout)


def test_budgeted_run_obeys_only_the_outer_clock(tmp_path):
    # Move only the supervisor clock past 5400 s once the first part starts.
    lane = fixture(tmp_path, extra='\ndef pytest_runtest_call(item): (out / "stuck").touch()\n')
    result, _ = gate(lane, BRAINLAYER_PREPUSH_SELECT_BUDGET="1")
    assert "selected suite budget 5400s" in result.stdout and (tmp_path / "stuck").exists()
    assert result.returncode == 0 and "13 tests in 4 parts" in result.stdout, result.stdout


def test_failure_after_units_keeps_logs(tmp_path):
    lane = fixture(tmp_path)
    (tmp_path / "bun").write_text("#!/bin/sh\nexit 1\n")
    result, _ = gate(lane)
    assert "13 tests in 4 parts" in result.stdout and "FAIL (1): bun" in result.stdout, result.stdout
    assert result.returncode != 0 and not list((tmp_path / "cache").glob("*.json"))
    assert_failure_logs(lane[0], result.stdout)


def test_serial_switch_and_targeted_run(tmp_path):
    lane = fixture(tmp_path)
    serial, events = gate(lane, BRAINLAYER_PREPUSH_SERIAL="1")
    assert serial.returncode == 0 and events.count("start") == 3, serial.stdout
    [receipt] = (tmp_path / "cache").glob("*.json")
    assert json.loads(receipt.read_text())["payload"]["parts"] == "serial"
    assert "serial: BRAINLAYER_PREPUSH_SERIAL" in serial.stdout
    reused, events = gate(lane)
    assert reused.returncode == 0 and "REUSE:" in reused.stdout and events.count("start") == 2, reused.stdout
    mapped, events = gate(
        lane, BRAINLAYER_PREPUSH_SCOPE="changed-only", BRAINLAYER_CHANGED_FILES="tests/test_arbitration.py"
    )
    assert mapped.returncode == 0 and "REUSE:" not in mapped.stdout, mapped.stdout
    assert events.count("start") == 3 and len([e for e in events if "test_many" in e]) == 2


def test_old_receipt_without_parts_still_reuses(tmp_path):
    from scripts.ci.full_suite_receipt import encoded

    lane = fixture(tmp_path)
    cold, _ = gate(lane, BRAINLAYER_PREPUSH_SERIAL="1")
    assert cold.returncode == 0, cold.stdout
    [receipt] = (tmp_path / "cache").glob("*.json")
    data = json.loads(receipt.read_text())
    data["payload"].pop("parts", None)
    data["mac"] = hmac.digest(bytes(32), encoded(data["payload"]), "sha256").hex()
    receipt.write_bytes(encoded(data))
    hit, events = gate(lane)
    assert hit.returncode == 0 and "REUSE:" in hit.stdout and events.count("start") == 2, hit.stdout


@pytest.mark.parametrize(
    ("cpus", "gib", "load", "reason"),
    [(10, 32, 0, "10 CPUs < 12"), (12, 16, 0, "16 GiB < 32 GiB"), (12, 32, 19.25, "load 19.25 > 18")],
)
def test_serial_reason(monkeypatch, capsys, cpus, gib, load, reason):
    from scripts.ci import local_suite

    monkeypatch.setattr(local_suite.sys, "platform", "darwin")
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    monkeypatch.setattr(os, "getloadavg", lambda: (load, 0, 0))
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: str(gib * 1024**3).encode())
    assert not local_suite.capable_mac()
    assert capsys.readouterr().out.splitlines() == [f"Full suite serial: {reason}"]


def test_mac_capacity(monkeypatch):
    from scripts.ci import local_suite

    monkeypatch.setattr(local_suite.sys, "platform", "darwin")
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(os, "getloadavg", lambda: (18, 12, 9))
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: b"34359738368")
    assert local_suite.capable_mac()
    monkeypatch.setattr(os, "getloadavg", lambda: (19, 12, 9))
    assert not local_suite.capable_mac()
    monkeypatch.setattr(os, "getloadavg", lambda: (1, 1, 1))
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: b"17179869184")
    assert not local_suite.capable_mac()
    monkeypatch.setattr(local_suite.sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: pytest.fail("unexpected probe"))
    assert not local_suite.capable_mac()


def test_failure_reaps_all_siblings(tmp_path, monkeypatch):
    from scripts.ci import local_suite

    children = []
    reaped = []
    killed = []
    terminated = []

    class Child:
        def __init__(self, args, *, process_group, **kwargs):
            self.pid = len(children) + 1
            self.stdin = self
            assert process_group == int(bool(children))
            children.append(self)

        def poll(self):
            assert len(children) == 5
            self.returncode = 42 if self.pid == 3 else None
            if self.returncode:
                reaped.append(self.pid)
            return self.returncode

        def close(self):
            pass

        def terminate(self):
            assert not killed
            terminated.append(self.pid)

        def wait(self, timeout):
            assert killed == [1] and timeout > 0
            reaped.append(self.pid)

    jobs = [(f"part-{i}", [], tmp_path / f"{i}.log", tmp_path / f"{i}.json") for i in range(1, 5)]
    monkeypatch.setattr(subprocess, "Popen", Child)
    monkeypatch.setattr(local_suite, "process_snapshot", lambda: {})
    monkeypatch.setattr(os, "killpg", lambda pid, sig: killed.append(pid))
    assert local_suite.run_jobs(jobs, tmp_path, time.monotonic() + 10, []) == 1
    assert sorted(reaped) == [1, 2, 3, 4, 5]
    assert sorted(terminated) == [2, 4, 5]


# Trigger the real outer wrapper only once the nested pytest has opened both FIFOs.
# The artificial deadline shortens its first wait, never its cleanup grace.
OUTER = """
import os, signal, sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts/ci").resolve()))
import run_with_deadline as runner
stop = sys.argv.pop(1)
wait = runner._wait_leader
def until_ready(child, seconds, interrupted, may_reap):
    if not may_reap:
        return wait(child, seconds, interrupted, may_reap)
    assert seconds == 5400
    def ready():
        if not Path("../ready").exists():
            return interrupted()
        if stop != "deadline":
            os.kill(os.getpid(), getattr(signal, stop))
        return True
    return wait(child, 40, ready, may_reap)
runner._wait_leader = until_ready
raise SystemExit(runner.main())
"""

HANG = r"""
def pytest_runtest_call(item):
    if fault(item.config) != "hang":
        return
    import signal, subprocess
    item.addfinalizer(lambda: (out / "torn-down").touch())
    live = os.open(out / "live", os.O_WRONLY)
    code = '''
import os, signal, sys
from pathlib import Path
out = Path(sys.argv[1])
signal.alarm(60)
signal.signal(signal.SIGTERM, lambda *_: (out / "term").touch())
with (out / "release").open("rb") as pipe:
    (out / "ready").touch()
    pipe.read(1)
'''
    subprocess.Popen([sys.executable, "-c", code, str(out)], pass_fds=(live,), start_new_session=True)
    signal.pause()
"""


@pytest.mark.parametrize(("stop", "expected"), [("SIGINT", 130), ("SIGTERM", 143), ("deadline", 124)])
def test_stop_through_outer_gate(tmp_path, stop, expected):
    repo, env = fixture(tmp_path, extra=HANG)
    (tmp_path / "fault").write_text("hang")
    for name in ("live", "release"):
        os.mkfifo(tmp_path / name)
    with (
        open(tmp_path / "release", "r+b", buffering=0) as release,
        open(
            tmp_path / "live", "rb", buffering=0, opener=lambda path, flags: os.open(path, flags | os.O_NONBLOCK)
        ) as live,
    ):
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    OUTER,
                    stop,
                    "--seconds",
                    "5400",
                    "--label",
                    "pre-push",
                    "--",
                    "bash",
                    "scripts/run_tests.sh",
                ],
                env={**env, "BRAINLAYER_PREPUSH_SELECT_BUDGET": "1"},
                cwd=repo,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=60,
            )
            assert result.returncode == expected and (tmp_path / "ready").exists(), result.stdout
            assert_failure_logs(repo, result.stdout)
            assert (tmp_path / "torn-down").exists(), result.stdout
            assert (tmp_path / "term").exists(), result.stdout
            assert select.select([live], [], [], 3)[0] and live.read(1) == b"", "escaped child still alive"
            assert not list((tmp_path / "cache").glob("*.json"))
        finally:
            release.write(b"x")


@pytest.mark.parametrize("artifact", ["Transient.app", "LeftOver.app"])
def test_checkout_scan_after_parts(tmp_path, artifact):
    extra = """
def pytest_runtest_call(item):
    name = fault(item.config)
    if name:
        Path(name).mkdir(exist_ok=True)
"""
    lane = fixture(tmp_path, extra=extra, hygiene=True)
    (tmp_path / "fault").write_text(artifact)
    result, _ = gate(lane)
    if artifact == "Transient.app":
        assert result.returncode == 0 and "receipt: recorded" in result.stdout, result.stdout
    else:
        assert result.returncode != 0 and "FAIL (1): pytest unit suite" in result.stdout, result.stdout
        assert "LeftOver.app" in result.stdout.split("FAIL (1): pytest unit suite")[0]
        assert not list((tmp_path / "cache").glob("*.json"))
