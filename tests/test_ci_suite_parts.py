"""The unit suite runs in parts. No test may get lost, and the required check must notice if one does."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.ci import suite_parts

ROOT = Path(__file__).resolve().parents[1]
JOBS = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
TIMES = json.loads(suite_parts.TIMES.read_text())
FULL = [f"tests/test_{name}.py::test_{number}" for name in "abcd" for number in range(2)]


def step(job, name):
    return next(step for step in JOBS[job]["steps"] if step.get("name") == name)


def receipts():
    files = {1: "ad", 2: "b", 3: "c"}
    return [
        {
            "python": "3.13",
            "part": part,
            "parts": 3,
            "exit": 0,
            "ran": [nodeid for nodeid in FULL if nodeid[len("tests/test_")] in names],
            "seconds": {},
        }
        for part, names in files.items()
    ]


def test_every_file_gets_one_part_and_a_new_file_needs_no_list():
    files = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").rglob("test_*.py"))
    where = suite_parts.assign(files, 4, TIMES)
    assert sorted(where) == files and set(where.values()) == {1, 2, 3, 4}
    assert suite_parts.assign(reversed(files), 4, TIMES) == where  # every job computes the same split
    assert "tests/test_brand_new.py" not in TIMES
    assert suite_parts.assign([*files, "tests/test_brand_new.py"], 4, TIMES)["tests/test_brand_new.py"] in {1, 2, 3, 4}


def test_complete_parts_pass():
    assert suite_parts.problems(receipts(), FULL, "3.13", 3) == []


def lose_a_part(parts):
    del parts[1]
    return "part 2 of 3 has 0 receipts"


def run_a_file_twice(parts):
    parts[1]["ran"] += parts[2]["ran"]
    return "2 tests ran more than once: tests/test_c.py::test_0, tests/test_c.py::test_1"


def leave_a_file_out(parts):
    parts[0]["ran"] = [nodeid for nodeid in parts[0]["ran"] if "test_d" not in nodeid]
    return "2 collected tests ran in no part: tests/test_d.py::test_0, tests/test_d.py::test_1"


def lose_one_test(parts):
    parts[2]["ran"].pop()
    return "1 collected tests ran in no part: tests/test_c.py::test_1"


def fail_a_part(parts):
    parts[0]["exit"] = 1
    return "part 1 ended with pytest exit code 1"


def send_a_receipt_twice(parts):
    parts.append({**parts[0], "ran": []})
    return "part 1 of 3 has 2 receipts"


def use_another_python(parts):
    parts[0]["python"] = "3.12"
    return "part 1 of 3 on Python 3.12 does not belong to this check"


def run_an_unknown_test(parts):
    parts[0]["ran"].append("tests/test_z.py::test_0")
    return "1 tests ran that the full collection does not have: tests/test_z.py::test_0"


@pytest.mark.parametrize(
    "fault",
    [
        lose_a_part,
        run_a_file_twice,
        leave_a_file_out,
        lose_one_test,
        fail_a_part,
        send_a_receipt_twice,
        use_another_python,
        run_an_unknown_test,
    ],
)
def test_the_check_names_the_fault(fault):
    parts = receipts()
    expected = fault(parts)
    assert any(expected in message for message in suite_parts.problems(parts, FULL, "3.13", 3))


def test_no_collection_is_a_fault():
    assert "the full collection is empty" in suite_parts.problems(receipts(), [], "3.13", 3)


def test_real_parts_and_check_on_a_small_suite(tmp_path):
    suite = tmp_path / "tests"
    suite.mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers = live: not selected\n")
    for name in "abc":
        (suite / f"test_{name}.py").write_text(
            "import pytest\n"
            "@pytest.mark.parametrize('n', ['a b', 'c::d'])\ndef test_many(n): pass\n"
            "@pytest.mark.skip\ndef test_skipped(): pass\n"
            "@pytest.mark.live\ndef test_not_selected(): raise AssertionError\n"
        )
    out = tmp_path / "out"
    out.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTEST")}
    env["PYTHONPATH"] = str(ROOT)

    def run(*args):
        return subprocess.run([sys.executable, *args], cwd=tmp_path, env=env, capture_output=True, text=True)

    selection = ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/", "-m", "not live"]

    def collect():
        listing = run(*selection, "--collect-only")
        assert listing.returncode == 0, listing.stdout + listing.stderr
        (out / "full.txt").write_text(listing.stdout)

    def part(number):
        options = ["-p", "scripts.ci.suite_part_plugin", "--suite-part", f"{number}/2"]
        result = run(*selection, *options, "--suite-receipt", str(out / f"receipt-{number}.json"))
        assert result.returncode == 0, result.stdout + result.stderr

    def check():
        python = "{}.{}".format(*sys.version_info)
        script = str(ROOT / "scripts/ci/suite_parts.py")
        return run(script, "check", "--python", python, "--parts", "2", "--full", str(out / "full.txt"), str(out))

    # Part 1 starts with the once-per-version work, so it gets a file only when others already weigh more.
    # Enough files without a recorded time do that, whatever suite_times.json holds.
    for number in range(100):
        (suite / f"test_zz_{number}.py").write_text("def test_one(): pass\n")
    collect()
    part(1), part(2)
    passed = check()
    assert passed.returncode == 0, passed.stdout
    assert "full collection: 109 tests" in passed.stdout

    (suite / "test_new.py").write_text("def test_new(): pass\n")
    collect()
    lost = check()
    assert lost.returncode == 1 and "ran in no part: tests/test_new.py::test_new" in lost.stdout
    part(1), part(2)
    assert check().returncode == 0  # the new file landed in a part by itself


def test_collection_and_parts_select_the_same_tests():
    def selection(name):
        args = shlex.split(step("test-part", name)["run"].replace("\\\n", " ").replace("${{ matrix.part }}", "PART"))
        args = args[args.index("tests/") :]
        ignored = {arg for arg in args if arg.startswith(("--ignore", "--deselect", "-k"))}
        return args[args.index("-m") + 1], ignored

    assert selection("Full collection") == selection("Unit tests")
    assert "suite_part" not in step("test-part", "Full collection")["run"]


def test_required_jobs_wait_for_all_parts_and_agree_on_their_number():
    parts, required = JOBS["test-part"], JOBS["test"]
    matrix = parts["strategy"]["matrix"]
    count = len(matrix["part"])
    assert matrix["part"] == list(range(1, count + 1))
    assert f"--suite-part ${{{{ matrix.part }}}}/{count} " in step("test-part", "Unit tests")["run"]
    assert f"--parts {count} " in step("test", "Every collected test ran in exactly one part")["run"]
    assert matrix["python-version"] == required["strategy"]["matrix"]["python-version"] == ["3.11", "3.12", "3.13"]
    assert required["name"] == "test (${{ matrix.python-version }})"
    assert required["needs"] == "test-part"
    assert required["if"] == "always()"  # a skipped required check can count as passed
    for job in (parts, required):
        assert "continue-on-error" not in job
        assert not any("continue-on-error" in step for step in job["steps"])
    # The receipt is the last thing a part does, and only when all its steps passed.
    assert parts["steps"][-1]["name"] == "Hand over what ran" and "if" not in parts["steps"][-1]


@pytest.mark.parametrize("result", ["success", "failure", "cancelled", "skipped", ""])
def test_required_job_is_red_unless_every_part_passed(result):
    first = JOBS["test"]["steps"][0]
    assert first["env"] == {"PARTS_RESULT": "${{ needs.test-part.result }}"} and "if" not in first
    done = subprocess.run(["bash", "-e", "-c", first["run"]], env={**os.environ, "PARTS_RESULT": result})
    assert (done.returncode == 0) == (result == "success")


def test_unit_failures_are_bounded_without_cancelling_siblings():
    assert JOBS["test-part"]["strategy"].get("fail-fast") is False
    args = shlex.split(step("test-part", "Unit tests")["run"])
    assert "-x" not in args and "--maxfail=20" in args and "-rfE" in args


def run_unit_part(tmp_path, number):
    command = step("test-part", "Unit tests")["run"].replace("${{ matrix.part }}", str(number))
    args = shlex.split(command.replace("$RUNNER_TEMP", str(tmp_path)))
    return subprocess.run(
        [sys.executable, *args[args.index("-m") :]],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTEST_ADDOPTS": ""},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize("number, name", [(2, "a"), (3, "b")])
def test_failing_part_lists_both_failures_without_a_receipt(tmp_path, number, name):
    suite = tmp_path / "tests"
    suite.mkdir()
    # With part 1 reserved for extra work, two untimed files land in parts 2 and 3.
    for letter in "ab":
        (suite / f"test_invented_{letter}.py").write_text(
            "def test_first(): assert False\ndef test_second(): assert False\n"
        )
    result = run_unit_part(tmp_path, number)
    assert result.returncode == 1, result.stdout
    summary = result.stdout.partition("short test summary info")[2]
    for case in ("first", "second"):
        assert f"FAILED tests/test_invented_{name}.py::test_{case}" in summary
    assert not (tmp_path / "suite" / f"receipt-{number}.json").exists()


def test_verdict_fetches_only_the_validator_after_checking_parts():
    checkout = JOBS["test"]["steps"][1]
    assert checkout["uses"] == "actions/checkout@v4"
    assert checkout.get("with") == {
        "ref": "${{ github.sha }}",
        "sparse-checkout": "/scripts/ci/suite_parts.py",
        "sparse-checkout-cone-mode": False,
    }


def test_failure_survives_later_thread_timeout(tmp_path):
    suite = tmp_path / "tests"
    suite.mkdir()
    (suite / "test_timeout.py").write_text(
        "import pytest, time\n"
        "def test_first(): assert False, 'earlier assertion evidence'\n"
        "@pytest.mark.timeout(1)\ndef test_hang(): time.sleep(60)\n"
    )
    result = run_unit_part(tmp_path, 2)
    assert result.returncode == 1, result.stdout
    before, timeout, _ = result.stdout.partition("Timeout")
    assert timeout and "test_hang" in before, result.stdout
    assert "tests/test_timeout.py::test_first" in before
    assert "earlier assertion evidence" in before
    assert not (tmp_path / "suite/receipt-2.json").exists()


def test_collection_failure_runs_other_tests_and_stays_red(tmp_path):
    suite = tmp_path / "tests"
    suite.mkdir()
    (suite / "test_bad.py").write_text("raise ImportError('broken import evidence')\n")
    (suite / "test_good.py").write_text("def test_good(): pass\n")
    result = run_unit_part(tmp_path, 2)
    assert result.returncode == 1, result.stdout
    before, passed, _ = result.stdout.partition("tests/test_good.py::test_good PASSED")
    assert passed and "broken import evidence" in before, result.stdout
    assert "tests/test_bad.py" in before
    assert not (tmp_path / "suite/receipt-2.json").exists()


def test_failed_rerun_discards_previous_receipt(tmp_path):
    suite = tmp_path / "tests"
    suite.mkdir()
    (suite / "test_bad.py").write_text("def test_bad(): assert False\n")
    receipt = tmp_path / "suite/receipt-2.json"
    receipt.parent.mkdir()
    receipt.write_text('{"exit": 0}')
    assert run_unit_part(tmp_path, 2).returncode == 1
    assert not receipt.exists()


def test_isolated_files_run_after_failure_but_upload_requires_success():
    isolated = step("test-part", "Isolated eval and hook routing tests")
    assert isolated["if"] == "${{ !cancelled() && matrix.part == 1 }}"
    args = shlex.split(isolated["run"])
    assert "-x" not in args and "--maxfail=20" in args and "-rfE" in args
    assert "if" not in step("test-part", "Hand over what ran")


def test_part_one_can_run_after_full_collection_failure():
    assert step("test-part", "Full collection").get("id") == "collection"
    assert (
        step("test-part", "Unit tests")["if"] == "success() || (!cancelled() && steps.collection.outcome == 'failure')"
    )


def test_pair_part_owns_each_file_once(isolate_brainlayer_runtime_paths):
    times = {"a": 100, "b": 90, "c": 10, "d": 10, "solo": 5}
    files = [*times, "new"]
    serial = suite_parts.assign(files, 1, times)
    assert set(serial.values()) == {1}
    groups = suite_parts.pair_groups(files, times, {"solo"})
    assert groups == suite_parts.pair_groups(reversed(files), times, {"solo"})
    assert groups == {"left": ["a", "d"], "right": ["b", "c", "new"], "serial": ["solo"]}
    assert sorted(name for group in groups.values() for name in group) == sorted(files)

    def load(names):
        return sum(times.get(name, 1) for name in names)

    assert load(serial) == 216
    assert max(load(groups["left"]), load(groups["right"])) + load(groups["serial"]) == 115


def test_pair_receipts_reject_faults(isolate_brainlayer_runtime_paths):
    from copy import deepcopy

    plan = {"left": FULL[:4], "right": FULL[4:6], "serial": FULL[6:]}
    good = {
        role: dict(
            python="3.13",
            part=2,
            parts=4,
            run="fresh",
            worker=role,
            exit=0,
            ran=ids,
            plan=plan,
            seconds={},
            collection_errors=0,
        )
        for role, ids in plan.items()
    }
    for key, value in [
        ("run", "stale"),
        ("worker", "right"),
        ("part", 1),
        ("parts", 3),
        ("python", "3.12"),
        ("exit", 1),
        ("exit", 124),
        ("exit", -15),
        ("collection_errors", 1),
        ("ran", FULL[:4] + FULL[:1]),
        ("ran", FULL[:4] + ["extra"]),
        ("ran", FULL[2:4]),
        ("plan", {}),
        (None, None),
    ]:
        bad = deepcopy(good)
        if key is None:
            del bad["left"]
        else:
            bad["left"][key] = value
        with pytest.raises(ValueError):
            suite_parts.combine_pair(bad, "fresh", 2, 4)
    assert suite_parts.combine_pair(good, "fresh", 2, 4)["ran"] == FULL


def test_pair_pilot_is_explicit_and_private(tmp_path, monkeypatch):
    from scripts.ci import suite_pair

    unit = step("test-part", "Unit tests")
    assert (
        unit["env"]["CI_PAIR"]
        == "${{ github.event_name == 'workflow_dispatch' && inputs.pair_313 && matrix.python-version == '3.13' }}"
    )
    assert "python -m scripts.ci.suite_pair -m pytest tests/" in unit["run"]
    repo = tmp_path / "source"
    repo.mkdir()
    (repo / "sample").write_text("original")
    monkeypatch.chdir(repo)
    monkeypatch.setattr(suite_pair, "network_id", lambda: "123")
    root = tmp_path / "private"
    for role in suite_parts.ROLES:
        command = suite_pair.worker_command(root, role, "nonce", ["-m", "pytest"])
        assert command[0] == "bwrap" and "--unshare-all" in command
        assert "--tmpfs /tmp " in " ".join(command)
        assert command[command.index("--suite-receipt") + 1] == str(root / role / "worker.json")
        assert command[command.index("HOME") + 1] == str(root / role / "home")
        assert command[command.index("--bind") + 1] == str(root / role)
        copy = root / role / "repo/sample"
        assert copy.read_text() == "original" and not copy.samefile(repo / "sample")
        copy.write_text(role)
    assert (repo / "sample").read_text() == "original"


@pytest.mark.parametrize("role", ["single", "left", "right", "serial"])
def test_worker_selection_on_invented_suite(tmp_path, role):
    import shutil

    # Run one real selection with the same six files, without an inherited import path.
    suite = tmp_path / "tests"
    suite.mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers = embedding_model: exclusive file\n")
    ci = tmp_path / "scripts/ci"
    ci.mkdir(parents=True)
    for script in ["suite_part_plugin.py", "suite_parts.py", "suite_pair.py"]:
        shutil.copyfile(ROOT / "scripts/ci" / script, ci / script)
    weights = {"a": 100, "b": 90, "c": 10, "d": 10, "solo": 5}
    (ci / "suite_times.json").write_text(json.dumps({f"tests/test_{k}.py": v for k, v in weights.items()}))
    for name in [*weights, "new"]:
        mark = "@pytest.mark.embedding_model\n" if name == "solo" else ""
        (suite / f"test_{name}.py").write_text(f"import pytest\n{mark}def test_one(): pass\ndef test_two(): pass\n")
    options = [] if role == "single" else ["--pair-run", "fresh", "--pair-worker", role]
    receipt = tmp_path / "result.json"
    child_env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "CI_PAIR", "PYTEST_ADDOPTS"}}
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.ci.suite_pair",
            "-m",
            "pytest",
            "tests/",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "scripts.ci.suite_part_plugin",
            "--suite-part",
            "1/1",
            "--suite-receipt",
            str(receipt),
            *options,
        ],
        cwd=tmp_path,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "startup " in result.stdout and "collection " in result.stdout
    data = json.loads(receipt.read_text())
    names = {"single": [*weights, "new"], "left": ["a", "d"], "right": ["b", "c", "new"], "serial": ["solo"]}
    assert sorted(data["ran"]) == sorted(
        f"tests/test_{name}.py::test_{case}" for name in names[role] for case in ["one", "two"]
    )
    if role != "single":
        assert data["worker"] == role and data["plan"][role] == data["ran"]
    print(result.stdout)


def test_pair_setup(isolate_brainlayer_runtime_paths):
    steps = JOBS["test-part"]["steps"]
    setup = step("test-part", "Prepare paired workers")
    assert steps.index(setup) < steps.index(step("test-part", "Unit tests"))
    gate = "github.event_name == 'workflow_dispatch' && inputs.pair_313 && matrix.python-version == '3.13'"
    assert setup["if"] == gate
    assert step("test-part", "Unit tests")["env"]["CI_PAIR"] == "${{ " + gate + " }}"
    assert "--seconds 1500 --label ci-unit" in step("test-part", "Unit tests")["run"]
    assert setup["run"].splitlines() == [
        "sudo apt-get install -y bubblewrap",
        "sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0",
        "bwrap --unshare-all --die-with-parent --ro-bind / / -- /bin/true",
    ]
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert workflow[True]["workflow_dispatch"]["inputs"]["pair_313"]["default"] is False
    for job in JOBS.values():
        for other in job.get("steps", []):
            if other is not setup:
                assert not any(word in other.get("run", "") for word in ("bubblewrap", "userns", "bwrap "))


def test_pair_marker_contract(isolate_brainlayer_runtime_paths):
    from types import SimpleNamespace

    from scripts.ci.suite_part_plugin import SuitePart

    def marker(name):
        assert name == "embedding_model"
        return None

    plugin = SuitePart.__new__(SuitePart)
    plugin.part = plugin.parts = 1
    plugin.worker = "serial"
    items = [SimpleNamespace(nodeid=f"tests/{x}.py::test", get_closest_marker=marker) for x in "cba"]
    config = SimpleNamespace(hook=SimpleNamespace(pytest_deselected=lambda items: None))
    plugin.pytest_collection_modifyitems(config, items)
    assert [item.nodeid for item in items] == ["tests/a.py::test"]


@pytest.fixture
def pilot(tmp_path, monkeypatch, isolate_brainlayer_runtime_paths):
    from scripts.ci import suite_pair

    monkeypatch.setenv("CI_PAIR", "true")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("CI_PAIR_ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "version_info", (3, 13))
    monkeypatch.setattr(suite_pair.shutil, "which", lambda name: name)
    output = tmp_path / "result.json"
    output.write_text("stale")

    def launch():
        suite_pair.main(["-m", "pytest", "--suite-part", "1/4", "--suite-receipt", str(output)])

    return launch, output


def test_pair_startup(pilot, monkeypatch):
    from scripts.ci import suite_pair

    launch, output = pilot
    monkeypatch.setattr(suite_pair, "worker_command", lambda *args: pytest.fail("prepared a worker"))
    with pytest.raises(RuntimeError, match="model cache"):
        launch()
    assert not output.exists()
    monkeypatch.setenv("GITHUB_ACTIONS", "false")
    with pytest.raises(RuntimeError, match="hosted Python"):
        launch()
    monkeypatch.setattr(suite_pair, "network_id", lambda: "same")
    with pytest.raises(RuntimeError, match="isolation failed"):
        suite_pair.main(["--inside", "same", "0"])


@pytest.mark.parametrize("failure", ["serial", "right", "missing"])
def test_pair_launch(pilot, monkeypatch, capsys, failure):
    from scripts.ci import suite_pair

    launch, output = pilot
    (Path.home() / ".cache/huggingface").mkdir(parents=True, exist_ok=True)
    events = []
    logs = []

    def command(root, role, run, args):
        (root / role).mkdir()
        return [role]

    class Worker:
        code = None

        def __init__(self, cmd, stdout=None, stderr=None):
            self.role = cmd[0]
            events.append(self.role)
            if stdout is not None:
                assert stderr == subprocess.STDOUT
                logs.append(stdout.name)
                stdout.write(f"first {self.role}\nlast {self.role}\n".encode())

        def wait(self):
            events.append("end " + self.role)
            self.code = int(self.role == failure)
            return self.code

        def poll(self):
            return self.code

    monkeypatch.setattr(suite_pair, "worker_command", command)
    monkeypatch.setattr(subprocess, "Popen", Worker)
    with pytest.raises(FileNotFoundError if failure == "missing" else RuntimeError):
        launch()
    assert not output.exists()
    assert events == ["serial", "end serial", "left", "right", "end left", "end right"]
    assert len(set(logs)) == 3
    stream = capsys.readouterr().out
    for role in ("serial", "left", "right"):
        _, found, stream = stream.partition(f"first {role}\nlast {role}\n")
        assert found


@pytest.mark.parametrize("cancel", [False, True])
def test_pair_timeout(tmp_path, monkeypatch, capsys, isolate_brainlayer_runtime_paths, cancel):
    from types import SimpleNamespace

    from scripts.ci import run_with_deadline as deadline
    from scripts.ci.suite_part_plugin import SuitePart

    monkeypatch.setenv("CI_PAIR", "true")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    stopped = []

    def spawn(*args, **kwargs):
        root = Path(kwargs["env"]["CI_PAIR_ROOT"])
        for role in ("left", "right"):
            work = root / role
            work.mkdir()
            plugin = SuitePart.__new__(SuitePart)
            plugin.worker = role
            plugin.receipt = work / "worker.json"
            plugin.ran = []
            plugin.pytest_runtest_logstart(f"tests/{role}.py::test_it")
            (root / f"{role}.log").write_text(f"first failure {role}\n")
        return SimpleNamespace(stdout=SimpleNamespace(fileno=lambda: 0))

    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(deadline.os, "read", lambda *args: b"")
    monkeypatch.setattr(deadline, "_wait_leader", lambda *args, **kwargs: False)
    monkeypatch.setattr(deadline, "_stop_group", lambda child, sig, *args: stopped.append(sig))
    args = SimpleNamespace(label="ci-unit", seconds=1500, grace=5)
    pending = [deadline.signal.SIGINT] if cancel else []
    assert deadline._run(args, ["fake"], pending) == (130 if cancel else 124)
    assert stopped == [deadline.signal.SIGINT if cancel else deadline.signal.SIGTERM]
    captured = capsys.readouterr()
    assert "left: tests/left.py" in captured.err and "right: tests/right.py" in captured.err
    assert "first failure left" in captured.out and "first failure right" in captured.out
