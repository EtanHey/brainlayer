"""Exercise the launchd workflow's policy gate with real pytest outcomes."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
POLICY_TESTS = (
    "tests/test_supervisor_jobs.py::test_control_plane_policy_is_foreground_in_real_child",
    "tests/test_supervisor_child.py::test_real_child_has_file_limit_nice_background_and_io_policy",
    "tests/test_supervisor_child.py::test_observability_reader_is_nice_but_not_io_throttled",
)


@pytest.fixture
def jobs():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def test_launchd_filter_covers_service_supervisor(jobs):
    changes = jobs["changes"]
    step = next(step for step in changes["steps"] if step.get("id") == "filter")
    assert step["uses"].startswith("dorny/paths-filter@")
    assert "src/brainlayer/service_supervisor.py" in yaml.safe_load(step["with"]["filters"])["launchd"]
    assert changes["outputs"]["launchd"] == "${{ steps.filter.outputs.launchd }}"
    assert jobs["launchd"]["if"] == "needs.changes.outputs.launchd == 'true'"


@pytest.mark.parametrize(
    ("outcome", "fixture_body", "summary", "exit_code"),
    [
        ("pass", "pass", "3 passed", 0),
        ("skip", 'pytest.skip("policy fixture deliberately skipped")', "2 passed, 1 skipped", 1),
        ("fail", 'pytest.fail("policy fixture deliberately failed")', "1 failed, 2 passed", 1),
    ],
)
def test_macos_policy_step_requires_every_drill(jobs, tmp_path, outcome, fixture_body, summary, exit_code):
    job = jobs["launchd"]
    assert job["runs-on"].startswith("macos")
    step = next(step for step in job["steps"] if POLICY_TESTS[0] in step.get("run", ""))
    assert all(node in step["run"] for node in POLICY_TESTS)

    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").touch()
    # Main's combined command also collects the watchdog file.
    (tmp_path / "tests/test_fleet_watchdog.py").touch()
    for index, node in enumerate(POLICY_TESTS):
        path, name = node.split("::")
        body = fixture_body if index == 0 else "pass"
        with (tmp_path / path).open("a", encoding="utf-8") as file:
            file.write(f"\nimport pytest\n\ndef {name}():\n    {body}\n")

    env = os.environ.copy()
    env.update(step.get("env", {}))
    env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env["PATH"]))
    env["RUNNER_TEMP"] = str(tmp_path)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = result.stdout + result.stderr
    print(f"{outcome} fixture, workflow shell exit {result.returncode}\n{output}")
    assert summary in output
    assert result.returncode == exit_code, output
    if outcome == "skip":
        assert f"Required macOS policy test skipped: {POLICY_TESTS[0].split('::')[1]}" in output
    elif outcome == "fail":
        assert "policy fixture deliberately failed" in output
