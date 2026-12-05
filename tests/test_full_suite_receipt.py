"""Exercise receipt reuse through the real runner and miniature real pytest suite."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _clean_git_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], env=_clean_git_env(), text=True).strip()


@pytest.fixture
def lane(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts" / "ci").mkdir(parents=True)
    (repo / "tests").mkdir()
    script = (ROOT / "scripts/run_tests.sh").read_text()
    base = os.environ.get("RECEIPT_TEST_BASE")
    if base:
        script = git(ROOT, "show", f"{base}:scripts/run_tests.sh")
    (repo / "scripts/run_tests.sh").write_text(script)
    helper = (ROOT / "scripts/ci/full_suite_receipt.py").read_text()
    if base:
        helper = git(ROOT, "show", f"{base}:scripts/ci/full_suite_receipt.py")
    (repo / "scripts/ci/full_suite_receipt.py").write_text(helper)
    (repo / "tests/test_think_recall_integration.py").write_text("""import os
from pathlib import Path

class TestMCPToolCount:
    def test_registration(self):
        pass

def test_full_execution():
    p = Path(os.environ["SUITE_CALLS"])
    with p.open("a") as stream:
        stream.write("full\\n")
    if os.environ.get("SUITE_EVENTS"):
        if os.environ.get("SUITE_UNIT_PID"):
            Path(os.environ["SUITE_UNIT_PID"]).write_text(str(os.getpid()))
        with open(os.environ["SUITE_EVENTS"], "w") as events:
            events.write("unit\\n")
        release_path = os.environ["SUITE_RELEASE"]
        if os.environ.get("SUITE_RELEASE_FIRST") and len(p.read_text().splitlines()) == 1:
            release_path = os.environ["SUITE_RELEASE_FIRST"]
        with open(release_path, "rb", buffering=0) as release:
            assert release.read(1) == b"x"
    if os.environ.get("SUITE_EXECUTABLE"):
        import sys
        Path(os.environ["SUITE_EXECUTABLE"]).write_text(sys.executable)
    if os.environ.get("IMPORT_LOG"):
        import brainlayer
        with open(os.environ["IMPORT_LOG"], "a") as stream:
            stream.write(brainlayer.__file__ + "\\n")
    assert os.environ.get("SUITE_FAIL") != "1"
    if os.environ.get("SUITE_FAIL_FIRST"):
        assert len(p.read_text().splitlines()) != 1
    if os.environ.get("SUITE_SIGNAL"):
        import signal
        os.kill(os.getpid(), signal.SIGTERM)
""")
    (repo / "pytest.ini").write_text("[pytest]\n")
    (repo / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n.venv/\n")
    git(repo, "init", "-q", "-b", "main")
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
        "fixture",
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GIT_", "BRAINLAYER_PREPUSH", "BRAINLAYER_CHANGED_FILES", "PYTEST_"))
        and k not in ("CI", "GITHUB_ACTIONS", "BRAINLAYER_TEST_ROOT")
    }
    env.update(
        HOME=str(tmp_path / "home"),
        BRAINLAYER_USE_UV="0",
        BRAINLAYER_PREPUSH="1",
        BRAINLAYER_PREPUSH_SCOPE="full",
        SUITE_CALLS=str(tmp_path / "calls"),
    )
    return repo, env


def run(lane, expected=0, **changes):
    repo, env = lane
    result = subprocess.run(
        ["bash", str(repo / "scripts/run_tests.sh")],
        env={**env, **changes},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == (1 if changes.get("SUITE_FAIL") == "1" else expected), result.stdout + result.stderr
    return result.stdout


def calls(lane):
    return Path(lane[1]["SUITE_CALLS"]).read_text().splitlines()


def receipts(lane):
    return list(
        (
            Path(git(lane[0], "rev-parse", "--path-format=absolute", "--git-common-dir")) / "brainlayer-full-suite-v1"
        ).glob("*.json")
    )


def test_repeat_reuses_full_suite_but_reruns_registration(lane):
    run(lane)
    output = run(lane)
    assert "PASS: pytest MCP tool registration" in output
    assert calls(lane) == ["full"], output
    assert "REUSE: proven local full pytest suite" in output
    assert len(receipts(lane)) == 1


def test_identical_tree_detached_worktree_reuses(lane, tmp_path):
    run(lane)
    other = tmp_path / "detached"
    git(lane[0], "worktree", "add", "--detach", str(other), "HEAD")
    try:
        output = run((other, lane[1]))
        assert calls(lane) == ["full"]
        assert "REUSE: proven local full pytest suite" in output
    finally:
        git(lane[0], "worktree", "remove", str(other))


def test_changed_tree_runs_again(lane):
    run(lane)
    (lane[0] / "change.txt").write_text("new tree")
    git(lane[0], "add", ".")
    git(
        lane[0],
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.test",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-qm",
        "changed",
    )
    assert "REUSE:" not in run(lane)
    assert calls(lane) == ["full", "full"]


def test_legacy_timestamp_is_not_passing_evidence(lane):
    common = Path(git(lane[0], "rev-parse", "--path-format=absolute", "--git-common-dir"))
    legacy = common / "brainlayer-prepush-cache"
    legacy.mkdir()
    (legacy / (git(lane[0], "rev-parse", "HEAD^{tree}") + ".full.ok")).write_text("2026-12-04T00:00:00Z\n")
    output = run(lane)
    assert "PASS: pytest MCP tool registration" in output
    assert calls(lane) == ["full"]


@pytest.mark.parametrize("kind", ["malformed", "tampered", "stale", "failed", "partial", "untrusted", "missing"])
def test_invalid_evidence_runs_suite(lane, kind):
    run(lane)
    path = receipts(lane)[0]
    data = json.loads(path.read_text())
    if kind == "malformed":
        path.write_text("interrupted write")
    elif kind == "missing":
        path.unlink()
    else:
        payload = data["payload"]
        if kind == "stale":
            payload["completed_at"] = 0
        elif kind == "failed":
            payload["result"] = "failed"
        elif kind == "partial":
            payload["identity"]["suite"] = "partial"
        elif kind == "untrusted":
            payload["identity"]["trust"] = "pull_request"
        else:
            data["mac"] = "0" * 64
        if kind != "tampered":
            # Authenticate semantic-invalid evidence so these cases exercise
            # freshness/result/identity validation, not merely the MAC check.
            common = git(lane[0], "rev-parse", "--path-format=absolute", "--git-common-dir")
            key_path = (
                Path(lane[1]["HOME"]) / ".cache/brainlayer/suite-keys" / hashlib.sha256(common.encode()).hexdigest()
            )
            body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            data["mac"] = hmac.digest(key_path.read_bytes(), body, "sha256").hex()
        path.write_text(json.dumps(data))
    assert "REUSE:" not in run(lane)
    assert calls(lane) == ["full", "full"]


@pytest.mark.parametrize(
    "change",
    [
        {"CI": "true"},
        {"BRAINLAYER_PREPUSH_TREE_HASH": "pretend"},
        {"PYTEST_ADDOPTS": "-k test_registration"},
        {"BRAINLAYER_PYTEST_MARK_EXPR": "not live"},
    ],
)
def test_incompatible_context_does_not_reuse(lane, change):
    run(lane)
    assert "REUSE:" not in run(lane, **change)


def test_dirty_tree_does_not_reuse_or_publish(lane):
    run(lane)
    (lane[0] / "tests/extra.py").write_text("# untracked")
    assert "REUSE:" not in run(lane)
    assert calls(lane) == ["full", "full"]


def test_failed_suite_never_publishes(lane):
    run(lane, SUITE_FAIL="1")
    assert not receipts(lane)
    assert "REUSE:" not in run(lane)
    assert calls(lane) == ["full", "full"]


def test_cancelled_suite_never_publishes(lane):
    run(lane, expected=143, SUITE_SIGNAL="1")
    assert not receipts(lane)
    assert "REUSE:" not in run(lane)


def test_partial_suite_never_publishes(lane):
    run(
        lane, BRAINLAYER_PREPUSH_SCOPE="changed-only", BRAINLAYER_CHANGED_FILES="tests/test_think_recall_integration.py"
    )
    assert not receipts(lane)
    assert "REUSE:" not in run(lane)


def test_ancillary_failure_never_publishes(lane):
    repo, _ = lane
    directory = repo / "tests/regression"
    directory.mkdir()
    (directory / "failure.sh").write_text("exit 1\n")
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
        "failing ancillary gate",
    )
    run(lane, expected=1)
    assert not receipts(lane)
    run(lane, expected=1)
    assert calls(lane) == ["full", "full"]


def test_new_heavy_admission_can_reuse(lane):
    run(lane, GOLEMS_HEAVY_SUITE_HELD="101", GOLEMS_HEAVY_SUITE_ID="first", GOLEMS_HEAVY_RUN_ID="first")
    output = run(lane, GOLEMS_HEAVY_SUITE_HELD="202", GOLEMS_HEAVY_SUITE_ID="second", GOLEMS_HEAVY_RUN_ID="second")
    assert "REUSE:" in output
    assert calls(lane) == ["full"]


def test_behavior_environment_change_runs_again(lane):
    run(lane)
    assert "REUSE:" not in run(lane, SUITE_FAIL="1")
    assert calls(lane) == ["full", "full"]


def test_cached_unit_reruns_isolated_and_shell(lane):
    repo, env = lane
    env["ANCILLARY_CALLS"] = str(repo.parent / "ancillary-calls")
    (repo / "tests/test_eval_framework.py").write_text("""import os
from pathlib import Path
def test_isolated():
    with Path(os.environ["ANCILLARY_CALLS"]).open("a") as stream:
        stream.write("isolated\\n")
""")
    directory = repo / "tests/regression"
    directory.mkdir()
    (directory / "record.sh").write_text('echo shell >> "$ANCILLARY_CALLS"\n')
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
        "ancillary gates",
    )
    run(lane)
    output = run(lane)
    assert "REUSE:" in output
    assert calls(lane) == ["full"]
    assert Path(env["ANCILLARY_CALLS"]).read_text().splitlines() == ["isolated", "shell"] * 2
