"""Contract tests for scripts/run_tests.sh."""

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "run_tests.sh"
HOOK_PATH = Path(__file__).resolve().parent.parent / ".githooks" / "pre-push"
GATE_RUNNER_PATH = Path(__file__).resolve().parent.parent / "scripts" / "ci" / "run_with_deadline.py"


def _write_executable(path: Path, contents: str) -> None:
    path.write_text(contents)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _make_stub_bin(tmp_path: Path, *, pytest_exit: int, bun_exit: int | None) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    pytest_log = tmp_path / "pytest.log"
    bun_log = tmp_path / "bun.log"

    _write_executable(
        bin_dir / "pytest",
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'echo "$*" >> "$PYTEST_LOG"',
                f"exit {pytest_exit}",
                "",
            ]
        ),
    )

    if bun_exit is not None:
        _write_executable(
            bin_dir / "bun",
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    'echo "$*" >> "$BUN_LOG"',
                    f"exit {bun_exit}",
                    "",
                ]
            ),
        )

    return pytest_log, bun_log


def _expose_pytest_stub_as_module(tmp_path: Path, env: dict[str, str]) -> None:
    """Use the same argument recorder for PATH pytest and the full suite's python -m pytest."""
    directory = tmp_path / "bin"
    (directory / "pytest.py").write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "stub = str(Path(__file__).with_name('pytest'))\n"
        "os.execv(stub, [stub, *sys.argv[1:]])\n"
    )
    paths = [str(directory)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)


# By PREFIX, not by name: the enumerated list went stale the moment #775 added
# BRAINLAYER_PREPUSH_TAG downstream, and a `git push origin vX` -- which is exactly when the hook
# exports it -- then failed its own gate, because three tests below measured the ambient tag branch
# instead of the branch they built. Anything in these two families is the AMBIENT push's business;
# a test that wants one sets it explicitly after this call.
# GOLEMS_HEAVY_TIMEOUT_SECONDS: a real tag push exports it into this very suite (#1675 review).
_SCRUBBED_ENV_PREFIXES = ("BRAINLAYER_CHANGED_FILES", "BRAINLAYER_PREPUSH", "GOLEMS_HEAVY_TIMEOUT_SECONDS")


def _script_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GOLEMS_HEAVY_SUITE_HELPER"] = os.devnull  # Never queue synthetic suites on the fleet lock.
    for key in [key for key in env if key.startswith(_SCRUBBED_ENV_PREFIXES)]:
        env.pop(key, None)
    # An inherited GIT_DIR/GIT_WORK_TREE overrides the cwd, so a script copied OUTSIDE a repo would
    # still find one and the detection-failure path would never be reached.
    for key in [key for key in env if key.startswith("GIT_")]:
        env.pop(key, None)
    return env


def _clean_git_env() -> dict[str, str]:
    # Same guard as tests/test_build_sha.py: an inherited GIT_DIR/GIT_WORK_TREE OVERRIDES `-C`, so
    # these fixture repos would answer for the real checkout and the scope paths would never be
    # exercised as written.
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=_clean_git_env())


def _repo_with_an_empty_head_commit(tmp_path: Path) -> Path:
    """A real repo where `git diff HEAD~1...HEAD` succeeds and names nothing.

    This is the ONLY honest "nothing changed": git ran, git answered, and the answer was empty.
    """
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    _git(repo.parent, "init", "-q", "-b", "main", str(repo))
    _git(repo, "config", "user.email", "fixture@example.com")
    _git(repo, "config", "user.name", "Fixture User")
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "seed.txt")
    _git(repo, "commit", "-qm", "seed")
    _git(repo, "commit", "-qm", "empty", "--allow-empty")
    (repo / "scripts" / "run_tests.sh").write_text(SCRIPT_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return repo


def _script_outside_a_repo(outside_repo_dir: Path) -> Path:
    """A copy of the script whose ROOT_DIR is not a git work tree.

    `changed_files()` resolves the changed set from git when `BRAINLAYER_CHANGED_FILES` is unset;
    running the real script from the repo can never exercise the path where that fails.
    """
    scripts_dir = outside_repo_dir / "scripts"
    scripts_dir.mkdir()
    copied = scripts_dir / "run_tests.sh"
    copied.write_text(SCRIPT_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return copied


def _rev_parse(repo: Path, rev: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", rev], text=True, env=_clean_git_env()).strip()


def _repo_with_two_tags(tmp_path: Path) -> Path:
    """A repo tagged twice, with one mapped source file changed between the tags.

    A tag push is the one ref that has no branch to diff against, so the fixture has to carry
    real tags: the range this exercises is `previous tag..tag`, not `origin/main...HEAD`.
    """
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    _git(repo.parent, "init", "-q", "-b", "main", str(repo))
    _git(repo, "config", "user.email", "fixture@example.com")
    _git(repo, "config", "user.name", "Fixture User")
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "seed.txt")
    _git(repo, "commit", "-qm", "seed")
    _git(repo, "tag", "v1.0.0")
    watcher = repo / "src" / "brainlayer" / "watcher.py"
    watcher.parent.mkdir(parents=True)
    watcher.write_text("# fixture\n", encoding="utf-8")
    _git(repo, "add", "src/brainlayer/watcher.py")
    _git(repo, "commit", "-qm", "watcher change")
    _git(repo, "tag", "v1.1.0")
    # One more commit AFTER the tag, touching a DIFFERENT mapped module. Without it the fallback
    # `HEAD~1...HEAD` diff names the same file as the tag range, and a test asserting the range
    # was honoured would pass on the fallback -- green for the wrong reason.
    index_new = repo / "src" / "brainlayer" / "index_new.py"
    index_new.write_text("# fixture\n", encoding="utf-8")
    _git(repo, "add", "src/brainlayer/index_new.py")
    _git(repo, "commit", "-qm", "post-tag change")
    (repo / "scripts" / "run_tests.sh").write_text(SCRIPT_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return repo


def _install_pre_push_hook(repo: Path, tmp_path: Path) -> Path:
    """The real hook over a run_tests.sh stub that records the scope env it was handed."""
    env_log = tmp_path / "hook-env.log"
    _write_executable(
        repo / "scripts" / "run_tests.sh",
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "{",
                '  echo "PREPUSH=${BRAINLAYER_PREPUSH:-<unset>}"',
                '  echo "SCOPE=${BRAINLAYER_PREPUSH_SCOPE:-<unset>}"',
                '  echo "RANGE=${BRAINLAYER_CHANGED_FILES_RANGE:-<unset>}"',
                '  echo "FILES=${BRAINLAYER_CHANGED_FILES:-<unset>}"',
                '  echo "TAG=${BRAINLAYER_PREPUSH_TAG:-<unset>}"',
                '  echo "GIT_DIR=${GIT_DIR:-<unset>}"',
                '  echo "GIT_INDEX_FILE=${GIT_INDEX_FILE:-<unset>}"',
                '  echo "GIT_WORK_TREE=${GIT_WORK_TREE:-<unset>}"',
                '  echo "GIT_COMMON_DIR=${GIT_COMMON_DIR:-<unset>}"',
                '} >> "$HOOK_ENV_LOG"',
                "exit 0",
                "",
            ]
        ),
    )
    hook = repo / ".githooks" / "pre-push"
    hook.parent.mkdir(parents=True)
    hook.write_text(HOOK_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    runner = repo / "scripts" / "ci" / "run_with_deadline.py"
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text(GATE_RUNNER_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    # Scope tests isolate the hosted gate; test_crash_sweep_gate exercises its failure paths.
    (runner.parent / "crash_sweep_gate.py").write_text(
        "import os, sys\nraise SystemExit(int(os.environ.get('FIXTURE_SWEEP_EXIT', '0')))\n"
    )
    return env_log


def _repo_with_the_pre_push_hook(tmp_path: Path) -> tuple[Path, Path]:
    repo = _repo_with_two_tags(tmp_path)
    return repo, _install_pre_push_hook(repo, tmp_path)


def _repo_with_a_pre_release_tag_between_releases(tmp_path: Path) -> tuple[Path, Path]:
    """v1.0.0 -> v1.1.0-rc1 -> v1.1.0: the predecessor `--match 'v*'` alone would wrongly pick."""
    repo = _tagged_release_line(tmp_path, middle_tag="v1.1.0-rc1")
    return repo, _install_pre_push_hook(repo, tmp_path)


def _repo_with_annotated_tags(tmp_path: Path) -> tuple[Path, Path]:
    """Both releases as tag OBJECTS, the way `git tag -a` writes a real release."""
    repo = _tagged_release_line(tmp_path, annotated=True)
    return repo, _install_pre_push_hook(repo, tmp_path)


def _tagged_release_line(tmp_path: Path, *, middle_tag: str = "nightly", annotated: bool = False) -> Path:
    """seed(v1.0.0) -> watcher change(middle_tag) -> index change(v1.1.0), scripts/ populated."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    _git(repo.parent, "init", "-q", "-b", "main", str(repo))
    _git(repo, "config", "user.email", "fixture@example.com")
    _git(repo, "config", "user.name", "Fixture User")

    def _tag(name: str) -> None:
        if annotated:
            _git(
                repo,
                "-c",
                "user.email=fixture@example.com",
                "-c",
                "user.name=Fixture User",
                "tag",
                "-a",
                name,
                "-m",
                name,
            )
        else:
            _git(repo, "tag", name)

    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "seed.txt")
    _git(repo, "commit", "-qm", "seed")
    _tag("v1.0.0")
    watcher = repo / "src" / "brainlayer" / "watcher.py"
    watcher.parent.mkdir(parents=True)
    watcher.write_text("# fixture\n", encoding="utf-8")
    _git(repo, "add", "src/brainlayer/watcher.py")
    _git(repo, "commit", "-qm", "watcher change")
    _git(repo, "tag", middle_tag)
    index_new = repo / "src" / "brainlayer" / "index_new.py"
    index_new.write_text("# fixture\n", encoding="utf-8")
    _git(repo, "add", "src/brainlayer/index_new.py")
    _git(repo, "commit", "-qm", "index change")
    _tag("v1.1.0")
    (repo / "scripts" / "run_tests.sh").write_text(SCRIPT_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return repo


def _repo_with_a_non_release_tag_between_releases(tmp_path: Path) -> tuple[Path, Path]:
    """v1.0.0 -> `nightly` -> v1.1.0, so the nearest ANY-name tag is not the previous release.

    `git describe --tags --abbrev=0 <tag>^` answers with the nearest reachable tag of any name, so
    an intervening nightly/rc/checkpoint on the release line silently starts the range there and
    the commits between the real previous v* and that tag are never mapped. Fail-open, on a gate.
    """
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    _git(repo.parent, "init", "-q", "-b", "main", str(repo))
    _git(repo, "config", "user.email", "fixture@example.com")
    _git(repo, "config", "user.name", "Fixture User")
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "seed.txt")
    _git(repo, "commit", "-qm", "seed")
    _git(repo, "tag", "v1.0.0")
    watcher = repo / "src" / "brainlayer" / "watcher.py"
    watcher.parent.mkdir(parents=True)
    watcher.write_text("# fixture\n", encoding="utf-8")
    _git(repo, "add", "src/brainlayer/watcher.py")
    _git(repo, "commit", "-qm", "watcher change")
    _git(repo, "tag", "nightly")
    index_new = repo / "src" / "brainlayer" / "index_new.py"
    index_new.write_text("# fixture\n", encoding="utf-8")
    _git(repo, "add", "src/brainlayer/index_new.py")
    _git(repo, "commit", "-qm", "index change")
    _git(repo, "tag", "v1.1.0")
    return repo, _install_pre_push_hook(repo, tmp_path)


def _run_hook(
    repo: Path, env_log: Path, stdin: str, *, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = _script_env()
    env["HOOK_ENV_LOG"] = str(env_log)
    env.update(extra_env or {})
    return subprocess.run(  # noqa: S603 - fixture hook, returncode asserted by callers
        ["bash", str(repo / ".githooks" / "pre-push"), "origin", "git@example.invalid:fixture.git"],
        cwd=repo,
        input=stdin,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_run_tests_aggregates_exit_codes_and_keeps_running(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "fixture.test.ts").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=2, bun_exit=4)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 6
    assert pytest_log.read_text().strip()
    assert bun_log.read_text().strip()


def test_run_tests_passes_per_test_timeout_to_every_pytest_invocation(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")
    pytest_log, _ = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=None)
    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["PYTEST_LOG"] = str(pytest_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0, result.stdout + result.stderr
    calls = pytest_log.read_text().splitlines()
    assert calls
    assert all("--timeout=300 --timeout-method=thread" in call for call in calls)


def test_gate_deadline_names_a_stuck_test_and_fails_boundedly() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(GATE_RUNNER_PATH),
            "--seconds",
            "0.2",
            "--label",
            "pre-push",
            "--",
            sys.executable,
            "-u",
            "-c",
            "import time; print('tests/test_arbitration.py::test_stuck ', end='', flush=True); time.sleep(60)",
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 124
    assert "tests/test_arbitration.py::test_stuck" in result.stderr
    assert "push blocked" in result.stderr


def test_run_tests_skips_bun_when_no_typescript_tests_exist(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    assert pytest_log.read_text().strip()
    assert not bun_log.exists()


def test_run_tests_executes_regression_shell_scripts(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    regression_root = test_root / "regression"
    regression_root.mkdir(parents=True)
    (test_root / "fixture.test.ts").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    shell_log = tmp_path / "shell.log"
    _write_executable(
        regression_root / "test_fixture.sh",
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'echo "ran" >> "$SHELL_LOG"',
                "exit 0",
                "",
            ]
        ),
    )

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)
    env["SHELL_LOG"] = str(shell_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    assert shell_log.read_text().strip() == "ran"


@pytest.mark.parametrize(
    "module",
    (
        "launchd_consolidation",
        "launchd_revert",
        "migration_journal",
        "migration_runtime",
        "migration_custody",
        "policy_reconcile",
    ),
)
@pytest.mark.parametrize(
    "missing",
    (
        None,
        "test_launchd_consolidation_recovery.py",
        "test_launchd_revert_crash.py",
        "test_launchd_policy_reconcile.py",
    ),
)
def test_changed_only_transaction_sources_require_both_complete_sweeps(tmp_path: Path, module, missing) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    suites = (
        "test_launchd_consolidation_recovery.py",
        "test_launchd_revert_crash.py",
        "test_launchd_policy_reconcile.py",
    )
    for name in (*suites, f"test_{module}.py", "test_think_recall_integration.py"):
        if name != missing:
            (test_root / name).write_text("test placeholder\n")
    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env.update(
        PATH=f"{tmp_path / 'bin'}:{env['PATH']}",
        BRAINLAYER_TEST_ROOT=str(test_root),
        BRAINLAYER_USE_UV="0",
        BRAINLAYER_PREPUSH="1",
        BRAINLAYER_PREPUSH_SCOPE="changed-only",
        BRAINLAYER_CHANGED_FILES=f"src/brainlayer/{module}.py",
        PYTEST_LOG=str(pytest_log),
        BUN_LOG=str(bun_log),
    )
    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    unit = pytest_log.read_text().splitlines()[0]
    assert "crash_sweep" not in unit  # The local marker expression must retain the sweeps.
    if missing:
        assert "mapped tests plus fixed smoke" in result.stdout
        assert f"{test_root}/ -v" not in unit
    else:
        assert all(str(test_root / name) in unit for name in suites)
        assert module == "policy_reconcile" or str(test_root / f"test_{module}.py") in unit
        assert f"{test_root}/ -v" not in unit


def test_scoped_gate_rejects_an_undecided_insert_in_a_mapped_module(tmp_path: Path) -> None:
    tests = tmp_path / "tests"
    fixtures = tests / "fixtures/personal_numbers"
    shutil.copytree(SCRIPT_PATH.parents[1] / "tests/fixtures/personal_numbers", fixtures)
    shutil.copy2(SCRIPT_PATH.parents[1] / "tests/test_number_mask.py", tests)
    inventory = fixtures / "writers.json"
    writers = json.loads(inventory.read_text())
    writers["decisions"] = {}
    inventory.write_text(json.dumps(writers))
    module = tmp_path / "src/brainlayer/new_writer.py"
    module.parent.mkdir(parents=True)
    module.write_text('SQL = "INSERT INTO notes VALUES (?)"\n')
    (tests / "test_new_writer.py").write_text("def test_owner(): pass\n")
    env, log = _cli_root_env(tmp_path, tests)
    env["BRAINLAYER_CHANGED_FILES"] = str(module.relative_to(tmp_path))
    assert _run_cli_root_script(env).returncode == 0
    unit = log.read_text().splitlines()[0]
    assert "test_new_writer.py" in unit
    guard = f"{tests}/test_number_mask.py::test_every_table_a_file_writes_has_a_decision"
    assert guard in unit
    # Execute the selected node against the miniature source tree and empty decisions.
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", guard], capture_output=True, text=True, env=env)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "new_writer.py notes" in result.stdout


@pytest.mark.parametrize("directory", ["hooks", "scripts/nested", "src/brainlayer"])
@pytest.mark.parametrize("operation", ["delete", "rename"])
def test_scoped_gate_scans_removed_writers(tmp_path, directory, operation):
    repo = _repo_with_an_empty_head_commit(tmp_path)
    writer = repo / directory / "old writer.py"
    writer.parent.mkdir(parents=True, exist_ok=True)
    writer.write_text("pass\n")
    _git(repo, "add", directory)
    _git(repo, "commit", "-qm", "add writer")
    if operation == "rename":
        writer.rename(repo / "outside.py")
    else:
        writer.unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", operation)
    tests = repo / "tests"
    tests.mkdir()
    env, log = _cli_root_env(tmp_path, tests)
    del env["BRAINLAYER_CHANGED_FILES"]
    result = subprocess.run(["bash", str(repo / "scripts/run_tests.sh")], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_number_mask.py::test_every_table_a_file_writes_has_a_decision" in log.read_text()
    if directory == "src/brainlayer":
        assert "unmapped: src/brainlayer/old writer.py" in result.stdout


def test_writer_scan_alone_cannot_narrow_a_release(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    env, log = _cli_root_env(tmp_path, tests)
    env.update(BRAINLAYER_CHANGED_FILES="scripts/unowned.py", BRAINLAYER_PREPUSH_TAG="v9.0.0")
    _expose_pytest_stub_as_module(tmp_path, env)
    result = _run_cli_root_script(env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "mapped no pytest targets" in result.stdout
    assert f"{tests}/ -v" in log.read_text()


def test_scoped_conftest_change_runs_both_fixture_repositories(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "conftest.py").touch()
    env, log = _cli_root_env(tmp_path, tests)
    env["BRAINLAYER_CHANGED_FILES"] = "tests/conftest.py"
    assert _run_cli_root_script(env).returncode == 0
    unit = log.read_text().splitlines()[0]
    assert "test_app_bundle_hygiene.py" in unit
    assert "test_git_env_containment.py" in unit


def test_changed_only_scope_maps_changed_source_to_targeted_tests(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_backup_daily.py").write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/backup_daily.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    logged = pytest_log.read_text()
    assert str(test_root / "test_backup_daily.py") in logged
    assert f"{test_root}/ -v" not in logged


@pytest.mark.parametrize(
    "changed_source",
    (
        "src/brainlayer/pipeline/enrichment.py",
        "src/brainlayer/pipeline/groq.py",
        "src/brainlayer/pipeline/kg_extraction_groq.py",
    ),
)
def test_changed_only_scope_maps_groq_pipeline_files_to_both_owners(tmp_path: Path, changed_source: str) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    expected = (
        "test_groq_backend.py",
        "test_kg_rebuild.py",
        "test_enrichment_reliability.py",
        "test_recent_enrichment.py",
        "test_mlx_health_recovery.py",
    )
    for name in expected:
        (test_root / name).write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = changed_source
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0, result.stdout
    logged = pytest_log.read_text()
    for name in expected:
        assert str(test_root / name) in logged
    assert "falling back to full pytest unit suite" not in result.stdout
    assert f"{test_root}/ -v" not in logged


def test_groq_pipeline_mapping_is_fail_closed_when_a_named_suite_is_missing(
    tmp_path: Path,
) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_groq_backend.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/pipeline/groq.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0, result.stdout
    assert "mapped tests plus fixed smoke" in result.stdout
    assert "unmapped: src/brainlayer/pipeline/groq.py" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()


def test_changed_only_scope_maps_kg_rebuild_script_to_its_owner(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    owner = test_root / "test_kg_rebuild.py"
    owner.write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "scripts/kg_rebuild.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0, result.stdout
    assert str(owner) in pytest_log.read_text()
    assert "found no mapped pytest targets" not in result.stdout


def test_kg_rebuild_script_mapping_escalates_when_its_owner_is_missing(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "scripts/kg_rebuild.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0, result.stdout
    assert "mapped tests plus fixed smoke" in result.stdout
    assert "unmapped: scripts/kg_rebuild.py" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()


def test_changed_only_scope_maps_the_release_tag_gate_to_its_own_test(tmp_path: Path) -> None:
    """No generic scripts/*.py rule exists, so the release gate needs a named mapping."""
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_release_tag_contains.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "scripts/release_tag_contains.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0
    logged = pytest_log.read_text()
    assert str(test_root / "test_release_tag_contains.py") in logged
    assert f"{test_root}/ -v" not in logged


@pytest.mark.parametrize("hook", ["hooks/brainlayer-prompt-search.py", "hooks/brainlayer-session-start.py"])
def test_changed_only_scope_maps_the_injection_hooks_to_every_hook_suite(tmp_path: Path, hook: str) -> None:
    """#1824 re-check R1: a hook change that skipped test_adaptive_injection.py passed pre-push and failed CI."""
    test_root = tmp_path / "tests"
    test_root.mkdir()
    suites = ("test_source_visibility.py", "test_conditional_hooks.py", "test_adaptive_injection.py")
    for name in suites:
        (test_root / name).write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = hook
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0, result.stdout
    logged = pytest_log.read_text()
    for name in suites:
        assert str(test_root / name) in logged
    assert f"{test_root}/ -v" not in logged


def test_changed_only_scope_escalates_when_the_release_gate_test_is_missing(tmp_path: Path) -> None:
    """A missing test for the release gate must escalate, not silently map to nothing.

    The mapping above exists because "an unmapped gate script is the same fail-open the gate
    itself exists to close". Without this, that comment was only half true: if
    test_release_tag_contains.py is deleted or renamed, the `[ -f ]` guard leaves mapped=0 and
    the escalation fallback -- which only ever looked at src/brainlayer/*.py -- lets the gate
    script change ride to green having run NOTHING that tests it. That is the same fail-open
    reintroduced one level up, in the one mapping whose whole subject is release claims that
    were never checked.
    """
    test_root = tmp_path / "tests"
    test_root.mkdir()
    # test_release_tag_contains.py deliberately absent
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "scripts/release_tag_contains.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0
    assert "mapped tests plus fixed smoke" in result.stdout
    assert "WARNING: unmapped: scripts/release_tag_contains.py" in result.stdout
    logged = pytest_log.read_text()
    assert f"{test_root}/ -v" not in logged


def test_changed_only_scope_maps_watcher_source_to_jsonl_watcher_tests(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_jsonl_watcher.py").write_text("test placeholder\n")
    for zst_owner in (
        "test_codex_zst_watcher.py",
        "test_codex_zst_admission_guards.py",
        "test_codex_zst_prefix.py",
        "test_codex_zst_checkpoint_guards.py",
        "test_codex_zst_legacy_replay.py",
        "test_codex_zst_restart.py",
        "test_codex_zst_resume_registry.py",
        "test_codex_zst_lifecycle.py",
        "test_codex_zst_conversations.py",
        "test_codex_zst_header_retention.py",
        "test_codex_zst_acceptance.py",
        "test_retirement_ratchet.py",
    ):
        (test_root / zst_owner).write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/watcher.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    logged = pytest_log.read_text()
    assert str(test_root / "test_jsonl_watcher.py") in logged
    assert "falling back to full pytest unit suite" not in result.stdout
    assert f"{test_root}/ -v" not in logged


def _pytest_args(pytest_log: Path) -> list[list[str]]:
    """Each logged pytest call as its own argument list (the stub logs one call per line)."""
    return [line.split() for line in pytest_log.read_text().splitlines() if line.strip()]


@pytest.mark.parametrize("changed", ["src/brainlayer/health_verdict.py", "src/brainlayer/health_facts.py"])
@pytest.mark.parametrize("missing", [None, "test_watcher_catch_up.py"], ids=["both suites", "catch-up suite renamed"])
def test_changed_only_scope_maps_the_ingest_verdict_to_its_stall_and_catch_up_suites(
    tmp_path: Path, changed: str, missing: str | None
) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    owners = (
        "test_health_verdict.py",
        "test_health_facts.py",
        "test_ingest_stall_alerts.py",
        "test_watcher_catch_up.py",
    )
    for owner in owners:
        if owner != missing:
            (test_root / owner).write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")
    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = changed
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    args = [arg for call in _pytest_args(pytest_log) for arg in call]
    whole_suite = {str(test_root), f"{test_root}/"} & set(args)
    if missing:  # a renamed suite never counts as mapped: the loud unmapped path (smoke + CI) runs
        assert f"WARNING: unmapped: {changed}" in result.stdout
        return
    own = test_root / f"test_{Path(changed).stem}.py"
    for expected in (own, test_root / "test_ingest_stall_alerts.py", test_root / "test_watcher_catch_up.py"):
        assert str(expected) in args  # a complete argument, not a prefix of `path::test`
    assert not whole_suite


def test_changed_only_scope_maps_source_class_storage_pipeline_to_safe_tests(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    expected = (
        "test_source_class.py",
        "test_vector_store_schema_flags.py",
        "test_vector_store_upsert_transactions.py",
        "test_hybrid_search.py",
        "test_vector_store_readonly.py",
        "test_search_trigram_fts.py",
        "test_precompact_chunk_origin.py",
        "test_search_repo.py",
        "test_ingest_t3.py",
        "test_t3_ingest_deferred_embedding.py",
        "test_context_pipeline.py",
        "test_index_empty_content.py",
        "test_index_checkpoint_boundary.py",
        "test_index_checkpoint_durability.py",
        "test_index_completion.py",
        "test_cli_index_calendar.py",
        "test_cli_index_writers.py",
        "test_index_convergence.py",
    )
    for filename in (*expected, "test_think_recall_integration.py"):
        (test_root / filename).write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "\n".join(
        [
            "src/brainlayer/vector_store.py",
            "src/brainlayer/search_repo.py",
            "src/brainlayer/index_new.py",
        ]
    )
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    logged = pytest_log.read_text()
    assert "falling back to full pytest unit suite" not in result.stdout
    assert f"{test_root}/ -v" not in logged
    for filename in expected:
        assert str(test_root / filename) in logged


_VECTOR_PATH_OWNERS = {
    "src/brainlayer/vector_store.py": (
        "test_source_class.py",
        "test_vector_store_schema_flags.py",
        "test_vector_store_upsert_transactions.py",
        "test_hybrid_search.py",
        "test_vector_store_readonly.py",
        "test_search_trigram_fts.py",
        "test_precompact_chunk_origin.py",
    ),
    "scripts/hotlane_brainbar_daemon.py": (
        "test_hotlane_brainbar_daemon.py",
        "test_hotlane_backpressure.py",
        "test_hotlane_busy_carryover.py",
        "test_hotlane_embedding_floor.py",
    ),
}
# t3-ingest's correctness rests on both files (#1826, red team b F5).
_T3_DEFERRED_EMBEDDING_SUITES = ("test_t3_ingest_deferred_embedding.py", "test_store_vector_invalidation.py")


@pytest.mark.parametrize("changed", sorted(_VECTOR_PATH_OWNERS))
@pytest.mark.parametrize(
    "missing", [None, "test_t3_ingest_deferred_embedding.py"], ids=["all suites", "deferred suite renamed"]
)
def test_changed_only_vector_paths_run_the_t3_deferred_embedding_suites(
    tmp_path: Path, changed: str, missing: str | None
) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    owners = (*_VECTOR_PATH_OWNERS[changed], *_T3_DEFERRED_EMBEDDING_SUITES)
    for owner in owners:
        if owner != missing:
            (test_root / owner).write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")
    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = changed
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    args = [arg for call in _pytest_args(pytest_log) for arg in call]
    if missing and changed == "scripts/hotlane_brainbar_daemon.py":
        # The hotlane arm needs every suite; a renamed one escalates loudly, never narrows.
        assert f"WARNING: unmapped: {changed}" in result.stdout
        return
    for owner in owners:
        if owner != missing:
            assert str(test_root / owner) in args  # a complete argument, not a prefix of `path::test`
    assert not ({str(test_root), f"{test_root}/"} & set(args))


def test_changed_only_tag_with_only_the_installer_runs_the_past_fault_checks(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_launchd_hygiene.py").write_text("test placeholder\n")
    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env.update(
        PATH=f"{tmp_path / 'bin'}:{env['PATH']}",
        BRAINLAYER_TEST_ROOT=str(test_root),
        BRAINLAYER_USE_UV="0",
        BRAINLAYER_PREPUSH="1",
        BRAINLAYER_PREPUSH_SCOPE="changed-only",
        BRAINLAYER_PREPUSH_TAG="v9.0.0",
        BRAINLAYER_CHANGED_FILES="scripts/launchd/install.sh",
        PYTEST_LOG=str(pytest_log),
        BUN_LOG=str(bun_log),
    )
    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)
    assert result.returncode == 0
    unit_calls = [line for line in pytest_log.read_text().splitlines() if " -m " in line]
    assert len(unit_calls) == 1
    targets = [arg for arg in unit_calls[0].split(" -v", 1)[0].split() if not arg.startswith("--")]
    assert targets == [f"{test_root}/test_launchd_hygiene.py", f"{test_root}/test_past_fault_lints.py"]


def test_changed_only_tag_with_mapped_sources_runs_exact_targeted_set(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    target = test_root / "test_backup_daily.py"
    target.write_text("test placeholder\n")
    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env.update(
        PATH=f"{tmp_path / 'bin'}:{env['PATH']}",
        BRAINLAYER_TEST_ROOT=str(test_root),
        BRAINLAYER_USE_UV="0",
        BRAINLAYER_PREPUSH="1",
        BRAINLAYER_PREPUSH_SCOPE="changed-only",
        BRAINLAYER_PREPUSH_TAG="v9.0.0",
        BRAINLAYER_CHANGED_FILES="src/brainlayer/backup_daily.py",
        PYTEST_LOG=str(pytest_log),
        BUN_LOG=str(bun_log),
    )
    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)
    assert result.returncode == 0
    unit_calls = [line for line in pytest_log.read_text().splitlines() if " -m " in line]
    assert len(unit_calls) == 1
    targets = [arg for arg in unit_calls[0].split(" -v", 1)[0].split() if not arg.startswith("--")]
    assert targets == [
        str(target),
        f"{test_root}/test_number_mask.py::test_every_table_a_file_writes_has_a_decision",
        f"{test_root}/test_chunk_write_contract.py::test_production_inserts_go_through_chunk_write",
        f"{test_root}/test_chunk_write_contract.py::test_only_one_content_hash_implementation_exists",
        f"{test_root}/test_chunk_write_contract.py::test_no_unstripped_sha256_is_written_to_content_hash",
        f"{test_root}/test_chunk_write_contract.py::test_no_truncated_content_hash_schemes_remain_in_production_code",
        f"{test_root}/test_db_shrink.py::test_no_physical_delete_mechanism_anywhere_in_production_code",
        f"{test_root}/test_past_fault_lints.py",
        f"{test_root}/test_retirement_import_sweep.py",
    ]
    assert "FULL pytest unit suite" not in result.stdout
    assert "mapped tests plus fixed smoke" not in result.stdout


@pytest.mark.parametrize("release", [False, True])
def test_changed_only_scope_falls_back_when_mapped_and_unmapped_sources_change(tmp_path: Path, release: bool) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_backup_daily.py").write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    _expose_pytest_stub_as_module(tmp_path, env)
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "\n".join(
        ["src/brainlayer/backup_daily.py", "src/brainlayer/mcp/search_handler.py"]
    )
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    if release:
        env["BRAINLAYER_PREPUSH_TAG"] = "v9.0.0"
    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    if release:
        assert "FULL pytest unit suite" in result.stdout
        assert f"{test_root}/ -v" in pytest_log.read_text()
        return
    assert "mapped tests plus fixed smoke" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()
    assert "test_brainstore.py::TestStoreMemory" in pytest_log.read_text()
    assert str(test_root / "test_backup_daily.py") in pytest_log.read_text()


def test_changed_only_scope_falls_back_to_full_suite_for_unmapped_source(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/mcp/search_handler.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    assert "mapped tests plus fixed smoke" in result.stdout
    # The escalation names what forced it, so the missing mapping is visible rather than paid for
    # silently on every push.
    assert "WARNING: unmapped: src/brainlayer/mcp/search_handler.py" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()
    assert "test_brainstore.py::TestStoreMemory" in pytest_log.read_text()


def test_changed_only_scope_skips_the_unit_suite_for_a_measured_empty_diff(tmp_path: Path) -> None:
    """A MEASURED empty change set skips — and only a measured one.

    The old escalation was a fail-open the expensive way: it ran the most costly thing this script
    can do exactly when the evidence said there was nothing to run (on the M4 the full suite spawns
    `scripts/reembed_bgem3.py --test`, a 2.5 GB model holding fds on the production DB). The skip
    that replaced it is legitimate ONLY here, where git ran, answered, and named nothing — an empty
    HEAD commit with no origin/main. Detection FAILING takes the fail-closed path instead.
    """
    repo = _repo_with_an_empty_head_commit(tmp_path)
    test_root = repo / "tests"
    test_root.mkdir()
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(
        ["bash", str(repo / "scripts" / "run_tests.sh")],
        capture_output=True,
        text=True,
        env=env,
        check=False,  # the script's exit code is what this test asserts on
    )

    assert result.returncode == 0, result.stdout
    assert "WARNING: changed-only scope MEASURED an empty change set" in result.stdout
    assert "falling back to full pytest unit suite" not in result.stdout
    assert "could not be determined" not in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()


def test_changed_only_scope_falls_back_to_full_suite_for_nested_hook_source(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/hooks/indexer.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    assert "mapped tests plus fixed smoke" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()


def test_changed_files_env_preserves_paths_with_spaces(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    spaced_test = test_root / "test_space path.py"
    spaced_test.write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "tests/test_space path.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    assert str(spaced_test) in pytest_log.read_text()


def test_changed_only_scope_runs_nested_pytest_file(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    nested_dir = test_root / "eval" / "phoenix_gate"
    nested_dir.mkdir(parents=True)
    nested_test = nested_dir / "test_phoenix_gate.py"
    nested_test.write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "tests/eval/phoenix_gate/test_phoenix_gate.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    logged = pytest_log.read_text()
    assert str(nested_test) in logged
    assert f"{test_root}/ -v" not in logged


def test_changed_only_scope_falls_back_for_excluded_real_db_test_edit(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_vector_store.py").write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "tests/test_vector_store.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    logged = pytest_log.read_text()
    assert "mapped tests plus fixed smoke" in result.stdout
    assert f"{test_root}/ -v" not in logged
    assert f"--ignore={test_root / 'test_vector_store.py'}" in logged


def test_worker_prepush_excludes_real_db_test_files(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_vector_store.py").write_text("test placeholder\n")
    (test_root / "test_engine.py").write_text("test placeholder\n")
    (test_root / "test_backup_daily.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    _expose_pytest_stub_as_module(tmp_path, env)
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_CACHE_DIR"] = str(tmp_path / "cache")
    env["BRAINLAYER_PREPUSH_SCOPE"] = "full"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    full_calls = [line for line in pytest_log.read_text().splitlines() if f"{test_root}/ -v" in line]
    assert len(full_calls) == 1
    assert f"--ignore={test_root / 'test_vector_store.py'}" in full_calls[0]
    assert f"--ignore={test_root / 'test_engine.py'}" in full_calls[0]


def test_default_unit_mark_expression_deselects_embedding_model_tests() -> None:
    """Pre-push must never load a real embedding model on Etan's Macs.

    `tests/conftest.py` fails any UNMARKED test that loads one; the marker is the declared escape,
    and this script is where the declaration has to be honoured. CI passes its own `-m` expression
    in `.github/workflows/ci.yml` and still runs them, on a runner that warms the HF cache.
    """
    text = SCRIPT_PATH.read_text(encoding="utf-8")

    assert (
        'UNIT_MARK_EXPR="${BRAINLAYER_PYTEST_MARK_EXPR:-not integration and not live and not embedding_model}"' in text
    )


def test_changed_only_scope_fails_closed_when_git_cannot_name_the_changed_files(
    tmp_path: Path, outside_repo_dir: Path
) -> None:
    """Detection FAILING must not read as "nothing changed".

    `changed_files()` used to swallow a git error into an empty list with rc 0, so a missing
    origin/main or a broken diff produced the same evidence as a genuinely empty change set — and
    the skip below then reported green. That is a fail-OPEN on a gate: the previous behaviour was
    wrong because it was expensive, this one would be wrong because it is silent.
    """
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    script = _script_outside_a_repo(outside_repo_dir)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(
        ["bash", str(script)],
        capture_output=True,
        text=True,
        env=env,
        check=False,  # a NON-ZERO exit is the assertion; raising here would hide it
    )

    assert result.returncode != 0, result.stdout
    assert "FAIL: changed-only scope could not be determined" in result.stdout
    assert "no origin/main and no HEAD~1" in result.stdout
    # And it did NOT quietly widen to the full suite either.
    assert f"{test_root}/ -v" not in pytest_log.read_text()


def test_changed_only_scope_fails_closed_when_the_env_names_no_paths(tmp_path: Path) -> None:
    """A caller that ASSERTS a scope and names nothing in it has made an error, not a measurement."""
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "\n"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(
        ["bash", str(SCRIPT_PATH)],
        capture_output=True,
        text=True,
        env=env,
        check=False,  # a NON-ZERO exit is the assertion; raising here would hide it
    )

    assert result.returncode != 0, result.stdout
    assert "BRAINLAYER_CHANGED_FILES was set but named no paths" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()


def test_changed_only_scope_maps_package_init_to_version_consistency_tests(
    tmp_path: Path,
) -> None:
    """A release bump touches src/brainlayer/__init__.py and nothing else in src/.

    There is no tests/test___init__.py, so the generic src/brainlayer/*.py rule found no
    target and the run escalated to the whole 4,386-test suite -- on every release, for a
    one-line version string. The version bump's real gate is the metadata consistency
    suite, so name it.
    """
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_version_consistency.py").write_text("test placeholder\n")
    (test_root / "test_build_sha.py").write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/__init__.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0
    logged = pytest_log.read_text()
    # BOTH suites, not just the version one: test_version_consistency.py reads __version__ with
    # `ast` and never imports the package, so alone it would go green while `import brainlayer`
    # was broken. test_build_sha.py is the one that actually imports it.
    assert str(test_root / "test_version_consistency.py") in logged
    assert str(test_root / "test_build_sha.py") in logged
    assert "falling back to full pytest unit suite" not in result.stdout
    assert f"{test_root}/ -v" not in logged


@pytest.mark.parametrize(
    "source,suite",
    [
        ("src/brainlayer/__main__.py", "test_hook_python.py"),
        ("src/brainlayer/personal_numbers.py", "test_scrub_cli.py"),
        ("src/brainlayer/cli_question_record.py", "test_question_record.py"),
        ("src/brainlayer/question_record.py", "test_question_record.py"),
        ("scripts/launchd/install.sh", "test_launchd_hygiene.py"),
        ("scripts/brainbar-update.sh", "test_past_fault_lints.py"),
        ("brain-bar/Sources/BrainBar/BrainDatabase.swift", "test_past_fault_lints.py"),
    ],
)
def test_changed_only_module_map(tmp_path, source, suite):
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / suite).write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = source
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0, result.stdout
    logged = pytest_log.read_text()
    assert str(test_root / suite) in logged
    assert "falling back to full pytest unit suite" not in result.stdout
    assert f"{test_root}/ -v" not in logged


def test_changed_only_scope_escalates_when_the_build_sha_sibling_is_missing(
    tmp_path: Path,
) -> None:
    """A missing sibling must escalate, not silently narrow the gate.

    The __init__.py mapping names two suites because the file has two behaviours. If
    test_build_sha.py is deleted or renamed, mapping to test_version_consistency.py alone
    would go green while `import brainlayer` was broken -- that AST-only suite never imports
    the package. That is the same fail-open, reintroduced through a missing sibling instead
    of an incomplete case list, so a partial mapping must not count as mapped.
    """
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_version_consistency.py").write_text("test placeholder\n")
    # test_build_sha.py deliberately absent
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/__init__.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0
    assert "mapped tests plus fixed smoke" in result.stdout
    assert "WARNING: unmapped: src/brainlayer/__init__.py" in result.stdout
    logged = pytest_log.read_text()
    assert f"{test_root}/ -v" not in logged


def test_changed_only_scope_escalates_when_the_version_consistency_sibling_is_missing(
    tmp_path: Path,
) -> None:
    """The mirror of the build-sha case: either sibling missing must escalate.

    The round-1 review on #762 asked for the missing-sibling regression and got the
    test_build_sha.py half of it. Nothing pinned the other direction, so a mapping that
    kept `mapped=1` when only test_build_sha.py existed would still have looked covered:
    the import path gated, the six version sites and the cask-lag reason not gated at all.
    Both suites exist or the file is unmapped.
    """
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_build_sha.py").write_text("test placeholder\n")
    # test_version_consistency.py deliberately absent
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/__init__.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0
    assert "mapped tests plus fixed smoke" in result.stdout
    assert "WARNING: unmapped: src/brainlayer/__init__.py" in result.stdout
    logged = pytest_log.read_text()
    assert f"{test_root}/ -v" not in logged


def test_changed_only_scope_escalates_when_both_init_suites_are_missing(
    tmp_path: Path,
) -> None:
    """Neither suite present is the same fail-open, and must escalate too."""
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/__init__.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0
    assert "mapped tests plus fixed smoke" in result.stdout
    logged = pytest_log.read_text()
    assert f"{test_root}/ -v" not in logged


def test_changed_only_scope_resolves_the_changed_set_from_a_tag_range(tmp_path: Path) -> None:
    """A tag push has no branch diff, so it needs a range -- previous tag..this tag.

    `git push origin v1.5.14` used to arrive with nothing to diff against and run the DEFAULT
    scope: the whole 4,386-test suite, on the M4. A tag's content is exactly one range, so the
    script accepts one.
    """
    repo = _repo_with_two_tags(tmp_path)
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_jsonl_watcher.py").write_text("test placeholder\n")
    for zst_owner in (
        "test_codex_zst_watcher.py",
        "test_codex_zst_admission_guards.py",
        "test_codex_zst_prefix.py",
        "test_codex_zst_checkpoint_guards.py",
        "test_codex_zst_legacy_replay.py",
        "test_codex_zst_restart.py",
        "test_codex_zst_resume_registry.py",
        "test_codex_zst_lifecycle.py",
        "test_codex_zst_conversations.py",
        "test_codex_zst_header_retention.py",
        "test_codex_zst_acceptance.py",
        "test_retirement_ratchet.py",
    ):
        (test_root / zst_owner).write_text("test placeholder\n")
    (test_root / "test_source_class.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES_RANGE"] = "v1.0.0..v1.1.0"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(repo / "scripts" / "run_tests.sh")], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0, result.stdout
    logged = pytest_log.read_text()
    assert str(test_root / "test_jsonl_watcher.py") in logged
    # The post-tag commit's module maps here. Seeing it would mean the run fell back to the
    # branch diff and only LOOKED like it honoured the range.
    assert str(test_root / "test_source_class.py") not in logged
    assert f"{test_root}/ -v" not in logged
    assert "falling back to full pytest unit suite" not in result.stdout


def test_changed_only_scope_fails_closed_on_a_range_git_cannot_resolve(tmp_path: Path) -> None:
    """An unresolvable range is a scope that was never established, not an empty one."""
    repo = _repo_with_two_tags(tmp_path)
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_jsonl_watcher.py").write_text("test placeholder\n")
    for zst_owner in (
        "test_codex_zst_watcher.py",
        "test_codex_zst_admission_guards.py",
        "test_codex_zst_prefix.py",
        "test_codex_zst_checkpoint_guards.py",
        "test_codex_zst_legacy_replay.py",
        "test_codex_zst_restart.py",
        "test_codex_zst_resume_registry.py",
        "test_codex_zst_lifecycle.py",
        "test_codex_zst_conversations.py",
        "test_codex_zst_header_retention.py",
        "test_codex_zst_acceptance.py",
        "test_retirement_ratchet.py",
    ):
        (test_root / zst_owner).write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES_RANGE"] = "v9.9.9..v9.9.8"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(repo / "scripts" / "run_tests.sh")], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode != 0
    assert "changed-only scope could not be determined" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()


def test_changed_only_scope_measures_an_empty_tag_range_instead_of_escalating(tmp_path: Path) -> None:
    """Two tags on one commit is a MEASURED empty set: skip loudly, never escalate."""
    repo = _repo_with_two_tags(tmp_path)
    _git(repo, "tag", "v1.1.1", "v1.1.0")
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_jsonl_watcher.py").write_text("test placeholder\n")
    for zst_owner in (
        "test_codex_zst_watcher.py",
        "test_codex_zst_admission_guards.py",
        "test_codex_zst_prefix.py",
        "test_codex_zst_checkpoint_guards.py",
        "test_codex_zst_legacy_replay.py",
        "test_codex_zst_restart.py",
        "test_codex_zst_resume_registry.py",
        "test_codex_zst_lifecycle.py",
        "test_codex_zst_conversations.py",
        "test_codex_zst_header_retention.py",
        "test_codex_zst_acceptance.py",
        "test_retirement_ratchet.py",
    ):
        (test_root / zst_owner).write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES_RANGE"] = "v1.1.0..v1.1.1"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(repo / "scripts" / "run_tests.sh")], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0, result.stdout
    assert "MEASURED an empty change set" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()


def test_pre_push_hook_scopes_a_tag_push_to_the_previous_tag(tmp_path: Path) -> None:
    """The refs live on the hook's STDIN, which the hook used to throw away.

    That is the whole reason `git push origin v1.5.14` ran 4,386 tests: nothing downstream
    could know a tag was being pushed, so nothing could name the range.
    """
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    sha = _rev_parse(repo, "v1.1.0")

    result = _run_hook(repo, env_log, f"refs/tags/v1.1.0 {sha} refs/tags/v1.1.0 {'0' * 40}\n")

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "SCOPE=changed-only" in handed
    assert "RANGE=v1.0.0..v1.1.0" in handed
    assert "v1.0.0..v1.1.0" in result.stdout


def test_pre_push_hook_escalates_loudly_when_a_tag_has_no_previous_tag(tmp_path: Path) -> None:
    """No previous tag means no range. Escalate -- but say so, do not narrow silently."""
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    sha = _rev_parse(repo, "v1.0.0")

    result = _run_hook(repo, env_log, f"refs/tags/v1.0.0 {sha} refs/tags/v1.0.0 {'0' * 40}\n")

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "SCOPE=<unset>" in handed
    assert "RANGE=<unset>" in handed
    assert "no previous release tag" in result.stdout


def test_pre_push_hook_leaves_a_branch_push_alone(tmp_path: Path) -> None:
    """A branch push already has a diff. The hook must not touch its scope."""
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    sha = _rev_parse(repo, "HEAD")

    result = _run_hook(repo, env_log, f"refs/heads/main {sha} refs/heads/main {'0' * 40}\n")

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "SCOPE=<unset>" in handed
    assert "RANGE=<unset>" in handed


def test_pre_push_hook_scrubs_git_routing_only_after_parsing_refs(tmp_path: Path) -> None:
    """The hook may use its Git context, but the test runner must never inherit it.

    Git exports these variables to hooks launched from a linked worktree. An inherited `GIT_DIR`
    overrides every fixture's `git -C`: that exact shape let an otherwise disposable `git init`
    rewrite this repository's shared config and refs. Feed a real branch ref first, then assert the
    runner boundary removed all four routing variables.
    """
    repo = _repo_with_two_tags(tmp_path)
    linked = tmp_path / "linked"
    _git(repo, "worktree", "add", "-q", "-b", "fixture-linked", str(linked), "HEAD")
    (linked / "scripts").mkdir()
    env_log = _install_pre_push_hook(linked, tmp_path)
    git_dir = subprocess.check_output(
        ["git", "-C", str(linked), "rev-parse", "--absolute-git-dir"],
        text=True,
        env=_clean_git_env(),
    ).strip()
    sha = _rev_parse(linked, "HEAD")

    result = _run_hook(
        linked,
        env_log,
        f"refs/heads/fixture-linked {sha} refs/heads/fixture-linked {'0' * 40}\n",
        extra_env={
            "GIT_DIR": git_dir,
            "GIT_INDEX_FILE": str(Path(git_dir) / "index"),
            "GIT_WORK_TREE": str(linked),
            "GIT_COMMON_DIR": str(repo / ".git"),
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text(encoding="utf-8")
    for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        assert f"{name}=<unset>" in handed


def test_pre_push_hook_leaves_a_mixed_branch_and_tag_push_alone(tmp_path: Path) -> None:
    """A branch riding along carries changes no tag range covers, so the branch wins."""
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    head = _rev_parse(repo, "HEAD")
    tag = _rev_parse(repo, "v1.1.0")

    result = _run_hook(
        repo,
        env_log,
        f"refs/heads/main {head} refs/heads/main {'0' * 40}\nrefs/tags/v1.1.0 {tag} refs/tags/v1.1.0 {'0' * 40}\n",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "SCOPE=<unset>" in handed
    assert "RANGE=<unset>" in handed
    # Refusing to narrow is only half the contract; saying WHY is the other half, and this case
    # skipped the messaging block entirely (#775 round-1 review, medium).
    assert "a branch is in this push" in result.stdout


def test_pre_push_hook_ignores_a_tag_deletion(tmp_path: Path) -> None:
    """An all-zero LOCAL sha is a deletion: it ships no content, so there is nothing to scope."""
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    sha = _rev_parse(repo, "v1.1.0")

    result = _run_hook(repo, env_log, f"(delete) {'0' * 40} refs/tags/v1.1.0 {sha}\n")

    assert result.returncode == 0, result.stdout + result.stderr
    assert not env_log.exists(), "a tag deletion must not start the suite"
    assert "delete-only" in result.stdout


def test_pre_push_hook_respects_an_explicit_changed_set_on_a_tag_push(tmp_path: Path) -> None:
    """An operator who named the scope has already decided. The hook does not overrule them."""
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    sha = _rev_parse(repo, "v1.1.0")

    result = _run_hook(
        repo,
        env_log,
        f"refs/tags/v1.1.0 {sha} refs/tags/v1.1.0 {'0' * 40}\n",
        extra_env={
            "BRAINLAYER_PREPUSH_SCOPE": "changed-only",
            "BRAINLAYER_CHANGED_FILES": "tests/test_jsonl_watcher.py",
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "FILES=tests/test_jsonl_watcher.py" in handed
    assert "RANGE=<unset>" in handed


def test_pre_push_hook_skips_a_non_release_predecessor_tag(tmp_path: Path) -> None:
    """The predecessor must be a RELEASE tag, or the gate under-scopes itself.

    `git describe --tags --abbrev=0` returns the nearest reachable tag of ANY name. With a
    `nightly` between v1.0.0 and v1.1.0 the range would start at `nightly`, and the commits
    between v1.0.0 and it would never be mapped -- a fail-open on a pre-push regression gate.
    This repo already carries non-v* tags (`pre-rename`, `archive/*`), so the footgun is real.
    """
    repo, env_log = _repo_with_a_non_release_tag_between_releases(tmp_path)
    sha = _rev_parse(repo, "v1.1.0")

    result = _run_hook(repo, env_log, f"refs/tags/v1.1.0 {sha} refs/tags/v1.1.0 {'0' * 40}\n")

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "RANGE=v1.0.0..v1.1.0" in handed
    assert "nightly" not in handed


def test_pre_push_hook_never_narrows_an_explicitly_requested_scope(tmp_path: Path) -> None:
    """`BRAINLAYER_PREPUSH_SCOPE=full git push origin vX` asked for the whole suite. Explicit wins.

    The operator escape only looked at BRAINLAYER_CHANGED_FILES/_RANGE, so an explicit `full` was
    overwritten with `changed-only` plus a range -- defeating an intentional full-suite tag push on
    the very gate this change hardens (#775 round-1 review, high).
    """
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    sha = _rev_parse(repo, "v1.1.0")

    result = _run_hook(
        repo,
        env_log,
        f"refs/tags/v1.1.0 {sha} refs/tags/v1.1.0 {'0' * 40}\n",
        extra_env={"BRAINLAYER_PREPUSH_SCOPE": "full"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "SCOPE=full" in handed
    assert "RANGE=<unset>" in handed
    assert "TAG=<unset>" in handed
    assert "set explicitly" in result.stdout


def test_script_env_scrubs_an_ambient_prepush_tag_so_a_tag_push_can_pass_its_own_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The release gate must be able to measure ITSELF.

    `git push origin v1.5.15` runs this suite through a hook that exports
    BRAINLAYER_PREPUSH_TAG. Three tests below shell out to a scratch run_tests.sh and, before this
    guard, inherited that variable -- so they measured the AMBIENT tag branch instead of the branch
    they built, and every one of them failed. A tag push could therefore never pass the gate it
    exists to run. `_script_env()` already scrubbed the CHANGED_FILES/SCOPE siblings; TAG was the
    one that got added downstream (#775) without being added here. The scrub is by PREFIX now, so
    the next sibling cannot reintroduce this: a test that WANTS one sets it explicitly.
    """
    monkeypatch.setenv("BRAINLAYER_PREPUSH_SELECT_BUDGET", "1")
    monkeypatch.setenv("BRAINLAYER_PREPUSH_RELEASE_BUDGET", "1")
    monkeypatch.setenv("BRAINLAYER_PREPUSH_TAG", "v9.9.9")
    monkeypatch.setenv("BRAINLAYER_PREPUSH_SCOPE", "full")
    monkeypatch.setenv("BRAINLAYER_PREPUSH_CACHE_DIR", str(tmp_path / "ambient-cache"))
    monkeypatch.setenv("BRAINLAYER_CHANGED_FILES", "src/brainlayer/watcher.py")
    monkeypatch.setenv("BRAINLAYER_CHANGED_FILES_RANGE", "v0.0.1..v0.0.2")

    leaked = sorted(key for key in _script_env() if key.startswith(("BRAINLAYER_PREPUSH", "BRAINLAYER_CHANGED_FILES")))
    assert leaked == []

    # And the three that actually broke still pass with the tag set in THIS process's env.
    test_changed_only_scope_skips_the_unit_suite_for_a_measured_empty_diff(_fresh(tmp_path, "empty-diff"))
    test_changed_only_scope_measures_an_empty_tag_range_instead_of_escalating(_fresh(tmp_path, "tag-range"))
    test_pre_push_hook_never_narrows_an_explicitly_requested_scope(_fresh(tmp_path, "explicit-scope"))


def _fresh(tmp_path: Path, name: str) -> Path:
    """Each repo helper builds `tmp_path / "repo"`, so re-using one tmp_path would collide."""
    fresh = tmp_path / name
    fresh.mkdir()
    return fresh


def test_pre_push_hook_attaches_the_range_under_an_explicit_changed_only_scope(tmp_path: Path) -> None:
    """An explicit scope picks the MODE. The range is the DATA, and a tag still needs it.

    My round-1 fix over-corrected: any explicit BRAINLAYER_PREPUSH_SCOPE blocked the range, and
    AGENTS.md documents `BRAINLAYER_PREPUSH_SCOPE=changed-only git push` as the normal worker path.
    Under that env a tag-only push got no range and fell back to `origin/main...HEAD` -- which at a
    release tip matching origin/main is EMPTY, so the MEASURED-empty path skipped the unit suite
    entirely. Fail-open against both the old full-suite tag behaviour and this PR's own contract,
    and the previous version of this test locked it in (#775 round-2 review, high).
    """
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    sha = _rev_parse(repo, "v1.1.0")

    result = _run_hook(
        repo,
        env_log,
        f"refs/tags/v1.1.0 {sha} refs/tags/v1.1.0 {'0' * 40}\n",
        extra_env={"BRAINLAYER_PREPUSH_SCOPE": "changed-only"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "SCOPE=changed-only" in handed
    assert "RANGE=v1.0.0..v1.1.0" in handed
    assert "TAG=v1.1.0" in handed


def test_pre_push_hook_refuses_loudly_when_several_tags_ride_one_push(tmp_path: Path) -> None:
    """Two tags have no single range. The PR claims this path is loud; assert that it is."""
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    first = _rev_parse(repo, "v1.0.0")
    second = _rev_parse(repo, "v1.1.0")

    result = _run_hook(
        repo,
        env_log,
        f"refs/tags/v1.0.0 {first} refs/tags/v1.0.0 {'0' * 40}\n"
        f"refs/tags/v1.1.0 {second} refs/tags/v1.1.0 {'0' * 40}\n",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "SCOPE=<unset>" in handed
    assert "RANGE=<unset>" in handed
    assert "2 tags in one push" in result.stdout


def test_pre_push_hook_leaves_an_unrecognised_explicit_scope_alone(tmp_path: Path) -> None:
    """Only `changed-only` accepts a range. Anything else explicit is the caller's, untouched."""
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    sha = _rev_parse(repo, "v1.1.0")

    result = _run_hook(
        repo,
        env_log,
        f"refs/tags/v1.1.0 {sha} refs/tags/v1.1.0 {'0' * 40}\n",
        extra_env={"BRAINLAYER_PREPUSH_SCOPE": "belt-and-braces"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "SCOPE=belt-and-braces" in handed
    assert "RANGE=<unset>" in handed


def test_pre_push_hook_skips_a_pre_release_predecessor_tag(tmp_path: Path) -> None:
    """`--match 'v*'` alone still matches v1.1.0-rc1, which is the same under-scope one name up.

    Measured on git 2.54.0: `describe --tags --abbrev=0 --match 'v*' v1.1.0^` answers `v1.1.0-rc1`;
    adding `--exclude '*-*'` answers `v1.0.0`. Over-scoping from the last full release is safe;
    starting at an rc is not (#775 round-2 review, low).
    """
    repo, env_log = _repo_with_a_pre_release_tag_between_releases(tmp_path)
    sha = _rev_parse(repo, "v1.1.0")

    result = _run_hook(repo, env_log, f"refs/tags/v1.1.0 {sha} refs/tags/v1.1.0 {'0' * 40}\n")

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "RANGE=v1.0.0..v1.1.0" in handed
    assert "rc1" not in handed


def test_pre_push_hook_scopes_an_annotated_tag(tmp_path: Path) -> None:
    """Release tags are usually annotated (`git tag -a`), which is a tag OBJECT, not a ref alias."""
    repo, env_log = _repo_with_annotated_tags(tmp_path)
    sha = _rev_parse(repo, "v1.1.0")

    result = _run_hook(repo, env_log, f"refs/tags/v1.1.0 {sha} refs/tags/v1.1.0 {'0' * 40}\n")

    assert result.returncode == 0, result.stdout + result.stderr
    handed = env_log.read_text()
    assert "SCOPE=changed-only" in handed
    assert "RANGE=v1.0.0..v1.1.0" in handed


def test_changed_only_scope_escalates_an_empty_tag_range_instead_of_skipping(tmp_path: Path) -> None:
    """A RELEASE tag is the one place the full suite is right: it must never skip silently.

    The sibling test above proves a measured-empty range SKIPS loudly for an ordinary caller, which
    is the ratified behaviour. For a tag it is fail-open: before this PR a tag push ran the full
    suite, and a bump whose range maps nothing would now gate nothing at all (#775 round-2 review,
    medium). BRAINLAYER_PREPUSH_TAG is how the hook says "this scope came from a release tag".
    """
    repo = _repo_with_two_tags(tmp_path)
    _git(repo, "tag", "v1.1.1", "v1.1.0")
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_jsonl_watcher.py").write_text("test placeholder\n")
    for zst_owner in (
        "test_codex_zst_watcher.py",
        "test_codex_zst_admission_guards.py",
        "test_codex_zst_prefix.py",
        "test_codex_zst_checkpoint_guards.py",
        "test_codex_zst_legacy_replay.py",
        "test_codex_zst_restart.py",
        "test_codex_zst_resume_registry.py",
        "test_codex_zst_lifecycle.py",
        "test_codex_zst_conversations.py",
        "test_codex_zst_header_retention.py",
        "test_codex_zst_acceptance.py",
        "test_retirement_ratchet.py",
    ):
        (test_root / zst_owner).write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES_RANGE"] = "v1.1.0..v1.1.1"
    env["BRAINLAYER_PREPUSH_TAG"] = "v1.1.1"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(repo / "scripts" / "run_tests.sh")], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0, result.stdout
    assert "SKIPPING the pytest unit suite" not in result.stdout
    assert "release tag v1.1.1" in result.stdout
    assert f"{test_root}/ -v" in pytest_log.read_text()


def test_changed_only_scope_escalates_a_tag_range_that_maps_nothing(tmp_path: Path) -> None:
    """A docs-only or changelog-only bump maps no pytest target. For a tag, that means FULL."""
    repo = _repo_with_two_tags(tmp_path)
    # Tag the post-v1.1.0 src commit, so the range under test holds ONLY the changelog. Without
    # this the range also carries src/brainlayer/index_new.py and escalates via the existing
    # unmapped-source path -- green for a different reason than the one being asserted.
    _git(repo, "tag", "v1.1.5")
    (repo / "CHANGELOG.md").write_text("# 1.2.0\n", encoding="utf-8")
    _git(repo, "add", "CHANGELOG.md")
    _git(repo, "commit", "-qm", "changelog only")
    _git(repo, "tag", "v1.2.0")
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_jsonl_watcher.py").write_text("test placeholder\n")
    for zst_owner in (
        "test_codex_zst_watcher.py",
        "test_codex_zst_admission_guards.py",
        "test_codex_zst_prefix.py",
        "test_codex_zst_checkpoint_guards.py",
        "test_codex_zst_legacy_replay.py",
        "test_codex_zst_restart.py",
        "test_codex_zst_resume_registry.py",
        "test_codex_zst_lifecycle.py",
        "test_codex_zst_conversations.py",
        "test_codex_zst_header_retention.py",
        "test_codex_zst_acceptance.py",
        "test_retirement_ratchet.py",
    ):
        (test_root / zst_owner).write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES_RANGE"] = "v1.1.5..v1.2.0"
    env["BRAINLAYER_PREPUSH_TAG"] = "v1.2.0"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(  # noqa: S603 - returncode is asserted below
        ["bash", str(repo / "scripts" / "run_tests.sh")], capture_output=True, text=True, env=env, check=False
    )

    assert result.returncode == 0, result.stdout
    assert "SKIP: changed-only scope found no mapped pytest targets" not in result.stdout
    assert "release tag v1.2.0" in result.stdout
    assert f"{test_root}/ -v" in pytest_log.read_text()


CLI_ROOT_SUITES = (
    "test_agent_profiles.py",
    "test_brainbar_activation.py",
    "test_cli_direct_sqlite.py",
    "test_cli_enrich.py",
    "test_cli_index_watchdog.py",
    "test_cli_jobs.py",
    "test_cli_launchd_mode_a.py",
    "test_cli_provenance.py",
    "test_cli_version.py",
    "test_cli_writer_telemetry.py",
    "test_doctor.py",
    "test_git_learning.py",
    "test_ingest_t3.py",
    "test_installable_build.py",
    "test_launchd_hygiene.py",
    "test_reembed_backfill.py",
    "test_retire_python_mcp.py",
    "test_runtime_store.py",
    "test_sandbox_db.py",
    "test_status_truthfulness.py",
    "test_vector_repair.py",
    "test_watch_backfill_cli.py",
    "test_watch_logging.py",
)


def _cli_root_env(tmp_path: Path, test_root: Path) -> tuple[dict[str, str], Path]:
    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/cli/__init__.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)
    return env, pytest_log


def _run_cli_root_script(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - returncode is asserted by every caller
        ["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False
    )


def test_changed_only_scope_maps_cli_root_to_every_typer_app_driver(tmp_path: Path) -> None:
    """Every suite importing the Typer app must be named, or this mapping is a fail-open."""
    test_root = tmp_path / "tests"
    test_root.mkdir()
    for rel in CLI_ROOT_SUITES:
        (test_root / rel).write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    env, pytest_log = _cli_root_env(tmp_path, test_root)

    result = _run_cli_root_script(env)

    assert result.returncode == 0, result.stdout
    logged = pytest_log.read_text()
    for rel in CLI_ROOT_SUITES:
        assert str(test_root / rel) in logged
    assert "falling back to full pytest unit suite" not in result.stdout
    assert f"{test_root}/ -v" not in logged


def test_cli_root_mapping_is_fail_closed_when_a_named_suite_is_missing(tmp_path: Path) -> None:
    """A missing sibling escalates rather than silently narrowing the gate -- the #762 rule."""
    test_root = tmp_path / "tests"
    test_root.mkdir()
    for rel in CLI_ROOT_SUITES:
        if rel == "test_watch_backfill_cli.py":
            continue
        (test_root / rel).write_text("test placeholder\n")
    (test_root / "test_think_recall_integration.py").write_text("test placeholder\n")

    env, pytest_log = _cli_root_env(tmp_path, test_root)

    result = _run_cli_root_script(env)

    assert result.returncode == 0, result.stdout
    assert "mapped tests plus fixed smoke" in result.stdout
    assert "unmapped: src/brainlayer/cli/__init__.py" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()


def test_changed_only_scope_maps_the_index_watchdog_to_its_tests(tmp_path: Path) -> None:
    """`index_watchdog.py` has no `test_index_watchdog.py`, so the generic rule misses it.

    Its tests are split (`_unit` / `_boundaryless`) plus the CLI's own cap tests. Without an
    explicit entry the generic `src/brainlayer/*.py` -> `tests/test_<module>.py` rule finds
    nothing and the run falls open to the full 4,553-test suite.
    """
    test_root = tmp_path / "tests"
    test_root.mkdir()
    expected = (
        "test_index_watchdog_unit.py",
        "test_index_watchdog_boundaryless.py",
        "test_cli_index_watchdog.py",
    )
    for name in expected:
        (test_root / name).write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/index_watchdog.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False)

    assert result.returncode == 0
    logged = pytest_log.read_text()
    for name in expected:
        assert str(test_root / name) in logged
    assert "falling back to full pytest unit suite" not in result.stdout
    assert f"{test_root}/ -v" not in logged


def test_index_watchdog_mapping_is_fail_closed_when_a_named_suite_is_missing(tmp_path: Path) -> None:
    """A missing sibling must escalate, not silently narrow the gate -- the #762 rule."""
    test_root = tmp_path / "tests"
    test_root.mkdir()
    # test_cli_index_watchdog.py deliberately absent.
    (test_root / "test_index_watchdog_unit.py").write_text("test placeholder\n")
    (test_root / "test_index_watchdog_boundaryless.py").write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/index_watchdog.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False)

    assert result.returncode == 0
    assert "mapped tests plus fixed smoke" in result.stdout
    assert "unmapped: src/brainlayer/index_watchdog.py" in result.stdout


def test_a_mapped_watchdog_change_still_falls_back_when_another_source_is_unmapped(
    tmp_path: Path,
) -> None:
    """The new entry must not weaken the fail-open guard for genuinely unmapped sources."""
    test_root = tmp_path / "tests"
    test_root.mkdir()
    for name in (
        "test_index_watchdog_unit.py",
        "test_index_watchdog_boundaryless.py",
        "test_cli_index_watchdog.py",
    ):
        (test_root / name).write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/index_watchdog.py,src/brainlayer/no_such_module.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False)

    assert result.returncode == 0
    assert "mapped tests plus fixed smoke" in result.stdout
    assert "src/brainlayer/no_such_module.py" in result.stdout


@pytest.mark.parametrize(
    "helper_mode", ["present", "default", "default-empty", "root-only", "missing", "unset-home", "empty-override"]
)
@pytest.mark.parametrize("suite_exit", [0, 7])
def test_pre_push_heavy_suite_contract(tmp_path: Path, helper_mode: str, suite_exit: int) -> None:
    helper_exists = helper_mode in {"present", "default", "default-empty"}
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    suite = repo / "scripts" / "run_tests.sh"
    suite.write_text(suite.read_text().replace("exit 0", f"exit {suite_exit}"))
    helper = tmp_path / "helper with spaces.py"
    pinned = tmp_path / "Gits/golems/.worktrees/hooks-live/scripts/hooks/heavy-suite.py"
    root_helper = tmp_path / "Gits/golems/scripts/hooks/heavy-suite.py"
    root_helper.parent.mkdir(parents=True)
    root_helper.write_text("raise SystemExit('ROOT CHECKOUT MUST NOT RUN')\n")
    if helper_mode in {"default", "default-empty"}:
        helper = pinned
    helper.parent.mkdir(parents=True, exist_ok=True)
    if helper_exists:
        helper.write_text(
            "import os, subprocess, sys\n"
            "assert sys.argv[1:] == ['--', 'python3', 'scripts/ci/run_with_deadline.py', "
            "'--seconds', '5400', '--label', 'pre-push', '--', 'bash', 'scripts/run_tests.sh']\n"
            "print('FAKE HEAVY HELPER', flush=True)\n"
            "sys.exit(subprocess.call(sys.argv[2:]))\n"
        )
    if helper_mode == "present":
        pinned.parent.mkdir(parents=True)
        pinned.write_text("raise SystemExit('OVERRIDE MUST WIN')\n")
    env = _script_env()
    env.update(
        HOME=str(tmp_path),
        GOLEMS_HEAVY_LOCK=str(tmp_path / "heavy.lock"),
        GOLEMS_HEAVY_SUITE_HELPER=str(helper),
        HOOK_ENV_LOG=str(env_log),
    )
    if helper_mode in {"default", "root-only"}:
        env.pop("GOLEMS_HEAVY_SUITE_HELPER", None)
    elif helper_mode == "default-empty":
        env["GOLEMS_HEAVY_SUITE_HELPER"] = ""
    elif helper_mode == "unset-home":
        env.pop("HOME", None)
        env.pop("GOLEMS_HEAVY_SUITE_HELPER", None)
    elif helper_mode == "empty-override":
        env["GOLEMS_HEAVY_SUITE_HELPER"] = ""
    git_keys = ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR")
    env.update(dict.fromkeys(git_keys, "synthetic"))
    command = ["bash", str(repo / ".githooks" / "pre-push")]
    result = subprocess.run(  # noqa: S603 - fixture hook, returncode asserted by callers
        command, cwd=repo, env=env, input="", capture_output=True, text=True, timeout=20, check=False
    )
    assert result.returncode == suite_exit, result.stdout + result.stderr
    assert env_log.exists(), "suite did not run"
    assert (
        "FAKE HEAVY HELPER" in result.stdout
        if helper_exists
        else ("heavy-suite: helper missing; running unqueued" in result.stderr)
    )
    assert all(f"{key}=<unset>" in env_log.read_text() for key in git_keys)
    assert "PREPUSH=1" in env_log.read_text()


@pytest.mark.parametrize("script", ["harness_probe", "harness_probe_native", "harness_probe_t3", "harness_probe_aqua"])
@pytest.mark.parametrize("missing", ["contract", "runtime", "native", "t3", "aqua"])
def test_harness_runtime_mapping_escalates_when_companion_is_missing(tmp_path: Path, script, missing) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    for companion in ("contract", "runtime", "native", "t3", "aqua"):
        if companion != missing:
            (test_root / f"test_harness_probe_{companion}.py").write_text("test placeholder\n")
    env, pytest_log = _cli_root_env(tmp_path, test_root)
    env["BRAINLAYER_CHANGED_FILES"] = f"scripts/{script}.py"

    result = _run_cli_root_script(env)

    assert result.returncode == 0, result.stdout
    assert "mapped tests plus fixed smoke" in result.stdout
    assert f"unmapped: scripts/{script}.py" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()


IDX_FOCUSED_MAPPINGS = (
    ("ingest/t3_bookmark", ("test_t3_ingest_bookmark.py", "test_ingest_t3.py")),
    (
        "maintenance_calendar",
        (
            "test_maintenance_calendar.py",
            "test_maintenance_calendar_leases.py",
            "test_index_calendar_custody.py",
            "test_index_calendar_deferrals.py",
            "test_backup_occurrence.py",
        ),
    ),
    (
        "ingest/t3",
        (
            "test_ingest_t3.py",
            "test_t3_ingest_deferred_embedding.py",
            "test_t3_ingest_bookmark.py",
            "test_health_check.py",
            "test_paths.py",
            "test_t3_thread_tables.py",
            "test_t3_ownership.py",
            "test_t3_session_coverage.py",
        ),
    ),
    (
        "index_new",
        (
            "test_source_class.py",
            "test_ingest_t3.py",
            "test_t3_ingest_deferred_embedding.py",
            "test_context_pipeline.py",
            "test_index_empty_content.py",
            "test_index_checkpoint_boundary.py",
            "test_index_checkpoint_durability.py",
            "test_index_completion.py",
            "test_cli_index_calendar.py",
            "test_cli_index_writers.py",
            "test_index_convergence.py",
        ),
    ),
    (
        "embeddings",
        (
            "test_embedding_truncation.py",
            "test_embedding_device.py",
            "test_index_completion.py",
            "test_bge_direct.py",
        ),
    ),
    ("bge_direct", ("test_bge_direct.py", "test_helper_start.py")),
    ("bge_folder", ("test_bge_direct.py", "test_helper_start.py")),
    (
        "mcp/tools",
        (
            "test_mcp_package.py",
            "test_mcp_palette.py",
            "test_mcp_input_schema_limits.py",
            "test_mcp_timeout.py",
            "test_tool_count_drift.py",
            "test_retire_python_mcp.py",
        ),
    ),
    ("index_budget", ("test_index_calendar_custody.py", "test_cli_index_calendar.py")),
)


@pytest.mark.parametrize("module,expected", IDX_FOCUSED_MAPPINGS)
def test_changed_only_scope_maps_idx_cohort_modules(tmp_path: Path, module, expected) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    for name in expected:
        (test_root / name).write_text("test placeholder\n")
    env, pytest_log = _cli_root_env(tmp_path, test_root)
    env["BRAINLAYER_CHANGED_FILES"] = f"src/brainlayer/{module}.py"
    result = _run_cli_root_script(env)
    assert result.returncode == 0, result.stdout + result.stderr
    logged = pytest_log.read_text()
    for name in expected:
        assert str(test_root / name) in logged
    assert "falling back to full pytest unit suite" not in result.stdout
    assert f"{test_root}/ -v" not in logged


T3_SIDE_TABLE_SUITES = (
    "test_t3_thread_tables.py",
    "test_runtime_store.py",
    "test_runtime_ddl_ledger.py",
    "test_index_first_calendar_bootstrap.py",
    "test_ingest_t3.py",
)


@pytest.mark.parametrize("module", ["t3_thread_tables", "runtime_store"])
def test_changed_only_side_table_modules_run_the_writer_contract_and_bootstrap(tmp_path: Path, module) -> None:
    """T3 PR 3.1: the side-table DDL and its runtime pin must run all five suites, or escalate."""
    test_root = tmp_path / "tests"
    test_root.mkdir()
    for name in T3_SIDE_TABLE_SUITES:
        (test_root / name).write_text("test placeholder\n")
    env, pytest_log = _cli_root_env(tmp_path, test_root)
    env["BRAINLAYER_CHANGED_FILES"] = f"src/brainlayer/{module}.py"
    result = _run_cli_root_script(env)
    assert result.returncode == 0, result.stdout + result.stderr
    logged = pytest_log.read_text()
    for name in T3_SIDE_TABLE_SUITES:
        assert str(test_root / name) in logged
    assert f"{test_root}/ -v" not in logged

    # A missing companion must not narrow the gate: the module is reported unmapped.
    (test_root / "test_runtime_ddl_ledger.py").unlink()
    (tmp_path / "missing").mkdir()
    escalated, _escalated_log = _cli_root_env(tmp_path / "missing", test_root)
    escalated["BRAINLAYER_CHANGED_FILES"] = f"src/brainlayer/{module}.py"
    result = _run_cli_root_script(escalated)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"unmapped: src/brainlayer/{module}.py" in result.stdout


@pytest.mark.parametrize(
    "module,expected,missing",
    [(module, expected, missing) for module, expected in IDX_FOCUSED_MAPPINGS for missing in expected],
)
def test_idx_cohort_mapping_escalates_when_a_companion_is_missing(tmp_path: Path, module, expected, missing) -> None:
    test_root = tmp_path / "tests"
    test_root.mkdir()
    for name in expected:
        if name != missing:
            (test_root / name).write_text("test placeholder\n")
    env, pytest_log = _cli_root_env(tmp_path, test_root)
    env["BRAINLAYER_CHANGED_FILES"] = f"src/brainlayer/{module}.py"
    result = _run_cli_root_script(env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "mapped tests plus fixed smoke" in result.stdout
    assert f"unmapped: src/brainlayer/{module}.py" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text()


@pytest.mark.parametrize("workflow", ["brainbar-release.yml", "ci.yml", "unowned.yaml"])
def test_workflow_changes_run_referencing_guards_or_escalate(tmp_path, workflow):
    test_root = tmp_path / "tests"
    test_root.mkdir()
    references = {
        "test_brainbar_release_workflow.py": "brainbar-release.yml",
        "test_release_version_sync.py": "brainbar-release.yml",
        "test_ci_swift_gate.py": "ci.yml",
        "test_fleet_watchdog.py": "ci.yml",
        "test_ci_crash_sweeps.py": "generic CI contract",
    }
    for name, reference in references.items():
        (test_root / name).write_text(reference + "\n")
    env, pytest_log = _cli_root_env(tmp_path, test_root)
    env["BRAINLAYER_CHANGED_FILES"] = f".github/workflows/{workflow}"
    result = _run_cli_root_script(env)
    assert result.returncode == 0, result.stdout + result.stderr
    unit = pytest_log.read_text().splitlines()[0]
    expected = {
        name
        for name, reference in references.items()
        if reference == workflow or (workflow == "ci.yml" and name.startswith("test_ci_"))
    }
    if expected:
        assert all(str(test_root / name) in unit for name in expected)
        assert all(str(test_root / name) not in unit for name in references.keys() - expected)
        assert f"{test_root}/ -v" not in unit
    else:
        assert f"unmapped: .github/workflows/{workflow}" in result.stdout
        assert f"{test_root}/ -v" not in unit


@pytest.mark.parametrize("missing", ["test_ci_swift_gate.py", "test_ci_crash_sweeps.py"])
def test_ci_workflow_missing_named_contract_escalates(tmp_path, missing):
    test_root = tmp_path / "tests"
    test_root.mkdir()
    for name in ["test_ci_swift_gate.py", "test_ci_crash_sweeps.py", "test_fleet_watchdog.py"]:
        if name != missing:
            (test_root / name).write_text("ci.yml\n")
    env, pytest_log = _cli_root_env(tmp_path, test_root)
    env["BRAINLAYER_CHANGED_FILES"] = ".github/workflows/ci.yml"
    result = _run_cli_root_script(env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "unmapped: .github/workflows/ci.yml" in result.stdout
    assert f"{test_root}/ -v" not in pytest_log.read_text().splitlines()[0]


def test_changed_only_scope_maps_hotlane_budget_to_its_owners(tmp_path: Path) -> None:
    """S22: unmapped, hotlane_budget.py escalated a changed-only push to the full suite (11,541
    tests) and timed out the 1,800 s heavy-suite slot."""
    test_root = tmp_path / "tests"
    test_root.mkdir()
    owners = (
        "test_hotlane_cpu_budget.py",
        "test_hotlane_cpu_active_budget.py",
        "test_hotlane_backpressure.py",
        "test_hotlane_brainbar_daemon.py",
    )
    for name in owners:
        (test_root / name).write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/hotlane_budget.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    logged = pytest_log.read_text()
    for name in owners:
        assert str(test_root / name) in logged
    assert "unmapped: src/brainlayer/hotlane_budget.py" not in result.stdout + result.stderr
    assert "falling back to full pytest unit suite" not in result.stdout
    assert f"{test_root}/ -v" not in logged


def test_changed_only_scope_maps_t3_provenance_to_its_owners(tmp_path: Path) -> None:
    """Unmapped, t3_provenance.py (#1628) escalated the v1.5.90 tag push to the full suite and
    timed out the 1,800 s heavy-suite slot twice (2026-11-04)."""
    test_root = tmp_path / "tests"
    test_root.mkdir()
    owners = (
        "test_t3_app_provenance.py",
        "test_t3_linkage_alarm.py",
        "test_t3_runtime_alarm_dedup.py",
    )
    owners += (
        "test_codex_zst_provenance.py",
        "test_codex_zst_identity.py",
        "test_codex_zst_header_retention.py",
        "test_codex_zst_acceptance.py",
    )
    for name in owners:
        (test_root / name).write_text("test placeholder\n")

    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)

    env = _script_env()
    env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    env["BRAINLAYER_TEST_ROOT"] = str(test_root)
    env["BRAINLAYER_USE_UV"] = "0"
    env["BRAINLAYER_PREPUSH"] = "1"
    env["BRAINLAYER_PREPUSH_SCOPE"] = "changed-only"
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/t3_provenance.py"
    env["PYTEST_LOG"] = str(pytest_log)
    env["BUN_LOG"] = str(bun_log)

    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env)

    assert result.returncode == 0
    logged = pytest_log.read_text()
    for name in owners:
        assert str(test_root / name) in logged
    assert "unmapped: src/brainlayer/t3_provenance.py" not in result.stdout + result.stderr
    assert "falling back to full pytest unit suite" not in result.stdout
    assert f"{test_root}/ -v" not in logged


def _deadline_probe_helper(tmp_path: Path) -> tuple[Path, Path]:
    """A heavy-suite helper stand-in that records the deadline argv and wrapper wall limit it got."""
    record = tmp_path / "helper-argv.log"
    helper = tmp_path / "deadline_probe_helper.py"
    helper.write_text(
        "import os, subprocess, sys\n"
        f"open({str(record)!r}, 'w').write(repr(sys.argv[1:]) + '\\n' + "
        "os.environ.get('GOLEMS_HEAVY_TIMEOUT_SECONDS', '<unset>') + '\\n')\n"
        "sys.exit(subprocess.call(sys.argv[2:]))\n"
    )
    return helper, record


@pytest.mark.parametrize(
    ("kind", "want_seconds", "want_wall"),
    [("tag", "5400", "5460"), ("branch", "5400", "5460"), ("tag+branch", "5400", "5460")],
)
def test_pre_push_hook_gives_a_tag_push_the_release_gate_budget(
    tmp_path: Path, kind: str, want_seconds: str, want_wall: str
) -> None:
    """v1.5.91's tag range mapped the full suite and died twice at the 1800 s deadline (exit 124,
    no failing test). The outer ceiling admits full runs; selection bounds small runs separately."""
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    helper, record = _deadline_probe_helper(tmp_path)
    sha = _rev_parse(repo, "v1.1.0")
    lines = []
    if "tag" in kind:
        lines.append(f"refs/tags/v1.1.0 {sha} refs/tags/v1.1.0 {'0' * 40}")
    if "branch" in kind:
        lines.append(f"refs/heads/main {sha} refs/heads/main {'0' * 40}")
    extra = {"GOLEMS_HEAVY_SUITE_HELPER": str(helper), "HOME": str(tmp_path)}

    result = _run_hook(repo, env_log, "\n".join(lines) + "\n", extra_env=extra)

    assert result.returncode == 0, result.stdout + result.stderr
    argv, wall = record.read_text().splitlines()
    assert f"'--seconds', '{want_seconds}'" in argv
    assert wall == want_wall


@pytest.mark.parametrize(
    ("kind", "changed", "seconds"),
    [
        ("branch", "src/brainlayer/drain.py", "1800"),
        ("branch", "tests/test_small.py", "1800"),
        ("tag", "tests/test_small.py", "5400"),
    ],
)
def test_hook_budget_follows_resolved_selection(tmp_path: Path, kind: str, changed: str, seconds: str) -> None:
    repo, env_log = _repo_with_the_pre_push_hook(tmp_path)
    # Put map calls on the same timeline as both deadlines, before any receipt lock.
    runner = SCRIPT_PATH.read_text().replace(
        "map_changed_files_to_pytests() {", 'map_changed_files_to_pytests() { echo map >> "$DEADLINE_LOG"'
    )
    (repo / "scripts/run_tests.sh").write_text(runner)
    test_root = tmp_path / "tests"
    test_root.mkdir()
    (test_root / "test_small.py").write_text("def test_small(): pass\n")
    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=None)
    record = tmp_path / "deadlines.log"
    (repo / "scripts/ci/run_with_deadline.py").write_text(
        "import subprocess, sys\n"
        f"with open({str(record)!r}, 'a') as f: f.write(sys.argv[sys.argv.index('--seconds')+1] + '\\n')\n"
        "raise SystemExit(subprocess.call(sys.argv[sys.argv.index('--')+1:]))\n"
    )
    sha = _rev_parse(repo, "v1.1.0")
    ref = "refs/tags/v1.1.0" if kind == "tag" else "refs/heads/main"
    result = _run_hook(
        repo,
        env_log,
        f"{ref} {sha} {ref} {'0' * 40}\n",
        extra_env={
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "BRAINLAYER_TEST_ROOT": str(test_root),
            "BRAINLAYER_USE_UV": "0",
            "BRAINLAYER_PREPUSH_SCOPE": "changed-only",
            "BRAINLAYER_CHANGED_FILES": changed,
            "DEADLINE_LOG": str(record),
            "PYTEST_LOG": str(pytest_log),
            "BUN_LOG": str(bun_log),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    expected = ["5400", seconds, "map"] if kind == "tag" else ["5400", "map", seconds, "map"]
    assert record.read_text().splitlines() == expected


@pytest.mark.parametrize("source", ["backup_daily", "supervisor_guard"])
def test_changed_only_policy_source_runs_retirement_inventory(tmp_path, source):
    test_root = tmp_path / "tests"
    test_root.mkdir()
    for name in (
        f"test_{source}.py",
        "test_retirement_inventory.py",
        "test_retirement_source.py",
        "test_think_recall_integration.py",
    ):
        (test_root / name).write_text("placeholder\n")
    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env.update(
        PATH=f"{tmp_path / 'bin'}:{env['PATH']}",
        BRAINLAYER_TEST_ROOT=str(test_root),
        BRAINLAYER_USE_UV="0",
        BRAINLAYER_PREPUSH="1",
        BRAINLAYER_PREPUSH_SCOPE="changed-only",
        BRAINLAYER_CHANGED_FILES=f"src/brainlayer/{source}.py",
        PYTEST_LOG=str(pytest_log),
        BUN_LOG=str(bun_log),
    )
    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert str(test_root / "test_retirement_inventory.py") in pytest_log.read_text()


@pytest.mark.parametrize(
    "source,owners",
    [
        (
            "zstd_stream.py",
            (
                "test_codex_zstd_stream.py",
                "test_codex_zst_decoder_limits.py",
                "test_backup_zstd.py",
                "test_retirement_ratchet.py",
            ),
        ),
        ("ingest/codex.py", ("test_ingest_codex.py", "test_codex_zstd_stream.py")),
        (
            "codex_zst.py",
            (
                "test_codex_zst_watcher.py",
                "test_jsonl_watcher.py",
                "test_codex_zst_tailer.py",
                "test_codex_zst_prefix.py",
                "test_codex_zst_checkpoint_guards.py",
                "test_codex_zst_legacy_replay.py",
                "test_codex_zst_restart.py",
                "test_codex_zst_resume_registry.py",
            ),
        ),
        (
            "ingest/codex_manifest.py",
            (
                "test_codex_zst_manifest.py",
                "test_watcher_bridge.py",
                "test_codex_zst_manifest_reader.py",
                "test_codex_zst_manifest_outcomes.py",
                "test_codex_zst_provenance.py",
                "test_codex_zst_dedup_reader.py",
                "test_codex_zst_replay_guards.py",
                "test_codex_zst_alias.py",
                "test_codex_zst_receipts.py",
                "test_retirement_ratchet.py",
            ),
        ),
        (
            "watcher.py",
            (
                "test_jsonl_watcher.py",
                "test_codex_zst_watcher.py",
                "test_codex_zst_admission_guards.py",
                "test_codex_zst_prefix.py",
                "test_codex_zst_checkpoint_guards.py",
                "test_codex_zst_legacy_replay.py",
                "test_codex_zst_restart.py",
                "test_codex_zst_resume_registry.py",
                "test_codex_zst_lifecycle.py",
                "test_codex_zst_conversations.py",
                "test_codex_zst_header_retention.py",
                "test_codex_zst_acceptance.py",
                "test_retirement_ratchet.py",
            ),
        ),
        (
            "watcher_bridge.py",
            (
                "test_watcher_bridge.py",
                "test_codex_zst_reconcile_failure.py",
                "test_codex_zst_conversations.py",
                "test_codex_zst_manifest.py",
                "test_codex_zst_provenance.py",
                "test_codex_zst_acceptance.py",
            ),
        ),
        (
            "t3_provenance.py",
            (
                "test_t3_app_provenance.py",
                "test_t3_linkage_alarm.py",
                "test_t3_runtime_alarm_dedup.py",
                "test_codex_zst_provenance.py",
                "test_codex_zst_identity.py",
                "test_codex_zst_header_retention.py",
                "test_codex_zst_acceptance.py",
            ),
        ),
        ("cli/__init__.py", CLI_ROOT_SUITES + ("test_codex_zst_acceptance.py", "test_codex_zst_cli_guards.py")),
    ],
)
@pytest.mark.parametrize("missing", [False, True])
def test_zst_owner_mapping_requires_primary_and_includes_available_owners(tmp_path, source, owners, missing):
    _assert_zst_owner_mapping(tmp_path, source, owners, missing)


def _assert_zst_owner_mapping(tmp_path, source, owners, missing):
    root = tmp_path / "tests"
    root.mkdir()
    for name in owners[1:] if missing else owners:
        (root / name).write_text("test placeholder\n")
    pytest_log, bun_log = _make_stub_bin(tmp_path, pytest_exit=0, bun_exit=0)
    env = _script_env()
    env.update(
        PATH=f"{tmp_path / 'bin'}:{env['PATH']}",
        BRAINLAYER_TEST_ROOT=str(root),
        BRAINLAYER_USE_UV="0",
        BRAINLAYER_PREPUSH="1",
        BRAINLAYER_PREPUSH_SCOPE="changed-only",
        BRAINLAYER_CHANGED_FILES=f"src/brainlayer/{source}",
        PYTEST_LOG=str(pytest_log),
        BUN_LOG=str(bun_log),
    )
    result = subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout
    if missing:
        assert "running mapped tests plus fixed smoke" in result.stdout
        assert str(root / owners[0]) not in pytest_log.read_text().split()
        assert f"{root}/ -v" not in pytest_log.read_text()
    else:
        assert "falling back to full pytest unit suite" not in result.stdout
        assert all(str(root / name) in pytest_log.read_text() for name in owners)


def test_cli_mapping_before_later_zst_owners_exist(tmp_path):
    _assert_zst_owner_mapping(tmp_path, "cli/__init__.py", CLI_ROOT_SUITES, False)


MEASURED_OWNER_MAPPINGS = (
    (
        "enrichment_replay",
        (
            "test_provenance_integration.py",
            "test_enrichment_controller.py",
            "test_enrichment_preserves_chunk_origin.py",
            "test_writer_telemetry_misc_paths.py",
            "test_deferred_mcp_provenance_guard.py",
            "test_enrichment_v2.py",
            "test_number_mask.py",
            "test_chunk_origin_provenance.py",
            "test_transport_replay_attribution.py",
            "test_enrichment_replay_local.py",
            "test_chunk_write_contract.py",
            "test_retirement_controller_import_guard.py",
        ),
    ),
    ("hooks/indexer", ("test_realtime_hooks.py", "test_hook_write_scrub.py", "test_number_mask.py")),
    (
        "kg_repo",
        (
            "test_phase3_digest.py",
            "test_kg_hybrid_retrieval.py",
            "test_kg_standard.py",
            "test_kg_schema.py",
            "test_entity_fact_correction_judge.py",
            "test_entity_type_sync.py",
            "test_entity_parent_relations.py",
            "test_kg_promotion.py",
            "test_precompact_chunk_origin.py",
            "test_search_gaps.py",
            "test_entity_contracts.py",
            "test_entity_dedup.py",
            "test_linkedin_import.py",
            "test_hebrew_alias.py",
            "test_6pm_entity_upgrades.py",
            "test_kg_extraction.py",
            "test_kg_quality.py",
            "test_kg_rebuild.py",
            "test_audit_recursion_filter.py",
            "test_smart_search_entity_dedup.py",
            "test_search_implicit_entity_recall.py",
            "test_number_mask.py",
        ),
    ),
    ("pipeline/agent_enrichment", ("test_number_mask.py",)),
    (
        "pipeline/digest",
        (
            "test_phase3_digest.py",
            "test_digest_pipeline_v2.py",
            "test_digest_connect.py",
            "test_digest_enrichment.py",
            "test_retired_digest_ner.py",
            "test_retired_digest_callback.py",
            "test_retired_digest_facets.py",
            "test_entity_contracts.py",
            "test_entity_fact_correction_judge.py",
            "test_kg_promotion.py",
            "test_smart_search_entity_dedup.py",
            "test_hebrew_alias.py",
            "test_6pm_entity_upgrades.py",
            "test_number_mask.py",
            "test_secret_scrub_at_rest.py",
            "test_scrub_before_cloud.py",
        ),
    ),
)


@pytest.mark.parametrize("module,expected", MEASURED_OWNER_MAPPINGS)
def test_changed_only_scope_runs_exactly_the_measured_owners_or_escalates(tmp_path: Path, module, expected) -> None:
    """Unmapped, these five made the v1.6.35 tag push run the full suite."""
    changed = f"src/brainlayer/{module}.py"
    test_root = tmp_path / "tests"
    test_root.mkdir()
    for name in (*expected, "test_unrelated.py"):
        (test_root / name).write_text("test placeholder\n")
    env, pytest_log = _cli_root_env(tmp_path, test_root)
    env["BRAINLAYER_CHANGED_FILES"] = changed
    result = _run_cli_root_script(env)
    assert result.returncode == 0, result.stdout + result.stderr
    logged = pytest_log.read_text()
    (unit_args,) = [args for args in _pytest_args(pytest_log) if "-m" in args]
    for name in expected:
        assert str(test_root / name) in unit_args
    assert "test_unrelated.py" not in logged
    assert f"unmapped: {changed}" not in result.stdout
    assert f"{test_root}/ -v" not in logged

    # The same change on a tag push, with one owner renamed away: the release gate runs everything.
    (test_root / expected[-1]).unlink()
    (tmp_path / "missing").mkdir()
    escalated, escalated_log = _cli_root_env(tmp_path / "missing", test_root)
    escalated["BRAINLAYER_CHANGED_FILES"] = changed
    _expose_pytest_stub_as_module(tmp_path / "missing", escalated)
    escalated["BRAINLAYER_PREPUSH_TAG"] = "v9.9.9"
    result = _run_cli_root_script(escalated)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"unmapped: {changed}" in result.stdout
    assert f"{test_root}/ -v" in escalated_log.read_text()


def test_changed_only_includes_nested_imports_and_patches(tmp_path):
    root = tmp_path / "tests"
    nested = root / "recovery_oracle"
    nested.mkdir(parents=True)
    (root / "test_write_queue.py").touch()
    (nested / "test_import.py").write_text("from brainlayer import (\n    queue_io as queue,\n)\n")
    (nested / "test_patch.py").write_text('patch("brainlayer.queue_io.enqueue_store")\n')
    (nested / "test_other.py").write_text("from brainlayer import queue_io_other\n")
    (root / "test_engine.py").write_text("import brainlayer.queue_io\n")
    (root / "test_eval_framework.py").write_text("import brainlayer.queue_io\n")
    env, log = _cli_root_env(tmp_path, root)
    env["BRAINLAYER_CHANGED_FILES"] = "src/brainlayer/queue_io.py"
    result = _run_cli_root_script(env)
    assert result.returncode == 0, result.stdout + result.stderr
    args = log.read_text()
    assert str(nested / "test_import.py") in args
    assert str(nested / "test_patch.py") in args
    assert "test_other.py" not in args
    assert str(root / "test_engine.py") not in args.split()
    assert f"--ignore={root / 'test_engine.py'}" in args.split()
    assert args.split().count(str(root / "test_eval_framework.py")) == 1
    assert str(root / "test_eval_framework.py") not in args.splitlines()[0].split()


@pytest.mark.parametrize(
    ("module", "owners", "missing"),
    [
        (module, owners, missing)
        for module, owners in [
            (
                "engine",
                (
                    "engine_synthetic",
                    "engine_routes_flat_scan",
                    "search_profile",
                    "consumer_scoping",
                    "think_recall_integration",
                    "audit_recursion_filter",
                    "phase2",
                ),
            ),
            ("rerank", ("rerank", "helper_tiered_embedder", "brainbar_hybrid_helper")),
            ("phonetic", ("hebrew_alias", "prompt_hook_work")),
            ("mcp/_shared", ("vector_store_readonly", "mcp_format", "search_routing", "normalize_project", "phase5")),
            ("pipeline/correction_detection", ("correction_detection_gate", "watcher_bridge")),
            ("preview", ("script_readonly_uris",)),
            ("backup_lock", ("backup_age",)),
        ]
        for missing in (None, *owners)
    ],
)
def test_release_requires_every_module_owner(tmp_path, module, owners, missing):
    root = tmp_path / "tests"
    root.mkdir()
    (root / "test_engine.py").write_text("import brainlayer.engine\n")
    dotted = module.replace("/", ".")
    (root / "test_importer.py").write_text(f"import brainlayer.{dotted}\n")
    for owner in owners:
        if owner != missing:
            (root / f"test_{owner}.py").touch()
    env, log = _cli_root_env(tmp_path, root)
    _expose_pytest_stub_as_module(tmp_path, env)
    changed = f"src/brainlayer/{module}.py"
    env.update(BRAINLAYER_CHANGED_FILES=changed, BRAINLAYER_PREPUSH_TAG="v9.9.9")
    result = _run_cli_root_script(env)
    assert result.returncode == 0, result.stdout + result.stderr
    args = log.read_text().split()
    assert str(root / "test_engine.py") not in args
    assert f"--ignore={root / 'test_engine.py'}" in args
    if missing:
        assert f"unmapped: {changed}" in result.stdout
        assert f"{root}/" in args
    else:
        assert f"{root}/" not in args
        assert all(str(root / f"test_{owner}.py") in args for owner in owners)
