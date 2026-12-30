"""Shared test fixtures for BrainLayer tests."""

import os

# Git exports repository-routing variables to hooks. They override even explicit `git -C` calls,
# so a pytest fixture that creates a disposable repository can otherwise write into the checkout
# whose pre-push hook launched the suite. Scrub the whole family before test modules, fixtures, or
# subprocesses can observe it.
for _git_env_key in tuple(os.environ):
    if _git_env_key.startswith("GIT_"):
        os.environ.pop(_git_env_key, None)

import builtins
import functools
import gc
import hashlib
import importlib
import io
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from types import SimpleNamespace

_PROTECTED_TEST_HOME = Path.home().resolve()
# Read before any fixture swaps HOME: resolving `node` needs the operator's own runtime store.
_OPERATOR_PATH = os.environ.get("PATH", os.defpath)
_OPERATOR_BRAINBAR_SOCKET_PATH = os.environ.get("BRAINBAR_SOCKET_PATH")
_OPERATOR_MCP_SOCKET = os.environ.get("BRAINLAYER_MCP_SOCKET")

# Some test modules import brainlayer.config during collection. Import it first while HOME points
# at an empty directory so its production entrypoint behavior cannot load the developer's env file
# into the pytest process or its subprocesses. A deliberately forced early plugin import (`-p
# brainlayer.config`) happens before conftest discovery; in that shape, discard every assignment
# named by the user env file before reloading the module under the same isolated HOME.
_brainlayer_config = sys.modules.get("brainlayer.config")
if _brainlayer_config is not None:
    try:
        _user_env_lines = (
            (_PROTECTED_TEST_HOME / ".config" / "brainlayer" / "brainlayer.env")
            .read_text(encoding="utf-8")
            .splitlines()
        )
    except (OSError, UnicodeDecodeError):
        _user_env_lines = []
    for _line in _user_env_lines:
        _assignment = _brainlayer_config._split_env_assignment(_line)
        if _assignment is not None:
            os.environ.pop(_assignment[0], None)

_original_home = os.environ.get("HOME")
with tempfile.TemporaryDirectory(prefix="brainlayer-pytest-import-home-") as _import_home:
    os.environ["HOME"] = _import_home
    if _brainlayer_config is None:
        importlib.import_module("brainlayer.config")
    else:
        importlib.reload(_brainlayer_config)
if _original_home is None:
    os.environ.pop("HOME", None)
else:
    os.environ["HOME"] = _original_home

import pytest

from scripts.check_stray_apps import find_stray_apps


@pytest.fixture(autouse=True)
def isolated_doctor_install_prefix(request, monkeypatch):
    """Doctor fixtures never infer their running install from the test launcher."""
    if request.node.path.name in {"test_doctor.py", "test_doctor_cli_path.py", "test_retire_python_mcp.py"}:
        monkeypatch.setattr(sys, "prefix", str(request.getfixturevalue("tmp_path") / "doctor-dev-venv"))


def _git_probe(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def outside_repo_dir():
    """Small no-checkout fixtures need real isolation from Git AND Python ancestor walkers.

    tmp_path lives inside this checkout's .build.noindex. A Git ceiling cannot protect consumers
    that scrub GIT_* or walk .git ancestors themselves. Keep this exception short-lived, including
    when a test or the precondition fails; bulky test output still belongs under tmp_path.
    """
    with tempfile.TemporaryDirectory(prefix="brainlayer-outside-repo-") as directory:
        root = Path(directory).resolve()
        for ancestor in (root, *root.parents):
            marker = ancestor / ".git"
            assert not (marker.exists() or marker.is_symlink()), f"outside_repo_dir has a Git ancestor: {ancestor}"
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        probe = subprocess.run(
            ["git", "rev-parse", "--git-dir"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert probe.returncode != 0, f"outside_repo_dir discovered a Git checkout: {probe.stdout.strip()}"
        yield root


def _shared_git_snapshot(common_dir: Path) -> dict[str, str]:
    commands = {
        "core.bare": ("config", "--local", "--get", "core.bare"),
        "user.*": ("config", "--local", "--null", "--get-regexp", "^user\\."),
        "origin/main": ("rev-parse", "--verify", "--quiet", "refs/remotes/origin/main"),
    }
    snapshot: dict[str, str] = {}
    for label, command in commands.items():
        result = _git_probe(f"--git-dir={common_dir}", *command)
        if result.returncode not in (0, 1):
            pytest.fail(
                f"shared Git guard could not read {label}: {result.stderr.strip() or f'exit {result.returncode}'}"
            )
        snapshot[label] = "<absent>" if label == "origin/main" and result.returncode == 1 else result.stdout
    return snapshot


@pytest.fixture(scope="session", autouse=True)
def guard_shared_git_state():
    """Reject shared config/ref rewrites, allowing concurrent fetch fast-forwards."""
    repo_root = Path(__file__).resolve().parents[1]
    common_result = _git_probe("rev-parse", "--git-common-dir", cwd=repo_root)
    if common_result.returncode != 0:
        yield
        return

    common_dir = Path(common_result.stdout.strip())
    if not common_dir.is_absolute():
        common_dir = (repo_root / common_dir).resolve()
    bare_result = _git_probe("rev-parse", "--is-bare-repository", cwd=repo_root)
    if bare_result.returncode != 0:
        pytest.fail(f"shared Git guard could not classify checkout: {bare_result.stderr.strip()}")
    if bare_result.stdout.strip() != "false":
        pytest.fail(
            "shared Git guard requires a non-bare checkout at session start; "
            f"got {bare_result.stdout.strip()!r} for {repo_root}"
        )

    initial = _shared_git_snapshot(common_dir)
    yield
    final = _shared_git_snapshot(common_dir)
    changed = [label for label in initial if initial[label] != final[label]]
    if "origin/main" in changed and "<absent>" not in (initial["origin/main"], final["origin/main"]):
        ancestry = _git_probe(
            f"--git-dir={common_dir}",
            "merge-base",
            "--is-ancestor",
            initial["origin/main"].strip(),
            final["origin/main"].strip(),
        )
        if ancestry.returncode == 0:
            changed.remove("origin/main")
    if changed:
        pytest.fail("shared Git state changed during pytest: " + ", ".join(changed))


# Deterministic CLI output for assertions: several tests compare CLI messages as plain
# strings, and ANSI color escapes mid-sentence broke 3 test_installable_build assertions
# in color-enabled environments (2026-08-02; NO_COLOR=1 -> 3 passed, verified). Pin the
# test env here — the single place every pytest path (pre-push gate, CI, dev shell)
# flows through — so pass/fail cannot depend on the caller's terminal.
os.environ["NO_COLOR"] = "1"
# Storage tests compare exact text, so the machine's own setting must not reach them.
# The env file beats this value; hide_the_machines_number_mask_setting covers that.
os.environ["BRAINLAYER_MASK_PERSONAL_NUMBERS"] = "off"
os.environ.pop("FORCE_COLOR", None)
os.environ.setdefault("TERM", "dumb")

ENGINE_TEST_MARK = "engine"
ENGINE_TEST_EXCLUDED_FILES = {
    "tests/test_agent_profiles.py",
    "tests/test_behavioral_pr_loop.py",
    "tests/test_brainbar_build_app_guards.py",
    "tests/test_cli_direct_sqlite.py",
    "tests/test_cli_enrich.py",
    "tests/test_dashboard.py",
    "tests/test_dev_dependencies.py",
    "tests/test_enrich_defaults.py",
    "tests/test_git_learning.py",
    "tests/test_launchd_hygiene.py",
    "tests/test_newsyslog_config.py",
    "tests/test_run_tests_script.py",
    "tests/test_wizard.py",
}
ENGINE_TEST_EXCLUDED_DIR_PARTS = {
    "tests/mock_mcp",
}
ENGINE_TEST_FILES = frozenset(
    rel_path
    for path in (Path(__file__).resolve().parents[1] / "tests").rglob("test_*.py")
    if (rel_path := path.relative_to(Path(__file__).resolve().parents[1]).as_posix()) not in ENGINE_TEST_EXCLUDED_FILES
    and not any(rel_path.startswith(prefix) for prefix in ENGINE_TEST_EXCLUDED_DIR_PARTS)
)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register externally injectable Wave 5 benchmark implementations."""
    parser.addoption(
        "--wave5-ledger-factory",
        metavar="MODULE:ATTRIBUTE",
        help="Run the Wave 5 ledger contract against an external factory.",
    )
    parser.addoption(
        "--wave5-candidate-producer",
        metavar="MODULE:ATTRIBUTE",
        help="Run the Wave 5 correction benchmark against an external producer.",
    )


def pytest_configure(config):
    """Register custom pytest marks, and arm the DB-open guards before anything is collected."""
    build_root = Path(__file__).resolve().parents[1] / ".build.noindex"
    temp_root = build_root / "pytest"
    if build_root.resolve() != build_root or not temp_root.resolve().is_relative_to(build_root):
        raise pytest.UsageError(f"pytest output must stay inside {build_root}: {temp_root.resolve()}")
    if config.option.basetemp:
        requested = Path(config.option.basetemp).absolute()
        base = requested.resolve()
        if requested.is_relative_to(build_root) and not base.is_relative_to(build_root):
            raise pytest.UsageError(f"pytest output must stay inside {build_root}: {requested} -> {base}")
        if base == temp_root or not base.is_relative_to(temp_root):
            # Keep independent explicit basetemps independent without writing outside this tree.
            key = hashlib.sha256(str(base).encode()).hexdigest()[:12]
            base = temp_root / f"{base.name}-{key}"
        if not base.resolve().is_relative_to(build_root):
            raise pytest.UsageError(f"pytest output must stay inside {build_root}: {base.resolve()}")
        config.option.basetemp = str(base)
    temp_root.mkdir(parents=True, exist_ok=True)
    os.environ["PYTEST_DEBUG_TEMPROOT"] = str(temp_root)
    # CI logs are public. Fixture repositories that copy only this conftest have no such file;
    # test_the_whole_suite_uses_the_plugin fails if the real suite ever runs without it.
    if Path(__file__).with_name("hidden_environment.py").is_file():
        from tests import hidden_environment

        if not config.pluginmanager.is_registered(hidden_environment):
            config.pluginmanager.register(hidden_environment, "hidden-environment")
    _install_db_open_guards()
    _install_runtime_write_guards()
    _install_sqlite_lock_guard()
    helper = Path(__file__).resolve().parent / "socket_hygiene" / "sitecustomize.py"
    if helper.is_file():
        spec = importlib.util.spec_from_file_location("_brainlayer_test_socket_hygiene", helper)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    os.environ["BRAINLAYER_FORBID_BRAINBAR_SOCKET"] = "1"
    missing_socket = f"/tmp/brainlayer-pytest-{uuid.uuid4().hex}.sock"
    os.environ["BRAINBAR_SOCKET_PATH"] = missing_socket
    os.environ["BRAINLAYER_MCP_SOCKET"] = missing_socket
    if helper.is_file():
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(helper.parent), os.environ.get("PYTHONPATH"))))
    config.addinivalue_line(
        "markers",
        "engine: pure-library engine tests (excludes CLI, dashboard, BrainBar, launchd, and root orchestration surfaces)",
    )
    config.addinivalue_line(
        "markers",
        "live: mark test as requiring a live production DB (skipped in CI if DB absent)",
    )


@pytest.hookimpl(trylast=True)  # after an interrupt or -x, pytest tears wide fixtures down in this same hook
def pytest_sessionfinish(session, exitstatus):
    """Inspect the final artifacts after test/fixture teardown, including failed runs."""
    # Nested sessions can import this plugin from another checkout. Ownership follows rootdir,
    # and a main-checkout run must leave sibling worktrees to their own sessions or a CLI sweep.
    # Local parts share one checkout. The supervisor scans it after every part
    # has stopped. Standalone, nested and hosted CI sessions still own their scan.
    local_part = session.config.pluginmanager.hasplugin("scripts.ci.local_collection") and session.config.getoption(
        "--suite-part", default=None
    )
    strays = [] if local_part else find_stray_apps(session.config.rootpath, include_worktrees=False)
    if strays:
        reporter = session.config.pluginmanager.getplugin("terminalreporter")
        if reporter:
            reporter.write_sep(
                "=", "Artifact hygiene: outputs belong in .build.noindex; docs.local keeps text receipts", red=True
            )
            for path in strays:
                reporter.write_line(str(path))
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    # The last test's fixture has already run, so nothing else would report a raw open made after it.
    if _SqliteLockGuard.hits:
        reporter = session.config.pluginmanager.getplugin("terminalreporter")
        if reporter:
            reporter.write_sep("=", "Raw open of a live SQLite file after the last test", red=True)
            for hit in _SqliteLockGuard.hits:
                reporter.write_line(hit)
        if session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_collection_modifyitems(config, items):
    """Make the pure-library engine suite runnable as `pytest -m engine`."""
    repo_root = Path(__file__).resolve().parents[1]
    for item in items:
        path = Path(str(item.fspath)).resolve()
        # A suite outside the repo (an inner probe session loading this conftest) holds no engine file.
        if not path.is_relative_to(repo_root):
            continue
        rel_path = path.relative_to(repo_root).as_posix()
        if rel_path in ENGINE_TEST_FILES:
            item.add_marker(pytest.mark.engine)


@pytest.fixture
def eval_project() -> str:
    """Return a unique project name for each eval test case.

    Prevents cross-case data contamination when eval tests seed brain_store
    chunks. Each test invocation gets its own project namespace.
    """
    return f"eval-{uuid.uuid4().hex[:8]}"


_SUITE_NICE_GET = os.getpriority  # bound at import, so a test's monkeypatch cannot hide a leak


@pytest.fixture(autouse=True)
def hide_the_machines_number_mask_setting(monkeypatch):
    """No test reads the owner's env file for the number mask unless it names a file itself."""
    from brainlayer import number_mask

    monkeypatch.setattr(number_mask, "DEFAULT_ENV_FILE", "/nonexistent/brainlayer.env")
    monkeypatch.delenv("BRAINLAYER_ENV_FILE", raising=False)
    # Pytest removes the folder of a passed test, so the next one can reuse its path.
    number_mask._cached_env_file_setting.cache_clear()


@pytest.fixture(autouse=True)
def forbid_suite_process_renice():
    """Fail the test that raises THIS process's nice value.

    An unprivileged process can never lower its nice again, so one leak poisons every later test
    that sets a child's priority (setpriority -> EPERM). On macOS, hotlane.main() did exactly that
    and blocked the v1.5.91 tag gate at test_supervisor_child, far from the culprit.
    """
    before = _SUITE_NICE_GET(os.PRIO_PROCESS, 0)
    yield
    after = _SUITE_NICE_GET(os.PRIO_PROCESS, 0)
    assert after == before, f"test reniced the suite process {before} -> {after}; patch os.setpriority"


@pytest.fixture(autouse=True)
def reset_loaded_embedding_model_names():
    """Give every test a process that has loaded no embedding model yet.

    ``brainlayer.embeddings._loaded_model_names`` makes a process's second load of a model
    local-cache-only. Left to leak, one test's fake load turned the NEXT test's first load into a
    ``local_files_only`` reload (#1986 CI, test_embedding_device). Reached through the module
    attribute, and only when the module is already imported, so this fixture never imports it.
    A test may swap a stub into ``sys.modules`` (test_eval_framework does), so a module without
    the set is left alone.
    """

    def _clear() -> None:
        loaded = getattr(sys.modules.get("brainlayer.embeddings"), "_loaded_model_names", None)
        if isinstance(loaded, set):
            loaded.clear()

    _clear()
    yield
    _clear()


@pytest.fixture(autouse=True)
def restore_signal_handlers():
    """Give every test the signal handlers it had before the previous one.

    ``hotlane.main()`` installs its own SIGINT and SIGTERM handlers and runs in-process in a test. Left
    behind, a later test's own Ctrl-C was swallowed (test_failed_store_open, push of 1.6.39).
    """
    before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in before.items():
        if handler is not None and signal.getsignal(number) != handler:
            signal.signal(number, handler)


@pytest.fixture(autouse=True)
def forget_the_embedding_daemons_position():
    """Start every test with an embedding daemon that remembers nothing.

    ``scripts.hotlane_brainbar_daemon`` keeps its scan position, carried vectors, failure counts and stop
    flag in the module. A daemon stopped half way through its scan left a position behind, and the next
    test's older notes were never looked at (test_calendar_index_embeddings, push of 1.6.39). Reached only
    when a test already imported the module, so this fixture never imports it.
    """

    def _forget() -> None:
        daemon = sys.modules.get("scripts.hotlane_brainbar_daemon")
        if not hasattr(daemon, "PENDING_CANDIDATE_SCAN_STATE"):
            return
        daemon.PENDING_CANDIDATE_SCAN_STATE.reset()
        daemon.VECTOR_CARRYOVER = daemon.VectorCarryover()
        daemon.CHUNK_FAILURE_ATTEMPTS = daemon.ChunkFailureAttempts()
        daemon.STOP = False

    _forget()
    yield
    _forget()


@pytest.fixture(autouse=True)
def disable_live_gemini_for_unit_tests(monkeypatch, request):
    """Keep unit tests from making live Gemini calls through local shell env."""
    if request.node.get_closest_marker("live"):
        return

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENERATIVE_AI_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def forbid_cloud_clients_on_retired_entrypoints(request, monkeypatch):
    """Fail even when a retired entrypoint swallows a cloud-factory exception.

    Scope this to marked retirement tests and legacy CLI/MCP/store test names.
    SDK class initialization is patched in place so pre-bound aliases cannot evade
    the guard. The teardown assertion also catches attempts in joined threads.
    Unjoined/daemon threads and subprocess children are NOT covered.
    """
    retired = request.node.get_closest_marker("retired_enrichment") or (
        request.node.path.name in {"test_cli_enrich.py", "test_retired_controller_batch.py"}
        or request.node.name.startswith("test_brain_enrich_handler_")
        or request.node.name.startswith("test_brain_digest_retired_")
        or "TestStoreAutoEnrich" in request.node.nodeid
        or request.node.name.startswith("test_retired_enrich_is_neither_advertised_nor_dispatched")
    )
    if not retired:
        yield
        return

    request.getfixturevalue("isolate_brainlayer_runtime_paths")

    import socket

    def optional_module(name):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError:
            return None

    client = optional_module("google.genai.client")
    httpx = optional_module("httpx")
    requests = optional_module("requests")
    enrichment_controller = optional_module("brainlayer.enrichment_controller")
    enrichment = optional_module("brainlayer.pipeline.enrichment")

    attempts = []

    def forbidden(name):
        def fail(*_args, **_kwargs):
            attempts.append(name)
            raise AssertionError(f"Forbidden cloud construction/send: {name}")

        return fail

    for module in (client, httpx):
        if module is not None:
            for cls in (module.Client, module.AsyncClient):
                monkeypatch.setattr(cls, "__init__", forbidden(f"{cls.__module__}.{cls.__name__}"))
    if httpx is not None:
        for cls in (httpx.Client, httpx.AsyncClient):
            monkeypatch.setattr(cls, "send", forbidden(f"{cls.__module__}.{cls.__name__}.send"))
    if requests is not None:
        monkeypatch.setattr(requests.Session, "request", forbidden("requests.Session.request"))
        monkeypatch.setattr(requests.Session, "send", forbidden("requests.Session.send"))
    for module, symbol in ((enrichment_controller, "_get_gemini_client"), (enrichment, "call_llm")):
        if module is not None and hasattr(module, symbol):
            monkeypatch.setattr(module, symbol, forbidden(symbol))

    def guarded_connect(method, original):
        def connect(sock, *args, **kwargs):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                forbidden(f"socket.{method}")(sock, *args, **kwargs)
            return original(sock, *args, **kwargs)

        return connect

    for method in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, method, guarded_connect(method, getattr(socket.socket, method)))
    monkeypatch.setenv("GOOGLE_API_KEY", "synthetic-retirement-key")
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-retirement-key")
    yield
    assert not attempts, f"Cloud construction/send attempted in retirement test: {attempts}"


@pytest.fixture(autouse=True)
def isolate_backup_daily_log(monkeypatch, tmp_path):
    """Keep backup_daily tests and subprocesses from appending to the production heartbeat log."""
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOG_PATH", str(tmp_path / "pytest-backup-daily.log"))
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOG_PROVENANCE", "pytest")
    # The deferral alarm appends to orc's real inbox by default; tests never reach it.
    monkeypatch.setenv("BRAINLAYER_BACKUP_ALARM_INBOX", str(tmp_path / "pytest-orc-inbox.md"))
    # An inherited state path would let gate tests count into a configured production file.
    monkeypatch.setenv("BRAINLAYER_BACKUP_DEFERRAL_STATE_PATH", str(tmp_path / "pytest-backup-deferral-state.json"))


@pytest.fixture(autouse=True)
def isolate_fallback_gits_root(monkeypatch, request):
    """Keep the brain_store fallback queue's root out of the developer's real `~/Gits`.

    `BRAINLAYER_FALLBACK_GITS_ROOT` is an ABSOLUTE path, so unlike everything resolved from
    `Path.home()` it walks straight past the HOME remapping below. With it exported, a test that
    reaches the ratchet's debt row or the drain's startup sweep would inventory -- and `queue_entry`
    could write markers into -- production `docs.local` files, and exit-0 `main()` assertions would
    become host-dependent. Scrubbed for every unmarked test; `integration`/`live` keep whatever the
    operator set, same boundary as the fixture below.
    """
    if request.node.get_closest_marker("integration") or request.node.get_closest_marker("live"):
        return
    monkeypatch.delenv("BRAINLAYER_FALLBACK_GITS_ROOT", raising=False)


# A Node runtime is ~117 MiB; a test home that holds one, or anything like it, is a disk leak.
ISOLATED_HOME_BYTE_BOUND = 32 * 1024 * 1024
# Bound at import: the HOME teardown runs before `monkeypatch` undoes a test's patches, and tests do
# patch the shared `os.walk` (test_ratchet_margins) -- the guard must not run their fake.
_walk = os.walk
_rmtree = shutil.rmtree


def isolated_home_overage(home: Path) -> str | None:
    """Describe *home* when its files exceed the bound, else None.

    Reads apparent size (`st_size`), not allocated blocks: it is deterministic across filesystems,
    and it never under-reads an APFS clone of a runtime as free.
    """
    sizes = []
    for root, _dirs, files in _walk(home):
        for name in files:
            path = Path(root) / name
            try:
                sizes.append((path.lstat().st_size, path))
            except OSError:
                continue
    total = sum(size for size, _path in sizes)
    if total <= ISOLATED_HOME_BYTE_BOUND:
        return None
    largest = ", ".join(
        f"{path.relative_to(home).as_posix()} ({size // (1024 * 1024)} MiB)"
        for size, path in sorted(sizes, reverse=True)[:5]
    )
    return (
        f"isolated test HOME {home} holds {total // (1024 * 1024)} MiB, over the "
        f"{ISOLATED_HOME_BYTE_BOUND // (1024 * 1024)} MiB bound; largest: {largest}"
    )


_ISOLATED_HOME_KEY = pytest.StashKey[Path]()
_PHASE_FAILED_KEY = pytest.StashKey[bool]()


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    """Remove a test's isolated HOME only after its LAST phase, and only when no phase failed.

    Deciding inside the fixture's own teardown is too early: fixtures set up before it finalize
    after it, so a later teardown failure would be judged a pass and its evidence deleted (review
    r1 of #1412). The teardown report is made after every finalizer ran, so it sees all three.
    """
    outcome = yield
    report = outcome.get_result()
    if report.failed:
        item.stash[_PHASE_FAILED_KEY] = True
    if report.when != "teardown":
        return
    home = item.stash.get(_ISOLATED_HOME_KEY, None)
    if home is None or item.stash.get(_PHASE_FAILED_KEY, False):
        return
    if item.config.getini("tmp_path_retention_policy") in {"failed", "none"}:
        _rmtree(home, ignore_errors=True)


@functools.cache
def _real_node_binary() -> str | None:
    """The executable `node` on the operator's PATH really runs, resolved under the real HOME.

    Version-manager shims (vite-plus `vp`, and any other HOME-keyed store) pick their runtime from
    HOME. Inside a fresh isolated HOME the vite-plus shim copied a ~117 MiB Node runtime into every
    test home -- 42 GiB in one basetemp on 2026-10-19. Asking the shim once, under the real HOME,
    for `process.execPath` gives the binary every shim ends up exec'ing.
    """
    shim = shutil.which("node", path=_OPERATOR_PATH)
    if shim is None:
        return None
    env = {key: value for key, value in os.environ.items() if key not in {"NODE_OPTIONS", "NODE_PATH"}}
    env["HOME"] = str(_PROTECTED_TEST_HOME)
    env["PATH"] = _OPERATOR_PATH
    try:
        resolved = subprocess.run([shim, "-p", "process.execPath"], capture_output=True, text=True, timeout=60, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return None
    path = resolved.stdout.strip()
    if resolved.returncode != 0 or not os.path.isabs(path) or not os.access(path, os.X_OK):
        return None
    return path


@pytest.fixture(scope="session")
def real_node_bin_dir(tmp_path_factory) -> Path | None:
    """A one-entry bin dir whose `node` is the real binary, shared read-only by every test.

    None when no node resolves; the isolated-home bound below then fails loudly on any copy.
    """
    node = _real_node_binary()
    if node is None:
        return None
    bin_dir = tmp_path_factory.mktemp("real-node-bin")
    (bin_dir / "node").symlink_to(node)
    return bin_dir


@pytest.fixture(autouse=True)
def isolate_brainlayer_runtime_paths(monkeypatch, tmp_path, request, real_node_bin_dir):
    """Keep unit-test runtime resolvers out of production BrainLayer paths, and keep the HOME small.

    The isolated HOME sits beside `tmp_path`, so pytest's own retention never reaches it:
    `pytest_runtest_makereport` removes it once no phase failed. Teardown fails any test whose HOME
    grew past `ISOLATED_HOME_BYTE_BOUND`, and keeps that HOME as the evidence. `embedding_model`
    tests are exempt from the bound: they may legitimately hold a model cache under HOME.
    """
    if request.node.get_closest_marker("integration") or request.node.get_closest_marker("live"):
        monkeypatch.setenv("BRAINLAYER_TEST_PATH_PROVENANCE", "live")
        yield
        return

    # Unique per test, never derived from tmp_path's number alone: pytest reuses a removed tmp dir's
    # number (a setup skip or error leaves no call report, so its tmp_path is removed) while a kept
    # HOME stays -- a numbered name would then collide on mkdir.
    isolated_home = tmp_path.parent / f".{tmp_path.name}-{uuid.uuid4().hex[:8]}-brainlayer-home"
    isolated_home.mkdir()
    request.node.stash[_ISOLATED_HOME_KEY] = isolated_home
    runtime_root = isolated_home / ".brainlayer"
    queue_dir = runtime_root / "queue"
    data_dir = isolated_home / ".local" / "share" / "brainlayer"

    monkeypatch.setenv("HOME", str(isolated_home))
    # An absolute override walks past the HOME remap; the user alias file is personal (#995).
    monkeypatch.delenv("BRAINLAYER_LEXICAL_DEFENSE_LOCAL", raising=False)
    if real_node_bin_dir is not None:
        monkeypatch.setenv("PATH", f"{real_node_bin_dir}{os.pathsep}{os.environ.get('PATH', os.defpath)}")
    monkeypatch.setenv("BRAINLAYER_DB", str(data_dir / "brainlayer.db"))
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))
    monkeypatch.setenv("BRAINLAYER_DRAIN_LOG_PATH", str(runtime_root / "logs" / "drain.log"))
    monkeypatch.setenv("BRAINLAYER_DRAIN_HEALTH_PATH", str(data_dir / "drain-health.json"))
    monkeypatch.setenv("BRAINLAYER_TEST_PATH_PROVENANCE", "pytest")
    monkeypatch.setenv("BRAINLAYER_TEST_PROTECTED_HOME", str(_PROTECTED_TEST_HOME))

    # paths.py caches these at import time, potentially before this fixture replaces HOME.
    from brainlayer import paths as brain_paths

    isolated_db = data_dir / "brainlayer.db"
    monkeypatch.setattr(brain_paths, "_CANONICAL_DB_PATH", isolated_db)
    monkeypatch.setattr(brain_paths, "DEFAULT_DB_PATH", isolated_db)

    protected_roots = (
        (_PROTECTED_TEST_HOME / ".brainlayer", runtime_root),
        (_PROTECTED_TEST_HOME / ".local" / "share" / "brainlayer", data_dir),
    )
    for module in list(sys.modules.values()):
        if module is None or not getattr(module, "__name__", "").startswith("brainlayer"):
            continue
        for attribute, value in list(vars(module).items()):
            if not isinstance(value, Path):
                continue
            resolved = value.expanduser().resolve(strict=False)
            for protected_root, isolated_root in protected_roots:
                if resolved == protected_root or protected_root in resolved.parents:
                    monkeypatch.setattr(module, attribute, isolated_root / resolved.relative_to(protected_root))
                    break

    yield

    if request.node.get_closest_marker(EMBEDDING_MODEL_MARK) is not None:
        return
    overage = isolated_home_overage(isolated_home)
    if overage is not None:
        pytest.fail(overage, pytrace=False)


@pytest.fixture(autouse=True)
def forbid_live_brainbar_socket(monkeypatch, request):
    """Redirect BrainBar resolution and refuse direct live connects, including child Pythons."""
    if request.node.get_closest_marker("integration") or request.node.get_closest_marker("live"):
        monkeypatch.delenv("BRAINLAYER_FORBID_BRAINBAR_SOCKET", raising=False)
        for key, original in (
            ("BRAINBAR_SOCKET_PATH", _OPERATOR_BRAINBAR_SOCKET_PATH),
            ("BRAINLAYER_MCP_SOCKET", _OPERATOR_MCP_SOCKET),
        ):
            if original is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, original)
        return
    missing_socket = f"/tmp/brainlayer-pytest-{uuid.uuid4().hex}.sock"
    monkeypatch.setenv("BRAINLAYER_FORBID_BRAINBAR_SOCKET", "1")
    monkeypatch.setenv("BRAINBAR_SOCKET_PATH", missing_socket)
    monkeypatch.setenv("BRAINLAYER_MCP_SOCKET", missing_socket)


# --------------------------------------------------------------------------------------------
# Suite hygiene: no test loads an embedding model, and no test opens the canonical DB.
#
# Both rules exist because both were broken, expensively. The pre-push full-suite fallback spawned
# `scripts/reembed_bgem3.py --test` -- a 2.5 GB-RSS embedding model holding ~20 fds on the
# production DB -- which is the measured cause of a 14:22 UI stall on the M4. `paths.py` already
# guards path RESOLUTION; these guard the two things that actually cost: the model LOAD and the
# connection OPEN, including the ones that reach them without going through `paths.py` at all.
#
# Each guard has its OWN escape. `embedding_model` lifts only the model guard -- `run_tests.sh`
# deselects it, so it runs where a run declares it can afford a model (CI, which warms the HF cache
# on purpose). `integration`/`live` lift only the DB guard, keeping the meaning they already had.
# A test that needs both declares both.
# --------------------------------------------------------------------------------------------

EMBEDDING_MODEL_MARK = "embedding_model"
EMBEDDING_MODEL_MODULES = ("sentence_transformers", "FlagEmbedding")
# Set for every unmarked test and inherited by subprocesses, which is the point: a test that SPAWNS
# a re-embedding script loads a model just as surely as one that imports it, and sys.modules cannot
# see that happen. Every load site in brainlayer/ and scripts/ checks this before constructing a
# model, so `--help` and syntax probes on the same scripts stay free.
FORBID_MODEL_LOAD_ENV = "BRAINLAYER_FORBID_EMBEDDING_MODEL"
# Armed for EVERY test with no exemption marker, because unlike a model load or a DB open there is
# no legitimate reason for a test to put a popup on the developer's screen. Checked at each
# notification site rather than by patching, so it survives the CLI subprocesses the suite spawns.
FORBID_DESKTOP_NOTIFICATION_ENV = "BRAINLAYER_FORBID_DESKTOP_NOTIFICATION"
_PROTECTED_BRAINLAYER_ROOTS = (
    _PROTECTED_TEST_HOME / ".brainlayer",
    _PROTECTED_TEST_HOME / ".local" / "share" / "brainlayer",
)
# TWO switches, deliberately not one. `embedding_model` says "this test loads a real model"; it says
# nothing about the production DB. Collapsing both into one bit put the hole exactly at
# *model + canonical DB together*, which is the incident these guards exist to prevent: a test
# marked only `embedding_model` got the DB guard lifted too, and `scripts/reembed_bgem3.py` opens
# its `--db` (defaulting to the CANONICAL path, `_get_default_db()`) at main():277 -- BEFORE
# `load_model()` at :285. A test that genuinely needs both must declare both.
DB_GUARD_EXEMPT_MARKS = ("integration", "live")


def hygiene_exemptions(node) -> tuple[bool, bool]:
    """`(model guard lifted, DB guard lifted)` for *node*, from its markers."""
    model_exempt = node.get_closest_marker(EMBEDDING_MODEL_MARK) is not None
    db_exempt = any(node.get_closest_marker(mark) for mark in DB_GUARD_EXEMPT_MARKS)
    return model_exempt, db_exempt


class _DbGuardState:
    """The session-level switch the module-scope DB guards read.

    An attribute rather than a module global: the guards are installed once before collection and
    live for the whole session, so the per-test exemption has to reach them through some shared
    piece of state -- and rebinding a class attribute says where that state lives without a
    `global` statement scattered through the fixture (DeepSource, #755).
    """

    suspended = False


def _sqlite_target_text(target: object) -> str | None:
    """The filesystem path text a sqlite3/apsw/open target names, or None when it names no local file.

    `file:` URIs are parsed rather than fed to `Path`. BrainLayer's read paths open the DB as
    `file:{db_path}?mode=ro` almost everywhere (`backup_daily`, `maintenance`, `kg_judge`,
    `t3_provenance`, …), and `Path("file:///Users/…/brainlayer.db?mode=ro")` resolves to a
    nonexistent relative path — so a string guard would have missed every real reader in the
    codebase while looking like it worked (CodeRabbit, #755).
    """
    if isinstance(target, int) or target is None:
        return None
    text = os.fsdecode(target) if isinstance(target, (bytes, os.PathLike)) else str(target)
    if not text or text.startswith(":"):
        return None
    if text.startswith("file:"):
        parsed = urllib.parse.urlparse(text)
        if parsed.netloc not in ("", "localhost"):
            return None
        text = urllib.request.url2pathname(parsed.path)
        if not text or text.startswith(":"):
            return None
    return text


def _sqlite_target_path(target: object) -> Path | None:
    """The filesystem path a sqlite3/apsw target names, resolved; None when it names no local file.

    `file:` URIs are parsed rather than fed to `Path` (see `_sqlite_target_text`).
    """
    text = _sqlite_target_text(target)
    if text is None:
        return None
    try:
        return Path(text).expanduser().resolve(strict=False)
    except (OSError, ValueError, RuntimeError):
        return None


def _within(path: Path, roots: tuple[Path, ...]) -> bool:
    return any(path == root or root in path.parents for root in roots)


def _protected_roots() -> tuple[Path, ...]:
    """Each protected root as written AND resolved, so a symlinked root stays protected (CodeRabbit)."""
    roots = list(_PROTECTED_BRAINLAYER_ROOTS)
    for root in _PROTECTED_BRAINLAYER_ROOTS:
        try:
            roots.append(root.resolve(strict=False))
        except (OSError, RuntimeError):
            pass
    return tuple(dict.fromkeys(roots))


def _is_protected_runtime_path(candidate: object) -> bool:
    """Whether *candidate* names a file inside the real user's BrainLayer runtime state.

    Checked both resolved (a symlink elsewhere that points INTO a root) and lexically (a path
    inside a root whose own symlink points OUT of it), against roots as written and resolved.
    """
    text = _sqlite_target_text(candidate)
    if text is None:
        return False
    roots = _protected_roots()
    try:
        lexical = Path(os.path.abspath(Path(text).expanduser()))
    except (OSError, ValueError, RuntimeError):
        lexical = None
    resolved = _sqlite_target_path(candidate)
    return any(p is not None and _within(p, roots) for p in (lexical, resolved))


def _refuse_protected_db(target: object, opener: str) -> None:
    if _DbGuardState.suspended or not _is_protected_runtime_path(target):
        return
    raise RuntimeError(
        f"suite hygiene: this test opened the canonical BrainLayer DB via {opener} ({target}). "
        "Tests never touch ~/.local/share/brainlayer; mark the test `integration` or `live` if it "
        "is a deliberate production-DB check."
    )


def _install_db_open_guards() -> None:
    """Wrap the DB entry points ONCE, from `pytest_configure` — before any test module is imported.

    Before collection, because a module that binds `from sqlite3 import connect` (or
    `from apsw import Connection`) at import time captures the original callable and would never
    see a fixture-scoped patch (CodeRabbit, #755). The wrappers read `_DbGuardState.suspended`, so
    marker-based exemptions still work per test.
    """
    if not getattr(sqlite3.connect, "_brainlayer_hygiene_guard", False):
        sqlite_connect = sqlite3.connect

        @functools.wraps(sqlite_connect)
        def guarded_sqlite_connect(database, *args, **kwargs):
            _refuse_protected_db(database, "sqlite3.connect")
            return sqlite_connect(database, *args, **kwargs)

        guarded_sqlite_connect._brainlayer_hygiene_guard = True
        sqlite3.connect = guarded_sqlite_connect

    try:
        import apsw
    except ImportError:  # apsw is a hard dependency, but a guard must never be the thing that fails
        return
    if getattr(apsw.Connection, "_brainlayer_hygiene_guard", False):
        return

    class GuardedConnection(apsw.Connection):
        _brainlayer_hygiene_guard = True

        def __init__(self, filename, *args, **kwargs):
            _refuse_protected_db(filename, "apsw.Connection")
            super().__init__(filename, *args, **kwargs)

    apsw.Connection = GuardedConnection


class _SqliteLockGuard:
    """Product code that opened, outside SQLite, a database file this process has open in SQLite."""

    product_roots = tuple(
        str(Path(__file__).resolve().parents[1] / part) + os.sep for part in ("src", "scripts", "hooks")
    )
    tests_root = str(Path(__file__).resolve().parent) + os.sep
    hits: list[str] = []


def _product_caller() -> str | None:
    """The nearest repo frame, when it is product code; a test may open its own files."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith(_SqliteLockGuard.product_roots):
            return f"{name}:{frame.f_lineno}"
        if name.startswith(_SqliteLockGuard.tests_root) and name != __file__:
            return None
        frame = frame.f_back
    return None


def _process_has_open(info: os.stat_result) -> bool:
    for fd in os.listdir("/dev/fd"):
        try:
            if os.path.samestat(os.fstat(int(fd)), info):
                return True
        except OSError:
            continue
    return False


def _install_sqlite_lock_guard() -> None:
    """Record every raw open of a live WAL database, or its ``-shm``, by product code.

    Closing such a descriptor drops the POSIX locks SQLite holds for the whole process. An audit
    hook sees ``open``, ``os.open``, ``Path.read_bytes`` and ``shutil`` alike. It records instead of
    raising, because fail-open callers swallow exceptions. Not seen: a hard link, ``dir_fd``, a handle
    opened before SQLite opened the file, a store not in WAL mode, product code in a child process,
    ``sqlite3`` beside ``apsw`` (both are SQLite), and any system without ``/dev/fd``. The ``-shm``
    name is a heuristic: a plain file called ``something-shm`` that is already open counts as a hit.
    """

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        try:
            path = os.path.realpath(os.fsdecode(args[0]))
            shm = path if path.endswith("-shm") else f"{path}-shm"
            if not os.path.exists(shm):
                return
            caller = _product_caller()
            # SQLite keeps the -shm of a live WAL database open; a file that merely has such a neighbour does not.
            if not caller or not _process_has_open(os.stat(path)) or not _process_has_open(os.stat(shm)):
                return
            # A dropped sqlite3 connection sits in a reference cycle and keeps its file open until the
            # next collection; that is an earlier test's leftover, not a holder.
            gc.collect()
            if _process_has_open(os.stat(path)):
                _SqliteLockGuard.hits.append(f"{caller} opened {path}")
        except (OSError, ValueError):
            return

    if not getattr(sys, "_brainlayer_sqlite_lock_guard", False):
        sys._brainlayer_sqlite_lock_guard = True
        sys.addaudithook(audit)


@pytest.fixture(autouse=True)
def forbid_raw_opens_of_a_live_database():
    # Not cleared first: a hit from collection or a wider fixture is reported by the next test,
    # or by pytest_sessionfinish when there is none.
    yield
    hits, _SqliteLockGuard.hits[:] = list(_SqliteLockGuard.hits), []
    assert not hits, (
        "product code opened a live SQLite file outside SQLite, in this test or in setup before it; "
        "closing it drops SQLite's own locks. "
        f"Ask the connection, read the -wal header, or use a child process: {hits}"
    )


@pytest.fixture(autouse=True)
def forbid_embedding_models_and_canonical_db(monkeypatch, request):
    """Fail a test that loads an embedding model or opens the canonical BrainLayer DB."""
    model_exempt, db_exempt = hygiene_exemptions(request.node)
    previous = _DbGuardState.suspended
    _DbGuardState.suspended = db_exempt
    try:
        # No marker lifts this one: a test has no business notifying a human.
        monkeypatch.setenv(FORBID_DESKTOP_NOTIFICATION_ENV, "1")
        if not model_exempt:
            _arm_embedding_model_refusal(monkeypatch)
        yield
    finally:
        _DbGuardState.suspended = previous


def _arm_embedding_model_refusal(monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise RuntimeError(
            "suite hygiene: this test loaded a real embedding model. Mark it "
            f"`@pytest.mark.{EMBEDDING_MODEL_MARK}` if that is deliberate."
        )

    # The primary guard, because it is the only one that survives a process boundary and the only
    # one placed where the 2.5 GB is actually spent. Blocking the IMPORT instead would be wrong:
    # `pipeline/semantic_style.py` calls `find_spec("sentence_transformers")` at module load and
    # `pipeline/style_embed.py` imports it under a try/except, neither of which loads a model.
    monkeypatch.setenv(FORBID_MODEL_LOAD_ENV, "1")

    # The isolated HOME hides the real model folder from tests that lift the line above to load a
    # fake. An exported cache folder would walk past it, as an absolute override does for paths.
    for name in ("SENTENCE_TRANSFORMERS_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)

    # Second net, for a model class reached without going through a brainlayer load site. Patched
    # only where the package is ALREADY imported (tests/test_semantic_style.py imports it at
    # collection time and then mocks the model) -- importing it here to patch it would be the very
    # cost this fixture exists to avoid.
    for name in EMBEDDING_MODEL_MODULES:
        module = sys.modules.get(name)
        if module is None:
            continue
        for attribute in ("SentenceTransformer", "BGEM3FlagModel", "FlagModel"):
            if hasattr(module, attribute):
                monkeypatch.setattr(module, attribute, refuse)


@pytest.fixture(autouse=True)
def isolate_writer_telemetry(monkeypatch, tmp_path):
    """Keep writer tests from touching the live telemetry log or heartbeat directory."""
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_PATH", str(tmp_path / "writer-telemetry.jsonl"))
    monkeypatch.setenv("BRAINLAYER_WRITER_HEARTBEAT_DIR", str(tmp_path / "writer-heartbeats"))


@pytest.fixture(autouse=True)
def isolate_t3_runtime_state(monkeypatch, tmp_path):
    """Prevent unit provenance tests from reading the developer's live T3 app DB."""
    monkeypatch.setenv("BRAINLAYER_T3_STATE_DB", str(tmp_path / "missing-t3-state.sqlite"))


@pytest.fixture
def brainbar_copy(tmp_path):
    """Start a harmless compiled program as `BrainBar.app/Contents/MacOS/BrainBar` in the scratch folder."""
    executable = tmp_path / "BrainBar.app/Contents/MacOS/BrainBar"
    children, built = [], set()

    def start(*, path=executable, argv=None, stubborn=False):
        if path not in built:  # A second run uses the same file, as two copies of one app do.
            built.add(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            source = tmp_path / f"copy-{len(children)}.c"
            ignore = "signal(SIGTERM, SIG_IGN);" if stubborn else ""
            source.write_text(
                "#include <signal.h>\n#include <unistd.h>\n"
                f'int main(void) {{ {ignore} write(1, "r", 1); for (;;) pause(); }}\n'
            )
            path.unlink(missing_ok=True)  # Replacing a signed binary in place makes macOS kill it.
            subprocess.check_call(["cc", "-o", str(path), str(source)], timeout=60)
        child = subprocess.Popen(argv or [str(path)], executable=str(path), stdout=subprocess.PIPE)
        children.append(child)
        assert child.stdout.read(1) == b"r"
        return child

    yield SimpleNamespace(executable=executable, start=start)
    for child in children:
        child.kill()
        child.wait()
        child.stdout.close()


@pytest.fixture
def test_user() -> str:
    """Username for path-based tests.

    Defaults to 'janedev' (safe for CI/commits).
    Set BRAINLAYER_TEST_USER to your real username for local filesystem tests.
    """
    return os.environ.get("BRAINLAYER_TEST_USER", "janedev")


def _install_runtime_write_guards() -> None:
    """Refuse production runtime writes before collection, including captured aliases."""

    def refuse(path, writing):
        # Same exemption contract as the canonical-DB guard: only a test deliberately marked
        # `integration`/`live` may write real runtime state (desktop notifications stay forbidden).
        if writing and not _DbGuardState.suspended and _is_protected_runtime_path(path):
            raise RuntimeError(f"suite hygiene: production BrainLayer runtime write refused: {path}")

    def wrap_open(opener):
        @functools.wraps(opener)
        def guarded(file, mode="r", *args, **kwargs):
            refuse(file, any(flag in mode for flag in "wax+"))
            return opener(file, mode, *args, **kwargs)

        guarded._brainlayer_write_guard = True
        return guarded

    for module in (builtins, io):
        if not getattr(module.open, "_brainlayer_write_guard", False):
            module.open = wrap_open(module.open)
    if not getattr(os.open, "_brainlayer_write_guard", False):
        original_os_open = os.open

        @functools.wraps(original_os_open)
        def guarded_os_open(path, flags, *args, **kwargs):
            refuse(path, flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            return original_os_open(path, flags, *args, **kwargs)

        guarded_os_open._brainlayer_write_guard = True
        os.open = guarded_os_open


# These files exercise calendar/backup admission, receipt age, or local backup dates.
_CALENDAR_CLOCK_FILES = {
    "test_backup_busy_contract.py",
    "test_backup_daily.py",
    "test_backup_daily_cli_args.py",
    "test_backup_local_removal.py",
    "test_backup_lock_admission.py",
    "test_backup_machine_identity.py",
    "test_backup_peak_streaming.py",
    "test_backup_priority.py",
    "test_backup_raw_snapshot.py",
    "test_backup_receipt_unreadable.py",
    "test_backup_resumable_http.py",
    "test_backup_retention_invariant.py",
    "test_backup_retention_scope.py",
    "test_backup_same_date.py",
    "test_backup_supervised_timer.py",
    "test_backup_upload_resilience.py",
    "test_backup_upload_throughput.py",
    "test_backup_vacuum_identity.py",
    "test_backup_zstd.py",
    "test_calendar_recovery_priority.py",
    "test_cli_index_calendar.py",
    "test_cli_jobs.py",
    "test_consolidated_backup_jobs.py",
    "test_crash_sweep_dependencies.py",
    "test_disk_space.py",
    "test_drive_credentials.py",
    "test_health_facts.py",
    "test_index_admission.py",
    "test_index_admission_real_store.py",
    "test_index_calendar_custody.py",
    "test_index_calendar_deferrals.py",
    "test_issue_1377_vacuum_deadline_proof.py",
    "test_job_alerts.py",
    "test_jsonl_backup.py",
    "test_jsonl_backup_vanished.py",
    "test_maintenance_calendar.py",
    "test_maintenance_calendar_completion.py",
    "test_maintenance_calendar_leases.py",
    "test_maintenance_calendar_rotation.py",
    "test_maintenance_exit_codes.py",
    "test_maintenance_hold_watchdog.py",
    "test_maintenance_replaced_alert.py",
    "test_maintenance_retry.py",
    "test_maintenance_routine.py",
    "test_maintenance_upload_recovery.py",
    "test_maintenance_vacuum_optional.py",
    "test_observability_backup.py",
    "test_observability_surface.py",
    "test_retirement_callable_aliases.py",
    "test_run_tests_script.py",
    "test_snapshot_budget.py",
    "test_snapshot_elapsed_deadline.py",
    "test_suite_hygiene.py",
    "test_transcript_backup_recovery.py",
    "test_wal_fallback.py",
    "test_weekly_local_gate.py",
    "test_weekly_local_gate_r2.py",
}


@pytest.fixture(autouse=True)
def deterministic_calendar_wall_clock(request, monkeypatch):
    if request.path.name not in _CALENDAR_CLOCK_FILES:
        yield
        return
    import datetime as dt
    import time

    from tests.calendar_clock import pin_wall_clock

    previous_tz = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    restore_clock_imports = pin_wall_clock(monkeypatch, dt.datetime(2026, 10, 18, 12, tzinfo=dt.UTC))
    yield
    restore_clock_imports()
    if previous_tz is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = previous_tz
    time.tzset()
