"""Exercise the shipped shell with an invented keg and command recorder, never brew."""

import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(os.environ.get("BRAINBAR_UPDATE_SCRIPT", Path(__file__).parents[1] / "scripts/brainbar-update.sh"))


# Shared by the fakes. A BrainBar process is one whose argv[0] is an executable inside the bundle,
# as launchd starts it. Use a symlink to sleep so argv[0] stays under the fake bundle.
# A framework Python launcher can re-exec with argv[0] outside the bundle.
# Ignore SIGTERM like an app that Homebrew's AppleScript quit cannot stop.
APP_ALIVE = """
app_alive() {
  /bin/ps -axo command= | P="$BRAINBAR_UPDATE_APP/Contents/MacOS/" /usr/bin/awk 'index($0, ENVIRON["P"]) == 1 {f = 1} END {exit !f}'
}
start_app() {
  nohup /bin/bash -c 'trap "" TERM; exec "$0" 300' "$1/Contents/MacOS/BrainBar" >/dev/null 2>&1 &
  echo $!
}
"""


def _wait_for_command(proc: subprocess.Popen, prefix: str) -> subprocess.Popen:
    # Linux's per-pid ps output can truncate long pytest bundle paths to the
    # terminal width. Read argv directly there; macOS needs full-width ps.
    deadline = time.monotonic() + 5
    while True:
        assert proc.poll() is None, "fixture process exited before becoming ready"
        if sys.platform == "linux":
            command = Path(f"/proc/{proc.pid}/cmdline").read_bytes().split(b"\0", 1)[0].decode()
        else:
            command = subprocess.run(
                ["ps", "-ww", "-o", "command=", "-p", str(proc.pid)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        if command.startswith(prefix):
            break
        assert time.monotonic() < deadline, "fixture process never showed its command line"
        time.sleep(0.02)
    # Readiness must also be visible to the exact process scan the updater uses.
    scan = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, check=True)
    assert any(
        fields[0] == str(proc.pid) and fields[1].startswith(prefix)
        for line in scan.stdout.splitlines()
        if len(fields := line.split(maxsplit=1)) == 2
    ), "ready fixture is absent from the updater's process scan"
    return proc


def _start_stubborn_app(app: Path) -> subprocess.Popen:
    exe = str(app / "Contents/MacOS/BrainBar")
    # Its own session, so cleanup can reap the whole process group.
    return subprocess.Popen(
        ["/bin/bash", "-c", 'trap "" TERM; exec "$0" 300', exe],
        start_new_session=True,
    )


def _reap(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=10)


def _kill(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _clean_git_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


@pytest.fixture
def install(tmp_path):
    commands = tmp_path / "bin"
    commands.mkdir()
    app = tmp_path / "Applications/BrainBar.app"
    app.mkdir(parents=True)
    executable = app / "Contents/MacOS/BrainBar"
    executable.parent.mkdir(parents=True)
    executable.symlink_to("/bin/sleep")
    (app / "identity").write_text("old")
    root = tmp_path / "state"
    keg = tmp_path / "Cellar/brainlayer/2.0.0/lib/brainlayer/launchd"
    keg.mkdir(parents=True)
    old_keg = tmp_path / "Cellar/brainlayer/1.0.0"
    old_keg.mkdir()
    (tmp_path / "opt").mkdir()
    (tmp_path / "opt/brainlayer").symlink_to(old_keg)
    log = tmp_path / "commands"

    agents = tmp_path / "LaunchAgents"
    agents.mkdir()
    for label in ("brainbar", "brainbar-daemon"):
        (agents / f"com.brainlayer.{label}.plist").write_text("old")
        (tmp_path / f"loaded-com.brainlayer.{label}").touch()

    def command(path, body):
        path.write_text("#!/bin/bash\nset -e\n" + APP_ALIVE + body)
        path.chmod(0o700)

    command(
        commands / "brew",
        """
change_node() {
  case "${TEST_NODE_CHANGE:-}" in
    broken) /bin/ln -sfn "$TEST_PREFIX/Cellar/llhttp/9.5" "$TEST_PREFIX/opt/llhttp" ;;
    repaired) /bin/ln -sfn "$TEST_PREFIX/Cellar/llhttp/9.4" "$TEST_PREFIX/opt/llhttp" ;;
    lost) rm "${TEST_PREFIX:?}/bin/node" ;;
    unmeasured) touch "$TEST_PREFIX/probe-unavailable" ;;
  esac
}
echo "brew $*" >> "$TEST_LOG"
if [ "$*" = "upgrade --formula etanhey/layers/brainlayer" ]; then
  echo "formula-ppid $PPID" >> "$TEST_LOG"
  if app_alive; then echo ALIVE_AT_FORMULA >> "$TEST_LOG"; fi
  if [ "${TEST_NODE_PHASE:-}" = formula ]; then change_node; fi
fi
if [ "$1" = info ]; then
  if [ "$3" = --formula ]; then echo '{"formulae":[{"versions":{"stable":"2.0.0"}}]}'
  elif [ "$FAIL_STEP" = mismatch ]; then echo '{"casks":[{"version":"1.9.9"}]}'
  else echo '{"casks":[{"version":"2.0.0"}]}' ; fi
elif [ "$1" = update ]; then
  if [ "$FAIL_STEP" = late-busy ]; then touch "$TEST_PREFIX/busy"; fi
  exit 0
elif [ "$1" = --prefix ]; then
  [ ! -f "$TEST_PREFIX/probe-unavailable" ] || exit 1
  echo "$TEST_PREFIX"
elif [ "$*" = "--cellar brainlayer" ]; then echo "$TEST_PREFIX/Cellar/brainlayer"
elif [ "$2" = --cask ]; then
  if [ "$1" = upgrade ] && [ -f "$TEST_PREFIX/cask-recorded" ]; then exit 0; fi
  if [ "${TEST_NODE_PHASE:-}" = cask ]; then change_node; fi
  touch "$TEST_PREFIX/cask-recorded"
  # Homebrew's uninstall: unload both labels, try an AppleScript quit (which a launchd job is
  # never allowed to send), trash both plists, then install and let postflight rewrite them.
  if app_alive; then echo ALIVE_AT_CASK >> "$TEST_LOG"; echo "Application did not quit" >&2; fi
  rm -f "${BRAINBAR_UPDATE_AGENTS:?}"/com.brainlayer.brainbar*.plist
  mkdir -p "$BRAINBAR_UPDATE_APP/Contents/MacOS"
  /bin/ln -s /bin/sleep "$BRAINBAR_UPDATE_APP/Contents/MacOS/BrainBar"
  echo new > "$BRAINBAR_UPDATE_APP/identity"
  [ "$FAIL_STEP" != cask ]
  if [ -n "${TEST_REOPEN:-}" ]; then
    /bin/ln -s /bin/sleep "$BRAINBAR_UPDATE_APP/Contents/MacOS/BrainBarDaemon"
    if [ "$TEST_REOPEN" != late ]; then start_app "$BRAINBAR_UPDATE_APP" > "$TEST_PREFIX/reopened.pid"; fi
    if [ "$TEST_REOPEN" = beside-jobs ]; then
      start_app "$BRAINBAR_UPDATE_APP" > "$TEST_PREFIX/pid-com.brainlayer.brainbar"
      touch "$TEST_PREFIX/loaded-com.brainlayer.brainbar"
      nohup "$BRAINBAR_UPDATE_APP/Contents/MacOS/BrainBarDaemon" 300 >/dev/null 2>&1 &
      echo $! > "$TEST_PREFIX/daemon.pid"
    fi
  fi
  if [ "$FAIL_STEP" != no-plists ] && [ "$FAIL_STEP" != restore-copy ]; then
    for label in brainbar brainbar-daemon; do echo cask > "$BRAINBAR_UPDATE_AGENTS/com.brainlayer.$label.plist"; done
  fi
elif [ "$FAIL_STEP" = formula-missing-plists ]; then
  rm -f "${BRAINBAR_UPDATE_AGENTS:?}"/com.brainlayer.brainbar*.plist
  exit 1
elif [ "$FAIL_STEP" = formula-moved ]; then
  /bin/ln -sfn "$TEST_PREFIX/Cellar/brainlayer/2.0.0" "$TEST_PREFIX/opt/brainlayer"
  exit 1
else
  case "$FAIL_STEP" in formula|formula-bad-signatures) exit 1 ;; esac
fi
""",
    )
    command(
        commands / "pgrep",
        'if [ "$FAIL_STEP" = busy ] || [ -f "$TEST_PREFIX/busy" ]; then echo "123 backup_daily"; fi; exit 0\n',
    )
    command(
        commands / "plist",
        'if [ -d "$BRAINBAR_UPDATE_APP" ] && [ "$(cat "$BRAINBAR_UPDATE_APP/identity")" = old ]; then echo 1.0.0; elif [ "$FAIL_STEP" = health ]; then echo 1.9.9; else echo 2.0.0; fi\n',
    )
    # Every system tool the installer may reach is faked: no test may touch real launchd or /Applications.
    command(
        commands / "launchctl",
        """
echo "launchctl $*" >> "$TEST_LOG"
label=${2##*/}
case "$1" in
  print)
    [ -f "$TEST_PREFIX/loaded-$label" ] || exit 113
    if [ -f "$TEST_PREFIX/pid-$label" ]; then printf '\tpid = %s\n' "$(cat "$TEST_PREFIX/pid-$label")"; fi ;;
  bootout) [ "$FAIL_STEP" != bootout ] || exit 5; rm -f "$TEST_PREFIX/loaded-$label" ;;
esac
""",
    )
    command(
        commands / "mv",
        r"""
if [ "$1" = "$BRAINBAR_UPDATE_APP" ] && app_alive; then echo MOVED_RUNNING >> "$TEST_LOG"; fi
if [ "${TEST_RECORD_UPDATE_STATES:-0}" = 1 ] && [ "$1" = "$BRAINBAR_UPDATE_ROOT/update-state.new" ]; then
  printf 'state %s %s\n' "$(sed -n '2p' "$1")" "$(sed -n '3p' "$1")" >> "$TEST_LOG"
fi
exec /bin/mv "$@"
""",
    )
    command(
        commands / "ps",
        """
count=$(( $(/bin/cat "$TEST_PREFIX/ps-count" 2>/dev/null || echo 0) + 1 ))
echo "$count" > "$TEST_PREFIX/ps-count"
if [ -n "${PS_FAIL_ON:-}" ] && [ "$count" -ge "$PS_FAIL_ON" ]; then echo "ps: injected failure" >&2; exit 1; fi
exec /bin/ps "$@"
""",
    )
    command(
        commands / "cp",
        """
for last; do :; done
case "$last" in "$BRAINBAR_UPDATE_AGENTS"/*) [ "$FAIL_STEP" != restore-copy ] || exit 1 ;; esac
exec /bin/cp "$@"
""",
    )
    command(
        commands / "codesign",
        'echo "codesign $*" >> "$TEST_LOG"\n[ "$1" != -dv ] || printf "Identifier=com.brainlayer.brainbar\\nTeamIdentifier=TEAM1\\n" >&2\n',
    )
    command(
        commands / "spctl",
        '[ "$FAIL_STEP" != gatekeeper ] || exit 3\nprintf "%s: accepted\\nsource=Notarized Developer ID\\n" "${@: -1}"\n',
    )
    command(
        commands / "xattr",
        """
echo "xattr $*" >> "$TEST_LOG"
if [ "$1" = -p ]; then
  if [ "$(cat "$3/identity")" = old ]; then echo '03c1;6b05b29c;;old'; else echo '0381;6b05b29d;;new'; fi
elif [ "$1" = -w ]; then exit 0
else echo com.apple.quarantine; fi
""",
    )
    old_launchd = old_keg / "lib/brainlayer/launchd"
    old_launchd.mkdir(parents=True)
    command(
        old_launchd / "release-verify-signatures.sh",
        'echo old-signatures >> "$TEST_LOG"; [ "$FAIL_STEP" != formula-bad-signatures ]\n',
    )
    command(
        keg / "release-verify-signatures.sh",
        """
if [ "$1" = --homebrew-node ]; then echo 'Homebrew Node: absent'; exit 0; fi
echo signatures >> "$TEST_LOG"
echo "signatures-ppid $PPID" >> "$TEST_LOG"
if ! /usr/bin/ruby -e 'exit(File.open(ARGV[0]).flock(File::LOCK_EX | File::LOCK_NB) ? 1 : 0)' "$BRAINBAR_UPDATE_ROOT/update-custody.lock"; then
  echo custody-free >> "$TEST_LOG"
fi
[ "$FAIL_STEP" != signatures ]
""",
    )
    command(
        keg / "install.sh",
        """
echo consolidate >> "$TEST_LOG"
if [ -n "${TEST_CALENDAR_PYTHON:-}" ]; then
  # launchd starts the installed calendar every minute, also while the updater consolidates.
  rc=0
  "$TEST_CALENDAR_PYTHON" -m brainlayer maintenance-calendar --dispatch-schedules \
    --state-dir "$TEST_PREFIX/calendar" > "$TEST_PREFIX/calendar.out" 2>&1 || rc=$?
  echo "calendar exit $rc" >> "$TEST_LOG"
fi
[ "$FAIL_STEP" != consolidate ]
""",
    )
    command(
        commands / "lsregister",
        r"""
case "$1" in
  -u)
    if [ "$2" = "${TEST_INTERRUPT_UNREGISTER_PATH:-}" ]; then
      printf 'interrupt before unregister %s\n' "$2" >> "$TEST_LOG"
      kill -KILL "$PPID"
      exit 1
    fi
    if [ "$2" = "${TEST_FAIL_UNREGISTER_PATH:-}" ]; then
      printf 'failed unregister %s\n' "$2" >> "$TEST_LOG"
      exit 1
    fi
    printf 'unregister %s %s\n' "$(sed -n '2p' "$BRAINBAR_UPDATE_ROOT/update-state")" "$2" >> "$TEST_LOG"
    if [ ! -e "$2" ]; then printf 'unregister absent %s\n' "$2" >> "$TEST_LOG"; fi
    ;;
  -f)
    [ "$2" = "$BRAINBAR_UPDATE_APP" ] && [ "$(cat "$2/identity")" = old ] || exit 1
    printf 'register restored %s\n' "$2" >> "$TEST_LOG"
    ;;
  *) exit 1 ;;
esac
""",
    )
    archive_guard = '[ "${TEST_FAIL_ARCHIVE:-0}" != 1 ] || exit 1\n'
    if sys.platform == "darwin":
        command(commands / "ditto", archive_guard + 'exec /usr/bin/ditto "$@"\n')
    else:
        command(
            commands / "ditto",
            archive_guard
            + """exec "$TEST_PYTHON" -c '
import sys, zipfile
from pathlib import Path
source, archive = map(Path, sys.argv[1:])
with zipfile.ZipFile(archive, "w") as output:
    for item in source.rglob("*"):
        if item.is_file() and not item.is_symlink():
            output.write(item, item.relative_to(source))
' "${@: -2}"
""",
        )
    command(
        commands / "brainlayer",
        """
echo activate >> "$TEST_LOG"
[ -d "$BRAINBAR_UPDATE_APP" ] || exit 1
for label in brainbar brainbar-daemon; do [ -f "$BRAINBAR_UPDATE_AGENTS/com.brainlayer.$label.plist" ] || exit 1; done
touch "$TEST_PREFIX/loaded-com.brainlayer.brainbar" "$TEST_PREFIX/loaded-com.brainlayer.brainbar-daemon"
if [ "${TEST_REOPEN:-}" = late ] && [ ! -f "$TEST_PREFIX/reopened.pid" ]; then
  start_app "$BRAINBAR_UPDATE_APP" > "$TEST_PREFIX/reopened.pid"
fi
if [ -n "${TEST_REOPEN:-}" ] && [ "$(cat "$BRAINBAR_UPDATE_APP/identity")" != old ] &&
  /bin/kill -0 "$(cat "$TEST_PREFIX/reopened.pid")" 2>/dev/null; then
  # The app exits when another copy runs, so launchd's own copy never matches.
  exit 1
fi
if [ "$FAIL_STEP" = activate ] && [ "$(cat "$BRAINBAR_UPDATE_APP/identity")" != old ]; then
  # The new build started and then failed verification; rollback has to stop it again.
  if [ -n "$TEST_STUBBORN_NEW_APP" ]; then
    start_app "$BRAINBAR_UPDATE_APP" > "$TEST_PREFIX/new-app.pid"
    cp "$TEST_PREFIX/new-app.pid" "$TEST_PREFIX/pid-com.brainlayer.brainbar"
  fi
  exit 1
fi
""",
    )
    env = dict(
        os.environ,
        BRAINBAR_UPDATE_PATH=f"{commands}:/usr/bin:/bin",
        BRAINBAR_UPDATE_APP=str(app),
        BRAINBAR_UPDATE_ROOT=str(root),
        BRAINBAR_UPDATE_PLIST=str(commands / "plist"),
        BRAINBAR_UPDATE_AGENTS=str(agents),
        BRAINBAR_UPDATE_STOP_TIMEOUT="2",
        BRAINBAR_LSREGISTER=str(commands / "lsregister"),
        TEST_PYTHON=os.path.realpath(sys.executable),
        TEST_LOG=str(log),
        TEST_PREFIX=str(tmp_path),
        FAIL_STEP="",
    )

    # The installer calls the canonical prefix/bin/brainlayer.
    def run(step="", *, jobs=None, operation="test-operation", **extra):
        env["FAIL_STEP"] = step
        env.update(extra)
        if jobs is not None:
            env["BRAINBAR_UPDATE_JOBS"] = str(jobs)
        result = subprocess.run(
            ["bash", str(SCRIPT), "2.0.0", operation], env=env, capture_output=True, text=True, check=False
        )
        return result, log.read_text() if log.exists() else "", root, app

    return run


@pytest.mark.parametrize(
    ("before", "phase", "change", "legacy", "gate_failure", "outcome", "detail"),
    [
        pytest.param("9.4", "formula", "broken", False, "", "failed", "stopped working", id="formula-break"),
        pytest.param("9.4", "cask", "broken", False, "", "failed", "stopped working", id="cask-break"),
        pytest.param("9.4", "formula", "lost", False, "", "failed", "disappeared", id="formula-loss"),
        pytest.param("9.4", "cask", "lost", False, "", "failed", "disappeared", id="cask-loss"),
        pytest.param("9.5", "formula", "lost", False, "", "failed", "disappeared", id="already-broken-then-lost"),
        pytest.param("9.5", "", "", False, "", "success", "already failed", id="already-broken"),
        pytest.param("9.5", "formula", "repaired", False, "", "success", "now works", id="already-broken-then-fixed"),
        pytest.param(
            "9.5", "", "", True, "", "success", "unmeasured. After the update: broken", id="first-rollout-broken"
        ),
        pytest.param(
            "9.4", "", "", True, "", "success", "unmeasured. After the update: healthy", id="first-rollout-healthy"
        ),
        pytest.param("9.4", "", "", False, "", "success", "After the update: healthy", id="healthy"),
        pytest.param(None, "", "", False, "", "success", "After the update: absent", id="absent"),
        pytest.param("9.4", "cask", "unmeasured", False, "", "failed", "could not verify", id="unmeasured-final"),
        pytest.param(
            "9.4",
            "formula",
            "broken",
            False,
            "signatures",
            "recovery-required",
            "Step signatures failed",
            id="signature-failure",
        ),
        pytest.param(
            "9.4",
            "formula",
            "broken",
            False,
            "consolidate",
            "recovery-required",
            "Step consolidate failed",
            id="consolidation-failure",
        ),
        pytest.param(
            "9.4", "formula", "broken", False, "activate", "failed", "Step activate failed", id="activation-failure"
        ),
    ],
)
def test_homebrew_node_health_gates_update(
    install, tmp_path, before, phase, change, legacy, gate_failure, outcome, detail
):
    from tests.test_release_verify_signatures import SCRIPT as VERIFIER
    from tests.test_release_verify_signatures import _loadable_stdlib_extension, _write_fake_codesign

    verifier, helper = VERIFIER.read_bytes(), SCRIPT.read_bytes()
    if wheel := os.environ.get("BRAINBAR_UPDATE_WHEEL"):
        with zipfile.ZipFile(wheel) as archive:
            verifier = archive.read("brainlayer/launchd/release-verify-signatures.sh")
            helper = archive.read("brainlayer/launchd/brainbar-update.sh")
    versions = ("2.0.0",) if legacy else ("1.0.0", "2.0.0")
    for version in versions:
        keg = tmp_path / "Cellar/brainlayer" / version
        venv = keg / "libexec/venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin/python").symlink_to(sys.executable)
        shutil.copy(_loadable_stdlib_extension(), venv / "fixture.so")
        (keg / "lib/brainlayer/launchd/release-verify-signatures.sh").write_bytes(verifier)
    # Use the packaged helper's handoff path to verify that the current observation survives the exec.
    next_script = tmp_path / "Cellar/brainlayer/2.0.0/lib/brainlayer/launchd/brainbar-update.sh"
    next_script.write_bytes(helper if helper != SCRIPT.read_bytes() else helper + b"\n# fixture handoff\n")

    node = tmp_path / "bin/node"
    if before is not None:
        for revision in ("9.4", "9.5"):
            library = tmp_path / "Cellar/llhttp" / revision / "lib" / f"libllhttp.{revision}.dylib"
            library.parent.mkdir(parents=True)
            library.touch()
        (tmp_path / "opt/llhttp").symlink_to(tmp_path / "Cellar/llhttp" / before)
        node.write_text(
            "#!/bin/bash\n"
            '[[ "$#" = 1 && "$1" = --version ]] || exit 2\n'
            'if [[ ! -f "$TEST_PREFIX/opt/llhttp/lib/libllhttp.9.4.dylib" ]]; then\n'
            '  echo "dyld: Library not loaded: libllhttp.9.4.dylib" >&2; exit 134\n'
            "fi\n"
            "echo v26.14.0\n"
        )
        node.chmod(0o755)

    codesign = _write_fake_codesign(
        tmp_path / "fake-codesign", "fixture.so" if gate_failure == "signatures" else "none"
    )
    result, log, root, app = install(
        gate_failure, TEST_NODE_PHASE=phase, TEST_NODE_CHANGE=change, BRAINLAYER_CODESIGN_BIN=str(codesign)
    )

    state = (root / "update-state").read_text()
    assert state.splitlines()[1] == outcome, result.stdout + result.stderr + state
    assert detail in state
    assert (result.returncode == 0) == (outcome == "success")
    assert (app / "identity").read_text().strip() == ("old" if gate_failure else "new")
    if gate_failure:
        assert "Homebrew Node" not in state
        assert ("reinstall --cask" in log) == (gate_failure == "activate")
        return
    assert log.index("upgrade --formula") < log.index("consolidate") < log.index("reinstall --cask")
    assert log.splitlines().count("activate") == 1
    assert "invalid: 0" in result.stdout
    assert (root / "last-backup").is_file()
    assert not (root / "last-failed").exists()
    if before is None:
        assert "Homebrew Node: absent" in result.stdout
    elif change == "broken" or before == "9.5":
        assert "Library not loaded: libllhttp.9.4.dylib" in result.stderr


@pytest.mark.parametrize("step", ["formula", "formula-missing-plists"])
def test_unchanged_verified_keg_reactivates_after_brew_failure(install, step):
    result, log, root, app = install(step)
    assert result.returncode != 0
    assert log.index("upgrade --formula") < log.index("old-signatures") < log.index("activate")
    assert (root / "update-state").read_text().splitlines()[1] == "failed"
    assert (app / "identity").read_text() == "old"


@pytest.mark.parametrize("step", ["signatures", "consolidate", "formula-moved", "formula-bad-signatures"])
def test_failure_before_cask_preserves_old_app(install, step):
    result, log, root, app = install(step)
    assert result.returncode != 0, result.stderr
    assert "--cask etanhey/layers/brainbar\n" not in log.replace("--json=v2 --cask", "metadata")
    assert "activate" not in log
    assert (root / "update-state").read_text().splitlines()[1] == "recovery-required"
    assert (app / "identity").read_text() == "old"
    assert not (root / "update.lock").exists()


@pytest.mark.parametrize("step", ["cask", "activate", "health"])
def test_swap_failure_restores_and_verifies_old_app(install, step):
    import fcntl

    result, log, root, app = install(step)
    assert result.returncode != 0
    assert (app / "identity").read_text() == "old"
    assert "activate" in log
    assert "failed" in (root / "update-state").read_text()
    assert f"unregister stop {root}/Backups.noindex/.BrainBar.backup-1.0.0-test-operation.pending/bundle\n" in log
    assert f"{root}/Backups.noindex/.BrainBar.failed-test-operation.pending/bundle" in log
    assert log.index(f"register restored {app}\n") < log.rindex("\nactivate\n") + 1
    assert not list((root / "Backups.noindex").glob("*.app"))
    with zipfile.ZipFile(root / "Backups.noindex/BrainBar.failed-test-operation.zip") as failed:
        assert failed.read("bundle/identity").strip() == b"new"
    assert not (root / "update.lock").exists()
    with (root / "update-custody.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_backup_archive_failure_keeps_healthy_update_and_staged_rollback(install):
    result, log, root, app = install(TEST_FAIL_ARCHIVE="1")
    assert result.returncode == 0, result.stderr
    assert (root / "update-state").read_text().splitlines()[1] == "success"
    assert (app / "identity").read_text().strip() == "new"
    assert log.splitlines().count("activate") == 1
    for label in ("brainbar", "brainbar-daemon"):
        assert (app.parents[1] / f"loaded-com.brainlayer.{label}").is_file()
    backup_dir = root / "Backups.noindex"
    retained = backup_dir / ".BrainBar.backup-1.0.0-test-operation.pending"
    assert (retained / "bundle/identity").read_text() == "old"
    assert (root / "last-backup").read_text().strip() == str(retained)
    assert "retained the staged copy" in result.stderr and str(retained / "bundle") in result.stderr
    assert not list(backup_dir.glob(".zip-*"))


def test_failed_replacement_stays_staged_if_its_archive_fails(install):
    result, _, root, app = install("activate", TEST_FAIL_ARCHIVE="1")
    assert result.returncode != 0
    assert (app / "identity").read_text() == "old"
    backup_dir = root / "Backups.noindex"
    retained = backup_dir / ".BrainBar.failed-test-operation.pending"
    assert (retained / "bundle/identity").read_text().strip() == "new"
    assert (root / "last-failed").read_text().strip() == str(retained)
    assert "retained the staged copy" in result.stderr
    assert not list(backup_dir.glob("*.app"))
    assert not list(backup_dir.glob(".zip-*"))


def test_interrupted_swap_state_names_staged_rollback(install):
    result, log, root, _ = install(TEST_RECORD_UPDATE_STATES="1")
    assert result.returncode == 0, result.stderr
    staged = root / "Backups.noindex/.BrainBar.backup-1.0.0-test-operation.pending/bundle"
    for phase in ("stop", "cask", "approval", "activate", "health"):
        assert f"state {phase} Rollback copy: {staged}\n" in log
    assert log.index(f"state stop Rollback copy: {staged}") < log.index(f"unregister stop {staged}")
    assert f"Rollback copy: {staged}" in result.stderr


def test_success_order(install):
    result, log, root, app = install()
    assert result.returncode == 0, result.stderr
    assert (
        log.index("launchctl bootout")
        < log.index("upgrade --formula")
        < log.index("signatures")
        < log.index("consolidate")
        < log.index("reinstall --cask")
        < log.index("activate")
    )
    assert "success" in (root / "update-state").read_text()
    assert (app / "identity").read_text().strip() == "new"
    backup_dir = root / "Backups.noindex"
    pending = backup_dir / ".BrainBar.backup-1.0.0-test-operation.pending"
    assert log.index(f"unregister stop {pending}/bundle") < log.index("reinstall --cask")
    archive = backup_dir / "BrainBar.backup-1.0.0-test-operation.zip"
    assert (root / "last-backup").read_text().strip() == str(archive)
    with zipfile.ZipFile(archive) as backup:
        assert backup.read("bundle/identity") == b"old"
    assert not list(backup_dir.glob("*.app"))
    assert not pending.exists()
    assert f"unregister absent {pending}/bundle\n" in log
    assert not (backup_dir / "LaunchAgents-test-operation").exists()


@pytest.mark.parametrize("on_disk", [True, False], ids=["bundle", "stale-registration"])
def test_prunes_and_unregisters_legacy_backup(install, on_disk):
    _, _, root, _ = install("busy")
    previous = root / "Backups.noindex/BrainBar.backup-0.9.0-previous.app"
    if on_disk:
        previous.mkdir()
    (root / "last-backup").write_text(str(previous))

    result, log, _, _ = install()

    assert result.returncode == 0, result.stderr
    assert f"unregister absent {previous}\n" in log
    assert not previous.exists()


def test_interrupted_unregister_preserves_both_backup_records(install):
    _, _, root, _ = install("busy")
    backup_dir = root / "Backups.noindex"
    previous = backup_dir / "BrainBar.backup-0.9.0-previous.app"
    previous.mkdir()
    record = root / "last-backup"
    record.write_text(str(previous))

    result, log, _, _ = install(TEST_INTERRUPT_UNREGISTER_PATH=str(previous))

    assert result.returncode != 0
    assert f"interrupt before unregister {previous}\n" in log
    assert record.read_text().strip() == str(previous)
    pending = backup_dir / "BrainBar.backup-1.0.0-test-operation.zip"
    assert pending.is_file()
    assert (root / "last-backup.new").read_text().strip() == str(pending)

    result, log, _, _ = install(operation="retry", TEST_INTERRUPT_UNREGISTER_PATH="")

    assert result.returncode == 0, result.stderr
    assert f"unregister absent {previous}\n" in log
    assert not pending.exists()
    assert record.read_text().strip() == str(backup_dir / "BrainBar.backup-2.0.0-retry.zip")
    assert not (root / "last-backup.new").exists()


@pytest.mark.parametrize("failure", ["delete", "unregister"])
def test_failed_retention_cleanup_preserves_both_records_for_retry(install, failure):
    _, _, root, app = install("busy")
    backup_dir = root / "Backups.noindex"
    previous = backup_dir / "BrainBar.backup-0.9.0-previous.app"
    previous.mkdir()
    record = root / "last-backup"
    record.write_text(str(previous))
    ruby = app.parents[1] / "bin/ruby"
    ruby.write_text(
        '#!/bin/bash\nif [ "$1" = -rfileutils ] && [ "${@: -1}" = "${TEST_FAIL_PRUNE_PATH:-}" ]; then exit 1; fi\n'
        'exec /usr/bin/ruby "$@"\n'
    )
    ruby.chmod(0o700)

    result, log, _, _ = install(
        TEST_FAIL_PRUNE_PATH=str(previous) if failure == "delete" else "",
        TEST_FAIL_UNREGISTER_PATH=str(previous) if failure == "unregister" else "",
    )

    assert result.returncode == 0, result.stderr
    assert (app / "identity").read_text().strip() == "new"
    assert (root / "update-state").read_text().splitlines()[1] == "success"
    assert record.read_text().strip() == str(previous)
    pending = backup_dir / "BrainBar.backup-1.0.0-test-operation.zip"
    assert pending.is_file()
    assert (root / "last-backup.new").read_text().strip() == str(pending)
    assert previous.exists() == (failure == "delete")
    assert f"unregister absent {previous}\n" not in log

    result, log, _, _ = install(operation="retry", TEST_FAIL_PRUNE_PATH="", TEST_FAIL_UNREGISTER_PATH="")

    assert result.returncode == 0, result.stderr
    assert f"unregister absent {previous}\n" in log
    assert not previous.exists()
    assert not pending.exists()
    assert record.read_text().strip() == str(backup_dir / "BrainBar.backup-2.0.0-retry.zip")
    assert not (root / "last-backup.new").exists()


def test_repeated_cleanup_failures_keep_every_backup_tracked(install):
    _, _, root, _ = install("busy")
    backup_dir = root / "Backups.noindex"
    previous = backup_dir / "BrainBar.backup-0.9.0-previous.app"
    previous.mkdir()
    record = root / "last-backup"
    record.write_text(str(previous))
    queue = root / "last-backup.new"

    for operation in ("first", "second"):
        result, _, _, _ = install(operation=operation, TEST_FAIL_UNREGISTER_PATH=str(previous))
        assert result.returncode == 0, result.stderr
        assert f"Could not unregister {previous}" in result.stderr

    first = backup_dir / "BrainBar.backup-1.0.0-first.zip"
    second = backup_dir / "BrainBar.backup-2.0.0-second.zip"
    assert first.is_file() and second.is_file()
    assert record.read_text().strip() == str(previous)
    assert queue.read_text().splitlines() == [str(first), str(second)]

    result, log, _, _ = install(operation="third", TEST_FAIL_UNREGISTER_PATH="")

    assert result.returncode == 0, result.stderr
    assert f"unregister absent {previous}\n" in log
    assert not first.exists() and not second.exists()
    latest = backup_dir / "BrainBar.backup-2.0.0-third.zip"
    assert latest.is_file()
    assert record.read_text().strip() == str(latest)
    assert not queue.exists()


def test_prunes_and_unregisters_previous_staged_backup(install):
    _, _, root, _ = install("busy")
    previous = root / "Backups.noindex/.BrainBar.backup-0.9.0-previous.pending"
    bundle = previous / "bundle"
    bundle.mkdir(parents=True)
    (root / "last-backup").write_text(str(previous))

    result, log, _, _ = install()

    assert result.returncode == 0, result.stderr
    assert f"unregister absent {bundle}\n" in log
    assert not previous.exists()


def test_busy_never_mutates(install):
    result, log, root, _ = install("busy")
    assert result.returncode == 0
    assert "upgrade" not in log
    assert "waiting" in (root / "update-state").read_text()
    assert not (root / "update.lock").exists()


@pytest.mark.parametrize("previous", [None, "waiting", "success", "failed", "cancelled"])
def test_shared_activation_custody_waits_then_retry_succeeds_without_another_click(install, previous):
    import fcntl

    _, _, root, app = install("busy")
    if previous is None:
        (root / "update-state").unlink()
    else:
        owner = "activation-wait" if previous == "waiting" else "finished-operation"
        (root / "update-state").write_text(f"{owner}\n{previous}\n\n")
    # Fake auto-activator: the same shared OS lock held across its child activation.
    with (root / "update-custody.lock").open("r+") as activation:
        fcntl.flock(activation, fcntl.LOCK_SH)
        result, log, _, _ = install(operation="activation-wait")
        assert result.returncode == 0, result.stderr
        assert (root / "update-state").read_text().splitlines()[:2] == ["activation-wait", "waiting"]
        assert "upgrade" not in log
        assert (app / "identity").read_text() == "old"
    # BrainBarUpdates.tick retries .waiting with the same operation and copied helper.
    result, _, _, _ = install(operation="activation-wait")
    assert result.returncode == 0, result.stderr
    assert (root / "update-state").read_text().splitlines()[:2] == ["activation-wait", "success"]
    assert (app / "identity").read_text().strip() == "new"


@pytest.mark.parametrize("phase", ["preflight", "cask", "recovery-required", "waiting"])
def test_shared_activation_custody_preserves_other_operations_nonterminal_state(install, phase):
    import fcntl

    _, _, root, _ = install("busy")
    previous = f"other-operation\n{phase}\nKeep this receipt\n"
    (root / "update-state").write_text(previous)
    with (root / "update-custody.lock").open("r+") as activation:
        fcntl.flock(activation, fcntl.LOCK_SH)
        result, log, _, _ = install(operation="contender")
    assert result.returncode == 75
    assert (root / "update-state").read_text() == previous
    assert "upgrade" not in log


def test_unsettled_attempt_refuses_retry(install):
    _, _, root, _ = install("busy")
    (root / "update-state").write_text("old-id\ncask\n")
    result, log, _, _ = install()
    assert result.returncode == 75
    assert "upgrade" not in log


def test_concurrent_lock_refuses(install):
    _, _, root, _ = install("busy")
    (root / "update.lock").mkdir()
    result, log, _, _ = install()
    assert result.returncode == 75
    assert "upgrade" not in log


def test_cancel_before_mutation(install):
    _, _, root, app = install("busy")
    (root / "cancel-test-operation").touch()
    result, log, _, _ = install()
    assert result.returncode == 0
    assert "upgrade" not in log
    assert "cancelled" in (root / "update-state").read_text()
    assert (app / "identity").read_text() == "old"


def test_dead_owner_never_retries_unsettled_mutation(install):
    _, _, root, _ = install("busy")
    lock = root / "update.lock"
    lock.mkdir()
    (lock / "pid").write_text("2147483647")
    (lock / "operation").write_text("dead-operation")
    (root / "update-state").write_text("dead-operation\ncask\n")
    result, log, _, _ = install()
    assert result.returncode == 75
    assert "upgrade" not in log
    assert (root / "update-state").read_text() == "dead-operation\ncask\n"


def test_mismatched_tap_refuses_before_mutation(install):
    result, log, root, app = install("mismatch")
    assert result.returncode != 0
    assert "upgrade" not in log
    assert (app / "identity").read_text() == "old"
    assert not (root / "update.lock").exists()


def test_retry_after_restoration_reinstalls_recorded_cask(install):
    result, _, _, app = install("activate")
    assert result.returncode != 0
    assert (app / "identity").read_text() == "old"
    result, log, _, app = install(operation="retry-operation")
    assert result.returncode == 0, result.stderr
    assert "reinstall --cask" in log
    assert (app / "identity").read_text().strip() == "new"


def test_second_preflight_catches_work_started_during_update(install):
    result, log, root, _ = install("late-busy")
    assert result.returncode == 0, result.stderr
    assert "upgrade" not in log
    assert "waiting" in (root / "update-state").read_text()


def test_update_script_is_executable():
    assert SCRIPT.stat().st_mode & 0o111 == 0o111


def test_update_script_git_mode():
    result = subprocess.check_output(
        ["git", "ls-files", "--stage", "scripts/brainbar-update.sh"], text=True, env=_clean_git_env()
    )
    assert result.startswith("100755 ")


def test_update_script_packaged_mode(tmp_path):
    root = Path(__file__).parents[1]
    configured = os.environ.get("BRAINBAR_UPDATE_WHEEL")
    if not configured:
        pytest.skip("Set BRAINBAR_UPDATE_WHEEL to the built release wheel for packaging proof")
    wheel = Path(configured).resolve(strict=True)
    with zipfile.ZipFile(wheel) as archive:
        entry = archive.getinfo("brainlayer/launchd/brainbar-update.sh")
        assert (entry.external_attr >> 16) & 0o111 == 0o111
    package = tmp_path / "installed"
    result = subprocess.run(
        ["uv", "pip", "install", "--offline", "--no-deps", "--target", str(package), str(wheel)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert os.access(package / "brainlayer/launchd/brainbar-update.sh", os.X_OK)


@pytest.mark.parametrize("status", ["idle", "busy", "stale", "missing"])
def test_job_snapshot_preflight(install, tmp_path, status):
    import json

    jobs = tmp_path / "jobs.json"
    if status != "missing":
        jobs.write_text(
            json.dumps(
                {"at": time.time() - (20 if status == "stale" else 0), "busy": "backup" if status == "busy" else ""}
            )
        )
    result, log, root, _ = install(jobs=jobs)
    assert result.returncode == 0, result.stderr
    if status == "idle":
        assert "success" in (root / "update-state").read_text()
    else:
        assert "upgrade" not in log
        assert "waiting" in (root / "update-state").read_text()


def test_dead_owner_with_settled_state_can_retry(install):
    _, _, root, _ = install("busy")
    lock = root / "update.lock"
    lock.mkdir()
    (lock / "pid").write_text("2147483647")
    (lock / "operation").write_text("dead-operation")
    result, _, _, app = install()
    assert result.returncode == 0, result.stderr
    assert (app / "identity").read_text().strip() == "new"


def test_prune_failure_does_not_prevent_restore(install):
    _, _, root, app = install("busy")
    previous = root / "Backups.noindex/BrainBar.failed-previous.app"
    previous.mkdir()
    (root / "last-failed").write_text(str(previous))
    commands = app.parents[1] / "bin"
    ruby = commands / "ruby"
    ruby.write_text(
        '#!/bin/bash\nif [ "$1" = -rfileutils ]; then echo prune >> "$TEST_LOG"; exit 1; fi\nexec /usr/bin/ruby "$@"\n'
    )
    ruby.chmod(0o700)
    result, log, _, app = install("activate")
    assert result.returncode != 0
    assert (app / "identity").read_text() == "old"
    assert log.index("\nactivate\n", log.index("\nactivate\n") + 1) < log.index("\nprune\n")
    assert "failed" in (root / "update-state").read_text()


def test_reaper_blocks_new_acquisition_during_owner_read(install):
    _, _, root, app = install("busy")
    lock = root / "update.lock"
    lock.mkdir()
    (lock / "pid").write_text("2147483647")
    (lock / "operation").write_text("dead")
    commands = app.parents[1] / "bin"
    cat = commands / "cat"
    cat.write_text(
        '#!/bin/bash\nif [ "$1" = "$BRAINBAR_UPDATE_ROOT/update.lock/pid" ]; then touch "$BRAINBAR_UPDATE_ROOT/reading"; while [ ! -f "$BRAINBAR_UPDATE_ROOT/continue" ]; do sleep 0.02; done; fi\nexec /bin/cat "$@"\n'
    )
    cat.chmod(0o700)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor() as pool:
        first = pool.submit(install, "busy")
        try:
            deadline = time.monotonic() + 10
            while not (root / "reading").exists():
                assert time.monotonic() < deadline
                time.sleep(0.02)
            # Model the exiting owner releasing the old mkdir while the reaper is suspended.
            (lock / "pid").unlink()
            (lock / "operation").unlink()
            lock.rmdir()
            second, log, _, _ = install(operation="contender")
            assert second.returncode == 75, second.stderr
            assert "upgrade" not in log
        finally:
            (root / "continue").touch()
        first.result(timeout=10)


def test_custody_survives_supervisor_death_until_installer_exits(install):
    _, _, root, app = install("busy")
    commands = app.parents[1] / "bin"
    brew = commands / "brew"
    original = brew.read_text()
    brew.write_text(
        original.replace(
            'echo "brew $*"',
            'if [ "$1" = update ]; then touch "$BRAINBAR_UPDATE_ROOT/blocked"; while [ ! -f "$BRAINBAR_UPDATE_ROOT/release" ]; do sleep 0.02; done; fi\necho "brew $*"',
            1,
        )
    )
    env = dict(
        os.environ,
        BRAINBAR_UPDATE_PATH=f"{commands}:/usr/bin:/bin",
        BRAINBAR_UPDATE_APP=str(app),
        BRAINBAR_UPDATE_ROOT=str(root),
        BRAINBAR_UPDATE_PLIST=str(commands / "plist"),
        BRAINBAR_UPDATE_AGENTS=str(app.parents[1] / "LaunchAgents"),
        BRAINBAR_UPDATE_STOP_TIMEOUT="2",
        BRAINBAR_LSREGISTER=str(commands / "lsregister"),
        TEST_PYTHON=os.path.realpath(sys.executable),
        TEST_LOG=str(app.parents[1] / "commands"),
        TEST_PREFIX=str(app.parents[1]),
        FAIL_STEP="",
    )
    supervisor = subprocess.Popen(
        ["bash", str(SCRIPT), "2.0.0", "held-attempt"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    child = None
    try:
        deadline = time.monotonic() + 10
        while not (root / "blocked").exists():
            assert supervisor.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.02)
        child = int((root / "update.lock/pid").read_text())
        supervisor.kill()  # Kill only Ruby; the installer remains blocked in fake brew.
        supervisor.wait(timeout=10)
        os.kill(child, 0)
        previous = (root / "update-state").read_bytes()
        second, _, _, _ = install(operation="contender")
        assert (root / "update-state").read_bytes() == previous
        assert second.returncode == 75
        assert "Another update owns custody" in second.stderr
    finally:
        (root / "release").touch()
        if supervisor.poll() is None:
            supervisor.kill()
        supervisor.wait(timeout=10)
        deadline = time.monotonic() + 10
        while child is not None:
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            if time.monotonic() >= deadline:
                os.kill(child, signal.SIGKILL)
                pytest.fail("Installer did not exit after fake brew was released")
            time.sleep(0.02)
        # Confirm the inherited open-file description is released when the child exits.
        import fcntl

        with (root / "update-custody.lock").open("r+") as lock:
            deadline = time.monotonic() + 10
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        if child is not None:
                            os.kill(child, signal.SIGKILL)
                        raise
                    time.sleep(0.02)
    third, _, _, _ = install(operation="after-child")
    assert third.returncode == 0, third.stderr


# --- 24 Nov 2026 regression: the helper must stop BrainBar itself, before touching the bundle ---


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the updater runs only on macOS; Linux ps/argv differ; proven on macOS (M1)",
)
def test_running_app_that_ignores_quit_is_stopped_before_bundle_moves(install, tmp_path):
    """The M1 failure: Homebrew's quit cannot stop the app from a launchd job, so the helper must."""
    app_path = tmp_path / "Applications/BrainBar.app"
    proc = _start_stubborn_app(app_path)
    try:
        _wait_for_command(proc, str(app_path / "Contents/MacOS/BrainBar"))
        result, log, root, _ = install()
        assert "ALIVE_AT_FORMULA" not in log, "BrainBar was still running at the formula swap"
        assert "MOVED_RUNNING" not in log, "the running bundle was moved"
        assert "ALIVE_AT_CASK" not in log, "BrainBar was still running when Homebrew reinstalled the cask"
        assert proc.poll() is not None, "the old BrainBar process survived the update"
        assert result.returncode == 0, result.stderr
        assert "success" in (root / "update-state").read_text()
    finally:
        _reap(proc)


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the updater runs only on macOS; Linux ps/argv differ; proven on macOS (M1)",
)
def test_process_that_only_names_the_bundle_is_left_alone(install, tmp_path):
    """Only a process whose executable is in the bundle is BrainBar; `tail <bundle file>` is not."""
    exe = tmp_path / "Applications/BrainBar.app/Contents/MacOS/BrainBar"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.unlink()  # Replace the fixture symlink without writing through to the system executable.
    exe.write_text("")
    proc = subprocess.Popen(["/usr/bin/tail", "-f", str(exe)], start_new_session=True)
    try:
        _wait_for_command(proc, "/usr/bin/tail")
        result, _, root, _ = install()
        assert proc.poll() is None, "a process that merely names a bundle path was killed"
        assert result.returncode == 0, result.stderr
        assert "success" in (root / "update-state").read_text()
    finally:
        _reap(proc)


@pytest.mark.parametrize("failing_scan", ["1", "2"])
@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the updater runs only on macOS; Linux ps/argv differ; proven on macOS (M1)",
)
def test_failed_process_scan_is_recovery_required_and_moves_nothing(install, tmp_path, failing_scan):
    """An unknown process state (the first scan, or the wait loop after SIGTERM) never moves the bundle."""
    app_path = tmp_path / "Applications/BrainBar.app"
    proc = _start_stubborn_app(app_path)
    try:
        _wait_for_command(proc, str(app_path / "Contents/MacOS/BrainBar"))
        result, log, root, app = install(PS_FAIL_ON=failing_scan)
        assert result.returncode != 0
        assert "MOVED_RUNNING" not in log and "reinstall --cask" not in log
        assert (app / "identity").read_text() == "old"
        assert "activate\n" not in log, "unknown state must not be re-activated blindly"
        state = (root / "update-state").read_text()
        assert "recovery-required" in state and "state unknown" in state
    finally:
        _reap(proc)


def test_failed_plist_restore_is_recovery_required_with_exact_commands(install):
    result, log, root, app = install("restore-copy")
    assert result.returncode != 0
    assert (app / "identity").read_text() == "old"
    assert "activate\n" not in log, "activation cannot recreate missing plists"
    state = (root / "update-state").read_text()
    assert "recovery-required" in state
    assert "Backups.noindex/LaunchAgents-test-operation/com.brainlayer.brainbar.plist" in state
    assert "brainbar activate --verify --timeout 90" in state


def test_services_boot_out_before_cask_and_activation_runs_once(install, tmp_path):
    result, log, _, _ = install()
    assert result.returncode == 0, result.stderr
    uid = os.getuid()
    assert (
        log.index(f"launchctl bootout gui/{uid}/com.brainlayer.brainbar\n")
        < log.index("reinstall --cask")
        < log.index("activate")
    )
    assert log.index(f"launchctl bootout gui/{uid}/com.brainlayer.brainbar-daemon\n") < log.index("reinstall --cask")
    assert log.count("activate\n") == 1


def test_failed_bootout_leaves_bundle_and_restarts_old_app(install):
    result, log, root, app = install("bootout")
    assert result.returncode != 0
    assert "reinstall --cask" not in log
    assert (app / "identity").read_text() == "old"
    assert log.count("activate\n") == 1, "the untouched old app must be brought back"
    assert "failed" in (root / "update-state").read_text()


def test_trashed_plists_are_restored_before_activation(install):
    result, _, root, app = install("no-plists")
    assert result.returncode == 0, result.stderr
    agents = app.parents[1] / "LaunchAgents"
    assert (agents / "com.brainlayer.brainbar.plist").read_text() == "old"
    assert (agents / "com.brainlayer.brainbar-daemon.plist").read_text() == "old"
    assert "success" in (root / "update-state").read_text()


def test_approval_is_carried_after_security_checks(install):
    result, log, _, _ = install()
    assert result.returncode == 0, result.stderr
    # Old app 0x03c1 is user-approved (0x40); the new quarantine 0x0381 gains the flag, provenance kept.
    assert "xattr -w com.apple.quarantine 03c1;6b05b29d;;new" in log
    assert log.index("codesign --verify --deep --strict") < log.index("xattr -w") < log.index("activate")


def test_gatekeeper_rejection_rolls_back(install):
    result, _, root, app = install("gatekeeper")
    assert result.returncode != 0
    assert (app / "identity").read_text() == "old"
    assert "failed" in (root / "update-state").read_text()


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the updater runs only on macOS; Linux ps/argv differ; proven on macOS (M1)",
)
def test_rollback_stops_the_new_app_before_moving_it(install, tmp_path):
    result, log, root, app = install("activate", TEST_STUBBORN_NEW_APP="1")
    new_pid = int((tmp_path / "new-app.pid").read_text())
    try:
        assert result.returncode != 0
        assert "MOVED_RUNNING" not in log, "rollback moved the running new bundle"
        alive = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(new_pid)], capture_output=True, text=True, check=False
        ).stdout.strip()
        assert not alive or alive.startswith("Z"), "the new BrainBar process survived rollback"
        assert (app / "identity").read_text() == "old"
        rollback = log[log.index("activate") :]
        assert "launchctl bootout" in rollback and rollback.index("launchctl bootout") < rollback.index("activate", 1)
        assert "failed" in (root / "update-state").read_text()
    finally:
        _kill(new_pid)


# --- 25 Dec 2026, 1.6.34 to 1.6.35 on the M1: every step that needed a person ---


def _alive(pid: int) -> bool:
    stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout
    return bool(stat.strip()) and not stat.strip().startswith("Z")


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the updater runs only on macOS; Linux ps/argv differ; proven on macOS (M1)",
)
@pytest.mark.parametrize("reopen", ["1", "beside-jobs", "late"])
def test_app_reopened_by_homebrew_is_ended_before_activation(install, tmp_path, reopen):
    names = ("reopened.pid", "pid-com.brainlayer.brainbar", "daemon.pid")
    try:
        result, log, root, app = install(TEST_REOPEN=reopen)
        pids = {name: int((tmp_path / name).read_text()) for name in names if (tmp_path / name).exists()}
        assert result.returncode == 0, result.stderr
        assert (root / "update-state").read_text().splitlines()[1] == "success"
        assert (app / "identity").read_text().strip() == "new"
        assert not _alive(pids["reopened.pid"]), "the copy outside the LaunchAgent still runs"
        assert log.splitlines().count("activate") == (2 if reopen == "late" else 1)
        if reopen == "beside-jobs":
            assert _alive(pids["pid-com.brainlayer.brainbar"]), "the LaunchAgent's own app was ended"
            assert _alive(pids["daemon.pid"]), "the daemon was ended"
    finally:
        for name in names:
            if (tmp_path / name).exists():
                _kill(int((tmp_path / name).read_text()))


def test_calendar_started_during_consolidation_leaves_at_once(install, tmp_path):
    result, log, root, _ = install(
        TEST_CALENDAR_PYTHON=sys.executable, PYTHONPATH=str(Path(__file__).parents[1] / "src")
    )
    output = (tmp_path / "calendar.out").read_text()
    assert "calendar exit 0" in log and "BrainBar is updating" in output, output
    assert not (tmp_path / "calendar").exists(), "the calendar wrote state under the updater"
    assert result.returncode == 0, result.stderr
    assert (root / "update-state").read_text().splitlines()[1] == "success"


@pytest.mark.parametrize(
    ("step", "command", "code"),
    [
        ("", "brew upgrade --formula etanhey/layers/brainlayer", 0),
        ("", "brew reinstall --cask etanhey/layers/brainbar", 0),
        ("formula", "brew upgrade --formula etanhey/layers/brainlayer", 1),
        ("cask", "brew reinstall --cask etanhey/layers/brainbar", 1),
    ],
)
def test_log_records_homebrews_exit_code(install, step, command, code):
    result, _, _, _ = install(step)
    assert f"{command}: exit code {code}\n" in result.stderr
    assert (result.returncode == 0) == (code == 0)


def test_finished_recovery_does_not_block_the_next_update(install, monkeypatch):
    import plistlib

    from brainlayer import brainbar_activation

    result, _, root, app = install("consolidate")
    assert result.returncode != 0
    assert (root / "update-state").read_text().splitlines()[1] == "recovery-required"
    blocked, _, _, _ = install(operation="too-early")
    assert blocked.returncode == 75, "an unfinished recovery must still block"

    monkeypatch.setenv("BRAINBAR_UPDATE_ROOT", str(root))
    for version, step in (("1.0.0", "recovery-required"), ("2.0.0", "success")):
        (app / "Contents/Info.plist").write_bytes(plistlib.dumps({"CFBundleShortVersionString": version}))
        brainbar_activation.close_finished_recovery({"ok": True, "service_ready": True, "app": str(app)})
        assert (root / "update-state").read_text().splitlines()[1] == step
    result, _, _, _ = install(operation="next-update")
    assert result.returncode == 0, result.stderr
    assert (root / "update-state").read_text().splitlines()[:2] == ["next-update", "success"]


def test_hands_over_to_the_new_kegs_script_with_custody(install, tmp_path):
    keg = tmp_path / "Cellar/brainlayer/2.0.0/lib/brainlayer/launchd"
    newer = keg / "brainbar-update.sh"
    newer.write_text(SCRIPT.read_text().replace("\nshift\n", '\nshift\necho "new-script $*" >> "$TEST_LOG"\n', 1))
    newer.chmod(0o755)
    result, log, root, _ = install()
    assert result.returncode == 0, result.stderr
    assert "new-script --handoff 2.0.0 test-operation" in log
    formula_pid = log.split("formula-ppid ")[1].split()[0]
    assert log.split("signatures-ppid ")[1].split()[0] == formula_pid, "the handoff must exec in place"
    assert "custody-free" not in log, "custody must stay held across the handoff"
    assert log.count("upgrade --formula") == 1
    assert (root / "update-state").read_text().startswith("test-operation\nsuccess\n")
    assert not (root / "update.lock").exists()


def test_handoff_refuses_without_live_custody(install, tmp_path):
    _, _, root, _ = install("busy")
    result = subprocess.run(
        ["bash", str(SCRIPT), "--custody-held", "--handoff", "2.0.0", "test-operation"],
        env=dict(os.environ, BRAINBAR_UPDATE_ROOT=str(root), BRAINBAR_UPDATE_PATH="/usr/bin:/bin"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 75
    assert "waiting" in (root / "update-state").read_text()


@pytest.mark.skipif(sys.platform != "darwin", reason="the updater runs only on macOS")
def test_formula_waits_for_reparented_brainbar_child(install, tmp_path):
    """A child in a separate process group can outlive the stopped launcher."""
    _, _, _, app = install("busy", BRAINBAR_UPDATE_STOP_TIMEOUT="1")
    (tmp_path / "busy").unlink(missing_ok=True)
    executable = str(app / "Contents/MacOS/BrainBar")
    Path(executable).unlink()
    Path(executable).symlink_to(os.path.realpath(sys.executable))
    child_pid_path = tmp_path / "worker-pid"
    launcher = (
        "import os, pathlib, subprocess, sys, time;"
        "child = subprocess.Popen([os.path.realpath(sys.executable), '-c', 'import time; time.sleep(60)'],"
        " start_new_session=True);"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid));"
        "time.sleep(60)"
    )
    proc = subprocess.Popen([executable, "-c", launcher, str(child_pid_path)], start_new_session=True)
    child_pid = None
    try:
        deadline = time.monotonic() + 5
        while child_pid is None:
            if child_pid_path.exists() and (value := child_pid_path.read_text()):
                child_pid = int(value)
                break
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        _wait_for_command(proc, executable)
        result, log, root, _ = install()
        assert "upgrade --formula" not in log, "Homebrew started while BrainBar's child still ran"
        assert result.returncode != 0
        assert "BrainBar child is still running" in (root / "update-state").read_text()
        assert (app / "identity").read_text() == "old"
        os.kill(child_pid, 0)
    finally:
        if child_pid is not None:
            _kill(child_pid)
        if proc.poll() is None:
            _reap(proc)


@pytest.mark.skipif(sys.platform != "darwin", reason="updater contacts the macOS launchd supervisor")
@pytest.mark.parametrize("acknowledged", [False, True], ids=["protected-work", "drained"])
def test_supervisor_drain_must_be_acknowledged_before_formula(install, tmp_path, acknowledged):
    import json
    import socket
    import tempfile
    import threading

    (tmp_path / "loaded-com.brainlayer.daemon").touch()
    with tempfile.TemporaryDirectory(prefix="bb-drain-") as directory:
        path = str(Path(directory) / "s.sock")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(path)
            os.chmod(path, 0o600)
            server.listen(1)
            server.settimeout(8)
            seen = []

            def answer_drain():
                with server.accept()[0] as connection:
                    request = json.loads(connection.makefile("rb").readline())
                    seen.append(request)
                    if acknowledged:
                        with (tmp_path / "commands").open("a") as log:
                            log.write("drain-ack\n")
                        connection.sendall(b'{"components":{}}\n')
                    else:
                        connection.sendall(b'{"error":"interval work still running"}\n')

            worker = threading.Thread(target=answer_drain)
            worker.start()
            try:
                result, log, root, _ = install(BRAINLAYER_SUPERVISOR_SOCKET=path)
            finally:
                worker.join(10)
            assert seen and seen[0]["action"] == "drain-for-update" and seen[0]["owner"].isdigit()
            if acknowledged:
                assert result.returncode == 0, result.stderr
                assert log.index("drain-ack") < log.index("launchctl bootout") < log.index("upgrade --formula")
            else:
                assert result.returncode != 0 and "interval work still running" in result.stderr
                assert "upgrade --formula" not in log and "launchctl bootout" not in log
                assert (root / "update-state").read_text().splitlines()[1] == "failed"
