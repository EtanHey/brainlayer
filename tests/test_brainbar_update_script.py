"""BrainBar cask update and dedupe script contracts.

The update script implements the drift-proof contract ratified 2026-08-19
(collab/2026-08-19-drift-proof-mac-sync.md). Every external tool is stubbed here so
the tests exercise the real decision logic without touching Homebrew or /Applications.
"""

from __future__ import annotations

import json
import os
import plistlib
import shlex
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
UPDATE_SCRIPT = REPO_ROOT / "scripts" / "brainlayer-update-brainbar.sh"
DEDUPE_SCRIPT = REPO_ROOT / "scripts" / "brainlayer-dedupe-brainbar.sh"

CASK_REF = "etanhey/layers/brainbar"
CANONICAL_APP = "/Applications/BrainBar.app"
EXTRA_APP = "/fake-home/Applications/BrainBar directions/BrainBar.app"
BACKUP_APP = "/fake-home/Library/Application Support/BrainBar/Backups.noindex/BrainBar.backup-1.0.0-op.app"


def _ls_bundle(path: str, identifier: str = "com.brainlayer.brainbar") -> str:
    return f"bundle id: BrainBar.app (0x42)\npath: {path} (0xa1d0)\nidentifier: {identifier}\n---\n"


def _write_exec(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_app(path: Path, version: str) -> Path:
    contents = path / "Contents"
    contents.mkdir(parents=True, exist_ok=True)
    with (contents / "Info.plist").open("wb") as handle:
        plistlib.dump({"CFBundleShortVersionString": version}, handle)
    return path


class _Harness:
    """A fully stubbed world for one update-script run."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.home = tmp_path / "home"
        self.home.mkdir(parents=True, exist_ok=True)
        self.prefix = tmp_path / "brew-prefix"
        self.caskroom = self.prefix / "Caskroom" / "brainbar"
        self.quarantine = tmp_path / "quarantine"
        self.app_path = tmp_path / "Applications" / "BrainBar.app"
        self.brew_log = tmp_path / "brew.log"
        self.cli_log = tmp_path / "cli.log"
        self.git_log = tmp_path / "git.log"
        self.launchctl_log = tmp_path / "launchctl.log"
        self.sudo_log = tmp_path / "sudo.log"
        self.bin_dir = tmp_path / "bin"
        self.tap_dir = tmp_path / "tap"
        (self.tap_dir / ".git").mkdir(parents=True, exist_ok=True)

    def install_stubs(
        self,
        *,
        offered: str,
        registered: str | None,
        cask_ref: str = CASK_REF,
        formula: str | None = "0.1.0",
        listed_formula: str | None = None,
        formula_info: str | None = None,
        install_exit: int = 0,
        git_exit: int = 0,
    ) -> None:
        info = json.dumps({"casks": [{"version": offered}]})
        cask_name = cask_ref.rsplit("/", 1)[-1]
        listed_cmd = "printf '%s\\n' " + repr(f"brainbar {registered}") if registered else "true"
        formula_cmd = "printf '%s\\n' " + repr(f"brainlayer {formula}") if formula else "exit 1"
        formula_info = formula_info if formula_info is not None else json.dumps({"formulae": [{"linked_keg": formula}]})
        if listed_formula is not None:
            formula_cmd = "printf '%s\\n' " + repr(f"brainlayer {listed_formula}")
        _write_exec(
            self.bin_dir / "brew",
            f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> {self.brew_log!s}
case "$1 $2" in
  "--prefix ") printf '%s\\n' {self.prefix!s}; exit 0 ;;
  "--repository ") printf '%s\\n' {self.tmp_path!s}/brew-repo; exit 0 ;;
esac
case "$*" in
  "list --versions --cask {cask_name}") {listed_cmd}; exit 0 ;;
  "info --cask --json=v2 {cask_ref}") printf '%s\\n' {info!r}; exit 0 ;;
  "list --versions brainlayer") {formula_cmd}; exit 0 ;;
  "info --json=v2 brainlayer") printf '%s\\n' {formula_info!r}; exit 0 ;;
  "install --cask --force {cask_ref}") exit {install_exit} ;;
esac
exit 0
""",
        )
        if formula:
            _write_exec(
                self.bin_dir / "brainlayer",
                f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> {self.cli_log!s}
if [[ "$1" == "brainbar" ]]; then
  [[ "$2" != "verify-running" ]] || exit "${{BRAINLAYER_TEST_RUNNING_IDENTITY_EXIT:-0}}"
  exit 0
fi
printf 'brainlayer {formula}\\n'
""",
            )
        _write_exec(
            self.bin_dir / "git",
            f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> {self.git_log!s}
exit {git_exit}
""",
        )
        _write_exec(
            self.bin_dir / "launchctl",
            f"#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> {self.launchctl_log!s}\nexit 0\n",
        )
        _write_exec(
            self.bin_dir / "defaults",
            """#!/usr/bin/env bash
# usage: defaults read <plist> <key>
exec python3 - "$2" "$3" <<'PY'
import plistlib, sys
try:
    with open(sys.argv[1], "rb") as handle:
        value = plistlib.load(handle)[sys.argv[2]]
except Exception:
    raise SystemExit(1)
print(value)
PY
""",
        )
        _write_exec(
            self.bin_dir / "sudo",
            f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> {self.sudo_log!s}
exit 1
""",
        )
        _write_exec(self.bin_dir / "xattr", "#!/usr/bin/env bash\nexit 1\n")
        _write_exec(self.bin_dir / "codesign", "#!/usr/bin/env bash\nexit 0\n")
        _write_exec(
            self.bin_dir / "spctl",
            '#!/usr/bin/env bash\nprintf "%s: accepted\\nsource=Notarized Developer ID\\n" "${@: -1}"\n',
        )
        _write_exec(
            self.bin_dir / "mdfind",
            """#!/bin/bash
[ "$1" = "kMDItemCFBundleIdentifier == 'com.brainlayer.brainbar'" ] || exit 1
printf '%s\\n' "${TEST_SPOTLIGHT_PATHS-/Applications/BrainBar.app}"
""",
        )
        _write_exec(
            self.bin_dir / "lsregister",
            f'#!/bin/bash\n[ "$1" = -dump ] || exit 1\nprintf "%s\\n" "${{TEST_LS_DUMP-{_ls_bundle(CANONICAL_APP)}}}"\n',
        )

    def env(self, **extra: str) -> dict[str, str]:
        env = {
            **os.environ,
            "HOME": str(self.home),
            "PATH": f"{self.bin_dir}{os.pathsep}{os.environ['PATH']}",
            "BRAINLAYER_UPDATE_BREW_BIN": str(self.bin_dir / "brew"),
            "BRAINLAYER_UPDATE_GIT_BIN": str(self.bin_dir / "git"),
            "BRAINLAYER_UPDATE_LAUNCHCTL_BIN": str(self.bin_dir / "launchctl"),
            "BRAINLAYER_UPDATE_DEFAULTS_BIN": str(self.bin_dir / "defaults"),
            "BRAINLAYER_UPDATE_XATTR_BIN": str(self.bin_dir / "xattr"),
            "BRAINLAYER_UPDATE_CODESIGN_BIN": str(self.bin_dir / "codesign"),
            "BRAINLAYER_UPDATE_SPCTL_BIN": str(self.bin_dir / "spctl"),
            "BRAINLAYER_UPDATE_BRAINBAR_APP": str(self.app_path),
            "BRAINLAYER_UPDATE_TAP_DIR": str(self.tap_dir),
            "BRAINLAYER_UPDATE_QUARANTINE_DIR": str(self.quarantine),
            "BRAINLAYER_UPDATE_SOCKET_PATH": str(self.tmp_path / "brainbar.sock"),
            "BRAINLAYER_UPDATE_SKIP_VERIFY": "1",
            "BRAINBAR_MDFIND": str(self.bin_dir / "mdfind"),
            "BRAINBAR_LSREGISTER": str(self.bin_dir / "lsregister"),
        }
        env.update(extra)
        return env

    def run(self, *args: str, **extra_env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(UPDATE_SCRIPT), *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=self.env(**extra_env),
            timeout=30,
            check=False,
        )

    @property
    def brew_calls(self) -> str:
        return self.brew_log.read_text(encoding="utf-8") if self.brew_log.exists() else ""

    @property
    def git_calls(self) -> str:
        return self.git_log.read_text(encoding="utf-8") if self.git_log.exists() else ""

    @property
    def sudo_calls(self) -> str:
        return self.sudo_log.read_text(encoding="utf-8") if self.sudo_log.exists() else ""

    @property
    def launchctl_calls(self) -> str:
        return self.launchctl_log.read_text(encoding="utf-8") if self.launchctl_log.exists() else ""


# --- rule 1: detect drift before acting ---------------------------------------------------


def test_unmanaged_app_is_reported_as_drift(tmp_path: Path) -> None:
    """Today's VoiceBar disease: a real app brew has never heard of."""
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered=None)
    _make_app(h.app_path, "1.5.8")

    result = h.run("--dry-run")

    assert result.returncode == 0, result.stderr
    assert "drift:       unmanaged" in result.stdout
    assert "app version: 1.5.8" in result.stdout
    assert "registered:  <not registered with brew>" in result.stdout


def test_stale_ledger_is_reported_as_drift(tmp_path: Path) -> None:
    """Brew's ledger said 2.1.10 while /Applications held 2.2.5."""
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.2")
    _make_app(h.app_path, "1.5.8")

    result = h.run("--dry-run")

    assert result.returncode == 0, result.stderr
    assert "drift:       stale-ledger" in result.stdout


def test_in_sync_and_current_reports_no_drift(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.8")
    _make_app(h.app_path, "1.5.8")

    result = h.run("--dry-run")

    assert result.returncode == 0, result.stderr
    assert "drift:       none" in result.stdout


def test_missing_install_is_reported_as_missing(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered=None)

    result = h.run("--dry-run")

    assert result.returncode == 0, result.stderr
    assert "drift:       missing" in result.stdout


def test_unreadable_present_app_fails_closed_instead_of_guessing_drift(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.8")
    (h.app_path / "Contents").mkdir(parents=True)

    result = h.run("--dry-run")

    assert result.returncode != 0, result.stdout + result.stderr
    assert "Could not read CFBundleShortVersionString" in result.stderr


def test_revision_suffix_does_not_make_matching_bundle_look_stale(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8,42", registered="1.5.8,42")
    _make_app(h.app_path, "1.5.8")

    result = h.run("--dry-run")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "drift:       none" in result.stdout


def test_cask_ref_env_takes_precedence_over_deprecated_token(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    preferred_ref = "example/tap/preferred-brainbar"
    h.install_stubs(offered="1.5.8", registered="1.5.8", cask_ref=preferred_ref)
    _make_app(h.app_path, "1.5.8")

    result = h.run(
        "--dry-run",
        BRAINLAYER_UPDATE_BRAINBAR_CASK_REF=preferred_ref,
        BRAINLAYER_UPDATE_BRAINBAR_CASK_TOKEN="example/tap/deprecated-brainbar",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"cask:        {preferred_ref}" in result.stdout


def test_deprecated_cask_token_env_still_sets_qualified_ref(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    deprecated_ref = "example/tap/legacy-brainbar"
    h.install_stubs(offered="1.5.8", registered="1.5.8", cask_ref=deprecated_ref)
    _make_app(h.app_path, "1.5.8")

    result = h.run(
        "--dry-run",
        BRAINLAYER_UPDATE_BRAINBAR_CASK_TOKEN=deprecated_ref,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"cask:        {deprecated_ref}" in result.stdout


# --- damaged registration: clear the ledger and force-adopt ---


def test_drift_clears_stale_caskroom_then_force_adopts(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.2")
    _make_app(h.app_path, "1.5.8")
    (h.caskroom / "1.5.2").mkdir(parents=True)
    (h.caskroom / "1.5.2" / "marker").write_text("stale", encoding="utf-8")

    result = h.run()

    assert result.returncode == 0, result.stderr
    assert not h.caskroom.exists(), "stale Caskroom registration was not cleared"
    quarantined = list(h.quarantine.glob("*/brainbar/1.5.2/marker"))
    assert quarantined, "quarantine is not reversible — the old registration was destroyed"
    assert quarantined[0].read_text(encoding="utf-8") == "stale"
    assert f"install --cask --force {CASK_REF}" in h.brew_calls


def test_quarantine_destination_is_unique_when_timestamp_already_exists(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.2")
    _make_app(h.app_path, "1.5.8")
    (h.caskroom / "1.5.2").mkdir(parents=True)
    (h.caskroom / "1.5.2" / "new-marker").write_text("new", encoding="utf-8")
    existing = h.quarantine / "20260823T120000Z" / "brainbar"
    existing.mkdir(parents=True)
    (existing / "old-marker").write_text("old", encoding="utf-8")
    _write_exec(h.bin_dir / "date", "#!/usr/bin/env bash\nprintf '20260823T120000Z\\n'\n")

    result = h.run()

    assert result.returncode == 0, result.stdout + result.stderr
    quarantined = list(h.quarantine.glob("20260823T120000Z*/brainbar"))
    assert len(quarantined) == 2
    assert (existing / "old-marker").read_text(encoding="utf-8") == "old"
    assert any((path / "1.5.2" / "new-marker").exists() for path in quarantined)


def test_failed_adopt_keeps_running_services_alive(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.2", install_exit=42)
    _make_app(h.app_path, "1.5.8")
    (h.caskroom / "1.5.2").mkdir(parents=True)

    result = h.run()

    assert result.returncode == 42, result.stdout + result.stderr
    assert "bootout" not in h.launchctl_calls
    assert h.app_path.exists(), "failed adoption removed the still-runnable app"
    assert list(h.quarantine.glob("*/brainbar/1.5.2")), "stale receipt was not recoverable"


def test_damaged_registration_never_runs_brew_upgrade_or_reinstall(tmp_path: Path) -> None:
    """Only a consistent saved receipt is eligible to execute the old recipe."""
    for registered in (None, "1.5.2", "1.5.8"):
        h = _Harness(tmp_path / f"case-{registered}")
        h.install_stubs(offered="1.5.8", registered=registered)
        _make_app(h.app_path, "1.5.8")

        result = h.run()

        assert result.returncode == 0, result.stderr
        assert "upgrade" not in h.brew_calls, f"brew upgrade ran (registered={registered})"
        assert "reinstall" not in h.brew_calls, f"brew reinstall ran (registered={registered})"


def test_no_drift_is_a_no_op(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.8")
    _make_app(h.app_path, "1.5.8")

    result = h.run()

    assert result.returncode == 0, result.stderr
    assert "Already canonical at 1.5.8 — nothing to do." in result.stdout
    assert "install --cask" not in h.brew_calls


def test_missing_install_uses_force_adopt(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered=None)

    result = h.run()

    assert result.returncode == 0, result.stderr
    assert f"install --cask --force {CASK_REF}" in h.brew_calls


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.2")
    _make_app(h.app_path, "1.5.8")
    (h.caskroom / "1.5.2").mkdir(parents=True)

    result = h.run("--dry-run")

    assert result.returncode == 0, result.stderr
    assert h.caskroom.exists(), "dry run moved the Caskroom registration"
    assert not h.quarantine.exists()
    assert "Dry run complete. Nothing was changed." in result.stdout


# --- rule 3: never require sudo/TTY; stop BEFORE destroying anything -----------------------


def test_root_owned_path_stops_before_touching_anything(tmp_path: Path) -> None:
    """The guard must fire BEFORE the mv, not after — a half-destroyed install is worse."""
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.2")
    (h.caskroom / "1.5.2").mkdir(parents=True)

    # A genuinely root-owned path on both macOS and Linux — no stubbing of the
    # ownership probe, so this exercises the real `-O` check.
    root_owned = Path("/usr")
    assert root_owned.exists() and root_owned.stat().st_uid == 0, "precondition: /usr is root-owned"

    result = h.run(BRAINLAYER_UPDATE_BRAINBAR_APP=str(root_owned))

    assert result.returncode == 3, result.stdout + result.stderr
    assert "would shell out to sudo and abort without a TTY" in result.stderr
    assert "Nothing has been changed." in result.stderr
    assert str(root_owned) in result.stderr
    assert h.caskroom.exists(), "the guard fired AFTER destroying the registration"
    assert "install --cask" not in h.brew_calls


def test_ownership_guard_does_not_depend_on_bsd_or_gnu_stat() -> None:
    """`stat -f` means format on BSD and FILESYSTEM on GNU; the decision must not use it."""
    script = UPDATE_SCRIPT.read_text(encoding="utf-8")
    guard = script[script.index("assert_no_root_owned_paths()") : script.index("# --- drift detection")]
    decision = guard[: guard.index("owner=")]
    code = "\n".join(line for line in decision.splitlines() if not line.lstrip().startswith("#"))
    assert '[[ ! -O "$path" ]]' in code
    assert "stat" not in code, "the ownership DECISION still shells out to stat"


def test_script_never_invokes_sudo(tmp_path: Path) -> None:
    """Future tripwire: the updater itself must not call a logging `sudo` stub."""
    for label, registered, installed in (
        ("unmanaged", None, "1.5.8"),
        ("stale-ledger", "1.5.2", "1.5.8"),
        ("current", "1.5.8", "1.5.8"),
        ("missing", None, None),
    ):
        h = _Harness(tmp_path / f"sudo-{label}")
        h.install_stubs(offered="1.5.8", registered=registered)
        if installed:
            _make_app(h.app_path, installed)
        if registered:
            (h.caskroom / registered).mkdir(parents=True)

        result = h.run()

        assert result.returncode == 0, f"{label}: {result.stdout}{result.stderr}"
        assert h.sudo_calls == "", f"{label}: script shelled out to sudo: {h.sudo_calls}"


# --- rule 4: refresh the tap explicitly ----------------------------------------------------


def test_tap_is_pulled_explicitly_with_a_named_remote_and_branch(tmp_path: Path) -> None:
    """`brew update` does not refresh this tap, and it has no upstream branch."""
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.8")
    _make_app(h.app_path, "1.5.8")

    result = h.run()

    assert result.returncode == 0, result.stderr
    assert f"-C {h.tap_dir} pull --ff-only origin main" in h.git_calls


def test_skip_tap_update_flag_suppresses_the_pull(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.8")
    _make_app(h.app_path, "1.5.8")

    result = h.run("--skip-tap-update")

    assert result.returncode == 0, result.stderr
    assert h.git_calls == ""


def test_failed_tap_refresh_aborts_before_using_stale_metadata(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.2", git_exit=23)
    _make_app(h.app_path, "1.5.8")

    result = h.run()

    assert result.returncode != 0, result.stdout + result.stderr
    assert "Could not fast-forward" in result.stderr
    assert "aborting" in result.stderr
    assert "install --cask" not in h.brew_calls


# --- rule 5: absolute brew path ------------------------------------------------------------


def test_script_defaults_to_the_absolute_brew_path() -> None:
    script = UPDATE_SCRIPT.read_text(encoding="utf-8")
    assert 'BREW_BIN="${BRAINLAYER_UPDATE_BREW_BIN:-/opt/homebrew/bin/brew}"' in script


def test_missing_brew_fails_loudly(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered=None)

    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    result = h.run(
        BRAINLAYER_UPDATE_BREW_BIN=str(tmp_path / "nope" / "brew"),
        PATH=f"{empty_bin}{os.pathsep}/usr/bin{os.pathsep}/bin",
    )

    assert result.returncode == 127, result.stdout + result.stderr
    assert "Homebrew not found" in result.stderr


# --- rule 6: verify at the end, fail loudly ------------------------------------------------


def test_verify_only_fails_loudly_when_not_green(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.2")
    _make_app(h.app_path, "1.5.2")

    result = h.run("--verify-only", BRAINLAYER_UPDATE_SKIP_VERIFY="0")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "[FAIL] app version: 1.5.2 (expected 1.5.8)" in result.stdout
    assert "[FAIL] cask version: 1.5.2 (expected 1.5.8)" in result.stdout
    assert "BrainBar is NOT green" in result.stderr


def test_verify_reports_formula_absence_and_continues_remaining_checks(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.8", formula=None)
    _make_app(h.app_path, "1.5.8")

    result = h.run("--verify-only", BRAINLAYER_UPDATE_SKIP_VERIFY="0")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "[FAIL] brainlayer formula: <linked keg undetermined>" in result.stdout
    assert "[FAIL] socket:" in result.stdout, "verification stopped at the first failed probe"


@pytest.mark.parametrize(
    ("spotlight_extra", "ls_extra", "expected_extras"),
    [
        ("", "", ()),
        (EXTRA_APP, "", (EXTRA_APP,)),
        ("{home}/.Trash/BrainBar.app", "", ()),
        ("", _ls_bundle(BACKUP_APP), (BACKUP_APP,)),
        (EXTRA_APP, _ls_bundle(BACKUP_APP), (EXTRA_APP, BACKUP_APP)),
    ],
    ids=["one-app", "spotlight-extra", "trash", "ls-backup", "both-indexes"],
)
def test_verify_uses_linked_keg_and_checks_app_discovery(
    tmp_path: Path, spotlight_extra: str, ls_extra: str, expected_extras: tuple[str, ...]
) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(
        offered="1.5.79",
        registered="1.5.79",
        formula="1.5.79",
        listed_formula="1.5.69 1.5.67 1.5.79 1.5.70",
    )
    _make_app(h.app_path, "1.5.79")
    _write_exec(h.bin_dir / "pgrep", "#!/usr/bin/env bash\nexit 0\n")
    with tempfile.TemporaryDirectory(prefix="sock-", dir=REPO_ROOT / ".build.noindex") as directory:
        socket_path = Path(directory).relative_to(REPO_ROOT) / "brainbar.sock"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as endpoint:
            endpoint.bind(str(socket_path))
            result = h.run(
                "--verify-only",
                BRAINLAYER_UPDATE_SKIP_VERIFY="0",
                BRAINLAYER_UPDATE_SOCKET_PATH=str(socket_path),
                TEST_SPOTLIGHT_PATHS=f"{CANONICAL_APP}\n{spotlight_extra.format(home=h.home)}",
                TEST_LS_DUMP=_ls_bundle(CANONICAL_APP) + _ls_bundle(EXTRA_APP, "com.example.brainbar") + ls_extra,
            )
    assert result.returncode == bool(expected_extras), result.stdout + result.stderr
    for path in expected_extras:
        assert path in result.stderr
    assert ("PASS: exactly one BrainBar" in result.stdout) == (not expected_extras)
    assert "(expected 1.5.79)" in result.stdout


def test_one_app_gate_ignores_trash_in_both_indexes(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.79", registered="1.5.79")
    trash = [str(h.home / ".Trash/BrainBar.app"), "/Volumes/External Drive/.Trashes/501/BrainBar.app"]
    result = subprocess.run(
        ["bash", str(UPDATE_SCRIPT.with_name("brainbar-one-app-check.sh"))],
        env=h.env(
            TEST_SPOTLIGHT_PATHS="\n".join([CANONICAL_APP, *trash]),
            TEST_LS_DUMP="".join(_ls_bundle(path) for path in [CANONICAL_APP, *trash]),
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "PASS: exactly one BrainBar" in result.stdout


@pytest.mark.parametrize("visible_on", [3, 10], ids=["catches-up", "times-out"])
def test_one_app_gate_retries_spotlight_for_resident(tmp_path: Path, visible_on: int) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.79", registered="1.5.79")
    count = tmp_path / "mdfind-count"
    count.write_text("0")
    _write_exec(h.bin_dir / "sleep", "#!/bin/bash\nexit 0\n")
    _write_exec(
        h.bin_dir / "mdfind",
        f"""#!/bin/bash
n=$(( $(cat {shlex.quote(str(count))}) + 1 ))
echo "$n" > {shlex.quote(str(count))}
if [ "$n" -ge {visible_on} ]; then echo {CANONICAL_APP}; fi
""",
    )
    result = subprocess.run(
        ["bash", str(UPDATE_SCRIPT.with_name("brainbar-one-app-check.sh"))],
        env=h.env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert int(count.read_text()) == min(visible_on, 5)
    assert "Spotlight: resident BrainBar is not indexed yet" in result.stderr
    assert result.returncode == int(visible_on > 5), result.stderr


def test_verify_strips_linked_keg_revision_suffix(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(
        offered="1.5.79",
        registered="1.5.79",
        formula="1.5.79",
        formula_info=json.dumps({"formulae": [{"linked_keg": "1.5.79_1"}]}),
    )
    _make_app(h.app_path, "1.5.79")
    _write_exec(h.bin_dir / "pgrep", "#!/usr/bin/env bash\nexit 0\n")
    with tempfile.TemporaryDirectory(prefix="sock-", dir=REPO_ROOT / ".build.noindex") as directory:
        socket_path = Path(directory).relative_to(REPO_ROOT) / "brainbar.sock"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as endpoint:
            endpoint.bind(str(socket_path))
            result = h.run(
                "--verify-only",
                BRAINLAYER_UPDATE_SKIP_VERIFY="0",
                BRAINLAYER_UPDATE_SOCKET_PATH=str(socket_path),
            )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "(expected 1.5.79)" in result.stdout


@pytest.mark.parametrize(
    "formula_info",
    ['{"formulae": [{"linked_keg": null}]}', '{"formulae": [{}]}', "invalid json"],
)
def test_verify_fails_closed_when_linked_keg_is_undetermined(tmp_path: Path, formula_info: str) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.79", registered="1.5.79", formula="1.5.79", formula_info=formula_info)
    _make_app(h.app_path, "1.5.79")
    result = h.run("--verify-only", BRAINLAYER_UPDATE_SKIP_VERIFY="0")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "[FAIL] brainlayer formula: <linked keg undetermined>" in result.stdout
    assert "[FAIL] canonical brainlayer CLI:" in result.stdout


def test_verify_rejects_a_non_homebrew_brainlayer_shadow_on_path(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.8", formula="1.5.8")
    _make_app(h.app_path, "1.5.8")
    shadow_dir = tmp_path / "pip-shadow"
    shadow_cli = _write_exec(
        shadow_dir / "brainlayer",
        "#!/usr/bin/env bash\nprintf 'brainlayer 1.5.7\\n'\n",
    )

    result = h.run(
        "--verify-only",
        BRAINLAYER_UPDATE_SKIP_VERIFY="0",
        PATH=f"{shadow_dir}{os.pathsep}{h.bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert f"[FAIL] brainlayer PATH: {shadow_cli} shadows {h.bin_dir / 'brainlayer'}" in result.stdout


def test_verify_warns_but_passes_non_login_path_without_homebrew_cli(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered="1.5.8", formula="1.5.8")
    _make_app(h.app_path, "1.5.8")
    non_login_bin = tmp_path / "non-login-bin"
    _write_exec(non_login_bin / "pgrep", "#!/usr/bin/env bash\nexit 0\n")

    with tempfile.TemporaryDirectory(prefix="sock-", dir=REPO_ROOT / ".build.noindex") as socket_dir:
        # A relative address avoids AF_UNIX's short path limit without using /tmp.
        socket_path = Path(socket_dir).relative_to(REPO_ROOT) / "brainbar.sock"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as brainbar_socket:
            brainbar_socket.bind(str(socket_path))
            result = h.run(
                "--verify-only",
                BRAINLAYER_UPDATE_SKIP_VERIFY="0",
                BRAINLAYER_UPDATE_SOCKET_PATH=str(socket_path),
                PATH=f"{non_login_bin}{os.pathsep}/usr/bin{os.pathsep}/bin",
            )

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"[WARN] brainlayer PATH: <not on PATH>; add {h.bin_dir} to PATH" in result.stdout


def test_verify_checks_every_contracted_signal() -> None:
    script = UPDATE_SCRIPT.read_text(encoding="utf-8")
    for signal in (
        '"app version"',
        '"cask version"',
        '"brainlayer formula"',
        '"canonical brainlayer CLI"',
        '"brainlayer PATH"',
        '"BrainBar process"',
        '"launchd $label"',
        '"socket"',
        '"BrainBar discovery"',
    ):
        assert signal in script, f"verification does not cover {signal}"


# --- documentation contract -----------------------------------------------------------------


def test_update_brainbar_documents_recovery_no_sudo_path() -> None:
    script = UPDATE_SCRIPT.read_text(encoding="utf-8")

    assert "recovery-no-sudo" in script
    assert "Contents/Resources/LaunchAgents" in script
    assert "com.brainlayer.brainbar-daemon" in script
    assert "com.brainlayer.brainbar" in script


def test_update_brainbar_help_renders_recovery_templates_and_stops_on_missing_prerequisites(tmp_path: Path) -> None:
    result = subprocess.run(
        ["/bin/bash", str(UPDATE_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        timeout=10,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    recovery = result.stdout.split("recovery-no-sudo:", 1)[1]
    assert 'test -x "$venv/bin/python" && test -x "$venv/bin/brainlayer" || exit' in recovery
    assert 'test -f "$app/Contents/Resources/install-services.py" || exit' in recovery
    command = next(
        (line.strip() for line in recovery.splitlines() if line.strip().startswith('"$venv/bin/python" -I ')), None
    )
    assert command is not None, "Recovery output is missing the isolated Python installer command"
    assert shlex.split(command) == [
        "$venv/bin/python",
        "-I",
        "$app/Contents/Resources/install-services.py",
        "--app",
        "$app",
        "--python",
        "$venv/bin/python",
        "--cli",
        "$venv/bin/brainlayer",
        "--socket",
        "$socket",
        "--db",
        "$db",
        "--install",
        "||",
        "exit",
    ]
    assert "existing approved current-account" in recovery
    assert "do not substitute a PATH Python or create a new setup" in recovery
    assert 'cp "$agents/' not in recovery
    assert "__HOME__" not in recovery
    resolver = 'db="$("$venv/bin/python" -I -c \'from brainlayer.paths import resolve_db_path; print(resolve_db_path())\')" || exit'
    database_guard = 'test "$db" = "$approved_db" && test -f "$db" || exit'
    assert resolver in recovery
    assert database_guard in recovery
    assert recovery.index('test -x "$venv/bin/python"') < recovery.index(resolver)
    assert recovery.index('test -f "$app/Contents/Resources/install-services.py"') < recovery.index(resolver)
    assert recovery.index(resolver) < recovery.index(database_guard) < recovery.index(command)
    assert recovery.index(command) < recovery.index("launchctl bootstrap")
    assert "assumes this shell already has the approved account's configured environment" in recovery
    activation = [line.strip() for line in recovery.splitlines() if line.strip().startswith("launchctl ")]
    assert activation == [
        'launchctl bootstrap "$domain" "$HOME/Library/LaunchAgents/com.brainlayer.brainbar-daemon.plist"',
        'launchctl bootstrap "$domain" "$HOME/Library/LaunchAgents/com.brainlayer.brainbar.plist"',
        'launchctl kickstart -k "$domain/com.brainlayer.brainbar-daemon"',
        'launchctl kickstart -k "$domain/com.brainlayer.brainbar"',
    ]


def test_dedupe_brainbar_dry_run_makes_no_filesystem_changes(tmp_path: Path) -> None:
    home = tmp_path / "home"
    canonical_app = tmp_path / "Applications" / "BrainBar.app"
    stray_app = home / "Applications" / "BrainBar.app"
    wrong_bundle_app = tmp_path / "wrong-bundle" / "BrainBar.app"
    (canonical_app / "Contents").mkdir(parents=True)
    (stray_app / "Contents").mkdir(parents=True)
    (wrong_bundle_app / "Contents").mkdir(parents=True)
    (canonical_app / "Contents" / "marker").write_text("canonical", encoding="utf-8")
    (stray_app / "Contents" / "marker").write_text("stray", encoding="utf-8")
    (wrong_bundle_app / "Contents" / "marker").write_text("wrong", encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("spctl", "xcrun"):
        path = bin_dir / tool
        path.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
    defaults = bin_dir / "defaults"
    defaults.write_text(
        """#!/usr/bin/env bash
case "$2" in
  *wrong-bundle*) printf 'com.example.not-brainbar\n' ;;
  *) printf 'com.brainlayer.brainbar\n' ;;
esac
""",
        encoding="utf-8",
    )
    defaults.chmod(0o755)

    result = subprocess.run(
        ["bash", str(DEDUPE_SCRIPT), "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "HOME": str(home),
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "BRAINLAYER_DEDUPE_BRAINBAR_CANONICAL_APP": str(canonical_app),
            "BRAINLAYER_DEDUPE_BRAINBAR_SEARCH_ROOTS": str(tmp_path),
        },
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "DRY-RUN complete. Re-run with --apply to execute. Nothing was changed." in result.stdout
    assert (canonical_app / "Contents" / "marker").read_text(encoding="utf-8") == "canonical"
    assert (stray_app / "Contents" / "marker").read_text(encoding="utf-8") == "stray"
    assert str(wrong_bundle_app) not in result.stdout
    assert not (home / ".brainlayer" / "brainbar-dedupe-backup").exists()


def test_dedupe_brainbar_rejects_wrong_canonical_bundle_id(tmp_path: Path) -> None:
    home = tmp_path / "home"
    canonical_app = tmp_path / "Applications" / "BrainBar.app"
    (canonical_app / "Contents").mkdir(parents=True)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("spctl", "xcrun"):
        path = bin_dir / tool
        path.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
    defaults = bin_dir / "defaults"
    defaults.write_text("#!/usr/bin/env bash\nprintf 'com.example.not-brainbar\\n'\n", encoding="utf-8")
    defaults.chmod(0o755)

    result = subprocess.run(
        ["bash", str(DEDUPE_SCRIPT), "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "HOME": str(home),
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "BRAINLAYER_DEDUPE_BRAINBAR_CANONICAL_APP": str(canonical_app),
            "BRAINLAYER_DEDUPE_BRAINBAR_SEARCH_ROOTS": str(tmp_path),
        },
        timeout=30,
        check=False,
    )

    assert result.returncode == 1
    assert "Expected bundle id: com.brainlayer.brainbar; found: com.example.not-brainbar" in result.stdout


def test_dedupe_brainbar_script_is_dry_run_safe_and_preserves_canonical_app() -> None:
    script = DEDUPE_SCRIPT.read_text(encoding="utf-8")

    assert "SAFE BY DEFAULT" in script
    assert "--apply" in script
    assert "/Applications/BrainBar.app" in script
    assert "xcrun stapler validate" in script
    assert "BACKUP_DIR=" in script
    assert "keep canonical user LaunchAgent" in script
    assert 'rm -rf "$CANONICAL_APP"' not in script
    assert 'run mv "$bundle" "$DEST_BACKUP/bundles/$(echo "$bundle" | tr \'/ \' \'__\')" || true' not in script
    assert 'run mv "$file" "$DEST_BACKUP/LaunchAgents/" || true' not in script


def test_update_activates_after_install_and_requires_running_identity(tmp_path):
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered=None)
    result = h.run()
    assert result.returncode == 0, result.stdout + result.stderr
    calls = h.cli_log.read_text()
    assert "brainbar activate --verify" in calls
    assert f"brainbar verify-running --app {h.app_path}" in calls


def test_running_identity_failure_cannot_be_stale_green(tmp_path):
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.8", registered=None)
    result = h.run(BRAINLAYER_TEST_RUNNING_IDENTITY_EXIT="1")
    assert result.returncode != 0
    assert "green at" not in result.stdout


# --- upgrade path and Gatekeeper approval inheritance ---


def _approval_harness(tmp_path: Path, *, intact: bool = False) -> _Harness:
    h = _Harness(tmp_path)
    h.install_stubs(offered="1.5.79", registered="1.5.78" if intact else "1.5.70")
    _make_app(h.app_path, "1.5.78")
    if intact:
        staged = h.caskroom / "1.5.78"
        staged.mkdir(parents=True)
        (staged / "BrainBar.app").symlink_to(h.app_path, target_is_directory=True)
        receipt = h.caskroom / ".metadata/1.5.78/20261028070000.000/Casks/brainbar.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(
            json.dumps({"token": "brainbar", "version": "1.5.78", "artifacts": [{"app": ["BrainBar.app"]}]})
        )
    events = tmp_path / "events"
    installed = tmp_path / "installed"
    brew = h.bin_dir / "brew"
    brew.write_text(
        brew.read_text().replace(
            f'  "install --cask --force {CASK_REF}") exit 0 ;;',
            f'  "install --cask --force {CASK_REF}"|"upgrade --cask {CASK_REF}") '
            f'touch {installed}; echo install >> {events}; exit "${{BREW_UPDATE_EXIT:-0}}" ;;',
        )
    )
    cli = h.bin_dir / "brainlayer"
    cli.write_text(
        cli.read_text()
        .replace('if [[ "$1"', f'echo "$*" >> {events}\nif [[ "$1"', 1)
        .replace("  exit 0", '  exit "${ACTIVATE_EXIT:-0}"')
    )
    _write_exec(
        h.bin_dir / "xattr",
        f"""#!/usr/bin/env bash
value="${{OLD_QUARANTINE-01c1;old;Homebrew Cask;old-uuid}}"
[[ ! -e {installed} ]] || value="${{NEW_QUARANTINE-0181;new;Homebrew Cask;new-uuid}}"
case "$1" in
  -w) value="$3"; printf '%s' "$value" > {tmp_path / "written-quarantine"}
      shift 3
      for path in "$@"; do printf '%s\\0%s\\0' "$value" "$path" >> {tmp_path / "quarantine-writes"}; done
      echo approval >> {events}; exit "${{XATTR_WRITE_EXIT:-0}}" ;;
  -p) [[ -n "$value" ]] || exit 1; printf '%s\\n' "$value" ;;
  *) [[ "${{XATTR_READ_EXIT:-0}}" = 0 ]] || exit 1
     [[ -z "$value" ]] || echo com.apple.quarantine
     [[ -z "${{MORE_LINES:-}}" ]] || printf '%s\\n' "$MORE_LINES" ;;
esac
""",
    )
    _write_exec(
        h.bin_dir / "codesign",
        f"""#!/usr/bin/env bash
if [[ "$1" = --verify ]]; then
  echo "codesign $*" >> {events}
  exit "${{CODESIGN_VERIFY_EXIT:-0}}"
fi
team=PPN23G925Y
identifier=com.brainlayer.brainbar
if [[ -e {installed} ]]; then
  team="${{NEW_TEAM-PPN23G925Y}}"
  identifier="${{NEW_IDENTIFIER-com.brainlayer.brainbar}}"
fi
printf 'TeamIdentifier=%s\\nIdentifier=%s\\n' "$team" "$identifier" >&2
""",
    )
    _write_exec(
        h.bin_dir / "spctl",
        f"""#!/usr/bin/env bash
echo "spctl $*" >> {events}
printf '%s: %s\\nsource=%s\\n' "$BRAINLAYER_UPDATE_BRAINBAR_APP" "${{ASSESSMENT:-accepted}}" "${{ASSESSMENT_SOURCE:-Notarized Developer ID}}" >&2
[[ -z "${{MORE_LINES:-}}" ]] || printf '%s\\n' "$MORE_LINES" >&2
exit "${{SPCTL_EXIT:-0}}"
""",
    )
    return h


@pytest.mark.parametrize("old", ["01c1;old;Homebrew Cask;old-uuid", ""])
def test_approved_app_carries_only_approval_bit_before_activation(tmp_path: Path, old: str) -> None:
    h = _approval_harness(tmp_path)
    result = h.run(OLD_QUARANTINE=old, NEW_QUARANTINE="0181;new;Homebrew Cask;new-uuid")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "written-quarantine").read_text() == "01c1;new;Homebrew Cask;new-uuid"
    events = (tmp_path / "events").read_text()
    assert "codesign --verify --deep --strict" in events
    assert "spctl -a" in events
    assert (
        events.index("install")
        < events.index("codesign")
        < events.index("approval")
        < events.index("brainbar activate")
    )


@pytest.mark.parametrize(
    "extra, reason",
    [
        ({"OLD_QUARANTINE": "0181;old;Homebrew Cask;old-uuid"}, "not user-approved"),
        ({"OLD_QUARANTINE": "invalid;old"}, "not user-approved"),
        ({"XATTR_READ_EXIT": "1"}, "not user-approved"),
        ({"NEW_TEAM": "OTHERTEAM"}, "identity"),
        ({"NEW_IDENTIFIER": "com.example.other"}, "identity"),
        ({"NEW_TEAM": "not set"}, "identity"),
        ({"CODESIGN_VERIFY_EXIT": "1"}, "verification"),
        ({"SPCTL_EXIT": "1"}, "verification"),
        ({"ASSESSMENT_SOURCE": "Developer ID"}, "Notarized Developer ID"),
        ({"ASSESSMENT": "rejected"}, "accepted"),
        ({"NEW_QUARANTINE": "malformed"}, "quarantine"),
    ],
)
def test_approval_is_not_granted_without_every_gate(tmp_path: Path, extra: dict[str, str], reason: str) -> None:
    h = _approval_harness(tmp_path)
    result = h.run(**extra)
    assert not (tmp_path / "written-quarantine").exists(), result.stdout + result.stderr
    assert reason in result.stderr
    if any(key in extra for key in ("CODESIGN_VERIFY_EXIT", "SPCTL_EXIT", "ASSESSMENT_SOURCE", "ASSESSMENT")):
        assert result.returncode == 6
        assert "brainbar activate" not in (tmp_path / "events").read_text()
    else:
        assert "first launch will prompt" in result.stderr
        assert "approved by a human" in result.stderr


def test_caller_shell_settings_never_loosen_the_notarization_check(tmp_path: Path) -> None:
    h = _approval_harness(tmp_path)
    settings = tmp_path / "bash-env"
    settings.write_text("shopt -s nocasematch\n")
    result = h.run(BASH_ENV=str(settings), ASSESSMENT_SOURCE="notarized developer id")
    assert result.returncode == 6, result.stdout + result.stderr
    assert "did not report accepted as Notarized Developer ID" in result.stderr
    assert not (tmp_path / "written-quarantine").exists()


def test_long_system_output_never_hides_a_line_that_is_there(tmp_path: Path) -> None:
    """A search that stops at its first hit closes the pipe; under pipefail that read as "not found"."""
    h = _approval_harness(tmp_path)
    result = h.run(OLD_QUARANTINE="0181;old;Homebrew Cask;old-uuid", MORE_LINES="x" * 79 + ("\n" + "x" * 79) * 1000)
    assert result.returncode == 0, result.stderr[-600:]
    assert "not user-approved" in result.stderr
    assert "no quarantine" not in result.stdout
    assert not (tmp_path / "written-quarantine").exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_intact_registration_uses_homebrew_upgrade(tmp_path: Path, dry_run: bool) -> None:
    h = _approval_harness(tmp_path, intact=True)
    result = h.run(*(["--dry-run"] if dry_run else []))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"upgrade --cask {CASK_REF}" in result.stdout
    assert "install --cask --force" not in result.stdout
    assert not h.quarantine.exists()
    assert not (tmp_path / "written-quarantine").exists(), "Homebrew owns inheritance on upgrade"
    if dry_run:
        assert "approval" in result.stdout and "Homebrew" in result.stdout
        assert "upgrade --cask" not in h.brew_calls
    else:
        assert f"upgrade --cask {CASK_REF}" in h.brew_calls


@pytest.mark.parametrize("approved", [False, True])
def test_recovery_dry_run_reports_conditional_approval(tmp_path: Path, approved: bool) -> None:
    h = _approval_harness(tmp_path)
    result = h.run("--dry-run", OLD_QUARANTINE="01c1;x;y;z" if approved else "0181;x;y;z")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "install --cask --force" in result.stdout
    assert "approval" in result.stdout
    assert ("after signature, notarization and identity checks" if approved else "will not be carried") in result.stdout
    assert not (tmp_path / "installed").exists()
    assert not (tmp_path / "written-quarantine").exists()


@pytest.mark.parametrize("damage", ["receipt", "link", "unsafe-recipe"])
def test_corrupt_registration_falls_back_to_adoption(tmp_path: Path, damage: str) -> None:
    h = _approval_harness(tmp_path, intact=True)
    if damage == "link":
        (h.caskroom / "1.5.78/BrainBar.app").unlink()
    else:
        receipt = next(h.caskroom.glob(".metadata/*/*/Casks/*.json"), None)
        assert receipt is not None, "Fixture is missing its Homebrew cask receipt"
        receipt.write_text(
            "not json"
            if damage == "receipt"
            else json.dumps(
                {
                    "token": "brainbar",
                    "version": "1.5.78",
                    "artifacts": [
                        {"app": ["BrainBar.app"]},
                        {"uninstall": [{"delete": ["/Applications/BrainBar.app"]}]},
                    ],
                }
            )
        )
    result = h.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"install --cask --force {CASK_REF}" in h.brew_calls
    assert "upgrade --cask" not in h.brew_calls
    assert h.quarantine.exists()


def test_current_homebrew_minimal_receipt_uses_upgrade(tmp_path: Path) -> None:
    h = _approval_harness(tmp_path, intact=True)
    receipt = next(h.caskroom.glob(".metadata/*/*/Casks/*.json"), None)
    assert receipt is not None, "Fixture is missing its Homebrew cask receipt"
    receipt.write_text(json.dumps({"url_specs": {"only_path": "brainbar.zip"}}))
    (h.caskroom / ".metadata/INSTALL_RECEIPT.json").write_text(
        json.dumps(
            {
                "source": {"version": "1.5.78", "tap": "etanhey/layers"},
                "uninstall_flight_blocks": False,
                "uninstall_artifacts": [{"app": ["BrainBar.app"]}],
            }
        )
    )
    result = h.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"upgrade --cask {CASK_REF}" in h.brew_calls
    assert not h.quarantine.exists()


def test_failed_upgrade_does_not_retry_as_fresh_install(tmp_path: Path) -> None:
    h = _approval_harness(tmp_path, intact=True)
    result = h.run(BREW_UPDATE_EXIT="42")
    assert result.returncode == 42, result.stdout + result.stderr
    assert "install --cask" not in h.brew_calls
    assert not h.quarantine.exists()
    assert "brainbar activate --verify" in (tmp_path / "events").read_text()


def test_approval_reaches_all_non_symlink_bundle_paths(tmp_path: Path) -> None:
    h = _approval_harness(tmp_path)
    nested = h.app_path / "Contents/MacOS/BrainBar Daemon"
    _write_exec(nested, "#!/bin/sh\nexit 0\n")
    (h.app_path / "Contents/.hidden resource").write_text("resource")
    outside = tmp_path / "outside executable"
    outside.write_text("untouched")
    (h.app_path / "Contents/helper link").symlink_to(outside)
    (h.app_path / "Contents/directory link").symlink_to(h.app_path / "Contents/MacOS", target_is_directory=True)
    expected = {h.app_path, *(p for p in h.app_path.rglob("*") if not p.is_symlink())}

    result = h.run(NEW_QUARANTINE="a981;new timestamp;Homebrew Cask;new-uuid")

    assert result.returncode == 0, result.stdout + result.stderr
    fields = (tmp_path / "quarantine-writes").read_bytes().split(b"\0")[:-1]
    writes = [(value.decode(), Path(path.decode())) for value, path in zip(fields[::2], fields[1::2])]
    assert {path for _, path in writes} == expected
    assert len(writes) == len(expected)
    assert all(value == "a9c1;new timestamp;Homebrew Cask;new-uuid" for value, _ in writes)
    assert outside.read_text() == "untouched"


@pytest.mark.parametrize("activation_exit", [0, 17])
def test_failed_upgrade_reports_brew_and_best_effort_activation(tmp_path: Path, activation_exit: int) -> None:
    h = _approval_harness(tmp_path, intact=True)
    result = h.run(BREW_UPDATE_EXIT="42", ACTIVATE_EXIT=str(activation_exit))
    assert result.returncode == 42, result.stdout + result.stderr
    assert "Homebrew upgrade failed (exit 42)" in result.stderr
    assert f"Recovery activation exit: {activation_exit}" in result.stdout + result.stderr
    events = (tmp_path / "events").read_text()
    assert events.count("brainbar activate --verify") == 1
    assert "brainbar verify-running" not in events
    assert "install --cask" not in h.brew_calls


@pytest.mark.parametrize("path", ["unapproved", "identity-change", "missing", "upgrade", "current"])
@pytest.mark.parametrize(
    "failure", [{"CODESIGN_VERIFY_EXIT": "1"}, {"SPCTL_EXIT": "1"}, {"ASSESSMENT_SOURCE": "Developer ID"}]
)
def test_every_activation_path_requires_valid_new_signature_and_notarization(
    tmp_path: Path, path: str, failure: dict[str, str]
) -> None:
    h = _approval_harness(tmp_path, intact=path == "upgrade")
    extra = {}
    if path == "unapproved":
        extra["OLD_QUARANTINE"] = "0181;old;Homebrew Cask;old-uuid"
    elif path == "identity-change":
        extra["NEW_TEAM"] = "OTHERTEAM"
    elif path == "missing":
        (h.app_path / "Contents/Info.plist").unlink()
        (h.app_path / "Contents").rmdir()
        h.app_path.rmdir()
    elif path == "current":
        _make_app(h.app_path, "1.5.79")
        brew = h.bin_dir / "brew"
        brew.write_text(brew.read_text().replace("brainbar 1.5.70", "brainbar 1.5.79"))
    result = h.run(**extra, **failure)
    assert result.returncode == 6, result.stdout + result.stderr
    assert "brainbar activate" not in (tmp_path / "events").read_text()
    assert not (tmp_path / "written-quarantine").exists()


@pytest.mark.parametrize("intact", [False, True])
def test_unapproved_update_checks_security_before_activation(tmp_path: Path, intact: bool) -> None:
    h = _approval_harness(tmp_path, intact=intact)
    result = h.run(OLD_QUARANTINE="0181;old;Homebrew Cask;old-uuid")
    assert result.returncode == 0, result.stdout + result.stderr
    events = (tmp_path / "events").read_text()
    assert events.index("install") < events.index("codesign --verify --deep --strict")
    assert events.index("codesign --verify") < events.index("spctl -a") < events.index("brainbar activate")
    assert not (tmp_path / "written-quarantine").exists()


@pytest.mark.parametrize("old", ["01c1;old;Homebrew Cask;old-uuid", "0181;old;Homebrew Cask;old-uuid"])
def test_unquarantined_new_app_does_not_warn_about_a_prompt(tmp_path: Path, old: str) -> None:
    h = _approval_harness(tmp_path)
    result = h.run(OLD_QUARANTINE=old, NEW_QUARANTINE="")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "first launch will prompt" not in result.stderr
    assert "no quarantine" in result.stdout
    assert not (tmp_path / "written-quarantine").exists()


def test_receipt_reader_is_isolated_from_python_import_injection(tmp_path: Path) -> None:
    h = _approval_harness(tmp_path, intact=True)
    poison = tmp_path / "poison"
    poison.mkdir()
    (poison / "json.py").write_text('raise RuntimeError("injected json module")\n')
    python_log = tmp_path / "python-args"
    _write_exec(
        h.bin_dir / "python3",
        f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> {shlex.quote(str(python_log))}
if [[ "$1" = - || "$1" = -I ]]; then
    export PYTHONPATH={shlex.quote(str(poison))}
fi
exec {shlex.quote(sys.executable)} "$@"
""",
    )
    result = h.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"upgrade --cask {CASK_REF}" in h.brew_calls
    assert any(line.startswith("-I - ") for line in python_log.read_text().splitlines())


@pytest.mark.parametrize("failure", [{"CODESIGN_VERIFY_EXIT": "1"}, {"SPCTL_EXIT": "1"}])
def test_failed_upgrade_recovery_does_not_activate_an_invalid_app(tmp_path: Path, failure: dict[str, str]) -> None:
    h = _approval_harness(tmp_path, intact=True)
    result = h.run(BREW_UPDATE_EXIT="42", **failure)
    assert result.returncode == 42, result.stdout + result.stderr
    assert "Homebrew upgrade failed (exit 42)" in result.stderr
    assert "Recovery activation skipped" in result.stderr
    assert "brainbar activate" not in (tmp_path / "events").read_text()


def test_nested_approval_write_failure_warns_without_stripping_quarantine(tmp_path: Path) -> None:
    h = _approval_harness(tmp_path)
    _write_exec(h.app_path / "Contents/MacOS/BrainBarDaemon", "#!/bin/sh\nexit 0\n")
    result = h.run(XATTR_WRITE_EXIT="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "could not write the quarantine approval flag" in result.stderr
    assert "first launch will prompt" in result.stderr
    assert "brainbar activate --verify" in (tmp_path / "events").read_text()
    assert (tmp_path / "written-quarantine").read_text() == "01c1;new;Homebrew Cask;new-uuid"
