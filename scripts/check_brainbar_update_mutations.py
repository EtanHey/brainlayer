"""Replay the reviewed updater faults against isolated copies of the installer."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    scratch = args.scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    source = (root / "scripts/brainbar-update.sh").read_text()
    signature = 'bash "$(dirname "$INSTALL")/release-verify-signatures.sh" "$K"\n'
    restore_start = source.index('    if [ -n "$BACKUP" ]')
    restore_end = source.index('    if [ "$MUTATED" = 0 ]; then', restore_start)
    guard_start = source.index('if [ -f "$ROOT/update-state" ]; then')
    guard_end = source.index("state preflight\n", guard_start)
    mutations = [
        (
            "second-preflight",
            source.replace("  pin\n  preflight\n  OLD_KEG_ID", "  pin\n  OLD_KEG_ID"),
            "test_second_preflight_catches_work_started_during_update",
        ),
        (
            "no-unchanged-keg-recovery",
            source.replace(" && ! verify_unchanged_keg; then", "; then"),
            "test_unchanged_verified_keg_reactivates_after_brew_failure",
        ),
        (
            "late-signature",
            source.replace(signature, "").replace("STEP=activate\n", signature + "STEP=activate\n"),
            "test_failure_before_cask_preserves_old_app[signatures]",
        ),
        (
            "ignored-consolidation",
            source.replace('bash "$INSTALL" consolidate\n', 'bash "$INSTALL" consolidate || true\n'),
            "test_failure_before_cask_preserves_old_app[consolidate]",
        ),
        (
            "no-restore",
            source[:restore_start] + source[restore_end:],
            "test_swap_failure_restores_and_verifies_old_app[activate]",
        ),
        ("no-unsettled-guard", source[:guard_start] + source[guard_end:], "test_unsettled_attempt_refuses_retry"),
        (
            "noop-cask",
            source.replace("brew reinstall --cask", "brew upgrade --cask"),
            "test_retry_after_restoration_reinstalls_recorded_cask",
        ),
        (
            "no-stop",
            source.replace("  quiesce_keg_launchers\n", ""),
            "test_running_app_that_ignores_quit_is_stopped_before_bundle_moves",
        ),
        (
            "no-child-drain",
            source.replace('  [ -n "$children" ] || return 0\n', "  return 0\n"),
            "test_formula_waits_for_reparented_brainbar_child",
        ),
        (
            "rollback-no-stop",
            source.replace("      stop_brainbar || {", "      true || {", 1),
            "test_rollback_stops_the_new_app_before_moving_it",
        ),
        (
            "no-plist-restore",
            source.replace('[ -d "$APP" ]\nrestore_agents\n', '[ -d "$APP" ]\n'),
            "test_trashed_plists_are_restored_before_activation",
        ),
        (
            "no-handoff",
            source.replace('  exec /bin/bash "$NEXT" --custody-held --handoff "$V" "$OP"\n', "  :\n"),
            "test_hands_over_to_the_new_kegs_script_with_custody",
        ),
        (
            "argv-anywhere",
            source.replace("index(c, p) == 1 {print $1}", 'index(c, p) == 1 || index(c, " " p) {print $1}'),
            "test_process_that_only_names_the_bundle_is_left_alone",
        ),
        (
            "unchecked-scan",
            source.replace("scan() { pids=$(app_pids) || {", "scan() { pids=$(app_pids || true) || {"),
            "test_failed_process_scan_is_recovery_required_and_moves_nothing[2]",
        ),
        (
            "restore-ignored",
            source.replace("  restore_agents && return 0\n", "  restore_agents || true; return 0\n"),
            "test_failed_plist_restore_is_recovery_required_with_exact_commands",
        ),
        (
            "reopened-app-left-running",
            source.replace("activate_replacement() {\n  stop_reopened_app || return 1\n", "activate_replacement() {\n"),
            "test_app_reopened_by_homebrew_is_ended_before_activation[beside-jobs]",
        ),
        (
            "launchd-app-ended",
            source.replace("""'$1 != ENVIRON["JOB"]'""", "'1'"),
            "test_app_reopened_by_homebrew_is_ended_before_activation[beside-jobs]",
        ),
        (
            "no-second-activation",
            source.replace(
                "  # LaunchServices can start the reopened copy",
                "  return 1\n  # LaunchServices can start the reopened copy",
            ),
            "test_app_reopened_by_homebrew_is_ended_before_activation[late]",
        ),
        (
            "hidden-brew-exit",
            source.replace('  echo "brew $*: exit code $rc" >&2\n', ""),
            "test_log_records_homebrews_exit_code[formula-brew upgrade --formula etanhey/layers/brainlayer-1]",
        ),
        (
            "state-without-version",
            source.replace(
                r"""'%s\n%s\n%s\n%s\n' "$OP" "$1" "${2:-}" "$V" >""", r"""'%s\n%s\n%s\n' "$OP" "$1" "${2:-}" >"""
            ),
            "test_finished_recovery_does_not_block_the_next_update",
        ),
        ("nonexecutable", source, "test_update_script_is_executable"),
    ]
    rows = []
    for name, mutated, test in mutations:
        if name != "nonexecutable" and mutated == source:
            raise RuntimeError("Mutation did not change source: " + name)
        directory = scratch / name
        directory.mkdir(exist_ok=True)
        script = directory / "brainbar-update.sh"
        script.write_text(mutated)
        script.chmod(0o644 if name == "nonexecutable" else 0o755)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/test_brainbar_update.py::" + test,
                "--basetemp=" + str(directory / "pytest"),
                "-q",
            ],
            cwd=root,
            env=dict(os.environ, BRAINBAR_UPDATE_SCRIPT=str(script)),
            capture_output=True,
            text=True,
            check=False,
        )
        output = result.stdout + result.stderr
        (directory / "red.log").write_text(output)
        killed = result.returncode == 1 and ("FAILED tests/test_brainbar_update.py::" + test) in output
        rows.append({"mutation": name, "test": test, "exit": result.returncode, "killed": killed})
        print(json.dumps(rows[-1]), flush=True)
    (scratch / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    return 0 if all(row["killed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
