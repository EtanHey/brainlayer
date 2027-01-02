#!/usr/bin/env bash

set -u -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_ROOT="${BRAINLAYER_TEST_ROOT:-$ROOT_DIR/tests}"
BRAINLAYER_USE_UV="${BRAINLAYER_USE_UV:-1}"
# `not embedding_model` is suite hygiene, not a speed tweak: a marked test loads a real embedding
# model (2.5 GB RSS for BGE-M3), and this script is what pre-push runs on Etan's Macs. CI passes its
# own -m expression in .github/workflows/ci.yml and still runs them, on a runner that warms the HF
# cache on purpose. tests/conftest.py fails any UNMARKED test that loads one.
UNIT_MARK_EXPR="${BRAINLAYER_PYTEST_MARK_EXPR:-not integration and not live and not embedding_model}"
BRAINLAYER_PREPUSH="${BRAINLAYER_PREPUSH:-0}"
BRAINLAYER_PREPUSH_SCOPE="${BRAINLAYER_PREPUSH_SCOPE:-full}"
exit_status=0
receipt_lock_held=0
declare -a targeted_pytest_files=()
declare -a unmapped_changed_files=()
changed_source_unmapped=0
changed_files_seen=0
# Empty when the changed set was established; otherwise the reason it could not be.
changed_files_scope_error=""

REAL_DB_TEST_FILES=(
  "test_vector_store.py"
  "test_engine.py"
)

run_step() {
  local label="$1"
  shift

  echo "==> $label"
  if [ "$receipt_lock_held" = "1" ]; then
    # A function redirection can save fd 9 on another descriptor while Bash
    # waits. Close it permanently in a subshell before starting any test/helper.
    ( exec 9>&-; "$@" )
  else
    "$@"
  fi
  local rc=$?
  exit_status=$(( exit_status | rc ))

  if [ "$rc" -eq 0 ]; then
    echo "PASS: $label"
  else
    echo "FAIL ($rc): $label"
  fi

  echo
}

collect_bun_tests() {
  if [ ! -d "$TEST_ROOT" ]; then
    return 0
  fi

  find "$TEST_ROOT" -type f -name "*.test.ts" | sort
}

collect_isolated_pytest_files() {
  if [ ! -d "$TEST_ROOT" ]; then
    return 0
  fi

  local candidate
  for candidate in \
    "$TEST_ROOT/test_eval_framework.py" \
    "$TEST_ROOT/test_follow_up_rewrite.py" \
    "$TEST_ROOT/test_prompt_classification.py"
  do
    if [ -f "$candidate" ]; then
      printf '%s\n' "$candidate"
    fi
  done
}

collect_regression_shell_tests() {
  if [ ! -d "$TEST_ROOT" ]; then
    return 0
  fi

  find "$TEST_ROOT" -type f -path "*/regression/*.sh" | sort
}

# Returns the changed paths on stdout and a MEANINGFUL exit code: non-zero says "this script could
# not determine what changed", which is a different thing from "nothing changed" and must never be
# collapsed into it. The old `2>/dev/null || true` swallowed a git failure into an empty list with
# rc 0, so a missing origin/main or a broken diff read as "nothing to test -- pass". That is a
# fail-OPEN on a gate, and silent is worse than expensive.
changed_files() {
  if [ -n "${BRAINLAYER_CHANGED_FILES:-}" ]; then
    printf '%s\n' "$BRAINLAYER_CHANGED_FILES" | tr ',' '\n' | sed '/^$/d'
    return 0
  fi
  # A TAG push has no branch to diff against: `git push origin v1.5.14` reached this function with
  # no origin/main relationship worth reading, took the default full scope, and ran all 4,386 tests
  # on the M4 for a ref whose content is exactly one range. .githooks/pre-push resolves that range
  # from the pushed ref and hands it over here. The rc is git's, deliberately: a range git cannot
  # resolve is a scope that was never established, which is not the same thing as an empty one.
  # Keep both paths when a rename moves a writer out of a scanned directory.
  if [ -n "${BRAINLAYER_CHANGED_FILES_RANGE:-}" ]; then
    git diff --name-only --no-renames "$BRAINLAYER_CHANGED_FILES_RANGE"
    return $?
  fi
  if git rev-parse --verify origin/main >/dev/null 2>&1; then
    git diff --name-only --no-renames origin/main...HEAD
    return $?
  fi
  if git rev-parse --verify HEAD~1 >/dev/null 2>&1; then
    git diff --name-only --no-renames HEAD~1...HEAD
    return $?
  fi
  return 1
}

is_real_db_test_file() {
  local candidate_name
  candidate_name="${1##*/}"
  local real_db_test
  for real_db_test in "${REAL_DB_TEST_FILES[@]}"; do
    if [ "$candidate_name" = "$real_db_test" ]; then
      return 0
    fi
  done
  return 1
}

append_unique() {
  local value="$1"
  local existing
  if [ "${#targeted_pytest_files[@]}" -gt 0 ]; then
    for existing in "${targeted_pytest_files[@]}"; do
      if [ "$existing" = "$value" ] || [ "$existing" = "${value%%::*}" ]; then
        return 0
      fi
    done
  fi
  targeted_pytest_files+=("$value")
}

# Supplement the explicit owners (including their missing-file checks) with tests that
# import a changed module or patch it by dotted name. Walk nested suites once per push.
importing_tests() {
  python3 - "$TEST_ROOT" "$1" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
modules = {
    path[4:-3].replace("/", ".").removesuffix(".__init__")
    for path in sys.argv[2].splitlines()
    if path.startswith("src/brainlayer/") and path.endswith(".py")
}
if not modules:
    sys.exit(0)

# A package initializer has its own owners. Do not treat every child import as
# an import of the package's public API.
names = "|".join(map(re.escape, modules - {"brainlayer"}))
direct = re.compile(r"\b(?:" + names + r")\b") if names else None
imports = re.compile(r"\bfrom\s+(brainlayer[.\w]*)\s+import\s+(\([^)]*\)|[^;\n#]+)")
package = re.compile(r"\bimport\s+brainlayer\b(?!\.)|\bbrainlayer\.__version__\b")
for path in sorted(root.rglob("test_*.py")):
    text = path.read_text(encoding="utf-8")
    if direct and direct.search(text):
        print(path)
        continue
    if "brainlayer" in modules and package.search(text):
        print(path)
        continue
    for parent, items in imports.findall(text):
        if ("brainlayer" in modules and parent == "brainlayer") or any(
            f"{parent}.{name}" in modules for name in re.findall(r"\b\w+\b", items)
        ):
            print(path)
            break
PY
}

map_changed_files_to_pytests() {
  targeted_pytest_files=()
  unmapped_changed_files=()
  changed_source_unmapped=0
  changed_files_seen=0
  changed_files_scope_error=""
  local scan_writers=0 scan_imports=0 scan_faults=0
  local changed rel test_path module_name mapped changed_list detect_rc=0
  local init_version_test init_build_sha_test
  # Command substitution, not process substitution: `done < <(changed_files)` throws away the exit
  # code, which is the whole signal that tells a failed detection from an empty one.
  changed_list="$(changed_files)" || detect_rc=$?
  if [ "$detect_rc" -ne 0 ]; then
    changed_files_scope_error="git could not name the changed files (no origin/main and no HEAD~1, or the diff failed)"
    return 0
  fi
  if [ -n "${BRAINLAYER_CHANGED_FILES:-}" ] && [ -z "$changed_list" ]; then
    changed_files_scope_error="BRAINLAYER_CHANGED_FILES was set but named no paths"
    return 0
  fi
  while IFS= read -r changed; do
    [ -z "$changed" ] && continue
    changed_files_seen=1
    mapped=0
    case "$changed" in
      src/brainlayer/*.py|scripts/*.py) scan_writers=1; scan_imports=1 ;;
      hooks/*.py) scan_writers=1 ;;
      scripts/*.sh|brain-bar/*.sh|.githooks/*|brain-bar/Sources/*.swift) scan_faults=1 ;;
      tests/conftest.py)
        append_unique "$TEST_ROOT/test_app_bundle_hygiene.py"
        append_unique "$TEST_ROOT/test_git_env_containment.py"
        ;;
    esac
    case "$changed" in
      hooks/brainbar-stop-index.py|src/brainlayer/drain.py|src/brainlayer/queue_io.py)
        for rel in test_drain_hook_fields.py test_stop_hook_queue.py test_stop_hook_created_at.py test_hook_write_scrub.py test_number_mask.py test_fallback_text.py test_conditional_hooks.py test_write_queue.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then
            append_unique "$TEST_ROOT/$rel"
            mapped=1
          fi
        done
        ;;
    esac
    # The reviewed inventory binds sites in every policy-covered source.
    if grep -Fq -- "\"path\": \"$changed\"" "$ROOT_DIR/scripts/retirement_policy.json"; then
      for test_path in "$TEST_ROOT"/test_retirement_*.py; do
        [ -f "$test_path" ] && append_unique "$test_path"
      done
    fi
    # #1824: the hidden-class policy (agents' thinking) spans the hooks, the writers, dedupe
    # and search; test_source_visibility.py drives all of them on both writer paths.
    case "$changed" in
      hooks/brainlayer-prompt-search.py|hooks/brainlayer-session-start.py)
        # test_adaptive_injection.py loads the prompt hook with a fake store cursor; leaving it
        # unmapped let a hook change pass pre-push and fail CI (#1824 re-check R1).
        for rel in test_source_visibility.py test_conditional_hooks.py test_adaptive_injection.py test_prompt_hook_work.py test_prompt_entity_cards.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then
            append_unique "$TEST_ROOT/$rel"
            mapped=1
          fi
        done
        ;;
      src/brainlayer/dedupe.py|src/brainlayer/drain.py|src/brainlayer/watcher_bridge.py|src/brainlayer/store.py|src/brainlayer/vector_store.py|src/brainlayer/search_repo.py|src/brainlayer/source_class_migration.py|src/brainlayer/agent_provenance.py)
        [ -f "$TEST_ROOT/test_source_visibility.py" ] && append_unique "$TEST_ROOT/test_source_visibility.py"
        ;;
    esac
    case "$changed" in
      .github/workflows/*.yml|.github/workflows/*.yaml)
        # Select the workflow's actual owners; unrelated CI guards cannot establish coverage.
        for test_path in "$TEST_ROOT"/test_*.py; do
          [ -f "$test_path" ] || continue
          if grep -Fq -- "${changed##*/}" "$test_path"; then
            append_unique "$test_path"
            mapped=1
          fi
        done
        # ci.yml needs both named contracts even when another test references it.
        if [ "${changed##*/}" = "ci.yml" ] &&
          { [ ! -f "$TEST_ROOT/test_ci_swift_gate.py" ] || [ ! -f "$TEST_ROOT/test_ci_crash_sweeps.py" ]; }; then
          mapped=0
        elif [ "$mapped" -eq 1 ] && [ "${changed##*/}" = "ci.yml" ]; then
          for test_path in "$TEST_ROOT"/test_ci_*.py; do
            [ -f "$test_path" ] && append_unique "$test_path"
          done
        fi
        ;;
      src/brainlayer/launchd_consolidation.py|src/brainlayer/launchd_revert.py|src/brainlayer/migration_journal.py|src/brainlayer/migration_runtime.py|src/brainlayer/migration_custody.py|src/brainlayer/policy_reconcile.py|src/brainlayer/launcher_policy_reconcile.py)
        # Either direction can break durable recovery. Require both sweeps and policy recovery;
        # a renamed/missing sibling must fall back to the full suite, never narrow.
        migration_sweeps=(
          "$TEST_ROOT/test_launchd_consolidation_recovery.py"
          "$TEST_ROOT/test_launchd_revert_crash.py"
          "$TEST_ROOT/test_launchd_policy_reconcile.py"
        )
        migration_sweeps_complete=1
        for test_path in "${migration_sweeps[@]}"; do
          if [ ! -f "$test_path" ]; then
            migration_sweeps_complete=0
            break
          fi
        done
        if [ "$migration_sweeps_complete" -eq 1 ]; then
          for test_path in "${migration_sweeps[@]}"; do
            append_unique "$test_path"
          done
          # Retain the module's existing unit owner as well as the cross-module sweeps.
          test_path="$TEST_ROOT/test_$(basename "$changed" .py).py"
          if [ -f "$test_path" ]; then
            append_unique "$test_path"
          fi
          mapped=1
        fi
        ;;
      src/brainlayer/cli_schedule.py|src/brainlayer/launchd_calendar.py|src/brainlayer/job_schedule_api.py|src/brainlayer/job_schedules.py)
        if [ -f "$TEST_ROOT/test_job_schedules.py" ]; then
          append_unique "$TEST_ROOT/test_job_schedules.py"
          mapped=1
        fi
        test_path="$TEST_ROOT/test_backup_schedule.py"
        if [ -f "$test_path" ]; then
          append_unique "$test_path"
          mapped=1
        fi
        ;;
      src/brainlayer/backup_budget.py)
        for budget_test in test_backup_heavy_gate.py test_backup_schedule.py test_interrupted_job_retry.py; do
          test_path="$TEST_ROOT/$budget_test"
          if [ -f "$test_path" ]; then
            append_unique "$test_path"
            mapped=1
          fi
        done
        ;;
      src/brainlayer/backup_vacuum.py)
        for vacuum_test in test_backup_heal.py test_backup_daily.py; do
          test_path="$TEST_ROOT/$vacuum_test"
          if [ -f "$test_path" ]; then
            append_unique "$test_path"
            mapped=1
          fi
        done
        ;;
      src/brainlayer/backup_priority.py|src/brainlayer/backup_occurrence.py)
        test_path="$TEST_ROOT/test_backup_occurrence.py"
        if [ -f "$test_path" ]; then
          append_unique "$test_path"
          mapped=1
        fi
        ;;
      src/brainlayer/brainbar_update_custody.py)
        test_path="$TEST_ROOT/test_brainbar_auto_activation.py"
        if [ -f "$test_path" ]; then
          append_unique "$test_path"
          mapped=1
        fi
        ;;
      scripts/launchd/install.sh)
        test_path="$TEST_ROOT/test_launchd_hygiene.py"
        if [ -f "$test_path" ]; then
          append_unique "$test_path"
          mapped=1
        fi
        ;;
      src/brainlayer/zstd_stream.py|src/brainlayer/ingest/codex.py|src/brainlayer/codex_zst.py|src/brainlayer/ingest/codex_manifest.py)
        case "$changed" in
          src/brainlayer/zstd_stream.py) zst_tests=(test_codex_zstd_stream.py test_codex_zst_decoder_limits.py test_backup_zstd.py test_retirement_ratchet.py) ;;
          src/brainlayer/ingest/codex.py) zst_tests=(test_ingest_codex.py test_codex_zstd_stream.py) ;;
          src/brainlayer/codex_zst.py) zst_tests=(test_codex_zst_watcher.py test_jsonl_watcher.py test_codex_zst_author_model.py test_codex_zst_tailer.py test_codex_zst_prefix.py test_codex_zst_checkpoint_guards.py test_codex_zst_legacy_replay.py test_codex_zst_restart.py test_codex_zst_resume_registry.py) ;;
          *) zst_tests=(test_codex_zst_manifest.py test_watcher_bridge.py test_codex_zst_manifest_reader.py test_codex_zst_manifest_outcomes.py test_codex_zst_provenance.py test_codex_zst_dedup_reader.py test_codex_zst_replay_guards.py test_codex_zst_alias.py test_codex_zst_receipts.py test_retirement_ratchet.py) ;;
        esac
        mapped=1
        # Later slices add owners incrementally; the primary owner is mandatory.
        [ -f "$TEST_ROOT/${zst_tests[0]}" ] || mapped=0
        if [ "$mapped" -eq 1 ]; then
          for rel in "${zst_tests[@]}"; do
            if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; fi
          done
        fi
        ;;
      src/brainlayer/cli_drive_archive.py)
        # The drive-archive CLI (exit codes, one JSON object, safe errors) is driven by its module's suite.
        if [ -f "$TEST_ROOT/test_drive_archive.py" ]; then
          append_unique "$TEST_ROOT/test_drive_archive.py"
          mapped=1
        fi
        ;;
      src/brainlayer/agy_attribution.py)
        # The Antigravity (agy) attribution gate: exercised end to end through the watcher and
        # bridge, by provenance classification, and by the retirement inventory (its read-only
        # sqlite3.connect is a reviewed site).
        for rel in test_agy_transcripts.py test_agent_provenance.py test_watcher_provenance_ingest.py test_retirement_ast_portability.py; do
          test_path="$TEST_ROOT/$rel"
          if [ -f "$test_path" ]; then
            append_unique "$test_path"
            mapped=1
          fi
        done
        ;;
      src/brainlayer/health_verdict.py|src/brainlayer/health_facts.py)
        # The ingest verdict is also pinned by the stall-alert and catch-up suites; a verdict-only
        # change must run them, not just test_<module>.py.
        # Mapped only when BOTH ingest suites exist (a renamed suite falls back to the full run).
        if [ -f "$TEST_ROOT/test_ingest_stall_alerts.py" ] && [ -f "$TEST_ROOT/test_watcher_catch_up.py" ]; then
          test_path="$TEST_ROOT/test_$(basename "$changed" .py).py"
          if [ -f "$test_path" ]; then
            append_unique "$test_path"
          fi
          append_unique "$TEST_ROOT/test_ingest_stall_alerts.py"
          append_unique "$TEST_ROOT/test_watcher_catch_up.py"
          mapped=1
        fi
        ;;
      src/brainlayer/watcher.py|src/brainlayer/watcher_bridge.py)
        if [ "$changed" = "src/brainlayer/watcher.py" ]; then
          zst_tests=(test_jsonl_watcher.py test_codex_realtime_author_model.py test_codex_zst_author_model.py test_codex_zst_quarantine_context.py test_codex_zst_watcher.py test_codex_zst_admission_guards.py test_codex_zst_prefix.py test_codex_zst_checkpoint_guards.py test_codex_zst_legacy_replay.py test_codex_zst_restart.py test_codex_zst_resume_registry.py test_codex_zst_lifecycle.py test_codex_zst_conversations.py test_codex_zst_header_retention.py test_codex_zst_acceptance.py test_retirement_ratchet.py test_watcher.py test_watcher_catch_up.py test_ingest_growth_review.py)
        else
          zst_tests=(test_watcher_bridge.py test_codex_realtime_author_model.py test_codex_zst_author_model.py test_codex_zst_quarantine_context.py test_codex_zst_reconcile_failure.py test_codex_zst_conversations.py test_codex_zst_manifest.py test_codex_zst_provenance.py test_codex_zst_acceptance.py)
        fi
        mapped=1
        # Later slices add owners incrementally; the primary owner is mandatory.
        [ -f "$TEST_ROOT/${zst_tests[0]}" ] || mapped=0
        if [ "$mapped" -eq 1 ]; then
          for rel in "${zst_tests[@]}"; do
            if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; fi
          done
        fi
        ;;
      src/brainlayer/pipeline/enrichment.py|src/brainlayer/pipeline/groq.py|src/brainlayer/pipeline/kg_extraction_groq.py)
        groq_pipeline_tests=(
          "$TEST_ROOT/test_groq_backend.py"
          "$TEST_ROOT/test_kg_rebuild.py"
          "$TEST_ROOT/test_enrichment_reliability.py"
          "$TEST_ROOT/test_recent_enrichment.py"
          "$TEST_ROOT/test_mlx_health_recovery.py"
        )
        groq_pipeline_complete=1
        for groq_pipeline_test in "${groq_pipeline_tests[@]}"; do
          if [ ! -f "$groq_pipeline_test" ]; then
            groq_pipeline_complete=0
            break
          fi
        done
        if [ "$groq_pipeline_complete" -eq 1 ]; then
          for groq_pipeline_test in "${groq_pipeline_tests[@]}"; do
            append_unique "$groq_pipeline_test"
          done
          mapped=1
        fi
        ;;
      src/brainlayer/mcp/store_handler.py|src/brainlayer/queue_io.py|src/brainlayer/drain.py|src/brainlayer/store.py)
        # The recovery oracle replaces drain functions, so a changed signature breaks only there.
        for rel in test_store_handler.py test_write_queue.py test_brainstore.py \
          recovery_oracle/test_lock.py recovery_oracle/test_faults.py; do
          test_path="$TEST_ROOT/$rel"
          if [ -f "$test_path" ] && ! is_real_db_test_file "$test_path"; then
            append_unique "$test_path"
            mapped=1
          fi
        done
        ;;
      src/brainlayer/vector_store.py|src/brainlayer/search_repo.py)
        # t3-ingest writes vectorless rows and relies on upsert_chunks dropping a stale vector
        # (#1826), so the deferred-embedding and vector-invalidation suites ride along.
        for rel in test_source_class.py test_vector_store_schema_flags.py test_vector_store_upsert_transactions.py test_hybrid_search.py test_vector_store_readonly.py test_search_trigram_fts.py test_precompact_chunk_origin.py test_runtime_ddl_ledger.py test_t3_thread_tables.py test_t3_ingest_deferred_embedding.py test_store_vector_invalidation.py test_search_repo.py; do
          test_path="$TEST_ROOT/$rel"
          if [ -f "$test_path" ]; then
            append_unique "$test_path"
            mapped=1
          fi
        done
        ;;
      src/brainlayer/flat_binary.py)
        # Only the helper's fast profile runs the flat scan. These are the suites that call it;
        # search_repo.py's own list above never does. All must exist, or the full suite runs.
        flat_tests=(test_flat_binary_search.py test_flat_binary_refresh.py test_fast_search_limit.py test_brainbar_helper_fast_profile.py test_search_observations.py)
        mapped=1
        for rel in "${flat_tests[@]}"; do
          [ -f "$TEST_ROOT/$rel" ] || mapped=0
        done
        if [ "$mapped" -eq 1 ]; then
          for rel in "${flat_tests[@]}"; do
            append_unique "$TEST_ROOT/$rel"
          done
        fi
        ;;
      src/brainlayer/__main__.py)
        # The package module entrypoint delegates to the Typer app. Its subprocess contract is
        # pinned in test_hook_python.py beside the launchd plist that executes `python -m
        # brainlayer`; the generic module rule would look for tests/test___main__.py and escalate.
        test_path="$TEST_ROOT/test_hook_python.py"
        if [ -f "$test_path" ]; then
          append_unique "$test_path"
          mapped=1
        fi
        ;;
      src/brainlayer/__init__.py)
        # A release bump touches this file and nothing else in src/. The generic
        # src/brainlayer/*.py rule below looks for tests/test___init__.py, finds nothing, and
        # escalates the whole 4,386-test suite for a one-line version string.
        #
        # This file has exactly two behaviours, and BOTH are named here so the mapping is not a
        # fail-open. test_version_consistency.py reads __version__ with `ast` and never imports
        # the package, so on its own it would pass while `import brainlayer` was broken --
        # e.g. a botched `from ._build import BUILD_SHA` fallback. test_build_sha.py runs
        # `import brainlayer` in a subprocess and asserts __build_sha__ both stamped and unstamped,
        # which is the import path the other suite cannot see.
        # BOTH must exist to count as mapped. A per-file `mapped=1` would let a deleted or
        # renamed test_build_sha.py silently narrow this back to the AST-only suite -- the same
        # fail-open, arriving through a missing sibling instead of an incomplete case list.
        # Partial coverage here is worse than none: it looks mapped and gates nothing.
        init_version_test="$TEST_ROOT/test_version_consistency.py"
        init_build_sha_test="$TEST_ROOT/test_build_sha.py"
        if [ -f "$init_version_test" ] && [ -f "$init_build_sha_test" ]; then
          append_unique "$init_version_test"
          append_unique "$init_build_sha_test"
          mapped=1
        fi
        ;;
      src/brainlayer/cli/__init__.py)
        # The Typer app root. The generic src/brainlayer/*.py rule below derives
        # tests/test___init__.py from the basename, finds nothing, and escalates the whole unit
        # suite for any CLI edit -- so no CLI change on this repo can be pushed scoped.
        #
        # The named set is DERIVABLE, not hand-picked, so an omission cannot hide here:
        # it is every tests/ file that imports the Typer app. Re-derive with
        #   grep -rl "from brainlayer.cli import app" tests/
        # The first cut of this case WAS hand-picked and shipped a fail-open -- it named 8
        # drivers and missed 12, test_watch_backfill_cli.py among them. It also named
        # test_setup_mcp_migration.py, which exercises brainlayer.setup directly and never
        # touches the app, so it gated nothing for this path. Both are corrected here.
        #
        # ALL of them must exist to count as mapped, per the rule established for
        # src/brainlayer/__init__.py above: a per-file `mapped=1` would let a deleted or renamed
        # suite silently narrow this gate while it still looked mapped. Partial coverage here is
        # worse than none. A missing sibling escalates to the full suite, which is the safe side.
        cli_root_tests=(
          "$TEST_ROOT/test_agent_profiles.py"
          "$TEST_ROOT/test_cli_direct_sqlite.py"
          "$TEST_ROOT/test_cli_enrich.py"
          "$TEST_ROOT/test_cli_index_watchdog.py"
          "$TEST_ROOT/test_cli_jobs.py"
          "$TEST_ROOT/test_brainbar_activation.py"
          "$TEST_ROOT/test_cli_launchd_mode_a.py"
          "$TEST_ROOT/test_cli_provenance.py"
          "$TEST_ROOT/test_cli_version.py"
          "$TEST_ROOT/test_cli_writer_telemetry.py"
          "$TEST_ROOT/test_doctor.py"
          "$TEST_ROOT/test_git_learning.py"
          "$TEST_ROOT/test_ingest_t3.py"
          "$TEST_ROOT/test_installable_build.py"
          "$TEST_ROOT/test_launchd_hygiene.py"
          "$TEST_ROOT/test_reembed_backfill.py"
          "$TEST_ROOT/test_retire_python_mcp.py"
          "$TEST_ROOT/test_runtime_store.py"
          "$TEST_ROOT/test_sandbox_db.py"
          "$TEST_ROOT/test_status_truthfulness.py"
          "$TEST_ROOT/test_vector_repair.py"
          "$TEST_ROOT/test_watch_backfill_cli.py"
          "$TEST_ROOT/test_watch_logging.py"
        )
        cli_root_complete=1
        for cli_root_test in "${cli_root_tests[@]}"; do
          if [ ! -f "$cli_root_test" ]; then
            cli_root_complete=0
            break
          fi
        done
        if [ "$cli_root_complete" -eq 1 ]; then
          for cli_root_test in "${cli_root_tests[@]}"; do
            append_unique "$cli_root_test"
          done
          # Zst slices introduce these owners after the core CLI suites.
          for rel in test_codex_zst_acceptance.py test_codex_zst_cli_guards.py; do
            if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; fi
          done
          mapped=1
        fi
        ;;
      src/brainlayer/index_watchdog.py)
        # No test_index_watchdog.py exists -- the tests are split unit/boundaryless plus the
        # CLI's own cap tests -- so the generic module rule below finds nothing and the run
        # falls open to the full suite.
        #
        # ALL THREE must exist to count as mapped, per the rule established for
        # src/brainlayer/__init__.py above. The three cover different halves and none is
        # sufficient alone: _unit drives the watchdog on an injected clock and never starts the
        # CLI; _boundaryless drives the real CLI against stalls that only unwind on interrupt;
        # test_cli_index_watchdog covers the commit-boundary path the watchdog does not own. A
        # per-file `mapped=1` would let a renamed suite silently narrow this gate while it still
        # looked mapped -- partial coverage here is worse than none.
        watchdog_tests=(
          "$TEST_ROOT/test_index_watchdog_unit.py"
          "$TEST_ROOT/test_index_watchdog_boundaryless.py"
          "$TEST_ROOT/test_cli_index_watchdog.py"
        )
        watchdog_complete=1
        for watchdog_test in "${watchdog_tests[@]}"; do
          if [ ! -f "$watchdog_test" ]; then
            watchdog_complete=0
            break
          fi
        done
        if [ "$watchdog_complete" -eq 1 ]; then
          for watchdog_test in "${watchdog_tests[@]}"; do
            append_unique "$watchdog_test"
          done
          mapped=1
        fi
        ;;
      src/brainlayer/embeddings.py|src/brainlayer/index_budget.py|src/brainlayer/index_new.py|src/brainlayer/ingest/t3.py|src/brainlayer/ingest/t3_ownership.py|src/brainlayer/ingest/t3_audit.py|src/brainlayer/ingest/t3_bookmark.py|src/brainlayer/maintenance_calendar.py)
        # These modules have split test owners. Require every companion before narrowing;
        # a missing suite must retain the existing full-suite escalation.
        if [ "$changed" = "src/brainlayer/embeddings.py" ]; then
          idx_tests=(test_embedding_truncation.py test_embedding_device.py test_index_completion.py test_bge_direct.py)
        elif [ "$changed" = "src/brainlayer/index_budget.py" ]; then
          idx_tests=(test_index_calendar_custody.py test_cli_index_calendar.py)
        elif [ "$changed" = "src/brainlayer/ingest/t3.py" ] || [ "$changed" = "src/brainlayer/ingest/t3_ownership.py" ] || [ "$changed" = "src/brainlayer/ingest/t3_audit.py" ]; then
          idx_tests=(test_ingest_t3.py test_t3_ingest_deferred_embedding.py test_t3_ingest_bookmark.py test_health_check.py test_paths.py test_t3_thread_tables.py test_t3_ownership.py test_t3_session_coverage.py)
        elif [ "$changed" = "src/brainlayer/ingest/t3_bookmark.py" ]; then
          idx_tests=(test_t3_ingest_bookmark.py test_ingest_t3.py)
        elif [ "$changed" = "src/brainlayer/maintenance_calendar.py" ]; then
          idx_tests=(test_maintenance_calendar.py test_maintenance_calendar_leases.py test_index_calendar_custody.py test_index_calendar_deferrals.py test_backup_occurrence.py)
        else
          idx_tests=(test_source_class.py test_ingest_t3.py test_t3_ingest_deferred_embedding.py test_context_pipeline.py test_index_empty_content.py test_index_checkpoint_boundary.py test_index_checkpoint_durability.py test_index_completion.py test_cli_index_calendar.py test_cli_index_writers.py test_index_convergence.py)
        fi
        idx_complete=1
        for rel in "${idx_tests[@]}"; do
          if [ ! -f "$TEST_ROOT/$rel" ]; then
            idx_complete=0
            break
          fi
        done
        if [ "$idx_complete" -eq 1 ]; then
          for rel in "${idx_tests[@]}"; do
            append_unique "$TEST_ROOT/$rel"
          done
          mapped=1
        fi
        ;;
      tests/*.py)
        test_path="$TEST_ROOT/${changed#tests/}"
        if [ -f "$test_path" ]; then
          if is_real_db_test_file "$test_path"; then
            changed_source_unmapped=1
            unmapped_changed_files+=("$changed")
          else
            append_unique "$test_path"
            mapped=1
          fi
        fi
        ;;
      src/brainlayer/schema_ddl_ledger.py)
        # No test_schema_ddl_ledger.py; unmapped, a push escalated to the full suite (2026-11-05).
        mapped=1
        for rel in test_runtime_ddl_ledger.py test_1642_atomic_probe.py; do
          [ -f "$TEST_ROOT/$rel" ] || mapped=0
        done
        if [ "$mapped" -eq 1 ]; then
          for rel in test_runtime_ddl_ledger.py test_1642_atomic_probe.py; do
            append_unique "$TEST_ROOT/$rel"
          done
        fi
        ;;
      src/brainlayer/bge_direct.py|src/brainlayer/bge_folder.py)
        # One suite owns both halves of the direct model; the helper's start depends on them.
        mapped=1
        for rel in test_bge_direct.py test_helper_start.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; else mapped=0; fi
        done
        ;;
      src/brainlayer/mcp/__init__.py|src/brainlayer/mcp/tools.py)
        mapped=1
        for rel in test_mcp_package.py test_mcp_palette.py test_mcp_input_schema_limits.py test_mcp_timeout.py test_tool_count_drift.py test_retire_python_mcp.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; else mapped=0; fi
        done
        ;;
      src/brainlayer/hotlane_budget.py)
        # S22: the hotlane CPU budget/sampler is covered by these, not a test_hotlane_budget.py.
        # Unmapped, it escalated a changed-only push to the full suite and timed out heavy-suite.
        mapped=1
        for rel in test_hotlane_cpu_budget.py test_hotlane_cpu_active_budget.py test_hotlane_backpressure.py test_hotlane_brainbar_daemon.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; else mapped=0; fi
        done
        ;;
      src/brainlayer/cli_question_record.py)
        if [ -f "$TEST_ROOT/test_question_record.py" ]; then append_unique "$TEST_ROOT/test_question_record.py"; mapped=1; fi
        ;;
      src/brainlayer/personal_numbers.py)
        mapped=1
        for rel in test_scrub_cli.py test_number_mask.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; else mapped=0; fi
        done
        ;;
      src/brainlayer/maintenance_abort.py)
        # The refusal both sides of maintenance raise. No test_maintenance_abort.py: its exit codes
        # and its two raisers are what can break. A missing owner escalates to the full suite.
        mapped=1
        for rel in test_maintenance_exit_codes.py test_maintenance_control.py test_maintenance_routine.py test_live_service_owners.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; else mapped=0; fi
        done
        ;;
      src/brainlayer/process_start.py)
        # One ps look-up behind the maintenance hold and the writer pid file.
        mapped=1
        for rel in test_writer_pidfile_mutex.py test_scrub_at_rest_command.py test_watchdog_hold.py test_code_intelligence.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; else mapped=0; fi
        done
        ;;
      src/brainlayer/scrub_at_rest.py)
        # No test_scrub_at_rest.py; unmapped, a push escalated to the full suite and timed out (2026-11-05).
        mapped=1
        for rel in test_scrub_at_rest_command.py test_secret_scrub_at_rest.py; do
          [ -f "$TEST_ROOT/$rel" ] || mapped=0
        done
        if [ "$mapped" -eq 1 ]; then
          for rel in test_scrub_at_rest_command.py test_secret_scrub_at_rest.py; do
            append_unique "$TEST_ROOT/$rel"
          done
        fi
        ;;
      src/brainlayer/wal_checkpoint.py)
        # Its tests are named *_module / *_fallback, so the generic test_<module>.py rule misses
        # them and every push paid for the full suite (S30, 2026-11-03).
        mapped=1
        for rel in test_wal_checkpoint_module.py test_wal_fallback.py test_wal_fallback_consolidation.py test_maintenance_wal_reclaim.py test_cli_enrich.py; do
          [ -f "$TEST_ROOT/$rel" ] || mapped=0
        done
        if [ "$mapped" -eq 1 ]; then
          for rel in test_wal_checkpoint_module.py test_wal_fallback.py test_wal_fallback_consolidation.py test_maintenance_wal_reclaim.py test_cli_enrich.py; do
            append_unique "$TEST_ROOT/$rel"
          done
        fi
        ;;
      src/brainlayer/t3_thread_tables.py|src/brainlayer/runtime_store.py)
        # T3 PR 3.1: the side tables' DDL lives in t3_thread_tables.py and its definitions are
        # pinned in runtime_store.py, so either edit must run the writer, the contract and the
        # first-run bootstrap that proves a fresh DB matches the pinned fingerprint.
        # ALL must exist to count as mapped; a missing sibling escalates.
        side_tests=(test_t3_thread_tables.py test_runtime_store.py test_runtime_ddl_ledger.py test_index_first_calendar_bootstrap.py test_ingest_t3.py)
        mapped=1
        for rel in "${side_tests[@]}"; do
          [ -f "$TEST_ROOT/$rel" ] || mapped=0
        done
        if [ "$mapped" -eq 1 ]; then
          for rel in "${side_tests[@]}"; do
            append_unique "$TEST_ROOT/$rel"
          done
        fi
        ;;
      src/brainlayer/t3_provenance.py)
        # #1628's module has no test_t3_provenance.py; unmapped, the v1.5.90 tag push fell back to
        # the full suite and timed out heavy-suite twice (2026-11-04).
        mapped=1
        for rel in test_t3_app_provenance.py test_t3_linkage_alarm.py test_t3_runtime_alarm_dedup.py; do
          [ -f "$TEST_ROOT/$rel" ] || mapped=0
        done
        if [ "$mapped" -eq 1 ]; then
          for rel in test_t3_app_provenance.py test_t3_linkage_alarm.py test_t3_runtime_alarm_dedup.py test_codex_zst_provenance.py test_codex_zst_identity.py test_codex_zst_header_retention.py test_codex_zst_acceptance.py; do
            if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; fi
          done
        fi
        ;;
      src/brainlayer/backup_sources.py|src/brainlayer/session_stores.py|src/brainlayer/store_rules.py)
        # The table and the store copies that the backup job and the coverage check share.
        mapped=1
        for rel in test_store_rules.py test_store_signins.py test_store_leaks.py test_session_sources.py test_session_stores.py test_session_coverage.py test_session_gaps.py test_backup_nights.py test_jsonl_backup.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; else mapped=0; fi
        done
        ;;
      src/brainlayer/backup_lock.py)
        # The locked store backup: settings, keys, the check before the upload, receipts and retries.
        mapped=1
        for rel in test_backup_age.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; else mapped=0; fi
        done
        ;;
      src/brainlayer/preview.py)
        # Read-only previews of the maintenance scripts.
        mapped=1
        for rel in test_script_readonly_uris.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; else mapped=0; fi
        done
        ;;
      src/brainlayer/held_queue.py)
        # Lines the drain sets aside, read by the drain, the doctor and the health check.
        mapped=1
        for rel in test_fallback_replay_origin.py test_stability_health_check.py test_drain_burst.py test_write_queue.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; else mapped=0; fi
        done
        ;;
      src/brainlayer/pending_store.py)
        # The waiting-note file that the store handler writes and the store opening reads.
        mapped=1
        for rel in test_pending_store_append.py test_waiting_readers.py test_store_handler.py; do
          if [ -f "$TEST_ROOT/$rel" ]; then append_unique "$TEST_ROOT/$rel"; else mapped=0; fi
        done
        ;;
      src/brainlayer/backup_retention_observation.py)
        # #1862: the Drive-rule observation has no same-name test. Its owners are the drive-config
        # contract and the backup observability surface that imports it; a missing one falls back.
        mapped=1
        for rel in test_drive_retention_config.py test_observability_backup.py; do
          [ -f "$TEST_ROOT/$rel" ] || mapped=0
        done
        if [ "$mapped" -eq 1 ]; then
          for rel in test_drive_retention_config.py test_observability_backup.py; do
            append_unique "$TEST_ROOT/$rel"
          done
        fi
        ;;
      src/brainlayer/engine.py|src/brainlayer/phonetic.py|src/brainlayer/mcp/_shared.py|src/brainlayer/pipeline/correction_detection.py|src/brainlayer/enrichment_replay.py|src/brainlayer/hooks/indexer.py|src/brainlayer/note_project.py|src/brainlayer/sqlite_uri.py|src/brainlayer/rerank.py|src/brainlayer/vector_pages.py|src/brainlayer/kg_repo.py|src/brainlayer/pipeline/agent_enrichment.py|src/brainlayer/pipeline/digest.py)
        # No safe same-name unit suite (test_engine.py uses the real store).
        # Require every owner even when the import scan finds other callers.
        case "$changed" in
          src/brainlayer/engine.py) owner_tests=(test_engine_synthetic.py test_engine_routes_flat_scan.py test_search_profile.py test_consumer_scoping.py test_think_recall_integration.py test_audit_recursion_filter.py test_phase2.py) ;;
          src/brainlayer/mcp/_shared.py) owner_tests=(test_vector_store_readonly.py test_mcp_format.py test_search_routing.py test_normalize_project.py test_phase5.py) ;;
          src/brainlayer/pipeline/correction_detection.py) owner_tests=(test_correction_detection_gate.py test_watcher_bridge.py) ;;
          src/brainlayer/rerank.py) owner_tests=(test_rerank.py test_helper_tiered_embedder.py test_brainbar_hybrid_helper.py) ;;
          src/brainlayer/vector_pages.py) owner_tests=(test_vector_pages.py test_brainbar_hybrid_helper.py test_brainbar_helper_fast_profile.py) ;;
          src/brainlayer/sqlite_uri.py) owner_tests=(test_readonly_uri_and_fts.py test_store_writer_priority.py test_health_check.py test_doctor.py) ;;
          src/brainlayer/note_project.py) owner_tests=(test_note_repository.py test_watcher_bridge.py test_stop_hook_queue.py test_ingest_codex.py) ;;
          src/brainlayer/phonetic.py) owner_tests=(test_hebrew_alias.py test_prompt_hook_work.py) ;;
          src/brainlayer/enrichment_replay.py) owner_tests=(test_provenance_integration.py test_enrichment_controller.py test_enrichment_preserves_chunk_origin.py test_writer_telemetry_misc_paths.py test_deferred_mcp_provenance_guard.py test_enrichment_v2.py test_number_mask.py test_chunk_origin_provenance.py test_transport_replay_attribution.py test_enrichment_replay_local.py test_chunk_write_contract.py test_retirement_controller_import_guard.py) ;;
          src/brainlayer/hooks/indexer.py) owner_tests=(test_realtime_hooks.py test_hook_write_scrub.py test_number_mask.py) ;;
          src/brainlayer/kg_repo.py) owner_tests=(test_phase3_digest.py test_kg_hybrid_retrieval.py test_kg_standard.py test_kg_schema.py test_entity_fact_correction_judge.py test_entity_type_sync.py test_entity_parent_relations.py test_kg_promotion.py test_precompact_chunk_origin.py test_search_gaps.py test_entity_contracts.py test_entity_dedup.py test_linkedin_import.py test_hebrew_alias.py test_6pm_entity_upgrades.py test_kg_extraction.py test_kg_quality.py test_kg_rebuild.py test_audit_recursion_filter.py test_smart_search_entity_dedup.py test_search_implicit_entity_recall.py test_number_mask.py) ;;
          src/brainlayer/pipeline/agent_enrichment.py) owner_tests=(test_number_mask.py) ;;
          src/brainlayer/pipeline/digest.py) owner_tests=(test_phase3_digest.py test_digest_pipeline_v2.py test_digest_connect.py test_digest_enrichment.py test_retired_digest_ner.py test_retired_digest_callback.py test_retired_digest_facets.py test_entity_contracts.py test_entity_fact_correction_judge.py test_kg_promotion.py test_smart_search_entity_dedup.py test_hebrew_alias.py test_6pm_entity_upgrades.py test_number_mask.py test_secret_scrub_at_rest.py test_scrub_before_cloud.py) ;;
        esac
        mapped=1
        for rel in "${owner_tests[@]}"; do
          [ -f "$TEST_ROOT/$rel" ] || mapped=0
        done
        if [ "$mapped" -eq 1 ]; then
          for rel in "${owner_tests[@]}"; do
            append_unique "$TEST_ROOT/$rel"
          done
        fi
        ;;
      src/brainlayer/*.py)
        module_name="$(basename "$changed" .py)"
        test_path="$TEST_ROOT/test_${module_name}.py"
        if [ -f "$test_path" ] && ! is_real_db_test_file "$test_path"; then
          append_unique "$test_path"
          mapped=1
        fi
        ;;
      scripts/harness_probe.py|scripts/harness_probe_native.py|scripts/harness_probe_t3.py|scripts/harness_probe_aqua.py)
        mapped=1
        for rel in test_harness_probe_contract.py test_harness_probe_runtime.py test_harness_probe_native.py test_harness_probe_t3.py test_harness_probe_aqua.py; do
          [ -f "$TEST_ROOT/$rel" ] || mapped=0
        done
        if [ "$mapped" -eq 1 ]; then
          for rel in test_harness_probe_contract.py test_harness_probe_runtime.py test_harness_probe_native.py test_harness_probe_t3.py test_harness_probe_aqua.py; do
            append_unique "$TEST_ROOT/$rel"
          done
        fi
        ;;
      scripts/harness_probe_contract.py)
        test_path="$TEST_ROOT/test_harness_probe_contract.py"
        if [ -f "$test_path" ]; then
          append_unique "$test_path"
          mapped=1
        fi
        ;;
      scripts/relabel_project_names.py)
        test_path="$TEST_ROOT/test_relabel_project_names.py"
        if [ -f "$test_path" ] && [ -f "$TEST_ROOT/test_relabel_forget_undo.py" ]; then
          append_unique "$test_path"
          append_unique "$TEST_ROOT/test_relabel_forget_undo.py"
          mapped=1
        fi
        ;;
      scripts/check_stray_apps.py)
        test_path="$TEST_ROOT/test_app_bundle_hygiene.py"
        if [ -f "$test_path" ]; then
          append_unique "$test_path"
          mapped=1
        fi
        ;;
      scripts/question_sets.py)
        test_path="$TEST_ROOT/test_question_sets.py"
        if [ -f "$test_path" ]; then
          append_unique "$test_path"
          mapped=1
        fi
        ;;
      scripts/release_tag_contains.py)
        # The release gate needs a mapping of its own: no generic scripts/*.py rule exists, and an
        # unmapped gate script is the same fail-open the gate itself exists to close.
        test_path="$TEST_ROOT/test_release_tag_contains.py"
        if [ -f "$test_path" ]; then
          append_unique "$test_path"
          mapped=1
        fi
        ;;
      scripts/hotlane_brainbar_daemon.py)
        # The hotlane's backlog lane embeds every vectorless row, including t3-ingest's
        # (#1826). Unmapped, a changed-only push ran none of these. All must exist to count
        # as mapped; a missing suite escalates below.
        hotlane_tests=(test_hotlane_brainbar_daemon.py test_hotlane_backpressure.py test_hotlane_busy_carryover.py test_hotlane_embedding_floor.py test_t3_ingest_deferred_embedding.py test_store_vector_invalidation.py)
        mapped=1
        for rel in "${hotlane_tests[@]}"; do
          [ -f "$TEST_ROOT/$rel" ] || mapped=0
        done
        if [ "$mapped" -eq 1 ]; then
          for rel in "${hotlane_tests[@]}"; do
            append_unique "$TEST_ROOT/$rel"
          done
        fi
        ;;
      scripts/kg_rebuild.py)
        test_path="$TEST_ROOT/test_kg_rebuild.py"
        if [ -f "$test_path" ]; then
          append_unique "$test_path"
          mapped=1
        fi
        ;;
      scripts/ci/local_suite.py|scripts/ci/local_collection.py|scripts/ci/suite_parts.py|scripts/ci/suite_part_plugin.py)
        if [ -f "$TEST_ROOT/test_local_suite.py" ]; then
          append_unique "$TEST_ROOT/test_local_suite.py"
          mapped=1
        fi
        ;;
      scripts/ci/full_suite_receipt.py)
        test_path="$TEST_ROOT/test_full_suite_receipt.py"
        if [ -f "$test_path" ] && [ -f "$TEST_ROOT/test_full_suite_receipt_overlap.py" ]; then
          append_unique "$test_path"
          append_unique "$TEST_ROOT/test_full_suite_receipt_overlap.py"
          [ ! -f "$TEST_ROOT/test_local_suite.py" ] || append_unique "$TEST_ROOT/test_local_suite.py"
          mapped=1
        fi
        ;;
      scripts/run_tests.sh|scripts/ci/run_with_deadline.py|.githooks/pre-push)
        test_path="$TEST_ROOT/test_run_tests_script.py"
        if [ -f "$test_path" ]; then
          append_unique "$test_path"
          [ ! -f "$TEST_ROOT/test_local_suite.py" ] || append_unique "$TEST_ROOT/test_local_suite.py"
          if [ -f "$TEST_ROOT/test_full_suite_receipt.py" ]; then
            append_unique "$TEST_ROOT/test_full_suite_receipt.py"
          fi
          if [ -f "$TEST_ROOT/test_full_suite_receipt_overlap.py" ]; then
            append_unique "$TEST_ROOT/test_full_suite_receipt_overlap.py"
          fi
          mapped=1
        fi
        ;;
    esac
    if [ "$mapped" -eq 0 ]; then
      case "$changed" in
        # The release gate joins src/ here, not the other scripts: a deleted or renamed
        # test_release_tag_contains.py must escalate, never narrow to nothing. Mapping it to
        # zero targets and still printing "test gate passed" is the same unchecked-claim
        # fail-open the gate exists to close, one level up.
        .github/workflows/*.yml|.github/workflows/*.yaml|src/brainlayer/*.py|scripts/ci/full_suite_receipt.py|scripts/launchd/install.sh|scripts/hotlane_brainbar_daemon.py|scripts/kg_rebuild.py|scripts/release_tag_contains.py|scripts/relabel_project_names.py|scripts/question_sets.py|scripts/check_stray_apps.py|scripts/harness_probe_contract.py|scripts/harness_probe.py|scripts/harness_probe_native.py|scripts/harness_probe_t3.py|scripts/harness_probe_aqua.py)
          changed_source_unmapped=1
          unmapped_changed_files+=("$changed")
          ;;
      esac
    fi
  done <<< "$changed_list"

  # A test double can live outside its module's named suite. Keep this additive:
  # the import scan must never hide a missing owner or narrow a release gate.
  local imported_tests
  if ! imported_tests="$(importing_tests "$changed_list")"; then
    changed_files_scope_error="could not scan tests for imports of changed modules"
    return 0
  fi
  local isolated
  while IFS= read -r test_path; do
    [ -n "$test_path" ] || continue
    # An explicit pytest path overrides --ignore. These run in their own process.
    if [ "${#isolated_pytest_files[@]}" -gt 0 ]; then
      for isolated in "${isolated_pytest_files[@]}"; do
        [ "$test_path" != "$isolated" ] || continue 2
      done
    fi
    is_real_db_test_file "$test_path" || append_unique "$test_path"
  done <<< "$imported_tests"

  # Cross-cutting scans supplement owners. Never turn a tag with no targets into a scoped run.
  if [ -n "${BRAINLAYER_PREPUSH_TAG:-}" ] && [ "${#targeted_pytest_files[@]}" -eq 0 ]; then
    return 0
  fi
  if [ "$scan_writers" -eq 1 ]; then
    append_unique "$TEST_ROOT/test_number_mask.py::test_every_table_a_file_writes_has_a_decision"
    append_unique "$TEST_ROOT/test_chunk_write_contract.py::test_production_inserts_go_through_chunk_write"
    append_unique "$TEST_ROOT/test_chunk_write_contract.py::test_only_one_content_hash_implementation_exists"
    append_unique "$TEST_ROOT/test_chunk_write_contract.py::test_no_unstripped_sha256_is_written_to_content_hash"
    append_unique "$TEST_ROOT/test_chunk_write_contract.py::test_no_truncated_content_hash_schemes_remain_in_production_code"
    append_unique "$TEST_ROOT/test_db_shrink.py::test_no_physical_delete_mechanism_anywhere_in_production_code"
  fi
  if [ "$scan_writers" -eq 1 ] || [ "$scan_faults" -eq 1 ]; then
    append_unique "$TEST_ROOT/test_past_fault_lints.py"
  fi
  if [ "$scan_imports" -eq 1 ]; then
    append_unique "$TEST_ROOT/test_retirement_import_sweep.py"
  fi
}

# run_step invokes this function through its command arguments.
# shellcheck disable=SC2329
run_pytest() {
  local -a timeout_args=(--timeout=300 --timeout-method=thread)
  if [ "$BRAINLAYER_USE_UV" = "1" ] && command -v uv >/dev/null 2>&1; then
    uv run --extra dev pytest "${timeout_args[@]}" "$@"
  else
    pytest "${timeout_args[@]}" "$@"
  fi
}

start_budgeted_run() {
  local budget_s="$1"
  echo "==> pre-push: selected suite budget ${budget_s}s"
  exec python3 "$ROOT_DIR/scripts/ci/run_with_deadline.py" --seconds "$budget_s" \
    --label pre-push-selection -- bash "$ROOT_DIR/scripts/run_tests.sh" --prepush-budgeted
}

cd "$ROOT_DIR" || exit 1

# The hook already knows a tags-only push gets the release budget.
if [ "${BRAINLAYER_PREPUSH_SELECT_BUDGET:-0}" = "1" ] && [ "${1:-}" != "--prepush-budgeted" ] &&
  [ "${BRAINLAYER_PREPUSH_RELEASE_BUDGET:-0}" = "1" ]; then
  start_budgeted_run 5400
fi

isolated_pytest_files=()
while IFS= read -r test_file; do
  isolated_pytest_files+=("$test_file")
done < <(collect_isolated_pytest_files)

if [ "$BRAINLAYER_PREPUSH_SCOPE" = "changed-only" ]; then
  map_changed_files_to_pytests
fi

full_unit_suite=0
if [ "$BRAINLAYER_PREPUSH_SCOPE" = "changed-only" ] && [ -n "$changed_files_scope_error" ]; then
  # Fail CLOSED. The skip below is only legitimate when this script actually established that
  # nothing changed; a scope it could not determine is not a scope it may call empty.
  echo "==> pytest unit suite"
  echo "FAIL: changed-only scope could not be determined: $changed_files_scope_error"
  echo "FAIL: refusing to call this run green for a scope that was never established."
  echo
  exit_status=1
  pytest_unit_cmd=()
elif [ "$BRAINLAYER_PREPUSH_SCOPE" = "changed-only" ] && [ "$changed_files_seen" -eq 0 ] && [ -n "${BRAINLAYER_PREPUSH_TAG:-}" ]; then
  # A RELEASE TAG is the one caller for whom the skip below is fail-open. Before tag scoping existed
  # a tag push ran the whole suite; a bump whose range maps nothing must not end up gating nothing
  # at all. So for a tag -- and only for a tag -- an empty measured scope escalates instead.
  echo "==> pytest unit suite"
  echo "WARNING: release tag $BRAINLAYER_PREPUSH_TAG scoped to an EMPTY change set."
  echo "WARNING: a release gate does not skip; running the FULL pytest unit suite."
  full_unit_suite=1
  pytest_unit_cmd=(run_pytest "$TEST_ROOT/" -v --tb=short -m "$UNIT_MARK_EXPR")
elif [ "$BRAINLAYER_PREPUSH_SCOPE" = "changed-only" ] && [ "$changed_files_seen" -eq 0 ]; then
  # A changed-only run that found NOTHING has nothing to test, and escalating that to the full
  # suite was a fail-open: the most expensive thing this script can do, chosen precisely when the
  # evidence says there is nothing to do. On the M4 that full suite spawns
  # scripts/reembed_bgem3.py --test (a 2.5 GB embedding model holding fds on the production DB) --
  # the verified cause of a 14:22 UI stall. Skip loudly instead; the caller decides what to widen.
  echo "==> pytest unit suite"
  echo "WARNING: changed-only scope MEASURED an empty change set; SKIPPING the pytest unit suite."
  echo "WARNING: nothing was measured here. Set BRAINLAYER_CHANGED_FILES explicitly, or run with"
  echo "WARNING: BRAINLAYER_PREPUSH_SCOPE=full to ask for the whole suite on purpose."
  echo
  pytest_unit_cmd=()
elif [ "$BRAINLAYER_PREPUSH_SCOPE" = "changed-only" ] && [ "$changed_source_unmapped" -eq 1 ]; then
  if [ -n "${BRAINLAYER_PREPUSH_TAG:-}" ]; then
    echo "WARNING: release tag $BRAINLAYER_PREPUSH_TAG has unmapped changes; running the FULL pytest unit suite."
    echo "WARNING: unmapped: ${unmapped_changed_files[*]}"
    full_unit_suite=1
    pytest_unit_cmd=(run_pytest "$TEST_ROOT/" -v --tb=short -m "$UNIT_MARK_EXPR")
  else
    echo "WARNING: changed-only scope found unmapped changes; running mapped tests plus fixed smoke"
    echo "WARNING: unmapped: ${unmapped_changed_files[*]}"
    echo "WARNING: the full suite is left to hosted CI."
    for smoke in \
      "test_store.py" \
      "test_hybrid_search.py::TestHybridSearch::test_hybrid_search_returns_results" \
      "test_brainstore.py::TestStoreMemory" \
      "test_jsonl_watcher.py::TestOffsetRegistry" \
      "test_jsonl_watcher.py::TestJSONLTailer"
    do
      append_unique "$TEST_ROOT/$smoke"
    done
    pytest_unit_cmd=(run_pytest "${targeted_pytest_files[@]}" -v --tb=short -m "$UNIT_MARK_EXPR")
  fi
elif [ "$BRAINLAYER_PREPUSH_SCOPE" = "changed-only" ] && [ "${#targeted_pytest_files[@]}" -gt 0 ]; then
  pytest_unit_cmd=(run_pytest "${targeted_pytest_files[@]}" -v --tb=short -m "$UNIT_MARK_EXPR")
elif [ "$BRAINLAYER_PREPUSH_SCOPE" = "changed-only" ] && [ -n "${BRAINLAYER_PREPUSH_TAG:-}" ]; then
  # Same release-gate rule as the empty-scope case above: a docs/changelog-only bump maps no pytest
  # target, and for a tag "nothing mapped" may not become "nothing gated".
  echo "==> pytest unit suite"
  echo "WARNING: release tag $BRAINLAYER_PREPUSH_TAG mapped no pytest targets in its range."
  echo "WARNING: a release gate does not skip; running the FULL pytest unit suite."
  full_unit_suite=1
  pytest_unit_cmd=(run_pytest "$TEST_ROOT/" -v --tb=short -m "$UNIT_MARK_EXPR")
elif [ "$BRAINLAYER_PREPUSH_SCOPE" = "changed-only" ]; then
  echo "==> pytest unit suite"
  echo "SKIP: changed-only scope found no mapped pytest targets"
  echo
  pytest_unit_cmd=()
else
  full_unit_suite=1
  pytest_unit_cmd=(run_pytest "$TEST_ROOT/" -v --tb=short -m "$UNIT_MARK_EXPR")
fi
# Branch and mixed pushes need the resolved selection to choose their budget.
if [ "${BRAINLAYER_PREPUSH_SELECT_BUDGET:-0}" = "1" ] && [ "${1:-}" != "--prepush-budgeted" ]; then
  if [ "$full_unit_suite" = "1" ]; then
    start_budgeted_run 5400
  else
    start_budgeted_run 1800
  fi
fi

if [ "${#isolated_pytest_files[@]}" -gt 0 ]; then
  for isolated_test in "${isolated_pytest_files[@]}"; do
    if [ "${#pytest_unit_cmd[@]}" -gt 0 ]; then
      pytest_unit_cmd+=("--ignore=$isolated_test")
    fi
  done
fi
if [ "$BRAINLAYER_PREPUSH" = "1" ] && [ "${#pytest_unit_cmd[@]}" -gt 0 ]; then
  for real_db_test in "${REAL_DB_TEST_FILES[@]}"; do
    if [ -f "$TEST_ROOT/$real_db_test" ]; then
      pytest_unit_cmd+=("--ignore=$TEST_ROOT/$real_db_test")
    fi
  done
fi

receipt_pending=""
if [ "${#pytest_unit_cmd[@]}" -gt 0 ]; then
  if [ "$full_unit_suite" = "1" ] && [ "$BRAINLAYER_PREPUSH" = "1" ] && [ -f "$ROOT_DIR/scripts/ci/full_suite_receipt.py" ]; then
    # Only the full unit invocation is reusable. Registration, isolated, Bun,
    # shell and the hook's release checks run on every invocation.
    receipt_python=(python3)
    if [ "$BRAINLAYER_USE_UV" = "1" ] && command -v uv >/dev/null 2>&1; then
      receipt_python=(uv run --extra dev python)
    fi
    helper="$ROOT_DIR/scripts/ci/full_suite_receipt.py"
    if [ "${2:-}" != "--receipt-gate" ]; then
      # The heavy-slot helper and selected deadline are already outside us.
      # Re-enter only this runner; never acquire another heavy slot/deadline.
      exec "${receipt_python[@]}" "$helper" --root "$ROOT_DIR" --mark "$UNIT_MARK_EXPR" --gate -- \
        pytest --timeout=300 --timeout-method=thread "${pytest_unit_cmd[@]:1}"
    fi
    # uv prepared the environment before coordination. Reuse that exact Python
    # for receipt helpers; recursively invoking uv would rewrite PATH again.
    receipt_python=("${4:-python3}")
    if [ "${3:-uncacheable}" != "uncacheable" ]; then
      receipt_lock_held=1
    fi
    receipt_pending="$(mktemp "${TMPDIR:-/tmp}/brainlayer-suite.XXXXXXXX")" || exit 1
    finish_receipt_gate() {
      local rc=$?
      local logs="$ROOT_DIR/.build.noindex/pytest/parts-${receipt_pending##*/}"
      if [ -d "$logs" ]; then
        ( exec 9>&-; "${receipt_python[@]}" -I -S "$ROOT_DIR/scripts/ci/local_suite.py" --finish-logs "$logs" "$rc" )
      fi
      rm -f "$receipt_pending"
    }
    trap finish_receipt_gate EXIT
    # The deadline reaps the group as soon as its shell exits. Both this shell
    # and the fd-closing subshell must wait for the supervisor's bounded cleanup.
    defer_receipt_stop() {
      trap 'exit 130' INT
      trap 'exit 143' TERM
      trap 'exit 129' HUP
    }
    receipt_tool() {
      defer_receipt_stop
      "${receipt_python[@]}" "$helper" --root "$ROOT_DIR" --mark "$UNIT_MARK_EXPR" \
        --pending "$receipt_pending" --expected "${receipt_expected:-uncacheable}" "$@"
    }
    receipt_expected="${3:-uncacheable}"
    defer_receipt_stop
    run_step "pytest unit suite" receipt_tool -- pytest --timeout=300 --timeout-method=thread "${pytest_unit_cmd[@]:1}"
    trap - INT TERM HUP
  else
    run_step "pytest unit suite" "${pytest_unit_cmd[@]}"
  fi
fi
run_step \
  "pytest MCP tool registration" \
  run_pytest "$TEST_ROOT/test_think_recall_integration.py::TestMCPToolCount" -v --tb=short

if [ "${#isolated_pytest_files[@]}" -gt 0 ]; then
  run_step \
    "pytest isolated eval and hook routing" \
    run_pytest "${isolated_pytest_files[@]}" -v --tb=short
else
  echo "==> pytest isolated eval and hook routing"
  echo "SKIP: no isolated pytest files found under $TEST_ROOT"
  echo
fi

bun_tests=()
while IFS= read -r test_file; do
  bun_tests+=("$test_file")
done < <(collect_bun_tests)

if [ "${#bun_tests[@]}" -gt 0 ]; then
  if command -v bun >/dev/null 2>&1; then
    run_step "bun test suite" bun test "${bun_tests[@]}"
  else
    echo "FAIL (1): bun not found but TypeScript tests exist under $TEST_ROOT"
    echo
    exit_status=$(( exit_status | 1 ))
  fi
else
  echo "==> bun test suite"
  echo "SKIP: no .test.ts files found under $TEST_ROOT"
  echo
fi

shell_tests=()
while IFS= read -r test_file; do
  shell_tests+=("$test_file")
done < <(collect_regression_shell_tests)

if [ "${#shell_tests[@]}" -gt 0 ]; then
  for shell_test in "${shell_tests[@]}"; do
    run_step "regression shell $(basename "$shell_test")" bash "$shell_test"
  done
else
  echo "==> regression shell suite"
  echo "SKIP: no regression shell scripts found under $TEST_ROOT"
  echo
fi

if [ "$exit_status" -ne 0 ]; then
  echo "BrainLayer test gate failed."
else
  echo "BrainLayer test gate passed."
  if [ -n "$receipt_pending" ]; then
    ( exec 9>&-; receipt_tool --finalize )
  fi
fi

exit "$exit_status"
