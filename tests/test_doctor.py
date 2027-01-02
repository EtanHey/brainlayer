from __future__ import annotations

import json
import os
import plistlib
import sqlite3
import subprocess
import sys
from contextlib import ExitStack, closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from brainlayer.vector_store import VectorStore
from tests._clock import patch_clock

# Repair (c): doctor backlog counts use archived_at, not archived/status twins.

NOW = datetime(2026, 6, 22, 12, 0, tzinfo=UTC)


def _loaded_launchctl(args: list[str]) -> SimpleNamespace:
    assert args[:2] == ["launchctl", "print"]
    return SimpleNamespace(returncode=0, stdout="", stderr="")


def _clean_git_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def _run_git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        env=_clean_git_env(),
        check=True,
    )
    return result.stdout.strip()


def _git_repo_with_two_commits(path: Path) -> tuple[str, str]:
    path.mkdir()
    _run_git(path, "init")
    _run_git(path, "config", "user.email", "brainlayer-tests@example.com")
    _run_git(path, "config", "user.name", "BrainLayer Tests")
    source = path / "src" / "brainlayer"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("__version__ = '1.5.3'\n", encoding="utf-8")
    (path / "pyproject.toml").write_text(
        '[project]\nname = "brainlayer"\nversion = "1.5.3"\n',
        encoding="utf-8",
    )
    marker = source / "deploy_marker.py"
    marker.write_text("VERSION = 'old'\n", encoding="utf-8")
    _run_git(path, "add", ".")
    _run_git(path, "commit", "-m", "old launch commit")
    old_commit = _run_git(path, "rev-parse", "HEAD")
    marker.write_text("VERSION = 'new'\n", encoding="utf-8")
    _run_git(path, "add", ".")
    _run_git(path, "commit", "-m", "new deployed commit")
    head_commit = _run_git(path, "rev-parse", "HEAD")
    return old_commit, head_commit


def _git_repo_with_diverged_commits(path: Path) -> tuple[str, str]:
    path.mkdir()
    _run_git(path, "init", "-b", "main")
    _run_git(path, "config", "user.email", "brainlayer-tests@example.com")
    _run_git(path, "config", "user.name", "BrainLayer Tests")
    package = path / "src" / "brainlayer"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("__version__ = '1.5.3'\n", encoding="utf-8")
    (path / "pyproject.toml").write_text(
        '[project]\nname = "brainlayer"\nversion = "1.5.3"\n',
        encoding="utf-8",
    )
    marker = path / "marker.txt"
    marker.write_text("base\n", encoding="utf-8")
    _run_git(path, "add", ".")
    _run_git(path, "commit", "-m", "base commit")
    _run_git(path, "checkout", "-b", "daemon-launch")
    marker.write_text("daemon launch\n", encoding="utf-8")
    _run_git(path, "add", ".")
    _run_git(path, "commit", "-m", "daemon launch commit")
    launch_commit = _run_git(path, "rev-parse", "HEAD")
    _run_git(path, "checkout", "main")
    marker.write_text("deployed head\n", encoding="utf-8")
    _run_git(path, "add", ".")
    _run_git(path, "commit", "-m", "deployed head commit")
    deployed_commit = _run_git(path, "rev-parse", "HEAD")
    return launch_commit, deployed_commit


def _write_daemon_provenance(
    provenance_dir: Path,
    *,
    label: str,
    repo_root: Path,
    launch_commit: str,
) -> None:
    provenance_dir.mkdir(parents=True, exist_ok=True)
    (provenance_dir / f"{label}.json").write_text(
        json.dumps(
            {
                "label": label,
                "repo_root": str(repo_root),
                "launch_commit": launch_commit,
                "launched_at": "2026-06-22T10:00:00+00:00",
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def test_launchd_install_and_verify_returns_true_when_label_is_loaded(tmp_path):
    from brainlayer.launchd_primitive import install_and_verify_launchagent

    plist_path = tmp_path / "com.example.loaded.plist"
    plist_path.write_text("<plist />", encoding="utf-8")
    commands: list[list[str]] = []

    def command_runner(args: list[str]) -> SimpleNamespace:
        commands.append(args)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    assert install_and_verify_launchagent(
        "com.example.loaded",
        plist_path,
        command_runner=command_runner,
    )
    assert ["launchctl", "bootstrap", f"gui/{os.getuid()}", str(plist_path)] in commands
    assert ["launchctl", "print", f"gui/{os.getuid()}/com.example.loaded"] in commands


def test_launchd_install_and_verify_raises_when_bootstrap_does_not_load_label(tmp_path):
    from brainlayer.launchd_primitive import LaunchdLabelNotLoadedError, install_and_verify_launchagent

    plist_path = tmp_path / "com.example.not-loaded.plist"
    plist_path.write_text("<plist />", encoding="utf-8")
    commands: list[list[str]] = []

    def command_runner(args: list[str]) -> SimpleNamespace:
        commands.append(args)
        if args[:2] == ["launchctl", "print"]:
            return SimpleNamespace(returncode=113, stdout="", stderr="Could not find service")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    try:
        install_and_verify_launchagent(
            "com.example.not-loaded",
            plist_path,
            command_runner=command_runner,
        )
    except LaunchdLabelNotLoadedError as exc:
        assert exc.label == "com.example.not-loaded"
        assert exc.plist_path == plist_path
        assert "not loaded after bootstrap" in str(exc)
    else:
        raise AssertionError("install_and_verify_launchagent returned success for an unloaded label")

    assert ["launchctl", "bootstrap", f"gui/{os.getuid()}", str(plist_path)] in commands
    assert ["launchctl", "print", f"gui/{os.getuid()}/com.example.not-loaded"] in commands


def test_launchd_install_and_verify_rejects_malformed_command_runner_result(tmp_path):
    from brainlayer.launchd_primitive import LaunchdCommandError, install_and_verify_launchagent

    plist_path = tmp_path / "com.example.malformed.plist"
    plist_path.write_text("<plist />", encoding="utf-8")

    try:
        install_and_verify_launchagent(
            "com.example.malformed",
            plist_path,
            command_runner=lambda _args: object(),
        )
    except LaunchdCommandError as exc:
        assert exc.reason == "launchctl_command_failed"
        assert exc.returncode == 1
    else:
        raise AssertionError("malformed command_runner result was treated as launchctl success")


def test_launchd_install_and_verify_accepts_loaded_label_after_bootstrap_already_loaded(tmp_path):
    from brainlayer.launchd_primitive import install_and_verify_launchagent

    plist_path = tmp_path / "com.example.race.plist"
    plist_path.write_text("<plist />", encoding="utf-8")

    def command_runner(args: list[str]) -> SimpleNamespace:
        if args[:2] == ["launchctl", "bootstrap"]:
            return SimpleNamespace(returncode=37, stdout="", stderr="service already bootstrapped")
        if args[:2] == ["launchctl", "print"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    assert install_and_verify_launchagent(
        "com.example.race",
        plist_path,
        command_runner=command_runner,
    )


def test_launchd_install_and_verify_preserves_deliberately_disabled_label(tmp_path):
    from brainlayer.launchd_primitive import LaunchdLabelDisabledError, install_and_verify_launchagent

    plist_path = tmp_path / "com.example.disabled.plist"
    plist_path.write_text("<plist />", encoding="utf-8")
    commands: list[list[str]] = []

    def command_runner(args: list[str]) -> SimpleNamespace:
        commands.append(args)
        if args[:2] == ["launchctl", "print-disabled"]:
            return SimpleNamespace(
                returncode=0,
                stdout='disabled services = {\n\t"com.example.disabled" => true\n}\n',
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with pytest.raises(LaunchdLabelDisabledError, match="explicitly disabled"):
        install_and_verify_launchagent(
            "com.example.disabled",
            plist_path,
            command_runner=command_runner,
        )
    assert not [command for command in commands if command[:2] == ["launchctl", "enable"]]
    assert not [command for command in commands if command[:2] == ["launchctl", "bootstrap"]]


def test_launchd_label_loaded_does_not_use_unscoped_list_fallback():
    from brainlayer.launchd_primitive import is_launchd_label_loaded

    commands: list[list[str]] = []

    def command_runner(args: list[str]) -> SimpleNamespace:
        commands.append(args)
        if args[:2] == ["launchctl", "list"]:
            return SimpleNamespace(returncode=0, stdout="com.example.ambiguous\n", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="unexpected launchctl failure")

    assert is_launchd_label_loaded("com.example.ambiguous", command_runner=command_runner) is None
    assert ["launchctl", "list", "com.example.ambiguous"] not in commands


def _hotlane_ps() -> str:
    return "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 128\n"


def _insert_chunk(
    store: VectorStore,
    chunk_id: str,
    *,
    content: str | None = None,
    created_at: str = "2026-06-22T10:00:00+00:00",
) -> None:
    text = content or f"doctor fixture content {chunk_id}"
    cursor = store.conn.cursor()
    cursor.execute(
        """
        INSERT INTO chunks (
            id, content, metadata, source_file, project, content_type,
            value_type, char_count, source, created_at, enriched_at, enrich_status,
            summary, tags, importance, chunk_origin, seen_count, last_seen_at,
            content_class
        ) VALUES (?, ?, '{}', 'doctor-fixture.jsonl', 'doctor-fixture', 'note',
            'HIGH', ?, 'test', ?, NULL, NULL,
            NULL, NULL, NULL, 'raw', 1, ?,
            'human-authored')
        """,
        (chunk_id, text, len(text), created_at, created_at),
    )


def _insert_vector(store: VectorStore, chunk_id: str, first: float) -> None:
    store._upsert_chunk_vector(store.conn.cursor(), chunk_id, [first] + [0.0] * 1023)


def _build_db(path: Path, *, missing_recent_vector: bool = False, fts_desync: bool = False) -> None:
    store = VectorStore(path)
    try:
        _insert_chunk(store, "doctor-healthy-1", content="doctor alpha healthy searchable content")
        _insert_chunk(store, "doctor-healthy-2", content="doctor beta healthy searchable content")
        _insert_vector(store, "doctor-healthy-1", 1.0)
        _insert_vector(store, "doctor-healthy-2", 2.0)
        if missing_recent_vector:
            _insert_chunk(
                store,
                "doctor-recent-missing-vector",
                content="doctor recent chunk with no vector should fail the D2 gate",
            )
        if fts_desync:
            store.conn.cursor().execute("DELETE FROM chunks_fts WHERE chunk_id = 'doctor-healthy-1'")
        store.conn.cursor().execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        store.close()


def _add_enrichment_backlog(path: Path) -> None:
    store = VectorStore(path)
    try:
        _insert_chunk(
            store,
            "doctor-enrichment-backlog",
            content="doctor enrichment backlog content long enough to require realtime Gemini enrichment",
        )
        _insert_vector(store, "doctor-enrichment-backlog", 3.0)
        store.conn.cursor().execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        store.close()


def _write_drain_health(path: Path, *, updated_at: datetime, drained_total: int = 0) -> None:
    path.write_text(
        json.dumps(
            {
                "drain_cycles": 3,
                "drained_total": drained_total,
                "updated_at": updated_at.isoformat(),
            }
        ),
        encoding="utf-8",
    )


def _write_daily_cap_reached(cost_dir: Path, *, now: datetime, spent_usd: float = 5.0) -> None:
    cost_dir.mkdir(parents=True, exist_ok=True)
    (cost_dir / "enrich-daily-cost.json").write_text(
        json.dumps({"date": now.astimezone().date().isoformat(), "spent_usd": spent_usd}),
        encoding="utf-8",
    )


def _write_corrupt_daily_cap_counter(cost_dir: Path) -> None:
    cost_dir.mkdir(parents=True, exist_ok=True)
    (cost_dir / "enrich-daily-cost.json").write_text('{"date": ', encoding="utf-8")


def _write_invalid_spent_daily_cap_counter(cost_dir: Path, *, now: datetime, spent_usd: object = "oops") -> None:
    cost_dir.mkdir(parents=True, exist_ok=True)
    (cost_dir / "enrich-daily-cost.json").write_text(
        json.dumps({"date": now.astimezone().date().isoformat(), "spent_usd": spent_usd}),
        encoding="utf-8",
    )


def _doctor_config(tmp_path: Path, db_path: Path):
    from brainlayer.doctor import DoctorConfig

    queue_dir = tmp_path / "queue"
    queue_dir.mkdir()
    watcher_health_path = tmp_path / "watcher-health.json"
    drain_health_path = tmp_path / "drain-health.json"
    watcher_health_path.write_text(json.dumps({"poll_count": 12}), encoding="utf-8")
    drain_health_path.write_text(json.dumps({"drained_total": 34}), encoding="utf-8")
    return DoctorConfig(
        db_path=db_path,
        queue_dir=queue_dir,
        watcher_health_path=watcher_health_path,
        drain_health_path=drain_health_path,
        pause_sentinel_path=tmp_path / "pause.sentinel",
        deploy_provenance_dir=tmp_path / "daemon-provenance",
        queue_movement_sample_seconds=0,
        version_check_enabled=False,
        mcp_config_check_enabled=False,
    )


@pytest.mark.parametrize("mode", ["dev", "shadow", "missing", "empty", "unexpected"])
def test_run_doctor_exits_zero_on_healthy_fixture(tmp_path, monkeypatch, mode):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "healthy.db"
    _build_db(db_path)
    shadow = mode == "shadow"
    if mode != "dev":
        from brainlayer import doctor

        script = tmp_path / "brainlayer"
        script.write_text("#!/bin/sh\n")
        script.chmod(0o755 if shadow else 0o644)
        if mode == "empty":
            script.unlink()
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.setattr(doctor.sys, "prefix", str(tmp_path / "Cellar/brainlayer/1.5.45/libexec/venv"))
        if mode == "unexpected":

            def fail_probe(_result):
                raise RuntimeError("probe surprise")

            monkeypatch.setattr(doctor, "_probe_cli_path_shadow", fail_probe)

    result = run_doctor(
        _doctor_config(tmp_path, db_path),
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.chunk_count > 0
    assert result.recent_unvectored_chunks == 0
    assert result.missing_vectors == 0
    assert not any(i.code in {"recent_unvectored_chunks", "vector_parity_gap"} for i in result.issues)
    if mode == "dev":
        assert result.cli_path_shadow["state"] == "skipped"
    if mode == "unexpected":
        assert result.cli_path_shadow["reason"] == "RuntimeError: probe surprise"
    if mode in {"missing", "empty", "unexpected"}:
        assert any(i.severity == "warning" and i.code.startswith("cli_path_shadow") for i in result.issues)
    assert result.exit_code == int(shadow)
    assert result.ok is (not shadow)
    assert bool([i for i in result.issues if i.code == "cli_path_shadow" and i.severity == "fatal"]) is shadow


def test_spotlight_exclusion_issue_warns_for_unmarked_db_directory(tmp_path):
    from brainlayer import doctor

    db_path = tmp_path / "data" / "brainlayer.db"
    db_path.parent.mkdir()

    issue = doctor._spotlight_exclusion_issue(db_path)

    assert issue is not None
    assert issue.code == "spotlight_indexing_enabled"
    assert issue.severity == "warning"
    assert issue.details["data_dir"] == str(db_path.parent)
    assert issue.details["marker"] == ".metadata_never_index"


def test_spotlight_exclusion_issue_accepts_marker_on_data_directory(tmp_path):
    from brainlayer import doctor

    db_path = tmp_path / "data" / "brainlayer.db"
    db_path.parent.mkdir()
    (db_path.parent / ".metadata_never_index").touch()

    assert doctor._spotlight_exclusion_issue(db_path) is None


def test_spotlight_exclusion_issue_reports_path_check_failure(tmp_path, monkeypatch):
    from brainlayer import doctor

    monkeypatch.setattr(
        doctor,
        "is_spotlight_excluded",
        lambda _path: (_ for _ in ()).throw(RuntimeError("symlink loop")),
    )

    issue = doctor._spotlight_exclusion_issue(tmp_path / "brainlayer.db")

    assert issue is not None
    assert issue.code == "spotlight_exclusion_check_failed"
    assert issue.severity == "warning"


@pytest.mark.parametrize(("platform", "expected"), [("darwin", True), ("linux", False)])
def test_doctor_config_defaults_spotlight_check_by_platform(tmp_path, monkeypatch, platform, expected):
    from brainlayer import doctor

    monkeypatch.setattr(doctor.sys, "platform", platform)

    config = doctor.DoctorConfig(db_path=tmp_path / "brainlayer.db")

    assert config.spotlight_check_enabled is expected


def test_run_doctor_reports_unexcluded_data_directory_as_warning(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "unexcluded" / "healthy.db"
    db_path.parent.mkdir()
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    config.spotlight_check_enabled = True

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    issue = next(issue for issue in result.issues if issue.code == "spotlight_indexing_enabled")
    assert issue.severity == "warning"
    assert result.exit_code == 0


def test_poisoned_db_env_falls_back_and_doctor_reports_configuration_error(tmp_path, monkeypatch, caplog):
    import brainlayer.config as runtime_config
    from brainlayer.doctor import run_doctor

    env_file = tmp_path / "brainlayer.env"
    env_file.write_text(
        "BRAINLAYER_DB=/first/brainlayer.db\nBRAINLAYER_DB=/second/brainlayer.db\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("BRAINLAYER_DB", raising=False)
    monkeypatch.setattr(runtime_config, "get_user_env_path", lambda: env_file)
    monkeypatch.setattr(runtime_config, "_brainlayer_db_config_error", None, raising=False)

    assert runtime_config.load_brainlayer_env() == {}
    assert "BRAINLAYER_DB" not in os.environ
    assert "falling back to the canonical database" in caplog.text

    db_path = tmp_path / "canonical" / "brainlayer.db"
    db_path.parent.mkdir()
    _build_db(db_path)
    result = run_doctor(
        _doctor_config(tmp_path, db_path),
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    issue = next(issue for issue in result.issues if issue.code == "brainlayer_db_config_invalid")
    assert issue.severity == "fatal"
    assert "duplicate valid BRAINLAYER_DB assignments" in issue.details["error"]
    assert result.exit_code == 1


def test_run_doctor_reports_unavailable_process_snapshot_without_false_daemon_death(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "healthy.db"
    _build_db(db_path)

    result = run_doctor(
        _doctor_config(tmp_path, db_path),
        ps_output_fn=lambda: None,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    issue_codes = {issue.code for issue in result.issues}
    assert result.exit_code == 1
    assert result.ok is False
    assert "process_snapshot_failed" in issue_codes
    assert "hotlane_dead" not in issue_codes


def test_run_doctor_can_skip_roundtrip_probe_for_bounded_status_gate(tmp_path, monkeypatch):
    import brainlayer.doctor as doctor

    db_path = tmp_path / "healthy-read-mostly.db"
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    config.roundtrip_probe_enabled = False

    def fail_roundtrip(*_args, **_kwargs):
        raise AssertionError("bounded status doctor must not run the write roundtrip probe")

    monkeypatch.setattr(doctor, "_roundtrip_probe", fail_roundtrip)

    result = doctor.run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert result.roundtrip_latency_seconds is None
    assert not [issue for issue in result.issues if issue.code == "roundtrip_vector_probe_failed"]


@pytest.mark.parametrize("source_checkout", [False, True])
def test_run_doctor_fails_loudly_when_brainbar_version_check_fails(tmp_path, monkeypatch, source_checkout):
    monkeypatch.setattr("brainlayer.doctor._running_from_source_checkout", lambda: source_checkout)
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "healthy.db"
    _build_db(db_path)
    version_check = tmp_path / "brainlayer-version-check.sh"
    version_check.write_text(
        "#!/usr/bin/env bash\necho '[brainlayer-version-check] ERROR: cask drift' >&2\nexit 1\n",
        encoding="utf-8",
    )
    version_check.chmod(0o755)
    config = _doctor_config(tmp_path, db_path)
    config.version_check_enabled = True
    config.version_check_path = version_check

    def command_runner(args: list[str]) -> SimpleNamespace:
        if args[:2] == ["launchctl", "print"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        from brainlayer import __version__, doctor

        expected = ["bash", str(version_check)]
        if not source_checkout:
            expected.extend(["--installed", __version__, str(doctor.INSTALLED_BRAINBAR_INFO_PLIST), sys.executable])
        assert args == expected
        return SimpleNamespace(returncode=1, stdout="", stderr="[brainlayer-version-check] ERROR: cask drift\n")

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=command_runner,
        now_fn=lambda: NOW,
    )

    issue = next((issue for issue in result.issues if issue.code == "brainbar_version_check_failed"), None)
    assert issue is not None
    assert result.exit_code == (0 if source_checkout else 1)
    assert result.ok is source_checkout
    assert issue.severity == ("info" if source_checkout else "fatal")
    assert "cask drift" in issue.message


def test_run_doctor_warns_when_brainbar_version_check_script_is_missing(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "healthy.db"
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    config.version_check_enabled = True
    config.version_check_path = tmp_path / "missing-version-check.sh"

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    issue = next(issue for issue in result.issues if issue.code == "brainbar_version_check_missing")
    assert issue.severity == "warning"
    assert result.exit_code == 0
    assert result.ok is True


@pytest.mark.parametrize("source_checkout", [False, True])
def test_run_doctor_reports_brainbar_version_check_runner_exception(tmp_path, monkeypatch, source_checkout):
    monkeypatch.setattr("brainlayer.doctor._running_from_source_checkout", lambda: source_checkout)
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "healthy.db"
    _build_db(db_path)
    version_check = tmp_path / "brainlayer-version-check.sh"
    version_check.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    version_check.chmod(0o755)
    config = _doctor_config(tmp_path, db_path)
    config.version_check_enabled = True
    config.version_check_path = version_check

    def command_runner(args: list[str]) -> SimpleNamespace:
        if args[:2] == ["launchctl", "print"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        from brainlayer import __version__, doctor

        expected = ["bash", str(version_check)]
        if not source_checkout:
            expected.extend(["--installed", __version__, str(doctor.INSTALLED_BRAINBAR_INFO_PLIST), sys.executable])
        assert args == expected
        raise RuntimeError("runner unavailable")

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=command_runner,
        now_fn=lambda: NOW,
    )

    issue = next((issue for issue in result.issues if issue.code == "brainbar_version_check_failed"), None)
    assert issue is not None
    assert issue.severity == ("info" if source_checkout else "fatal")
    assert result.exit_code == (0 if source_checkout else 1)
    assert "runner unavailable" in issue.message


def test_roundtrip_probe_ignores_projectless_keyword_competitors(tmp_path):
    from brainlayer.doctor import _roundtrip_probe

    db_path = tmp_path / "roundtrip-projectless-competitor.db"
    store = VectorStore(db_path)
    try:
        competitor_id = "projectless-keyword-competitor"
        content = "no keyword match for brainlayer doctor probe projectless competing memory"
        created_at = NOW.isoformat()
        cursor = store.conn.cursor()
        cursor.execute(
            """
            INSERT INTO chunks (
                id, content, metadata, source_file, project, content_type,
                value_type, char_count, source, tags, summary, created_at,
                enriched_at, enrich_status, chunk_origin, seen_count, last_seen_at,
                content_class
            ) VALUES (?, ?, '{}', 'brainbar-store', NULL, 'user_message',
                'HIGH', ?, 'mcp', ?, ?, ?, NULL, NULL, 'raw', 1, ?,
                'operational')
            """,
            (
                competitor_id,
                content,
                len(content),
                json.dumps(["doctor-probe"]),
                content,
                created_at,
                created_at,
            ),
        )
        store._upsert_chunk_vector(cursor, competitor_id, [1.0] + [0.0] * 1023)
        store.conn.cursor().execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        store.close()

    ok, _latency, reason = _roundtrip_probe(db_path, timeout_seconds=2.0)

    assert ok is True, reason


def test_roundtrip_probe_reports_writer_conflict_without_traceback(tmp_path, monkeypatch):
    from brainlayer import doctor

    class BusyVectorStore:
        def __init__(self, _db_path):
            raise RuntimeError("another writer is using brainlayer.db")

    monkeypatch.setattr(doctor, "open_writer_store", BusyVectorStore)

    ok, _latency, reason = doctor._roundtrip_probe(tmp_path / "busy.db", timeout_seconds=0.1)

    assert ok is False
    assert "another writer is using brainlayer.db" in reason


def test_roundtrip_probe_retries_transient_writer_conflict(tmp_path, monkeypatch):
    from brainlayer import doctor

    db_path = tmp_path / "roundtrip-transient-writer.db"
    _build_db(db_path)
    open_writer = doctor.open_writer_store
    attempts = 0

    def transient_busy(db_path):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("another writer is using brainlayer.db (pid 123)")
        return open_writer(db_path)

    monkeypatch.setattr(doctor, "open_writer_store", transient_busy)

    ok, _latency, reason = doctor._roundtrip_probe(db_path, timeout_seconds=2.0)

    assert ok is True, reason
    assert attempts == 2


def test_roundtrip_probe_attempts_search_after_slow_setup(tmp_path, monkeypatch):
    from brainlayer import doctor

    class FakeCursor:
        def __init__(self, store):
            self.store = store
            self._rows = []

        def execute(self, sql, params=()):
            if "PRAGMA table_info" in sql:
                from brainlayer.chunk_write import CANONICAL_INSERT_COLUMNS

                self._rows = [(index, name) for index, name in enumerate(sorted(CANONICAL_INSERT_COLUMNS))]
                return self
            if "INSERT INTO chunks" in sql:
                self.store.chunk_id = params[0]
            self._rows = []
            return self

        def __iter__(self):
            return iter(self._rows)

    class FakeConnection:
        def __init__(self, store):
            self.store = store

        def cursor(self):
            return FakeCursor(self.store)

    class SlowSetupStore:
        def __init__(self, _db_path):
            self.conn = FakeConnection(self)
            self.chunk_id = None

        def _upsert_chunk_vector(self, _cursor, _chunk_id, _embedding):
            return None

        def hybrid_search(self, **_kwargs):
            return {"ids": [[self.chunk_id]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        def close(self):
            return None

    ticks = iter([0.0, 3.0, 3.1])
    monkeypatch.setattr(doctor, "open_writer_store", SlowSetupStore)
    patch_clock(monkeypatch, doctor, monotonic=lambda: next(ticks, 3.1))

    ok, _latency, reason = doctor._roundtrip_probe(tmp_path / "slow-setup.db", timeout_seconds=2.0)

    assert ok is True, reason


def test_run_doctor_stays_silent_when_loaded_daemon_launch_commit_matches_head(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "deploy-drift-current.db"
    repo_root = tmp_path / "repo-current"
    _build_db(db_path)
    _old_commit, head_commit = _git_repo_with_two_commits(repo_root)
    provenance_dir = tmp_path / "daemon-provenance"
    _write_daemon_provenance(
        provenance_dir,
        label="com.brainlayer.drain",
        repo_root=repo_root,
        launch_commit=head_commit,
    )
    config = _doctor_config(tmp_path, db_path)
    config.deploy_provenance_dir = provenance_dir
    config.deploy_drift_labels = ("com.brainlayer.drain",)

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.ok is True
    assert not [issue for issue in result.issues if issue.code == "deploy_drift"]


def test_deploy_drift_treats_legacy_packaged_identity_as_unverifiable(tmp_path):
    from brainlayer.deploy_drift import detect_deploy_drift

    homebrew_root = tmp_path / "homebrew"
    old_homebrew_commit, _new_homebrew_commit = _git_repo_with_two_commits(homebrew_root)
    package_root = homebrew_root / "Cellar" / "brainlayer" / "1.5.2" / "libexec" / "site-packages"
    package_root.mkdir(parents=True)
    provenance_dir = tmp_path / "daemon-provenance"
    _write_daemon_provenance(
        provenance_dir,
        label="com.brainlayer.drain",
        repo_root=package_root,
        launch_commit=old_homebrew_commit,
    )

    finding = detect_deploy_drift("com.brainlayer.drain", provenance_dir)

    assert finding is not None
    assert finding.identity_kind == "release_version"
    assert finding.drift_status == "release_identity_missing"


def test_deploy_drift_uses_release_version_for_packaged_install(tmp_path):
    from brainlayer import __version__
    from brainlayer.deploy_drift import detect_deploy_drift

    homebrew_root = tmp_path / "homebrew"
    old_homebrew_commit, _new_homebrew_commit = _git_repo_with_two_commits(homebrew_root)
    package_root = homebrew_root / "Cellar" / "brainlayer" / "1.5.1" / "libexec" / "site-packages"
    package_root.mkdir(parents=True)
    provenance_dir = tmp_path / "daemon-provenance"
    _write_daemon_provenance(
        provenance_dir,
        label="com.brainlayer.drain",
        repo_root=package_root,
        launch_commit=old_homebrew_commit,
    )
    provenance_path = provenance_dir / "com.brainlayer.drain.json"
    payload = json.loads(provenance_path.read_text(encoding="utf-8"))
    payload["artifact_version"] = "1.5.1"
    provenance_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    finding = detect_deploy_drift("com.brainlayer.drain", provenance_dir)

    assert finding is not None
    assert finding.to_context()["identity_kind"] == "release_version"
    assert finding.to_context()["launch_version"] == "1.5.1"
    assert finding.to_context()["deployed_version"] == __version__


def test_deploy_drift_reports_packaged_provenance_without_release_identity(tmp_path):
    from brainlayer.deploy_drift import detect_deploy_drift

    package_root = tmp_path / "Cellar" / "brainlayer" / "1.5.2" / "libexec" / "site-packages"
    package_root.mkdir(parents=True)
    provenance_dir = tmp_path / "daemon-provenance"
    _write_daemon_provenance(
        provenance_dir,
        label="com.brainlayer.drain",
        repo_root=package_root,
        launch_commit="legacy-writer-commit",
    )

    finding = detect_deploy_drift("com.brainlayer.drain", provenance_dir)

    assert finding is not None
    assert finding.identity_kind == "release_version"
    assert finding.drift_status == "release_identity_missing"


def test_real_provenance_writer_uses_release_identity_inside_unrelated_homebrew_checkout(tmp_path):
    from brainlayer import __version__
    from brainlayer.deploy_drift import detect_deploy_drift, record_deploy_provenance_for_label

    homebrew_root = tmp_path / "homebrew"
    homebrew_root.mkdir()
    _run_git(homebrew_root, "init")
    _run_git(homebrew_root, "config", "user.email", "brainlayer-tests@example.com")
    _run_git(homebrew_root, "config", "user.name", "BrainLayer Tests")
    brainlayer_bin = homebrew_root / "bin" / "brainlayer"
    brainlayer_bin.parent.mkdir()
    brainlayer_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    _run_git(homebrew_root, "add", ".")
    _run_git(homebrew_root, "commit", "-m", "homebrew baseline")
    plist_path = tmp_path / "com.example.packaged.plist"
    with plist_path.open("wb") as handle:
        plistlib.dump(
            {"Label": "com.example.packaged", "ProgramArguments": [str(brainlayer_bin), "serve"]},
            handle,
        )
    provenance_dir = tmp_path / "daemon-provenance"

    provenance_path = record_deploy_provenance_for_label(
        label="com.example.packaged",
        plist_path=plist_path,
        provenance_dir=provenance_dir,
    )
    payload = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert payload["artifact_version"] == __version__
    assert "launch_commit" not in payload
    payload["artifact_version"] = "1.5.2"
    provenance_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    finding = detect_deploy_drift("com.example.packaged", provenance_dir)

    assert finding is not None
    assert finding.identity_kind == "release_version"
    assert finding.launch_version == "1.5.2"
    assert finding.deployed_version == __version__


def test_run_doctor_reports_issue_emits_alarm_and_continues_for_stale_daemon(tmp_path, monkeypatch):
    from brainlayer import doctor

    db_path = tmp_path / "deploy-drift-stale.db"
    repo_root = tmp_path / "repo-stale"
    _build_db(db_path)
    old_commit, head_commit = _git_repo_with_two_commits(repo_root)
    provenance_dir = tmp_path / "daemon-provenance"
    _write_daemon_provenance(
        provenance_dir,
        label="com.brainlayer.drain",
        repo_root=repo_root,
        launch_commit=old_commit,
    )
    config = _doctor_config(tmp_path, db_path)
    config.deploy_provenance_dir = provenance_dir
    config.deploy_drift_labels = ("com.brainlayer.drain",)

    emitted = []
    monkeypatch.setattr(doctor, "emit_alarm", emitted.append)

    result = doctor.run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    issue = next(issue for issue in result.issues if issue.code == "deploy_drift")
    assert issue.severity == "fatal"
    assert issue.message == "daemon com.brainlayer.drain running stale code, redeploy needed"
    assert issue.details["label"] == "com.brainlayer.drain"
    assert issue.details["launch_commit"] == old_commit
    assert issue.details["deployed_commit"] == head_commit
    assert result.hotlane_running is True
    assert result.exit_code == 1
    assert len(emitted) == 1
    assert emitted[0].code == "deploy_drift"
    assert emitted[0].context == issue.details


def test_run_doctor_ignores_deploy_drift_when_only_offline_reembed_utility_changed(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "deploy-drift-reembed-only.db"
    repo_root = tmp_path / "repo-reembed-only"
    _build_db(db_path)
    repo_root.mkdir()
    _run_git(repo_root, "init")
    _run_git(repo_root, "config", "user.email", "brainlayer-tests@example.com")
    _run_git(repo_root, "config", "user.name", "BrainLayer Tests")
    (repo_root / "README.md").write_text("base\n", encoding="utf-8")
    package = repo_root / "src" / "brainlayer"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("__version__ = '1.5.3'\n", encoding="utf-8")
    (repo_root / "pyproject.toml").write_text(
        '[project]\nname = "brainlayer"\nversion = "1.5.3"\n',
        encoding="utf-8",
    )
    _run_git(repo_root, "add", ".")
    _run_git(repo_root, "commit", "-m", "daemon launch commit")
    launch_commit = _run_git(repo_root, "rev-parse", "HEAD")
    reembed_path = repo_root / "src" / "brainlayer" / "reembed_backfill.py"
    reembed_path.parent.mkdir(parents=True, exist_ok=True)
    reembed_path.write_text("DRY_RUN_READONLY = True\n", encoding="utf-8")
    deploy_drift_path = repo_root / "src" / "brainlayer" / "deploy_drift.py"
    deploy_drift_path.write_text("STATUS_ONLY = True\n", encoding="utf-8")
    test_path = repo_root / "tests" / "test_reembed_backfill.py"
    test_path.parent.mkdir(parents=True)
    test_path.write_text("def test_reembed():\n    assert True\n", encoding="utf-8")
    _run_git(repo_root, "add", ".")
    _run_git(repo_root, "commit", "-m", "offline reembed utility changed")
    provenance_dir = tmp_path / "daemon-provenance"
    _write_daemon_provenance(
        provenance_dir,
        label="com.brainlayer.enrichment",
        repo_root=repo_root,
        launch_commit=launch_commit,
    )
    config = _doctor_config(tmp_path, db_path)
    config.deploy_provenance_dir = provenance_dir
    config.deploy_drift_labels = ("com.brainlayer.enrichment",)

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.ok is True
    assert not [issue for issue in result.issues if issue.code == "deploy_drift"]


def test_deploy_drift_git_shellouts_ignore_inherited_git_env(tmp_path, monkeypatch):
    from brainlayer.doctor import run_doctor

    parent_repo = tmp_path / "parent-repo"
    _old_parent, _head_parent = _git_repo_with_two_commits(parent_repo)
    repo_root = tmp_path / "repo-stale-with-poisoned-env"
    db_path = tmp_path / "deploy-drift-poisoned-env.db"
    _build_db(db_path)
    old_commit, head_commit = _git_repo_with_two_commits(repo_root)
    provenance_dir = tmp_path / "daemon-provenance"
    _write_daemon_provenance(
        provenance_dir,
        label="com.brainlayer.drain",
        repo_root=repo_root,
        launch_commit=old_commit,
    )
    config = _doctor_config(tmp_path, db_path)
    config.deploy_provenance_dir = provenance_dir
    config.deploy_drift_labels = ("com.brainlayer.drain",)
    monkeypatch.setenv("GIT_DIR", str(parent_repo / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(parent_repo))

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    issue = next(issue for issue in result.issues if issue.code == "deploy_drift")
    assert issue.details["launch_commit"] == old_commit
    assert issue.details["deployed_commit"] == head_commit


def test_run_doctor_reports_diverged_deploy_drift_without_aborting(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "deploy-drift-diverged.db"
    repo_root = tmp_path / "repo-diverged"
    _build_db(db_path)
    launch_commit, deployed_commit = _git_repo_with_diverged_commits(repo_root)
    provenance_dir = tmp_path / "daemon-provenance"
    _write_daemon_provenance(
        provenance_dir,
        label="com.brainlayer.drain",
        repo_root=repo_root,
        launch_commit=launch_commit,
    )
    config = _doctor_config(tmp_path, db_path)
    config.deploy_provenance_dir = provenance_dir
    config.deploy_drift_labels = ("com.brainlayer.drain",)

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    issue = next(issue for issue in result.issues if issue.code == "deploy_drift")
    assert issue.details["drift_status"] == "diverged"
    assert issue.details["launch_commit"] == launch_commit
    assert issue.details["deployed_commit"] == deployed_commit


def test_deploy_drift_check_contains_per_label_exceptions(tmp_path, monkeypatch):
    from brainlayer import doctor

    result = doctor.DoctorResult(checked_at=NOW.isoformat(), ok=True, exit_code=0)
    monkeypatch.setattr(doctor, "is_launchd_label_loaded", lambda _label, command_runner: True)

    checked: list[str] = []

    def fail_one_label(label: str, _provenance_dir: Path):
        checked.append(label)
        if label == "com.brainlayer.drain":
            raise RuntimeError("corrupt deploy provenance")
        return None

    monkeypatch.setattr(doctor, "detect_deploy_drift", fail_one_label)

    doctor._check_deploy_drift(
        result,
        labels=("com.brainlayer.drain", "com.brainlayer.watch"),
        provenance_dir=tmp_path,
        command_runner=_loaded_launchctl,
    )

    issue = next(issue for issue in result.issues if issue.code == "deploy_drift_check_failed")
    assert issue.severity == "fatal"
    assert issue.details["label"] == "com.brainlayer.drain"
    assert "corrupt deploy provenance" in issue.details["exception"]
    assert checked == ["com.brainlayer.drain", "com.brainlayer.watch"]
    assert len(result.issues) == 1


def test_deploy_drift_alarm_context_redacts_home_paths() -> None:
    from brainlayer.doctor import _redact_home_paths

    home = Path.home()
    context = {
        "repo_root": str(home / "Gits" / "brainlayer"),
        "provenance_path": str(home / ".local" / "share" / "brainlayer" / "daemon-provenance.json"),
        "label": "com.brainlayer.drain",
    }

    assert _redact_home_paths(context) == {
        "repo_root": "~/Gits/brainlayer",
        "provenance_path": "~/.local/share/brainlayer/daemon-provenance.json",
        "label": "com.brainlayer.drain",
    }
    assert context["repo_root"] == str(home / "Gits" / "brainlayer")


def test_brainbar_changed_for_deploy_detects_brainbar_changes_since_launch(tmp_path):
    from brainlayer.deploy_drift import brainbar_changed_for_deploy

    repo_root = tmp_path / "repo-brainbar"
    old_commit, _head_commit = _git_repo_with_two_commits(repo_root)
    brainbar_file = repo_root / "brain-bar" / "Sources" / "BrainBar" / "Marker.swift"
    brainbar_file.parent.mkdir(parents=True)
    brainbar_file.write_text("let marker = 1\n", encoding="utf-8")
    _run_git(repo_root, "add", ".")
    _run_git(repo_root, "commit", "-m", "brainbar source changed")
    provenance_dir = tmp_path / "daemon-provenance"
    _write_daemon_provenance(
        provenance_dir,
        label="com.brainlayer.watch",
        repo_root=repo_root,
        launch_commit=old_commit,
    )

    assert brainbar_changed_for_deploy(provenance_dir, repo_root=repo_root) is True


def test_brainbar_changed_for_deploy_ignores_non_brainbar_changes_since_launch(tmp_path):
    from brainlayer.deploy_drift import brainbar_changed_for_deploy

    repo_root = tmp_path / "repo-non-brainbar"
    old_commit, _head_commit = _git_repo_with_two_commits(repo_root)
    marker = repo_root / "src" / "brainlayer" / "deploy_marker.py"
    marker.write_text("VERSION = 'after-deploy'\n", encoding="utf-8")
    _run_git(repo_root, "add", ".")
    _run_git(repo_root, "commit", "-m", "python source changed")
    provenance_dir = tmp_path / "daemon-provenance"
    _write_daemon_provenance(
        provenance_dir,
        label="com.brainlayer.watch",
        repo_root=repo_root,
        launch_commit=old_commit,
    )

    assert brainbar_changed_for_deploy(provenance_dir, repo_root=repo_root) is False


def test_record_deploy_provenance_without_repo_root_preserves_release_identity(tmp_path):
    from brainlayer import __version__
    from brainlayer.deploy_drift import detect_deploy_drift, record_deploy_provenance_for_label

    plist_path = tmp_path / "com.example.no-repo.plist"
    with plist_path.open("wb") as handle:
        plistlib.dump({"Label": "com.example.no-repo", "ProgramArguments": ["/bin/echo", "hello"]}, handle)
    provenance_dir = tmp_path / "daemon-provenance"

    provenance_path = record_deploy_provenance_for_label(
        label="com.example.no-repo",
        plist_path=plist_path,
        provenance_dir=provenance_dir,
    )
    payload = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert payload["artifact_version"] == __version__
    assert "repo_root" not in payload
    assert "launch_commit" not in payload
    payload["artifact_version"] = "1.5.2"
    provenance_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    finding = detect_deploy_drift("com.example.no-repo", provenance_dir)

    assert finding is not None
    assert finding.identity_kind == "release_version"
    assert finding.repo_root is None


@pytest.mark.parametrize("plist_contents", [None, b"not a plist"])
def test_record_deploy_provenance_rejects_unreadable_plist(tmp_path, plist_contents):
    from brainlayer.deploy_drift import DeployProvenanceError, record_deploy_provenance_for_label

    plist_path = tmp_path / "com.example.invalid.plist"
    if plist_contents is not None:
        plist_path.write_bytes(plist_contents)
    provenance_dir = tmp_path / "daemon-provenance"

    with pytest.raises(DeployProvenanceError, match="could not read launchd plist"):
        record_deploy_provenance_for_label(
            label="com.example.invalid",
            plist_path=plist_path,
            provenance_dir=provenance_dir,
        )

    assert not (provenance_dir / "com.example.invalid.json").exists()


@pytest.mark.parametrize(
    "age_hours,grace_hours,severity",
    [(1 / 6, 6, "warning"), (6, 6, "warning"), (6.01, 6, "fatal"), (25, 6, "fatal"), (2, 1, "fatal")],
)
def test_run_doctor_embedding_lag_grace(tmp_path, age_hours, grace_hours, severity):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "missing-vector.db"
    _build_db(db_path, missing_recent_vector=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE chunks SET created_at = ? WHERE id NOT IN (SELECT id FROM chunk_vectors_rowids)",
            ((NOW - timedelta(hours=age_hours)).isoformat(),),
        )
    config = _doctor_config(tmp_path, db_path)
    config.embedding_grace_hours = grace_hours
    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == (1 if severity == "fatal" else 0)
    assert result.ok is (severity != "fatal")
    issues = {issue.code: issue for issue in result.issues}
    codes = ["vector_parity_gap"] + (["recent_unvectored_chunks"] if age_hours <= 24 else [])
    for code in codes:
        assert issues[code].severity == severity
        assert issues[code].details["oldest_age_hours"] == pytest.approx(age_hours)
        assert issues[code].details["count"] == 1
    assert result.recent_unvectored_chunks == (1 if age_hours <= 24 else 0)


def test_run_doctor_fails_loudly_when_required_launchd_label_is_not_loaded(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "launchd-not-loaded.db"
    _build_db(db_path)

    def command_runner(args: list[str]) -> SimpleNamespace:
        if args == ["launchctl", "print", f"gui/{os.getuid()}/com.brainlayer.watch"]:
            return SimpleNamespace(returncode=113, stdout="", stderr="Could not find service")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = run_doctor(
        _doctor_config(tmp_path, db_path),
        ps_output_fn=_hotlane_ps,
        command_runner=command_runner,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 1
    issue = next(issue for issue in result.issues if issue.code == "watch_unloaded")
    assert issue.severity == "fatal"
    assert issue.details["label"] == "com.brainlayer.watch"
    assert issue.details["target"] == f"gui/{os.getuid()}/com.brainlayer.watch"
    assert issue.details["reason"] == "not_loaded"


def test_run_doctor_reports_fts_desync_without_rebuilding(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "fts-desync.db"
    _build_db(db_path, fts_desync=True)

    result = run_doctor(
        _doctor_config(tmp_path, db_path),
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 1
    assert any(issue.code == "fts5_desync" for issue in result.issues)

    store = VectorStore(db_path)
    try:
        assert store.conn.cursor().execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 1
    finally:
        store.close()


def test_run_doctor_exits_nonzero_when_queue_backlog_is_not_moving(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "queue-stalled.db"
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    config.queue_warning_count = 1
    (config.queue_dir / "pending.jsonl").write_text('{"kind":"watcher_chunk"}\n', encoding="utf-8")

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 1
    assert {issue.code: issue.severity for issue in result.issues}["drain_liveness_stalled"] == "fatal"


def test_run_doctor_does_not_treat_recent_drain_heartbeat_as_queue_movement(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "queue-still-but-fresh.db"
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    config.queue_warning_count = 1
    (config.queue_dir / "pending.jsonl").write_text('{"kind":"watcher_chunk"}\n', encoding="utf-8")
    _write_drain_health(config.drain_health_path, updated_at=NOW - timedelta(minutes=2), drained_total=40)

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert {issue.code: issue.severity for issue in result.issues}["queue_not_moving_with_backlog"] == "warning"
    assert not [issue for issue in result.issues if issue.code == "drain_liveness_stalled"]


@pytest.mark.parametrize(
    ("kind", "paused", "stale", "expected_code"),
    [
        ("watcher_chunk", False, False, "drain_progress_stalled"),
        ("enrichment_update", True, False, "legacy_queue_held"),
        ("enrichment_update", True, True, "drain_liveness_stalled"),
    ],
)
def test_run_doctor_distinguishes_stalled_watcher_from_paused_enrichment(tmp_path, kind, paused, stale, expected_code):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "queue-progress.db"
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    (config.queue_dir / "queue.jsonl").write_text(json.dumps({"kind": kind}) + "\n", encoding="utf-8")
    if paused:
        config.pause_sentinel_path.write_text(json.dumps({"labels": ["com.brainlayer.enrichment"]}), encoding="utf-8")
    config.drain_health_path.write_text(
        json.dumps(
            {
                "drained_total": 40,
                "updated_at": (NOW - timedelta(minutes=10) if stale else NOW).isoformat(),
                "state": "drain_progress_stalled",
                "reason": "queue_count=1 oldest_age_seconds=600 last_progress_age_seconds=600",
            }
        ),
        encoding="utf-8",
    )

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    compat = json.loads((Path(__file__).parent / "fixtures/service-json-retirement-v1.json").read_text())
    payload = json.loads(json.dumps(result.to_dict()))
    assert set(payload) == set(compat["doctor_keys"])
    for key, value in compat["retained_for_one_release"]["doctor"].items():
        assert payload[key] is value
    codes = {item["code"] for item in payload["issues"]}
    assert codes.isdisjoint(compat["removed_codes"])
    assert codes.isdisjoint(compat["renamed_codes"])
    if paused and not stale:
        assert compat["renamed_codes"]["queue_paused_enrichment"] in codes

    issue = next(issue for issue in result.issues if issue.code == expected_code)
    assert issue.severity == ("warning" if paused and not stale else "fatal")
    if paused:
        assert "drain_progress_stalled" not in [item.code for item in result.issues]
        assert "queue_not_moving_with_backlog" not in [item.code for item in result.issues]
    else:
        assert "queue_count=1" in issue.message


def test_doctor_ignores_retired_producer_backlog_with_stale_drain(tmp_path, monkeypatch):
    from brainlayer.doctor import run_doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-stalled.db"
    _build_db(db_path)
    _add_enrichment_backlog(db_path)
    config = _doctor_config(tmp_path, db_path)
    _write_drain_health(config.drain_health_path, updated_at=NOW - timedelta(minutes=10))

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert not [issue for issue in result.issues if issue.code.startswith("drain_liveness")]
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM chunks WHERE enriched_at IS NULL").fetchone()[0] > 0


def test_run_doctor_does_not_fail_drain_liveness_when_heartbeat_is_advancing(tmp_path, monkeypatch):
    from brainlayer.doctor import run_doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-moving.db"
    _build_db(db_path)
    _add_enrichment_backlog(db_path)
    config = _doctor_config(tmp_path, db_path)
    _write_drain_health(config.drain_health_path, updated_at=NOW - timedelta(seconds=30))

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert result.ok is True
    assert not [issue for issue in result.issues if issue.code == "drain_liveness_stalled"]
    assert not [issue for issue in result.issues if issue.code == "enrichment_idle_with_backlog"]


def test_run_doctor_suppresses_enrichment_only_stale_liveness_when_drain_cycles_advance(tmp_path, monkeypatch):
    import brainlayer.doctor as doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-enrichment-cycles-advance.db"
    _build_db(db_path)
    _add_enrichment_backlog(db_path)
    config = _doctor_config(tmp_path, db_path)
    stale_updated_at = (NOW - timedelta(minutes=10)).isoformat()
    drain_reads = 0
    original_load_json = doctor._load_json

    def fake_load_json(path: Path) -> dict:
        nonlocal drain_reads
        if path == config.drain_health_path:
            drain_reads += 1
            return {
                "drain_cycles": 20 + drain_reads,
                "drained_total": 40,
                "updated_at": stale_updated_at,
            }
        return original_load_json(path)

    monkeypatch.setattr(doctor, "_load_json", fake_load_json)

    result = doctor.run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert result.ok is True
    assert drain_reads == 1
    assert not [issue for issue in result.issues if issue.code == "enrichment_idle_with_backlog"]
    assert not [issue for issue in result.issues if issue.code == "drain_liveness_stalled"]


def test_run_doctor_keeps_loaded_but_idle_warning_only_when_daily_cap_blocks_enrichment(tmp_path, monkeypatch):
    from brainlayer.doctor import run_doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    canonical_dir = tmp_path / "canonical"
    canonical_dir.mkdir()
    monkeypatch.setenv("BRAINLAYER_DB", str(canonical_dir / "brainlayer.db"))
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-quota.db"
    _write_daily_cap_reached(db_path.parent, now=NOW)
    _build_db(db_path)
    _add_enrichment_backlog(db_path)
    config = _doctor_config(tmp_path, db_path)
    _write_drain_health(config.drain_health_path, updated_at=NOW - timedelta(minutes=10))

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert result.ok is True
    assert not [issue for issue in result.issues if issue.severity == "fatal"]
    assert not [issue for issue in result.issues if issue.code == "enrichment_idle_with_backlog"]
    assert not [issue for issue in result.issues if issue.code == "drain_liveness_quota_blocked"]


def test_run_doctor_honors_enrich_cost_dir_for_drain_liveness_quota(tmp_path, monkeypatch):
    from brainlayer.doctor import run_doctor

    cost_dir = tmp_path / "configured-cost-dir"
    monkeypatch.setenv("BRAINLAYER_ENRICH_COST_DIR", str(cost_dir))
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-env-quota.db"
    _write_daily_cap_reached(cost_dir, now=NOW)
    _build_db(db_path)
    _add_enrichment_backlog(db_path)
    config = _doctor_config(tmp_path, db_path)
    _write_drain_health(config.drain_health_path, updated_at=NOW - timedelta(minutes=10))

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert result.ok is True
    assert not [issue for issue in result.issues if issue.severity == "fatal"]
    assert not [issue for issue in result.issues if issue.code == "enrichment_idle_with_backlog"]
    assert not [issue for issue in result.issues if issue.code == "drain_liveness_quota_blocked"]
    assert not [issue for issue in result.issues if issue.code == "drain_liveness_stalled"]


def test_doctor_ignores_retired_producer_backlog_with_corrupt_quota(tmp_path, monkeypatch):
    from brainlayer.doctor import run_doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-corrupt-quota.db"
    _write_corrupt_daily_cap_counter(db_path.parent)
    _build_db(db_path)
    _add_enrichment_backlog(db_path)
    config = _doctor_config(tmp_path, db_path)
    _write_drain_health(config.drain_health_path, updated_at=NOW - timedelta(minutes=10))

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert not [issue for issue in result.issues if issue.code.startswith("drain_liveness")]
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM chunks WHERE enriched_at IS NULL").fetchone()[0] > 0


@pytest.mark.parametrize("invalid_spend", ["oops", "nan", "inf", "-1"])
def test_doctor_ignores_retired_producer_backlog_with_invalid_quota(tmp_path, monkeypatch, invalid_spend):
    from brainlayer.doctor import run_doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-invalid-counter.db"
    _write_invalid_spent_daily_cap_counter(db_path.parent, now=NOW, spent_usd=invalid_spend)
    _build_db(db_path)
    _add_enrichment_backlog(db_path)
    config = _doctor_config(tmp_path, db_path)
    _write_drain_health(config.drain_health_path, updated_at=NOW - timedelta(minutes=10))

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert not [issue for issue in result.issues if issue.code.startswith("drain_liveness")]
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM chunks WHERE enriched_at IS NULL").fetchone()[0] > 0


def test_run_doctor_does_not_let_enrichment_quota_mask_durable_queue_liveness(tmp_path, monkeypatch):
    from brainlayer.doctor import run_doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-queue-quota.db"
    _write_daily_cap_reached(db_path.parent, now=NOW)
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    (config.queue_dir / "pending.jsonl").write_text('{"kind":"watcher_chunk"}\n', encoding="utf-8")
    _write_drain_health(config.drain_health_path, updated_at=NOW - timedelta(minutes=10))

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    issue = next(issue for issue in result.issues if issue.code == "drain_liveness_stalled")
    assert result.exit_code == 1
    assert issue.severity == "fatal"
    assert issue.details["backlog_count"] == 1
    assert issue.details["queue_count"] == 1
    assert issue.details["enrichment_backlog"] is None
    assert not [issue for issue in result.issues if issue.code == "drain_liveness_quota_blocked"]


def test_run_doctor_skips_drain_liveness_when_drain_label_is_disabled(tmp_path, monkeypatch):
    from brainlayer.doctor import run_doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-disabled-label.db"
    _build_db(db_path)
    _add_enrichment_backlog(db_path)
    config = _doctor_config(tmp_path, db_path)
    config.drain_label = ""
    _write_drain_health(config.drain_health_path, updated_at=NOW - timedelta(minutes=10))

    result = run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert result.ok is True
    assert not [issue for issue in result.issues if issue.code == "enrichment_idle_with_backlog"]
    assert not [issue for issue in result.issues if issue.code.startswith("drain_liveness")]


def test_run_doctor_suppresses_stale_liveness_when_drain_counter_advances(tmp_path, monkeypatch):
    import brainlayer.doctor as doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-counter-advances.db"
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    (config.queue_dir / "pending.jsonl").write_text('{"kind":"watcher_chunk"}\n', encoding="utf-8")
    stale_updated_at = (NOW - timedelta(minutes=10)).isoformat()
    drain_reads = 0
    original_load_json = doctor._load_json

    def fake_load_json(path: Path) -> dict:
        nonlocal drain_reads
        if path == config.drain_health_path:
            drain_reads += 1
            return {
                "drain_cycles": 3 + drain_reads,
                "drained_total": 40 + drain_reads,
                "updated_at": stale_updated_at,
            }
        return original_load_json(path)

    monkeypatch.setattr(doctor, "_load_json", fake_load_json)

    result = doctor.run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert result.ok is True
    assert drain_reads == 2
    assert not [issue for issue in result.issues if issue.code == "drain_liveness_stalled"]
    assert not [issue for issue in result.issues if issue.code == "queue_not_moving_with_backlog"]


def test_run_doctor_suppresses_stale_liveness_but_warns_when_only_drain_cycles_advance(
    tmp_path,
    monkeypatch,
):
    import brainlayer.doctor as doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-cycles-advance.db"
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    (config.queue_dir / "pending.jsonl").write_text('{"kind":"watcher_chunk"}\n', encoding="utf-8")
    stale_updated_at = (NOW - timedelta(minutes=10)).isoformat()
    drain_reads = 0
    original_load_json = doctor._load_json

    def fake_load_json(path: Path) -> dict:
        nonlocal drain_reads
        if path == config.drain_health_path:
            drain_reads += 1
            return {
                "drain_cycles": 20 + drain_reads,
                "drained_total": 40,
                "updated_at": stale_updated_at,
            }
        return original_load_json(path)

    monkeypatch.setattr(doctor, "_load_json", fake_load_json)

    result = doctor.run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert result.ok is True
    assert drain_reads == 2
    assert not [issue for issue in result.issues if issue.code == "drain_liveness_stalled"]
    assert {issue.code: issue.severity for issue in result.issues}["queue_not_moving_with_backlog"] == "warning"


def test_run_doctor_uses_sample_time_for_post_sample_drain_liveness(tmp_path, monkeypatch):
    import brainlayer.doctor as doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-sample-time.db"
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    config.drain_liveness_stale_seconds = 300
    (config.queue_dir / "pending.jsonl").write_text('{"kind":"watcher_chunk"}\n', encoding="utf-8")
    drain_reads = 0
    post_sample_clock_reads = 0
    original_load_json = doctor._load_json

    def fake_load_json(path: Path) -> dict:
        nonlocal drain_reads
        if path == config.drain_health_path:
            drain_reads += 1
            return {
                "drain_cycles": 20,
                "drained_total": 40,
                "updated_at": (NOW - timedelta(seconds=299)).isoformat(),
            }
        return original_load_json(path)

    def fake_now() -> datetime:
        nonlocal post_sample_clock_reads
        if drain_reads < 2:
            return NOW
        post_sample_clock_reads += 1
        return NOW + timedelta(seconds=2)

    monkeypatch.setattr(doctor, "_load_json", fake_load_json)

    result = doctor.run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=fake_now,
    )

    issue = next(issue for issue in result.issues if issue.code == "drain_liveness_stalled")
    assert result.exit_code == 1
    assert drain_reads == 2
    assert post_sample_clock_reads == 1
    assert issue.details["heartbeat_age_seconds"] == 301.0


def test_run_doctor_suppresses_stale_liveness_when_sampled_heartbeat_is_fresh(tmp_path, monkeypatch):
    import brainlayer.doctor as doctor

    monkeypatch.delenv("BRAINLAYER_ENRICH_COST_DIR", raising=False)
    monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    db_path = tmp_path / "drain-liveness-sampled-fresh.db"
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    (config.queue_dir / "pending.jsonl").write_text('{"kind":"watcher_chunk"}\n', encoding="utf-8")
    drain_reads = 0
    watcher_reads = 0
    original_load_json = doctor._load_json

    def fake_load_json(path: Path) -> dict:
        nonlocal drain_reads, watcher_reads
        if path == config.drain_health_path:
            drain_reads += 1
            return {
                "drain_cycles": 20,
                "drained_total": 40,
                "updated_at": (NOW - timedelta(minutes=10)).isoformat() if drain_reads == 1 else NOW.isoformat(),
            }
        if path == config.watcher_health_path:
            watcher_reads += 1
            return {"poll_count": 12 + watcher_reads}
        return original_load_json(path)

    monkeypatch.setattr(doctor, "_load_json", fake_load_json)

    result = doctor.run_doctor(
        config,
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.exit_code == 0
    assert result.ok is True
    assert drain_reads == 2
    assert watcher_reads == 1
    assert not [issue for issue in result.issues if issue.code == "drain_liveness_stalled"]
    assert {issue.code: issue.severity for issue in result.issues}["queue_not_moving_with_backlog"] == "warning"


def test_doctor_cli_is_registered_with_json_and_db_options():
    from typer.main import get_command

    from brainlayer.cli import app

    result = CliRunner().invoke(app, ["doctor", "--help"])

    assert result.exit_code == 0
    doctor_command = get_command(app).commands["doctor"]
    option_decls = {opt for param in doctor_command.params for opt in getattr(param, "opts", [])}
    assert "--json" in option_decls
    assert "--db" in option_decls


def test_doctor_cli_json_uses_injected_runner_and_db_option(tmp_path, monkeypatch):
    import brainlayer.cli as cli
    from brainlayer.cli import app

    db_path = tmp_path / "cli-fixture.db"
    seen: dict[str, Path] = {}

    from brainlayer.doctor import run_doctor

    _build_db(db_path)

    def fake_run(config):
        seen["db_path"] = config.db_path
        return run_doctor(
            _doctor_config(tmp_path, config.db_path),
            ps_output_fn=_hotlane_ps,
            command_runner=_loaded_launchctl,
            now_fn=lambda: NOW,
        )

    monkeypatch.setattr(cli, "_run_doctor_cli", fake_run)

    result = CliRunner().invoke(app, ["doctor", "--json", "--db", str(db_path)])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["ok"] is True
    assert seen["db_path"] == db_path
    compat = json.loads((Path(__file__).parent / "fixtures/service-json-retirement-v1.json").read_text())
    assert set(payload) == set(compat["doctor_keys"])
    assert payload["enrichment_backlog"] is None


@pytest.fixture
def doctor_cli_fixture(tmp_path, monkeypatch):
    from brainlayer.cli import app

    db_path = tmp_path / "cli-doctor.db"
    monkeypatch.setenv("BRAINLAYER_DB", str(db_path))
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(tmp_path))
    _build_db(db_path)
    config = _doctor_config(tmp_path, db_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, script in {
        "launchctl": 'test "$1" = print',
        "ps": f"printf '%s' '{_hotlane_ps()}'",
    }.items():
        path = bin_dir / name
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    args = [
        "doctor",
        "--db",
        str(db_path),
        "--queue-dir",
        str(config.queue_dir),
        "--watcher-health-path",
        str(config.watcher_health_path),
        "--drain-health-path",
        str(config.drain_health_path),
    ]
    return config, app, args


@pytest.mark.parametrize("stall", [None, "progress", "heartbeat"])
def test_doctor_cli_flat_queue_sample(doctor_cli_fixture, monkeypatch, stall):
    import brainlayer.doctor as doctor

    config, app, args = doctor_cli_fixture
    pending = config.queue_dir / "pending.jsonl"
    pending.write_text('{"kind":"watcher_chunk"}\n')
    now = datetime.now(UTC)
    stale = now - timedelta(minutes=6)
    recent = now - timedelta(seconds=60)
    drain_health = {
        "updated_at": (stale if stall == "heartbeat" else recent).isoformat(),
        "drained_total": 40,
        "drain_cycles": 3,
        "last_progress_at": (stale if stall else recent).isoformat(),
        "state": "ok",
    }
    if stall:
        os.utime(pending, (stale.timestamp(), stale.timestamp()))
    if stall == "progress":
        drain_health.update(
            state="drain_progress_stalled",
            reason="queue_count=1 oldest_age_seconds=360 last_progress_age_seconds=360; no files processed",
        )
    config.drain_health_path.write_text(json.dumps(drain_health))

    def sample(seconds):
        assert seconds == 10
        if stall:
            config.watcher_health_path.write_text(json.dumps({"poll_count": 13}))

    monkeypatch.setattr(doctor, "time", SimpleNamespace(sleep=sample, monotonic=doctor.time.monotonic))
    emitted = []
    monkeypatch.setattr(doctor, "emit_alarm", emitted.append)
    result = CliRunner().invoke(app, [*args, "--json"])
    payload = json.loads(result.stdout)
    issues = {issue["code"]: issue for issue in payload["issues"]}

    assert result.exit_code == (1 if stall else 0), payload
    assert payload["roundtrip_latency_seconds"] is not None
    sample_issue = issues["queue_not_moving_with_backlog"]
    assert sample_issue["severity"] == "warning"
    if stall:
        code = "drain_progress_stalled" if stall == "progress" else "drain_liveness_stalled"
        assert issues[code]["severity"] == "fatal"
        assert sample_issue["details"]["watcher_poll_count"] == 13
        assert [alarm.code for alarm in emitted] == [code]
    else:
        assert not emitted


@pytest.mark.parametrize("read_only", [True, False])
def test_doctor_cli_read_only_side_effects(doctor_cli_fixture, monkeypatch, read_only):
    import brainlayer.doctor as doctor

    config, app, args = doctor_cli_fixture
    # The real write probe deletes its chunk afterwards. Keep a receipt in the
    # fixture DB so the test can distinguish a skipped probe from a cleaned one.
    store = VectorStore(config.db_path)
    try:
        store.conn.execute("CREATE TABLE probe_writes (chunk_id TEXT)")
        store.conn.execute("""
            CREATE TRIGGER count_probe_writes AFTER INSERT ON chunks
            WHEN NEW.content_type = 'doctor_probe'
            BEGIN INSERT INTO probe_writes VALUES (NEW.id); END
        """)
    finally:
        store.close()
    if read_only:
        with closing(sqlite3.connect(config.db_path)) as conn:
            assert conn.execute("PRAGMA journal_mode = DELETE").fetchone() == ("delete",)
    repo_root = config.db_path.parent / "stale-checkout"
    old_commit, _ = _git_repo_with_two_commits(repo_root)
    _write_daemon_provenance(
        config.deploy_provenance_dir,
        label="com.brainlayer.drain",
        repo_root=repo_root,
        launch_commit=old_commit,
    )
    (config.queue_dir / "pending.jsonl").write_text('{"kind":"watcher_chunk"}\n')
    _write_drain_health(config.drain_health_path, updated_at=datetime.now(UTC) - timedelta(minutes=6))
    monkeypatch.setattr(doctor, "time", SimpleNamespace(sleep=lambda _: None, monotonic=doctor.time.monotonic))
    emitted = []
    monkeypatch.setattr(doctor, "emit_alarm", emitted.append)
    observed_paths = (
        config.db_path,
        config.drain_health_path,
        config.watcher_health_path,
        config.queue_dir / "pending.jsonl",
    )
    before = {path: path.read_bytes() for path in observed_paths}
    before_paths = set(config.db_path.parent.iterdir())

    result = CliRunner().invoke(app, [*args, "--json", *(["--read-only"] if read_only else [])])

    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    issues = {issue["code"]: issue for issue in payload["issues"]}
    assert issues["deploy_drift"]["severity"] == "fatal"
    assert issues["drain_liveness_stalled"]["severity"] == "fatal"
    assert payload["chunk_count"] == 2
    assert payload["fts5_health"]["synced"] is True
    assert payload["index_completeness"]["lexical_chunk_to_aux"] == 0
    if read_only:
        assert not emitted
        assert payload["roundtrip_latency_seconds"] is None
        assert issues["roundtrip_vector_probe_skipped"]["details"]["reason"] == "read_only"
        assert {path: path.read_bytes() for path in observed_paths} == before
        assert set(config.db_path.parent.iterdir()) == before_paths
    else:
        assert {alarm.code for alarm in emitted} == {"deploy_drift", "drain_liveness_stalled"}
        assert payload["roundtrip_latency_seconds"] is not None
    with closing(sqlite3.connect(f"{config.db_path.as_uri()}?mode=ro", uri=True)) as conn:
        assert conn.execute("SELECT count(*) FROM probe_writes").fetchone()[0] == (0 if read_only else 1)


def test_doctor_cli_read_only_leaves_closed_wal_directory_intact(doctor_cli_fixture):
    config, _, args = doctor_cli_fixture
    source_dir = config.db_path.parent
    before_names = {path.name for path in source_dir.iterdir()}
    assert {"cli-doctor.db-wal", "cli-doctor.db-shm"}.isdisjoint(before_names)
    before_db = config.db_path.read_bytes()

    result = subprocess.run(
        [sys.executable, "-m", "brainlayer", *args, "--read-only", "--json"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert {path.name for path in source_dir.iterdir()} == before_names
    assert config.db_path.read_bytes() == before_db
    assert result.returncode == 1, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["chunk_count"] is None
    assert payload["fts5_health"] is None
    assert payload["missing_vectors"] is None
    assert payload["index_completeness"] is None
    assert payload["hotlane_running"] is True
    assert payload["queue_count"] == 0
    issues = {issue["code"]: issue for issue in payload["issues"]}
    assert "read_only_db_unmeasured" in issues, payload
    issue = issues["read_only_db_unmeasured"]
    assert issue["severity"] == "fatal"
    assert issue["details"]["reason"]


def test_doctor_cli_read_only_reads_committed_rows_from_live_wal(doctor_cli_fixture):
    config, _, args = doctor_cli_fixture
    # Keep these descriptors open until SQLite closes. On Unix, closing even an
    # unrelated descriptor for one of these inodes drops this process's locks.
    with ExitStack() as observations, VectorStore(config.db_path) as writer:
        writer.conn.execute("PRAGMA wal_autocheckpoint = 0")
        writer.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        db = observations.enter_context(config.db_path.open("rb"))
        before_db = db.read()
        with writer.conn:
            _insert_chunk(writer, "committed-only-in-wal", created_at=datetime.now(UTC).isoformat())
        wal = observations.enter_context(config.db_path.with_suffix(".db-wal").open("rb"))
        shm = observations.enter_context(config.db_path.with_suffix(".db-shm").open("rb"))
        before_wal, before_shm = wal.read(), shm.read()
        assert before_wal and before_shm
        db.seek(0)
        assert db.read() == before_db
        before_paths = set(config.db_path.parent.iterdir())

        result = subprocess.run(
            [sys.executable, "-m", "brainlayer", *args, "--read-only", "--json"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )

        assert set(config.db_path.parent.iterdir()) == before_paths
        for file, before in ((db, before_db), (wal, before_wal), (shm, before_shm)):
            file.seek(0)
            assert file.read() == before
        payload = json.loads(result.stdout)
        if os.geteuid() == 0:
            assert result.returncode == 1, result.stdout + result.stderr
            issues = {issue["code"]: issue for issue in payload["issues"]}
            assert "read_only_db_unmeasured" in issues, payload
            issue = issues["read_only_db_unmeasured"]
            assert "without sudo" in issue["details"]["reason"]
            assert payload["chunk_count"] is None
            return
        assert result.returncode == 0, result.stdout + result.stderr
        assert payload["chunk_count"] == 3
        assert payload["missing_vectors"] == 1
        assert payload["recent_unvectored_chunks"] == 1
        assert payload["fts5_health"]["chunk_count"] == 3
        assert payload["fts5_health"]["synced"] is True
        assert payload["index_completeness"]["lexical_chunk_to_aux"] == 0


# ── repair (f): index completeness, both directions ──────────────────────────


def _doctor_db_with_index_gap(path: Path, *, direction: str) -> None:
    """Build a doctor fixture whose aux/chunk sets diverge without the counts diverging."""
    store = VectorStore(path)
    try:
        _insert_chunk(store, "completeness-1", content="doctor completeness alpha content")
        _insert_chunk(store, "completeness-2", content="doctor completeness beta content")
        _insert_vector(store, "completeness-1", 1.0)
        _insert_vector(store, "completeness-2", 2.0)
        cursor = store.conn.cursor()
        if direction == "chunk_to_aux":
            rowid = cursor.execute("SELECT id FROM chunks_fts_content WHERE c6 = 'completeness-1'").fetchone()[0]
            cursor.execute("DELETE FROM chunks_fts WHERE rowid = ?", (rowid,))
            # counterweight so COUNT(chunks) == COUNT(chunks_fts) still holds
            cursor.execute(
                "INSERT INTO chunks_fts(content, summary, tags, resolved_query, key_facts, "
                "resolved_queries, chunk_id) VALUES ('doctor completeness beta content', NULL, "
                "NULL, NULL, NULL, NULL, 'completeness-2')"
            )
        elif direction == "aux_to_chunk":
            cursor.execute(
                "INSERT INTO chunk_fts_rowids(chunk_id, fts_rowid) VALUES ('completeness-gone', 8675309) "
                "ON CONFLICT(chunk_id) DO UPDATE SET fts_rowid = excluded.fts_rowid"
            )
        cursor.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        store.close()


def test_doctor_index_completeness_catches_a_gap_counts_cannot_see(tmp_path):
    """3,536 chunks went unfindable while fts5_health called the index synced."""
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "completeness-chunk-to-aux.db"
    _doctor_db_with_index_gap(db_path, direction="chunk_to_aux")

    result = run_doctor(
        _doctor_config(tmp_path, db_path),
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    codes = {issue.code for issue in result.issues if issue.severity == "fatal"}
    assert "index_completeness_chunk_to_aux" in codes
    assert result.index_completeness["chunk_to_aux"]["missing_index_rows"]["chunks_fts"] == 1
    assert result.index_completeness["chunk_to_aux"]["duplicate_index_rows"]["chunks_fts"] == 1
    assert result.exit_code != 0


def test_doctor_index_completeness_catches_the_reverse_direction(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "completeness-aux-to-chunk.db"
    _doctor_db_with_index_gap(db_path, direction="aux_to_chunk")

    result = run_doctor(
        _doctor_config(tmp_path, db_path),
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    codes = {issue.code for issue in result.issues if issue.severity == "fatal"}
    assert "index_completeness_aux_to_chunk" in codes
    assert result.index_completeness["aux_to_chunk"]["orphan_pointer_rows"] == 1
    assert result.index_completeness["aux_to_chunk"]["dangling_pointers"]["chunks_fts"] == 1


def test_doctor_index_completeness_is_quiet_on_a_healthy_db(tmp_path):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "completeness-healthy.db"
    _build_db(db_path)

    result = run_doctor(
        _doctor_config(tmp_path, db_path),
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.index_completeness["total"] == 0
    codes = {issue.code for issue in result.issues}
    assert not {code for code in codes if code.startswith("index_completeness")}


def test_doctor_index_completeness_does_not_fatal_on_ordinary_embed_lag(tmp_path):
    """A chunk waiting on the embed queue must not make the completeness gate red.

    Ordinary embed lag is never zero on a live DB, so folding it into this gate
    would make "both completeness codes silent" an exit criterion no repair run
    could satisfy. Missing vectors have their own check and their own owner.
    """
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "completeness-embed-lag.db"
    store = VectorStore(db_path)
    try:
        _insert_chunk(store, "lag-vectored", content="doctor completeness vectored content")
        _insert_vector(store, "lag-vectored", 1.0)
        # indexed lexically by the write path, but no vector yet
        _insert_chunk(store, "lag-unvectored", content="doctor completeness unvectored content")
        store.conn.cursor().execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        store.close()

    result = run_doctor(
        _doctor_config(tmp_path, db_path),
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )

    assert result.index_completeness["chunk_to_aux"]["missing_vector_rowid"] == 1
    assert result.index_completeness["lexical_total"] == 0
    codes = {issue.code for issue in result.issues}
    assert "index_completeness_chunk_to_aux" not in codes
    assert "index_completeness_aux_to_chunk" not in codes
    # the pre-existing vector check still owns this signal
    assert "vector_parity_gap" in codes


@pytest.mark.parametrize("label", ["com.brainlayer.enrich", "com.brainlayer.enrichment"])
def test_doctor_does_not_expect_retired_enrichment_services(tmp_path, label):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "retirement.db"
    _build_db(db_path)
    calls = []

    def runner(args):
        calls.append(args)
        return SimpleNamespace(returncode=113 if label in args[-1] else 0, stdout="", stderr="")

    result = run_doctor(
        _doctor_config(tmp_path, db_path), ps_output_fn=_hotlane_ps, command_runner=runner, now_fn=lambda: NOW
    )
    assert result.ok
    assert not any("com.brainlayer.enrich" in " ".join(args) for args in calls)
    payload = json.loads(json.dumps(result.to_dict()))
    assert "enrichment_backlog" in payload
    assert payload["enrichment_backlog"] is None


@pytest.mark.parametrize(
    "state", ["running", "dead", "legacy", "unavailable", "disabled", "paused", "legacy_with_supervisor"]
)
def test_doctor_consolidated_service_invariant(tmp_path, monkeypatch, state):
    from brainlayer import supervisor_adapters
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "healthy.db"
    _build_db(db_path)
    monkeypatch.setattr(supervisor_adapters, "supervisor_owns_jobs", lambda: state != "legacy")

    def status(self):
        if state == "unavailable":
            raise OSError("control socket unavailable")
        return {
            name: {
                "configured": state != "disabled",
                "paused": state == "paused",
                "pid": 123 if state in {"running", "disabled", "paused"} else None,
                "starts": 1,
                "exit_timeout": 5,
            }
            for name in ("hotlane", "watch", "drain")
        }

    monkeypatch.setattr(supervisor_adapters.SupervisorCommands, "request", status)

    def runner(args):
        return SimpleNamespace(
            returncode=0 if state in {"legacy", "legacy_with_supervisor"} else 113, stdout="", stderr=""
        )

    result = run_doctor(
        _doctor_config(tmp_path, db_path), ps_output_fn=_hotlane_ps, command_runner=runner, now_fn=lambda: NOW
    )
    unloaded = {issue.code for issue in result.issues if issue.code.endswith("_unloaded")}
    assert unloaded == (
        set()
        if state in {"running", "legacy", "legacy_with_supervisor"}
        else {"hotlane_unloaded", "watch_unloaded", "drain_unloaded"}
    )


@pytest.mark.parametrize("checkout,keg,expected", [(True, False, True), (True, True, False), (False, False, False)])
def test_doctor_source_checkout_detection(tmp_path, monkeypatch, checkout, keg, expected):
    from brainlayer import doctor

    root = tmp_path / "source"
    root.mkdir()
    if checkout:
        (root / ".git").write_text("gitdir: /unused/worktree")
    monkeypatch.setattr(doctor, "__file__", str(root / "src/brainlayer/doctor.py"))
    prefix = tmp_path / ("Cellar/brainlayer/1.5.84/libexec/venv" if keg else "venv")
    monkeypatch.setattr(doctor.sys, "prefix", str(prefix))
    assert doctor._running_from_source_checkout() is expected


def test_doctor_embedding_grace_env(monkeypatch):
    from brainlayer.doctor import DoctorConfig

    monkeypatch.setenv("BRAINLAYER_EMBEDDING_GRACE_HOURS", "2.5")
    assert DoctorConfig().embedding_grace_hours == 2.5


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "oops"])
def test_doctor_embedding_grace_rejects_invalid_env(monkeypatch, value):
    from brainlayer.doctor import DoctorConfig

    monkeypatch.setenv("BRAINLAYER_EMBEDDING_GRACE_HOURS", value)
    with pytest.raises(ValueError, match="BRAINLAYER_EMBEDDING_GRACE_HOURS"):
        DoctorConfig()


@pytest.mark.parametrize("old_age", [7, 25, None])
def test_doctor_fresh_backlog_does_not_hide_old_or_unknown_age(tmp_path, old_age):
    from brainlayer.doctor import run_doctor

    db_path = tmp_path / "mixed-backlog.db"
    _build_db(db_path, missing_recent_vector=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE chunks SET created_at = ? WHERE id = 'doctor-recent-missing-vector'",
            ((NOW - timedelta(minutes=10)).isoformat(),),
        )
        conn.execute("DELETE FROM chunk_vectors_rowids WHERE id = 'doctor-healthy-1'")
        conn.execute(
            "UPDATE chunks SET created_at = ? WHERE id = 'doctor-healthy-1'",
            ((NOW - timedelta(hours=old_age)).isoformat() if old_age is not None else None,),
        )
    result = run_doctor(
        _doctor_config(tmp_path, db_path),
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )
    issues = {issue.code: issue for issue in result.issues}
    assert "vector_parity_failed" not in issues
    assert issues["vector_parity_gap"].details["count"] == 2
    if old_age is None:
        assert result.exit_code == 0
        assert issues["unvectored_age_unknown"].severity == "warning"
        assert issues["unvectored_age_unknown"].details["count"] == 1
    else:
        assert result.exit_code == 1
        assert issues["vector_parity_gap"].severity == "fatal"
        assert issues["vector_parity_gap"].details["oldest_age_hours"] == old_age


def test_roundtrip_probe_retrieves_current_probe_among_residual_probes(tmp_path):
    from brainlayer import doctor
    from brainlayer.chunk_write import insert_canonical_chunk

    db_path = tmp_path / "residual-probes.db"
    store = VectorStore(db_path)
    try:
        cursor = store.conn.cursor()
        for index in range(8):
            chunk_id = f"doctor-probe-residual-{index}"
            content = f"doctor vector roundtrip probe {chunk_id}"
            insert_canonical_chunk(
                cursor,
                {
                    "id": chunk_id,
                    "content": content,
                    "metadata": {"doctor_probe": True},
                    "source_file": "doctor-probe",
                    "project": doctor.DOCTOR_PROBE_PROJECT,
                    "content_type": "doctor_probe",
                    "value_type": "HIGH",
                    "char_count": len(content),
                    "source": "doctor",
                    "tags": ["doctor-probe"],
                    "summary": content,
                    "created_at": NOW.isoformat(),
                    "chunk_origin": "unknown",
                    "seen_count": 1,
                    "last_seen_at": NOW.isoformat(),
                    "content_class": "operational",
                },
                on_conflict="abort",
            )
            store._upsert_chunk_vector(cursor, chunk_id, doctor._probe_embedding(content))
    finally:
        store.close()

    ok, _, reason = doctor._roundtrip_probe(db_path, timeout_seconds=0.1)
    assert ok, reason
    # The probe owns only its current row; interrupted older probes remain intact.
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 8


def test_installed_version_check_never_selects_developer_script(monkeypatch):
    from brainlayer import doctor

    monkeypatch.setattr(doctor, "_running_from_source_checkout", lambda: False)
    assert doctor.default_version_check_path() == (
        Path(doctor.__file__).resolve().parent / "launchd" / "brainlayer-version-check.sh"
    )


def test_doctor_command_repairs_trigger_drift(doctor_cli_fixture):
    from brainlayer.runtime_store import SchemaFingerprintMismatch, open_writer_store

    config, app, args = doctor_cli_fixture
    with closing(sqlite3.connect(config.db_path)) as conn:
        conn.execute("DROP TRIGGER chunks_fts_insert")
    with pytest.raises(SchemaFingerprintMismatch, match="brainlayer doctor"):
        open_writer_store(config.db_path)
    result = CliRunner().invoke(app, [*args, "--json"])
    payload = json.loads(result.stdout)
    assert payload["roundtrip_latency_seconds"] is not None
    assert not any(issue["code"] == "roundtrip_vector_probe_failed" for issue in payload["issues"])
    with open_writer_store(config.db_path) as writer:
        assert not writer.conn.in_transaction


@pytest.mark.parametrize(
    ("state", "minutes", "expected"),
    [("failed", 1, True), ("pending", 60, True), ("pending", 59, False), ("finished", 61, False)],
)
def test_fallback_replay_information(tmp_path, state, minutes, expected):
    from brainlayer.doctor import run_doctor

    db = tmp_path / "replay.db"
    _build_db(db)
    config = _doctor_config(tmp_path, db)
    config.drain_health_path.write_text(
        json.dumps(
            {
                "updated_at": NOW.isoformat(),
                "fallback_replay": state,
                "drain_started_at": (NOW - timedelta(minutes=minutes)).isoformat(),
            }
        )
    )
    result = run_doctor(config, ps_output_fn=_hotlane_ps, command_runner=_loaded_launchctl, now_fn=lambda: NOW)
    assert result.exit_code == 0
    assert [(issue.code, issue.severity) for issue in result.issues if issue.code.startswith("fallback_replay_")] == (
        [(f"fallback_replay_{state}", "info")] if expected else []
    )


@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize(
    "vectored,total,recent,oldest,unknown",
    [
        (9, 0, 0, 0, 0),
        (2, 2, 1, 23, 1),
        (0, 4, 2, 24 + 1 / 3600, 1),
    ],
)
def test_vector_coverage_windows(tmp_path, snapshot, vectored, total, recent, oldest, unknown):
    import apsw

    from brainlayer import doctor
    from brainlayer.health_check import count_missing_embeddings

    path = tmp_path / "coverage.db"
    cutoff = NOW - timedelta(hours=24)
    with closing(apsw.Connection(str(path))) as conn:
        conn.execute("CREATE TABLE chunk_vectors_rowids(id INTEGER PRIMARY KEY)")
        conn.execute(
            "CREATE TABLE chunks(id INTEGER PRIMARY KEY, created_at TEXT, content, archived_at, superseded_by, aggregated_into)"
        )
        conn.executemany(
            "INSERT INTO chunks VALUES(?, ?, ?, ?, ?, ?)",
            [
                (1, (cutoff - timedelta(seconds=1)).isoformat(), "old", None, None, None),
                (2, cutoff.isoformat(), "edge", None, None, None),
                (3, "2026-06-21T15:00:00+02:00", "offset", None, None, None),
                (4, None, "unknown", None, None, None),
                (5, NOW.isoformat(), "archived", "x", None, None),
                (6, NOW.isoformat(), "superseded", None, "x", None),
                (7, NOW.isoformat(), "aggregate", None, None, "x"),
                (8, NOW.isoformat(), "", None, None, None),
                (9, NOW.isoformat(), None, None, None, None),
            ],
        )
        conn.execute("INSERT INTO chunk_vectors_rowids SELECT id FROM chunks WHERE id <= ?", (vectored,))
        result = doctor.DoctorResult(NOW.isoformat(), True, 0)
        doctor._check_vector_coverage(
            doctor.DoctorConfig(db_path=path, embedding_grace_hours=6), result, NOW, conn if snapshot else None
        )
    assert result.missing_vectors == count_missing_embeddings(path) == total
    assert result.recent_unvectored_chunks == recent
    issues = {issue.code: issue for issue in result.issues}
    if not total:
        assert not issues
        return
    assert issues["unvectored_age_unknown"].details == {"count": unknown}
    assert issues["vector_parity_gap"].details["oldest_age_hours"] == pytest.approx(oldest)
    assert issues["recent_unvectored_chunks"].details["oldest_age_hours"] == (24 if recent == 2 else 23)


def test_vector_coverage_reads_vector_ids_once_per_window(tmp_path):
    import apsw

    from brainlayer import doctor

    path = tmp_path / "coverage.db"
    _build_db(path, missing_recent_vector=True)
    with closing(apsw.Connection(str(path))) as conn:
        statements = []
        conn.set_exec_trace(lambda cursor, sql, bindings: statements.append(sql) is None)
        result = doctor.DoctorResult(NOW.isoformat(), True, 0)
        doctor._check_vector_coverage(doctor.DoctorConfig(db_path=path), result, NOW, conn)
    assert result.missing_vectors == result.recent_unvectored_chunks == 1
    assert len([sql for sql in statements if "chunk_vectors_rowids" in sql.lower()]) == 2


def test_vector_coverage_keeps_counts_when_age_check_fails(tmp_path):
    from brainlayer import doctor

    path = tmp_path / "coverage.db"
    _build_db(path, missing_recent_vector=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DELETE FROM chunk_vectors_rowids WHERE id = 'doctor-healthy-1'")
        conn.execute("UPDATE chunks SET created_at = 'invalid'")
    result = doctor.DoctorResult(NOW.isoformat(), True, 0)
    doctor._check_vector_coverage(doctor.DoctorConfig(db_path=path), result, NOW, None)
    assert result.missing_vectors == result.recent_unvectored_chunks == 2
    assert [(issue.code, issue.severity, issue.message) for issue in result.issues] == [
        (
            "recent_vector_coverage_failed",
            "fatal",
            "could not check recent vector coverage: Invalid isoformat string: 'invalid'",
        ),
        ("vector_parity_failed", "fatal", "could not check vector parity: Invalid isoformat string: 'invalid'"),
    ]


@pytest.mark.parametrize("read_only", [True, False])
@pytest.mark.parametrize("future_seconds", [0, 1])
def test_vector_grace_during_doctor_startup(tmp_path, monkeypatch, read_only, future_seconds):
    from brainlayer import doctor, drain

    path = tmp_path / "late.db"
    config = _doctor_config(tmp_path, path)
    config.read_only = read_only
    config.roundtrip_probe_enabled = False
    config.embedding_grace_hours = 6
    clock = NOW
    with VectorStore(path) as writer:
        drain._ensure_watcher_liveness_schema(writer.conn)

        def import_during_rerank(_result):
            nonlocal clock
            clock += timedelta(seconds=1)
            patch_clock(monkeypatch, drain, time=(clock + timedelta(seconds=future_seconds)).timestamp)
            drain._apply_watcher(
                writer.conn,
                {
                    "chunk_id": "late",
                    "content": "late orchard import",
                    "created_at": (NOW - timedelta(hours=20)).isoformat(),
                },
            )

        monkeypatch.setattr(doctor, "_check_reranker", import_during_rerank)
        result = doctor.run_doctor(
            config, ps_output_fn=_hotlane_ps, command_runner=_loaded_launchctl, now_fn=lambda: clock
        )
    assert result.checked_at == NOW.isoformat()
    issues = {issue.code: issue for issue in result.issues}
    for code in ("recent_unvectored_chunks", "vector_parity_gap"):
        assert issues[code].severity == ("fatal" if future_seconds else "warning")
        if not future_seconds:
            assert issues[code].details["oldest_age_hours"] == 0
    assert result.exit_code == int(bool(future_seconds))


def test_vector_grace_after_watcher_merge(tmp_path, monkeypatch):
    from brainlayer import doctor, drain

    path = tmp_path / "merged.db"
    old = NOW - timedelta(hours=20)
    content = " ".join(f"word{i}" for i in range(250))
    event = {"chunk_id": "original", "content": content, "created_at": old.isoformat()}
    with VectorStore(path) as store:
        conn = store.conn
        drain._ensure_watcher_liveness_schema(conn)
        patch_clock(monkeypatch, drain, time=old.timestamp)
        drain._apply_watcher(conn, event)
        _insert_vector(store, "original", 1.0)
        assert list(conn.execute("SELECT id FROM chunk_vectors_rowids")) == [("original",)]
        assert conn.execute("SELECT ingested_at FROM chunks").fetchone() == (int(old.timestamp()),)

        patch_clock(monkeypatch, drain, time=NOW.timestamp)
        drain._apply_watcher(conn, {**event, "chunk_id": "duplicate", "content": content + " amendment"})
        assert list(conn.execute("SELECT created_at, ingested_at, instr(content, 'amendment') > 0 FROM chunks")) == [
            (old.isoformat().replace("+00:00", "Z"), int(NOW.timestamp()), 1)
        ]
        assert not list(conn.execute("SELECT id FROM chunk_vectors_rowids"))
        result = doctor.DoctorResult(NOW.isoformat(), True, 0)
        doctor._check_vector_coverage(doctor.DoctorConfig(db_path=path, embedding_grace_hours=6), result, NOW, conn)
    assert {issue.code: issue.severity for issue in result.issues} == {
        "recent_unvectored_chunks": "warning",
        "vector_parity_gap": "warning",
    }


@pytest.mark.parametrize(
    "created_hours,ingested,expected_hours,unknown",
    [
        (20, int(NOW.timestamp()) - 60, 1 / 60, 0),
        (25, int(NOW.timestamp()) - 60, 1 / 60, 0),
        (20, int(NOW.timestamp()) - 7 * 3600, 7, 0),
        (1, int(NOW.timestamp()) - 7 * 3600, 1, 0),
        (20, None, 20, 0),
        (20, "bad", 20, 0),
        (20, NOW.timestamp() - 0.5, 20, 0),
        (20, int(NOW.timestamp()) + 1, 20, 0),
        (None, int(NOW.timestamp()) - 3600, 1, 0),
        (None, "bad", 0, 1),
        (None, int(NOW.timestamp()) + 1, 0, 1),
    ],
)
def test_vector_wait_uses_later_valid_time(tmp_path, created_hours, ingested, expected_hours, unknown):
    from brainlayer import doctor

    path = tmp_path / "import.db"
    created = (NOW - timedelta(hours=created_hours)).isoformat() if created_hours is not None else None
    with VectorStore(path) as store:
        _insert_chunk(store, "import")
        store.conn.execute("UPDATE chunks SET created_at = ?, ingested_at = ?", (created, ingested))
        result = doctor.DoctorResult(NOW.isoformat(), True, 0)
        doctor._check_vector_coverage(
            doctor.DoctorConfig(db_path=path, embedding_grace_hours=6), result, NOW, store.conn
        )
    issues = {issue.code: issue for issue in result.issues}
    assert result.missing_vectors == 1
    assert result.recent_unvectored_chunks == int(created_hours is not None and created_hours <= 24)
    assert ("unvectored_age_unknown" in issues) == bool(unknown)
    gap = issues["vector_parity_gap"]
    assert gap.details["oldest_age_hours"] == pytest.approx(expected_hours)
    assert gap.severity == ("fatal" if expected_hours > 6 else "warning")
