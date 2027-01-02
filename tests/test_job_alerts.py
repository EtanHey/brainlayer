"""Job alerts retain only safe reasons and notify once per episode."""

import datetime as dt
import json
import re
from pathlib import Path

import pytest

from brainlayer.job_alerts import active_alerts, alert_reported_at, report


def test_python_notification_is_retired(monkeypatch):
    import subprocess

    from brainlayer import job_alerts

    calls = []
    monkeypatch.delenv("BRAINLAYER_TEST_PATH_PROVENANCE", raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    job_alerts._notify("Invented fault")
    assert calls == []


@pytest.fixture(autouse=True)
def isolated_maintenance_log(tmp_path, monkeypatch):
    path = tmp_path / "maintenance.log"
    monkeypatch.setenv("BRAINLAYER_MAINTENANCE_LOG_PATH", str(path))
    return path


def test_failure_episode_and_recovery(tmp_path):
    path = tmp_path / "alerts.json"
    notifications = []
    notify = notifications.append
    assert report("backup-daily", "Database backup failed", path=path, notify=notify)
    assert not report("backup-daily", "Database backup failed again", path=path, notify=notify)
    assert active_alerts(path) == {"backup-daily": "Database backup failed"}
    assert report("backup-daily", None, path=path, notify=notify)
    assert not report("backup-daily", None, path=path, notify=notify)
    assert notifications == ["Database backup failed"]
    assert active_alerts(path) == {}
    assert path.stat().st_mode & 0o777 == 0o600


def test_explicit_reason_refresh_retains_episode_without_renotifying(tmp_path):
    path = tmp_path / "alerts.json"
    notifications = []
    assert report("backup-daily", "waiting for pressure", path=path, notify=notifications.append)
    assert report(
        "backup-daily",
        "disk needs 80 GiB, has 58",
        path=path,
        notify=notifications.append,
        replace_reason=True,
    )
    assert active_alerts(path) == {"backup-daily": "disk needs 80 GiB, has 58"}
    assert notifications == ["waiting for pressure"]
    assert report("backup-daily", None, path=path, notify=notifications.append)
    assert active_alerts(path) == {}


def test_active_alerts_keep_a_readable_occurrence_time_and_read_legacy_values(tmp_path):
    path = tmp_path / "alerts.json"
    path.write_text(json.dumps({"legacy": "old failure"}), encoding="utf-8")
    assert active_alerts(path) == {"legacy": "old failure"}
    assert alert_reported_at(path) == {}
    assert report("wal-checkpoint", "SQLite busy", path=path, notify=lambda _message: None)
    assert active_alerts(path)["wal-checkpoint"] == "SQLite busy"
    assert dt.datetime.fromisoformat(alert_reported_at(path)["wal-checkpoint"]).tzinfo is not None
    written = json.loads(path.read_text(encoding="utf-8"))
    assert all(isinstance(value, str) for value in written.values())
    times_path = path.with_name(f"{path.stem}.times.json")
    assert (
        json.loads(times_path.read_text(encoding="utf-8"))["wal-checkpoint"]
        == alert_reported_at(path)["wal-checkpoint"]
    )


def test_alerts_round_trip_and_remain_active_without_optional_times_file(tmp_path):
    path = tmp_path / "job-alerts.json"
    reason = "BrainLayer WAL checkpoint was busy"
    assert report("wal-checkpoint", reason, path=path, notify=lambda _message: None)
    assert json.loads(path.read_text(encoding="utf-8")) == {"wal-checkpoint": reason}
    legacy_reader_fixture = (
        Path(__file__).parent.parent / "brain-bar/Tests/BrainBarTests/Fixtures/job-alerts-python-writer-v1.json"
    )
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(legacy_reader_fixture.read_text(encoding="utf-8"))
    assert active_alerts(path) == {"wal-checkpoint": reason}
    assert "wal-checkpoint" in alert_reported_at(path)

    path.with_name("job-alerts.times.json").unlink()
    assert active_alerts(path) == {"wal-checkpoint": reason}
    assert alert_reported_at(path) == {}

    assert report("wal-checkpoint", None, path=path, notify=lambda _message: None)
    assert active_alerts(path) == {}
    assert json.loads(path.read_text(encoding="utf-8")) == {}
    assert json.loads(path.with_name("job-alerts.times.json").read_text(encoding="utf-8")) == {}


def test_repeated_failure_refreshes_age_without_repeating_notification(tmp_path):
    path = tmp_path / "alerts.json"
    notifications = []
    reason = "BrainLayer WAL checkpoint was busy"
    assert report("wal-checkpoint", reason, path=path, notify=notifications.append)
    first = alert_reported_at(path)["wal-checkpoint"]
    assert not report("wal-checkpoint", reason, path=path, notify=notifications.append)
    assert alert_reported_at(path)["wal-checkpoint"] > first
    assert notifications == [reason]


def test_consent_warns_once_then_escalates_and_reauthorization_clears(tmp_path):
    path = tmp_path / "alerts.json"
    notices = []
    kwargs = {"path": path, "notify": notices.append}
    warn = "Google Drive access for BrainLayer backups expires tomorrow: click Reconnect in BrainBar"
    expired = "Drive access expired: Reconnect in BrainBar"
    assert report("drive-consent", warn, **kwargs)
    assert not report("drive-consent", warn, **kwargs)
    assert report("drive-consent", expired, **kwargs)
    assert report("drive-consent", None, **kwargs)
    assert notices == [warn, expired]
    assert active_alerts(path) == {}


def test_recovery_logs_health_event_without_notification(tmp_path, caplog):
    path = tmp_path / "alerts.json"
    notices = []
    assert report("backup-daily", "Database backup failed", path=path, notify=notices.append)
    caplog.set_level("WARNING", logger="brainlayer.job_alerts")
    assert report("backup-daily", None, path=path, notify=notices.append)
    assert notices == ["Database backup failed"]
    assert active_alerts(path) == {}
    assert "job=backup-daily state=recovered" in caplog.text


def test_identical_message_already_active_on_another_key_posts_once(tmp_path):
    path = tmp_path / "alerts.json"
    notices = []
    incident = "BrainLayer calendar 2026-10-27 abandoned during index; incomplete index; retries at next scheduled run"
    for key in ("index", "backup-daily", "jsonl-backup", "maintenance-full"):
        assert report(key, incident, path=path, notify=notices.append)
    assert notices == [incident]
    assert active_alerts(path) == dict.fromkeys(("index", "backup-daily", "jsonl-backup", "maintenance-full"), incident)
    assert report("backup-snapshot", "Snapshot failed", path=path, notify=notices.append)
    assert notices == [incident, "Snapshot failed"]


def test_identical_message_posts_again_once_the_other_key_cleared(tmp_path):
    path = tmp_path / "alerts.json"
    notices = []
    assert report("index", "same text", path=path, notify=notices.append)
    assert report("index", None, path=path, notify=notices.append)
    assert report("backup-daily", "same text", path=path, notify=notices.append)
    assert notices == ["same text", "same text"]


def test_database_backup_exit_reports_and_clears(monkeypatch):
    from contextlib import nullcontext

    from brainlayer import backup_daily, job_alerts

    monkeypatch.setattr("brainlayer.backup_heavy_gate.backup_heavy_gate", lambda **kwargs: nullcontext())
    monkeypatch.setattr("brainlayer.backup_heavy_gate.expected_phase_seconds", lambda phase=None: 1)
    notices = []
    monkeypatch.setattr(job_alerts, "report", lambda key, reason: notices.append((key, reason)))
    monkeypatch.setattr(backup_daily, "_env_flag_enabled", lambda key: False)
    monkeypatch.setattr(backup_daily, "_configured_backup_timeout_seconds", lambda: 60)
    monkeypatch.setattr(backup_daily, "_supervise_backup_process", lambda seconds: 1)
    assert backup_daily.main() == 1
    monkeypatch.setattr(backup_daily, "_supervise_backup_process", lambda seconds: 0)
    assert backup_daily.main() == 0
    assert notices[0][0] == "backup-daily" and "failed" in notices[0][1]
    assert notices[1] == ("backup-daily", None)


@pytest.mark.parametrize(
    "code, reason",
    [
        (1, "fixture"),
        (76, "fixture"),
        (77, "maintenance lock timed out"),
        (70, "failed to resume 1 launchd service(s): watch"),
        (70, "failed to quiesce launchd service watch; it remains loaded"),
        (70, "unknown maintenance failure"),
        # #1040: the exit code classifies the outcome; a deferral-shaped reason cannot rescue a failure.
        (70, "outside quiet window: now=12:00 start_hour=4 duration_minutes=120"),
        (70, "queue depth growing: before=1 after=2"),
        (1, "queue depth growing: before=1 after=2"),
    ],
)
def test_weekly_maintenance_abort_reports_failure(monkeypatch, isolated_maintenance_log, code, reason):
    from brainlayer import job_alerts, maintenance

    notices = []
    monkeypatch.setattr(job_alerts, "report", lambda key, reason: notices.append((key, reason)))

    def abort(mode, *, dry_run):
        raise maintenance.MaintenanceAbort(reason, code=code)

    monkeypatch.setattr(maintenance, "run_maintenance", abort)
    assert maintenance.main(["--full"]) == code
    assert notices[0][0] == "maintenance-full"
    assert reason in notices[0][1]
    assert "Retry" in notices[0][1]
    assert str(maintenance.MaintenanceConfig().log_path) in notices[0][1]
    event = json.loads(isolated_maintenance_log.read_text())
    assert event["status"] == "aborted"
    assert event["mode"] == "full"
    assert event["reason"] == reason
    assert dt.datetime.fromisoformat(event["ts"]).tzinfo is not None


@pytest.mark.parametrize(
    "reason",
    [
        "outside quiet window: now=2026-10-05T12:00:00+00:00 start_hour=4 duration_minutes=30",
        "recent queue write activity: 2 file(s) modified recently",
        "queue depth growing: before=1 after=2",
        "unexpected writer holds brainlayer db: pid=42 command=python3 fd=9u",
    ],
)
@pytest.mark.parametrize("uppercase", [False, True])
def test_maintenance_deferral_logs_without_failure_alert(monkeypatch, isolated_maintenance_log, reason, uppercase):
    reason = reason.upper() if uppercase else reason
    from brainlayer import job_alerts, maintenance

    notices = []
    monkeypatch.setattr(job_alerts, "report", lambda *args: notices.append(args))

    def defer(*args, **kwargs):
        raise maintenance.MaintenanceAbort(reason, code=maintenance.EXIT_DEFERRED)

    monkeypatch.setattr(maintenance, "run_maintenance", defer)
    assert maintenance.main(["--light"]) == 75
    assert notices == []
    event = json.loads(isolated_maintenance_log.read_text())
    assert event["status"] == "deferred"
    assert event["mode"] == "light"
    assert event["reason"] == reason


def test_dry_run_abort_does_not_write_log_or_alert(monkeypatch, isolated_maintenance_log):
    from brainlayer import job_alerts, maintenance

    notices = []
    monkeypatch.setattr(job_alerts, "report", lambda *args: notices.append(args))

    def abort(*args, **kwargs):
        raise maintenance.MaintenanceAbort("synthetic failure", code=1)

    monkeypatch.setattr(maintenance, "run_maintenance", abort)
    assert maintenance.main(["--light", "--dry-run"]) == 1
    assert notices == []
    assert not isolated_maintenance_log.exists()


def test_maintenance_alert_episode_clears_after_warning_success(tmp_path, monkeypatch):
    from brainlayer import job_alerts, maintenance

    path = tmp_path / "alerts.json"
    notices = []
    real_report = job_alerts.report
    monkeypatch.setattr(
        job_alerts, "report", lambda key, reason: real_report(key, reason, path=path, notify=notices.append)
    )

    def abort(*args, **kwargs):
        raise maintenance.MaintenanceAbort("search latency pathological", code=1)

    monkeypatch.setattr(maintenance, "run_maintenance", abort)
    assert maintenance.main(["--light"]) == 1
    assert "search latency pathological" in job_alerts.active_alerts(path)["maintenance-light"]
    result = maintenance.MaintenanceResult(mode="light", dry_run=False)
    result.warnings.append("search above target")
    monkeypatch.setattr(maintenance, "run_maintenance", lambda *args, **kwargs: result)
    assert maintenance.main(["--light"]) == 0
    assert job_alerts.active_alerts(path) == {}
    assert len(notices) == 1 and "search latency pathological" in notices[0]


def test_unexpected_maintenance_failure_alert_does_not_expose_exception_value(monkeypatch, isolated_maintenance_log):
    from brainlayer import job_alerts, maintenance

    notices = []
    monkeypatch.setattr(job_alerts, "report", lambda key, reason: notices.append(reason))

    def fail(*args, **kwargs):
        raise RuntimeError("private-value")

    monkeypatch.setattr(maintenance, "run_maintenance", fail)
    with pytest.raises(RuntimeError):
        maintenance.main(["--light"])
    assert "RuntimeError" in notices[0]
    assert "hit an unexpected error (RuntimeError)" in notices[0]
    assert "Retry after resolving the gate" not in notices[0]
    assert "private-value" not in notices[0]
    assert str(maintenance.MaintenanceConfig().log_path) in notices[0]
    event = json.loads(isolated_maintenance_log.read_text())
    assert event["status"] == "failed"
    assert event["mode"] == "light"
    assert event["reason"] == "RuntimeError"
    assert "private-value" not in isolated_maintenance_log.read_text()
    assert dt.datetime.fromisoformat(event["ts"]).tzinfo is not None


def test_maintenance_deliberate_deferrals_match_swift_allowlist():
    from brainlayer import maintenance

    swift = (
        Path(__file__).resolve().parents[1] / "brain-bar/Sources/BrainBar/BrainLayerLaunchdActivity.swift"
    ).read_text()
    block = swift.split("static let deliberateDeferrals = [", 1)[1].split("\n    ]", 1)[0]
    patterns = re.findall(r'#"(.*?)"#', block)
    assert tuple(patterns) == maintenance.DELIBERATE_DEFERRALS


def test_activation_alone_keeps_python_fallback(tmp_path, monkeypatch):
    import subprocess

    from brainlayer import job_alerts

    calls = []
    monkeypatch.delenv("BRAINLAYER_TEST_PATH_PROVENANCE", raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert job_alerts.report("brainbar-activation", "Invented activation fault", path=tmp_path / "alerts.json")
    assert len(calls) == 1
    assert calls[0][0][0][0] == "osascript"
    assert calls[0][1]["timeout"] == 8


@pytest.mark.parametrize(
    "key",
    [
        "brainbar-activation-brew",
        "backup-daily",
        "backup-snapshot",
        "backup-upload-abandoned",
        "drive-consent",
        "fleet-watchdog-hold",
        "index",
        "jsonl-backup",
        "jsonl-retention",
        "maintenance-light",
        "maintenance-full",
        "maintenance-burn",
        "mcp-transport",
        "repair-fts",
        "wal-checkpoint",
        "wal-checkpoint-fallback",
    ],
)
def test_other_jobs_never_use_python_os_notification(tmp_path, monkeypatch, key):
    import subprocess

    calls = []
    monkeypatch.delenv("BRAINLAYER_TEST_PATH_PROVENANCE", raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert report(key, "Invented non-activation fault", path=tmp_path / "alerts.json")
    assert calls == []
