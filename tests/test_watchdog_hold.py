"""Owned watchdog holds: no real launchd, alerts or database state."""

import json
import os
import signal
import subprocess

import pytest

from brainlayer import job_alerts, maintenance


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    marker = tmp_path / "fleet-watchdog-hold.json"
    monkeypatch.setattr(maintenance, "PAUSE_SENTINEL_PATH", tmp_path / "pause.sentinel")
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "alerts.json"))
    monkeypatch.setattr(job_alerts, "_notify", lambda _: None)
    monkeypatch.setattr(maintenance, "_pid_start_time", lambda pid: "current")
    monkeypatch.setattr(maintenance, "_pid_is_alive", lambda pid: pid == os.getpid())
    state = {"disabled": False, "loaded": True, "bootstraps": 0}

    def launchctl(args, **kwargs):
        if args[1] == "disable":
            assert json.loads(maintenance._watchdog_hold_path().read_text())["pid_start_time"] == "current"
            state["disabled"] = True
        if args[1] == "enable":
            state["disabled"] = False
        if args[1] == "bootstrap":
            state["loaded"] = True
            state["bootstraps"] += 1
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(maintenance, "run_command", launchctl)
    monkeypatch.setattr(
        maintenance,
        "is_launchd_label_disabled",
        lambda label, **k: label.endswith("fleet-watchdog") and state["disabled"],
    )
    monkeypatch.setattr(maintenance, "_service_is_loaded", lambda *a, **k: state["loaded"])
    monkeypatch.setattr(maintenance, "_bootout_service", lambda _: state.update(loaded=False) or True)
    monkeypatch.setattr(maintenance, "_resume_service", lambda *_: launchctl(["launchctl", "bootstrap"]))
    return marker, state, tmp_path / "alerts.json"


@pytest.mark.parametrize("owner", ["dead", "reused"])
def test_crashed_watchdog_hold_recovers_before_next_quiesce(fleet, monkeypatch, owner):
    marker, state, alerts = fleet
    maintenance._quiesce_services(("watch",), {})
    payload = json.loads(marker.read_text())
    payload.update(pid=12345, pid_start_time="old")
    payload.pop("pid_kernel_start", None)  # a hold of 1.6.49, which has no such field
    marker.write_text(json.dumps(payload))
    monkeypatch.setattr(maintenance, "_pid_is_alive", lambda pid: owner == "reused" or pid == os.getpid())
    receipt = {}
    maintenance._quiesce_services(("watch",), receipt)
    assert receipt[maintenance._WATCHDOG_DISABLED_BEFORE] is False
    assert state["bootstraps"] == 1
    maintenance._resume_services(marker.parent, ("watch",), receipt)
    assert not state["disabled"] and state["loaded"] and state["bootstraps"] == 3
    assert not marker.exists()
    assert "fleet-watchdog-hold" in job_alerts.active_alerts(alerts)


def test_operator_disable_without_hold_is_preserved(fleet):
    marker, state, _ = fleet
    state["disabled"] = True
    receipt = {}
    maintenance._quiesce_services(("watch",), receipt)
    maintenance._resume_services(marker.parent, ("watch",), receipt)
    assert state["disabled"] and state["bootstraps"] == 1 and not marker.exists()


def test_owned_hold_restores_an_already_absent_watchdog(fleet, monkeypatch):
    marker, state, _ = fleet
    state["loaded"] = False
    monkeypatch.setattr(maintenance, "_bootout_service", lambda service: service != "fleet-watchdog")
    receipt = {}
    maintenance._quiesce_services(("watch",), receipt)
    maintenance._resume_services(marker.parent, ("watch",), receipt)
    assert not state["disabled"] and state["loaded"] and state["bootstraps"] == 2
    assert not marker.exists()


@pytest.mark.parametrize("step", ["enable", "bootstrap"])
def test_failed_watchdog_resume_retains_owned_marker(fleet, monkeypatch, step):
    marker, _, _ = fleet
    receipt = {}
    maintenance._quiesce_services(("watch",), receipt)

    def fail(*args, **kwargs):
        raise OSError("synthetic restore failure")

    monkeypatch.setattr(maintenance, "run_command" if step == "enable" else "_resume_service", fail)
    assert maintenance._resume_services(marker.parent, ("watch",), receipt)
    assert marker.exists()


def test_failed_injected_recovery_retains_marker(fleet):
    marker, _, _ = fleet
    marker.write_text(json.dumps({"pid": 12345, "pid_start_time": "old", "started_at": "fixture"}))
    with pytest.raises(maintenance.MaintenanceAbort):
        maintenance.recover_fleet_watchdog_hold(
            command_runner=lambda args: subprocess.CompletedProcess(args, 1, "", "")
        )
    assert marker.exists()


def test_live_hold_owner_refuses_without_service_changes(fleet):
    marker, state, _ = fleet
    marker.write_text(json.dumps({"pid": os.getpid(), "pid_start_time": "current", "started_at": "fixture"}))
    before = state.copy()
    with pytest.raises(maintenance.MaintenanceAbort) as error:
        maintenance._quiesce_services(("watch",), {})
    assert error.value.detail == "hold-active:com.etanhey.brainlayer-fleet-watchdog"
    assert state == before and marker.exists()


@pytest.mark.parametrize("entry", ["maintenance", "fts"])
def test_sigterm_unwinds_guarded_entry_and_restores_handler(fleet, monkeypatch, entry):
    marker, state, _ = fleet
    previous = signal.getsignal(signal.SIGTERM)

    def body(*args, **kwargs):
        receipt = {}
        try:
            maintenance._quiesce_services(("watch",), receipt)
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        finally:
            maintenance._resume_services(marker.parent, ("watch",), receipt)

    if entry == "maintenance":
        monkeypatch.setattr(maintenance, "run_maintenance", body)

        def call():
            maintenance.main(["--light"])

    else:
        monkeypatch.setattr(maintenance, "_run_coordinated_fts_repair_unlocked", body)

        def call():
            maintenance.run_coordinated_fts_repair(marker.parent / "fixture.db")

    with pytest.raises(SystemExit) as error:
        call()
    assert error.value.code == 143
    assert signal.getsignal(signal.SIGTERM) == previous
    assert not state["disabled"] and state["loaded"] and not marker.exists()


@pytest.fixture
def jobs(fleet, monkeypatch):
    loaded = {"fleet-watchdog", "throughput-watchdog", "tier0-watchdog", "health-check", "watch", "drain"}
    monkeypatch.setattr(maintenance, "_service_is_loaded", lambda name, **kw: name in loaded)
    monkeypatch.setattr(maintenance, "_bootout_service", lambda name: loaded.discard(name) or False)
    monkeypatch.setattr(maintenance, "_resume_service", lambda root, name: loaded.add(name))
    monkeypatch.setattr(maintenance, "run_command", lambda args, **kw: recovery_runner(loaded)(args))
    return loaded


def test_only_fresh_health_check_runs_during_hold(fleet, jobs):
    marker, _, _ = fleet
    before, receipt = jobs.copy(), {}
    maintenance._quiesce_services(maintenance.DEFAULT_SERVICES, receipt)
    assert jobs == {"health-check"}
    with pytest.raises(maintenance.MaintenanceAbort, match="owner alive"):
        maintenance.recover_fleet_watchdog_hold(command_runner=recovery_runner(jobs))
    assert jobs == {"health-check"}
    assert maintenance._resume_services(marker.parent, maintenance.DEFAULT_SERVICES, receipt) == []
    assert jobs == before


def test_error_but_gone_then_later_refusal(fleet, jobs, monkeypatch):
    marker, _, _ = fleet
    before, receipt = jobs.copy(), {}
    stop = maintenance._bootout_service

    def refuse(name):
        if name == "drain":
            raise OSError("refused")
        return stop(name)

    monkeypatch.setattr(maintenance, "_bootout_service", refuse)
    monkeypatch.setattr(maintenance, "QUIESCE_EXIT_TIMEOUT_SECONDS", 0)
    with pytest.raises(maintenance.MaintenanceAbort, match="drain"):
        maintenance._quiesce_services(("watch", "drain"), receipt)
    assert "watch" not in jobs
    assert maintenance._resume_services(marker.parent, ("watch", "drain"), receipt) == []
    assert jobs == before


def recovery_runner(jobs):
    def recover(args):
        name = args[-1].removesuffix(".plist").split(".")[-1].removeprefix("brainlayer-")
        if args[1] == "bootstrap":
            jobs.add(name)
        if args[1] == "print" and name not in jobs:
            return subprocess.CompletedProcess(args, 113, "", "Could not find service")
        return subprocess.CompletedProcess(args, 0, "", "")

    return recover


@pytest.mark.parametrize("disabled", [False, True])
def test_dead_owner_restores_stopped_jobs_before_next_hold(fleet, jobs, disabled):
    marker, state, alerts = fleet
    state["disabled"] = disabled
    if disabled:
        jobs.remove("fleet-watchdog")
    before = jobs.copy()
    maintenance._quiesce_services(maintenance.DEFAULT_SERVICES, {})
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), pid=12345)))

    maintenance.recover_fleet_watchdog_hold(path=marker, command_runner=recovery_runner(jobs), alert_path=alerts)
    assert jobs == before and not marker.exists()


@pytest.mark.parametrize("action", ["quiesce", "resume"])
def test_operator_during_hold(fleet, jobs, tmp_path, monkeypatch, action):
    from tests.test_fleet_watchdog import InstallerHarness

    harness = InstallerHarness(tmp_path)
    setup = harness.run("fleet-watchdog")
    assert setup.process.returncode == 0, setup.process.stderr
    monkeypatch.setattr(maintenance, "PAUSE_SENTINEL_PATH", harness.home / ".local/share/brainlayer/pause.sentinel")
    receipt = {}
    maintenance._quiesce_services(("watch",), receipt)
    result = harness.run("fleet-watchdog-" + action)
    if action == "resume":
        assert result.process.returncode and "maintenance hold" in result.process.stderr and not result.commands
    else:
        assert result.process.returncode == 0, result.process.stderr
    assert maintenance._resume_services(tmp_path, ("watch",), receipt) == []
    assert ("fleet-watchdog" in jobs) == (action == "resume")
    assert "watch" in jobs and not maintenance._watchdog_hold_path().exists()


def test_crash_inside_bootout_waits_for_late_exit(fleet, jobs, monkeypatch):
    marker, _, alerts = fleet
    before = jobs.copy()
    stop = maintenance._bootout_service

    def crash(service):
        if service == "watch":
            raise SystemExit(9)
        return stop(service)

    monkeypatch.setattr(maintenance, "_bootout_service", crash)
    with pytest.raises(SystemExit):
        maintenance._quiesce_services(("watch",), {})
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), pid=12345)))
    assert "watch" in jobs
    # launchd returns one last loaded snapshot, then completes the stop
    # independently of whether recovery waits.
    run = recovery_runner(jobs)

    def late_exit(args):
        result = run(args)
        if args[1] == "print" and args[-1].endswith(".watch") and not observed:
            observed.append(True)
            jobs.remove("watch")
        return result

    observed = []
    monkeypatch.setattr(maintenance, "sleep", lambda _: None)

    maintenance.recover_fleet_watchdog_hold(path=marker, command_runner=late_exit, alert_path=alerts)
    assert jobs == before and not marker.exists()


def test_recovery_honors_disabled_paused_and_kept_down_jobs(fleet, jobs, monkeypatch):
    marker, _, _ = fleet
    jobs.add("index")
    monkeypatch.setenv("BRAINLAYER_MAINTENANCE_KEEP_DOWN", "index")
    maintenance._quiesce_services(maintenance.DEFAULT_SERVICES, {})
    monkeypatch.delenv("BRAINLAYER_MAINTENANCE_KEEP_DOWN")
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), pid=12345)))
    maintenance.PAUSE_SENTINEL_PATH.write_text(json.dumps({"labels": ["com.brainlayer.watch"]}))
    monkeypatch.setattr(maintenance, "is_launchd_label_disabled", lambda label, **kw: label.endswith(".drain"))
    maintenance.recover_fleet_watchdog_hold(command_runner=recovery_runner(jobs))
    assert not jobs.intersection({"index", "watch", "drain"})
    assert not marker.exists()


def test_failed_resume_and_recovery_keep_only_unresolved_job(fleet, jobs, monkeypatch, tmp_path):
    marker, _, _ = fleet
    monkeypatch.setenv("HOME", str(tmp_path))
    plist = tmp_path / "Library/LaunchAgents/com.brainlayer.drain.plist"
    plist.parent.mkdir(parents=True)
    plist.touch()
    receipt = {}
    maintenance._quiesce_services(maintenance.DEFAULT_SERVICES, receipt)

    def resume(root, name):
        if name == "drain":
            raise OSError("start failed")
        jobs.add(name)

    monkeypatch.setattr(maintenance, "_resume_service", resume)
    assert [name for name, _ in maintenance._resume_services(tmp_path, maintenance.DEFAULT_SERVICES, receipt)] == [
        "drain"
    ]
    record = json.loads(marker.read_text())
    assert record["jobs"] == ["drain"]
    marker.write_text(json.dumps(dict(record, pid=12345)))
    run = recovery_runner(jobs)

    def refuse(args):
        if args[1] == "bootstrap" and args[-1].endswith(".drain.plist"):
            return subprocess.CompletedProcess(args, 5, "", "start failed")
        return run(args)

    monkeypatch.setattr(maintenance, "run_command", lambda args, **kw: refuse(args))
    with pytest.raises(maintenance.MaintenanceAbort, match="com.brainlayer.drain"):
        maintenance._quiesce_services(maintenance.DEFAULT_SERVICES, {})
    assert json.loads(marker.read_text())["jobs"] == ["drain"]
    assert "drain" not in jobs
    maintenance.recover_fleet_watchdog_hold(command_runner=run)
    assert "drain" in jobs and not marker.exists()


def test_sigterm_inside_bootout_restores_job(fleet, jobs, monkeypatch):
    marker, _, _ = fleet
    before, receipt = jobs.copy(), {}
    stop = maintenance._bootout_service

    def interrupted(name):
        stop(name)
        if name == "watch":
            raise SystemExit(143)
        return True

    monkeypatch.setattr(maintenance, "_bootout_service", interrupted)
    with pytest.raises(SystemExit):
        maintenance._quiesce_services(("watch",), receipt)
    assert "watch" not in jobs
    assert maintenance._resume_services(marker.parent, ("watch",), receipt) == []
    assert jobs == before and not marker.exists()


def test_scrub_recovery_excludes_retired_job_and_restores_writers_first(fleet, jobs):
    from brainlayer.scrub_at_rest import LIVE_SERVICES

    marker, _, _ = fleet
    jobs.add("enrichment")
    maintenance._quiesce_services(LIVE_SERVICES, {})
    record = json.loads(marker.read_text())
    assert "enrichment" not in record["jobs"] and not jobs
    marker.write_text(json.dumps(dict(record, pid=12345)))
    starts = []
    run = recovery_runner(jobs)

    def track(args):
        if args[1] == "bootstrap":
            starts.append(args[-1].removesuffix(".plist").split(".")[-1].removeprefix("brainlayer-"))
        return run(args)

    maintenance.recover_fleet_watchdog_hold(command_runner=track)
    assert starts == ["drain", "watch", "health-check", "tier0-watchdog", "throughput-watchdog", "fleet-watchdog"]


@pytest.mark.parametrize("service", ["drain", "fleet-watchdog"])
def test_removed_job_reported_once_then_next_night_runs(fleet, jobs, monkeypatch, tmp_path, service):
    marker, _, _ = fleet
    monkeypatch.setenv("HOME", str(tmp_path))
    maintenance._quiesce_services(maintenance.DEFAULT_SERVICES, {})
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), pid=12345)))
    run = recovery_runner(jobs)
    label = maintenance._launchd_label(service)

    def missing(args):
        if args[1] == "bootstrap" and args[-1].endswith(f"/{label}.plist"):
            return subprocess.CompletedProcess(args, 5, "", "failed")
        return run(args)

    issues = []
    assert maintenance.recover_fleet_watchdog_hold(command_runner=missing, on_removed=issues.append)
    assert not maintenance.recover_fleet_watchdog_hold(command_runner=missing, on_removed=issues.append)
    assert len(issues) == 1 and label in issues[0]
    assert service not in jobs and not marker.exists()
    maintenance._quiesce_services(maintenance.DEFAULT_SERVICES, {})


@pytest.mark.parametrize("kind", ["active", "stale", "damaged"])
def test_resume_refusal_explains_next_step(tmp_path, kind):
    from brainlayer.process_start import pid_start_time
    from tests.test_fleet_watchdog import InstallerHarness

    harness = InstallerHarness(tmp_path)
    assert harness.run("fleet-watchdog").process.returncode == 0
    marker = harness.home / ".local/share/brainlayer/fleet-watchdog-hold.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    start = pid_start_time(os.getpid()) if kind == "active" else "reused"
    marker.write_text("{" if kind == "damaged" else json.dumps({"pid": os.getpid(), "pid_start_time": start}))
    result = harness.run("fleet-watchdog-resume")
    assert result.process.returncode and not result.commands
    hint = {"active": "wait for it to finish", "stale": "brainlayer health-check --heal", "damaged": str(marker)}
    assert hint[kind] in result.process.stderr
