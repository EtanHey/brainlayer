import fcntl
import json
import os
import plistlib
import sys
from types import SimpleNamespace

import pytest

from brainlayer import brainbar_auto_activation as auto
from brainlayer.brainbar_identity import JOBS
from tests._clock import patch_clock

REAL_BREW_PROCESSES = auto.brew_processes


@pytest.fixture
def monitor(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "job-alerts.json"))
    monkeypatch.setenv("BRAINBAR_UPDATE_ROOT", str(tmp_path / "update-root"))
    agents = tmp_path / "agents"
    agents.mkdir()
    app = tmp_path / "BrainBar.app"
    (app / "Contents/MacOS").mkdir(parents=True)
    info = app / "Contents/Info.plist"
    info.write_bytes(plistlib.dumps({"CFBundleShortVersionString": "1.5.99", "GitCommit": "abc"}))
    for label, binary in JOBS:
        (app / "Contents/MacOS" / binary).touch()
        (agents / f"{label}.plist").write_bytes(
            plistlib.dumps({"ProgramArguments": [str(app / "Contents/MacOS" / binary)]})
        )
    calls, alerts = [], []
    monkeypatch.setattr(auto, "brew_processes", lambda: [], raising=False)
    monkeypatch.setattr(auto, "running_bundle_matches", lambda *a: False, raising=False)
    monkeypatch.setattr(auto, "loaded", lambda *a: SimpleNamespace(returncode=113))
    monkeypatch.setattr(auto, "report", lambda *args: alerts.append(args))

    def run(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=1, stdout='{"ok":false,"reason":"blocked"}', stderr="")

    monkeypatch.setattr(auto.subprocess, "run", run)
    return auto.AutoActivator(agents, tmp_path / "state.json"), info, calls, alerts


def test_failure_is_durable_once_per_identity_and_alerted(monitor):
    worker, info, calls, alerts = monitor
    worker.tick()
    auto.AutoActivator(worker.agents, worker.state).tick()
    assert len(calls) == 1 and calls[0][1]["timeout"] <= 110
    assert alerts[-1][0] == "brainbar-activation" and "blocked" in alerts[-1][1]
    assert json.loads(worker.state.read_text())["identity"]["git_commit"] == "abc"
    info.write_bytes(plistlib.dumps({"CFBundleShortVersionString": "1.5.99", "GitCommit": "def"}))
    worker.tick()
    assert len(calls) == 2


@pytest.mark.parametrize("blocked", ["brew", "loaded", "missing"])
def test_ineligible_state_never_attempts_or_consumes_identity(monitor, monkeypatch, blocked):
    worker, _, calls, _ = monitor
    if blocked == "brew":
        monkeypatch.setattr(auto, "brew_processes", lambda: ["42 1 brew brew upgrade"])
    elif blocked == "loaded":
        monkeypatch.setattr(auto, "loaded", lambda *a: SimpleNamespace(returncode=0))
    else:
        (worker.agents / f"{JOBS[1][0]}.plist").unlink()
    worker.tick()
    assert not calls and not worker.state.exists()


def test_brew_started_during_preflight_defers_without_consuming_attempt(monitor, monkeypatch):
    worker, _, calls, _ = monitor
    states = iter([[], ["42 1 brew brew upgrade"]])
    monkeypatch.setattr(auto, "brew_processes", lambda: next(states, []))
    worker.tick()
    assert not calls and not worker.state.exists()


def test_success_clears_visible_alert(monitor, monkeypatch):
    worker, _, _, alerts = monitor
    monkeypatch.setattr(
        auto.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout='{"ok":true}', stderr="")
    )
    worker.tick()
    assert alerts[-1] == ("brainbar-activation", None)


def test_process_scan_catches_brew_ruby_and_orphan_child(monkeypatch):
    for output in [
        "42 1 ruby /opt/homebrew/Library/Homebrew/brew.rb upgrade\n43 42 curl curl download",
        "43 1 ruby /opt/homebrew/Library/Homebrew/vendor/portable-ruby/bin/ruby",
    ]:
        monkeypatch.setattr(auto, "process_table", lambda output=output: output)
        assert auto.brew_active()
    monkeypatch.setattr(auto, "process_table", lambda: "3 1 python python monitor.py")
    assert not auto.brew_active()


def test_supervisor_formula_wires_bounded_monitor(monkeypatch, tmp_path):
    from brainlayer import supervisor_jobs

    captured = {}
    manifest = tmp_path / "manifest"
    manifest.write_text(
        json.dumps(
            {
                "com.brainlayer.watch": {
                    "enabled": False,
                    "plist": {"Label": "com.brainlayer.watch", "ProgramArguments": ["unused"], "KeepAlive": True},
                }
            }
        )
    )
    manifest.chmod(0o600)
    monkeypatch.setattr(supervisor_jobs.sys, "platform", "darwin")

    class FakeSupervisor:
        def __init__(self, components, path):
            captured.update(components)

        async def run(self, **kwargs):
            pass

    monkeypatch.setattr(supervisor_jobs, "Supervisor", FakeSupervisor)
    supervisor_jobs.run_daemon(tmp_path / "manifest", tmp_path / "control.sock")
    child = captured["brainbar-activation"]
    assert child.interval <= 10 and child.run_timeout == 180
    assert "brainlayer.brainbar_auto_activation" in child.argv


def test_brew_deferral_is_not_a_failed_build_attempt(monitor, monkeypatch):
    worker, _, _, alerts = monitor

    def deferred(*a, **k):
        return SimpleNamespace(returncode=1, stdout='{"ok":false,"stage":"deferred"}', stderr="")

    monkeypatch.setattr(auto.subprocess, "run", deferred)
    worker.tick()
    assert not worker.state.exists() and not alerts


def test_activation_timeout_is_visible_and_never_retried(monitor, monkeypatch):
    worker, _, calls, alerts = monitor

    def timeout(*args, **kwargs):
        calls.append(args)
        raise auto.subprocess.TimeoutExpired(args, 110)

    monkeypatch.setattr(auto.subprocess, "run", timeout)
    worker.tick()
    worker.tick()
    assert len(calls) == 1 and alerts[-1][1]


def test_monitor_inherits_only_alert_and_db_routing(monkeypatch, tmp_path):
    from brainlayer import supervisor_jobs
    from brainlayer.service_supervisor import Component

    captured = {}
    source = Component(
        ("unused",),
        env={
            "BRAINLAYER_DB": "/fixture/db",
            "BRAINLAYER_JOB_ALERT_PATH": "/fixture/alerts",
            "GOOGLE_API_KEY": "do-not-copy",
        },
    )
    manifest = tmp_path / "manifest"
    manifest.write_text(
        json.dumps(
            {
                "com.brainlayer.observability": {
                    "enabled": False,
                    "plist": {
                        "Label": "com.brainlayer.observability",
                        "ProgramArguments": ["unused"],
                        "KeepAlive": True,
                        "EnvironmentVariables": source.env,
                    },
                }
            }
        )
    )
    manifest.chmod(0o600)
    monkeypatch.setattr(supervisor_jobs.sys, "platform", "darwin")

    class FakeSupervisor:
        def __init__(self, components, path):
            captured.update(components)

        async def run(self, **kwargs):
            pass

    monkeypatch.setattr(supervisor_jobs, "Supervisor", FakeSupervisor)
    supervisor_jobs.run_daemon(tmp_path / "manifest", tmp_path / "control.sock")
    env = captured["brainbar-activation"].env
    assert env["BRAINLAYER_JOB_ALERT_PATH"] == "/fixture/alerts"
    assert env["BRAINLAYER_DB"] == "/fixture/db" and "GOOGLE_API_KEY" not in env


def test_interrupted_attempt_raises_attention_without_retry(monitor):
    worker, info, calls, alerts = monitor
    worker.state.write_text(
        json.dumps(
            {"identity": {"app": str(info.parents[1]), **auto.app_identity(info.parents[1])}, "stage": "attempted"}
        )
    )
    worker.tick()
    assert not calls and alerts[-1][0] == "brainbar-activation"
    assert "interrupted" in alerts[-1][1]


@pytest.mark.parametrize("stage", ["ready", "failed"])
def test_same_build_reinstall_rearms_once(monitor, stage):
    worker, info, calls, _ = monitor
    app = info.parents[1]
    worker.state.write_text(json.dumps({"identity": {"app": str(app), **auto.app_identity(app)}, "stage": stage}))
    binary = app / "Contents/MacOS/BrainBar"
    replacement = binary.with_suffix(".new")
    replacement.touch()
    replacement.replace(binary)
    worker.tick()
    auto.AutoActivator(worker.agents, worker.state).tick()
    assert len(calls) == 1


def test_loaded_current_bundle_records_ready_and_respects_later_bootout(monitor, monkeypatch):
    worker, _, calls, _ = monitor
    monkeypatch.setattr(auto, "loaded", lambda *a: SimpleNamespace(returncode=0))
    monkeypatch.setattr(auto, "running_bundle_matches", lambda *a: True)
    worker.tick()
    assert json.loads(worker.state.read_text())["stage"] == "ready"
    monkeypatch.setattr(auto, "running_bundle_matches", lambda *a: pytest.fail("ready identity should stay suppressed"))
    worker.tick()
    monkeypatch.setattr(auto, "loaded", lambda *a: SimpleNamespace(returncode=113))
    monkeypatch.setattr(auto, "running_bundle_matches", lambda *a: False)
    auto.AutoActivator(worker.agents, worker.state).tick()
    assert not calls


def test_loaded_stale_bundle_does_not_consume_identity(monitor, monkeypatch):
    worker, _, calls, _ = monitor
    monkeypatch.setattr(auto, "loaded", lambda *a: SimpleNamespace(returncode=0))
    worker.tick()
    assert not calls and not worker.state.exists()


def test_brew_deferral_alert_is_durable_names_all_matches_and_recovers(monitor, monkeypatch):
    worker, _, calls, alerts = monitor
    now = [1000.0]
    patch_clock(monkeypatch, auto, time=lambda: now[0])
    processes = ["42 brew", "43 ruby"]
    monkeypatch.setattr(auto, "brew_processes", lambda: processes)
    # Brew can already have removed the cask plists; monitoring must still work.
    for path in worker.agents.glob("*.plist"):
        path.unlink()
    worker.tick()
    now[0] += 600
    auto.AutoActivator(worker.agents, worker.state).tick()
    assert not alerts
    now[0] += 1
    auto.AutoActivator(worker.agents, worker.state).tick()
    assert len(alerts) == 1 and all(row in alerts[0][1] for row in processes)
    now[0] += 100
    worker.tick()
    assert len(alerts) == 1 and not calls and not worker.state.exists()
    monkeypatch.setattr(auto, "brew_processes", lambda: [])
    worker.tick()
    assert alerts[-1] == (alerts[0][0], None)


@pytest.mark.parametrize("interruption", ["brew_ends", "label_loaded"])
def test_brew_deferral_requires_continuous_absence(monitor, monkeypatch, interruption):
    worker, _, calls, alerts = monitor
    now = [1000.0]
    patch_clock(monkeypatch, auto, time=lambda: now[0])
    monkeypatch.setattr(auto, "brew_processes", lambda: ["42 1 brew brew upgrade"])
    worker.tick()
    now[0] += 599
    if interruption == "brew_ends":
        monkeypatch.setattr(auto, "brew_processes", lambda: [])
        monkeypatch.setattr(auto, "loaded", lambda *a: SimpleNamespace(returncode=0))
    else:
        monkeypatch.setattr(auto, "loaded", lambda *a: SimpleNamespace(returncode=0))
    worker.tick()
    monkeypatch.setattr(auto, "brew_processes", lambda: ["43 1 brew brew upgrade"])
    monkeypatch.setattr(auto, "loaded", lambda *a: SimpleNamespace(returncode=113))
    now[0] += 2
    worker.tick()
    assert not alerts and not calls


def test_process_scan_reports_every_matching_process(monkeypatch):
    rows = ["42 1 brew brew upgrade", "43 1 ruby /Homebrew/brew.rb reinstall"]
    monkeypatch.setattr(auto, "process_table", lambda: "\n".join(rows + ["44 1 python python worker.py"]))
    assert auto.brew_processes() == ["42 brew", "43 ruby"]


@pytest.mark.parametrize("token", ["ghp_" + "A" * 36, "opaque-synthetic-credential-123456789"])
def test_brew_deferral_discards_argv_before_every_alert_sink(tmp_path, monkeypatch, caplog, token):
    from brainlayer import job_alerts

    rows = [
        f"{pid} 1 /opt/homebrew/Library/Homebrew/shims/shared/curl "
        f'/opt/homebrew/Library/Homebrew/shims/shared/curl --header "Authorization: token {token}" '
        f"https://fixture.invalid/?access_token={token}"
        for pid in range(42, 49)
    ]
    monkeypatch.setattr(auto, "process_table", lambda: "\n".join(rows))
    monkeypatch.setattr(auto, "loaded", lambda *a: SimpleNamespace(returncode=113))
    now = [1000.0]
    patch_clock(monkeypatch, auto, time=lambda: now[0])
    reasons, notifications = [], []
    alert_file = tmp_path / "job-alerts.json"

    def report(key, reason):
        reasons.append(reason)
        return job_alerts.report(key, reason, path=alert_file, notify=notifications.append)

    monkeypatch.setattr(auto, "report", report)
    worker = auto.AutoActivator(tmp_path / "agents", tmp_path / "state.json")
    worker.tick()
    now[0] += 601
    worker.tick()
    assert reasons and notifications and caplog.records and alert_file.is_file()
    for value in [
        *reasons,
        *notifications,
        alert_file.read_text(),
        caplog.text,
        repr([r.args for r in caplog.records]),
    ]:
        assert token not in value
        assert "Authorization" not in value and "fixture.invalid" not in value
        assert "/Homebrew/" not in value
    assert auto.brew_processes() == [f"{pid} curl" for pid in range(42, 49)]
    assert reasons == [
        "BrainBar activation deferred by Homebrew for >10 minutes: 42 curl; 43 curl; 44 curl; 45 curl; 46 curl; +2 more"
    ]


def test_malformed_process_rows_never_refuse_the_scan(monkeypatch):
    # A process exiting or exec-ing mid-scan can leave a row with empty args or
    # a torn pid; one such row must not make the whole table unreadable.
    rows = [
        "42 1 brew",
        "43 1 python",
        "pid 1 ruby /Homebrew/brew.rb upgrade",
        "",
        "44",
        "45 1 ruby /Homebrew/brew.rb reinstall",
        "46 1 python python worker.py",
    ]
    monkeypatch.setattr(auto, "process_table", lambda: "\n".join(rows))
    assert auto.brew_processes() == ["42 brew", "45 ruby"]
    # The automatic activate child catches ValueError and cleans up; keep that type.
    monkeypatch.setattr(auto, "process_table", lambda: "garbage\n44")
    with pytest.raises(ValueError, match="unreadable process table"):
        auto.brew_active()


@pytest.mark.parametrize("table", ["", "garbage\n", "pid ppid comm args\n44\n"])
def test_unusable_process_table_is_counted_never_refused(monitor, monkeypatch, table):
    worker, _, calls, alerts = monitor
    monkeypatch.setattr(auto, "brew_processes", REAL_BREW_PROCESSES)
    monkeypatch.setattr(auto, "process_table", lambda: table)
    for _ in range(11):
        auto.AutoActivator(worker.agents, worker.state).tick()
    assert not alerts and not calls
    assert json.loads(worker.state.with_suffix(".scan.json").read_text()) == {"failures": 11}
    worker.tick()
    assert alerts == [
        ("brainbar-activation", "BrainBar activation process scan failed for >=12 ticks: unreadable process table")
    ]


def test_process_scan_scrubs_and_bounds_executable_basename(monkeypatch):
    token = "ghp_" + "B" * 36
    monkeypatch.setattr(auto, "process_table", lambda: f"42 1 /private/{token} /Homebrew/child --secret private")
    assert auto.brew_processes() == ["42 [REDACTED:github]"]
    monkeypatch.setattr(auto, "process_table", lambda: f"42 1 /private/{'x' * 300} /Homebrew/child")
    assert auto.brew_processes() == ["42 " + "x" * 128]


@pytest.mark.parametrize("error", [auto.subprocess.TimeoutExpired(["ps", "private-argv"], 5), OSError("private-argv")])
@pytest.mark.parametrize("codes", [(113, 113), (0, 113), (113, 1)])
def test_scan_failures_are_transient_durable_and_recover(monitor, monkeypatch, error, codes):
    from brainlayer import job_alerts

    worker, _, calls, alerts = monitor
    alert_file = worker.state.with_name("alerts.json")
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(alert_file))
    monkeypatch.setattr(
        auto,
        "report",
        lambda key, reason: (alerts.append((key, reason)), job_alerts.report(key, reason, notify=lambda _: None)),
    )
    worker.state.write_text('{"stage":"ready","identity":{}}')
    brew_state = worker.state.with_suffix(".brew.json")
    brew_state.write_text('{"since":1000,"alerted":true}')
    before = worker.state.read_bytes(), brew_state.read_bytes()

    def fail():
        raise error

    monkeypatch.setattr(auto, "brew_processes", fail)
    monkeypatch.setattr(
        auto, "loaded", lambda label: SimpleNamespace(returncode=codes[[x[0] for x in JOBS].index(label)])
    )
    for _ in range(11):
        auto.AutoActivator(worker.agents, worker.state).tick()
    assert not alerts and not calls
    assert (worker.state.read_bytes(), brew_state.read_bytes()) == before
    auto.AutoActivator(worker.agents, worker.state).tick()
    assert bool(alerts) == (codes == (113, 113))
    assert "private-argv" not in repr(alerts)
    if alerts:
        assert type(error).__name__ in alerts[-1][1]
    # Recovery must clear even if no plists remain, without erasing other failures.
    for path in worker.agents.glob("*.plist"):
        path.unlink()
    monkeypatch.setattr(auto, "brew_processes", lambda: [])
    worker.tick()
    assert "brainbar-activation" not in job_alerts.active_alerts()
    monkeypatch.setattr(auto, "brew_processes", fail)
    worker.tick()
    assert "brainbar-activation" not in job_alerts.active_alerts()


@pytest.mark.parametrize(
    "reason,cleared",
    [
        (
            "BrainBar activation monitor refused: Command '['/bin/ps', '-axo', 'pid=,ppid=,comm=,args=']' timed out after 5 seconds",
            True,
        ),
        ("BrainBar activation monitor refused: unreadable process table", True),
        (
            "BrainBar activation monitor refused: Command '['/usr/sbin/lsof', '-a', '-p', '972', '-d', 'txt', '-F', 'Din']' timed out after 9.8 seconds",
            True,
        ),
        ("BrainBar activation monitor refused: Command '['/bin/launchctl', 'print']' timed out", True),
        ("BrainBar activation monitor refused: running-bundle inspection deadline exceeded", True),
        ("BrainBar activation failed: blocked", False),
        ("BrainBar activation was interrupted; run brainlayer brainbar activate", False),
    ],
)
def test_successful_scan_clears_only_scan_alerts(monitor, monkeypatch, reason, cleared):
    from brainlayer import job_alerts

    worker, _, _, _ = monitor
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(worker.state.with_name("alerts.json")))
    job_alerts.report("brainbar-activation", reason, notify=lambda _: None)
    monkeypatch.setattr(auto, "report", lambda key, reason: job_alerts.report(key, reason, notify=lambda _: None))
    for path in worker.agents.glob("*.plist"):
        path.unlink()
    worker.tick()
    assert ("brainbar-activation" not in job_alerts.active_alerts()) == cleared


@pytest.mark.parametrize("source", ["identity", "launchd", "brew_launchd"])
@pytest.mark.parametrize("error", [auto.subprocess.TimeoutExpired(["private"], 5), TimeoutError("private")])
def test_inspection_timeout_is_counted_without_refusal_when_jobs_loaded(monitor, monkeypatch, source, error):
    worker, _, calls, alerts = monitor

    def fail(*args):
        raise error

    monkeypatch.setattr(auto, "loaded", lambda *a: SimpleNamespace(returncode=0))
    if source == "identity":
        monkeypatch.setattr(auto, "running_bundle_matches", fail)
    elif source == "launchd":
        monkeypatch.setattr(auto, "loaded", fail)
    else:
        monkeypatch.setattr(auto, "brew_processes", lambda: ["42 brew"])
        monkeypatch.setattr(auto, "loaded", fail)
    for count in range(1, 13):
        worker.tick()
        assert json.loads(worker.state.with_suffix(".scan.json").read_text()) == {"failures": count}
    assert not alerts and not calls


def test_second_scan_failure_never_launches_and_successful_scan_resets_count(monitor, monkeypatch):
    worker, _, calls, alerts = monitor
    scans = 0

    def scan():
        nonlocal scans
        scans += 1
        if scans % 2 == 0:
            raise OSError("private-argv")
        return []

    monkeypatch.setattr(auto, "brew_processes", scan)
    for _ in range(11):
        auto.AutoActivator(worker.agents, worker.state).tick()
    assert not calls and not alerts and not worker.state.exists()
    worker.tick()
    assert not calls and not worker.state.exists()
    assert not alerts
    assert json.loads(worker.state.with_suffix(".scan.json").read_text()) == {"failures": 1}


@pytest.mark.parametrize(
    "scan_reason",
    [
        "BrainBar activation process scan failed for >=12 ticks: TimeoutExpired",
        "BrainBar activation monitor refused: Command '['/bin/ps', '-axo']' timed out after 5 seconds",
        "BrainBar activation monitor refused: [Errno 11] Resource temporarily unavailable",
    ],
)
def test_scan_recovery_keeps_new_activation_failure_visible(monitor, monkeypatch, scan_reason):
    from brainlayer import job_alerts

    worker, _, calls, _ = monitor
    job_alerts.report("brainbar-activation", scan_reason, notify=lambda _: None)
    monkeypatch.setattr(auto, "report", lambda key, reason: job_alerts.report(key, reason, notify=lambda _: None))
    worker.tick()
    assert len(calls) == 1
    assert (
        job_alerts.active_alerts()["brainbar-activation"]
        == "BrainBar activation failed: blocked; run brainlayer brainbar activate"
    )
    worker.tick()
    assert len(calls) == 1
    assert "activation failed: blocked" in job_alerts.active_alerts()["brainbar-activation"]


@pytest.mark.parametrize(
    "error",
    [
        OSError("launchctl private-argv"),
        auto.subprocess.TimeoutExpired(["launchctl", "private-argv"], 5),
        RuntimeError("launchctl private-argv"),
    ],
)
def test_scan_failure_with_unknown_loaded_state_does_not_alert(monitor, monkeypatch, error):
    worker, _, calls, alerts = monitor
    worker.state.with_suffix(".scan.json").write_text('{"failures":11}')

    def fail_scan():
        raise OSError("ps private-argv")

    def fail_loaded(label):
        raise error

    monkeypatch.setattr(auto, "brew_processes", fail_scan)
    monkeypatch.setattr(auto, "loaded", fail_loaded)
    worker.tick()
    assert not alerts and not calls and not worker.state.exists()


def test_successful_scan_resets_counter_before_later_tick_error(monitor):
    worker, _, calls, alerts = monitor
    failures = worker.state.with_suffix(".scan.json")
    failures.write_text('{"failures":11}')
    (worker.agents / f"{JOBS[0][0]}.plist").write_text("invalid plist")
    with pytest.raises(plistlib.InvalidFileException):
        worker.tick()
    assert not failures.exists()
    assert not calls and not alerts


@pytest.mark.parametrize("legacy", [False, True])
def test_non_scan_errno_never_flaps_after_one_shot_migration(monitor, monkeypatch, legacy):
    from brainlayer import job_alerts

    worker, _, calls, alerts = monitor
    notifications = []
    if legacy:
        job_alerts.report(
            "brainbar-activation", "BrainBar activation monitor refused: [Errno 11] old scan", notify=lambda _: None
        )

    def report(key, reason):
        alerts.append((key, reason))
        return job_alerts.report(key, reason, notify=notifications.append)

    monkeypatch.setattr(auto, "report", report)

    def fail_identity(app):
        raise PermissionError(13, "fixture identity denied")

    def fail_scan():
        raise OSError("fixture scan unavailable")

    with monkeypatch.context() as scan_patch:
        scan_patch.setattr(auto, "brew_processes", fail_scan)
        worker.tick()
    assert not worker.state.with_suffix(".scan-migration.json").exists()
    monkeypatch.setattr(auto, "app_identity", fail_identity)
    for _ in range(3):
        with pytest.raises(PermissionError) as failure:
            auto.AutoActivator(worker.agents, worker.state).tick()
        report("brainbar-activation", f"BrainBar activation monitor refused: {failure.value}")
        assert "[Errno 13]" in job_alerts.active_alerts()["brainbar-activation"]
    assert sum(reason is None for _, reason in alerts) == int(legacy)
    assert sum(reason is not None for _, reason in alerts) == 3
    assert len(notifications) == 1
    assert worker.state.with_suffix(".scan-migration.json").is_file()
    assert not calls


def test_unwritable_migration_never_clears_or_flaps(monitor, monkeypatch):
    from brainlayer import job_alerts

    worker, _, calls, alerts = monitor
    reason = "BrainBar activation monitor refused: [Errno 11] old scan"
    job_alerts.report("brainbar-activation", reason, notify=lambda _: None)
    notifications = []

    def report(key, reason):
        alerts.append((key, reason))
        return job_alerts.report(key, reason, notify=notifications.append)

    def unwritable(path, payload):
        assert path == worker.state.with_suffix(".scan-migration.json")
        raise PermissionError(13, "fixture migration denied")

    monkeypatch.setattr(auto, "report", report)
    monkeypatch.setattr(auto, "_atomic_write_json", unwritable)
    for _ in range(3):
        with pytest.raises(PermissionError) as failure:
            auto.AutoActivator(worker.agents, worker.state).tick()
        report("brainbar-activation", f"BrainBar activation monitor refused: {failure.value}")
        assert job_alerts.active_alerts()["brainbar-activation"] == reason
    assert len(alerts) == 3 and all(reason is not None for _, reason in alerts)
    assert not notifications and not calls
    assert not worker.state.with_suffix(".scan-migration.json").exists()


def _hold_custody(tmp_path, mode=fcntl.LOCK_EX):
    """Take update-custody.lock the way the updater's Ruby supervisor does, as a separate holder."""
    (tmp_path / "update-root").mkdir(exist_ok=True)
    holder = (tmp_path / "update-root/update-custody.lock").open("a")
    try:
        fcntl.flock(holder, mode | fcntl.LOCK_NB)
    except BlockingIOError:
        holder.close()
        raise
    return holder


def test_update_custody_defers_activation_and_the_lock_dies_with_its_holder(monitor, tmp_path):
    """A new build's tick must not launch while the updater restores plists and carries approval."""
    worker, _, calls, _ = monitor
    holder = _hold_custody(tmp_path)
    try:
        worker.tick()
        assert not calls and not worker.state.exists()
    finally:
        holder.close()  # A SIGKILLed or panicked updater releases custody the same way.
    worker.tick()
    assert len(calls) == 1


def test_update_cannot_take_custody_between_final_check_and_activation_child(monitor, monkeypatch, tmp_path):
    worker, _, calls, _ = monitor
    contended = []
    write = auto._atomic_write_json

    def attempted(path, payload):
        if payload.get("stage") == "attempted":  # Last step before the activation child starts.
            with pytest.raises(BlockingIOError):
                _hold_custody(tmp_path)
            contended.append(True)
        return write(path, payload)

    monkeypatch.setattr(auto, "_atomic_write_json", attempted)
    worker.tick()
    assert contended == [True] and len(calls) == 1
    _hold_custody(tmp_path).close()  # Released once the activation child has exited.


def test_update_deferral_alerts_after_fifteen_minutes_and_recovers(monitor, monkeypatch, tmp_path):
    worker, _, calls, alerts = monitor
    clock = [1000.0]
    monkeypatch.setattr(auto, "time", SimpleNamespace(time=lambda: clock[0]))
    holder = _hold_custody(tmp_path)
    try:
        worker.tick()
        clock[0] += 899
        worker.tick()
        assert not calls and not alerts
        clock[0] += 2
        worker.tick()
        worker.tick()
    finally:
        holder.close()
    update_alerts = [a for a in alerts if a[0] == "brainbar-activation-update"]
    assert len(update_alerts) == 1 and ">15 minutes" in update_alerts[0][1]
    worker.tick()
    assert ("brainbar-activation-update", None) in alerts
    assert len(calls) == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="BrainBar is supervised on macOS")
@pytest.mark.parametrize(
    "name, interval",
    [
        ("brainbar-activation", 5),
        ("throughput-watchdog", 60),
        ("health-check", 300),
        ("log-cap", 300),
        ("observability", 300),
        ("t3-ingest", 300),
        ("wal-checkpoint-fallback", 900),
        ("transcript-backup-recovery", 3600),
        ("database-upload-recovery", 3600),
        ("watch", 0),
        ("drain", 0),
        ("hotlane", 0),
    ],
)
def test_resident_supervisor_defers_keg_children_before_spawn(tmp_path, monkeypatch, name, interval):
    from brainlayer import service_supervisor
    from brainlayer.supervisor_jobs import with_brainbar_monitor

    update_root = tmp_path / "update"
    update_root.mkdir()
    monkeypatch.setenv("BRAINBAR_UPDATE_ROOT", str(update_root))
    path = tmp_path / "control.sock"
    components = with_brainbar_monitor({name: service_supervisor.Component(("/fake/keg",), interval=interval)}, path)
    supervisor = service_supervisor.Supervisor(components, path)
    child = components[name]
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("would start keg Python")

    monkeypatch.setattr(service_supervisor, "gated_spawn", spy)
    with (update_root / "update-custody.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervisor._start(child)
        assert not calls
        assert child.error == "BrainBar is updating"

    (update_root / "update-state").write_text("op\nformula\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="would start keg Python"):
        supervisor._start(child)
    assert len(calls) == 1
    calls.clear()

    (update_root / "update-state").write_text("op\nsuccess\n", encoding="utf-8")
    pid_file = update_root / "update.lock/pid"
    pid_file.parent.mkdir()
    pid_file.write_text(str(os.getpid()), encoding="ascii")
    with pytest.raises(RuntimeError, match="would start keg Python"):
        supervisor._start(child)
    assert len(calls) == 1
    assert bool(calls[0].get("extra_fds")) == bool(interval)
    assert child.failures == 0


@pytest.mark.parametrize("phase", ["waiting", "recovery-required", "quiesce", "formula", ""])
@pytest.mark.parametrize("pid", ["2147483647", str(os.getpid())], ids=["dead", "reused"])
def test_activation_admits_stale_receipt(monitor, phase, pid):
    worker, _, _, _ = monitor
    root = worker.update_root
    root.mkdir(parents=True)
    (root / "update-state").write_text(f"op\n{phase}\n")
    (root / "update.lock").mkdir()
    (root / "update.lock/pid").write_text(pid)
    with worker.update_custody():
        pass


def test_update_drain_refuses_live_interval_then_stops_only_continuous_jobs(tmp_path, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from brainlayer.service_supervisor import Component, Supervisor

    root = tmp_path / "update"
    lock = root / "update.lock"
    lock.mkdir(parents=True)
    (lock / "pid").write_text(str(os.getpid()))
    watch = Component(("watch",), update_root=root)
    recovery = Component(("database-upload-recovery",), interval=3600, update_root=root)
    disabled = Component(("disabled",), update_root=root)
    disabled.paused = True
    disabled.pause_owner = "operator"
    recovery.process = SimpleNamespace(poll=lambda: None)
    supervisor = Supervisor({"watch": watch, "recovery": recovery, "disabled": disabled}, tmp_path / "control.sock")
    stop_child = AsyncMock()
    monkeypatch.setattr(supervisor, "_stop_child", stop_child)

    async def drain():
        with pytest.raises(ValueError, match="live update owner"):
            await supervisor._drain_for_update("1")
        with pytest.raises(ValueError, match="live update owner"):
            await supervisor._drain_for_update(str(os.getpid()))
        with (root / "update-custody.lock").open("a") as custody:
            fcntl.flock(custody, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with pytest.raises(RuntimeError, match="interval work still running"):
                await supervisor._drain_for_update(str(os.getpid()))
            stop_child.assert_not_awaited()
            recovery.process = None
            await supervisor._drain_for_update(str(os.getpid()))

    asyncio.run(drain())
    assert {id(call.args[0]) for call in stop_child.await_args_list} == {id(watch), id(disabled)}
    assert disabled.paused and disabled.pause_owner == "operator"
    assert not watch.paused


def test_drain_rechecks_owner_after_pending_startup(tmp_path, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from brainlayer.service_supervisor import Component, Supervisor

    root = tmp_path / "update"
    lock = root / "update.lock"
    lock.mkdir(parents=True)
    (lock / "pid").write_text(str(os.getpid()))
    supervisor = Supervisor({"watch": Component(("watch",), update_root=root)}, tmp_path / "control.sock")
    stop = AsyncMock()
    monkeypatch.setattr(supervisor, "_stop_child", stop)
    with (root / "update-custody.lock").open("a") as custody:
        fcntl.flock(custody, fcntl.LOCK_EX | fcntl.LOCK_NB)

        async def finish_start(_child):
            fcntl.flock(custody, fcntl.LOCK_UN)

        monkeypatch.setattr(supervisor, "_wait_start", finish_start)
        with pytest.raises(ValueError, match="live update owner"):
            asyncio.run(supervisor._drain_for_update(str(os.getpid())))
    stop.assert_not_awaited()


def test_drain_waits_for_all_stops_before_reporting_error(tmp_path, monkeypatch):
    import asyncio

    from brainlayer.service_supervisor import Component, Supervisor

    root = tmp_path / "update"
    lock = root / "update.lock"
    lock.mkdir(parents=True)
    (lock / "pid").write_text(str(os.getpid()))
    watch = Component(("watch",), update_root=root)
    hotlane = Component(("hotlane",), update_root=root)
    supervisor = Supervisor({"watch": watch, "hotlane": hotlane}, tmp_path / "control.sock")

    async def run():
        started, finish = asyncio.Event(), asyncio.Event()

        async def stop(child):
            if child is watch:
                raise RuntimeError("watch cleanup failed")
            started.set()
            await finish.wait()

        monkeypatch.setattr(supervisor, "_stop_child", stop)
        drain = asyncio.create_task(supervisor._drain_for_update(str(os.getpid())))
        try:
            await asyncio.wait_for(started.wait(), 2)
            done, pending = await asyncio.wait({drain}, timeout=0.05)
            assert not done and drain in pending
        finally:
            finish.set()
            with pytest.raises(RuntimeError, match="watch cleanup failed"):
                await drain

    with (root / "update-custody.lock").open("a") as custody:
        fcntl.flock(custody, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run())


def test_only_verified_replacement_continuous_jobs_start_during_consolidation(tmp_path, monkeypatch):
    from brainlayer import service_supervisor

    root = tmp_path / "update"
    lock = root / "update.lock"
    lock.mkdir(parents=True)
    (lock / "pid").write_text(str(os.getpid()))
    (lock / "operation").write_text("op")
    verified = tmp_path / "new-keg"
    verified.mkdir()
    verified_stat = verified.stat()
    receipt = lock / "verified-keg"
    receipt.write_text(f"{os.getpid()}\nother-operation\n{verified}\n{verified_stat.st_dev}\n{verified_stat.st_ino}\n")
    watch = service_supervisor.Component(("watch",), update_root=root)
    interval = service_supervisor.Component(("backup",), update_root=root, interval=60)
    supervisor = service_supervisor.Supervisor({"watch": watch, "backup": interval}, tmp_path / "control.sock")
    supervisor.keg_path = verified

    def spy(*args, **kwargs):
        raise RuntimeError("starts verified continuous job")

    monkeypatch.setattr(service_supervisor, "gated_spawn", spy)
    with (root / "update-custody.lock").open("a") as custody:
        fcntl.flock(custody, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervisor._start(watch)
        assert watch.error == "BrainBar is updating"
        receipt.write_text(f"{os.getpid()}\nop\n{verified}\n{verified_stat.st_dev}\n{verified_stat.st_ino}\n")
        supervisor._start(interval)
        assert interval.error == "BrainBar is updating"
        supervisor.keg_path = tmp_path / "old-keg"
        supervisor._start(watch)
        assert watch.error == "BrainBar is updating"
        supervisor.keg_path = verified
        with pytest.raises(RuntimeError, match="starts verified continuous job"):
            supervisor._start(watch)


def test_idle_activation_starts_per_day(monitor, monkeypatch):
    import asyncio

    from brainlayer import supervisor_jobs
    from brainlayer.service_supervisor import Supervisor

    worker, info, _, _ = monitor
    app = info.parents[1]
    monkeypatch.setenv("HOME", str(worker.state.parent))
    agents = worker.state.parent / "Library/LaunchAgents"
    agents.parent.mkdir()
    worker.agents.rename(agents)
    path = worker.state.with_name("control.sock")
    state = path.with_name("brainbar-activation.json")
    state.with_suffix(".lock").touch()
    state.write_text(json.dumps({"identity": {"app": str(app), **auto.app_identity(app)}, "stage": "ready"}))
    monkeypatch.setattr(supervisor_jobs.sys, "platform", "darwin")
    child = supervisor_jobs.with_brainbar_monitor({}, path)["brainbar-activation"]
    supervisor = Supervisor({"brainbar-activation": child}, path)
    starts = []

    def start(component):
        starts.append(now)
        code = {86400: 75, 86405: 1, 86410: -9}.get(now, 0)
        component.process = SimpleNamespace(poll=lambda: code, returncode=code)

    async def reap(component):
        component.process = None

    async def inline(operation, *args, **kwargs):
        return operation(*args)

    monkeypatch.setattr(supervisor, "_blocking", inline)
    monkeypatch.setattr(supervisor, "_start", start)
    monkeypatch.setattr(supervisor, "_reap", reap)

    async def day():
        nonlocal now
        for now in range(0, 86425, 5):
            await supervisor._start_pending(child)
            if child.process:
                supervisor._record_exit(child)
                await child.cleanup
                child.cleanup = None

    now = 0
    monkeypatch.setattr(auto, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    asyncio.run(day())
    assert "--report-ready" in child.argv
    assert starts[:480] == list(range(0, 86400, 180))
    assert starts[480:] == [86400, 86405, 86410, 86415]


@pytest.fixture
def ready_check(monitor):
    worker, info, _, _ = monitor
    app = info.parents[1]
    worker.state.write_text(json.dumps({"identity": {"app": str(app), **auto.app_identity(app)}, "stage": "ready"}))
    assert worker.tick() is True
    check = auto.ActivationCheck(worker.agents, worker.state, worker.update_root)
    assert not check.skip()
    check.ready = worker.tick()
    assert check.skip()
    return check


@pytest.mark.parametrize(
    "event", ["missing", "corrupt", "fifo", "attempted", "failed", "info", "plist", "scan", "brew", "update"]
)
def test_activation_change_requires_next_pass(ready_check, monitor, event):
    worker, info, _, _ = monitor
    if event in ("missing", "fifo"):
        worker.state.unlink()
        if event == "fifo":
            os.mkfifo(worker.state)
    elif event == "corrupt":
        worker.state.write_text("{")
    elif event in ("attempted", "failed"):
        worker.state.write_text(json.dumps({"stage": event}))
    elif event == "info":
        info.write_bytes(plistlib.dumps({"CFBundleShortVersionString": "2"}))
    elif event == "plist":
        (worker.agents / f"{JOBS[1][0]}.plist").unlink()
    else:
        worker.state.with_suffix(f".{event}.json").write_text("{}")
    assert not ready_check.skip()
    assert not ready_check.skip()  # No completion yet.


def test_activation_replacement_during_look(ready_check, monitor, monkeypatch):
    _, info, _, _ = monitor
    binary = info.parent / "MacOS/BrainBar"
    snapshot = ready_check._snapshot

    def replace_after_stat():
        before = snapshot()
        replacement = binary.with_suffix(".new")
        replacement.touch()
        replacement.replace(binary)
        return before

    monkeypatch.setattr(ready_check, "_snapshot", replace_after_stat)
    assert ready_check.skip()
    assert not ready_check.skip()


@pytest.mark.parametrize("delta", [-1, 3600])
def test_activation_wall_jump_forces_full_check(ready_check, monkeypatch, delta):
    patch_clock(monkeypatch, auto, time=lambda: ready_check.wall + delta)
    assert not ready_check.skip()


def test_busy_activation_and_brew_are_not_ready(ready_check, monitor, monkeypatch):
    worker, _, calls, _ = monitor
    with worker.state.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not ready_check.skip()
        assert not worker.tick()
    monkeypatch.setattr(auto, "brew_processes", lambda: ["brew"])
    assert not worker.tick()
    assert not calls


@pytest.mark.parametrize("case", ["ready", "brew", "failed", "busy"])
def test_main_reports_only_confirmed_ready_builds(monitor, monkeypatch, case):
    worker, info, calls, _ = monitor
    app = info.parents[1]
    stage = "failed" if case == "failed" else "ready"
    worker.state.write_text(json.dumps({"identity": {"app": str(app), **auto.app_identity(app)}, "stage": stage}))
    if case == "brew":
        monkeypatch.setattr(auto, "brew_processes", lambda: ["brew"])
    # Give the CLI only the invented worker and a private environment. The
    # process-wide socket guard remains in force for this test and its children.
    monkeypatch.setattr(auto, "AutoActivator", lambda agents, state: worker)
    monkeypatch.setattr(auto, "os", SimpleNamespace(environ={}))
    argv = ["activation", "--state", str(worker.state)]
    with worker.state.with_suffix(".lock").open("a") as lock:
        if case == "busy":
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setattr(sys, "argv", argv)
        assert auto.main() is None
        monkeypatch.setattr(sys, "argv", [*argv, "--report-ready"])
        if case == "ready":
            assert auto.main() is None
        else:
            with pytest.raises(SystemExit) as result:
                auto.main()
            assert result.value.code == 75
    assert not calls


def test_activation_rewrite_with_restored_size_and_mtime(ready_check, monitor):
    _, info, _, _ = monitor
    before = info.stat()
    info.write_bytes(info.read_bytes().replace(b"1.5.99", b"1.6.00"))
    os.utime(info, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = info.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (before.st_ino, before.st_size, before.st_mtime_ns)
    assert after.st_ctime_ns != before.st_ctime_ns
    assert not ready_check.skip()
