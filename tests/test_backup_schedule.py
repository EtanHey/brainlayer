"""Schedule tests use disposable installer homes and inert launchd jobs."""

import datetime as dt
import hashlib
import json
import os
import plistlib
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from tests import test_consolidation_plan, test_launchd_consolidation
from tests.test_consolidation_plan import DOMAIN, ROOT
from tests.test_launchd_consolidation import Launchctl, invoke
from tests.test_launchd_policy_reconcile import MAINTENANCE, _install_old_maintenance_schedule

setup = test_consolidation_plan.setup
job_app_host = test_launchd_consolidation.job_app_host

NAME = f"{MAINTENANCE}.plist"
SCHEDULE = {"Hour": 16, "Minute": 30}
TARGET = f"{DOMAIN}/{MAINTENANCE}"


class CalendarLaunchctl(Launchctl):
    def __init__(self):
        super().__init__()
        self.calendar = self.path = self.running_pid = None
        self.interval = None

    def __call__(self, argv):
        result = super().__call__(argv)
        action, target = argv[1:3]
        if action == "bootstrap" and result.returncode == 0:
            path = Path(argv[3])
            document = plistlib.loads(path.read_bytes())
            if document["Label"] == MAINTENANCE:
                self.path = path
                self.calendar = document.get("StartCalendarInterval")
        if action == "print" and target == TARGET and result.returncode == 0:
            entries = self.calendar if isinstance(self.calendar, list) else [self.calendar] if self.calendar else []
            lines = [f"{target} = {{", f"\tpath = {self.path}", "\tstate = not running"]
            if self.running_pid:
                lines.append(f"\tpid = {self.running_pid}")
            if entries:
                lines.append("\tevent triggers = {")
                for index, entry in enumerate(entries):
                    lines.extend(
                        [
                            f"\t\t{MAINTENANCE}.{index} => {{",
                            "\t\t\tstream = com.apple.launchd.calendarinterval",
                            "\t\t\tdescriptor = {",
                            *(f'\t\t\t\t"{key}" => {value}' for key, value in entry.items()),
                            "\t\t\t}",
                            "\t\t}",
                        ]
                    )
                lines.append("\t}")
            if self.interval:
                lines.append(f"\trun interval = {self.interval} seconds")
            lines.extend(["\tproperties = inferred program", "}"])
            result = subprocess.CompletedProcess(argv, 0, "\n".join(lines), "")
        return result


def entrypoints(fixture, runner, monkeypatch, *, keg="keg1"):
    from brainlayer import launchd_consolidation as migration
    from brainlayer import launchd_install

    home, _, env_file = fixture
    python = home / "opt/brainlayer/libexec/venv/bin/python"
    monkeypatch.setenv("BRAINLAYER_HOOK_PYTHON", str(python))
    migrate = migration.migrate
    install_impl = launchd_install._install
    monkeypatch.setattr(migration, "migrate", lambda **kw: migrate(**kw, alive=lambda _: False, verify=lambda: None))
    monkeypatch.setattr(launchd_install, "_install", lambda **kw: install_impl(**(kw | {"run": runner})))
    options = dict(
        home=home, templates=ROOT / "scripts/launchd", env_file=env_file, python=python, keg=keg, domain=DOMAIN
    )
    args = [token for name, value in options.items() for token in ("--" + name.replace("_", "-"), str(value))]
    return (
        lambda: launchd_install.install(**options, run=runner),
        lambda: launchd_install.main(["consolidate", *args]),
    )


def set_time(home, runner, **request):
    from brainlayer.backup_schedule import set_schedule
    from brainlayer.migration_runtime import LaunchdRuntime

    return set_schedule(home, LaunchdRuntime(DOMAIN, runner), "backup", **request)


def current(home, runner):
    from brainlayer.backup_schedule import list_schedule
    from brainlayer.migration_runtime import LaunchdRuntime

    return list_schedule(home, LaunchdRuntime(DOMAIN, runner))["jobs"][0]


def test_install_and_consolidate_keep_the_saved_1630_schedule(setup, job_app_host, monkeypatch):
    runner = CalendarLaunchctl()
    journal = _install_old_maintenance_schedule(setup, runner, SCHEDULE)
    home, agents, _ = setup
    receipt = home / ".local/share/brainlayer/supervisor/migration.json"
    path = agents / NAME
    raw = plistlib.dumps(plistlib.loads(path.read_bytes()))
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    journal["published_files"][NAME] = raw.hex()
    journal["published_sha256"][NAME] = journal["configuration_sha256"][MAINTENANCE] = digest
    journal["backup_schedule"] = {"enabled": True, "time": "16:30"}
    receipt.write_text(json.dumps(journal))
    runner.calendar = SCHEDULE

    install, consolidate = entrypoints(setup, runner, monkeypatch)
    install()
    consolidate()

    result = runner(["launchctl", "print", TARGET])
    assert '"Hour" => 16' in result.stdout
    assert '"Minute" => 30' in result.stdout


@pytest.fixture
def installed(setup, job_app_host):
    runner = CalendarLaunchctl()
    invoke(setup, runner)
    return setup[0], runner


def assert_roundtrip(fixture, runner, monkeypatch):
    home, agents, _ = fixture
    assert current(home, runner) | {"next_run": None} == {
        "enabled": True,
        "time": "14:00",
        "next_run": None,
        "editable": True,
        "source": "default",
        "id": "backup",
        "reason": "",
        "label": MAINTENANCE,
        "title": "Maintenance and backups",
    }
    assert set_time(home, runner, time="16:30")["job"]["time"] == "16:30"
    install, consolidate = entrypoints(fixture, runner, monkeypatch, keg="keg2")
    install()
    consolidate()
    assert current(home, runner)["time"] == "16:30"
    off = set_time(home, runner, off=True)
    assert off["status"] == "ok"
    assert off["job"]["enabled"] is False
    assert off["job"]["time"] == "16:30" and off["job"]["next_run"] is None
    install()
    consolidate()
    assert current(home, runner) == off["job"]
    assert "StartCalendarInterval" not in plistlib.loads((agents / NAME).read_bytes())
    resumed = set_time(home, runner, on=True)
    assert resumed["status"] == "ok"
    assert resumed["job"]["time"] == "16:30" and resumed["job"]["enabled"]
    assert current(home, runner)["time"] == "16:30"
    assert not any(call[0] in {"enable", "disable"} for call in runner.calls)


def test_set_off_on_survive_install_and_consolidate(setup, installed, monkeypatch):
    assert_roundtrip(setup, installed[1], monkeypatch)


@pytest.mark.parametrize("drift", [None, "disk", "loaded", "pending"])
def test_backup_health_recognizes_only_verified_schedule_off(installed, monkeypatch, tmp_path, drift):
    from brainlayer import observability_backup
    from tests.test_observability_backup import NOW, _assert_backups_schema, _command_env

    home, runner = installed
    assert set_time(home, runner, off=True)["status"] == "ok"
    env, recorder = _command_env(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: home)
    if drift == "disk":
        path = home / "Library/LaunchAgents" / NAME
        path.write_bytes(path.read_bytes() + b"\n")
    elif drift == "loaded":
        runner.interval = 60
    elif drift == "pending":
        path = home / ".local/share/brainlayer/supervisor/migration.json"
        journal = json.loads(path.read_bytes())
        journal.update(phase="migrating", backup_schedule_pending={"time": "16:30", "enabled": True})
        path.write_text(json.dumps(journal))

    def launchctl(argv, **kwargs):
        if argv[-1].endswith("/" + observability_backup.LABEL):
            return subprocess.CompletedProcess(argv, 113, b"", b"Could not find service")
        result = runner(["launchctl", "print", TARGET])
        return subprocess.CompletedProcess(argv, result.returncode, result.stdout.encode(), result.stderr.encode())

    monkeypatch.setattr(observability_backup.subprocess, "run", launchctl)
    health = observability_backup.build_backups_section(env=env, record_input=recorder, now=NOW)
    assert health["launchd"]["bootstrapped"] is (drift is None)
    assert health["db_snapshot"]["verified"] is True
    if drift:
        assert health["error_type"].startswith("maintenance_schedule_unavailable:")
    else:
        assert health["error_type"] is None
    _assert_backups_schema(health)


@pytest.mark.parametrize("off", [False, True])
def test_default_drops_only_schedule_override_and_survives_install(setup, installed, monkeypatch, off):
    home, runner = installed
    assert set_time(home, runner, time="16:30")["status"] == "ok"
    if off:
        assert set_time(home, runner, off=True)["status"] == "ok"
    receipt = home / ".local/share/brainlayer/supervisor/migration.json"
    journal = json.loads(receipt.read_bytes()) | {"future_setting": {"example": "keep"}}
    receipt.write_text(json.dumps(journal))

    reset = set_time(home, runner, default=True)

    assert reset["status"] == "ok"
    assert reset["job"]["source"] == "default" and reset["job"]["enabled"] and reset["job"]["time"] == "14:00"
    journal = json.loads(receipt.read_bytes())
    assert "backup_schedule" not in journal and journal["future_setting"] == {"example": "keep"}
    runner.calls.clear()
    assert set_time(home, runner, default=True)["job"]["time"] == "14:00"
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)
    install, consolidate = entrypoints(setup, runner, monkeypatch, keg="keg2")
    install()
    consolidate()
    assert current(home, runner)["source"] == "default"
    assert runner.calendar == {"Hour": 14, "Minute": 0}


def test_on_preserves_default_source_when_already_enabled(installed):
    home, runner = installed
    before = current(home, runner)
    assert before["enabled"] and before["source"] == "default"
    assert set_time(home, runner, on=True) == {"status": "ok", "job": before}


def test_failed_default_restores_user_off_setting(installed):
    home, runner = installed
    assert set_time(home, runner, time="16:30")["status"] == "ok"
    off = set_time(home, runner, off=True)["job"]
    runner.fail = MAINTENANCE
    failure = set_time(home, runner, default=True)
    assert failure["status"] == "error"
    assert failure["job"] == off
    assert current(home, runner) == off


@pytest.mark.parametrize("stage", ["intent", "unloaded", "published", "bootstrapped"])
def test_consolidate_recovers_an_interrupted_schedule_change(setup, installed, monkeypatch, stage):
    from brainlayer.backup_schedule import apply_setting

    home, runner = installed
    assert set_time(home, runner, time="16:30")["status"] == "ok"
    receipt = home / ".local/share/brainlayer/supervisor/migration.json"
    path = setup[1] / NAME
    old_receipt, old_plist = receipt.read_bytes(), path.read_bytes()
    requested = {"enabled": False, "time": "16:30"}
    journal = json.loads(old_receipt) | {"phase": "migrating", "backup_schedule_pending": requested}
    receipt.write_text(json.dumps(journal))
    if stage == "intent":
        assert "interrupted schedule change" in current(home, runner)["reason"]
    if stage != "intent":
        runner(["launchctl", "bootout", TARGET])
    if stage in {"published", "bootstrapped"}:
        path.write_bytes(apply_setting(old_plist, requested))
    if stage == "bootstrapped":
        runner(["launchctl", "bootstrap", DOMAIN, str(path)])

    _, consolidate = entrypoints(setup, runner, monkeypatch)
    consolidate()

    assert receipt.read_bytes() == old_receipt
    assert path.read_bytes() == old_plist
    assert current(home, runner)["time"] == "16:30"
    assert runner.calendar == SCHEDULE


def test_bootstrap_failure_restores_receipt_plist_and_loaded_calendar(installed):
    home, runner = installed
    assert set_time(home, runner, time="16:30")["status"] == "ok"
    paths = [home / "Library/LaunchAgents" / NAME, home / ".local/share/brainlayer/supervisor/migration.json"]
    before = [path.read_bytes() for path in paths]
    runner.fail = MAINTENANCE

    failure = set_time(home, runner, time="17:30")

    assert failure["status"] == "error"
    assert failure["job"]["time"] == "16:30"
    assert runner.calendar == SCHEDULE
    assert [path.read_bytes() for path in paths] == before


def test_failed_launchd_readback_restores_loaded_calendar(installed):
    home, runner = installed
    assert set_time(home, runner, time="16:30")["status"] == "ok"

    def unsupported_after_apply(argv):
        if runner.calendar == {"Hour": 17, "Minute": 30}:
            runner.interval = 42
        else:
            runner.interval = None
        return runner(argv)

    failure = set_time(home, unsupported_after_apply, time="17:30")

    assert failure["status"] == "error"
    assert failure["job"]["time"] == "16:30"
    assert runner.calendar == SCHEDULE


def test_holds_calendar_custody_and_refuses_hand_edited_plist(installed):
    from brainlayer.supervisor_guard import Custody

    home, runner = installed
    control = home / ".local/share/brainlayer/supervisor"
    runner.calls.clear()
    with Custody(control / "calendar"):
        failure = set_time(home, runner, off=True)
    assert failure["status"] == "error"
    assert "finishes" in failure["reason"]
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)

    path = home / "Library/LaunchAgents" / NAME
    raw = plistlib.dumps(plistlib.loads(path.read_bytes()) | {"Nice": 5})
    path.write_bytes(raw)
    failure = set_time(home, runner, time="04:10")
    assert failure["status"] == "error"
    assert "differs" in failure["reason"]
    assert path.read_bytes() == raw
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


def test_two_sets_hold_custody_through_each_readback(installed):
    home, runner = installed
    reading, release, entered, second_runtime_call = (threading.Event() for _ in range(4))
    first_thread = None

    def coordinated(argv):
        if threading.get_ident() == first_thread:
            if argv[1:3] == ["print", TARGET] and runner.calendar == SCHEDULE and not reading.is_set():
                reading.set()
                assert release.wait(5)
        else:
            second_runtime_call.set()
        return runner(argv)

    def first():
        nonlocal first_thread
        first_thread = threading.get_ident()
        return set_time(home, coordinated, time="16:30")

    def second():
        entered.set()
        return set_time(home, coordinated, time="17:45")

    with ThreadPoolExecutor(max_workers=2) as pool:
        first_set = pool.submit(first)
        try:
            assert reading.wait(5)
            second_set = pool.submit(second)
            assert entered.wait(5)
            assert not second_runtime_call.wait(0.15)
        finally:
            release.set()
        assert first_set.result(timeout=5)["job"]["time"] == "16:30"
        assert second_set.result(timeout=5)["job"]["time"] == "17:45"
    assert current(home, runner)["time"] == "17:45"


@pytest.mark.parametrize(
    "calendar, interval",
    [([SCHEDULE, {"Hour": 4, "Minute": 12}], None), (SCHEDULE | {"Weekday": 2}, None), (SCHEDULE, 3600)],
)
def test_unsupported_loaded_calendars_are_read_only(installed, calendar, interval):
    home, runner = installed
    runner.calendar, runner.interval = calendar, interval

    job = current(home, runner)

    assert not job["editable"] and job["enabled"]
    assert job["time"] is job["next_run"] is None
    assert job["reason"]


def test_unloaded_unknown_differs_from_operator_disable(installed):
    home, runner = installed
    runner.loaded.remove(MAINTENANCE)
    unknown = current(home, runner)
    assert not unknown["editable"] and unknown["enabled"]
    runner.disabled.add(MAINTENANCE)
    disabled = current(home, runner)
    assert not disabled["editable"] and not disabled["enabled"]
    assert "disabled directly" in disabled["reason"] and disabled["next_run"] is None


def test_retry_window_reads_saved_time_with_or_without_automatic_runs(installed, monkeypatch):
    from brainlayer.maintenance_calendar import _configured_calendar_start

    home, runner = installed
    monkeypatch.setenv("HOME", str(home))
    assert set_time(home, runner, time="16:30")["status"] == "ok"
    assert _configured_calendar_start() == dt.time(16, 30)
    assert set_time(home, runner, off=True)["status"] == "ok"
    assert _configured_calendar_start() == dt.time(16, 30)


def test_next_occurrence_uses_local_offset_across_dst():
    from brainlayer.launchd_calendar import next_occurrence

    zone = ZoneInfo("America/New_York")
    now = dt.datetime(2026, 3, 7, 18, tzinfo=zone)
    assert next_occurrence(dt.time(16, 30), now).isoformat() == "2026-03-08T16:30:00-04:00"
    assert next_occurrence(dt.time(2, 30), now).isoformat() == "2026-03-09T02:30:00-04:00"
    now = dt.datetime(2026, 11, 1, 1, 31, tzinfo=zone)
    assert next_occurrence(dt.time(1, 30), now).isoformat() == "2026-11-01T01:30:00-05:00"


@pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("BRAINLAYER_TEST_DISPOSABLE_LAUNCHD") != "1",
    reason="Requires explicit opt-in to a disposable macOS LaunchAgent",
)
def test_install_and_cli_with_real_disposable_launchd_calendar(setup, job_app_host, monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from brainlayer import launchd_install
    from brainlayer.cli import app

    label = f"com.brainlayer.schedule-proof.{uuid.uuid4().hex}"
    domain = f"gui/{os.getuid()}"
    target = f"{domain}/{label}"
    scratch = tmp_path / f"{label}.plist"
    fake = CalendarLaunchctl()
    loaded = False

    def native(*args):
        return subprocess.run(["/bin/launchctl", *args], capture_output=True, text=True, check=False)

    def route(argv):
        nonlocal loaded
        assert argv[0] == "launchctl"
        action, requested = argv[1:3]
        if action in {"print", "bootout"} and requested == TARGET:
            real = native(action, target)
            if action == "bootout" and real.returncode == 0:
                loaded = False
            if action == "print" and real.returncode == 0:
                real.stdout = real.stdout.replace(f"\tpath = {scratch}\n", f"\tpath = {setup[1] / NAME}\n")
            return real
        if action == "bootstrap" and requested == DOMAIN:
            document = plistlib.loads(Path(argv[3]).read_bytes())
            if document["Label"] == MAINTENANCE:
                inert = {"Label": label, "ProgramArguments": ["/usr/bin/true"]}
                if "StartCalendarInterval" in document:
                    inert["StartCalendarInterval"] = document["StartCalendarInterval"]
                scratch.write_bytes(plistlib.dumps(inert))
                real = native(action, domain, str(scratch))
                if real.returncode == 0:
                    loaded = True
                return real
        return fake(argv)

    route.calls = fake.calls
    try:
        invoke(setup, route)
        assert_roundtrip(setup, route, monkeypatch)
        cli = CliRunner()
        monkeypatch.setenv("HOME", str(setup[0]))

        def cli_transport(argv):
            argv = [*argv]
            assert argv[2] in {domain, f"{domain}/{MAINTENANCE}"}
            argv[2] = DOMAIN + argv[2][len(domain) :]
            return route(argv)

        monkeypatch.setattr(launchd_install, "command", cli_transport)

        def run_cli(*args, code=0):
            result = cli.invoke(app, ["schedule", *args, "--json"])
            assert result.exit_code == code, str(result.exception)
            assert result.stderr == ""
            return json.loads(result.stdout)

        assert run_cli("set", "backup", "--default")["job"]["source"] == "default"
        original = run_cli("list")["jobs"][0]
        assert original["time"] == "14:00" and original["source"] == "default"
        assert run_cli("set", "backup", "--off")["job"]["enabled"] is False
        assert run_cli("set", "backup", "--time", "16:30")["job"]["time"] == "16:30"
        assert run_cli("list")["jobs"][0]["time"] == "16:30"
        assert run_cli("set", "backup", "--default", "--off", code=1)["status"] == "error"
        assert run_cli("set", "backup", "--default")["job"]["time"] == "14:00"
        restored = run_cli("list")["jobs"][0]
        assert {k: restored[k] for k in ("enabled", "time", "source")} == {
            k: original[k] for k in ("enabled", "time", "source")
        }
        for triggers, reason in (
            ({"StartCalendarInterval": [SCHEDULE, {"Hour": 6, "Minute": 17}]}, "exactly one trigger"),
            ({"StartInterval": 3600}, "activation trigger"),
        ):
            assert native("bootout", target).returncode == 0
            loaded = False
            scratch.write_bytes(plistlib.dumps({"Label": label, "ProgramArguments": ["/usr/bin/true"], **triggers}))
            assert native("bootstrap", domain, str(scratch)).returncode == 0
            loaded = True
            unsupported = run_cli("list")["jobs"][0]
            assert not unsupported["editable"] and unsupported["enabled"]
            assert unsupported["time"] is unsupported["next_run"] is None
            assert reason in unsupported["reason"]
    finally:
        if loaded:
            assert native("bootout", target).returncode == 0
        assert native("print", target).returncode == 113
