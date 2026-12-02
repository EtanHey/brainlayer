"""Policy upgrades use fake homes and fake launchd; never activate installed jobs."""

import hashlib
import json
import plistlib
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.test_consolidation_plan import ROOT
from tests.test_consolidation_plan import setup as legacy_setup  # noqa: F401
from tests.test_launchd_consolidation import Launchctl, invoke
from tests.test_launchd_consolidation_recovery import PROBE, scratch
from tests.test_launchd_revert import revert
from tests.test_launchd_revert import setup as setup

HOT = "com.brainlayer.hotlane-brainbar"
WAL = "com.brainlayer.wal-checkpoint-fallback"


def plan_on_platform(platform):
    from brainlayer.policy_reconcile import plan

    def run(previous, templates):
        with patch.object(sys, "platform", platform):
            return plan(previous, templates)

    return run


def test_maintenance_template_reconciles_process_type_to_standard(tmp_path):
    label = "com.brainlayer.maintenance"
    template = ROOT / "scripts/launchd" / f"{label}.plist"
    requested = plistlib.loads(template.read_bytes())
    assert requested["ProcessType"] == "Standard"
    assert requested["Nice"] == 10 and requested["LowPriorityIO"] is True

    previous_plist = requested | {"ProcessType": "Background"}
    old = json.dumps({label: {"enabled": True, "plist": previous_plist}}).encode()
    previous = {"manifest_bytes": old.hex(), "manifest_sha256": hashlib.sha256(old).hexdigest()}
    templates = tmp_path / "templates"
    templates.mkdir()
    (templates / f"{label}.plist").write_bytes(template.read_bytes())

    result = plan_on_platform("darwin")(previous, templates)

    assert result["diff"] == {label: {"ProcessType": {"old": "Background", "new": "Standard"}}}


@pytest.fixture
def consolidated(setup, tmp_path, monkeypatch, request):
    from brainlayer import launchd_consolidation as migration

    # These fixtures exercise launchd policy reconciliation on every CI host.
    monkeypatch.setattr(migration, "policy_plan", plan_on_platform("darwin"))
    path = setup[1] / f"{HOT}.plist"
    path.write_bytes(
        plistlib.dumps(dict(Label=HOT, ProgramArguments=["/usr/bin/true"], KeepAlive=True, LowPriorityIO=True))
    )
    runner = Launchctl()
    runner.loaded.add(HOT)
    if getattr(request, "param", None) == WAL:
        (setup[1] / f"{WAL}.plist").write_bytes(
            plistlib.dumps(
                dict(
                    Label=WAL,
                    ProgramArguments=["/usr/bin/true"],
                    KeepAlive=True,
                    Nice=17,
                    LowPriorityIO=True,
                    ProcessType="Background",
                    SoftResourceLimits={"NumberOfFiles": 1024},
                )
            )
        )
        runner.loaded.add(WAL)
    journal = invoke(setup, runner)
    templates = tmp_path / "templates"
    shutil.copytree(ROOT / "scripts/launchd", templates)
    # Isolate one policy change; retain today's other policies and original non-policy fields.
    for label, record in journal["components"].items():
        (templates / f"{label}.plist").write_bytes(plistlib.dumps(record["plist"]))
    path = templates / f"{HOT}.plist"
    document = plistlib.loads(path.read_bytes())
    document.update(LowPriorityIO=False, ProgramArguments=["must never execute"], StartInterval=99)
    path.write_bytes(plistlib.dumps(document))
    migrate = migration.migrate
    monkeypatch.setattr(migration, "migrate", lambda **kw: migrate(**(kw | {"templates": templates})))
    runner.calls.clear()
    return setup, runner, journal, templates


def test_keg_policy_upgrade_preserves_every_other_field_and_replay_is_noop(consolidated, capsys):
    setup, runner, before, _ = consolidated
    result = invoke(setup, runner, "keg2")
    expected = json.loads(bytes.fromhex(before["manifest_bytes"]))
    expected[HOT]["plist"]["LowPriorityIO"] = False
    manifest = setup[0] / ".local/share/brainlayer/supervisor/jobs.json"
    assert json.loads(manifest.read_bytes()) == expected
    assert result["manifest_bytes"] == manifest.read_bytes().hex()
    assert result["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    transition = result["policy_reconciliations"][-1]
    assert transition["old_sha256"] == before["manifest_sha256"]
    assert transition["new_sha256"] == result["manifest_sha256"]
    assert transition["diff"] == {HOT: {"LowPriorityIO": {"old": True, "new": False}}}
    assert "hotlane-brainbar: LowPriorityIO true → false" in capsys.readouterr().err
    runner.calls.clear()
    assert invoke(setup, runner, "keg2") == result
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


@pytest.mark.parametrize("consolidated", [WAL], indirect=True)
def test_missing_template_keeps_pinned_policy_and_other_components_reconcile(consolidated, capsys):
    setup, runner, before, templates = consolidated
    (templates / f"{WAL}.plist").unlink()
    result = invoke(setup, runner, "keg2")
    manifest = json.loads(bytes.fromhex(result["manifest_bytes"]))
    assert result["phase"] == "migrated" and result["keg"] == "keg2"
    assert manifest[WAL] == before["components"][WAL]
    assert manifest[HOT]["plist"]["LowPriorityIO"] is False
    assert WAL not in result["policy_reconciliations"][-1]["diff"]
    assert f"{WAL}: policy unchanged: no keg template" in capsys.readouterr().err


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_template_identity_mismatch_refuses_before_restart_or_journal_change(consolidated, monkeypatch, platform):
    from brainlayer import launchd_consolidation as migration

    monkeypatch.setattr(migration, "policy_plan", plan_on_platform(platform))
    setup, runner, before, templates = consolidated
    path = templates / f"{HOT}.plist"
    document = plistlib.loads(path.read_bytes()) | {"Label": "foreign"}
    path.write_bytes(plistlib.dumps(document))
    with pytest.raises(ValueError, match="template identity changed"):
        invoke(setup, runner, "keg2")
    control = setup[0] / ".local/share/brainlayer/supervisor"
    assert json.loads((control / "migration.json").read_bytes()) == before
    assert (control / "jobs.json").read_bytes().hex() == before["manifest_bytes"]
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


def test_linux_restart_preserves_pinned_policy_and_private_children_accept_it(setup, monkeypatch, capsys):
    from brainlayer import launchd_consolidation as migration
    from brainlayer import supervisor_child
    from brainlayer.supervisor_jobs import resource_policy

    runner = Launchctl()
    before = invoke(setup, runner)
    monkeypatch.setattr(migration, "policy_plan", plan_on_platform("linux"))
    result = invoke(setup, runner, "keg2")
    manifest = json.loads(bytes.fromhex(result["manifest_bytes"]))
    # Execute the same policy application that gates real supervisor children;
    # isolate it because Nice and limits must not change the pytest process.
    code = "import json,runpy,sys; apply=runpy.run_path(sys.argv[1])['apply_policy']; sys.platform='linux'; apply(json.loads(sys.argv[2]))"
    for record in manifest.values():
        child = subprocess.run(
            (sys.executable, "-c", code, supervisor_child.__file__, json.dumps(resource_policy(record["plist"]))),
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert child.returncode == 0, child.stderr
    assert result["phase"] == "migrated" and result["keg"] == "keg2"
    assert result["manifest_bytes"] == before["manifest_bytes"]
    assert "policy_reconciliations" not in result
    messages = capsys.readouterr().err
    for label in manifest:
        assert f"{label}: policy unchanged: non-Darwin platform linux" in messages


def test_unjournaled_manifest_edit_still_refuses(consolidated):
    setup, runner, _, _ = consolidated
    manifest = setup[0] / ".local/share/brainlayer/supervisor/jobs.json"
    document = json.loads(manifest.read_bytes())
    document[HOT]["plist"]["LowPriorityIO"] = False
    manifest.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match="component manifest changed"):
        invoke(setup, runner, "keg2")
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


def _install_old_maintenance_policy(setup, runner):

    result = invoke(setup, runner)
    home, agents, _ = setup
    control = home / ".local/share/brainlayer/supervisor"
    journal_path = control / "migration.json"
    journal = json.loads(journal_path.read_bytes())
    label = "com.brainlayer.maintenance"
    name = f"{label}.plist"
    old = plistlib.loads(bytes.fromhex(journal["published_files"][name]))
    old["ProcessType"] = "Background"
    raw = plistlib.dumps(old, sort_keys=False)
    (agents / name).write_bytes(raw)
    journal["published_files"][name] = raw.hex()
    journal["published_sha256"][name] = hashlib.sha256(raw).hexdigest()
    journal["configuration_sha256"][label] = hashlib.sha256(raw).hexdigest()
    journal_path.write_text(json.dumps(journal))
    runner.calls.clear()
    assert result["phase"] == "migrated"
    return journal


def test_same_keg_reconciles_launcher_policy_only_and_is_idempotent(setup, capsys):
    from brainlayer.launchd_consolidation import NEW

    runner = Launchctl()
    before = _install_old_maintenance_policy(setup, runner)
    result = invoke(setup, runner)
    home, agents, _ = setup
    label = "com.brainlayer.maintenance"
    name = f"{label}.plist"
    updated = plistlib.loads((agents / name).read_bytes())
    assert updated["ProcessType"] == "Standard"
    changed_actions = [
        (
            call[0],
            call[1].rsplit("/", 1)[-1] if call[0] == "bootout" else plistlib.loads(Path(call[2]).read_bytes())["Label"],
        )
        for call in runner.calls
        if call[0] in {"bootout", "bootstrap"}
    ]
    assert changed_actions == [("bootout", label), ("bootstrap", label)]
    assert runner.loaded == {*NEW, label}
    assert result["phase"] == "migrated" and result["keg"] == "keg1"
    assert result["configuration_sha256"][label] == hashlib.sha256((agents / name).read_bytes()).hexdigest()
    assert result["published_sha256"][name] == result["configuration_sha256"][label]
    assert result["launcher_policy_reconciliations"][-1]["diff"] == {
        label: {"ProcessType": {"old": "Background", "new": "Standard"}}
    }
    assert f"{label}: ProcessType Background → Standard" in capsys.readouterr().err
    runner.calls.clear()
    assert invoke(setup, runner) == result
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)
    assert before["keg"] == result["keg"]


def test_keg_upgrade_applies_launcher_policy_then_restarts_daemon(setup, capsys):
    runner = Launchctl()
    _install_old_maintenance_policy(setup, runner)

    result = invoke(setup, runner, "keg2")

    home, agents, _ = setup
    label = "com.brainlayer.maintenance"
    launcher = agents / f"{label}.plist"
    assert plistlib.loads(launcher.read_bytes())["ProcessType"] == "Standard"
    assert result["phase"] == "migrated" and result["keg"] == "keg2"
    assert result["configuration_sha256"][label] == hashlib.sha256(launcher.read_bytes()).hexdigest()
    assert result["published_sha256"][launcher.name] == result["configuration_sha256"][label]
    assert result["launcher_policy_reconciliations"][-1]["diff"] == {
        label: {"ProcessType": {"old": "Background", "new": "Standard"}}
    }
    assert f"{label}: ProcessType Background → Standard" in capsys.readouterr().err
    assert (agents / "com.brainlayer.daemon.plist.loaded-keg").read_bytes() == b"keg2\n"


def test_live_calendar_refuses_launcher_policy_without_changes(setup):
    runner = Launchctl()
    _install_old_maintenance_policy(setup, runner)
    home, agents, _ = setup
    control = home / ".local/share/brainlayer/supervisor"
    receipt = control / "migration.json"
    before = receipt.read_bytes()
    launcher = agents / "com.brainlayer.maintenance.plist"
    launcher_bytes = launcher.read_bytes()
    runner.calls.clear()

    with pytest.raises(RuntimeError, match="busy, retry later"):
        invoke(setup, runner, alive=lambda _pid: True)

    assert receipt.read_bytes() == before
    assert launcher.read_bytes() == launcher_bytes
    assert runner.loaded == {"com.brainlayer.daemon", "com.brainlayer.maintenance"}
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


def test_non_policy_launcher_change_still_requires_explicit_replan(setup, monkeypatch):
    from brainlayer import launchd_consolidation as migration

    runner = Launchctl()
    _install_old_maintenance_policy(setup, runner)
    receipt = setup[0] / ".local/share/brainlayer/supervisor/migration.json"
    original = receipt.read_bytes()
    render = migration.rendered_launchers

    def changed(*args, **kwargs):
        prepared = render(*args, **kwargs)
        label = "com.brainlayer.maintenance"
        document = plistlib.loads(prepared[label])
        document["ProgramArguments"] = ["/foreign/command"]
        return prepared | {label: plistlib.dumps(document, sort_keys=False)}

    monkeypatch.setattr(migration, "rendered_launchers", changed)
    with pytest.raises(RuntimeError, match="explicit replan required"):
        invoke(setup, runner)
    assert receipt.read_bytes() == original
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


@pytest.mark.parametrize(
    "lock_relative",
    [
        ".local/share/brainlayer/supervisor/maintenance.lock",
        ".local/share/brainlayer/.maintenance.lock",
        ".local/share/brainlayer/backups/.backup.lock",
    ],
)
def test_busy_maintenance_refuses_launcher_restart_without_changes(setup, lock_relative):
    import fcntl

    runner = Launchctl()
    _install_old_maintenance_policy(setup, runner)
    home, agents, _ = setup
    control = home / ".local/share/brainlayer/supervisor"
    lock_path = home / lock_relative
    lock_path.parent.mkdir(mode=0o700, exist_ok=True)
    lock_path.touch(mode=0o600)
    receipt = control / "migration.json"
    before = receipt.read_bytes()
    launcher = agents / "com.brainlayer.maintenance.plist"
    launcher_bytes = launcher.read_bytes()
    runner.calls.clear()
    with lock_path.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="busy; retry later"):
            invoke(setup, runner)
    assert receipt.read_bytes() == before
    assert launcher.read_bytes() == launcher_bytes
    assert runner.loaded == {"com.brainlayer.daemon", "com.brainlayer.maintenance"}
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


@pytest.mark.parametrize("cut", ["bootout", "publish", "bootstrap"])
def test_launcher_policy_interruption_recovers_forward(setup, monkeypatch, cut):
    from brainlayer import launchd_consolidation as migration

    class Interrupted(Launchctl):
        fired = False
        armed = False

        def __call__(self, argv):
            result = super().__call__(argv)
            action = argv[1]
            if (
                self.armed
                and not self.fired
                and action == cut
                and (action != "bootstrap" or plistlib.loads(Path(argv[3]).read_bytes())["Label"])
            ):
                self.fired = True
                raise KeyboardInterrupt("injected launcher policy crash")
            return result

    runner = Interrupted()
    _install_old_maintenance_policy(setup, runner)
    runner.armed = True
    if cut == "publish":
        publish = migration.update
        fired = False

        def interrupt_publish(path, *args):
            nonlocal fired
            result = publish(path, *args)
            if not fired and path.name == "com.brainlayer.maintenance.plist":
                fired = True
                raise KeyboardInterrupt("injected launcher policy crash")
            return result

        monkeypatch.setattr(migration, "update", interrupt_publish)
    with pytest.raises(KeyboardInterrupt, match="injected launcher policy crash"):
        invoke(setup, runner)
    monkeypatch.undo()
    result = invoke(setup, runner)
    home, agents, _ = setup
    launcher = agents / "com.brainlayer.maintenance.plist"
    assert plistlib.loads(launcher.read_bytes())["ProcessType"] == "Standard"
    assert result["phase"] == "migrated"
    assert result["published_sha256"][launcher.name] == hashlib.sha256(launcher.read_bytes()).hexdigest()
    assert runner.loaded == {"com.brainlayer.daemon", "com.brainlayer.maintenance"}


def test_revert_after_policy_reconcile_restores_legacy_bytes(consolidated):
    setup, runner, before, _ = consolidated
    invoke(setup, runner, "keg2")
    assert revert(setup, runner)["phase"] == "reverted"
    for name, raw in before["files"].items():
        assert (setup[1] / name).read_bytes() == bytes.fromhex(raw)


@pytest.mark.parametrize("failure", ["manifest-sync", "completion-sync", "readiness"])
def test_failed_policy_restart_restores_old_manifest_and_receipt(consolidated, monkeypatch, failure):
    from brainlayer import launchd_consolidation as migration

    setup, runner, before, _ = consolidated
    update, failed = migration.update, False

    def fail_sync(path, *args):
        nonlocal failed
        if failure == "completion-sync" and failed and path.name == "jobs.json":
            assert json.loads((path.parent / "migration.json").read_bytes())["phase"] == "migrating"
        update(path, *args)
        target = (
            path.name == "jobs.json"
            if failure == "manifest-sync"
            else (path.name == "migration.json" and json.loads(args[1])["phase"] == "migrated")
        )
        if target and not failed:
            failed = True
            raise OSError("injected manifest directory sync failure")

    def fail_verify():
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("injected readiness failure")

    if failure != "readiness":
        monkeypatch.setattr(migration, "update", fail_sync)
    with pytest.raises(RuntimeError, match="restored"):
        invoke(setup, runner, "keg2", verify=fail_verify if failure == "readiness" else lambda: None)
    control = setup[0] / ".local/share/brainlayer/supervisor"
    assert (control / "jobs.json").read_bytes() == bytes.fromhex(before["manifest_bytes"])
    assert json.loads((control / "migration.json").read_bytes()) == before


POLICY_PROBE = 'from unittest.mock import patch\npolicy_phase = ""\n' + PROBE.replace(
    'templates=Path(sys.argv[4]) / "scripts/launchd"', 'templates=root / "templates"'
).replace(" + name)", ' + name + (":policy:" + policy_phase if policy_phase else ""))').replace(
    "result = migrate(",
    """
import brainlayer.launchd_consolidation as migration
original_plan = migration.policy_plan
def darwin_plan(previous, templates):
    with patch.object(sys, "platform", "darwin"):
        return original_plan(previous, templates)
migration.policy_plan = darwin_plan
original_update = migration.update
def tracked_update(path, *args):
    global policy_phase
    if path.name not in {"jobs.json", "migration.json"}:
        return original_update(path, *args)
    policy_phase = ("manifest" if path.name == "jobs.json" else
                    "intent" if json.loads(args[1])["phase"] == "migrating" else "complete")
    boundary("before:policy:" + policy_phase)
    original_update(path, *args)
    boundary("after:policy:" + policy_phase)
    policy_phase = ""
migration.update = tracked_update
result = migrate(""",
)


def test_sigkill_policy_journal_staging_rename_and_fsync_boundaries_recover(tmp_path):
    def run(root, keg, cut=0):
        return subprocess.run(
            [sys.executable, "-c", POLICY_PROBE, str(root), keg, str(cut), str(ROOT)],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def seed(root):
        scratch(root)
        shutil.copytree(ROOT / "scripts/launchd", root / "templates")
        agents = root / "home/Library/LaunchAgents"
        (agents / f"{HOT}.plist").write_bytes(
            plistlib.dumps(dict(Label=HOT, ProgramArguments=["/usr/bin/true"], KeepAlive=True, LowPriorityIO=True))
        )
        result = run(root, "keg1")
        assert result.returncode == 0, result.stderr

    baseline = tmp_path / "baseline"
    seed(baseline)
    result = run(baseline, "keg2")
    assert result.returncode == 0, result.stderr
    events = json.loads(result.stdout.splitlines()[-1])["events"]
    cuts = [
        (i, e)
        for i, e in enumerate(events, 1)
        if ":policy:" in e
        and ("os.fsync" in e or "os.replace" in e or e.startswith(("before:policy:", "after:policy:")))
    ]
    assert {e.rsplit(":", 1)[-1] for _, e in cuts} == {"intent", "manifest", "complete"}
    for phase in ("intent", "manifest", "complete"):
        for operation in ("os.fsync", "os.replace"):
            assert any(operation in event and event.endswith(":" + phase) for _, event in cuts)
    for cut, event in cuts:
        root = tmp_path / str(cut)
        seed(root)
        killed = run(root, "keg2", cut)
        assert killed.returncode == -signal.SIGKILL, (cut, event, killed.stderr)
        recovered = run(root, "keg2")
        assert recovered.returncode == 0, (cut, event, recovered.stderr)
        control = root / "home/.local/share/brainlayer/supervisor"
        journal = json.loads((control / "migration.json").read_bytes())
        raw = (control / "jobs.json").read_bytes()
        assert journal["phase"] == "migrated" and journal["keg"] == "keg2"
        assert raw.hex() == journal["manifest_bytes"]
        assert hashlib.sha256(raw).hexdigest() == journal["manifest_sha256"]
        assert json.loads(raw)[HOT]["plist"]["LowPriorityIO"] is False
        assert not json.loads((root / "launchd.json").read_bytes())["violations"]
    print(f"POLICY_CRASH_CUTS={len(cuts)}")


MAINTENANCE = "com.brainlayer.maintenance"
DAEMON = "com.brainlayer.daemon"
OLD_SCHEDULE = {"Hour": 3, "Minute": 15}
NEW_SCHEDULE = {"Hour": 14, "Minute": 0}


def _launcher(label, **overrides):
    template = plistlib.loads((ROOT / "scripts/launchd" / f"{label}.plist").read_bytes())
    return plistlib.dumps(template | overrides, sort_keys=False)


def _published(**raw_by_label):
    return {"published_files": {f"{label}.plist": raw.hex() for label, raw in raw_by_label.items()}}


def test_maintenance_schedule_change_is_a_reconcilable_transition():
    """#1928 moved maintenance from 03:15 to 14:00; consolidation must reconcile it, not refuse."""
    from brainlayer.launcher_policy_reconcile import transition, validate

    old = _launcher(MAINTENANCE, StartCalendarInterval=OLD_SCHEDULE)
    new = _launcher(MAINTENANCE)
    daemon = _launcher(DAEMON)
    assert plistlib.loads(new)["StartCalendarInterval"] == NEW_SCHEDULE

    pending = transition(_published(**{MAINTENANCE: old, DAEMON: daemon}), {MAINTENANCE: new, DAEMON: daemon})

    assert pending["diff"] == {MAINTENANCE: {"StartCalendarInterval": {"old": OLD_SCHEDULE, "new": NEW_SCHEDULE}}}
    assert set(pending["files"]) == {f"{MAINTENANCE}.plist"}
    assert pending["files"][f"{MAINTENANCE}.plist"]["new_sha256"] == hashlib.sha256(new).hexdigest()
    validate(json.loads(json.dumps(pending)))  # The journal round-trips through JSON before recovery validates it.


@pytest.mark.parametrize(
    "label,overrides",
    [
        (DAEMON, {"StartCalendarInterval": NEW_SCHEDULE}),
        (MAINTENANCE, {"StartCalendarInterval": OLD_SCHEDULE, "ProgramArguments": ["/foreign/command"]}),
        (MAINTENANCE, {"StartCalendarInterval": OLD_SCHEDULE, "StartInterval": 60}),
    ],
    ids=["schedule-on-daemon", "schedule-plus-program-on-maintenance", "schedule-plus-interval-on-maintenance"],
)
def test_schedule_allowance_stays_narrow(label, overrides):
    """Only maintenance's StartCalendarInterval is allowed; anything else still needs an explicit replan."""
    from brainlayer.launcher_policy_reconcile import _transition, transition, validate

    old = _launcher(label, **overrides)
    new = _launcher(label)
    with pytest.raises(ValueError, match="explicit replan required"):
        _transition(_published(**{label: old}), {label: new})
    assert transition(_published(**{label: old}), {label: new}) is None
    forged = {
        "files": {
            f"{label}.plist": {
                "old_bytes": old.hex(),
                "new_bytes": new.hex(),
                "old_sha256": hashlib.sha256(old).hexdigest(),
                "new_sha256": hashlib.sha256(new).hexdigest(),
            }
        },
        "diff": {label: {key: {"old": value, "new": plistlib.loads(new).get(key)} for key, value in overrides.items()}},
    }
    with pytest.raises(ValueError, match="explicit replan required"):
        validate(forged)


def _install_old_maintenance_schedule(setup, runner):
    """Rewrite a fresh consolidation so its journal and live plist carry the pre-#1928 03:15 schedule."""
    result = invoke(setup, runner)
    home, agents, _ = setup
    journal_path = home / ".local/share/brainlayer/supervisor/migration.json"
    journal = json.loads(journal_path.read_bytes())
    name = f"{MAINTENANCE}.plist"
    old = plistlib.loads(bytes.fromhex(journal["published_files"][name]))
    assert old["StartCalendarInterval"] == NEW_SCHEDULE
    old["StartCalendarInterval"] = OLD_SCHEDULE
    raw = plistlib.dumps(old, sort_keys=False)
    (agents / name).write_bytes(raw)
    journal["published_files"][name] = raw.hex()
    journal["published_sha256"][name] = hashlib.sha256(raw).hexdigest()
    journal["configuration_sha256"][MAINTENANCE] = hashlib.sha256(raw).hexdigest()
    journal_path.write_text(json.dumps(journal))
    runner.calls.clear()
    assert result["phase"] == "migrated"
    return journal


@pytest.mark.parametrize("keg", ["keg1", "keg2"], ids=["same-keg", "keg-upgrade"])
def test_consolidate_republishes_maintenance_schedule_under_idle_locks(setup, monkeypatch, capsys, keg):
    from brainlayer import launchd_consolidation as migration

    runner = Launchctl()
    before = _install_old_maintenance_schedule(setup, runner)
    home, agents, _ = setup
    for relative in (
        ".local/share/brainlayer/supervisor/maintenance.lock",
        ".local/share/brainlayer/.maintenance.lock",
    ):
        (home / relative).touch(mode=0o600)
    acquire, held_during_publish = migration._acquire_maintenance_idle, []
    locked = []

    def tracking_acquire(path_home):
        fds = acquire(path_home)
        locked.append(len(fds))
        return fds

    publish = migration.update

    def tracking_update(path, *args):
        if path.name == f"{MAINTENANCE}.plist":
            held_during_publish.append(list(locked))
        return publish(path, *args)

    monkeypatch.setattr(migration, "_acquire_maintenance_idle", tracking_acquire)
    monkeypatch.setattr(migration, "update", tracking_update)

    result = invoke(setup, runner, keg)

    launcher = agents / f"{MAINTENANCE}.plist"
    assert plistlib.loads(launcher.read_bytes())["StartCalendarInterval"] == NEW_SCHEDULE
    assert locked == [2] and held_during_publish == [[2]]
    restarted = [
        (
            call[0],
            call[1].rsplit("/", 1)[-1] if call[0] == "bootout" else plistlib.loads(Path(call[2]).read_bytes())["Label"],
        )
        for call in runner.calls
        if call[0] in {"bootout", "bootstrap"}
    ]
    assert restarted[:2] == [("bootout", MAINTENANCE), ("bootstrap", MAINTENANCE)]
    assert result["phase"] == "migrated" and result["keg"] == keg
    assert result["configuration_sha256"][MAINTENANCE] == hashlib.sha256(launcher.read_bytes()).hexdigest()
    assert result["published_sha256"][launcher.name] == result["configuration_sha256"][MAINTENANCE]
    assert result["configuration_sha256"][DAEMON] == before["configuration_sha256"][DAEMON]
    assert result["launcher_policy_reconciliations"][-1]["diff"] == {
        MAINTENANCE: {"StartCalendarInterval": {"old": OLD_SCHEDULE, "new": NEW_SCHEDULE}}
    }
    assert f"{MAINTENANCE}: StartCalendarInterval" in capsys.readouterr().err
    # The next consolidate's configuration_sha256 check passes and changes nothing.
    runner.calls.clear()
    assert invoke(setup, runner, keg) == result
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


def test_live_calendar_refuses_schedule_reconcile_without_changes(setup):
    runner = Launchctl()
    _install_old_maintenance_schedule(setup, runner)
    home, agents, _ = setup
    receipt = home / ".local/share/brainlayer/supervisor/migration.json"
    before = receipt.read_bytes()
    launcher = agents / f"{MAINTENANCE}.plist"
    launcher_bytes = launcher.read_bytes()

    with pytest.raises(RuntimeError, match="busy, retry later"):
        invoke(setup, runner, alive=lambda _pid: True)

    assert receipt.read_bytes() == before
    assert launcher.read_bytes() == launcher_bytes
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


# The installer's job-app patch, spelled out literally from Golems' job-apps manifest (appsDir, name) and
# job_app_program (ProgramArguments[0] only, bundle id "<label>.app" appended), not from the code under test.
JOB_APPS_DIR = "Library/Application Support/Golems/Jobs.noindex"
WRAPPERS = {DAEMON: "BrainLayer Daemon", MAINTENANCE: "BrainLayer Maintenance"}
APP_NAMES = {DAEMON: "Daemon (BrainLayer)", MAINTENANCE: "Maintenance (BrainLayer)"}
HOME = "/home/someone"


def _wrapped(label, home=HOME, **overrides):
    document = plistlib.loads(_launcher(label, **overrides))
    document["ProgramArguments"][0] = f"{home}/.local/lib/brainlayer/{WRAPPERS[label]}"
    return document


def _adopted(document, label, home=HOME):
    document = json.loads(json.dumps(document))
    document["ProgramArguments"][0] = f"{home}/{JOB_APPS_DIR}/{APP_NAMES[label]}.app/Contents/MacOS/JobLauncher"
    document["AssociatedBundleIdentifiers"] = [*document["AssociatedBundleIdentifiers"], f"{label}.app"]
    return document


def _dump(document):
    return plistlib.dumps(document, sort_keys=False)


@pytest.mark.parametrize("label", [DAEMON, MAINTENANCE])
def test_installer_job_app_adoption_is_reconcilable(label):
    from brainlayer.launcher_policy_reconcile import transition, validate

    before = _wrapped(label)
    after = _adopted(before, label)
    pending = transition(_published(**{label: _dump(before)}), {label: _dump(after)})

    assert pending["diff"] == {
        label: {
            "AssociatedBundleIdentifiers": {
                "old": ["com.brainlayer.brainbar"],
                "new": ["com.brainlayer.brainbar", f"{label}.app"],
            },
            "ProgramArguments": {"old": before["ProgramArguments"], "new": after["ProgramArguments"]},
        }
    }
    validate(json.loads(json.dumps(pending)))


def test_installer_job_app_adoption_with_schedule_change_is_one_transition():
    from brainlayer.launcher_policy_reconcile import transition, validate

    before = _wrapped(MAINTENANCE, StartCalendarInterval=OLD_SCHEDULE)
    after = _adopted(_wrapped(MAINTENANCE), MAINTENANCE)
    pending = transition(_published(**{MAINTENANCE: _dump(before)}), {MAINTENANCE: _dump(after)})

    assert set(pending["diff"][MAINTENANCE]) == {
        "AssociatedBundleIdentifiers",
        "ProgramArguments",
        "StartCalendarInterval",
    }
    validate(json.loads(json.dumps(pending)))


def _off_shape(label, case):
    before = _wrapped(label)
    after = _adopted(before, label)
    if case == "app-name":
        after["ProgramArguments"][0] = f"{HOME}/{JOB_APPS_DIR}/{WRAPPERS[label]}.app/Contents/MacOS/JobLauncher"
    elif case == "former-apps-dir":
        after["ProgramArguments"][0] = (
            f"{HOME}/Applications/Golems Jobs/{APP_NAMES[label]}.app/Contents/MacOS/JobLauncher"
        )
    elif case == "other-home":
        after["ProgramArguments"][0] = f"/home/other/{JOB_APPS_DIR}/{APP_NAMES[label]}.app/Contents/MacOS/JobLauncher"
    elif case == "extra-argument":
        after["ProgramArguments"].append("--extra")
    elif case == "changed-interpreter":
        after["ProgramArguments"][1] = "/foreign/python"
    elif case == "extra-bundle-id":
        after["AssociatedBundleIdentifiers"].append("com.foreign.app")
    elif case == "dropped-bundle-id":
        after["AssociatedBundleIdentifiers"] = [f"{label}.app"]
    elif case == "no-bundle-id":
        after["AssociatedBundleIdentifiers"] = ["com.brainlayer.brainbar"]
    elif case == "foreign-wrapper":
        before["ProgramArguments"][0] = f"{HOME}/.local/lib/brainlayer/Something Else"
    return before, after


@pytest.mark.parametrize("label", [DAEMON, MAINTENANCE])
@pytest.mark.parametrize(
    "case",
    [
        "app-name",
        "former-apps-dir",
        "other-home",
        "extra-argument",
        "changed-interpreter",
        "extra-bundle-id",
        "dropped-bundle-id",
        "no-bundle-id",
        "foreign-wrapper",
    ],
)
def test_job_app_adoption_off_the_installer_shape_still_refuses(label, case):
    from brainlayer.launcher_policy_reconcile import _transition, transition, validate

    before, after = _off_shape(label, case)
    published, prepared = _published(**{label: _dump(before)}), {label: _dump(after)}
    with pytest.raises(ValueError, match="explicit replan required"):
        _transition(published, prepared)
    assert transition(published, prepared) is None
    keys = ("ProgramArguments", "AssociatedBundleIdentifiers")
    forged = {
        "files": {
            f"{label}.plist": {
                "old_bytes": _dump(before).hex(),
                "new_bytes": _dump(after).hex(),
                "old_sha256": hashlib.sha256(_dump(before)).hexdigest(),
                "new_sha256": hashlib.sha256(_dump(after)).hexdigest(),
            }
        },
        "diff": {label: {key: {"old": before[key], "new": after[key]} for key in keys if before[key] != after[key]}},
    }
    with pytest.raises(ValueError, match="explicit replan required"):
        validate(forged)


def _render_with_job_apps(monkeypatch):
    """Make consolidation render the installer's job-app patch, as Golems' helper emits it on the M4."""
    from brainlayer import launchd_consolidation as migration

    render = migration.rendered_launchers

    def adopted(templates, home, *args, **kwargs):
        prepared = render(templates, home, *args, **kwargs)
        return {label: _dump(_adopted(plistlib.loads(raw), label, home=str(home))) for label, raw in prepared.items()}

    monkeypatch.setattr(migration, "rendered_launchers", adopted)


@pytest.mark.parametrize("keg", ["keg1", "keg2"], ids=["same-keg", "keg-upgrade"])
def test_consolidate_reconciles_schedule_and_job_app_adoption_together(setup, monkeypatch, capsys, keg):
    """The real M4 combination: a 03:15 wrapper journal meets 14:00 templates rendered with job apps."""
    runner = Launchctl()
    _install_old_maintenance_schedule(setup, runner)
    home, agents, _ = setup
    (home / ".local/share/brainlayer/supervisor/maintenance.lock").touch(mode=0o600)
    _render_with_job_apps(monkeypatch)

    result = invoke(setup, runner, keg)

    for label in (DAEMON, MAINTENANCE):
        launcher = agents / f"{label}.plist"
        document = plistlib.loads(launcher.read_bytes())
        assert document["ProgramArguments"][0] == (
            f"{home}/{JOB_APPS_DIR}/{APP_NAMES[label]}.app/Contents/MacOS/JobLauncher"
        )
        assert document["AssociatedBundleIdentifiers"] == ["com.brainlayer.brainbar", f"{label}.app"]
        assert result["published_sha256"][launcher.name] == hashlib.sha256(launcher.read_bytes()).hexdigest()
        assert result["configuration_sha256"][label] == result["published_sha256"][launcher.name]
    assert plistlib.loads((agents / f"{MAINTENANCE}.plist").read_bytes())["StartCalendarInterval"] == NEW_SCHEDULE
    diff = result["launcher_policy_reconciliations"][-1]["diff"]
    assert set(diff) == {DAEMON, MAINTENANCE}
    assert set(diff[DAEMON]) == {"AssociatedBundleIdentifiers", "ProgramArguments"}
    assert set(diff[MAINTENANCE]) == {"AssociatedBundleIdentifiers", "ProgramArguments", "StartCalendarInterval"}
    restarted = [
        (
            call[0],
            call[1].rsplit("/", 1)[-1] if call[0] == "bootout" else plistlib.loads(Path(call[2]).read_bytes())["Label"],
        )
        for call in runner.calls
        if call[0] in {"bootout", "bootstrap"}
    ]
    assert restarted[:4] == [
        ("bootout", DAEMON),
        ("bootstrap", DAEMON),
        ("bootout", MAINTENANCE),
        ("bootstrap", MAINTENANCE),
    ]
    assert result["phase"] == "migrated" and result["keg"] == keg
    if keg == "keg2":
        daemon = agents / f"{DAEMON}.plist"
        assert plistlib.loads(bytes.fromhex(result["daemon_pinned"]))["ProgramArguments"][0].endswith("JobLauncher")
        assert (agents / f"{DAEMON}.plist.loaded-keg").read_bytes() == b"keg2\n"
        assert result["published_files"][daemon.name] == daemon.read_bytes().hex()
    capsys.readouterr()
    runner.calls.clear()
    assert invoke(setup, runner, keg) == result
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


def test_daemon_only_adoption_refuses_under_a_live_calendar_without_changes(setup, monkeypatch):
    runner = Launchctl()
    invoke(setup, runner)
    home, agents, _ = setup
    receipt = home / ".local/share/brainlayer/supervisor/migration.json"
    before = receipt.read_bytes()
    daemon_bytes = (agents / f"{DAEMON}.plist").read_bytes()
    from brainlayer import launchd_consolidation as migration

    render = migration.rendered_launchers

    def daemon_adopted(templates, home, *args, **kwargs):
        prepared = render(templates, home, *args, **kwargs)
        return prepared | {DAEMON: _dump(_adopted(plistlib.loads(prepared[DAEMON]), DAEMON, home=str(home)))}

    monkeypatch.setattr(migration, "rendered_launchers", daemon_adopted)
    runner.calls.clear()

    with pytest.raises(RuntimeError, match="busy, retry later"):
        invoke(setup, runner, alive=lambda _pid: True)

    assert receipt.read_bytes() == before
    assert (agents / f"{DAEMON}.plist").read_bytes() == daemon_bytes
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)
