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

from tests.test_consolidation_plan import DOMAIN, ROOT
from tests.test_consolidation_plan import setup as legacy_setup  # noqa: F401
from tests.test_launchd_consolidation import FakeClock, Launchctl, invoke
from tests.test_launchd_consolidation import job_app_host as job_app_host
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


def keep_installed_policy(document, templates):
    """First consolidation as earlier releases did it: the installed plists' policy, unchanged."""
    return document


def test_maintenance_template_reconciles_process_type_to_standard(tmp_path):
    label = "com.brainlayer.maintenance"
    template = ROOT / "scripts/launchd" / f"{label}.plist"
    requested = plistlib.loads(template.read_bytes())
    assert requested["ProcessType"] == "Standard"
    assert requested["Nice"] == 10 and requested["LowPriorityIO"] is False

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
    with patch.object(migration, "apply_policy_templates", keep_installed_policy):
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
    with patch.object(migration, "apply_policy_templates", keep_installed_policy):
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
        invoke(setup, runner, alive=lambda _pid: True, clock=FakeClock())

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
            invoke(setup, runner, clock=(clock := FakeClock()))
        assert 300 <= clock.now < 302, "the wait for a held maintenance lock must be bounded"
    assert receipt.read_bytes() == before
    assert launcher.read_bytes() == launcher_bytes
    assert runner.loaded == {"com.brainlayer.daemon", "com.brainlayer.maintenance"}
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


@pytest.mark.parametrize("holder", ["run", "backup-lock"])
def test_launcher_policy_waits_for_live_maintenance_and_never_ends_it(setup, holder):
    """The maintenance launcher itself is replaced here, so its run must be over before the bootout."""
    import fcntl

    label = "com.brainlayer.maintenance"
    lock_path = setup[0] / ".local/share/brainlayer/backups/.backup.lock"
    lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path.touch(mode=0o600)
    lock = lock_path.open("rb")
    clock = FakeClock(at=[(240, lock.close)])

    class Watched(Launchctl):
        def __call__(self, argv):
            if argv[1] == "bootout":
                stopped.append((argv[2].rsplit("/", 1)[-1], clock.now))
            return super().__call__(argv)

    stopped = []
    runner = Watched()
    _install_old_maintenance_policy(setup, runner)
    stopped.clear()  # Installing the old policy stops jobs too.
    if holder == "backup-lock":
        fcntl.flock(lock, fcntl.LOCK_EX)
    result = invoke(setup, runner, "keg2", alive=lambda _pid: holder == "run" and clock.now < 240, clock=clock)
    assert result["phase"] == "migrated" and result["keg"] == "keg2"
    launcher = setup[1] / f"{label}.plist"
    assert plistlib.loads(launcher.read_bytes())["ProcessType"] == "Standard"
    assert label in dict(stopped) and all(now >= 240 for _, now in stopped)
    assert runner.loaded == {"com.brainlayer.daemon", label}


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
if keg == "keg1":  # Installed by an earlier release, which kept the old plists' policy.
    migration.apply_policy_templates = lambda document, templates: document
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
        (MAINTENANCE, {"StartCalendarInterval": OLD_SCHEDULE, "StartInterval": 61}),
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


@pytest.mark.parametrize(
    "old_has_schedule,new_has_schedule",
    [(True, False), (False, True), (False, False)],
    ids=["removed", "added", "missing-on-both-sides"],
)
@pytest.mark.parametrize("entry", ["transition", "validate"])
def test_calendar_key_must_be_present_on_both_sides(old_has_schedule, new_has_schedule, entry):
    from brainlayer.launcher_policy_reconcile import _transition, validate

    key = "StartCalendarInterval"
    before = plistlib.loads(_launcher(MAINTENANCE, StartCalendarInterval=OLD_SCHEDULE, Nice=11))
    after = plistlib.loads(_launcher(MAINTENANCE))
    if not old_has_schedule:
        before.pop(key)
    if not new_has_schedule:
        after.pop(key)
    old, new = plistlib.dumps(before), plistlib.dumps(after)

    if entry == "transition":
        with pytest.raises(ValueError, match="explicit replan required"):
            _transition(_published(**{MAINTENANCE: old}), {MAINTENANCE: new})
    else:
        forged = {
            "files": {
                f"{MAINTENANCE}.plist": {
                    "old_bytes": old.hex(),
                    "new_bytes": new.hex(),
                    "old_sha256": hashlib.sha256(old).hexdigest(),
                    "new_sha256": hashlib.sha256(new).hexdigest(),
                }
            },
            "diff": {
                MAINTENANCE: {
                    field: {"old": before.get(field), "new": after.get(field)}
                    for field in (key, "Nice")
                    if before.get(field) != after.get(field)
                }
            },
        }
        with pytest.raises(ValueError, match="explicit replan required"):
            validate(forged)


def _install_old_maintenance_schedule(setup, runner, interval):
    """Seed a prior schedule in both the migration journal and the live plist."""
    result = invoke(setup, runner)
    home, agents, _ = setup
    journal_path = home / ".local/share/brainlayer/supervisor/migration.json"
    journal = json.loads(journal_path.read_bytes())
    name = f"{MAINTENANCE}.plist"
    old = plistlib.loads(bytes.fromhex(journal["published_files"][name]))
    assert old["StartCalendarInterval"] == NEW_SCHEDULE
    old["StartCalendarInterval"] = interval
    raw = plistlib.dumps(old, sort_keys=False)
    (agents / name).write_bytes(raw)
    journal["published_files"][name] = raw.hex()
    journal["published_sha256"][name] = hashlib.sha256(raw).hexdigest()
    journal["configuration_sha256"][MAINTENANCE] = hashlib.sha256(raw).hexdigest()
    journal_path.write_text(json.dumps(journal))
    runner.calls.clear()
    assert result["phase"] == "migrated"
    return journal


def test_upgrading_plain_wrappers_reconciles_only_the_schedule_when_job_apps_are_enabled(setup, job_app_host):
    enabled, calls = job_app_host
    runner = Launchctl()
    before = _install_old_maintenance_schedule(setup, runner, OLD_SCHEDULE)
    enabled.update({DAEMON, MAINTENANCE})
    calls.clear()

    result = invoke(setup, runner)

    assert calls == []
    home, agents, _ = setup
    for label, title in ((DAEMON, "BrainLayer Daemon"), (MAINTENANCE, "BrainLayer Maintenance")):
        name = f"{label}.plist"
        published = (agents / name).read_bytes()
        plist = plistlib.loads(published)
        assert plist["ProgramArguments"][0] == str(home / ".local/lib/brainlayer" / title)
        assert plist["AssociatedBundleIdentifiers"] == ["com.brainlayer.brainbar"]
        assert published.hex() == result["published_files"][name]
        assert hashlib.sha256(published).hexdigest() == result["configuration_sha256"][label]
    assert result["published_files"][f"{DAEMON}.plist"] == before["published_files"][f"{DAEMON}.plist"]
    assert result["daemon_pinned"] == before["daemon_pinned"]
    assert result["launcher_policy_reconciliations"][-1]["diff"] == {
        MAINTENANCE: {"StartCalendarInterval": {"old": OLD_SCHEDULE, "new": NEW_SCHEDULE}}
    }
    assert [call for call in runner.calls if call[0] in {"bootout", "bootstrap"}] == [
        ("bootout", f"{DOMAIN}/{MAINTENANCE}"),
        ("bootstrap", DOMAIN, str(agents / f"{MAINTENANCE}.plist")),
    ]
    runner.calls.clear()
    assert invoke(setup, runner) == result
    assert calls == []
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


@pytest.mark.parametrize("keg", ["keg1", "keg2"], ids=["same-keg", "keg-upgrade"])
def test_consolidate_republishes_maintenance_schedule_under_idle_locks(setup, monkeypatch, capsys, keg):
    from brainlayer import launchd_consolidation as migration

    runner = Launchctl()
    before = _install_old_maintenance_schedule(setup, runner, OLD_SCHEDULE)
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
    _install_old_maintenance_schedule(setup, runner, OLD_SCHEDULE)
    home, agents, _ = setup
    receipt = home / ".local/share/brainlayer/supervisor/migration.json"
    before = receipt.read_bytes()
    launcher = agents / f"{MAINTENANCE}.plist"
    launcher_bytes = launcher.read_bytes()

    with pytest.raises(RuntimeError, match="busy, retry later"):
        invoke(setup, runner, alive=lambda _pid: True, clock=FakeClock())

    assert receipt.read_bytes() == before
    assert launcher.read_bytes() == launcher_bytes
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


def _propose_maintenance_schedule(monkeypatch, interval):
    from brainlayer import launchd_consolidation as migration

    render = migration.rendered_launchers

    def rendered(*args, **kwargs):
        prepared = render(*args, **kwargs)
        plist = plistlib.loads(prepared[MAINTENANCE])
        plist.update(StartCalendarInterval=interval, Nice=11)
        prepared[MAINTENANCE] = plistlib.dumps(plist, sort_keys=False)
        return prepared

    monkeypatch.setattr(migration, "rendered_launchers", rendered)


def _assert_schedule_reconcile_refused(setup, runner, error=RuntimeError):
    home, agents, _ = setup
    receipt = home / ".local/share/brainlayer/supervisor/migration.json"
    files = [receipt, *agents.glob("*.plist*")]
    before = {path: path.read_bytes() for path in files}

    with pytest.raises(error, match="invalid StartCalendarInterval"):
        invoke(setup, runner)

    assert {path: path.read_bytes() for path in files} == before
    assert all(call[0] in {"print", "print-disabled"} for call in runner.calls)


@pytest.mark.parametrize("side", ["published", "proposed"])
@pytest.mark.parametrize(
    "interval",
    [
        "14:00",
        {},
        [],
        [NEW_SCHEDULE, "14:00"],
        [NEW_SCHEDULE, {"Hour": 1}],
        {"Hour": 14, "Minute": False},
        {"Hour": 14, "Minute": 0.0},
        {"Hour": True, "Minute": 30},
        {"Hour": 24, "Minute": 0},
        {"Hour": 0, "Minute": -1},
        {"Hour": 14, "Minute": 0, "Weekday": 1},
    ],
    ids=[
        "scalar",
        "wildcard",
        "empty-list",
        "mixed-list",
        "incomplete-list-entry",
        "boolean-minute",
        "float-minute",
        "boolean-hour",
        "hour-out-of-range",
        "minute-out-of-range",
        "weekday",
    ],
)
def test_consolidate_refuses_invalid_calendar_schedule(setup, job_app_host, monkeypatch, side, interval):
    runner = Launchctl()
    _install_old_maintenance_schedule(setup, runner, interval if side == "published" else NEW_SCHEDULE)
    if side == "proposed":
        _propose_maintenance_schedule(monkeypatch, interval)

    _assert_schedule_reconcile_refused(setup, runner)


@pytest.mark.parametrize(
    "original,proposed",
    [(OLD_SCHEDULE, [{"Hour": 0, "Minute": 0}, {"Hour": 23, "Minute": 59}]), ([OLD_SCHEDULE], NEW_SCHEDULE)],
    ids=["dict-to-list", "list-to-dict"],
)
def test_consolidate_accepts_valid_calendar_schedule_transitions(setup, job_app_host, monkeypatch, original, proposed):
    runner = Launchctl()
    _install_old_maintenance_schedule(setup, runner, original)
    _propose_maintenance_schedule(monkeypatch, proposed)

    result = invoke(setup, runner)

    launcher = setup[1] / f"{MAINTENANCE}.plist"
    assert plistlib.loads(launcher.read_bytes())["StartCalendarInterval"] == proposed
    assert result["launcher_policy_reconciliations"][-1]["diff"][MAINTENANCE]["StartCalendarInterval"] == {
        "old": original,
        "new": proposed,
    }


def test_consolidate_refuses_boolean_minute_in_real_template(setup, job_app_host, monkeypatch, tmp_path):
    from brainlayer import launchd_consolidation as migration

    runner = Launchctl()
    _install_old_maintenance_schedule(setup, runner, OLD_SCHEDULE)
    templates = tmp_path / "templates"
    templates.mkdir()
    (templates / f"{DAEMON}.plist").write_bytes(_launcher(DAEMON))
    (templates / f"{MAINTENANCE}.plist").write_bytes(
        _launcher(MAINTENANCE, StartCalendarInterval={"Hour": 14, "Minute": False})
    )
    render = migration.rendered_launchers
    monkeypatch.setattr(migration, "rendered_launchers", lambda _, *args, **kwargs: render(templates, *args, **kwargs))

    _assert_schedule_reconcile_refused(setup, runner, ValueError)


def test_consolidate_recovery_refuses_invalid_calendar_schedule(setup, job_app_host):
    runner = Launchctl()
    journal = _install_old_maintenance_schedule(setup, runner, OLD_SCHEDULE)
    name = f"{MAINTENANCE}.plist"
    old = bytes.fromhex(journal["published_files"][name])
    invalid = [NEW_SCHEDULE, {}]
    new = plistlib.dumps(plistlib.loads(old) | {"StartCalendarInterval": invalid})
    journal.update(
        phase="migrating",
        launcher_policy_reconcile={
            "files": {
                name: {
                    "old_bytes": old.hex(),
                    "new_bytes": new.hex(),
                    "old_sha256": hashlib.sha256(old).hexdigest(),
                    "new_sha256": hashlib.sha256(new).hexdigest(),
                }
            },
            "diff": {MAINTENANCE: {"StartCalendarInterval": {"old": OLD_SCHEDULE, "new": invalid}}},
        },
    )
    receipt = setup[0] / ".local/share/brainlayer/supervisor/migration.json"
    receipt.write_text(json.dumps(journal))

    _assert_schedule_reconcile_refused(setup, runner)
