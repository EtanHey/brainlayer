import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import tests.test_service_supervisor as native_tests
from brainlayer import maintenance, maintenance_control
from brainlayer.maintenance_control import MaintenanceHold
from brainlayer.supervisor_adapters import SupervisorCommands
from tests.test_service_supervisor import native  # noqa: F401


def without_launchd(run):
    """``run`` with a made-up launchd that has no job loaded. It refuses to change anything."""

    def answer(args, **options):
        if args[0] != "launchctl":
            return run(args, **options)
        assert args[1] in {"print", "print-disabled"}, args
        missing = args[1] == "print"
        return subprocess.CompletedProcess(args, 113 if missing else 0, "", "Could not find service" if missing else "")

    return answer


@pytest.fixture
def control(request, monkeypatch):
    path, start, query = request.getfixturevalue("native")
    monkeypatch.setenv("BRAINLAYER_SUPERVISOR_SOCKET", str(path / "control.sock"))
    monkeypatch.setenv("BRAINLAYER_PAUSE_SENTINEL", str(path / "pause"))
    writer = "import sqlite3,time\nc=sqlite3.connect(%r)\nc.execute('create table if not exists samples(who)')\nwhile True:\n c.execute(\"insert into samples values('resident')\"); c.commit(); time.sleep(.02)"
    writer %= str(path / "writer.db")
    if getattr(request, "param", "") == "late":
        writer = writer.replace(
            "\nwhile True:",
            f"\nfrom pathlib import Path\nwhile not Path({str(path / 'resident-ready')!r}).exists(): time.sleep(.02)\nwhile True:",
        )
    code = native_tests.BOOT.replace(
        "s=Supervisor(", f"watch=watch.rsplit('time.sleep(60)',1)[0] + {'exec(' + repr(writer) + ')'!r}\ns=Supervisor("
    )
    if getattr(request, "param", "") == "old":
        code = code.replace(
            "s=Supervisor(",
            'status=Component.status; Component.status=lambda c:{k:v for k,v in status(c).items() if k!="pause_owner"}\ns=Supervisor(',
        )
    monkeypatch.setattr(native_tests, "BOOT", code)
    answer = "subprocess.CompletedProcess(a,0,'','')"
    if getattr(request, "param", "") == "launchd":
        answer = "_real_run([str(p/'launchctl'),*a[1:]],**kw)"
    code = code.replace(
        "s=Supervisor(",
        f"import subprocess\nfrom brainlayer import maintenance_control\n_real_run=maintenance_control.subprocess.run\nmaintenance_control.subprocess.run=lambda a,**kw: {answer} if a[0]=='launchctl' else _real_run(a,**kw)\ns=Supervisor(",
    )
    monkeypatch.setattr(native_tests, "BOOT", code)
    client = SupervisorCommands(
        path / "control.sock", lambda a: subprocess.CompletedProcess(a, 0, "", ""), pause_path=path / "pause"
    )
    monkeypatch.setattr(maintenance_control, "control_client", lambda: client)
    # maintenance.py asks launchd by itself about jobs the supervisor does not own. Linux has none,
    # and no test may ask the Mac's.
    monkeypatch.setattr(maintenance, "run_command", without_launchd(maintenance.run_command))
    process, initial, _ = start()
    yield path, process, query, initial
    if process.poll() is None:
        process.terminate()
        assert process.wait(timeout=2) == 0


def test_acknowledged_pause_preserves_off_and_prior_runtime_pause(control):
    path, _, query, initial = control
    query("pause", "drain")
    with MaintenanceHold() as hold:
        states = query()["components"]
        assert all(value["pid"] is None for value in states.values())
        assert all(not native_tests.exists(value["pid"]) for value in initial.values() if value["pid"])
        assert hold.fd is not None
    native_tests.eventually(lambda: bool(query()["components"]["watch"]["pid"]))
    states = query()["components"]
    assert states["watch"]["pid"] and states["drain"]["paused"]
    assert not states["off"]["configured"] and states["off"]["pid"] is None
    assert not (path / "maintenance.json").exists()


def test_new_manual_pause_is_not_undone_by_maintenance(control):
    _, _, query, _ = control
    with MaintenanceHold():
        with pytest.raises(RuntimeError, match="another owner"):
            maintenance_control.control_client().request("resume", "watch")
        query("pause", "watch")  # A later operator pause takes ownership.
    assert query()["components"]["watch"]["paused"]


def test_supervisor_restart_cannot_reintroduce_writers_during_lease(control):
    path, parent, query, initial = control
    replacement = None
    try:
        with MaintenanceHold():
            parent.kill()
            parent.wait(timeout=2)
            native_tests.eventually(
                lambda: not any(native_tests.exists(v["pid"]) for v in initial.values() if v["pid"])
            )
            replacement = subprocess.Popen((sys.executable, "-c", native_tests.BOOT, str(path)))

            def ready():
                try:
                    return query()["components"]["watch"]["pause_owner"] == ""
                except (OSError, KeyError):
                    return False

            native_tests.eventually(ready)
            assert all(v["pid"] is None for v in query()["components"].values())
        native_tests.eventually(lambda: bool(query()["components"]["watch"]["pid"]))
    finally:
        if replacement and replacement.poll() is None:
            replacement.terminate()
            assert replacement.wait(timeout=2) == 0


@pytest.mark.parametrize("control", ["", "late"], indirect=True)
def test_owner_death_keeps_child_writer_lease_and_recovers_after_exit(control):
    path, _, query, _ = control

    def counts():
        (path / "resident-ready").touch()  # Delayed fixture starts its first write on observation.
        try:
            with sqlite3.connect(path / "writer.db") as db:
                return dict(db.execute("select who,count(*) from samples group by who"))
        except sqlite3.OperationalError:
            return {}  # First observation can precede the private fixture's CREATE TABLE.

    native_tests.eventually(lambda: counts().get("resident", 0) > 0)
    source = r"""
import os,subprocess,sys,time
from pathlib import Path
from brainlayer import maintenance_control
from brainlayer.maintenance_control import MaintenanceHold
from brainlayer.supervisor_adapters import SupervisorCommands
p=Path(sys.argv[1])
with MaintenanceHold() as h:
 writer="import sqlite3,time\nc=sqlite3.connect(%r)\nwhile True:\n c.execute(\"insert into samples values('step')\"); c.commit(); time.sleep(.02)" % str(p/'writer.db')
 child=subprocess.Popen((sys.executable,'-c',writer),pass_fds=(h.fd,),start_new_session=True)
 (p/'holder-child').write_text(str(child.pid))
 time.sleep(60)
"""
    holder = subprocess.Popen((sys.executable, "-c", source, str(path)))
    child = None
    try:
        native_tests.eventually(lambda: (path / "holder-child").exists())
        child = int((path / "holder-child").read_text())
        native_tests.eventually(lambda: counts().get("step", 0) > 1)
        before = counts()
        holder.kill()
        holder.wait(timeout=2)
        native_tests.eventually(lambda: counts().get("step", 0) > before["step"] + 3)
        assert counts()["resident"] == before["resident"]
        with pytest.raises(BlockingIOError), MaintenanceHold():
            pass
        assert all(v["pid"] is None for v in query()["components"].values())
        os.killpg(child, signal.SIGKILL)
        native_tests.eventually(lambda: not native_tests.exists(child))
        native_tests.eventually(lambda: bool(query()["components"]["watch"]["pid"]))
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=2)
        if child and native_tests.exists(child):
            os.killpg(child, signal.SIGKILL)


def test_nested_child_hold_requires_inherited_fd_and_matching_token(control, monkeypatch):
    with MaintenanceHold() as outer:
        blocked = MaintenanceHold()
        with pytest.raises(BlockingIOError):
            blocked.__enter__()
        blocked.close()
        assert control[2]()["components"]["watch"]["pause_owner"] == outer.token
        monkeypatch.setenv("BRAINLAYER_MAINTENANCE_FD", str(outer.fd))
        monkeypatch.setenv("BRAINLAYER_MAINTENANCE_TOKEN", outer.token)
        with MaintenanceHold() as inner:
            assert inner.fd == outer.fd
        assert all(v["pid"] is None for v in control[2]()["components"].values())
        monkeypatch.setenv("BRAINLAYER_MAINTENANCE_TOKEN", "foreign")
        with pytest.raises(RuntimeError), MaintenanceHold():
            pass
        entry = dict(owner=outer.token, components=dict(removed=True, watch=True, drain=True))
        outer.journal.write_text(json.dumps(entry))
        outer.client.aliases.pop("com.brainlayer.drain")
    native_tests.eventually(lambda: bool(control[2]()["components"]["watch"]["pid"]))


def test_corrupt_recovery_journal_refuses_without_resuming(control):
    path, _, query, _ = control
    query("pause", "watch")
    (path / "maintenance.json").write_text(json.dumps({"owner": "lost", "components": []}))
    with pytest.raises(ValueError), MaintenanceHold():
        pass
    assert query()["components"]["watch"]["paused"]


@pytest.mark.parametrize("gate", ["keep-down", "sentinel", "operator"])
@pytest.mark.parametrize("aliased", [True, False])
def test_late_standing_hold_is_preserved_and_releases_maintenance_ownership(control, monkeypatch, gate, aliased):
    client = maintenance_control.control_client()
    with MaintenanceHold():
        label = "com.brainlayer.watch" if aliased else "watch"
        if not aliased:
            client.aliases.clear()
        if gate == "keep-down":
            monkeypatch.setenv("BRAINLAYER_MAINTENANCE_KEEP_DOWN", label)
        elif gate == "sentinel":
            client.pause_path.write_text(json.dumps({"labels": [label]}))
        else:
            client.fallback = lambda a: subprocess.CompletedProcess(a, 0, f'"{label}" => disabled', "")
    state = control[2]()["components"]["watch"]
    assert state["paused"] and state["pause_owner"] == "" and state["pid"] is None


@pytest.mark.parametrize("control", ["old"], indirect=True)
def test_owner_capability_required_before_pausing(control):
    with pytest.raises(RuntimeError), MaintenanceHold():
        pass
    assert control[2]()["components"]["watch"]["pid"]


def test_every_unaliased_component_resumes(control):
    with MaintenanceHold() as hold:
        hold.client.aliases.clear()
    native_tests.eventually(lambda: all(v["pid"] for v in control[2]()["components"].values() if v["configured"]))
    assert all(not v["paused"] and not v["pause_owner"] for v in control[2]()["components"].values())


@pytest.mark.parametrize("failure", ["crash", "timeout"])
def test_tick_recovers_free_owned_lease_without_next_maintenance(control, failure, monkeypatch):
    path, _, query, _ = control
    query("pause", "drain")
    if failure == "crash":
        source = """
import sys,time,subprocess
from pathlib import Path
from brainlayer import maintenance_control
from brainlayer.supervisor_adapters import SupervisorCommands
p=Path(sys.argv[1])
maintenance_control.control_client=lambda: SupervisorCommands(p/'control.sock',lambda a:subprocess.CompletedProcess(a,0,'',''),pause_path=p/'pause')
h=maintenance_control.MaintenanceHold().__enter__()
(p/'held').touch(); time.sleep(60)
"""
        holder = subprocess.Popen((sys.executable, "-c", source, str(path)))
        try:
            native_tests.eventually(lambda: (path / "held").exists())
        finally:
            holder.kill()
            holder.wait(timeout=2)
    else:
        client = maintenance_control.control_client()
        request = client.request
        lost = False

        def timeout(action="status", *args, **kwargs):
            nonlocal lost
            if lost:
                raise OSError("connection lost during cleanup")
            result = request(action, *args, **kwargs)
            if action == "pause":
                lost = True
                raise TimeoutError("lost pause acknowledgement")
            return result

        monkeypatch.setattr(client, "request", timeout)
        with pytest.raises(TimeoutError), MaintenanceHold():
            pass
    native_tests.eventually(lambda: bool(query()["components"]["watch"]["pid"]))
    assert query()["components"]["drain"]["paused"] and query()["components"]["off"]["pid"] is None
    assert not (path / "maintenance.json").exists()
    starts = {n: v["starts"] for n, v in query()["components"].items()}
    import time

    time.sleep(0.3)
    assert starts == {n: v["starts"] for n, v in query()["components"].items()}


def test_lease_block_is_visible_and_restart_fails(control):
    from brainlayer.supervisor_guard import component_gate

    with component_gate(control[0], exclusive=True):
        response = control[2]("restart", "watch")
        assert "error" in response and "maintenance lease held" in response["error"]
        state = control[2]()["components"]["watch"]
        assert state["pid"] is None and state["error"] == "maintenance lease held"
    native_tests.eventually(lambda: bool(control[2]()["components"]["watch"]["pid"]))


# A made-up launchd that several real processes share: one file per loaded job.
LAUNCHCTL = """#!/bin/sh
here=$(dirname "$0")
for last; do :; done
job="$here/jobs/$(basename "$last" .plist)"
case $1 in
print) echo "$last" >>"$here/asked"; [ -e "$job" ] || { echo "Could not find service" >&2; exit 113; };;
bootout) [ -e "$job" ] || exit 3; [ -e "$here/slow" ] || rm "$job";;
bootstrap) echo "$last" >>"$here/started"; : >"$job";;
esac
"""
# Stops everything like a live run does, and says so at the named moment. Then it waits to be killed.
LIVE_RUN = """
import subprocess,sys
from pathlib import Path
from brainlayer import maintenance,maintenance_control
from brainlayer.scrub_at_rest import LIVE_SERVICES
from brainlayer.supervisor_adapters import SupervisorCommands
p,moment=Path(sys.argv[1]),sys.argv[2]
def wait(): print('here',flush=True); sys.stdin.readline()
def launchctl(args,**options):
 result=subprocess.run([str(p/'launchctl'),*args[1:]],capture_output=True,text=True)
 if args[1]=='bootout' and moment=='first stop': wait()
 return result
maintenance.run_command=launchctl
maintenance.PAUSE_SENTINEL_PATH=p/'pause'
maintenance_control.control_client=lambda: SupervisorCommands(p/'control.sock',launchctl,pause_path=p/'pause')
maintenance._quiesce_services(LIVE_SERVICES,{})
wait()
"""
BOTH = ("com.brainlayer.brainbar-daemon", "com.brainlayer.brainbar")


@pytest.fixture
def launchd(control):
    path = control[0]
    (path / "launchctl").write_text(LAUNCHCTL)
    (path / "launchctl").chmod(0o700)
    (path / "jobs").mkdir()
    runs = []

    def live_run(moment):
        run = subprocess.Popen(
            (sys.executable, "-c", LIVE_RUN, str(path), moment),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        runs.append(run)
        assert run.stdout.readline() == "here\n"
        return run

    def lines(name):
        return (path / name).read_text().splitlines() if (path / name).exists() else []

    yield SimpleNamespace(
        path=path,
        live_run=live_run,
        lines=lines,
        start=lambda jobs: [(path / "jobs" / job).touch() for job in jobs],
        jobs=lambda: {job.name for job in (path / "jobs").iterdir()},
    )
    for run in runs:
        if run.poll() is None:
            run.kill()
        run.communicate(timeout=5)


def end(run, how):
    run.send_signal(how)
    assert run.wait(timeout=5) == -how


@pytest.mark.parametrize("control", ["launchd"], indirect=True)
@pytest.mark.parametrize(
    "ran,moment,how",
    [
        (BOTH, "first stop", signal.SIGKILL),
        (BOTH, "all stopped", signal.SIGKILL),
        (BOTH, "all stopped", signal.SIGHUP),
        (BOTH[:1], "all stopped", signal.SIGKILL),
        (BOTH[1:], "all stopped", signal.SIGHUP),
        ((), "all stopped", signal.SIGKILL),
    ],
)
def test_the_supervisor_brings_brainbar_back_when_a_live_run_is_killed(control, launchd, ran, moment, how):
    path, _, query, _ = control
    launchd.start(ran)
    run = launchd.live_run(moment)
    down = ran[:1] if moment == "first stop" else ran
    assert launchd.jobs() == set(ran) - set(down)
    assert all(value["pid"] is None for value in query()["components"].values())
    journal = json.loads((path / "maintenance.json").read_text())
    end(run, how)  # Nobody runs anything after this.
    native_tests.eventually(lambda: not (path / "maintenance.json").exists(), timeout=15)
    assert launchd.jobs() == set(ran)
    assert set(journal["launchd"]) == set(down)  # Only what the run asked to stop.
    assert [line.rsplit("/", 1)[-1] for line in launchd.lines("started")] == [f"{job}.plist" for job in reversed(down)]
    native_tests.eventually(lambda: bool(query()["components"]["watch"]["pid"]))


@pytest.mark.parametrize("control", ["launchd"], indirect=True)
def test_a_job_that_launchd_still_ends_after_the_crash_is_waited_for(control, launchd):
    path, _, query, _ = control
    launchd.start(BOTH[:1])
    (path / "slow").touch()  # The stop is accepted, but the job is there until launchd is done with it.
    run = launchd.live_run("first stop")
    end(run, signal.SIGKILL)
    native_tests.eventually(lambda: bool(query()["components"]["watch"]["pid"]), timeout=15)
    seen = len(launchd.lines("asked"))
    native_tests.eventually(lambda: len(launchd.lines("asked")) > seen + 2, timeout=15)
    assert (path / "maintenance.json").exists() and not launchd.lines("started")
    (path / "jobs" / BOTH[0]).unlink()
    native_tests.eventually(lambda: launchd.jobs() == {BOTH[0]}, timeout=15)
    native_tests.eventually(lambda: not (path / "maintenance.json").exists(), timeout=15)


@pytest.mark.parametrize("control", ["launchd"], indirect=True)
def test_the_next_run_brings_brainbar_back_when_the_supervisor_is_dead_too(control, launchd, monkeypatch):
    path, parent, _, _ = control
    launchd.start(BOTH)
    run = launchd.live_run("all stopped")
    parent.kill()
    parent.wait(timeout=5)
    end(run, signal.SIGKILL)
    assert not launchd.jobs()
    client = maintenance_control.control_client()
    client.fallback = lambda args: subprocess.run(
        [str(path / "launchctl"), *args[1:]], capture_output=True, text=True, check=False
    )
    started = time.monotonic()
    with pytest.raises(OSError), MaintenanceHold():
        pass  # Refused: its components cannot be asked.
    assert launchd.jobs() == set(BOTH) and (path / "maintenance.json").exists()
    assert time.monotonic() - started < maintenance_control.JOB_STOP_SETTLE_S / 2  # It knows what it started.


def test_a_live_run_stops_real_components_and_brainbar_and_brings_both_back(control, monkeypatch):
    from brainlayer.scrub_at_rest import LIVE_SERVICES

    _, _, query, initial = control
    brainbar = {"com.brainlayer.brainbar", "com.brainlayer.brainbar-daemon"}
    jobs = set(brainbar)

    def launchctl(args, **options):  # Only launchd is made up; the supervisor and its children are real.
        label = args[-1].rsplit("/", 1)[-1].removesuffix(".plist")
        found = label in jobs
        {"bootout": jobs.discard, "bootstrap": jobs.add}.get(args[1], lambda name: None)(label)
        missing = args[1] in {"print", "bootout"} and not found
        return subprocess.CompletedProcess(args, 113 if missing else 0, "", "Could not find service" if missing else "")

    monkeypatch.setattr(maintenance, "run_command", launchctl)
    maintenance_control.control_client().fallback = launchctl
    monkeypatch.setattr(maintenance, "PAUSE_SENTINEL_PATH", control[0] / "pause")
    stopped = {}
    try:
        maintenance._quiesce_services(LIVE_SERVICES, stopped)
        assert not any(maintenance._service_is_loaded(service) for service in LIVE_SERVICES) and not jobs
        assert all(value["pid"] is None for value in query()["components"].values())
    finally:
        failures = maintenance._resume_services(control[0], tuple(reversed(LIVE_SERVICES)), stopped)
    assert failures == [] and jobs == brainbar
    running = {name for name, value in initial.items() if value["pid"]}
    assert running and not any(query()["components"][name]["paused"] for name in running)
