"""The live stop check asks the right owner for every service. No real supervisor or launchd is asked."""

import json
import subprocess
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from brainlayer import maintenance, maintenance_control, scrub_at_rest, supervisor_adapters
from brainlayer.cli import app
from brainlayer.maintenance import MaintenanceAbort
from brainlayer.scrub_at_rest import LIVE_SERVICES, ScrubAtRestError
from brainlayer.supervisor_adapters import ALIASES, SupervisorCommands

BRAINBAR = ("brainbar-daemon", "brainbar")
LABELS = {maintenance._launchd_label(service): service for service in LIVE_SERVICES}


class MadeUpSupervisor(SupervisorCommands):
    """Answers like the supervisor that owns every component, and writes down what it is told."""

    def __init__(self, path, launchctl, events):
        super().__init__(path / "control.sock", launchctl, pause_path=path / "pause.sentinel")
        self.events = events
        part = {"configured": True, "paused": False, "pause_owner": "", "pid": 7, "exit_timeout": 0}
        self.states = {name: dict(part) for name in ALIASES.values()}

    def request(self, action="status", component="*", *, timeout=2, owner=""):
        if action != "status":
            event = {"pause": "hold", "resume": "release"}[action]
            if self.events[-1:] != [event]:
                self.events.append(event)
            for state in self.states.values() if component == "*" else [self.states[component]]:
                state.update(
                    {
                        "pause": {"paused": True, "pause_owner": owner, "pid": None},
                        "resume": {"paused": False, "pid": 7},
                    }[action]
                )
        return self.states


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """The real hold between a made-up supervisor and a launchd that runs only BrainBar's jobs."""
    jobs, events = set(BRAINBAR), []

    def launchctl(args, **options):
        assert args[0] == "launchctl", args
        if args[1] == "print-disabled":
            return subprocess.CompletedProcess(args, 0, "", "")
        service = LABELS[args[-1].rsplit("/", 1)[-1].removesuffix(".plist")]
        if args[1] == "print":
            found = service in jobs
            return subprocess.CompletedProcess(args, 0 if found else 113, "", "" if found else "Could not find service")
        if args[1] == "bootout" and service not in jobs:
            return subprocess.CompletedProcess(args, 3, "", "No such process")
        events.append((args[1], service))
        {"bootout": jobs.discard, "bootstrap": jobs.add}[args[1]](service)
        return subprocess.CompletedProcess(args, 0, "", "")

    client = MadeUpSupervisor(tmp_path, launchctl, events)

    def use(launchctl):
        client.fallback = launchctl
        monkeypatch.setattr(maintenance, "run_command", launchctl)

    use(launchctl)
    monkeypatch.setenv("BRAINLAYER_SUPERVISOR_SOCKET", str(client.path))
    monkeypatch.setattr(maintenance_control, "control_client", lambda: client)
    monkeypatch.setattr(maintenance, "PAUSE_SENTINEL_PATH", client.pause_path)
    monkeypatch.setattr(maintenance, "_run_gates", lambda config: None)
    monkeypatch.setattr(maintenance, "_check_lsof_clean", lambda config: None)
    monkeypatch.setattr(scrub_at_rest, "_live_requirements", lambda config: None)
    monkeypatch.setattr(scrub_at_rest, "_check_run_budget", lambda config: None)
    monkeypatch.setattr(scrub_at_rest, "_check_no_brainbar_processes", lambda: None)
    return SimpleNamespace(
        states=client.states,
        jobs=jobs,
        events=events,
        client=client,
        launchctl=launchctl,
        use=use,
        journal=tmp_path / "maintenance.json",
        config=SimpleNamespace(repo_root=tmp_path),
    )


@pytest.fixture
def clock(monkeypatch):
    """Time that passes only when the test says so; ``at`` runs something at a set time."""
    state = SimpleNamespace(now=1000.0, at={})

    def sleep(seconds):
        state.now += seconds
        for due in [moment for moment in state.at if moment <= state.now]:
            state.at.pop(due)()

    monkeypatch.setattr(maintenance_control, "hold_clock", lambda: state.now)
    state.sleep = sleep
    return state


@pytest.mark.parametrize("service", LIVE_SERVICES)
def test_every_service_in_the_live_list_has_an_owner_that_answers(machine, service):
    # A new name in LIVE_SERVICES without an owner fails here.
    loaded = maintenance._service_is_loaded(service)
    owner = maintenance_control.service_owner(service)
    assert owner in {"supervisor", "launchd", "calendar"} and loaded is (owner != "calendar")


def test_a_live_run_stops_brainbar_inside_the_pause_and_resumes_it_before_the_release(machine):
    def body():
        machine.events.append("body")
        return "done"

    assert scrub_at_rest._guarded_window(machine.config, body) == "done"
    stops = [("bootout", service) for service in BRAINBAR]
    starts = [("bootstrap", service) for service in reversed(BRAINBAR)]
    assert machine.events == ["hold", *stops, "body", *starts, "release"]
    assert machine.jobs == set(BRAINBAR)


def test_brainbar_comes_back_when_the_run_fails(machine):
    def body():
        raise ScrubAtRestError("made up", reason="made-up")

    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._guarded_window(machine.config, body)
    assert refused.value.reason == "made-up"
    assert machine.jobs == set(BRAINBAR) and machine.events[-1] == "release"


def test_a_brainbar_job_that_was_not_running_stays_down(machine):
    machine.jobs.discard("brainbar")
    scrub_at_rest._guarded_window(machine.config, lambda: None)
    assert machine.jobs == {"brainbar-daemon"}


def test_the_pause_is_released_when_brainbar_cannot_come_back_and_the_next_run_tries_again(machine):
    def broken(args, **options):
        if args[1] == "bootstrap":
            return subprocess.CompletedProcess(args, 5, "", "made up")
        return machine.launchctl(args, **options)

    machine.use(broken)
    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._guarded_window(machine.config, lambda: None)
    assert refused.value.reason == "resume-failed" and machine.events[-1] == "release" and not machine.jobs
    assert set(json.loads(machine.journal.read_text())["launchd"]) == {f"com.brainlayer.{name}" for name in BRAINBAR}
    machine.use(machine.launchctl)
    with maintenance_control.MaintenanceHold(machine.client):
        assert machine.jobs == set(BRAINBAR)
    assert not machine.journal.exists()


def look_again(machine, monkeypatch):
    """What the supervisor does about once a second while a journal waits."""
    monkeypatch.setattr(supervisor_adapters, "SupervisorCommands", lambda *args, **options: machine.client)
    return maintenance_control.recover_hold(machine.client.path)


def refused_run(machine, body=lambda: None):
    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._guarded_window(machine.config, body)
    return refused.value


def waiting_for(*services):
    """The fixed words a refusal prints about jobs that are not known to run again."""
    return {
        "jobs_waiting": {
            "jobs": sorted(f"com.brainlayer.{service}" for service in services),
            "journal": "waiting",
            "supervisor": "tries again by itself while it runs",
            "try_now": "brainlayer jobs recover",
        }
    }


@pytest.mark.parametrize("ran", [BRAINBAR, BRAINBAR[:1], BRAINBAR[1:], ()], ids=lambda ran: "+".join(ran) or "none")
@pytest.mark.parametrize("truth", ["gone at once", "gone later", "never stopped"])
@pytest.mark.parametrize("answer", ["none", "error code"])
def test_a_stop_without_a_clear_answer_starts_again_exactly_what_ran(machine, clock, monkeypatch, ran, truth, answer):
    machine.jobs.intersection_update(ran)

    def unclear(args, **options):
        if args[1] != "bootout":
            return machine.launchctl(args, **options)
        clock.sleep(45)  # The call takes its whole limit. Only then does the time to settle begin.
        if truth == "gone at once":
            machine.launchctl(args, **options)
        elif truth == "gone later":  # launchd says "loaded" for as long as it is ending the job.
            clock.at[clock.now + 20] = lambda: machine.launchctl(args, **options)
        if answer == "none":
            raise subprocess.TimeoutExpired(args, 45)
        return subprocess.CompletedProcess(args, 5, "", "Input/output error")

    machine.use(unclear)
    ran_on = answer == "error code" and truth == "gone at once"  # launchd says that every job is gone.
    if not ran or ran_on:
        scrub_at_rest._guarded_window(machine.config, lambda: None)
    else:
        failure = refused_run(machine, lambda: pytest.fail("ran after an unclear stop"))
        assert failure.reason == "quiesce-failed"
        assert failure.outcome == ({} if truth == "gone at once" else waiting_for(ran[0]))
    asked = ran if ran_on else ran[:1]
    if ran and truth != "gone at once":
        assert machine.journal.exists() and machine.jobs == set(ran)
        clock.sleep(19)
        assert look_again(machine, monkeypatch) and machine.journal.exists()  # Loaded, but too early to believe it.
        clock.sleep(30)
        assert look_again(machine, monkeypatch) is None
    started = [event[1] for event in machine.events if event[0] == "bootstrap"]
    assert machine.jobs == set(ran) and started == ([] if truth == "never stopped" else sorted(asked))
    assert machine.events[-1] in {"release", ("bootstrap", "".join(ran[:1]))} and not machine.journal.exists()


@pytest.mark.parametrize("unknown", ["print", "print-disabled"])
def test_a_job_that_launchd_does_not_speak_about_is_not_started(machine, monkeypatch, unknown):
    label = "com.brainlayer.brainbar"

    def silent(args, **options):
        if args[1] == unknown and (unknown == "print-disabled" or args[-1].endswith(f"/{label}")):
            return subprocess.CompletedProcess(args, 1, "", "Operation not permitted")
        return machine.launchctl(args, **options)

    def body():
        monkeypatch.setenv("BRAINLAYER_MAINTENANCE_KEEP_DOWN", label if unknown == "print" else "")
        machine.use(silent)

    left = ("brainbar",) if unknown == "print" else BRAINBAR
    assert refused_run(machine, body).outcome == waiting_for(*left)
    assert machine.jobs == set(BRAINBAR) - set(left)
    with pytest.raises(maintenance_control.JobsStillDown):
        look_again(machine, monkeypatch)
    assert machine.jobs == set(BRAINBAR) - set(left) and machine.journal.exists()
    machine.use(machine.launchctl)  # Now it answers.
    look_again(machine, monkeypatch)
    assert machine.jobs == ({"brainbar-daemon"} if unknown == "print" else set(BRAINBAR))
    assert not machine.journal.exists()


def test_a_job_that_cannot_come_back_is_named_with_what_happens_next(machine, monkeypatch):
    def broken(args, **options):
        if args[1] == "bootstrap":
            return subprocess.CompletedProcess(args, 5, "", "made up text of launchctl")
        return machine.launchctl(args, **options)

    machine.use(broken)
    first = refused_run(machine)
    later = refused_run(machine, lambda: pytest.fail("ran while a journal waits"))
    assert (first.reason, later.reason) == ("resume-failed", "quiesce-failed")
    assert first.outcome == later.outcome == waiting_for(*BRAINBAR)
    with pytest.raises(MaintenanceAbort, match="com.brainlayer.brainbar, .*supervisor tries again.*jobs recover"):
        maintenance._quiesce_services(("watch",), {})  # The weekly maintenance and the FTS repair say it too.

    monkeypatch.setattr(supervisor_adapters, "SupervisorCommands", lambda *args, **options: machine.client)
    monkeypatch.setattr(scrub_at_rest, "scrub_at_rest", lambda *a, **k: refused_run_again())

    def refused_run_again():
        return scrub_at_rest._guarded_window(machine.config, lambda: None)

    def cli(*args):
        result = CliRunner().invoke(app, args)
        assert "made up" not in result.output
        return result.exit_code, json.loads(result.stdout)

    code, shown = cli("scrub-at-rest", "--db", "copy.db")
    assert code == 1 and shown["jobs_waiting"] == waiting_for(*BRAINBAR)["jobs_waiting"]
    code, shown = cli("jobs", "recover")
    assert code == 1 and shown == {"ok": False, "reason": "", **waiting_for(*BRAINBAR)}
    machine.use(machine.launchctl)
    assert cli("jobs", "recover") == (0, {"ok": True, "reason": "", "jobs_waiting": None})
    assert machine.jobs == set(BRAINBAR) and not machine.journal.exists()


@pytest.mark.parametrize("answer", ["none", "error code"])
@pytest.mark.parametrize("ran", [True, False])
def test_a_stop_without_a_clear_answer_is_settled_without_the_supervisor_too(machine, monkeypatch, ran, answer):
    monkeypatch.delenv("BRAINLAYER_SUPERVISOR_SOCKET")
    monkeypatch.setattr(scrub_at_rest, "supervisor_owns_jobs", lambda: False)
    monkeypatch.setattr(maintenance, "_resume_service", lambda root, service: machine.jobs.add(service))
    if not ran:
        machine.jobs.discard("brainbar")

    def answer_lost(args, **options):
        if args[1] in {"disable", "enable"}:
            return subprocess.CompletedProcess(args, 0, "", "")
        result = machine.launchctl(args, **options)
        if args[1:] == ["bootout", f"{machine.client.domain}/com.brainlayer.brainbar"]:
            if answer == "none":
                raise subprocess.TimeoutExpired(args, 45)
            return subprocess.CompletedProcess(args, 5, "", "Input/output error")
        return result

    machine.use(answer_lost)
    before = set(machine.jobs)
    if answer == "error code":  # launchd says that the job is gone, so the run goes on.
        scrub_at_rest._guarded_window(machine.config, lambda: None)
    else:
        failure = refused_run(machine, lambda: pytest.fail("ran after an unclear stop"))
        assert failure.reason == "quiesce-failed"
    assert machine.jobs - {"fleet-watchdog"} == before


KEEP_DOWN = "BRAINLAYER_MAINTENANCE_KEEP_DOWN"


def handed_over(machine, monkeypatch, listed):
    """A run with this list ends while launchd does not answer. The next process has another environment."""
    monkeypatch.setenv(KEEP_DOWN, listed)

    def silent(args, **options):
        if args[1] == "print":
            return subprocess.CompletedProcess(args, 1, "", "Operation not permitted")
        return machine.launchctl(args, **options)

    assert refused_run(machine, lambda: machine.use(silent)).outcome == waiting_for(*BRAINBAR)
    monkeypatch.delenv(KEEP_DOWN)
    machine.use(machine.launchctl)


@pytest.mark.parametrize("listed", ["com.brainlayer.brainbar", " brainbar , made-up,"])
def test_stay_down_reaches_a_process_that_was_not_told(machine, monkeypatch, listed):
    handed_over(machine, monkeypatch, listed)
    assert look_again(machine, monkeypatch) is None
    assert machine.jobs == {"brainbar-daemon"} and not machine.journal.exists()


def test_stay_down_reaches_the_supervisors_parts_too(machine, monkeypatch):
    monkeypatch.setenv(KEEP_DOWN, "drain")
    hold = maintenance_control.MaintenanceHold(machine.client).__enter__()
    hold.gate.__exit__(None, None, None)  # The holder dies: only its journal is left.
    monkeypatch.delenv(KEEP_DOWN)
    look_again(machine, monkeypatch)
    assert {name for name, state in machine.states.items() if state["paused"]} == {"drain"}
    assert machine.states["drain"]["pause_owner"] == "" and not machine.journal.exists()


@pytest.mark.parametrize("later", ["keep-down", "sentinel"])
def test_a_later_decision_counts_together_with_the_journal(machine, monkeypatch, later):
    handed_over(machine, monkeypatch, "brainbar")
    label = "com.brainlayer.brainbar-daemon"
    if later == "keep-down":
        monkeypatch.setenv(KEEP_DOWN, label)
    else:
        machine.client.pause_path.write_text(json.dumps({"labels": [label]}))
    look_again(machine, monkeypatch)
    assert machine.jobs == set() and not machine.journal.exists()


def test_a_journal_from_before_the_list_is_recovered(machine, monkeypatch):
    handed_over(machine, monkeypatch, "")
    entry = json.loads(machine.journal.read_text())
    entry.pop("keep_down", None)
    machine.journal.write_text(json.dumps(entry))
    look_again(machine, monkeypatch)
    assert machine.jobs == set(BRAINBAR) and not machine.journal.exists()


@pytest.mark.parametrize("listed", [None, "brainbar", {"brainbar": True}, [1], [None], [""]], ids=repr)
def test_a_journal_with_a_list_nobody_can_read_starts_nothing(machine, monkeypatch, listed):
    handed_over(machine, monkeypatch, "")
    machine.journal.write_text(json.dumps(json.loads(machine.journal.read_text()) | {"keep_down": listed}))
    with pytest.raises(ValueError, match="unknown maintenance hold journal"):
        look_again(machine, monkeypatch)
    assert machine.jobs == set() and machine.journal.exists()


@pytest.mark.parametrize("decision", ["keep-down", "sentinel", "disabled"])
def test_brainbar_stays_down_when_somebody_decided_so_during_the_run(machine, monkeypatch, decision):
    label = "com.brainlayer.brainbar"

    def disabled(args, **options):
        if args[1] == "print-disabled":
            return subprocess.CompletedProcess(args, 0, f'"{label}" => disabled', "")
        return machine.launchctl(args, **options)

    def body():
        if decision == "keep-down":
            monkeypatch.setenv("BRAINLAYER_MAINTENANCE_KEEP_DOWN", label)
        elif decision == "sentinel":
            machine.client.pause_path.write_text(json.dumps({"labels": [label]}))
        else:
            machine.use(disabled)

    scrub_at_rest._guarded_window(machine.config, body)
    assert machine.jobs == {"brainbar-daemon"} and not machine.journal.exists()


def test_nothing_stops_when_launchd_does_not_say_what_runs(machine):
    machine.use(lambda args, **options: subprocess.CompletedProcess(args, 1, "", "Operation not permitted"))
    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._guarded_window(machine.config, lambda: pytest.fail("ran without knowing"))
    assert refused.value.reason == "quiesce-failed" and machine.events == [] and not machine.journal.exists()


def test_a_hold_that_belongs_to_a_parent_never_stops_launchd_jobs(machine, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_MAINTENANCE_FD", "0")
    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._guarded_window(machine.config, lambda: pytest.fail("ran inside another hold"))
    assert refused.value.reason == "quiesce-failed" and machine.jobs == set(BRAINBAR)


def test_a_name_without_an_owner_is_refused_before_anything_stops(machine, monkeypatch):
    with pytest.raises(MaintenanceAbort, match="no known owner"):
        maintenance._service_is_loaded("made-up-writer")
    monkeypatch.setattr(scrub_at_rest, "LIVE_SERVICES", (*LIVE_SERVICES, "made-up-writer"))
    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._guarded_window(machine.config, lambda: pytest.fail("ran with an unknown writer"))
    assert refused.value.reason == "quiesce-failed" and machine.events == []


@pytest.mark.parametrize("service", ["decay", "enrichment", "index"])
def test_a_leftover_job_that_should_be_archived_refuses_the_run(machine, service):
    machine.jobs.add(service)
    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._guarded_window(machine.config, lambda: pytest.fail("ran beside a writer"))
    assert refused.value.detail == f"loaded:com.brainlayer.{service}"
    assert machine.jobs == {*BRAINBAR, service}


def test_a_component_the_supervisor_does_not_have_is_asked_of_launchd(machine):
    del machine.states["t3-ingest"]
    assert maintenance._service_is_loaded("t3-ingest") is False
    machine.jobs.add("t3-ingest")
    assert maintenance._service_is_loaded("t3-ingest") is True


def test_a_component_that_is_not_paused_refuses_the_run(machine):
    maintenance._quiesce_services(LIVE_SERVICES, {})
    machine.states["drain"]["paused"] = False
    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._quiesced_gates(machine.config)
    assert refused.value.detail == "loaded:com.brainlayer.drain"


@pytest.mark.parametrize("owns,reason", [(True, "supervisor-socket-required"), (False, None)])
def test_a_supervisor_whose_socket_is_not_named_refuses_the_run(machine, monkeypatch, owns, reason):
    monkeypatch.delenv("BRAINLAYER_SUPERVISOR_SOCKET")
    monkeypatch.setattr(scrub_at_rest, "supervisor_owns_jobs", lambda: owns)
    if reason is None:
        return scrub_at_rest._require_supervisor_socket()
    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._guarded_window(machine.config, lambda: pytest.fail("ran beside the supervisor"))
    assert refused.value.reason == reason and machine.events == []
