"""The live stop check asks the right owner for every service. No real supervisor or launchd is asked."""

import subprocess
from types import SimpleNamespace

import pytest

from brainlayer import maintenance, maintenance_control, scrub_at_rest
from brainlayer.maintenance import MaintenanceAbort
from brainlayer.scrub_at_rest import LIVE_SERVICES, ScrubAtRestError
from brainlayer.supervisor_adapters import ALIASES

BRAINBAR = ("brainbar-daemon", "brainbar")
LABELS = {maintenance._launchd_label(service): service for service in LIVE_SERVICES}


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A made-up supervisor that owns every component, and a launchd that runs only BrainBar's jobs."""
    states = {name: {"configured": True, "paused": False, "pid": 1} for name in ALIASES.values()}
    jobs, events = set(BRAINBAR), []

    class Hold:
        def __init__(self, **options):
            pass

        def __enter__(self):
            events.append("hold")
            for state in states.values():
                state["paused"] = True
            return self

        def close(self):
            events.append("release")
            for state in states.values():
                state["paused"] = False

    def launchctl(args, **options):
        assert args[0] == "launchctl", args
        name = args[-1].rsplit("/", 1)[-1].removesuffix(".plist")
        if args[1] in {"print", "list"}:
            found = LABELS.get(name) in jobs
            return subprocess.CompletedProcess(args, 0 if found else 113, "", "" if found else "Could not find service")
        service = LABELS[name]
        if args[1] == "bootout" and service not in jobs:
            return subprocess.CompletedProcess(args, 3, "", "No such process")
        events.append((args[1], service))
        {"bootout": jobs.discard, "bootstrap": jobs.add}[args[1]](service)
        return subprocess.CompletedProcess(args, 0, "", "")

    client = SimpleNamespace(aliases=dict(ALIASES), request=lambda *args, **options: states)
    monkeypatch.setenv("BRAINLAYER_SUPERVISOR_SOCKET", str(tmp_path / "nobody-listens.sock"))
    monkeypatch.setattr(maintenance_control, "control_client", lambda: client)
    monkeypatch.setattr(maintenance_control, "MaintenanceHold", Hold)
    monkeypatch.setattr(maintenance, "run_command", launchctl)
    monkeypatch.setattr(maintenance, "PAUSE_SENTINEL_PATH", tmp_path / "pause.sentinel")
    monkeypatch.setattr(maintenance, "_run_gates", lambda config: None)
    monkeypatch.setattr(maintenance, "_check_lsof_clean", lambda config: None)
    monkeypatch.setattr(scrub_at_rest, "_live_requirements", lambda config: None)
    monkeypatch.setattr(scrub_at_rest, "_check_run_budget", lambda config: None)
    monkeypatch.setattr(scrub_at_rest, "_check_no_brainbar_processes", lambda: None)
    return SimpleNamespace(states=states, jobs=jobs, events=events, config=SimpleNamespace(repo_root=tmp_path))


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


def test_the_pause_is_released_when_brainbar_cannot_come_back(machine, monkeypatch):
    def broken(root, service):
        raise RuntimeError("made up")

    monkeypatch.setattr(maintenance, "_resume_service", broken)
    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._guarded_window(machine.config, lambda: None)
    assert refused.value.reason == "resume-failed" and machine.events[-1] == "release"


def test_a_name_without_an_owner_is_refused_before_anything_stops(machine, monkeypatch):
    with pytest.raises(MaintenanceAbort, match="no known owner"):
        maintenance._service_is_loaded("made-up-writer")
    monkeypatch.setattr(scrub_at_rest, "LIVE_SERVICES", (*LIVE_SERVICES, "made-up-writer"))
    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._guarded_window(machine.config, lambda: pytest.fail("ran with an unknown writer"))
    assert refused.value.reason == "quiesce-failed" and machine.events == []


@pytest.mark.parametrize("service", ["decay", "enrichment"])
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
    monkeypatch.setattr(scrub_at_rest, "supervisor_owns_jobs", lambda: owns, raising=False)
    if reason is None:
        return scrub_at_rest._require_supervisor_socket()
    with pytest.raises(ScrubAtRestError) as refused:
        scrub_at_rest._guarded_window(machine.config, lambda: pytest.fail("ran beside the supervisor"))
    assert refused.value.reason == reason and machine.events == []
