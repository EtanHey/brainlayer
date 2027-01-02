"""No job that can hold the store's write lock may be starved by macOS.

``ProcessType=Background`` and ``LowPriorityIO`` let a busy Mac almost stop a process. If that
process holds SQLite's one write lock, every other writer waits for it. Each installed job is listed
here; a new one fails until someone decides whether it writes the store.
"""

import ast
import hashlib
import json
import plistlib
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer.supervisor_adapters import ALIASES
from tests.test_consolidation_plan import setup as setup
from tests.test_launchd_consolidation import Launchctl, invoke

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "scripts/launchd"
OLD_POLICY = {"ProcessType": "Background", "LowPriorityIO": True}

# Jobs that can hold the write lock, and where they take it.
WRITERS = {
    "com.brainlayer.drain": "drain.py: BEGIN IMMEDIATE around each queue transaction",
    "com.brainlayer.t3-ingest": "ingest/t3.py: writes chunks",
    "com.brainlayer.index": "brainlayer index: writes chunks",
    "com.brainlayer.decay": "decay_job.py: updates scores",
    "com.brainlayer.maintenance": "launcher; its children (index, decay, checkpoint, VACUUM) inherit its policy",
    "com.brainlayer.maintenance-nightly": "maintenance.py --light: FULL checkpoint",
    "com.brainlayer.maintenance-weekly": "maintenance.py --full: checkpoint and VACUUM",
    "com.brainlayer.wal-checkpoint": "wal_checkpoint.py: TRUNCATE takes the write lock",
    "com.brainlayer.backup-daily": "backup_clone.py: BEGIN IMMEDIATE while the store is cloned",
    "com.brainlayer.hotlane-brainbar": "writes embeddings",
    "com.brainlayer.daemon": "supervisor; its children inherit its I/O policy",
    "com.brainlayer.brainbar": "BrainBar writes stored memories",
    "com.brainlayer.brainbar-daemon": "BrainBar writes stored memories",
}
# No write lock, but the only path from transcripts to the queue: a starved watcher falls behind.
MUST_NOT_STARVE = {"com.brainlayer.watch"}
# Jobs that never open the store for writing, with the code that proves it.
READERS = {
    "com.brainlayer.health-check": "src/brainlayer/health_check.py",
    "com.brainlayer.throughput-watchdog": "scripts/launchd/throughput-watchdog.py",
    "com.brainlayer.tier0-watchdog": "scripts/tier0-watchdog.sh",
    "com.brainlayer.log-cap": "src/brainlayer/log_cap.py",
    "com.brainlayer.repair-fts": "src/brainlayer/runtime_store.py:check_fts_counts",
    "com.brainlayer.p0-counter": "src/brainlayer/p0_longitudinal_count.py",
    "com.brainlayer.t3-audit": "src/brainlayer/ingest/t3_audit.py",
    "com.brainlayer.jsonl-backup": "src/brainlayer/jsonl_backup.py",
    "com.brainlayer.observability": "src/brainlayer/observability_surface.py",
    "com.etanhey.brainlayer-fleet-watchdog": "scripts/launchd/fleet-watchdog.sh",
    "com.etanhey.brainlayer-health-relay": "scripts/health_relay/health_relay.py",
}
# The supervisor adds these itself; no template names them.
SUPERVISED_WRITERS = {
    "wal-checkpoint-fallback",
    "transcript-backup-recovery",
    "database-upload-recovery",
    "database-snapshot-recovery",
}
SUPERVISED_READERS = {"brainbar-activation": "src/brainlayer/brainbar_auto_activation.py"}


def shipped_plists():
    return sorted(
        path
        for folder in ("scripts/launchd", "launchd", "scripts/health_relay", "brain-bar/bundle")
        for path in (ROOT / folder).glob("com.*.plist")
    )


def starvation_risks(policy):
    """Why macOS could starve a job with this policy; empty when it cannot."""
    risks = []
    if policy.get("ProcessType") not in {"Standard", "Interactive"}:
        risks.append(f"ProcessType={policy.get('ProcessType')}")
    # An absent key is only safe for launchd's Interactive jobs: a supervised child without it keeps
    # whatever I/O throttle it inherited.
    if policy.get("LowPriorityIO", policy.get("ProcessType") != "Interactive") is not False:
        risks.append(f"LowPriorityIO={policy.get('LowPriorityIO')}")
    return risks


def test_every_shipped_job_is_classified_once():
    labels = {plistlib.loads(path.read_bytes())["Label"] for path in shipped_plists()}
    groups = [set(WRITERS), MUST_NOT_STARVE, set(READERS)]
    assert labels == set().union(*groups), "say here whether the new job writes the store"
    assert sum(map(len, groups)) == len(labels)


@pytest.mark.parametrize("path", shipped_plists(), ids=lambda path: str(path.relative_to(ROOT)))
def test_no_shipped_writer_can_be_starved(path):
    plist = plistlib.loads(path.read_bytes())
    if plist["Label"] in WRITERS or plist["Label"] in MUST_NOT_STARVE:
        assert starvation_risks(plist) == []


@pytest.mark.parametrize(
    "policy",
    [OLD_POLICY, {"ProcessType": "Background", "LowPriorityIO": False}, {"ProcessType": "Standard"}, {}]
    + [{"ProcessType": "Standard", "LowPriorityIO": True}, {"ProcessType": "Adaptive", "LowPriorityIO": False}],
)
def test_the_check_refuses_each_policy_that_can_starve(policy):
    assert starvation_risks(policy)


def manifest(tmp_path, plists):
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps({plist["Label"]: {"enabled": True, "plist": plist} for plist in plists}))
    path.chmod(0o600)
    return path


def supervised_plist(label):
    plist = plistlib.loads((TEMPLATES / f"{label}.plist").read_bytes())
    plist.update(StandardOutPath="/fixture/out", StandardErrorPath="/fixture/err")
    if "WorkingDirectory" in plist:
        plist["WorkingDirectory"] = "/fixture"
    return plist


@pytest.fixture
def darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")


def test_no_supervised_writer_can_be_starved(tmp_path, darwin, monkeypatch):
    from brainlayer import supervisor_jobs

    monkeypatch.setattr(supervisor_jobs, "update_root", lambda: tmp_path)
    shipped = [label for label in ALIASES if (TEMPLATES / f"{label}.plist").exists()]
    plists = [supervised_plist(label) for label in shipped]
    for plist in plists:
        plist.setdefault("EnvironmentVariables", {})["BRAINLAYER_ENV_FILE"] = "/fixture/env"
    components = supervisor_jobs.load_components(manifest(tmp_path, plists), tmp_path / "control.sock")

    protected = {ALIASES[label] for label in shipped if label in WRITERS or label in MUST_NOT_STARVE}
    readers = {ALIASES[label] for label in shipped if label in READERS}
    assert set(components) == protected | readers | SUPERVISED_WRITERS | set(SUPERVISED_READERS)
    risks = {name: starvation_risks(components[name].policy) for name in protected | SUPERVISED_WRITERS}
    assert {name: found for name, found in risks.items() if found} == {}


WRITE_SQL = re.compile(
    r"\b(BEGIN\s+(IMMEDIATE|EXCLUSIVE)|INSERT\s+(OR\s+\w+\s+)?INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM"
    r"|VACUUM|wal_checkpoint\s*\()",
    re.IGNORECASE,
)


def read_only_address(node):
    """The address says read-only itself, or comes straight from the shared helper that always does."""
    direct = isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "readonly_uri"
    return direct or "mode=ro" in ast.unparse(node)


def writable_opens(source):
    """Places where Python code opens a database it could write to."""
    tree, found = ast.parse(source), []
    read_only = {  # names assigned a read-only address
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and read_only_address(node.value)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and WRITE_SQL.search(node.value):
            found.append((node.lineno, node.value.strip()[:40]))
        if not isinstance(node, ast.Call):
            continue
        name, call = ast.unparse(node.func), ast.unparse(node)
        if name.endswith("sqlite3.connect"):
            address = node.args[0] if node.args else None
            named = isinstance(address, ast.Name) and address.id in read_only
            if not (named or (address is not None and read_only_address(address))) or "uri=True" not in call:
                found.append((node.lineno, call))
        elif name.endswith(("VectorStore", "apsw.Connection")) and not re.search(
            r"readonly=True|SQLITE_OPEN_READONLY", call
        ):
            found.append((node.lineno, call))
    return found


@pytest.mark.parametrize("source", sorted({*READERS.values(), *SUPERVISED_READERS.values()}))
def test_a_job_listed_as_reader_opens_nothing_for_writing(source):
    source, _, function = source.partition(":")
    text = (ROOT / source).read_text(encoding="utf-8")
    if function:
        text = next(
            ast.unparse(node)
            for node in ast.parse(text).body
            if isinstance(node, ast.FunctionDef) and node.name == function
        )
    if source.endswith(".py"):
        assert writable_opens(text) == []
    else:
        assert not WRITE_SQL.search(text)


@pytest.mark.parametrize(
    "code",
    [
        "sqlite3.connect(path)",
        "sqlite3.connect(f'file:{path}', uri=True)",
        "sqlite3.connect(readonly_uri(path))",
        "sqlite3.connect(not_readonly_uri(path), uri=True)",
        "sqlite3.connect(readonly_uri(path).split('?')[0], uri=True)",
        "sqlite3.connect(readonly_uri(path).replace('ro', 'rw'), uri=True)",
        "address = readonly_uri(path).replace('ro', 'rw')\nsqlite3.connect(address, uri=True)",
        "VectorStore(path)",
        "apsw.Connection(path)",
        "c.execute('BEGIN IMMEDIATE')",
    ],
)
def test_the_reader_check_notices_a_writer(code):
    assert writable_opens(code)


def test_the_shared_address_the_reader_check_trusts_is_read_only(tmp_path):
    from brainlayer.sqlite_uri import readonly_uri

    path = tmp_path / "a#b?mode=rw.db"
    assert writable_opens("sqlite3.connect(readonly_uri(path), uri=True)") == []
    assert readonly_uri(path).partition("?")[2] == "mode=ro"


def old_install(label):
    """The job as an earlier release installed it."""
    return supervised_plist(label) | OLD_POLICY


def test_upgrade_changes_the_policy_of_jobs_that_are_already_installed(tmp_path, darwin):
    from brainlayer.policy_reconcile import plan

    labels = ["com.brainlayer.drain", "com.brainlayer.watch", "com.brainlayer.t3-ingest"]
    raw = json.dumps({label: {"enabled": True, "plist": old_install(label)} for label in labels}).encode()
    result = plan({"manifest_bytes": raw.hex(), "manifest_sha256": hashlib.sha256(raw).hexdigest()}, TEMPLATES)

    upgraded = json.loads(bytes.fromhex(result["new_bytes"]))
    assert set(result["diff"]) == set(labels)
    for label in labels:
        assert starvation_risks(upgraded[label]["plist"]) == []
        assert upgraded[label]["plist"]["Nice"] == old_install(label)["Nice"]


def test_upgrade_changes_the_policy_of_the_installed_maintenance_launcher():
    from brainlayer.launcher_policy_reconcile import transition

    label = "com.brainlayer.maintenance"
    wanted = (TEMPLATES / f"{label}.plist").read_bytes()
    installed = plistlib.dumps(plistlib.loads(wanted) | {"LowPriorityIO": True})
    name = f"{label}.plist"
    result = transition({"published_files": {name: installed.hex()}}, {label: wanted})
    assert starvation_risks(plistlib.loads(bytes.fromhex(result["files"][name]["new_bytes"]))) == []


def test_first_consolidation_does_not_keep_the_policy_of_the_old_plists(setup, monkeypatch):
    """A Mac that still runs one plist per job copies them into the supervisor's manifest."""
    from brainlayer import policy_reconcile

    monkeypatch.setattr(policy_reconcile, "sys", SimpleNamespace(platform="darwin", stderr=sys.stderr))
    label = "com.brainlayer.drain"
    installed = plistlib.dumps({"Label": label, "ProgramArguments": ["/usr/bin/true"], "KeepAlive": True} | OLD_POLICY)
    (setup[1] / f"{label}.plist").write_bytes(installed)
    runner = Launchctl()
    runner.loaded.add(label)
    journal = invoke(setup, runner)

    manifest = json.loads(bytes.fromhex(journal["manifest_bytes"]))
    assert starvation_risks(manifest[label]["plist"]) == []
    # A revert still gives back exactly what was installed.
    assert bytes.fromhex(journal["files"][f"{label}.plist"]) == installed


def test_first_consolidation_keeps_a_customised_disabled_job_disabled(setup, monkeypatch):
    """A priority edited by hand is replaced; the owner's off switch and command are not."""
    from brainlayer import policy_reconcile

    monkeypatch.setattr(policy_reconcile, "sys", SimpleNamespace(platform="darwin", stderr=sys.stderr))
    label = "com.brainlayer.t3-ingest"
    mine = {"Label": label, "ProgramArguments": ["/usr/bin/true", "--mine"], "KeepAlive": True, "ThrottleInterval": 77}
    installed = plistlib.dumps(mine | OLD_POLICY | {"Nice": 3})
    (setup[1] / f"{label}.plist").write_bytes(installed)
    runner = Launchctl(disabled={label})
    journal = invoke(setup, runner)

    job = json.loads(bytes.fromhex(journal["manifest_bytes"]))[label]
    assert job["enabled"] is False and label in runner.disabled and label not in runner.loaded
    assert {key: job["plist"][key] for key in mine} == mine
    template = plistlib.loads((TEMPLATES / f"{label}.plist").read_bytes())
    policy = ("Nice", "ProcessType", "LowPriorityIO")
    assert [job["plist"][key] for key in policy] == [template[key] for key in policy] == [10, "Standard", False]
    assert bytes.fromhex(journal["files"][f"{label}.plist"]) == installed
