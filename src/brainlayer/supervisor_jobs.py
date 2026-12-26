"""Run an explicit, owner-only snapshot of installed resident/interval jobs.

PR5 writes this manifest before archiving the replaced plists. There is no discovery
or activation on import: argv, env gates, wrappers and logs come from rendered plists.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import math
import os
import stat
import sys
from pathlib import Path

from .brainbar_auto_activation import ActivationCheck
from .brainbar_update_custody import update_root
from .paths import supervisor_socket_path
from .service_supervisor import Component, Supervisor
from .supervisor_adapters import ALIASES

TRANSCRIPT_RECOVERY_RUN_TIMEOUT = 7500
TRANSCRIPT_RECOVERY_EXIT_TIMEOUT = 60
UPLOAD_RECOVERY_TIMEOUT = 3690
CALENDAR_RESERVATION = dt.timedelta(hours=2, minutes=45)
CALENDAR_SHUTDOWN_TIMEOUT = 15
# Background lets macOS starve a process on a busy Mac. A job that can hold the store's write lock
# then stalls every other writer, so it gives way through Nice only. LowPriorityIO is an explicit
# False: a missing key would leave an inherited I/O throttle in place.
# tests/test_store_writer_priority.py lists every job and fails on a writer that is Background.
STORE_WRITER_POLICY = dict(Nice=10, ProcessType="Standard", LowPriorityIO=False)
_BACKGROUND_JOB_POLICY = dict(Nice=10, ProcessType="Background", LowPriorityIO=True)
RESOURCE_POLICY_KEYS = ("SoftResourceLimits", "Nice", "LowPriorityIO", "ProcessType")

PLIST_KEYS = set(
    "Label ProgramArguments EnvironmentVariables StandardOutPath StandardErrorPath "
    "WorkingDirectory StartInterval RunAtLoad KeepAlive ThrottleInterval ExitTimeOut "
    "AssociatedBundleIdentifiers SoftResourceLimits Nice LowPriorityIO ProcessType".split()
)


def resource_policy(plist):
    policy = {k: plist[k] for k in RESOURCE_POLICY_KEYS if k in plist}
    _validate_soft_limits(policy.get("SoftResourceLimits", {}))
    if "Nice" in policy and (type(policy["Nice"]) is not int or not -20 <= policy["Nice"] <= 20):
        raise ValueError("invalid Nice")
    if "LowPriorityIO" in policy and type(policy["LowPriorityIO"]) is not bool:
        raise ValueError("invalid LowPriorityIO")
    if "ProcessType" in policy and (
        not isinstance(policy["ProcessType"], str) or policy["ProcessType"] not in {"Standard", "Background"}
    ):
        raise ValueError("unsupported ProcessType")
    return policy


def _validate_soft_limits(limits):
    if not isinstance(limits, dict) or set(limits) - {"NumberOfFiles"}:
        raise ValueError(f"unsupported SoftResourceLimits: {limits}")
    if "NumberOfFiles" in limits and (type(limits["NumberOfFiles"]) is not int or limits["NumberOfFiles"] < 1):
        raise ValueError("invalid SoftResourceLimits.NumberOfFiles")


def _location(plist, key, label):
    value = plist.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"{key} must be absolute: {label}")
    return Path(value)


def _read_manifest(path: Path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "r") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("job manifest must be an owner-only regular file")
        document = json.load(stream)
    if not isinstance(document, dict) or not document:
        raise ValueError("job manifest must be a nonempty object")
    return document


def _resident_plist(label, record):
    if label not in ALIASES or not isinstance(record, dict) or type(record.get("enabled")) is not bool:
        raise ValueError(f"unknown job or configured state: {label}")
    plist = record.get("plist")
    if not isinstance(plist, dict) or plist.get("Label") != label or "StartCalendarInterval" in plist:
        raise ValueError(f"invalid resident/interval plist: {label}")
    if unknown := set(plist) - PLIST_KEYS:
        raise ValueError(f"unsupported plist keys: {sorted(unknown)}")
    if "AssociatedBundleIdentifiers" in plist and plist["AssociatedBundleIdentifiers"] != ["com.brainlayer.brainbar"]:
        raise ValueError("unsupported AssociatedBundleIdentifiers; consolidated launcher owns BrainBar association")
    return plist


def _command_environment(plist, label):
    argv, env = plist.get("ProgramArguments"), plist.get("EnvironmentVariables", {})
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(a, str) and a for a in argv)
        or not isinstance(env, dict)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())
    ):
        raise ValueError(f"invalid argv/env: {label}")
    return argv, env


def _run_schedule(plist, label):
    interval = plist.get("StartInterval", 0)
    run_at_load = plist.get("RunAtLoad", False)
    if type(run_at_load) is not bool:
        raise ValueError(f"invalid RunAtLoad: {label}")
    if not interval and plist.get("KeepAlive") is not True:
        raise ValueError(f"resident requires KeepAlive=true: {label}")
    if "KeepAlive" in plist and type(plist["KeepAlive"]) is not bool:
        raise ValueError(f"unsupported KeepAlive: {label}")
    if (
        type(interval) not in {int, float}
        or not math.isfinite(interval)
        or interval < 0
        or ("StartInterval" in plist and interval == 0)
    ):
        raise ValueError(f"invalid interval: {label}")
    return interval, run_at_load


def _valid_timing(value, *, minimum=None):
    if type(value) not in {int, float} or not math.isfinite(value):
        return False
    return value > 0 if minimum is None else value >= minimum


def _run_timeouts(plist, label, record):
    grace = plist.get("ExitTimeOut", 60)
    if not _valid_timing(grace, minimum=0):
        raise ValueError(f"invalid exit timeout: {label}")
    timeout = record.get("run_timeout", max(300, grace))
    if not _valid_timing(timeout):
        raise ValueError(f"invalid run timeout: {label}")
    throttle = plist.get("ThrottleInterval", 10)
    if not _valid_timing(throttle):
        raise ValueError(f"invalid ThrottleInterval: {label}")
    return grace, timeout, throttle


def _build_component(label, record, socket_path):
    plist = _resident_plist(label, record)
    argv, env = _command_environment(plist, label)
    interval, run_at_load = _run_schedule(plist, label)
    grace, timeout, throttle = _run_timeouts(plist, label, record)
    child = Component(
        tuple(argv),
        env | {"BRAINLAYER_SUPERVISOR_SOCKET": str(socket_path)},
        _location(plist, "StandardOutPath", label),
        _location(plist, "StandardErrorPath", label),
        enabled=record["enabled"],
        exit_timeout=grace,
        cwd=_location(plist, "WorkingDirectory", label),
        interval=interval,
        run_timeout=timeout,
        policy=resource_policy(plist),
        backoff=throttle,
    )
    if interval and not run_at_load:
        child.schedule_after(interval)
    return child


def load_components(path: Path, socket_path: Path) -> dict[str, Component]:
    components = {}
    for label, record in _read_manifest(path).items():
        child = _build_component(label, record, socket_path)
        components[ALIASES[label]] = child
    # Supervisor-only registration: legacy installs ship no second checkpoint schedule.
    source = components["observability"] if "observability" in components else list(components.values())[0]
    components.setdefault(
        "wal-checkpoint-fallback",
        Component(
            (sys.executable, "-m", "brainlayer.wal_checkpoint"),
            env={
                key: value
                for key, value in (os.environ | source.env).items()
                if key
                in {
                    "BRAINLAYER_DB",
                    "BRAINLAYER_JOB_ALERT_PATH",
                    "BRAINLAYER_BACKUP_STAGING_DIR",
                    "BRAINLAYER_FORBID_BRAINBAR_SOCKET",
                    "BRAINLAYER_FORBID_EMBEDDING_MODEL",
                }
            }
            | {"BRAINLAYER_SUPERVISOR_SOCKET": str(socket_path)},
            interval=900,
            run_timeout=30,
            exit_timeout=2,
            stdout=socket_path.with_name("wal-fallback.out.log"),
            stderr=socket_path.with_name("wal-fallback.err.log"),
            # TRUNCATE holds the write lock while it copies the WAL back.
            policy=STORE_WRITER_POLICY.copy() if sys.platform == "darwin" else {},
        ),
    )
    components["wal-checkpoint-fallback"].schedule_after(900)
    return with_brainbar_monitor(components, socket_path)


def with_brainbar_monitor(components, path):
    if sys.platform == "darwin":
        observability_env = components.get("observability", Component(("unused",))).env
        monitor_env = {
            key: observability_env[key]
            for key in ("BRAINLAYER_DB", "BRAINLAYER_JOB_ALERT_PATH")
            if key in observability_env
        }
        for key in ("BRAINLAYER_FORBID_BRAINBAR_SOCKET", "BRAINBAR_UPDATE_ROOT"):
            if key in os.environ:
                monitor_env[key] = os.environ[key]
        root = update_root()
        state = path.with_name("brainbar-activation.json")
        components["brainbar-activation"] = Component(
            (
                sys.executable,
                "-m",
                "brainlayer.brainbar_auto_activation",
                "--state",
                str(state),
                "--report-ready",
            ),
            activation_check=ActivationCheck(Path.home() / "Library/LaunchAgents", state, root),
            env=monitor_env,
            interval=5,
            run_timeout=180,
            exit_timeout=2,
            stdout=path.with_name("brainbar-activation.log"),
            stderr=path.with_name("brainbar-activation.err.log"),
            policy=_BACKGROUND_JOB_POLICY.copy(),
        )
        _add_backup_recovery(components, path)
        for child in components.values():
            # All resident launches start the keg's Python bootstrap, including shell commands.
            child.update_root = root
    return components


def _add_backup_recovery(components, path):
    source = components.get("observability")
    if source is None or not source.env.get("BRAINLAYER_ENV_FILE"):
        return
    logs = source.stderr.parent if source.stderr else Path.home() / "Library/Logs/brainlayer"
    components["transcript-backup-recovery"] = Component(
        (
            sys.executable,
            "-m",
            "brainlayer",
            "maintenance-calendar",
            "--recover-transcripts",
            "--state-dir",
            str(path.parent / "calendar"),
            "--logs-dir",
            str(logs),
            "--lib-dir",
            str(Path(__file__).parent / "launchd"),
        ),
        env={
            key: value
            for key, value in source.env.items()
            if key
            in {
                "BRAINLAYER_ENV_FILE",
                "BRAINLAYER_DB",
                "BRAINLAYER_JOB_ALERT_PATH",
                "BRAINLAYER_JSONL_BACKUP_LOG_PATH",
                "BRAINLAYER_FORBID_BRAINBAR_SOCKET",
            }
        }
        | {"BRAINLAYER_SUPERVISOR_SOCKET": str(path)},
        interval=3600,
        run_timeout=TRANSCRIPT_RECOVERY_RUN_TIMEOUT,
        exit_timeout=TRANSCRIPT_RECOVERY_EXIT_TIMEOUT,
        stdout=logs / "transcript-backup-recovery.out.log",
        stderr=logs / "transcript-backup-recovery.err.log",
        policy=source.policy.copy(),
    )
    from dataclasses import replace

    recovery = components["transcript-backup-recovery"]
    components["database-upload-recovery"] = replace(
        recovery,
        argv=tuple("--recover-upload" if arg == "--recover-transcripts" else arg for arg in recovery.argv),
        env=recovery.env | {key: value for key, value in source.env.items() if key.startswith("BRAINLAYER_BACKUP_")},
        run_timeout=UPLOAD_RECOVERY_TIMEOUT + 120,
        stdout=logs / "database-upload-recovery.out.log",
        stderr=logs / "database-upload-recovery.err.log",
    )
    upload = components["database-upload-recovery"]
    components["database-snapshot-recovery"] = replace(
        upload,
        argv=tuple("--recover-snapshot" if arg == "--recover-upload" else arg for arg in upload.argv),
        interval=300,
        # The snapshot itself uses the calendar's bounded work deadline. Keep the
        # supervisor backstop long enough to reap the group after an in-flight attempt.
        run_timeout=CALENDAR_RESERVATION.total_seconds() + 2 * CALENDAR_SHUTDOWN_TIMEOUT + upload.exit_timeout,
        stdout=logs / "database-snapshot-recovery.out.log",
        stderr=logs / "database-snapshot-recovery.err.log",
    )


def run_daemon(manifest: Path, socket: Path | None = None):
    path = socket if socket is not None else supervisor_socket_path()
    asyncio.run(Supervisor(load_components(manifest, path), path).run(install_signals=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--socket", type=Path, default=None)
    args = parser.parse_args()
    run_daemon(args.manifest, args.socket)


if __name__ == "__main__":
    main()
