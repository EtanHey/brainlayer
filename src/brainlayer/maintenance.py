"""Safety-gated recurring maintenance for the local BrainLayer database."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import functools
import json
import os
import re
import signal
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Callable, Mapping, Sequence

import apsw

from .backup_daily import (
    BACKUP_LOCAL_MAX_AGE_HOURS_ENV,
    DAILY_RETENTION,
    DEFAULT_STAGING_DIR,
    WEEKLY_RETENTION,
    BackupAlreadyRunningError,
    _backup_log_path,
    _recent_local_verified_backup,
    _recent_verified_backup_for_reuse,
    local_backup_date,
    local_backup_max_age_hours,
)
from .drain import BurnDrainResult, burn_drain_once
from .drive_credentials import _atomic_write
from .launchd_primitive import is_launchd_label_disabled, is_launchd_label_loaded
from .launchd_primitive import launchd_label as _launchd_label
from .maintenance_abort import EXIT_FAILED, MaintenanceAbort
from .maintenance_control import MAINTENANCE_RUN_ID_ENV
from .paths import get_db_path, mkdir_runtime_directory
from .pause import DEFAULT_PAUSE_SENTINEL_PATH, pause_applies_to_label, pause_sentinel_state
from .process_start import kernel_start_time
from .process_start import pid_is_alive as _pid_is_alive
from .process_start import pid_start_time as _pid_start_time
from .queue_io import (
    RECENT_WRITE_GRACE_SECONDS,
    QueueUnreadable,
    get_queue_dir,
    maintenance_queue_files,
    recent_queue_writes,
)
from .sqlite_uri import readonly_uri
from .wal_checkpoint import CheckpointGuardTimeout, checkpoint, get_wal_size
from .writer_policy import configure_writer_wal_policy

PAUSE_SENTINEL_PATH = DEFAULT_PAUSE_SENTINEL_PATH

MAINTENANCE_DATASET = "brainlayer-maintenance"
_REVIVERS = ("throughput-watchdog", "tier0-watchdog", "health-check")
DEFAULT_SERVICES = ("watch", "index", "drain")
REFEED_SERVICES = ("watch", "index")
EXPECTED_WRITER_PATTERNS = (
    "BrainBar",
    "brainlayer watch",
    "brainlayer enrich",
    "brainlayer index",
    "brainlayer.drain",
    "drain_daemon.py",
    "com.brainlayer.",
)
QUIESCE_EXIT_TIMEOUT_SECONDS = 45.0
_WATCHDOG_DISABLED_BEFORE = "_fleet_watchdog_disabled_before"
MAINTENANCE_LOCK_TIMEOUT_SECONDS = 4 * 60 * 60
# VACUUM is interrupted this long before its hold expires, so restore wins the calendar's cut.
HOLD_UNWIND_S = 30.0
POST_VACUUM_BUSY_S = 0.25
VACUUM_PROGRESS_OPS = 100_000  # SQLite VM steps between deadline polls during VACUUM.
# VACUUM's final copy-back into the main DB runs no VM steps, so the progress handler cannot stop
# it: a 20.7 GB copy (MBP, 2026-10-19) overran a 60 s cutoff and completed at 328 s, 15.9 s/GB.
# Default to about twice that; a VACUUM starts only when its estimate fits inside the hold.
VACUUM_SECONDS_PER_GB_ENV = "BRAINLAYER_VACUUM_SECONDS_PER_GB"
DEFAULT_VACUUM_SECONDS_PER_GB = 30.0
VACUUM_FREELIST_RATIO_ENV = "BRAINLAYER_VACUUM_FREELIST_RATIO"
DEFAULT_VACUUM_FREELIST_RATIO = 0.10
SEARCH_LATENCY_TARGET_MS = 50.0
# Ten times the target distinguishes sustained pathological delay from scheduler jitter.
SEARCH_LATENCY_FAILURE_MS = 500.0
SEARCH_LATENCY_SAMPLES = 5
# Exit codes (#1040). Only a deliberate, retryable deferral exits 75; anything else is a failure.
EXIT_DEFERRED = 75  # EX_TEMPFAIL: a safety gate or optional VACUUM step deferred; retry next window.
EXIT_VACUUM_FAILED = 76  # A genuine weekly full-pass failure (VACUUM, or restore after it).
EXIT_LOCK_TIMEOUT = 77  # Another maintenance job held the lock past MAINTENANCE_LOCK_TIMEOUT_SECONDS.
# Legacy reason allowlist, kept in parity with BrainLayerMaintenanceExit.deliberateDeferrals in
# BrainBar. Releases before #1040 also exited 75 for real failures, so readers of a record without an
# `outcome` field still classify by these whole reasons. Every EXIT_DEFERRED reason must match one.
DELIBERATE_DEFERRALS = (
    r"^outside quiet window: now=\S+ start_hour=\d+ duration_minutes=\d+$",
    r"^recent queue write activity: \d+ file\(s\) modified recently$",
    r"^queue depth growing: before=\d+ after=\d+$",
    r"^unexpected writer holds brainlayer db: pid=\d+ command=.+ fd=\S+$",
    r"^quiet window leaves no time for a bounded maintenance hold$",
    r"^freelist probe failed: [A-Za-z_][A-Za-z_0-9]*; VACUUM skipped$",
    r"^tonight's local verified snapshot unavailable; VACUUM skipped$",
    r"^fresh weekly backup (?:timed out|exited -?\d+|returned no receipt \(\d+ stderr bytes\)); VACUUM skipped$",
    r"^weekly backup failed \([A-Za-z_][A-Za-z_0-9]*\); VACUUM skipped$",
    r"^weekly local snapshot was not verified; VACUUM skipped$",
    r"^backup (?:custody unavailable|running during held calendar step|wait timed out); VACUUM skipped$",
    r"^backup (?:lock|receipt) unreadable \([A-Za-z_][A-Za-z_0-9]*\); VACUUM skipped$",
    r"^local snapshot changed before (?:quiesce|VACUUM); VACUUM skipped$",
    r"^no quiet-window time remains for fresh backup; VACUUM skipped$",
    r"^maintenance hold expires before VACUUM could unwind; VACUUM skipped$",
    r"^maintenance hold leaves too little time for VACUUM \(estimate \d+s, \d+s left\); VACUUM skipped$",
)


def _is_deliberate_deferral(reason: str) -> bool:
    return "failed to resume" not in reason.casefold() and any(
        re.fullmatch(pattern, reason, flags=re.IGNORECASE) for pattern in DELIBERATE_DEFERRALS
    )


@dataclass(frozen=True)
class LsofEntry:
    pid: int
    command: str
    fd: str
    path: str


@dataclass
class StaleQueueResult:
    scanned_files: int = 0
    candidate_files: int = 0
    quarantined_files: int = 0
    kept_files: int = 0
    invalid_files: int = 0
    dry_run: bool = False
    quarantine_dir: str | None = None


@dataclass
class MaintenanceResult:
    mode: str
    dry_run: bool
    stale_queue: StaleQueueResult = field(default_factory=StaleQueueResult)
    burn: BurnDrainResult | None = None
    checkpoint: tuple[int, int, int] | None = None
    db_before_bytes: int | None = None
    db_after_bytes: int | None = None
    queue_before_files: int | None = None
    queue_after_files: int | None = None
    data_dir_before_bytes: int | None = None
    data_dir_after_bytes: int | None = None
    search_latency_ms: float | None = None
    warnings: list[str] = field(default_factory=list)
    vacuum_before_bytes: int | None = None
    vacuum_after_bytes: int | None = None
    backup_status: str | None = None
    vacuum: str | None = None
    freelist_ratio: float | None = None
    actions: list[str] = field(default_factory=list)


@dataclass
class MaintenanceConfig:
    db_path: Path = field(default_factory=get_db_path)
    queue_dir: Path = field(default_factory=get_queue_dir)
    quarantine_root: Path = field(default_factory=lambda: Path.home() / ".brainlayer" / "quarantine" / "stale-queue")
    log_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "BRAINLAYER_MAINTENANCE_LOG_PATH",
                Path.home() / ".local" / "share" / "brainlayer" / "logs" / "maintenance.log",
            )
        )
    )
    repo_root: Path = field(default_factory=lambda: Path(os.environ.get("BRAINLAYER_REPO_ROOT", Path.cwd())))
    now_fn: Callable[[], dt.datetime] = field(default_factory=lambda: lambda: dt.datetime.now().astimezone())
    quiet_window_start_hour: int = field(
        default_factory=lambda: (
            int(os.environ.get("BRAINLAYER_JOB_WINDOW_HOUR", "4")) if os.environ.get("BRAINLAYER_CALENDAR_STEP") else 4
        )
    )
    quiet_window_duration_minutes: int = 120
    idle_sample_seconds: float = 5.0
    recent_write_grace_seconds: float = RECENT_WRITE_GRACE_SECONDS
    expected_writer_patterns: Sequence[str] = EXPECTED_WRITER_PATTERNS
    backup_staging_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("BRAINLAYER_BACKUP_STAGING_DIR", DEFAULT_STAGING_DIR))
    )
    backup_log_path: Path | None = None
    backup_wait_timeout_seconds: float = 2 * 60 * 60
    backup_wait_poll_seconds: float = 30
    backup_reuse_max_age_hours: float = field(default_factory=local_backup_max_age_hours)
    # Nightly persisted store-then-retrieve (doctor's round trip); its receipt is the verdict's
    # store canary, so health_check never writes to the database. None = skipped; run_maintenance's
    # default config (main(), which the maintenance calendar runs) sets doctor's round trip.
    store_roundtrip_fn: Callable[[Path], tuple[bool, float, str]] | None = None
    store_roundtrip_path: Path | None = None


def run_command(args: Sequence[str], *, check: bool = True, timeout=None) -> subprocess.CompletedProcess[str]:
    if timeout is None and args and args[0] == "launchctl":
        timeout = QUIESCE_EXIT_TIMEOUT_SECONDS
    return subprocess.run(list(args), text=True, capture_output=True, check=check, timeout=timeout)


def _write_log(path: Path, event: dict[str, Any]) -> None:
    mkdir_runtime_directory(path.parent)
    payload = {"ts": dt.datetime.now(dt.UTC).isoformat(), **event}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _emit_telemetry(event: dict[str, Any]) -> None:
    try:
        from .telemetry import emit

        emit(MAINTENANCE_DATASET, event)
    except Exception:
        return


def _minutes_since_midnight(now: dt.datetime) -> int:
    return now.hour * 60 + now.minute


def _check_quiet_window(config: MaintenanceConfig) -> None:
    now = config.now_fn()
    start = config.quiet_window_start_hour * 60
    end = (start + config.quiet_window_duration_minutes) % (24 * 60)
    current = _minutes_since_midnight(now)
    if start <= end:
        in_window = start <= current < end
    else:
        in_window = current >= start or current < end
    if not in_window:
        raise MaintenanceAbort(
            f"outside quiet window: now={now.isoformat()} start_hour={config.quiet_window_start_hour} "
            f"duration_minutes={config.quiet_window_duration_minutes}",
            code=EXIT_DEFERRED,
        )


def _queue_files(queue_dir: Path) -> list[Path]:
    try:
        return sorted(maintenance_queue_files(queue_dir))
    except QueueUnreadable as exc:
        raise MaintenanceAbort(str(exc)) from None


def _check_idle(config: MaintenanceConfig) -> None:
    files_before = _queue_files(config.queue_dir)
    if config.recent_write_grace_seconds > 0:
        now_ts = config.now_fn().timestamp()
        try:
            recent = list(recent_queue_writes(files_before, now_ts, config.recent_write_grace_seconds))
        except QueueUnreadable as exc:
            raise MaintenanceAbort(str(exc)) from None
        if recent:
            raise MaintenanceAbort(
                f"recent queue write activity: {len(recent)} file(s) modified recently", code=EXIT_DEFERRED
            )

    if config.idle_sample_seconds > 0:
        before = len(files_before)
        time.sleep(config.idle_sample_seconds)
        after = len(_queue_files(config.queue_dir))
        if after > before:
            raise MaintenanceAbort(f"queue depth growing: before={before} after={after}", code=EXIT_DEFERRED)


def _process_command_line(pid: int) -> str | None:
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            text=True,
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    command = result.stdout.strip()
    return command or None


def collect_lsof_entries(paths: Sequence[Path]) -> list[LsofEntry]:
    existing = [str(path) for path in paths if path.exists()]
    if not existing:
        return []
    try:
        result = subprocess.run(
            ["lsof", "-F", "pcfn", "--", *existing],
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise MaintenanceAbort("lsof not found; cannot prove database writer cleanliness") from exc
    if result.returncode not in {0, 1}:
        raise MaintenanceAbort(f"lsof failed: {result.stderr.strip()}")

    entries: list[LsofEntry] = []
    pid: int | None = None
    command = ""
    fd = ""
    ps_cache: dict[int, str | None] = {}
    for line in result.stdout.splitlines():
        if not line:
            continue
        kind, value = line[0], line[1:]
        if kind == "p":
            try:
                pid = int(value)
            except ValueError:
                pid = None
            command = ""
            fd = ""
        elif kind == "c":
            command = value
        elif kind == "f":
            fd = value
        elif kind == "n" and pid is not None:
            if pid not in ps_cache:
                ps_cache[pid] = _process_command_line(pid)
            full_command = ps_cache[pid] or command
            entries.append(LsofEntry(pid=pid, command=full_command, fd=fd, path=value))
    return entries


def _is_write_fd(fd: str) -> bool:
    return "w" in fd or "u" in fd


def _is_expected_writer(entry: LsofEntry, patterns: Sequence[str]) -> bool:
    haystack = f"{entry.command} {entry.path}"
    return any(pattern in haystack for pattern in patterns)


def _check_lsof_clean(config: MaintenanceConfig) -> None:
    paths = [config.db_path, Path(f"{config.db_path}-wal"), Path(f"{config.db_path}-shm")]
    entries = collect_lsof_entries(paths)
    unexpected = [
        entry
        for entry in entries
        if _is_write_fd(entry.fd) and not _is_expected_writer(entry, config.expected_writer_patterns)
    ]
    if unexpected:
        details = ", ".join(f"pid={entry.pid} command={entry.command!r} fd={entry.fd}" for entry in unexpected)
        raise MaintenanceAbort(f"unexpected writer holds BrainLayer DB: {details}", code=EXIT_DEFERRED)


def _read_queue_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"non-object queue event in {path.name}")
        events.append(value)
    return events


def _event_kind(event: dict[str, Any]) -> str:
    return str(event.get("kind") or "")


def _already_enriched(enrich_status: str | None, enriched_at: str | None) -> bool:
    return enrich_status == "success" or bool(enriched_at)


def _chunk_states(
    conn: apsw.Connection, chunk_ids: Sequence[str]
) -> dict[str, tuple[str | None, str | None, str | None]]:
    if not chunk_ids:
        return {}
    placeholders = ", ".join("?" for _ in chunk_ids)
    rows = conn.execute(
        f"SELECT id, content_hash, enrich_status, enriched_at FROM chunks WHERE id IN ({placeholders})",
        list(chunk_ids),
    )
    return {str(row[0]): (row[1], row[2], row[3]) for row in rows}


def _file_is_redundant_enrichment(conn: apsw.Connection, events: list[dict[str, Any]]) -> bool:
    if not events or any(_event_kind(event) != "enrichment_update" for event in events):
        return False
    chunk_ids = [str(event.get("chunk_id")) for event in events if event.get("chunk_id")]
    if len(chunk_ids) != len(events):
        return False
    states = _chunk_states(conn, chunk_ids)
    for event in events:
        if "entities" in event or str(event.get("provenance_class") or "").strip():
            return False
        chunk_id = str(event["chunk_id"])
        expected_hash = event.get("content_hash")
        if not expected_hash:
            return False
        state = states.get(chunk_id)
        if state is None:
            return False
        content_hash, enrich_status, enriched_at = state
        if content_hash != expected_hash or not _already_enriched(enrich_status, enriched_at):
            return False
    return True


def quarantine_stale_queue_files(
    *,
    db_path: Path,
    queue_dir: Path,
    quarantine_root: Path,
    dry_run: bool,
    now: dt.datetime | None = None,
) -> StaleQueueResult:
    result = StaleQueueResult(dry_run=dry_run)
    files = _queue_files(queue_dir)
    result.scanned_files = len(files)
    if not files:
        return result

    stamp = (now or dt.datetime.now(dt.UTC)).strftime("%Y%m%d-%H%M%S")
    quarantine_dir = quarantine_root / stamp
    result.quarantine_dir = str(quarantine_dir)
    conn = apsw.Connection(str(db_path), flags=apsw.SQLITE_OPEN_READONLY)
    try:
        for path in files:
            try:
                events = _read_queue_events(path)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                result.invalid_files += 1
                result.kept_files += 1
                continue
            if not _file_is_redundant_enrichment(conn, events):
                result.kept_files += 1
                continue
            result.candidate_files += 1
            if dry_run:
                continue
            mkdir_runtime_directory(quarantine_dir)
            target = quarantine_dir / path.name
            counter = 1
            while target.exists():
                target = quarantine_dir / f"{path.stem}.{counter}{path.suffix}"
                counter += 1
            path.replace(target)
            result.quarantined_files += 1
    finally:
        conn.close()
    return result


def _bootout_service(service: str) -> bool:
    result = run_command(
        ["launchctl", "bootout", f"gui/{os.getuid()}/{_launchd_label(service)}"],
        check=False,
    )
    return result.returncode == 0


def _service_is_loaded(service: str, *, timeout: float | None = None) -> bool:
    if os.environ.get("BRAINLAYER_SUPERVISOR_SOCKET"):
        from .maintenance_control import service_loaded

        if (loaded := service_loaded(service)) is not None:
            return loaded
    return _launchd_service_is_loaded(service, timeout=timeout)


def _launchd_service_is_loaded(service: str, *, timeout: float | None = None) -> bool:
    try:
        state = is_launchd_label_loaded(
            _launchd_label(service),
            command_runner=lambda args: run_command(args, check=False, timeout=timeout),
        )
    except Exception as exc:
        raise MaintenanceAbort(
            f"cannot determine whether launchd service {service} is loaded ({type(exc).__name__})",
            detail=f"state:{_launchd_label(service)}",
        ) from None
    if state is None:
        raise MaintenanceAbort(
            f"cannot determine whether launchd service {service} is loaded",
            detail=f"state:{_launchd_label(service)}",
        )
    return state


def _as_launchd_dir(path: Path) -> Path:
    if (path / "install.sh").exists() or (path / "brainlayer.env.example").exists():
        return path
    return path / "scripts" / "launchd"


def _launchd_dir_for_resume(repo_root: Path) -> Path:
    configured = os.environ.get("BRAINLAYER_LAUNCHD_DIR")
    if configured:
        return Path(configured)

    repo_launchd_dir = _as_launchd_dir(repo_root)
    if (repo_launchd_dir / "install.sh").exists():
        return repo_launchd_dir

    from .setup import get_launchd_dir

    return get_launchd_dir()


def _resume_service(repo_root: Path, service: str) -> None:
    if service in {"enrich", "enrichment"}:
        raise MaintenanceAbort(f"service {service} is retired; refusing to resume")
    if service in {"brainbar", "brainbar-daemon", "fleet-watchdog"}:
        # These already-installed jobs have no normal install.sh service option
        # (or own a different namespace). Restore their existing configuration.
        plist = Path.home() / "Library" / "LaunchAgents" / f"{_launchd_label(service)}.plist"
        run_command(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(plist)], check=True)
        return
    launchd_dir = _launchd_dir_for_resume(repo_root)
    run_command([str(launchd_dir / "install.sh"), service], check=True)


def _wait_for_service_exit(service: str) -> None:
    deadline = monotonic() + QUIESCE_EXIT_TIMEOUT_SECONDS
    while _service_is_loaded(service, timeout=max(0.001, deadline - monotonic())):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise MaintenanceAbort(
                f"failed to quiesce launchd service {service}; it remains loaded",
                detail=f"loaded:{_launchd_label(service)}",
            )
        sleep(min(0.1, remaining))


def _watchdog_hold_path() -> Path:
    return PAUSE_SENTINEL_PATH.with_name("fleet-watchdog-hold.json").expanduser()


@contextmanager
def _watchdog_hold_lock(path: Path, *, wait=False):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise MaintenanceAbort(
                "watchdog hold busy", detail=f"hold-active:{_launchd_label('fleet-watchdog')}"
            ) from None
        yield
    finally:
        os.close(fd)


def _hold_owner_identity() -> dict[str, Any]:
    """Who holds the watchdog. 1.6.49 reads the first two; the kernel's start knows no zone or language."""
    pid = os.getpid()
    start = _pid_start_time(pid)
    if not start:
        raise MaintenanceAbort("watchdog owner unknown", detail=f"hold-state:{_launchd_label('fleet-watchdog')}")
    identity = {"pid": pid, "pid_start_time": start}
    if kernel_start := kernel_start_time(pid):
        identity["pid_kernel_start"] = kernel_start
    return identity


def _watchdog_hold_owner_alive(path: Path) -> bool | None:
    try:
        record = json.loads(path.read_text())
        kernel_start = record.get("pid_kernel_start")
        pid, start = record["pid"], kernel_start or record["pid_start_time"]
        if path.is_symlink() or type(pid) is not int or pid <= 0 or not isinstance(start, str) or not start:
            raise ValueError
        if not _pid_is_alive(pid):
            return False
        current = kernel_start_time(pid) if kernel_start else _pid_start_time(pid)
        if not current:
            raise ValueError
        return current == start
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        raise MaintenanceAbort(
            "watchdog hold state unknown", detail=f"hold-state:{_launchd_label('fleet-watchdog')}"
        ) from None


def _watchdog_recovery_paused(path: Path) -> bool:
    payload, active, _ = pause_sentinel_state(path.with_name("pause.sentinel"), dt.datetime.now(dt.UTC))
    return bool(active and pause_applies_to_label(payload, _launchd_label("fleet-watchdog"))) or (
        "fleet-watchdog" in _maintenance_keep_down_services()
    )


def _removed_job(plist, on_removed):
    # Only a confirmed missing file after a failed start retires a job.
    # Permission errors and dangling symlinks still need operator attention.
    try:
        plist.lstat()
    except FileNotFoundError:
        message = f"maintenance skipped removed job {plist.stem} (plist missing)"
        if on_removed:
            on_removed(message)
        else:
            print(message, file=sys.stderr)
        return True
    return False


def _recover_watchdog_hold(path: Path, command_runner=None, alert_path: Path | None = None, on_removed=None) -> bool:
    owner_alive = _watchdog_hold_owner_alive(path)
    if owner_alive is None:
        return False
    if owner_alive:
        raise MaintenanceAbort("watchdog hold owner alive", detail=f"hold-active:{_launchd_label('fleet-watchdog')}")
    from .scrub_at_rest import LIVE_SERVICES

    record = json.loads(path.read_text())
    jobs = record.get("jobs", [])
    allowed = set(LIVE_SERVICES) - {"fleet-watchdog", "enrichment"}
    if (
        not isinstance(jobs, list)
        or any(name not in allowed for name in jobs)
        or type(record.get("operator_disabled", False)) is not bool
    ):
        raise MaintenanceAbort("unknown jobs in watchdog hold")
    runner = command_runner or (lambda args: run_command(args, check=False))
    target = f"gui/{os.getuid()}"
    # A crash inside bootout can leave one request in flight. As in
    # _went_down, give launchd its exit window before trusting "loaded".
    stopping = record.get("stopping")
    if stopping is not None:
        if stopping not in jobs and stopping != "fleet-watchdog":
            raise MaintenanceAbort("unknown stop in watchdog hold")
        deadline = monotonic() + QUIESCE_EXIT_TIMEOUT_SECONDS
        while is_launchd_label_loaded(_launchd_label(stopping), command_runner=runner) is True:
            if monotonic() >= deadline:
                break
            sleep(0.1)
    payload, active, _ = pause_sentinel_state(path.with_name("pause.sentinel"), strict=True)
    keep_down = _maintenance_keep_down_services() | set(record.get("keep_down", []))
    # Replay only jobs observed loaded before their stop. A prior attempt
    # may already have restored some of them, or died after journaling.
    failed = []
    removed = False
    for service in reversed(jobs):
        label = _launchd_label(service)
        try:
            if service in keep_down or (active and pause_applies_to_label(payload, label)):
                continue
            loaded = is_launchd_label_loaded(label, command_runner=runner)
            if loaded is True:
                continue
            disabled = is_launchd_label_disabled(label, command_runner=runner)
            if disabled is True:
                continue
            if loaded is False and disabled is False:
                plist = Path.home() / "Library/LaunchAgents" / f"{label}.plist"
                runner(["launchctl", "bootstrap", target, str(plist)])
                after = is_launchd_label_loaded(label, command_runner=runner)
                if after is True:
                    continue
                if after is False and _removed_job(plist, on_removed):
                    removed = True
                    continue
        except Exception:
            pass
        failed.append(label)
    if failed or removed:
        record["jobs"] = [name for name in jobs if _launchd_label(name) in failed]
        _write_hold(path, record | {"stopping": None})
    if not record.get("operator_disabled"):
        _recover_fleet_service(path, runner, target, alert_path, on_removed)
    if failed:
        raise MaintenanceAbort("could not restore " + ", ".join(failed))
    path.unlink()
    return True


def _recover_fleet_service(path, runner, target, alert_path, on_removed):
    if _watchdog_recovery_paused(path):
        raise MaintenanceAbort("watchdog recovery paused", detail=f"hold-state:{_launchd_label('fleet-watchdog')}")
    label = _launchd_label("fleet-watchdog")
    plist = Path.home() / "Library/LaunchAgents" / f"{label}.plist"
    for args in (["launchctl", "enable", f"{target}/{label}"], ["launchctl", "bootstrap", target, str(plist)]):
        result = runner(args)
        if getattr(result, "returncode", None) != 0:
            if args[1] == "bootstrap":
                loaded = is_launchd_label_loaded(label, command_runner=runner)
                if loaded is True:
                    continue  # An interrupted prior recovery may have already restored it.
                if loaded is False and _removed_job(plist, on_removed):
                    return
            raise MaintenanceAbort("watchdog recovery failed", detail=f"hold-state:{label}")
    from .job_alerts import report

    report(
        "fleet-watchdog-hold", "BrainLayer recovered a stale fleet-watchdog hold; supervisor restored", path=alert_path
    )


def recover_fleet_watchdog_hold(
    *, path: Path | None = None, command_runner=None, alert_path: Path | None = None, on_removed=None
) -> bool:
    """Recover only a dead/reused owner's hold; a live or unknown owner refuses."""
    path = path or _watchdog_hold_path()
    if not path.exists():
        return False
    with _watchdog_hold_lock(path):
        return _recover_watchdog_hold(path, command_runner, alert_path, on_removed)


@contextmanager
def sigterm_cleanup():
    """Unwind CLI work on SIGTERM, allowing its finally to restore services."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def terminate(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(143)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _went_down(service: str) -> bool:
    """After a stop without a clear answer: is the job gone?"""
    try:
        _wait_for_service_exit(service)  # launchd may have the request and still be ending the job.
    except MaintenanceAbort as state:
        return state.detail != f"loaded:{_launchd_label(service)}"  # Unknown counts as gone: start it again.
    return True


def _stop_launchd_service(service: str, booted_out: dict[str, Any], *, ran_before: bool = False) -> None:
    failed = None
    try:
        booted_out[service] = bool(_bootout_service(service))
    except Exception as exc:
        booted_out[service], failed = False, type(exc).__name__
    if ran_before and not booted_out[service]:
        booted_out[service] = _went_down(service)  # Every answer but a clear success is unclear.
    if failed:
        raise MaintenanceAbort(
            f"failed to quiesce launchd service {service} ({failed})",
            detail=f"bootout:{_launchd_label(service)}",
        )
    if not booted_out[service] and _service_is_loaded(service):
        raise MaintenanceAbort(
            f"failed to quiesce launchd service {service}; it remains loaded",
            detail=f"bootout:{_launchd_label(service)}",
        )
    _wait_for_service_exit(service)


def _quiesce_services(services: Sequence[str], booted_out: dict[str, Any], now_fn=None, window=None) -> None:
    if not services:
        return
    if os.environ.get("BRAINLAYER_SUPERVISOR_SOCKET"):
        # All configured components pause, including in burn/FTS modes: ticks can revive writers.
        from .maintenance_control import DEFAULT_WINDOW, HoldWindowClosed, MaintenanceHold, service_owner

        # Before anything stops: a name without an owner is refused here.
        in_launchd = {_launchd_label(service): service for service in services if service_owner(service) == "launchd"}
        # Window-bound with a clock.
        hold = MaintenanceHold(now_fn=now_fn, window=window or DEFAULT_WINDOW, jobs=in_launchd)
        booted_out["_supervisor_hold"] = hold
        try:
            hold.__enter__()
        except HoldWindowClosed as exc:
            raise MaintenanceAbort(str(exc), code=EXIT_DEFERRED) from None
        # The supervisor does not own BrainBar's jobs, and now nothing is left that could revive them.
        # The hold's journal says which of them it stopped, and the hold starts exactly those again.
        for label in hold.jobs:
            hold.note_stop(label)
            _stop_launchd_service(in_launchd[label], booted_out)
        return
    path = _watchdog_hold_path()
    with _watchdog_hold_lock(path):
        _recover_watchdog_hold(path)
        disabled = is_launchd_label_disabled(
            _launchd_label("fleet-watchdog"), command_runner=lambda args: run_command(args, check=False)
        )
        if disabled is None:
            raise MaintenanceAbort(
                "watchdog disabled state unknown", detail=f"state:{_launchd_label('fleet-watchdog')}"
            )
        _write_hold(
            path,
            dict(
                **_hold_owner_identity(),
                started_at=dt.datetime.now(dt.UTC).isoformat(),
                operator_disabled=disabled,
                jobs=[],
                keep_down=sorted(_maintenance_keep_down_services().intersection((*services, *_REVIVERS))),
            ),
        )
        booted_out[_WATCHDOG_DISABLED_BEFORE] = disabled
        if not disabled:
            try:
                run_command(
                    ["launchctl", "disable", f"gui/{os.getuid()}/{_launchd_label('fleet-watchdog')}"], check=True
                )
            except Exception:
                raise MaintenanceAbort(
                    "watchdog hold failed", detail=f"disable:{_launchd_label('fleet-watchdog')}"
                ) from None
    # Stop the healers first, including a health tick already past its marker check.
    for service in dict.fromkeys(("fleet-watchdog", *_REVIVERS, *services)):
        ran_before = _service_is_loaded(service, timeout=QUIESCE_EXIT_TIMEOUT_SECONDS)
        if service in _REVIVERS and not ran_before:
            continue
        if ran_before and service not in {"enrichment", "enrich"}:
            with _watchdog_hold_lock(path, wait=True):
                record = json.loads(path.read_text())
                record["stopping"] = service
                if service != "fleet-watchdog":
                    record["jobs"].append(service)
                _write_hold(path, record)
            booted_out[service] = True  # SIGTERM inside the call must also unwind this stop.
        _stop_launchd_service(service, booted_out, ran_before=ran_before)
        # A fresh tick sees the hold and can recover a dead owner. Scrub
        # explicitly requires health-check itself to remain stopped.
        if service == "health-check" and service not in services:
            if service in _maintenance_keep_down_services() or _service_is_deliberately_paused(service):
                continue
            plist = Path.home() / "Library/LaunchAgents" / f"{_launchd_label(service)}.plist"
            run_command(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(plist)], check=False)
            if not _service_is_loaded(service):
                raise MaintenanceAbort("could not restart health-check before stopping writers")
            booted_out[service] = False
        if service == "fleet-watchdog" and not disabled:
            booted_out[service] = True  # An owned hold must restore even an already-absent supervisor.
    with _watchdog_hold_lock(path, wait=True):
        _write_hold(path, json.loads(path.read_text()) | {"stopping": None})


def _write_hold(path, record):
    _atomic_write(path, record)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _clean_git_env() -> dict[str, str]:
    """Ignore caller Git routing so ``-C repo_root`` remains authoritative."""
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def _git_head_sha(repo_root: Path) -> str | None:
    """SHA of the code actually on disk — the code an editable install will import."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            env=_clean_git_env(),
            timeout=30,
            check=True,
        )
    except Exception:
        return None
    return out.stdout.strip() or None


def _git_toplevel(repo_root: Path) -> Path | None:
    """Return the checkout root only when Git can classify ``repo_root``."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            env=_clean_git_env(),
            timeout=30,
            check=True,
        )
    except Exception:
        return None
    value = out.stdout.strip()
    return Path(value).resolve() if value else None


def _git_merged_head_sha(repo_root: Path) -> str | None:
    """SHA of the merged code. Best-effort fetch; falls back to the cached ref."""
    try:
        subprocess.run(
            ["git", "-C", str(repo_root), "fetch", "--quiet", "origin", "main"],
            capture_output=True,
            text=True,
            env=_clean_git_env(),
            timeout=60,
            check=False,
        )
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "origin/main"],
            capture_output=True,
            text=True,
            env=_clean_git_env(),
            timeout=30,
            check=True,
        )
    except Exception:
        return None
    return out.stdout.strip() or None


def _assert_running_merged_code(repo_root: Path, *, strict: bool = False) -> None:
    """Refuse to run code that is not the merged code.

    A source-installed nightly job resolves imports to the working tree. On 2026-08-05
    that tree was 8 commits behind origin/main and would have run stale code. A packaged
    install is different: it has no BrainLayer checkout, and Git must not walk upward
    from site-packages into an unrelated ancestor repository such as Homebrew's tap.

    Source checkouts either match merged code or abort loudly. Installed artifacts skip
    only this checkout-specific comparison; their integrity is covered at build/release.
    """
    if os.environ.get("PYTEST_CURRENT_TEST"):
        # Under pytest the working tree is legitimately a feature branch, which is not
        # staleness. Production behaviour is unchanged; the freshness contract itself is
        # covered by tests/test_maintenance_code_freshness.py, which calls the guard
        # directly with injected SHAs.
        return
    if os.environ.get("BRAINLAYER_MAINTENANCE_ALLOW_STALE") == "1":
        print("maintenance: BRAINLAYER_MAINTENANCE_ALLOW_STALE=1 -- skipping freshness check", file=sys.stderr)
        return

    git_toplevel = _git_toplevel(repo_root)
    if git_toplevel != repo_root.resolve():
        print(
            "maintenance: installed artifact is not an editable BrainLayer checkout; "
            "skipping working-tree freshness check",
            file=sys.stderr,
        )
        return

    head = _git_head_sha(repo_root)
    merged = _git_merged_head_sha(repo_root)

    if merged is None:
        # Cannot prove freshness. Never treat "unverifiable" as "fresh".
        if strict:
            raise MaintenanceAbort(
                "maintenance aborted: cannot verify the working tree matches merged code "
                f"(HEAD={head or 'unknown'}, origin/main unavailable). "
                "Set BRAINLAYER_MAINTENANCE_ALLOW_STALE=1 to override deliberately."
            )
        print(
            f"maintenance: WARNING cannot reach origin/main to verify freshness (HEAD={head or 'unknown'})",
            file=sys.stderr,
        )
        return

    if head != merged:
        raise MaintenanceAbort(
            f"maintenance aborted: refusing to run STALE code. "
            f"working tree HEAD={head or 'unknown'} but merged origin/main={merged}. "
            "The nightly job imports the working tree (editable install), so merging is "
            "not deploying -- run `git pull` in the repo, or set "
            "BRAINLAYER_MAINTENANCE_ALLOW_STALE=1 to override deliberately."
        )


def _service_is_deliberately_paused(service: str) -> bool:
    """True when a pause sentinel names this service's launchd label.

    Maintenance must never resume a service someone deliberately stopped. Before this
    check, teardown re-installed every entry in DEFAULT_SERVICES unconditionally, so a
    human STOP was byte-identical to a maintenance pause -- which re-created the
    enrichment plist four times and cost 5,137 rows on 2026-08-04.
    """
    from datetime import UTC, datetime

    payload, active, _stale = pause_sentinel_state(PAUSE_SENTINEL_PATH, datetime.now(UTC))
    if not active:
        return False
    return pause_applies_to_label(payload, _launchd_label(service))


def _maintenance_keep_down_services() -> set[str]:
    """Services launchd reads from ``~/.config/brainlayer/brainlayer.env`` and leaves down."""
    prefix = "com.brainlayer."
    entries = os.environ.get("BRAINLAYER_MAINTENANCE_KEEP_DOWN", "").split(",")
    return {entry.removeprefix(prefix) for raw_entry in entries if (entry := raw_entry.strip())}


def _resume_services(
    repo_root: Path,
    services: Sequence[str],
    loaded_before: Mapping[str, Any] | None = None,
) -> list[tuple[str, Exception]]:
    failures: list[tuple[str, Exception]] = []
    if loaded_before is not None and (hold := loaded_before.get("_supervisor_hold")):
        try:
            hold.close()  # Also starts the launchd jobs that it stopped.
        except Exception as exc:
            failures.append(("supervisor", exc))
        return failures
    keep_down = _maintenance_keep_down_services()
    held = loaded_before is not None and _WATCHDOG_DISABLED_BEFORE in loaded_before
    if held:
        services = tuple(service for service in services if service not in _REVIVERS and service != "fleet-watchdog")
        services += tuple(service for service in reversed(_REVIVERS) if loaded_before.get(service))
    for service in services:
        if service in {"enrich", "enrichment"}:
            print(f"service {service} is retired; leaving it down", file=sys.stderr)
            continue
        if loaded_before is not None and not loaded_before.get(service, False):
            print(f"maintenance did not boot out service {service}; leaving it down", file=sys.stderr)
            continue
        if service in keep_down:
            print(
                f"service {service} is listed in BRAINLAYER_MAINTENANCE_KEEP_DOWN; leaving it down",
                file=sys.stderr,
            )
            continue
        if _service_is_deliberately_paused(service):
            print(f"skipping resume of {service}: pause sentinel is active", file=sys.stderr)
            continue
        try:
            _resume_service(repo_root, service)
        except Exception as exc:
            failures.append((service, exc))
    if held:
        path = _watchdog_hold_path()
        try:
            with _watchdog_hold_lock(path, wait=True):
                record = json.loads(path.read_text())
                # Keep only unresolved jobs if a later recovery is needed.
                paused = not record["operator_disabled"] and _watchdog_recovery_paused(path)
                if failures or paused:
                    failed = {name for name, _ in failures}
                    record["jobs"] = [name for name in record["jobs"] if name in failed]
                    _write_hold(path, record | {"stopping": None})
                if paused:
                    return failures  # Preserve the marker until the pause expires.
                if not record["operator_disabled"]:
                    run_command(
                        ["launchctl", "enable", f"gui/{os.getuid()}/{_launchd_label('fleet-watchdog')}"], check=True
                    )
                    if loaded_before.get("fleet-watchdog"):
                        _resume_service(repo_root, "fleet-watchdog")
                if not failures:
                    path.unlink()
        except Exception as exc:
            failures.append(("fleet-watchdog", exc))
    return failures


def _resume_failure_detail(service: str, failure: Exception) -> str:
    try:
        from .pipeline.secret_scrub import scrub_secrets

        def clean(value):
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            result = scrub_secrets(str(value))
            text = result.text
            for token in result.quarantine:
                text = text.replace(token.value, "[REDACTED:high-entropy]")
            return text

        # Scrub complete values before truncation, including exception/command text.
        parts = [clean(f"{service}: {failure}")[:400]]
        for channel in ("stdout", "stderr"):
            value = getattr(failure, channel, None)
            if value:
                parts.append(f"{channel} tail: {clean(value).strip()[-768:]}")
        return "; ".join(parts)
    except Exception:
        return "output withheld: scrub failed"


def _format_resume_failures(failures: Sequence[tuple[str, Exception]]) -> str:
    count = len(failures)
    noun = "service" if count == 1 else "services"
    reason = f"failed to resume {count} launchd {noun}: "
    included = 0
    reserve = len(f"; +{count} more")
    for service, failure in failures:
        entry = _resume_failure_detail(service, failure)
        separator = "; " if included else ""
        if len(reason) + len(separator) + len(entry) > 4096 - reserve:
            break
        reason += separator + entry
        included += 1
    if included < count:
        reason += f"; +{count - included} more"
    return reason


def _checkpoint_full(db_path: Path) -> tuple[int, int, int]:
    return checkpoint(str(db_path), "FULL")


def _reclaim_vacuum_wal(
    config: MaintenanceConfig, *, deadline: float | None, phase: str
) -> tuple[int, int, int] | None:
    """Try once before releasing custody, preserving the VACUUM outcome.

    The restore reserve is only checked before starting: ``remaining`` bounds SQLite lock waiting,
    not the checkpoint's WAL-copy I/O once it runs. The replaced FULL checkpoint had the same limit.
    """
    from .maintenance_control import hold_clock

    started = time.monotonic()
    event = dict(phase=phase, mode="TRUNCATE", wal_before_bytes=get_wal_size(str(config.db_path)))
    result = None
    busy = None
    reason = ""
    try:
        remaining = POST_VACUUM_BUSY_S if deadline is None else deadline - HOLD_UNWIND_S - hold_clock()
        if remaining <= 0:
            reason = "hold-unwind-reserve"
        else:
            result = checkpoint(
                str(config.db_path),
                "TRUNCATE",
                guard_timeout_seconds=0,
                busy_timeout_seconds=min(POST_VACUUM_BUSY_S, remaining),
            )
            busy = result[0]
            if busy:
                reason = "reader-or-writer-busy"
    except CheckpointGuardTimeout:
        reason = "checkpoint-guard-busy"
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
    event.update(
        wal_after_bytes=get_wal_size(str(config.db_path)),
        duration_ms=(time.monotonic() - started) * 1000,
        busy=busy,
        deferred=bool(reason),
        reason=reason,
        checkpoint=result,
    )
    try:
        _write_log(config.log_path, event)
    except Exception as exc:
        # A failed cleanup receipt must not replace the VACUUM failure or delay restoration.
        print(f"maintenance WAL reclaim: {json.dumps(event)}; log failed: {exc}", file=sys.stderr)
    return result


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += _file_size(child)
    return total


def _verify_search_latency(db_path: Path, *, threshold_ms: float = SEARCH_LATENCY_FAILURE_MS) -> float | None:
    """Measure warm query latency; connection setup and one cold query are excluded."""
    if not db_path.exists():
        return None
    conn = sqlite3.connect(readonly_uri(db_path), uri=True, timeout=1)
    try:
        has_fts = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts' LIMIT 1"
        ).fetchone()
        query, params = (
            ("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? LIMIT 1", ("brainlayer",))
            if has_fts
            else ("SELECT id FROM chunks LIMIT 1", ())
        )
        conn.execute(query, params).fetchall()
        samples = []
        for _ in range(SEARCH_LATENCY_SAMPLES):
            started = time.perf_counter()
            conn.execute(query, params).fetchall()
            samples.append((time.perf_counter() - started) * 1000)
    finally:
        conn.close()
    latency_ms = statistics.median(samples)
    if latency_ms > threshold_ms:
        raise MaintenanceAbort(
            f"post-maintenance search latency pathological: {latency_ms:.1f}ms > {threshold_ms:.1f}ms",
            code=EXIT_FAILED,
        )
    return latency_ms


def _vacuum_seconds_per_gb() -> float:
    from .maintenance_control import _seconds

    return _seconds(VACUUM_SECONDS_PER_GB_ENV, DEFAULT_VACUUM_SECONDS_PER_GB)


def _vacuum_freelist_ratio() -> float:
    value = float(os.environ.get(VACUUM_FREELIST_RATIO_ENV, DEFAULT_VACUUM_FREELIST_RATIO))
    if not 0 <= value <= 1:
        raise ValueError(f"{VACUUM_FREELIST_RATIO_ENV} must be between 0 and 1")
    return value


def _freelist_ratio(db_path: Path) -> float:
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
    try:
        free = conn.execute("PRAGMA freelist_count").fetchone()[0]
        pages = conn.execute("PRAGMA page_count").fetchone()[0]
        return free / pages if pages else 0.0
    finally:
        conn.close()


def _vacuum(db_path: Path, *, deadline: float | None = None) -> tuple[int, int]:
    """Run VACUUM, abandoning it ``HOLD_UNWIND_S`` before the hold's deadline (hold clock).

    Only VACUUM unwinds itself: during its rebuild a progress handler makes SQLite abort with
    SQLITE_INTERRUPT and roll the statement back. Its final copy-back cannot be interrupted, so
    VACUUM starts only when its size-based estimate fits; an overrun there is ended by the calendar
    cut (SQLite discards the uncommitted WAL frames). The checkpoints around VACUUM rely on the cut
    and the supervisor watchdog too.
    """
    from . import maintenance_control

    cutoff = None
    if deadline is not None:
        cutoff, now = deadline - HOLD_UNWIND_S, maintenance_control.hold_clock()
        if now >= cutoff:
            raise MaintenanceAbort(
                "maintenance hold expires before VACUUM could unwind; VACUUM skipped", code=EXIT_DEFERRED
            )
        estimate = db_path.stat().st_size / 1e9 * _vacuum_seconds_per_gb()
        if now + estimate > cutoff:
            raise MaintenanceAbort(
                f"maintenance hold leaves too little time for VACUUM (estimate {estimate:.0f}s, "
                f"{cutoff - now:.0f}s left); VACUUM skipped",
                code=EXIT_DEFERRED,
            )
    before = db_path.stat().st_size
    conn = sqlite3.connect(db_path)
    try:
        configure_writer_wal_policy(conn)
        if cutoff is not None:
            # Polled on the VACUUM's own thread: no timer race, and an expiry before the statement
            # starts still interrupts it (sqlite3_interrupt with no running statement is a no-op).
            conn.set_progress_handler(lambda: maintenance_control.hold_clock() >= cutoff, VACUUM_PROGRESS_OPS)
        try:
            conn.execute("VACUUM")
        except sqlite3.OperationalError as exc:
            if cutoff is not None and getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise MaintenanceAbort("maintenance hold expired during VACUUM; VACUUM rolled back", code=76) from exc
            raise
    finally:
        conn.close()
    return before, db_path.stat().st_size


def _run_burn_until_empty(config: MaintenanceConfig, *, max_batches: int = 1000) -> BurnDrainResult:
    total = BurnDrainResult()
    for _ in range(max_batches):
        batch = burn_drain_once(
            db_path=config.db_path, queue_dir=config.queue_dir, batch_size=5000, log_path=config.log_path
        )
        total.scanned_files += batch.scanned_files
        total.applied_events += batch.applied_events
        total.skipped_verified_stale += batch.skipped_verified_stale
        total.files_deleted += batch.files_deleted
        # The same damaged pairs can lead every batch. Keep the failure visible once.
        total.unreadable_holds = max(total.unreadable_holds, batch.unreadable_holds)
        other_failures = batch.failed_files - batch.unreadable_holds
        total.failed_files = total.unreadable_holds + max(0, other_failures)
        total.checkpoints += batch.checkpoints
        if other_failures or batch.files_deleted == 0:
            break
    return total


def _run_gates(config: MaintenanceConfig) -> None:
    _check_quiet_window(config)
    _check_idle(config)
    _check_lsof_clean(config)


@contextmanager
def _maintenance_lock(db_path: Path):
    """Serialize scheduled maintenance and FTS repair on the same database."""
    lock_path = db_path.parent / ".maintenance.lock"
    mkdir_runtime_directory(lock_path.parent)
    deadline = time.monotonic() + MAINTENANCE_LOCK_TIMEOUT_SECONDS
    with lock_path.open("a+b") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise MaintenanceAbort("maintenance lock timed out", code=77) from None
                print("maintenance: waiting for another maintenance job", file=sys.stderr, flush=True)
                time.sleep(min(30, remaining))
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _serialize_maintenance(func: Callable[..., MaintenanceResult]) -> Callable[..., MaintenanceResult]:
    @functools.wraps(func)
    def wrapped(mode: str, *, config: MaintenanceConfig | None = None, dry_run: bool = False) -> MaintenanceResult:
        # No config = the scheduled run (main(), which the maintenance calendar runs): it records
        # the nightly store round trip. A caller that passes a config opts in or out explicitly.
        # Build the default, then layer the probe on, so MaintenanceConfig stays zero-arg here.
        resolved = config if config is not None else replace(MaintenanceConfig(), store_roundtrip_fn=_doctor_roundtrip)
        if dry_run:
            return func(mode, config=resolved, dry_run=True)
        with _maintenance_lock(resolved.db_path):
            return func(mode, config=resolved, dry_run=False)

    return wrapped


@sigterm_cleanup()
def run_coordinated_fts_repair(db_path: Path, *, repo_root: Path | None = None) -> dict[str, int]:
    """Repair the configured DB only after resident writers have been quiesced."""
    with _maintenance_lock(db_path):
        return _run_coordinated_fts_repair_unlocked(db_path, repo_root=repo_root)


def _run_coordinated_fts_repair_unlocked(db_path: Path, *, repo_root: Path | None = None) -> dict[str, int]:
    from .runtime_store import WriterRuntimeStore

    services = DEFAULT_SERVICES
    loaded_before = {service: _service_is_loaded(service) for service in services}
    booted_out: dict[str, Any] = {}
    body_error: BaseException | None = None
    try:
        _quiesce_services(services, booted_out)
        with WriterRuntimeStore(db_path) as store:
            result = store.repair_fts(rebuild_trigram=True)
    except BaseException as exc:
        body_error = exc
        raise
    finally:
        root = repo_root or Path(os.environ.get("BRAINLAYER_REPO_ROOT", Path.cwd()))
        resume_failures = _resume_services(root, services, booted_out)
        if resume_failures and body_error is not None:
            body_error.add_note(_format_resume_failures(resume_failures))
    if resume_failures:
        raise MaintenanceAbort(_format_resume_failures(resume_failures))
    return result


def _backup_lock_is_held(staging_dir: Path) -> bool:
    lock_path = staging_dir / ".backup.lock"
    if not lock_path.exists():
        return False
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(lock, fcntl.LOCK_UN)
    return False


def _recent_verified_backup(config: MaintenanceConfig) -> dict[str, Any] | None:
    """Keep the offsite-verified receipt contract used by live at-rest scrubbing."""
    log_path = config.backup_log_path or _backup_log_path(None, db_path=config.db_path)
    return _recent_verified_backup_for_reuse(
        log_path,
        config.db_path,
        now=config.now_fn(),
        max_age_hours=config.backup_reuse_max_age_hours,
    )


def _recent_weekly_verified_backup(config: MaintenanceConfig) -> dict[str, Any] | None:
    """Weekly VACUUM requires tonight's intact local snapshot, before offsite upload."""
    log_path = config.backup_log_path or _backup_log_path(None, db_path=config.db_path)
    return _recent_local_verified_backup(
        log_path,
        config.db_path,
        now=config.now_fn(),
        max_age_hours=config.backup_reuse_max_age_hours,
    )


def _remaining_quiet_window_seconds(config: MaintenanceConfig) -> int:
    now = config.now_fn()
    start = now.replace(hour=config.quiet_window_start_hour, minute=0, second=0, microsecond=0)
    if now < start:
        start -= dt.timedelta(days=1)
    end = start + dt.timedelta(minutes=config.quiet_window_duration_minutes)
    return max(0, int((end - now).total_seconds()))


def _run_bounded_weekly_backup(config: MaintenanceConfig, timeout_seconds: int) -> dict[str, Any]:
    """Use the daily process-group supervisor with a deadline inside the quiet window."""
    if WEEKLY_RETENTION != DAILY_RETENTION:
        raise MaintenanceAbort("weekly retention differs from supervised daily backup; VACUUM skipped", code=76)
    env = os.environ.copy()
    env.update(
        {
            "BRAINLAYER_BACKUP_PHASE": "snapshot",
            "BRAINLAYER_DB": str(config.db_path),
            "BRAINLAYER_BACKUP_STAGING_DIR": str(config.backup_staging_dir),
            "BRAINLAYER_BACKUP_LOG_PATH": str(config.backup_log_path or _backup_log_path(None, db_path=config.db_path)),
            "BRAINLAYER_BACKUP_TIMEOUT_SECONDS": str(timeout_seconds),
            BACKUP_LOCAL_MAX_AGE_HOURS_ENV: str(config.backup_reuse_max_age_hours),
        }
    )
    env.pop("BRAINLAYER_BACKUP_SUPERVISED_CHILD", None)
    lease = env.get("BRAINLAYER_MAINTENANCE_FD")
    inherited = tuple(int(env[n]) for n in ("BRAINLAYER_MAINTENANCE_FD", "BRAINLAYER_CALENDAR_GUARD_FD") if n in env)
    process = subprocess.Popen(
        [sys.executable, "-m", "brainlayer.backup_daily"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=lease is None,
        pass_fds=inherited,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds + (30 if inherited else 10))
    except subprocess.TimeoutExpired as exc:
        try:
            if lease is None:
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()  # Never kill our own group; calendar reaps its remaining descendants.
        except ProcessLookupError:
            pass
        process.communicate()
        raise MaintenanceAbort("fresh weekly backup timed out; VACUUM skipped", code=EXIT_DEFERRED) from exc
    if process.returncode != 0:
        if _backup_lock_is_held(config.backup_staging_dir):
            raise BackupAlreadyRunningError("backup lock acquired during fresh weekly backup")
        raise MaintenanceAbort(f"fresh weekly backup exited {process.returncode}; VACUUM skipped", code=EXIT_DEFERRED)
    for line in reversed(stdout.splitlines()):
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict) and "verified" in result:
            return result
    raise MaintenanceAbort(
        f"fresh weekly backup returned no receipt ({len(stderr)} stderr bytes); VACUUM skipped", code=EXIT_DEFERRED
    )


@contextmanager
def _pin_weekly_backup(config: MaintenanceConfig, backup: dict[str, Any] | None):
    """Hold the shared archive lock through quiesce/VACUUM; retain tonight's pin afterward."""
    if backup is None:
        yield
        return
    mkdir_runtime_directory(config.backup_staging_dir)
    fd = os.open(config.backup_staging_dir / ".backup.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise MaintenanceAbort("backup custody unavailable; VACUUM skipped", code=EXIT_DEFERRED) from exc
        latest = _recent_weekly_verified_backup(config)
        if latest is None or latest.get("snapshot") != backup.get("snapshot"):
            raise MaintenanceAbort("local snapshot changed before quiesce; VACUUM skipped", code=EXIT_DEFERRED)
        _atomic_write(
            config.backup_staging_dir / ".weekly-backup-pin.json",
            {
                "snapshot": backup["snapshot"],
                "db": str(config.db_path),
                "date": local_backup_date(config.now_fn()).isoformat(),
            },
        )
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _weekly_backup(config: MaintenanceConfig) -> dict[str, Any]:
    deadline = time.monotonic() + config.backup_wait_timeout_seconds
    waited = False
    while True:
        try:
            held = _backup_lock_is_held(config.backup_staging_dir)
        except OSError as exc:
            raise MaintenanceAbort(
                f"backup lock unreadable ({type(exc).__name__}); VACUUM skipped", code=EXIT_DEFERRED
            ) from exc
        if not held:
            try:
                receipt = _recent_weekly_verified_backup(config)
            except OSError as exc:
                raise MaintenanceAbort(
                    f"backup receipt unreadable ({type(exc).__name__}); VACUUM skipped", code=EXIT_DEFERRED
                ) from exc
            if receipt is not None and WEEKLY_RETENTION == DAILY_RETENTION:
                _write_log(config.log_path, {"mode": "full", "backup_status": "local_verified", "waited": waited})
                return receipt
            if os.environ.get("BRAINLAYER_CALENDAR_STEP"):
                raise MaintenanceAbort(
                    "tonight's local verified snapshot unavailable; VACUUM skipped", code=EXIT_DEFERRED
                )
            remaining_window = _remaining_quiet_window_seconds(config)
            if remaining_window < 1:
                raise MaintenanceAbort(
                    "no quiet-window time remains for fresh backup; VACUUM skipped", code=EXIT_DEFERRED
                )
            try:
                _ = _run_bounded_weekly_backup(config, remaining_window)
            except BackupAlreadyRunningError:
                held = True
            except MaintenanceAbort:
                raise
            except Exception as exc:
                raise MaintenanceAbort(
                    f"weekly backup failed ({type(exc).__name__}); VACUUM skipped", code=EXIT_DEFERRED
                ) from exc
            else:
                receipt = _recent_weekly_verified_backup(config)
                if receipt is None:
                    raise MaintenanceAbort("weekly local snapshot was not verified; VACUUM skipped", code=EXIT_DEFERRED)
                return receipt
        if os.environ.get("BRAINLAYER_CALENDAR_STEP"):
            # The calendar already holds writers paused for this step; never wait on a backup inside it.
            raise MaintenanceAbort("backup running during held calendar step; VACUUM skipped", code=EXIT_DEFERRED)
        waited = True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _write_log(config.log_path, {"mode": "full", "backup_status": "wait_timeout"})
            raise MaintenanceAbort("backup wait timed out; VACUUM skipped", code=EXIT_DEFERRED)
        _write_log(config.log_path, {"mode": "full", "backup_status": "waiting", "remaining_seconds": round(remaining)})
        time.sleep(min(config.backup_wait_poll_seconds, remaining))


@_serialize_maintenance
def run_maintenance(mode: str, *, config: MaintenanceConfig | None = None, dry_run: bool = False) -> MaintenanceResult:
    config = config or MaintenanceConfig()  # The decorator always resolves it; direct callers too.
    _assert_running_merged_code(config.repo_root)
    if mode not in {"light", "full", "burn"}:
        raise ValueError(f"unsupported maintenance mode: {mode}")
    _run_gates(config)

    result = MaintenanceResult(mode=mode, dry_run=dry_run)
    result.db_before_bytes = _file_size(config.db_path)
    result.queue_before_files = len(_queue_files(config.queue_dir))
    result.data_dir_before_bytes = _directory_size(config.db_path.parent)
    result.stale_queue = quarantine_stale_queue_files(
        db_path=config.db_path,
        queue_dir=config.queue_dir,
        quarantine_root=config.quarantine_root,
        dry_run=True if dry_run else False,
        now=config.now_fn(),
    )
    if dry_run:
        result.actions.append(f"would run {mode} maintenance")
        if mode == "full" and _backup_lock_is_held(config.backup_staging_dir):
            result.actions.append("would wait for running backup")
        _write_log(config.log_path, {"mode": mode, "dry_run": True, "stale_queue": asdict(result.stale_queue)})
        return result

    # The daily backup is online. Wait while services still run, before quiescing
    # writers or starting the destructive VACUUM phase.
    backup = None
    backup_abort = None
    post_backup_gates_failed = False
    vacuum_needed = mode == "full"
    if vacuum_needed:
        try:
            result.freelist_ratio = _freelist_ratio(config.db_path)
        except sqlite3.Error as exc:
            raise MaintenanceAbort(
                f"freelist probe failed: {type(exc).__name__}; VACUUM skipped", code=EXIT_DEFERRED
            ) from exc
        vacuum_needed = result.freelist_ratio >= _vacuum_freelist_ratio()
        if not vacuum_needed:
            result.vacuum = "not_needed"
            result.actions.append(f"vacuum: not_needed (freelist {result.freelist_ratio:.1%})")
    if vacuum_needed:
        try:
            backup = _weekly_backup(config)
            result.backup_status = "local_verified"
        except MaintenanceAbort as exc:
            if exc.code != EXIT_DEFERRED:
                raise
            backup_abort = exc
            result.backup_status = "unavailable"
            result.vacuum = "deferred"
            result.actions.append(f"vacuum_skipped={exc.reason}")
        try:
            _run_gates(config)
        except MaintenanceAbort as exc:
            post_backup_gates_failed = True
            backup_abort = MaintenanceAbort(f"post-backup gate failed: {exc.reason}; VACUUM skipped", code=76)
            result.backup_status = "gates_failed"
            result.actions.append(f"vacuum_skipped={backup_abort.reason}")
            backup = None

    services = DEFAULT_SERVICES
    if mode == "burn":
        services = (*REFEED_SERVICES, "drain")
    resume_failures: list[tuple[str, Exception]] = []
    body_error: BaseException | None = None
    if post_backup_gates_failed:
        services = ()
    with _pin_weekly_backup(config, backup):
        loaded_before = {service: _service_is_loaded(service) for service in services}
        booted_out: dict[str, Any] = {}
        try:
            _quiesce_services(
                tuple(loaded_before),
                booted_out,
                config.now_fn,
                (config.quiet_window_start_hour, config.quiet_window_duration_minutes),
            )
            if not post_backup_gates_failed:
                result.checkpoint = _checkpoint_full(config.db_path)
            if (
                mode == "full"
                and backup is not None
                and (_recent_weekly_verified_backup(config) or {}).get("snapshot") != backup.get("snapshot")
            ):
                backup = None
                backup_abort = MaintenanceAbort(
                    "local snapshot changed before VACUUM; VACUUM skipped", code=EXIT_DEFERRED
                )
                result.backup_status = "unavailable"
                result.vacuum = "deferred"
            if mode == "full" and backup is not None:
                result.actions.append(f"verified_local_backup={backup.get('snapshot')}")
                hold = booted_out.get("_supervisor_hold")
                deadline = getattr(hold, "deadline", None)
                # _vacuum closes its connection before returning or raising. Never reclaim
                # inside its transaction, and never renew custody just to reclaim disk space.
                # SystemExit/KeyboardInterrupt (SIGTERM) skip the reclaim and unwind straight
                # to service restore: a full-size TRUNCATE there would delay it by seconds.
                try:
                    result.vacuum_before_bytes, result.vacuum_after_bytes = _vacuum(config.db_path, deadline=deadline)
                except MaintenanceAbort as exc:
                    if exc.code == EXIT_DEFERRED:
                        backup_abort = exc
                        result.vacuum = "deferred"
                    else:
                        result.checkpoint = _reclaim_vacuum_wal(config, deadline=deadline, phase="vacuum-failure")
                        raise
                except Exception as exc:
                    result.checkpoint = _reclaim_vacuum_wal(config, deadline=deadline, phase="vacuum-failure")
                    if isinstance(exc, sqlite3.Error):
                        raise MaintenanceAbort(f"VACUUM failed ({type(exc).__name__})", code=76) from exc
                    raise
                else:
                    result.vacuum = "completed"
                    result.checkpoint = _reclaim_vacuum_wal(config, deadline=deadline, phase="post-vacuum")
            if mode == "burn":
                result.burn = _run_burn_until_empty(config)
                if result.burn.failed_files:
                    raise MaintenanceAbort("burn drain failed; queue files preserved")
            elif not post_backup_gates_failed:
                result.stale_queue = quarantine_stale_queue_files(
                    db_path=config.db_path,
                    queue_dir=config.queue_dir,
                    quarantine_root=config.quarantine_root,
                    dry_run=False,
                    now=config.now_fn(),
                )
        except BaseException as exc:
            body_error = exc
            raise
        finally:
            resume_failures = _resume_services(config.repo_root, services, booted_out)
            if resume_failures and body_error is not None:
                resume_failure_reason = _format_resume_failures(resume_failures)
                body_error.add_note(resume_failure_reason)
                if isinstance(body_error, MaintenanceAbort):
                    body_error.reason = f"{body_error.reason}; {resume_failure_reason}"
                    body_error.args = (body_error.reason,)
                    # A run that could not restore its services is never a deferral.
                    if mode == "full":
                        body_error.code = EXIT_VACUUM_FAILED
                    elif body_error.code == EXIT_DEFERRED:
                        body_error.code = EXIT_FAILED

    if resume_failures:
        raise MaintenanceAbort(
            _format_resume_failures(resume_failures), code=EXIT_VACUUM_FAILED if mode == "full" else EXIT_FAILED
        )

    result.db_after_bytes = _file_size(config.db_path)
    result.queue_after_files = len(_queue_files(config.queue_dir))
    result.data_dir_after_bytes = _directory_size(config.db_path.parent)
    result.search_latency_ms = _verify_search_latency(config.db_path)
    if result.search_latency_ms is not None and result.search_latency_ms > SEARCH_LATENCY_TARGET_MS:
        result.warnings.append(
            f"post-maintenance search latency above target: {result.search_latency_ms:.1f}ms > "
            f"{SEARCH_LATENCY_TARGET_MS:.1f}ms"
        )
    store_roundtrip = (
        _store_roundtrip(config) if mode in ("light", "full") and config.store_roundtrip_fn is not None else None
    )
    status = "completed" if backup_abort is None else "deferred" if backup_abort.code == EXIT_DEFERRED else "aborted"
    event = {
        "status": status,
        "run_id": _RUN_ID.get(),
        "mode": mode,
        "dry_run": False,
        "store_roundtrip": store_roundtrip,
        "stale_queue": asdict(result.stale_queue),
        "burn": asdict(result.burn) if result.burn else None,
        "checkpoint": result.checkpoint,
        "db_before_bytes": result.db_before_bytes,
        "db_after_bytes": result.db_after_bytes,
        "queue_before_files": result.queue_before_files,
        "queue_after_files": result.queue_after_files,
        "data_dir_before_bytes": result.data_dir_before_bytes,
        "data_dir_after_bytes": result.data_dir_after_bytes,
        "search_latency_ms": result.search_latency_ms,
        "warnings": result.warnings,
        "vacuum_before_bytes": result.vacuum_before_bytes,
        "vacuum_after_bytes": result.vacuum_after_bytes,
        "backup_status": result.backup_status,
        "vacuum": result.vacuum,
        "freelist_ratio": result.freelist_ratio,
        "actions": result.actions,
    }
    if event["run_id"] is None:
        del event["run_id"]
    _write_log(config.log_path, event)
    _emit_telemetry(event)
    if backup_abort is not None:
        # Keep the weekly pass due when optional VACUUM must wait for a safer night.
        raise backup_abort
    return result


def _store_roundtrip(config: MaintenanceConfig) -> dict[str, Any]:
    """Run one persisted store-then-retrieve and record it as the newest attempt; never fails maintenance.

    Every attempt replaces the receipt, so an older success can never stand for a newer attempt:
    a probe that raises (or returns something that is not a result) is recorded as a timestamped
    failed attempt. Only when the receipt itself cannot be written is the outcome unrecorded;
    then the old receipt is removed, so the store canary reads "unobserved", not a stale success.
    """
    from .health_facts import store_roundtrip_path, write_store_roundtrip_receipt

    started = time.monotonic()
    try:
        ok, latency, reason = config.store_roundtrip_fn(config.db_path)
        if not isinstance(ok, bool):
            raise TypeError(f"round trip returned ok={ok!r}")
        outcome = {"ok": ok, "reason": str(reason), "latency_seconds": float(latency)}
    except Exception as exc:
        outcome = {
            "ok": False,
            "reason": f"round trip raised: {type(exc).__name__}: {exc}",
            "latency_seconds": time.monotonic() - started,
        }
    path = config.store_roundtrip_path or store_roundtrip_path(config.db_path)
    try:
        return write_store_roundtrip_receipt(path, **outcome)
    except Exception as exc:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return {"ok": None, "reason": f"round trip not recorded: {type(exc).__name__}: {exc}"[:500]}


def _doctor_roundtrip(db_path: Path) -> tuple[bool, float, str]:
    from .doctor import DEFAULT_ROUNDTRIP_TIMEOUT_SECONDS, _roundtrip_probe

    return _roundtrip_probe(db_path, DEFAULT_ROUNDTRIP_TIMEOUT_SECONDS)


def _result_to_dict(result: MaintenanceResult) -> dict[str, Any]:
    return {
        "mode": result.mode,
        "dry_run": result.dry_run,
        "stale_queue": asdict(result.stale_queue),
        "burn": asdict(result.burn) if result.burn else None,
        "checkpoint": result.checkpoint,
        "db_before_bytes": result.db_before_bytes,
        "db_after_bytes": result.db_after_bytes,
        "queue_before_files": result.queue_before_files,
        "queue_after_files": result.queue_after_files,
        "data_dir_before_bytes": result.data_dir_before_bytes,
        "data_dir_after_bytes": result.data_dir_after_bytes,
        "search_latency_ms": result.search_latency_ms,
        "warnings": result.warnings,
        "vacuum_before_bytes": result.vacuum_before_bytes,
        "vacuum_after_bytes": result.vacuum_after_bytes,
        "backup_status": result.backup_status,
        "vacuum": result.vacuum,
        "freelist_ratio": result.freelist_ratio,
        "actions": result.actions,
    }


def _failure_alert(mode: str, reason: str, log_path: Path) -> str:
    if reason.startswith("queue-unreadable:"):
        return f"BrainLayer {mode} maintenance failed: {reason}"
    return f"BrainLayer {mode} maintenance failed: {reason}. Retry after resolving the failure; inspect {log_path}"


# This invocation's run id: the calendar's run-start receipt id, or a fresh one for a manual run.
_RUN_ID: ContextVar[str | None] = ContextVar("maintenance_run_id", default=None)


def _run_record(status: str, exit_code: int, **fields: Any) -> dict[str, Any]:
    """Every terminal record names its own run, time and outcome, so readers never infer them."""
    outcome = "ok" if exit_code == 0 else "deferred" if exit_code == EXIT_DEFERRED else "failed"
    return {
        "status": status,
        "outcome": outcome,
        "exit_code": exit_code,
        "ts": dt.datetime.now(dt.UTC).isoformat(),
        "run_id": _RUN_ID.get(),
        **fields,
    }


@sigterm_cleanup()
def main(argv: Sequence[str] | None = None) -> int:
    token = _RUN_ID.set(os.environ.get(MAINTENANCE_RUN_ID_ENV) or uuid.uuid4().hex)
    try:
        return _main(argv)
    finally:
        _RUN_ID.reset(token)


def _main(argv: Sequence[str] | None) -> int:
    parser = argparse.ArgumentParser(description="Run safety-gated BrainLayer maintenance.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--light", action="store_true", help="Run the nightly light pass")
    modes.add_argument("--full", action="store_true", help="Run the weekly full pass")
    modes.add_argument("--burn", action="store_true", help="Run the single-writer bulk queue drain")
    parser.add_argument("--dry-run", action="store_true", help="Run gates and report actions without touching state")
    args = parser.parse_args(argv)
    mode = "full" if args.full else "burn" if args.burn else "light"
    log_path = MaintenanceConfig().log_path
    try:
        result = run_maintenance(mode, dry_run=args.dry_run)
    except MaintenanceAbort as exc:
        deferred = exc.code == EXIT_DEFERRED
        status = "deferred" if deferred else "aborted"
        if not args.dry_run:
            _write_log(log_path, _run_record(status, exc.code, mode=mode, reason=exc.reason))
            if not deferred or (mode == "full" and exc.reason.endswith("; VACUUM skipped")):
                from .job_alerts import report

                report(f"maintenance-{mode}", None if deferred else _failure_alert(mode, exc.reason, log_path))
        print(json.dumps(_run_record(status, exc.code, reason=exc.reason), sort_keys=True), flush=True)
        return exc.code
    except Exception as exc:
        if not args.dry_run:
            reason = type(exc).__name__
            _write_log(log_path, _run_record("failed", 1, mode=mode, reason=reason))
            from .job_alerts import report

            report(
                f"maintenance-{mode}",
                f"BrainLayer {mode} maintenance hit an unexpected error ({reason}); see {log_path}",
            )
        raise
    if not args.dry_run:
        from .job_alerts import report

        report(f"maintenance-{mode}", None)
    print(json.dumps(_run_record("ok", 0, **_result_to_dict(result)), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
