"""Lightweight stability health-check for live BrainLayer services."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import shlex
import socket
import sqlite3
import stat
import subprocess
import threading
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

from . import backup_vacuum, session_coverage
from .agent_census import ps_process_starts, unindexed_agents
from .drain_liveness import (
    DEFAULT_DRAIN_LIVENESS_STALE_SECONDS,
    PROGRESS_STALLED_CODE,
    PROGRESS_UNKNOWN_CODE,
    STALLED_CODE,
    check_drain_liveness,
)
from .embed_service import HEALTH_CANARY_QUERY
from .job_lifecycle_health import _escalations as job_escalations
from .job_lifecycle_health import installed_opt_path, scan_job_lifecycle
from .launchd_primitive import (
    LaunchdLabelDisabledError,
    LaunchdVerificationError,
    install_and_verify_launchagent,
    is_launchd_label_loaded,
    launchd_target,
)
from .paths import get_db_path, mkdir_runtime_directory, resolve_t3_health_path
from .pause import (
    DEFAULT_PAUSE_SENTINEL_PATH,
    pause_applies_to_label,
    pause_lock,
    pause_sentinel_state,
    queue_contains_only_enrichment,
)
from .retired_services import LEGACY_ENRICHMENT_HOLD_LABEL, RETIRED_ENRICHMENT_LABELS
from .search_response import search_result_count
from .socket_hygiene import refuse_production_brainbar_socket, require_same_user
from .sqlite_uri import readonly_uri
from .watcher import default_watch_roots

DEFAULT_SOCKET_PATH = Path("/tmp/brainbar.sock")
DEFAULT_STATE_PATH = Path("~/.local/share/brainlayer/health-check-state.json").expanduser()
# One constant: the BrainBar helper recognises the canary by this query (embed_service).
DEFAULT_CANARY_QUERY = HEALTH_CANARY_QUERY
DEFAULT_HOTLANE_LABEL = "com.brainlayer.hotlane-brainbar"
DEFAULT_BRAINBAR_DAEMON_LABEL = "com.brainlayer.brainbar-daemon"
DEFAULT_WATCH_LABEL = "com.brainlayer.watch"
DEFAULT_DRAIN_LABEL = "com.brainlayer.drain"
DEFAULT_HEALTH_CHECK_LABEL = "com.brainlayer.health-check"
DEFAULT_OBSERVABILITY_LABEL = "com.brainlayer.observability"
DEFAULT_INDEX_LABEL = "com.brainlayer.index"
DEFAULT_BACKLOG_BATCH = 4
DEFAULT_HEAL_MIN_CONSECUTIVE_FAILURES = 2
DEFAULT_HEAL_CIRCUIT_BREAKER_LIMIT = 3
# macOS memory pressure: 1 normal, 2 warning, 4 critical (the signal the fleet's heavy-job gate reads).
MEMORY_PRESSURE_SYSCTL = "kern.memorystatus_vm_pressure_level"
HEAL_BACKOFF_MEMORY_PRESSURE_LEVEL = 2
# Faults that a missing store causes by itself.
STORE_DEPENDENT_HEALS = frozenset({"brain_search_canary_failed", "drain_no_progress", "queue_backed_up"})
DEFAULT_MAX_DURATION_SECONDS = 45.0
# Kept in sync with MCPRouter.defaultHybridSearchBudget by a cross-language test.
HYBRID_SEARCH_BUDGET_SECONDS = 6.0
CANARY_FALLBACK_AND_MARGIN_SECONDS = 4.0
DEFAULT_SOCKET_TIMEOUT_SECONDS = HYBRID_SEARCH_BUDGET_SECONDS + CANARY_FALLBACK_AND_MARGIN_SECONDS
DEFAULT_JSONL_BACKUP_LOG_PATH = Path("~/.local/share/brainlayer/logs/jsonl-backup.log").expanduser()
DEFAULT_JSONL_BACKUP_MAX_AGE_SECONDS = 36 * 60 * 60
DEFAULT_JSONL_BACKUP_ABSENCE_ALERT_NIGHTS = 2
HEAL_MIN_CONSECUTIVE_FAILURES_ENV = "BRAINLAYER_HEAL_MIN_CONSECUTIVE_FAILURES"

MISSING_EMBEDDINGS_SQL = """
    SELECT COUNT(*)
    FROM chunks c
    JOIN (
        SELECT id FROM chunks
        EXCEPT
        SELECT id FROM chunk_vectors_rowids
    ) missing ON missing.id = c.id
    WHERE c.content IS NOT NULL
      AND c.content != ''
      AND c.archived_at IS NULL
      AND c.superseded_by IS NULL
      AND c.aggregated_into IS NULL
"""

# Bound candidates before probing the vector ID index; never materialize all IDs.
MISSING_EMBEDDINGS_PAGE_SQL = """
    SELECT c.rowid,
           c.content IS NOT NULL AND c.content != ''
           AND c.archived_at IS NULL AND c.superseded_by IS NULL
           AND c.aggregated_into IS NULL
           AND NOT EXISTS (SELECT 1 FROM chunk_vectors_rowids v WHERE v.id = c.id)
    FROM chunks c WHERE c.rowid >= ? ORDER BY c.rowid LIMIT ?
"""


class HealthCheckDeadlineExceeded(RuntimeError):
    """Raised when a read-only health query consumes the check's time budget."""


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError:
        return default
    return max(minimum, value)


@dataclass(frozen=True)
class HealthIssue:
    code: str
    severity: str
    message: str
    expected_episode: dict[str, Any] | None = None


@dataclass
class HealthCheckConfig:
    db_path: Path = field(default_factory=get_db_path)
    state_path: Path = field(default_factory=lambda: DEFAULT_STATE_PATH)
    job_alert_path: Path | None = None
    badge_state_path: Path | None = None
    job_opt_path: Path | None = field(default_factory=installed_opt_path)
    job_plist_dir: Path = field(default_factory=lambda: Path("~/Library/LaunchAgents").expanduser())
    socket_path: Path = DEFAULT_SOCKET_PATH
    canary_query: str = DEFAULT_CANARY_QUERY
    hotlane_label: str = DEFAULT_HOTLANE_LABEL
    brainbar_daemon_label: str = DEFAULT_BRAINBAR_DAEMON_LABEL
    watch_label: str = DEFAULT_WATCH_LABEL
    drain_label: str = DEFAULT_DRAIN_LABEL
    health_check_label: str = DEFAULT_HEALTH_CHECK_LABEL
    observability_label: str = DEFAULT_OBSERVABILITY_LABEL
    index_label: str = DEFAULT_INDEX_LABEL
    watch_plist_path: Path = field(
        default_factory=lambda: Path("~/Library/LaunchAgents/com.brainlayer.watch.plist").expanduser()
    )
    drain_plist_path: Path = field(
        default_factory=lambda: Path("~/Library/LaunchAgents/com.brainlayer.drain.plist").expanduser()
    )
    health_check_plist_path: Path = field(
        default_factory=lambda: Path("~/Library/LaunchAgents/com.brainlayer.health-check.plist").expanduser()
    )
    offsets_path: Path = field(default_factory=lambda: Path("~/.local/share/brainlayer/offsets.json").expanduser())
    watcher_health_path: Path = field(
        default_factory=lambda: Path("~/.local/share/brainlayer/watcher-health.json").expanduser()
    )
    drain_health_path: Path = field(
        default_factory=lambda: Path("~/.local/share/brainlayer/drain-health.json").expanduser()
    )
    t3_health_path: Path | None = None
    backup_log_path: Path | None = None  # None: backup_daily's own resolution beside the DB
    backup_staging_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("BRAINLAYER_BACKUP_STAGING_DIR", "~/.local/share/brainlayer/backups")
        ).expanduser()
    )
    drive_token_path: Path | None = None  # None: drive_credentials' own resolution
    store_roundtrip_path: Path | None = None  # None: store-roundtrip.json beside the DB
    jsonl_backup_log_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("BRAINLAYER_JSONL_BACKUP_LOG_PATH", str(DEFAULT_JSONL_BACKUP_LOG_PATH))
        ).expanduser()
    )
    session_coverage_path: Path = field(default_factory=session_coverage.coverage_path)
    jsonl_backup_max_age_seconds: int = field(
        default_factory=lambda: _env_int(
            "BRAINLAYER_JSONL_BACKUP_MAX_AGE_SECONDS",
            DEFAULT_JSONL_BACKUP_MAX_AGE_SECONDS,
            minimum=60 * 60,
        )
    )
    jsonl_backup_absence_alert_nights: int = field(
        default_factory=lambda: _env_int(
            "BRAINLAYER_JSONL_BACKUP_ABSENCE_ALERT_NIGHTS",
            DEFAULT_JSONL_BACKUP_ABSENCE_ALERT_NIGHTS,
            minimum=2,
        )
    )
    queue_dir: Path = field(default_factory=lambda: Path("~/.brainlayer/queue").expanduser())
    pending_stores_path: Path = field(
        default_factory=lambda: Path("~/.local/share/brainlayer/pending-stores.jsonl").expanduser()
    )
    drain_liveness_stale_seconds: float = DEFAULT_DRAIN_LIVENESS_STALE_SECONDS
    source_jsonl_globs: list[str] = field(
        default_factory=lambda: [str(root.resolved_path / "**" / "*.jsonl") for root in default_watch_roots()]
    )
    pause_sentinel_path: Path = field(default_factory=lambda: DEFAULT_PAUSE_SENTINEL_PATH)
    max_offsets_age_seconds: int = 900
    queue_auto_heal_count: int = 25
    queue_page_count: int = 200
    queue_page_oldest_seconds: int = 4 * 60 * 60
    queue_page_bytes: int = 2 * 1024 * 1024 * 1024
    heal_circuit_breaker_limit: int = DEFAULT_HEAL_CIRCUIT_BREAKER_LIMIT
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS
    missing_embedding_page_size: int = 256
    missing_embedding_max_pages: int = 16
    missing_embedding_instruction_limit: int = 100_000
    heal: bool = False
    socket_timeout_seconds: float = DEFAULT_SOCKET_TIMEOUT_SECONDS
    agent_home: Path | None = None  # None: Path.home(); where the known-agent census looks
    max_stalled_ticks: int = 2
    heal_min_consecutive_failures: int = field(
        default_factory=lambda: _env_int(
            HEAL_MIN_CONSECUTIVE_FAILURES_ENV,
            DEFAULT_HEAL_MIN_CONSECUTIVE_FAILURES,
        )
    )

    private_projects: bool = False

    def __post_init__(self) -> None:
        self.t3_health_path = resolve_t3_health_path(self.db_path, self.t3_health_path)


@dataclass
class HotlaneProcess:
    pid: int
    command: str
    backlog_batch: int


@dataclass(frozen=True)
class LockHolder:
    pid: int
    command: str
    db_path: str
    held_ticks: int = 0


@dataclass(frozen=True)
class JsonlBackupHealth:
    state: str
    status: str | None = None
    attempted_at: str | None = None
    age_seconds: float | None = None
    consecutive_nights_without_attempt: int | None = None
    verified: bool | None = None
    archive: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class MissingEmbeddingScan:
    completeness: str = "unknown"
    missing: int | None = None
    scanned: int = 0
    cursor: int | None = None
    measured_at: str | None = None
    age_seconds: float | None = None
    reason: str = "not_measured"


@dataclass
class HealthCheckResult:
    checked_at: str
    ok: bool
    issues: list[HealthIssue] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    hotlane_running: bool = False
    backlog_batch: int | None = None
    missing_vectors: int | None = None
    missing_embedding_scan: MissingEmbeddingScan = field(default_factory=MissingEmbeddingScan)
    previous_missing_vectors: int | None = None
    stalled_ticks: int = 0
    lock_holder: LockHolder | None = None
    canary_ok: bool = False
    canary_status: str | None = None
    canary_result_count: int | None = None
    canary_latency_seconds: float | None = None
    duration_seconds: float = 0.0
    slow_check: bool = False
    slow_check_stage: str | None = None
    t3_health: dict[str, Any] | None = None
    jsonl_backup: JsonlBackupHealth | None = None
    session_coverage: dict[str, Any] | None = None  # the backup job's last measurement; None: none yet
    session_coverage_notes: list[str] = field(default_factory=list)  # shown, but not a fault
    project_name_note: str | None = None
    private_project_names: list[str] = field(default_factory=list)
    fast_search_note: str | None = None  # shown, but not a fault: an issue would hold a tripped heal for months
    unindexed_agents: list[str] | None = None  # found this check; None: the process table was not read
    agent_census_incomplete: list[str] = field(default_factory=list)  # agents not measured this check

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("canary_latency_seconds")
        payload.pop("private_project_names")
        return payload


CommandRunner = Callable[[list[str]], Any]
SocketRequestFn = Callable[[Path, str, float], dict[str, Any]]


def _default_ps_output() -> str | None:
    try:
        result = subprocess.run(
            ["ps", "axo", "pid=,command="],
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
        return result.stdout if result.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _default_command_runner(args: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(args, text=True, capture_output=True, check=False, timeout=5)
    except FileNotFoundError as exc:
        return subprocess.CompletedProcess(args=args, returncode=127, stdout="", stderr=str(exc))
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            args=args, returncode=124, stdout=exc.stdout or "", stderr="command timed out"
        )


def _command_returncode(result: Any) -> int:
    return int(getattr(result, "returncode", 0) or 0)


def _command_stdout(result: Any) -> str:
    return str(getattr(result, "stdout", "") or "")


def _launchd_target(label: str) -> str:
    return launchd_target(label)


def _launchd_label_loaded(label: str, command_runner: CommandRunner) -> bool | None:
    if label in RETIRED_ENRICHMENT_LABELS:
        return None
    return is_launchd_label_loaded(label, command_runner=command_runner)


@dataclass
class _HealCommands:
    """Fence only mutations, including those issued by recovery and the job scan."""

    runner: CommandRunner
    config: HealthCheckConfig
    result: HealthCheckResult
    now_fn: Callable[[], datetime]
    deferred: set[str] = field(default_factory=set)

    def __call__(self, args: list[str], *, label: str | None = None) -> Any:
        if args[:2] == ["kill", "-TERM"]:
            label = self.config.brainbar_daemon_label
        elif args[0] == "launchctl" and args[1] in {"bootstrap", "kickstart", "enable"}:
            # Recovery uses <label>.plist. The direct bootstrap supplies its label
            # explicitly because the CLI accepts arbitrary plist filenames.
            if label is None:
                label = Path(args[-1]).name
                if args[1] == "bootstrap":
                    label = label.removesuffix(".plist")
        else:
            return self.runner(args)

        if label not in self.deferred:
            path = self.config.pause_sentinel_path.expanduser()
            with ExitStack() as lock:
                try:
                    mkdir_runtime_directory(path.parent)
                    lock.enter_context(pause_lock(path, blocking=False))
                    payload, active, _ = pause_sentinel_state(path, self.now_fn(), strict=True)
                except BlockingIOError:
                    reason = "pause_lock_busy"
                except (OSError, ValueError):
                    reason = "pause_unreadable"
                else:
                    if not (active and pause_applies_to_label(payload, label)):
                        return self._start(label, args)
                    reason = "paused"
            self.deferred.add(label)
            self.result.actions.append(f"heal_backoff:{label}:{reason}")
        if args[1] in {"enable", "bootstrap"}:
            # Recovery must keep its journal. A deferred start is not evidence
            # that the plist was removed, even when it is missing on disk.
            raise LaunchdVerificationError(
                "heal deferred until next check", label=label, target=_launchd_target(label), reason="pause_hold"
            )
        return SimpleNamespace(returncode=75)  # No child was launched.

    def _start(self, label: str, args: list[str]) -> Any:
        from .supervisor_adapters import SupervisorCommands

        if args[1] == "bootstrap" and isinstance(self.runner, SupervisorCommands) and label in self.runner.aliases:
            # An automatic bootstrap must never become a supervisor 'resume'.
            # Only 'restart' checks for a concurrent pause inside the supervisor.
            target = _launchd_target(label)
            outcome = self.runner(["launchctl", "kickstart", "-k", target])
            if outcome.returncode:
                # A paused component still prints as loaded. That cannot turn
                # a refused restart into a successful bootstrap.
                raise LaunchdVerificationError(
                    "supervisor restart refused", label=label, target=target, reason="restart_failed"
                )
            return outcome
        return self.runner(args)


def _kickstart(label: str, command_runner: CommandRunner) -> str:
    if label in RETIRED_ENRICHMENT_LABELS:
        return f"retired:{label}"
    target = _launchd_target(label)
    outcome = command_runner(["launchctl", "kickstart", "-k", target])
    return f"kickstart{'_failed' if _command_returncode(outcome) else ''}:{label}"


def _launchd_process_state(label: str, command_runner: CommandRunner) -> tuple[int, str] | None:
    if label in RETIRED_ENRICHMENT_LABELS:
        return None
    launchd_result = command_runner(["launchctl", "print", _launchd_target(label)])
    if _command_returncode(launchd_result) != 0:
        return None
    match = re.search(r"\bpid\s*=\s*(\d+)\b", _command_stdout(launchd_result))
    if match is None:
        return None
    pid = int(match.group(1))
    ps_result = command_runner(["ps", "-o", "state=", "-p", str(pid)])
    if _command_returncode(ps_result) != 0:
        return None
    process_state = _command_stdout(ps_result).strip().splitlines()
    if not process_state:
        return None
    return pid, process_state[0].strip()


def _state_is_uninterruptible(process_state: str) -> bool:
    normalized = process_state.upper()
    return "U" in normalized or normalized.startswith("D")


def _memory_pressure_level(command_runner: CommandRunner) -> tuple[int | None, str]:
    """Return ``(level, "")``, or ``(None, why)`` when unreadable; callers then keep today's heal."""
    try:
        outcome = command_runner(["/usr/sbin/sysctl", "-n", MEMORY_PRESSURE_SYSCTL])
    except Exception as exc:
        return None, type(exc).__name__
    if returncode := _command_returncode(outcome):
        return None, f"rc={returncode}"
    try:
        return int(_command_stdout(outcome).strip()), ""
    except ValueError:
        return None, "unparsed"


def _record_heal_hold(result: HealthCheckResult, action: str, event: dict[str, Any]) -> None:
    """Record, once per check, a heal that deliberately left the service running."""
    if action not in result.actions:
        result.actions.append(action)
        _emit_heal_event(event)


def _bootstrap_if_absent(label: str, plist_path: Path, command_runner: CommandRunner) -> str:
    if label in RETIRED_ENRICHMENT_LABELS:
        return f"retired:{label}"
    loaded = _launchd_label_loaded(label, command_runner)
    if loaded is True:
        return f"loaded:{label}"
    if loaded is None:
        return f"launchctl-unavailable:{label}"
    try:
        # The job was absent. A bootout here could stop a just-resumed job or
        # create a supervisor pause that the automatic restart must not undo.
        start = partial(command_runner, label=label) if isinstance(command_runner, _HealCommands) else command_runner
        install_and_verify_launchagent(label, plist_path, command_runner=start, bootout_existing=False)
        return f"bootstrap:{label}"
    except LaunchdLabelDisabledError:
        return f"disabled:{label}"
    except LaunchdVerificationError:
        return f"bootstrap_failed:{label}"


def _emit_heal_event(event: dict[str, Any]) -> None:
    try:
        from .telemetry import emit

        emit("brainlayer-watcher", event)
    except Exception:
        pass


logger = logging.getLogger(__name__)
_HEALTH_EVENT_LOGGER: ContextVar[logging.Logger | None] = ContextVar("brainlayer_health_event_logger", default=None)


class UTCISOFormatter(logging.Formatter):
    """Format log record creation times as ISO-8601 UTC with milliseconds."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        del datefmt
        return datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds")


@contextmanager
def health_event_logging(stream: Any) -> Iterator[None]:
    """Route this invocation's health events to a UTC-formatted stream."""
    event_logger = logging.Logger(logger.name, level=logging.INFO)
    event_logger.filters = list(logger.filters)
    event_logger.disabled = logger.disabled
    handler = logging.StreamHandler(stream)
    handler.setFormatter(UTCISOFormatter("%(asctime)s %(levelname)s %(message)s"))
    event_logger.addHandler(handler)
    event_logger.propagate = False
    token = _HEALTH_EVENT_LOGGER.set(event_logger)
    try:
        yield
    finally:
        _HEALTH_EVENT_LOGGER.reset(token)
        event_logger.removeHandler(handler)
        handler.close()


def _log_health_event(condition: str, message: str, *, timestamp: str) -> None:
    event_logger = _HEALTH_EVENT_LOGGER.get() or logger
    event_logger.info("health event timestamp=%s condition=%s message=%s", timestamp, condition, message)


def _parse_backlog_batch(command: str) -> int:
    try:
        parts = shlex.split(command)
    except ValueError:
        parts = command.split()
    for index, part in enumerate(parts):
        if part == "--backlog-batch" and index + 1 < len(parts):
            try:
                return int(parts[index + 1])
            except ValueError:
                return 0
        if part.startswith("--backlog-batch="):
            try:
                return int(part.split("=", 1)[1])
            except ValueError:
                return 0
    return DEFAULT_BACKLOG_BATCH


def parse_hotlane_processes(ps_output: str) -> list[HotlaneProcess]:
    processes: list[HotlaneProcess] = []
    for line in ps_output.splitlines():
        stripped = line.strip()
        if "hotlane_brainbar_daemon.py" not in stripped:
            continue
        if " rg " in stripped or "ripgrep" in stripped:
            continue
        match = re.match(r"(?P<pid>\d+)\s+(?P<command>.+)", stripped)
        if not match:
            continue
        command = match.group("command")
        processes.append(
            HotlaneProcess(
                pid=int(match.group("pid")),
                command=command,
                backlog_batch=_parse_backlog_batch(command),
            )
        )
    return processes


def _command_for_pid(ps_output: str, pid: int) -> str:
    for line in ps_output.splitlines():
        stripped = line.strip()
        match = re.match(r"(?P<pid>\d+)\s+(?P<command>.+)", stripped)
        if match and int(match.group("pid")) == pid:
            return match.group("command")
    return ""


def _read_writer_lock_holder(db_path: Path, ps_output: str) -> LockHolder | None:
    from .vector_store import VectorStore

    store = object.__new__(VectorStore)
    store.db_path = db_path.expanduser()
    try:
        pidfile = store._writer_pidfile_path()
    except (OSError, RuntimeError, ValueError):
        return None
    fd = VectorStore._open_writer_pidfile_readonly(pidfile)
    if fd is None:
        return None
    try:
        owner_pid, owner_start_time, owner_db_path = VectorStore._read_writer_pidfile_record_fd(fd)
    finally:
        os.close(fd)
    if owner_db_path is not None and not store._pidfile_db_path_matches(owner_db_path):
        return None
    if owner_pid is None or not store._pidfile_owner_matches(owner_pid, owner_start_time):
        return None
    try:
        resolved_db_path = (
            str(Path(owner_db_path).expanduser().resolve()) if owner_db_path else str(store.db_path.resolve())
        )
    except (OSError, RuntimeError, ValueError):
        resolved_db_path = str(store.db_path.expanduser())
    return LockHolder(
        pid=owner_pid,
        command=_command_for_pid(ps_output, owner_pid),
        db_path=resolved_db_path,
    )


def _text_has_sqlite_busy_signal(value: Any) -> bool:
    text = str(value).lower()
    return (
        "sqlite_busy" in text
        or "writerinuseerror" in text
        or "database is locked" in text
        or "database table is locked" in text
        or "database is busy" in text
    )


def _drain_health_has_sqlite_busy_signal(payload: dict[str, Any]) -> bool:
    for value in payload.values():
        if isinstance(value, dict):
            if _drain_health_has_sqlite_busy_signal(value):
                return True
        elif isinstance(value, list):
            if any(_text_has_sqlite_busy_signal(item) for item in value):
                return True
        elif _text_has_sqlite_busy_signal(value):
            return True
    return False


def _same_lock_holder_ticks(state: dict[str, Any], lock_holder: LockHolder | None, *, drain_starved: bool) -> int:
    if lock_holder is None or not drain_starved:
        return 0
    previous_pid = state.get("lock_holder_pid")
    previous_ticks = state.get("lock_holder_held_ticks")
    prior_ticks = previous_ticks if isinstance(previous_ticks, int) else 0
    return prior_ticks + 1 if previous_pid == lock_holder.pid else 1


def _known_lock_holder_labels(config: HealthCheckConfig) -> tuple[str, ...]:
    labels = [
        config.index_label,
        config.watch_label,
        config.drain_label,
        config.hotlane_label,
    ]
    return tuple(dict.fromkeys(label for label in labels if label and label not in RETIRED_ENRICHMENT_LABELS))


def _launchd_print_mentions_pid(stdout: str, pid: int) -> bool:
    return re.search(rf"\bpid\s*=\s*{pid}\b", stdout) is not None


def _command_implies_lock_holder_label(command: str, config: HealthCheckConfig) -> str | None:
    if not command:
        return None
    if "hotlane_brainbar_daemon.py" in command:
        return config.hotlane_label
    try:
        parts = shlex.split(command)
    except ValueError:
        parts = command.split()
    commands = {
        "index": config.index_label,
        "watch": config.watch_label,
        "drain": config.drain_label,
    }
    for index, part in enumerate(parts[:-1]):
        if Path(part).name == "brainlayer":
            label = commands.get(parts[index + 1])
            if label:
                return label
    return None


def _known_lock_holder_label(
    holder: LockHolder,
    config: HealthCheckConfig,
    command_runner: CommandRunner,
) -> str | None:
    for label in _known_lock_holder_labels(config):
        result = command_runner(["launchctl", "print", _launchd_target(label)])
        if _command_returncode(result) != 0:
            continue
        if _launchd_print_mentions_pid(_command_stdout(result), holder.pid):
            return label
    return _command_implies_lock_holder_label(holder.command, config)


def _holder_message(holder: LockHolder) -> str:
    command = holder.command or "<unknown>"
    return f"holder pid={holder.pid} command={command} db_path={holder.db_path}"


def _read_only_count(
    db_path: Path,
    sql: str,
    *,
    stage: str,
    deadline_at: float | None = None,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> int:
    uri = readonly_uri(db_path.expanduser())
    conn = sqlite3.connect(uri, uri=True, timeout=5)
    try:
        conn.execute("PRAGMA query_only = ON")
        if deadline_at is not None:
            conn.set_progress_handler(lambda: int(monotonic_fn() >= deadline_at), 1_000)
        try:
            row = conn.execute(sql).fetchone()
        except sqlite3.OperationalError as exc:
            if deadline_at is not None and "interrupted" in str(exc).lower():
                raise HealthCheckDeadlineExceeded(f"health-check deadline exceeded during {stage}") from exc
            raise
        return int(row[0] if row else 0)
    finally:
        conn.close()


def count_missing_embeddings(
    db_path: Path,
    *,
    deadline_at: float | None = None,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> int:
    """Exact corpus count for doctor; scheduled health uses bounded sampling."""
    return _read_only_count(
        db_path,
        MISSING_EMBEDDINGS_SQL,
        stage="missing_embeddings",
        deadline_at=deadline_at,
        monotonic_fn=monotonic_fn,
    )


def sample_missing_embeddings(
    db_path: Path,
    *,
    now: datetime,
    cursor: int | None = None,
    page_size: int = 256,
    max_pages: int = 16,
    instruction_limit: int = 100_000,
    deadline_at: float | None = None,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> MissingEmbeddingScan:
    """One bounded snapshot/window, never a sum of counts from different ticks."""
    started = monotonic_fn()
    deadline_at = min(deadline_at if deadline_at is not None else started + 1, started + 1)
    initial_cursor = cursor
    scanned = missing = instructions = 0
    reason = "page_limit"

    def stop() -> int:
        nonlocal instructions, reason
        instructions += 100
        if instructions >= max(1, instruction_limit):
            reason = "instruction_limit"
            return 1
        if monotonic_fn() >= deadline_at:
            reason = "time_limit"
            return 1
        return 0

    complete = False
    if monotonic_fn() >= deadline_at:
        return MissingEmbeddingScan(cursor=cursor, reason="time_limit")
    conn = sqlite3.connect(readonly_uri(db_path.expanduser()), uri=True, timeout=0.05)
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.set_progress_handler(stop, 100)
        conn.execute("BEGIN")  # Keep every page in this tick on the same read snapshot.
        for _ in range(max(1, max_pages)):
            if monotonic_fn() >= deadline_at:
                reason = "time_limit"
                break
            rows = 0
            # >= last+1 also includes negative rowids on the first page.
            lower = cursor + 1 if cursor is not None else -(2**63)
            page = () if lower > 2**63 - 1 else conn.execute(MISSING_EMBEDDINGS_PAGE_SQL, (lower, max(1, page_size)))
            for rowid, absent in page:
                cursor = rowid
                rows += 1
                scanned += 1
                missing += int(absent)
            if rows < max(1, page_size):
                complete = initial_cursor is None
                cursor = None  # Next tick starts a fresh sweep; no stale counts accumulate.
                reason = "" if complete else "window_end"
                break
    except sqlite3.OperationalError as exc:
        if "interrupted" not in str(exc).lower():
            raise
    finally:
        conn.close()
    measured = scanned > 0 or complete
    return MissingEmbeddingScan(
        completeness="complete" if complete else "partial" if measured else "unknown",
        missing=missing if measured else None,
        scanned=scanned,
        cursor=cursor,
        measured_at=now.isoformat() if measured else None,
        age_seconds=max(0, monotonic_fn() - started) if measured else None,
        reason=reason,
    )


_ODD_PROJECT = re.compile(r"^-?(?:Users|home)-|--worktrees-|^t3-[0-9a-fA-F]{8}(?:-|$)|^\d{4}-\d{2}-\d{2}[-_ ].|/")


def project_note(db_path, state, now, *, private=False, deadline, clock=time.monotonic):
    """Cache only counts across scheduled ticks. A private local request reads names afresh."""
    day = now.astimezone(UTC).date().isoformat()
    cached = state.get("project_counts")
    if not private and isinstance(cached, dict) and cached.get("day") == day:
        return cached.get("note"), []
    unavailable = "Unusual projects in 24h: unavailable"
    if clock() >= deadline:
        return unavailable, []
    try:
        conn = sqlite3.connect(readonly_uri(db_path.expanduser()), uri=True, timeout=0.05)
        try:
            conn.set_progress_handler(lambda: int(clock() >= deadline), 1000)
            start = now.astimezone(UTC) - timedelta(days=1)
            rows = conn.execute(
                """SELECT project, count(*) FROM chunks INDEXED BY idx_chunks_created
                   WHERE created_at >= ? AND julianday(created_at) BETWEEN julianday(?) AND julianday(?)
                   AND project IS NOT NULL GROUP BY project""",
                (start.date().isoformat(), start.isoformat(), now.isoformat()),
            )
            odd = {name: count for name, count in rows if isinstance(name, str) and _ODD_PROJECT.search(name)}
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return unavailable, []
    note = f"Unusual projects in 24h: {len(odd)} names, {sum(odd.values())} notes"
    state["project_counts"] = {"day": day, "note": note}
    return note, sorted(odd) if private else []


def _fast_search_note(
    db_path: Path, *, deadline_at: float, monotonic_fn: Callable[[], float] = time.monotonic
) -> str | None:
    """Advisory: about half a second before the canary's reserve, plus at most one 50 ms lock wait."""
    from .flat_binary import limit_note

    unknown = "Could not check how full fast search is: "
    deadline_at = min(deadline_at, monotonic_fn() + 0.5)
    if monotonic_fn() >= deadline_at:
        return unknown + "no time left in this check."
    try:
        conn = sqlite3.connect(readonly_uri(db_path.expanduser()), uri=True, timeout=0.05)
        try:
            conn.execute("PRAGMA query_only = ON")
            conn.set_progress_handler(lambda: int(monotonic_fn() >= deadline_at), 100)
            return limit_note(conn)
        finally:
            conn.close()
    except Exception as exc:
        if isinstance(exc, sqlite3.OperationalError) and "interrupted" in str(exc).lower():
            return unknown + "no time left in this check."
        return f"{unknown}{exc}"


def _hotlane_progress_sample(state: dict[str, Any], count: int | None, now: datetime) -> tuple[bool, bool]:
    """Compare counts at least 240 s apart on nominal 300 s ticks (60 s early jitter).

    Slow healthy hotlane during big ingest may look stalled when arrivals outrun
    embeddings: net missing counts alone cannot distinguish overload from a wedge.
    """
    if count is None:
        return False, False  # A transient failure preserves the last successful comparison.
    baseline = state.get("hotlane_missing_vectors", state.get("missing_vectors"))
    stalled = state.get("hotlane_stalled_ticks", 0)
    stalled = stalled if type(stalled) is int and stalled >= 0 else 0
    try:
        sampled_at = datetime.fromisoformat(state.get("hotlane_sample_at", state.get("ts", "")))
        elapsed = (now - sampled_at).total_seconds()
    except (ValueError, TypeError):
        elapsed = -1
    valid_baseline = type(baseline) is int and baseline >= 0 and elapsed >= 0
    progressed = valid_baseline and count < baseline
    advanced = valid_baseline and elapsed >= 240
    if not valid_baseline or progressed or advanced or count == 0:
        state.update(
            hotlane_missing_vectors=count,
            hotlane_sample_at=now.isoformat(),
            hotlane_stalled_ticks=stalled + 1 if advanced and not progressed and count > 0 else 0,
        )
    return advanced, progressed or count == 0


def _load_state(path: Path) -> dict[str, Any]:
    try:
        state = json.loads(path.expanduser().read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            raise ValueError("health-check state is not an object")
        if "job_lifecycle" in state and not isinstance(state["job_lifecycle"], dict):
            raise ValueError("health-check job_lifecycle state is not an object")
        return state
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        return {"state_corrupt": f"health-check state unavailable or corrupt: {exc}", "_state_corrupt_now": True}


def _write_state(path: Path, payload: dict[str, Any]) -> None:
    resolved = path.expanduser()
    mkdir_runtime_directory(resolved.parent)
    tmp = resolved.with_name(f".{resolved.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, resolved)


def send_brainbar_search_canary(socket_path: Path, query: str, timeout_seconds: float) -> dict[str, Any]:
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "brain_search",
            "arguments": {"query": query, "num_results": 1},
            # Not an agent's question, also with a --canary-query of its own.
            "_meta": {"brainlayer/unrecorded": True, "brainlayer/timing": True},
        },
    }
    return _brainbar_request(socket_path, request, timeout_seconds)


def _brainbar_request(socket_path: Path, request: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
    payload = json.dumps(request, separators=(",", ":")).encode("utf-8") + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout_seconds)
        target = str(socket_path.expanduser())
        refuse_production_brainbar_socket(target)
        client.connect(target)
        require_same_user(client, target)
        client.sendall(payload)
        data = b""
        while not data.endswith(b"\n"):
            chunk = client.recv(65_536)
            if not chunk:
                break
            data += chunk
    if not data:
        raise RuntimeError(f"BrainBar socket closed without response: {socket_path}")
    return json.loads(data.decode("utf-8"))


def _backup_in_progress(config: HealthCheckConfig) -> bool:
    if not backup_vacuum.client_copying(config.backup_staging_dir):
        return False
    request = {"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {}}
    try:
        response = _brainbar_request(config.socket_path, request, config.socket_timeout_seconds)
    except (OSError, ValueError, RuntimeError):
        return False
    if not isinstance(response, dict) or response.get("id") != 3 or "error" in response:
        return False
    result = response.get("result")
    info = result.get("serverInfo") if isinstance(result, dict) else None
    return (
        isinstance(info, dict)
        and info.get("backupSnapshotInProgress") is True
        and backup_vacuum.client_copying(config.backup_staging_dir)
    )


def _brainbar_answers_ping(socket_path: Path, timeout_seconds: float) -> bool:
    try:
        response = _brainbar_request(socket_path, {"jsonrpc": "2.0", "id": 2, "method": "ping"}, timeout_seconds)
        return (
            isinstance(response, dict)
            and response.get("id") == 2
            and isinstance(response.get("result"), dict)
            and "error" not in response
        )
    except (OSError, ValueError, RuntimeError):
        return False


def _recycle_hybrid_helper(label: str, command_runner: CommandRunner) -> str:
    """Fail closed unless exactly one matching child belongs to the current daemon."""
    daemon = _launchd_process_state(label, command_runner)
    if daemon is None:
        return "recycle_helper_skipped:daemon_pid_unknown"
    daemon_pid = daemon[0]
    expected_socket = f"/tmp/brainbar-hybrid-{daemon_pid}.sock"

    def matches(line: str) -> int | None:
        try:
            pid, ppid, command = line.strip().split(None, 2)
            args = shlex.split(command)
            module = args.index("-m")
            socket_arg = args.index("--socket-path")
            if (
                int(ppid) == daemon_pid
                and args[module + 1] == "brainlayer.brainbar_hybrid_helper"
                and args[socket_arg + 1] == expected_socket
                and int(pid) > 1
            ):
                return int(pid)
        except (ValueError, IndexError):
            pass
        return None

    processes = command_runner(["ps", "-axo", "pid=,ppid=,command="])
    if _command_returncode(processes):
        return "recycle_helper_skipped:process_list_failed"
    candidates = [pid for line in _command_stdout(processes).splitlines() if (pid := matches(line))]
    if len(candidates) != 1:
        return "recycle_helper_skipped:child_not_unique"
    pid = candidates[0]
    # Revalidate immediately before signalling; never fall back to a daemon restart
    # when a responsive daemon's child has already exited or changed ownership.
    current = command_runner(["ps", "-p", str(pid), "-o", "pid=,ppid=,command="])
    if _command_returncode(current) or matches(_command_stdout(current)) != pid:
        return "recycle_helper_skipped:child_changed"
    current_daemon = _launchd_process_state(label, command_runner)
    if current_daemon is None or current_daemon[0] != daemon_pid:
        return "recycle_helper_skipped:daemon_changed"
    outcome = command_runner(["kill", "-TERM", str(pid)])
    return f"recycle_helper{'_failed' if _command_returncode(outcome) else ''}:{pid}"


def _canary_text(response: Any) -> tuple[bool, str]:
    if not isinstance(response, dict):
        return False, "BrainBar response is not a JSON object"
    if response.get("error"):
        return False, str(response["error"])
    result = response.get("result")
    if not isinstance(result, dict):
        return False, "BrainBar response missing a result object"
    content = result.get("content")
    if not isinstance(content, list):
        return False, "BrainBar result missing a content array"
    if not content:
        return False, "BrainBar result returned an empty content array"
    if any(not isinstance(item, dict) or item.get("type") != "text" for item in content):
        return False, "BrainBar result contains malformed content"
    text_items = [item.get("text") for item in content]
    if any(not isinstance(item, str) for item in text_items):
        return False, "BrainBar result contains malformed text content"
    text = "\n".join(text_items)
    if result.get("isError"):
        return False, text or "BrainBar returned isError=true"
    return True, text


_EMBED_FAILURE_NOTICE = re.compile(r"Search mode: FTS fallback \((embed_error:[A-Za-z0-9_.]+)\)")


def _canary_embed_failure(text: str, result: Any = None) -> str | None:
    """`embed_error:<Class>` when the hybrid path answered without a query vector, else None.

    Timeouts and a busy embedder are not model failures and do not count. The helper reports the
    reason in structuredContent; BrainBar also prints it as a notice in the text.
    """
    structured = result.get("structuredContent") if isinstance(result, dict) else None
    if isinstance(structured, dict) and structured.get("search_mode") == "fts_fallback":
        reason = structured.get("fallback_reason")
        if isinstance(reason, str) and reason.startswith("embed_error"):
            return reason
    match = _EMBED_FAILURE_NOTICE.search(text or "")
    return match.group(1) if match else None


def _canary_helper_streak(state: dict[str, Any], route: Any) -> int:
    """Return the streak only on an error. Warmup and unknown routes give no evidence."""
    if not isinstance(route, dict):
        return 0
    server, reason = route.get("s"), route.get("why")
    if server == "h" or (server == "l" and reason in ("empty_results", "helper_no_limits")):
        state.pop("canary_helper_failures", None)
    elif server == "l" and reason == "helper_error":
        previous = state.get("canary_helper_failures")
        failures = 1 + (max(0, previous) if type(previous) is int else 0)
        state["canary_helper_failures"] = failures
        return failures
    return 0


def _canary_count(text: str, result: Any = None) -> int | None:
    # structuredContent or counted ``- ID:`` rows (#1069); the old unanchored ``N of M shown``
    # match missed every compact answer and could read a header quoted inside a preview.
    count = search_result_count(text, result)
    if count is not None:
        return count
    match = re.search(r"Found\s+(\d+)\s+results?", text)
    if match:
        return int(match.group(1))
    return 1 if text.strip() else 0


def _previous_heal_failures(state: dict[str, Any]) -> dict[str, int]:
    raw_failures = state.get("heal_failures")
    if not isinstance(raw_failures, dict):
        return {}
    failures: dict[str, int] = {}
    for key, count in raw_failures.items():
        if not isinstance(key, str):
            continue
        if isinstance(count, dict):
            raw_count = count.get("count")
        else:
            raw_count = count
        if not isinstance(raw_count, int):
            continue
        failures[key] = max(0, raw_count)
    return failures


def _previous_tripped_heals(state: dict[str, Any]) -> set[str]:
    raw = state.get("heal_tripped")
    return {str(item) for item in raw} if isinstance(raw, list) else set()


def _heal_key(label: str, issue_code: str) -> str:
    return f"{label}:{issue_code}"


def _heal_notification_message(action: str, issue_code: str, details: dict[str, Any]) -> str:
    lock_holder = details.get("lock_holder")
    if isinstance(lock_holder, dict):
        pid = lock_holder.get("pid")
        command = lock_holder.get("command") or "<unknown>"
        return f"{action} for {issue_code}: holder pid={pid} command={command}"
    return f"{action} for {issue_code}"


@dataclass(frozen=True)
class _StoreHold:
    reason: str
    message: str


def _store_hold(path: Path) -> _StoreHold | None:
    # is_file() can hide permission errors as absence. Keep the error kind without the private path.
    try:
        mode = path.expanduser().stat().st_mode
    except FileNotFoundError:
        return _StoreHold(
            "store_missing",
            "the store file is missing; BrainBar is not restarted, because it would start an empty one.",
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return _StoreHold(
            "store_inaccessible",
            f"BrainBar is not restarted because the store could not be checked ({type(exc).__name__}).",
        )
    if stat.S_ISREG(mode):
        return None
    kind = "a folder" if stat.S_ISDIR(mode) else "a special file"
    return _StoreHold("store_not_file", f"BrainBar is not restarted because the store path points to {kind}.")


def _apply_heals(
    *,
    result: HealthCheckResult,
    issue_labels: dict[str, tuple[str, Path]],
    issue_details: dict[str, dict[str, Any]] | None = None,
    previous_failures: dict[str, int],
    previous_tripped: set[str],
    store_hold: _StoreHold | None = None,
    config: HealthCheckConfig,
    command_runner: CommandRunner,
) -> tuple[dict[str, int], set[str]]:
    brainbar_labels = {"com.brainlayer.brainbar", config.brainbar_daemon_label}
    held_keys = {
        _heal_key(label, code)
        for code, (label, _) in issue_labels.items()
        if label in brainbar_labels and any(issue.code == code for issue in result.issues)
    }
    with _brainbar_heal_custody(config.heal and bool(held_keys)) as acquired:
        return _apply_heals_with_custody(
            result=result,
            issue_labels=issue_labels,
            update_holds=held_keys if not acquired else set(),
            issue_details=issue_details,
            previous_failures=previous_failures,
            previous_tripped=previous_tripped,
            store_hold=store_hold,
            config=config,
            command_runner=command_runner,
        )


@contextmanager
def _brainbar_heal_custody(required: bool) -> Iterator[bool]:
    if not required:
        yield True
        return
    root = Path(os.environ.get("BRAINBAR_UPDATE_ROOT") or Path.home() / "Library/Application Support/BrainBar")
    try:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        custody = (root / "update-custody.lock").open("a")
    except OSError as exc:
        logger.warning("BrainBar heal deferred: update custody unavailable (%s)", type(exc).__name__)
        yield False
        return
    with custody:
        try:
            # Hold through launchctl completion; never unlink this shared updater lock.
            fcntl.flock(custody, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info("BrainBar heal deferred: update custody held")
            yield False
            return
        except OSError as exc:
            logger.warning("BrainBar heal deferred: update custody unavailable (%s)", type(exc).__name__)
            yield False
            return
        yield True


def _apply_heals_with_custody(
    *,
    result: HealthCheckResult,
    issue_labels: dict[str, tuple[str, Path]],
    update_holds: set[str] | None = None,
    issue_details: dict[str, dict[str, Any]] | None = None,
    previous_failures: dict[str, int],
    previous_tripped: set[str],
    store_hold: _StoreHold | None = None,
    config: HealthCheckConfig,
    command_runner: CommandRunner,
) -> tuple[dict[str, int], set[str]]:
    issue_details = issue_details or {}
    current_issue_codes = {issue.code for issue in result.issues}
    heal_failures: dict[str, int] = {}
    tripped = set(previous_tripped)
    bootstrap_issue_codes = {
        "watch_unloaded",
        "drain_unloaded",
        "health_check_unloaded",
        "hotlane_unloaded",
        "observability_unloaded",
    }
    for issue_code, (label, _plist_path) in issue_labels.items():
        if issue_code in current_issue_codes:
            key = _heal_key(label, issue_code)
            heal_failures[key] = previous_failures.get(key, 0) + 1
            # A missing label can end the count without clearing its trip. A new restart
            # episode must pass the safety checks again. Custody holds freeze the budget.
            if (
                key not in previous_failures
                and issue_code not in bootstrap_issue_codes
                and not (update_holds and key in update_holds)
            ):
                tripped.discard(key)
        else:
            tripped.discard(_heal_key(label, issue_code))
    if not config.heal:
        return heal_failures, tripped
    if not isinstance(command_runner, _HealCommands):
        command_runner = _HealCommands(command_runner, config, result, lambda: datetime.now(UTC))
    threshold = max(1, config.heal_min_consecutive_failures)
    breaker_limit = max(threshold, config.heal_circuit_breaker_limit)
    for issue_code, (label, plist_path) in issue_labels.items():
        if label in RETIRED_ENRICHMENT_LABELS:
            continue
        key = _heal_key(label, issue_code)
        consecutive_failures = heal_failures.get(key, 0)
        details = issue_details.get(issue_code, {})
        heal_context: dict[str, Any] = {}
        recycle_helper = False
        needs_store = consecutive_failures and issue_code in STORE_DEPENDENT_HEALS
        if needs_store and store_hold is None:
            # The store may have disappeared during the canary. Never release a hold within this check.
            store_hold = _store_hold(config.db_path)
        if needs_store and store_hold is not None:
            # No restart brings the store back, and restarting BrainBar could create an empty one. An earlier
            # trip or count must not outlive the absence: the first failing round after the return repairs.
            if consecutive_failures >= threshold:
                hold = {"label": label, "issue_code": issue_code, "consecutive_failures": consecutive_failures}
                _record_heal_hold(
                    result,
                    f"heal_backoff:{label}:{issue_code}:{store_hold.reason}",
                    {"_type": "heal_backoff", **hold, **details, "reason": store_hold.reason},
                )
            tripped.discard(key)
            heal_failures[key] = min(consecutive_failures, threshold - 1)
            continue
        if (update_holds and key in update_holds) or label in command_runner.deferred:
            # Both holds preserve the pre-tick budget without undoing a missing-store reset.
            if key in previous_failures:
                heal_failures[key] = previous_failures[key]
            else:
                heal_failures.pop(key, None)
            continue
        if consecutive_failures >= threshold and key not in tripped:
            hold = {"label": label, "issue_code": issue_code, "consecutive_failures": consecutive_failures}
            canary_failed = issue_code == "brain_search_canary_failed"
            daemon_answers = canary_failed and _brainbar_answers_ping(config.socket_path, config.socket_timeout_seconds)
            recycle_helper = daemon_answers and bool(details.get("timeout"))
            if issue_code not in bootstrap_issue_codes and not recycle_helper:
                process = _launchd_process_state(label, command_runner)
                if process is not None and _state_is_uninterruptible(process[1]):
                    pid, process_state = process
                    action = f"heal_backoff:{label}:{issue_code}:pid={pid}:state={process_state}"
                    _record_heal_hold(
                        result,
                        action,
                        {"_type": "heal_backoff", **hold, "pid": pid, "process_state": process_state, **details},
                    )
                    # A deliberate hold is not a failed heal; retain the pre-tick budget.
                    heal_failures[key] = previous_failures.get(key, 0)
                    continue
            if canary_failed:
                # Under memory pressure a restart drops every in-flight request and forces a cold
                # ~2.7 GB helper reload, live daemon or not. An unreadable level keeps the restart.
                level, unreadable = _memory_pressure_level(command_runner)
                heal_context = {"memory_pressure_level": level, "ping_ok": daemon_answers}
                if daemon_answers and not recycle_helper and _backup_in_progress(config):
                    action = f"heal_backoff:{label}:{issue_code}:backup_in_progress"
                    _record_heal_hold(
                        result,
                        action,
                        {"_type": "heal_backoff", **hold, **heal_context, **details, "reason": "backup_in_progress"},
                    )
                    heal_failures[key] = previous_failures.get(key, 0)
                    continue
                if level is not None and level >= HEAL_BACKOFF_MEMORY_PRESSURE_LEVEL:
                    action = f"heal_backoff:{label}:{issue_code}:pressure={level}"
                    _record_heal_hold(result, action, {"_type": "heal_backoff", **hold, **heal_context, **details})
                    heal_failures[key] = previous_failures.get(key, 0)
                    continue
                if level is None:
                    unavailable = f"heal_pressure_unavailable:{label}:{issue_code}:{unreadable}"
                    if unavailable not in result.actions:
                        result.actions.append(unavailable)
        if consecutive_failures >= threshold:
            action = ""
            if issue_code in bootstrap_issue_codes:
                action = _bootstrap_if_absent(label, plist_path, command_runner)
            elif consecutive_failures < breaker_limit:
                action = (
                    _recycle_hybrid_helper(label, command_runner)
                    if recycle_helper
                    else _kickstart(label, command_runner)
                )
            if label in command_runner.deferred:
                # A held action is neither an attempt nor a breaker trip.
                if key in previous_failures:
                    heal_failures[key] = previous_failures[key]
                else:
                    heal_failures.pop(key, None)
                continue
            if action.startswith("bootstrap:"):
                tripped.discard(key)
                heal_failures.pop(key, None)
                if consecutive_failures >= breaker_limit:
                    if action not in result.actions:
                        result.actions.append(action)
                    continue
        if consecutive_failures >= breaker_limit:
            if key not in tripped:
                tripped.add(key)
                result.actions.append(f"heal_escalation:{label}:{issue_code}")
                _emit_heal_event(
                    {
                        "_type": "heal_escalation",
                        "label": label,
                        "issue_code": issue_code,
                        "consecutive_failures": consecutive_failures,
                        **details,
                    }
                )
                message = (
                    _heal_notification_message(label, issue_code, details)
                    if details
                    else f"{label} {issue_code} failed repeatedly"
                )
                _log_health_event(f"heal:{issue_code}", message, timestamp=result.checked_at)
            continue
        if consecutive_failures >= threshold:
            if action not in result.actions:
                result.actions.append(action)
                _emit_heal_event(
                    {
                        "_type": "heal",
                        "label": label,
                        "issue_code": issue_code,
                        "action": action,
                        "consecutive_failures": consecutive_failures,
                        **heal_context,
                        **details,
                    }
                )
                context_fields = "".join(f"{name}={value} " for name, value in heal_context.items())
                _log_health_event(
                    f"heal:{issue_code}",
                    f"heal action label={label} issue={issue_code} "
                    f"consecutive_failures={consecutive_failures} action={action}; "
                    f"{context_fields}{_heal_notification_message(action, issue_code, details)}",
                    timestamp=result.checked_at,
                )
    return heal_failures, tripped


def _path_age_seconds(path: Path, now: datetime) -> float | None:
    try:
        return max(0.0, now.timestamp() - path.expanduser().stat().st_mtime)
    except OSError:
        return None


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _jsonl_backup_attempt_time(payload: dict[str, Any]) -> datetime | None:
    raw_attempted_at = payload.get("attempted_at")
    if isinstance(raw_attempted_at, str) and raw_attempted_at:
        try:
            attempted_at = datetime.fromisoformat(raw_attempted_at.replace("Z", "+00:00"))
        except ValueError:
            return None
        if attempted_at.tzinfo is None:
            return None
        return attempted_at.astimezone(UTC)

    artifact = payload.get("archive")
    pattern = r"claude-jsonl-(\d{4}-\d{2}-\d{2})\.tar\.gz$"
    if not isinstance(artifact, str):
        artifact = payload.get("snapshot")
        pattern = r"(?:^|/)(\d{4}-\d{2}-\d{2})\.db\.(?:gz|zst(?:\.age)?)$"
    if not isinstance(artifact, str):
        return None
    legacy_date = re.search(pattern, artifact)
    if legacy_date is None:
        return None
    try:
        # Legacy artifact names carry only the date, while launchd schedules
        # 05:00 in the producer machine's local timezone. Interpret that date at
        # the local scheduled hour; every new receipt has an exact attempted_at.
        scheduled_local = datetime.fromisoformat(f"{legacy_date.group(1)}T05:00:00")
        return scheduled_local.astimezone(UTC)
    except ValueError:
        return None


def inspect_jsonl_backup_health(
    log_path: Path,
    *,
    now: datetime,
    max_age_seconds: int,
    absence_alert_nights: int = DEFAULT_JSONL_BACKUP_ABSENCE_ALERT_NIGHTS,
) -> tuple[JsonlBackupHealth, HealthIssue | None]:
    """Classify the latest durable backup attempt from an independent process."""
    resolved = log_path.expanduser()
    try:
        lines = [line for line in resolved.read_text(encoding="utf-8").splitlines() if line.strip()]
    except FileNotFoundError:
        status = JsonlBackupHealth(state="missing", detail=f"attempt log does not exist: {resolved}")
        return status, HealthIssue("jsonl_backup_attempt_missing", "critical", status.detail)
    except OSError as exc:
        status = JsonlBackupHealth(state="invalid", detail=f"attempt log unreadable: {resolved}: {exc}")
        return status, HealthIssue("jsonl_backup_attempt_invalid", "critical", status.detail)

    if not lines:
        status = JsonlBackupHealth(state="missing", detail=f"attempt log is empty: {resolved}")
        return status, HealthIssue("jsonl_backup_attempt_missing", "critical", status.detail)
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        status = JsonlBackupHealth(state="invalid", detail=f"latest attempt receipt is malformed JSON: {exc}")
        return status, HealthIssue("jsonl_backup_attempt_invalid", "critical", status.detail)
    if not isinstance(payload, dict):
        status = JsonlBackupHealth(state="invalid", detail="latest attempt receipt is not a JSON object")
        return status, HealthIssue("jsonl_backup_attempt_invalid", "critical", status.detail)

    attempted_at = _jsonl_backup_attempt_time(payload)
    raw_status = payload.get("status")
    backup_status = raw_status if isinstance(raw_status, str) else None
    verified = payload.get("verified") if isinstance(payload.get("verified"), bool) else None
    archive = payload.get("archive") if isinstance(payload.get("archive"), str) else None
    if attempted_at is None:
        status = JsonlBackupHealth(
            state="invalid",
            status=backup_status,
            verified=verified,
            archive=archive,
            detail="latest attempt receipt has no valid timezone-aware attempted_at or legacy archive date",
        )
        return status, HealthIssue("jsonl_backup_attempt_invalid", "critical", status.detail)

    normalized_now = now.astimezone(UTC) if now.tzinfo is not None else now.replace(tzinfo=UTC)
    age_seconds = max(0.0, (normalized_now - attempted_at).total_seconds())
    consecutive_nights_without_attempt = int(age_seconds // (24 * 60 * 60))
    common = {
        "status": backup_status,
        "attempted_at": attempted_at.isoformat(),
        "age_seconds": age_seconds,
        "consecutive_nights_without_attempt": consecutive_nights_without_attempt,
        "verified": verified,
        "archive": archive,
    }
    # 2026-09-09 incident: only 2026-06-14 lacked a durable attempt receipt.
    # The 22 July bundles were uploaded and verified before retention later
    # pruned them, so this alarm measures receipt absence, never survivor loss.
    if consecutive_nights_without_attempt >= max(2, absence_alert_nights):
        threshold_nights = max(2, absence_alert_nights)
        detail = (
            "no durable JSONL backup attempt receipt for multiple nights: "
            f"attempted_at={attempted_at.isoformat()} "
            f"consecutive_nights={consecutive_nights_without_attempt} "
            f"threshold_nights={threshold_nights} status={backup_status}"
        )
        status = JsonlBackupHealth(state="stale", detail=detail, **common)
        return status, HealthIssue("jsonl_backup_attempt_absent_multiple_nights", "critical", detail)
    if age_seconds > max_age_seconds:
        detail = (
            f"latest JSONL backup attempt is stale: attempted_at={attempted_at.isoformat()} "
            f"age_seconds={age_seconds:.0f} threshold_seconds={max_age_seconds} status={backup_status}"
        )
        status = JsonlBackupHealth(state="stale", detail=detail, **common)
        return status, HealthIssue("jsonl_backup_attempt_stale", "critical", detail)

    if backup_status == "no-op" and verified is True:
        return JsonlBackupHealth(
            state="no_op", detail=str(payload.get("message") or "legitimate no-op"), **common
        ), None
    if backup_status == "created" and verified is True:
        return JsonlBackupHealth(state="verified_bundle", **common), None
    if backup_status == "uploaded" and verified is True and payload.get("uploaded") is True:
        return JsonlBackupHealth(state="verified_bundle", **common), None

    error = payload.get("error") or payload.get("verification_error") or "unverified terminal result"
    detail = f"latest JSONL backup attempt failed: status={backup_status} error={error}"
    status = JsonlBackupHealth(state="failed", detail=detail, **common)
    return status, HealthIssue("jsonl_backup_attempt_failed", "critical", detail)


def _t3_health_issue(payload: dict[str, Any]) -> HealthIssue | None:
    """Turn the T3 adapter's durable health snapshot into a check issue."""
    if not payload.get("alerting"):
        return None
    reasons = payload.get("alert_reasons")
    reason_text = ", ".join(str(reason) for reason in reasons if reason) if isinstance(reasons, list) else "unknown"
    failures = payload.get("failures")
    failure_text = ""
    if isinstance(failures, list) and failures:
        latest = failures[-1]
        if isinstance(latest, dict):
            failure_text = f" ({latest.get('message') or latest.get('code') or 'reader failure'})"
    return HealthIssue(
        "t3_ingest_unhealthy",
        "critical",
        f"T3 ingestion health alert: {reason_text}{failure_text}",
    )


def _pause_sentinel_state(config: HealthCheckConfig, now: datetime) -> tuple[dict[str, Any], bool, bool]:
    return pause_sentinel_state(config.pause_sentinel_path, now)


def _source_recent(
    config: HealthCheckConfig,
    now: datetime,
    window_seconds: int,
    *,
    deadline_at: float | None = None,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> bool:
    import glob

    def scan() -> bool:
        cutoff = now.timestamp() - window_seconds
        for pattern in config.source_jsonl_globs:
            for raw_path in glob.iglob(str(Path(pattern).expanduser()), recursive=True):
                try:
                    if Path(raw_path).stat().st_mtime >= cutoff:
                        return True
                except OSError:
                    continue
        return False

    if deadline_at is None:
        return scan()

    remaining = deadline_at - monotonic_fn()
    if remaining <= 0:
        raise HealthCheckDeadlineExceeded("health-check deadline exceeded during source_recent")

    completed = threading.Event()
    outcome: dict[str, Any] = {}

    def bounded_scan() -> None:
        try:
            outcome["value"] = scan()
        except Exception as exc:
            outcome["error"] = exc
        finally:
            completed.set()

    threading.Thread(target=bounded_scan, name="brainlayer-health-source-scan", daemon=True).start()
    if not completed.wait(timeout=remaining):
        raise HealthCheckDeadlineExceeded("health-check deadline exceeded during source_recent")
    if error := outcome.get("error"):
        raise error
    return bool(outcome.get("value", False))


def _queue_stats(queue_dir: Path, now: datetime) -> tuple[int, int, float | None]:
    count = 0
    total_bytes = 0
    oldest: float | None = None
    try:
        paths = list(queue_dir.expanduser().glob("*.jsonl"))
    except OSError:
        return 0, 0, None
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        count += 1
        total_bytes += stat.st_size
        age = max(0.0, now.timestamp() - stat.st_mtime)
        oldest = age if oldest is None else max(oldest, age)
    return count, total_bytes, oldest


def _legacy_queue_hold_explanation(
    queue_dir: Path,
    expected_count: int,
    *,
    pause_payload: dict[str, Any],
    pause_active: bool,
    queue_is_entirely_enrichment: bool | None = None,
) -> str | None:
    """Explain a historical queue held by an existing maintenance sentinel.

    Match the drain's payload predicate, not its filename-based priority lane.
    Require the second scan to match the measured count so a racing or unreadable
    file cannot make a mixed backlog look safely held.
    """
    if (
        expected_count <= 0
        or not pause_active
        or not pause_applies_to_label(pause_payload, LEGACY_ENRICHMENT_HOLD_LABEL)
    ):
        return None
    if queue_is_entirely_enrichment is None:
        queue_is_entirely_enrichment = _queue_is_entirely_enrichment(queue_dir, expected_count)
    if not queue_is_entirely_enrichment:
        return None
    paused_at = pause_payload.get("paused_at")
    since = str(paused_at)[:10] if isinstance(paused_at, str) and len(paused_at) >= 10 else "an unknown date"
    return f"historical metadata updates held by maintenance sentinel since {since}; drain restart would be a no-op"


def _queue_is_entirely_enrichment(queue_dir: Path, expected_count: int) -> bool:
    return queue_contains_only_enrichment(queue_dir, expected_count)


def _queue_heal_summary(
    *,
    config: HealthCheckConfig,
    result: HealthCheckResult,
    blocking_reason: str | None,
    previous_failures: dict[str, int],
    heal_failures: dict[str, int],
    heal_tripped: set[str],
    backlog_issue_active: bool,
) -> str:
    key = _heal_key(config.drain_label, "queue_backed_up")
    failure_count = heal_failures.get(key, 0)
    if not backlog_issue_active:
        return (
            f"heal=not_attempted heal_failures={failure_count} "
            f"outcome=below auto-heal count {config.queue_auto_heal_count}"
        )
    if blocking_reason is not None:
        return f"heal=skipped heal_failures={previous_failures.get(key, 0)} reason={blocking_reason}"
    if not config.heal:
        return f"heal=not_attempted heal_failures={failure_count} outcome=healing disabled"

    kickstart = f"kickstart:{config.drain_label}"
    if kickstart in result.actions:
        return f"heal=attempted action={kickstart} heal_failures={failure_count} outcome=command issued"

    failed = f"kickstart_failed:{config.drain_label}"
    if failed in result.actions:
        return f"heal=failing action={failed} heal_failures={failure_count} outcome=command failed"

    backoff_prefix = f"heal_backoff:{config.drain_label}:queue_backed_up:"
    for reason, words in (
        ("store_missing", "store missing"),
        ("store_inaccessible", "store cannot be read"),
        ("store_not_file", "store path is not a file"),
    ):
        if f"{backoff_prefix}{reason}" in result.actions:
            return f"heal=skipped heal_failures={failure_count} outcome={words}; no repair until it is back"
    if any(action.startswith(backoff_prefix) for action in result.actions):
        return f"heal=skipped heal_failures={failure_count} outcome=process uninterruptible; backoff active"

    escalation = f"heal_escalation:{config.drain_label}:queue_backed_up"
    if escalation in result.actions:
        return f"heal=failing heal_failures={failure_count} outcome=circuit breaker escalated"
    if key in heal_tripped:
        return f"heal=failing heal_failures={failure_count} outcome=circuit breaker already escalated"

    return (
        f"heal=pending heal_failures={failure_count} "
        f"outcome=waiting for threshold {max(1, config.heal_min_consecutive_failures)}"
    )


def _schedule_heal_if_actionable(
    issue_labels: dict[str, tuple[str, Path]],
    *,
    issue_code: str,
    label: str,
    plist_path: Path,
    blocking_reason: str | None,
) -> None:
    if blocking_reason is None:
        issue_labels[issue_code] = (label, plist_path)


def _report_queue_backlog(
    *,
    config: HealthCheckConfig,
    result: HealthCheckResult,
    state: dict[str, Any],
    queue_count: int,
    queue_bytes: int,
    queue_should_page: bool,
    pause_explanation: str | None,
    heal_blocking_reason: str | None,
    previous_failures: dict[str, int],
    heal_failures: dict[str, int],
    heal_tripped: set[str],
    now: datetime,
) -> dict[str, Any] | None:
    backlog_issue_active = queue_count >= config.queue_auto_heal_count
    if not backlog_issue_active and not queue_should_page:
        return None
    heal_summary = _queue_heal_summary(
        config=config,
        result=result,
        blocking_reason=heal_blocking_reason,
        previous_failures=previous_failures,
        heal_failures=heal_failures,
        heal_tripped=heal_tripped,
        backlog_issue_active=backlog_issue_active,
    )
    if backlog_issue_active:
        for index, issue in enumerate(result.issues):
            if issue.code == "queue_backed_up":
                result.issues[index] = replace(issue, message=f"{issue.message}; {heal_summary}")
                break
    if not queue_should_page:
        return None
    signature = {
        "queue_count": queue_count,
        "queue_bytes": queue_bytes,
        "pause_explanation": pause_explanation,
    }
    if pause_explanation is None or state.get("queue_backlog_notice") != signature:
        _log_health_event(
            "queue_backlog",
            f"queue_count={queue_count} queue_bytes={queue_bytes} {heal_summary}",
            timestamp=now.isoformat(),
        )
    return signature


def _record_queue_notice(state_payload: dict[str, Any], signature: dict[str, Any] | None) -> None:
    if signature is None:
        state_payload.pop("queue_backlog_notice", None)
    else:
        state_payload["queue_backlog_notice"] = signature


def _pending_stores_count(path: Path) -> int:
    try:
        with path.expanduser().open(encoding="utf-8") as pending_stores:
            return sum(1 for line in pending_stores if line.strip())
    except FileNotFoundError:
        return 0


def _plist_for_label(config: HealthCheckConfig, label: str) -> Path:
    if label == config.watch_label:
        return config.watch_plist_path
    if label == config.drain_label:
        return config.drain_plist_path
    if label == config.health_check_label:
        return config.health_check_plist_path
    if label == config.index_label:
        return Path(f"~/Library/LaunchAgents/{label}.plist").expanduser()
    if label == config.hotlane_label:
        return Path(f"~/Library/LaunchAgents/{label}.plist").expanduser()
    if label == config.brainbar_daemon_label:
        return Path(f"~/Library/LaunchAgents/{label}.plist").expanduser()
    return Path(f"~/Library/LaunchAgents/{label}.plist").expanduser()


def run_health_check(
    config: HealthCheckConfig,
    *,
    ps_output_fn: Callable[[], str | None] = _default_ps_output,
    socket_request_fn: SocketRequestFn = send_brainbar_search_canary,
    command_runner: CommandRunner = _default_command_runner,
    now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> HealthCheckResult:
    lock_path = Path(f"{config.state_path.expanduser()}.lock")
    try:
        mkdir_runtime_directory(lock_path.parent)
        lock = lock_path.open("a+")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock.close()
            raise
    except OSError as exc:
        return HealthCheckResult(
            checked_at=now_fn().isoformat(),
            ok=False,
            issues=[HealthIssue("health_check_busy", "critical", f"health-check state lock unavailable: {exc}")],
        )
    try:
        return _run_health_check_locked(
            config,
            ps_output_fn=ps_output_fn,
            socket_request_fn=socket_request_fn,
            command_runner=command_runner,
            now_fn=now_fn,
            monotonic_fn=monotonic_fn,
        )
    finally:
        lock.close()


def _run_health_check_locked(
    config: HealthCheckConfig,
    *,
    ps_output_fn: Callable[[], str | None] = _default_ps_output,
    socket_request_fn: SocketRequestFn = send_brainbar_search_canary,
    command_runner: CommandRunner = _default_command_runner,
    now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> HealthCheckResult:
    started_monotonic = monotonic_fn()
    deadline_at = started_monotonic + max(1.0, config.max_duration_seconds)
    now = now_fn()
    result = HealthCheckResult(checked_at=now.isoformat(), ok=True)
    state = _load_state(config.state_path)
    previous_heal_failures = _previous_heal_failures(state)
    previous_tripped = _previous_tripped_heals(state)
    heal_issue_labels: dict[str, tuple[str, Path]] = {}
    heal_issue_details: dict[str, dict[str, Any]] = {}

    store_hold = _store_hold(config.db_path)

    def add_issue(code: str, severity: str, message: str, *, expected_episode: dict[str, Any] | None = None) -> None:
        event_message = message
        if code == "brain_search_canary_failed" and store_hold is not None:
            # Keep the raw canary detail local. It may repeat the path from an OS error.
            event_message = store_hold.message
            message = f"{store_hold.message} {message}"
            result.canary_status = store_hold.reason
            expected_episode = None
        result.issues.append(HealthIssue(code, severity, message, expected_episode=expected_episode))
        _emit_heal_event(
            {
                "_type": "health_issue_detected",
                "issue_code": code,
                "severity": severity,
                "message": event_message[:500],
            }
        )

    from .supervisor_adapters import adapt_commands

    command_runner = adapt_commands(
        command_runner,
        config.pause_sentinel_path,
        required=(
            config.watch_label,
            config.drain_label,
            config.hotlane_label,
            config.health_check_label,
            config.observability_label,
        ),
        tolerate_unavailable=True,
        discover_ownership=True,
    )
    if error := getattr(command_runner, "control_error", ""):
        add_issue("supervisor_control_unavailable", "critical", f"supervisor control unavailable: {error}")
        if config.heal:
            result.actions.append("heal_failed:supervisor_control_unavailable")

    if state.get("_state_corrupt_now"):
        add_issue("job_state_unknown", "critical", str(state["state_corrupt"]))

    from .job_alerts import active_alerts

    heals = _HealCommands(command_runner, config, result, now_fn)
    if config.heal:
        from .maintenance import MaintenanceAbort, recover_fleet_watchdog_hold

        try:
            recover_fleet_watchdog_hold(
                path=config.pause_sentinel_path.with_name("fleet-watchdog-hold.json"),
                command_runner=heals,
                alert_path=config.job_alert_path,
                on_removed=lambda message: add_issue("maintenance_job_removed", "warning", message),
            )
        except Exception as exc:
            config = replace(config, heal=False)  # Monitor without reviving writers during an owned hold.
            if (
                not isinstance(exc, MaintenanceAbort)
                or exc.detail != "hold-active:com.etanhey.brainlayer-fleet-watchdog"
            ):
                add_issue("watchdog_hold_recovery_failed", "critical", "fleet-watchdog hold recovery failed")

    # A backup deferral alarm whose occurrence ended without another gate run clears here, each
    # tick, so BrainBar's next read of the alert file no longer shows it.
    from .backup_deferral_alarm import sweep as sweep_backup_deferral_alarms

    try:
        sweep_backup_deferral_alarms(alert_file=config.job_alert_path)
    except Exception as exc:  # Never let alarm bookkeeping stop the health check; say so.
        add_issue("backup_deferral_alarm_sweep_failed", "warning", f"{type(exc).__name__}: {exc}")
    from .backup_overdue import clear_if_verified as clear_backup_overdue_alarm

    try:
        clear_backup_overdue_alarm(
            alert_file=config.job_alert_path, db_path=config.db_path, log_path=config.backup_log_path
        )
    except Exception as exc:
        add_issue("backup_overdue_alarm_check_failed", "warning", f"{type(exc).__name__}: {exc}")

    for job, reason in active_alerts(config.job_alert_path).items():
        # Job failures are history, not state: a note that can never light the dot by itself.
        add_issue(f"job_alert_{job}", "warning", reason)

    def evaluate_verdict(state_payload: dict[str, Any]) -> Any:
        """Facts -> verdict; persist its state and the collectors' state. None if the verdict failed."""
        from .health_facts import collect_facts
        from .health_verdict import evaluate

        try:
            facts, collector_state = collect_facts(config, result, state.get("verdict_collectors"), now)
            verdict = evaluate(facts, prior=state.get("verdict"))
        except Exception as exc:  # The legacy issue-driven badge below stays visible instead.
            add_issue("verdict_failed", "critical", f"outcome verdict could not be evaluated: {exc}")
            return None
        state_payload["verdict"] = verdict.state
        state_payload["verdict_collectors"] = collector_state
        return verdict

    def publish_badge_state(verdict: Any = None) -> None:
        if config.badge_state_path is None:
            return
        from .badge_state import build_badge_state_document, write_badge_state

        try:
            document = build_badge_state_document(result, now=now_fn(), verdict=verdict)
            write_badge_state(config.badge_state_path, document)
        except (OSError, ValueError) as exc:
            add_issue("badge_state_write_failed", "critical", f"badge state write failed: {exc}")
            try:
                config.badge_state_path.expanduser().unlink(missing_ok=True)
            except OSError as invalidate_exc:
                add_issue(
                    "badge_state_invalidation_failed",
                    "critical",
                    f"failed badge state could not be invalidated: {invalidate_exc}",
                )

    def finish_slow(stage: str, message: str) -> HealthCheckResult:
        result.slow_check = True
        result.slow_check_stage = stage
        result.duration_seconds = max(0.0, monotonic_fn() - started_monotonic)
        add_issue("slow_check", "critical", message)
        if state.get("state_corrupt") and not state.get("_state_corrupt_now"):
            add_issue("job_state_unknown", "critical", str(state["state_corrupt"]))
        prior_jobs = state.get("job_lifecycle", {})
        if not isinstance(prior_jobs, dict):
            prior_jobs = {}
        for message in job_escalations(prior_jobs):
            add_issue("job_failure", "critical", message)
        state_payload: dict[str, Any] = dict(state)
        state_payload.pop("_state_corrupt_now", None)
        state_payload["ts"] = now.isoformat()
        state_payload["slow_check"] = True
        state_payload["slow_check_stage"] = stage
        state_payload["duration_seconds"] = result.duration_seconds
        verdict = evaluate_verdict(state_payload)
        _write_state(config.state_path, state_payload)
        result.ok = False
        publish_badge_state(verdict)
        return result

    def deadline_reached(stage: str) -> HealthCheckResult | None:
        if monotonic_fn() < deadline_at:
            return None
        return finish_slow(stage, f"health-check exceeded {config.max_duration_seconds:.0f}s during {stage}")

    result.jsonl_backup, jsonl_backup_issue = inspect_jsonl_backup_health(
        config.jsonl_backup_log_path,
        now=now,
        max_age_seconds=config.jsonl_backup_max_age_seconds,
        absence_alert_nights=config.jsonl_backup_absence_alert_nights,
    )
    if jsonl_backup_issue is not None:
        add_issue(jsonl_backup_issue.code, jsonl_backup_issue.severity, jsonl_backup_issue.message)
    result.session_coverage, due = session_coverage.read_nightly(
        config.session_coverage_path, config.jsonl_backup_log_path
    )
    coverage_gaps, result.session_coverage_notes = session_coverage.judge(result.session_coverage, now=now, due=due)
    if coverage_gaps:
        add_issue(session_coverage.GAP_CODE, "critical", "; ".join(coverage_gaps))

    t3_health = _load_json(config.t3_health_path)
    result.t3_health = t3_health or None
    if t3_issue := _t3_health_issue(t3_health):
        add_issue(t3_issue.code, t3_issue.severity, t3_issue.message)

    ps_output = ps_output_fn()
    lock_holder = None
    if ps_output is None:
        add_issue(
            "process_snapshot_failed",
            "critical",
            "could not read the process table; daemon liveness and writer ownership were not evaluated",
        )
    else:
        home = config.agent_home or Path.home()
        census = unindexed_agents(
            ps_output,
            home=home,
            watch_roots=[root.resolved_path for root in default_watch_roots(home)],
            process_starts=ps_process_starts(command_runner),
        )
        result.unindexed_agents, result.agent_census_incomplete = census.found, census.incomplete
        if census.incomplete:
            add_issue(
                "agent_census_incomplete",
                "warning",
                "known-agent census incomplete this check for "
                + ", ".join(census.incomplete)
                + " (process start time unknown or transcript scan cut short); their last measured state holds",
            )
        if result.unindexed_agents:
            add_issue(
                "unindexed_agent_running",
                "warning",
                "an agent BrainLayer does not index is running: " + "; ".join(result.unindexed_agents),
            )
        lock_holder = _read_writer_lock_holder(config.db_path, ps_output)
        result.lock_holder = lock_holder
        hotlane_processes = parse_hotlane_processes(ps_output)
        result.hotlane_running = bool(hotlane_processes)
        if not hotlane_processes:
            add_issue("hotlane_dead", "critical", "hotlane BrainBar embedding daemon is not running")
            heal_issue_labels["hotlane_dead"] = (
                config.hotlane_label,
                _plist_for_label(config, config.hotlane_label),
            )
        else:
            result.backlog_batch = min(process.backlog_batch for process in hotlane_processes)
            if any(process.backlog_batch <= 0 for process in hotlane_processes):
                add_issue("hotlane_backlog_disabled", "critical", "--backlog-batch is 0; embeddings will not drain")
                heal_issue_labels["hotlane_backlog_disabled"] = (
                    config.hotlane_label,
                    _plist_for_label(config, config.hotlane_label),
                )

    previous_missing = state.get("missing_vectors")
    result.previous_missing_vectors = (
        previous_missing if type(previous_missing) is int and previous_missing >= 0 else None
    )
    # Reserve a canary plus an equally budgeted recovery ping and finalization.
    read_deadline_at = deadline_at - 2 * config.socket_timeout_seconds - 1
    try:
        prior_scan = state.get("missing_embedding_scan", {})
        cursor = prior_scan.get("cursor") if isinstance(prior_scan, dict) else None
        cursor = cursor if type(cursor) is int and -(2**63) <= cursor < 2**63 else None
        result.missing_embedding_scan = sample_missing_embeddings(
            config.db_path,
            now=now,
            cursor=cursor,
            page_size=config.missing_embedding_page_size,
            max_pages=config.missing_embedding_max_pages,
            instruction_limit=config.missing_embedding_instruction_limit,
            deadline_at=read_deadline_at,
            monotonic_fn=monotonic_fn,
        )
        if result.missing_embedding_scan.completeness == "complete":
            result.missing_vectors = result.missing_embedding_scan.missing
    except sqlite3.OperationalError as exc:
        # Stable codes for BrainBar's vector notice; the exception text stays in the issue message.
        result.missing_embedding_scan = MissingEmbeddingScan(reason="sql_error")
        add_issue(
            "missing_embeddings_count_failed",
            "warning" if _text_has_sqlite_busy_signal(exc) else "critical",
            f"could not count missing embeddings: {exc}",
        )
    except Exception as exc:
        result.missing_embedding_scan = MissingEmbeddingScan(reason="unexpected")
        add_issue(
            "missing_embeddings_count_failed",
            "critical",
            f"could not count missing embeddings: {exc}",
        )
    scan = result.missing_embedding_scan
    state["missing_embedding_scan"] = asdict(scan)
    # Keep budget reasons aligned with BrainBarVectorScan.routinePartial in
    # brain-bar/Sources/BrainBar/Dashboard/ObservabilityView.swift.
    routine_partial = (
        scan.completeness == "partial"
        and scan.scanned > 0
        and scan.reason in {"instruction_limit", "time_limit", "page_limit", "window_end"}
    )
    if scan.completeness != "complete" and not routine_partial:
        add_issue(
            "missing_embeddings_scan_incomplete",
            "warning",
            "The vector check could not finish. The current backlog is not verified by this check.",
        )
    if scan.completeness != "complete" and scan.missing:
        add_issue(
            "missing_embeddings_backlog",
            "warning",
            f"At least {scan.missing:,} checked {'chunk is' if scan.missing == 1 else 'chunks are'} waiting for vectors. "
            "See Vector backlog for the latest full count.",
        )

    result.fast_search_note = _fast_search_note(
        config.db_path,
        deadline_at=read_deadline_at,
        monotonic_fn=monotonic_fn,
    )

    result.project_name_note, result.private_project_names = project_note(
        config.db_path,
        state,
        now,
        private=config.private_projects,
        deadline=min(read_deadline_at, monotonic_fn() + 0.25),
        clock=monotonic_fn,
    )
    hotlane_sample_advanced, hotlane_progressed = _hotlane_progress_sample(state, result.missing_vectors, now)
    if hotlane_progressed:
        for issue_code in ("missing_embeddings_climbing", "missing_embeddings_not_draining"):
            key = _heal_key(config.hotlane_label, issue_code)
            previous_heal_failures.pop(key, None)
            previous_tripped.discard(key)

    stalled_ticks = 0
    if result.missing_vectors is not None:
        if result.previous_missing_vectors is not None:
            prior_stalled_ticks = state.get("stalled_ticks", 0)
            if type(prior_stalled_ticks) is not int or prior_stalled_ticks < 0:
                prior_stalled_ticks = 0
            if result.missing_vectors > result.previous_missing_vectors:
                add_issue(
                    "missing_embeddings_climbing",
                    "warning",
                    f"missing embeddings increased {result.previous_missing_vectors} -> {result.missing_vectors}",
                )
                stalled_ticks = 0
            elif result.missing_vectors == result.previous_missing_vectors and result.missing_vectors > 0:
                stalled_ticks = prior_stalled_ticks + int(hotlane_sample_advanced)
                if stalled_ticks >= config.max_stalled_ticks:
                    add_issue(
                        "missing_embeddings_not_draining",
                        "warning",
                        f"missing embeddings stayed at {result.missing_vectors} for {stalled_ticks} checks",
                    )
    result.stalled_ticks = stalled_ticks
    if (
        hotlane_sample_advanced
        and result.missing_vectors
        and state["hotlane_stalled_ticks"] >= max(1, config.max_stalled_ticks)
    ):
        # One issue key spans rise/flat alternation, so heal thresholds cannot reset each tick.
        if not any(issue.code == "missing_embeddings_not_draining" for issue in result.issues):
            add_issue(
                "missing_embeddings_not_draining",
                "warning",
                "missing embeddings have not decreased across spaced checks",
            )
        heal_issue_labels["missing_embeddings_not_draining"] = (
            config.hotlane_label,
            _plist_for_label(config, config.hotlane_label),
        )

    canary_started = monotonic_fn()
    try:
        response = socket_request_fn(config.socket_path, config.canary_query, config.socket_timeout_seconds)
        canary_success, text = _canary_text(response)
        embed_failure = _canary_embed_failure(text, response.get("result")) if canary_success else None
        route = response["result"].get("_meta") if canary_success else None
        failures = _canary_helper_streak(state, route)
        if embed_failure:
            # The helper answered, but only lexically: its embedding model could not encode.
            # Loud (search check red) but not healed: restarting BrainBar cannot fix a model.
            result.canary_latency_seconds = max(0.0, monotonic_fn() - canary_started)
            result.canary_result_count = _canary_count(text, response.get("result"))
            result.canary_ok = False
            result.canary_status = "embed_failed"
            add_issue(
                "brain_search_canary_embed_failed",
                "critical",
                f"BrainBar brain_search canary ran without vectors: {embed_failure}",
            )
        elif canary_success:
            result.canary_latency_seconds = max(0.0, monotonic_fn() - canary_started)
            result.canary_result_count = _canary_count(text, response.get("result"))
            result.canary_ok = True
            # This is request liveness, not recall quality: a well-formed empty search
            # proves the request path worked without claiming the corpus should match.
            result.canary_status = "results" if (result.canary_result_count or 0) > 0 else "empty"
            # A cut with no rows contains only a notice, which the legacy text fallback counts as a hit.
            if (
                isinstance(route, dict)
                and route.get("s") == "l"
                and route.get("cut") in ("time_limit", "database_error")
            ):
                if not search_result_count(text, response["result"]):
                    result.canary_result_count = 0
                    result.canary_ok = False
                    result.canary_status = "retrieval_failed"
                    add_issue(
                        "brain_search_canary_failed",
                        "critical",
                        "BrainBar stopped searching before returning any rows.",
                    )
            if failures:
                from .health_verdict import Thresholds

                if failures >= Thresholds().canary_red_failures:
                    if result.canary_ok:
                        result.canary_status = "helper_failed"
                    add_issue(
                        "brain_search_canary_helper_failed",
                        "critical",
                        "The search helper keeps failing. BrainBar answered from its own database."
                        if result.canary_ok
                        else "The search helper keeps failing.",
                    )
        else:
            result.canary_ok = False
            result.canary_status = "retrieval_failed"
            error = response.get("error") if isinstance(response, dict) else None
            data = error.get("data") if isinstance(error, dict) else None
            episode = data.get("expected_episode") if isinstance(data, dict) else None
            add_issue(
                "brain_search_canary_failed",
                "critical",
                f"BrainBar brain_search canary retrieval failed: {text[:240]}",
                expected_episode=episode if isinstance(episode, dict) else None,
            )
            heal_issue_labels["brain_search_canary_failed"] = (
                config.brainbar_daemon_label,
                _plist_for_label(config, config.brainbar_daemon_label),
            )
    except Exception as exc:
        result.canary_ok = False
        result.canary_status = "transport_failed"
        add_issue("brain_search_canary_failed", "critical", f"BrainBar brain_search canary failed: {exc}")
        heal_issue_labels["brain_search_canary_failed"] = (
            config.brainbar_daemon_label,
            _plist_for_label(config, config.brainbar_daemon_label),
        )
        if isinstance(exc, TimeoutError):
            heal_issue_details["brain_search_canary_failed"] = {"timeout": True}
    if slow_result := deadline_reached("brain_search_canary"):
        return slow_result

    # A pause may have started or expired during the search. This snapshot is
    # for diagnostics and scheduling only. Each mutation checks again under lock.
    pause_payload, pause_active, pause_stale = _pause_sentinel_state(config, now_fn())
    if config.heal:
        for label in (
            config.watch_label,
            config.drain_label,
            config.health_check_label,
            config.observability_label,
        ):
            if label and not (pause_active and pause_applies_to_label(pause_payload, label)):
                action = _bootstrap_if_absent(label, _plist_for_label(config, label), heals)
                if label not in heals.deferred and action.startswith(
                    ("bootstrap:", "bootstrap_failed:", "launchctl-unavailable:", "disabled:")
                ):
                    result.actions.append(action)

    drain_loaded: bool | None = None
    for label, issue_code, message in (
        (config.watch_label, "watch_unloaded", "watch launchd label is not loaded"),
        (config.drain_label, "drain_unloaded", "drain launchd label is not loaded"),
        (config.health_check_label, "health_check_unloaded", "health-check launchd label is not loaded"),
        (config.observability_label, "observability_unloaded", "observability launchd label is not loaded"),
    ):
        if not label:
            continue
        if label in RETIRED_ENRICHMENT_LABELS:
            add_issue("retired_service_config", "critical", f"retired launchd label configured: {label}")
            continue
        loaded = _launchd_label_loaded(label, command_runner)
        if issue_code == "drain_unloaded":
            drain_loaded = loaded
        if loaded is False:
            if pause_active and pause_applies_to_label(pause_payload, label):
                continue
            add_issue(issue_code, "critical", message)
            heal_issue_labels[issue_code] = (label, _plist_for_label(config, label))
    if slow_result := deadline_reached("launchd_status"):
        return slow_result

    if pause_stale:
        add_issue(
            "pause_sentinel_stale", "critical", "pause sentinel is expired; launchd resume may have been forgotten"
        )
        _log_health_event("pause_expired", "pause.sentinel is stale", timestamp=now.isoformat())
        if config.heal:
            try:
                path = config.pause_sentinel_path.expanduser()
                with pause_lock(path, blocking=False):
                    if pause_sentinel_state(path, now_fn(), strict=True)[2]:
                        path.unlink()
                        result.actions.append("resume:stale-pause-sentinel")
            except (OSError, ValueError):
                result.actions.append("resume_failed:stale-pause-sentinel")

    from .held_queue import held_queue_issue

    if issue := held_queue_issue(config.queue_dir, config.db_path, now):
        code, message = issue
        add_issue(code, "critical" if code == "held_queue_overdue" else "warning", message)
    queue_count, queue_bytes, queue_oldest_age = _queue_stats(config.queue_dir, now)
    queue_should_page = queue_count > 0 and (
        queue_count >= config.queue_page_count
        or queue_bytes >= config.queue_page_bytes
        or (queue_oldest_age is not None and queue_oldest_age >= config.queue_page_oldest_seconds)
    )
    queue_is_entirely_enrichment = (pause_active or queue_should_page) and _queue_is_entirely_enrichment(
        config.queue_dir,
        queue_count,
    )
    queue_pause_explanation = _legacy_queue_hold_explanation(
        config.queue_dir,
        queue_count,
        pause_payload=pause_payload,
        pause_active=pause_active,
        queue_is_entirely_enrichment=queue_is_entirely_enrichment,
    )
    queue_heal_blocking_reason = queue_pause_explanation
    try:
        pending_stores_count = _pending_stores_count(config.pending_stores_path)
    except OSError as exc:
        pending_stores_count = 0
        add_issue(
            "pending_stores_count_failed",
            "critical",
            f"could not count pending stores: {exc}",
        )
    queue_backed_up = queue_count >= config.queue_auto_heal_count
    if queue_backed_up:
        severity = "critical" if queue_count >= config.queue_page_count else "warning"
        add_issue(
            "queue_backed_up",
            severity,
            f"durable queue backlog count={queue_count} bytes={queue_bytes} oldest_age={queue_oldest_age}",
        )
        _schedule_heal_if_actionable(
            heal_issue_labels,
            issue_code="queue_backed_up",
            label=config.drain_label,
            plist_path=_plist_for_label(config, config.drain_label),
            blocking_reason=queue_pause_explanation,
        )
    if slow_result := deadline_reached("queue_stats"):
        return slow_result

    watcher_health = _load_json(config.watcher_health_path)
    watcher_poll_count = watcher_health.get("poll_count")
    previous_watcher_poll_count = state.get("watcher_poll_count")
    try:
        source_recent = _source_recent(
            config,
            now,
            config.max_offsets_age_seconds,
            deadline_at=deadline_at,
            monotonic_fn=monotonic_fn,
        )
    except HealthCheckDeadlineExceeded as exc:
        return finish_slow("source_recent", str(exc))
    offsets_age = _path_age_seconds(config.offsets_path, now)
    watcher_health_age = _path_age_seconds(config.watcher_health_path, now)
    if (
        not pause_active
        and source_recent
        and isinstance(watcher_poll_count, int)
        and watcher_poll_count == previous_watcher_poll_count
        and offsets_age is not None
        and offsets_age >= config.max_offsets_age_seconds
        and watcher_health_age is not None
        and watcher_health_age >= config.max_offsets_age_seconds
    ):
        add_issue(
            "watcher_stalled",
            "critical",
            f"watcher poll_count flat at {watcher_poll_count}; offsets_age={offsets_age:.0f}s",
        )
        heal_issue_labels["watcher_stalled"] = (config.watch_label, config.watch_plist_path)

    drain_health = _load_json(config.drain_health_path)
    drain_total = drain_health.get("drained_total")
    previous_drain_total = state.get("drain_drained_total")
    drain_starved = _drain_health_has_sqlite_busy_signal(drain_health)
    drain_liveness_issue = check_drain_liveness(
        drain_label=config.drain_label,
        drain_loaded=drain_loaded,
        queue_count=queue_count + pending_stores_count,
        drain_health=drain_health,
        now=now,
        stale_seconds=config.drain_liveness_stale_seconds,
    )
    if drain_liveness_issue is not None and not (
        drain_liveness_issue.code == PROGRESS_STALLED_CODE and queue_pause_explanation
    ):
        drain_stalled_codes = {STALLED_CODE, PROGRESS_STALLED_CODE, PROGRESS_UNKNOWN_CODE}
        severity = "critical" if drain_liveness_issue.code in drain_stalled_codes else drain_liveness_issue.severity
        add_issue(drain_liveness_issue.code, severity, drain_liveness_issue.message)
        if drain_liveness_issue.code in drain_stalled_codes:
            drain_starved = True
    if (
        queue_count > 0
        and queue_pause_explanation is None
        and isinstance(drain_total, int)
        and drain_total == previous_drain_total
    ):
        add_issue(
            "drain_no_progress",
            "critical",
            f"drain drained_total flat at {drain_total} while queue_count={queue_count}",
        )
        _schedule_heal_if_actionable(
            heal_issue_labels,
            issue_code="drain_no_progress",
            label=config.drain_label,
            plist_path=config.drain_plist_path,
            blocking_reason=queue_pause_explanation,
        )
        drain_starved = True

    lock_holder_held_ticks = _same_lock_holder_ticks(state, lock_holder, drain_starved=drain_starved)
    if lock_holder is not None:
        result.lock_holder = replace(lock_holder, held_ticks=lock_holder_held_ticks)
    lock_holder_wedge = (
        result.lock_holder is not None and drain_starved and lock_holder_held_ticks >= config.max_stalled_ticks
    )
    if lock_holder_wedge and result.lock_holder is not None:
        holder = result.lock_holder
        add_issue(
            "lock_holder_wedge",
            "critical",
            f"write-lock holder wedge detected after {holder.held_ticks} checks: {_holder_message(holder)}",
        )
        holder_details = {"lock_holder": asdict(holder)}
        heal_issue_details["lock_holder_wedge"] = holder_details
        for victim_issue_code in ("drain_no_progress", "queue_backed_up"):
            heal_issue_labels.pop(victim_issue_code, None)
        if queue_backed_up:
            queue_heal_blocking_reason = "superseded by lock_holder_wedge"
        if config.heal:
            _emit_heal_event(
                {
                    "_type": "lock_holder_wedge",
                    **holder_details,
                }
            )
            _log_health_event(
                "heal:lock_holder_wedge",
                _holder_message(holder),
                timestamp=now.isoformat(),
            )
            holder_label = _known_lock_holder_label(holder, config, command_runner)
            if holder_label:
                heal_issue_labels["lock_holder_wedge"] = (
                    holder_label,
                    _plist_for_label(config, holder_label),
                )

    if pause_active:
        if queue_backed_up and pause_applies_to_label(pause_payload, config.drain_label):
            queue_heal_blocking_reason = queue_heal_blocking_reason or "drain lane paused"
        heal_issue_labels = {
            issue_code: label_and_path
            for issue_code, label_and_path in heal_issue_labels.items()
            if not pause_applies_to_label(pause_payload, label_and_path[0])
        }

    if (
        queue_backed_up
        and queue_heal_blocking_reason is None
        and drain_loaded is True
        and drain_liveness_issue is None
        and not drain_starved
        and type(drain_total) is int
        and type(previous_drain_total) is int
        and drain_total > previous_drain_total >= 0
        and type(state.get("queue_count")) is int
        and 0 <= queue_count <= state["queue_count"]
    ):
        # Completed writes plus non-growing depth prove recovery, rather than a trickle under overload.
        key = _heal_key(config.drain_label, "queue_backed_up")
        previous_heal_failures.pop(key, None)
        previous_tripped.discard(key)
        heal_issue_labels.pop("queue_backed_up", None)
        queue_heal_blocking_reason = "queue draining"

    heal_failures, heal_tripped = _apply_heals(
        result=result,
        issue_labels=heal_issue_labels,
        issue_details=heal_issue_details,
        previous_failures=previous_heal_failures,
        previous_tripped=previous_tripped,
        store_hold=store_hold,
        config=config,
        command_runner=heals,
    )
    if not hotlane_sample_advanced:
        # Quick manual runs and failed queries must not erase an in-flight heal episode.
        key = _heal_key(config.hotlane_label, "missing_embeddings_not_draining")
        if key in previous_heal_failures:
            heal_failures[key] = previous_heal_failures[key]
    job_tick = None
    if config.job_opt_path is not None:
        previous_jobs = state.get("job_lifecycle", {})
        if not isinstance(previous_jobs, dict):
            previous_jobs = {}
        paused_labels = (
            {label for label in pause_payload.get("labels", []) if isinstance(label, str)}
            if pause_active and isinstance(pause_payload, dict)
            else set()
        )
        job_tick = scan_job_lifecycle(
            config.job_plist_dir,
            config.job_opt_path,
            previous_jobs,
            now_epoch=int(now.timestamp()),
            command_runner=heals,
            uid=os.getuid(),
            paused_labels=paused_labels,
            heal=config.heal,
        )
        if job_tick.scan_error:
            add_issue("job_scan_failed", "critical", job_tick.scan_error)
            if state.get("state_corrupt") and not state.get("_state_corrupt_now"):
                add_issue("job_state_unknown", "critical", str(state["state_corrupt"]))
        for action in job_tick.actions:
            label = action.removeprefix("kickstart_failed:")
            if label != action and label in heals.deferred:
                # The scanner counts every kickstart it requests. Keep the
                # last committed retry budget when no command was issued.
                if label in previous_jobs:
                    job_tick.state[label] = previous_jobs[label]
                else:
                    job_tick.state.pop(label, None)
                continue
            result.actions.append(action)
        for message in job_tick.escalations:
            add_issue("job_failure", "critical", message)
            label = message.split(":", 1)[0]
            prior = previous_jobs.get(label, {})
            if not isinstance(prior, dict) or not prior.get("failed_heals"):
                _log_health_event("job_failure", message, timestamp=result.checked_at)
    queue_notice_signature = _report_queue_backlog(
        config=config,
        result=result,
        state=state,
        queue_count=queue_count,
        queue_bytes=queue_bytes,
        queue_should_page=queue_should_page,
        pause_explanation=queue_pause_explanation,
        heal_blocking_reason=queue_heal_blocking_reason,
        previous_failures=previous_heal_failures,
        heal_failures=heal_failures,
        heal_tripped=heal_tripped,
        now=now,
    )
    state_payload: dict[str, Any] = dict(state)
    state_payload.pop("_state_corrupt_now", None)
    if not state.get("_state_corrupt_now") and (job_tick is None or not job_tick.scan_error):
        state_payload.pop("state_corrupt", None)
    state_payload["heal_failures"] = heal_failures
    if job_tick is not None:
        state_payload["job_lifecycle"] = job_tick.state
    state_payload["heal_tripped"] = (
        sorted(heal_tripped)
        if result.issues
        else [
            key
            for key in sorted(heal_tripped)
            if not hotlane_sample_advanced and key == _heal_key(config.hotlane_label, "missing_embeddings_not_draining")
        ]
    )
    _record_queue_notice(state_payload, queue_notice_signature)
    state_payload["ts"] = now.isoformat()
    if result.missing_vectors is not None:
        state_payload["missing_vectors"] = result.missing_vectors
        state_payload["stalled_ticks"] = result.stalled_ticks
    state_payload["queue_count"] = queue_count
    if isinstance(watcher_poll_count, int):
        state_payload["watcher_poll_count"] = watcher_poll_count
    if isinstance(drain_total, int):
        state_payload["drain_drained_total"] = drain_total
    if result.lock_holder is not None:
        state_payload["lock_holder_pid"] = result.lock_holder.pid
        state_payload["lock_holder_db_path"] = result.lock_holder.db_path
        state_payload["lock_holder_held_ticks"] = result.lock_holder.held_ticks
    else:
        state_payload.pop("lock_holder_pid", None)
        state_payload.pop("lock_holder_db_path", None)
        state_payload["lock_holder_held_ticks"] = 0
    if pause_payload:
        state_payload["pause_sentinel"] = pause_payload
    state_payload["canary_status"] = result.canary_status
    if result.canary_result_count is not None:
        state_payload["canary_result_count"] = result.canary_result_count
    else:
        state_payload.pop("canary_result_count", None)
    result.duration_seconds = max(0.0, monotonic_fn() - started_monotonic)
    result.slow_check = result.duration_seconds >= config.max_duration_seconds
    state_payload["duration_seconds"] = result.duration_seconds
    state_payload["slow_check"] = result.slow_check
    if result.slow_check:
        result.slow_check_stage = "finalize"
        state_payload["slow_check_stage"] = result.slow_check_stage
        add_issue(
            "slow_check",
            "critical",
            f"health-check exceeded {config.max_duration_seconds:.0f}s before state write",
        )
    else:
        state_payload.pop("slow_check_stage", None)
    verdict = evaluate_verdict(state_payload)
    _write_state(config.state_path, state_payload)
    result.ok = not result.issues
    publish_badge_state(verdict)
    result.ok = not result.issues
    return result
