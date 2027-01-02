"""Read-mostly BrainLayer doctor gate.

`brainlayer health-check` is allowed to heal; doctor is a loud gate. It reports
fatal issues with a non-zero exit and never kickstarts, bootstraps, or rebuilds
indexes. Read-only mode skips the write probe and alarm emission.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shlex
import sqlite3
import subprocess
import sys
import time
import uuid
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator

import apsw

from . import number_mask
from .alarm import BrainLayerAlarm, build_alarm, emit_alarm
from .chunk_write import insert_canonical_chunk
from .config import get_brainlayer_db_config_error
from .deploy_drift import DEFAULT_DEPLOY_DRIFT_LABELS, default_deploy_provenance_dir, detect_deploy_drift
from .drain_liveness import (
    DEFAULT_DRAIN_LIVENESS_STALE_SECONDS,
    PROGRESS_STALLED_CODE,
    STALLED_CODE,
    check_drain_liveness,
)
from .health_check import (
    DEFAULT_DRAIN_LABEL,
    DEFAULT_HOTLANE_LABEL,
    DEFAULT_WATCH_LABEL,
    CommandRunner,
    _default_command_runner,
    _default_ps_output,
    _load_json,
    _queue_stats,
    parse_hotlane_processes,
)
from .launchd_primitive import (
    LaunchdLabelNotLoadedError,
    LaunchdVerificationError,
    is_launchd_label_loaded,
    verify_launchd_label_loaded,
)
from .mcp_socket_config import (
    bridge_path_risk,
    bridge_uses_proxy,
    is_socat_brainbar_transport,
    iter_json_mcp_servers,
    iter_toml_mcp_servers,
    mcp_server_public_summary,
    needs_socket_migration,
    owned_mcp_config_paths,
    socat_socket_conflict,
    socat_socket_unparsed_reason,
    stable_mcp_bridge_command,
)
from .paths import SPOTLIGHT_EXCLUSION_MARKER, get_db_path, is_spotlight_excluded
from .pause import pause_applies_to_label, pause_sentinel_state, queue_contains_only_enrichment
from .retired_services import LEGACY_ENRICHMENT_HOLD_LABEL
from .runtime_store import RepairableSchemaMismatch, open_writer_store
from .search_repo import clear_hybrid_search_cache
from .sqlite_uri import readonly_uri
from .vector_store import VectorStore

# Pipes rebuild plan (2026-11-02), S1a health_verdict embedding_red_s = 6 * HOURS (PR #1583).
# Doctor uses creation age, not time since vector invalidation.
# A bulk re-embed can stay fatal until its old chunks drain.
DEFAULT_EMBEDDING_GRACE_HOURS = 6.0
DEFAULT_RECENT_WINDOW_HOURS = 24
DEFAULT_ROUNDTRIP_TIMEOUT_SECONDS = 60.0
DEFAULT_QUEUE_WARNING_COUNT = 25
DEFAULT_QUEUE_MOVEMENT_SAMPLE_SECONDS = 10.0
DOCTOR_PROBE_PROJECT = "brainlayer-doctor"
LEGACY_PYTHON_MCP_FIX = json.dumps({"mcpServers": {"brainlayer": {"command": stable_mcp_bridge_command()}}})


def _embedding_grace_from_env() -> float:
    try:
        return float(os.environ.get("BRAINLAYER_EMBEDDING_GRACE_HOURS", DEFAULT_EMBEDDING_GRACE_HOURS))
    except ValueError as exc:
        raise ValueError("BRAINLAYER_EMBEDDING_GRACE_HOURS must be numeric, finite and non-negative") from exc


def _running_from_source_checkout() -> bool:
    root = Path(__file__).resolve().parents[2]
    prefix = Path(sys.prefix).resolve()
    in_keg = any(p.parent.name == "brainlayer" and p.parent.parent.name == "Cellar" for p in (prefix, *prefix.parents))
    return (root / ".git").exists() and not in_keg


INSTALLED_BRAINBAR_INFO_PLIST = Path("/Applications/BrainBar.app/Contents/Info.plist")


def default_version_check_path() -> Path:
    if not _running_from_source_checkout():
        return Path(__file__).resolve().parent / "launchd" / "brainlayer-version-check.sh"
    current_tree_script = Path(__file__).resolve().parents[2] / "scripts" / "brainlayer-version-check.sh"
    if current_tree_script.is_file():
        return current_tree_script
    repo_script = Path.home() / "Gits" / "brainlayer" / "scripts" / "brainlayer-version-check.sh"
    if repo_script.is_file():
        return repo_script
    return current_tree_script


@dataclass(frozen=True)
class DoctorIssue:
    code: str
    severity: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


def default_mcp_config_paths() -> tuple[Path, ...]:
    return owned_mcp_config_paths()


def _legacy_python_mcp_config_issues(
    config_paths: list[Path] | tuple[Path, ...] | None = None,
) -> list[DoctorIssue]:
    """Flag raw-socat restart risk and unsupported owned MCP transports."""
    paths = config_paths if config_paths is not None else default_mcp_config_paths()
    issues: list[DoctorIssue] = []
    for config_path in paths:
        path = config_path.expanduser()
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            issues.append(
                DoctorIssue(
                    "mcp_config_unreadable",
                    "warning",
                    f"{path}: could not read MCP config ({exc})",
                    {"config_path": str(path), "error": str(exc)},
                )
            )
            continue

        servers: list[tuple[str, object]] = []
        if path.suffix.lower() == ".toml" or path.name == "config.toml":
            try:
                import tomllib

                payload = tomllib.loads(text)
            except Exception as exc:  # TOMLDecodeError or unexpected
                issues.append(
                    DoctorIssue(
                        "mcp_config_unparseable",
                        "fatal",
                        f"{path}: MCP config is unparseable TOML; fix or remove it",
                        {"config_path": str(path), "error": str(exc)},
                    )
                )
                continue
            servers = iter_toml_mcp_servers(payload)
        else:
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                issues.append(
                    DoctorIssue(
                        "mcp_config_unparseable",
                        "fatal",
                        f"{path}: MCP config is unparseable JSON; fix or remove it",
                        {"config_path": str(path), "error": str(exc)},
                    )
                )
                continue
            servers = iter_json_mcp_servers(payload)

        for name, server in servers:
            if needs_socket_migration(name, server) and (reason := socat_socket_unparsed_reason(server)):
                issues.append(
                    DoctorIssue(
                        "mcp_socat_target_unparsed",
                        "warning",
                        f"{path}: mcp server {name!r} {reason}",
                        {"config_path": str(path), "server_name": name, "reason": reason},
                    )
                )
            conflict = socat_socket_conflict(server)
            if conflict:
                issues.append(
                    DoctorIssue(
                        "mcp_socket_override_conflict",
                        "warning",
                        f"{path}: mcp server {name!r} socat socket {conflict['socat_socket_target']} conflicts with "
                        f"BRAINLAYER_MCP_SOCKET {conflict['bridge_socket_target']}; migration skipped",
                        {"config_path": str(path), "server_name": name, **conflict},
                    )
                )
            if is_socat_brainbar_transport(server):
                issues.append(
                    DoctorIssue(
                        "mcp_transport_restart_risk",
                        "warning",
                        f"{path}: mcp server {name!r} uses raw socat; a BrainBar restart closes "
                        "its transport permanently. Run brainlayer setup --migrate-mcp for owned entries "
                        f"or replace with {LEGACY_PYTHON_MCP_FIX}",
                        {
                            "config_path": str(path),
                            "server_name": name,
                            "server": mcp_server_public_summary(server),
                            "fix": LEGACY_PYTHON_MCP_FIX,
                            "remediation": LEGACY_PYTHON_MCP_FIX,
                        },
                    )
                )
                continue
            if bridge_uses_proxy(server):
                issues.append(
                    DoctorIssue(
                        "mcp_bridge_proxy_route",
                        "info",
                        f"{path}: mcp server {name!r} config routes the bridge via the mcplayer proxy",
                        {"config_path": str(path), "server_name": name},
                    )
                )
            risk = bridge_path_risk(server)
            if risk:
                issues.append(
                    DoctorIssue(
                        "mcp_bridge_path_risk",
                        "warning",
                        f"{path}: mcp server {name!r}: {risk['reason']}; resolved target: {risk['resolved_target']}",
                        {"config_path": str(path), "server_name": name, **risk, "fix": LEGACY_PYTHON_MCP_FIX},
                    )
                )
                continue
            if not needs_socket_migration(name, server):
                continue
            issues.append(
                DoctorIssue(
                    "legacy_python_mcp_entrypoint",
                    "fatal",
                    (
                        f"{path}: mcp server {name!r} is not the reconnecting BrainBar bridge; "
                        f"replace with {LEGACY_PYTHON_MCP_FIX}"
                    ),
                    {
                        "config_path": str(path),
                        "server_name": name,
                        "server": mcp_server_public_summary(server),
                        "fix": LEGACY_PYTHON_MCP_FIX,
                        "remediation": LEGACY_PYTHON_MCP_FIX,
                    },
                )
            )
    return issues


def _spotlight_exclusion_issue(db_path: Path) -> DoctorIssue | None:
    try:
        data_dir = db_path.expanduser().parent.resolve(strict=False)
        excluded = is_spotlight_excluded(data_dir)
    except (OSError, RuntimeError) as exc:
        return DoctorIssue(
            "spotlight_exclusion_check_failed",
            "warning",
            "Could not verify Spotlight exclusion for the BrainLayer data directory",
            {"db_path": str(db_path), "error": str(exc)},
        )
    if excluded:
        return None
    return DoctorIssue(
        "spotlight_indexing_enabled",
        "warning",
        "BrainLayer data directory is not excluded from Spotlight indexing",
        {
            "data_dir": str(data_dir),
            "marker": SPOTLIGHT_EXCLUSION_MARKER,
            "remediation": (
                "run `brainlayer setup` for a fresh or empty layout; "
                "for existing data, follow the Spotlight exclusion migration runbook"
            ),
        },
    )


@dataclass
class DoctorConfig:
    db_path: Path = field(default_factory=get_db_path)
    queue_dir: Path = field(default_factory=lambda: Path("~/.brainlayer/queue").expanduser())
    watcher_health_path: Path = field(
        default_factory=lambda: Path("~/.local/share/brainlayer/watcher-health.json").expanduser()
    )
    drain_health_path: Path = field(
        default_factory=lambda: Path("~/.local/share/brainlayer/drain-health.json").expanduser()
    )
    pause_sentinel_path: Path | None = None
    hotlane_label: str = DEFAULT_HOTLANE_LABEL
    watch_label: str = DEFAULT_WATCH_LABEL
    drain_label: str = DEFAULT_DRAIN_LABEL
    embedding_grace_hours: float = field(default_factory=_embedding_grace_from_env)
    recent_window_hours: int = DEFAULT_RECENT_WINDOW_HOURS
    roundtrip_timeout_seconds: float = DEFAULT_ROUNDTRIP_TIMEOUT_SECONDS
    roundtrip_probe_enabled: bool = True
    queue_warning_count: int = DEFAULT_QUEUE_WARNING_COUNT
    queue_movement_sample_seconds: float = DEFAULT_QUEUE_MOVEMENT_SAMPLE_SECONDS
    drain_liveness_stale_seconds: float = DEFAULT_DRAIN_LIVENESS_STALE_SECONDS
    deploy_provenance_dir: Path = field(default_factory=default_deploy_provenance_dir)
    deploy_drift_labels: tuple[str, ...] = DEFAULT_DEPLOY_DRIFT_LABELS
    deploy_drift_enabled: bool = True
    version_check_enabled: bool = True
    version_check_required: bool = False
    version_check_path: Path = field(default_factory=default_version_check_path)
    spotlight_check_enabled: bool = field(default_factory=lambda: sys.platform == "darwin")
    mcp_config_paths: tuple[Path, ...] | None = None
    mcp_config_check_enabled: bool = True
    index_completeness_enabled: bool = True
    #: Decoding every vector's payload reads the whole vec0 blob store (~3GB on
    #: the canonical DB). Doctor decodes the validity bitmaps only, which is
    #: cheap; the full payload sweep belongs to the census script.
    index_completeness_verify_payload: bool = False
    read_only: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.embedding_grace_hours) or self.embedding_grace_hours < 0:
            raise ValueError("BRAINLAYER_EMBEDDING_GRACE_HOURS (embedding_grace_hours) must be finite and non-negative")


@dataclass
class DoctorResult:
    checked_at: str
    ok: bool
    exit_code: int
    issues: list[DoctorIssue] = field(default_factory=list)
    chunk_count: int | None = None
    recent_unvectored_chunks: int | None = None
    missing_vectors: int | None = None
    foreign_vectors: int | None = None
    index_completeness: dict[str, Any] | None = None
    queue_count: int | None = None
    queue_bytes: int | None = None
    # Retired producer field: retain JSON null for one release; never measure it.
    enrichment_backlog: None = field(default=None, init=False)
    hotlane_running: bool = False
    roundtrip_latency_seconds: float | None = None
    fts5_health: dict[str, Any] | None = None
    cli_path_shadow: dict[str, Any] | None = None
    personal_number_mask: dict[str, Any] | None = None

    def fatal(self, code: str, message: str, **details: Any) -> None:
        self.issues.append(DoctorIssue(code, "fatal", message, details))

    def warning(self, code: str, message: str, **details: Any) -> None:
        self.issues.append(DoctorIssue(code, "warning", message, details))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_cli_path_shadow(result: DoctorResult) -> None:
    """Keep an advisory PATH probe from aborting the other doctor checks."""
    try:
        _probe_cli_path_shadow(result)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        result.cli_path_shadow = {"state": "warning", "reason": reason}
        result.issues.append(DoctorIssue("cli_path_shadow_check_failed", "warning", reason))


def _check_personal_number_mask(result: DoctorResult, command_runner: CommandRunner) -> None:
    """Show the effective setting, and whether BrainBar started before the env file last changed.

    A file that changed since may have named the setting before, so its age counts even when it
    does not name it now. Without a readable file or process list the answer is "unknown".
    """
    labelled, source = number_mask.effective_setting()
    value = number_mask.LABELLED if labelled else "off"
    result.personal_number_mask = {"value": value, "source": source, "brainbar_restart_needed": "unknown"}
    try:
        with open(number_mask.env_file_path(), "rb") as env_file:
            changed_at = os.fstat(env_file.fileno()).st_mtime
    except OSError:
        return
    # Elapsed time and program name only: arguments can hold anything.
    listing = command_runner(["ps", "-axo", "etime=,comm="])
    if getattr(listing, "returncode", 1) or not getattr(listing, "stdout", ""):
        return
    result.personal_number_mask["brainbar_restart_needed"] = False
    for line in listing.stdout.splitlines():
        elapsed, _, program = line.strip().partition(" ")
        if program.strip().rpartition("/")[2] not in ("BrainBar", "BrainBarDaemon"):
            continue
        days, _, clock = elapsed.rpartition("-")
        seconds = int(days or 0) * 86400
        seconds += sum(int(part) * 60**i for i, part in enumerate(reversed(clock.split(":"))))
        if time.time() - seconds < changed_at:
            result.personal_number_mask["brainbar_restart_needed"] = True
    if result.personal_number_mask["brainbar_restart_needed"]:
        result.warning(
            "personal_number_mask_restart",
            f"{number_mask.SETTING} is {value} ({source}), and the env file changed after BrainBar started. "
            "Restart BrainBar, the watcher and the other BrainLayer jobs so that all of them use the same value.",
        )


def _probe_cli_path_shadow(result: DoctorResult) -> None:
    prefix = Path(sys.prefix).resolve()
    keg = next(
        (p for p in (prefix, *prefix.parents) if p.parent.name == "brainlayer" and p.parent.parent.name == "Cellar"),
        None,
    )
    result.cli_path_shadow = {"state": "skipped", "reason": "running interpreter is not a BrainLayer keg install"}
    if keg is None:
        return
    paths: list[Path] = []
    seen: set[Path] = set()
    probe_failed = False
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(directory) / "brainlayer"
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                resolved = candidate.resolve()
                if resolved not in seen:
                    paths.append(candidate.absolute())
                    seen.add(resolved)
        except OSError as exc:
            probe_failed = True
            result.issues.append(DoctorIssue("cli_path_shadow_probe_failed", "warning", f"Skipped {candidate}: {exc}"))
    severity = "fatal" if paths and not paths[0].resolve().is_relative_to(keg) else "warning"
    duplicates = [p for p in paths if not p.resolve().is_relative_to(keg)]
    result.cli_path_shadow = {
        "state": severity if duplicates or not paths or probe_failed else "pass",
        "paths": [str(p) for p in paths],
        "prefix": str(keg),
    }
    if not paths:
        result.issues.append(DoctorIssue("cli_path_shadow", "warning", "No brainlayer executable on PATH"))
    for path in duplicates:
        severity = "fatal" if path == paths[0] else "warning"
        kind, remedy = "plain script", "put the running BrainLayer keg bin directory first on PATH"
        try:
            with path.open() as stream:
                shebang = stream.readline(4096).strip()
            interpreter = Path(shebang[2:].split()[0]) if shebang.startswith("#!/") else None
            if interpreter and interpreter.name.startswith("python"):
                install = interpreter.parent.parent
                metadata = list(install.glob("lib/python*/site-packages/brainlayer-*.dist-info/direct_url.json"))
                version_match = re.search(r"python(\d+\.\d+)$", interpreter.resolve().name)
                version = version_match.group(1) if version_match else None
                user_metadata = []
                if version:
                    user_metadata = list(
                        (Path.home() / "Library/Python" / version / "lib/python/site-packages").glob(
                            "brainlayer-*.dist-info"
                        )
                    )
                    user_metadata += list(
                        (Path.home() / ".local/lib" / f"python{version}/site-packages").glob("brainlayer-*.dist-info")
                    )
                if any(json.loads(p.read_text()).get("dir_info", {}).get("editable") is True for p in metadata):
                    kind = "editable install"
                env = "PYTHONNOUSERSITE=1 " if user_metadata else ""
                remedy = f"sudo {env}{shlex.quote(str(interpreter.parent / 'pip3'))} uninstall brainlayer"
                if path.is_relative_to(Path.home() / ".local/bin") or path.is_relative_to(
                    Path.home() / "Library/Python"
                ):
                    remedy = f"{shlex.quote(str(interpreter))} -m pip uninstall brainlayer"
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        result.issues.append(
            DoctorIssue(
                "cli_path_shadow", severity, f"{path}: {kind}; {remedy}", {"path": str(path), "remediation": remedy}
            )
        )


def _ro_conn(db_path: Path) -> sqlite3.Connection:
    uri = readonly_uri(db_path.expanduser())
    conn = sqlite3.connect(uri, uri=True, timeout=5)
    conn.execute("PRAGMA query_only = ON")
    return conn


class _DoctorReadVFS(apsw.VFS):
    """Preserve Unix SQLite locking while denying writable file opens."""

    def xOpen(self, name, flags):
        journal_files = apsw.SQLITE_OPEN_WAL | apsw.SQLITE_OPEN_MAIN_JOURNAL
        if not flags[0] & (apsw.SQLITE_OPEN_MAIN_DB | journal_files):
            raise apsw.ReadOnlyError("doctor uses memory for SQLite scratch space")
        if flags[0] & journal_files and os.geteuid() == 0:
            # Unix SQLite can fchown existing journals and SHM as root,
            # even when the underlying descriptor was opened read-only.
            raise apsw.ReadOnlyError("inspect SQLite journal files as the database owner without sudo")
        # SQLite normally requests READWRITE | CREATE for WAL, even for a
        # read-only main connection. Enforce this at open, including on races.
        writable = apsw.SQLITE_OPEN_READWRITE | apsw.SQLITE_OPEN_CREATE | apsw.SQLITE_OPEN_DELETEONCLOSE
        flags[0] = (flags[0] & ~writable) | apsw.SQLITE_OPEN_READONLY
        return super().xOpen(name, flags)

    def xDelete(self, filename, syncdir):
        raise apsw.ReadOnlyError(f"read-only doctor cannot delete {filename}")


@contextmanager
def _doctor_db_snapshot(db_path: Path) -> Iterator[apsw.Connection]:
    if "unix" not in apsw.vfs_names():
        raise apsw.CantOpenError("SQLite's Unix read-only sidecar support is unavailable")
    vfs_name = f"brainlayer-doctor-{uuid.uuid4().hex}"
    vfs = _DoctorReadVFS(vfs_name, "unix")
    try:
        # The Unix VFS opens SHM outside xOpen. This URI option prevents it
        # from creating, truncating or writable-mapping the WAL index.
        uri = db_path.expanduser().resolve().as_uri() + "?mode=ro&readonly_shm=1"
        flags = apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI
        with closing(apsw.Connection(uri, flags=flags, vfs=vfs_name)) as conn:
            conn.set_busy_timeout(5_000)
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute("BEGIN")
            # Enter the locked snapshot now. Missing sidecars or required
            # recovery raise here, before any measurements are returned.
            conn.execute("SELECT name FROM sqlite_schema LIMIT 1").fetchall()
            yield conn
    finally:
        vfs.unregister()


class _DoctorSnapshotStore(VectorStore):
    """Run the existing count and FTS diagnostics on the guarded snapshot."""

    def __init__(self, db_path: Path, conn: apsw.Connection):
        self.conn = conn
        super().__init__(db_path, readonly=True)

    def _init_readonly_db(self) -> None:
        """Use the existing guarded snapshot instead of opening a second connection."""

    def _get_read_conn(self) -> apsw.Connection:
        return self.conn


@dataclass
class _UnvectoredStats:
    count: int = 0
    oldest_age: float = 0.0
    unknown_age_count: int = 0
    age_error: str | None = None


def _unvectored_stats(
    db_path: Path,
    now: datetime,
    window_hours: int | None = None,
    *,
    snapshot: apsw.Connection | None = None,
    ingested_through: datetime | None = None,
) -> _UnvectoredStats:
    """Count and age the same missing rows without retaining their timestamps."""
    # EXCEPT bounds all-time content reads to missing IDs; a LEFT JOIN scans all content.
    # The recent path can instead use the created_at index.
    with nullcontext(snapshot) if snapshot is not None else closing(_ro_conn(db_path)) as conn:
        has_ingested = any(row[1] == "ingested_at" for row in conn.execute("PRAGMA table_info(chunks)"))
        ingestion = "c.ingested_at" if has_ingested else "NULL"
        rows = conn.execute(
            f"""
            SELECT c.created_at, {ingestion} FROM chunks c
            """
            + (
                "LEFT JOIN chunk_vectors_rowids r ON r.id = c.id WHERE r.id IS NULL AND "
                if window_hours is not None
                else "JOIN (SELECT id FROM chunks EXCEPT SELECT id FROM chunk_vectors_rowids) m ON m.id = c.id WHERE "
            )
            + """
              c.content IS NOT NULL AND c.content != ''
              AND c.archived_at IS NULL AND c.superseded_by IS NULL AND c.aggregated_into IS NULL
            """
            + (" AND c.created_at >= ?" if window_hours is not None else ""),
            ((now - timedelta(hours=window_hours)).isoformat(),) if window_hours is not None else (),
        )
        stats = _UnvectoredStats()
        # Keep ages and the recent window relative to checked_at, even for a long startup.
        now_seconds = (ingested_through or now).timestamp()
        for created_at, ingested_at in rows:
            stats.count += 1
            if stats.age_error is not None:
                continue
            try:
                waiting_since = None
                if created_at is not None:
                    waiting_since = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                    if waiting_since.tzinfo is None:
                        waiting_since = waiting_since.replace(tzinfo=UTC)
                # Late imports and watcher merges can need a new vector long after creation.
                if isinstance(ingested_at, int) and 0 <= ingested_at <= now_seconds:
                    ingested = datetime.fromtimestamp(ingested_at, UTC)
                    if waiting_since is None or ingested > waiting_since:
                        waiting_since = ingested
                if waiting_since is None:
                    stats.unknown_age_count += 1
                    continue
                stats.oldest_age = max(stats.oldest_age, (now - waiting_since).total_seconds() / 3600)
            except (AttributeError, TypeError, ValueError, OverflowError) as exc:
                # The former count query succeeded even when the age check failed.
                # Finish counting and report the first malformed timestamp as before.
                stats.age_error = str(exc)
    return stats


def _index_completeness(
    db_path: Path,
    *,
    verify_payload: bool = False,
    snapshot: apsw.Connection | None = None,
) -> dict[str, Any]:
    """Set-difference completeness in both directions (repair f).

    chunk -> aux: an active chunk with no row in the FTS index its content_class
    routes to, or with no vector rowid.
    aux -> chunk: an index row, pointer, or vector rowid that does not resolve
    back to a live chunk -- including a pointer aimed at a row owned by a
    different chunk, which turns the next delete on this chunk into silent
    collateral damage against that one.
    """
    from .index_completeness import census as index_census

    if snapshot is not None:
        return index_census(snapshot, verify_vector_payload=verify_payload, collect_ids=False).summary()

    # Not `_ro_conn`: the census stages its working set in TEMP tables, and
    # `PRAGMA query_only` refuses writes to the temp database too. `mode=ro` is
    # the guarantee that matters -- the main DB stays physically read-only.
    conn = sqlite3.connect(readonly_uri(db_path.expanduser()), uri=True, timeout=30)
    conn.isolation_level = None
    try:
        return index_census(conn, verify_vector_payload=verify_payload, collect_ids=False).summary()
    finally:
        conn.close()


def _probe_embedding(text: str) -> list[float]:
    # Each probe must be its own nearest neighbour, including in the binary
    # index. Interrupted probes can survive cleanup; a constant vector ties
    # with those rows and makes rank-one retrieval an invalid health check.
    rng = random.Random(text)
    vector = [rng.uniform(-1.0, 1.0) for _ in range(1024)]
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector]


def _cleanup_probe(store: VectorStore, chunk_id: str) -> None:
    cursor = store.conn.cursor()
    for table in ("chunk_vectors_binary", "chunk_vectors"):
        try:
            cursor.execute(f"DELETE FROM {table} WHERE chunk_id = ?", (chunk_id,))
        except Exception:
            pass
    cursor.execute("DELETE FROM chunks WHERE id = ?", (chunk_id,))
    clear_hybrid_search_cache(getattr(store, "db_path", None))


def _is_retryable_probe_writer_conflict(reason: str) -> bool:
    lowered = reason.lower()
    return (
        "another writer is using" in lowered
        or "database is locked" in lowered
        or "database table is locked" in lowered
        or "sqlite_busy" in lowered
    )


def _roundtrip_probe(db_path: Path, timeout_seconds: float) -> tuple[bool, float, str]:
    started = time.monotonic()
    chunk_id = f"doctor-probe-{uuid.uuid4().hex}"
    content = f"doctor vector roundtrip probe {chunk_id}"
    setup_deadline = started + timeout_seconds
    last_retryable_reason = ""
    repair = ""
    while True:
        store: VectorStore | None = None
        inserted = False
        try:
            try:
                store = open_writer_store(db_path)
            except RepairableSchemaMismatch:
                if repair:
                    raise
                # The rejected writer has released its connection and pidfile.
                # Close the full writer before retrying the same runtime probe.
                repair = "schema repair failed: "
                with VectorStore(db_path):
                    pass
                repair = "after schema repair: "
                continue
            cursor = store.conn.cursor()
            insert_canonical_chunk(
                cursor,
                {
                    "id": chunk_id,
                    "content": content,
                    "metadata": {"doctor_probe": True},
                    "source_file": "doctor-probe",
                    "project": DOCTOR_PROBE_PROJECT,
                    "content_type": "doctor_probe",
                    "value_type": "HIGH",
                    "char_count": len(content),
                    "source": "doctor",
                    "tags": ["doctor-probe"],
                    "summary": content,
                    "created_at": datetime.now(UTC).isoformat(),
                    "chunk_origin": "unknown",
                    "seen_count": 1,
                    "last_seen_at": datetime.now(UTC).isoformat(),
                    "content_class": "operational",
                },
                on_conflict="abort",
            )
            inserted = True
            store._upsert_chunk_vector(cursor, chunk_id, _probe_embedding(content))
            clear_hybrid_search_cache(getattr(store, "db_path", None))

            deadline = time.monotonic() + timeout_seconds
            while True:
                results = store.hybrid_search(
                    query_embedding=_probe_embedding(content),
                    query_text="no_keyword_match_for_brainlayer_doctor_probe",
                    n_results=1,
                    project_filter=DOCTOR_PROBE_PROJECT,
                    content_type_filter="doctor_probe",
                    source_filter="doctor",
                    include_operational=True,
                )
                ids = results.get("ids") or [[]]
                if ids and ids[0] and ids[0][0] == chunk_id:
                    return True, time.monotonic() - started, repair + "vector_retrieved"
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.05)
            return False, time.monotonic() - started, repair + "probe_not_vector_retrievable"
        except Exception as exc:
            reason = str(exc)
            if not repair and _is_retryable_probe_writer_conflict(reason) and time.monotonic() < setup_deadline:
                last_retryable_reason = reason
                time.sleep(0.05)
                continue
            return False, time.monotonic() - started, repair + (reason or last_retryable_reason)
        finally:
            if store is not None:
                try:
                    if inserted:
                        _cleanup_probe(store, chunk_id)
                finally:
                    store.close()


def _check_launchd(
    result: DoctorResult,
    *,
    label: str,
    issue_code: str,
    message: str,
    command_runner: CommandRunner,
) -> bool | None:
    try:
        return verify_launchd_label_loaded(label, command_runner=command_runner)
    except LaunchdLabelNotLoadedError as exc:
        result.issues.append(DoctorIssue(issue_code, "fatal", message, exc.issue_details()))
        return False
    except LaunchdVerificationError as exc:
        result.issues.append(
            DoctorIssue(
                f"{issue_code}_unknown",
                "warning",
                f"could not determine whether {label} is loaded",
                exc.issue_details(),
            )
        )
        return None


def _counter_increased(before: Any, after: Any) -> bool:
    return isinstance(before, int) and isinstance(after, int) and after > before


def _redact_home_paths(context: dict[str, Any]) -> dict[str, Any]:
    redacted = dict(context)
    home = str(Path.home())
    for key in ("repo_root", "provenance_path"):
        value = redacted.get(key)
        if isinstance(value, str) and (value == home or value.startswith(f"{home}/")):
            redacted[key] = f"~{value[len(home) :]}"
    return redacted


def _check_deploy_drift(
    result: DoctorResult,
    *,
    labels: tuple[str, ...],
    provenance_dir: Path,
    command_runner: CommandRunner,
    emit_alarms: bool = True,
) -> None:
    _check_script_copy_drift(result, home=Path.home(), templates=Path(__file__).parent / "launchd")
    for label in labels:
        try:
            loaded = is_launchd_label_loaded(label, command_runner=command_runner)
            if loaded is not True:
                continue
            finding = detect_deploy_drift(label, provenance_dir)
        except Exception as exc:
            result.issues.append(
                DoctorIssue(
                    "deploy_drift_check_failed",
                    "fatal",
                    f"could not check deploy drift for {label}: {exc}",
                    {"label": label, "exception": repr(exc)},
                )
            )
            continue
        if finding is None:
            continue
        message = f"daemon {label} running stale code, redeploy needed"
        context = finding.to_context()
        if emit_alarms:
            emit_alarm(build_alarm("deploy_drift", message, _redact_home_paths(context)))
        result.issues.append(
            DoctorIssue(
                "deploy_drift",
                "fatal",
                message,
                context,
            )
        )


def _check_script_copy_drift(result: DoctorResult, *, home: Path, templates: Path) -> None:
    from .consolidation_plan import read_owned
    from .script_copy_refresh import script_sources

    if not (templates / "install.sh").is_file():
        return  # Source checkout; there is no installed keg payload to compare.
    try:
        sources = script_sources(templates)
    except (OSError, ValueError) as exc:
        result.issues.append(DoctorIssue("script_copy_check_failed", "warning", str(exc), {}))
        return
    for name, source in sources.items():
        try:
            destination = home / ".local/lib/brainlayer" / name
            if not os.path.lexists(destination):
                continue
            if destination.resolve() != destination.absolute():
                raise ValueError(f"linked supervisor-run copy refused: {name}")
            if read_owned(destination) != read_owned(source):
                result.issues.append(
                    DoctorIssue(
                        "script_copy_drift",
                        "warning",
                        f"supervisor-run copy differs from the keg: {name}",
                        {"name": name},
                    )
                )
        except (OSError, ValueError, RuntimeError) as exc:  # Before 3.13, resolve() raises RuntimeError on a loop.
            result.issues.append(DoctorIssue("script_copy_check_failed", "warning", str(exc), {"name": name}))


def _check_brainbar_version_consistency(
    result: DoctorResult,
    *,
    version_check_path: Path,
    version_check_required: bool,
    command_runner: CommandRunner,
) -> None:
    failure_severity = "info" if _running_from_source_checkout() else "fatal"
    if not version_check_path.is_file():
        severity = "fatal" if version_check_required else "warning"
        result.issues.append(
            DoctorIssue(
                "brainbar_version_check_missing",
                severity,
                f"BrainBar version check script not found: {version_check_path}",
                {"path": str(version_check_path)},
            )
        )
        return

    try:
        command = ["bash", str(version_check_path)]
        if not _running_from_source_checkout():
            from brainlayer import __version__

            command.extend(["--installed", __version__, str(INSTALLED_BRAINBAR_INFO_PLIST), sys.executable])
        check = command_runner(command)
    except Exception as exc:
        result.issues.append(
            DoctorIssue(
                "brainbar_version_check_failed",
                failure_severity,
                f"BrainBar version consistency check could not run: {exc}",
                {"path": str(version_check_path), "exception": repr(exc)},
            )
        )
        return
    returncode = int(getattr(check, "returncode", 0) or 0)
    if returncode == 0:
        return

    stderr = str(getattr(check, "stderr", "") or "").strip()
    stdout = str(getattr(check, "stdout", "") or "").strip()
    detail = stderr or stdout or f"exit {returncode}"
    result.issues.append(
        DoctorIssue(
            "brainbar_version_check_failed",
            failure_severity,
            f"BrainBar version consistency check failed: {detail}",
            {
                "path": str(version_check_path),
                "exit_code": returncode,
                "stdout": stdout,
                "stderr": stderr,
            },
        )
    )


def _check_vector_coverage(
    config: DoctorConfig,
    result: DoctorResult,
    now: datetime,
    snapshot: apsw.Connection | None,
    now_fn: Callable[[], datetime] | None = None,
) -> None:
    # The snapshot is pinned by now. Without one, each read can see newer imports.
    cutoff = now_fn() if now_fn else now
    try:
        recent = _unvectored_stats(
            config.db_path, now, config.recent_window_hours, snapshot=snapshot, ingested_through=cutoff
        )
        result.recent_unvectored_chunks = recent.count
        if recent.age_error is not None:
            result.fatal("recent_vector_coverage_failed", f"could not check recent vector coverage: {recent.age_error}")
        elif recent.count:
            oldest_age = recent.oldest_age
            report = result.fatal if oldest_age > config.embedding_grace_hours else result.warning
            report(
                "recent_unvectored_chunks",
                "recent active chunks are missing chunk_vectors_rowids rows",
                count=result.recent_unvectored_chunks,
                window_hours=config.recent_window_hours,
                oldest_age_hours=oldest_age,
                grace_hours=config.embedding_grace_hours,
            )
    except Exception as exc:
        result.fatal("recent_vector_coverage_failed", f"could not check recent vector coverage: {exc}")

    try:
        if snapshot is None and now_fn:
            cutoff = now_fn()
        overall = _unvectored_stats(config.db_path, now, snapshot=snapshot, ingested_through=cutoff)
        result.missing_vectors = overall.count
        if overall.age_error is not None:
            result.fatal("vector_parity_failed", f"could not check vector parity: {overall.age_error}")
        elif overall.count:
            if overall.unknown_age_count:
                result.warning(
                    "unvectored_age_unknown",
                    "active unvectored chunks have unknown creation age",
                    count=overall.unknown_age_count,
                )
            oldest_age = overall.oldest_age
            report = result.fatal if oldest_age > config.embedding_grace_hours else result.warning
            report(
                "vector_parity_gap",
                "active chunks are missing chunk_vectors_rowids rows",
                count=result.missing_vectors,
                oldest_age_hours=oldest_age,
                grace_hours=config.embedding_grace_hours,
            )
    except Exception as exc:
        result.fatal("vector_parity_failed", f"could not check vector parity: {exc}")


def _check_vector_model(config: DoctorConfig, result: DoctorResult, snapshot: apsw.Connection | None) -> None:
    """Stored vectors must come from the indexing model. Cheap: reads the binary table only.

    A foreign float vector beside good bits, a mismatched pair or a missing row needs
    `brainlayer repair-vectors check`. A store without a binary table is not checked here.
    """
    from .vector_repair import count_foreign_vectors

    try:
        with nullcontext(snapshot) if snapshot is not None else closing(_ro_conn(config.db_path)) as conn:
            counts = count_foreign_vectors(conn)
        result.foreign_vectors = counts["foreign"] if counts else None
        if result.foreign_vectors:
            result.warning(
                "foreign_vectors",
                "stored binary vectors do not match the indexing model; vector search cannot find these notes "
                "(`repair-vectors check` also reads the float vectors)",
                count=result.foreign_vectors,
                remediation="brainlayer repair-vectors census",
            )
    except Exception as exc:
        result.warning("vector_model_check_failed", f"could not check stored vectors: {exc}")


def _check_fast_search_limit(config: DoctorConfig, result: DoctorResult, snapshot: apsw.Connection | None) -> None:
    from .flat_binary import limit_note

    try:
        with nullcontext(snapshot) if snapshot is not None else closing(_ro_conn(config.db_path)) as conn:
            note = limit_note(conn)
        if note:
            result.warning("fast_search_limit", note)
    except Exception as exc:
        result.warning("fast_search_limit_check_failed", f"could not check how full fast search is: {exc}")


def _check_index_coverage(config: DoctorConfig, result: DoctorResult, snapshot: apsw.Connection | None) -> None:
    try:
        completeness = _index_completeness(
            config.db_path,
            verify_payload=config.index_completeness_verify_payload,
            snapshot=snapshot,
        )
        result.index_completeness = completeness
        # BOTH directions, and never a count comparison: a surplus aux
        # row hides a missing one, which is how 3,536 chunks went
        # unfindable while fts5_health reported the index in sync.
        #
        # The fatal gates are LEXICAL only. Ordinary embed lag is always
        # non-zero on a live DB, so folding it in here would leave doctor
        # permanently red and make "completeness codes silent" an exit
        # criterion no repair run could ever satisfy. Missing vectors
        # already have an owner and a check of their own
        # (`vector_parity_gap` above, `brainlayer reembed-backfill`).
        if completeness["lexical_chunk_to_aux"] > 0:
            result.fatal(
                "index_completeness_chunk_to_aux",
                "active chunks are missing the lexical rows their class routes to",
                **completeness["chunk_to_aux"],
            )
        if completeness["lexical_aux_to_chunk"] > 0:
            result.fatal(
                "index_completeness_aux_to_chunk",
                "lexical index rows or pointers do not resolve back to a live chunk",
                **completeness["aux_to_chunk"],
            )
        # A phantom vector IS worth a fatal: the pointer exists, so
        # `vector_parity_gap` counts the chunk as embedded while
        # semantic search can never return it. Nothing else looks.
        if completeness["phantom_vectors"] > 0:
            result.fatal(
                "index_completeness_phantom_vectors",
                "chunk_vectors_rowids rows whose vec0 payload is dead (invalid bit, missing blob, or all-zero)",
                count=completeness["phantom_vectors"],
                checked=completeness["aux_to_chunk"]["vector_payload_checked"],
                remediation="re-embed these chunks via brainlayer reembed-backfill",
            )
        orphan_vectors = completeness["aux_to_chunk"]["orphan_vector_rowids"]
        orphan_binary = completeness["aux_to_chunk"]["orphan_binary_rowids"]
        if orphan_vectors or orphan_binary:
            # Warning, not fatal: no code path in this repo removes a
            # vec0 rowid row, so fataling would paint doctor permanently
            # red with no owner able to clear it.
            result.warning(
                "index_completeness_orphan_vector_rowids",
                "vec0 rowid rows point at chunks that no longer exist; no automated repair owns these",
                orphan_vector_rowids=orphan_vectors,
                orphan_binary_rowids=orphan_binary,
            )
    except Exception as exc:
        result.fatal("index_completeness_failed", f"could not check index completeness: {exc}")


def _check_database(
    config: DoctorConfig,
    result: DoctorResult,
    now: datetime,
    now_fn: Callable[[], datetime],
    *,
    snapshot: apsw.Connection | None = None,
) -> None:
    store: VectorStore | None = None
    try:
        store = (
            _DoctorSnapshotStore(config.db_path, snapshot)
            if snapshot is not None
            else VectorStore(config.db_path, readonly=True)
        )
        result.chunk_count = int(store.count())
        if result.chunk_count <= 0:
            result.fatal("zero_chunks", "BrainLayer DB has zero chunks")

        fts_health = store.check_fts5_health(cache_ttl_seconds=0, auto_rebuild=False)
        result.fts5_health = fts_health
        if not bool(fts_health.get("synced")):
            result.fatal(
                "fts5_desync",
                f"FTS5 index is out of sync ({fts_health.get('desync_pct')}% drift, indexed/expected: "
                f"knowledge {fts_health.get('fts_count')}/{fts_health.get('chunk_count')}, "
                f"operational {fts_health.get('operational_fts_count')}/{fts_health.get('operational_chunk_count')}). "
                "Doctor will not rebuild it.",
                chunk_count=fts_health.get("chunk_count"),
                fts_count=fts_health.get("fts_count"),
                operational_chunk_count=fts_health.get("operational_chunk_count"),
                operational_fts_count=fts_health.get("operational_fts_count"),
                desync_pct=fts_health.get("desync_pct"),
            )
    except Exception as exc:
        result.fatal("db_open_failed", f"could not inspect DB: {exc}")
    finally:
        if store is not None and snapshot is None:
            store.close()

    if result.chunk_count and result.chunk_count > 0:
        _check_vector_coverage(config, result, now, snapshot, now_fn)
        _check_vector_model(config, result, snapshot)
        _check_fast_search_limit(config, result, snapshot)
        if config.index_completeness_enabled:
            _check_index_coverage(config, result, snapshot)

        if config.roundtrip_probe_enabled and not config.read_only:
            ok, latency, reason = _roundtrip_probe(config.db_path, config.roundtrip_timeout_seconds)
            result.roundtrip_latency_seconds = round(latency, 4)
            if not ok:
                result.fatal(
                    "roundtrip_vector_probe_failed",
                    "store-to-hybrid vector round-trip did not return the probe",
                    latency_seconds=result.roundtrip_latency_seconds,
                    reason=reason,
                )


def _check_services(
    config: DoctorConfig,
    result: DoctorResult,
    command_runner: CommandRunner,
    ps_output_fn: Callable[[], str | None],
) -> bool | None:
    from .supervisor_adapters import SupervisorCommands, adapt_commands

    service_runner = adapt_commands(
        command_runner,
        config.pause_sentinel_path,
        required=(config.hotlane_label, config.watch_label, config.drain_label),
        tolerate_unavailable=True,
        discover_ownership=True,
    )

    # Use the authenticated control adapter's state, without its healer policy
    # that also considers disabled/paused children "loaded".
    states = {}
    if isinstance(service_runner, SupervisorCommands) and not service_runner.control_error:
        try:
            states = service_runner.request()
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RuntimeError):
            pass  # The existing launchd failure remains visible below.

    def service_status(args):
        standalone = command_runner(args)
        if standalone.returncode == 0:
            return standalone
        label = args[-1].rsplit("/", 1)[-1]
        if isinstance(service_runner, SupervisorCommands):
            state = states.get(service_runner.aliases.get(label), {})
            if state.get("configured") and not state.get("paused") and state.get("pid"):
                return subprocess.CompletedProcess(args, 0, "", "")
        return standalone

    drain_loaded: bool | None = None
    for label, code, message in (
        (config.hotlane_label, "hotlane_unloaded", "hot-lane launchd label is not loaded"),
        (config.watch_label, "watch_unloaded", "watch launchd label is not loaded"),
        (config.drain_label, "drain_unloaded", "drain launchd label is not loaded"),
    ):
        if label:
            loaded = _check_launchd(
                result,
                label=label,
                issue_code=code,
                message=message,
                command_runner=service_status,
            )
            if code == "drain_unloaded":
                drain_loaded = loaded

    if config.deploy_drift_enabled:
        _check_deploy_drift(
            result,
            labels=config.deploy_drift_labels,
            provenance_dir=config.deploy_provenance_dir,
            command_runner=command_runner,
            emit_alarms=not config.read_only,
        )

    ps_output = ps_output_fn()
    if ps_output is None:
        result.fatal(
            "process_snapshot_failed",
            "could not read the process table; hot-lane daemon liveness was not evaluated",
        )
    else:
        hotlane_processes = parse_hotlane_processes(ps_output)
        result.hotlane_running = bool(hotlane_processes)
        if not hotlane_processes:
            result.fatal("hotlane_dead", "hot-lane embedding process is not running")

    return drain_loaded


def _check_queue_drain(
    config: DoctorConfig,
    result: DoctorResult,
    drain_loaded: bool | None,
    now: datetime,
    now_fn: Callable[[], datetime],
) -> None:
    from .held_queue import held_queue_issue

    # Strict mode must also forbid SQLite creating missing WAL sidecars.
    options = {"snapshot": _doctor_db_snapshot} if config.read_only else {}
    if issue := held_queue_issue(config.queue_dir, config.db_path, now, **options):
        code, message = issue
        report = result.fatal if code == "held_queue_overdue" else result.warning
        report(code, message)
    queue_count, queue_bytes, _queue_oldest_age = _queue_stats(config.queue_dir, now)
    result.queue_count = queue_count
    result.queue_bytes = queue_bytes
    legacy_queue_held = False
    if queue_count > 0:
        pause_path = config.pause_sentinel_path or config.db_path.expanduser().parent / "pause.sentinel"
        pause_payload, pause_active, _ = pause_sentinel_state(pause_path, now)
        legacy_queue_held = (
            pause_active
            and pause_applies_to_label(pause_payload, LEGACY_ENRICHMENT_HOLD_LABEL)
            and queue_contains_only_enrichment(config.queue_dir, queue_count)
        )
    drain_health = _load_json(config.drain_health_path)
    sample_now = now
    drain_moving = False
    drain_cycles_advanced = False
    if queue_count > 0:
        time.sleep(max(0.0, config.queue_movement_sample_seconds))
        next_drain_health = _load_json(config.drain_health_path)
        drain_moving = _counter_increased(drain_health.get("drained_total"), next_drain_health.get("drained_total"))
        drain_cycles_advanced = _counter_increased(
            drain_health.get("drain_cycles"), next_drain_health.get("drain_cycles")
        )
        drain_health = next_drain_health
        sample_now = now_fn()

    replay = drain_health.get("fallback_replay")
    if replay == "failed":
        result.issues.append(DoctorIssue("fallback_replay_failed", "info", "The drain failed to check fallback notes."))
    elif replay == "pending":
        try:
            age = sample_now - datetime.fromisoformat(drain_health.get("drain_started_at", ""))
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            if age >= timedelta(hours=1):
                result.issues.append(
                    DoctorIssue(
                        "fallback_replay_pending",
                        "info",
                        "The drain has waited at least an hour to check fallback notes.",
                    )
                )

    # The drain heartbeat and the drain's own progress verdict govern fatal
    # severity. The short sample can see a drain cycle without a finished batch.
    active_drain_liveness_issue = check_drain_liveness(
        drain_label=config.drain_label,
        drain_loaded=drain_loaded,
        queue_count=queue_count,
        drain_health=drain_health,
        now=sample_now,
        stale_seconds=config.drain_liveness_stale_seconds,
    )
    if active_drain_liveness_issue is not None:
        suppress_stale_drain = active_drain_liveness_issue.code == STALLED_CODE and (
            drain_moving or drain_cycles_advanced
        )
        suppress_held_progress = active_drain_liveness_issue.code == PROGRESS_STALLED_CODE and legacy_queue_held
        if not suppress_stale_drain and not suppress_held_progress:
            if not config.read_only and isinstance(active_drain_liveness_issue, BrainLayerAlarm):
                emit_alarm(active_drain_liveness_issue)
            result.issues.append(
                DoctorIssue(
                    active_drain_liveness_issue.code,
                    active_drain_liveness_issue.severity,
                    active_drain_liveness_issue.message,
                    active_drain_liveness_issue.details,
                )
            )
    if queue_count > 0 and legacy_queue_held:
        result.warning(
            "legacy_queue_held",
            "historical metadata updates are held by the existing maintenance sentinel",
            queue_count=queue_count,
        )
    elif queue_count > 0 and not drain_moving:
        result.warning(
            "queue_not_moving_with_backlog",
            "durable queue has backlog and sampling observed no increase in the drained count",
            queue_count=queue_count,
            drain_total=drain_health.get("drained_total"),
            watcher_poll_count=_load_json(config.watcher_health_path).get("poll_count"),
        )
    elif drain_moving and queue_count >= config.queue_warning_count:
        result.warning(
            "queue_backed_up_but_moving",
            "durable queue is backed up and the drained count advanced during sampling",
            queue_count=queue_count,
            queue_bytes=queue_bytes,
            drain_total=drain_health.get("drained_total"),
            watcher_poll_count=_load_json(config.watcher_health_path).get("poll_count"),
        )


def _check_reranker(result: DoctorResult) -> None:
    from . import rerank

    state = rerank.availability()["state"]
    if state == "off":
        result.issues.append(DoctorIssue("rerank_off", "info", "Local reranking is disabled"))
    elif state == "absent":
        result.issues.append(
            DoctorIssue(
                "rerank_absent", "info", "Optional local reranker absent. Install with brainlayer rerank-model --fetch"
            )
        )
    else:
        try:
            rerank.Resident().score("cpu", "orchard", ["an apple tree"])
        except Exception as exc:
            result.warning(
                "rerank_failed",
                "Local reranker failed its CPU check. Run brainlayer rerank-model --check",
                cause=type(exc).__name__,
            )
        else:
            result.issues.append(DoctorIssue("rerank_ready", "info", "Local reranker passed its CPU check"))


def run_doctor(
    config: DoctorConfig,
    *,
    ps_output_fn: Callable[[], str | None] = _default_ps_output,
    command_runner: CommandRunner = _default_command_runner,
    now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> DoctorResult:
    now = now_fn()
    result = DoctorResult(checked_at=now.isoformat(), ok=True, exit_code=0)

    _check_reranker(result)
    _check_cli_path_shadow(result)
    _check_personal_number_mask(result, command_runner)

    db_config_error = get_brainlayer_db_config_error()
    if db_config_error is not None:
        result.fatal(
            "brainlayer_db_config_invalid",
            "BRAINLAYER_DB configuration is invalid; runtime fell back to the canonical database",
            error=db_config_error,
            remediation="fix BRAINLAYER_DB in ~/.config/brainlayer/brainlayer.env, then rerun doctor",
        )

    if config.version_check_enabled:
        _check_brainbar_version_consistency(
            result,
            version_check_path=config.version_check_path,
            version_check_required=config.version_check_required,
            command_runner=command_runner,
        )

    if config.spotlight_check_enabled:
        spotlight_issue = _spotlight_exclusion_issue(config.db_path)
        if spotlight_issue is not None:
            result.issues.append(spotlight_issue)

    if config.mcp_config_check_enabled:
        mcp_paths = config.mcp_config_paths if config.mcp_config_paths is not None else default_mcp_config_paths()
        result.issues.extend(_legacy_python_mcp_config_issues(mcp_paths))

    if config.read_only:
        result.issues.append(
            DoctorIssue(
                "roundtrip_vector_probe_skipped",
                "info",
                "Read-only mode skipped the store-to-hybrid vector round-trip",
                {"reason": "read_only"},
            )
        )

    if config.read_only:
        try:
            with _doctor_db_snapshot(config.db_path) as snapshot:
                _check_database(config, result, now, now_fn, snapshot=snapshot)
        except (apsw.Error, OSError, RuntimeError) as exc:
            if result.chunk_count is None:
                result.fatal(
                    "read_only_db_unmeasured",
                    f"Database diagnostics were unmeasured because a read-only SQLite snapshot could not open: {exc}",
                    reason=str(exc),
                )
            else:
                result.fatal(
                    "read_only_db_snapshot_failed", f"Read-only SQLite snapshot failed: {exc}", reason=str(exc)
                )
    else:
        _check_database(config, result, now, now_fn)

    drain_loaded = _check_services(config, result, command_runner, ps_output_fn)
    _check_queue_drain(config, result, drain_loaded, now, now_fn)

    result.ok = not any(issue.severity == "fatal" for issue in result.issues)
    result.exit_code = 0 if result.ok else 1
    return result
