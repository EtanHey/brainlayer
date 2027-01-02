"""SQLite-vec based vector store for fast search.

Thin facade: VectorStore inherits from focused mixin modules.
See search_repo.py, kg_repo.py, session_repo.py for the extracted methods.
"""

import atexit
import errno
import fcntl
import glob
import hashlib
import json
import logging
import os
import stat
import struct
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

import apsw
import apsw.bestpractice
import apsw.ext
import sqlite_vec

from ._helpers import (  # noqa: I001
    _DEFAULT_MIN_CHARS as _DEFAULT_MIN_CHARS,
)
from ._helpers import (
    _SOURCE_MIN_CHARS as _SOURCE_MIN_CHARS,
)
from ._helpers import (
    _escape_fts5_query as _escape_fts5_query,
)
from ._helpers import (
    _safe_json_loads as _safe_json_loads,
)
from ._helpers import (
    serialize_f32 as serialize_f32,
)
from ._helpers import (
    source_aware_min_chars as source_aware_min_chars,
)
from .agent_provenance import is_hidden_source_class, normalize_source_class
from .chunk_origin import (
    CHUNK_ORIGIN_PRECOMPACT_CHECKPOINT,
    CHUNK_ORIGIN_UNKNOWN,
    detect_chunk_origin,
)
from .chunk_write import prepare_canonical_insert
from .dedupe import (
    compute_dedupe_fields,
    ensure_dedupe_schema,
    find_duplicate,
    merge_duplicate_chunk,
    merge_existing_chunk_seen,
    resolve_chunk_id,
)
from .embeddings import embedding_input
from .fts_readers import Readers
from .ingest_guard import reject_recursive_mcp_output
from .kg_repo import KGMixin
from .kg_schema import KG_CURRENT_FACTS_SQL
from .number_mask import mask_for_storage
from .paths import mkdir_runtime_directory
from .process_start import kernel_start_time, pid_start_time
from .schema_ddl_ledger import RuntimeDDLAudit, atomic_ddl_step
from .search_repo import SearchMixin
from .session_repo import SessionMixin
from .tag_normalization import ensure_tag_tombstone_schema
from .writer_policy import configure_writer_wal_policy
from .writer_telemetry import start_writer_span

logger = logging.getLogger(__name__)

_DEFAULT_BUSY_TIMEOUT_MS = 30_000
_DEFAULT_READ_BUSY_TIMEOUT_MS = 5_000
_DEFAULT_INDEX_TXN_BATCH = 250
_INDEX_DEADLINE_PROGRESS_STEPS = 1000
_MAX_APSW_BUSY_TIMEOUT_MS = 2_147_483_647
_MAX_INDEX_TXN_BATCH = 10_000
_WRITE_BUSY_TIMEOUT_STATE = threading.local()
_NO_EXEC_TRACE = object()
_sleep = time.sleep
_KNOWLEDGE_FTS_CLASS_SQL = "COALESCE(content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold')"
_OPERATIONAL_FTS_CLASS_SQL = "COALESCE(content_class, 'knowledge') = 'operational'"


class IndexDeadlineExceeded(RuntimeError):
    """Raised outside a write transaction when an index deadline expires."""

    def __init__(self, processed_count: int, *, input_complete: bool = False) -> None:
        super().__init__("index deadline exceeded")
        self.processed_count = processed_count
        # Only upsert can prove every admitted pair committed, including the
        # intentional admission omissions. A processed count alone cannot.
        self.input_complete = input_complete
        self.completed_input_count = 0  # Translated to adapter inputs by index_new.


def _positive_int_env(name: str, default: int, *, max_value: int = _MAX_APSW_BUSY_TIMEOUT_MS) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    if value <= 0 or value > max_value:
        return default
    return value


def _read_busy_timeout_ms() -> int:
    return _positive_int_env("BRAINLAYER_READ_BUSY_TIMEOUT_MS", _DEFAULT_READ_BUSY_TIMEOUT_MS)


def _index_txn_batch_size() -> int:
    return _positive_int_env("BRAINLAYER_INDEX_TXN_BATCH", _DEFAULT_INDEX_TXN_BATCH, max_value=_MAX_INDEX_TXN_BATCH)


def _write_busy_deadline() -> float | None:
    deadline = getattr(_WRITE_BUSY_TIMEOUT_STATE, "deadline", None)
    if isinstance(deadline, int | float):
        return float(deadline)
    return None


def _remaining_busy_deadline_ms(deadline: float) -> int:
    remaining_ms = int((deadline - time.monotonic()) * 1000)
    if remaining_ms <= 0:
        raise apsw.BusyError("write busy deadline exceeded")
    return max(1, min(remaining_ms, _MAX_APSW_BUSY_TIMEOUT_MS))


def _write_busy_timeout_ms() -> int:
    timeout_ms = getattr(_WRITE_BUSY_TIMEOUT_STATE, "timeout_ms", _DEFAULT_BUSY_TIMEOUT_MS)
    deadline = _write_busy_deadline()
    if deadline is not None:
        timeout_ms = min(int(timeout_ms), _remaining_busy_deadline_ms(deadline))
    return max(1, min(int(timeout_ms), _MAX_APSW_BUSY_TIMEOUT_MS))


def _default_write_busy_timeout_ms() -> int:
    return max(1, min(_DEFAULT_BUSY_TIMEOUT_MS, _MAX_APSW_BUSY_TIMEOUT_MS))


def _refresh_write_busy_timeout_for_deadline(conn: apsw.Connection) -> None:
    if _write_busy_deadline() is None:
        return
    conn.setbusytimeout(_write_busy_timeout_ms())


def _is_write_busy_cleanup_statement(statement) -> bool:
    if not isinstance(statement, str):
        return False
    sql = statement.lstrip().upper()
    return sql.startswith("ROLLBACK") or sql.startswith("RELEASE")


def _run_write_busy_exec_trace(trace, cursor, statement, bindings):
    if trace is _NO_EXEC_TRACE or trace is None:
        return True
    result = trace(cursor, statement, bindings)
    return True if result is None else result


def _install_write_busy_deadline_trace(conn: apsw.Connection):
    if _write_busy_deadline() is None:
        return _NO_EXEC_TRACE
    old_trace = conn.getexectrace()

    def refresh_timeout(cursor, statement, bindings):
        if _is_write_busy_cleanup_statement(statement):
            return _run_write_busy_exec_trace(old_trace, cursor, statement, bindings)
        _refresh_write_busy_timeout_for_deadline(conn)
        return _run_write_busy_exec_trace(old_trace, cursor, statement, bindings)

    conn.setexectrace(refresh_timeout)
    return old_trace


def _restore_write_busy_deadline_trace(conn: apsw.Connection, old_trace) -> None:
    if old_trace is _NO_EXEC_TRACE:
        return
    conn.setexectrace(old_trace)


@contextmanager
def temporary_write_busy_timeout_ms(timeout_ms: int, *, deadline: float | None = None):
    old_timeout = getattr(_WRITE_BUSY_TIMEOUT_STATE, "timeout_ms", None)
    old_deadline = getattr(_WRITE_BUSY_TIMEOUT_STATE, "deadline", None)
    _WRITE_BUSY_TIMEOUT_STATE.timeout_ms = max(1, min(int(timeout_ms), _MAX_APSW_BUSY_TIMEOUT_MS))
    if deadline is None:
        if hasattr(_WRITE_BUSY_TIMEOUT_STATE, "deadline"):
            delattr(_WRITE_BUSY_TIMEOUT_STATE, "deadline")
    else:
        _WRITE_BUSY_TIMEOUT_STATE.deadline = float(deadline)
    try:
        yield
    finally:
        if old_timeout is None:
            if hasattr(_WRITE_BUSY_TIMEOUT_STATE, "timeout_ms"):
                delattr(_WRITE_BUSY_TIMEOUT_STATE, "timeout_ms")
        else:
            _WRITE_BUSY_TIMEOUT_STATE.timeout_ms = old_timeout
        if old_deadline is None:
            if hasattr(_WRITE_BUSY_TIMEOUT_STATE, "deadline"):
                delattr(_WRITE_BUSY_TIMEOUT_STATE, "deadline")
        else:
            _WRITE_BUSY_TIMEOUT_STATE.deadline = old_deadline


def _set_busy_timeout_hook(conn: apsw.Connection) -> None:
    """Set busy_timeout on every new connection before any other hooks.

    APSW bestpractice hooks (connection_optimize) run PRAGMA optimize inside
    the Connection() constructor. Without busy_timeout set first, this PRAGMA
    fails with BusyError when other processes hold the DB lock.

    Caveat (S17, 2026-11-02): ``apsw.bestpractice.recommended`` starts with
    ``connection_busy_timeout``, which runs after this hook and resets the
    timeout to 100 ms before ``connection_optimize`` runs. Callers that need
    their own budget inside the constructor wrap the open in
    ``skip_connection_hooks("connection_busy_timeout", ...)``.
    """
    timeout_ms = _read_busy_timeout_ms() if conn.readonly("main") else _write_busy_timeout_ms()
    conn.setbusytimeout(timeout_ms)


# Register busy_timeout hook BEFORE best-practice hooks so it fires first.
# RuntimeStore temporarily suppresses connection_wal/connection_optimize while
# its APSW connection is constructed.  Those hooks mutate the database before
# a caller can install telemetry, which violates the runtime-open contract.
apsw.connection_hooks.insert(0, _set_busy_timeout_hook)
_CONNECTION_HOOK_STATE = threading.local()
_CONNECTION_MAINTENANCE_HOOKS = {
    apsw.bestpractice.connection_optimize,
    apsw.bestpractice.connection_wal,
}


def _apply_brainlayer_best_practices(connection: apsw.Connection) -> None:
    skip_maintenance = bool(getattr(_CONNECTION_HOOK_STATE, "skip_maintenance", False))
    skipped_names = getattr(_CONNECTION_HOOK_STATE, "skip_hook_names", frozenset())
    for hook in apsw.bestpractice.recommended:
        if not hook.__name__.startswith("connection_"):
            continue
        if skip_maintenance and hook in _CONNECTION_MAINTENANCE_HOOKS:
            continue
        if hook.__name__ in skipped_names:
            continue
        hook(connection)


@contextmanager
def skip_connection_hooks(*hook_names: str):
    """Skip APSW best-practice connection hooks, by name, for connections opened in this block.

    Thread-local, like ``skip_maintenance``. Names are matched against
    ``apsw.bestpractice.recommended`` entries, so an APSW release without a
    named hook is not an error.

    Hot writers pass ``connection_optimize`` (``PRAGMA optimize`` takes the
    write lock inside the ``Connection()`` constructor, before the caller can
    react) and ``connection_busy_timeout``: that hook resets the timeout
    ``_set_busy_timeout_hook`` installed to APSW's 100 ms, so every statement
    the constructor runs would otherwise wait 100 ms, not the caller's budget.
    """
    previous = getattr(_CONNECTION_HOOK_STATE, "skip_hook_names", None)
    _CONNECTION_HOOK_STATE.skip_hook_names = frozenset(previous or ()) | frozenset(hook_names)
    try:
        yield
    finally:
        if previous is None:
            delattr(_CONNECTION_HOOK_STATE, "skip_hook_names")
        else:
            _CONNECTION_HOOK_STATE.skip_hook_names = previous


_SQLITE_LOG_LOCK = threading.RLock()
_SQLITE_LOG_LEVEL = logging.ERROR


def _sqlite_log(errcode: int, message: str) -> None:
    """APSW's normal logging contract, with a retained callback for restoration."""
    global _SQLITE_LOG_LEVEL
    if errcode & 0xFF in {apsw.SQLITE_WARNING, apsw.SQLITE_NOTICE}:
        _SQLITE_LOG_LEVEL = min(_SQLITE_LOG_LEVEL, logging.WARNING)
    elif errcode == apsw.SQLITE_SCHEMA:
        _SQLITE_LOG_LEVEL = min(_SQLITE_LOG_LEVEL, logging.INFO)
    name = apsw.ext.result_string(errcode)
    logging.log(
        _SQLITE_LOG_LEVEL,
        "SQLITE_LOG: %s (%d) %s",
        message,
        errcode,
        name,
        extra={"sqlite_code": errcode, "sqlite_code_name": name, "sqlite_message": message},
    )


def _value_free_sqlite_log(errcode: int, _message: str) -> None:
    name = apsw.ext.result_string(errcode)
    logging.error(
        "SQLITE_LOG: code=%d class=%s", errcode, name, extra={"sqlite_code": errcode, "sqlite_code_name": name}
    )


_SQLITE_LOG_HANDLER = _sqlite_log


@contextmanager
def value_free_sqlite_logging():
    """Scope SQLite diagnostics process-wide, including all LogRecord fields.

    SQLite has no callback getter. BrainLayer owns its installed callback;
    nested/parallel scrub commands serialize and restore that exact identity.
    """
    global _SQLITE_LOG_HANDLER
    with _SQLITE_LOG_LOCK:
        previous = _SQLITE_LOG_HANDLER
        apsw.config(apsw.SQLITE_CONFIG_LOG, _value_free_sqlite_log)
        _SQLITE_LOG_HANDLER = _value_free_sqlite_log
        try:
            yield
        finally:
            apsw.config(apsw.SQLITE_CONFIG_LOG, previous)
            _SQLITE_LOG_HANDLER = previous


for _best_practice in apsw.bestpractice.recommended:
    if _best_practice.__name__ == "library_logging":
        apsw.config(apsw.SQLITE_CONFIG_LOG, _SQLITE_LOG_HANDLER)
    elif not _best_practice.__name__.startswith("connection_"):
        _best_practice()
apsw.connection_hooks.append(_apply_brainlayer_best_practices)


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _read_mmap_bytes() -> int:
    return max(_int_env("BRAINLAYER_READ_MMAP_BYTES", 2_000_000_000), 0)


def _configure_reader_pragmas(conn: apsw.Connection) -> None:
    conn.setbusytimeout(_read_busy_timeout_ms())
    cursor = conn.cursor()
    cursor.execute("PRAGMA wal_autocheckpoint = 0")
    cursor.execute(f"PRAGMA mmap_size = {_read_mmap_bytes()}")
    cursor.execute(f"PRAGMA cache_size = {_read_cache_size_kb()}")
    cursor.execute("PRAGMA query_only = ON")


def _is_retryable_init_error(exc: BaseException) -> bool:
    if isinstance(exc, apsw.BusyError):
        return True
    if isinstance(exc, apsw.SchemaChangeError):
        return "vtable constructor failed" in str(exc).lower()
    return False


def _read_cache_size_kb() -> int:
    return -abs(_int_env("BRAINLAYER_READ_CACHE_KB", 64_000))


def _write_synchronous_mode() -> str:
    """Return the requested safe writer durability mode; NORMAL is the WAL default."""
    mode = os.environ.get("BRAINLAYER_WRITE_SYNCHRONOUS", "NORMAL").strip().upper()
    return mode if mode in {"NORMAL", "FULL"} else "NORMAL"


def _configure_writer_pragmas(conn: apsw.Connection) -> str:
    """Apply WAL recycle policy; use NORMAL only for WAL, otherwise retain FULL."""
    configure_writer_wal_policy(conn)
    cursor = conn.cursor()
    journal_row = cursor.execute("PRAGMA journal_mode").fetchone()
    journal_mode = str(journal_row[0] if journal_row else "").lower()
    requested = _write_synchronous_mode()
    effective = requested if journal_mode == "wal" else "FULL"
    cursor.execute(f"PRAGMA synchronous = {effective}")
    return effective


class WriterInUseError(RuntimeError):
    """Raised when a live process already owns the writer pidfile."""


@contextmanager
def _open_cleanup_step():
    """Log ordinary cleanup errors, but let a request to stop propagate."""
    try:
        yield
    except Exception:
        logger.warning("Failed store-open cleanup step", exc_info=True)


class _NeedsWriter(Exception):
    """A read-only schema pass found work. Recheck from scratch under BEGIN IMMEDIATE."""


class VectorStore(SearchMixin, KGMixin, SessionMixin):
    """SQLite-vec based vector store.

    Core chunk CRUD and schema management live here.
    Search, KG, and session methods are inherited from mixin classes.
    """

    # Retry settings for DB init under contention (multiple MCP instances + enrichment)
    _INIT_MAX_RETRIES = max(_int_env("BRAINLAYER_INIT_MAX_RETRIES", 10), 1)
    _INIT_BASE_DELAY = 0.5  # seconds
    _INIT_MAX_DELAY = 30  # seconds
    _PIDFILE_REFS: dict[Path, int] = {}
    _PIDFILE_REF_PIDS: dict[Path, int] = {}
    _PIDFILE_REFS_LOCK = threading.Lock()
    _PIDFILE_ACQUIRE_LOCK = threading.Lock()
    _sole_writer = False  # True refuses a claim this process already holds (sole_writer_claim)
    _INIT_DB_LOCKS: dict[Path, threading.Lock] = {}
    _INIT_DB_LOCKS_LOCK = threading.Lock()

    def __init__(self, db_path: Path, readonly: bool = False, *, create: bool = True):
        self._create = create
        self._initialize_instance_state(db_path, readonly=readonly, create_parent=not readonly)
        with self._guard_open():
            if self._readonly:
                self._init_readonly_db()
            else:
                self._acquire_writer_pidfile()
                with self._init_db_thread_lock():
                    self._init_db_with_retry()
                    # Repair checkpoints and starts its own transaction after init commits.
                    if os.environ.get("BRAINLAYER_REPAIR") == "1":
                        self.repair_fts(rebuild_trigram=True)

    @contextmanager
    def _guard_open(self):
        """Release only this opener's resources, including on interruption."""
        try:
            yield
        except BaseException:
            try:
                self._discard_open_connection()
            finally:
                with _open_cleanup_step():
                    self._release_writer_pidfile()
            raise

    def _discard_open_connection(self) -> None:
        conn = getattr(self, "conn", None)
        if conn is None:
            return
        del self.conn
        # The audit normally rolls back, but its own schema read or COMMIT can fail.
        try:
            with _open_cleanup_step():
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
        finally:
            try:
                conn.close()
            except BaseException as close_error:
                # A dependent cursor may itself fail during close.
                with _open_cleanup_step():
                    conn.close(force=True)
                if not isinstance(close_error, Exception):
                    raise

    def _initialize_instance_state(self, db_path: Path, *, readonly: bool, create_parent: bool) -> None:
        self.db_path = db_path
        self._writer_pidfile_acquired = False
        if create_parent:
            mkdir_runtime_directory(self.db_path.parent)
        self._fts5_health_cache: dict[str, Any] = {}
        self._retrieval_strengthening_pending: dict[str, dict[str, float]] = {}
        self._retrieval_strengthening_query_count = 0
        self._retrieval_strengthening_flush_threshold = 100
        self._retrieval_strengthening_lock = threading.Lock()
        # Publish the reader state and bound together when a pooled store changes threads.
        self._checkpoint_count_cache: tuple[tuple[object, int], int] | None = None
        self._audit_recursion_count_cache: tuple[tuple[object, int], int] | None = None
        self._readonly = readonly or (self.db_path.exists() and not os.access(self.db_path, os.W_OK))

    def _init_db_thread_lock(self) -> threading.Lock:
        """Serialize same-process schema init for a DB path."""
        resolved_path = self.db_path.resolve()
        with self._INIT_DB_LOCKS_LOCK:
            lock = self._INIT_DB_LOCKS.get(resolved_path)
            if lock is None:
                lock = threading.Lock()
                self._INIT_DB_LOCKS[resolved_path] = lock
            return lock

    def _writer_pidfile_path(self) -> Path:
        pidfile_dir = Path(os.environ.get("BRAINLAYER_WRITER_PIDFILE_DIR", "/tmp")).expanduser()
        if not pidfile_dir.is_absolute():
            pidfile_dir = Path("/tmp") / pidfile_dir
        pidfile_dir = pidfile_dir.resolve()
        resolved_path = self.db_path.resolve()
        path_hash = hashlib.sha256(str(resolved_path).encode("utf-8")).hexdigest()[:16]
        return pidfile_dir / f"brainlayer-writer-{path_hash}-{resolved_path.name}.pid"

    def _acquire_writer_pidfile(self) -> None:
        pidfile = self._writer_pidfile_path()
        pidfile.parent.mkdir(parents=True, exist_ok=True)
        with self._PIDFILE_ACQUIRE_LOCK:
            self._reclaim_stale_writer_pidfiles(pidfile)
            pid = os.getpid()

            with self._PIDFILE_REFS_LOCK:
                if self._PIDFILE_REFS.get(pidfile, 0) > 0:
                    ref_pid = self._PIDFILE_REF_PIDS.get(pidfile)
                    if ref_pid is not None and ref_pid != pid:
                        self._PIDFILE_REFS.pop(pidfile, None)
                        self._PIDFILE_REF_PIDS.pop(pidfile, None)
                    elif self._sole_writer:
                        raise WriterInUseError(f"another writer is using {self.db_path} (pid {pid})")
                    else:
                        owner_pid, owner_start_time = self._read_writer_pidfile_owner(pidfile)
                        if owner_pid != pid or not self._pidfile_owner_matches(owner_pid, owner_start_time):
                            raise WriterInUseError(
                                f"pidfile ref mismatch for {self.db_path}; refusing to clear active refs"
                            )
                        self._claim_writer_pidfile_locked(pidfile, pid, previous_pid=ref_pid)
                        self._release_pidfile_at_exit()
                        return

            max_create_attempts = 4
            for attempt in range(max_create_attempts):
                try:
                    fd = os.open(pidfile, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                except FileExistsError:
                    if self._handle_existing_writer_pidfile(pidfile, pid):
                        return
                    if attempt < max_create_attempts - 1:
                        _sleep(0.01 * (attempt + 1))
                    continue
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    # A reaper can replace the empty file between exclusive create and flock.
                    try:
                        current = pidfile.lstat()
                    except FileNotFoundError:
                        continue
                    if not os.path.samestat(os.fstat(fd), current):
                        continue
                    os.write(fd, self._writer_pidfile_payload(pid))
                    with self._PIDFILE_REFS_LOCK:
                        self._claim_writer_pidfile_locked(pidfile, pid)
                except BaseException:
                    # Written but not yet counted: nobody would ever give this claim up.
                    if not self._writer_pidfile_acquired:
                        with _open_cleanup_step():
                            self._unlink_owned_writer_pidfile(pidfile)
                    raise
                finally:
                    os.close(fd)
                self._release_pidfile_at_exit()
                return
            raise WriterInUseError(
                f"could not acquire writer pidfile for {self.db_path} after {max_create_attempts} attempts"
            )

    def _claim_writer_pidfile_locked(self, pidfile: Path, pid: int, *, previous_pid: int | None = None) -> None:
        """Publish one claim while holding _PIDFILE_REFS_LOCK."""
        previous = self._PIDFILE_REFS.get(pidfile, 0)
        claim = [pidfile]
        try:
            self._PIDFILE_REFS[pidfile] = previous + 1
            self._PIDFILE_REF_PIDS[pidfile] = pid
            self._writer_pidfile_claim = claim
            self._writer_pidfile_acquired = True
        except BaseException:
            # Once acquired, _guard_open owns cleanup. Until then restore the
            # snapshot here: the increment itself may never have completed.
            if not self._writer_pidfile_acquired:
                claim.clear()
                if previous:
                    self._PIDFILE_REFS[pidfile] = previous
                    if previous_pid is None:
                        self._PIDFILE_REF_PIDS.pop(pidfile, None)
                else:
                    self._PIDFILE_REFS.pop(pidfile, None)
                    self._PIDFILE_REF_PIDS.pop(pidfile, None)
                    with _open_cleanup_step():
                        self._unlink_owned_writer_pidfile(pidfile)
            raise

    def _reclaim_stale_writer_pidfiles(self, pidfile: Path) -> None:
        # Legacy pidfiles do not record the database path. Sweep sibling hashes
        # for the same DB basename, then use db_path metadata when it exists.
        pattern = f"brainlayer-writer-*-{glob.escape(self.db_path.resolve().name)}.pid"
        for candidate in pidfile.parent.glob(pattern):
            self._reclaim_stale_writer_pidfile(candidate)

    def _reclaim_stale_writer_pidfile(self, pidfile: Path) -> None:
        with self._PIDFILE_REFS_LOCK:
            if self._PIDFILE_REFS.get(pidfile, 0) > 0:
                return
        fd = self._open_writer_pidfile_readonly(pidfile)
        if fd is None:
            return
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            owner_pid, owner_start_time, owner_db_path = self._read_writer_pidfile_record_fd(fd)
            if owner_db_path is not None and not self._pidfile_db_path_matches(owner_db_path):
                return
            if owner_pid is not None and self._pidfile_owner_matches(owner_pid, owner_start_time):
                return
            try:
                path_stat = pidfile.stat()
            except FileNotFoundError:
                return
            if os.path.samestat(os.fstat(fd), path_stat):
                try:
                    pidfile.unlink()
                except FileNotFoundError:
                    pass
        finally:
            os.close(fd)

    def _handle_existing_writer_pidfile(self, pidfile: Path, pid: int) -> bool:
        fd = self._open_writer_pidfile_readonly(pidfile)
        if fd is None:
            return False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if not isinstance(exc, BlockingIOError) and exc.errno not in {errno.EACCES, errno.EAGAIN}:
                    raise
                other_pid, other_start_time, other_db_path = self._read_writer_pidfile_record_fd(fd)
                if other_db_path is not None and not self._pidfile_db_path_matches(other_db_path):
                    return False
                if other_pid is not None and self._pidfile_owner_matches(other_pid, other_start_time):
                    raise WriterInUseError(f"another writer is using {self.db_path} (pid {other_pid})") from exc
                if other_pid is not None:
                    return False
                raise WriterInUseError(f"writer pidfile is locked for {self.db_path}") from exc
            other_pid, other_start_time = self._read_writer_pidfile_owner_fd(fd)
            if other_pid == pid and not self._sole_writer and self._pidfile_owner_matches(other_pid, other_start_time):
                with self._PIDFILE_REFS_LOCK:
                    self._claim_writer_pidfile_locked(pidfile, pid)
                self._release_pidfile_at_exit()
                return True
            if other_pid is not None and self._pidfile_owner_matches(other_pid, other_start_time):
                raise WriterInUseError(f"another writer is using {self.db_path} (pid {other_pid})")
            try:
                path_stat = pidfile.stat()
            except FileNotFoundError:
                return False
            if os.path.samestat(os.fstat(fd), path_stat):
                try:
                    pidfile.unlink()
                except FileNotFoundError:
                    pass
            return False
        finally:
            os.close(fd)

    @staticmethod
    def _open_writer_pidfile_readonly(pidfile: Path) -> int | None:
        try:
            candidate_stat = pidfile.lstat()
        except OSError:
            return None
        if not stat.S_ISREG(candidate_stat.st_mode):
            return None

        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(pidfile, flags)
        except OSError:
            return None
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                return None
        except OSError:
            os.close(fd)
            return None
        return fd

    @staticmethod
    def _read_writer_pidfile(pidfile: Path) -> int | None:
        return VectorStore._read_writer_pidfile_owner(pidfile)[0]

    @staticmethod
    def _read_writer_pidfile_owner(pidfile: Path) -> tuple[int | None, str | None]:
        try:
            pid, start_time, _db_path = VectorStore._parse_writer_pidfile_lines(
                pidfile.read_text(encoding="utf-8").splitlines()
            )
            return pid, start_time
        except (OSError, ValueError):
            return None, None

    @staticmethod
    def _read_writer_pidfile_fd(fd: int) -> int | None:
        return VectorStore._read_writer_pidfile_owner_fd(fd)[0]

    @staticmethod
    def _read_writer_pidfile_owner_fd(fd: int) -> tuple[int | None, str | None]:
        pid, start_time, _db_path = VectorStore._read_writer_pidfile_record_fd(fd)
        return pid, start_time

    @staticmethod
    def _read_writer_pidfile_record_fd(fd: int) -> tuple[int | None, str | None, str | None]:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            return VectorStore._parse_writer_pidfile_lines(os.read(fd, 4096).decode("utf-8").splitlines())
        except (OSError, ValueError):
            return None, None, None

    @staticmethod
    def _parse_writer_pidfile_lines(lines: list[str]) -> tuple[int | None, str | None, str | None]:
        if not lines:
            return None, None, None
        pid = int(lines[0].strip())
        start_time = None
        db_path = None
        for line in lines[1:]:
            key, separator, value = line.strip().partition("=")
            if not separator:
                continue
            if key == "start_time":
                start_time = start_time or value.strip() or None
            elif key == "kernel_start":  # says it surely; start_time depends on its writer's zone and language
                start_time = value.strip() or start_time
            elif key == "db_path":
                db_path = value.strip() or None
        return pid, start_time, db_path

    def _writer_pidfile_payload(self, pid: int) -> bytes:
        start_time = VectorStore._pid_start_time(pid)
        lines = [str(pid)]
        if start_time:
            lines.append(f"start_time={start_time}")
        lines.append(f"db_path={self.db_path.resolve()}")
        # Last: 1.6.49 reads 512 bytes, which stay the ones it knows.
        if kernel_start := kernel_start_time(pid):
            lines.append(f"kernel_start={kernel_start}")
        return ("\n".join(lines) + "\n").encode("utf-8")

    def _pidfile_owner_matches(self, pid: int, start_time: str | None) -> bool:
        if not self._pid_is_alive(pid):
            return False
        if not start_time:
            return True
        current_start_time = kernel_start_time(pid) if start_time.startswith("kernel:") else self._pid_start_time(pid)
        return current_start_time is None or current_start_time == start_time

    def _pidfile_db_path_matches(self, db_path: str) -> bool:
        try:
            return Path(db_path).expanduser().resolve() == self.db_path.resolve()
        except (OSError, RuntimeError, ValueError):
            return False

    @staticmethod
    def _pid_start_time(pid: int) -> str | None:
        return pid_start_time(pid)

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _release_pidfile_at_exit(self) -> None:
        # The exit list must not hold the store: one dropped without close() kept its
        # database files open, and a closed one its memory, until the process ended.
        # Exit and a late close() share one claim, so it is given up once.
        self._pidfile_exit_release = partial(self._drop_pidfile_claim, self._writer_pidfile_claim)
        atexit.register(self._pidfile_exit_release)

    def _release_writer_pidfile(self) -> None:
        if not self._writer_pidfile_acquired:
            return
        self._drop_pidfile_claim(getattr(self, "_writer_pidfile_claim", []))
        self._writer_pidfile_acquired = False
        atexit.unregister(getattr(self, "_pidfile_exit_release", None))

    @classmethod
    def _unlink_owned_writer_pidfile(cls, pidfile: Path, start_time: str | None = None) -> None:
        if cls._read_writer_pidfile(pidfile) == os.getpid():
            # A sole claim also knows its start time: another one is a reused pid's claim.
            if start_time and cls._read_writer_pidfile_owner(pidfile)[1] not in (None, start_time):
                return
            try:
                pidfile.unlink()
            except FileNotFoundError:
                pass

    @classmethod
    def _drop_pidfile_claim(cls, claim: list[Any]) -> None:
        with cls._PIDFILE_REFS_LOCK:
            if not claim:
                return
            pidfile = claim[0]
            refs = cls._PIDFILE_REFS.get(pidfile, 0)
            if refs <= 1:
                # First: a file that could not go leaves the claim whole, so the release can be repeated.
                cls._unlink_owned_writer_pidfile(*claim)
            try:
                cls._settle_pidfile_claim(claim, pidfile, refs - 1)
            except BaseException:
                # Stopped halfway. Under this lock the same values can be set again.
                cls._settle_pidfile_claim(claim, pidfile, refs - 1)
                raise

    @classmethod
    def _settle_pidfile_claim(cls, claim: list[Any], pidfile: Path, left: int) -> None:
        # The claim goes first. A stop after that can leave the count too high, which keeps the file
        # until the process ends; the other way round a repeat would take a sibling's claim.
        claim.clear()
        if left > 0:
            cls._PIDFILE_REFS[pidfile] = left
        else:
            cls._PIDFILE_REFS.pop(pidfile, None)
            cls._PIDFILE_REF_PIDS.pop(pidfile, None)

    def _init_readonly_db(self) -> None:
        """Open an existing DB in readonly mode without running migrations."""
        self._fts_readers = Readers()
        self.conn = apsw.Connection(str(self.db_path), flags=apsw.SQLITE_OPEN_READONLY)
        self.conn.enableloadextension(True)
        self.conn.loadextension(sqlite_vec.loadable_path())
        self.conn.enableloadextension(False)
        _configure_reader_pragmas(self.conn)

        cursor = self.conn.cursor()
        existing_tables = {
            row[0] for row in cursor.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")
        }
        chunk_columns = {row[1] for row in cursor.execute("PRAGMA table_info(chunks)")}
        self._has_chunk_origin = "chunk_origin" in chunk_columns
        self._has_content_class = "content_class" in chunk_columns
        self._has_provenance_class = "provenance_class" in chunk_columns
        self._has_source_class = "source_class" in chunk_columns
        self._has_superseded_by = "superseded_by" in chunk_columns
        self._has_invalid_at = "invalid_at" in chunk_columns
        self._binary_index_available = "chunk_vectors_binary" in existing_tables
        self._trigram_fts_available = "chunks_fts_trigram" in existing_tables
        self._chunk_tags_available = "chunk_tags" in existing_tables
        self._local = threading.local()

    def _invalidate_checkpoint_count_cache(self) -> None:
        self._checkpoint_count_cache = None

    def _invalidate_audit_recursion_count_cache(self) -> None:
        self._audit_recursion_count_cache = None

    def _invalidate_filtered_count_caches(self) -> None:
        self._invalidate_checkpoint_count_cache()
        self._invalidate_audit_recursion_count_cache()

    def _checkpoint_wal_full(self, cursor) -> None:
        try:
            cursor.execute("PRAGMA wal_checkpoint(FULL)")
        except apsw.Error:
            pass

    def _init_db_with_retry(self) -> None:
        """Initialize DB with retry on BusyError.

        Multiple BrainLayer processes (MCP instances, CLI, enrichment) may
        contend for write locks during DDL. Retry with exponential backoff
        instead of crashing on the first BusyError.
        """
        last_err = None
        start = time.monotonic()
        retry_budget = max(int(self._INIT_MAX_RETRIES), 1)
        deadline = _write_busy_deadline()
        for attempt in range(retry_budget):
            if deadline is not None and time.monotonic() >= deadline:
                raise last_err or apsw.BusyError("write busy deadline exceeded")
            try:
                self._init_db()
                self._record_runtime_ddl_success()
                self._finish_init_writer_telemetry("completed")
                self._restore_default_write_busy_timeout()
                self._optimize_after_open()
                return
            except BaseException as exc:
                retryable = _is_retryable_init_error(exc)
                try:
                    with _open_cleanup_step():
                        self._finish_init_writer_telemetry("error", error=f"{type(exc).__name__}: {exc}")
                    # Recording a failure would reacquire the write lock after rollback.
                    if isinstance(exc, Exception):
                        with _open_cleanup_step():
                            self._record_runtime_ddl_failure(exc, retryable=retryable)
                finally:
                    self._discard_open_connection()
                if not retryable:
                    raise
                last_err = exc
                delay = min(self._INIT_BASE_DELAY * (2**attempt), self._INIT_MAX_DELAY)
                import sys

                elapsed = time.monotonic() - start
                print(
                    f"  DB init retryable SQLite error (attempt {attempt + 1}/{retry_budget}), "
                    f"elapsed {elapsed:.1f}s, retrying in {delay:.1f}s...",
                    file=sys.stderr,
                )
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or delay >= remaining:
                        raise last_err
                _sleep(delay)
        raise last_err  # type: ignore[misc]

    def _finish_init_writer_telemetry(self, outcome: str, *, error: str | None = None) -> None:
        span = getattr(self, "_init_writer_telemetry_span", None)
        self._init_writer_telemetry_span = None
        if span is not None:
            span.finish(outcome, error=error)

    def _restore_default_write_busy_timeout(self) -> None:
        conn = getattr(self, "conn", None)
        if conn is None:
            return
        _restore_write_busy_deadline_trace(
            conn,
            getattr(self, "_init_write_busy_deadline_trace", _NO_EXEC_TRACE),
        )
        self._init_write_busy_deadline_trace = _NO_EXEC_TRACE
        try:
            if conn.readonly("main"):
                return
        except apsw.Error:
            return
        conn.setbusytimeout(_default_write_busy_timeout_ms())

    def _optimize_after_open(self) -> None:
        """Defer APSW's planner sampling until commit, without waiting for a writer."""
        if getattr(_CONNECTION_HOOK_STATE, "skip_maintenance", False):
            return
        if "connection_optimize" in getattr(_CONNECTION_HOOK_STATE, "skip_hook_names", ()):
            return
        # The init deadline trace has been removed so it cannot reset this timeout.
        try:
            self.conn.setbusytimeout(0)
            apsw.bestpractice.connection_optimize(self.conn)
        except (apsw.BusyError, apsw.ReadOnlyError):
            pass
        except Exception:
            logger.warning("Could not refresh SQLite planner statistics after open", exc_info=True)
        finally:
            self.conn.setbusytimeout(_default_write_busy_timeout_ms())

    def _record_runtime_ddl_success(self) -> None:
        audit = getattr(self, "_ddl_audit", None)
        if audit is not None:
            audit.finish_success()
            self.conn.execute("COMMIT")
            if getattr(self, "_init_needs_checkpoint", False):
                # Only after the one-time chunk-origin backfill, as before #618; a FULL
                # checkpoint on every writer open would stall startup behind readers.
                self._checkpoint_wal_full(self.conn.cursor())
        self._init_needs_checkpoint = False
        self._ddl_audit = None

    def _record_runtime_ddl_failure(self, exc: BaseException, *, retryable: bool) -> None:
        audit, self._ddl_audit = getattr(self, "_ddl_audit", None), None
        if audit is not None:
            audit.finish_failure(exc, retryable=retryable)

    def _init_db(self) -> None:
        """Initialize database with vector extension."""
        self._ddl_audit = None
        self._init_needs_checkpoint = False
        # optimize can acquire the writer inside Connection(), before our first check.
        with skip_connection_hooks("connection_optimize"):
            if self._create:
                self.conn = apsw.Connection(str(self.db_path))
            else:
                self.conn = apsw.Connection(str(self.db_path), flags=apsw.SQLITE_OPEN_READWRITE)

        # Set busy timeout IMMEDIATELY via APSW native method — before any DDL.
        self.conn.setbusytimeout(_write_busy_timeout_ms())
        self._init_write_busy_deadline_trace = _install_write_busy_deadline_trace(self.conn)

        self.conn.enableloadextension(True)
        self.conn.loadextension(sqlite_vec.loadable_path())
        self.conn.enableloadextension(False)

        self._init_writer_telemetry_span = start_writer_span(
            self.conn,
            db_path=self.db_path,
            producer="vector_store",
            lane="maintenance",
            operation="init",
            span_kind="writer_operation",
            transaction_mode="explicit",
        )

        cursor = self.conn.cursor()
        cursor.execute("PRAGMA journal_mode = WAL")
        _configure_writer_pragmas(self.conn)

        # Use the very same schema pass for both snapshots. SQLite permits no-op
        # CREATE IF NOT EXISTS in query_only mode, but refuses real DDL or DML.
        # Never promote a stale WAL snapshot or carry a repair decision forward.
        if cursor.execute("SELECT 1 FROM sqlite_schema WHERE name='chunks'").fetchall():
            self.conn.execute("PRAGMA query_only = ON")
            try:
                self.conn.execute("BEGIN")
                self._ensure_schema(check_only=True)
            except (_NeedsWriter, apsw.ReadOnlyError):
                if self.conn.in_transaction:
                    self.conn.execute("ROLLBACK")
            else:
                self.conn.execute("COMMIT")
                return
            finally:
                self.conn.execute("PRAGMA query_only = OFF")

        self.conn.execute("BEGIN IMMEDIATE")
        self._ddl_audit = RuntimeDDLAudit.begin(
            self.conn, path=f"{type(self).__module__}.{type(self).__qualname__}._init_db"
        )
        self._ensure_schema(check_only=False)

    def _ensure_schema(self, *, check_only: bool) -> None:
        cursor = self.conn.cursor()
        definitions = dict(cursor.execute("SELECT name, sql FROM sqlite_schema WHERE type IN ('trigger', 'view')"))

        def replace_definition(sql: str) -> None:
            # SQLite omits IF NOT EXISTS and surrounding whitespace in sqlite_schema.
            expected = sql.strip().replace(" IF NOT EXISTS", "", 1)
            _, kind, name, _ = expected.split(None, 3)
            if check_only:
                if definitions.get(name) != expected:
                    raise _NeedsWriter
                return
            cursor.execute(f"DROP {kind} IF EXISTS {name}")
            cursor.execute(sql)

        # Create tables
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                metadata TEXT NOT NULL,
                source_file TEXT NOT NULL,
                project TEXT,
                content_type TEXT,
                value_type TEXT,
                char_count INTEGER,
                source TEXT,
                sender TEXT,
                language TEXT,
                conversation_id TEXT,
                position INTEGER,
                source_end_offset INTEGER,
                source_last_queued_at REAL,
                context_summary TEXT,
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                provenance_class TEXT,
                source_class TEXT,
                chunk_origin TEXT DEFAULT 'unknown',
                content_class TEXT DEFAULT 'knowledge',
                content_hash TEXT,
                valid_from TEXT,
                invalid_at TEXT,
                sys_period_start TEXT DEFAULT '0001-01-01T00:00:00.000000Z',
                sys_period_end TEXT DEFAULT '9999-12-31T23:59:59.999999Z'
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                name TEXT PRIMARY KEY,
                applied_at TEXT NOT NULL,
                details TEXT
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS agent_profiles (
                agent_id TEXT PRIMARY KEY,
                profile_json TEXT NOT NULL,
                updated_at REAL NOT NULL,
                notes TEXT
            )
        """)
        atomic_brick_migration_applied = (
            cursor.execute("SELECT 1 FROM schema_migrations WHERE name = 'atomic_brick_chunks_v1'").fetchone()
            is not None
        )

        # Add columns if upgrading existing DB
        existing_cols = {row[1] for row in cursor.execute("PRAGMA table_info(chunks)")}
        atomic_brick_cols = {"brick_id", "source_uri", "status", "ingested_at", "topic_cluster"}
        needs_atomic_brick_backfill = (
            not atomic_brick_cols.issubset(existing_cols) or not atomic_brick_migration_applied
        )
        for col, typ in [
            ("source", "TEXT"),
            ("sender", "TEXT"),
            ("language", "TEXT"),
            ("conversation_id", "TEXT"),
            ("position", "INTEGER"),
            ("context_summary", "TEXT"),
            ("tags", "TEXT"),
            ("tag_confidence", "REAL"),
            ("summary", "TEXT"),
            ("summary_v2", "TEXT"),
            ("importance", "REAL"),
            ("intent", "TEXT"),
            ("enriched_at", "TEXT"),
            ("enrich_status", "TEXT"),
            ("enrichment_version", "TEXT DEFAULT '1.0'"),
            ("primary_symbols", "TEXT"),
            ("resolved_query", "TEXT"),
            ("key_facts", "TEXT"),
            ("resolved_queries", "TEXT"),
            ("raw_entities_json", "TEXT"),
            ("provenance_class", "TEXT"),
            ("enrichment_model", "TEXT"),
            ("enrichment_backend", "TEXT"),
            ("epistemic_level", "TEXT"),
            ("version_scope", "TEXT"),
            ("debt_impact", "TEXT"),
            ("external_deps", "TEXT"),
            ("created_at", "TEXT"),
            ("sentiment_label", "TEXT"),
            ("sentiment_score", "REAL"),
            ("sentiment_signals", "TEXT"),
            ("half_life_days", "REAL DEFAULT 30.0"),
            ("last_retrieved", "REAL DEFAULT NULL"),
            ("retrieval_count", "INTEGER DEFAULT 0"),
            ("decay_score", "REAL DEFAULT 1.0"),
            ("pinned", "INTEGER DEFAULT 0"),
            ("archived", "INTEGER DEFAULT 0"),
            # Lifecycle columns (chunk lifecycle management)
            ("superseded_by", "TEXT"),
            ("aggregated_into", "TEXT"),
            ("archived_at", "TEXT"),
            ("chunk_origin", "TEXT DEFAULT 'unknown'"),
            ("content_class", "TEXT DEFAULT 'knowledge'"),
            ("seen_count", "INTEGER DEFAULT 1"),
            ("last_seen_at", "TEXT"),
            ("content_hash", "TEXT"),
            ("dedupe_hash", "TEXT"),
            ("simhash", "TEXT"),
            ("simhash_band_0", "TEXT"),
            ("simhash_band_1", "TEXT"),
            ("simhash_band_2", "TEXT"),
            ("simhash_band_3", "TEXT"),
            # Atomic-brick compatibility columns. Embeddings remain in sqlite-vec
            # virtual tables; these fields provide ledger/status metadata without
            # duplicating vector blobs inside chunks.
            ("brick_id", "TEXT"),
            ("source_uri", "TEXT"),
            ("status", "TEXT DEFAULT 'active'"),
            ("ingested_at", "INTEGER"),
            ("source_end_offset", "INTEGER"),
            ("source_last_queued_at", "REAL"),
            ("topic_cluster", "TEXT"),
            ("preview_text", "TEXT"),
        ]:
            if col not in existing_cols:
                cursor.execute(f"ALTER TABLE chunks ADD COLUMN {col} {typ}")
        self._has_chunk_origin = True
        self._has_content_class = True
        self._has_provenance_class = True
        self._has_source_class = "source_class" in existing_cols
        self._has_superseded_by = True
        ensure_dedupe_schema(self.conn)
        # T3 PR 3.1 side tables. Fresh, bootstrapped and offline-migrated databases get them here;
        # the live database gets them only from the reviewed `brainlayer.t3_thread_tables` migration.
        from .t3_thread_tables import ensure_t3_thread_tables

        ensure_t3_thread_tables(cursor)

        migration_name = "2026_05_16_fm6_chunk_origin"
        migration_done = cursor.execute(
            "SELECT 1 FROM schema_migrations WHERE name = ?",
            (migration_name,),
        ).fetchone()
        if migration_done is None:
            if check_only:
                raise _NeedsWriter
            self._init_needs_checkpoint = True
            cursor.execute(
                """
                UPDATE chunks
                SET chunk_origin = ?
                WHERE COALESCE(chunk_origin, ?) != ?
                  AND (
                    LOWER(LTRIM(content, char(9) || char(10) || char(11) || char(12) || char(13) || char(32)))
                        LIKE '[precompact checkpoint]%'
                    OR LOWER(LTRIM(content, char(9) || char(10) || char(11) || char(12) || char(13) || char(32)))
                        LIKE '# precompact checkpoint%'
                    OR LOWER(LTRIM(content, char(9) || char(10) || char(11) || char(12) || char(13) || char(32)))
                        LIKE 'session-restore%'
                    OR LOWER(LTRIM(content, char(9) || char(10) || char(11) || char(12) || char(13) || char(32)))
                        LIKE '# session-restore%'
                    OR LOWER(SUBSTR(LTRIM(content, char(9) || char(10) || char(11) || char(12) || char(13) || char(32)), 1, 1024))
                        LIKE '%content="[precompact checkpoint]%'
                    OR LOWER(SUBSTR(LTRIM(content, char(9) || char(10) || char(11) || char(12) || char(13) || char(32)), 1, 1024))
                        LIKE '%content=''[precompact checkpoint]%'
                    OR LOWER(SUBSTR(LTRIM(content, char(9) || char(10) || char(11) || char(12) || char(13) || char(32)), 1, 1024))
                        LIKE '%"content": "[precompact checkpoint]%'
                    OR LOWER(SUBSTR(LTRIM(content, char(9) || char(10) || char(11) || char(12) || char(13) || char(32)), 1, 1024))
                        LIKE '%''content'': ''[precompact checkpoint]%'
                  )
                """,
                (
                    CHUNK_ORIGIN_PRECOMPACT_CHECKPOINT,
                    CHUNK_ORIGIN_UNKNOWN,
                    CHUNK_ORIGIN_PRECOMPACT_CHECKPOINT,
                ),
            )
            backfilled = self.conn.changes()
            cursor.execute(
                "INSERT OR IGNORE INTO schema_migrations (name, applied_at, details) VALUES (?, ?, ?)",
                (
                    migration_name,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps({"backfilled_precompact_checkpoints": backfilled}),
                ),
            )
            self._invalidate_filtered_count_caches()

        enrich_status_migration_name = "2026_05_26_enrich_status_v1"
        enrich_status_migration_done = cursor.execute(
            "SELECT 1 FROM schema_migrations WHERE name = ?",
            (enrich_status_migration_name,),
        ).fetchone()
        if enrich_status_migration_done is None:
            if check_only:
                raise _NeedsWriter
            cursor.execute(
                """
                UPDATE chunks
                SET enriched_at = NULL
                WHERE enriched_at IS NOT NULL
                  AND TRIM(enriched_at) = ''
                """
            )
            cursor.execute(
                """
                UPDATE chunks
                SET enrich_status = 'success'
                WHERE enriched_at IS NOT NULL
                  AND TRIM(enriched_at) != ''
                  AND enriched_at NOT LIKE 'skipped:%'
                  AND enrich_status IS NULL
                """
            )
            success_backfilled = self.conn.changes()
            cursor.execute(
                """
                UPDATE chunks
                SET enrich_status = NULLIF(TRIM(SUBSTR(enriched_at, LENGTH('skipped:') + 1)), ''),
                    enriched_at = NULL
                WHERE enriched_at LIKE 'skipped:%'
                """
            )
            skipped_backfilled = self.conn.changes()
            cursor.execute(
                "INSERT OR IGNORE INTO schema_migrations (name, applied_at, details) VALUES (?, ?, ?)",
                (
                    enrich_status_migration_name,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(
                        {
                            "success_backfilled": success_backfilled,
                            "skipped_backfilled": skipped_backfilled,
                        }
                    ),
                ),
            )

        if needs_atomic_brick_backfill:
            if check_only:
                raise _NeedsWriter
            self._backfill_atomic_brick_columns(cursor)
            cursor.execute("""
                INSERT OR REPLACE INTO schema_migrations(name, applied_at)
                VALUES ('atomic_brick_chunks_v1', datetime('now'))
            """)

        # Indexes for filtering
        for idx, col in [
            ("idx_chunks_source", "source"),
            ("idx_chunks_sender", "sender"),
            ("idx_chunks_conversation", "conversation_id"),
            ("idx_chunks_intent", "intent"),
            ("idx_chunks_importance", "importance"),
            ("idx_chunks_enriched", "enriched_at"),
            ("idx_chunks_enrich_status", "enrich_status"),
            ("idx_chunks_created", "created_at"),
            ("idx_chunks_sentiment", "sentiment_label"),
            ("idx_chunks_project", "project"),
            ("idx_chunks_content_type", "content_type"),
            ("idx_chunks_language", "language"),
            ("idx_chunks_chunk_origin", "chunk_origin"),
            ("idx_chunks_content_class", "content_class"),
            ("idx_chunks_source_uri", "source_uri"),
            ("idx_chunks_status", "status"),
            ("idx_chunks_ingested_at", "ingested_at"),
            ("idx_chunks_topic_cluster", "topic_cluster"),
        ]:
            cursor.execute(f"CREATE INDEX IF NOT EXISTS {idx} ON chunks({col})")
        if self._has_source_class:
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source_class ON chunks(source_class)")
        cursor.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_chunks_brick_id ON chunks(brick_id) WHERE brick_id IS NOT NULL"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_decay_score ON chunks(decay_score) WHERE archived_at IS NULL"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_last_retrieved ON chunks(last_retrieved) WHERE archived_at IS NULL"
        )

        # Vector table (1024 dims for bge-large-en-v1.5)
        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors USING vec0(
                chunk_id TEXT PRIMARY KEY,
                embedding FLOAT[1024]
            )
        """)
        existing_tables = {
            row[0] for row in cursor.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")
        }
        self._binary_index_available = "chunk_vectors_binary" in existing_tables
        if not self._binary_index_available:
            if check_only:
                raise _NeedsWriter
            try:
                cursor.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors_binary USING vec0(
                        chunk_id TEXT PRIMARY KEY,
                        embedding BIT[1024]
                    )
                """)
                self._binary_index_available = True
            except apsw.ReadOnlyError:
                self._binary_index_available = False

        # FTS5 full-text search — indexes content + enrichment metadata
        # for better keyword matches on summaries, tags, and resolved queries.
        _FTS5_COLUMNS = "content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id UNINDEXED"
        _TRIGRAM_TOKENIZER = "trigram"

        # Capture before even the legacy schema migration drops triggers. Compare
        # SQLite's stored CREATE text on both sides so no second SQL copy can drift.
        trigger_sql = "SELECT name, sql FROM sqlite_schema WHERE type='trigger' AND name GLOB 'chunks_fts_*'"
        previous_triggers = dict(cursor.execute(trigger_sql))

        # Detect old single-column FTS5 schema and rebuild if needed.
        # FTS5 virtual tables can't be ALTERed — must drop and recreate.
        _needs_fts_rebuild = False
        try:
            fts_cols = {row[1] for row in cursor.execute("PRAGMA table_info(chunks_fts)")}
            if fts_cols and ("summary" not in fts_cols or "key_facts" not in fts_cols):
                _needs_fts_rebuild = True
        except Exception:
            pass  # Table doesn't exist yet, will be created below

        if _needs_fts_rebuild:
            if check_only:
                raise _NeedsWriter
            # Drop + recreate is all-or-nothing (#618): a failure part-way must not
            # leave chunks_fts missing or half-replaced with no record of it.
            _fts_targets = [
                "chunks_fts",
                "chunks_fts_operational",
                "chunks_fts_insert",
                "chunks_fts_operational_insert",
                "chunks_fts_delete",
                "chunks_fts_operational_delete",
                "chunks_fts_update",
                "chunks_fts_operational_update",
            ]
            with atomic_ddl_step(self.conn, self._ddl_audit, "fts_schema_rebuild", targets=_fts_targets):
                cursor.execute("DROP TRIGGER IF EXISTS chunks_fts_insert")
                cursor.execute("DROP TRIGGER IF EXISTS chunks_fts_operational_insert")
                cursor.execute("DROP TRIGGER IF EXISTS chunks_fts_delete")
                cursor.execute("DROP TRIGGER IF EXISTS chunks_fts_operational_delete")
                cursor.execute("DROP TRIGGER IF EXISTS chunks_fts_update")
                cursor.execute("DROP TRIGGER IF EXISTS chunks_fts_operational_update")
                cursor.execute("DROP TABLE IF EXISTS chunks_fts")
                cursor.execute("DROP TABLE IF EXISTS chunks_fts_operational")
                # Same statement text as the IF NOT EXISTS creates below, so the stored
                # SQL matches the runtime contract's normalized definition hashes.
                cursor.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                {_FTS5_COLUMNS}
            )
        """)
                cursor.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_operational USING fts5(
                {_FTS5_COLUMNS}
            )
        """)

        cursor.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                {_FTS5_COLUMNS}
            )
        """)
        cursor.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_operational USING fts5(
                {_FTS5_COLUMNS}
            )
        """)
        cursor.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_trigram USING fts5(
                {_FTS5_COLUMNS},
                tokenize='{_TRIGRAM_TOKENIZER}'
            )
        """)
        self._trigram_fts_available = True
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunk_fts_rowids (
                chunk_id TEXT PRIMARY KEY,
                fts_rowid INTEGER,
                trigram_rowid INTEGER,
                operational_rowid INTEGER
            )
        """)
        rowid_cols = {row[1] for row in cursor.execute("PRAGMA table_info(chunk_fts_rowids)")}
        if "operational_rowid" not in rowid_cols:
            cursor.execute("ALTER TABLE chunk_fts_rowids ADD COLUMN operational_rowid INTEGER")

        # FTS5 sync triggers — keep summary/tags/resolved_query in sync
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_insert AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                SELECT
                    new.content,
                    new.summary,
                    new.tags,
                    new.resolved_query,
                    new.key_facts,
                    new.resolved_queries,
                    new.id
                WHERE COALESCE(new.content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold');
                INSERT INTO chunk_fts_rowids(chunk_id, fts_rowid)
                SELECT new.id, last_insert_rowid()
                WHERE COALESCE(new.content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold')
                ON CONFLICT(chunk_id) DO UPDATE SET fts_rowid = excluded.fts_rowid;
            END
        """)
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_operational_insert AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts_operational(
                    content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id
                )
                SELECT
                    new.content,
                    new.summary,
                    new.tags,
                    new.resolved_query,
                    new.key_facts,
                    new.resolved_queries,
                    new.id
                WHERE COALESCE(new.content_class, 'knowledge') = 'operational';
                INSERT INTO chunk_fts_rowids(chunk_id, operational_rowid)
                SELECT new.id, last_insert_rowid()
                WHERE COALESCE(new.content_class, 'knowledge') = 'operational'
                ON CONFLICT(chunk_id) DO UPDATE SET operational_rowid = excluded.operational_rowid;
            END
        """)
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_trigram_insert AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts_trigram(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                SELECT
                    new.content,
                    new.summary,
                    new.tags,
                    new.resolved_query,
                    new.key_facts,
                    new.resolved_queries,
                    new.id
                WHERE COALESCE(new.content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold');
                INSERT INTO chunk_fts_rowids(chunk_id, trigram_rowid)
                SELECT new.id, last_insert_rowid()
                WHERE COALESCE(new.content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold')
                ON CONFLICT(chunk_id) DO UPDATE SET trigram_rowid = excluded.trigram_rowid;
            END
        """)
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_delete AFTER DELETE ON chunks BEGIN
                DELETE FROM chunks_fts
                WHERE rowid = (SELECT fts_rowid FROM chunk_fts_rowids WHERE chunk_id = old.id);
                DELETE FROM chunks_fts_trigram
                WHERE rowid = (SELECT trigram_rowid FROM chunk_fts_rowids WHERE chunk_id = old.id);
                DELETE FROM chunks_fts_operational
                WHERE rowid = (SELECT operational_rowid FROM chunk_fts_rowids WHERE chunk_id = old.id);
                DELETE FROM chunk_fts_rowids WHERE chunk_id = old.id;
            END
        """)
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_trigram_delete AFTER DELETE ON chunks BEGIN
                DELETE FROM chunks_fts
                WHERE rowid = (SELECT fts_rowid FROM chunk_fts_rowids WHERE chunk_id = old.id);
                DELETE FROM chunks_fts_trigram
                WHERE rowid = (SELECT trigram_rowid FROM chunk_fts_rowids WHERE chunk_id = old.id);
                DELETE FROM chunks_fts_operational
                WHERE rowid = (SELECT operational_rowid FROM chunk_fts_rowids WHERE chunk_id = old.id);
                DELETE FROM chunk_fts_rowids WHERE chunk_id = old.id;
            END
        """)
        for obsolete in ("chunks_fts_operational_delete", "chunks_fts_operational_update", "chunks_fts_trigram_update"):
            if obsolete in definitions:
                if check_only:
                    raise _NeedsWriter
                cursor.execute(f"DROP TRIGGER IF EXISTS {obsolete}")
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_update
            AFTER UPDATE OF content, summary, tags, resolved_query, key_facts, resolved_queries, content_class ON chunks BEGIN
                DELETE FROM chunks_fts
                WHERE rowid = (SELECT fts_rowid FROM chunk_fts_rowids WHERE chunk_id = old.id);
                DELETE FROM chunks_fts_operational
                WHERE rowid = (SELECT operational_rowid FROM chunk_fts_rowids WHERE chunk_id = old.id);
                DELETE FROM chunks_fts_trigram
                WHERE rowid = (SELECT trigram_rowid FROM chunk_fts_rowids WHERE chunk_id = old.id);
                DELETE FROM chunk_fts_rowids WHERE chunk_id = old.id;
                INSERT INTO chunks_fts(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                SELECT
                    new.content,
                    new.summary,
                    new.tags,
                    new.resolved_query,
                    new.key_facts,
                    new.resolved_queries,
                    new.id
                WHERE COALESCE(new.content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold');
                INSERT INTO chunk_fts_rowids(chunk_id, fts_rowid)
                SELECT new.id, last_insert_rowid()
                WHERE COALESCE(new.content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold')
                ON CONFLICT(chunk_id) DO UPDATE SET fts_rowid = excluded.fts_rowid;

                INSERT INTO chunks_fts_operational(
                    content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id
                )
                SELECT
                    new.content,
                    new.summary,
                    new.tags,
                    new.resolved_query,
                    new.key_facts,
                    new.resolved_queries,
                    new.id
                WHERE COALESCE(new.content_class, 'knowledge') = 'operational';
                INSERT INTO chunk_fts_rowids(chunk_id, operational_rowid)
                SELECT new.id, last_insert_rowid()
                WHERE COALESCE(new.content_class, 'knowledge') = 'operational'
                ON CONFLICT(chunk_id) DO UPDATE SET operational_rowid = excluded.operational_rowid;

                INSERT INTO chunks_fts_trigram(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                SELECT
                    new.content,
                    new.summary,
                    new.tags,
                    new.resolved_query,
                    new.key_facts,
                    new.resolved_queries,
                    new.id
                WHERE COALESCE(new.content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold');
                INSERT INTO chunk_fts_rowids(chunk_id, trigram_rowid)
                SELECT new.id, last_insert_rowid()
                WHERE COALESCE(new.content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold')
                ON CONFLICT(chunk_id) DO UPDATE SET trigram_rowid = excluded.trigram_rowid;
            END
        """)

        self._schema_user_version = cursor.execute("PRAGMA user_version").fetchone()[0]

        # ── Tag junction table (replaces json_each scanning) ──────────
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunk_tags (
                chunk_id TEXT NOT NULL,
                tag TEXT NOT NULL,
                PRIMARY KEY (chunk_id, tag)
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_tags_tag ON chunk_tags(tag)")
        ensure_tag_tombstone_schema(self.conn)

        # Sync triggers: keep chunk_tags in sync with chunks.tags JSON
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS chunk_tags_insert AFTER INSERT ON chunks
            WHEN new.tags IS NOT NULL AND json_valid(new.tags) = 1 BEGIN
                INSERT OR IGNORE INTO chunk_tags(chunk_id, tag)
                SELECT new.id, value FROM json_each(new.tags);
            END
        """)
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS chunk_tags_update
            AFTER UPDATE OF tags ON chunks
            WHEN new.tags IS NOT NULL AND json_valid(new.tags) = 1 BEGIN
                DELETE FROM chunk_tags WHERE chunk_id = new.id;
                INSERT OR IGNORE INTO chunk_tags(chunk_id, tag)
                SELECT new.id, value FROM json_each(new.tags);
            END
        """)
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS chunk_tags_update_clear
            AFTER UPDATE OF tags ON chunks
            WHEN new.tags IS NULL OR json_valid(new.tags) = 0 BEGIN
                DELETE FROM chunk_tags WHERE chunk_id = new.id;
            END
        """)
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS chunk_tags_delete AFTER DELETE ON chunks BEGIN
                DELETE FROM chunk_tags WHERE chunk_id = old.id;
            END
        """)

        # Detect partial fills from crashes, even a single missing tag on a multi-tag note.
        # Match INSERT OR IGNORE: json_each emits no rows for [], and tag rejects SQL NULL.
        missing_tag = cursor.execute("""
            SELECT 1 FROM chunks c, json_each(CASE WHEN json_valid(c.tags) THEN c.tags END) j
            WHERE j.value IS NOT NULL AND NOT EXISTS (
                SELECT 1 FROM chunk_tags t WHERE t.chunk_id = c.id AND t.tag = CAST(j.value AS TEXT)
            ) LIMIT 1
        """).fetchone()
        if missing_tag:
            if check_only:
                raise _NeedsWriter
            cursor.execute("""
                INSERT OR IGNORE INTO chunk_tags(chunk_id, tag)
                SELECT c.id, j.value FROM chunks c, json_each(c.tags) j
                WHERE c.tags IS NOT NULL AND json_valid(c.tags) = 1
            """)
        self._chunk_tags_available = True

        # Session context table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS session_context (
                session_id TEXT PRIMARY KEY,
                project TEXT,
                branch TEXT,
                pr_number INTEGER,
                commit_shas TEXT,
                files_changed TEXT,
                started_at TEXT,
                ended_at TEXT,
                created_at TEXT
            )
        """)
        existing_sc_cols = {row[1] for row in cursor.execute("PRAGMA table_info(session_context)")}
        for col in ("plan_name", "plan_phase", "story_id"):
            if col not in existing_sc_cols:
                cursor.execute(f"ALTER TABLE session_context ADD COLUMN {col} TEXT")
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS file_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL,
                timestamp TEXT,
                session_id TEXT,
                action TEXT,
                chunk_id TEXT,
                project TEXT
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_file_interactions_path ON file_interactions(file_path)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_file_interactions_session ON file_interactions(session_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_session_context_project ON session_context(project)")

        # Operations table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS operations (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                operation_type TEXT,
                chunk_ids TEXT,
                summary TEXT,
                outcome TEXT,
                started_at TEXT,
                ended_at TEXT,
                step_count INTEGER DEFAULT 0,
                created_at TEXT
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_operations_session ON operations(session_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_operations_type ON operations(operation_type)")

        # Topic chains table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS topic_chains (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL,
                session_a TEXT NOT NULL,
                session_b TEXT NOT NULL,
                shared_actions INTEGER DEFAULT 0,
                time_delta_hours REAL,
                project TEXT,
                created_at TEXT
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_topic_chains_file ON topic_chains(file_path)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_topic_chains_session ON topic_chains(session_a)")

        # Session enrichment table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS session_enrichments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL UNIQUE,
                file_path TEXT,
                enrichment_version TEXT NOT NULL DEFAULT '1.0',
                enrichment_model TEXT,
                enrichment_timestamp TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                session_start_time TEXT,
                session_end_time TEXT,
                duration_seconds INTEGER,
                message_count INTEGER NOT NULL DEFAULT 0,
                user_message_count INTEGER NOT NULL DEFAULT 0,
                assistant_message_count INTEGER NOT NULL DEFAULT 0,
                tool_call_count INTEGER NOT NULL DEFAULT 0,
                session_summary TEXT,
                primary_intent TEXT,
                outcome TEXT CHECK(outcome IN ('success','partial_success','failure','abandoned','ongoing')),
                complexity_score INTEGER CHECK(complexity_score BETWEEN 1 AND 10),
                session_quality_score INTEGER CHECK(session_quality_score BETWEEN 1 AND 10),
                decisions_made TEXT DEFAULT '[]',
                corrections TEXT DEFAULT '[]',
                learnings TEXT DEFAULT '[]',
                mistakes TEXT DEFAULT '[]',
                patterns TEXT DEFAULT '[]',
                topic_tags TEXT DEFAULT '[]',
                tool_usage_stats TEXT DEFAULT '[]',
                what_worked TEXT,
                what_failed TEXT,
                summary_embedding BLOB
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_session_enrichments_session ON session_enrichments(session_id)")
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_enrichments_project ON session_enrichments(primary_intent)"
        )
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_session_enrichments_outcome ON session_enrichments(outcome)")
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_enrichments_quality ON session_enrichments(session_quality_score)"
        )

        # Session enrichment FTS5
        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS session_enrichments_fts USING fts5(
                session_summary, what_worked, what_failed, session_id UNINDEXED
            )
        """)

        # Phase commits table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS phase_commits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                commit_hash TEXT NOT NULL,
                commit_message TEXT,
                phase_name TEXT,
                session_id TEXT,
                project TEXT,
                files_changed TEXT,
                confidence_score REAL,
                outcome TEXT,
                reversibility TEXT,
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_phase_commits_project ON phase_commits(project)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_phase_commits_phase ON phase_commits(phase_name)")

        # Git learning tables
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS git_memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                commit_hash TEXT NOT NULL,
                repo TEXT NOT NULL,
                author TEXT,
                committed_at REAL NOT NULL,
                affected_files TEXT,
                strength REAL DEFAULT 1.0,
                half_life_days REAL DEFAULT 30.0,
                confidence REAL DEFAULT 0.7,
                retrieval_count INTEGER DEFAULT 0,
                invalidated_by TEXT,
                commit_message TEXT,
                tags TEXT,
                importance REAL DEFAULT 5.0,
                UNIQUE(repo, commit_hash)
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_git_memories_repo ON git_memories(repo)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_git_memories_type ON git_memories(memory_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_git_memories_commit_time ON git_memories(committed_at)")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS migration_events (
                id TEXT PRIMARY KEY,
                from_pattern TEXT NOT NULL,
                to_pattern TEXT NOT NULL,
                commit_hash TEXT NOT NULL,
                repo TEXT NOT NULL,
                detected_at REAL NOT NULL,
                confidence REAL,
                memories_weakened INTEGER DEFAULT 0
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_migration_events_repo ON migration_events(repo)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_migration_events_commit_hash ON migration_events(commit_hash)")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS file_cochanges (
                file_a TEXT NOT NULL,
                file_b TEXT NOT NULL,
                repo TEXT NOT NULL,
                cochange_count INTEGER DEFAULT 1,
                last_cochange REAL,
                PRIMARY KEY (file_a, file_b, repo)
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_file_cochanges_repo ON file_cochanges(repo)")

        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS git_memories_fts USING fts5(
                content, commit_message, tags, git_memory_id UNINDEXED
            )
        """)
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS git_memories_fts_insert AFTER INSERT ON git_memories BEGIN
                INSERT INTO git_memories_fts(content, commit_message, tags, git_memory_id)
                VALUES (new.content, new.commit_message, new.tags, new.id);
            END
        """)
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS git_memories_fts_delete AFTER DELETE ON git_memories BEGIN
                DELETE FROM git_memories_fts WHERE git_memory_id = old.id;
            END
        """)
        replace_definition("""
            CREATE TRIGGER IF NOT EXISTS git_memories_fts_update
            AFTER UPDATE OF content, commit_message, tags ON git_memories BEGIN
                DELETE FROM git_memories_fts WHERE git_memory_id = old.id;
                INSERT INTO git_memories_fts(content, commit_message, tags, git_memory_id)
                VALUES (new.content, new.commit_message, new.tags, new.id);
            END
        """)

        # source_project_id column
        if "source_project_id" not in existing_cols:
            cursor.execute("ALTER TABLE chunks ADD COLUMN source_project_id TEXT")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source_project ON chunks(source_project_id)")

        # ── Chunk events audit table ──────────────────────────────────────
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunk_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT NOT NULL,
                action TEXT NOT NULL,
                timestamp TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                by_whom TEXT,
                reason TEXT
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_events_chunk ON chunk_events(chunk_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_events_action ON chunk_events(action)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_events_timestamp ON chunk_events(timestamp)")

        # ── Health events audit table ─────────────────────────────────────
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS health_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                details TEXT,
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_health_events_type ON health_events(event_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_health_events_severity ON health_events(severity)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_health_events_created ON health_events(created_at)")

        # ── Correction mining table ───────────────────────────────────────
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS correction_pairs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT NOT NULL,
                pattern_type TEXT NOT NULL,
                entity_name TEXT,
                attribute TEXT,
                old_value TEXT,
                new_value TEXT,
                confidence REAL DEFAULT 0.0,
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_correction_pairs_chunk ON correction_pairs(chunk_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_correction_pairs_pattern ON correction_pairs(pattern_type)")

        # ── Knowledge Graph tables ──────────────────────────────────────

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS kg_entities (
                id TEXT PRIMARY KEY,
                entity_type TEXT NOT NULL,
                name TEXT NOT NULL,
                metadata TEXT DEFAULT '{}',
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                UNIQUE(entity_type, name)
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_entities_type ON kg_entities(entity_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_entities_name ON kg_entities(name)")

        kg_entity_cols = {row[1] for row in cursor.execute("PRAGMA table_info(kg_entities)")}
        if "user_verified" not in kg_entity_cols:
            cursor.execute("ALTER TABLE kg_entities ADD COLUMN user_verified INTEGER DEFAULT 0")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS kg_relations (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation_type TEXT NOT NULL,
                properties TEXT DEFAULT '{}',
                confidence REAL DEFAULT 1.0,
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                UNIQUE(source_id, target_id, relation_type)
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_relations_source ON kg_relations(source_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_relations_target ON kg_relations(target_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_relations_type ON kg_relations(relation_type)")

        kg_rel_cols = {row[1] for row in cursor.execute("PRAGMA table_info(kg_relations)")}
        if "user_verified" not in kg_rel_cols:
            cursor.execute("ALTER TABLE kg_relations ADD COLUMN user_verified INTEGER DEFAULT 0")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS kg_entity_chunks (
                entity_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                relevance REAL DEFAULT 1.0,
                context TEXT,
                PRIMARY KEY (entity_id, chunk_id)
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_ec_entity ON kg_entity_chunks(entity_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_ec_chunk ON kg_entity_chunks(chunk_id)")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS entity_facts (
                entity_id TEXT NOT NULL,
                fact_text TEXT NOT NULL,
                frequency INTEGER DEFAULT 1,
                first_seen TEXT,
                last_seen TEXT,
                status TEXT DEFAULT 'active',
                superseded_by TEXT,
                provenance_chunk_ids TEXT DEFAULT '[]',
                PRIMARY KEY (entity_id, fact_text)
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_entity_facts_entity_status ON entity_facts(entity_id, status)")

        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS kg_vec_entities USING vec0(
                entity_id TEXT PRIMARY KEY,
                embedding FLOAT[1024]
            )
        """)

        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS kg_entities_fts USING fts5(
                name, metadata, entity_id UNINDEXED
            )
        """)

        # KG FTS5 sync triggers
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS kg_entities_fts_insert AFTER INSERT ON kg_entities BEGIN
                INSERT INTO kg_entities_fts(name, metadata, entity_id)
                VALUES (new.name, new.metadata, new.id);
            END
        """)
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS kg_entities_fts_delete AFTER DELETE ON kg_entities BEGIN
                DELETE FROM kg_entities_fts WHERE entity_id = old.id;
            END
        """)
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS kg_entities_fts_update
            AFTER UPDATE OF name, metadata ON kg_entities BEGIN
                DELETE FROM kg_entities_fts WHERE entity_id = old.id;
                INSERT INTO kg_entities_fts(name, metadata, entity_id)
                VALUES (new.name, new.metadata, new.id);
            END
        """)

        # Entity aliases table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS kg_entity_aliases (
                alias TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                alias_type TEXT DEFAULT 'name',
                created_at TEXT,
                PRIMARY KEY (alias, entity_id)
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_alias_entity ON kg_entity_aliases(entity_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_alias_lookup ON kg_entity_aliases(alias COLLATE NOCASE)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_alias_type ON kg_entity_aliases(alias_type)")

        # KG standard spec migrations
        for col, default in [
            ("canonical_name", "TEXT"),
            ("description", "TEXT"),
            ("confidence", "REAL DEFAULT 1.0"),
            ("importance", "REAL DEFAULT 0.5"),
            ("valid_from", "TEXT"),
            ("valid_until", "TEXT"),
            ("expired_at", "TEXT"),
            ("group_id", "TEXT"),
        ]:
            if col not in kg_entity_cols:
                cursor.execute(f"ALTER TABLE kg_entities ADD COLUMN {col} {default}")

        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_kg_entities_canonical ON kg_entities(canonical_name, entity_type)"
        )
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_entities_valid ON kg_entities(valid_from, valid_until)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_entities_expired ON kg_entities(expired_at)")

        for col, default in [
            ("fact", "TEXT"),
            ("importance", "REAL DEFAULT 0.5"),
            ("valid_from", "TEXT"),
            ("valid_until", "TEXT"),
            ("expired_at", "TEXT"),
            ("source_chunk_id", "TEXT"),
        ]:
            if col not in kg_rel_cols:
                cursor.execute(f"ALTER TABLE kg_relations ADD COLUMN {col} {default}")

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_relations_validity ON kg_relations(valid_from, valid_until)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_relations_expired ON kg_relations(expired_at)")

        ec_cols = {row[1] for row in cursor.execute("PRAGMA table_info(kg_entity_chunks)")}
        if "mention_type" not in ec_cols:
            cursor.execute("ALTER TABLE kg_entity_chunks ADD COLUMN mention_type TEXT")

        # ── R49: Entity Contracts Schema ───────────────────────────────

        # R49: entity_contracts table — defines required/expected fields per entity type
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS entity_contracts (
                entity_type TEXT NOT NULL,
                field_name TEXT NOT NULL,
                field_type TEXT NOT NULL DEFAULT 'text',
                requirement TEXT NOT NULL DEFAULT 'optional',
                description TEXT,
                PRIMARY KEY (entity_type, field_name)
            )
        """)

        # R49: entity_health table — completeness scores per entity
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS entity_health (
                entity_name TEXT PRIMARY KEY,
                completeness_score REAL NOT NULL DEFAULT 0.0,
                health_level INTEGER NOT NULL DEFAULT 1,
                missing_required TEXT DEFAULT '[]',
                missing_expected TEXT DEFAULT '[]',
                chunk_count INTEGER NOT NULL DEFAULT 0,
                relationship_count INTEGER NOT NULL DEFAULT 0,
                last_scored_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
            )
        """)

        # R49: entity_type_hierarchy — type taxonomy stored as data
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS entity_type_hierarchy (
                child_type TEXT PRIMARY KEY,
                parent_type TEXT,
                description TEXT
            )
        """)

        # R49: Seed type hierarchy with core types + subtypes
        _type_hierarchy_seed = [
            ("agent", "entity", "Autonomous AI agent or golem"),
            ("person", "entity", "Human individual"),
            ("tool", "entity", "Software tool or service"),
            ("project", "entity", "Software project or initiative"),
            ("concept", "entity", "Abstract concept, pattern, or domain idea"),
            ("topic", "concept", "Recurring subject or thematic area"),
            ("protocol", "topic", "Named workflow or protocol"),
            ("community", "entity", "Community, audience, or social group"),
            ("health_metric", "topic", "Health or wellness metric"),
            ("workflow", "concept", "Repeatable workflow or process"),
            ("device", "entity", "Hardware device or machine"),
            ("event", "entity", "Temporal event or occurrence"),
            ("organization", "entity", "Company or group"),
            ("source", "entity", "External content source: channel, podcast, blog, newsletter"),
            ("golem", "agent", "Specialized AI agent in the golems ecosystem"),
            ("platform", "tool", "Software platform or framework"),
            ("skill", "concept", "Reusable AI skill or capability"),
            ("decision", "concept", "Architectural or design decision"),
        ]
        seeded = {row[0] for row in cursor.execute("SELECT child_type FROM entity_type_hierarchy")}
        for child, parent, desc in _type_hierarchy_seed:
            if child in seeded:
                continue
            if check_only:
                raise _NeedsWriter
            cursor.execute(
                "INSERT OR IGNORE INTO entity_type_hierarchy (child_type, parent_type, description) VALUES (?, ?, ?)",
                (child, parent, desc),
            )

        # R49: ALTER kg_entities — add entity_subtype, status
        if "entity_subtype" not in kg_entity_cols:
            cursor.execute("ALTER TABLE kg_entities ADD COLUMN entity_subtype TEXT")
        if "status" not in kg_entity_cols:
            cursor.execute("ALTER TABLE kg_entities ADD COLUMN status TEXT DEFAULT 'active'")
        if "parent_id" not in kg_entity_cols:
            cursor.execute("ALTER TABLE kg_entities ADD COLUMN parent_id TEXT")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_kg_entities_parent ON kg_entities(parent_id)")

        # R49: ALTER kg_entity_chunks — add relation_tier, weight
        if "relation_tier" not in ec_cols:
            cursor.execute("ALTER TABLE kg_entity_chunks ADD COLUMN relation_tier INTEGER DEFAULT 4")
        if "weight" not in ec_cols:
            cursor.execute("ALTER TABLE kg_entity_chunks ADD COLUMN weight REAL DEFAULT 0.25")

        # R49: Upgrade kg_entity_aliases — add valid_from, valid_to if missing
        alias_cols = {row[1] for row in cursor.execute("PRAGMA table_info(kg_entity_aliases)")}
        if "valid_to" not in alias_cols:
            cursor.execute("ALTER TABLE kg_entity_aliases ADD COLUMN valid_to TEXT")
        # valid_from may already exist from original schema (as created_at) — ensure both names exist
        if "valid_from" not in alias_cols:
            cursor.execute("ALTER TABLE kg_entity_aliases ADD COLUMN valid_from TEXT")

        # kg_current_facts view
        replace_definition(KG_CURRENT_FACTS_SQL)

        # FTS5 backfill check — populate routed indexes if empty (fresh rebuild or first run).
        # One docsize row per indexed document, without loading FTS content.
        fts_count = cursor.execute("SELECT COUNT(*) FROM chunks_fts_docsize").fetchone()[0]
        operational_count = cursor.execute("SELECT COUNT(*) FROM chunks_fts_operational_docsize").fetchone()[0]
        trigram_count = cursor.execute("SELECT COUNT(*) FROM chunks_fts_trigram_docsize").fetchone()[0]
        if (
            not fts_count
            and cursor.execute(f"SELECT 1 FROM chunks WHERE {_KNOWLEDGE_FTS_CLASS_SQL} LIMIT 1").fetchone()
        ):
            if check_only:
                raise _NeedsWriter
            cursor.execute("""
                INSERT INTO chunks_fts(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                SELECT content, summary, tags, resolved_query, key_facts, resolved_queries, id FROM chunks
                WHERE COALESCE(content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold')
            """)
            fts_count = None  # Rebuild pointers even if stale rows happen to match the new count.
        if (
            not operational_count
            and cursor.execute(f"SELECT 1 FROM chunks WHERE {_OPERATIONAL_FTS_CLASS_SQL} LIMIT 1").fetchone()
        ):
            if check_only:
                raise _NeedsWriter
            cursor.execute("""
                INSERT INTO chunks_fts_operational(
                    content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id
                )
                SELECT content, summary, tags, resolved_query, key_facts, resolved_queries, id FROM chunks
                WHERE COALESCE(content_class, 'knowledge') = 'operational'
            """)
            operational_count = None

        # A different trigger may have renumbered an entire index without
        # changing its size. Discard stale mappings, including dangling rows.
        triggers_changed = previous_triggers != dict(cursor.execute(trigger_sql))
        if triggers_changed:
            cursor.execute("DELETE FROM chunk_fts_rowids")
        pointers = cursor.execute("""
            SELECT COUNT(fts_rowid), COUNT(trigram_rowid), COUNT(operational_rowid)
            FROM chunk_fts_rowids
        """).fetchone()
        for table, column, indexed, mapped in (
            ("chunks_fts", "fts_rowid", fts_count, pointers[0]),
            ("chunks_fts_trigram", "trigram_rowid", trigram_count, pointers[1]),
            ("chunks_fts_operational", "operational_rowid", operational_count, pointers[2]),
        ):
            if not triggers_changed and indexed == mapped:
                continue
            if check_only:
                raise _NeedsWriter
            cursor.execute(f"""
                INSERT INTO chunk_fts_rowids(chunk_id, {column})
                SELECT chunk_id, rowid FROM {table} WHERE chunk_id IS NOT NULL
                ON CONFLICT(chunk_id) DO UPDATE SET {column} = excluded.{column}
            """)

        existing_cols = {row[1] for row in cursor.execute("PRAGMA table_info(chunks)")}
        self._has_invalid_at = "invalid_at" in existing_cols
        if self._has_invalid_at:
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_current_active ON chunks(created_at, id) WHERE invalid_at IS NULL"
            )

        # Thread-local storage for per-thread read connections.
        # APSW connections are NOT thread-safe — each thread needs its own.
        # This prevents "Connection is busy in another thread" when parallel
        # MCP tool calls (e.g., brain_search) hit the same VectorStore.
        self._local = threading.local()

    def _backfill_atomic_brick_columns(self, cursor) -> None:
        """Populate additive atomic-brick metadata from existing chunk fields."""
        cursor.execute("""
            UPDATE chunks
            SET brick_id = id
            WHERE brick_id IS NULL
        """)
        cursor.execute("""
            UPDATE chunks
            SET source_uri = source_file
            WHERE source_uri IS NULL AND source_file IS NOT NULL
        """)
        cursor.execute("""
            UPDATE chunks
            SET ingested_at = COALESCE(
                CAST(strftime('%s', created_at) AS INTEGER),
                CAST(strftime('%s', 'now') AS INTEGER)
            )
            WHERE ingested_at IS NULL
        """)
        cursor.execute("""
            UPDATE chunks
            SET status = CASE
                WHEN superseded_by IS NOT NULL
                  OR aggregated_into IS NOT NULL
                    THEN 'superseded'
                ELSE 'active'
            END
            WHERE status IS NULL
               OR status NOT IN ('active', 'superseded')
               OR status = 'archived'
               OR (
                    status = 'active'
                    AND (
                        superseded_by IS NOT NULL
                        OR aggregated_into IS NOT NULL
                    )
               )
        """)

    def repair_fts(self, *, rebuild_trigram: bool = True) -> dict[str, int]:
        """Run explicit FTS repair work outside normal startup."""
        for attempt in range(5):
            cursor = self.conn.cursor()
            repaired: dict[str, int] = {}
            transaction_started = False
            try:
                cursor.execute("PRAGMA wal_checkpoint(FULL)")
                cursor.execute("BEGIN IMMEDIATE")
                transaction_started = True
                cursor.execute("DELETE FROM chunks_fts")
                cursor.execute("""
                    INSERT INTO chunks_fts(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                    SELECT content, summary, tags, resolved_query, key_facts, resolved_queries, id FROM chunks
                    WHERE COALESCE(content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold')
                """)
                repaired["chunks_fts"] = cursor.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
                cursor.execute("DELETE FROM chunks_fts_operational")
                cursor.execute("""
                    INSERT INTO chunks_fts_operational(
                        content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id
                    )
                    SELECT content, summary, tags, resolved_query, key_facts, resolved_queries, id FROM chunks
                    WHERE COALESCE(content_class, 'knowledge') = 'operational'
                """)
                repaired["chunks_fts_operational"] = cursor.execute(
                    "SELECT COUNT(*) FROM chunks_fts_operational"
                ).fetchone()[0]
                if rebuild_trigram:
                    cursor.execute("DELETE FROM chunks_fts_trigram")
                    cursor.execute("""
                        INSERT INTO chunks_fts_trigram(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                        SELECT content, summary, tags, resolved_query, key_facts, resolved_queries, id FROM chunks
                        WHERE COALESCE(content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold')
                    """)
                    repaired["chunks_fts_trigram"] = cursor.execute(
                        "SELECT COUNT(*) FROM chunks_fts_trigram"
                    ).fetchone()[0]
                cursor.execute("DELETE FROM chunk_fts_rowids")
                cursor.execute("""
                    INSERT INTO chunk_fts_rowids(chunk_id, fts_rowid)
                    SELECT chunk_id, rowid FROM chunks_fts WHERE chunk_id IS NOT NULL
                """)
                cursor.execute("""
                    INSERT INTO chunk_fts_rowids(chunk_id, operational_rowid)
                    SELECT chunk_id, rowid FROM chunks_fts_operational WHERE chunk_id IS NOT NULL
                    ON CONFLICT(chunk_id) DO UPDATE SET operational_rowid = excluded.operational_rowid
                """)
                if rebuild_trigram:
                    cursor.execute("""
                        INSERT INTO chunk_fts_rowids(chunk_id, trigram_rowid)
                        SELECT chunk_id, rowid FROM chunks_fts_trigram WHERE chunk_id IS NOT NULL
                        ON CONFLICT(chunk_id) DO UPDATE SET trigram_rowid = excluded.trigram_rowid
                    """)
                cursor.execute("COMMIT")
                transaction_started = False
                cursor.execute("PRAGMA wal_checkpoint(FULL)")
                return repaired
            except apsw.BusyError:
                if transaction_started:
                    cursor.execute("ROLLBACK")
                if attempt == 4:
                    raise
                _sleep(0.2 * (2**attempt))
            except Exception:
                if transaction_started:
                    cursor.execute("ROLLBACK")
                raise
        return {}

    def _get_read_conn(self) -> apsw.Connection:
        """Get or create a per-thread readonly connection."""
        conn = getattr(self._local, "read_conn", None)
        if conn is None:
            conn = apsw.Connection(str(self.db_path), flags=apsw.SQLITE_OPEN_READONLY)
            conn.enableloadextension(True)
            conn.loadextension(sqlite_vec.loadable_path())
            conn.enableloadextension(False)
            _configure_reader_pragmas(conn)
            self._local.read_conn = conn
            self._local.reader_cache_token = object()
        return conn

    def _read_cursor(self):
        """Return a cursor for read operations using a per-thread readonly connection."""
        return self._get_read_conn().cursor()

    def _log_health_event(self, event_type: str, severity: str, details: Dict[str, Any]) -> None:
        """Append a health event. Readonly stores skip writes silently."""
        if getattr(self, "_readonly", False):
            return
        try:
            self.conn.cursor().execute(
                "INSERT INTO health_events (event_type, severity, details) VALUES (?, ?, ?)",
                (event_type, severity, json.dumps(details, sort_keys=True)),
            )
        except (apsw.ReadOnlyError, apsw.BusyError):
            return

    def _get_fts5_health_counts(self) -> tuple[int, int, int, int]:
        """Read expected/actual counts for both routed FTS indexes."""
        row = (
            self._read_cursor()
            .execute(
                f"""
                SELECT
                    (SELECT COUNT(*) FROM chunks WHERE {_KNOWLEDGE_FTS_CLASS_SQL}),
                    (SELECT COUNT(*) FROM chunks_fts),
                    (SELECT COUNT(*) FROM chunks WHERE {_OPERATIONAL_FTS_CLASS_SQL}),
                    (SELECT COUNT(*) FROM chunks_fts_operational)
                """
            )
            .fetchone()
        )
        return int(row[0]), int(row[1]), int(row[2]), int(row[3])

    @staticmethod
    def _fts5_drift_pct(expected: int, actual: int) -> float:
        # With no expected rows, every indexed row is an orphan.
        if expected == 0:
            return 100.0 if actual else 0.0
        return abs(expected - actual) * 100.0 / expected

    @staticmethod
    def _build_fts5_health_result(
        chunk_count: int,
        fts_count: int,
        severity: str,
        *,
        operational_chunk_count: int = 0,
        operational_fts_count: int = 0,
    ) -> Dict[str, Any]:
        """Shape a health payload from count data."""
        knowledge_desync_pct = round(VectorStore._fts5_drift_pct(chunk_count, fts_count), 2)
        operational_desync_pct = round(VectorStore._fts5_drift_pct(operational_chunk_count, operational_fts_count), 2)
        desync_pct = max(knowledge_desync_pct, operational_desync_pct)
        return {
            "synced": desync_pct <= 1.0,
            "chunk_count": chunk_count,
            "fts_count": fts_count,
            "operational_chunk_count": operational_chunk_count,
            "operational_fts_count": operational_fts_count,
            "knowledge_desync_pct": knowledge_desync_pct,
            "operational_desync_pct": operational_desync_pct,
            "desync_pct": desync_pct,
            "severity": severity,
        }

    def check_fts5_health(self, cache_ttl_seconds: int = 60, *, auto_rebuild: bool = True) -> Dict[str, Any]:
        """Check FTS5 sync health with a short-lived cache for hot-path callers."""
        now = time.time()
        cache = self._fts5_health_cache
        if cache_ttl_seconds > 0 and cache.get("expires_at", 0) > now:
            return dict(cache["result"])

        chunk_count, fts_count, operational_chunk_count, operational_fts_count = self._get_fts5_health_counts()
        knowledge_desync_pct = self._fts5_drift_pct(chunk_count, fts_count)
        operational_desync_pct = self._fts5_drift_pct(operational_chunk_count, operational_fts_count)
        desync_pct = max(knowledge_desync_pct, operational_desync_pct)

        if desync_pct > 20.0 and auto_rebuild and not self._readonly:
            self._log_health_event(
                "fts5_desync_critical",
                "emergency",
                {
                    "chunk_count": chunk_count,
                    "fts_count": fts_count,
                    "operational_chunk_count": operational_chunk_count,
                    "operational_fts_count": operational_fts_count,
                    "desync_pct": round(desync_pct, 2),
                },
            )
            rebuild_result = self.rebuild_fts5()
            result = {
                "synced": rebuild_result["success"],
                "chunk_count": rebuild_result["chunk_count"],
                "fts_count": rebuild_result["fts_count"],
                "operational_chunk_count": rebuild_result["operational_chunk_count"],
                "operational_fts_count": rebuild_result["operational_fts_count"],
                "desync_pct": rebuild_result["desync_pct"],
                "severity": "emergency",
                "rebuild_triggered": True,
            }
        elif desync_pct > 20.0:
            result = self._build_fts5_health_result(
                chunk_count,
                fts_count,
                "emergency",
                operational_chunk_count=operational_chunk_count,
                operational_fts_count=operational_fts_count,
            )
            result["rebuild_triggered"] = False
        elif desync_pct > 5.0:
            result = self._build_fts5_health_result(
                chunk_count,
                fts_count,
                "critical",
                operational_chunk_count=operational_chunk_count,
                operational_fts_count=operational_fts_count,
            )
            self._log_health_event("fts5_desync_critical", "critical", result)
        elif desync_pct > 1.0:
            result = self._build_fts5_health_result(
                chunk_count,
                fts_count,
                "warning",
                operational_chunk_count=operational_chunk_count,
                operational_fts_count=operational_fts_count,
            )
            self._log_health_event("fts5_desync_warning", "warning", result)
        else:
            result = self._build_fts5_health_result(
                chunk_count,
                fts_count,
                "info",
                operational_chunk_count=operational_chunk_count,
                operational_fts_count=operational_fts_count,
            )

        if cache_ttl_seconds > 0:
            self._fts5_health_cache = {"result": dict(result), "expires_at": now + cache_ttl_seconds}
        else:
            self._fts5_health_cache = {}
        return result

    def check_wal_health(self) -> Dict[str, Any]:
        """Check WAL size and passive checkpoint status."""
        wal_path = Path(f"{self.db_path}-wal")
        wal_size_bytes = wal_path.stat().st_size if wal_path.exists() else 0
        wal_size_mb = wal_size_bytes / (1024 * 1024)

        checkpoint_row = self.conn.cursor().execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        checkpoint_status = {
            "busy": int(checkpoint_row[0]),
            "log_frames": int(checkpoint_row[1]),
            "checkpointed_frames": int(checkpoint_row[2]),
        }

        severity = "info"
        if wal_size_mb > 50:
            severity = "warning"
            self._log_health_event(
                "wal_bloat",
                "warning",
                {
                    "wal_path": str(wal_path),
                    "wal_size_bytes": wal_size_bytes,
                    "wal_size_mb": round(wal_size_mb, 2),
                    "checkpoint_status": checkpoint_status,
                },
            )

        return {
            "wal_path": str(wal_path),
            "wal_exists": wal_path.exists(),
            "wal_size_bytes": wal_size_bytes,
            "wal_size_mb": round(wal_size_mb, 2),
            "checkpoint_status": checkpoint_status,
            "severity": severity,
        }

    def deep_integrity_check(self) -> Dict[str, Any]:
        """Run an FTS integrity check plus a bounded spot-check of chunk IDs."""
        cursor = self.conn.cursor()
        cursor.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")

        total_chunks = cursor.execute(f"SELECT COUNT(*) FROM chunks WHERE {_KNOWLEDGE_FTS_CLASS_SQL}").fetchone()[0]
        spot_check_count = min(100, total_chunks)
        sample_ids = [
            row[0]
            for row in cursor.execute(
                f"SELECT id FROM chunks WHERE {_KNOWLEDGE_FTS_CLASS_SQL} ORDER BY random() LIMIT ?",
                (spot_check_count,),
            )
        ]

        missing_chunk_ids: list[str] = []
        if sample_ids:
            placeholders = ", ".join("?" for _ in sample_ids)
            found_ids = {
                row[0]
                for row in cursor.execute(
                    f"SELECT chunk_id FROM chunks_fts WHERE chunk_id IN ({placeholders})",
                    sample_ids,
                )
            }
            missing_chunk_ids = sorted(set(sample_ids) - found_ids)

        ok = len(missing_chunk_ids) == 0
        details = {
            "spot_check_count": spot_check_count,
            "missing_chunk_ids": missing_chunk_ids,
        }
        if ok:
            self._log_health_event("fts5_integrity_ok", "info", details)
        else:
            self._log_health_event("integrity_fail", "critical", details)

        return {
            "ok": ok,
            "fts_integrity": "ok" if ok else "failed",
            "spot_check_count": spot_check_count,
            "missing_chunk_ids": missing_chunk_ids,
        }

    def rebuild_fts5(self) -> Dict[str, Any]:
        """Rebuild the FTS5 table and verify post-rebuild counts."""
        self._log_health_event("fts5_rebuild", "emergency", {"db_path": str(self.db_path)})
        cursor = self.conn.cursor()
        with self.conn:
            self._rebuild_fts5_indexes(cursor)
        try:
            cursor.execute("PRAGMA wal_checkpoint(PASSIVE)")
        except apsw.Error:
            pass

        self._fts5_health_cache = {}
        chunk_count, fts_count, operational_chunk_count, operational_fts_count = self._get_fts5_health_counts()
        trigram_count = None
        fts_desync_pct = VectorStore._fts5_drift_pct(chunk_count, fts_count)
        operational_desync_pct = VectorStore._fts5_drift_pct(operational_chunk_count, operational_fts_count)
        trigram_desync_pct = 0.0
        if getattr(self, "_trigram_fts_available", False):
            trigram_count = cursor.execute("SELECT COUNT(*) FROM chunks_fts_trigram").fetchone()[0]
            trigram_desync_pct = VectorStore._fts5_drift_pct(chunk_count, trigram_count)
        desync_pct = round(max(fts_desync_pct, operational_desync_pct, trigram_desync_pct), 2)
        return {
            "success": (
                chunk_count == fts_count
                and operational_chunk_count == operational_fts_count
                and (trigram_count is None or chunk_count == trigram_count)
            ),
            "chunk_count": chunk_count,
            "fts_count": fts_count,
            "operational_chunk_count": operational_chunk_count,
            "operational_fts_count": operational_fts_count,
            "trigram_count": trigram_count,
            "desync_pct": desync_pct,
        }

    def _rebuild_fts5_indexes(self, cursor: apsw.Cursor) -> None:
        """Rebuild routed indexes and their rowid mappings in the same transaction."""
        cursor.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
        cursor.execute("INSERT INTO chunks_fts_operational(chunks_fts_operational) VALUES('rebuild')")
        if getattr(self, "_trigram_fts_available", False):
            cursor.execute("INSERT INTO chunks_fts_trigram(chunks_fts_trigram) VALUES('rebuild')")
        chunk_count, fts_count = cursor.execute(
            f"SELECT (SELECT COUNT(*) FROM chunks WHERE {_KNOWLEDGE_FTS_CLASS_SQL}), (SELECT COUNT(*) FROM chunks_fts)"
        ).fetchone()
        if chunk_count != fts_count:
            cursor.execute("DELETE FROM chunks_fts")
            cursor.execute("""
                INSERT INTO chunks_fts(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                SELECT content, summary, tags, resolved_query, key_facts, resolved_queries, id FROM chunks
                WHERE COALESCE(content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold')
            """)
        operational_chunk_count = cursor.execute(
            f"SELECT COUNT(*) FROM chunks WHERE {_OPERATIONAL_FTS_CLASS_SQL}"
        ).fetchone()[0]
        operational_count = cursor.execute("SELECT COUNT(*) FROM chunks_fts_operational").fetchone()[0]
        if operational_chunk_count != operational_count:
            cursor.execute("DELETE FROM chunks_fts_operational")
            cursor.execute("""
                INSERT INTO chunks_fts_operational(
                    content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id
                )
                SELECT content, summary, tags, resolved_query, key_facts, resolved_queries, id FROM chunks
                WHERE COALESCE(content_class, 'knowledge') = 'operational'
            """)
        if getattr(self, "_trigram_fts_available", False):
            trigram_count = cursor.execute("SELECT COUNT(*) FROM chunks_fts_trigram").fetchone()[0]
            if chunk_count != trigram_count:
                cursor.execute("DELETE FROM chunks_fts_trigram")
                cursor.execute("""
                    INSERT INTO chunks_fts_trigram(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                    SELECT content, summary, tags, resolved_query, key_facts, resolved_queries, id FROM chunks
                    WHERE COALESCE(content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold')
                """)
        cursor.execute("DELETE FROM chunk_fts_rowids")
        cursor.execute("""
            INSERT INTO chunk_fts_rowids(chunk_id, fts_rowid)
            SELECT chunk_id, rowid FROM chunks_fts WHERE chunk_id IS NOT NULL
        """)
        cursor.execute("""
            INSERT INTO chunk_fts_rowids(chunk_id, operational_rowid)
            SELECT chunk_id, rowid FROM chunks_fts_operational WHERE chunk_id IS NOT NULL
            ON CONFLICT(chunk_id) DO UPDATE SET operational_rowid = excluded.operational_rowid
        """)
        if getattr(self, "_trigram_fts_available", False):
            cursor.execute("""
                INSERT INTO chunk_fts_rowids(chunk_id, trigram_rowid)
                SELECT chunk_id, rowid FROM chunks_fts_trigram WHERE chunk_id IS NOT NULL
                ON CONFLICT(chunk_id) DO UPDATE SET trigram_rowid = excluded.trigram_rowid
            """)

    def build_binary_index(self) -> int:
        """Backfill binary-quantized vectors from existing float vectors."""
        if not getattr(self, "_binary_index_available", False):
            raise RuntimeError("Binary vector index is unavailable on this database")
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT OR IGNORE INTO chunk_vectors_binary(chunk_id, embedding)
            SELECT chunk_id, vec_quantize_binary(embedding) FROM chunk_vectors
        """)
        from .search_repo import clear_hybrid_search_cache

        clear_hybrid_search_cache(getattr(self, "db_path", None))
        return self.conn.changes()

    def _upsert_chunk_vector(self, cursor, chunk_id: str, embedding: List[float]) -> None:
        """Keep float and binary vector tables in sync for a chunk."""
        embedding_bytes = serialize_f32(embedding)
        cursor.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,))
        cursor.execute(
            """
            INSERT INTO chunk_vectors (chunk_id, embedding)
            VALUES (?, ?)
        """,
            (chunk_id, embedding_bytes),
        )
        if getattr(self, "_binary_index_available", False):
            cursor.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id = ?", (chunk_id,))
            cursor.execute(
                """
                INSERT INTO chunk_vectors_binary (chunk_id, embedding)
                VALUES (?, vec_quantize_binary(?))
            """,
                (chunk_id, embedding_bytes),
            )

    def _insert_current_chunk_vector(self, cursor, chunk_id: str, content: str, embedding: List[float]) -> bool:
        """Publish a missing active vector only for the encoded body, under the writer lock."""
        if not self.conn.in_transaction:
            raise RuntimeError("current vector publication requires a write transaction")
        eligible = cursor.execute(
            """
            SELECT 1 FROM chunks c
            LEFT JOIN chunk_vectors_rowids r ON c.id = r.id
            WHERE c.id = ? AND c.content = ? AND c.content != ''
              AND c.archived_at IS NULL AND c.superseded_by IS NULL
              AND c.aggregated_into IS NULL AND r.id IS NULL
            """,
            (chunk_id, content),
        ).fetchone()
        if not eligible:
            return False
        self._upsert_chunk_vector(cursor, chunk_id, embedding)
        return True

    def _blend_chunk_vector(self, cursor, chunk_id: str, embedding: List[float]) -> List[float]:
        """Approximate a merged duplicate by preserving canonical and incoming vectors."""
        row = cursor.execute("SELECT embedding FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,)).fetchone()
        if not row or row[0] is None:
            return embedding
        existing_bytes = bytes(row[0])
        if len(existing_bytes) != len(embedding) * 4:
            return embedding
        existing = struct.unpack(f"{len(embedding)}f", existing_bytes)
        return [(float(left) + float(right)) / 2.0 for left, right in zip(existing, embedding)]

    def _chunk_vector_exists(self, cursor, chunk_id: str) -> bool:
        return bool(cursor.execute("SELECT 1 FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,)).fetchone())

    def _delete_chunk_vector(self, cursor, chunk_id: str) -> None:
        """Delete a chunk from both float and binary vector tables."""
        cursor.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,))
        if getattr(self, "_binary_index_available", False):
            cursor.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id = ?", (chunk_id,))

    # ── Chunk CRUD ──────────────────────────────────────────────────────

    def upsert_chunks(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: List[List[float]],
        *,
        deadline_monotonic: float | None = None,
        replace_source_file: str | None = None,
    ) -> int:
        """Upsert chunks with embeddings, returning the number of input chunks processed.

        With replace_source_file, replace one complete, nonempty source in one
        transaction. Reject incomplete admission before removing any old rows.
        Skip foreign SimHash matches without merging and return the accepted
        count. If none qualify, leave the original source intact.
        Ordinary calls commit in bounded sub-batches. If a later sub-batch fails after
        earlier sub-batches commit, the committed chunks are intentionally not
        replayed on retry; callers should retry the failed call with the same
        inputs to converge via the existing dedupe/replay-tolerant paths.

        A BusyError that escapes carries the durable prefix: ``committed_count``
        admitted chunks committed, and ``committed_input_count`` leading inputs
        need no replay. Replaying them would re-merge them as new sightings.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have same length")

        from .chunk_write import scrub_chunk_values

        scrubbed_chunks = [scrub_chunk_values(chunk) for chunk in chunks]

        valid_pairs: list[tuple[Dict[str, Any], List[float] | None]] = []
        valid_inputs: list[int] = []
        rejected_error: ValueError | None = None
        for input_index, (chunk, embedding, original) in enumerate(zip(scrubbed_chunks, embeddings, chunks)):
            # The caller's vector describes raw content. Defer embedding if the
            # at-rest boundary changed it; never blend that stale vector.
            if chunk.get("content") != original.get("content"):
                embedding = None
            try:
                reject_recursive_mcp_output(
                    chunk.get("content"),
                    chunk_id=chunk.get("id"),
                    source_file=chunk.get("source_file"),
                )
            except ValueError as exc:
                rejected_error = rejected_error or exc
                continue
            valid_pairs.append((chunk, embedding))
            valid_inputs.append(input_index)
        if rejected_error is not None and (not valid_pairs or replace_source_file is not None):
            raise rejected_error
        if replace_source_file is not None:
            if (
                not replace_source_file
                or not valid_pairs
                or any(chunk.get("source_file") != replace_source_file for chunk, _ in valid_pairs)
            ):
                raise ValueError("Replacement requires nonempty chunks from the specified source file")

        def skip_foreign_match(cursor, candidate_id: str, mechanism: str | None = None) -> bool:
            if not cursor.execute(
                "SELECT 1 FROM chunks WHERE id = ? AND source_file IS NOT ?", (candidate_id, replace_source_file)
            ).fetchone():
                return False
            if mechanism == "simhash":
                return True
            raise ValueError("Replacement conflicts with another source. Check the source ID and duplicate content.")

        def invalidate_upsert_caches() -> None:
            from .search_repo import clear_hybrid_search_cache

            clear_hybrid_search_cache(getattr(self, "db_path", None))
            self._invalidate_filtered_count_caches()

        committed_any = False
        processed_count = 0
        skipped_duplicates = 0
        batch_size = len(valid_pairs) if replace_source_file is not None else _index_txn_batch_size()

        def raise_if_deadline_exceeded() -> None:
            if deadline_monotonic is None or time.monotonic() < deadline_monotonic:
                return
            if committed_any:
                invalidate_upsert_caches()
            raise IndexDeadlineExceeded(processed_count, input_complete=processed_count == len(valid_pairs))

        for start in range(0, len(valid_pairs), batch_size):
            raise_if_deadline_exceeded()
            sub_batch = valid_pairs[start : start + batch_size]
            for attempt in range(5):
                cursor = self.conn.cursor()
                transaction_started = False
                deadline_state = {"expired": False}
                progress_handler_id = object()
                progress_handler_installed = False

                def clear_deadline_progress_handler() -> None:
                    nonlocal progress_handler_installed
                    if not progress_handler_installed:
                        return
                    self.conn.set_progress_handler(None, id=progress_handler_id)
                    progress_handler_installed = False

                def rollback_active_transaction() -> None:
                    clear_deadline_progress_handler()
                    if transaction_started and self.conn.in_transaction:
                        cursor.execute("ROLLBACK")

                if deadline_monotonic is not None:

                    def stop_expired_statement() -> bool:
                        deadline_state["expired"] = time.monotonic() >= deadline_monotonic
                        return deadline_state["expired"]

                    self.conn.set_progress_handler(
                        stop_expired_statement,
                        _INDEX_DEADLINE_PROGRESS_STEPS,
                        id=progress_handler_id,
                    )
                    progress_handler_installed = True
                telemetry_span = start_writer_span(
                    self.conn,
                    db_path=self.db_path,
                    producer="index",
                    lane="batch",
                    operation="upsert_chunks",
                    rows_planned=len(sub_batch),
                )
                try:
                    cursor.execute("BEGIN IMMEDIATE")
                    transaction_started = True
                    if replace_source_file is not None:
                        skipped_duplicates = 0
                        old_ids = {
                            row[0]
                            for row in cursor.execute(
                                "SELECT id FROM chunks WHERE source_file = ?", (replace_source_file,)
                            )
                        }
                        if replace_source_file.startswith("youtube:"):
                            # Positions are reused even when chapters change. Look up this video's
                            # numeric IDs by primary key range (':' immediately follows '9').
                            prefix = replace_source_file + ":"
                            aliases = list(
                                cursor.execute(
                                    "SELECT old_chunk_id, canonical_chunk_id FROM chunk_id_alias "
                                    "WHERE old_chunk_id >= ? AND old_chunk_id < ?",
                                    (prefix + "0", prefix + ":"),
                                )
                            )
                            incoming = {chunk["id"] for chunk, _ in sub_batch}
                            for alias, target in aliases:
                                if not alias[len(prefix) :].isdecimal():
                                    continue
                                if target in old_ids:
                                    cursor.execute("DELETE FROM chunk_id_alias WHERE old_chunk_id = ?", (alias,))
                                elif alias in incoming:
                                    # A project change can bypass dedupe. Never shadow a foreign note.
                                    skip_foreign_match(cursor, target)
                        for old_id in old_ids:
                            self._delete_chunk_vector(cursor, old_id)
                        cursor.execute("DELETE FROM chunks WHERE source_file = ?", (replace_source_file,))
                    for chunk, embedding in sub_batch:
                        chunk_id = chunk["id"]
                        if replace_source_file is not None:
                            skip_foreign_match(cursor, chunk_id)
                        created_at = chunk.get("created_at") or datetime.now(timezone.utc).isoformat()
                        chunk = {
                            **chunk,
                            "created_at": created_at,
                            "source_class": normalize_source_class(chunk.get("source_class")),
                        }
                        tags_value = chunk.get("tags")
                        tags_json = json.dumps(tags_value) if isinstance(tags_value, (list, dict)) else tags_value
                        # T3 is intentionally a first-class mirror source.  Its
                        # explicit opt-out preserves the accepted duplication
                        # instead of inventing a source-specific dedup heuristic.
                        if chunk.get("allow_duplicate"):
                            duplicate = None
                            dedupe_fields = compute_dedupe_fields(chunk["content"], created_at)
                        else:
                            duplicate, dedupe_fields = find_duplicate(
                                self.conn,
                                chunk_id=chunk_id,
                                content=chunk["content"],
                                created_at=created_at,
                                project=chunk.get("project"),
                                alias_project=chunk.get("alias_project"),
                                content_type=chunk.get("content_type"),
                                hidden=is_hidden_source_class(chunk.get("source_class")),
                                exclude_sources=("t3",),
                            )
                        if duplicate is not None:
                            if replace_source_file is not None and skip_foreign_match(
                                cursor, duplicate.canonical_chunk_id, duplicate.mechanism
                            ):
                                skipped_duplicates += 1
                                continue
                            duplicate_row_exists = cursor.execute(
                                "SELECT 1 FROM chunks WHERE id = ?", (chunk_id,)
                            ).fetchone()
                            content_changed = merge_duplicate_chunk(
                                self.conn,
                                canonical_id=duplicate.canonical_chunk_id,
                                duplicate_id=chunk_id,
                                incoming={
                                    **chunk,
                                    "tags": tags_json,
                                    "created_at": created_at,
                                    "last_seen_at": chunk.get("last_seen_at") or created_at,
                                },
                                mechanism=duplicate.mechanism,
                                hamming_distance_value=duplicate.hamming_distance,
                                archive_existing_duplicate=duplicate_row_exists is not None,
                                preserve_existing_alias=True,
                            )
                            # The merge owns invalidation by embedding_input. An incoming
                            # vector describes the original, never a changed merged body.
                            if not content_changed and embedding is not None:
                                self._insert_current_chunk_vector(
                                    cursor, duplicate.canonical_chunk_id, chunk["content"], embedding
                                )
                            continue
                        if merge_existing_chunk_seen(
                            self.conn,
                            chunk_id=chunk_id,
                            incoming={
                                **chunk,
                                "tags": tags_json,
                                "created_at": created_at,
                                "last_seen_at": chunk.get("last_seen_at") or created_at,
                            },
                        ):
                            if embedding is not None:
                                self._insert_current_chunk_vector(cursor, chunk_id, chunk["content"], embedding)
                            continue

                        has_provenance_class = getattr(self, "_has_provenance_class", False)
                        has_source_class = getattr(self, "_has_source_class", False)
                        provenance_column = ", provenance_class" if has_provenance_class else ""
                        provenance_value = ", ?" if has_provenance_class else ""
                        provenance_update = (
                            ", provenance_class = COALESCE(excluded.provenance_class, chunks.provenance_class)"
                            if has_provenance_class
                            else ""
                        )
                        source_class_column = ", source_class" if has_source_class else ""
                        source_class_value = ", ?" if has_source_class else ""
                        source_class_update = (
                            ", source_class = COALESCE(excluded.source_class, chunks.source_class)"
                            if has_source_class
                            else ""
                        )
                        prepared = prepare_canonical_insert(
                            {
                                **chunk,
                                "id": chunk_id,
                                "tags": tags_json,
                                "created_at": created_at,
                                "dedupe_hash": dedupe_fields.dedupe_hash,
                                "simhash": dedupe_fields.simhash,
                                "simhash_band_0": dedupe_fields.bands[0],
                                "simhash_band_1": dedupe_fields.bands[1],
                                "simhash_band_2": dedupe_fields.bands[2],
                                "simhash_band_3": dedupe_fields.bands[3],
                            }
                        )
                        metadata_json = prepared.get("metadata")
                        if not isinstance(metadata_json, str):
                            metadata_json = json.dumps(chunk.get("metadata") or {})
                        # Plain same-id replacements bypass the merge decision. Compare
                        # the stored and prepared bodies under this same writer lock.
                        previous = cursor.execute("SELECT content FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
                        same_embedding_input = previous is not None and embedding_input(previous[0]) == embedding_input(
                            prepared["content"]
                        )
                        cursor.execute(
                            f"""
                            INSERT INTO chunks
                            (id, content, metadata, source_file, project,
                             content_type, value_type, char_count, source, created_at,
                             conversation_id, position, sender, chunk_origin, tags, importance,
                             half_life_days, seen_count, last_seen_at, dedupe_hash, simhash,
                             simhash_band_0, simhash_band_1, simhash_band_2, simhash_band_3,
                             brick_id, source_uri, status, ingested_at, topic_cluster,
                             content_hash, preview_text, content_class{provenance_column}{source_class_column})
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?{provenance_value}{source_class_value})
                            ON CONFLICT(id) DO UPDATE SET
                                content = excluded.content,
                                metadata = excluded.metadata,
                                source_file = excluded.source_file,
                                project = excluded.project,
                                content_type = excluded.content_type,
                                value_type = excluded.value_type,
                                char_count = excluded.char_count,
                                source = excluded.source,
                                created_at = COALESCE(chunks.created_at, excluded.created_at),
                                conversation_id = COALESCE(excluded.conversation_id, chunks.conversation_id),
                                position = COALESCE(excluded.position, chunks.position),
                                sender = COALESCE(excluded.sender, chunks.sender),
                                tags = COALESCE(excluded.tags, chunks.tags),
                                importance = COALESCE(excluded.importance, chunks.importance),
                                half_life_days = MAX(COALESCE(chunks.half_life_days, 30.0), COALESCE(excluded.half_life_days, 30.0)),
                                seen_count = COALESCE(chunks.seen_count, 1),
                                last_seen_at = COALESCE(chunks.last_seen_at, excluded.last_seen_at),
                                dedupe_hash = excluded.dedupe_hash,
                                simhash = excluded.simhash,
                                simhash_band_0 = excluded.simhash_band_0,
                                simhash_band_1 = excluded.simhash_band_1,
                                simhash_band_2 = excluded.simhash_band_2,
                                simhash_band_3 = excluded.simhash_band_3,
                                brick_id = COALESCE(chunks.brick_id, excluded.brick_id),
                                source_uri = COALESCE(excluded.source_uri, chunks.source_uri),
                                status = CASE
                                    WHEN excluded.status IS NOT NULL AND excluded.status != 'active' THEN excluded.status
                                    WHEN chunks.status IS NULL THEN COALESCE(excluded.status, 'active')
                                    ELSE chunks.status
                                END,
                                ingested_at = COALESCE(chunks.ingested_at, excluded.ingested_at),
                                topic_cluster = COALESCE(excluded.topic_cluster, chunks.topic_cluster),
                                content_hash = COALESCE(excluded.content_hash, chunks.content_hash),
                                preview_text = COALESCE(excluded.preview_text, chunks.preview_text),
                                content_class = COALESCE(excluded.content_class, chunks.content_class),
                                chunk_origin = CASE
                                    WHEN excluded.content != chunks.content
                                        THEN COALESCE(excluded.chunk_origin, 'unknown')
                                    WHEN excluded.chunk_origin IS NOT NULL AND excluded.chunk_origin != 'unknown'
                                        THEN excluded.chunk_origin
                                    WHEN chunks.chunk_origin IS NULL
                                        THEN COALESCE(excluded.chunk_origin, 'unknown')
                                    ELSE chunks.chunk_origin
                                END{provenance_update}{source_class_update}
                        """,
                            (
                                prepared["id"],
                                prepared["content"],
                                metadata_json,
                                prepared["source_file"],
                                prepared.get("project"),
                                prepared.get("content_type"),
                                prepared.get("value_type"),
                                prepared.get("char_count", 0),
                                prepared.get("source", "claude_code"),
                                prepared.get("created_at"),
                                chunk.get("conversation_id"),
                                chunk.get("position"),
                                chunk.get("sender"),
                                prepared["chunk_origin"],
                                prepared.get("tags"),
                                float(prepared["importance"]) if prepared.get("importance") is not None else None,
                                float(prepared["half_life_days"])
                                if prepared.get("half_life_days") is not None
                                else (
                                    float(chunk["half_life_days"]) if chunk.get("half_life_days") is not None else None
                                ),
                                int(prepared.get("seen_count") or 1),
                                prepared.get("last_seen_at"),
                                prepared["dedupe_hash"],
                                prepared["simhash"],
                                prepared["simhash_band_0"],
                                prepared["simhash_band_1"],
                                prepared["simhash_band_2"],
                                prepared["simhash_band_3"],
                                prepared.get("brick_id"),
                                prepared.get("source_uri"),
                                prepared.get("status"),
                                prepared.get("ingested_at"),
                                chunk.get("topic_cluster"),
                                prepared.get("content_hash"),
                                prepared.get("preview_text"),
                                prepared.get("content_class"),
                                *([chunk.get("provenance_class")] if has_provenance_class else []),
                                *([prepared.get("source_class")] if has_source_class else []),
                            ),
                        )
                        if same_embedding_input:
                            if embedding is not None:
                                self._insert_current_chunk_vector(cursor, chunk_id, prepared["content"], embedding)
                        elif embedding is None:
                            self._delete_chunk_vector(cursor, chunk_id)
                        else:
                            self._upsert_chunk_vector(cursor, chunk_id, embedding)
                    if skipped_duplicates == len(sub_batch):
                        rollback_active_transaction()
                        telemetry_span.finish("rollback")
                        return 0
                    cursor.execute("COMMIT")
                    transaction_started = False
                    telemetry_span.finish("commit")
                    committed_any = True
                    processed_count += len(sub_batch)
                    break
                except apsw.InterruptError as exc:
                    rollback_active_transaction()
                    if committed_any:
                        invalidate_upsert_caches()
                    if deadline_state["expired"]:
                        deadline_error = IndexDeadlineExceeded(processed_count)
                        telemetry_span.finish(
                            "rollback",
                            error=f"{type(deadline_error).__name__}: {deadline_error}",
                        )
                        raise deadline_error from exc
                    telemetry_span.finish("rollback", error=f"{type(exc).__name__}: {exc}")
                    raise
                except apsw.BusyError as exc:
                    rollback_active_transaction()
                    telemetry_span.finish("rollback", error=f"{type(exc).__name__}: {exc}")
                    if attempt == 4:
                        if committed_any:
                            invalidate_upsert_caches()
                        # Only this sub-batch rolled back; earlier ones are durable.
                        exc.committed_count = processed_count
                        exc.committed_input_count = valid_inputs[processed_count]
                        raise
                    _sleep(0.1 * (2**attempt))
                except Exception as exc:
                    rollback_active_transaction()
                    telemetry_span.finish("rollback", error=f"{type(exc).__name__}: {exc}")
                    if committed_any:
                        invalidate_upsert_caches()
                    raise
                finally:
                    clear_deadline_progress_handler()
            raise_if_deadline_exceeded()

        invalidate_upsert_caches()

        return len(valid_pairs) - skipped_duplicates

    def update_chunk(
        self,
        chunk_id: str,
        content: Optional[str] = None,
        tags: Optional[List[str]] = None,
        importance: Optional[float] = None,
        embedding: Optional[List[float]] = None,
    ) -> bool:
        """Update fields on an existing chunk. Returns True if chunk was found."""
        cursor = self.conn.cursor()
        rows = list(cursor.execute("SELECT id FROM chunks WHERE id = ?", (chunk_id,)))
        if not rows:
            return False

        if content is not None:
            existing_source_file = cursor.execute("SELECT source_file FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
            reject_recursive_mcp_output(
                content,
                chunk_id=chunk_id,
                source_file=existing_source_file[0] if existing_source_file else None,
            )
            created_at_row = cursor.execute("SELECT created_at FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
            dedupe_fields = compute_dedupe_fields(content, created_at_row[0] if created_at_row else None)
            cursor.execute(
                """
                UPDATE chunks
                SET content = ?,
                    char_count = ?,
                    summary = ?,
                    chunk_origin = ?,
                    dedupe_hash = ?,
                    simhash = ?,
                    simhash_band_0 = ?,
                    simhash_band_1 = ?,
                    simhash_band_2 = ?,
                    simhash_band_3 = ?
                WHERE id = ?
                """,
                (
                    content,
                    len(content),
                    content[:200],
                    detect_chunk_origin(content),
                    dedupe_fields.dedupe_hash,
                    dedupe_fields.simhash,
                    dedupe_fields.bands[0],
                    dedupe_fields.bands[1],
                    dedupe_fields.bands[2],
                    dedupe_fields.bands[3],
                    chunk_id,
                ),
            )
        if tags is not None:
            cursor.execute(
                "UPDATE chunks SET tags = ? WHERE id = ?",
                (json.dumps(tags), chunk_id),
            )
        if importance is not None:
            cursor.execute(
                "UPDATE chunks SET importance = ? WHERE id = ?",
                (float(max(1, min(10, importance))), chunk_id),
            )
        if embedding is not None:
            self._upsert_chunk_vector(cursor, chunk_id, embedding)
        from .search_repo import clear_hybrid_search_cache

        clear_hybrid_search_cache(getattr(self, "db_path", None))
        self._invalidate_filtered_count_caches()
        return True

    def archive_chunk(self, chunk_id: str) -> bool:
        """Soft-delete a chunk by setting archived_at. Archive is time or NULL."""
        cursor = self.conn.cursor()
        rows = list(cursor.execute("SELECT id FROM chunks WHERE id = ?", (chunk_id,)))
        if not rows:
            return False
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).isoformat()
        cursor.execute(
            "UPDATE chunks SET archived_at = ? WHERE id = ?",
            (now, chunk_id),
        )
        self._delete_chunk_vector(cursor, chunk_id)
        from .search_repo import clear_hybrid_search_cache

        clear_hybrid_search_cache(getattr(self, "db_path", None))
        self._invalidate_filtered_count_caches()
        return True

    def supersede_chunk(self, old_chunk_id: str, new_chunk_id: str) -> bool:
        """Retire a note only for a distinct active replacement, preserving any outer transaction."""
        from .archive_lifecycle import lifecycle_active_sql

        if old_chunk_id == new_chunk_id:
            return False
        current = "AND invalid_at IS NULL" if self._has_invalid_at else ""
        # A replacement with any outgoing supersession edge is ineligible, including a path back.
        # APSW nests a savepoint when pending_store already owns the transaction.
        with self.conn:
            cursor = self.conn.cursor()
            replacement = cursor.execute("SELECT content FROM chunks WHERE id = ?", (new_chunk_id,)).fetchone()
            if not replacement or not (replacement[0] or "").strip():
                return False
            changed = list(
                cursor.execute(
                    f"""UPDATE chunks SET superseded_by = ?1, status = 'superseded'
                        WHERE id = ?2 AND {lifecycle_active_sql()}
                        AND COALESCE(status, 'active') = 'active' {current} AND EXISTS (
                            SELECT 1 FROM chunks WHERE id = ?1 AND {lifecycle_active_sql()}
                            AND COALESCE(status, 'active') = 'active' {current}
                        ) RETURNING id""",
                    (new_chunk_id, old_chunk_id),
                )
            )
            if not changed:
                # A retry is a success without another write. Check on this same writer snapshot.
                replay = cursor.execute(
                    "SELECT 1 FROM chunks WHERE id = ? AND superseded_by = ?", (old_chunk_id, new_chunk_id)
                ).fetchone()
                return replay is not None
            self._delete_chunk_vector(cursor, old_chunk_id)
        from .search_repo import clear_hybrid_search_cache

        clear_hybrid_search_cache(getattr(self, "db_path", None))
        self._invalidate_filtered_count_caches()
        return True

    def get_chunk(
        self, chunk_id: str, *, include_archived: bool = False, include_invalid: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Get a single active chunk by ID.

        Soft-deleted chunks are hidden by default: archived, superseded, aggregated,
        or non-active status rows return None unless include_archived=True.
        Invalidated rows stay hidden unless explicitly requested for a correction diagnostic.
        """
        read_conn = self._get_read_conn()
        cursor = read_conn.cursor()
        from .pending_store import receipt_target

        target = receipt_target(cursor, chunk_id)
        chunk_id = target if target != chunk_id else resolve_chunk_id(read_conn, chunk_id)
        cols = {row[1] for row in cursor.execute("PRAGMA table_info(chunks)")}

        def col_or_null(name: str, alias: str | None = None) -> str:
            output = alias or name
            if name in cols:
                return name
            return f"NULL AS {output}"

        from .archive_lifecycle import lifecycle_active_clauses_present

        archived_expr = (
            "(CASE WHEN archived_at IS NOT NULL THEN 1 ELSE 0 END) AS archived"
            if "archived_at" in cols
            else "0 AS archived"
        )
        status_expr = "COALESCE(status, 'active') AS status" if "status" in cols else "'active' AS status"
        chunk_origin_expr = (
            "chunk_origin AS chunk_origin" if "chunk_origin" in cols else f"'{CHUNK_ORIGIN_UNKNOWN}' AS chunk_origin"
        )
        lifecycle_clauses = []
        if not include_archived:
            lifecycle_clauses.extend(lifecycle_active_clauses_present(cols))
        if "invalid_at" in cols and not include_invalid:
            lifecycle_clauses.append("invalid_at IS NULL")
        invalid_column = f", {col_or_null('invalid_at')}" if include_invalid else ""
        lifecycle_filter = "".join(f" AND {clause}" for clause in lifecycle_clauses)
        rows = list(
            cursor.execute(
                f"""SELECT id, content, metadata, source_file, project, content_type,
                      {col_or_null("value_type")}, {col_or_null("tags")},
                      {col_or_null("importance")}, {col_or_null("created_at")},
                      {col_or_null("summary")},
                      {col_or_null("superseded_by")}, {col_or_null("aggregated_into")},
                      {col_or_null("archived_at")}, {archived_expr}, {status_expr},
                      {col_or_null("brick_id")}, {col_or_null("source_uri")},
                      {col_or_null("ingested_at")}, {col_or_null("topic_cluster")},
                      {chunk_origin_expr}, {col_or_null("content_class")}, {col_or_null("source_class")}{invalid_column}
               FROM chunks WHERE id = ?
               {lifecycle_filter}
            """,
                (chunk_id,),
            )
        )
        if not rows:
            return None
        r = rows[0]
        return {
            "id": r[0],
            "content": r[1],
            "metadata": r[2],
            "source_file": r[3],
            "project": r[4],
            "content_type": r[5],
            "value_type": r[6],
            "tags": r[7],
            "importance": r[8],
            "created_at": r[9],
            "summary": r[10],
            "superseded_by": r[11],
            "aggregated_into": r[12],
            "archived_at": r[13],
            "archived": r[14],
            "status": r[15],
            "brick_id": r[16],
            "source_uri": r[17],
            "ingested_at": r[18],
            "topic_cluster": r[19],
            "chunk_origin": r[20],
            "content_class": r[21],
            "source_class": r[22],
            **({"invalid_at": r[23]} if include_invalid else {}),
        }

    def resolve_chunk_id(self, chunk_id: str) -> str:
        """Resolve a duplicate chunk alias within the 90-day grace period."""
        return resolve_chunk_id(self._get_read_conn(), chunk_id)

    # ── Chunk events audit ─────────────────────────────────────────────

    def record_event(
        self,
        chunk_id: str,
        action: str,
        by_whom: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> int:
        """Record an audit event for a chunk. Returns the event row ID."""
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO chunk_events (chunk_id, action, by_whom, reason) VALUES (?, ?, ?, ?)",
            (chunk_id, action, by_whom, mask_for_storage(reason) if reason else reason),
        )
        return self.conn.last_insert_rowid()

    def get_chunk_events(
        self,
        chunk_id: str,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Get audit events for a chunk, newest first."""
        cursor = self._read_cursor()
        rows = list(
            cursor.execute(
                "SELECT id, chunk_id, action, timestamp, by_whom, reason "
                "FROM chunk_events WHERE chunk_id = ? ORDER BY id DESC LIMIT ?",
                (chunk_id, limit),
            )
        )
        return [
            {
                "id": r[0],
                "chunk_id": r[1],
                "action": r[2],
                "timestamp": r[3],
                "by_whom": r[4],
                "reason": r[5],
            }
            for r in rows
        ]

    # ── Context manager ─────────────────────────────────────────────────

    def close(self) -> None:
        """Close database connections."""
        try:
            if hasattr(self, "_fts_readers"):
                self._fts_readers.close()
            # Close thread-local read connection if it exists
            if hasattr(self, "_local"):
                read_conn = getattr(self._local, "read_conn", None)
                if read_conn is not None:
                    read_conn.close()
                    self._local.read_conn = None
                    self._local.reader_cache_token = None
            if hasattr(self, "conn"):
                self.conn.close()
        finally:
            self._release_writer_pidfile()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


@contextmanager
def sole_writer_claim(db_path: str | Path):
    """Hold the store's writer claim for a block that writes without a VectorStore.

    Opens no database. Refused with WriterInUseError while anybody writes, this process
    included: the block may use sqlite3, which must not meet an open APSW store. A store
    opened inside the block shares the claim, and closing it leaves the claim in place.
    """
    claimant = VectorStore.__new__(VectorStore)
    claimant._initialize_instance_state(Path(db_path).expanduser(), readonly=False, create_parent=False)
    claimant._sole_writer = True
    try:
        claimant._acquire_writer_pidfile()
        start_time = claimant._read_writer_pidfile_owner(claimant._writer_pidfile_path())[1]
        claimant._writer_pidfile_claim.append(start_time)
        yield
    finally:
        try:
            claimant._release_writer_pidfile()
        except BaseException:
            # Ctrl-C during the release: finish it, or a living process keeps the claim.
            claimant._release_writer_pidfile()
            raise
