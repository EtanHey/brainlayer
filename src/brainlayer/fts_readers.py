"""Share a large FTS5 statement across readers pinned to the search's snapshot."""

import ctypes
import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Callable

import apsw

from .fts_parts import ClockStopped
from .hotlane_budget import _performance_cores
from .readonly_snapshot import _source_matches

logger = logging.getLogger(__name__)
_CACHE_KB = 8192
# One spare beyond the reader count lost 7% at six busy cores. Require one per reader.
_IDLE_CORES_PER_READER = 1
_MAX_SAMPLE_AGE = 3.0  # Mach can return identical counters for about a second.


def _host_stats():
    # Resolve symbols and acquire one host port outside the search deadline.
    if sys.platform == "darwin":
        try:
            lib = ctypes.CDLL(None)
            return lib.host_statistics, lib.mach_host_self()
        except Exception:
            pass
    return None


_HOST_STATS = _host_stats()


def _cpu_ticks() -> tuple[int, ...]:
    if _HOST_STATS is None:
        raise OSError("host_statistics unavailable")
    stats, host = _HOST_STATS
    info = (ctypes.c_uint * 4)()
    size = ctypes.c_uint(4)
    if stats(host, 3, info, ctypes.byref(size)) or size.value != 4:  # HOST_CPU_LOAD_INFO
        raise OSError("host_statistics failed")
    return tuple(info)  # user, system, idle, nice


@lru_cache(maxsize=1)
def _default_width() -> int:
    if sys.platform == "darwin":
        try:
            if _performance_cores() < 8:
                return 2
        except (OSError, ValueError, subprocess.SubprocessError):
            return 2
    return 4


class Readers:
    """One small cache per extra reader. A busy set simply leaves other searches serial."""

    def __init__(self, available_kb: int = 3 * _CACHE_KB):
        # Resolve sysctl once at store setup, outside the search deadline.
        self.default_width = _default_width()
        self.max_width = min(4, 1 + available_kb // _CACHE_KB)
        self.lock = threading.Lock()
        self.connections: list[apsw.Connection] = []
        self.last_used = 0.0
        self._sample: tuple[float, tuple[int, ...], float | None] | None = None
        self._cores = os.cpu_count() or 0

    def sample_idle(self) -> float | None:
        """Only changed counters advance the timestamp. Never average across a long gap."""
        if sys.platform != "darwin" or not self._cores:
            return None
        try:
            sample = self._sample
            ticks = _cpu_ticks()
            now = time.monotonic()
            idle = None
            if sample is not None:
                then, previous, estimate = sample
                recent = now - then <= _MAX_SAMPLE_AGE
                if ticks == previous:
                    return estimate if recent else None
                if recent:
                    delta = [(b - a) & 0xFFFFFFFF for a, b in zip(previous, ticks)]
                    idle = self._cores * delta[2] / sum(delta)
            self._sample = now, ticks, idle
            return idle
        except Exception:
            self._sample = None
            return None

    def width(self) -> int:
        setting = os.environ.get("BRAINLAYER_FTS_READERS") or None
        try:
            requested = self.default_width if setting is None else int(setting)
        except ValueError:
            requested = self.default_width
        width = max(1, min(self.max_width, requested))
        if setting is None:
            idle = self.sample_idle()
            if idle is not None and idle < width * _IDLE_CORES_PER_READER:
                return 1
        return width

    def open(self, filename: str, count: int) -> None:
        from .vector_store import skip_connection_hooks

        if self.connections and (self.connections[0].filename != filename or len(self.connections) != count):
            self.discard()
        while len(self.connections) < count:
            with skip_connection_hooks("connection_wal", "connection_optimize"):
                conn = apsw.Connection(filename, flags=apsw.SQLITE_OPEN_READONLY)
            self.connections.append(conn)
            conn.set_busy_timeout(0)
            conn.pragma("cache_size", -_CACHE_KB)
            conn.pragma("mmap_size", 0)

    def discard(self) -> None:
        while self.connections:
            self.connections.pop().close(force=True)

    def close(self, *, idle_seconds: float = 0) -> None:
        with self.lock:
            if time.monotonic() - self.last_used >= idle_seconds:
                self.discard()


def _version(observer: apsw.Connection) -> int | None:
    # An unfinished SELECT can pin an old snapshot even in autocommit mode.
    if observer.in_transaction or observer.txn_state("main") != apsw.SQLITE_TXN_NONE:
        return None
    return observer.pragma("data_version")


class Split:
    """One search. Sample the store's separate readonly handle BEFORE the primary's first read.

    Compare data_version only on that same idle handle, after *all* reads are pinned.
    A commit anywhere in between rules out splitting, even if the FTS structure and
    averages are identical. No observer is opened for this purpose.
    """

    def __init__(
        self, readers: Readers, observer: apsw.Connection, primary: apsw.Connection, expired: Callable[[], bool]
    ):
        self.readers = readers
        self.width = readers.width()
        self.primary = primary
        self.observer = observer
        self.expired = expired
        self.interrupted = threading.Event()
        self.version: int | None = None
        self.acquired = False
        self.bounds: tuple[int, int] | None = None
        try:
            if (
                self.width > 1
                and not expired()
                and observer is not primary
                and observer.readonly("main")
                and primary.txn_state("main") == apsw.SQLITE_TXN_NONE
            ):
                self.version = _version(observer)
        except apsw.Error:
            logger.debug("Cannot check the text search snapshot", exc_info=True)

    def close(self) -> None:
        if not self.acquired:
            return
        try:
            for conn in self.readers.connections:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
        except apsw.Error:
            self.readers.discard()
            logger.warning("Closed text readers after rollback failed", exc_info=True)
        finally:
            self.readers.last_used = time.monotonic()
            self.readers.lock.release()
            self.acquired = False

    def _pin(self) -> bool:
        if not self.readers.lock.acquire(blocking=False):
            return False
        self.acquired = True
        path = Path(self.primary.filename)
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        self.readers.open(str(path), self.width - 1)
        for conn in self.readers.connections:
            conn.execute("BEGIN")
            conn.execute("SELECT 1 FROM main.sqlite_schema LIMIT 1").fetchall()
        for conn in [self.primary, *self.readers.connections]:
            if not conn.in_transaction or conn.txn_state("main") != apsw.SQLITE_TXN_READ:
                return False
        for conn in [self.primary, self.observer, *self.readers.connections]:
            if conn.filename != str(path) or not _source_matches(conn, path, identity):
                self.readers.discard()
                return False
        if _version(self.observer) != self.version:
            return False
        # Two index seeks, including zero and negative rowids. A combined min/max would scan.
        self.bounds = self.primary.execute(
            "SELECT (SELECT min(id) FROM chunks_fts_docsize), (SELECT max(id) FROM chunks_fts_docsize)"
        ).fetchall()[0]
        return self.bounds[0] is not None

    def _stopped(self) -> bool:
        return self.expired() or self.interrupted.is_set()

    def _range(self, conn: apsw.Connection, sql: str, params: tuple) -> list[tuple]:
        if self._stopped():
            raise ClockStopped
        conn.set_progress_handler(self._stopped, 1000, id=self)
        try:
            return list(conn.execute(sql, params))
        except apsw.Error as exc:
            if isinstance(exc, apsw.InterruptError) or "interrupted" in str(exc).lower():
                self.interrupted.set()
                raise ClockStopped from exc
            raise
        finally:
            conn.set_progress_handler(None, id=self)

    def scan(self, sql: str, match: str, low: int | None, high: int | None, *tail) -> list[tuple] | None:
        """None requests the original statement. A clock stop never requests a retry."""
        if self.version is None:
            return None
        if self._stopped():
            raise ClockStopped
        try:
            if self.bounds is None and not self._pin():
                self.version = None
                self.close()
                return None
            first, last = self.bounds
            if low is not None:
                first = max(first, low)
            if high is not None:
                last = min(last, high)
            if first > last:
                return []
            extra = self.readers.connections
            width = len(extra) + 1
            step = (last - first + width) // width

            def query(i, conn):
                start = first + i * step
                if start > last:
                    return []
                return self._range(conn, sql, (match, start, min(start + step - 1, last), *tail))

            # The context joins all workers even on submission failure, interruption or a bad page.
            with ThreadPoolExecutor(max_workers=len(extra)) as pool:
                jobs = [pool.submit(query, i, conn) for i, conn in enumerate(extra, 1)]
                rows = query(0, self.primary)
                for job in jobs:
                    rows.extend(job.result())
            if self._stopped():
                raise ClockStopped
            return rows
        except ClockStopped:
            raise
        except Exception:
            # All jobs have joined. A different range may have stopped even if
            # the first future we inspected reported an ordinary read failure.
            self.version = None
            if self.acquired:
                self.readers.discard()
                self.close()
            if self._stopped():
                raise ClockStopped from None
            logger.warning("Retrying text search on its original reader", exc_info=True)
            return None
