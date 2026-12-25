"""Fleet admission for scheduled DB backups; never reclaim another lane's lock."""

from __future__ import annotations

import ctypes
import fcntl
import logging
import math
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path

from . import backup_priority as priority


class BackupGateDeferred(RuntimeError):
    pass


class BackupOccurrenceEnded(BackupGateDeferred):
    """The scheduled occurrence moved, was disabled or expired: nothing is left to wait for."""


def _escalation(action: str, *args, module=None, **kwargs):
    """Alarm bookkeeping never blocks admission, and its failure is never silent (and returns None)."""
    from . import backup_deferral_alarm

    try:
        return getattr(module or backup_deferral_alarm, action)(*args, **kwargs)
    except Exception as exc:  # Any bookkeeping bug: logged loudly, never an aborted gate.
        message = f"backup deferral escalation {action} failed: {type(exc).__name__}: {exc}"
        print(f"brainlayer {message}", file=sys.stderr, flush=True)
        logging.getLogger(__name__).warning(message)
        return None


def _number(name: str, default: float, *, zero_ok: bool = False) -> float:
    from .backup_overdue import setting

    return setting(f"BRAINLAYER_BACKUP_HEAVY_{name}", default, zero_ok=zero_ok)


def host_free_gib(host: str) -> float:
    return _number("HOST_FREE_GIB", 40 if host == "m4" else 0, zero_ok=True)


def _sysctl(key: str) -> str:
    return subprocess.run(["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True, check=True, timeout=5).stdout


def _host(*, strict: bool = False) -> str:
    configured = os.environ.get("BRAINLAYER_BACKUP_HEAVY_HOST")
    if configured is not None:
        if configured not in {"m1", "m4"}:
            raise ValueError("BRAINLAYER_BACKUP_HEAVY_HOST must be m1 or m4")
        return configured
    if sys.platform != "darwin":
        if strict:
            raise ValueError("Unknown backup retention host: platform is not darwin; keeping everything")
        return "m4"
    # Same CPU-brand detection as mcp._shared's M1 read-pool default.
    brand = _sysctl("machdep.cpu.brand_string").strip()
    if re.fullmatch(r"Apple M1(?: Pro| Max| Ultra)?", brand):
        return "m1"
    if strict and not re.fullmatch(r"Apple M4(?: Pro| Max| Ultra)?", brand):
        raise ValueError(f"Unknown backup retention host: {brand!r}; keeping everything")
    return "m4"


# Runnable threads per core at which a backup waits. A fleet Mac at work sits above one per core all
# day, so one would mean never. At two, a core has on average one more thread queued behind the first.
LOAD_PER_CORE = 2


def _default_load_limit() -> float:
    return LOAD_PER_CORE * (os.cpu_count() or 6)


def _pressure_reason(memory_limit: float, load_limit: float) -> str | None:
    try:
        if sys.platform == "darwin":
            try:
                memory = int(_sysctl("kern.memorystatus_vm_pressure_level").strip())
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                return f"memory pressure level unavailable ({type(exc).__name__})"
            if memory not in {1, 2, 4}:
                return "memory pressure level unavailable (unexpected value)"
            memory_reason = f"memory pressure level {memory} (under {memory_limit:g})"
        else:
            values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
            memory = (int(values["SwapTotal"].split()[0]) - int(values["SwapFree"].split()[0])) / 1024**2
            memory_reason = f"swap {memory:.2f} GiB (under {memory_limit:g})"
        load = os.getloadavg()[1]  # The 5-minute average: one spike neither blocks nor admits.
        if not math.isfinite(memory) or not math.isfinite(load):
            return "non-finite memory/load measurement"
        if memory >= memory_limit or load >= load_limit:
            return f"{memory_reason}, load {load:.2f} (under {load_limit:g})"
    except (AttributeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        # AttributeError: a platform without `os.getloadavg`.
        return f"resource probe unavailable: {type(exc).__name__}"
    return None


def _uses_reclaimable_capacity() -> bool:
    return sys.platform == "darwin"


def _disk_reason(host: str, failed_proofs: set[tuple] | None = None, *, deadline: float | None = None) -> str | None:
    """Measure first; prove and reclaim dated raws only when that could admit, then measure again.

    `failed_proofs` is the gate's per-process memo of raw/archive identities whose proof failed,
    so a retry never re-hashes an unchanged pair.
    """
    from . import backup_daily as backup

    floor_gib = host_free_gib(host)
    try:
        staging = Path(os.environ.get("BRAINLAYER_BACKUP_STAGING_DIR", str(backup.DEFAULT_STAGING_DIR))).expanduser()
        backup._sweep_clones_before_admission(staging)
        phase = os.environ.get("BRAINLAYER_BACKUP_PHASE", "all")
        full = backup._should_run_full_verify(None)
        if phase == "upload":
            peak = _upload_peak_bytes(staging, full=full)
        else:
            db_size = backup._database_logical_size_bytes(backup.get_db_path())
            compressed = backup._estimated_gzip_bytes(staging, db_size) if staging.exists() else db_size
            clone_mode = backup.backup_clone.supported(backup.get_db_path(), staging)
            # Snapshot-only has no Drive download/restore phase.
            peak = backup._peak_backup_required_bytes(
                db_size,
                compressed,
                full=full and phase != "snapshot",
                clone_mode=clone_mode,
                **(backup.backup_clone.budget(backup.get_db_path()) if clone_mode else {}),
            )
        volume_path = staging
        while not volume_path.exists():
            volume_path = volume_path.parent
        use_reclaimable = _uses_reclaimable_capacity()

        def measure() -> tuple[list[tuple[Path, int]], int, int, int, int]:
            reserves = backup._clone_growth_reserves(staging, 0)
            allocation = peak + sum(size for _, size in reserves)
            required = allocation + math.ceil(floor_gib * 1024**3)
            space = backup.disk_space.measure_disk_space(volume_path, include_available=use_reclaimable)
            free = space.free_now_bytes
            available = space.available_bytes if use_reclaimable else free
            raw_required = allocation if use_reclaimable else 0
            return reserves, required, raw_required, free, available

        reserves, required, raw_required, free, available = measure()
        if available < required or free < raw_required:
            # Upper bound of what reclaiming the dated raws can return: each raw's COW reserve plus
            # its allocated blocks (a byte copy frees them; a clone shares them and frees less).
            reclaimable = sum(size + path.lstat().st_blocks * 512 for path, size in reserves if path.parent == staging)
            if (
                available + reclaimable >= required
                and free + reclaimable >= raw_required
                and backup._reclaim_verified_raws_before_admission(staging, failed_proofs)
            ):
                reserves, required, raw_required, free, available = measure()
        if phase == "upload" and (available < required or free < raw_required):
            reclaimable = backup._archive_rotation_reclaimable(staging)
            if (
                available + reclaimable >= required
                and free + reclaimable >= raw_required
                and backup._rotate_verified_archives_before_upload(
                    staging,
                    minimum_reclaim_bytes=max(required - available, raw_required - free),
                    deadline=deadline,
                    failed_proofs=failed_proofs,
                )
            ):
                reserves, required, raw_required, free, available = measure()
    except (BackupGateDeferred, backup.BackupTimeoutError):
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        return f"disk space measurement unavailable: {type(exc).__name__}"
    if available < required or free < raw_required:
        reserved = ", ".join(f"{path.relative_to(staging)}={size / 1024**3:.3f} GiB" for path, size in reserves)
        return (
            f"disk space needs {required / 1024**3:.3f} GiB, has {available / 1024**3:.3f} GiB available; "
            f"free-now {free / 1024**3:.3f} GiB (raw needs {raw_required / 1024**3:.3f} GiB); "
            f"peak plus {floor_gib:g} GiB host floor" + (f"; retained COW reserves: {reserved}" if reserved else "")
        )
    return None


def _upload_peak_bytes(staging: Path, *, full: bool) -> int:
    """Count only NEW verification files; existing local archives already occupy free space.

    This estimator only inspects receipt metadata; it never hashes payloads or mutates
    the journal. The caller sweeps stale clones before measuring, and proves and reclaims
    dated raws under the staging lock only when that could admit.
    Budget all possible pending candidates because upload-only can drain them sequentially.
    """
    from . import backup_daily as backup

    db = backup.get_db_path()
    log = backup._backup_log_path(None, db_path=db)
    rows = backup._read_backup_receipts(log) if log.exists() else []
    latest = {row["snapshot"]: row for row in rows if isinstance(row.get("snapshot"), str)}
    target = os.environ.get("BRAINLAYER_BACKUP_UPLOAD_SNAPSHOT")
    extra = []
    for row in latest.values():
        path = Path(row["snapshot"])
        if (
            row.get("db") != str(db)
            or row.get("local_verified") is not True
            or (row.get("uploaded") is True and row.get("verified") is True)
            or path.parent.resolve() != staging.resolve()
            or (target is not None and path.name != target)
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        if row.get("raw_sha256") is not None:
            extra.append(0)  # verify_sqlite_backup_artifact streams hashes, including Drive.
        else:
            extra.append(backup._database_logical_size_bytes(db) + (path.stat().st_size if full else 0))
    return max(extra, default=0) + backup.MIN_RAW_FREE_BYTES + backup.COPY_CHUNK_BYTES


def _upload_staging_reason() -> str | None:
    """Probe staging custody without launching a child that would fail and alert."""
    from . import backup_daily as backup

    staging = Path(os.environ.get("BRAINLAYER_BACKUP_STAGING_DIR", str(backup.DEFAULT_STAGING_DIR))).expanduser()
    try:
        if not staging.exists():
            return None
        fd = os.open(staging / ".backup.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
    except BlockingIOError:
        return "staging busy"
    except OSError as exc:
        return f"staging lock unavailable: {type(exc).__name__}"
    return None


def expected_phase_seconds() -> float:
    phase = os.environ.get("BRAINLAYER_BACKUP_PHASE", "all")
    defaults = {"snapshot": 2400, "upload": 1800, "all": 4200}
    if phase not in defaults:
        raise ValueError("backup phase must be all, snapshot, or upload")
    return _number(f"EXPECTED_{phase.upper()}_SECONDS", defaults[phase])


def _log(path: Path, action: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"brainlayer backup_daily {action} {datetime.now():%H:%M}\n")


class _M1Reservation:
    """Cooperate with the fleet's binding .next slot; never reclaim a lock."""

    def __init__(self, lock: Path, job_key: str):
        self.lock = lock
        self.path = Path.home() / ".m1-heavy.next"
        self.content = f"brainlayer-backup {job_key} {os.getpid()} {datetime.now().astimezone().isoformat()}\n".encode()
        self.free_since: float | None = None
        self.observed: tuple[bytes, tuple[int, int, int]] | None = None

    def _read(self) -> tuple[bytes, tuple[int, int, int]] | None:
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise OSError("reservation is not a regular file")
            content = stream.read(4097)
            if len(content) > 4096:
                raise OSError("reservation is oversized")
            return content, (info.st_dev, info.st_ino, info.st_mtime_ns)

    def _remove(self, observed: tuple[bytes, tuple[int, int, int]]) -> None:
        if self._read() == observed:
            try:
                info = self.path.lstat()
            except FileNotFoundError:
                return
            if (info.st_dev, info.st_ino, info.st_mtime_ns) == observed[1]:
                self.path.unlink(missing_ok=True)

    def check(self, *, publish: bool = False) -> str | None:
        now = time.monotonic()
        try:
            observed = self._read()
            held = self.lock.exists()
            if held or observed != self.observed:
                self.free_since = None
            self.observed = observed
            if not held and self.free_since is None:
                self.free_since = now
            if observed is not None and observed[0].strip() and observed[0] != self.content:
                if self.free_since is None or now - self.free_since <= 600:
                    return "M1 next slot reserved by another lane"
                self._remove(observed)
                observed = self._read()
            if observed is None or not observed[0].strip():
                if observed is not None:
                    self._remove(observed)
                if not publish or not held:
                    return None
                # Link a complete file exclusively: a competing publisher always wins.
                with tempfile.NamedTemporaryFile(
                    dir=self.path.parent, prefix=".m1-heavy.next-", delete=False
                ) as stream:
                    temporary = Path(stream.name)
                    try:
                        stream.write(self.content)
                        stream.flush()
                        os.link(temporary, self.path, follow_symlinks=False)
                    finally:
                        temporary.unlink(missing_ok=True)
            elif observed[0] != self.content:
                return "M1 next slot changed while reserving"
        except OSError as exc:
            return f"M1 next slot unavailable: {type(exc).__name__}"
        return None

    def release(self) -> None:
        try:
            observed = self._read()
            if observed is not None and observed[0] == self.content:
                self._remove(observed)
        except OSError:
            # An unsafe/replaced path belongs to somebody else; never follow it.
            pass


def _holder_status(lock: Path) -> str:
    """Best-effort diagnostics only. A stale identity never grants custody."""
    from . import supervisor_guard

    unknown = "holder unknown"
    try:
        directory = os.open(lock, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open("owner", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    return unknown
                data = os.read(fd, 4097)
            finally:
                os.close(fd)
        finally:
            os.close(directory)
        if len(data) > 4096:
            return unknown
        lines = data.decode().splitlines()
        if len(lines) == 1 and lines[0].startswith("lane=brainlayer-backup "):
            lines = lines[0].split()
        records = [line for line in lines if line.startswith("pid=")]
        if len(records) != 1 or not re.fullmatch(r"pid=[1-9][0-9]{0,9}", records[0]):
            return unknown
        pid = int(records[0][4:])
        if pid > 2**31 - 1:
            return unknown
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return f"pid={pid} not running"
        tokens = [line for line in lines if line.startswith("pid_start=")]
        if len(tokens) != 1 or sys.platform != "darwin":
            return unknown
        match = re.fullmatch(r"pid_start=v2:darwin:([0-9]+)\.([0-9]{6})", tokens[0])
        if not match or not (current := supervisor_guard.start_time(pid)):
            return unknown
        if current != f"{match[1]}:{int(match[2])}":
            return f"recorded holder pid={pid} not running (pid reused)"
        return f"pid={pid} running"
    except (OSError, ValueError, RuntimeError):
        return unknown


@contextmanager
def backup_heavy_gate(*, deadline: float | None = None, job_key: str = "backup-daily"):
    """Wait before spawning the heavy child, retaining custody until it is reaped.

    A calendar snapshot's absolute deadline also bounds admission. SIGTERM/INT
    unwind the owned lock; the supervisor temporarily replaces these handlers
    and restores them only after its child has stopped.
    """
    from . import backup_overdue
    from .job_alerts import report

    try:
        host = _host()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise BackupGateDeferred(f"backup heavy-work gate host detection failed: {type(exc).__name__}") from exc
    backup_overdue.new_run()
    upload = os.environ.get("BRAINLAYER_BACKUP_PHASE", "all") == "upload"
    lock = (
        Path(os.environ.get("BRAINLAYER_BACKUP_UPLOAD_LOCK_PATH", str(Path.home() / ".brainlayer-backup-upload.lock")))
        if upload
        else Path(os.environ.get("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH", str(Path.home() / f".{host}-heavy.lock")))
    )
    slots = (lock,)
    if not upload and "BRAINLAYER_BACKUP_HEAVY_LOCK_PATH" not in os.environ:
        with suppress(ValueError, OSError, subprocess.SubprocessError):  # Unidentified hosts keep one slot.
            if _host(strict=True) == "m4":
                slots = (lock, lock.with_name(".m4-heavy-2.lock"))
    log = (
        Path(os.environ.get("BRAINLAYER_BACKUP_UPLOAD_LOG_PATH", str(lock.with_suffix(".log"))))
        if upload
        else Path(os.environ.get("BRAINLAYER_BACKUP_HEAVY_LOG_PATH", str(Path.home() / f".{host}-heavy.log")))
    )
    window = _number("WINDOW_SECONDS", 6 * 3600)
    retry = _number("RETRY_SECONDS", 600)
    memory_limit = (
        (_number("PRESSURE_LEVEL", 2) if sys.platform == "darwin" else _number("SWAP_GIB", 9)) if not upload else 0
    )
    load_limit = _number("LOAD", _default_load_limit()) if not upload else 0
    started = time.monotonic()
    wall_started = datetime.now()
    since = wall_started.astimezone().isoformat(timespec="seconds")
    pressure_window_end = started + window
    expires = deadline if deadline is not None else float("inf")
    last_reason = "pressure admission window elapsed"
    owned_fd = None
    owner = None
    admitted = False
    waited = False
    previous = {}
    failed_proofs: set[tuple] = set()  # Raw/archive identities whose reclaim proof failed this gate run.
    reservation = _M1Reservation(lock, job_key) if host == "m1" and not upload else None
    due = os.environ.get(priority.OCCURRENCE_ENV) if job_key == "backup-snapshot" and host == "m4" else None
    lane_busy = f"{'upload' if upload else 'heavy'} lock held by another lane (never cleared by backup)"

    def busy_reason() -> str:
        if len(slots) == 1:
            return lane_busy
        return lane_busy + ": " + ", ".join(f"{slot.name}: {_holder_status(slot)}" for slot in slots)

    from .backup_deferral_alarm import occurrence_id

    # Persisted across processes: each calendar retry of one occurrence adds to the same count.
    occurrence = occurrence_id(
        job_key, os.environ.get("BRAINLAYER_BACKUP_PHASE", "all"), os.environ.get(priority.OCCURRENCE_ENV)
    )
    if due:
        retry = min(retry, 15)
        scheduled_due = _check_scheduled_due_or_clear(due, job_key)
        # Retries share the occurrence's window; wall-clock changes after this
        # conversion cannot restart or extend its monotonic pressure deadline.
        remaining = window + (scheduled_due - wall_started).total_seconds()
        pressure_window_end = started + min(window, max(0, remaining))

    def late() -> bool:
        return time.monotonic() >= expires

    def stopped(signum, _frame):
        raise SystemExit(128 + signum)

    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, stopped)
        while True:
            if due:
                _check_scheduled_due_or_clear(due, job_key)
            if late():
                hours = (time.monotonic() - started) / 3600
                raise BackupGateDeferred(
                    f"backup deferred {hours:g} h by the heavy-work gate since {since}: remaining phase window exhausted; "
                    f"last cause: {last_reason}"
                )
            past_window = time.monotonic() >= pressure_window_end
            # Read on every try: the age can cross the limit, or another run can verify a backup.
            # It only opens the way to the lock; the reading under the lock decides.
            age = None if upload else backup_overdue.read_age()
            overdue = age is not None and age.overdue
            # Pressure first: the disk check may prove and reclaim raws, which is heavy I/O.
            if due and all(os.path.lexists(slot) for slot in slots):
                reason = busy_reason()  # Avoid disk reclaim while all slots are held.
            else:
                reason = reservation.check() if reservation is not None else None
            reason = (
                reason
                or (None if upload or past_window or overdue else _pressure_reason(memory_limit, load_limit))
                or _disk_reason(host, failed_proofs, deadline=deadline)
                or (_upload_staging_reason() if upload else None)
            )
            if reason is not None and reservation is not None:
                reservation.release()
            if reason is None and reservation is not None:
                reason = reservation.check()  # A foreign slot may have appeared during a probe.
            if reason is None:
                mask = signal.pthread_sigmask(signal.SIG_BLOCK, previous)
                try:
                    for lock in slots:
                        try:
                            owned_fd, owner = _acquire_backup_lock(lock, job_key)
                            break
                        except FileExistsError:
                            continue
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
                if owned_fd is None:
                    reason = busy_reason()
                if reason is not None and reservation is not None:
                    reason = reservation.check(publish=True) or reason
                if owned_fd is not None:
                    # The disk check can take minutes, so the clocks are read after it.
                    reason = (
                        (reservation.check() if reservation is not None else None)
                        or _disk_reason(host, failed_proofs, deadline=deadline)
                        or (_upload_staging_reason() if upload else None)
                    )
                    if reason is None and not upload:
                        # One reading both raises the alarm and waives pressure, so neither comes alone.
                        age = _escalation("raise_alarm", job_key, module=backup_overdue) or backup_overdue.read_age()
                        overdue = age.overdue
                        past_window = time.monotonic() >= pressure_window_end
                        if not past_window and not overdue:
                            reason = _pressure_reason(memory_limit, load_limit)
                    if due:
                        _check_scheduled_due_or_clear(due, job_key)
                    # Every probe above, the log read included, can outlast the hard deadline.
                    if reason is None and not late():
                        if reservation is not None:
                            reservation.release()
                        admitted = True
                        _log(log, "took")
                        if past_window:
                            origin = f" (window measured from due time {due})" if due else ""
                            _log(
                                log,
                                f"running past window after {window:g}s; ignoring pressure/load: {last_reason}{origin}",
                            )
                        if overdue:
                            proof = age.verified_at.isoformat(timespec="seconds") if age.verified_at else age.problem
                            _log(log, f"running overdue (last verified backup: {proof}); ignoring pressure/load")
                        if waited:
                            # Clear only the wait alert this gate raised; an older one waits for the backup's end.
                            report(job_key, None)
                        # Admission ends the occurrence's wait, whichever process escalated it.
                        _escalation("clear", job_key, unless=late)
                        # The two clears wait for locks other processes hold, so the clock is read once
                        # more. Nothing may come between this and the yield.
                        if not late():
                            yield
                            return
                        _log(log, "released")
                    if reason is None:
                        reason = "calendar admission deadline elapsed during resource probe"
                    try:
                        _release_backup_lock(lock, owned_fd, owner)
                    finally:
                        owned_fd, owner = None, None
                        if reservation is not None:
                            reservation.release()
            report(
                job_key,
                f"backup waiting behind the heavy-work gate since {since}: {reason}",
                replace_reason=True,
            )
            waited = True
            last_reason = reason
            _escalation("record_deferral", job_key, occurrence, reason, host=host)
            if overdue:
                _escalation("raise_alarm", job_key, reason, module=backup_overdue)
            _log(log, f"deferred: {reason}; retry in {retry:g}s")
            print(f"brainlayer backup deferred: {reason}", flush=True)
            wake_at = expires if past_window or overdue else min(expires, pressure_window_end)
            if age is not None and not overdue:
                wake_at = min(wake_at, time.monotonic() + age.seconds_left)
            time.sleep(min(retry, max(0, wake_at - time.monotonic())))
    finally:
        try:
            if owned_fd is not None:
                try:
                    if admitted:
                        _log(log, "released")
                finally:
                    _release_backup_lock(lock, owned_fd, owner)
        finally:
            try:
                if reservation is not None:
                    reservation.release()
            finally:
                for signum, handler in previous.items():
                    signal.signal(signum, handler)


def _check_scheduled_due(due: str) -> datetime:
    try:
        expected = datetime.fromisoformat(due)
        daily, _ = priority.schedule(Path.home())
    except (OSError, ValueError, RuntimeError, AttributeError, TypeError, KeyError) as exc:
        raise BackupGateDeferred("The scheduled snapshot could not revalidate its occurrence") from exc
    now = datetime.now()
    if expected.date() != now.date() or daily != expected.time() or now < expected:
        raise BackupOccurrenceEnded("The scheduled snapshot occurrence moved, was disabled, or expired")
    return expected


def _check_scheduled_due_or_clear(due: str, job_key: str) -> datetime:
    try:
        return _check_scheduled_due(due)
    except BackupOccurrenceEnded:
        _escalation("clear", job_key)  # The occurrence ended unrun; the missed-day check owns it now.
        raise


def _publish_backup_owner(directory: int, job_key: str) -> os.stat_result:
    """Publish the fleet-readable owner in a directory already held by descriptor."""
    content = (
        f"lane=brainlayer-backup job={job_key} pid={os.getpid()} start={datetime.now().astimezone().isoformat()}\n"
    )
    fd = os.open(".owner", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        try:
            stream.write(content)
            stream.flush()
            identity = os.fstat(fd)
            os.link(".owner", "owner", src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        finally:
            try:
                os.unlink(".owner", dir_fd=directory)
            except FileNotFoundError:
                pass
    return identity


def _rename_lock_exclusive(source: Path, destination: Path) -> None:
    """Atomically claim the name without replacing even an empty competing directory."""
    libc = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(source), os.fsencode(destination)
    # Host-policy probes can simulate another platform. Match the running kernel's ABI.
    if os.uname().sysname == "Darwin":
        rename_excl = 0x4
        result = libc.renamex_np(old, new, rename_excl)
    else:
        at_fdcwd, rename_noreplace = -100, 1
        result = libc.renameat2(at_fdcwd, old, at_fdcwd, new, rename_noreplace)
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), destination)


def _acquire_backup_lock(lock: Path, job_key: str) -> tuple[int, os.stat_result]:
    # Acquire the descriptor and write the owner before exposing the fleet lock name.
    # An open/owner failure leaves only a private temporary directory to clean up.
    staged = Path(tempfile.mkdtemp(dir=lock.parent, prefix=f".{lock.name}-"))
    try:
        fd = os.open(staged, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except BaseException:
        staged.rmdir()  # Do not require a spare descriptor to clean up an EMFILE failure.
        raise
    owner = None
    try:
        owner = _publish_backup_owner(fd, job_key)
        _rename_lock_exclusive(staged, lock)
    except BaseException:
        _release_backup_lock(staged, fd, owner)
        raise
    return fd, owner


def _release_backup_lock(lock: Path, directory: int, owner: os.stat_result | None) -> None:
    try:
        if not os.path.samestat(os.fstat(directory), lock.lstat()):
            raise RuntimeError("Backup lock directory changed; refusing release")
        if owner is not None:
            if not os.path.samestat(owner, os.stat("owner", dir_fd=directory, follow_symlinks=False)):
                raise RuntimeError("Backup lock owner changed; refusing release")
            os.unlink("owner", dir_fd=directory)
        lock.rmdir()
    finally:
        os.close(directory)
