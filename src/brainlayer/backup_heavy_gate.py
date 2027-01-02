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
from .backup_budget import expected_phase_seconds, setting  # noqa: F401  # The backup reads both from here.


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


def _snapshot_peaks(db: Path, staging: Path, *, full: bool, strict_probe: bool = False) -> tuple[int, int, int]:
    """Return admission peak, possible hole-punch peak and the store size used for both.

    Only current, same-volume clone support selects the clone budget. A receipt
    from a previous run cannot waive admission for the uncompressed copy.
    """
    from . import backup_daily as backup

    db_size = backup._database_logical_size_bytes(db)
    compressed = backup._estimated_gzip_bytes(staging, db_size) if staging.exists() else db_size
    if backup.backup_clone.supported(db, staging, strict_probe):
        peak = backup._peak_backup_required_bytes(
            db_size, compressed, full=full, clone_mode=True, **backup.backup_clone.budget(db)
        )
        return peak, peak, db_size
    peak = backup._peak_backup_required_bytes(db_size, compressed, full=full)
    reclaim = backup._peak_backup_required_bytes(db_size, compressed, full=full, reclaim_raw=True)
    return peak, max(peak, reclaim), db_size


def _measure_disk(
    staging: Path, peak: int, floor_gib: float, db_size: int = 0
) -> tuple[list[tuple[Path, int]], int, int, int, int]:
    """Read local capacity and reserves, without taking custody or attempting cleanup."""
    from . import backup_daily as backup

    volume_path = staging
    while not volume_path.exists():
        volume_path = volume_path.parent
    use_reclaimable = _uses_reclaimable_capacity()
    # Upload needs only existing clone reservations, with no new snapshot attempts.
    reserves, _, growth = backup._snapshot_growth(staging, db_size, None if db_size else [])
    required, allocation = backup._backup_space_requirements(peak, growth, math.ceil(floor_gib * 1024**3))
    space = backup.disk_space.measure_disk_space(volume_path, include_available=use_reclaimable)
    free = space.free_now_bytes
    available = space.available_bytes if use_reclaimable else free
    return reserves, required, allocation if use_reclaimable else 0, free, available


def _disk_reason(
    host: str, failed_proofs: set[tuple] | None = None, *, deadline: float | None = None, first_probe: bool = True
) -> str | None:
    """Measure first; prove and reclaim dated raws only when that could admit, then measure again.

    `failed_proofs` is the gate's per-process memo of raw/archive identities whose proof failed,
    so a retry never re-hashes an unchanged pair.
    """
    from . import backup_daily as backup

    floor_gib = host_free_gib(host)
    try:
        staging = Path(os.environ.get("BRAINLAYER_BACKUP_STAGING_DIR", str(backup.DEFAULT_STAGING_DIR))).expanduser()
        backup._sweep_clones_before_admission(staging, first_probe=first_probe, deadline=deadline)
        phase = os.environ.get("BRAINLAYER_BACKUP_PHASE", "all")
        full = backup._should_run_full_verify(None)
        db_size = 0
        if phase == "upload":
            peak = _upload_peak_bytes(staging, full=full)
        else:
            # Snapshot-only has no Drive download/restore phase.
            peak, _, db_size = _snapshot_peaks(backup.get_db_path(), staging, full=full and phase != "snapshot")

        reserves, required, raw_required, free, available = _measure_disk(staging, peak, floor_gib, db_size)
        if available < required or free < raw_required:
            # Upper bound of what reclaiming the dated raws can return: each raw's COW reserve plus
            # its allocated blocks (a byte copy frees them; a clone shares them and frees less).
            reclaimable = 0
            for path, size in reserves:
                if path.parent != staging:
                    continue
                info = path.lstat()
                # Even a name outside this inventory prevents freeing the inode.
                if info.st_nlink == 1 and stat.S_ISREG(info.st_mode):
                    reclaimable += size + info.st_blocks * 512
            if (
                available + reclaimable >= required
                and free + reclaimable >= raw_required
                and backup._reclaim_verified_raws_before_admission(staging, failed_proofs)
            ):
                reserves, required, raw_required, free, available = _measure_disk(staging, peak, floor_gib, db_size)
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
                reserves, required, raw_required, free, available = _measure_disk(staging, peak, floor_gib)
    except (BackupGateDeferred, backup.BackupTimeoutError):
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        return f"disk space measurement unavailable: {type(exc).__name__}"
    if available < required or free < raw_required:
        private = backup.backup_vacuum.inventory(staging)
        reserved = ", ".join(f"{path.relative_to(staging)}={size / 1024**3:.3f} GiB" for path, size in reserves)
        return (
            f"disk space needs {required / 1024**3:.3f} GiB, has {available / 1024**3:.3f} GiB available; "
            f"free-now {free / 1024**3:.3f} GiB (raw needs {raw_required / 1024**3:.3f} GiB); "
            f"peak plus {floor_gib:g} GiB host floor"
            + (f"; retained COW reserves: {reserved}" if reserved else "")
            + (f"; private copies: {private}" if private else "")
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


def _log(path: Path, action: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"brainlayer backup_daily {action} {datetime.now():%H:%M}\n")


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
    due = os.environ.get(priority.OCCURRENCE_ENV) if job_key == "backup-snapshot" else None
    lane_busy = f"{'upload' if upload else 'heavy'} lock held by another lane (never cleared by backup)"

    first_probe = True

    def disk_reason() -> str | None:
        nonlocal first_probe
        initial, first_probe = first_probe, False
        from .backup_vacuum import cleanup_log

        token = cleanup_log.set(log)
        try:
            return _disk_reason(host, failed_proofs, deadline=deadline, first_probe=initial)
        finally:
            cleanup_log.reset(token)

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
                reason = None
            reason = (
                reason
                or (None if upload or past_window or overdue else _pressure_reason(memory_limit, load_limit))
                or disk_reason()
                or (_upload_staging_reason() if upload else None)
            )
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
                if owned_fd is not None:
                    # The disk check can take minutes, so the clocks are read after it.
                    reason = disk_reason() or (_upload_staging_reason() if upload else None)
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
