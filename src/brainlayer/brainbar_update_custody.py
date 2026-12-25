"""Admission shared by the supervisor, auto-activation, and calendar."""

import fcntl
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


class UpdateInProgress(Exception):
    """A live installer owns the keg."""


def update_root() -> Path:
    return Path(os.environ.get("BRAINBAR_UPDATE_ROOT") or Path.home() / "Library/Application Support/BrainBar")


def live_update_pid(root: Path) -> int | None:
    try:
        with update_custody(root):
            return None
    except UpdateInProgress:
        pass
    try:
        text = (root / "update.lock/pid").read_text(encoding="ascii").strip()
    except (FileNotFoundError, UnicodeError):
        return None
    if not text.isdecimal() or len(text) > 10:
        return None
    pid = int(text)
    if not 1 < pid <= 2**31 - 1:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass  # The process exists but is not signalable.
    return pid


@contextmanager
def update_custody(root: Path):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(root / "update-custody.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        # Closes the admission race while the installer publishes its PID.
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise UpdateInProgress from None
        yield fd
    finally:
        os.close(fd)


def verified_replacement(root: Path, keg: Path | None) -> bool:
    owner = live_update_pid(root)
    if owner is None or keg is None:
        return False
    lock = root / "update.lock"
    try:
        operation = (lock / "operation").read_text(encoding="ascii").strip()
        receipt = (lock / "verified-keg").read_text(encoding="utf-8").splitlines()
        identity = keg.stat()
    except (FileNotFoundError, UnicodeError):
        return False
    return bool(operation) and receipt == [str(owner), operation, str(keg), str(identity.st_dev), str(identity.st_ino)]


def settle_recovery(root: Path, version: str) -> bool:
    """Turn `recovery-required` into `success` when the state names this verified version.

    The state lines are operation, step, detail, version. A state without a version (written by an
    older helper), for another version, or at another step stays as it is.
    """
    path = root / "update-state"
    if not path.is_file():
        return False
    try:
        # Shared custody proves no installer can write. The wait lock serializes the other shared writers.
        with update_custody(root), (root / "update-wait.lock").open("a") as writer:
            fcntl.flock(writer, fcntl.LOCK_EX)
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) != 4 or lines[1] != "recovery-required" or lines[3] != version:
                return False
            fd, staging = tempfile.mkstemp(prefix="update-state-", dir=root)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(
                        f"{lines[0]}\nsuccess\nRecovery finished; BrainBar {version} is verified.\n{version}\n"
                    )
                os.replace(staging, path)
            except BaseException:
                os.unlink(staging)
                raise
            return True
    except UpdateInProgress:
        return False
