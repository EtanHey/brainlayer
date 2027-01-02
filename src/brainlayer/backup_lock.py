"""Optional age encryption for the daily database archive. No secret in logs or argv."""

from __future__ import annotations

import functools
import hashlib
import os
import re
import shutil
import stat
import subprocess
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

SUFFIX = ".db.zst.age"
MODE = "BRAINLAYER_BACKUP_LOCK"
IDENTITY = MODE + "_IDENTITY"
RECIPIENTS = MODE + "_RECIPIENTS"


def mode() -> str:
    value = os.environ.get(MODE, "off")
    if value not in {"off", "on", "trial"}:
        raise ValueError(f"{MODE} must be off, trial or on")
    return value


def find_tool(name: str) -> str | None:
    for prefix in ("/opt/homebrew/bin", "/usr/local/bin", os.defpath, os.environ.get("PATH", "")):
        if (binary := shutil.which(name, path=prefix)) and os.path.isabs(binary):
            return binary
    return None


def _path(setting: str) -> Path:
    path = Path(os.environ.get(setting, "")).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{setting} must name an absolute file")
    return path


def _read_file(path: Path, *, private: bool) -> bytes:
    if not path.is_absolute() or path.resolve(strict=True) != path or ".." in path.parts:
        raise ValueError("Backup key files require absolute paths without links")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 65536:
            raise ValueError("Backup key file must be a small regular file without links")
        if private:
            folder = path.parent.stat()
            if (
                stat.S_IMODE(info.st_mode) != 0o600
                or stat.S_IMODE(folder.st_mode) != 0o700
                or info.st_uid != os.geteuid()
                or folder.st_uid != os.geteuid()
            ):
                raise ValueError("Backup identity needs mode 0600 in a 0700 folder owned by this user")
            if any(os.path.lexists(parent / ".git") for parent in path.parents):
                raise ValueError("Backup identity must be outside all repositories")
        data = source.read(65537)
        if len(data) != info.st_size:
            raise ValueError("Backup key file changed during read")
        return data


def identity_bytes(path: Path) -> bytes:
    return _read_file(path, private=True)


def _lines(data: bytes) -> list[bytes]:
    return [s for line in data.splitlines() if (s := line.strip()) and not s.startswith(b"#")]


@dataclass(frozen=True)
class Identity:
    age: str
    secret: bytes = field(repr=False)


@dataclass(frozen=True)
class Lock:
    trial: bool
    identity: Identity
    recipients: tuple[str, ...] = field(repr=False)

    @property
    def ids(self) -> list[str]:
        return sorted(hashlib.sha256(key.encode()).hexdigest()[:16] for key in self.recipients)

    @property
    def command(self) -> list[str]:
        return [self.identity.age, "-e", *(arg for key in self.recipients for arg in ("-r", key))]


def read_identity(path: Path) -> Identity:
    age = find_tool("age")
    if not age:
        raise RuntimeError("Backup lock needs age")
    keys = _lines(identity_bytes(path))
    if len(keys) != 1 or not re.fullmatch(rb"AGE-SECRET-KEY-1[A-Z0-9]{58}", keys[0]):
        raise ValueError("Backup identity needs one native age X25519 secret key")
    return Identity(age, keys[0] + b"\n")


_run = ContextVar("backup_lock_run", default=None)


@contextmanager
def run():
    # Lazy so invalid settings still go through run_backup's normal failure receipt.
    if _run.get() is not None:
        yield
        return
    token = _run.set(functools.cache(load))
    try:
        yield
    finally:
        _run.reset(token)


def current() -> Lock | None:
    return (_run.get() or load)()


def configured_identity() -> Identity:
    return read_identity(_path(IDENTITY))


def load() -> Lock | None:
    selected = mode()
    if selected == "off":
        return None
    identity = configured_identity()
    keygen = find_tool("age-keygen")
    if not keygen:
        raise RuntimeError("Backup lock needs age-keygen")
    keys = set(_lines(_read_file(_path(RECIPIENTS), private=False)))
    if len(keys) < 2 or not all(re.fullmatch(rb"age1[a-z0-9]{58}", key) for key in keys):
        raise ValueError("Backup lock needs at least two distinct native age public keys")
    public = subprocess.run([keygen, "-y"], input=identity.secret, capture_output=True)
    if public.returncode or public.stdout.strip() not in keys:
        raise ValueError("Backup identity does not match a recipient")
    lock = Lock(selected == "trial", identity, tuple(sorted(key.decode("ascii") for key in keys)))
    # Let age validate all recipient checksums before requesting a snapshot.
    if subprocess.run(lock.command, input=b"", capture_output=True).returncode:
        raise ValueError("Invalid age recipient")
    return lock


@contextmanager
def _pipe(command, source, **kwargs):
    child = subprocess.Popen(command, stdin=source, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **kwargs)
    try:
        with child.stdout as stream:
            yield stream
        if child.wait():
            raise ValueError("Backup stream failed in " + Path(command[0]).name)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


@contextmanager
def unlocked(source, identity: Identity):
    """Pass the frozen identity on its own pipe, leaving stdin for a file or Drive download."""
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb") as key:
        with os.fdopen(writer, "wb") as sink:
            sink.write(identity.secret)
        fd = key.fileno()
        with _pipe([identity.age, "-d", "-i", f"/dev/fd/{fd}"], source, pass_fds=(fd,)) as stream:
            yield stream


def encrypt(raw: Path, output: Path, lock: Lock, zstd: str, check) -> None:
    with (
        raw.open("rb") as original,
        _pipe([zstd, "-3", "-T0", "--check", "-q", "-c"], original) as compressed,
        _pipe(lock.command, compressed) as encrypted,
        output.open("xb") as sink,
    ):
        while chunk := encrypted.read(1024 * 1024):
            check(len(chunk))
            sink.write(chunk)
        sink.flush()
        os.fsync(sink.fileno())


def restore(archive: Path, destination: Path, zstd: str, check) -> None:
    identity = read_identity(_path(IDENTITY))
    with destination.open("xb") as output:
        try:
            with (
                archive.open("rb") as source,
                unlocked(source, identity) as compressed,
                _pipe([zstd, "-d", "-q", "-c"], compressed) as raw,
            ):
                while chunk := raw.read(1024 * 1024):
                    check(len(chunk))
                    output.write(chunk)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise


class TrialStream:
    """Read the same decrypted zstd stream again for a retry, never spool it to disk."""

    def __init__(self, path: Path, identity: Identity):
        self.path = path
        self.identity = identity
        self.size = 0
        digest = hashlib.md5()
        with path.open("rb") as source, unlocked(source, identity) as stream:
            while chunk := stream.read(1024 * 1024):
                self.size += len(chunk)
                digest.update(chunk)
        self.md5 = digest.hexdigest()
        self.stack = ExitStack()
        self.position = 0
        self.stream = None

    def read_at(self, offset: int, size: int) -> bytes:
        if self.stream is None or offset < self.position:
            self.close()
            source = self.stack.enter_context(self.path.open("rb"))
            self.stream = self.stack.enter_context(unlocked(source, self.identity))
            self.position = 0
        while self.position < offset:
            chunk = self.stream.read(min(offset - self.position, 1024 * 1024))
            if not chunk:
                raise ValueError("Short weekly backup stream")
            self.position += len(chunk)
        data = self.stream.read(size)
        self.position += len(data)
        if self.position == self.size:
            if self.stream.read(1):
                raise ValueError("Long weekly backup stream")
            self.stack.close()  # Check age's exit before the final PUT.
            self.stream = None
        return data

    def close(self):
        # A failed request or partial retry must reap age even if it is blocked on stdout.
        self.stack.__exit__(GeneratorExit, GeneratorExit(), None)
        self.stream = None
