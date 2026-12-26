"""Keep the questions agents ask through ``brain_search``, cleaned before they are written. Off by default.

For the paired test of saved notes: a sample of real questions, recorded for a few days, on one Mac.
The search helper hands over each search after its answer has left. A thread of its own cleans the
question and its filters and appends one JSON line to ``question-record/questions.ndjson`` beside the
store. Never a note's or an answer's text. Whatever goes wrong here costs a question, never a search.

Both settings live in the env file (``~/.config/brainlayer/brainlayer.env``), because launchd starts
BrainBar, and BrainBar the helper, without them in the environment:

    BRAINLAYER_RECORD_QUESTIONS=on
    BRAINLAYER_RECORD_QUESTIONS_UNTIL=2027-01-11    # the last day, on this Mac's clock

Nothing is recorded without both. The env file is looked at again for every search, so a change
needs no restart. No question's text may go anywhere else: not to a log, an error or the status.
"""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import json
import logging
import os
import plistlib
import queue
import re
import stat
import sys
import threading
from collections import Counter
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any

from . import number_mask
from .paths import _guard_test_runtime_path

SETTING = "BRAINLAYER_RECORD_QUESTIONS"
UNTIL_SETTING = "BRAINLAYER_RECORD_QUESTIONS_UNTIL"
# BrainBar adds this argument for a measuring run (MCPRouter.handleToolsCall); the search ignores it.
UNRECORDED = "_unrecorded"

FOLDER = "question-record"
FILE = "questions.ndjson"  # Not .jsonl: every transcript watcher and backup looks for that ending.
COUNTS = "counts.json"
MAX_BYTES = 50_000_000
MAX_WAITING = 64
MAX_QUESTION_CHARS = 8_000  # BrainBar refuses a query over 4,096.
FILTERS = ("project", "tag", "source", "content_class", "importance_min", "date_from", "date_to")
COUNTED = ("dropped", "failed", "left_out", "over_limit")

LOGGER = logging.getLogger(__name__)


# Settings


def _settings(env_file: bytes) -> tuple[bool, date | None]:
    def value(name: str) -> str:
        found = number_mask.setting_in(env_file, name)
        return (os.environ.get(name, "") if found is None else found).strip()

    last_day = value(UNTIL_SETTING)
    try:
        # fromisoformat alone also takes 20270111 and 2027-W02-1.
        until = date.fromisoformat(last_day) if re.fullmatch(r"\d{4}-\d\d-\d\d", last_day, re.ASCII) else None
    except ValueError:
        until = None
    return value(SETTING).lower() in ("on", "1", "true", "yes"), until


class _Settings:
    """The two settings, read again only when the env file changed."""

    def __init__(self) -> None:
        self._seen: object = None
        self._value: tuple[bool, date | None] = (False, None)

    def read(self) -> tuple[bool, date | None]:
        path = number_mask.env_file_path()
        try:
            info = os.stat(path)
            seen: tuple = (path, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        except FileNotFoundError:
            seen = (path,)
        if seen != self._seen:
            # An unreadable file raises before anything is remembered: no recording on a guess.
            self._value = _settings(Path(path).read_bytes() if len(seen) > 1 else b"")
            self._seen = seen
        return self._value


def _state(on: bool, until: date | None) -> str:
    if not on:
        return "off"
    if until is None:
        return "no last day"
    return "recording" if date.today() <= until else "ended"


# Cleaning

_GONE = "[REMOVED]"
_VALUE = r"""(?!\\*["']?\[RE)(?:\\*"[^"]*"|\\*'[^']*'|\S+)"""
# What the store's scrubber leaves in on purpose. A question can lose a word; a password may not stay.
_ALSO_REMOVED = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.DOTALL),
    re.compile(r"(?<=://)(?!\[RE)[^\s/@]+(?=@)"),
    re.compile(r"(?i)(?<=\bbearer )\s*(?!\[RE)(?=\S*\d)\S{8,}"),
)
_LABELLED = (
    re.compile(
        r"""(?i)((?:pass(?:word|wd|phrase|code)|pwd|סיסמ[הא])\\*["']?\s*(?:[:=]|\bis\b)\s*)""" + _VALUE,
    ),
    re.compile(
        r"""(?i)((?:token|secret|(?:api|access|auth|private|secret)[ _-]?key)\\*["']?\s*[:=]\s*)(?=\S*\d)(?=\S{8})"""
        + _VALUE,
    ),
)
_WORD_BREAK = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[-_./:=+]+")


def _is_name(token: str) -> bool:
    """Whether a long token is words a person can read: a class, a file, a branch."""
    from .pipeline.secret_scrub import _is_readable_name

    return _is_readable_name("-".join(filter(None, _WORD_BREAK.split(token))).lower())


def clean(text: str) -> str:
    """``text`` without credentials and labelled personal numbers, whatever the store's settings say."""
    from .pipeline.secret_scrub import scrub_secrets

    for pattern in _ALSO_REMOVED:
        text = pattern.sub(_GONE, text)
    for pattern in _LABELLED:
        text = pattern.sub(lambda match: match[1] + _GONE, text)
    text = scrub_secrets(text).text
    # Long random-looking tokens without a label: the store keeps and counts them, this file does not.
    for token in reversed(scrub_secrets(text).quarantine):
        if not _is_name(token.value):
            text = text[: token.start] + _GONE + text[token.end :]
    return number_mask.mask_labelled_numbers(text)


def _row(asked: dict[str, Any]) -> dict[str, Any]:
    """The row to write. Raises rather than return anything that cleaning would still change."""
    from .pipeline.secret_scrub import scrub_secrets

    filters = {name: value if type(value) in (int, float) else clean(value) for name, value in asked["filters"].items()}
    query = clean(asked["query"])
    # A label in the question and its number in a filter: each is clean alone, not together.
    together = " ".join([query, *map(str, filters.values())])
    if clean(together) != together:
        raise ValueError("not clean")
    return {**asked, "query": query, "filters": filters, "ids": [scrub_secrets(one).text for one in asked["ids"]]}


# The file


class Unsafe(Exception):
    """The folder or the file is not what this module made. The message is a fixed phrase."""


def folder_of(db_path: Path) -> Path:
    return _guard_test_runtime_path(Path(db_path).parent / FOLDER, source="question record")


def _check_private(fd: int, kind: Any, mode: int) -> os.stat_result:
    info = os.fstat(fd)
    if not kind(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & ~mode:
        raise Unsafe("not private")
    if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
        raise Unsafe("has a second name")
    return info


def _keep_out_of_time_machine(fd: int) -> None:
    """What ``tmutil addexclusion`` does. A folder that cannot be marked is not used."""
    if sys.platform != "darwin":
        return
    value = plistlib.dumps("com.apple.backupd", fmt=plistlib.FMT_BINARY)
    libc = ctypes.CDLL(None, use_errno=True)
    number, text = ctypes.c_int, ctypes.c_char_p
    libc.fsetxattr.argtypes = [number, text, text, ctypes.c_size_t, ctypes.c_uint32, number]
    if libc.fsetxattr(fd, b"com.apple.metadata:com_apple_backup_excludeItem", value, len(value), 0, 0):
        raise OSError(ctypes.get_errno(), "fsetxattr")


@contextlib.contextmanager
def _folder(path: Path, *, create: bool) -> Iterator[int]:
    if create:
        with contextlib.suppress(FileExistsError):
            os.mkdir(path, 0o700)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        _check_private(fd, stat.S_ISDIR, 0o700)
        if create:
            _keep_out_of_time_machine(fd)
            fcntl.flock(fd, fcntl.LOCK_EX)  # Two helpers can overlap while BrainBar restarts.
        yield fd
    finally:
        os.close(fd)


@contextlib.contextmanager
def _file(folder: int, name: str, flags: int) -> Iterator[tuple[int, os.stat_result]]:
    # O_NONBLOCK: a pipe under this name must not hold the open.
    fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600, dir_fd=folder)
    try:
        yield fd, _check_private(fd, stat.S_ISREG, 0o600)
    finally:
        os.close(fd)


def _rows_in(fd: int) -> int:
    rows = place = 0
    while part := os.pread(fd, 1 << 20, place):
        rows += part.count(b"\n")
        place += len(part)
    return rows


def _write_all(fd: int, data: bytes) -> None:
    if os.write(fd, data) != len(data):
        raise OSError("short write")


def _read_counts(folder: int) -> Counter[str]:
    try:
        with _file(folder, COUNTS, os.O_RDONLY) as (fd, _):
            stored = json.loads(os.pread(fd, 4096, 0))
        return Counter({name: stored[name] for name in COUNTED if type(stored.get(name)) is int})
    except (FileNotFoundError, ValueError, AttributeError):
        return Counter()


class QuestionRecord:
    """The recorder of one search helper."""

    def __init__(self, db_path: Path):
        self._db_path = Path(db_path)
        self._settings = _Settings()
        self._waiting: queue.Queue[dict[str, Any] | None] = queue.Queue(MAX_WAITING)
        self._lock = threading.Lock()
        self._uncounted: Counter[str] = Counter()  # Not in the counts file yet.
        self._reported: set[str] = set()
        self._thread: threading.Thread | None = None
        self._known = (0, 0, 0)  # The file's inode, size and rows after our last write.

    def offer(self, request: Any, response: Any) -> None:
        """Take one answered request. Called on the search thread: it never waits and never raises."""
        try:
            if not isinstance(request, dict) or request.get("method") != "brain_search":
                return
            if not self._recording():
                return
            arguments = request.get("arguments") or {}
            asked = None
            if self._is_real_question(arguments):
                asked = self._asked(arguments, response)
            else:
                self._count("left_out")
            self._start()
            self._waiting.put_nowait(asked)  # None: only the counts are new.
        except queue.Full:
            if asked is not None:
                self._count("dropped")
        except Exception as error:
            self._failed(error)

    def _recording(self) -> bool:
        try:
            return _state(*self._settings.read()) == "recording"
        except OSError as error:
            self._failed(error, lost=False)
            return False

    @staticmethod
    def _is_real_question(arguments: dict[str, Any]) -> bool:
        from .embed_service import HEALTH_CANARY_QUERY

        canary = arguments.get("query") == HEALTH_CANARY_QUERY and arguments.get("num_results") == 1
        return arguments.get(UNRECORDED) is not True and not canary

    @staticmethod
    def _asked(arguments: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
        """What may be kept of a search, still uncleaned. Nothing of a note but its id."""
        query = str(arguments.get("query") or "")
        filters = {}
        for name in FILTERS:
            value = arguments.get(name)
            if value in (None, "") or (name == "source" and value == "all"):
                continue
            in_range = type(value) in (int, float) and 0 <= value <= 10  # An importance. Anything else is text.
            filters[name] = value if in_range else str(value)
        if len(query) + sum(len(str(value)) for value in filters.values()) > MAX_QUESTION_CHARS:
            raise ValueError("too long")
        metadata = response.get("metadata") or {}
        found = metadata.get("structuredContent") or {}
        answered = response.get("ok") is True and not response.get("isError")
        ids = [str(one.get("chunk_id") or "") for one in found.get("results") or []]
        return {
            "asked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "query": query,
            "filters": filters,
            "returned": len(ids) if answered else None,
            "ids": ids,
            # Stopped by the clock, or answered without the vector half because the model was late.
            "cut": (metadata.get("ms") or {}).get("ftsInterrupted") == 1 or bool(found.get("fallback_reason")),
        }

    def _start(self) -> None:
        if self._thread is None:
            thread = threading.Thread(target=self._run, name="question-record", daemon=True)
            thread.start()
            self._thread = thread

    def _run(self) -> None:
        while True:
            asked = self._waiting.get()
            try:
                self._write(asked)
            except Exception as error:
                self._failed(error, lost=asked is not None)
            finally:
                asked = None
                self._waiting.task_done()

    def _write(self, asked: dict[str, Any] | None) -> None:
        with _folder(folder_of(self._db_path), create=True) as folder:
            try:
                if asked is not None:
                    self._append(folder, _row(asked))
            except Exception as error:
                self._failed(error)
            try:
                self._save_counts(folder)
            except Exception as error:  # The counts wait in memory for the next question.
                self._failed(error, lost=False)

    def _append(self, folder: int, row: dict[str, Any]) -> None:
        with _file(folder, FILE, os.O_RDWR | os.O_APPEND | os.O_CREAT) as (fd, info):
            known = self._known[:2] == (info.st_ino, info.st_size)
            rows = self._known[2] if known else _rows_in(fd)
            # Escaped to ASCII: some readers also end a line at U+2028 or U+0085.
            line = json.dumps({"n": rows + 1, **row}, separators=(",", ":")).encode() + b"\n"
            if info.st_size + len(line) > MAX_BYTES:
                self._count("over_limit")
                return
            try:
                _write_all(fd, line)
            except OSError:
                os.ftruncate(fd, info.st_size)  # A full disk can leave half a line.
                raise
            self._known = (info.st_ino, info.st_size + len(line), rows + 1)

    def _count(self, name: str) -> None:
        with self._lock:
            self._uncounted[name] += 1

    def _save_counts(self, folder: int) -> None:
        with self._lock:
            new = Counter(self._uncounted)
        if not new:
            return
        temporary = f".{COUNTS}.new"
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=folder)
        with _file(folder, temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL) as (fd, _):
            _write_all(fd, json.dumps(_read_counts(folder) + new).encode())
        os.replace(temporary, COUNTS, src_dir_fd=folder, dst_dir_fd=folder)
        with self._lock:
            self._uncounted -= new

    def _failed(self, error: Exception, lost: bool = True) -> None:
        if lost:
            self._count("failed")
        # Never the message: it can carry the question. One line for each kind of failure.
        reason = type(error).__name__
        if isinstance(error, OSError) and error.errno:
            reason += f" {error.errno}"
        elif isinstance(error, Unsafe):
            reason += f" ({error})"
        if reason not in self._reported:
            self._reported.add(reason)
            LOGGER.warning("question record: %s", reason)


def status(db_path: Path) -> dict[str, Any]:
    """What ``brainlayer questions-record status`` shows. Never a question's text."""
    try:
        on, until = _Settings().read()
        state = _state(on, until)
    except OSError as error:
        until, state = None, f"off: the env file cannot be read ({type(error).__name__})"
    path = folder_of(db_path)
    counts: Counter[str] = Counter()
    written = size = 0
    problem = None
    try:
        with _folder(path, create=False) as folder:
            counts = _read_counts(folder)
            with contextlib.suppress(FileNotFoundError), _file(folder, FILE, os.O_RDONLY) as (fd, info):
                written, size = _rows_in(fd), info.st_size
    except FileNotFoundError:
        pass
    except Unsafe as error:
        problem = str(error)
    except OSError as error:
        problem = f"cannot be read ({type(error).__name__})"
    return {
        "state": state,
        "last_day": until and until.isoformat(),
        "file": str(path / FILE),
        "bytes": size,
        "problem": problem,
        "written": written,
        **{name: counts[name] for name in COUNTED},
    }
