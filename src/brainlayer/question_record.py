"""Keep the questions agents ask through ``brain_search``, cleaned before they are written. Off by default.

For the paired test of saved notes: a sample of real questions, recorded for a few days, on one Mac.
The search helper hands over each search after its answer has left, and does nothing else for it. A
thread of its own reads the settings, checks and cleans the question and its filters, and appends one
JSON line to ``question-record/questions.ndjson`` beside the store. A question that names a password, a
key or a personal number is not kept at all. Never a note's or an answer's text. Whatever goes wrong
here costs a question, never a search.

Both settings live in the env file (``~/.config/brainlayer/brainlayer.env``), because launchd starts
BrainBar, and BrainBar the helper, without them in the environment:

    BRAINLAYER_RECORD_QUESTIONS=on
    BRAINLAYER_RECORD_QUESTIONS_UNTIL=2027-01-11    # the last day, on this Mac's clock

Nothing is recorded without that file and both settings. The file is looked at again for every search and
once more right before each write, so a change needs no restart, nothing is written after the end, and what
was asked before the file's last change is forgotten. No question's text may go anywhere else: not to a log,
an error or the status.
"""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import json
import logging
import math
import os
import plistlib
import queue
import re
import stat
import sys
import threading
import time
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum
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
COUNTED = ("private", "dropped", "failed", "left_out", "over_limit")
# What scripts/harness_probe.py lets a real agent ask, which cannot send the mark.
PROBE_QUERY = "BrainLayer harness convergence probe"
DESCRIBES = "the search helper's answer; whether it reached the agent is not known"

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
    """The two settings and the time of the env file's last change. Read again only when the file changed."""

    def __init__(self) -> None:
        self._seen: tuple | None = None
        self._value: tuple[bool, date | None] = (False, None)

    @staticmethod
    def _stamp(path: str) -> tuple:
        info = os.stat(path)
        # A file moved into place can bring an old mtime along; its ctime is new.
        changed = max(info.st_mtime, info.st_ctime)
        return path, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, changed

    def read(self) -> tuple[bool, date | None, float]:
        path = number_mask.env_file_path()
        try:
            seen = self._stamp(path)
        except FileNotFoundError:  # Nobody asked for a record. The environment alone does not either.
            return False, None, math.inf
        if seen != self._seen:
            # An unreadable file raises before anything is remembered: no recording on a guess.
            value = _settings(Path(path).read_bytes())
            if self._stamp(path) != seen:
                raise OSError("changed while it was read")
            self._value, self._seen = value, seen
        return *self._value, seen[-1]


def _state(on: bool, until: date | None) -> str:
    if not on:
        return "off"
    if until is None:
        return "no last day"
    return "recording" if date.today() <= until else "ended"


# Private or not
#
# Nobody can tell whether the word after a label is its value, so this does not try to. There are two lists.
# A word of the first one anywhere, also in "where is the password policy", and the whole row goes. A word of
# the second one is ordinary in our work. Its row goes when a sign, a line end or a quote follows the word,
# and when something follows that looks like a value. tests/test_question_record.py has the table.

_LETTER = r"[^\W\d_]"
_GAP = r"[\W_]{0,3}"
_HEBREW_PREFIX = r"(?<![א-ת])[ובלכמשה]{0,4}"
_SECRET = re.compile(
    rf"""(?ix)
    passwor[dt]|passphrase|passcode|passwd|secret|credential
    |(?<!{_LETTER})(?:
        pass[\s_-](?:word|phrase|code)s?|pwd?s?|pswd|creds?|pins?|pin{_GAP}codes?|ibans?|cv[cv]|ssn
        |passports?|bank(?:s|ing)?|social{_GAP}security|(?:teudat{_GAP})?zehut
        |(?:api|private){_GAP}keys?|(?:credit|debit){_GAP}cards?
        |acc(?:oun)?ts?{_GAP}(?:numbers?|num|nr)
        |(?:ids?|identity|identification){_GAP}(?:numbers?|num|nr|cards?)
    )(?!{_LETTER})
    |סי*סמ(?:[אהת]|ות)|דרכו[ןנ]
    |{_HEBREW_PREFIX}(?:
        סוד(?:ות(?:יי?)?|י(?:ת|ם|ים|ות)?)?|ת[."״׳'`\s]{{0,4}}ז|בנק(?:ים|א[א-ת]+)?
        |(?:תעוד[א-ת]*|מס(?:פרי?)?){_GAP}ה?(?:זהות|חשבו(?:ן|נ[א-ת]*))
        |כרטיס(?:ים|י)?{_GAP}ה?אשראי|מפתח(?:ות)?{_GAP}(?:ה?פרטי(?:ים)?|api)
    )(?![א-ת])"""
)
_HUMP = re.compile(r"(?<=[a-z])(?=[A-Z])")  # myBankAccount
_LABEL = re.compile(
    rf"""(?:
    (?:(?<!{_LETTER})|{_HUMP.pattern})(?i:(?P<id>ids?)|pass|otp|bearer|authorization
        |(?:access|auth|encryption|signing|session|license|master|ssh|recovery)?keys?
        |(?:auth|access|login|verification|security|recovery)?codes?)
    |(?i:tokens?)
    |{_HEBREW_PREFIX}(?:קוד|מפתח|טוק[ןנ]|אסימו[ןנ])(?:ים|ות|ית|י)?
    )(?:(?!{_LETTER})|{_HUMP.pattern})""",
    re.VERBOSE,
)
_REST_OF_NAME = re.compile(r"\w*(?:[./-]\w+)*(?:['’]s(?!\w))?")  # The _PROD of TOKEN_PROD, the -value of key-value.
# A sign that only ends the question, as in "which token?", is none.
_SIGN = re.compile(r"[^\S\n]*(?=\n|[^\w\s])(?!\s*[^\w\s]{0,3}\s*\Z)")
# What stands right after the label, and after a sign or an "is" close behind it.
_SAID = re.compile(
    r"""(?ix)(?: \A | [:=|→>] | (?<!\w)(?:is|was|are|were|equals|became|now|to|value|היא|הוא|זה|זו)(?!\w) )
    (?= [\s"'`“”„‘’«»(\[]* ( [^\s"'`“”„‘’«»,;|()\[\]{}<>=:]+ ) )"""
)
_VERSION = re.compile(r"v?\d+(?:\.\d+)+")

_PRIVATE_SHAPE = re.compile(
    r"""(?ix) BEGIN\ [A-Z\ ]*PRIVATE\ KEY
    | ://(?!git@)[^\s/@]+@ | ://[^\s/]*:\S*@          # a login in an address
    | (?<![\w/])[\w.+-]+:[^\s:@/]{3,}@[\w-]+\.\w      # the same without a scheme"""
)
_ISO_DAY = re.compile(r"\b(?:19|20)\d\d-\d\d-\d\d\b")


def _label_and_number(label: str, digits: int) -> str:
    """The label, up to three words, then a number of at least ``digits`` digits, also over a line break."""
    return rf"(?:{label})(?!{_LETTER})(?:[\W_]+{_LETTER}+){{0,3}}?[\W_]*\d(?:[\s.\-/]*\d){{{digits - 1},}}(?![^\W_])"


_LABELLED_NUMBER = re.compile(
    "(?i)"
    + "|".join(
        (
            _label_and_number(r"(?<![^\W_])(?:identity|israeli\ id)|זהות|חשבון|סניף", 2),
            _label_and_number(r"(?<![^\W_])(?:account|acct)|אשראי", 4),
            _label_and_number(r"(?<![^\W_])id", 5),
        )
    )
)


def _readable(text: str) -> str:
    """``text`` as a person reads it: no escapes, invisible characters or vowel points to hide a label behind."""
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda match: chr(int(match[1], 16)), text)
    text = re.sub(r"\\+[nrt]", "\n", text).replace("\\", "")
    text = unicodedata.normalize("NFKC", text)
    text = "".join(char for char in text if unicodedata.category(char) not in ("Cf", "Mn"))
    return "\n".join(text.splitlines())  # Every kind of line end.


def _looks_like_a_value(token: str) -> bool:
    from .pipeline.secret_scrub import _NOT_A_WORD_RE

    token = token.strip(".,-_/#*?!@")
    if len(token) < 4 or _VERSION.fullmatch(token):
        return False
    if re.search(r"[\d!@$%^&+]", token):
        return True
    return len(token) >= 6 and token.isascii() and token.isalpha() and bool(_NOT_A_WORD_RE.match(token.lower()))


def _names_a_secret(text: str) -> bool:
    if any(_SECRET.search(one) for one in (text, _HUMP.sub(" ", text))):
        return True
    for label in _LABEL.finditer(text):
        name = _REST_OF_NAME.match(text, label.end())
        if _SIGN.match(text, name.end()):
            return True
        if label["id"]:  # Note ids are asked for all day. _LABELLED_NUMBER looks for the others.
            continue
        if any(map(_looks_like_a_value, [name[0], *_SAID.findall(text[name.end() : name.end() + 100])])):
            return True
    return False


def is_private(text: str) -> bool:
    """Whether ``text`` names a secret or a personal number, or holds a private key, a login or a labelled value."""
    plain = _readable(text)
    if _PRIVATE_SHAPE.search(plain) or _names_a_secret(plain):
        return True
    if _LABELLED_NUMBER.search(_ISO_DAY.sub(" ", plain)):
        return True
    # The store's own mask works line by line, so it also gets the text as one line.
    return any(number_mask.mask_labelled_numbers(one) != one for one in (text, " ".join(plain.split())))


# Cleaning

_GONE = "[REMOVED]"
_WORD_BREAK = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[-_./:=+]+")


def _is_name(token: str) -> bool:
    """Whether a long token is words a person can read: a class, a file, a branch."""
    from .pipeline.secret_scrub import _is_readable_name

    return _is_readable_name("-".join(filter(None, _WORD_BREAK.split(token))).lower())


def clean(text: str) -> str:
    """``text`` without provider keys and long random-looking tokens, which need no label to be found."""
    from .pipeline.secret_scrub import scrub_secrets

    text = scrub_secrets(text).text
    # The store keeps and counts the unlabelled ones, this file does not.
    for token in reversed(scrub_secrets(text).quarantine):
        if not _is_name(token.value):
            text = text[: token.start] + _GONE + text[token.end :]
    return text


# Every way BrainLayer makes a note's id. A path can hold any folder's name, so it is checked as text too.
_NOTE_ID = re.compile(
    r"(?:manual|digest|brainbar(?:-pending)?)-[0-9a-f-]{8,36}"
    r"|rt2?-[\w-]{1,12}-[0-9a-f]{8,64}"
    r"|/[\w./@+-]{1,400}\.jsonl:\d{1,9}",
    re.ASCII,
)


def _is_note_id(one: Any) -> bool:
    if not isinstance(one, str) or not _NOTE_ID.fullmatch(one):
        return False
    return not one.startswith("/") or (not is_private(one) and clean(one) == one)


class _Private(Exception):
    """The question may give a secret or a personal number away."""


def _row(asked: dict[str, Any]) -> dict[str, Any]:
    """The row to write. Raises ``_Private`` for one that may not be kept."""
    texts = {"query": asked["query"], **{name: one for name, one in asked["filters"].items() if isinstance(one, str)}}
    # A label at the end of the question and its value in a filter: each is harmless alone, not together.
    together = "; ".join(one for one in texts.values() if not _ISO_DAY.fullmatch(one))
    if any(map(is_private, [*texts.values(), together])):
        raise _Private
    ids = [one for one in asked["ids"] if _is_note_id(one)]
    return {
        "asked_at": datetime.fromtimestamp(asked["arrived"]).astimezone().isoformat(timespec="seconds"),
        "query": clean(asked["query"]),
        "filters": {name: clean(one) if isinstance(one, str) else one for name, one in asked["filters"].items()},
        "returned": asked["returned"],
        "returned_known": asked["returned"] is not None,
        "ids": ids,
        "ids_left_out": len(asked["ids"]) - len(ids),
        "answer": asked["answer"],
        "cut": asked["cut"],
        "degraded": asked["degraded"],
        "describes": DESCRIBES,
    }


# The answer


class State(StrEnum):
    ANSWERED = "answered"
    FALLBACK = "fallback"  # Completed without the vector half.
    FAILED = "failed"
    TIMED_OUT = "timed out"


@dataclass(frozen=True)
class Lookup:
    """How one lookup behind an answer ended."""

    state: State
    ids: list[Any] = field(default_factory=list)
    cut: bool = False  # By the clock.


# Some answers are the text of two lookups, and a failed one leaves no trace in it. So each lookup says here,
# beside the answer, how it ended and which notes it found. The answer stays as it is.
_lookups: ContextVar[list[Lookup] | None] = ContextVar("question_record_lookups", default=None)


@contextlib.contextmanager
def lookups_of_one_answer() -> Iterator[list[Lookup]]:
    lookups: list[Lookup] = []
    token = _lookups.set(lookups)
    try:
        yield lookups
    finally:
        _lookups.reset(token)


def note_returned(notes: Iterable[dict[str, Any]], *, fallback: bool = False, cut: bool = False) -> None:
    """Called by a search route with the notes its answer shows. Does nothing outside the helper."""
    lookups = _lookups.get()
    if lookups is not None:
        ids = [one.get("chunk_id") for one in notes]
        lookups.append(Lookup(State.FALLBACK if fallback else State.ANSWERED, ids, cut))


def note_failed(error: Exception, *, cut: bool = False) -> None:
    """Called by a search route that answers with an error, or leaves its part out of a longer answer."""
    lookups = _lookups.get()
    if lookups is not None:
        lookups.append(failed_lookup(error, cut=cut))


def failed_lookup(error: Exception, *, cut: bool = False) -> Lookup:
    import apsw

    late = isinstance(error, (TimeoutError, apsw.InterruptError))
    return Lookup(State.TIMED_OUT if late else State.FAILED, cut=cut or late)


def _outcome(response: dict[str, Any], lookups: list[Lookup]) -> dict[str, Any]:
    """How the helper answered. What is not known is None, never 0 or False."""
    metadata = response.get("metadata") or {}
    found = metadata.get("structuredContent") or {}
    states = {one.state for one in lookups}
    cut = (metadata.get("ms") or {}).get("ftsInterrupted") == 1 or any(one.cut for one in lookups)
    if State.TIMED_OUT in states or State.FAILED in states or response.get("ok") is not True or response.get("isError"):
        late = State.TIMED_OUT in states
        return {
            "answer": str(State.TIMED_OUT if late else State.FAILED),
            "cut": cut or None,
            "degraded": None,
            "returned": None,
            "ids": [],
        }
    ids = None
    if lookups:
        ids = [one for lookup in lookups for one in lookup.ids]
    elif "results" in found:
        ids = [one.get("chunk_id") for one in found["results"]]
    return {
        "answer": str(State.ANSWERED),
        "cut": cut,
        "degraded": State.FALLBACK in states or any(found.get(name) is True for name in ("degraded", "kg_degraded")),
        "returned": None if ids is None else len(ids),
        "ids": ids or [],
    }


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


def _whole_rows(fd: int) -> tuple[int, int]:
    """How many whole rows the file has, and where the last one ends. A crash can leave part of a row after it."""
    rows = place = end = 0
    while part := os.pread(fd, 1 << 20, place):
        rows += part.count(b"\n")
        if b"\n" in part:
            end = place + part.rindex(b"\n") + 1
        place += len(part)
    return rows, end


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


class _Ended(BaseException):
    """Nothing may be written for this search any more. Not an ``Exception``: it is no failure to count."""


class QuestionRecord:
    """The recorder of one search helper."""

    def __init__(self, db_path: Path):
        self._db_path = Path(db_path)
        self._settings = _Settings()
        # When the search arrived, and: the question, the kind of error that taking it raised, None for a
        # search that is left out, or how many searches found the queue full.
        self._waiting: queue.Queue[tuple[float, dict[str, Any] | str | int | None]] = queue.Queue(MAX_WAITING)
        self._lock = threading.Lock()  # Held for memory only: the search thread takes it too.
        self._missed: tuple[float, int] | None = None  # Found the queue full: the first one's arrival, how many.
        self._thread: threading.Thread | None = None
        # Only the writer thread uses the rest.
        self._arrived = 0.0  # The search at hand.
        self._changed = 0.0  # The env file's last change, as last seen.
        self._uncounted: Counter[str] = Counter()  # Since that change, and not in the counts file yet.
        self._reported: set[str] = set()
        self._known = (0, 0, 0)  # The file's inode, size and rows after our last write.

    def offer(
        self, request: Any, response: Any, arrived: float | None = None, lookups: list[Lookup] | None = None
    ) -> None:
        """Take one answered request. Called on the search thread, so it only touches memory.

        No file and no log: a settings file or a disk that hangs may not hold the next search. It does
        not know whether recording is on either; the writer checks that first and forgets the question.
        """
        arrived = time.time() if arrived is None else arrived
        try:
            if not isinstance(request, dict) or request.get("method") != "brain_search":
                return
            item: dict[str, Any] | str | None = None
            try:
                arguments = request.get("arguments") or {}
                if self._is_real_question(arguments):
                    item = {**self._asked(arguments), **_outcome(response, lookups or []), "arrived": arrived}
            except Exception as error:
                item = type(error).__name__  # Never the message: it can carry the question.
            self._start()
            self._waiting.put_nowait((arrived, item))
        except Exception:  # The queue is full, or the system has no thread for us.
            with self._lock:
                first, missed = self._missed or (arrived, 0)
                self._missed = (min(first, arrived), missed + 1)

    @staticmethod
    def _is_real_question(arguments: dict[str, Any]) -> bool:
        from .embed_service import HEALTH_CANARY_QUERY

        canary = arguments.get("query") == HEALTH_CANARY_QUERY and arguments.get("num_results") == 1
        return arguments.get(UNRECORDED) is not True and not canary and arguments.get("query") != PROBE_QUERY

    @staticmethod
    def _asked(arguments: dict[str, Any]) -> dict[str, Any]:
        """The question and its filters, still uncleaned."""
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
        return {"query": query, "filters": filters}

    def _start(self) -> None:
        if self._thread is None:
            thread = threading.Thread(target=self._run, name="question-record", daemon=True)
            thread.start()
            self._thread = thread

    # From here on everything runs on the writer thread.

    def _run(self) -> None:
        while True:
            waiting = self._waiting.get()
            with self._lock:
                missed, self._missed = self._missed, None
            for arrived, item in filter(None, (missed, waiting)):
                try:
                    self._take(arrived, item)
                except _Ended:
                    pass
                except Exception as error:
                    self._failed(error)
            waiting = item = None
            self._waiting.task_done()

    def _go_on(self) -> None:
        """Raise unless recording is on at this moment and the search at hand came after the last change.

        Asked again after every wait and right before every write. The last answer is what admits a row.
        """
        try:
            on, until, changed = self._settings.read()
            state = _state(on, until)
        except OSError as error:
            self._failed(error, lost=False)
            state, changed = "off", math.inf
        if state != "recording" or changed != self._changed:
            self._uncounted.clear()  # Counted before the change.
            self._changed = changed
        if state != "recording" or self._arrived < changed:
            raise _Ended

    def _take(self, arrived: float, item: dict[str, Any] | str | int | None) -> None:
        self._arrived = arrived
        self._go_on()
        row = None
        if item is None:
            self._uncounted["left_out"] += 1
        elif isinstance(item, int):
            self._uncounted["dropped"] += item
        elif isinstance(item, str):
            self._uncounted["failed"] += 1
            self._report(item)
        else:
            try:
                row = _row(item)
            except _Private:
                self._uncounted["private"] += 1
            except Exception as error:
                self._failed(error)
        self._go_on()
        try:
            with _folder(folder_of(self._db_path), create=True) as folder:
                self._write(folder, row)
        except Exception as error:
            self._failed(error, lost=row is not None)

    def _write(self, folder: int, row: dict[str, Any] | None) -> None:
        self._go_on()  # The folder's lock can take long.
        if row is not None:
            try:
                self._append(folder, row)
            except Exception as error:
                self._failed(error)
        try:
            self._save_counts(folder)
        except Exception as error:  # The counts wait in memory for the next question.
            self._failed(error, lost=False)

    def _append(self, folder: int, row: dict[str, Any]) -> None:
        with _file(folder, FILE, os.O_RDWR | os.O_APPEND | os.O_CREAT) as (fd, info):
            size, rows = info.st_size, self._known[2]
            if self._known[:2] != (info.st_ino, size):
                rows, end = _whole_rows(fd)
                if end != size:  # A crash in the middle of a row. That question is lost, the next one is not.
                    self._go_on()  # Reading a long file takes a while.
                    os.ftruncate(fd, end)
                    size = end
                    self._uncounted["failed"] += 1
            # Escaped to ASCII: some readers also end a line at U+2028 or U+0085.
            line = json.dumps({"n": rows + 1, **row}, separators=(",", ":")).encode() + b"\n"
            if size + len(line) > MAX_BYTES:
                self._uncounted["over_limit"] += 1
                return
            self._go_on()
            try:
                _write_all(fd, line)
            except OSError:
                os.ftruncate(fd, size)  # A full disk can leave half a line.
                raise
            self._known = (info.st_ino, size + len(line), rows + 1)

    def _save_counts(self, folder: int) -> None:
        temporary = f".{COUNTS}.new"
        with contextlib.suppress(FileNotFoundError):  # Of a helper that was stopped right here.
            os.unlink(temporary, dir_fd=folder)
        if not self._uncounted:
            return
        counts = _read_counts(folder) + self._uncounted
        self._go_on()
        try:
            with _file(folder, temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL) as (fd, _):
                _write_all(fd, json.dumps(counts).encode())
            self._go_on()
            os.replace(temporary, COUNTS, src_dir_fd=folder, dst_dir_fd=folder)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary, dir_fd=folder)
            raise
        self._uncounted.clear()

    def _failed(self, error: Exception, lost: bool = True) -> None:
        if lost:
            self._uncounted["failed"] += 1
        # Never the message: it can carry the question.
        reason = type(error).__name__
        if isinstance(error, OSError) and error.errno:
            reason += f" {error.errno}"
        elif isinstance(error, Unsafe):
            reason += f" ({error})"
        self._report(reason)

    def _report(self, reason: str) -> None:
        """One log line for each kind of failure."""
        if reason not in self._reported:
            self._reported.add(reason)
            LOGGER.warning("question record: %s", reason)


def status(db_path: Path) -> dict[str, Any]:
    """What ``brainlayer questions-record status`` shows. Never a question's text."""
    try:
        on, until, _ = _Settings().read()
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
                written, size = _whole_rows(fd)[0], info.st_size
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
