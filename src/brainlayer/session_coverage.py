"""What the transcript backup covers on this Mac, and which agent tool it does not know about.

The installed backup job measures this once a day, after its run, and writes one small JSON file; the
health sweep only reads that file. The measurement walks the folders where agent tools keep their
data, finds files that look like sessions, subtracts every file the shared source table
(``backup_sources``) matches and every written exception, and names what is left by tool folder.

That file holds tool names, integers and fixed sentences. Never a session's file name or a path. What the
next night has to remember by path (``MEMORY_FILE``) stays in a second file that nothing else reads.

What could not be read, searched or measured is never counted as fine: it is named, and it never clears
a gap that is already known.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import tempfile
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .backup_sources import (
    CLAUDE_MAIN,
    CLAUDE_SECOND,
    CODEX_ARCHIVED,
    CODEX_COMPRESSED,
    CODEX_PLAIN,
    SETTLED_SECONDS,
    SQLITE_SIDECARS,
    SQLITE_SUFFIXES,
    BackupSourceRoot,
    Skipped,
    SourceFile,
    archive_holds,
    is_private,
    is_pruned,
    iter_source_files,
    second_account_link,
    source_roots,
    sqlite_main,
)
from .session_stores import DAMAGED, LOGIN, TOO_LARGE, UNREADABLE, LeftOut, has_row, reading, table_names

SCHEMA_VERSION = 1
COVERAGE_FILE = "session-coverage.json"
MEMORY_FILE = "session-coverage-memory.json"
# In every nightly row of the backup log from the version that measures coverage: a measurement is due.
DUE_FIELD = "session_coverage_schema"
GAP_CODE = "session_coverage_gap"
# A tool nobody used for a month is not losing sessions tonight.
RECENT_SECONDS = 30 * 24 * 60 * 60
MAX_SCAN_SECONDS = 120.0
MAX_DEPTH = 16
PEEK_BYTES = 64 * 1024
# Files opened per tool and night. What a night does not reach, the next one does.
MAX_PEEKS_PER_TOOL = 500
# A store whose newest rows are still in its log is read from a copy, up to this size.
MAX_STORE_COPY_BYTES = 2 * 1024**3
# The transcript check's own red limit: two missed nights.
MAX_AGE_HOURS = 54
# Runs in a row that upload none of the waiting old files before that is a fault.
STUCK_RUNS = 3
# The same three nights for one store, one archive or one search, whatever the exact hour of each run.
THREE_NIGHTS_SECONDS = 2 * 24 * 60 * 60 - 6 * 60 * 60
# The job may run two hours; a first measurement still "running" after this never finished.
FIRST_MEASUREMENT_SECONDS = 4 * 60 * 60
# Reasons that mean nobody knows what the file holds. The others mean "not tonight".
_UNCHECKED = frozenset({UNREADABLE, DAMAGED, LOGIN, TOO_LARGE})
# Printed even at zero, so an absent source reads as "0 files", never as a missing line.
ALWAYS_REPORTED = (CLAUDE_MAIN, CLAUDE_SECOND, CODEX_PLAIN, CODEX_COMPRESSED, CODEX_ARCHIVED)

_APP_SUPPORT = "Library/Application Support"


@dataclass(frozen=True)
class CoverageException:
    """A folder or file the search leaves out. It must say why."""

    pattern: str  # home-relative, fnmatch, matched against folders and files
    reason: str

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError(f"a coverage exception needs a written reason: {self.pattern}")


EXCEPTIONS: tuple[CoverageException, ...] = (
    CoverageException(".brainlayer", "BrainLayer's own queue; it is drained into the database"),
    CoverageException(".local/share/brainlayer", "BrainLayer's own data; the database has its own daily backup"),
    CoverageException(".Trash", "files the user threw away"),
    CoverageException(".cache", "rebuilt by the tools that wrote it"),
    CoverageException(".claude*/sessions/*.json", "list of open windows; the transcripts are in projects"),
    CoverageException(".claude*/projects/*.json", "labels beside the covered transcripts"),
    CoverageException(
        f"{_APP_SUPPORT}/Claude/*.json", "labels and settings beside the covered transcripts; some hold login data"
    ),
    CoverageException(".t3/userdata/logs", "T3's event log; the same messages are in its database"),
    CoverageException(f"{_APP_SUPPORT}/com.apple.*", "macOS data; reading it can ask for permission"),
    CoverageException(f"{_APP_SUPPORT}/AddressBook", "contacts; reading them asks for permission"),
    CoverageException(f"{_APP_SUPPORT}/CallHistory*", "phone calls; reading them asks for permission"),
    CoverageException(f"{_APP_SUPPORT}/MobileSync", "phone backups; reading them asks for permission"),
    CoverageException(f"{_APP_SUPPORT}/CloudDocs", "iCloud's own index; reading it asks for permission"),
    CoverageException(f"{_APP_SUPPORT}/FileProvider", "cloud drives' own index; reading it asks for permission"),
    CoverageException(f"{_APP_SUPPORT}/Knowledge", "macOS usage data; reading it asks for permission"),
    *(
        CoverageException(f"{_APP_SUPPORT}/{name}", "chats between people, not agent sessions")
        for name in ("Slack", "discord", "Signal", "WhatsApp", "Telegram*", "Beeper*", "zoom.us")
    ),
    *(
        CoverageException(f"{_APP_SUPPORT}/{name}", "a web browser's own data")
        for name in ("Google", "Firefox", "Arc", "BraveSoftware", "Chromium", "net.imput.helium")
    ),
)


@dataclass(frozen=True)
class PendingDecision:
    """A known store that is not backed up until someone decides how. Always shown, never green."""

    name: str
    pattern: str  # home-relative
    reason: str


PENDING: tuple[PendingDecision, ...] = (
    PendingDecision(
        "t3 database",
        ".t3/userdata/state*.sqlite",
        "too large for the daily archive, and it also holds login sessions",
    ),
    PendingDecision(
        "cursor app database",
        f"{_APP_SUPPORT}/Cursor/User/globalStorage/state.vscdb",
        "keeps the account's login tokens in the same file as its chats",
    ),
)

_SESSION_FOLDER = re.compile(r"(sessions?|conversations?|chats?|threads?|transcripts?|rollouts?)$", re.IGNORECASE)
_LINE_SUFFIXES = (".jsonl", ".jsonl.zst", ".ndjson")
_STORE_SUFFIXES = (".db", ".sqlite", ".sqlite3", ".vscdb")
_NAMED_ONLY_SUFFIXES = (".json", ".pb")
_SESSION_TEXT = re.compile(rb'"(role|messages|prompt|transcript|conversation(_?id)?)"\s*:', re.IGNORECASE)
_TALK_TABLE = re.compile(r"conversation|transcript|chat|cursordiskkv", re.IGNORECASE)
_MESSAGE_TABLE = re.compile(r"messages?$", re.IGNORECASE)
_GROUP_TABLE = re.compile(r"(sessions?|threads?)$", re.IGNORECASE)


def coverage_path() -> Path:
    """Beside the backup job's own state file."""
    state = os.environ.get("BRAINLAYER_JSONL_BACKUP_STATE_PATH", "~/.local/share/brainlayer/jsonl-backup-state.json")
    return Path(state).expanduser().with_name(COVERAGE_FILE)


def _tool_folders(home: Path) -> Iterator[Path]:
    """One folder per tool: dot folders in the home, and each entry of the shared data folders."""
    containers = (".config", ".local/share", _APP_SUPPORT, ".t3/userdata/providers")
    shared = {".config", ".local"}

    def folders(parent: Path) -> list[Path]:
        try:
            return sorted(entry for entry in parent.iterdir() if entry.is_dir())
        except OSError:
            return []

    yield from (entry for entry in folders(home) if entry.name.startswith(".") and entry.name not in shared)
    for container in containers:
        yield from folders(home / container)


def _peek_lines(path: Path) -> bool:
    if path.name.endswith(".zst"):
        return True  # Compressed lines cannot be read cheaply; assume the worse case.
    with path.open("rb") as handle:
        return _SESSION_TEXT.search(handle.read(PEEK_BYTES)) is not None


def _peek_store(path: Path, scratch: Path) -> bool:
    """Whether a table that looks like conversations has a row."""
    with reading(path, scratch, max_copy_bytes=MAX_STORE_COPY_BYTES) as connection:
        tables = table_names(connection)
        talk = [name for name in tables if _TALK_TABLE.search(name)]
        if any(_GROUP_TABLE.search(name) for name in tables):
            talk += [name for name in tables if _MESSAGE_TABLE.search(name)]
        # Many editors create these tables and never use them.
        return any(has_row(connection, name) for name in talk)


def _names_sessions(folder: str) -> bool:
    return _SESSION_FOLDER.search(folder) is not None


def _belongs_to_tool(folder: os.DirEntry[str]) -> bool:
    """A link into a code checkout is not this tool's data; a linked session folder is."""
    if is_pruned(folder.name):
        return False
    return not folder.is_symlink() or folder.name == "projects" or _names_sessions(folder.name)


def _fingerprint(path: Path) -> list[int]:
    """Changes with the bytes and with the permissions. A store's log is part of the store."""
    marks = []
    for part in (path, Path(f"{path}-wal")):
        try:
            info = part.stat()
        except FileNotFoundError:
            if part == path:
                raise
        else:
            marks += [info.st_ctime_ns, info.st_size]
    return marks


@dataclass
class _Memory:
    """What one night leaves for the next, by path. Losing it costs a repeated search, nothing else."""

    looked: dict[str, list[Any]] = field(default_factory=dict)  # path: [fingerprint, holds sessions]
    broken: dict[str, list[Any]] = field(default_factory=dict)  # path: [fingerprint, reason]
    unarchived: dict[str, float] = field(default_factory=dict)  # store: since when no archive has it
    unfinished: dict[str, int] = field(default_factory=dict)  # tool: nights in a row not searched to the end
    uncovered: dict[str, int] = field(default_factory=dict)  # tool: files, as last known

    @classmethod
    def load(cls, path: Path | None) -> _Memory:
        try:
            stored = json.loads(path.read_text(encoding="utf-8")) if path else {}
            return cls(**{name: dict(stored.get(name, {})) for name in cls.__dataclass_fields__})
        except (OSError, ValueError, AttributeError, TypeError):
            return cls()

    def save(self, path: Path | None) -> None:
        if path is not None:
            write(path, vars(self))


@dataclass(frozen=True)
class _Unread:
    """A file whose name does not tell whether it holds sessions."""

    path: str
    tool: str
    changed: float


class _Search:
    """Every tool folder: recent session-like files the table does not match."""

    def __init__(
        self,
        home: Path,
        covered: set[str],
        exceptions: Sequence[CoverageException],
        since: float,
        memory: _Memory,
        scratch: Path,
    ):
        self.home, self.covered, self.since, self.memory, self.scratch = home, covered, since, memory, scratch
        self.home_prefix = len(str(home)) + 1
        self.excepted = re.compile("|".join(fnmatch.translate(item.pattern) for item in exceptions) or r"(?!)").match
        self.visited: set[str] = set()
        self.to_read: list[_Unread] = []
        self.uncovered: Counter[str] = Counter()  # files nothing backs up
        self.unchecked: Counter[str] = Counter()  # files and session folders that cannot be read
        self.unread: Counter[str] = Counter()  # files a later night has to look into
        self.private: Counter[str] = Counter()  # left out because of their name
        self.partial: set[str] = set()  # tools not searched to the end
        self.cut_off: set[str] = set()  # of these, the ones that ran out of time

    def run(self, deadline: float) -> None:
        providers = self.home / ".t3/userdata/providers"

        def order(folder: Path) -> tuple[bool, bool]:
            # The provider folders come first so that each is named on its own, not as part of ".t3".
            # Then the tools the last night did not finish.
            return folder.parent != providers, folder.name not in self.memory.unfinished

        for tool in sorted(_tool_folders(self.home), key=order):
            if self.excepted(tool.relative_to(self.home).as_posix()):
                continue
            self._walk(tool, f"t3 provider {tool.name}" if tool.parent == providers else tool.name, deadline)
        self._look_into_files(deadline)

    def _walk(self, tool: Path, name: str, deadline: float) -> None:
        stack = [(str(tool), 0, _names_sessions(tool.name))]
        while stack:
            if time.monotonic() > deadline:
                self.partial.add(name)
                self.cut_off.add(name)
                return
            folder, depth, in_sessions = stack.pop()
            real = os.path.realpath(folder)
            if real in self.visited:
                continue
            self.visited.add(real)
            try:
                entries = [e for e in os.scandir(folder) if not self.excepted(e.path[self.home_prefix :])]
            except FileNotFoundError:
                continue
            except OSError:
                self.partial.add(name)
                self.unchecked[name] += in_sessions
                continue
            for entry in entries:
                try:
                    if entry.is_dir():
                        if not _belongs_to_tool(entry):
                            continue
                        if depth < MAX_DEPTH:
                            stack.append((entry.path, depth + 1, in_sessions or _names_sessions(entry.name)))
                        else:
                            self.partial.add(name)
                    else:
                        self._file(entry, os.path.join(real, entry.name), name, in_sessions)
                except OSError:
                    continue  # Gone since the listing.

    def _file(self, entry: os.DirEntry[str], path: str, tool: str, in_sessions: bool) -> None:
        name = entry.name.lower()
        if not name.endswith((*_LINE_SUFFIXES, *_STORE_SUFFIXES, *_NAMED_ONLY_SUFFIXES)) or path in self.covered:
            return
        if entry.is_symlink():
            path = os.path.realpath(entry.path)
        changed = entry.stat().st_mtime
        if name.endswith(_STORE_SUFFIXES) and os.path.exists(f"{path}-wal"):
            changed = max(changed, os.stat(f"{path}-wal").st_mtime)
        if path in self.covered or changed < self.since:
            return
        by_name = not name.endswith(_NAMED_ONLY_SUFFIXES)
        if is_private(Path(path)):
            self.private[tool] += in_sessions or by_name
        elif in_sessions:
            self.uncovered[tool] += 1
        elif by_name:
            self.to_read.append(_Unread(path, tool, changed))

    def _look_into_files(self, deadline: float) -> None:
        """Files never looked into first, newest first; so each night gets further than the last."""
        opened: Counter[str] = Counter()
        looked: dict[str, list[Any]] = {}
        for item in sorted(self.to_read, key=lambda item: (item.path in self.memory.looked, -item.changed)):
            path = Path(item.path)
            try:
                mark = _fingerprint(path)
                known = self.memory.looked.get(item.path)
                if known is None or known[0] != mark:
                    if opened[item.tool] >= MAX_PEEKS_PER_TOOL or time.monotonic() > deadline:
                        self.unread[item.tool] += 1
                        if known is not None:  # What it held yesterday still counts.
                            looked[item.path] = known
                            self.uncovered[item.tool] += known[1]
                        continue
                    opened[item.tool] += 1
                    store = path.name.lower().endswith(_STORE_SUFFIXES)
                    known = [mark, _peek_store(path, self.scratch) if store else _peek_lines(path)]
            except FileNotFoundError:
                continue
            except LeftOut as exc:
                (self.unchecked if str(exc) in _UNCHECKED else self.unread)[item.tool] += 1
                continue
            except OSError:
                self.unchecked[item.tool] += 1
                continue
            looked[item.path] = known
            self.uncovered[item.tool] += known[1]
        self.memory.looked = looked

    def result(self) -> dict[str, dict[str, int]]:
        """Counts per tool. A search that did not see everything keeps the gap an earlier one found."""
        memory = self.memory
        for tool in {*self.partial, *self.unread, *self.unchecked}:
            self.uncovered[tool] = max(self.uncovered[tool], memory.uncovered.get(tool, 0))
        memory.uncovered = dict(+self.uncovered)
        memory.unfinished = {tool: memory.unfinished.get(tool, 0) + 1 for tool in self.cut_off}
        return {
            "uncovered": memory.uncovered,
            "unchecked": dict(+self.unchecked),
            "unread": dict(+self.unread),
        }


class _Listed:
    """The files the shared table matches, as units: a raw store and its sidecars are one."""

    def __init__(self, sources: Sequence[SourceFile], state: Mapping[str, Any], memory: _Memory, now: float):
        self.memory, self.now = memory, now
        self.receipts = state.get("drive_archives") or {}
        self.drive = state.get("drive_listing") or {}
        files = state.get("files") or {}
        # Two paths to one file (a linked account) share one archive entry, so this goes by the real file.
        self.entries = {
            source.resolved: files[source.path.as_posix()]
            for source in sources
            if isinstance(files.get(source.path.as_posix()), dict)
        }
        grouped: dict[tuple[int, str], list[SourceFile]] = {}
        for source in sources:
            grouped.setdefault((source.root_index, sqlite_main(source.path.as_posix())), []).append(source)
        self.units = list(grouped.values())

    def _held(self, source: SourceFile) -> dict[str, Any] | None:
        """The entry of an archive that Drive has with the right checksum, of this file or an older one."""
        entry = self.entries.get(source.resolved)
        return entry if entry is not None and archive_holds(entry, self.receipts, self.drive) else None

    def in_backup(self, unit: Sequence[SourceFile]) -> bool:
        """SQLite rebuilds a ``-shm``, so that one does not have to match."""
        for source in unit:
            entry = self._held(source)
            if (entry is None or (entry.get("mtime"), entry.get("size")) != (source.mtime, source.size)) and (
                len(unit) == 1 or not source.path.name.endswith("-shm")
            ):
                return False
        return True

    def counts(self) -> dict[str, dict[str, int]]:
        tools: dict[str, dict[str, int]] = {name: {"on_disk": 0, "in_backup": 0} for name in ALWAYS_REPORTED}
        for unit in self.units:
            row = tools.setdefault(unit[0].tool, {"on_disk": 0, "in_backup": 0})
            row["on_disk"] += 1
            row["in_backup"] += self.in_backup(unit)
        return tools

    def stale(self) -> list[str]:
        """Tools whose newest finished session is in no archive."""
        newest: dict[str, tuple[float, list[SourceFile]]] = {}
        for unit in self.units:
            changed = max(source.mtime for source in unit)
            if self.now - changed > SETTLED_SECONDS and changed > newest.get(unit[0].tool, (0.0,))[0]:
                newest[unit[0].tool] = changed, unit
        return sorted(tool for tool, (_, unit) in newest.items() if not self.in_backup(unit))

    def unchecked(self, left_out: Mapping[str, str]) -> dict[str, int]:
        """Listed files nobody could read or open: tonight, or before and unchanged since."""
        broken: dict[str, list[Any]] = {}
        counts: Counter[str] = Counter()
        for unit in self.units:
            if self.in_backup(unit):
                continue
            for source in unit:
                path = source.path.as_posix()
                try:
                    mark = _fingerprint(source.resolved)
                    known = self.memory.broken.get(path)
                    reason = left_out.get(path) or (known[1] if known and known[0] == mark else None)
                    if reason not in _UNCHECKED:
                        with source.resolved.open("rb") as handle:
                            head = handle.read(16)
                        reason = DAMAGED if source.store and head and head != b"SQLite format 3\0" else None
                except FileNotFoundError:
                    continue
                except OSError:
                    mark, reason = [], UNREADABLE
                if reason:
                    broken[path] = [mark, reason]
                    counts[source.tool] += 1
                    break
        self.memory.broken = broken
        return dict(counts)

    def overdue_stores(self) -> dict[str, int]:
        """Stores in use, or archived before, that no archive has had for three nights.

        A finished store that never had one is one of the old files still waiting; those have their own line.
        """
        unarchived: dict[str, float] = {}
        counts: Counter[str] = Counter()
        for unit in self.units:
            path = sqlite_main(unit[0].path.as_posix())
            if not path.endswith(SQLITE_SUFFIXES) or self.in_backup(unit):
                continue
            held = self._held(unit[0])
            if held is None and self.now - max(source.mtime for source in unit) > SETTLED_SECONDS:
                continue
            since = max(self.memory.unarchived.get(path, self.now), (held or {}).get("archived_at", 0))
            unarchived[path] = since
            counts[unit[0].tool] += self.now - since >= THREE_NIGHTS_SECONDS
        self.memory.unarchived = unarchived
        return dict(+counts)

    def login_tables(self) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for unit in self.units:
            counts[unit[0].tool] += (self.entries.get(unit[0].resolved) or {}).get("login_tables", 0)
        return dict(+counts)

    def left_for_later(self, left_out: Mapping[str, str]) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for unit in self.units:
            reason = next((left_out[s.path.as_posix()] for s in unit if s.path.as_posix() in left_out), None)
            if reason and reason not in _UNCHECKED and not self.in_backup(unit):
                row = counts.setdefault(reason, {})
                row[unit[0].tool] = row.get(unit[0].tool, 0) + 1
        return counts


def measure(
    state: Mapping[str, Any],
    *,
    left_out: Mapping[str, str] | None = None,
    memory_path: Path | None = None,
    scratch: Path | None = None,
    home: Path | None = None,
    roots: Sequence[BackupSourceRoot] | None = None,
    exceptions: Sequence[CoverageException] = EXCEPTIONS,
    pending: Sequence[PendingDecision] = PENDING,
    now: float | None = None,
    max_seconds: float = MAX_SCAN_SECONDS,
) -> dict[str, Any]:
    """Measure this Mac against the shared table and the backup job's own record of what it archived.

    ``left_out`` is what tonight's run could not take, by path, with the reason. ``scratch`` is where a
    store in use may be copied to be read.
    """
    home = Path.home() if home is None else home
    now = time.time() if now is None else now
    left_out = left_out or {}
    started = time.monotonic()
    memory = _Memory.load(memory_path)
    skipped = Skipped()
    sources = list(iter_source_files(source_roots(home) if roots is None else roots, skipped))
    listed = _Listed(sources, state, memory, now)

    excepted = [
        *exceptions,
        *(CoverageException(item.pattern + end, item.reason) for item in pending for end in ("", *SQLITE_SIDECARS)),
    ]
    covered = {str(source.resolved) for source in sources} | skipped.paths
    with tempfile.TemporaryDirectory(prefix=".coverage-", dir=scratch) as folder:
        search = _Search(home, covered, excepted, now - RECENT_SECONDS, memory, Path(folder))
        search.run(started + max_seconds)
    found = search.result()
    document = {
        "schema_version": SCHEMA_VERSION,
        "measured_at": datetime.fromtimestamp(now, UTC).isoformat(),
        "duration_ms": int((time.monotonic() - started) * 1000),
        "tools": listed.counts(),
        "second_claude_account_is_link": second_account_link(home),
        "uncovered": found["uncovered"],
        "stale": listed.stale(),
        "unchecked": dict(Counter(found["unchecked"]) + Counter(listed.unchecked(left_out))),
        "overdue_stores": listed.overdue_stores(),
        "decision_pending": {item.name: item.reason for item in pending if any(home.glob(item.pattern))},
        "incomplete": sorted(search.partial),
        "nights_unfinished": dict(memory.unfinished),
        "unread": found["unread"],
        "left_for_later": listed.left_for_later(left_out),
        "left_out_by_name": dict(+(skipped.login_names + search.private)),
        "login_tables_left_out": listed.login_tables(),
        "links_outside_home": dict(skipped.links_outside),
    }
    memory.save(memory_path)
    return document


def announce_first_measurement() -> None:
    """Before the first measurement ever: say that one is on its way, so its absence is never normal."""
    path = coverage_path()
    try:
        if not path.exists():
            write(path, {"schema_version": SCHEMA_VERSION, "first_started_at": datetime.now(UTC).isoformat()})
    except OSError:
        pass  # The measurement itself reports a file that cannot be written.


def is_due(log_path: Path) -> bool:
    """Whether a nightly run that measures coverage is in the backup log."""
    try:
        return DUE_FIELD in log_path.expanduser().read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False  # A missing or unreadable log is an issue of its own.


def not_measured(error: Exception) -> dict[str, Any]:
    """Written instead of a measurement that failed, so the health row says so. The error's type only."""
    return {
        "schema_version": SCHEMA_VERSION,
        "measured_at": datetime.now(UTC).isoformat(),
        "error": type(error).__name__,
    }


def read(path: Path) -> dict[str, Any] | None:
    """The last measurement; None before the first one. An unreadable file is a failed measurement."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        return not_measured(exc)
    if not isinstance(document, dict) or document.get("schema_version") != SCHEMA_VERSION:
        return not_measured(ValueError())
    return document


def backlog_progress(
    previous: Mapping[str, Any] | None,
    *,
    waiting: int,
    parts: int,
    problem: str | None,
    unsent: Sequence[float] = (),
) -> dict[str, Any]:
    """Old files still waiting for their first archive, and how many runs in a row moved none of them.

    ``unsent`` has the time each finished archive was made that Drive has not confirmed.
    """
    last = (previous or {}).get("backlog")
    idle = last.get("runs_without_progress", 0) if isinstance(last, dict) else 0
    return {
        "files_waiting": waiting,
        "runs_without_progress": 0 if parts or not waiting else idle + 1,
        "problem": problem if waiting or unsent else None,
        "archives_not_sent": len(unsent),
        "oldest_not_sent_at": datetime.fromtimestamp(min(unsent), UTC).isoformat() if unsent else None,
    }


def is_measurement(document: Mapping[str, Any] | None) -> bool:
    """False before the first measurement has finished: nobody knows yet."""
    return document is not None and "first_started_at" not in document


def _per_tool(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{tool} {counts[tool]}" for tool in sorted(counts))


def judge(document: Mapping[str, Any] | None, *, now: datetime, due: bool = False) -> tuple[list[str], list[str]]:
    """(what turns the health row red, what the row only has to say) for the last measurement.

    ``due``: a nightly run that measures coverage has been logged, so a measurement has to exist.
    """
    if document is None:
        return (["session coverage was never measured, though the transcript backup ran"], []) if due else ([], [])
    red: list[str] = []
    notes: list[str] = []

    def age(stamp: str) -> float:
        return (now - datetime.fromisoformat(stamp)).total_seconds()

    try:
        if document.get("error"):
            return [f"session coverage could not be measured ({document['error']})"], []
        if not is_measurement(document):
            if age(document["first_started_at"]) > FIRST_MEASUREMENT_SECONDS:
                return ["the first session coverage measurement never finished"], []
            return [], ["the first session coverage measurement is running"]
        backlog = document["backlog"]
        if document["uncovered"]:
            red.append(f"not in the backup: {_per_tool(document['uncovered'])}")
        if document["unchecked"]:
            red.append(f"could not be checked: {_per_tool(document['unchecked'])}")
        if document["stale"]:
            red.append("finished sessions in no archive: " + ", ".join(document["stale"]))
        if document["overdue_stores"]:
            red.append(f"stores in no archive for three nights: {_per_tool(document['overdue_stores'])}")
        if (hours := age(document["measured_at"]) / 3600) > MAX_AGE_HOURS:
            red.append(f"session coverage was last measured {hours:.0f} hours ago")
        if backlog["files_waiting"]:
            waiting = f"{backlog['files_waiting']} older files wait for their first archive"
            if backlog["problem"]:
                waiting += f" ({backlog['problem']})"
            stuck = backlog["runs_without_progress"] >= STUCK_RUNS
            (red if stuck else notes).append(waiting)
        if backlog["archives_not_sent"]:
            old = age(backlog["oldest_not_sent_at"]) >= THREE_NIGHTS_SECONDS
            (red if old else notes).append(f"finished archives not sent yet: {backlog['archives_not_sent']}")
        for name, reason in sorted(document["decision_pending"].items()):
            notes.append(f"not covered, decision pending: {name} ({reason})")
        unfinished = {tool for tool, nights in document["nights_unfinished"].items() if nights >= STUCK_RUNS}
        if unfinished:
            red.append("not searched to the end for three nights: " + ", ".join(sorted(unfinished)))
        if incomplete := sorted(set(document["incomplete"]) - unfinished):
            notes.append("could not be searched to the end: " + ", ".join(incomplete))
        if document["unread"]:
            notes.append(f"files the next nights still have to look into: {_per_tool(document['unread'])}")
        for reason, tools in sorted(document["left_for_later"].items()):
            notes.append(f"left out tonight, {reason}: {_per_tool(tools)}")
    except (KeyError, TypeError, ValueError, AttributeError):
        return ["the session coverage file is damaged"], []
    return red, notes


def coverage_lines(document: Mapping[str, Any] | None) -> list[str]:
    """The per-tool counts for people: tool names, integers, yes or no."""
    if not is_measurement(document):
        return ["sessions: not measured yet; the next transcript backup measures them"]
    if not isinstance(document.get("tools"), dict):
        return []  # judge() has already said what is wrong with it.
    lines = [
        f"sessions: {tool}: {row['on_disk']} on disk, {row['in_backup']} in the backup"
        for tool, row in sorted(document["tools"].items())
    ]
    for key, text in (
        ("left_out_by_name", "files left out because their name says logins or settings"),
        ("login_tables_left_out", "login tables left out of the archived stores"),
        ("links_outside_home", "links out of the home folder, not followed"),
    ):
        if document.get(key):
            lines.append(f"sessions: {text}: {_per_tool(document[key])}")
    return [*lines, f"sessions: second Claude account is a link: {document.get('second_claude_account_is_link')}"]


def write(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.touch(mode=0o600)
        temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
