"""What the transcript backup covers on this Mac, and which agent tool it does not know about.

The installed backup job measures this once a day, after its run, and writes one small JSON file; the
health sweep only reads that file. The measurement walks the folders where agent tools keep their
data, finds files that look like sessions, subtracts every file the shared source table
(``backup_sources``) matches and every written exception, and names what is left by tool folder.

That file holds tool names, integers, fixed sentences and the names of emptied login tables. Never a
session's file name or a path. What the next night has to remember by path (``MEMORY_FILE``) stays in a
second file that nothing else reads.

What could not be read, searched or measured is never counted as fine: it is named, and it never clears
a gap that is already known.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .backup_daily import BackupTimeoutError
from .backup_sources import (
    CLAUDE_MAIN,
    CLAUDE_SECOND,
    CODEX_ARCHIVED,
    CODEX_COMPRESSED,
    CODEX_PLAIN,
    SETTLED_SECONDS,
    SQLITE_SIDECARS,
    BackupSourceRoot,
    Skipped,
    SourceFile,
    archive_holds,
    is_private,
    is_pruned,
    is_resting,
    iter_source_files,
    may_hold,
    names_sessions,
    second_account_link,
    source_identity,
    source_roots,
    sqlite_main,
    uploaded_at,
)
from .paths import mkdir_runtime_directory
from .session_stores import (
    DAMAGED,
    LOGIN,
    NEW_SHAPE,
    SIGNINS,
    TOO_LARGE,
    UNREADABLE,
    UNREADABLE_CHATS,
    LeftOut,
    has_row,
    live_digest,
    reading,
    table_names,
)

SCHEMA_VERSION = 1
COVERAGE_FILE = "session-coverage.json"
MEMORY_FILE = "session-coverage-memory.json"
# Identifies nightly rows from versions that measure coverage. Exit 124 never reaches publication.
DUE_FIELD = "session_coverage_schema"
GAP_CODE = "session_coverage_gap"
# A tool nobody used for a month is not losing sessions tonight.
RECENT_SECONDS = 30 * 24 * 60 * 60
MAX_SCAN_SECONDS = 120.0
# Last resort for pathological trees. The deadline and visited real paths bound normal walks.
MAX_DEPTH = 256
PEEK_BYTES = 64 * 1024
# Files opened per tool and night. What a night does not reach, the next one does.
MAX_PEEKS_PER_TOOL = 500
# SQLite only sees private copies, up to this size.
MAX_STORE_COPY_BYTES = 2 * 1024**3
# The transcript check's own red limit: two missed nights.
MAX_AGE_HOURS = 54
# Half of them go to the files that have waited longest, so new files never keep an old one from its turn.
WAITING_SHARE = 0.5
# Runs in a row that upload none of the waiting old files before that is a fault.
STUCK_RUNS = 3
# The same three nights for one store, one archive or one search, whatever the exact hour of each run.
DAY_SECONDS = 24 * 60 * 60
NIGHT_TOLERANCE_SECONDS = 6 * 60 * 60
THREE_NIGHTS_SECONDS = 2 * DAY_SECONDS - NIGHT_TOLERANCE_SECONDS
# What Drive held may be counted from a listing this old, and no older: three nights, and the hours between.
OLDEST_LISTING_SECONDS = 3 * 24 * 60 * 60 + 6 * 60 * 60
# The job may run two hours; a first measurement still "running" after this never finished.
FIRST_MEASUREMENT_SECONDS = 4 * 60 * 60
# Reasons that mean nobody knows what the file holds. The others mean "not tonight".
_UNCHECKED = frozenset({UNREADABLE, UNREADABLE_CHATS, DAMAGED, LOGIN, SIGNINS, NEW_SHAPE, TOO_LARGE})
# Printed even at zero, so an absent source reads as "0 files", never as a missing line.
ALWAYS_REPORTED = (CLAUDE_MAIN, CLAUDE_SECOND, CODEX_PLAIN, CODEX_COMPRESSED, CODEX_ARCHIVED)

_APP_SUPPORT = "Library/Application Support"


@dataclass(frozen=True)
class CoverageException:
    """A folder or file the search leaves out. It must say why."""

    pattern: str  # home-relative, matched against folders and files; see ``_pattern``
    reason: str

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError(f"a coverage exception needs a written reason: {self.pattern}")


def _name(part: str) -> str:
    wildcards = {"*": "[^/]*", "?": "[^/]"}
    pieces = re.split(r"(\*|\?|\[[\w-]+\])", part)
    return "".join(wildcards.get(piece) or (piece if piece[:1] == "[" else re.escape(piece)) for piece in pieces)


def _pattern(pattern: str) -> str:
    """The pattern as a regular expression. A wildcard stays inside one name, as in ``Path.glob``.

    ``**`` as a whole part is any number of folders, also none.
    """
    *folders, last = pattern.split("/")
    above = "".join("(?:[^/]+/)*" if part == "**" else f"{_name(part)}/" for part in folders)
    return rf"{above}{_name(last)}\Z"


# Names that tools generate are spelled out character by character, so a name a person chose is not left out.
_COMMIT = "[0-9a-f]" * 40
_STAMP = "[0-9]" * 8 + "T" + "[0-9]" * 6 + "Z"
_TOKENLAYER = ".config/tokenlayer"

EXCEPTIONS: tuple[CoverageException, ...] = (
    CoverageException(".brainlayer", "BrainLayer's own queue; it is drained into the database"),
    CoverageException(".local/share/brainlayer", "BrainLayer's own data; the database has its own daily backup"),
    CoverageException(".Trash", "files the user threw away"),
    CoverageException(".cache", "rebuilt by the tools that wrote it"),
    CoverageException(".claude*/sessions/*.json", "list of open windows; the transcripts are in projects"),
    CoverageException(".claude*/projects/**/*.json", "labels beside the covered transcripts"),
    CoverageException(
        f"{_APP_SUPPORT}/Claude/**/*.json", "labels and settings beside the covered transcripts; some hold login data"
    ),
    CoverageException(".t3/fixture-scratch/*", "T3 test fixtures with invented sessions"),
    CoverageException(".vlv/voicelayer-run-tests.?*/*", "temporary homes made by VoiceLayer's test runner"),
    CoverageException(".t3/userdata/device/agent-device/sessions", "simulator requests, no conversations"),
    CoverageException(".agent-device/metro-sessions", "Metro simulator connection details, no conversations"),
    CoverageException(
        f"{_APP_SUPPORT}/Cursor/dune-reliability", "Cursor's crash and restart records, no conversations"
    ),
    CoverageException(".t3/userdata/logs", "T3's event log; the same messages are in its database"),
    CoverageException(f".t3/source/{_COMMIT}", "a copy of T3's own source code, with its test recordings"),
    CoverageException(f"{_TOKENLAYER}/app/{_COMMIT}/tests", "test data in a tokenlayer source checkout"),
    CoverageException(f"{_TOKENLAYER}/ratchet-live/tests/fixtures", "tokenlayer's recorded test inputs"),
    CoverageException(
        f"{_TOKENLAYER}/backups/after-merge-{_STAMP}/ratchet-live", "saved copies of tokenlayer code and test data"
    ),
    CoverageException(
        f"{_APP_SUPPORT}/Codex/artifact-sessions/runtime-generations/generation-??????/runtime/node_modules",
        "installed packages of the Codex app's runtime",
    ),
    CoverageException(".codex/.tmp/marketplaces", "checked-out copies of plugin repositories"),
    CoverageException(
        ".local/share/skill-creator-evals", "test runs with invented memories; the results are in that repository"
    ),
    CoverageException(
        f"{_APP_SUPPORT}/Grok Bot/dune-reliability", "the app's own crash and restart records, no conversations"
    ),
    CoverageException(f"{_APP_SUPPORT}/FaceTime", "Apple's calling app stores calls between people"),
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
    pattern: str  # home-relative, a store or a whole folder
    reason: str


PENDING: tuple[PendingDecision, ...] = (
    PendingDecision(
        "t3 database of the first version",
        ".t3/userdata/state.sqlite",
        "it also holds login sessions; T3 copied it into its present database, which has a row of its own",
    ),
    PendingDecision(
        "t3 development database",
        ".t3/dev/*.sqlite",
        "development copies are outside the production chat backup",
    ),
    PendingDecision(
        "cursor conversation search",
        f"{_APP_SUPPORT}/Cursor/User/globalStorage/conversation-search.db",
        "the chat index is separate from the saved conversations",
    ),
    PendingDecision(
        "cursor cloud chats",
        f"{_APP_SUPPORT}/Cursor/molten",
        "Cursor's local copy of chats with its cloud agents",
    ),
    PendingDecision(
        "codex thread history",
        ".codex/thread_history_*.sqlite",
        "holds session content that Codex seems to build from its session files, which is not tested yet",
    ),
)

_LINE_SUFFIXES = (".jsonl", ".jsonl.zst", ".ndjson")
_STORE_SUFFIXES = (".db", ".sqlite", ".sqlite3", ".vscdb")
_NAMED_ONLY_SUFFIXES = (".json", ".pb")
_SESSION_TEXT = re.compile(rb'"(role|messages|prompt|transcript|conversation(_?id)?)"\s*:', re.IGNORECASE)
_TALK_TABLE = re.compile(r"conversation|transcript|chat|cursordiskkv", re.IGNORECASE)
_MESSAGE_TABLE = re.compile(r"messages?$", re.IGNORECASE)
_CHAT_NAME = re.compile(r"chat|message|conversation|transcript", re.IGNORECASE)
_GROUP_TABLE = re.compile(r"(sessions?|threads?)$", re.IGNORECASE)


def coverage_path() -> Path:
    """Beside the backup job's own state file."""
    state = os.environ.get("BRAINLAYER_JSONL_BACKUP_STATE_PATH", "~/.local/share/brainlayer/jsonl-backup-state.json")
    return Path(state).expanduser().with_name(COVERAGE_FILE)


def _tool_folders(home: Path, partial: set[str]) -> Iterator[Path]:
    """One folder per tool: dot folders in the home, and each entry of the shared data folders."""
    containers = (".config", ".local/share", _APP_SUPPORT, ".t3/userdata/providers")
    shared = {".config", ".local"}

    def folders(parent: Path) -> list[Path]:
        found = []
        name = "home" if parent == home else parent.relative_to(home).as_posix()
        try:
            with os.scandir(parent) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir():
                            found.append(Path(entry.path))
                    except FileNotFoundError:
                        continue
                    except OSError:
                        partial.add(name)
        except (FileNotFoundError, NotADirectoryError):
            pass
        except OSError:
            partial.add(name)
        return sorted(found)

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


def _plain_sqlite(path: Path) -> bool:
    with path.open("rb") as handle:
        head = handle.read(16)
    return not head or head == b"SQLite format 3\0"


def _belongs_to_tool(folder: os.DirEntry[str], relative: str) -> bool:
    """A link into a code checkout is not this tool's data; a linked session folder is."""
    if is_pruned(relative.split(os.sep)):
        return False
    return not folder.is_symlink() or folder.name == "projects" or names_sessions(folder.name)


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
    """Without a previous measurement we cannot prove that a gap is new."""

    # path: [fingerprint, holds sessions]; None instead of yes or no for a database that is not plain SQLite
    looked: dict[str, list[Any]] = field(default_factory=dict)
    waiting: dict[str, float] = field(default_factory=dict)  # path not looked into yet: since when
    broken: dict[str, list[Any]] = field(default_factory=dict)  # path: [fingerprint, reason]
    unarchived: dict[str, float] = field(default_factory=dict)  # listed file: since when no archive has it
    unfinished: dict[str, int] = field(default_factory=dict)  # tool: nights in a row not searched to the end
    unfinished_since: dict[str, float] = field(default_factory=dict)  # tool: first incomplete search
    gaps: dict[str, list[str]] = field(default_factory=dict)  # file nothing backs up: [tool, path in its folder]
    gap_since: dict[str, float] = field(default_factory=dict)
    tool_since: dict[str, float] = field(default_factory=dict)
    last_scan: float | None = None

    @classmethod
    def load(cls, path: Path | None) -> _Memory:
        try:
            stored = json.loads(path.read_text(encoding="utf-8")) if path else {}
            last = stored.pop("last_scan", None)
            if not isinstance(stored.get("gaps"), dict):
                last = None
            memory = cls(last_scan=last, **{k: dict(v) for k, v in stored.items() if k in cls.__dataclass_fields__})
            if any(
                not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(s, str) for s in pair)
                for pair in memory.gaps.values()
            ):
                return cls()
            return memory
        except (OSError, ValueError, AttributeError, TypeError):
            return cls()

    def save(self, path: Path | None) -> None:
        if path is not None:
            write(path, vars(self))

    def new_gaps(self, gaps: dict[str, list[str]], now: float, incomplete: set[str]) -> dict[str, int]:
        """A continuing tool keeps its earliest sight even when every filename changes."""
        last = self.last_scan
        night = DAY_SECONDS - NIGHT_TOLERANCE_SECONDS
        old = now - night
        trusted = type(last) in (int, float) and 0 <= last <= now and self.gap_since.keys() == self.gaps.keys()

        def previous(stamp: Any) -> float:
            return stamp if trusted and type(stamp) in (int, float) and 0 <= stamp <= last else old

        # Include yesterday's paths before retiring them. A missing clock makes the whole tool old.
        tools = {tool: previous(stamp) for tool, stamp in self.tool_since.items()}
        for path, (tool, _) in self.gaps.items():
            tools[tool] = min(tools.get(tool, old), previous(self.gap_since.get(path)))
        paths = {}
        counts: Counter[str] = Counter()
        for path, (tool, _) in gaps.items():
            since = previous(self.gap_since.get(path)) if path in self.gaps or not trusted else now
            paths[path] = since
            tools[tool] = min(tools.get(tool, now), since)
            counts[tool] += 1
        self.last_scan, self.gaps, self.gap_since = now, gaps, paths
        # A rotation during an unfinished search is not evidence that the tool is clear.
        self.tool_since = {tool: stamp for tool, stamp in tools.items() if tool in counts or tool in incomplete}
        return {tool: n for tool, n in counts.items() if now - tools[tool] < night}


@dataclass(frozen=True)
class _Unread:
    """A file whose name does not tell whether it holds sessions."""

    path: str
    tool: str
    changed: float
    seen_as: str  # the path below the tool's folder; ``path`` has the links resolved


class _Search:
    """Every tool folder: recent session-like files the table does not match."""

    def __init__(
        self,
        home: Path,
        covered: set[str],
        exceptions: Sequence[CoverageException],
        now: float,
        memory: _Memory,
        scratch: Path,
        roots: Sequence[BackupSourceRoot] = (),
    ):
        self.home, self.covered, self.now, self.memory, self.scratch = home, covered, now, memory, scratch
        self.since, self.roots = now - RECENT_SECONDS, roots
        self.home_prefix = len(str(home)) + 1
        self.excepted = re.compile("|".join(_pattern(item.pattern) for item in exceptions) or r"(?!)").match
        self.visited: set[str] = set()
        self.to_read: list[_Unread] = []
        self.gaps: dict[str, list[str]] = {}  # files nothing backs up
        self.unchecked: Counter[str] = Counter()  # files and session folders that cannot be read
        self.not_sqlite: Counter[str] = Counter()  # databases in a format of their own
        self.unread: Counter[str] = Counter()  # files a later night has to look into
        self.private: Counter[str] = Counter()  # left out because of their name
        self.hidden: set[str] = set()  # denied folders with no evidence of sessions
        self.partial: set[str] = set()  # tools not searched to the end

    def run(self, deadline: float) -> None:
        providers = self.home / ".t3/userdata/providers"

        def order(folder: Path) -> tuple[bool, bool]:
            # The provider folders come first so that each is named on its own, not as part of ".t3".
            # Then the tools the last night did not finish.
            return folder.parent != providers, folder.name not in self.memory.unfinished

        for tool in sorted(_tool_folders(self.home, self.partial), key=order):
            if self.excepted(tool.relative_to(self.home).as_posix()):
                continue
            self._walk(tool, f"t3 provider {tool.name}" if tool.parent == providers else tool.name, deadline)
        self._recheck_sources(deadline)
        self._look_into_files(deadline)

    def _recheck_sources(self, deadline: float) -> None:
        """A session may have started between the table listing and the walk."""
        if not (self.gaps or self.to_read) or time.monotonic() >= deadline:
            return
        candidates = set(self.gaps)
        candidates.update(item.path for item in self.to_read)
        matched = set()
        skipped = Skipped()
        try:
            for source in iter_source_files(self.roots, skipped):
                if time.monotonic() >= deadline:
                    return
                path = str(source.resolved)
                if path in candidates:
                    matched.add(path)
        except BackupTimeoutError:
            raise  # The backup job's own hard stop.
        except OSError:
            return
        # Never use a partial listing, even if its last glob yielded no files.
        if skipped.unreadable_roots or time.monotonic() >= deadline:
            return
        matched.update(candidates.intersection(skipped.paths))
        self.covered.update(matched)  # Also retire matching gaps remembered from earlier nights.
        for path in matched:
            self.gaps.pop(path, None)
        self.to_read = [item for item in self.to_read if item.path not in matched]

    def _walk(self, tool: Path, name: str, deadline: float) -> None:
        stack = [(str(tool), 0, names_sessions(tool.name))]
        while stack:
            if time.monotonic() > deadline:
                self.partial.add(name)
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
            except OSError as exc:
                if exc.errno == errno.ENAMETOOLONG:
                    self.partial.add(name)
                else:
                    self._hidden(Path(folder), name, in_sessions)
                continue
            for entry in entries:
                try:
                    if entry.is_dir():
                        if not _belongs_to_tool(entry, entry.path[self.home_prefix :]):
                            continue
                        if depth < MAX_DEPTH:
                            stack.append((entry.path, depth + 1, in_sessions or names_sessions(entry.name)))
                        else:
                            self.partial.add(name)
                    else:
                        self._file(entry, os.path.join(real, entry.name), name, in_sessions)
                except PermissionError:  # A folder that shows its names and nothing more.
                    self._hidden(Path(folder), name, in_sessions)
                    break
                except OSError as exc:
                    if exc.errno == errno.ENAMETOOLONG:
                        self.partial.add(name)
                    # Otherwise assume the entry vanished since the listing.

    def _hidden(self, folder: Path, name: str, in_sessions: bool) -> None:
        """A folder that cannot be listed: red when a listed row or its own name says it can hold sessions."""
        row = next((root for root in self.roots if may_hold(root, folder)), None)
        if row is None and not in_sessions:
            self.hidden.add(name)
            return
        self.partial.add(name)
        if row is not None and folder not in row.path.parents:
            name = row.label(folder / "file")
        self.unchecked[name] += 1

    def _file(self, entry: os.DirEntry[str], path: str, tool: str, in_sessions: bool) -> None:
        name = entry.name.lower()
        if not name.endswith((*_LINE_SUFFIXES, *_STORE_SUFFIXES, *_NAMED_ONLY_SUFFIXES)) or path in self.covered:
            return
        if entry.is_symlink():
            path = os.path.realpath(entry.path)
        changed = entry.stat().st_mtime
        if name.endswith(_STORE_SUFFIXES) and os.path.exists(f"{path}-wal"):
            changed = max(changed, os.stat(f"{path}-wal").st_mtime)
        # A file that still waits to be looked into does not drop out because it grew old meanwhile.
        if path in self.covered or (changed < self.since and path not in self.memory.waiting):
            return
        by_name = not name.endswith(_NAMED_ONLY_SUFFIXES)
        if is_private(Path(path)):
            self.private[tool] += in_sessions or by_name
        elif in_sessions:
            self.gaps[path] = [tool, entry.path[self.home_prefix :]]
        elif by_name:
            self.to_read.append(_Unread(path, tool, changed, entry.path[self.home_prefix :]))

    def _in_turn(self) -> Iterator[tuple[_Unread, bool]]:
        """The files to look into, each with whether tonight has a turn for it.

        A tool's turns go first to the files that have waited longest, then to files never looked into,
        newest first. The long-waiting files of every tool come before all others, if time runs out.
        """
        waiting, looked = self.memory.waiting, self.memory.looked
        by_tool: dict[str, list[_Unread]] = {}
        for item in self.to_read:
            by_tool.setdefault(item.tool, []).append(item)
        later: list[tuple[_Unread, bool]] = []
        for items in by_tool.values():
            items.sort(key=lambda item: (waiting.get(item.path, self.now), item.changed))
            share = int(MAX_PEEKS_PER_TOOL * WAITING_SHARE)
            yield from ((item, True) for item in items[:share])
            rest = sorted(items[share:], key=lambda item: (item.path in looked, -item.changed))
            turns = MAX_PEEKS_PER_TOOL - share
            later += ((item, place < turns) for place, item in enumerate(rest))
        yield from later

    def _look_into_files(self, deadline: float) -> None:
        """What was looked into before and has not changed since needs no second look."""
        looked: dict[str, list[Any]] = {}
        waiting: dict[str, float] = {}
        marks: dict[str, list[int]] = {}
        changed = []
        for item in self.to_read:
            try:
                marks[item.path] = _fingerprint(Path(item.path))
            except FileNotFoundError:
                continue
            except OSError as exc:
                if exc.errno == errno.ENAMETOOLONG:
                    self.partial.add(item.tool)
                self.unchecked[item.tool] += 1
                continue
            known = self.memory.looked.get(item.path)
            if known is None or known[0] != marks[item.path]:
                changed.append(item)
            else:
                looked[item.path] = known
        settled, self.to_read = self.to_read, changed
        for item, has_turn in self._in_turn():
            path = Path(item.path)
            since = self.memory.waiting.get(item.path, self.now)
            if not has_turn or time.monotonic() > deadline:
                self.unread[item.tool] += 1
                waiting[item.path] = since
                if known := self.memory.looked.get(item.path):  # What it held yesterday still counts.
                    looked[item.path] = known
                continue
            try:
                if not path.name.lower().endswith(_STORE_SUFFIXES):
                    holds = _peek_lines(path)
                else:
                    holds = _peek_store(path, self.scratch) if _plain_sqlite(path) else None
            except FileNotFoundError:
                continue
            except (LeftOut, OSError) as exc:
                if isinstance(exc, OSError) and exc.errno == errno.ENAMETOOLONG:
                    self.partial.add(item.tool)
                later = isinstance(exc, LeftOut) and str(exc) not in _UNCHECKED
                (self.unread if later else self.unchecked)[item.tool] += 1
                waiting[item.path] = since
                continue
            looked[item.path] = [marks[item.path], holds]
        for item in settled:
            holds = looked.get(item.path, (None, False))[1]
            if holds:
                self.gaps[item.path] = [item.tool, item.seen_as]
            self.not_sqlite[item.tool] += holds is None
        self.memory.looked, self.memory.waiting = looked, waiting

    def _still_a_gap(self, path: str, seen_as: str) -> bool:
        """Whether a gap found on an earlier night and not tonight is still one."""
        looked = self.memory.looked.get(path)
        parts = seen_as.split(os.sep)
        above = [parts[:end] for end in range(1, len(parts) + 1)]
        if (
            path in self.covered
            or (looked is not None and looked[1] is False)
            or is_private(Path(path))
            or any(self.excepted(os.sep.join(part)) for part in above)
            or any(is_pruned(folders) for folders in above[:-1])
        ):
            return False
        try:
            os.lstat(path)
        except (FileNotFoundError, NotADirectoryError):
            return False
        except OSError:
            pass  # Hidden is not gone.
        return True

    def result(self) -> dict[str, dict[str, int]]:
        """Counts per tool. A gap an earlier night found stays until the file is listed, excepted or gone."""
        memory = self.memory
        for path, (tool, seen_as) in memory.gaps.items():
            if path not in self.gaps and self._still_a_gap(path, seen_as):
                self.gaps[path] = [tool, seen_as]
        new = memory.new_gaps(self.gaps, self.now, self.partial | self.hidden | set(self.unread) | set(self.unchecked))
        # Old run counts still give the search order, but cannot tell us when a search first fell short.
        memory.unfinished_since = {
            tool: min(self.now, memory.unfinished_since.get(tool, self.now)) for tool in self.partial
        }
        memory.unfinished = {
            tool: 1 + int((self.now - since + NIGHT_TOLERANCE_SECONDS) // DAY_SECONDS)
            for tool, since in memory.unfinished_since.items()
        }
        return {
            "uncovered": dict(Counter(tool for tool, _ in self.gaps.values())),
            "new_uncovered": new,
            "unchecked": dict(+self.unchecked),
            "unread": dict(+self.unread),
            "not_sqlite": dict(+self.not_sqlite),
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
        self.saved: set[Path] = set()
        for source in sources:
            try:
                if self._matches(source):
                    self.saved.add(source.path)
            except FileNotFoundError:
                continue  # The file disappeared during its digest read. Count only surviving members.
            grouped.setdefault((source.root_index, sqlite_main(source.path.as_posix())), []).append(source)
        self.units = list(grouped.values())
        self.weekly = {
            unit[0].tool: found for unit in self.units if unit[0].root.weekly and (found := self._week(unit[0], state))
        }

    def _week(self, source: SourceFile, state: Mapping[str, Any]) -> dict[str, Any] | None:
        """Where a weekly store with a good upload stands; None when it never had one."""
        entry = self._held(source)
        if entry is None:
            return None
        due = not self._is_current([source]) and not is_resting(entry, state, now=self.now)
        since = self._waiting_since(source.path.as_posix())
        return {
            "sent_at": datetime.fromtimestamp(uploaded_at(entry, self.receipts), UTC).isoformat(),
            "due": due,
            # Late is the same three nights as for every other store, counted from the first night it was due.
            "late": due and self.now - since >= THREE_NIGHTS_SECONDS,
        }

    def _waiting_since(self, path: str, archived_at: float = 0) -> float:
        """The first night a store was due. A date still to come is a wrong clock's and says nothing."""
        known = self.memory.unarchived.get(path, self.now)
        return max((at for at in (known, archived_at) if 0 < at <= self.now), default=self.now)

    def _held(self, source: SourceFile) -> dict[str, Any] | None:
        """The entry of an archive that Drive has with the right checksum, of this file or an older one."""
        entry = self.entries.get(source.resolved)
        return entry if entry is not None and archive_holds(entry, self.receipts, self.drive) else None

    def _matches(self, source: SourceFile) -> bool:
        """Use the discovery identity only while it still matches. Old or resumed entries need a digest."""
        entry = self._held(source)
        if entry is None or (entry.get("mtime"), entry.get("size")) != (source.mtime, source.size):
            return False
        if entry.get("identity") == list(source.identity):
            return True
        path = source.resolved
        try:
            if source.store:
                digest = live_digest(path)
            else:
                with path.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
            return (
                digest == entry.get("sha256")
                and source_identity(path, path.stat(), store=source.store) == source.identity
            )
        except (BackupTimeoutError, FileNotFoundError):
            raise
        except OSError:
            return False

    def in_backup(self, unit: Sequence[SourceFile]) -> bool:
        """A weekly store counts with last week's copy until the next one is late."""
        week = self.weekly.get(unit[0].tool)
        return self._is_current(unit) or (week is not None and not week["late"])

    def _is_current(self, unit: Sequence[SourceFile]) -> bool:
        """SQLite rebuilds a ``-shm``, so that one does not have to match."""
        return all(s.path in self.saved or (len(unit) > 1 and s.path.name.endswith("-shm")) for s in unit)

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
            if self._is_current(unit):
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

    def overdue(self) -> dict[str, int]:
        """Files that no archive has had for three nights, also when they are in use every night.

        A finished file of an added row that never had one is one of the old files still waiting; those
        have their own line.
        """
        unarchived: dict[str, float] = {}
        counts: Counter[str] = Counter()
        for unit in self.units:
            path = sqlite_main(unit[0].path.as_posix())
            week = self.weekly.get(unit[0].tool)
            if self._is_current(unit) or (week and not week["due"]):
                continue
            held = self._held(unit[0])
            finished = self.now - max(source.mtime for source in unit) > SETTLED_SECONDS
            if held is None and finished and unit[0].root.added:
                continue
            since = self._waiting_since(path, (held or {}).get("archived_at", 0))
            unarchived[path] = since
            if week:
                continue  # Said with the date of its last copy.
            counts[unit[0].tool] += self.now - since >= THREE_NIGHTS_SECONDS
        self.memory.unarchived = unarchived
        return dict(+counts)

    def logins(self) -> dict[str, Any]:
        """What the archived copies of the stores do not have, per tool, with the names of the emptied tables."""
        tables: dict[str, list[str]] = {}
        values: Counter[str] = Counter()
        not_copied: dict[str, dict[str, int]] = {}
        new: dict[str, set[str]] = {}
        for unit in self.units:
            entry = self.entries.get(unit[0].resolved) or {}
            if entry.get("not_copied"):
                not_copied[unit[0].tool] = entry["not_copied"]
            if entry.get("new_names"):
                new[unit[0].tool] = set(entry["new_names"])
            tables.setdefault(unit[0].tool, []).extend(entry.get("login_tables", ()))
            values[unit[0].tool] += entry.get("login_values", 0)
        return {
            "login_tables_left_out": {tool: len(names) for tool, names in tables.items() if names},
            "login_table_names": {
                tool: sorted({re.sub(r"[^\w .-]", "?", name)[:64] for name in names})
                for tool, names in tables.items()
                if names
            },
            "login_values_left_out": dict(+values),
            "not_copied": not_copied,
            "new_in_stores": {tool: sorted(names) for tool, names in new.items()},
        }

    def left_for_later(self, left_out: Mapping[str, str]) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for unit in self.units:
            reason = next((left_out[s.path.as_posix()] for s in unit if s.path.as_posix() in left_out), None)
            if reason and reason not in _UNCHECKED and not self._is_current(unit):
                row = counts.setdefault(reason, {})
                row[unit[0].tool] = row.get(unit[0].tool, 0) + 1
        return counts


def measure(
    state: Mapping[str, Any],
    *,
    left_out: Mapping[str, str] | None = None,
    unreadable_roots: set[str] | None = None,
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
    roots = source_roots(home) if roots is None else roots
    sources = list(iter_source_files(roots, skipped))
    listed = _Listed(sources, state, memory, now)

    excepted = [
        *exceptions,
        *(
            CoverageException(item.pattern + end, item.reason)
            for item in pending
            for end in (("", *SQLITE_SIDECARS) if item.pattern.endswith(_STORE_SUFFIXES) else ("",))
        ),
    ]
    covered = {str(source.resolved) for source in sources} | skipped.paths
    # Each store read owns its marked copy folder. No enclosing tree to remove recursively.
    search = _Search(home, covered, excepted, now, memory, scratch or Path(tempfile.gettempdir()), roots)
    search.run(started + max_seconds)
    for tool in skipped.unreadable_roots.union(unreadable_roots or ()):
        search.partial.add(tool)
        search.unchecked[tool] = max(1, search.unchecked[tool])
    found = search.result()
    document = {
        "schema_version": SCHEMA_VERSION,
        "measured_at": datetime.fromtimestamp(now, UTC).isoformat(),
        "duration_ms": int((time.monotonic() - started) * 1000),
        "tools": listed.counts(),
        # Of these only some tables and fields go up, so their number says nothing about the rest.
        "copied_in_part": sorted({unit[0].tool for unit in listed.units if unit[0].root.rules is not None}),
        "second_claude_account_is_link": second_account_link(home),
        "uncovered": found["uncovered"],
        "new_uncovered": found["new_uncovered"],
        "stale": listed.stale(),
        "unchecked": dict(Counter(found["unchecked"]) + Counter(listed.unchecked(left_out))),
        "overdue": listed.overdue(),
        "weekly": listed.weekly,
        "weekly_copy_bytes": [
            item["bytes"]
            for file_id, item in (state.get("weekly_copies") or {}).items()
            if item.get("md5") and listed.drive.get(file_id) == item["md5"]
        ],
        "decision_pending": {item.name: item.reason for item in pending if any(home.glob(item.pattern))},
        "incomplete": sorted(search.partial | search.hidden),
        "nights_unfinished": dict(memory.unfinished),
        "unread": found["unread"],
        "not_sqlite": found["not_sqlite"],
        "left_for_later": listed.left_for_later(left_out),
        "left_out_by_name": dict(+(skipped.login_names + search.private)),
        "left_out_by_folder": dict(skipped.folder_names),
        **listed.logins(),
        "links_outside_home": dict(skipped.links_outside),
        "links_and_databases": dict(skipped.links_and_stores),
        "drive_listing_failed": bool(state.get("drive_listing_failed")),
        "drive_listed_at": datetime.fromtimestamp(state["drive_listed_at"], UTC).isoformat()
        if state.get("drive_listed_at")
        else None,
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


def _marker(log_path: Path, run_id: str) -> Path:
    return log_path.expanduser().with_name(f".{log_path.name}.{run_id}.running")


@contextmanager
def publishing(log_path: Path, run_id: str) -> Iterator[None]:
    """The nightly receipt precedes the drain and scan. Only a live writer can claim that interval."""
    path = _marker(log_path, run_id)
    with ExitStack() as stack:
        try:
            mkdir_runtime_directory(path.parent)
            lock = stack.enter_context(path.open("xb"))
            stack.callback(_remove_marker, path)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            pass  # A failed marker cannot prevent the backup or excuse a missing report.
        yield


def _remove_marker(path: Path) -> None:
    with suppress(OSError):
        path.unlink()  # Even after a crash an unlocked marker proves nothing.


def _publishing(log_path: Path, run_id: str) -> bool:
    if not re.fullmatch("[0-9a-f]{32}", run_id):
        return False
    try:
        with _marker(log_path, run_id).open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except OSError:
        pass
    return False


def _logged_runs(log_path: Path) -> Iterator[dict[str, Any]]:
    """Completed runs newest first. Legacy receipts still make a measurement due."""
    try:
        lines = log_path.expanduser().read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    timed_out: set[str] = set()
    for line in reversed(lines):
        if DUE_FIELD in line:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or DUE_FIELD not in row:
                continue
            run_id = row.get("run_id")
            # Older timeout receipts have only the terminal error, unlike ordinary failures with a traceback.
            legacy_timeout = (
                "exit_code" not in row
                and row.get("status") == "failed"
                and "traceback" not in row
                and re.fullmatch(r"timed out after [0-9]+s", str(row.get("error")))
            )
            if row.get("exit_code") == 124 or legacy_timeout:
                # The alarm can fire after the backup logged its receipt but before it returned.
                if isinstance(run_id, str):
                    timed_out.add(run_id)
                continue
            if not isinstance(run_id, str) or run_id not in timed_out:
                yield row


def is_due(log_path: Path) -> bool:
    return next(_logged_runs(log_path), None) is not None


def read_nightly(path: Path, log_path: Path) -> tuple[dict[str, Any] | None, bool]:
    """A previous clean report cannot stand in for the latest completed run."""
    runs = _logged_runs(log_path)
    latest = next(runs, None)
    run_id = (latest or {}).get("run_id")
    running = isinstance(run_id, str) and _publishing(log_path, run_id)
    document = read(path)
    if running and (document or {}).get("run_id") != run_id:
        # Keep the previous night's verdict during the drain, including any failed publication.
        run_id = next(runs, {}).get("run_id")
    if run_id and document is not None and document.get("run_id") != run_id:
        return {"error": "no report for the latest transcript backup"}, True
    return document, latest is not None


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
    failed: int = 0,
) -> dict[str, Any]:
    """Old files still waiting for their first archive, and how many runs in a row moved none of them.

    ``unsent`` has the time each finished archive was made that Drive has not confirmed; ``failed`` counts
    archives that failed their own check and were set aside.
    """
    last = (previous or {}).get("backlog")
    idle = last.get("runs_without_progress", 0) if isinstance(last, dict) else 0
    return {
        "files_waiting": waiting,
        "runs_without_progress": 0 if parts or not waiting else idle + 1,
        "problem": problem if waiting or unsent else None,
        "archives_not_sent": len(unsent),
        "archives_failed": failed,
        "oldest_not_sent_at": datetime.fromtimestamp(min(unsent), UTC).isoformat() if unsent else None,
    }


def is_measurement(document: Mapping[str, Any] | None) -> bool:
    """False before the first measurement has finished: nobody knows yet."""
    return document is not None and "first_started_at" not in document


def _per_tool(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{tool} {counts[tool]}" for tool in sorted(counts))


def split_gaps(document: Mapping[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
    """Separate faults before different folders can acquire the same public name."""
    all_gaps = document["uncovered"]
    new = document.get("new_uncovered", {})
    if not isinstance(new, dict) or any(
        type(n) is not int or n <= 0 or type(all_gaps[tool]) is not int or all_gaps[tool] != n
        for tool, n in new.items()
    ):
        raise ValueError("invalid first-night counts")
    return {tool: n for tool, n in all_gaps.items() if tool not in new}, new


def new_gap_note(counts: Mapping[str, int]) -> str:
    return f"new and in no backup, red tomorrow if it stays: {_per_tool(counts)}"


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
        faults, new = split_gaps(document)
        if faults:
            red.append(f"not in the backup: {_per_tool(faults)}")
        if new:
            notes.append(new_gap_note(new))
        if document["unchecked"]:
            red.append(f"could not be checked: {_per_tool(document['unchecked'])}")
        if document["stale"]:
            red.append("finished sessions in no archive: " + ", ".join(document["stale"]))
        if document["overdue"]:
            red.append(f"in no archive for three nights: {_per_tool(document['overdue'])}")
        # A file from before there were weekly stores does not have this one.
        for tool, week in sorted(document.get("weekly", {}).items()):
            sent = f"{tool}, last sent {week['sent_at'][:10]}"
            if week["late"]:
                red.append(f"weekly copy is due: {sent}")
            elif week["due"]:
                notes.append(f"weekly copy did not go up, the next run tries again: {sent}")
        copies = document.get("weekly_copy_bytes", ())
        if len(copies) > 4:
            notes.append(
                f"T3 has {len(copies)} weekly copies ({sum(copies)} bytes before compression). "
                "An old one goes only with the owner's yes."
            )
        if ahead := document.get("stores_dated_ahead"):
            notes.append(f"the last copy has a date in the future, so a new one is due now: {', '.join(ahead)}")
        if listed_at := document["drive_listed_at"]:
            by_date = f"counted by the Drive listing of {listed_at[:10]}, the last one that worked"
            if age(listed_at) > OLDEST_LISTING_SECONDS:
                red.append(by_date)
            elif document["drive_listing_failed"]:
                notes.append(by_date)
        elif document["drive_listing_failed"]:
            red.append("Drive could not be listed, so no file counts as backed up")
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
        if backlog["archives_failed"]:
            red.append(f"archives set aside because they failed their own check: {backlog['archives_failed']}")
        for name, reason in sorted(document["decision_pending"].items()):
            notes.append(f"not covered, decision pending: {name} ({reason})")
        unfinished = {tool for tool, nights in document["nights_unfinished"].items() if nights >= 3}
        if unfinished:
            red.append("not searched to the end for three nights: " + ", ".join(sorted(unfinished)))
        if incomplete := sorted(set(document["incomplete"]) - unfinished):
            notes.append("could not be searched to the end: " + ", ".join(incomplete))
        if document["unread"]:
            notes.append(f"files the next nights still have to look into: {_per_tool(document['unread'])}")
        if document["not_sqlite"]:
            notes.append(f"databases in a format of their own, not looked into: {_per_tool(document['not_sqlite'])}")
        if document["links_outside_home"]:
            notes.append(f"links out of the home folder, not followed: {_per_tool(document['links_outside_home'])}")
        if found := document.get("links_and_databases"):
            notes.append(f"links and databases among a tool's files, not backed up there: {_per_tool(found)}")
        for tool, names in sorted(document["login_table_names"].items()):
            if chats := [name for name in names if _CHAT_NAME.search(name)]:
                notes.append(f"emptied as login tables, though the name says chats: {tool} {', '.join(chats)}")
        # A file from before there were rules for stores does not have this one.
        for tool, names in sorted(document.get("new_in_stores", {}).items()):
            notes.append(f"new in the {tool}, not backed up until someone looks at it: {', '.join(names)}")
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
    in_part = document.get("copied_in_part", ())
    lines = [
        f"sessions: {tool}: {row['on_disk']} on disk, {row['in_backup']} "
        + ("with a part copy on Drive" if tool in in_part else "in the backup")
        for tool, row in sorted(document["tools"].items())
    ]
    for key, text in (
        ("left_out_by_name", "files left out because their name says logins or settings"),
        ("left_out_by_folder", "files left out because a folder's name says packages, caches or examples"),
        ("login_tables_left_out", "login tables emptied in the archived stores"),
        ("login_values_left_out", "login values left out of other tables"),
        ("links_outside_home", "links out of the home folder, not followed"),
        ("links_and_databases", "links and databases among a tool's files, not backed up there"),
    ):
        if document.get(key):
            lines.append(f"sessions: {text}: {_per_tool(document[key])}")
    for tool, names in sorted(document.get("login_table_names", {}).items()):
        lines.append(f"sessions: emptied login tables of {tool}: {', '.join(names)}")
    for tool, counts in sorted(document.get("not_copied", {}).items()):
        lines.append(f"sessions: in the {tool}, but not in its copy (rows, or values in them): {_per_tool(counts)}")
    for tool, week in sorted(document.get("weekly", {}).items()):
        lines.append(f"sessions: {tool}: goes up once a week, last sent {week['sent_at'][:10]}")
    return [*lines, f"sessions: second Claude account is a link: {document.get('second_claude_account_is_link')}"]


def write(path: Path, document: Mapping[str, Any]) -> None:
    mkdir_runtime_directory(path.parent)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.touch(mode=0o600)
        temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
