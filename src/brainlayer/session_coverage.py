"""What the transcript backup covers on this Mac, and which agent tool it does not know about.

The installed backup job measures this once a day, after its run, and writes one small JSON file; the
health sweep only reads that file. The measurement walks the folders where agent tools keep their
data, finds files that look like sessions, subtracts every file the shared source table
(``backup_sources``) matches and every written exception, and names what is left by tool folder.

The file holds tool names, integers and fixed sentences. Never a session's file name or a path.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import sqlite3
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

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
    SourceFile,
    holds_login_data,
    is_private,
    is_pruned,
    iter_source_files,
    second_account_link,
    source_roots,
    sqlite_main,
)

SCHEMA_VERSION = 1
COVERAGE_FILE = "session-coverage.json"
GAP_CODE = "session_coverage_gap"
# A tool nobody used for a month is not losing sessions tonight.
RECENT_SECONDS = 30 * 24 * 60 * 60
MAX_SCAN_SECONDS = 120.0
MAX_DEPTH = 16
PEEK_BYTES = 64 * 1024
MAX_PEEKS_PER_TOOL = 200
# The transcript check's own red limit: two missed nights.
MAX_AGE_HOURS = 54
# Runs in a row that upload none of the waiting old files before that is a fault.
STUCK_RUNS = 3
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


def _peek_store(path: Path) -> bool:
    """Table names, and whether one has a row. ``immutable`` keeps SQLite from creating files beside another tool's store."""
    with closing(sqlite3.connect(f"file:{quote(str(path))}?immutable=1", uri=True)) as connection:
        tables = [name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        talk = [name for name in tables if _TALK_TABLE.search(name)]
        if any(_GROUP_TABLE.search(name) for name in tables):
            talk += [name for name in tables if _MESSAGE_TABLE.search(name)]
        # Many editors create these tables and never use them.
        return any(
            connection.execute('SELECT 1 FROM "{}" LIMIT 1'.format(name.replace('"', '""'))).fetchone()  # noqa: S608
            for name in talk
        )


class _Search:
    """One tool folder: count recent session-like files the table does not match."""

    def __init__(self, home: Path, covered: set[str], exceptions: Sequence[CoverageException], since: float):
        self.covered, self.since = covered, since
        self.home_prefix = len(str(home)) + 1
        self.excepted = re.compile("|".join(fnmatch.translate(item.pattern) for item in exceptions) or r"(?!)").match
        self.visited: set[str] = set()

    def count(self, tool: Path, deadline: float) -> tuple[int, bool]:
        """(files nothing backs up, whether the folder was searched to the end)."""
        found, complete, self.peeks = 0, True, 0
        named = _SESSION_FOLDER.search(tool.name) is not None
        stack = [(str(tool), 0, named)]
        while stack:
            if time.monotonic() > deadline:
                return found, False
            folder, depth, in_sessions = stack.pop()
            real = os.path.realpath(folder)
            if real in self.visited:
                continue
            self.visited.add(real)
            try:
                entries = list(os.scandir(folder))
            except OSError:
                complete = False
                continue
            for entry in entries:
                if self.excepted(entry.path[self.home_prefix :]):
                    continue
                is_session_folder = _SESSION_FOLDER.search(entry.name) is not None
                try:
                    if entry.is_dir():
                        # A link into a code checkout is not this tool's data; a linked session folder is.
                        if is_pruned(entry.name) or (
                            entry.is_symlink() and not (is_session_folder or entry.name == "projects")
                        ):
                            continue
                        if depth >= MAX_DEPTH:
                            complete = False
                            continue
                        stack.append((entry.path, depth + 1, in_sessions or is_session_folder))
                    elif self._unprotected(entry, os.path.join(real, entry.name), in_sessions):
                        found += 1
                except OSError:
                    continue  # Gone since the listing.
        return found, complete

    def _unprotected(self, entry: os.DirEntry[str], path: str, in_sessions: bool) -> bool:
        name = entry.name.lower()
        if not name.endswith((*_LINE_SUFFIXES, *_STORE_SUFFIXES, *_NAMED_ONLY_SUFFIXES)):
            return False
        if entry.is_symlink():
            path = os.path.realpath(entry.path)
        if path in self.covered or is_private(Path(path)) or entry.stat().st_mtime < self.since:
            return False
        if in_sessions:
            return True
        if name.endswith(_NAMED_ONLY_SUFFIXES) or self.peeks >= MAX_PEEKS_PER_TOOL:
            return False
        self.peeks += 1
        try:
            return _peek_store(Path(path)) if name.endswith(_STORE_SUFFIXES) else _peek_lines(Path(path))
        except (OSError, sqlite3.Error):
            return False


def _in_backup(source: SourceFile, archived: Mapping[Path, tuple[float, int]]) -> bool:
    return archived.get(source.resolved) == (source.mtime, source.size)


def measure(
    state_files: Mapping[str, Any],
    *,
    home: Path | None = None,
    roots: Sequence[BackupSourceRoot] | None = None,
    exceptions: Sequence[CoverageException] = EXCEPTIONS,
    pending: Sequence[PendingDecision] = PENDING,
    now: float | None = None,
    max_seconds: float = MAX_SCAN_SECONDS,
) -> dict[str, Any]:
    """Measure this Mac against the shared table and the backup job's own record of what it archived."""
    home = Path.home() if home is None else home
    now = time.time() if now is None else now
    started = time.monotonic()
    sources = list(iter_source_files(source_roots(home) if roots is None else roots))

    # Two paths to one file (a linked account) share one archive entry, so match on the real file.
    archived: dict[Path, tuple[float, int]] = {}
    for source in sources:
        entry = state_files.get(source.path.as_posix())
        if isinstance(entry, dict) and entry.get("archive_id"):
            archived[source.resolved] = (entry.get("mtime"), entry.get("size"))

    tools: dict[str, dict[str, int]] = {name: {"on_disk": 0, "in_backup": 0} for name in ALWAYS_REPORTED}
    newest_settled: dict[str, SourceFile] = {}
    held_back: dict[str, int] = {}
    login_verdicts: dict[str, bool] = {}
    for source in sources:
        row = tools.setdefault(source.tool, {"on_disk": 0, "in_backup": 0})
        row["on_disk"] += 1
        if _in_backup(source, archived):
            row["in_backup"] += 1
        main = sqlite_main(source.path.as_posix())
        if source.root.login_tables and main.endswith(SQLITE_SUFFIXES):
            if main not in login_verdicts:
                login_verdicts[main] = holds_login_data(Path(main), source.root.login_tables)
            if login_verdicts[main]:
                held_back[source.tool] = held_back.get(source.tool, 0) + 1
                continue
        if now - source.mtime > SETTLED_SECONDS and not source.path.name.endswith(SQLITE_SIDECARS):
            newest = newest_settled.get(source.tool)
            if newest is None or source.mtime > newest.mtime:
                newest_settled[source.tool] = source
    stale = sorted(tool for tool, source in newest_settled.items() if not _in_backup(source, archived))

    undecided = {item.name: item.reason for item in pending if any(home.glob(item.pattern))}
    undecided.update(
        {f"{tool} database": "holds login rows beside its conversations, or cannot be read" for tool in held_back}
    )
    left_out = [
        *exceptions,
        *(CoverageException(item.pattern + end, item.reason) for item in pending for end in ("", *SQLITE_SIDECARS)),
    ]
    search = _Search(home, {str(source.resolved) for source in sources}, left_out, now - RECENT_SECONDS)
    uncovered: dict[str, int] = {}
    incomplete: list[str] = []
    providers = home / ".t3/userdata/providers"
    # The provider folders come first so that each is named on its own, not as part of ".t3".
    for tool in sorted(_tool_folders(home), key=lambda folder: folder.parent != providers):
        if search.excepted(tool.relative_to(home).as_posix()):
            continue
        name = f"t3 provider {tool.name}" if tool.parent == providers else tool.name
        count, complete = search.count(tool, started + max_seconds)
        if count:
            uncovered[name] = uncovered.get(name, 0) + count
        if not complete:
            incomplete.append(name)
    return {
        "schema_version": SCHEMA_VERSION,
        "measured_at": datetime.fromtimestamp(now, UTC).isoformat(),
        "duration_ms": int((time.monotonic() - started) * 1000),
        "tools": tools,
        "second_claude_account_is_link": second_account_link(home),
        "uncovered": uncovered,
        "stale": stale,
        "decision_pending": undecided,
        "incomplete": incomplete,
    }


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
    previous: Mapping[str, Any] | None, *, waiting: int, parts: int, problem: str | None
) -> dict[str, Any]:
    """Old files still waiting for their first archive, and how many runs in a row moved none of them."""
    last = (previous or {}).get("backlog")
    idle = last.get("runs_without_progress", 0) if isinstance(last, dict) else 0
    return {
        "files_waiting": waiting,
        "runs_without_progress": 0 if parts or not waiting else idle + 1,
        "problem": problem if waiting else None,
    }


def judge(document: Mapping[str, Any] | None, *, now: datetime) -> tuple[list[str], list[str]]:
    """(what turns the health row red, what the row only has to say) for the last measurement."""
    if document is None:  # A new install before its first transcript backup.
        return [], []
    red: list[str] = []
    notes: list[str] = []
    try:
        if document.get("error"):
            return [f"session coverage could not be measured ({document['error']})"], []
        age_hours = (now - datetime.fromisoformat(document["measured_at"])).total_seconds() / 3600
        backlog = document["backlog"]
        if uncovered := document["uncovered"]:
            red.append("not in the backup: " + ", ".join(f"{tool} {uncovered[tool]}" for tool in sorted(uncovered)))
        if document["stale"]:
            red.append("finished sessions in no archive: " + ", ".join(document["stale"]))
        if age_hours > MAX_AGE_HOURS:
            red.append(f"session coverage was last measured {age_hours:.0f} hours ago")
        if backlog["files_waiting"]:
            waiting = f"{backlog['files_waiting']} older files wait for their first archive"
            if backlog["problem"]:
                waiting += f" ({backlog['problem']})"
            stuck = backlog["runs_without_progress"] >= STUCK_RUNS
            (red if stuck else notes).append(waiting)
        for name, reason in sorted(document["decision_pending"].items()):
            notes.append(f"not covered, decision pending: {name} ({reason})")
        if document["incomplete"]:
            notes.append("could not be searched to the end: " + ", ".join(document["incomplete"]))
    except (KeyError, TypeError, ValueError, AttributeError):
        return ["the session coverage file is damaged"], []
    return red, notes


def coverage_lines(document: Mapping[str, Any] | None) -> list[str]:
    """The per-tool counts for people: tool names, integers, yes or no."""
    if document is None:
        return ["sessions: not measured yet; the next transcript backup measures them"]
    if not isinstance(document.get("tools"), dict):
        return []  # judge() has already said what is wrong with it.
    lines = [
        f"sessions: {tool}: {row['on_disk']} on disk, {row['in_backup']} in the backup"
        for tool, row in sorted(document["tools"].items())
    ]
    return [*lines, f"sessions: second Claude account is a link: {document.get('second_claude_account_is_link')}"]


def write(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
