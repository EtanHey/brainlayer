"""The one table of agent session sources: the transcript backup archives it, the coverage check reads it.

``jsonl_backup`` archives exactly what this table matches and ``session_coverage`` subtracts exactly
the same files from what it finds on disk, so the two cannot drift apart. Add a tool by APPENDING a
row: a row's position is the ``source-N`` folder inside every archive ever made, so rows are never
moved, removed or inserted between others.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

# A session file untouched this long is finished: from then on it must be in an archive.
SETTLED_SECONDS = 2 * 24 * 60 * 60

JSONL = ("**/*.jsonl",)
JSONL_ZST = ("**/*.jsonl.zst",)
SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3")
SQLITE_SIDECARS = ("-wal", "-shm")


def _sqlite(*patterns: str) -> tuple[str, ...]:
    """A SQLite store is one restore unit: the database with its WAL and shared-memory files."""
    return tuple(pattern + sidecar for pattern in patterns for sidecar in ("", *SQLITE_SIDECARS))


@dataclass(frozen=True)
class BackupSourceRoot:
    path: Path
    include_globs: tuple[str, ...] = JSONL
    tool: str = ""
    # Rows added after the first twelve: their old, never-archived files go up in bounded parts.
    added: bool = False
    # Name each folder directly under the root as its own tool (T3 providers, other account homes).
    per_folder: bool = False
    # A SQLite store with rows in one of these tables also holds login data and is held back.
    login_tables: tuple[str, ...] = ()

    def label(self, path: Path) -> str:
        """The tool's name in counts and messages. Never a file name."""
        parts = path.relative_to(self.path).parts if self.per_folder else ()
        return f"{self.tool} {parts[0]}" if len(parts) > 1 else self.tool


CLAUDE_MAIN = "claude"
CLAUDE_SECOND = "claude second account"
CODEX_PLAIN = "codex"
CODEX_COMPRESSED = "codex compressed"
CODEX_ARCHIVED = "codex archived"
T3_PROVIDER = "t3 provider"

_APP_SUPPORT = "Library/Application Support"

# (tool, home-relative root, globs)
_ORIGINAL: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (CLAUDE_MAIN, ".claude/projects", JSONL),
    ("claude archive", ".claude-archive", JSONL),
    (CODEX_PLAIN, ".codex/sessions", JSONL),
    ("cursor sessions", ".cursor/sessions", ("**/*.jsonl", "**/*.json")),
    (
        "cursor transcripts",
        ".cursor/projects",
        ("**/agent-transcripts/**/*.jsonl", "**/agent-transcripts/**/*.json"),
    ),
    ("cursor acp sessions", ".cursor/acp-sessions", ("**/*.json",)),
    ("cursor plans", ".cursor/plans", ("**/*.md",)),
    ("gemini sessions", ".gemini/sessions", JSONL),
    # Antigravity has no stable text export contract; back up its raw restore units.
    ("antigravity cli conversations", ".gemini/antigravity-cli/conversations", _sqlite("**/*.db")),
    ("antigravity cli implicit", ".gemini/antigravity-cli/implicit", ("**/*.pb",)),
    (
        "antigravity cli brain",
        ".gemini/antigravity-cli/brain",
        (
            "**/.system_generated/**/*.jsonl",
            "**/.system_generated/**/*.json",
            "**/.system_generated/**/*.log",
            "**/.system_generated/**/*.md",
            "**/.system_generated/**/*.png",
            "**/.system_generated/**/*.jpg",
            "**/.system_generated/**/*.mp4",
            "**/.tempmediaStorage/**/*.png",
            "**/.tempmediaStorage/**/*.jpg",
            "**/.tempmediaStorage/**/*.mp4",
        ),
    ),
    ("antigravity cli cache", ".gemini/antigravity-cli/cache", ("last_conversations.json", "projects.json")),
)


@dataclass(frozen=True)
class _Added:
    tool: str
    root: str
    globs: tuple[str, ...]
    per_folder: bool = False
    login_tables: tuple[str, ...] = ()


OPENCODE_LOGIN = ("account", "control_account")
KIRO_LOGIN = ("auth_kv",)

# ``*/**/`` also enters a linked first-level folder, which ``**/`` alone does not.
_ADDED: tuple[_Added, ...] = (
    _Added(
        T3_PROVIDER,
        ".t3/userdata/providers",
        (*JSONL, *JSONL_ZST, *_sqlite("**/*.db", "**/*.sqlite", "**/*.sqlite3"), "**/*.pb"),
        per_folder=True,
        login_tables=(*OPENCODE_LOGIN, *KIRO_LOGIN),
    ),
    _Added(CODEX_COMPRESSED, ".codex/sessions", JSONL_ZST),
    _Added(CODEX_ARCHIVED, ".codex/archived_sessions", (*JSONL, *JSONL_ZST)),
    _Added(CLAUDE_SECOND, ".claude-secondary/projects", (*JSONL, "*/**/*.jsonl")),
    _Added(
        "other account",
        "",
        (
            ".claude-*/projects/**/*.jsonl",
            ".codex-*/sessions/**/*.jsonl",
            ".codex-*/sessions/**/*.jsonl.zst",
            ".codex-*/archived_sessions/**/*.jsonl",
            ".codex-*/archived_sessions/**/*.jsonl.zst",
        ),
        per_folder=True,
    ),
    _Added("cursor chats", ".cursor/chats", (*_sqlite("**/*.db"), "**/*.json", "**/*.jsonl")),
    # Databases only: the JSON beside them is tool descriptions and MCP login files.
    _Added("cursor project databases", ".cursor/projects", _sqlite("**/*.db", "**/*.sqlite")),
    _Added("grok", ".grok", (*JSONL, *_sqlite("**/*.sqlite", "**/*.db"), "sessions/**/*.json")),
    _Added("gemini cli chats", ".gemini/tmp", ("**/*.json", "**/*.jsonl")),
    _Added(
        "antigravity app",
        ".gemini",
        tuple(
            f"{app}/{pattern}"
            for app in ("antigravity", "antigravity-ide", "antigravity-backup")
            for pattern in (
                *_sqlite("**/*.db"),
                "**/*.jsonl",
                "conversations/**/*.pb",
                "implicit/**/*.pb",
                "brain/**/*.md",
                "knowledge/**/*.md",
            )
        ),
    ),
    _Added("claude desktop", f"{_APP_SUPPORT}/Claude", JSONL),
    _Added(
        "codex app",
        "",
        (
            *_sqlite(".codex/sqlite/*.db", ".codex/sqlite/*.sqlite", ".codex/state_*.sqlite"),
            f"{_APP_SUPPORT}/Codex/**/*.jsonl",
            f"{_APP_SUPPORT}/Codex/**/*.jsonl.zst",
        ),
    ),
    _Added(
        "prompt history",
        "",
        (
            ".claude/history.jsonl",
            ".claude-*/history.jsonl",
            ".codex/history.jsonl",
            ".codex/session_index.jsonl",
            ".codex-*/history.jsonl",
            ".codex-*/session_index.jsonl",
        ),
    ),
    _Added("zed", f"{_APP_SUPPORT}/Zed", (*_sqlite("threads/*.db"), "conversations/**/*.json")),
    _Added(
        "opencode",
        ".local/share/opencode",
        ("storage/**/*.json", *_sqlite("*.db")),
        login_tables=OPENCODE_LOGIN,
    ),
    _Added(
        "kiro",
        "",
        (".kiro/sessions/**/*.json", ".kiro/sessions/**/*.jsonl", *_sqlite(f"{_APP_SUPPORT}/kiro-cli/*.sqlite3")),
        login_tables=KIRO_LOGIN,
    ),
)


def source_roots(home: Path | None = None) -> list[BackupSourceRoot]:
    """Every row, in archive-index order."""
    home = Path.home() if home is None else home
    return [BackupSourceRoot(home / root, globs, tool) for tool, root, globs in _ORIGINAL] + [
        BackupSourceRoot(home / row.root, row.globs, row.tool, True, row.per_folder, row.login_tables) for row in _ADDED
    ]


# No file with one of these names enters an archive, whichever row matched it and whatever it links to.
PRIVATE_NAMES = (
    ".env*",
    "*.env",
    "auth.json",
    "*[-_.]auth.json",
    "*oauth*.json",
    "*oauth[-_]token*",
    "*credential*.json",
    "google_accounts.json",
    "mcp.json",
    "mcp[-_]*.json",
    "config.json",
    "*settings*.json",
    "user_settings.pb",
    ".claude.json",
    "token.json",
    "tokens.json",
    "cookies",
    "cookies.json",
    "cookies.db",
    "cookies.sqlite",
    "login data",
    "*.pem",
    "*.key",
    "installation_id",
)
# Folders that are never session stores. Checked below the root of an added row, and by the search.
PRUNED_FOLDERS: dict[str, str] = {
    "node_modules": "installed packages",
    "site-packages": "installed packages",
    ".venv": "installed packages",
    "venv": "installed packages",
    ".git": "a repository's own data",
    "worktrees": "code checkouts",
    "skills": "instructions with test examples, not sessions",
    "plugins": "installed extensions with test examples",
    "extensions": "installed extensions",
    "browser_recordings": "recordings of web pages",
    "mcp-oauth-locks": "login state",
    "cache": "rebuilt by the tool",
    "caches": "rebuilt by the tool",
    "code cache": "rebuilt by the tool",
    "gpucache": "rebuilt by the tool",
    "cachestorage": "rebuilt by the tool",
    "service worker": "web page data",
    "indexeddb": "web page data",
}


def is_private(path: Path) -> bool:
    name = path.name.lower()
    return any(fnmatch(name, pattern) for pattern in PRIVATE_NAMES)


def is_pruned(folder: str) -> bool:
    return folder.lower() in PRUNED_FOLDERS


def sqlite_main(path: str) -> str:
    """The database a WAL or shared-memory file belongs to; any other path unchanged."""
    for sidecar in SQLITE_SIDECARS:
        if path.endswith(tuple(suffix + sidecar for suffix in SQLITE_SUFFIXES)):
            return path[: -len(sidecar)]
    return path


def session_suffix(path: Path) -> str:
    """``.jsonl.zst`` whole: a bare ``.zst`` would hide what the stored file decodes to."""
    return ".jsonl.zst" if path.name.endswith(".jsonl.zst") else path.suffix


@dataclass(frozen=True)
class SourceFile:
    root_index: int
    root: BackupSourceRoot
    path: Path
    resolved: Path
    mtime: float
    size: int
    # The first row to reach these bytes archives them; a second path to them is only counted.
    first: bool

    @property
    def tool(self) -> str:
        return self.root.label(self.path)


def iter_source_files(roots: Sequence[Path | BackupSourceRoot]) -> Iterator[SourceFile]:
    """Every session file the table matches. Two accounts sharing one folder yield one ``first`` each file."""
    seen_paths: set[Path] = set()
    seen_bytes: set[Path] = set()
    for index, given in enumerate(roots):
        root = given if isinstance(given, BackupSourceRoot) else BackupSourceRoot(Path(given))
        base = root.path.expanduser()
        if not base.exists():
            continue
        root = BackupSourceRoot(base, root.include_globs, root.tool, root.added, root.per_folder, root.login_tables)
        for pattern in root.include_globs:
            for path in sorted(base.glob(pattern)):
                if path in seen_paths or is_private(path):
                    continue
                if root.added and any(is_pruned(part) for part in path.relative_to(base).parts[:-1]):
                    continue
                try:
                    if not path.is_file():
                        continue
                    resolved = path.resolve()
                    info = path.stat()
                except OSError:
                    continue  # Gone since the listing; the next run sees whatever replaced it.
                if is_private(resolved):
                    continue
                seen_paths.add(path)
                yield SourceFile(index, root, path, resolved, info.st_mtime, info.st_size, resolved not in seen_bytes)
                seen_bytes.add(resolved)


def has_row(connection: sqlite3.Connection, table: str) -> bool:
    """Whether a table has a row. SQLite cannot bind a table name, so it is quoted as an identifier."""
    quoted = table.replace('"', '""')
    return connection.execute(f'SELECT 1 FROM "{quoted}" LIMIT 1').fetchone() is not None  # noqa: S608


def holds_login_data(database: Path, tables: Sequence[str], scratch: Path | None = None) -> bool:
    """Whether a store the table marks also carries login rows. Unreadable counts as yes.

    A store with a WAL is read from a copy: opening it in place would create or change files beside it.
    """
    if not tables:
        return False

    def has_login_rows(connection: sqlite3.Connection) -> bool:
        present = {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return any(has_row(connection, table) for table in tables if table in present)

    try:
        wal = Path(f"{database}-wal")
        if not wal.exists() or wal.stat().st_size == 0:
            with closing(sqlite3.connect(f"{database.absolute().as_uri()}?immutable=1", uri=True)) as connection:
                return has_login_rows(connection)
        with tempfile.TemporaryDirectory(prefix=".login-check-", dir=scratch) as folder:
            copy = Path(folder) / "store.db"
            shutil.copyfile(database, copy)
            shutil.copyfile(wal, f"{copy}-wal")
            with closing(sqlite3.connect(copy)) as connection:
                return has_login_rows(connection)
    except (OSError, sqlite3.Error):
        return True


def second_account_link(home: Path | None = None) -> str:
    """Whether the second Claude account's session folder is a link: ``yes``, ``no`` or ``absent``."""
    home = Path(os.path.realpath(Path.home() if home is None else home))
    second = home / ".claude-secondary" / "projects"
    if not second.exists():
        return "absent"
    return "no" if os.path.realpath(second) == str(second) else "yes"
