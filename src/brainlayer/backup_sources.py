"""The one table of agent session sources: the transcript backup archives it, the coverage check reads it.

``jsonl_backup`` archives exactly what this table matches and ``session_coverage`` subtracts exactly
the same files from what it finds on disk, so the two cannot drift apart. Add a tool by APPENDING a
row: a row's position is the ``source-N`` folder inside every archive ever made, so rows are never
moved, removed or inserted between others.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from .backup_daily import BackupTimeoutError
from .session_stores import live_stat, login_words, name_words
from .store_rules import CURSOR_RULES, T3_RULES, StoreRules

# A session file untouched this long is finished: from then on it must be in an archive.
SETTLED_SECONDS = 2 * 24 * 60 * 60
# A weekly store goes again this long after its last good upload: seven days, less the hours by which one
# night's run can start earlier than the last one's.
WEEKLY_SECONDS = 7 * 24 * 60 * 60 - 12 * 60 * 60

JSONL = ("**/*.jsonl",)
JSONL_ZST = ("**/*.jsonl.zst",)
SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3", ".vscdb")
SQLITE_SIDECARS = ("-wal", "-shm")


def _sqlite(*patterns: str) -> tuple[str, ...]:
    """The first twelve rows keep a store as raw files: the database with its WAL and shared-memory files."""
    return tuple(pattern + sidecar for pattern in patterns for sidecar in ("", *SQLITE_SIDECARS))


@dataclass(frozen=True)
class BackupSourceRoot:
    path: Path
    include_globs: tuple[str, ...] = JSONL
    tool: str = ""
    # Rows added after the first twelve: their old, never-archived files go up in bounded parts, their
    # SQLite stores as one clean private copy (``session_stores``), and login-like names stay out.
    added: bool = False
    # Name each folder directly under the root as its own tool (T3 providers, other account homes).
    per_folder: bool = False
    # An added row follows no link that leaves this folder.
    home: Path | None = None
    # Of these stores only what the rules name is archived (``store_rules``).
    rules: StoreRules | None = None
    # Goes up once a week, however often it changes (``is_resting``).
    weekly: bool = False
    # Every name in this folder matches, so only its own files count: no link, and no database (``_is_own_file``).
    own_files: bool = False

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
    rules: StoreRules | None = None
    weekly: bool = False
    own_files: bool = False


# ``*/**/`` also enters a linked first-level folder, which ``**/`` alone does not.
_ADDED: tuple[_Added, ...] = (
    _Added(
        T3_PROVIDER,
        ".t3/userdata/providers",
        (*JSONL, *JSONL_ZST, "**/*.db", "**/*.sqlite", "**/*.sqlite3", "**/*.pb"),
        per_folder=True,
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
    _Added("cursor chats", ".cursor/chats", ("**/*.db", "**/*.json", "**/*.jsonl")),
    # Databases only: the JSON beside them is tool descriptions and MCP login files.
    _Added("cursor project databases", ".cursor/projects", ("**/*.db", "**/*.sqlite")),
    _Added(
        "grok",
        ".grok",
        (*JSONL, "**/*.sqlite", "**/*.db", "sessions/**/*.json", "agent-host-daemon/sessions/*/meta.json"),
    ),
    _Added("gemini cli chats", ".gemini/tmp", ("**/*.json", "**/*.jsonl")),
    _Added(
        "antigravity app",
        ".gemini",
        tuple(
            f"{app}/{pattern}"
            for app in ("antigravity", "antigravity-ide", "antigravity-backup")
            for pattern in (
                "**/*.db",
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
            ".codex/sqlite/*.db",
            ".codex/sqlite/*.sqlite",
            ".codex/state_*.sqlite",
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
            ".gemini/antigravity-cli/history.jsonl",
        ),
    ),
    _Added("zed", f"{_APP_SUPPORT}/Zed", ("threads/*.db", "conversations/**/*.json")),
    _Added("opencode", ".local/share/opencode", ("storage/**/*.json", "*.db")),
    _Added(
        "kiro",
        "",
        (".kiro/sessions/**/*.json", ".kiro/sessions/**/*.jsonl", f"{_APP_SUPPORT}/kiro-cli/*.sqlite3"),
    ),
    _Added("claude transcripts", "", (".claude/transcripts/**/*.jsonl", ".claude-*/transcripts/**/*.jsonl")),
    # VS Code and the editors built on it keep one file per chat, and the chat's edits beside it.
    _Added(
        "editor chats",
        _APP_SUPPORT,
        tuple(
            f"{editor}/User/{place}.{suffix}"
            for editor in ("Code", "Code - Insiders", "VSCodium", "Cursor", "Windsurf")
            for place in (
                "workspaceStorage/*/chatSessions/*",
                "workspaceStorage/*/chatEditingSessions/**/*",
                "globalStorage/*[cC]hatSessions/*",
            )
            for suffix in ("json", "jsonl")
        ),
        per_folder=True,
    ),
    _Added("antigravity cli summaries", ".gemini/antigravity-cli", ("conversation_summaries.db",)),
    _Added("t3 database", ".t3/userdata", ("statev2.sqlite",), rules=T3_RULES, weekly=True),
    # The files people and agents put into T3's conversations, as they are.
    _Added("t3 attachments", ".t3/userdata/attachments", ("**/*",), own_files=True),
    _Added("cursor app database", f"{_APP_SUPPORT}/Cursor/User/globalStorage", ("state.vscdb",), rules=CURSOR_RULES),
)


def source_roots(home: Path | None = None) -> list[BackupSourceRoot]:
    """Every row, in archive-index order."""
    home = Path.home() if home is None else home
    return [BackupSourceRoot(home / root, globs, tool) for tool, root, globs in _ORIGINAL] + [
        BackupSourceRoot(
            home / row.root,
            row.globs,
            row.tool,
            added=True,
            per_folder=row.per_folder,
            home=home,
            rules=row.rules,
            weekly=row.weekly,
            own_files=row.own_files,
        )
        for row in _ADDED
    ]


# The first twelve rows leave out only these: exact login file names, no conversation's title.
LOGIN_FILE_NAMES = frozenset(
    {
        ".env",
        ".claude.json",
        ".credentials.json",
        "auth.json",
        "credentials.json",
        "google_accounts.json",
        "mcp-auth.json",
        "mcp_config.json",
        "oauth_creds.json",
        "token.json",
        "tokens.json",
    }
)
# An added row also leaves out these, and every name made only of login words and the words below.
# What the names leave out is counted per tool and shown: a conversation can have such a title.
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
_LOGIN_NAME_FILLERS = frozenset(
    "access active anthropic antigravity api app backup bearer browser cache claude cli client codex config copilot "
    "cursor current data default dev device file files gemini github google grok info json jsonl key keys kiro kv list "
    "local mcp my new old openai opencode private prod profile provider public refresh saved server service "
    "session sessions settings shared state status store t test user users vscode windsurf zed".split()
)
# A link to anything below one of these is a link to logins, whatever the file is called.
LOGIN_FOLDERS = frozenset({".ssh", ".aws", ".azure", ".gnupg", ".kube", ".docker", "gcloud", "keychains", "gh"})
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


def is_login_file(path: Path) -> bool:
    name = path.name.lower()
    return name in LOGIN_FILE_NAMES or name.startswith(".env")


def is_private(path: Path) -> bool:
    """Whether a file's name says it holds logins or settings. A store goes by its tables instead."""
    name = path.name.lower()
    if any(fnmatch(name, pattern) for pattern in PRIVATE_NAMES):
        return True
    if name.endswith(SQLITE_SUFFIXES):
        return False
    words = name_words(path.name.rpartition(".")[0] or path.name)
    login = login_words(words)
    return bool(login) and all(
        place in login or word in _LOGIN_NAME_FILLERS or word.isdigit() for place, word in enumerate(words)
    )


_SESSION_FOLDER = re.compile(r"(sessions?|conversations?|chats?|threads?|transcripts?|rollouts?)$", re.IGNORECASE)


def names_sessions(folder: str) -> bool:
    return _SESSION_FOLDER.search(folder) is not None


def is_pruned(folders: Sequence[str]) -> bool:
    """Whether the last of these home-relative folders is skipped because of its name.

    Not when a person can have chosen the name: below a folder of sessions, and in Gemini's ``tmp``, which
    has one folder per project, named after it.
    """
    *above, folder = folders
    if folder.lower() not in PRUNED_FOLDERS or any(map(names_sessions, above)):
        return False
    return not (above and above[-1] == "tmp" and any("gemini" in part.lower() for part in above))


def _in_pruned_folder(root: BackupSourceRoot, path: Path) -> bool:
    folders = path.relative_to(root.home or root.path.parent).parts[:-1]
    first = len(folders) - len(path.relative_to(root.path).parts) + 2  # The first folder below the root.
    return any(is_pruned(folders[:end]) for end in range(first, len(folders) + 1))


def may_hold(root: BackupSourceRoot, folder: Path) -> bool:
    """Whether a file the row matches could be in this folder or below it."""
    if folder == root.path or folder in root.path.parents:
        return True
    if root.path not in folder.parents:
        return False
    parts = folder.relative_to(root.path).parts
    for pattern in root.include_globs:
        above = pattern.split("/")[:-1]
        for place, part in enumerate(parts):
            if place >= len(above):
                break
            if above[place] == "**":
                return True
            if not fnmatch(part, above[place]):
                break
        else:
            return True
    return False


def sqlite_main(path: str) -> str:
    """The database a WAL or shared-memory file belongs to; any other path unchanged."""
    for sidecar in SQLITE_SIDECARS:
        if path.endswith(tuple(suffix + sidecar for suffix in SQLITE_SUFFIXES)):
            return path[: -len(sidecar)]
    return path


def session_suffix(path: Path) -> str:
    """``.jsonl.zst`` whole: a bare ``.zst`` would hide what the stored file decodes to."""
    return ".jsonl.zst" if path.name.endswith(".jsonl.zst") else path.suffix


def source_identity(path: Path, info: os.stat_result, *, store: bool) -> tuple[int, ...]:
    """A replacement or a rewrite with restored mtime invalidates the cheap comparison."""
    identity = (info.st_dev, info.st_ino, info.st_ctime_ns)
    if store:
        try:
            wal = Path(f"{path}-wal").stat()
        except FileNotFoundError:
            return identity
        identity += (wal.st_dev, wal.st_ino, wal.st_ctime_ns)
    return identity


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
    identity: tuple[int, ...]

    @property
    def tool(self) -> str:
        return self.root.label(self.path)

    @property
    def store(self) -> bool:
        """Archived as a clean private copy; ``mtime`` and ``size`` then include the store's log."""
        return self.root.added and self.path.name.endswith(SQLITE_SUFFIXES)


@dataclass
class Skipped:
    """Files a row matches and the job leaves out by rule, per tool."""

    login_names: Counter[str] = field(default_factory=Counter)
    links_outside: Counter[str] = field(default_factory=Counter)
    folder_names: Counter[str] = field(default_factory=Counter)  # below one of PRUNED_FOLDERS
    links_and_stores: Counter[str] = field(default_factory=Counter)  # another way to a store, or into a folder
    paths: set[str] = field(default_factory=set)
    unreadable_roots: set[str] = field(default_factory=set)

    def add(self, kind: Counter[str], tool: str, path: Path, resolved: Path) -> None:
        kind[tool] += 1
        self.paths.update((str(path.parent.resolve() / path.name), str(resolved)))


# The first bytes of a database, and of its write-ahead file.
_SQLITE_HEADS = (b"SQLite format 3\0", b"\x37\x7f\x06\x82", b"\x37\x7f\x06\x83")


def _stores_with_rules(roots: Sequence[Path | BackupSourceRoot]) -> set[tuple[int, int]]:
    """The files of these stores, by what they are on disk: no other row may archive one, whatever it is called."""
    found = set()
    for root in roots:
        if isinstance(root, BackupSourceRoot) and root.rules is not None:
            for pattern in root.include_globs:
                for store in root.path.expanduser().glob(pattern):
                    for end in ("", *SQLITE_SIDECARS, "-journal"):
                        try:
                            info = os.stat(f"{store.resolve()}{end}")
                        except OSError:
                            continue
                        found.add((info.st_dev, info.st_ino))
    return found


def _is_own_file(root: BackupSourceRoot, path: Path, resolved: Path) -> bool:
    """Whether a file really lies in the row's folder, with no link on the way, and is no database."""
    if root.home is None or resolved != Path(os.path.realpath(root.home)) / path.relative_to(root.home):
        return False
    try:
        with resolved.open("rb") as handle:
            return not handle.read(16).startswith(_SQLITE_HEADS)
    except OSError:
        return True  # The archive run says that it cannot be read.


def iter_source_files(roots: Sequence[Path | BackupSourceRoot], skipped: Skipped | None = None) -> Iterator[SourceFile]:
    """Every session file the table matches. Two accounts sharing one folder yield one ``first`` each file."""
    skipped = Skipped() if skipped is None else skipped
    seen_paths: set[Path] = set()
    seen_bytes: set[Path] = set()
    stores = _stores_with_rules(roots)
    for index, given in enumerate(roots):
        root = given if isinstance(given, BackupSourceRoot) else BackupSourceRoot(Path(given))
        base = root.path.expanduser()
        try:
            base.stat()  # exists() can turn a denied parent into an absent root.
        except (FileNotFoundError, NotADirectoryError):
            continue
        except BackupTimeoutError:
            raise
        except OSError:
            skipped.unreadable_roots.add(root.tool)
            continue
        root = replace(root, path=base)
        home = Path(os.path.realpath(root.home)) if root.home is not None else None
        real_base = Path(os.path.realpath(base))
        for pattern in root.include_globs:
            try:
                matches = sorted(base.glob(pattern))
            except BackupTimeoutError:
                raise
            except OSError:
                skipped.unreadable_roots.add(root.tool)
                continue
            for path in matches:
                if path in seen_paths:
                    continue
                try:
                    if not path.is_file():
                        skipped.links_and_stores[root.label(path)] += root.own_files and path.is_symlink()
                        continue
                    if root.added and _in_pruned_folder(root, path):
                        seen_paths.add(path)
                        skipped.folder_names[root.label(path)] += 1
                        continue
                    resolved = path.resolve()
                    store = root.added and path.name.endswith(SQLITE_SUFFIXES)
                    info = resolved.stat()
                    identity = source_identity(resolved, info, store=store)
                    mtime, size = live_stat(resolved) if store else (info.st_mtime, info.st_size)
                except BackupTimeoutError:
                    raise
                except OSError:
                    continue  # Gone since the listing; the next run sees whatever replaced it.
                seen_paths.add(path)
                if home is not None and home not in resolved.parents:
                    skipped.add(skipped.links_outside, root.label(path), path, resolved)
                    continue
                if (root.rules is None and (info.st_dev, info.st_ino) in stores) or (
                    root.own_files and not _is_own_file(root, path, resolved)
                ):
                    # Not what it leads to: that file is looked for under its own name.
                    skipped.links_and_stores[root.label(path)] += 1
                    skipped.paths.add(str(path.parent.resolve() / path.name))
                    continue
                if _holds_logins(root, path, resolved, linked=real_base not in resolved.parents):
                    skipped.add(skipped.login_names, root.label(path), path, resolved)
                    continue
                yield SourceFile(index, root, path, resolved, mtime, size, resolved not in seen_bytes, identity)
                seen_bytes.add(resolved)


def _holds_logins(root: BackupSourceRoot, path: Path, resolved: Path, *, linked: bool) -> bool:
    """By the name of the file, and by the name and place of what it links to."""
    if not root.added:
        return is_login_file(path) or is_login_file(resolved)
    if linked and LOGIN_FOLDERS.intersection(part.lower() for part in resolved.parts[:-1]):
        return True
    return is_private(path) or is_private(resolved)


def archive_holds(
    entry: Mapping[str, Any], receipts: Mapping[str, Any], live_archives: Mapping[str, str | None]
) -> bool:
    """Whether a file's recorded archive is on Drive with the bytes that were sent.

    The job decides with this what to send again, and the coverage check what counts as backed up.
    An archive from before receipts were kept has none: its recorded checksum has to match the live
    one instead, or every old file would be sent once more. With neither, nothing is proven.
    """
    archive_id = entry.get("archive_id")
    if not isinstance(archive_id, str) or archive_id not in live_archives:
        return False
    recorded = entry.get("archive_md5")
    if not recorded or live_archives[archive_id] != recorded:
        return False
    receipt = receipts.get(entry.get("archive") or "")
    if isinstance(receipt, Mapping) and receipt.get("archive_id") == archive_id:
        return receipt.get("verified") is True
    return True


def uploaded_at(entry: Mapping[str, Any], receipts: Mapping[str, Any]) -> float:
    """When Drive confirmed a file's recorded archive. An archive can be made on one night and sent on another."""
    receipt = receipts.get(entry.get("archive") or "")
    if isinstance(receipt, Mapping) and receipt.get("archive_id") == entry.get("archive_id"):
        return receipt.get("verified_at") or entry.get("archived_at") or 0
    return entry.get("archived_at") or 0


def is_resting(entry: Any, state: Mapping[str, Any], *, now: float) -> bool:
    """Whether a weekly store had a good upload less than a week ago.

    A failed upload leaves no entry of its own, so the store stays due until one arrives. One whose archive
    is gone from Drive is due from the run after the one whose listing showed it, because this goes by the
    last listing that worked. An upload dated in the future does not count (``is_dated_ahead``).
    """
    receipts = state.get("drive_archives") or {}
    return (
        isinstance(entry, Mapping)
        and archive_holds(entry, receipts, state.get("drive_listing") or {})
        and 0 <= now - uploaded_at(entry, receipts) < WEEKLY_SECONDS
    )


def is_dated_ahead(entry: Any, state: Mapping[str, Any], *, now: float) -> bool:
    """Whether a file's last upload has a date still to come: the clock ran ahead then, or runs behind now."""
    return isinstance(entry, Mapping) and uploaded_at(entry, state.get("drive_archives") or {}) > now


def second_account_link(home: Path | None = None) -> str:
    """Whether the second Claude account's session folder is a link: ``yes``, ``no`` or ``absent``."""
    home = Path(os.path.realpath(Path.home() if home is None else home))
    second = home / ".claude-secondary" / "projects"
    try:
        if not second.exists():
            return "absent"
    except PermissionError:
        return "unknown"
    return "no" if os.path.realpath(second) == str(second) else "yes"
