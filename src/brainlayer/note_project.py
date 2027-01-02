"""Resolve worktrees by path, consulting local folders only for unknown encoded roots."""

import json
import re
from functools import lru_cache
from pathlib import Path
from time import monotonic

FLEET_REPOS = frozenset(
    {
        "orchestrator",
        "golems",
        "skill-creator",
        "brainlayer",
        "voicelayer",
        "cmuxlayer",
        "dashboard",
        "cmux",
    }
)


def matching_scope(cwd: str, scopes: dict) -> str | None:
    """Use the same longest complete path prefix for search and ingest."""
    if not isinstance(scopes, dict):
        return None
    best, match = -1, None
    for prefix, project in scopes.items():
        if not isinstance(prefix, str) or not isinstance(project, str):
            continue
        try:
            expanded = str(Path(prefix).expanduser())
        except (RuntimeError, ValueError, OSError):
            continue
        if len(expanded) > best and (cwd == expanded or cwd.startswith(expanded + "/")):
            best, match = len(expanded), project
    return match


def _config_key():
    home = Path.home()
    try:
        return home, (home / ".config/brainlayer/scopes.yaml").stat().st_mtime_ns
    except OSError:
        return home, None


@lru_cache(maxsize=8)
def _scopes(home: Path, mtime: int | None) -> dict:
    if mtime is None:
        return {}
    # Avoid loading PyYAML in every Stop process for a plain two-level map.
    # Any syntax outside this subset goes through search's full loader.
    try:
        lines = (home / ".config/brainlayer/scopes.yaml").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return {}
    scopes = {}
    in_scopes = False
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line == "scopes:" and not in_scopes:
            in_scopes = True
            continue
        if re.fullmatch(r'default: +(?:[a-zA-Z0-9_.-]+|"[^"\\]*")', line):
            in_scopes = False
            continue
        pair = re.fullmatch(r'  ((?:~/|/)[a-zA-Z0-9_./-]+): +(?:([a-zA-Z][a-zA-Z0-9_.-]*)|"([^"\\]*)")', line)
        if in_scopes and pair and (pair[2] or "").lower() not in {"true", "false", "yes", "no", "on", "off", "null"}:
            scopes[pair[1]] = pair[2] or pair[3]
            continue

        from .scoping import _load_scopes

        config = _load_scopes()
        mapping = config.get("scopes") if isinstance(config, dict) else None
        if not isinstance(mapping, dict):
            return {}
        return {k: v for k, v in mapping.items() if isinstance(k, str) and isinstance(v, str)}
    return scopes


def is_t3_scratch(cwd: str) -> bool:
    path = Path(cwd)
    if ".." in path.parts:
        return False
    if path.parts[:2] in (("/", "Users"), ("/", "home")) and path.parts[3:5] == (".t3", "scratch"):
        return True
    return path.is_relative_to(Path.home() / ".t3/scratch") or path.is_relative_to("~/.t3/scratch")


def repository_project(cwd: str) -> str | None:
    """Project at the equivalent main-checkout path, or leave the caller's fallback intact."""
    try:
        return _repository_project(cwd, *_config_key())
    except Exception:
        # Optional scope configuration must never prevent publishing a turn.
        return None


@lru_cache(maxsize=4096)
def _repository_project(cwd: str, home: Path, mtime: int | None) -> str | None:
    path = Path(cwd).expanduser() if cwd.startswith("~/") else Path(cwd)
    repo = None
    if ".." in path.parts:
        return None
    if (
        not path.is_relative_to(home)
        and path.parts[:2] in (("/", "Users"), ("/", "home"))
        and path.parts[3:4] in (("Gits",), (".t3",))
    ):
        # Restored transcripts may be from another account.
        path = home.joinpath(*path.parts[3:])
    if path.is_relative_to(home):
        parts = path.relative_to(home).parts
        if parts[:2] == (".t3", "scratch"):
            return "t3-scratch"
        if len(parts) >= 2 and parts[0] == "Gits":
            repo, *tail = parts[1:]
            if len(tail) >= 2 and tail[0] == ".worktrees":
                tail = tail[2:]
        elif len(parts) >= 4 and parts[:2] == (".t3", "worktrees"):
            if parts[2] == "Gits":
                if len(parts) < 5:
                    return None
                repo, *tail = parts[4:]
            else:
                repo, tail = parts[2], parts[4:]
        if repo:
            path = home / "Gits" / repo / Path(*tail)
    return matching_scope(str(path), _scopes(home, mtime)) or repo


def encode_folder(path: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]", "-", path.rstrip("/"))


def session_folder(folder: str, cwd: object) -> str | None:
    """The launch folder itself when cwd is that folder or lies inside it."""
    if not isinstance(cwd, str) or not encode_folder(cwd).startswith(folder):
        return None
    return next((path for path in (cwd, *map(str, Path(cwd).parents)) if encode_folder(path) == folder), None)


def folder_epoch() -> int:
    return int(monotonic() // 3600)


@lru_cache(maxsize=8)
def _local_folders(root: Path, epoch: int) -> dict[str, str | None]:
    names = {}
    try:
        for path in root.iterdir():
            if path.is_dir():
                key = encode_folder(path.name)
                names[key] = None if key in names else path.name
    except OSError:
        return {}  # A partial listing cannot establish uniqueness.
    return names


def encoded_project(folder: str) -> str | None:
    try:
        return _encoded_project(folder, *_config_key(), folder_epoch())
    except Exception:
        # Optional scope configuration must never prevent publishing a turn.
        return None


@lru_cache(maxsize=4096)
def _encoded_project(folder: str, home: Path, mtime: int | None, epoch: int) -> str | None:
    """Only decode known names at repository boundaries, never a slug fragment."""
    root = home / "Gits"
    names = set(FLEET_REPOS)
    for prefix in _scopes(home, mtime):
        try:
            path = Path(prefix).expanduser()
        except (RuntimeError, ValueError, OSError):
            continue
        if path.is_relative_to(root) and path != root:
            names.add(str(path.relative_to(root)))
            names.add(path.relative_to(root).parts[0])
    relative = folder.removeprefix(encode_folder(str(home)) + "-")
    if relative == folder:
        match = re.match(r"^-?(?:Users|home)-.+?-(Gits-|-t3-worktrees-|-t3-scratch-)(.*)$", folder)
        if not match:
            return None
        relative = match[1] + match[2]
    if relative.startswith("-t3-scratch-") or relative == "-t3-scratch":
        return "t3-scratch"
    unlisted = None
    if relative.startswith("-t3-worktrees-Gits-"):
        match = re.fullmatch(r"-t3-worktrees-Gits-(?:.+?-[0-9a-f]{16}|t3-[0-9a-f]{8})-(.+)", relative)
        if not match:
            return None
        suffix = match[1]
    elif relative.startswith("-t3-worktrees-"):
        tail = relative.removeprefix("-t3-worktrees-")
        names = {name for name in names if "/" not in name}
        # The t3 marker delimits even an unlisted repository. A free-form slug
        # has no delimiter: brainlayer-phoenix/x and brainlayer/phoenix-x look alike.
        marker = re.fullmatch(r"(.+)-t3-[0-9a-f]{8}(?:-[0-9a-f]{16})?", tail)
        if not marker:
            return None
        suffix = unlisted = marker[1]
        if any(unlisted.startswith(encode_folder(name) + "-") for name in names) and all(
            encode_folder(name) != unlisted for name in names
        ):
            return None  # brainlayer/phoenix-t3-<id> looks the same; only a path from the session decides
    elif relative.startswith("Gits-"):
        suffix = relative.removeprefix("Gits-")
    else:
        return None
    base, marker, worktree = suffix.partition("--worktrees-")
    if marker and not worktree:
        return None
    matches = [name for name in names if encode_folder(name) == base]
    if not matches and unlisted and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]*", unlisted):
        return _repository_project(str(root / unlisted), home, mtime)
    if matches:
        longest = max(map(len, matches))
        winners = [name for name in matches if len(name) == longest]
        if len(winners) == 1:
            return _repository_project(str(root / winners[0]), home, mtime)
    elif relative.startswith("Gits-") and not marker:
        return _local_folders(root, epoch).get(base)
    return None


def _start_cwd(folder: str, transcript: str) -> str | None:
    """Look only at the bounded transcript prefix when the hook runs after cd."""
    try:
        path = Path(transcript)
        if not path.is_file():
            return None
        with path.open("rb") as handle:
            prefix = handle.read(64 * 1024)
    except (OSError, ValueError):
        return None
    for line in prefix.splitlines():
        try:
            entry = json.loads(line)
        except (ValueError, RecursionError):
            continue
        start = session_folder(folder, entry.get("cwd")) if isinstance(entry, dict) else None
        if start:
            return start
    return None


def claude_project(folder: str, cwd: str | None, transcript: str | None = None) -> str | None:
    start = session_folder(folder, cwd) or (_start_cwd(folder, transcript) if transcript else None)
    return (repository_project(start) if start else None) or encoded_project(folder)
