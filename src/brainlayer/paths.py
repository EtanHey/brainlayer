"""Centralized data paths for BrainLayer.

Resolution order:
  1. BRAINLAYER_DB env var (full path to .db file)
  2. ~/.local/share/brainlayer/brainlayer.db (canonical path)
"""

from __future__ import annotations

import errno
import logging
import os
import stat
from pathlib import Path

_CANONICAL_DB_PATH = Path.home() / ".local" / "share" / "brainlayer" / "brainlayer.db"
SPOTLIGHT_EXCLUSION_MARKER = ".metadata_never_index"


def _private_roots() -> tuple[Path, Path]:
    home = Path.home()
    return home / ".local/share/brainlayer", home / ".brainlayer"


def mkdir_runtime_directory(directory: Path, *, parents: bool = True, mode: int = 0o777) -> None:
    """Keep the two home roots private even when their first writer needs a child."""
    # Path.mkdir(parents=True) ignores mode on intermediate directories. Apply
    # the same rule to each missing parent, without re-creating existing ones.
    if directory.absolute() in _private_roots():
        mode &= 0o700
    try:
        directory.mkdir(mode=mode, exist_ok=True)
    except FileNotFoundError:
        if not parents or directory.parent == directory:
            raise
        mkdir_runtime_directory(directory.parent)
        directory.mkdir(mode=mode, exist_ok=True)


def tighten_private_roots() -> None:
    """Once per daemon start, remove group/other access from existing owned roots."""
    if os.name != "posix":
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    for root in _private_roots():
        try:
            _guard_test_runtime_path(root, source="private runtime folder")
            # Pin every component beneath HOME. Never chmod a resolved link target.
            home = Path.home()
            # HOME may itself be a link. Only descend from its pinned target.
            fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY)
            try:
                for part in root.relative_to(home).parts:
                    child = os.open(part, flags, dir_fd=fd)
                    os.close(fd)
                    fd = child
                info = os.fstat(fd)
                if info.st_uid == os.geteuid() and info.st_mode & 0o077:
                    os.fchmod(fd, stat.S_IMODE(info.st_mode) & ~0o077)
            finally:
                os.close(fd)
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno in (errno.ENOTDIR, errno.ELOOP):
                logging.getLogger(__name__).warning(
                    "Left the permissions of %s alone: it, or a folder above it, is a link or no folder", root
                )
                continue
            logging.getLogger(__name__).warning("Could not make %s private: %s", root, exc)


def is_spotlight_excluded(path: Path) -> bool:
    """Return whether *path* is beneath a marker-backed Spotlight exclusion."""
    resolved = path.expanduser().resolve(strict=False)
    return any((directory / SPOTLIGHT_EXCLUSION_MARKER).is_file() for directory in (resolved, *resolved.parents))


def _guard_test_runtime_path(path: Path, *, source: str) -> Path:
    """Fail closed when a pytest unit test resolves a production runtime path."""
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        return path

    provenance = os.environ.get("BRAINLAYER_TEST_PATH_PROVENANCE")
    if provenance == "live":
        return path
    if provenance != "pytest":
        raise RuntimeError(f"{source} resolved during pytest without test path provenance")

    protected_home_value = os.environ.get("BRAINLAYER_TEST_PROTECTED_HOME")
    if not protected_home_value:
        raise RuntimeError(f"{source} resolved during pytest without a protected-home provenance guard")

    resolved = path.expanduser().resolve(strict=False)
    protected_home = Path(protected_home_value).expanduser().resolve(strict=False)
    protected_roots = (
        protected_home / ".brainlayer",
        protected_home / ".local" / "share" / "brainlayer",
    )
    if any(resolved == root or root in resolved.parents for root in protected_roots):
        raise RuntimeError(f"{source} resolved production BrainLayer path during pytest: {resolved}")
    return path


def resolve_db_path() -> Path:
    """Resolve the BrainLayer database path without creating its parent."""
    env = os.environ.get("BRAINLAYER_DB")
    if env:
        return _guard_test_runtime_path(Path(env).expanduser(), source="BRAINLAYER_DB")

    return get_canonical_db_path()


def get_canonical_db_path() -> Path:
    """Return the canonical database path without creating its parent."""
    return _guard_test_runtime_path(_CANONICAL_DB_PATH, source="canonical database path")


def get_db_path() -> Path:
    """Resolve the DB path, creating only the canonical path's parent."""
    db_path = resolve_db_path()
    if not os.environ.get("BRAINLAYER_DB"):
        mkdir_runtime_directory(db_path.parent)
    return db_path


def resolve_t3_health_path(db_path: Path | str | None = None, explicit: Path | str | None = None) -> Path:
    """Resolve CLI, environment, then DB-relative health paths; blank strings are unset."""
    selected = explicit or os.environ.get("BRAINLAYER_T3_INGEST_HEALTH_PATH") or None
    if selected is not None:
        path = Path(selected).expanduser()
    else:
        destination = Path(db_path).expanduser() if db_path is not None else resolve_db_path()
        path = destination.parent / "t3-health.json"
    return _guard_test_runtime_path(path, source="T3 health path")


def supervisor_socket_path() -> Path:
    """Resolve control endpoint without creating files or activating the supervisor."""
    override = os.environ.get("BRAINLAYER_SUPERVISOR_SOCKET")
    return Path(override).expanduser() if override else Path.home() / ".local/share/brainlayer/supervisor/control.sock"


# Convenience: pre-resolved default without import-time filesystem mutation.
DEFAULT_DB_PATH = resolve_db_path()
