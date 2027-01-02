"""SQLite URI construction without configuration or database imports."""

from pathlib import Path


def readonly_uri(path: str | Path) -> str:
    """Escape filesystem text without resolving symlinks or expanding a literal tilde."""
    return Path(path).absolute().as_uri() + "?mode=ro"
