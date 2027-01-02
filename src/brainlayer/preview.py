"""CLI diagnostics for read-only maintenance previews."""

from contextlib import contextmanager
from pathlib import Path

import apsw


@contextmanager
def preview_errors(path, preview):
    if not preview:
        yield
        return
    if not Path(path).is_file():
        raise SystemExit(f"Database not found: {path}")
    try:
        yield
    except apsw.Error as error:
        raise SystemExit(f"Cannot preview {path}: {error}") from None
