"""Mask chosen stored values in place, one transaction, with an undo file.

Four separate steps:

``prepare``  read-only, services running. Finds labelled values, then every place each of
             them stands. Writes a plan with row ids, hashes, shapes and counts, no value.
``apply``    changes exactly the planned rows whose text still has the planned hash.
``undo``     puts the old fields of those rows back; rows added later are not touched.
``verify``   read-only. Searches every text column for the values themselves.

The undo file is the only thing written that holds the values.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import apsw

from . import chunk_origin_wipe, maintenance
from .index_completeness import POINTER_COLUMN
from .pipeline.secret_scrub import _LABEL_KEYWORD, _shannon_entropy, scrub_secrets
from .runtime_store import ReadonlyStore, WriterRuntimeStore
from .scrub_at_rest import (
    ScrubAtRestError,
    _checkpoint,
    _content_fields,
    _failure,
    _guarded_window,
    _live_requirements,
    _quote,
    _require_expected_rows,
    _runtime_path,
    _tables,
)
from .vector_store import value_free_sqlite_logging

PLAN_FORMAT = "brainlayer-mask-plan-1"
UNDO_FORMAT = "brainlayer-mask-undo-1"
UNDO_WARNING = (
    "THIS FILE HOLDS THE OLD VALUES IN READABLE FORM. Keep it private. "
    "Nothing deletes it for you: delete it when the undo is no longer needed."
)
# A start this long, at the very end of a field, is a value that was cut off
# there (220-character previews, 1,000-character queries).
CUT_START_CHARS = 8
MIN_APPROVAL_CHARS = 12
PAGE_ROWS = 1000
PAGE_TARGET_SECONDS = 5.0
PAGE_LIMIT_SECONDS = 55.0
PAGE_LIMIT_CHECK_STEPS = 100_000  # SQLite steps between two looks at the clock
_VECTOR_TABLES = ("chunk_vectors", "chunk_vectors_binary")
_PLACEHOLDER = re.compile(r"\[REDACTED:[a-z0-9_]+\]")


# ── Choosing values ─────────────────────────────────────────────────────

_LABEL_WORD = re.compile(_LABEL_KEYWORD, re.I)
# Necessary for any chosen value: a label word, a separator, then at least 20 value
# characters (the shortest provider token). Spares most text the full rule.
_VALUE_AFTER_SEPARATOR = re.compile(r"""[=:]\s*(?:\\*["'])?[A-Za-z0-9_./+=:-]{20}""")
_LABELLED_VALUE = re.compile(
    _LABEL_KEYWORD + r"""[A-Za-z0-9_.-]*(?:\\*["'])?\s*[=:]\s*(?:\\*["'])?([A-Za-z0-9_./+=:-]{20,})""", re.I
)
_LABEL_BEFORE = re.compile(r"""([A-Za-z0-9_.-]+)(?:\\*["'])?\s*[=:]\s*(?:\\*["'])?$""")
_REFERENCE = re.compile(
    r"example|placeholder|dummy|sample|changeme|redacted|fake|your[_-]|^op://|^https?://|^/|^\.{1,2}/|^~"
    r"|^test[-_]|^mock[-_]|^insert[_-]|^replace[_-]|^x{4}|xxxx|0123456789|abcdefghi|qwerty",
    re.I,
)
_CONSTANT_NAME = re.compile(r"[A-Z][A-Z0-9]+(?:_[A-Z0-9]+){2,}")
_FILE_NAME = re.compile(r"\.(?:py|swift|md|json|tsx?|log|sql)$", re.I)
_STRONG_LABEL = re.compile(
    r"token|password|secret|api[_.-]?key|access[_.-]?key|auth[_.-]?key|private[_.-]?key|signing[_.-]?key|^key$|^auth$",
    re.I,
)
_IDENTIFIER_LABEL = re.compile(
    r"cache|stable|dedup|hash|slug|file|path|fingerprint|count|usage|session[_.-]?id|model|public|primary|foreign",
    re.I,
)
_WORDS_IN_VALUE = re.compile(r"[-_][a-z]{4,}[-_][a-z]{4,}")


@dataclass(frozen=True)
class Selection:
    value: str
    provider: str
    label_word: str

    @property
    def placeholder(self) -> str:
        return f"[REDACTED:{self.provider}]"


def _mixed(value: str) -> bool:
    return bool(re.search("[A-Z]", value) and re.search("[a-z]", value) and re.search("[0-9]", value))


def _is_credential(value: str, label: str, provider: str) -> bool:
    """Chosen for masking? Leans towards keeping text: weak labels and identifiers stay."""
    if not label or _REFERENCE.search(value) or _CONSTANT_NAME.fullmatch(value) or _FILE_NAME.search(value):
        return False
    if provider == "exa_labeled":
        return True
    if provider != "assignment":
        return _mixed(value) and _shannon_entropy(value) >= 3.9
    return bool(
        _STRONG_LABEL.search(label)
        and not _IDENTIFIER_LABEL.search(label)
        and ":" not in value
        and not _WORDS_IN_VALUE.search(value)
        and _mixed(value)
        and _shannon_entropy(value) >= 4.2
    )


def select_credentials(text: str) -> list[Selection]:
    if not _VALUE_AFTER_SEPARATOR.search(text):  # by far the cheaper of the two
        return []
    if not any(_mixed(run) or run.count("-") >= 4 for run in _LABELLED_VALUE.findall(text)):
        return []
    chosen = []
    for found in scrub_secrets(text).redactions:
        before = _LABEL_BEFORE.search(text, max(0, found.start - 512), found.start)
        label = before[1] if before else ""
        word = _LABEL_WORD.search(label)
        if word and _is_credential(found.original, label, found.provider):
            chosen.append(Selection(found.original, found.provider, word[0].lower()))
    return chosen


# What a run may mask. A kind is a function from text to the labelled values in it, and
# each value is then masked wherever it stands. Labelled personal numbers belong here as
# a second kind, but nine digits are not unique enough for the "wherever it stands" rule,
# so that kind must bring its own limit.
KINDS = {"credentials": select_credentials}


def _shape(value: str) -> str:
    """Character classes, length band and entropy band. Never a character of the value."""
    classes = "".join(
        mark if present else "-"
        for mark, present in (
            ("U", bool(re.search("[A-Z]", value))),
            ("l", bool(re.search("[a-z]", value))),
            ("d", bool(re.search("[0-9]", value))),
            ("p", not value.isalnum()),
        )
    )
    band = "XL" if len(value) > 490 else "L" if len(value) > 64 else "M" if len(value) >= 32 else "S"
    return f"{classes}/{band}/{'high' if _shannon_entropy(value) >= 4.2 else 'low'}"


# ── Finding every place a value stands ──────────────────────────────────


def _is_plain(char: str) -> bool:
    return char.isalnum() or char in "-_.~"  # neither JSON nor URL encoding changes these


def _unit(char: str) -> str:
    """One character of a value as raw text, inside (nested) JSON, or URL-encoded."""
    if _is_plain(char):
        return re.escape(char)
    code = f"{ord(char):02x}"
    hex_code = "".join(f"[{c}{c.upper()}]" if c.isalpha() else c for c in code)
    return rf"(?:\\*{re.escape(char)}|%(?:25)*{hex_code}|\\+u00{hex_code})"


_CUT_UNIT = re.compile(r"\\+(?:u[0-9a-fA-F]{0,3})?|%(?:25)*[0-9a-fA-F]?")


class _Needle:
    def __init__(self, ref: int, chosen: Selection) -> None:
        self.ref, self.placeholder = ref, chosen.placeholder
        units = [_unit(c) for c in chosen.value]
        head = chosen.value[:CUT_START_CHARS]
        self.full = re.compile("".join(units))
        self.head = re.compile("".join(units[:CUT_START_CHARS]))
        self.head_literal = head if all(map(_is_plain, head)) else None
        self.rest = [(re.compile(u), _is_plain(c)) for u, c in zip(units, chosen.value)][CUT_START_CHARS:]

    def may_stand_in(self, text: str) -> bool:
        return self.head_literal in text if self.head_literal else bool(self.head.search(text))

    def cut_start(self, text: str) -> int | None:
        """Where the value begins if the text ends before the value does."""
        for found in self.head.finditer(text):
            at = found.end()
            for unit, plain in self.rest:
                step = unit.match(text, at)
                if step is None:
                    if at == len(text) or (not plain and _CUT_UNIT.fullmatch(text, at)):
                        return found.start()
                    break
                at = step.end()
        return None


@dataclass
class Span:
    start: int
    end: int
    ref: int
    kind: str  # "value" or "cut"; the plan marks an unencoded value "exact"
    placeholder: str


class KnownValues:
    """The chosen values of one run. Lives in memory only."""

    def __init__(self, chosen: list[Selection]) -> None:
        self.chosen = chosen
        self.needles = [_Needle(ref, item) for ref, item in enumerate(chosen)]

    def candidates(self, text: str) -> list[_Needle]:
        return [needle for needle in self.needles if needle.may_stand_in(text)]

    def spans(self, text: str, needles: list[_Needle] | None = None) -> list[Span]:
        """Every place a value stands, merged where places overlap so no tail is left."""
        found: list[Span] = []
        for needle in self.needles if needles is None else needles:
            for match in needle.full.finditer(text):
                found.append(Span(match.start(), match.end(), needle.ref, "value", needle.placeholder))
            cut = needle.cut_start(text)
            if cut is not None:
                found.append(Span(cut, len(text), needle.ref, "cut", needle.placeholder))
        if not found:
            return []
        # The value may stand inside a longer secret the public rule sees as one: mask all of it.
        for wider in scrub_secrets(text).redactions:
            for span in found:
                if wider.start < span.end and span.start < wider.end:
                    span.start, span.end = min(span.start, wider.start), max(span.end, wider.end)
                    span.placeholder = wider.placeholder
        merged: list[Span] = []
        for span in sorted(found, key=lambda s: (s.start, -s.end, s.kind != "value")):
            if merged and span.start < merged[-1].end:
                merged[-1].end = max(merged[-1].end, span.end)
            else:
                merged.append(span)
        return merged


def _splice(text: str, spans) -> str:
    parts, cursor = [], 0
    for start, end, placeholder in spans:
        if not (cursor <= start < end <= len(text)) or not _PLACEHOLDER.fullmatch(placeholder):
            raise ScrubAtRestError("invalid plan span", reason="invalid-plan")
        parts += [text[cursor:start], placeholder]
        cursor = end
    return "".join([*parts, text[cursor:]])


# ── Reading ─────────────────────────────────────────────────────────────


def _encode(text: str) -> bytes:
    return text.encode("utf-8", "surrogateescape")


def _decode(raw: bytes) -> str:
    return raw.decode("utf-8", "surrogateescape")


def _sha(text: str) -> str:
    return hashlib.sha256(_encode(text)).hexdigest()


def _text_sql(column: str) -> str:
    # Bytes, so that text SQLite holds but UTF-8 does not allow survives a round trip.
    name = _quote(column)
    return f"CASE typeof({name}) WHEN 'text' THEN CAST({name} AS BLOB) END"


def _pages(conn, table, columns, keys, timing):
    """Rows in key order. Each page is its own read transaction and is cut off at the limit."""
    size, last = PAGE_ROWS, None
    key_sql = ",".join(map(_quote, keys))
    select = f"SELECT {key_sql},{','.join(map(_text_sql, columns))} FROM {_quote(table)}"
    marks = ",".join("?" for _ in keys)
    while True:
        where = "" if last is None else f" WHERE ({key_sql}) > ({marks})"
        started = time.monotonic()
        conn.set_progress_handler(lambda: time.monotonic() - started > PAGE_LIMIT_SECONDS, PAGE_LIMIT_CHECK_STEPS)
        try:
            rows = list(conn.execute(f"{select}{where} ORDER BY {key_sql} LIMIT ?", (*(last or ()), size)))
        except apsw.InterruptError:
            if size == 1:
                raise ScrubAtRestError("one row exceeds the read limit", reason="read-limit") from None
            size = max(1, size // 8)
            continue
        finally:
            conn.set_progress_handler(None)
        seconds = time.monotonic() - started
        timing["longest_read_seconds"] = round(max(timing.get("longest_read_seconds", 0.0), seconds), 3)
        size = max(1, size // 2) if seconds > PAGE_TARGET_SECONDS else min(PAGE_ROWS, size * 2)
        if not rows:
            return
        last = rows[-1][: len(keys)]
        yield [(row[: len(keys)], [None if raw is None else _decode(raw) for raw in row[len(keys) :]]) for row in rows]


def _scan(conn, timing, progress):
    for table, columns, _, keys in _tables(conn):
        rows = 0
        for page in _pages(conn, table, columns, keys, timing):
            rows += len(page)
            yield table, columns, keys, page
        if progress:
            progress(f"{table}: {rows} rows")


# ── Prepare ─────────────────────────────────────────────────────────────


def _is_identity(column: str) -> bool:
    return column == "id" or column.endswith("_id")


def _group(table: str, row: dict) -> str | None:
    """A chunk and its search documents change together or not at all."""
    if table == "chunks":
        return row.get("id")
    return row.get("chunk_id") if table in POINTER_COLUMN else None


def _json_stays_valid(old: str, new: str) -> bool:
    if not old.lstrip().startswith(("{", "[")):
        return True
    try:
        json.loads(old)
    except ValueError:
        return True
    try:
        json.loads(new)
    except ValueError:
        return False
    return True


class _Repeats:
    """Search documents repeat chunk text word for word; long repeats are worked on once.

    Holds 64-bit hashes only. ``verify`` reads everything and does not use this.
    """

    def __init__(self) -> None:
        self.seen: set[int] = set()

    def is_new(self, text: str) -> bool:
        return len(text) < 64 or hash(text) not in self.seen

    def add(self, text: str) -> None:
        if len(text) >= 64:
            self.seen.add(hash(text))


def _choose(conn, select, timing, progress):
    chosen: dict[str, Selection] = {}
    repeats = _Repeats()
    for _, _, _, page in _scan(conn, timing, progress):
        for _, texts in page:
            for text in texts:
                if text and len(text) >= 20 and repeats.is_new(text):
                    repeats.add(text)
                    for item in select(text):
                        chosen.setdefault(item.value, item)
    return KnownValues(list(chosen.values()))


def _plan_row(table, columns, keys, key, texts, known, needles, blocked, by_id):
    row = dict(zip(columns, texts))
    cells = {}
    for column, text in row.items():
        spans = known.spans(text, needles) if text else []
        if not spans:
            continue
        new = _splice(text, [(s.start, s.end, s.placeholder) for s in spans])
        # An id is what other rows point at, and broken JSON would break its reader.
        if _is_identity(column) or column in keys or not _json_stays_valid(text, new):
            blocked[f"{table}.{column}"] += len(spans)
            continue
        if known.spans(new):
            raise ScrubAtRestError("a value would remain after masking", reason="mask-incomplete")
        for s in spans:
            if text[s.start : s.end] == known.chosen[s.ref].value:
                s.kind = "exact"
        cells[column] = {
            "old": _sha(text),
            "new": _sha(new),
            "spans": [[s.start, s.end, s.ref, s.kind, s.placeholder] for s in spans],
        }
    if not cells:
        return None
    ident = {"id": row["id"]} if table in by_id and row.get("id") else {}
    return {"table": table, "key": dict(zip(keys, key)), "id": ident, "group": _group(table, row), "cells": cells}


def _prepare(path, kind, progress):
    timing: dict = {}
    started = time.monotonic()
    with ReadonlyStore(path) as store:
        known = _choose(store.conn, KINDS[kind], timing, progress)
        chosen_at = time.monotonic()
        rows, blocked = [], Counter()
        by_id = {
            table
            for table, *_ in _tables(store.conn)
            if [r[1] for r in store.conn.execute(f"PRAGMA table_info({_quote(table)})") if r[5]] == ["id"]
        }
        clean = _Repeats()
        if known.needles:
            for table, columns, keys, page in _scan(store.conn, timing, progress):
                # One search per value over the whole page; most pages hold nothing.
                fresh = [t for _, texts in page for t in texts if t and clean.is_new(t)]
                needles = known.candidates("\0".join(fresh))
                if not needles:
                    for text in fresh:
                        clean.add(text)
                    continue
                for key, texts in page:
                    row = _plan_row(table, columns, keys, key, texts, known, needles, blocked, by_id)
                    if row:
                        rows.append(row)
    where = path.stat()
    places, cuts, by_column = Counter(), Counter(), Counter()
    for row in rows:
        for column, cell in row["cells"].items():
            by_column[f"{row['table']}.{column}"] += len(cell["spans"])
            for _, _, ref, span_kind, _ in cell["spans"]:
                (cuts if span_kind == "cut" else places)[ref] += 1
    plan = {
        "format": PLAN_FORMAT,
        "kind": kind,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "db": {"path": str(path), "device": where.st_dev, "inode": where.st_ino},
        "values": [
            {
                "ref": ref,
                "provider": item.provider,
                "label": item.label_word,
                "shape": _shape(item.value),
                "places": places[ref],
                "cut_places": cuts[ref],
            }
            for ref, item in enumerate(known.chosen)
        ],
        "summary": {
            "rows": len(rows),
            "values": len(known.chosen),
            "places": sum(places.values()),
            "cut_places": sum(cuts.values()),
            "rows_by_table": dict(sorted(Counter(r["table"] for r in rows).items())),
            "places_by_column": dict(sorted(by_column.items())),
            "blocked_places_by_column": dict(sorted(blocked.items())),
            "choose_seconds": round(chosen_at - started, 1),
            "find_seconds": round(time.monotonic() - chosen_at, 1),
            **timing,
        },
        "rows": rows,
    }
    text = json.dumps(plan)
    if known.spans(text):
        raise ScrubAtRestError("plan would hold a value", reason="plan-holds-value")
    return plan, text


# ── Files ───────────────────────────────────────────────────────────────


def _write_private(path: Path, text: str) -> None:
    """Create a new 0600 file and make it durable before returning."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
        if hasattr(fcntl, "F_FULLFSYNC"):
            fcntl.fcntl(handle.fileno(), fcntl.F_FULLFSYNC)
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def _read_private(path: Path, expected_format: str) -> tuple[dict, str]:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, encoding="ascii") as handle:
        if stat.S_IMODE(os.fstat(handle.fileno()).st_mode) & 0o077:
            raise ScrubAtRestError("file must be mode 0600", reason="file-not-private")
        text = handle.read()
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if not isinstance(data, dict) or data.get("format") != expected_format:
        raise ScrubAtRestError("unknown file format", reason="invalid-file")
    return data, hashlib.sha256(text.encode("ascii")).hexdigest()


def _git(folder: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(folder), *args],
        capture_output=True,
        text=True,
        env={**maintenance._clean_git_env(), "LC_ALL": "C"},
        timeout=30,
    )


def _undo_target(undo_path: Path) -> Path:
    """Refuse any place where the old values could be committed."""
    path = Path(undo_path).expanduser().absolute()
    path = path.parent.resolve(strict=True) / path.name
    if os.path.lexists(path):
        raise ScrubAtRestError("undo file already exists", reason="undo-file-exists")
    inside = _git(path.parent, "rev-parse", "--is-inside-work-tree")
    if inside.returncode == 0:
        # Exit 0 is the only answer that means ignored; inside .git, or an error, refuses too.
        if inside.stdout.strip() != "true" or _git(path.parent, "check-ignore", "-q", str(path)).returncode != 0:
            raise ScrubAtRestError("undo file would be visible to git", reason="undo-path-not-ignored")
    elif "not a git repository" not in inside.stderr:
        raise ScrubAtRestError("cannot tell whether git sees the undo path", reason="undo-path-unknown")
    return path


# ── Writing ─────────────────────────────────────────────────────────────


def _is_live(path: Path) -> bool:
    return any(chunk_origin_wipe._same_file(path, live) for live in chunk_origin_wipe._live_db_candidates())


def _require_approval(path: Path, approval: str | None) -> bool:
    live = _is_live(path)
    if live and len((approval or "").strip()) < MIN_APPROVAL_CHARS:
        raise ScrubAtRestError("the live store needs a named approval", reason="live-approval-required")
    return live


@contextmanager
def _backup_lock(config):
    """Keep any backup from copying the store while it changes."""
    folder = Path(config.backup_staging_dir).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder / ".backup.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ScrubAtRestError("a backup is running", reason="backup-running") from None
        yield
    finally:
        os.close(fd)


def _read_cells(conn, row, where, params):
    table, columns = row["table"], list(row["cells"])
    rowid = "_rowid_" if "_rowid_" in row["key"] else "NULL"
    chunk = "chunk_id" if table in POINTER_COLUMN else "NULL"
    created = "created_at" if table in {"chunks", "_chunks_history"} else "NULL"
    found = list(
        conn.execute(
            f"SELECT {rowid},{chunk},{created},{','.join(map(_text_sql, columns))} FROM {_quote(table)} WHERE {where}",
            params,
        )
    )
    if len(found) != 1 or any(raw is None for raw in found[0][3:]):
        return None
    rowid, chunk_id, created_at, *raw = found[0]
    return rowid, chunk_id, created_at, {c: _decode(value) for c, value in zip(columns, raw)}


def _without_rowid(conn) -> set[str]:
    return {row[1] for row in conn.execute("PRAGMA table_list") if row[4]}


@dataclass
class _Located:
    row: dict
    where: str
    params: tuple
    rowid: int | None
    created_at: str | None
    texts: dict


def _locate(conn, row, expect):
    """Find a planned row by its id or key, and only if every cell has the expected hash."""
    table, columns = row["table"], list(row["cells"])
    places = []
    if row["id"]:  # survives a VACUUM, which may renumber rows
        places.append((" AND ".join(f"{_quote(c)}=?" for c in row["id"]), tuple(row["id"].values())))
    else:
        places.append((" AND ".join(f"{_quote(c)}=?" for c in row["key"]), tuple(row["key"].values())))
        if table in POINTER_COLUMN:  # the document moves when its chunk is edited
            moved = conn.execute(
                f"SELECT {POINTER_COLUMN[table]} FROM chunk_fts_rowids WHERE chunk_id=?", (row["group"],)
            ).fetchone()
            if moved and moved[0] is not None:
                places.append((f"{_quote('_rowid_')}=?", (moved[0],)))
    for where, params in places:
        found = _read_cells(conn, row, where, params)
        if found is None:
            continue
        rowid, chunk_id, created_at, texts = found
        if table in POINTER_COLUMN and chunk_id != row["group"]:
            continue
        if all(_sha(texts[c]) == row["cells"][c][expect] for c in columns):
            return _Located(row, where, params, rowid, created_at, texts)
    return None


def _locate_all(conn, rows, expect):
    """Split rows into those still as expected and those that changed, whole chunks at a time."""
    found = [(row, _locate(conn, row, expect)) for row in rows]
    broken = {row["group"] for row, at in found if at is None and row["group"] is not None}
    ready = [at for row, at in found if at is not None and row["group"] not in broken]
    skipped = [row for row, at in found if at is None or row["group"] in broken]
    return ready, skipped


class _WriteWatch:
    """Records every row SQLite changes and refuses any that was not announced."""

    def __init__(self, conn):
        if not hasattr(conn, "preupdate_hook"):
            raise ScrubAtRestError("cannot watch for unexpected writes", reason="write-watch-unavailable")
        self.conn, self.rows, self.unexpected, self.vectors = conn, set(), 0, False
        self.keyed = _without_rowid(conn)

    def __enter__(self):
        self.conn.preupdate_hook(self._changed)
        return self

    def __exit__(self, *_):
        self.conn.preupdate_hook(None)

    def _changed(self, event):
        table = event.table_name
        for parent in {name for name, _ in self.rows}:
            if table.startswith(parent + "_"):
                part = table[len(parent) + 1 :]
                if part in {"data", "idx", "config"}:
                    return
                if part in {"content", "docsize"}:
                    self.unexpected += (parent, event.rowid) not in self.rows
                    return
        if self.vectors and table.startswith("chunk_vectors_"):
            return
        # A table without rowids gives no row number here; the caller checks its count.
        known = (table, None if table in self.keyed else event.rowid) in self.rows
        self.unexpected += event.op != "UPDATE" or not known

    def check(self):
        if self.unexpected:
            raise ScrubAtRestError("a row outside the plan changed", reason="unexpected-write")


def _write_row(conn, watch, at: _Located, texts: dict, fields: dict) -> None:
    table = at.row["table"]
    watch.rows.add((table, at.rowid))
    sets = [f"{_quote(c)}=CAST(? AS TEXT)" for c in texts] + [f"{_quote(c)}=?" for c in fields]
    conn.execute(
        f"UPDATE {_quote(table)} SET {','.join(sets)} WHERE {at.where}",
        (*map(_encode, texts.values()), *fields.values(), *at.params),
    )
    if conn.changes() != 1:
        raise ScrubAtRestError("a planned row was not changed", reason="unexpected-write")
    watch.check()


def _read_vectors(store, chunk_id: str) -> dict[str, bytes]:
    found = {}
    for table in _VECTOR_TABLES:
        if table == "chunk_vectors_binary" and not store._binary_index_available:
            continue
        row = store.conn.execute(f"SELECT embedding FROM {table} WHERE chunk_id=?", (chunk_id,)).fetchone()
        if row:
            found[table] = bytes(row[0])
    return found


def _put_vectors(store, watch, chunk_id: str, vectors: dict[str, bytes]) -> None:
    """Make both vector tables hold exactly these rows for the chunk."""
    watch.vectors = True
    try:
        store._delete_chunk_vector(store.conn, chunk_id)
        for table, raw in vectors.items():
            value = "vec_bit(?)" if table == "chunk_vectors_binary" else "?"
            store.conn.execute(f"INSERT INTO {table}(chunk_id,embedding) VALUES(?,{value})", (chunk_id, raw))
    finally:
        watch.vectors = False


def _wal_files(path) -> list:
    """Which ``-wal`` and ``-shm`` stand beside the store right now."""
    found = []
    for suffix in ("-wal", "-shm"):
        try:
            found.append(os.stat(f"{path}{suffix}").st_ino)
        except FileNotFoundError:
            found.append(None)
    return found


@contextmanager
def _transaction(path, outcome):
    """One write transaction with triggers off: every copy is changed by its own planned row."""
    with WriterRuntimeStore(path) as store:
        _checkpoint(store)
        conn = store.conn
        conn.config(apsw.SQLITE_DBCONFIG_ENABLE_TRIGGER, 0)
        started = time.monotonic()
        conn.execute("BEGIN IMMEDIATE")
        files = _wal_files(path)
        try:
            with _WriteWatch(conn) as watch:
                yield store, watch
                watch.check()
                # Replaced files mean our lock no longer keeps others out and a commit would be lost.
                if None in files or _wal_files(path) != files:
                    raise ScrubAtRestError("the store's files were replaced", reason="store-files-replaced")
                conn.execute("COMMIT")
        except BaseException:
            if not conn.getautocommit():
                conn.execute("ROLLBACK")
            raise
        outcome["committed"] = True
        outcome["transaction_seconds"] = round(time.monotonic() - started, 3)
        try:
            _checkpoint(store)
            outcome["wal_truncated"] = True
        except Exception:
            outcome["wal_truncated"] = False  # the change is committed; a later checkpoint finishes


def _masked(at: _Located) -> dict[str, str]:
    new = {}
    for column, cell in at.row["cells"].items():
        new[column] = _splice(at.texts[column], [(s[0], s[1], s[4]) for s in cell["spans"]])
        if _sha(new[column]) != cell["new"]:
            raise ScrubAtRestError("plan does not match its own result", reason="invalid-plan")
    return new


def _embed(texts: list[str]) -> list[list[float]]:
    from .embeddings import get_embedding_model

    return get_embedding_model().embed_texts(texts)


def _new_vectors(path, plan) -> dict[str, list[float]]:
    """Vectors for the masked chunk text, computed before any service stops. Memory only."""
    with ReadonlyStore(path) as store:
        ready, _ = _locate_all(store.conn, plan["rows"], "old")
        texts = {
            at.row["group"]: _masked(at)["content"]
            for at in ready
            if _changes_chunk_text(at.row) and _read_vectors(store, at.row["group"])
        }
    if not texts:
        return {}
    try:
        vectors = _embed(list(texts.values()))
    except Exception as exc:
        raise ScrubAtRestError(
            f"could not embed the masked text ({type(exc).__name__})", reason="embedding-failed"
        ) from None
    return dict(zip(texts, vectors, strict=True))


def _changes_chunk_text(row) -> bool:
    return row["table"] == "chunks" and "content" in row["cells"]


def _values_in(ready) -> dict[str, str]:
    """The values themselves, read back from the old text for the undo file and verify."""
    return {
        str(ref): at.texts[column][start:end]
        for at in ready
        for column, cell in at.row["cells"].items()
        for start, end, ref, kind, _ in cell["spans"]
        if kind == "exact"
    }


def _derived(conn, at: _Located, content: str) -> dict:
    present = {row[1] for row in conn.execute(f"PRAGMA table_info({_quote(at.row['table'])})")}
    return {c: v for c, v in _content_fields(content, at.created_at).items() if c in present}


def _apply_plan(path, plan, plan_sha, undo_path, vectors, drop_vectors, approval, outcome):
    report = {"rows": Counter(), "vectors_replaced": 0, "vectors_removed": 0}
    with _transaction(path, outcome) as (store, watch):
        conn = store.conn
        ready, skipped = _locate_all(conn, plan["rows"], "old")
        if not ready:
            raise ScrubAtRestError("no planned row still has its planned text", reason="nothing-to-change")
        undo_rows = []
        for at in ready:
            table, new = at.row["table"], _masked(at)
            fields, old_fields = {}, {}
            if table in {"chunks", "_chunks_history"} and "content" in new:
                fields = _derived(conn, at, new["content"])
                names = ",".join(map(_quote, fields))
                old = conn.execute(f"SELECT {names} FROM {_quote(table)} WHERE {at.where}", at.params).fetchone()
                old_fields = dict(zip(fields, old))
            entry = {
                "table": table,
                "key": at.row["key"] if at.rowid is None else {"_rowid_": at.rowid},
                "id": at.row["id"],
                "group": at.row["group"],
                "cells": {c: {"old": at.row["cells"][c]["old"], "new": at.row["cells"][c]["new"]} for c in new},
                "texts": at.texts,
                "fields": old_fields,
            }
            _write_row(conn, watch, at, new, fields)
            if _changes_chunk_text(at.row):
                old_vectors = _read_vectors(store, at.row["group"])
                entry["vectors"] = {t: base64.b64encode(raw).decode("ascii") for t, raw in old_vectors.items()}
                if old_vectors:
                    vector = None if drop_vectors else vectors.get(at.row["group"])
                    watch.vectors = True
                    if vector is None:
                        # Stale is worse than missing: the pending-embed job only fills gaps.
                        store._delete_chunk_vector(conn, at.row["group"])
                        report["vectors_removed"] += 1
                    else:
                        store._upsert_chunk_vector(conn, at.row["group"], vector)
                        report["vectors_replaced"] += 1
                    watch.vectors = False
            undo_rows.append(entry)
            report["rows"][table] += 1
        for at in ready:
            again = _read_cells(conn, at.row, at.where, at.params)
            if again is None or any(_sha(again[3][c]) != cell["new"] for c, cell in at.row["cells"].items()):
                raise ScrubAtRestError("a masked row did not read back", reason="mask-incomplete")
        watch.check()
        undo = {
            "format": UNDO_FORMAT,
            "warning": UNDO_WARNING,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "db": plan["db"],
            "plan_sha256": plan_sha,
            "approval": approval,
            "value_count": len(plan["values"]),
            "values": _values_in(ready),
            "rows": undo_rows,
        }
        # Durable before the commit: there is never a masked store without its undo.
        _write_undo(undo_path, json.dumps(undo))
        outcome["undo_file_written"] = True
    report["skipped_rows"] = dict(sorted(Counter(row["table"] for row in skipped).items()))
    report["values_kept_for_verify"] = len(undo["values"])
    return report


def _write_undo(path, text):
    _write_private(path, text)


def _undo_rows(path, undo, outcome):
    report = {"rows": Counter(), "vectors_restored": 0}
    with _transaction(path, outcome) as (store, watch):
        ready, skipped = _locate_all(store.conn, undo["rows"], "new")
        for at in ready:
            _write_row(store.conn, watch, at, at.row["texts"], at.row["fields"])
            if "vectors" in at.row:
                vectors = {t: base64.b64decode(raw) for t, raw in at.row["vectors"].items()}
                _put_vectors(store, watch, at.row["group"], vectors)
                report["vectors_restored"] += bool(vectors)
            report["rows"][at.row["table"]] += 1
        for at in ready:
            again = _read_cells(store.conn, at.row, at.where, at.params)
            if again is None or any(_sha(again[3][c]) != cell["old"] for c, cell in at.row["cells"].items()):
                raise ScrubAtRestError("a restored row did not read back", reason="undo-incomplete")
        already = {id(at.row) for at in _locate_all(store.conn, skipped, "old")[0]}
    report["already_original_rows"] = len(already)
    report["skipped_rows"] = dict(sorted(Counter(r["table"] for r in skipped if id(r) not in already).items()))
    return report


# ── Commands ────────────────────────────────────────────────────────────


@contextmanager
def _value_free(outcome=None):
    """No SQLite message, SQL or stored text leaves through a log or an exception."""
    failure = None
    try:
        with value_free_sqlite_logging():
            yield
    except Exception as exc:
        failure = _failure(exc)
        failure.outcome = dict(outcome or {})
    if failure is not None:
        raise failure


def _dry_run(path, rows, expect):
    with ReadonlyStore(path) as store:
        ready, skipped = _locate_all(store.conn, rows, expect)
    return {
        "dry_run": True,
        "would_change_rows": dict(sorted(Counter(at.row["table"] for at in ready).items())),
        "would_skip_rows": dict(sorted(Counter(row["table"] for row in skipped).items())),
        "expect_rows": len(rows),
    }


def _write(path, rows, expect_rows, live, body):
    """Run a write under the existing locks, and under every live gate on the live store."""
    _require_expected_rows(expect_rows)
    if expect_rows != len(rows):
        raise ScrubAtRestError("expected row count mismatch", reason="expected-row-count-mismatch")
    with maintenance._maintenance_lock(path):
        if _is_live(path) != live:
            raise ScrubAtRestError("the target became the live store", reason="live-approval-required")
        if not live:
            return body()
        config = maintenance.MaintenanceConfig(db_path=path, backup_reuse_max_age_hours=24)
        with _backup_lock(config):
            return _guarded_window(config, body)


def prepare(db_path: Path, plan_path: Path, *, kind: str = "credentials", progress=None) -> dict:
    """Read-only. Writes the plan file and returns its counts."""
    with _value_free():
        if kind not in KINDS:
            raise ScrubAtRestError("unknown kind", reason="unknown-kind")
        plan_path = Path(plan_path).expanduser().absolute()
        plan_path.parent.resolve(strict=True)  # before the long scan, not after it
        if os.path.lexists(plan_path):
            raise ScrubAtRestError("plan file already exists", reason="plan-file-exists")
        path = _runtime_path(Path(db_path).expanduser().resolve(strict=True))
        plan, text = _prepare(path, kind, progress)
        _write_private(plan_path, text)
        shapes = Counter((v["provider"], v["label"], v["shape"]) for v in plan["values"])
        return {
            **plan["summary"],
            "plan": str(plan_path),
            "value_shapes": [
                {"provider": p, "label": word, "shape": shape, "values": n}
                for (p, word, shape), n in sorted(shapes.items())
            ],
        }


def apply_plan(
    db_path: Path,
    plan_path: Path,
    undo_path: Path,
    *,
    apply: bool = False,
    live_approval: str | None = None,
    expect_rows: int | None = None,
    drop_vectors: bool = False,
) -> dict:
    """Mask the planned rows. Without ``apply`` it only reports what would change."""
    outcome = {"committed": False, "undo_file_written": False}
    with _value_free(outcome):
        path = _runtime_path(Path(db_path).expanduser().resolve(strict=True))
        plan, plan_sha = _read_private(Path(plan_path).expanduser(), PLAN_FORMAT)
        where = path.stat()
        if (plan["db"]["device"], plan["db"]["inode"]) != (where.st_dev, where.st_ino):
            raise ScrubAtRestError("the plan was made for another file", reason="plan-db-mismatch")
        undo_file = _undo_target(undo_path)
        if not apply:
            return _dry_run(path, plan["rows"], "old")
        live = _require_approval(path, live_approval)
        if plan["summary"]["blocked_places_by_column"]:
            raise ScrubAtRestError("a value stands where it cannot be masked", reason="blocked-places")
        if live:
            _live_requirements(maintenance.MaintenanceConfig(db_path=path, backup_reuse_max_age_hours=24))
        vectors = {} if drop_vectors else _new_vectors(path, plan)
        started = time.monotonic()
        report = _write(
            path,
            plan["rows"],
            expect_rows,
            live,
            lambda: _apply_plan(path, plan, plan_sha, undo_file, vectors, drop_vectors, live_approval, outcome),
        )
        return {
            "dry_run": False,
            **outcome,
            **report,
            "complete": not report["skipped_rows"],
            "window_seconds": round(time.monotonic() - started, 3),
            "undo_file": str(undo_file),
            "undo_file_warning": UNDO_WARNING,
        }


def undo(
    db_path: Path,
    undo_path: Path,
    *,
    apply: bool = False,
    live_approval: str | None = None,
    expect_rows: int | None = None,
) -> dict:
    """Restore the rows in an undo file that still hold the masked text."""
    outcome = {"committed": False}
    with _value_free(outcome):
        path = _runtime_path(Path(db_path).expanduser().resolve(strict=True))
        data, _ = _read_private(Path(undo_path).expanduser(), UNDO_FORMAT)
        if not apply:
            return _dry_run(path, data["rows"], "new")
        live = _require_approval(path, live_approval)
        started = time.monotonic()
        report = _write(path, data["rows"], expect_rows, live, lambda: _undo_rows(path, data, outcome))
        return {
            "dry_run": False,
            **outcome,
            **report,
            "complete": not report["skipped_rows"],
            "window_seconds": round(time.monotonic() - started, 3),
            "undo_file_warning": UNDO_WARNING,
        }


def _encoded_forms(value: str) -> set[str]:
    """Spelled-out forms for verify, so that it does not share the masking matcher."""
    forms = {value, json.dumps(value)[1:-1]}
    forms |= {value.replace("/", "\\" * n + "/") for n in (1, 2, 3)}
    url = quote(value, safe="")
    forms |= {url, re.sub("%..", lambda m: m[0].lower(), url), quote(url, safe="")}
    return forms


def _count_left(text: str, forms: dict[str, set[str]]) -> tuple[int, int]:
    whole = cut = 0
    for spelled in forms.values():
        whole += sum(text.count(form) for form in spelled)
        cut += any(
            text.endswith(form[:size])
            for form in spelled
            for size in range(CUT_START_CHARS, min(len(form), len(text) + 1))
        )
    return whole, cut


def verify(db_path: Path, undo_path: Path, *, progress=None) -> dict:
    """Read-only. Count places where a value, or the cut-off start of one, still stands."""
    with _value_free():
        path = _runtime_path(Path(db_path).expanduser().resolve(strict=True))
        data, _ = _read_private(Path(undo_path).expanduser(), UNDO_FORMAT)
        forms = {value: _encoded_forms(value) for value in data["values"].values()}
        heads = {form[:CUT_START_CHARS] for spelled in forms.values() for form in spelled}
        whole, cut, timing, rows = Counter(), Counter(), {}, 0
        started = time.monotonic()
        with ReadonlyStore(path) as store:
            for table, columns, _, page in _scan(store.conn, timing, progress):
                rows += len(page)
                joined = "\0".join(t for _, texts in page for t in texts if t)
                if not any(head in joined for head in heads):
                    continue
                for _, texts in page:
                    for column, text in zip(columns, texts):
                        if text and any(head in text for head in heads):
                            left, start = _count_left(text, forms)
                            whole[f"{table}.{column}"] += left
                            cut[f"{table}.{column}"] += start
        unchecked = data["value_count"] - len(forms)
        left = +whole, +cut
        return {
            "clean": not any(left) and unchecked == 0,
            "values_checked": len(forms),
            "values_not_in_undo_file": unchecked,
            "rows_read": rows,
            "places_left": dict(sorted(left[0].items())),
            "cut_places_left": dict(sorted(left[1].items())),
            "seconds": round(time.monotonic() - started, 1),
            **timing,
        }
