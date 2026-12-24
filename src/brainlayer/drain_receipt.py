"""Remember what the last queue transaction stored, so it is never applied a second time.

The drain commits a transaction and then shortens or removes the queue files it took events from. A
kill or a failed file write between the two leaves events in the queue that the store already has.
Applying them again adds no row, but it raises `seen_count` and writes a second audit entry.

So before the commit the drain writes a small note beside the queue: which files it took events from
and which of their events must stay. The same transaction puts the note's random number in the
store's `user_version`, a header field that SQLite leaves to applications and that BrainLayer uses
for nothing else. If the two numbers match, the commit happened and only the files are left to
finish. If they differ, it did not, and the events are still to be applied.

The note is not synced to disk, because the write lock is held while it is written. After a power
cut it can be missing or older than the store. The events are then applied again, never dropped.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections.abc import Callable
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

import apsw

NOTE_NAME = ".drain-committed.json"


def queue_file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def taken_file(path: Path, digest: str, keep: list[int], markers: list[dict[str, Any]]) -> dict[str, Any]:
    """One queue file of a transaction: its bytes, the events to leave in it, in order, and the
    fallback notes to mark as stored once the file is finished."""
    return {"name": path.name, "sha256": digest, "keep": keep, "markers": markers}


class DrainReceipt:
    """Use only while holding the queue lock; one transaction is open at a time."""

    def __init__(self, queue_dir: Path, finish_file: Callable[[Path, list[int]], bool], mark: Callable[[list], None]):
        self._queue_dir = queue_dir
        self._note = queue_dir / NOTE_NAME
        self._finish_file = finish_file
        self._mark = mark
        self._new: list[dict[str, Any]] = []
        self._stored: list[dict[str, Any]] = []

    @property
    def waiting(self) -> set[str]:
        """Names of files whose taken events are stored but which could not be rewritten yet."""
        return {taken["name"] for taken in self._stored}

    def settle(self, db_path: Path, connect: Callable[[Path], apsw.Connection]) -> None:
        """Finish what an earlier process or cycle committed but did not clean up."""
        try:
            note = json.loads(self._note.read_text(encoding="utf-8"))
            number, new, stored = int(note["number"]), list(note["new"]), list(note["stored"])
        except FileNotFoundError:
            return
        except (ValueError, KeyError, TypeError):  # torn by a power cut: nothing in it can be trusted
            number, new, stored = 0, [], []
        if new and db_path.exists():
            with closing(connect(db_path)) as conn:
                if conn.execute("PRAGMA user_version").fetchone()[0] == number:
                    stored += new
        self._stored = stored
        self._clean()

    def record(self, conn: apsw.Connection, taken: list[dict[str, Any]]) -> None:
        """Call inside the transaction, as its last step before COMMIT."""
        number = secrets.randbelow(2**31 - 1) + 1
        temporary = self._note.with_suffix(".tmp")
        temporary.write_text(json.dumps({"number": number, "new": taken, "stored": self._stored}), encoding="utf-8")
        os.replace(temporary, self._note)
        conn.execute(f"PRAGMA user_version = {number}")
        self._new = taken

    def committed(self) -> None:
        """Call after COMMIT: shorten or remove the files the transaction took events from."""
        self._stored += self._new
        self._new = []
        self._clean()

    def _clean(self) -> None:
        self._stored = [taken for taken in self._stored if not self._finish(taken)]
        if not self._stored:
            with suppress(OSError):  # a left-over note is harmless: its files no longer match it
                os.unlink(self._note)

    def _finish(self, taken: dict[str, Any]) -> bool:
        path = self._queue_dir / taken["name"]
        try:
            unfinished = queue_file_digest(path) == taken["sha256"]
        except FileNotFoundError:
            unfinished = False
        except OSError:
            return False
        if unfinished and not self._finish_file(path, taken["keep"]):
            return False
        self._mark(taken["markers"])
        return True
