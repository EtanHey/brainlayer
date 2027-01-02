"""Real-time indexer for Claude Code hooks.

Correlates user prompts (UserPromptSubmit) with assistant responses (Stop)
and stores paired chunks in BrainLayer's SQLite database.

Architecture:
  - capture_prompt(): called by UserPromptSubmit hook, holds prompt in memory
  - index_response(): called by Stop hook, pairs with pending prompt, stores chunk
  - record_chapter(): called by PostCompact hook, creates chapter boundary
  - cleanup_stale_prompts(): evicts prompts older than max_age_seconds

Designed to swap backend from direct DB to BrainBar socket when it merges.
"""

import hashlib
import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from ..chunk_write import insert_canonical_chunk, sqlite_text
from ..note_project import repository_project
from ..number_mask import MASKED_FIELDS_KEY, masked_fields
from ..pipeline.secret_scrub import scrub_for_storage
from ..queue_io import enqueue_hook_chunk, get_queue_dir

logger = logging.getLogger(__name__)


class RealtimeIndexer:
    """Correlates prompts with responses and stores indexed chunks."""

    def __init__(self, db_path: str | None = None, queue_dir: str | None = None):
        self.db_path = db_path
        self.queue_dir = queue_dir or str(get_queue_dir())
        self.pending_prompts: dict[str, dict] = {}
        self._db: sqlite3.Connection | None = None
        self._init_db()

    def _init_db(self):
        """Open database and ensure schema exists."""
        if not self.db_path:
            return
        try:
            self._db = sqlite3.connect(self.db_path)
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA busy_timeout = 5000")
            self._db.execute("PRAGMA synchronous = NORMAL")
            self._create_schema()
        except Exception as exc:
            logger.warning("Failed to open DB at %s: %s", self.db_path, exc)
            self._db = None

    def _create_schema(self):
        """Create tables if they don't exist."""
        if not self._db:
            return
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                project TEXT,
                content_type TEXT DEFAULT 'assistant_text',
                importance INTEGER DEFAULT 5,
                source TEXT DEFAULT 'realtime',
                chapter_id INTEGER,
                is_orphaned INTEGER NOT NULL DEFAULT 0,
                created_at TEXT DEFAULT (datetime('now')),
                UNIQUE(session_id, content_hash)
            );

            CREATE TABLE IF NOT EXISTS chapters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                chapter_index INTEGER NOT NULL,
                compact_summary TEXT NOT NULL,
                trigger TEXT NOT NULL,
                created_at TEXT DEFAULT (datetime('now')),
                UNIQUE(session_id, chapter_index)
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                content,
                content='chunks',
                content_rowid='rowid'
            );

            CREATE TRIGGER IF NOT EXISTS chunks_fts_insert AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, content)
                VALUES (new.rowid, new.content);
            END;
        """)
        self._db.commit()

    # MARK: - Prompt capture (UserPromptSubmit)

    def capture_prompt(self, session_id: str, prompt_text: str, cwd: str):
        """Store a pending prompt in memory, keyed by session_id."""
        self.pending_prompts[session_id] = {
            "text": prompt_text,
            "cwd": cwd,
            "timestamp": time.time(),
        }

    # MARK: - Response indexing (Stop)

    def index_response(
        self,
        session_id: str,
        response_text: str,
        cwd: str,
    ) -> str | None:
        """Pair response with pending prompt and store as a chunk.

        Returns chunk_id if stored, None if deduped or failed.
        """
        # Retrieve and clear pending prompt
        pending = self.pending_prompts.pop(session_id, None)
        prompt_text = pending["text"] if pending else None

        # Build content: prompt + response paired
        if prompt_text:
            content = f"User: {prompt_text}\n\nAssistant: {response_text}"
        else:
            content = f"Assistant: {response_text}"

        # Scrub and mask once before deriving id_digest/chunk_id so a masked
        # personal number cannot be guessed back from the row id or id_digest,
        # and so direct and queued writes agree on the same chunk identity.
        clean_content, scrub_metadata = scrub_for_storage(content)
        clean_content = sqlite_text(clean_content)

        # Truncated digest that NAMES the chunk (id suffix + queue key). It is not
        # a content hash: the content_hash column is filled by the canonical
        # contract in chunk_write, which is the single scheme for that column.
        already_masked = masked_fields("content").get(MASKED_FIELDS_KEY)
        id_digest = hashlib.sha256((clean_content if already_masked else content).encode()).hexdigest()[:16]
        chunk_id = f"rt-{session_id[:8]}-{id_digest}"
        project = self._extract_project(cwd)
        created_at = datetime.now(timezone.utc).isoformat()

        # The canonical VectorStore schema must flow through the queue/drain path
        # so drain can serialize writes and populate chunk_vectors.
        if self._db and self._can_insert_directly():
            try:
                cursor = self._insert_realtime_chunk(
                    chunk_id=chunk_id,
                    session_id=session_id,
                    content=clean_content,
                    id_digest=id_digest,
                    project=project,
                    source_file=cwd,
                    created_at=created_at,
                    scrub_metadata=scrub_metadata,
                    numbers_masked=already_masked,
                )
                if cursor.fetchone()[0] == 0:
                    # INSERT OR IGNORE skipped — duplicate
                    return None
                self._db.commit()
                return chunk_id
            except Exception as exc:
                logger.warning("DB write failed: %s", exc)
                self._write_to_queue(
                    session_id,
                    clean_content,
                    id_digest,
                    project,
                    chunk_id=chunk_id,
                    source_file=cwd,
                    created_at=created_at,
                    metadata=scrub_metadata,
                    numbers_masked=already_masked,
                )
                return None
        else:
            self._write_to_queue(
                session_id,
                clean_content,
                id_digest,
                project,
                chunk_id=chunk_id,
                source_file=cwd,
                created_at=created_at,
                metadata=scrub_metadata,
                numbers_masked=already_masked,
            )
            return None

    # MARK: - Chapter boundaries (PostCompact)

    def record_chapter(
        self,
        session_id: str,
        compact_summary: str,
        trigger: str,
    ) -> int | None:
        """Create a chapter boundary from a PostCompact event.

        Returns chapter ID if created, None if failed.
        """
        if not self._db:
            return None

        # Get next chapter index for this session
        row = self._db.execute(
            "SELECT COALESCE(MAX(chapter_index), -1) + 1 FROM chapters WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        next_index = row[0] if row else 0

        try:
            from ..number_mask import mask_chapter
            from ..pipeline.secret_scrub import scrub_secrets

            compact_summary = scrub_secrets(compact_summary).text
            trigger = scrub_secrets(trigger).text
            compact_summary, trigger = mask_chapter(compact_summary, trigger)
            cursor = self._db.execute(
                """INSERT INTO chapters (session_id, chapter_index, compact_summary, trigger)
                   VALUES (?, ?, ?, ?)""",
                (session_id, next_index, compact_summary, trigger),
            )
            self._db.commit()
            return cursor.lastrowid
        except Exception as exc:
            logger.warning("Chapter creation failed: %s", exc)
            return None

    # MARK: - Stale prompt cleanup

    def cleanup_stale_prompts(self, max_age_seconds: int = 300):
        """Evict pending prompts older than max_age_seconds."""
        now = time.time()
        stale = [sid for sid, data in self.pending_prompts.items() if now - data["timestamp"] > max_age_seconds]
        for sid in stale:
            del self.pending_prompts[sid]
        if stale:
            logger.info("Evicted %d stale prompts", len(stale))

    # MARK: - Helpers

    @staticmethod
    def _extract_project(cwd: str) -> str:
        """Extract project name from working directory path."""
        return repository_project(cwd) or Path(cwd.rstrip("/")).name

    def _chunk_columns(self) -> set[str]:
        if not self._db:
            return set()
        return {row[1] for row in self._db.execute("PRAGMA table_info(chunks)")}

    def _can_insert_directly(self) -> bool:
        columns = self._chunk_columns()
        return "chunk_id" in columns and "session_id" in columns

    def _insert_realtime_chunk(
        self,
        *,
        chunk_id: str,
        session_id: str,
        content: str,
        id_digest: str,
        project: str,
        source_file: str,
        created_at: str,
        scrub_metadata: dict[str, object] | None = None,
        numbers_masked: list[str] | None = None,
    ) -> sqlite3.Cursor:
        if not self._db:
            raise RuntimeError("database is not open")
        columns = self._chunk_columns()
        metadata: dict[str, object] = {"session_id": session_id, "id_digest": id_digest}
        if scrub_metadata:
            metadata.update(scrub_metadata)
        payload: dict[str, object] = {
            "id": chunk_id,
            "content": content,
            "metadata": metadata,
            "source_file": source_file,
            "project": project,
            "content_type": "assistant_text",
            "value_type": "high",
            "char_count": len(content),
            "source": "realtime",
            "created_at": created_at,
            "conversation_id": session_id,
        }
        if numbers_masked is not None:
            payload[MASKED_FIELDS_KEY] = numbers_masked
        if "chunk_id" in columns:
            payload["chunk_id"] = chunk_id
        if "session_id" in columns:
            payload["session_id"] = session_id
        insert_canonical_chunk(self._db, payload, on_conflict="ignore")
        return self._db.execute("SELECT changes()")

    def _write_to_queue(
        self,
        session_id: str,
        content: str,
        content_hash: str,
        project: str,
        *,
        chunk_id: str | None = None,
        source_file: str | None,
        created_at: str,
        metadata: dict[str, object] | None = None,
        numbers_masked: list[str] | None = None,
    ):
        """Fallback: write to queue directory when DB is unavailable."""
        if not self.queue_dir:
            return
        enqueue_hook_chunk(
            session_id=session_id,
            content=content,
            chunk_id=chunk_id,
            content_hash=content_hash,
            project=project,
            source_file=source_file,
            created_at=created_at,
            metadata=metadata or None,
            numbers_masked=numbers_masked,
            queue_dir=Path(self.queue_dir),
        )

    def close(self):
        """Close the database connection."""
        if self._db:
            self._db.close()
            self._db = None
