"""New indexing pipeline using sqlite-vec and sentence-transformers."""

import logging
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, List, Optional

import apsw

from .agent_provenance import is_hidden_source_class, resolve_source_class
from .claude_paths import extract_claude_conversation_id as _extract_claude_conversation_id
from .dedupe import find_duplicate, normalized_exact_hash
from .embeddings import EmbeddedChunk, embed_chunks
from .hotlane_budget import BACKLOG_MAX_WAIT_S, backlog_yield_reason
from .number_mask import masked_fields
from .pipeline.chunk import Chunk
from .pipeline.secret_scrub import scrub_for_storage
from .runtime_store import ReadonlyStore, open_writer_store
from .system_prompt_guard import looks_like_system_prompt
from .vector_store import IndexDeadlineExceeded, VectorStore

logger = logging.getLogger(__name__)

from .paths import get_db_path


def _scrubbed_chunk(chunk: Chunk, *, numbers: bool = True) -> Chunk:
    content, metadata = scrub_for_storage(chunk.content, chunk.metadata, numbers=numbers)
    if content == chunk.content and metadata == chunk.metadata:
        return chunk
    return replace(chunk, content=content, metadata=metadata, char_count=len(content))


_sleep = time.sleep


class IndexLoadDeferred(Exception):
    """Leave this batch unconsumed without counting a file failure."""


@dataclass
class CalendarEmbeddings:
    db_path: Path
    max_load: float
    checked: int = 0
    current: int = 0
    watcher: int = 0
    next_turn: float = field(default_factory=lambda: time.monotonic() + BACKLOG_MAX_WAIT_S)
    pending: deque = field(default_factory=deque)

    def yield_reason(self):
        reason = backlog_yield_reason(self.db_path, self.max_load)
        if reason == "high load" and time.monotonic() >= self.next_turn:
            return ""
        return reason

    def files(self, paths, deadline):
        # Scan every file once. Only reparse a deferred file when a batch can run.
        yield from enumerate(paths)
        while self.pending:
            reason = self.yield_reason()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise IndexLoadDeferred(reason or "work deadline")
            if reason:
                _sleep(min(30, remaining))
            else:
                yield self.pending.popleft()

    def needs_vector(self, store: VectorStore, row: dict) -> bool:
        # This is only a hint. Never skip an upsert or carry a canonical id
        # across BEGIN IMMEDIATE. A lost hit leaves hotlane a vectorless row.
        self.checked += 1
        conn = store.conn
        target = row["id"]
        # Avoid running the near-match search twice on new text. The runtime
        # schema guarantees this index. Hash equality alone is insufficient
        # (normalization drops stop words, and aliases can take precedence).
        if (
            not row["allow_duplicate"]
            and conn.execute(
                "SELECT 1 FROM chunks INDEXED BY idx_chunks_dedupe_hash WHERE dedupe_hash=? LIMIT 1",
                (normalized_exact_hash(row["content"]),),
            ).fetchone()
        ):
            hit, _ = find_duplicate(
                conn,
                chunk_id=target,
                content=row["content"],
                created_at=row["created_at"],
                project=row["project"],
                alias_project=row.get("alias_project"),
                content_type=row["content_type"],
                hidden=is_hidden_source_class(row["source_class"]),
                exclude_sources=("t3",),
                exact_only=True,
            )
            if hit is not None:
                target = hit.canonical_chunk_id
        current = conn.execute(
            """SELECT c.source FROM chunks c JOIN chunk_vectors_rowids r ON r.id=c.id
               WHERE c.id=? AND c.content=? AND c.archived_at IS NULL
               AND c.superseded_by IS NULL AND c.aggregated_into IS NULL""",
            (target, row["content"]),
        ).fetchone()
        if current is None:
            return True
        self.current += 1
        self.watcher += int(current[0] == "realtime_watcher")
        return False


def index_chunks_to_sqlite(
    chunks: List[Chunk],
    source_file: str,
    project: Optional[str] = None,
    db_path: Path | None = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
    deadline_monotonic: float | None = None,
    store: VectorStore | None = None,
    precomputed_embeddings: list[EmbeddedChunk] | None = None,
    defer_embedding: bool = False,
    start_position: int = 0,
    on_skipped_empty: Callable[[int], None] | None = None,
    on_rejected: Callable[[int], None] | None = None,
    on_busy: Callable[[BaseException], None] | None = None,
    on_timing: Callable[[str, float], None] | None = None,
    on_phase: Callable[[str], None] | None = None,
    numbers_masked: bool = False,
    calendar_embeddings: CalendarEmbeddings | None = None,
    alias_project: str | None = None,
    codex_resume: Callable[[list[dict]], set[str]] | None = None,
) -> int:
    """Index chunks to sqlite-vec database.

    ``numbers_masked`` says the caller already ran ``_scrubbed_chunk`` on them.

    ``on_busy`` admits a busy rollback: it waits and returns to retry the same
    upsert with the embeddings already computed, or raises to end the attempt.

    ``defer_embedding`` writes the rows with no vector and never loads the
    embedding model. ``upsert_chunks`` drops a stale vector when the embedding
    input changed, and the hotlane's backlog lane embeds every vectorless row.
    """
    if defer_embedding and precomputed_embeddings is not None:
        raise ValueError("defer_embedding and precomputed_embeddings are mutually exclusive")
    if not chunks:
        return 0

    filtered_chunks = [
        chunk
        for chunk in chunks
        if not chunk.metadata.get("is_system_prompt") and not looks_like_system_prompt(chunk.content)
    ]

    filtered_count = len(chunks) - len(filtered_chunks)
    if filtered_count:
        logger.info("Skipping %s system prompt chunks from %s", filtered_count, source_file)

    if not filtered_chunks:
        return 0

    # Scrub before embedding, so the vector, the stored row, its FTS copy and
    # its content hash are all computed from the same scrubbed text.
    filtered_chunks = [_scrubbed_chunk(chunk, numbers=not numbers_masked) for chunk in filtered_chunks]
    # Keep positions in the original admission list: calendar checkpoints count
    # consumed inputs, including empty chunks, rather than only surviving rows.
    positions = [i for i, chunk in enumerate(filtered_chunks, start=start_position) if chunk.content.strip()]
    admitted_chunks = [chunk for chunk in filtered_chunks if chunk.content.strip()]
    skipped_empty = len(filtered_chunks) - len(admitted_chunks)
    if skipped_empty:
        logger.info("Index admission skipped_empty_chunks=%s source_file=%s", skipped_empty, source_file)
        if on_skipped_empty is not None:
            on_skipped_empty(skipped_empty)
    filtered_chunks = admitted_chunks
    if not filtered_chunks:
        return 0

    # Intentional rejection consumes input positions, including an entirely rejected batch.
    from .ingest_guard import reject_recursive_mcp_output

    admitted_indices = []
    for i, chunk in enumerate(filtered_chunks):
        try:
            reject_recursive_mcp_output(chunk.content, chunk_id=chunk.metadata.get("chunk_id"), source_file=source_file)
        except ValueError:
            continue
        admitted_indices.append(i)
    rejected = len(filtered_chunks) - len(admitted_indices)
    if rejected:
        if on_rejected is not None:
            on_rejected(rejected)
        if precomputed_embeddings is not None:
            if len(precomputed_embeddings) != len(filtered_chunks) or any(
                ec.chunk != c for ec, c in zip(precomputed_embeddings, filtered_chunks)
            ):
                raise ValueError("embeddings do not match admitted scrubbed chunks completely and in order")
            precomputed_embeddings = [precomputed_embeddings[i] for i in admitted_indices]
        positions = [positions[i] for i in admitted_indices]
        filtered_chunks = [filtered_chunks[i] for i in admitted_indices]
        if not filtered_chunks:
            return 0

    # Generate embeddings
    def embedding_progress(completed: int, total: int) -> None:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            raise IndexDeadlineExceeded(processed_count=0)
        if on_progress is not None:
            on_progress(completed, total)

    # Try to get timestamp from a text source (first JSONL message). SQLite
    # adapters already put timestamps in chunk metadata; opening a live DB as
    # JSONL would wastefully read binary data and can block on a large file.
    created_at = None
    if Path(source_file).suffix.lower() not in {".sqlite", ".db"}:
        try:
            import json as _json

            with open(source_file) as _f:
                for _line in _f:
                    _line = _line.strip()
                    if not _line:
                        continue
                    _data = _json.loads(_line)
                    if "timestamp" in _data:
                        created_at = _data["timestamp"]
                        break
        except Exception as e:
            logger.debug("Could not extract timestamp from %s: %s", source_file, e)
    if not created_at:
        from datetime import datetime, timezone

        created_at = datetime.now(timezone.utc).isoformat()

    # Derive conversation_id: prefer session_id from chunk metadata,
    # fall back to the JSONL filename stem (which is the session UUID).
    file_stem = Path(source_file).stem
    claude_conversation_id = _extract_claude_conversation_id(source_file)

    # Prepare data for vector store
    chunk_data = []

    for i, chunk in zip(positions, filtered_chunks):
        metadata = dict(chunk.metadata)

        chunk_id = metadata.get("chunk_id") or f"{source_file}:{i}"
        conversation_id = metadata.get("conversation_id") or metadata.get("session_id") or file_stem
        if claude_conversation_id:
            metadata["claude_conversation_id"] = claude_conversation_id

        chunk_data.append(
            {
                "id": chunk_id,
                "content": chunk.content,
                "metadata": metadata,
                "source_file": source_file,
                "project": metadata.get("project") or project,
                **({"alias_project": alias_project} if alias_project and not metadata.get("project") else {}),
                "content_type": chunk.content_type.value,
                "value_type": chunk.value.value,
                "char_count": chunk.char_count,
                "created_at": metadata.get("created_at") or created_at,
                "conversation_id": conversation_id,
                "position": i,
                "sender": metadata.get("sender"),
                "source": metadata.get("source", "claude_code"),
                "provenance_class": metadata.get("provenance_class"),
                "source_class": resolve_source_class(
                    source_file,
                    supplied_source_class=metadata.get("source_class"),
                    provenance_class=metadata.get("provenance_class"),
                    source=metadata.get("source", "claude_code"),
                ),
                "source_uri": metadata.get("source_uri"),
                "allow_duplicate": metadata.get("allow_duplicate", False),
                **masked_fields("content"),
            }
        )

    # Only directory imports opt in. Compare the complete admitted batch after
    # scrubbing and ID assignment, before embedding even the first missing row.
    if codex_resume is not None:
        existing = codex_resume(chunk_data)
        keep = [i for i, row in enumerate(chunk_data) if row["id"] not in existing]
        if not keep:
            return 0
        chunk_data = [chunk_data[i] for i in keep]
        filtered_chunks = [filtered_chunks[i] for i in keep]

    indices = list(range(len(filtered_chunks)))
    if defer_embedding:
        indices = []
    elif calendar_embeddings is not None:
        if store is None or precomputed_embeddings is not None:
            raise ValueError("calendar embedding requires the shared store and no precomputed vectors")
        indices = []
        for i, row in enumerate(chunk_data):
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                raise IndexDeadlineExceeded(processed_count=0)
            if calendar_embeddings.needs_vector(store, row):
                indices.append(i)
        if indices:
            reason = calendar_embeddings.yield_reason()
            # The last lookup can itself use up the remaining work budget.
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                raise IndexDeadlineExceeded(processed_count=0)
            if reason:
                raise IndexLoadDeferred(reason)
            calendar_embeddings.next_turn = time.monotonic() + BACKLOG_MAX_WAIT_S

    pending = [filtered_chunks[i] for i in indices]
    embedded_chunks = precomputed_embeddings
    if embedded_chunks is None:
        embedded_chunks = (
            embed_chunks(
                pending,
                on_progress=embedding_progress if deadline_monotonic is not None else on_progress,
                **({"on_timing": on_timing, "on_phase": on_phase} if on_timing or on_phase else {}),
            )
            if pending
            else []
        )
    # Validate the complete ordered subset before restoring the input positions.
    if len(embedded_chunks) != len(pending) or any(ec.chunk != chunk for ec, chunk in zip(embedded_chunks, pending)):
        raise ValueError("embeddings do not match admitted scrubbed chunks completely and in order")
    embeddings = [None] * len(filtered_chunks)
    for i, ec in zip(indices, embedded_chunks):
        embeddings[i] = ec.embedding

    # A complete CLI index run injects one shared runtime store. Standalone
    # callers still get one bounded runtime open for this adapter invocation.
    def upsert(writer):
        # upsert_chunks commits bounded sub-batches, and a busy rollback keeps the
        # committed prefix. Retry only the uncommitted suffix: replaying a durable
        # row would re-merge it (seen_count, alias and audit rows) as a new sighting.
        offset = committed = 0
        while True:
            try:
                if on_phase:
                    on_phase("write")
                started = time.perf_counter()
                try:
                    return committed + writer.upsert_chunks(
                        chunk_data[offset:], embeddings[offset:], deadline_monotonic=deadline_monotonic
                    )
                finally:
                    if on_timing:
                        on_timing("write_ms", (time.perf_counter() - started) * 1000)
            except IndexDeadlineExceeded as exc:
                exc.processed_count += committed
                # Complete ordered embeddings above + complete store admission below
                # proves the WHOLE input call, never a count-shaped survivor prefix.
                if exc.input_complete:
                    exc.completed_input_count = len(chunks)
                raise
            except apsw.BusyError as exc:
                suffix_start = getattr(exc, "committed_input_count", None)
                # Without a known durable prefix a retry could replay committed rows.
                if on_busy is None or suffix_start is None:
                    raise
                offset += suffix_start
                committed += exc.committed_count
                # Absolute progress of this call, for whoever ends the attempt: the
                # durable count and the input position the next attempt resumes at.
                exc.committed_count = committed
                exc.next_position = chunk_data[offset]["position"]
                if on_phase:
                    on_phase("writer_admission")
                on_busy(exc)

    if store is not None:
        return upsert(store)
    with open_writer_store(db_path or get_db_path()) as opened_store:
        return upsert(opened_store)


def get_stats(db_path: Path | None = None) -> dict:
    """Get database statistics."""
    with ReadonlyStore(db_path or get_db_path()) as store:
        return store.get_stats()
