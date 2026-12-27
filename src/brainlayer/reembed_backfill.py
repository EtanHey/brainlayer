"""Batch re-embed active chunks that are missing semantic vectors."""

from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

from .embeddings import DEFAULT_MODEL, embedding_input
from .vector_repair import refuse_foreign_model
from .vector_store import VectorStore

logger = logging.getLogger(__name__)

# So many failures without one success mean the store or the model is at fault, not the notes.
MAX_FAILED_IN_A_ROW = 200
HEAVY_ML_EXECUTABLES = (
    "llama-server",
    "ollama",
    "whisper",
    "whisper-server",
    "mlx_lm.server",
)
HEAVY_ML_PYTHON_MARKERS = (
    "mlx_audio.tts.generate",
    "mlx_lm.server",
    "brainlayer.reembed_backfill",
)


class BatchEmbeddingModel(Protocol):
    model_name: str

    def encode(self, texts: list[str], **kwargs: Any) -> Iterable[Any]:
        """Return one embedding per input text."""


@dataclass(frozen=True)
class PendingChunk:
    chunk_id: str
    content: str


@dataclass(frozen=True)
class BackfillResult:
    before_count: int
    after_count: int
    processed: int
    failed: int
    elapsed_seconds: float
    skipped: int = 0

    @property
    def chunks_per_second(self) -> float:
        return self.processed / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0


def _chunk_columns(store: VectorStore) -> set[str]:
    return {row[1] for row in store.conn.cursor().execute("PRAGMA table_info(chunks)")}


def _active_lifecycle_clauses(store: VectorStore) -> list[str]:
    columns = _chunk_columns(store)
    clauses = []
    if "archived_at" in columns:
        clauses.append("c.archived_at IS NULL")
    if "superseded_by" in columns:
        clauses.append("c.superseded_by IS NULL")
    if "aggregated_into" in columns:
        clauses.append("c.aggregated_into IS NULL")
    return clauses


def _pending_where_sql(store: VectorStore, *, include_inactive: bool) -> str:
    clauses = [
        "r.id IS NULL",
        "c.content IS NOT NULL",
        "c.content != ''",
    ]
    if not include_inactive:
        clauses.extend(_active_lifecycle_clauses(store))
    return " AND ".join(clauses)


def count_unvectored_chunks(store: VectorStore, *, include_inactive: bool = False) -> int:
    """Count chunks with no float vector row.

    By default this matches normal semantic search eligibility and skips
    archived, superseded, and aggregated lifecycle rows.
    """
    where_sql = _pending_where_sql(store, include_inactive=include_inactive)
    return int(
        store.conn.cursor()
        .execute(
            f"""
            SELECT COUNT(*)
            FROM chunks c
            LEFT JOIN chunk_vectors_rowids r ON c.id = r.id
            WHERE {where_sql}
            """
        )
        .fetchone()[0]
    )


def fetch_unvectored_batch(
    store: VectorStore,
    *,
    batch_size: int,
    include_inactive: bool = False,
    exclude_ids: set[str] | None = None,
) -> list[PendingChunk]:
    """Fetch the next resumable batch of active chunks missing vectors."""
    where_sql = _pending_where_sql(store, include_inactive=include_inactive)
    params = []
    if exclude_ids:
        # A changed or failed note may still be pending. Leave it for the next run.
        where_sql += " AND c.id NOT IN (SELECT value FROM json_each(?))"
        params.append(json.dumps(list(exclude_ids)))
    rows = store.conn.cursor().execute(
        f"""
        SELECT c.id, c.content
        FROM chunks c
        LEFT JOIN chunk_vectors_rowids r ON c.id = r.id
        WHERE {where_sql}
        ORDER BY c.created_at ASC, c.id ASC
        LIMIT ?
        """,
        (*params, batch_size),
    )
    return [PendingChunk(chunk_id=str(chunk_id), content=str(content)) for chunk_id, content in rows]


def _to_float_list(embedding: Any) -> list[float]:
    if hasattr(embedding, "tolist"):
        embedding = embedding.tolist()
    return [float(value) for value in embedding]


def write_chunk_embeddings(
    store: VectorStore,
    chunks: list[PendingChunk],
    embeddings: Iterable[Any],
    *,
    include_inactive: bool = False,
    skipped_ids: set[str] | None = None,
    failed_ids: set[str] | None = None,
) -> int:
    """Write float and binary vectors for a batch, returning successful rows."""
    cursor = store.conn.cursor()
    written = 0
    transaction_started = False
    try:
        cursor.execute("BEGIN IMMEDIATE")
        transaction_started = True
        where_sql = _pending_where_sql(store, include_inactive=include_inactive)
        check_sql = f"""
            SELECT 1 FROM chunks c
            LEFT JOIN chunk_vectors_rowids r ON c.id = r.id
            WHERE c.id = ? AND c.content = ? AND {where_sql}
        """
        vectors = list(embeddings)
        # With a vector too few or too many, nobody knows which note each one belongs to.
        complete = len(vectors) == len(chunks)
        for position, chunk in enumerate(chunks):
            if not cursor.execute(check_sql, (chunk.chunk_id, chunk.content)).fetchone():
                if skipped_ids is not None:
                    skipped_ids.add(chunk.chunk_id)
                continue
            # A binary write can fail after the float insert would hide this note from retries.
            cursor.execute("SAVEPOINT backfill_note")
            try:
                if not complete:
                    raise ValueError(f"model returned {len(vectors)} embeddings for {len(chunks)} notes")
                store._upsert_chunk_vector(cursor, chunk.chunk_id, _to_float_list(vectors[position]))
            except Exception as exc:
                logger.warning("Failed to write embedding for %s: %s", chunk.chunk_id, exc)
                # A full store or an interrupt has already ended the whole batch: keep that error.
                if not store.conn.in_transaction:
                    raise
                cursor.execute("ROLLBACK TO backfill_note")
                if failed_ids is not None:
                    failed_ids.add(chunk.chunk_id)
            else:
                written += 1
            cursor.execute("RELEASE backfill_note")
        cursor.execute("COMMIT")
        transaction_started = False
        return written
    except Exception:
        if transaction_started and store.conn.in_transaction:
            cursor.execute("ROLLBACK")
        raise


def load_embedding_model(model_name: str = DEFAULT_MODEL):
    """Load the sentence-transformers model on MPS when available."""
    from brainlayer.embeddings import guard_embedding_model_load

    guard_embedding_model_load(model_name)

    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    logger.info("Loading %s on %s", model_name, device)
    return SentenceTransformer(model_name, device=device)


def find_heavy_ml_processes() -> list[str]:
    """Return running heavy-ML process command lines that should block this job."""
    try:
        result = subprocess.run(["ps", "-axo", "pid=,comm=,args="], capture_output=True, text=True, check=True)
    except Exception as exc:
        logger.warning("Unable to inspect process list for heavy-ML mutex: %s", exc)
        return []

    current_pid = str(os.getpid())
    matches = []
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 2)
        if len(parts) < 3:
            continue
        pid, executable, command = parts
        if pid == current_pid:
            continue
        argv0 = command.split(None, 1)[0] if command else ""
        executable_name = Path(executable).name.lower()
        argv0_name = Path(argv0).name.lower()
        lower = command.lower()
        executable_match = any(pattern in executable_name or pattern in argv0_name for pattern in HEAVY_ML_EXECUTABLES)
        python_executable = "python" in executable_name or "python" in argv0_name
        python_mlx = python_executable and any(marker in lower for marker in HEAVY_ML_PYTHON_MARKERS)
        python_entrypoint = ""
        if python_executable:
            try:
                tokens = shlex.split(command)
            except ValueError:
                tokens = command.split()
            if len(tokens) >= 3 and tokens[1] == "-m":
                python_entrypoint = tokens[2]
            elif len(tokens) >= 2:
                python_entrypoint = Path(tokens[1]).name
        python_embed = python_executable and "embed" in python_entrypoint.lower()
        if executable_match or python_mlx or python_embed:
            matches.append(stripped)
    return matches


def run_reembed_backfill(
    *,
    db_path: str | Path,
    model: BatchEmbeddingModel | None = None,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 64,
    limit: int | None = None,
    dry_run: bool = False,
    include_inactive: bool = False,
    progress_every: int = 10,
    candidate_page_size: int | None = None,
) -> BackfillResult:
    """Batch-embed all chunks missing vectors.

    The run is resumable because each batch is selected with a LEFT JOIN against
    `chunk_vectors`; reruns skip rows that already received vectors.
    """
    # The model that will write is the injected one, whatever `model_name` says.
    refuse_foreign_model(model_name if model is None else getattr(model, "model_name", "an unnamed model's"))
    store = VectorStore(Path(db_path), readonly=dry_run)
    start = time.monotonic()
    processed = 0
    failed_ids: set[str] = set()
    failed_in_a_row = 0
    skipped_ids: set[str] = set()
    before_count = count_unvectored_chunks(store, include_inactive=include_inactive)

    try:
        if dry_run or before_count == 0:
            elapsed = time.monotonic() - start
            return BackfillResult(
                before_count=before_count,
                after_count=before_count,
                processed=0,
                failed=0,
                elapsed_seconds=elapsed,
            )

        active_model = model if model is not None else load_embedding_model(model_name)
        batch_number = 0
        page_size = candidate_page_size or max(batch_size * 64, 4096)
        while failed_in_a_row < MAX_FAILED_IN_A_ROW:
            remaining_limit = None if limit is None else max(limit - processed, 0)
            if remaining_limit == 0:
                break
            effective_page_size = page_size if remaining_limit is None else min(page_size, remaining_limit)
            candidate_start = time.monotonic()
            candidates = fetch_unvectored_batch(
                store,
                batch_size=effective_page_size,
                exclude_ids=skipped_ids | failed_ids,
                include_inactive=include_inactive,
            )
            candidate_query_ms = (time.monotonic() - candidate_start) * 1000
            if not candidates:
                break

            for offset in range(0, len(candidates), batch_size):
                remaining_limit = None if limit is None else max(limit - processed, 0)
                if remaining_limit == 0:
                    break
                effective_batch_size = batch_size if remaining_limit is None else min(batch_size, remaining_limit)
                chunks = candidates[offset : offset + effective_batch_size]
                if not chunks:
                    break

                texts = [embedding_input(chunk.content) for chunk in chunks]
                encode_start = time.monotonic()
                embeddings = active_model.encode(
                    texts,
                    batch_size=len(chunks),
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                encode_ms = (time.monotonic() - encode_start) * 1000

                write_start = time.monotonic()
                written = write_chunk_embeddings(
                    store,
                    chunks,
                    embeddings,
                    include_inactive=include_inactive,
                    skipped_ids=skipped_ids,
                    failed_ids=failed_ids,
                )
                vector_write_ms = (time.monotonic() - write_start) * 1000

                processed += written
                for chunk in chunks:
                    if chunk.chunk_id in failed_ids:
                        failed_in_a_row += 1
                    elif chunk.chunk_id not in skipped_ids:
                        failed_in_a_row = 0
                    # A success later in the same batch does not undo a streak that was already long enough.
                    if failed_in_a_row >= MAX_FAILED_IN_A_ROW:
                        break
                batch_number += 1
                elapsed = time.monotonic() - start
                rate = processed / elapsed if elapsed > 0 else 0.0
                logger.info(
                    (
                        "Reembed backfill batch: batch=%d size=%d written=%d "
                        "candidate_query_ms=%.1f encode_ms=%.1f vector_write_ms=%.1f "
                        "processed=%d failed=%d skipped=%d rate=%.1f chunks/s"
                    ),
                    batch_number,
                    len(chunks),
                    written,
                    candidate_query_ms if offset == 0 else 0.0,
                    encode_ms,
                    vector_write_ms,
                    processed,
                    len(failed_ids),
                    len(skipped_ids),
                    rate,
                )
                if failed_in_a_row >= MAX_FAILED_IN_A_ROW:
                    logger.error("Stopped after %d failed notes in a row; no further batch starts", failed_in_a_row)
                    break

        after_count = count_unvectored_chunks(store, include_inactive=include_inactive)
        elapsed = time.monotonic() - start
        return BackfillResult(
            before_count=before_count,
            after_count=after_count,
            processed=processed,
            failed=len(failed_ids),
            skipped=len(skipped_ids),
            elapsed_seconds=elapsed,
        )
    finally:
        store.close()
