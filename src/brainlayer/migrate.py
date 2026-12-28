"""Migration script to convert ChromaDB data to sqlite-vec."""

import argparse
import logging
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

# Disable ChromaDB telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "false"

try:
    import chromadb
    from chromadb.config import Settings

    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False

from .embeddings import embedding_input, get_embedding_model
from .runtime_store import OfflineMigrator, ReadonlyStore, resolve_offline_database_path
from .vector_repair import embed_each, matches_model

logger = logging.getLogger(__name__)

# Paths
CHROMADB_PATH = Path.home() / ".local" / "share" / "brainlayer" / "chromadb.backup"


def migrate_from_chromadb(sqlite_path: Path) -> bool:
    """Migrate data from ChromaDB to sqlite-vec."""
    sqlite_path = resolve_offline_database_path(sqlite_path)
    if not CHROMADB_AVAILABLE:
        print("ChromaDB not available, skipping migration")
        return False

    if not CHROMADB_PATH.exists():
        print("No existing ChromaDB found, skipping migration")
        return False

    print(f"Migrating from ChromaDB at {CHROMADB_PATH}")

    try:
        # Connect to ChromaDB
        client = chromadb.PersistentClient(path=str(CHROMADB_PATH), settings=Settings(anonymized_telemetry=False))

        # Get all collections
        collections = client.list_collections()
        if not collections:
            print("No collections found in ChromaDB")
            return False

        collection_names = [c.name for c in collections]
        total_all = sum(c.count() for c in collections)
        print(f"Found {len(collections)} collections with {total_all} total chunks: {collection_names}")

        # Create sqlite-vec store
        print(f"Creating sqlite-vec database at {sqlite_path}")
        vector_store = OfflineMigrator(sqlite_path)

        # Lazy-load embedding model only if needed
        encode = None
        grand_total = 0
        without_vector = 0

        for collection in collections:
            total_count = collection.count()
            print(f"\n--- Migrating collection '{collection.name}' ({total_count} chunks) ---")

            # Fetch and insert in batches to avoid OOM
            FETCH_BATCH = 5000
            migrated = 0
            need_reembed_total = 0

            for offset in range(0, total_count, FETCH_BATCH):
                batch_data = collection.get(
                    include=["documents", "metadatas", "embeddings"],
                    limit=FETCH_BATCH,
                    offset=offset,
                )

                if not batch_data["ids"]:
                    break

                chunks = []
                embeddings_batch = []
                need_reembed = []

                for i, chunk_id in enumerate(batch_data["ids"]):
                    document = batch_data["documents"][i]
                    metadata = batch_data["metadatas"][i] or {}
                    embedding = batch_data["embeddings"][i] if batch_data["embeddings"] is not None else None

                    chunk_data = {
                        "id": chunk_id,
                        "content": document,
                        "metadata": {
                            k: v
                            for k, v in metadata.items()
                            if k
                            not in [
                                "source_file",
                                "project",
                                "content_type",
                                "value_type",
                                "char_count",
                            ]
                        },
                        "source_file": metadata.get("source_file", "unknown"),
                        "project": metadata.get("project"),
                        "content_type": metadata.get("content_type"),
                        "value_type": metadata.get("value_type"),
                        "char_count": metadata.get("char_count", len(document)),
                    }
                    chunks.append(chunk_data)

                    # Another model's vectors can have the same length.
                    if embedding is not None and matches_model(embedding):
                        embeddings_batch.append(embedding)
                    else:
                        embeddings_batch.append(None)
                        need_reembed.append(i)

                # Re-embed chunks with wrong/missing dimensions
                if need_reembed:
                    need_reembed_total += len(need_reembed)
                    if encode is None:
                        print("Loading bge-large-en-v1.5 for re-embedding...")
                        encode = partial(
                            get_embedding_model()._load_model().encode, convert_to_numpy=True, show_progress_bar=False
                        )

                    for rb_start in range(0, len(need_reembed), 32):
                        rb_indices = need_reembed[rb_start : rb_start + 32]
                        rb_texts = [embedding_input(chunks[idx]["content"]) for idx in rb_indices]
                        for idx, vector in zip(rb_indices, embed_each(encode, rb_texts), strict=True):
                            if vector is None:
                                without_vector += 1  # the note is kept; an all-zero vector would only hide the gap
                            else:
                                embeddings_batch[idx] = np.frombuffer(vector, np.float32).tolist()

                # Insert this batch into sqlite-vec
                INSERT_BATCH = 1000
                for ins_start in range(0, len(chunks), INSERT_BATCH):
                    ins_chunks = chunks[ins_start : ins_start + INSERT_BATCH]
                    ins_embs = embeddings_batch[ins_start : ins_start + INSERT_BATCH]
                    vector_store.upsert_chunks(ins_chunks, ins_embs)

                migrated += len(chunks)
                reembed_note = f" ({len(need_reembed)} to re-embed)" if need_reembed else ""
                print(f"  {migrated}/{total_count} chunks{reembed_note}")

            grand_total += migrated
            if need_reembed_total:
                print(f"  ({need_reembed_total} to re-embed in this collection)")

        vector_store.close()

        # Verify migration
        vector_store = ReadonlyStore(sqlite_path)
        final_count = vector_store.count()
        vector_store.close()

        if without_vector:
            print(
                f"\n{without_vector} chunks could not be embedded and have no vector; run `brainlayer reembed-backfill`"
            )
        print(f"\nMigration complete: {final_count} chunks in sqlite-vec (from {total_all} in ChromaDB)")

        return True

    except Exception as e:
        logger.error(f"Migration failed: {e}")
        print(f"Migration failed: {e}")
        return False


def unused_migration_target(path: Path) -> Path:
    """Require a fresh offline destination before either CLI starts importing."""
    target = resolve_offline_database_path(path)
    for candidate in (
        path.expanduser(),
        target,
        target.with_name(target.name + "-shm"),
        target.with_name(target.name + "-wal"),
        target.with_name(target.name + "-journal"),
    ):
        try:
            candidate.lstat()
        except FileNotFoundError:
            continue
        raise FileExistsError(f"{candidate} already exists. Choose an unused offline database path.")
    return target


def report_partial_database(path: Path) -> None:
    if path.exists():
        print(f"A partial database may remain at {path}. Choose another unused offline database path.")


def main():
    """Main migration entry point."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite_path", type=Path, help="Unused offline sqlite-vec database path")
    args = parser.parse_args()
    try:
        sqlite_path = unused_migration_target(args.sqlite_path)
    except (FileExistsError, PermissionError) as error:
        parser.exit(1, f"{error}\n")

    print("זיכרון - Migration Tool")
    print("=" * 50)

    success = migrate_from_chromadb(sqlite_path)

    if success:
        print("\nMigration completed successfully!")
        print("You can now use direct SQLite search:")
        print("  brainlayer search 'your query'")
    else:
        print("\nMigration failed or skipped")
        report_partial_database(sqlite_path)
        sys.exit(1)


if __name__ == "__main__":
    main()
