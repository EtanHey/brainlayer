# BrainLayer Writer Arbitration

Background producers would otherwise fight over SQLite's write lock. They write to a queue, and one job, the drain, applies it to the database.

The drain is not the only process that writes. BrainBar stores an agent's note directly, or queues it when it cannot. The hotlane adds vectors, and scheduled jobs write too. Stop every writer, not only the drain, before you replace or repair database files.

## Operator Contract

- `BRAINLAYER_ARBITRATED=1` makes producers enqueue writes instead of writing directly to the database. The current launchd templates set this for watch.
- The shipped drain job sets `BRAINLAYER_DRAIN_EMBED=0`, so the drain writes text without vectors and the hotlane adds the vectors. An empty queue therefore does not mean that semantic search can find everything yet. Keyword search can.
- The unified durable queue lives at `~/.brainlayer/queue/`. Files are named by source, timestamp, and UUID. One JSONL file can hold several events, one per line, so count lines, not files.
- `com.brainlayer.drain.plist` runs `brainlayer drain --daemon --batch-size 50`. It starts at load, stays alive, and drains the queue every 500ms under `BEGIN IMMEDIATE`. After a clean batch with more waiting it returns without the pause, for at most five rounds or 500ms.
- The drain daemon opens SQLite with APSW, loads `sqlite-vec`, writes chunks and replays historical metadata updates. With `BRAINLAYER_DRAIN_EMBED` on, it also embeds queued `brain_store` chunks into `chunk_vectors`/`chunk_vectors_binary` before it removes their queue files.
- Legacy `pending-stores.jsonl` is migrated by `brainlayer flush`; migration assigns stable chunk IDs so rerunning after a crash is `INSERT OR IGNORE` safe.

## Priority

- A job that can hold the lock is never `ProcessType=Background` or `LowPriorityIO`: on a busy Mac macOS nearly stops such a process, and every other writer waits for it. It gives way through `Nice`. `tests/test_store_writer_priority.py` lists every job and fails on a writer with a policy that can starve it.

## FTS Repair

- Run `brainlayer doctor --db <path>` on a populated store to repair missing or outdated search triggers or a missing pointer table. The nightly vector check does the same. If the runtime writer refuses that schema, the check runs full setup once, closes it, then retries the write and vector search. The nightly receipt records the repair and outcome.
- Healthy runtime opens skip setup. Full setup rebuilds all three pointer sets when search triggers have changed, even when row counts match.
- `brainlayer repair-fts` reports read-only FTS source and index row counts on the configured runtime database. The weekly launchd job uses this form; it does not stop services or rebuild indexes.
- `brainlayer repair-fts <copy.db>` keeps the offline-copy path. An explicit configured database path is refused by the offline migrator.
- `BRAINLAYER_REPAIR=1` requests a full index rebuild during writable `VectorStore` initialization. It does not force a runtime writer or a healthy doctor probe to run full setup.

LLM enrichment producers are retired; legacy metadata replay does not call a model.
History: [retirement details](enrichment.md).
