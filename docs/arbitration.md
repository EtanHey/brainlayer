# BrainLayer Writer Arbitration

BrainLayer uses a single-writer arbitration path for background producers that can otherwise fight over SQLite's write lock.

## Operator Contract

- `BRAINLAYER_ARBITRATED=1` makes producers enqueue writes instead of writing directly to the database. The current launchd templates set this for watch.
- `BRAINLAYER_DRAIN_EMBED=0` disables post-drain embedding, mainly for tests or emergency operator debugging. Production should leave it enabled so queued `brain_store` chunks reach semantic search.
- The unified durable queue lives at `~/.brainlayer/queue/`. Each event is one JSONL file named by source, timestamp, and UUID.
- `com.brainlayer.drain.plist` runs `scripts/drain_daemon.py`, which drains the queue every 500ms under `BEGIN IMMEDIATE`.
- The drain daemon opens SQLite with APSW, loads `sqlite-vec`, writes chunks and replays historical metadata updates, and embeds queued `brain_store` chunks into `chunk_vectors`/`chunk_vectors_binary` before removing their queue files.
- Legacy `pending-stores.jsonl` is migrated by `brainlayer flush`; migration assigns stable chunk IDs so rerunning after a crash is `INSERT OR IGNORE` safe.

## Time under the write lock

- The drain checks the clock after every event it tries, stored or refused. Once `BRAINLAYER_DRAIN_MAX_TRANSACTION_MS` (default 500) has passed it commits, and events that had no turn stay queued. `drain.log` says `time budget spent`.
- The budget is not a hard limit on the hold. On top of it come the rest of the event that was running when the time ran out (an event is never split), the queue note described below, and the commit. In a burn transaction the time spent looking up the state of its metadata updates counts toward the budget, but that one lookup is not interrupted either; it covers at most `--max-events-per-transaction` events.
- The row caps (`BRAINLAYER_DRAIN_MAX_EVENTS_PER_TRANSACTION`, `--max-events-per-transaction`) still apply. Embeddings, schema checks and duplicate fingerprints are computed before the lock is taken.
- After a transaction that spent its budget the drain leaves the lock free for half a second, then goes on. SQLite makes a waiting writer look for the lock only every 100 ms, so a much shorter gap can pass unseen. A cycle that paused this way and stored something is not followed by the usual rest as well.
- In one cycle each queue file gets one transaction, and the next file follows. A rewind waits while an older file of the same transcript still has events that had no turn or could not be applied; other files go on. An event that was tried and refused stays queued behind the others and does not hold a rewind back.

## Events are applied once

- The drain commits first and shortens or removes the queue file after that. Before the commit it writes `.drain-committed.json` in the queue directory: which files it took events from and which events stay. The same transaction puts the note's random number in the store's `user_version`, which BrainLayer uses for nothing else.
- After a kill, or when a queue file cannot be rewritten, the next cycle compares the two numbers. If they match, it only finishes the files, so `seen_count`, the dedupe audit and the liveness rows do not count an event twice. If they differ, the commit never happened and the events are applied.
- A file that still cannot be rewritten is skipped until it can be, and the rest of the queue goes on. A burn run stops there. If the note itself cannot be written, nothing is committed.
- The note is not synced to disk. After a power cut or a system crash it can be missing, and events of the last transaction can then be applied a second time: no event is lost and no row is added, but `seen_count` can rise.

## Priority

- A job that can hold the lock is never `ProcessType=Background` or `LowPriorityIO`: on a busy Mac macOS nearly stops such a process, and every other writer waits for it. It gives way through `Nice`. `tests/test_store_writer_priority.py` lists every job and fails on a writer with a policy that can starve it.

## FTS Repair

- Startup no longer performs large synchronous trigram repairs.
- `brainlayer repair-fts` reports read-only FTS source and index row counts on the configured runtime database. The weekly launchd job uses this form; it does not stop services or rebuild indexes.
- `brainlayer repair-fts <copy.db>` keeps the offline-copy path. An explicit configured database path is refused by the offline migrator.
- Set `BRAINLAYER_REPAIR=1` only for an operator-controlled process that should run the repair during VectorStore initialization.

LLM enrichment producers are retired; legacy metadata replay does not call a model.
History: [retirement details](enrichment.md).
