# BrainLayer Data Locations

> LLM enrichment is retired. Its feature and run/resume instructions below are historical.
> Existing metadata, local pipelines, and legacy writer-stop checks remain available.
> History: [enrichment retirement](enrichment.md).

> Single source of truth for where all data lives, where it moved from, and the archive strategy.

## Active Data

| What | Path | Size | Notes |
|------|------|------|-------|
| **Main database** | `~/.local/share/brainlayer/brainlayer.db` | Varies | sqlite-vec + FTS5; inspect the local database for current size and chunk count |
| **Current sessions** | `~/.claude/projects/{encoded-path}/*.jsonl` | ~805 files | Claude Code session transcripts |
| **Archived sessions** | `~/.claude-archive/{project-id}/archive-{timestamp}/` | 1.2 GB | Moved by session-archiver |

## Path Resolution

BrainLayer resolves the database path in this order (see `src/brainlayer/paths.py`):

1. **`BRAINLAYER_DB` env var** — explicit override
2. **`~/.local/share/brainlayer/brainlayer.db`** — canonical path

## Historical Session Archiver

**Historical service:** `com.brainlayer.session-archiver` (daily at 4am). No session-archiver LaunchAgent is shipped in the current repository; the workflow below describes the historical setup.

### How it works:

1. Scans `~/.claude/projects/` for all session JSONL files
2. Keeps last 7 days of active sessions per project
3. Moves older sessions to `~/.claude-archive/{project-id}/archive-{timestamp}/`
4. Writes `manifest.json` per batch (UUIDs, timestamps, sizes)
5. After BrainLayer indexes the archived sessions, the archiver cleans up verified copies

### Archive structure:

```
~/.claude-archive/
  my-project/
    archive-2026-02-09T02-00-05/
      {uuid}.jsonl           # Archived session transcript
      {uuid}/                # Optional: subagent files
      manifest.json          # Batch metadata
    archive-2026-02-10T02-00-05/
      ...
  domica/
    ...
  songscript/
    ...
```

### Manifest format:

```json
{
  "archivedAt": "2026-02-09T02:00:05.123Z",
  "projectId": "my-project",
  "originalPath": "/Users/username/Gits/my-project",
  "sessions": [
    {
      "uuid": "abc123...",
      "originalMtime": "2026-02-07T15:30:00.000Z",
      "size": 524288,
      "hasSubdir": true,
      "firstMessageTimestamp": "2026-02-07T15:28:42.123Z",
      "gitBranch": "feature/some-branch"
    }
  ],
  "metadata": {
    "archiver_version": "1.1.0",
    "sessions_kept": 7,
    "total_archived": 12,
    "total_size_bytes": 6291456
  }
}
```

## Natural-state transcript backup contract

Each `claude-jsonl-YYYY-MM-DD.tar.gz` bundle stores every selected transcript as a regular raw file
under `source-{root-index}/<source-relative-path>`, outside the BrainLayer database. The SQLite
session stores of some tools go in as cleaned copies instead of raw files.

The job records a digest of each file as it bundles it, and checks the bundle before upload. A fresh
transcript is compared with the file on disk; one that only grew since then still matches. The saved
digest is used for a transcript that was edited (`rewritten`) or removed (`vanished`) since then, for
SQLite copies, and for a bundle resumed from an earlier run. An edited or removed file does not stop the
upload if the bundle still matches the digest. One mismatch fails the whole bundle. A waiting bundle made
by an older version has no saved digests; there the check only shows that the bundle can be read as it is now.

## Backups (Manual)

Before any bulk operation, back up the database:

This copy is safe while the database is in WAL mode:

```bash
sqlite3 ~/.local/share/brainlayer/brainlayer.db "VACUUM INTO '/path/to/backup/brainlayer-$(date +%Y%m%d).db'"
```

Store backups in your preferred location (iCloud, external drive, etc.).

## Historical: Data Migrations

### Repo path change (Jan-Feb 2026)

Repos moved from `~/Desktop/Gits/` to `~/Gits/`. This means:
- Old chunks reference `~/.claude/projects/-Users-username-Desktop-Gits-{repo}/`
- New chunks reference `~/.claude/projects/-Users-username-Gits-{repo}/`
- The old JSONL session files at the Desktop paths no longer exist

### Session archiver setup (Feb 9, 2026)

Before the archiver was set up, old sessions were manually deleted.
~160K chunks reference sessions that no longer exist anywhere.
These chunks are still searchable — they just don't have `created_at` timestamps.

### BrainLayer extraction (Feb 19, 2026)

Extracted to standalone repository.
Code moved, data consolidated at `~/.local/share/brainlayer/brainlayer.db` (March 2026).

## Vertex AI Batch Enrichment (Feb 17-18, 2026)

- 153,825 chunks submitted to Vertex AI batch prediction
- Results imported Feb 18 at 08:00 (135,865 chunks enriched)
- Job tracking: `scripts/backfill_data/vertex_jobs.json`
- Predictions stored in: `scripts/backfill_data/predictions/`

## Coverage Stats (as of Feb 19, 2026)

| Metric | Count | Percentage |
|--------|-------|------------|
| Total chunks | 268,864 | 100% |
| Have `created_at` | 107,935 | 40.1% |
| Missing `created_at` | 160,929 | 59.9% |
| Enriched | 144,146 | 53.6% |
| Enrichable but not enriched | 22,974 | 8.5% |
| Too small to enrich (<50 chars) | 101,744 | 37.8% |

The 160K chunks without `created_at` are from pre-archiver sessions whose JSONL files
were deleted. The chunks themselves are fully indexed and searchable — date filtering
just won't apply to them (they'll always be included in unfiltered searches).
