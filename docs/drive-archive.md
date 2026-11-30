# `brainlayer drive-archive`: archive a folder to Brain Drive

A thin wrapper over the backup uploader (`backup_daily.upload_file_to_drive_raw`) for moving
old evidence folders to Brain Drive and removing the local copy only after a live check.

```bash
brainlayer drive-archive pack ~/Gits/<repo>/docs.local/<folder>             # -> <folder>.tar.zst beside it
brainlayer drive-archive upload ~/Gits/<repo>/docs.local/<folder>.tar.zst \
  --folder "Brain Drive/06_ARCHIVE/<name>"
brainlayer drive-archive verify ~/Gits/<repo>/docs.local/<folder>.tar.zst
brainlayer drive-archive finalize ~/Gits/<repo>/docs.local/<folder> \
  --archive ~/Gits/<repo>/docs.local/<folder>.tar.zst
```

Every subcommand takes `--json`: stdout then carries exactly one result object, and every
progress, retry and diagnostic line (including the backup uploader's) goes to stderr.

Exit codes: 0 = ok; 2 = refused (a safety rule stopped this step before its destructive part; a
`refused` ledger row is written, and work an earlier step already finished, such as an upload
checkpoint, stays as it was: a refusal never rolls anything back); 1 = `finalize` PARTIAL (see
below), or an operational error (a `failed` ledger row is written, with upload session URLs
redacted).

## What each step guarantees

- **pack** writes a deterministic `tar.zst` (sorted entries, uid/gid zeroed, symlinks kept as
  links), a `.listing.txt` and a `.sha256` beside the folder, never in the system temp. Names
  like `*.env`, `*key*`, `*token*`, `*secret*`, `config.local.json` and `*PAGE-ANSWERS*` are
  excluded (with their subtree) and recorded. It refuses unless free-now space is at least the
  folder size + 25 GiB, and refuses if anything changed in the last 14 days unless
  `--allow-recent` is given. It never overwrites an existing archive, listing or `.sha256`; if
  any step fails, the outputs this attempt published are removed again. Pack also writes a
  **source manifest** (`~/.local/share/brainlayer/drive-archive/manifests/`, its sha256 in the
  pack ledger row): for every archived entry its path, kind, size, mtime, ctime, inode, link
  target, and for files the sha256 of exactly the bytes that went into the tar. A file that
  changes while it is being read fails the pack.
- **upload** needs the root segment (`Brain Drive`) to exist exactly once and creates missing
  deeper folders under it. It refuses a same-name file already in the folder (reading every
  result page), checked again before any round that starts a fresh session, including after
  an expired one. If the archive changes during a round, success is not recorded; the returned
  Drive id is kept in the state file for reconciliation. One upload runs
  at a time (`~/.local/share/brainlayer/drive-archive/upload.lock`, not the fleet heavy lock).
  The resumable session URL and progress are saved after each chunk in a `0600` state file, so a
  re-run of the same, unchanged file resumes. Network cuts are retried inside the uploader
  (30 stall attempts over 20 minutes), and a stall that outlasts that budget pauses and resumes
  the same session (6 rounds by default). The access token is reloaded every 40 minutes.
- **verify** reads the file live (`files.get`): name, size and md5 must equal the local file
  (md5 is cached by file identity), it must not be trashed, and its parent must be the folder.
- **finalize** refuses unless the folder is a real (not symlinked) directory under
  `~/Gits/*/docs.local/`, is not a protected name (`handoffs`, `collab`, `plans`, `briefs`,
  `reports`, `scratch`, `grokbot`, `shadow-orc-2`, `from-worktrees`), has pack and upload ledger
  rows and a source manifest whose sha256 matches, is the same directory (inode) that was packed,
  is unchanged since pack, and still has its `.listing.txt`. It opens the folder once
  (`O_DIRECTORY|O_NOFOLLOW`) and does every stub write and removal relative to that handle. It
  then runs verify live in the same process and requires the verified archive sha256 to equal
  the pack record. Before and after the live request, the path must still be that same
  directory, not a symlink. It writes `<folder>/ARCHIVED.md` (Drive folder and file id, size,
  sha256, md5, dates, restore steps) and `ARCHIVED.listing.txt`, then removes **only the
  manifest's entries**, each re-checked first (inode, size, mtime, ctime, and sha256 for files;
  link target for links). A directory is removed only when empty. Anything not in the manifest
  stays: excluded secret-like files, sockets/FIFOs pack skipped, and files created after pack.
- **PARTIAL:** if an archived entry changed after pack, or an entry that was never archived
  appeared, those entries stay, `ARCHIVED.md` lists them under *Still here*, the local archive
  and `.sha256` are kept, the ledger row has `status: partial` and `still_here`, and the CLI
  exits 1. Nothing is ever deleted silently.

Nothing here trashes, moves, renames or updates a Drive file.

## Ledger

Each step, including refusals, appends one row to
`~/.local/share/brainlayer/drive-archive/ledger.jsonl` with `step`, `status`, `local_path`,
`archive`, `bytes`, `sha256`, `md5`, `drive_folder`, `drive_folder_id`, `drive_id`,
`uploaded_at`, `verified_at` and `removed_at`. Session URLs are never written to the ledger.
