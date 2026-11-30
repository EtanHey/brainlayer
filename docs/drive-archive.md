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

Every subcommand takes `--json` (one result object). A refusal exits 2 and changes nothing.

## What each step guarantees

- **pack** writes a deterministic `tar.zst` (sorted entries, uid/gid zeroed, symlinks kept as
  links), a `.listing.txt` and a `.sha256` beside the folder, never in the system temp. Names
  like `*.env`, `*key*`, `*token*`, `*secret*`, `config.local.json` and `*PAGE-ANSWERS*` are
  excluded (with their subtree) and recorded. It refuses unless free-now space is at least the
  folder size + 25 GiB, and refuses if anything changed in the last 14 days unless
  `--allow-recent` is given.
- **upload** needs the root segment (`Brain Drive`) to exist exactly once and creates missing
  deeper folders under it. It refuses a same-name file already in the folder. One upload runs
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
  rows, and is unchanged since pack. It then runs verify live in the same process, writes
  `<folder>/ARCHIVED.md` (Drive folder and file id, size, sha256, md5, dates, restore steps) and
  `ARCHIVED.listing.txt`, and only then removes the folder's archived contents, the local
  archive and its `.sha256`. Excluded secret-like files stay in place beside the stub.

Nothing here trashes, moves, renames or updates a Drive file.

## Ledger

Each step, including refusals, appends one row to
`~/.local/share/brainlayer/drive-archive/ledger.jsonl` with `step`, `status`, `local_path`,
`archive`, `bytes`, `sha256`, `md5`, `drive_folder`, `drive_folder_id`, `drive_id`,
`uploaded_at`, `verified_at` and `removed_at`. Session URLs are never written to the ledger.
