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

Exit codes: 0 = ok; 2 = refused (a safety rule stopped this step before its destructive part);
1 = `finalize` PARTIAL (see below), or an operational error (stdout still carries one
`{"status": "failed", ...}` object under `--json`; no traceback is printed).

On a refusal, `pack`, `upload` and `finalize` write a `refused` ledger row; `verify` writes a
`failed` row (a verification that does not match is a failed check). Work an earlier step already
finished, such as an upload checkpoint, stays as it was. The one rollback is `pack`'s own: when
pack refuses or fails part-way, it removes the outputs this attempt published, and only while each
is still the file it published (an output another process replaced is left alone and recorded as
`rollback_kept_replaced`). A rollback problem is recorded as `rollback_errors` beside the original
error, which is the error that is raised.

Error text in the ledger and on the terminal is allowlisted: the exception type, then for an
`OSError` its errno name and the OS's text, otherwise only plain words and small numbers. Paths,
URLs, `key=value` pairs, dotted tokens and the word after `Bearer`/`token`/`Authorization` are
replaced by `[redacted]`, so credentials and upload session URLs never reach either.

## What is never archived or removed

Added 30 Nov 2026 after M4 archive pass 2 removed two kinds of files that were still needed. A folder
untouched for 14 days is not the same as an unused one.

- **orchestrator drive-offload's hold rules, called and never copied.** `pack` and `finalize` run
  `holds()` from the orchestrator checkout's `scripts/drive-offload/planner.mjs` through `node`
  (`BRAINLAYER_DRIVE_ARCHIVE_HOLDS_PLANNER` names the planner and `BRAINLAYER_DRIVE_ARCHIVE_NODE`
  names node). Set `BRAINLAYER_DRIVE_ARCHIVE_HOLDS_PROTECT` to the protect-prefix file the offload
  runs use; it has no built-in default. That one list holds `docs.local/huddle`, `~/.t3`, the protect
  prefixes, credential names and directories, credential-shaped content, and symlinks.
  - If the folder itself is held, both steps refuse.
  - A held entry is never packed, uploaded or removed. It stays in place, and the manifest and the
    stub list it with its reason.
  - finalize asks again, because the rules may have changed since pack.
  - If `node` or the planner is missing, or the run fails, both steps refuse.
- **Live references.** Before finalize removes anything, it searches for the folder's path in
  `~/.golems`, `~/.config`, `~/Library/LaunchAgents`, `~/.claude` and `~/.codex`, and in the
  tracked files of every `~/Gits` checkout and linked worktree (`git worktree list -z`).
  - **What it reads:** text files, whole, at any size. It skips transcript folders, append-only
    logs (`.jsonl`, `.ndjson`, `.log`), and binary files (a NUL byte in the first 8 KiB, which is
    drive-offload's own inspector rule: SQLite history and state, images, caches).
  - **How long it takes:** measured on the M4 home (426 checkouts, about 620k files), one scan
    took about 8.5 minutes.
  - **Spellings that count:** any spelling containing the path relative to `~/Gits` (absolute,
    `~/`, `$HOME/`, or bare `repo/docs.local/...`), and in the owning repo's own checkouts also
    `docs.local/...`. Each is searched raw, JSON-unescaped (surrogate pairs included), %-decoded
    and with shell line continuations joined, in NFC. On a case-insensitive volume (the APFS
    default), any letter case counts, with full Unicode case folding. A symlink there that points
    into the folder counts too.
  - **The pre-filter:** a file is decoded only if it holds the folder name and `docs.local` in some
    spelling the decoder handles (literal, `%HH`, `\u00HH`, any case, split by a line
    continuation). Identical content across checkouts is searched once.
  - **Which entry it names:** a path may hold spaces, commas, quotes or even newlines, so the text
    after the folder runs to a NUL. It names every manifest entry it can be read as, not just the
    longest. A directory the text only passes through on the way to a deeper entry is not named
    itself.
  - **Known limits, with the backstop:** a binary store (a SQLite-backed app setting) is not
    parsed; and in a tracked file, a line continuation that splits the folder name itself is not
    pre-selected (git grep is line-based). A local file is only ever removed after its Drive copy
    is verified, so a missed reference means a restore from Drive, not a loss.
  - **A named file stays in place** and is listed in the stub. It is still in the archive. A named
    directory keeps everything under it, empty directories included.
  - **A reference to the folder itself refuses** before any change.
  - **The scan is all or nothing:** an unreadable directory or a failed git command refuses.
  - **Processes with files open:** that is the exclusive-access check's job.
  - **A resumed finalize** asks drive-offload about entries already in its quarantine too: the
    original path decides the name rules, the quarantined bytes the content rule. A held entry is
    moved back, never deleted.
- drive-archive's own secret-name patterns (below) still apply as an extra, stricter filter, until
  the fleet picks one of the two tools.

## What each step guarantees

- **pack** writes a deterministic `tar.zst` (sorted entries, uid/gid zeroed; symlinks are held
  by drive-offload's rules, so they stay in place and are not packed), a `.listing.txt` and a `.sha256` beside the folder, never in the system temp. Names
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
  directory, not a symlink.
  - **Stubs never replace a file.** It creates `<folder>/ARCHIVED.md` (Drive folder and file id,
    size, sha256, md5, dates, restore steps) and `ARCHIVED.listing.txt` (a copy of the pack
    listing) with `O_CREAT|O_EXCL|O_NOFOLLOW` relative to the pinned folder. If either name is
    already taken (a file that arrived during the live check), that file is left byte for byte,
    the stub goes to a unique `ARCHIVED.<hex>.md` / `ARCHIVED.<hex>.listing.txt`, and the run ends
    PARTIAL. A stub is rewritten later only through a descriptor proven to be the inode this
    attempt created.
  - **Exclusive access first.** Before anything is removed, `lsof -w -t +D <folder>` must show no
    other process holding a file under the folder open or using it as its working directory. A
    holder, a missing `lsof`, a timeout or any lsof diagnostic preserves everything (PARTIAL, with
    `preserved_reason`).
  - **Quarantine, re-verify, then unlink.** Each manifest file or link whose identity still matches
    (inode, size, mtime, ctime; link target for links) is moved (`renameat` between directory
    descriptors) into a private `.drive-archive-quarantine-<hex>` directory inside the folder.
    Exclusive access is checked again; then each quarantined entry is re-opened `O_NOFOLLOW`,
    fstat-checked against the manifest (inode, size, mtime; `rename` changes ctime on APFS, so
    ctime is compared before the move and across the hash) and re-hashed from that descriptor, and
    only then unlinked. Bytes that change during the unlink itself are written back from the still
    open descriptor. On any mismatch the entry goes back to its original name if that name is free
    (a hard link, which never replaces), otherwise it stays in quarantine; either way PARTIAL.
  - A directory is removed only when empty. Anything not in the manifest stays: excluded
    secret-like files, sockets/FIFOs pack skipped, and files created after pack.
  - **Resumable.** Before its first change in the folder, finalize writes a cleanup intent
    (`~/.local/share/brainlayer/drive-archive/cleanups/`: manifest and its sha256, archive and its
    sha256, listing path, Drive id, folder inode, stub and quarantine identities). While a run is
    under way the stub says **IN PROGRESS**. If a run stops part-way (an unlink fails, the process
    dies), running the same `finalize` again re-verifies Drive live and resumes: entries already
    removed or already quarantined are accepted, every remaining entry is re-checked one by one,
    and anything unexpected stays. The intent is removed when a run ends ok.
  - What stays outside these guarantees: a process that opens a file only after the second
    exclusive-access check, by finding the private quarantine path, and writes through that
    descriptor after the unlink. Nothing else can reach a quarantined entry.
- **PARTIAL:** if an archived entry changed after pack, an entry that was never archived
  appeared, or exclusive access was not established, those entries stay, the stub lists them under
  *Still here*, the local archive, `.sha256` and listing are kept, the ledger row has
  `status: partial`, `still_here` and `preserved_reason`, and the CLI exits 1. Nothing is ever
  deleted silently.

Nothing here trashes, moves, renames or updates a Drive file.

## Ledger

Each step, including refusals, appends one row to
`~/.local/share/brainlayer/drive-archive/ledger.jsonl` with `step`, `status`, `local_path`,
`archive`, `bytes`, `sha256`, `md5`, `drive_folder`, `drive_folder_id`, `drive_id`,
`uploaded_at`, `verified_at` and `removed_at`. Session URLs and credentials are never written to
the ledger. New state directories (`uploads/`, `manifests/`, `cleanups/`, and the state directory
itself) are fsynced into their parents when they are created.
