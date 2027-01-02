# BrainLayer Backup Strategy

Status: implemented for daily database snapshots.

## Decision

Take a consistent snapshot of the database: an APFS clone where the disk supports it, otherwise SQLite's `VACUUM INTO`. Compress it with zstd, or with gzip if you choose gzip or zstd is missing. Upload it to Google Drive through the Drive API with BrainLayer's own sign-in, `~/.config/brainlayer/drive-tokens.json`.

`brainlayer backup auth` creates that sign-in. It needs the client file of a Google desktop OAuth app: `~/.config/google-drive-mcp/gcp-oauth.keys.json`, or the path in `BRAINLAYER_DRIVE_CLIENT_PATH`. If BrainLayer has no sign-in yet and that folder holds one from the Google Drive MCP server, a backup copies it once.

Target folder, under `Brain Drive/06_ARCHIVE/backups/`:

- `brainlayer-db/` for the Mac whose machine id is `MacBook-Pro`
- `brainlayer-db-<machine-id>/` for any other Mac

`BRAINLAYER_BACKUP_DRIVE_FOLDER` names another folder. The file is `YYYY-MM-DD.db.zst`, or `YYYY-MM-DD.db.gz` for gzip.

**Backup lock.** With `BRAINLAYER_BACKUP_LOCK` unset or `off`, Drive receives a readable compressed database.
With `on`, BrainLayer opens and checks the encrypted `.db.zst.age` file locally before sending it.
With `trial`, it also sends a readable Sunday copy after the encrypted upload verifies.
If Drive reports a different checksum, the next run replaces only the damaged copy.
If you turn the lock off while a raw database sits beside its encrypted archive, cleanup keeps the raw file
on subsequent nights because it cannot prove the archive opens. Allow up to 18 GB for that file.

Schedule:

Daily at 03:17 local time via `com.brainlayer.backup-daily`.

After the first verified upload for this database, machine and Drive folder, a snapshot below 90% of the previous verified note count fails and stays local for inspection.
For an intentional removal, set `BRAINLAYER_BACKUP_ALLOW_NOTE_DROP=YYYY-MM-DD:previous_count:minimum_count` for both snapshot and upload phases (for example in their shared environment file) to approve that date or later until a verified upload changes the baseline.

Retention (owner ruling, 2026-11-22):

**Drive backups stay unchanged.** Nothing on Drive is trashed, moved, renamed or
permanently deleted by retention. Additive uploads remain a separate operation.
`BRAINLAYER_BACKUP_DRIVE_RETENTION` cannot enable remote cleanup.
After the lock is enabled, the newest readable copy stays on Drive indefinitely because retention protects the last verified copy of each kind.

**Local copies:** keep the newest **3 verified compressed daily snapshots on the M1**,
or **1 on the M4**. A local archive can go only when Drive currently holds the **same
snapshot**, with the exact filename, size and stored-byte MD5 proven by its latest
receipt and live listing. The current folder and machine property must both match.
A missing listing, revoked receipt, changed archive or unknown file authorizes no deletion.
Host selection uses the shared detector in strict mode: an explicit `m1`/`m4` override
or a recognised Apple M1/M4 CPU brand on macOS. Any other host keeps everything
and raises `backup-retention`. An unreadable weekly pin also keeps everything and alerts.
Stalled uploads without their own verified live Drive copy remain until a person moves
them (about 9.5 GB each on the M4). They can exceed the local count; the disk gate
then defers and alerts rather than consuming the M4's 40 GiB reserve.
Cleanup hashes the local archive again immediately before unlinking it. Unknown files
do not displace the verified cohort, so they can leave more files than the target count.
Host detection comes from `backup_heavy_gate`.

When upload admission is short of space, a newer locally verified compressed snapshot
may fill a local retention slot before its upload completes. Its latest receipt must
record a successful `integrity_check`, and its current bytes must match the recorded
artifact identity. Only older archives with their own exact, live-verified Drive copy
may then rotate. Pins, unknown files and unverified archives remain protected. The
staging lock covers proof, the fresh listing and cleanup. A receipt-only estimate of
allocated blocks from eligible, non-kept, non-pinned archives must first cover both
capacity gaps; otherwise admission defers without listing Drive or hashing payloads.
After the fresh listing and hash proofs, the sweep rechecks that the proven deletion
candidates still cover the gap before unlinking any archive.
Unchanged newer-file hash proofs are cached by device, inode, size, mtime and ctime
for the gate process; receipt eligibility is checked again on each retry. Space is
measured again after cleanup. This avoids keeping two snapshots solely while waiting
to upload one.

The file named by `.weekly-backup-pin.json` stays protected until its owner replaces or
removes the pin. A malformed pin refuses cleanup. One-off `*-pre-*.db` migration copies
are never automatically deleted. A newer verified snapshot reports older copies by path,
byte size and `superseded_by` in `one_off_copies[]`; this timestamp comparison does not
prove the migration's own verification. A person must rule on deleting them.

| Environment variable | Meaning |
| --- | --- |
| `BRAINLAYER_BACKUP_LOCAL_KEEP` | M1 local count; default above |
| `BRAINLAYER_BACKUP_LOCAL_KEEP_M4` | M4 local count; default above |

Counts must be positive integers; invalid values refuse cleanup. Library callers can
opt out of local cleanup with `remove_local_after_upload=False`. Filename-only legacy
pruning entrypoints do nothing: filenames cannot establish a live verified Drive copy.
A newer day's upload never authorizes deleting an unverified older day.

Drive policy comparisons are **read-only reports**, not cleanup plans with authority.
`backup_retention.drive_retention_report` reports counts, bytes and date ranges for two
rules. `keep_7_plus_monthly` keeps seven daily objects plus the latest daily from each of
the previous three completed calendar months. `configured` uses the settings in the next
section. To preview seven daily objects alone, set daily keep to 7 and monthly keep to 0. Historical dated raw `.db` files can
appear in that report, but local cleanup covers only exact compressed daily names
(`YYYY-MM-DD.db.gz` or `YYYY-MM-DD.db.zst`). The report has no service or mutation API.
The configured preview below still needs the owner's explicit instruction before
any future Drive cleanup can be enabled.

Local cleanup reads a fresh listing when the receipt-proven local cohort exceeds its
cap; otherwise `local_retention_inventory=within_cap` explains why no listing was
needed. Failed measurement records an error and a `backup-retention` alert while the
verified backup keeps its successful outcome. A changed same-size archive is retained.

## Database Drive backup rule (read-only)

The default rule is **7 daily + one per month for 3 months, per Mac**. The monthly
representative is the last dated daily backup in each of the previous three full
calendar months; the current partial month does not count. Daily and monthly
cohorts are combined without counting the same Drive object twice.

| Runtime setting | Default | Accepted values |
| --- | --- | --- |
| `BRAINLAYER_BACKUP_DRIVE_DAILY_KEEP` | `7` | Positive integer |
| `BRAINLAYER_BACKUP_DRIVE_MONTHLY_KEEP` | `3` | Integer from `0` to `120` |

These settings change the read-only selection report, independently for each Mac's
owned folder. They do not authorize Drive changes. The separate Drive-write gate
`backup_daily._drive_retention_enabled()` stays hard-coded **false**. Existing
`BRAINLAYER_BACKUP_DRIVE_RETENTION`, JSONL retention opt-ins, and a similarly named
write-enable environment variable cannot turn this database gate on. Enabling a
future cleanup needs Etan's explicit instruction and a separately reviewed change;
this implementation has no Drive cleanup actor. Local retention still uses its
own verified-copy requirements and per-host counts.

The backup records `drive_retention_selection` when its existing local-retention
inventory path reads Drive. A failed listing records the attempt time and error;
a missing report is not a zero-file inventory. `observability.json` reads those
records without contacting Drive and adds optional `backups.drive_retention` in
schema v2. Schema v1 is unchanged. The configuration remains visible even when
backup health is unmeasurable.

`drive_retention.rule` contains `daily_keep`, `monthly_keep`, `per_machine: true`
and `description`; `writes_enabled` is false and `config_error` is null or an
explanation. `machines[]` contains `machine_id`, `state`, `selected_at`, `error`,
`on_drive`, `named_one_offs_count`, `kept`, `kept_by_rule`, `unverified`, `pinned`, `would_remove` and
`monthly_representatives`. Each summary contains `count`, `bytes`, `oldest` and
`newest`; dates are ISO dates, and `selected_at` is the last selection attempt's
ISO timestamp. `on_drive` describes dated daily `.db`, `.db.gz` and `.db.zst`
objects only; named one-offs are counted separately and excluded from selection.

States are `measured`, `unmeasurable`, `not_run` and `stale`. Unknown or failed
selections have null summaries/counts. A rule change or calendar-month rollover makes the old report stale
until another inventory is read; old candidate counts are withheld. Invalid
configuration is reported rather than silently falling back. Reports are cached
observations at `selected_at`, not a claim that a fresh Drive listing was fetched
when settings opened.

Only receipt-verified dailies matching the live listing's exact ID, name, size,
machine, folder and MD5 can enter `would_remove`. The weekly pin and unverified
daily objects stay in `kept`; historical raw `.db` files without this proof also
stay kept. Only verified dailies fill the newest-N or monthly slots, using the same
receipt eligibility and ordering as the deletion selector. An unverified newest or
month-end object cannot displace the Mac's verified copy. `kept` is total retained,
including pins and unverified files; `kept_by_rule` is only the verified daily/monthly
cohort, and `unverified` separately describes the unverified dated objects. These two
summaries and `pinned` are disjoint buckets of `kept`, not additional files in the total.
`pinned` counts only verified weekly-pin files outside the rule cohort. If a verified
pin is also selected daily/monthly, `kept_by_rule` wins; an unverified pin stays only
in `unverified`. For both counts and bytes, `kept = kept_by_rule + unverified + pinned`
and `on_drive = kept + would_remove`. Old cached reports
without these summaries are unmeasurable until inventory refreshes. The unused legacy
`keep_7` comparison was removed; configured selection is the preview consumers use.
A missing monthly cohort is skipped, never backfilled from an older month.
An invalid Drive setting or report-only error records a timestamped selection
failure and `config_error` where applicable; it does not pause local cleanup.
`selected_at` is required on every measured or failed selection so BrainBar can
display its age. A measured report may remain weeks old within the same month.

## Agent transcripts: which sessions are backed up

The nightly transcript backup (`brainlayer.jsonl_backup`) archives every row of one table,
`src/brainlayer/backup_sources.py`. The coverage check reads the same table, so the job and the check
cannot drift apart.

**To add a tool, append a row** (name, folder, file patterns). A row's position is the `source-N`
folder inside every archive ever made, so rows are never moved, removed or inserted.

- Transcripts are stored as they are on disk. A `.jsonl.zst` is stored under its own name, still
  compressed; a restore decompresses it.
- **SQLite stores.** The first twelve rows keep their raw files: database, `-wal` and `-shm`, byte for
  byte. Every later row, except T3's database and the Cursor app's (below), archives one clean file per store instead. The job never opens the tool's own
  file: it copies the database with its log, copies again if either changed meanwhile, checks the copy,
  takes the logins out and writes what is left into one compact file. To restore, put that file in
  the store's place, with no `-wal` or `-shm` beside it. The archive records what the live store looked
  like at that moment, so a store in use is archived every night it changed (T3's database: once a week).
- **Other files in use.** A run passes over a file written in the last ten minutes, once. The next run
  takes it, in use or not, so a session that never rests is archived every second night. The copy may end
  in the middle of a line; the lines before it are whole, and the file goes again once it has grown.
- T3's provider folder matches any provider that appears there. `.claude-*` and `.codex-*` homes match too.
- Links are resolved. Two accounts that share one folder are archived once and counted on both lines.
- **Logins stay out.** The first twelve rows leave out exact login file names only (`LOGIN_FILE_NAMES`).
  A later row also leaves out names that say logins or settings (`PRIVATE_NAMES`, and names made only of
  login words). From the copy of a store it takes out two things:
  - The rows of every table whose name has a login word in it, in any case: `AuthTokens`, `api_keys`,
    `account`. The empty table stays, because other tables, views and triggers name it. No trigger runs
    meanwhile. **In a restored store, rows of other tables may point to an account that is no longer
    there.** Sign in again in the tool.
  - Login values in the other tables: columns such as `access_token`, `api_key` or `password`, and rows
    whose key has such a name. Each value becomes `removed-1`, `removed-2` and so on, the same label for
    the same value. Columns named `tokens` or `token_count`, and all numbers, stay.

  A store whose logins cannot be taken out is held back and named. The check's output counts per tool what
  this leaves out and names the emptied tables, because a conversation can have such a title and a table
  named `token_usage` is no login. A login typed into a conversation, inside a JSON text, in a search
  index, in a computed column or under another name is not found.
- A link in a later row that leads out of the home folder, or to a folder that only holds logins, is not
  followed. It is counted per tool.
- **Skipped folders.** A later row skips folders named for packages, caches or examples (`PRUNED_FOLDERS`),
  but never where a person can have chosen the name: below a folder of sessions, and in Gemini's folder of
  projects. What it still skips is counted per tool in the check's output.
- **One bad file never costs another its night.** A file or store that cannot be read, copied or checked
  is left out alone, and the log and the check name its tool, with a count and the reason.
- A file counts as backed up only when Drive's checksum of its archive was right and the archive is in
  the latest Drive listing. After a wrong checksum the run fails and the files are sent again.
- **When Drive cannot be listed,** the job relies on nothing it sent before: it builds a full archive, and
  no old files follow it. So a night with an expired Drive login builds a full archive too. The check may
  still count by the last listing that worked, and gives its date.
- **A second run on one date** uses the same archive name. It replaces the first archive only when tonight's
  listing has that very archive, by id and checksum. Otherwise the first one is moved aside and sent again.
- **Unconfirmed nightly uploads** have a hidden `.pending` marker naming the archive and its SHA-256.
  Keep the two together. Under the staging lock the job clears markers left by an interrupted
  publication when today's archive is missing or an existing dated archive has a different digest.
  After a successful night, even one with no new files, the job retries those
  exact bytes. The original archive date on disk counts toward the three-night alarm. A local-only archive
  has no marker and stays local on a quiet night. If an uploading run reuses the same date,
  it moves that unconfirmed archive aside and queues it for upload.
- Store and coverage copies have private, marked folders. After a day the job removes a leftover
  folder only when the marker matches that folder and every entry is an expected regular file.
  It names unmarked or unexpected folders on stderr and leaves them in place.
  Private T3 and Cursor chat copies have a separate folder prefix. The next job checks and removes
  these under the staging lock without waiting a day. If that fails, stores wait while plain files continue.

### T3's database and the Cursor app's state file

The nightly job backs up conversations held only by T3 and the Cursor app. Chats run in T3 through
Claude Code, Codex, Cursor's command line tool, Grok or Antigravity also have their own session files.
The backup already included those files.

Both apps keep sign-ins beside conversations. Before writing any chat, the job reads known sign-in
settings from the private copy, including Cursor's composer keys. It replaces matching values in kept
fields with `[removed]`. An unreadable sign-in source leaves that store out and turns the check red.
T3 session labels, device details and account identifiers do not count as credentials. Cursor settings
named for credentials and `secret://` entries count. For an unfamiliar `cursorAuth/` setting, the job
checks each string inside JSON separately and takes only strings of at least 16 characters with no
whitespace or `@`. A whole credential under eight characters is skipped.
At eight through fifteen characters it must stand alone, with no adjacent letter, digit, underscore
or hyphen. Encoded forms follow the original length. Inside structured settings only strings of at
least 16 characters count. Other credentials pasted into a chat and attached files may remain sensitive.

The file `src/brainlayer/store_rules.py` names the tables, kinds of rows,
columns and JSON fields that carry conversations. A new, empty file is made and only those are written
into it, in tables that the job describes itself: a default or a check in the app's own description of a
table can hold a value too. What is not named is never written, so its bytes are not in free pages either.
Other tables, search tables, indexes and triggers are not there. A table, kind of row or column that a later
version adds stays out until someone adds it to the rules; the check counts the rows left out by table or
kind and says which of these names are new, never a value. The same note gives each table's count of
distinct unrecognized JSON field names. A new object counts once, however many rows or keys it has.
The note excludes deliberate omissions and arbitrary tool keys. It shows no JSON field names or values.
T3 handoff history keeps attached review comments and leaves out separate excerpts of terminal output,
diffs and page captures.

The input and output of tools can have any shape. There only fields with a known name are kept (`text`,
`command`, `output` and so on), and of their text not what looks like a sign-in: the values the scrubber of
the memory pipeline finds, request headers, and what a label such as `token=` stands before. The same goes
for terminal lines, page elements and comments attached to a T3 message. The check counts what was taken
out ("values taken out"). An ordinary value under an unknown name is lost from the copy as well.

**What can still be inside: what a person typed or pasted into a chat, what an agent wrote, what a command
printed, and what is in an attached file, keys and passwords included.** The archives of all other tools
have such text too, because their session files are archived as they are.
An 8–15 character code can remain next to a hyphen, underscore, digit or letter in any alphabet, including Hebrew.
If a webhook secret is an ordinary word of that length, every standalone use of that word becomes `[removed]`.
When a short credential and a long one overlap, removing the short match can leave the tail of the long one.

**All or nothing.** A store is left out for the night, and the check is red ("could not be checked"), when
one of its tables or columns with conversations is gone, when one value in them cannot be read, or when a
message, an answer, a command, a plan or a summary has no text field any more. That holds wherever a message
sits: older Cursor chats keep theirs inside the conversation itself (`conversation`, `conversationMap`), and T3
keeps some inside a handoff, a notification or a question. The last good copy stays on Drive. The log names the table and the kind of row. No share of broken rows is allowed. A row of Cursor's
that has no value at all is not a broken one; such rows are counted ("without content").

How the live file is read: like every other store. The database and its write-ahead file (`-wal`) are
copied, copied again if either changed meanwhile, and SQLite opens only the copy, which then has the rows
that were still in the write-ahead file. T3 and Cursor are never locked. On the same disk the copy is a
clone, which takes no space. Where the disk refuses a clone, a full copy is made only if the reserve of the
backup's disk rule stays free after it (45 GiB on the M4, measured right before); otherwise the check says
"no free disk space for a copy" and the next night tries again. When the file never rests for one copy (five attempts in about four seconds),
it is left out that night and tried again the next. The new file stops where half of the free room for
old files ends, measured after the first copy.

**T3's database goes up once a week.** It changes all day, and every copy is a whole new one. The week starts
at the last upload that Drive confirmed, not on a fixed weekday (seven days, less twelve hours, because one
night's run can start earlier than another's). So a Mac that was off catches up on its first night, and a
copy that failed is tried again the next night. The check counts T3 as backed up with last week's copy and
prints the date. A night on which the copy was due and did not go up is named; it is red as "weekly copy is
due" from the third such night. A last upload with a date in the future (the clock ran ahead that night) does
not count: a new copy is due now, and the check says so. To send it before its week is over, run the job by hand:

```bash
BRAINLAYER_JSONL_BACKUP_WEEKLY_NOW=1 \
BRAINLAYER_PYTHON=/opt/homebrew/opt/brainlayer/libexec/venv/bin/python \
~/.local/lib/brainlayer/jsonl-backup.sh
```

A database larger than one
part still goes at most once in twelve hours. T3's attachments and Cursor's file have no such rhythm: they
go up on the night after something in them is new.

T3 (`~/.t3/userdata/statev2.sqlite`), from the migrations in T3 Code's source:

| Table | Why it is in | What is not in the copy |
|---|---|---|
| `orchestration_v2_projection_threads` | Titles and order of conversations | Provider, name of the provider account (`provider_instance_id`), modes; in the JSON all but names, dates, branch and origin, so also a guest link and model settings |
| `orchestration_v2_projection_messages` | Messages | `search_text`, `cjk_bigrams` (the text again); JSON fields outside the message |
| `orchestration_v2_projection_turn_items` | Every step: messages, thinking, commands and output, file changes, searches, questions and answers | Rows of the types `secret_request` (asks for a password or key), `link_request`, `feedback_request`, `handoff_request` and `checkpoint`; in an error, the address where an account confirms its sign-in |
| `orchestration_v2_turn_item_positions` | Order of the steps, numbers only. T3 removed it on 2 Jan 2027; the steps have the order themselves (`ordinal`) | |
| `orchestration_v2_projection_plans` | Plans and to-do lists | Any other kind of plan |
| `orchestration_v2_projection_runs` | Which answer belongs to which question | Provider, name of the provider account, model settings |
| `orchestration_v2_projection_subagents` | What sub-agents were asked and answered | Provider, name of the provider account, delivery state |
| `orchestration_v2_projection_context_handoffs` | The summary one agent gave the next | |
| `projection_projects` | Name and folder of the project | Scripts, model settings, icon and all other settings |
| `projection_threads`, `projection_thread_messages` | Conversations of T3's first version | Model settings, modes, pull request links and view settings |

None of these tables is where T3 keeps a sign-in. Those are in `auth_pairing_links` (pairing codes),
`auth_sessions`, `auth_connect_devices`, `peer_environment_links`, `issue_tracker_accounts` and
`scheduled_tasks` (webhook token and secret), and all of them stay out. So do the event log and the queues
(`orchestration_v2_events`, `orchestration_events`, `..._effect_outbox`), which repeat the conversations
with everything else mixed in. T3's provider sign-ins are files, which this row does not match.

Cursor (`~/Library/Application Support/Cursor/User/globalStorage/state.vscdb`): of the table `cursorDiskKV`
the keys `composerData:` (a conversation), `composerConvHeaders:` (the order of its messages) and `bubbleId:`
(a message with its thinking and tool calls). From `composerData` the two encryption keys
(`blobEncryptionKey`, `speculativeSummarizationEncryptionKey`) and every field not named stay out. The table
`ItemTable`, where Cursor keeps its access tokens and account address, stays out. Also out: `agentKv:`
(raw prompts sent to the model), checkpoints and editor state. Cursor publishes no description of this file;
the names come from [Doubleagent](https://seanthegeek.net/doubleagent/research/cursor.html),
[cursaves](https://github.com/Callum-Ward/cursaves/blob/main/docs/how-cursor-stores-chats.md),
[convoptics](https://github.com/brenoneill/convoptics/blob/main/docs/cursor-schema.md) and
[cocomem](https://github.com/cocoindex-io/cocomem/blob/main/specs/session_formats.md).

T3's attachments (`~/.t3/userdata/attachments`) are archived as they are. A message names its files by `id`,
which is how the file is named. Only real files in that folder go: a link, a file in a linked folder and any
SQLite file stay out and are counted. No other row archives T3's or Cursor's database either, whatever a
link or a second name for it is called.

**Switched on by the release that brings it.** These three rows have no switch of their own. The pull request
that adds them is the gate: it is merged only after the owner's own yes, and that yes means "in the nightly
backup from the next release on". To stop them again, their rows have to be taken out of the nightly run by a
change in the code and a new release; `BRAINLAYER_LAUNCHD_JSONL_BACKUP_ENABLED=0` stops the backup of all tools.
The target is four weekly T3 copies. Beyond four, the check reports the verified copies still listed
on Drive and their combined size before compression. Only the owner can approve removing an old one.
Even with transcript cleanup enabled, the job keeps chat archives. With chat sources configured,
cleanup also keeps archives without a verified receipt identifying them as free of app chats.

**To restore:** unpack the archive into an empty folder and open the file with any SQLite reader. It has the
conversations as the rules above name them, and it is not a file to put in T3's or Cursor's place: their
settings and T3's list of applied migrations are not in it. The check therefore speaks of "a part copy on
Drive" for these two, not of a backup.

`tests/test_store_rules.py` archives invented stores and compares every conversation row after a restore. It
also plants a sign-in in every other place and searches the archive for each of them.
`tests/test_store_leaks.py` has the ways out and the silent losses that a review found.

### Old files of an added source

The first run after a source is added would otherwise carry years of files at once. The nightly run
takes its normal files, plus each added source's newest finished file and the files of the last two
days (up to one part's size). After that run is uploaded and verified, the same job takes up to three
parts of older files, newest first, T3's provider folders before all others and the two stores with rules last.

| Limit | Value | Setting |
|---|---|---|
| One part, before compression | 1 GiB | `BRAINLAYER_JSONL_BACKUP_BACKLOG_PART_BYTES` |
| Parts per run | 3 | |
| Time for all parts | 75 min by day, 45 min from 20:00 to 06:00 (later jobs wait behind this one and have a window around 04:00), and never past the job's own limit | `BRAINLAYER_BACKUP_TIMEOUT_SECONDS` |
| Free disk left after a part | 45 GiB on an M4, 15 GiB elsewhere, and always 2 GiB of raw free space | |

The space check allows for the whole archive, tar and compression overhead, and the largest simultaneous
copy. It checks raw free space again while writing snapshots and the compressed archive.

Each part is its own archive (`claude-jsonl-backlog-...`), recorded before the next one starts, with a
row in `jsonl-backup-backlog.log`. A part that fails changes nothing about the nightly run. If its
archive was finished, it stays on disk and the next run sends that one first: a local archive without
proof on Drive is never deleted. Before it is sent, its files are compared with the checksums written when
it was made. A part that fails this is renamed to `.tar.gz.failed` and never sent; its files go into
another part, and the check is red until a person has looked at it and removed it. While three parts wait
or are set aside, no new one is made, and the free-disk limit above still holds, so the disk they take
stays bounded. A part passes over files in use and files that cannot be read; the ones behind them move on.
A file larger than one part goes alone, with its size in the log. The first part of a night starts with
the old files. The later ones start with the changed stores that do not fit into the nightly archive's one
part of store bytes, the store with the oldest archive first. The nightly log row says how many files and bytes were still waiting
(`backlog_remaining_file_count`, `backlog_remaining_bytes`).

### The coverage check

After each completed nightly run the job measures coverage and writes `session-coverage.json` beside its
state file. The health sweep compares that report with the nightly log. `brainlayer health-check` prints it.

- **Per tool, two integers:** session files on disk and session files in the backup. Codex plain, Codex
  compressed, Codex archived and each Claude account have their own line. One more line says whether
  the second Claude account's folder is a link. Tool names, integers and yes or no only.
- **New files outside every backup row.** The first night, the health check and menu show a note
  with the tool and file count. At the first measurement at least 18 hours later (one day with six
  hours of leeway), all unmatched files of that tool turn red, even if it replaces them every day.
  Missing or damaged history, an older record without times, or a clock that moved backwards means
  red immediately. Small JSON records in session folders follow the same rule.
- **Other reasons for red**, always by tool name:
  - a source's newest finished session (untouched for two days) is in no archive;
  - a file or store "could not be checked": it cannot be read, or it is damaged;
  - a folder that cannot be listed, when a file of a row could be in it or its name says sessions;
  - a file or store "in no archive for three nights", also when it is in use every night. Old files of an
    added source that still wait for their part are not in this count;
  - the last Drive listing that worked is more than three nights old, or there never was one;
  - a finished archive has waited three nights for Drive, one was set aside because it failed its own
    check, or three runs in a row moved none of the waiting old files;
  - a search is still incomplete at least 42 hours after the first incomplete check (three nights with
    six hours of scheduling leeway). Repeated runs on the same night do not advance the clock. A complete
    search clears it. An unreadable shared folder, a path too long to list or open, the 120-second scan
    deadline or a folder beyond 256 levels below the tool root can leave a search incomplete;
  - the measurement failed, is older than 54 hours, or is missing for the latest completed nightly run.
    A timeout (exit 124) publishes no report. The check keeps the last completed run's verdict
    and its original 54-hour clock. "Not measured yet" exists only before the first such run.
- The nightly log and report share a run ID. During the drain and scan a locked marker beside
  the log identifies the active run. A leftover marker without its lock cannot excuse an old report.
  A file whose identity or change time moved since discovery must still match the archived digest,
  even if the size and modification time match.
- A known gap is remembered by file. It ends when that file is in a row, has an exception, holds no
  session after all, or is gone. A missing or partial measurement never clears it.
- **Said, but not red:** unreadable private folders with no session name or matching source row,
  old files still waiting, files the next nights still have to look into (one
  night looks into 500 files per tool: half for those that waited longest, half for new ones; a waiting file
  keeps its place when it grows old), what was left out tonight because it kept changing or found no room,
  a Drive listing that failed tonight, links out of the home folder, databases that are not plain SQLite,
  an emptied login table whose name also says chats, new names in T3's or Cursor's store, and stores that
  wait for a decision.

The search looks at dot folders in the home folder, `.config`, `.local/share`,
`Library/Application Support` and T3's provider folder. A file counts as a session when it sits in a
folder named for sessions, or when its first lines or its table names look like a conversation. A tool
that keeps sessions in any other shape or place is not found. SQLite reads only a settled private copy,
at most 2 GiB including its log and journal. A database file that is not plain SQLite, for example an encrypted
one, cannot be looked into. In a folder named for sessions it follows the first-night rule. Elsewhere it is
a note with the tool's name.

To leave something out, add a `CoverageException` with a reason; one without a reason is refused. Keep it to
the folder that holds the copies, never the whole tool. A `*` or `?` stays inside one folder or file name;
`**/` stands for any number of folders. The search skips T3 source checkouts named by a full commit and
fixture scratch, VoiceLayer test homes, Codex plugin marketplace copies and runtime packages,
skill-creator evaluation runs, T3 simulator requests, Metro connection records in `.agent-device/metro-sessions`,
Cursor and Grok Bot restart records, FaceTime call records and tokenlayer's
versioned tests, live test fixtures and ratchet-live copies under `backups/after-merge-YYYYMMDDTHHMMSSZ`.
Session files beside these folders still count.

Grok session metadata under `agent-host-daemon/sessions/*/meta.json` travels with Grok's existing
session files.

**Not backed up, decision pending** — the check names each of these when present and leaves it out
of discovery while the decision is pending.

- T3's first database (`~/.t3/userdata/state.sqlite`) and development databases (`~/.t3/dev/*.sqlite`).
- Cursor's conversation search index and its local copies of cloud chats in `molten`.
- Codex seems to build `~/.codex/thread_history_*.sqlite` from session files. Verify that and coverage of
  older sessions before deciding to leave it out.

An install whose state file has no receipts yet uploads its files once more on its first run.

## Why This Approach

The database runs in WAL mode and has active writers from BrainBar, watch, and maintenance jobs. Copying `brainlayer.db` directly can miss WAL contents or capture an inconsistent file pair. The job takes its APFS clone, or its `VACUUM INTO` copy, in a way that gives one consistent snapshot without stopping the live services.

Direct Google Drive API upload is used because the post-repair machine no longer has Google Drive Desktop mounted at the old CloudStorage path. Historical DriveFS logs show the previous path was:

`~/Library/CloudStorage/you@example.com/My Drive/Brain Drive`

That mount is not present after repair, and `/Applications/Google Drive.app` is also absent. The API path avoids depending on that local mount.

## Implementation

### Admission and one-run overrides

On macOS the disk gate compares available-for-important-usage capacity (including
reclaimable space) with the phase peak, retained clone reserves and host floor.
Free-now must independently cover the phase peak, clone reserves and a 2 GiB raw
floor; purgeable capacity cannot satisfy that check. Other platforms continue to
use free-now for admission. A refusal names both available and free-now capacity.

Snapshot and `all` phases take the shared heavy slot and check memory pressure
and load. The load limit follows the Mac: two runnable threads per core, so 20 on 10 cores, read as
the 5-minute average, so one spike neither blocks a backup nor lets one in. On macOS, the memory check uses `kern.memorystatus_vm_pressure_level`
(1 normal, 2 warning, 4 critical), refusing at level 2 by default. Allocated swap
can stay high after pressure ends, so macOS does not use swap usage for admission.
An unreadable or invalid kernel level refuses admission with a reason. Other
platforms retain the swap-usage check. Upload
takes only a private upload lock, so one upload can run while builds hold the heavy
slots; it still passes disk admission using the upload verification peak. The
staging lock continues to serialize filesystem changes across all phases. Upload
admission probes it non-blocking and defers with `staging busy` while another phase
holds it. Upload custody logs default beside the private upload lock, separate from
the fleet heavy-slot log (`BRAINLAYER_BACKUP_UPLOAD_LOG_PATH` overrides this path).

On M1 and M4, a dated snapshot checks for a free slot at least every 15 seconds while waiting and counts the pressure window from the scheduled time.
If today’s archive still matches its verified upload receipt for this database, Mac and Drive folder, the snapshot succeeds without rewriting the archive or receipt.
A recovery retry after due time plus six hours ignores memory pressure and load immediately,
even with a short admission deadline. Disk and lock checks, occurrence validation,
and the admission deadline still apply. Runs without a dated occurrence measure
the window from their own gate start.

**Overdue backups.** A window counted from a process or a due time cannot see that every run before
this one gave up too. So the gate also reads the age of the last verified backup of this database,
local or on Drive, from the receipts in `backup-daily.log`: the clock the health check's local
backup row uses. Only receipts that name this Mac (`machine_id`, recorded since v1.5.30) count: a
copied home folder brings another Mac's log along. No process or Mac restart resets it. Once that backup is older than
`BRAINLAYER_BACKUP_OVERDUE_HOURS`, snapshot and `all` runs stop waiting for memory pressure and load
at once, and a run that is already waiting goes ahead at that moment. Disk space and another lane's
lock still stop it. An age that cannot be proven counts as overdue: no log, a log that cannot be
read, no verified backup of this Mac in it, or only receipts dated in the future. A receipt that
proves nothing can still revoke the backup it names. The log is read again under the lock, after the
disk check, and that one reading decides both whether pressure counts and whether the alarm shows. The
admission deadline is checked again after it, and once more after the waiting alerts are cleared, right
before the run is let in. This Mac's name is looked up once per run. A needless run costs a slow
hour, a needless wait costs the day's only copy. A first backup on a new Mac therefore shows the
alarm until it is verified.

A bad number in one of the numeric `BRAINLAYER_BACKUP_HEAVY_*` settings below, or in
`BRAINLAYER_BACKUP_CLONE_WRITE_BYTES_PER_SECOND`, logs a warning and uses the default; it never stops
the backup.

| Environment variable | Default / meaning |
| --- | --- |
| `BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB` | 40 on M4, 0 on M1; nonnegative host reserve |
| `BRAINLAYER_BACKUP_HEAVY_HOST` | Detected host; optional `m1` or `m4` |
| `BRAINLAYER_BACKUP_HEAVY_LOAD` | Two per core (20 on 10 cores); the 5-minute load average must be below this for heavy phases |
| `BRAINLAYER_BACKUP_OVERDUE_HOURS` | 26; age of the last verified backup past which heavy phases waive memory pressure/load and raise the overdue alarm; an invalid value logs a warning and uses 26 |
| `BRAINLAYER_BACKUP_HEAVY_PRESSURE_LEVEL` | 2; macOS kernel memory-pressure level must be below this for heavy phases |
| `BRAINLAYER_BACKUP_HEAVY_SWAP_GIB` | 9; on other platforms, swap usage must be below this for heavy phases |
| `BRAINLAYER_BACKUP_HEAVY_WINDOW_SECONDS` | 21600; after this, heavy phases waive memory pressure/load, never disk or locks |
| `BRAINLAYER_BACKUP_HEAVY_RETRY_SECONDS` | 600; admission retry interval |
| `BRAINLAYER_BACKUP_HEAVY_EXPECTED_SNAPSHOT_SECONDS` | 2400; reserved phase runtime |
| `BRAINLAYER_BACKUP_HEAVY_EXPECTED_UPLOAD_SECONDS` | 1800; reserved phase runtime |
| `BRAINLAYER_BACKUP_HEAVY_EXPECTED_ALL_SECONDS` | 4200; reserved phase runtime |
| `BRAINLAYER_BACKUP_HEAVY_LOCK_PATH` | `~/.<host>-heavy.lock`; heavy phases only |
| `BRAINLAYER_BACKUP_UPLOAD_LOCK_PATH` | `~/.brainlayer-backup-upload.lock`; upload only |
| `BRAINLAYER_BACKUP_HEAVY_LOG_PATH` | `~/.<host>-heavy.log`; heavy-phase admission log |
| `BRAINLAYER_BACKUP_UPLOAD_LOG_PATH` | Private upload lock path with `.log` suffix; upload admission log |
| `BRAINLAYER_BACKUP_DEFERRAL_ALARM_COUNT` | Deferrals of one occurrence before the alarm. Defaults to 144 except for scheduled M1 snapshots, which use elapsed time alone unless you set a count. |
| `BRAINLAYER_BACKUP_DEFERRAL_ALARM_HOURS` | 6; hours since an occurrence's first deferral before the escalation alarm |
| `BRAINLAYER_BACKUP_DEFERRAL_STATE_PATH` | `backup-deferral-escalation.json` beside `job-alerts.json`; per-job count and first-deferral time |
| `BRAINLAYER_BACKUP_DRIVE_LATE_HOURS` | 6; hours after the day's first verified local snapshot before the Drive-late warning; an invalid value logs a warning and uses 6 |
| `BRAINLAYER_BACKUP_ALARM_INBOX` | Unset; the fleet inbox path, set per Mac in the process env or `brainlayer.env` (each Mac has its own inbox file); unset or empty sends no inbox line |

**Deferral escalation.** Each gate deferral is counted against its occurrence (the calendar's
dated due time, else one undated wait per job and phase) in a state file, so calendar retries in
fresh processes add to one count. An undated wait has no day in its key: it runs across local
midnight until admission, and ends only once nothing has deferred for the hours threshold. At the
count or the hours threshold, whichever comes first, the gate raises one alarm: a
`<job>-deferral-alarm` job alert that BrainBar shows as a red dot, even when the producer health
verdict is green or stale (the verdict has no deferral check; the quiet "Backup waiting" line never
lights it), `BRAINLAYER_ALARM BACKUP_DEFERRAL_ESCALATED` on stderr and telemetry, and one
`### brainlayer-backup -> @orc` block appended to an existing inbox (a missing inbox is logged; the
alarm stands). Admission, a new occurrence, or the occurrence ending clears it; the health check
also sweeps every tick, so an alarm whose occurrence ended (an undated wait gone idle, a schedule
moved or disabled) clears even when no later gate run happens. Inbox fields are single-line and capped
(reason 300 characters, block 1 KiB). The
upload phase uses the same gate, so a deferred Drive upload escalates the same way.

**Overdue alarm.** While the last verified backup is past `BRAINLAYER_BACKUP_OVERDUE_HOURS`, a
snapshot or `all` run raises one `backup-overdue-deferral-alarm` job alert, scheduled, recovery and
manual runs alike. BrainBar shows it as a red dot and the health check lists it. It names the last
verified backup and one of three things: that load no longer holds a run back, what held the last
try back (another lane's lock, disk space), or why the last run failed. So a run that errors, before
or after it was let in, raises it too. The deferral alarm above counts one wait; this one measures the
backup, so a long wait on an old backup shows both. It is raised once per overdue backup, with one `BACKUP_OVERDUE` line on stderr
and one inbox block; later tries only update the cause. For a failed run that is the error its own
receipts hold: they carry the run's `run_id`, so an upload or another Mac that writes to the log
meanwhile is never named. The cause is one line of at most 300 characters, without secrets, and of a
path only the last name is left. When this Mac's name cannot be read, the alarm says that. It clears when a newer verified backup is in
the log, at the end of that run or at the next health check, and never because a run was admitted, a
wait ended or the setting was raised.

**Drive-late warning.** A Drive copy can be late without any gate deferral (queued behind the
nightly steps, a slow upload). The occurrence reconciler, which the M4 runs every 5 minutes through
`database-snapshot-recovery` and at the start of each scheduled run, raises one `backup-drive-late`
job alert once today's occurrence has a verified local snapshot and no verified Drive copy for
`BRAINLAYER_BACKUP_DRIVE_LATE_HOURS`. Its clock is `drive_wait_since` in the occurrence file: the
day's first verified local snapshot, so a restarted process or a second snapshot never restarts it.
BrainBar shows it as an amber notice (the local copy is safe; the dot stays red only for deferral
alarms). Drive verification clears it, and so does the day ending: at midnight the missed-day check
takes over, so one day never carries both. A damaged job-alert file raises and clears nothing and is
logged. With `BRAINLAYER_BACKUP_ALARM_INBOX` set, the raise appends one
`BACKUP DRIVE LATE` block per occurrence. A nightly run holds the calendar for at most its 2 h 45 m
reservation, so the warning can arrive up to that much after the threshold.

Apply a floor override to one invocation, without changing installed defaults:

```bash
BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB=20 /opt/homebrew/opt/brainlayer/libexec/venv/bin/python -m brainlayer.backup_daily
```

The override ends with that process. The raw floor, verification and pin rules
remain in force. Numeric settings other than the host floor must be finite and
positive; invalid settings refuse admission.

Repo files:

- `src/brainlayer/backup_daily.py`: creates and verifies the SQLite snapshot, compresses it, uploads it to Drive, and applies the retention rule above.
- `src/brainlayer/backup_retention.py`: pure daily-name, receipt-MD5 and per-machine selection used by cleanup and read-only dry-runs.
- `scripts/launchd/backup-daily.sh`: launchd wrapper installed to `~/.local/lib/brainlayer/backup-daily.sh`.
- `scripts/launchd/com.brainlayer.backup-daily.plist`: LaunchAgent template.
- `scripts/launchd/install.sh backup`: installs the wrapper and LaunchAgent.

Local logs:

- `~/.local/share/brainlayer/logs/backup-daily.log`: one JSON result per run
- `~/Library/Logs/brainlayer/backup-daily.out.log` and `backup-daily.err.log`: what launchd captured

Each JSONL result in `backup-daily.log` includes `backup_log_provenance`. Launchd/manual backup
runs use `real`; pytest sets `BRAINLAYER_BACKUP_LOG_PATH` to a temporary file and
`BRAINLAYER_BACKUP_LOG_PROVENANCE=pytest`. Heartbeat monitors should treat only `real` entries in
the production log as evidence of a successful scheduled backup.

Manual run:

```bash
PYTHONPATH=~/Gits/brainlayer/src python3 -m brainlayer.backup_daily
```

## Runbook: a stalled backup blocks new backups (low disk space)

**What you see.** BrainBar's Backups attention reads *"Latest backup stopped; last verified backup:
<date>. Not enough disk space; stalled backup kept: YYYY-MM-DD.db.zst. Move it to another disk, then
run the backup again."* Technical details shows error code `retained_stalled_backup_capacity`. The
failing receipt in `backup-daily.log` lists every retained file in `retained_stalled_backups`, and any
whose identity could not be confirmed in `retained_stalled_unconfirmed`.

**Why it does not clear by itself.** When a Drive upload stalls, its compressed snapshot (about
9.5 GB) stays in the backup staging folder, `~/.local/share/brainlayer/backups/` by default, so the
next run can resume the same upload. After 36 hours it can no longer be resumed. A newer day's
upload does not authorize removing this day's only copy. It stays until its own snapshot is
verified live on Drive or a person moves it. A new backup needs the free space the stalled file is
using. So while the disk stays full, every run stops here. BrainLayer does not delete the file itself,
because it has no verified copy of that day anywhere else.

**Safe action.**

1. Make sure no backup is running: `pgrep -af '[b]rainlayer.backup_daily'` prints nothing.
2. Move only the files the message names out of the staging folder, onto another disk (an external
   drive, for example). Leave every other file in that folder alone: `.backup.lock`, raw `.db`
   snapshots and attempt files are handled by their own rules.
3. Let the next scheduled backup run. It takes a fresh snapshot.
4. Once a newer backup shows as verified, the moved file is an extra point-in-time copy that never
   reached Drive. Keep it or delete it; BrainLayer no longer tracks it.

A file marked *identity unconfirmed* changed after its receipt was written (different size, path,
link count or name). BrainLayer cannot tell what it holds, so it never resumes or removes it. The
same action applies.

## Restore Drill

1. Pick the newest good snapshot from Google Drive. New snapshots are zstd
   (`YYYY-MM-DD.db.zst`); older ones, and any made with
   `BRAINLAYER_BACKUP_COMPRESSOR=gzip`, are gzip (`YYYY-MM-DD.db.gz`):

   `Brain Drive/06_ARCHIVE/backups/brainlayer-db/YYYY-MM-DD.db.zst`

   That is the folder for the machine id `MacBook-Pro`. Any other Mac has its own folder,
   `brainlayer-db-<machine-id>`. Check that you take the snapshot of the Mac you want to restore.

2. Make a private folder first. The snapshot holds the whole store, and other users of the Mac
   can read files in a shared temporary folder. Stop if this fails:

   ```bash
   umask 077
   restore=$(mktemp -d) && echo "$restore"
   ```

   Download the snapshot into the folder it prints. Run the following steps in this same shell:
   they use `$restore`.

3. Decompress and verify integrity, with the real date in the file name. For a gzip snapshot the first
   line is `gunzip -c "${restore:?}/YYYY-MM-DD.db.gz" > "$restore/brainlayer.db"`:

   ```bash
   zstd -d -c "${restore:?}/YYYY-MM-DD.db.zst" > "$restore/brainlayer.db"
   sqlite3 "$restore/brainlayer.db" 'PRAGMA integrity_check; SELECT count(*) FROM chunks;'
   ```

4. Stop everything that restarts jobs or writes to the store. First record what is loaded and
   what is switched off, so that step 7 brings back only the jobs that were on:

   ```bash
   launchctl list | grep brainlayer
   launchctl print-disabled "gui/$(id -u)" | grep brainlayer
   ls ~/Library/LaunchAgents | grep brainlayer
   ```

   Keep this list and the step 3 count. Stop on any error. During the drill, leave manual
   writers and job restarts off. Disable jobs across reboots with `disable` or `unload -w`.

   **`com.brainlayer.daemon.plist` is installed (consolidated jobs).** Use the installed
   Python to hold the maintenance locks while stopping the calendar and daemon. A child
   can outlive its parent without having opened the store yet, so wait for both sets of
   process groups. If busy, wait and retry. Continue only after `Supervisors stopped`.

   ```bash
   /opt/homebrew/opt/brainlayer/libexec/venv/bin/python -I - <<'PYTHON'
   import os, subprocess
   from pathlib import Path
   from brainlayer.launchd_consolidation import _acquire_maintenance_idle, wait_custody
   from brainlayer.migration_runtime import LaunchdRuntime

   home = Path.home()
   data = home / ".local/share/brainlayer"
   control = data / "supervisor"
   # The idle check skips missing locks. Cover the first scheduled run too.
   for path in (control / "maintenance.lock", data / ".maintenance.lock", data / "backups/.backup.lock"):
       path.parent.mkdir(mode=0o700, exist_ok=True)
       os.close(os.open(path, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600))
   locks = _acquire_maintenance_idle(home)  # held until this interpreter exits
   domain = f"gui/{os.getuid()}"
   runtime = LaunchdRuntime(domain, lambda args: subprocess.run(args, capture_output=True, text=True))
   calendar = "com.brainlayer.maintenance"
   if runtime.observe(calendar)["pid"] is not None:
       raise SystemExit("Maintenance active, retry later")
   for label, directory in ((calendar, control / "calendar"), ("com.brainlayer.daemon", control)):
       subprocess.run(["launchctl", "disable", f"{domain}/{label}"], check=True)
       runtime.stop(label)
       wait_custody(directory)
   print("Supervisors stopped")
   PYTHON
   ```

   Then stop the loaded BrainBar jobs:

   ```bash
   launchctl unload -w ~/Library/LaunchAgents/com.brainlayer.brainbar.plist
   launchctl unload -w ~/Library/LaunchAgents/com.brainlayer.brainbar-daemon.plist
   ```

   **It is not installed (one job each).** Stop the health check first, then BrainBar, then every
   other job that is installed. Stop the drain too. It can resume writing queued notes
   as soon as the database reappears, before you have verified the restore.

   ```bash
   launchctl unload -w ~/Library/LaunchAgents/com.brainlayer.health-check.plist
   launchctl unload -w ~/Library/LaunchAgents/com.brainlayer.brainbar.plist
   launchctl unload -w ~/Library/LaunchAgents/com.brainlayer.brainbar-daemon.plist
   launchctl unload -w ~/Library/LaunchAgents/com.brainlayer.drain.plist
   launchctl unload -w ~/Library/LaunchAgents/com.brainlayer.watch.plist
   launchctl unload -w ~/Library/LaunchAgents/com.brainlayer.hotlane-brainbar.plist
   launchctl unload -w ~/Library/LaunchAgents/com.brainlayer.decay.plist
   ```

   Do the same for each remaining `com.brainlayer.*` job in your list (index, T3 ingest, WAL
   checkpoint, FTS repair, maintenance and backup jobs), once it is idle. Unload legacy enrichment
   only if present and leave it retired:

   ```bash
   launchctl unload ~/Library/LaunchAgents/com.brainlayer.enrichment.plist 2>/dev/null || true
   ```

   **On both, before step 5:** the first command must show no `com.brainlayer.*` job and the second
   must show no open store files (skip it if there are none on disk). Resolve any error or
   remaining job or process before continuing.

   ```bash
   launchctl list | grep com.brainlayer
   lsof ~/.local/share/brainlayer/brainlayer.db*
   ```

5. Preserve the old files. Save the first listing, including inode numbers. Use a fresh
   directory and stop on a failed move. If no files exist, skip the move.
   Leave the empty `brainlayer.db.drain-seen` marker in place even for an older snapshot.
   BrainBar and the drain use it to wait for this store instead of creating a new one.
   This protection requires the folder and marker to remain accessible. If the folder
   disappears, a new store may be created and the queue may be unavailable.
   Each custom database path has its own `.drain-seen` suffix. BrainBar checks
   `BRAINBAR_DB_PATH` before `BRAINLAYER_DB` in its process environment. Setting a path
   only in `brainlayer.env` does not redirect BrainBar. Use the actual file name throughout.

   ```bash
   store=~/.local/share/brainlayer
   ts="$(date +%Y%m%d-%H%M%S)"
   mkdir "$store/corrupt-$ts" &&
     ls -li "$store"/brainlayer.db* &&
     (for file in "$store"/brainlayer.db*; do
        [ "$file" = "$store/brainlayer.db.drain-seen" ] && continue
        mv "$file" "$store/corrupt-$ts/" || exit 1
      done) &&
     ls -li "$store/corrupt-$ts/"
   ```

   Before copying, match every original name and inode (including `-wal` and `-shm`) to
   the second listing and check that only the marker, if present, remains for this store.
   **To start fresh instead of restoring**, with writers still stopped and the old files
   safely aside, move the marker into that same saved directory. Copy nothing and skip
   step 6: there is no file to check until BrainBar makes the new store. In step 7, load
   only the first two jobs (BrainBar), then run step 6's command. Load the other jobs only
   when it prints `ok`. The count starts near zero and grows as waiting notes replay.

   **To restore**, leave the marker where it is and install the verified snapshot:

   ```bash
   cp "${restore:?}/brainlayer.db" ~/.local/share/brainlayer/brainlayer.db
   ```

6. Verify the installed file before re-enabling services on either layout:

   ```bash
   sqlite3 -readonly ~/.local/share/brainlayer/brainlayer.db 'PRAGMA integrity_check; SELECT count(*) FROM chunks;'
   ```

   **Run step 7 only if the check succeeds, prints `ok` and gives the expected note count**
   (the step 3 count for the snapshot, a known good count for the old store).

   `unable to open database file (14)` does not mean the store is damaged. The `sqlite3` that
   comes with macOS answers this for a store in WAL mode that was closed cleanly, which the old
   store can be. **Only if no `brainlayer.db-wal` lies beside it**, check it this way instead. With
   a `-wal` present this form leaves out the newest notes, so do not use it then.

   ```bash
   sqlite3 "file:$HOME/.local/share/brainlayer/brainlayer.db?immutable=1" 'PRAGMA integrity_check; SELECT count(*) FROM chunks;'
   ```

   If step 5 or 6 fails, keep all jobs off. Compare the saved listing with `ls -li` in
   both directories. Leave originals still in place alone. If the copy started, move the
   failed copy and its own sidecars to a separate empty directory. Return only the missing
   originals from `corrupt-$ts`, keeping the main file and its sidecars together. Never
   overwrite a file or mix generations. Repeat step 6 on the reassembled old store.

   If the original is missing, the files are ambiguous or neither store passes both checks,
   **leave writers off and skip step 7**. Record the outage now (health checks are off too).
   Try another verified backup or ask for help before restarting anything.

7. Start BrainBar first and the job that restarts others last. Load only jobs that were on in the
   list from step 4. Keep retired enrichment jobs down ([retirement details](enrichment.md)).

   With `com.brainlayer.daemon.plist` installed:

   ```bash
   launchctl load -w ~/Library/LaunchAgents/com.brainlayer.brainbar-daemon.plist
   launchctl load -w ~/Library/LaunchAgents/com.brainlayer.brainbar.plist
   launchctl load -w ~/Library/LaunchAgents/com.brainlayer.maintenance.plist
   launchctl load -w ~/Library/LaunchAgents/com.brainlayer.daemon.plist
   ```

   Without it, load the remaining jobs of your list between the decay job and the health check:

   ```bash
   launchctl load -w ~/Library/LaunchAgents/com.brainlayer.brainbar-daemon.plist
   launchctl load -w ~/Library/LaunchAgents/com.brainlayer.brainbar.plist
   launchctl load -w ~/Library/LaunchAgents/com.brainlayer.drain.plist
   launchctl load -w ~/Library/LaunchAgents/com.brainlayer.watch.plist
   launchctl load -w ~/Library/LaunchAgents/com.brainlayer.hotlane-brainbar.plist
   launchctl load -w ~/Library/LaunchAgents/com.brainlayer.decay.plist
   launchctl load -w ~/Library/LaunchAgents/com.brainlayer.health-check.plist
   ```

8. Run a post-restore WAL checkpoint:

   ```bash
   brainlayer wal-checkpoint --mode TRUNCATE
   ```

9. The private folder still holds a full copy of the store. Delete it when you no longer need it.

## Monthly Drill

Once per month:

1. Make a private folder and download the newest snapshot from Drive into it, as in steps 1 and 2
   of the restore drill.
2. Decompress it there, as in step 3.
3. Run `PRAGMA integrity_check` and `SELECT count(*) FROM chunks`.
4. Record the snapshot date, chunk count, and command output in the maintenance log.
5. Delete the private folder.

Do not replace the live DB during a drill unless the live DB is actually corrupted.
