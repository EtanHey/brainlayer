# Changelog

## [Unreleased]

### Added
- `brain_expand` MCP tool — expand a chunk_id with N surrounding chunks for full context retrieval
- Groq enrichment backend support (`GROQ_API_KEY`, `BRAINLAYER_GROQ_URL`, `BRAINLAYER_GROQ_MODEL`)
- `[style]` optional extra: ChromaDB vector store as alternative backend
- `faiss-cpu` added to `[brain]` optional extra for fast ANN search
- Deferred embedding in `brain_store` — async embedding pipeline for faster writes (#76)
- Eval suite + entity injection in UserPromptSubmit hook (#72)
- C6 eval coverage expansion — 18 new test cases for search scenarios (#75)
- C7 failed query mining script — automated discovery of low-score searches (#74)
- C1+C2 lifecycle hardening — stale MCP process cleanup + WAL checkpoint on start (#73)
- Post-RRF importance and recency reranking (US-002) — boosts high-importance and recent chunks
- FTS5 expansion to index `summary`, `tags`, `resolved_query` fields (US-001)
- KG entity quality — validation, prompts, and cleanup pipeline (#69)
- KG rebuild pipeline with audit fixes (119 entities, 153K entity-chunk links) (#67)
- Groq rate limiter for enrichment backend (#68)

### Fixed
- BrainBar's backup busy rejection now carries a structured `error.data.brainlayer_error_code = "backup_snapshot_busy"` (`admitted: false`). The backup client treats that code, the legacy message, or an `isError` tool result that wraps either as busy, so a wrapped rejection no longer unlinks a still-running earlier VACUUM INTO target. `initialize` reports `serverInfo.backupSnapshotInProgress`. An aged, unmarked attempt from the current writer epoch is reclaimed only when BrainBar positively reports no snapshot in progress in that same epoch. A missing, unknown or restarted status keeps the attempt (Refs #1413).
- `brain_graph.py`: replaced correlated subquery with literal `'claude_code'` — eliminates N+1 subquery on large DBs (PR #62)
- Removed `tree-sitter>=0.21.0` from core dependencies
- `brainlayer serve` docs: removed non-existent `--http` flag
- `brain_expand` for manual chunk IDs — fixed lookup path (#78)
- Consolidated DB paths — single canonical `~/.local/share/brainlayer/brainlayer.db` across all scripts (#77)
- `brain_search` now returns `chunk_id` in results (#66)
- DB lock resilience — retry + queue for MCP writes and reads (#65)
- `format` parameter renamed to avoid Python builtin shadowing (BUG-005)
- Entity merge in cleanup script — UNIQUE constraint violation (#a125d68)
- Search validation hardened with backfill coverage (a108aff)

### Changed
- Service JSON compatibility: doctor and drain-liveness alarm details retain retired `enrichment_backlog: null` for one release. Doctor code `queue_paused_enrichment` becomes `legacy_queue_held`; drain-health state `drain_paused` becomes `drain_legacy_queue_held`. Removed codes: `enrichment_unloaded`, `enrichment_idle_with_backlog`, `enrichment_backlog_count_failed`. Enrichment CLI options `--enrichment-label` and `--enrichment-plist-path` are removed; callers must stop passing them.
- MCP tool count updated from 7 to 8 (brain_expand added)
- Brain graph clustering documented as Leiden + UMAP (was incorrectly listed as HDBSCAN + UMAP)
- Test count: 698 → 929 (after eval suite expansion and search hardening)
- `[kg]` optional extra documented in README and Optional Extras section
- Search: hybrid RRF reranking now incorporates importance and recency signals
- Embeddings: deferred from synchronous to async pipeline

## [1.6.55] - 2027-01-02

### Added

- T3 chats go into the session backup weekly; new T3 attachments and Cursor chats go nightly. Only named fields are copied, and the app's own sign-in values are taken out. A store whose sign-in settings cannot be read is held back with a warning.
- Health checks report the number and size of T3 chat copies beyond the newest four, and how many unfamiliar fields a chat store has. Older copies stay until the owner approves their removal.
- Daily database backups can be locked with age encryption and are opened once on this Mac before the upload. Off by default. A trial mode also sends a readable copy on Sundays.
- BrainBar, backup health and restore checks recognize locked backups.
- Health checks count unusual project names daily. `brainlayer health-check --private` shows them on this Mac.
- Question sets record an answer that changed, with the day from which the new one holds, and can score a saved run again by that day's answers.

### Changed

- Blind question sheets show dates and keep each question together. A set can be locked only when its answers are settled; an open question can be dropped with a reason.
- Search scores show current answers, hits by grade only and outdated answers side by side. Older keys keep their scores.
- Scoring with judgments needs a threshold of at least 2, and a third grading round refuses changes to saved first votes.
- T3 scratch chats appear together under `t3-scratch`, and new notes get the spelling of the one local repository their folder name fits.

### Fixed

- A damaged copy on Drive is replaced once. A second mismatch raises an alert and keeps the local backup.
- Text, tag, person, session, correction and git searches take percent signs and underscores literally, so unrelated notes no longer crowd out the wanted ones.
- The prompt hook's fallback skips archived, replaced and merged notes.
- Hooks and backup counts open a database whose path contains `#`, `?` or `%`.
- Previews of five maintenance scripts leave a missing or older database as it is and say why they cannot run.

## [1.6.54] - 2027-01-02

### Added

- For a question of five words or more, search adds "No strong match" and `weak_match: true` when the reranker scores every note shown as a poor answer. It is a hint and can be wrong. Searches that were cut short, an exact opening and cards with stored facts get no such line. The notes and their order stay the same.

### Fixed

- BrainBar starts a new search helper by itself when the old one is lost, instead of leaving that to the next search. Until the new one is ready, searches still use the simpler search. After five short runs in a row it stops and starts one only when a search asks.

## [1.6.53] - 2027-01-01

### Added

- Create blind packets from pooled search results and adjudicate grading disagreements.
- Lock balanced sets of 30 and record openings and new grades.
- Compare search results with paired ranges, missing answers and ungraded hits included.
- Import an older graded key as a single block while excluding dropped questions.
- Filtered file questions now show the branch, plan and start time for sessions in the file history.
- A stalled search helper now logs only the request kind, elapsed time and deadline for every request.
- The optional question recorder counts every search without a saved question in one group, whatever the reason, and writes it to `without-row.json` on the hour, only in groups of at least five. Status shows the total and how those searches ended, and no longer how many were private. `questions-record status --json` has `without_row` and `notice` in place of `private`, `dropped`, `failed`, `left_out` and `over_limit`. Old counts stay in the total.
- The recorder keeps its hourly writing after the clock is set back.

### Changed

- Repeated backup checks reuse the retention result while both scripts and the checker stay unchanged.
- The menu reads recent backup results with less processor time and can show a valid run despite damage elsewhere in the log.
- `brain_tags` labels index counts after 1.5 seconds for plain lists or 3 seconds for filtered lists and marks incomplete results at 4 seconds.
- `brain_recall` skips unused counts while showing the same summary.
- Multiword local searches look up names and aliases together to reduce time spent scanning the store.
- Reading a moved transcript again no longer adds a second copy of a shared turn to its session.
- Keep a repeated message with its own session even when another session has a closer near match.
- Keep the CPU idle check active when BRAINLAYER_FTS_READERS is empty.
- The watchdog respects pauses renewed just before a restart.
- Failed quarantine directory syncs leave the original record queued.
- Narrow local test selections can leave individual parts empty without failing the run.
- BrainBar waits when another Homebrew update is running and can retry without stopping services.
- A replayed turn keeps its own id when a similar turn of the same session lies near it.
- A scheduled store backup that finds too little disk space keeps its try and waits 15 minutes, then an hour each time, before it looks again.
- The disk forecast and backup gate allow for growth of leftover clones and recent unfinished copies.
- A tool whose sessions are in no backup is a note the first night and turns the light red from 18 hours later while any of its files stays out, even if the files change daily.
- Short date and tag searches can find more distant matches, keep wide results if a common tag and broad dates take too long to check together, and drop the incomplete notice when every match was ranked.
- Mask long hex values under clear secret labels while keeping ordinary IDs and checksums searchable.
- Recognize eight more key formats without labels and preserve their public prefixes in truncated text.
- Mask clearly labelled hex keys in stored notes while keeping short commit IDs readable.
- Search facts now show who acts on whom when a relationship points to the name you searched for.
- Living entries stay visible when observation dates age or cannot be read. Only readable alias dates limit when an alias works.
- Repeating the same correction in Python now succeeds after the old note was archived, without changing either note.
- A refused correction now explains what happened to the old note and names its successor or the note it was folded into when known.
- Archiving a note with unreadable metadata now explains why a reason cannot be saved. Archiving without a reason still works.
- An archived name with no current match now shows its own card marked “archived” before any partial match.
- Looking up a merged name now returns the surviving entry and its links. Current names still take priority.
- Entity and person cards now show who acts on whom for incoming relationships.
- Person cards rank literal context matches first, keep other memories, and say how many requested results the preview omits.
- Project lists show how many names are missing, and long tag lists suggest a narrower query.
- A stale correction now names the note that already replaced the original. Repeating the same correction still succeeds.
- Blank notes are refused before storage or queuing, and an existing blank note cannot replace another note.
- Unsubscribe removes all tags only when you omit the list. An empty list removes none, and invalid subscription and acknowledgement requests leave the agent unchanged.
- Trigram rebuilds now report read errors and show how many rows they actually processed.
- BrainBar saves the archive reason with the note and shows it in `brain_expand`. The receipt and saved reason both use the same scrubbed text.

## [1.6.52] - 2027-01-01

### Fixed

- A connection record of the iOS simulator helper no longer turns the session backup check red. A conversation beside it still does.

## [1.6.51] - 2026-12-31

### Added

- Large full-text searches can use up to four readers within the existing deadline when the Mac has idle cores. Set `BRAINLAYER_FTS_READERS=1` to use one.

### Changed

- Preview removal of a project relabel undo file with `--forget-undo --rollback-artifact FILE`. Add `--yes` to remove it after seven full days.
- Searches in a short date range or a rare tag skip parts of the text index that cannot contain a match.
- BrainBar asks the running supervisor for job status without starting a command for each check.
- On a Mac with at least 12 processors, 32 GB of memory and room to spare, the full local check before a push runs its tests in four parts at once and verifies that every selected test ran exactly once.
- Release checks say why they ran serially and record how many parts ran without changing which results can be reused.

### Fixed

- Before cloning the database, backups now ask macOS to free enough space to keep the Mac’s reserve intact. If space runs short again, they ask once more before compression.
- The backup warning now includes the space this Mac must keep free and accounts for the next snapshot method and any raw copies left behind.
- If an interrupted backup leaves two names for one raw copy, the next backup reserves space for it only once.
- During a backup, the space check shows the age of the last reading and keeps any existing warning. It no longer counts the running backup's own files against the next one.
- If the Mac cannot check the backup volume type, health uses a labelled reading up to 30 minutes old, just as it does when the check times out.
- Python saves now warn against retrying when a failed emergency write may still save the note.
- Python refuses notes containing NUL before writing. Older unreadable notes stay recoverable without keeping the retry worker awake.
- A fallback search no longer warns about missing results when it found every note with the tag.
- When you ask about a file, related notes respect your search filters alongside the edit history.
- File answers again show the branch, plan and start time for up to five editing sessions.
- A file search still shows related notes when the edit history cannot be read.
- On Macs with an M1-family chip, a database backup that fails late in the evening gets its last retry while a backup still fits before midnight.
- On the same Macs, session backups and other long jobs wait if starting them could cost the database backup that last retry. Other Macs keep their own retry times.
- `brainlayer setup --launchd` now installs all background jobs without a Google API key.
- `brainlayer mask-at-rest forget-undo` also removes the plan of that masking when it lies beside the undo file. It counts every other file there and leaves it alone.
- `brainlayer flush` also keeps the refused note and every later one waiting when the store is damaged, is not a database, or changed or was interrupted during the save. If a search vector cannot be made for a waiting note, the note is stored in its turn, and gets its vector later if it is still active then.
- `install.sh load` no longer stops halfway when macOS gives a very long answer about a job, and the BrainBar updater no longer overlooks a running backup when many processes match.
- Repeated turns now appear in each session that recorded them. Search shows identical text once and keeps changes such as `<` versus `>` separate.
- Short corrections such as “Stop.” keep their text and tag when they follow a long agent message.
- A skipped answer or a submission without text clears its session’s waiting question so a later answer cannot inherit it.
- Prompt capture now stays off when hooks are disabled or Claude runs non-interactively.
- A broken Unicode character no longer loses the rest of a question. Stop sees only complete prompts and reports when it included one.
- Duplicate undo names conflicting notes and keeps a survivor text correction when saved history proves which copy changed.
- Project label repair opens the database supplied with `--db` without looking up the default store.
- Undoing a project change keeps later tags and sighting counts. It warns and exits with an error if any notes changed or disappeared.
- Project relabelling saves only the current batch of undo records and drops an incomplete final line after an interruption.
- Undoing a search index repair stops if a later edit has changed the indexed words or their location.
- Deduplication undo stops if a note has disappeared or been replaced, keeping the receipt for retry.
- Project label undo now records the rows each batch changed and skips notes edited or replaced since then.
- Project label repair leaves ambiguous folder names alone unless the session or a known repository confirms the spelling.
- The health check leaves a job down if you pause it while the check is running and retries next time if a pause is in progress.
- If a resume fails partway through, the next resume skips jobs already confirmed running.
- The fleet watchdog lets each job's pause expire on time, even when another job stays paused longer.
- Searches by tag or date no longer reuse a short answer that may have missed matching notes.
- A search that stopped before checking every note with the requested tag or date now warns you even when it found nothing.
- Interrupted split release checks now give tests a second to clean up and stop children that started a separate session.
- When a split release check fails, it keeps the logs and names the last test each part started.
- Split checks now look for stray build files after all parts have stopped so a sibling's temporary output cannot fail the run.
- Search now finds new notes when another thread reuses a reader after a write.
- Graph cleanup keeps path names that own facts, including facts moved during a merge, and shows how many it kept.
- If Drive cleanup stops partway through, backup coverage no longer counts archives marked for removal.
- When callers disconnect, alerts show the longest wait and only call BrainBar slow after at least 30 seconds.
- The plugin saves permanently refused observations in quarantine, shows the file path and continues sending later events.
- The first-turn smoke check now fails when BrainBar refuses the search, even if it listed the tool.
- A repeated alert names the file that an acknowledgement belongs in. It said "the primary file", and an acknowledgement written elsewhere did nothing.

## [1.6.50] - 2026-12-30

### Changed
- For questions of five words or more, local reranking also reads up to ten notes that match the meaning even when the wording differs.
- For a very long question, local reranking now picks each note's passage by the words of the whole question (its first 16,384 characters), not only its beginning.

### Fixed
- Local reranking preserves rare exact openings, keeps near copies within their groups and fits more question words into long-note passages.
- Codex folder imports now pick up new messages after a repeated message was merged with an earlier one.
- Restoring a Codex transcript with the same size and modification time now triggers a fresh check on the next import.
- Codex folder imports finish the other files, report how many failed or stayed blocked, and exit with an error if any did.
- Codex sessions with the numeric ID zero now keep their session context.
- `brainlayer flush` replays waiting notes in order, so replacements retire the right note, sessions keep their history and separate notes with identical text stay separate. While the store is busy, held by another BrainLayer program or cannot be written, the refused note and every later one stay in the file for the next run.
- An old waiting note stays in its file if the delivery record belongs to a different reserved ID.
- If a waiting note moved by `flush --pending-only` matches an existing note, its receipt now works for retries and later replacements.
- `flush --pending-only` keeps session links and leaves notes that need to stay in order or remain separate for a full flush.
- File searches now show related notes first when there's no recorded history and give one message when nothing was found.
- Doctor gives notes imported during startup the usual time to get their search vectors.
- Searching by note ID with a date and file filter now returns the note only if the file matches.
- Fan-out searches keep the requested start time even when local midnight falls on a different UTC day.
- Interrupted topic chain builds leave the previous links intact and can be retried safely.
- Replacing a YouTube transcript compares the new chapters afresh and preserves links to notes from other sources.
- Exporting one project to Obsidian leaves other projects' plan notes alone.
- Obsidian exports report a note with a looping link as failed and continue with the remaining notes.
- Separate project exports to one Obsidian vault keep distinct histories for files with the same name.
- Obsidian exports keep session links working after titles stop matching and prevent new plans from taking another plan's note.
- The nightly backup check no longer flags a session that starts during the check if the next backup will include it.
- The nightly backup check searches folders down to 256 levels, and calls a search unfinished only after three real nights. Before, a folder 17 levels deep and three runs on one day were enough to turn the menu bar red.
- `brainlayer code-intel` and the session finish now use the same writer claim as the rest of BrainLayer. Before, one of them and another writer that started at the same moment could both write to the store.
- A program that is writing to the store keeps its claim when the Mac changes its time zone, or when another program runs in a different zone or language. Before, it could be taken for one that had ended, and a second program could start writing.
- On a busy Mac the BrainBar updater could overlook a line in the system's answer. It then refused a good app, or took an app you had not yet approved for approved. It now reads the whole answer.

## [1.6.49] - 2026-12-29

### Added
- BrainBar can put the best matching notes first. After `brainlayer rerank-model --fetch` installs an optional local model, it reads the passage of each of the first 20 results that fits the question, reorders them and moves near copies down. `BRAINLAYER_RERANK=off` in the settings file turns it off at the next search.

### Changed
- On Apple silicon with supported PyTorch versions, the loaded embedding model uses about 780 MB less graphics memory.

### Fixed
- `brainlayer doctor` gives old notes time to get a new search vector after a late import or a watcher merge.

## [1.6.48] - 2026-12-29

### Fixed
- Obsidian export repairs invalid Unicode, preserves YAML controls and links, shortens unsafe or oversized note names and gives sessions with the same title names that stay the same. It reports repairs and write failures, finishes the remaining notes, and exits nonzero if any write failed. Notes under earlier names remain in the vault.
- Codex folder imports restore missing session context and warn about unchanged conflicting passages without parsing the file again. They retry conflicts after upgrades or number mask changes and count sessions with numeric IDs.
- Codex folder imports now let SQLite recover interrupted rollback-journal writes before scanning sessions.
- Codex folder imports skip unchanged session headers and explain how to retry read-only journal recovery.
- `git-overlay --force` retries busy sessions, finishes the remaining sessions and exits nonzero with an unfinished count if any still need a rerun.
- BrainBar's daemon exits with the reason when it cannot open its socket: the path is longer than macOS allows, or creating, binding or listening on the socket fails. launchd then starts it again. Before, it logged the failure and stayed up without a socket, so no agent could reach it.

## [1.6.47] - 2026-12-29

### Fixed
- 2026-12-28 — File history and regression searches now match underscores and percent signs literally so a different file’s successful edit no longer appears in the results.
- 2026-12-28 — Topic chain searches with `--file` now treat underscores and percent signs literally so unrelated files no longer crowd out matches.
- 2026-12-28 — Index repair rollback keeps newer notes searchable by stopping if they occupy a row needed to restore a rebuilt, misrouted, duplicate or orphaned entry.
- 2026-12-28 — YouTube previews leave the database untouched, and single-video `--replace` keeps the old transcript and vectors until the entire replacement succeeds.
- 2026-12-28 — YouTube `--replace` reports and skips near matches from other sources and keeps the previous video if every passage is skipped.
- 2026-12-28 — Knowledge graph cleanup now preserves aliases and facts, keeps the target context on relevance ties and previews conflicts caused by earlier retypes and merges in the same run.
- 2026-12-28 — Searching by content type now finds matches inside a note even when stronger text matches of other types fill the candidate list.
- 2026-12-28 — The isolation proof now requires a fresh `--db` path for each run and preserves existing files and SQLite sidecars.
- 2026-12-28 — `brainlayer provenance confirm` now reports a missing or ambiguous entity and keeps the claim pending for retry.
- 2026-12-28 — The first Stop flush preserves tool observations added while the plugin creates its queue.
- 2026-12-28 — Stop and manual queue flushes now retry from the first failed observation without resending earlier accepted observations.
- 2026-12-28 — Stop starts no new sends after three seconds, saves progress in place so older plugins keep their appends, and reports unreadable records and blank prefixes over 64 MiB.
- 2026-12-28 — T3 provenance rollback now handles artifacts with more IDs than SQLite allows in one query.
- 2026-12-28 — Codex imports preserve each message’s timestamp so date searches find messages sent after midnight.
- 2026-12-28 — Codex folder imports pick up appended messages and warn before skipping files whose earlier messages changed.
- 2026-12-28 — Codex folder imports can again update older databases that lack the chunk alias table.
- 2026-12-28 — Unchanged Codex folder imports can finish while another writer holds the database claim.
- 2026-12-28 — Codex imports use the previous valid session time for malformed message timestamps and report how many had no earlier valid time.
- 2026-12-29 — Retrying an interrupted Codex folder import restores missing session context without reindexing saved messages.
- 2026-12-28 — Python entity lookups now exclude archived, superseded and merged notes from recent context and refreshed facts while retaining facts supported by active notes.
- 2026-12-28 — Obsidian exports match histories by exact path and keep links to existing suffixed notes when a conflicting file leaves the top 100.
- 2026-12-28 — Obsidian exports replace wiki-link punctuation in file note names and preserve the original paths for all 30 files linked from each session.
- 2026-12-29 — Obsidian exports preserve control characters in YAML paths and replace lone surrogates with U+FFFD so notes can be written as UTF-8.
- 2026-12-28 — `topic-chains` now builds each project independently and avoids adding a second copy of a global link when rebuilding a project.
- 2026-12-28 — If replacing BrainBar fails or is interrupted, the build restores the original or reports its location and keeps the new build if the original could not be moved.
- 2026-12-28 — Python entity lookups now show relationship expiry dates and retain facts from all eligible same-name entities.
- 2026-12-28 — Decay backfill previews count eligible chunks read-only and report missing databases or required migrations without creating or upgrading a database.
- 2026-12-28 — Python `brain_search` now respects sentiment filters on topic queries such as “history of migration”.
- 2026-12-28 — Python `brain_search` now honors content type, intent, source pattern, correction category and content class filters on topic, approach and recent activity queries.
- 2026-12-28 — `git-overlay --force` adds only missing file actions, preserving repeated edits and leaving earlier duplicates in place.
- 2026-12-28 — Legacy T3 imports replay when the newest stored chunk is missing after a restore, and previews leave bookmarks untouched.
- 2026-12-28 — Project relabeling and rollback now exit with code 3 and a retry command after 120 seconds without a commit on a busy store (adjust with `--busy-limit-seconds`).
- 2026-12-28 — Queued replacements now preserve the original note and its vectors when the replacement's status alone marks it inactive.
- 2026-12-28 — After a search reaches its log scan limit, the helper resumes at the next idle gap, retries failed blocks later and stays quiet on a fresh store.
- 2026-12-28 — The helper keeps retrying failed vector blocks but warns only once per block and error type until recovery or a new write-ahead log.
- 2026-12-28 — KG rebuild stats and backfill dry runs no longer create or migrate databases, and KG previews report missing schema details.
- 2026-12-28 — Embedding parity, KG cleanup preview, KG flag batches and noise quarantine previews now open the intended read-only database when folder names contain `#`, `?` or `%`.
- 2026-12-28 — Backups now download and check a replacement Drive copy even after an interrupted weekday upload, and if it also differs, keep the local file and alert once instead of uploading it again.
- 2026-12-28 — The watcher counts unread Codex archives toward the five-minute lag alert when a full or unreadable queue blocks them and clears that estimate as soon as the shared queue reports room.

## [1.6.46] - 2026-12-28

### Changed
- Search reads the exact vectors of its best candidates faster. While it is idle, the search helper notes where each vector lies in the store file, and a search then usually reads two pages for a vector it has located, instead of about 470. The rest it reads through SQLite as before, and results stay the same. After each start the helper learns the places in idle moments; with SQLite or APSW older than 3.53 it learns none.

### Fixed
- Searches stop repeating a long write-ahead log scan. The helper catches up during idle gaps and uses SQLite for exact vectors in the meantime.
- KG cleanup previews report invalid scopes in one line and label the approved prune count `approved_prune`. Cleanup rejects `--scope` with `--rollback`, and migration reports each import error once.
- Repeating `brainlayer hooks install` preserves the original hook backup. `brainlayer code-intel` now matches packages only to libraries, so a scan leaves same-named companies unchanged.
- Local backup rotation now checks retained files before deleting older copies, so same-size corruption cannot displace the last intact local archive. When a kept file cannot be verified, nothing is deleted and the backup alert names it.
- Restoring a conversation now archives reverted watcher chunks even when a queued batch takes several drain cycles to finish.
- Watcher health keeps unfinished Codex Zstandard archives in `catch_up.files_behind` and flags `bytes_behind_is_lower_bound` when only decoded backlog is known.
- When a full check finds that the Drive copy of a backup has other bytes than the local one, the next run uploads the local copy again under a new ID. When a full check ends without an answer, for example after a time limit, the next run repeats the full check. Before, a weekday run could mark such a copy as verified after a quick check.
- Read-only SQLite checks respect filenames containing `#`, `?` and `%`. Doctor shows both FTS index counts, and rebuilds report 100% drift for orphan rows in an otherwise empty index.
- Prevent two processes that open the memory store for writing from claiming the same database when one replaces the other's empty startup file.
- When a fault comes back after a break, the health check counts it as a new one: it again holds a restart back while a backup runs, and reports the fault again if restarts do not help. Before, an earlier fault could switch those checks off for good.
- BrainBar saves importance and tags together, refuses inactive replacements (a queued note is still saved and both notes stay), preserves trigram class routing during rebuilds, tracks only returned unread notes as delivered, and treats wildcard characters in entity names literally.

## [1.6.45] - 2026-12-28

### Changed
- `mask-at-rest undo` checks every saved vector against its SHA-256 before it restores any row. An undo file from 1.6.44 or older has no such checksums: undo still works, warns, and answers `vectors_checked: false`. 1.6.44 and older cannot read an undo file made by 1.6.45, so undo a masking before you go back a version.
- `brainlayer-scrub` gives each masked JSON key in an object its own numbered marker, so every value is still there when the output is parsed.
- `scrub-at-rest` and `mask-at-rest` refuse to start on the live store when they cannot read the queue folder or a file in it. No service is stopped and nothing is written.

### Fixed
- One unreadable queue file or queue folder no longer stops the whole nightly calendar. The maintenance step is put off, the backups still run in order, and the alert after several nights names the reason. The older separate maintenance job fails and alerts at once.
- An error in the progress report no longer makes the drain treat a saved file as failed. The save is counted first, and the error is logged once in each drain pass. If the store is replaced right after a save, that file is counted again when it is replayed.
- Resuming one chosen backup needs the file's id on Google Drive. Without it, the local copy is uploaded again. If there is no local copy, the run reports an error.
- Search keeps its ranked results when a session summary cannot be decoded as text. The answer says that the summaries are incomplete.
- In `kg_dedup.py`, a preview changes nothing. With `--execute`, deleting a listed entity and its case variants requires `--delete type:name` for each choice. Facts block deletion, and conflicting facts roll back the cleanup.
- The vec0 rebuild script now restores binary embeddings as bit vectors and stops before changing either index if a recovery table remains from an earlier run. The message says how many vectors from it the index still misses.
- `brainlayer migrate` and `python -m brainlayer.migrate` now require an unused offline path. They refuse to overwrite a database or its `-shm` or `-wal` files.
- KG cleanup preserves link relevance, context, mention type, relation tier, and weight through merges and rollback, respects zero approved prunes, and rejects missing or inactive merge targets.
- When Drive keeps one of two same-named JSONL backups, coverage now counts the surviving copy and excludes the trashed one.
- Repeating a completed dedupe rollback now leaves later chunk and alias edits intact. A fresh apply keeps the previous audit and captures new snapshots. Legacy snapshots with neither a run record nor a migration receipt block both operations. Only after verifying an interrupted apply, use `--rollback --confirm-interrupted-apply` to recover. Roll back a dedupe or a KG cleanup with the BrainLayer version that ran it: 1.6.44 and older do not know the run record or the saved link details.
- SQLite integrity checks now open paths containing `#`, `?` or `%` correctly. Doctor flags leftover search rows when their content class is empty.
- ChromaDB migration refuses leftover SQLite journals and identifies partial destinations. KG cleanup now previews scope counts without opening SQLite unless you request execution or rollback.
- Entity merges preserve active and superseded facts and their sources. When two entities share fact text, cleanup stops and reports their IDs. Case-insensitive lookups skip that pair and continue with other spellings.

## [1.6.44] - 2026-12-28

### Added
- `scripts/relabel_project_names.py` gives older worktree notes their repository's name. It only shows what it would change until it is run with `--apply`, and `--rollback` takes the change back. It never runs by itself.

### Changed
- The alarm for lost requests says when callers gave up waiting, how many requests that was and the longest wait. The old sentence with its full counts stays when BrainBar caused a loss, refused a connection, or had more read and write errors than callers who left, and when many connections open and close without answers.
- An open connection alarm shows its newest cause, also after a buffer overflow or when connections do not come back after a restart. This sends no second message.
- The command line no longer loads asyncio when it starts, unless the command needs it, so it starts a little sooner.

### Fixed
- An interrupted open of the memory store no longer leaves a writer counted that is not there. Before, the lock file could stay after the last writer in that process closed (#2063).

## [1.6.43] - 2026-12-28

### Changed
- The Stop hook puts a finished turn in the queue instead of writing to the database, so a busy database no longer slows the end of a turn. Answers under 30 characters are still left out.
- New notes from a subfolder or a worktree are filed under their repository when the session names its folder or the folder's name leaves no doubt. This also works after the worktree is gone. Otherwise the old name stays. Folders that differ only in punctuation, such as `site.com` and `site-com`, cannot be told apart. Older notes keep their old project name.
- BrainLayer now needs apsw 3.49.0 or later.

### Fixed
- A search limited by a common tag and a common day ranks the few notes that have both instead of missing them. If the match takes too long or finds too many, the search works as before and can still miss some. The answer does not say so, but it is not reused for a repeated search.
- The queue cleanup checks that the database is still the current one before and after it removes queued notes. If the database was swapped meanwhile, the notes go back for replay. A partly finished queue file needs hard links for this. A replay that keeps failing can delay that session's later notes, and only the drain log shows it. Replaying a retired enrichment update can restore an older summary.
- A finished turn whose answer quotes a checkpoint marker is saved. A prompt that asks for a checkpoint is still left out.
- An enrichment replay that is interrupted during a write rolls that write back.
- BrainBar's Last store shows whether a queued save succeeded, also when its client left before the write finished.
- An update looks at a stray BrainBar copy again before it asks it to quit, and waits for copies it already asked.

## [1.6.42] - 2026-12-28

### Changed
- `brainlayer doctor` counts missing vectors and checks their age in one pass per time window.
- Outbound telemetry uses fixed categories, including index stages, plus measurements and short machine hashes. File names and messages stay local.
- BrainBar retries search helper warm-up automatically after an update, so the first search no longer has to start it.
- BrainLayer clients verify that local services run as your user before sending a request.
- BrainBar answers saves without making callers wait for older queued notes to replay.

### Fixed
- BrainBar's look at its waiting notes no longer makes an empty folder where the store's folder was moved away. The notes are stored once the folder is back.
- `brainlayer health-check` reports three search helper failures without a successful helper response even when BrainBar still answers.
- Maintenance and writer locks retry a timed-out process check once on busy Macs.
- BrainBar falls back to its database when the search helper fails, rejects negative result counts and treats zero as five.
- Searches that combine two lookups now say which one failed and return the first error if both fail.
- BrainBar keeps recognizing the last complete list of names when a database refresh is interrupted.
- Repeating a search after a failed ranking lookup now retries immediately instead of reusing a weaker result for a minute.
- `reembed-backfill` skips a note whose vector cannot be written for the rest of the run, finishes the other notes and exits with code 1 so you can retry. It stops after the batch that reaches 200 failures in a row.
- Health checks now report a folder or an access error at the store path and hold repairs until the store returns.
- BrainBar keeps answering other clients’ pings and searches while a queued save waits for the file lock.

## [1.6.41] - 2026-12-28

### Changed
- `brainlayer pause` preserves earlier holds and reports supervisor-owned jobs. Use `resume --label` to lift just one hold.
- BrainBar’s own search finds file mentions and exact-path edits when the helper is away, busy, too slow or finds nothing.

### Fixed
- Python saves explain skipped replacements and keep notes that quote JSON-RPC messages, including after a queue retry. Health explains how to recover refused saves, and a refused fallback stays in its original file.
- When the store is missing, search timeouts no longer restart the helper or trigger a false repeated-repair alarm.
- Python saves and queue retries keep both notes when replacing a personal note requires confirmation.
- Search and entity facts now show notes that quote a JSON-RPC message; a note that is nothing but one such message stays hidden.
- When a known store is missing at startup but its folder and marker remain, BrainBar queues new notes and resumes automatically when the store returns.
- BrainBar updates clear queued backups when an older copy is already gone from disk and LaunchServices.
- Supervised job logs are capped again, with a whole-file snapshot before the first cut above 50 MiB and fewer repeated T3 alarm lines.

## [1.6.40] - 2026-12-27

### Added
- `brain_search` takes `date_from` and `date_to`: a day or a time on this Mac's clock, both ends included. A wrong date is an error, never an empty answer.
- An optional record of agents' search questions on one Mac, to test search changes on. It is off by default, ends on a day you set and leaves out private questions; see `docs/configuration.md`.
- New default folders are private to your account when BrainLayer or its hooks create them. Existing ones become private when BrainBar or the drain next starts.

### Changed
- A search by meaning with a tag or a date range ranks every note that fits, up to 20,000 notes, so matches for a rare tag are no longer cut off.
- On startup, the drain stores waiting notes first and checks fallback files in the background. Busy markers retry on the next sweep.
- BrainBar retries if the store changes while opening, explains replacements even when SQLite reports a disk I/O error, and queues affected saves.
- When an entity search falls back, its logs and telemetry leave out the question and the entity name.
- The drain waits when a store it has seen goes missing and keeps queued notes if it detects a replacement before cleanup.
- Other writers can keep saving notes while a healthy store checks tags and search indexes on open.
- Consolidation updates unchanged helpers from earlier releases and preserves local edits for manual review.
- Health and doctor flag held notes after a failed origin check. A damaged hold file no longer blocks unrelated notes.
- BrainBar search and person cards hide ended relationships and facts from hidden or retired notes.
- Waiting notes keep their identity across retries, replacements save even when the old note is missing or personal, and exact searches follow repeated notes’ receipts.
- New watcher notes in a batch reach the store sooner when the queue is draining cleanly.
- The daily T3 audit checks exact text matches once per message before looking for split chunks in each conversation.
- The drain still checks for work every half second by default and refreshes an unchanged empty queue heartbeat every five seconds.
- BrainBar refreshes menu activity counts from a shorter read and reuses recent timestamps between writes.
- BrainBar's window measures its pages again only when something that decides their height changed. A hidden window is fitted while hidden, at the latest a quarter of a second after the last change.

### Fixed
- The T3 reader skips refused messages and keeps saving later messages and threads.
- A scheduled prompt that T3 joins under its own marker is no longer read as the owner's words.
- T3 import and audit now recognize words across scripts. In Hebrew, English and other languages, they also recognize complete sets of session rows when the watcher drops a short closing line or joins prose around code. Existing copies stay in place.
- Decay now rejects batch sizes below 1 before opening the database.
- BrainBar keeps answering pings while a backup or another writer delays recording a subscriber notification.
- The watcher skips closed system reminders and recognized machine paragraphs when tagging corrections, including across long message splits.
- BrainBar refuses reads and changes against a replaced store, queues new notes, and holds automatic health-check restarts while the file is missing. Restart BrainBar after restoring a different file.

## [1.6.39] - 2026-12-26

### Changed
- A failed search check leaves BrainBar running during a live backup copy. A new backup can clear a closed, unfinished copy older than an hour before checking disk space. Scheduled backups log each cleanup decision in the gate log. Retries leave the files in place.
- The watcher pauses reads for deferred files while other sessions keep indexing. Watcher health reports retained entries under `catch_up.deferred` and counts unread bytes paused for T3 linkage separately from lag (#672).
- Python now scrubs secrets from store content, tags, project and nested metadata before writing either queue, including agent fallback notes. Fallback appends no longer reread the backlog (#695).
- BrainBar skips unrelated process details and counts the last 24 hours of agent writes in SQLite during dashboard refreshes.
- BrainBar no longer scans search indexes while saving, archiving, replacing or replaying notes (#697).
- Daily backups reject snapshots that lose more than 10% of notes and keep older copies for recovery (#681).
- Tests for concurrent reads, tooltip timing and socket queues now isolate the conditions they check.
- Nightly maintenance keeps health-check available to restore stopped services after a crash, reports removed jobs once, and preserves an operator’s fleet watchdog pause. Scrub failures name services that could not restart.
- Scheduled indexing skips model work when matching text already has a vector. On busy Macs it checks later files and computes one batch every five minutes.
- Failed or interrupted store opens now release their SQLite connections and writer locks before retrying or returning an error.
- A store that is dropped without being closed now releases its database files, and a closed store its memory, instead of both staying until the program ends.
- Scheduled M1 snapshots check for a free slot every 15 seconds and recognize an already verified backup from earlier today. Pending copies keep their original machine and Drive folder.
- Fallback notes from tracked files require the repository folder to be named in `scopes.yaml` and use its mapped project. Replay and status list held notes. The drain saves held lines in separate .held files so other writes can proceed. Status counts those files.
- BrainBar separates incomplete queue tails, rejects NUL in notes, preserves distinct recipients and deferred lookups, and stores directly during queue contention. If only queueing is possible, a two-second append lock timeout keeps nothing and returns `ERROR`. Replay stops at the first SQLite lock. Python replay preserves Unicode separators, `brainlayer flush` keeps non-object JSON lines and `brainlayer status` counts damaged pending lines.
- The watcher and Python memory store now keep distinct Hebrew, mixed-language and symbol-only notes separate while recognizing repeats of older notes. Near matching stops for any note with a non-Latin or accented letter, even “café” in an English sentence.
- Transcript coverage flags missing reports for completed nights and rewritten sessions, checks databases on private copies, and keeps looking for gaps when a tool is inaccessible. Test copies and unrelated private folders no longer trigger the three-night alarm.
- Transcript backups keep unmarked scratch folders, clear stale upload markers, retry unconfirmed nightly archives even after source rotation, and protect the free-space reserve while packing older sessions.
- The watcher skips malformed text blocks, drops reverted holds on rewind, alerts on held notes, keeps other sessions catching up, saves scrubbed plain text when classification or chunking fails, and detects same-size rewrites after an interrupted poll.
- `repair-vectors` checks the repair file before undo, keeps undo available when only a text hash differs, refuses stale copies on resume, checks disk space before each write batch, and counts only successful repairs toward `--limit`.
- BrainBar limits primary word searches to 600 ms across search, think and recall, and warns when results may be incomplete.
- Keyword search now reads exact opening matches from the same snapshot as the other hits and retries on the next request if time ran out before that lookup.
- Search keeps facts from visible merged duplicates and finds visible mentions of hidden or retired IDs. BrainBar filters person memories, listed tags and unread counts by search visibility and preserves exact tag spelling. Python context requests report unsupported filters.
- BrainBar keeps the last text counts and their time visible during refresh, avoids false gaps when notes arrive, and releases its database read between batches so the write log can reset.
- Prompt entity cards skip archived, superseded and merged notes. A missing `BRAINLAYER_DB` file now leaves the default database untouched. Paths starting with `~/` resolve under the user’s home folder.
- Macs without five-minute snapshot recovery retry a failed store snapshot after 15 minutes and then 60 minutes, with at most three attempts per scheduled backup and a last retry by 23:18 local time by default.
- The search helper now follows a restored database without a restart and refuses to answer while the replacement cannot be opened. BrainBar's own fallback search still needs the restart that the restore steps ask for.
- `reembed-backfill` now skips notes edited, made ineligible, or given a vector during encoding so an older vector cannot overwrite a newer one.
- BrainBar's backup notices now say which copy is late, the database or the conversations, name the tools whose files are not in any backup, and show a missing conversations copy beside a signed-out Google Drive.
- Session backups now include Grok daemon metadata. Coverage reports pending T3 and Cursor files separately from missed sessions.
- The drain reads end-of-turn notes that a Stop hook leaves in the queue: it keeps their folder, prompt mark and edge spaces, and stores an answer that quotes a JSON-RPC line. No released hook writes them yet.

## [1.6.38] - 2026-12-26

### Changed
- A new session starts with the notes saved for its repository in the last 14 days, newest first, instead of old lines that share the repository's name. When the store is slow it shows what it found in time.
- Queue draining checks for duplicates before taking the write lock so other writers spend less time waiting.
- Masking of keys, tokens and passwords in notes that are already stored can be rehearsed, run in small steps and undone; ID and bank account numbers stay readable. Nothing is masked until somebody starts it (#2048).
- With the supported local BGE model, the search helper gave its first full answer in a median 1.14 seconds, down from 4.60 seconds on 180,000 invented notes in the #2045 benchmark.
- `brew upgrade --cask` opens BrainBar again after the upgrade when the cask quits it. That copy blocked `brainlayer brainbar activate`, which then stopped the daemon too, until a person quit the copy. An activation that somebody starts now asks such a copy to quit first. If the copy does not quit, activation names it and leaves the services as they are.
- Doctor and nightly vector checks skip setup on healthy stores and still repair outdated search triggers. Full startup skips complete tag and search pointer refills.
- BrainBar reads indexes and rechecks changed notes for its search coverage figures, avoiding repeated scans of every note while idle (#2050).
- BrainBar recognises its own Drive sign-in updates so a status check no longer starts a loop of new checks (#2040).
- The session check no longer turns red for source copies, test data and runtime packages that T3, tokenlayer and Codex keep on disk, for skill-creator's test runs, Grok Bot's crash records or FaceTime. Codex's thread history store and the files attached to T3 messages are not backed up yet; the check names them as waiting for a decision. The nightly transcript backup now also takes Antigravity's prompt history and conversation summaries.
- Scoped Python push tests now include source-wide writer checks, including both names of a renamed file (#2049).
- An eligible scheduled job (excluding indexing) cut off by a restart is tried again the same day instead of waiting for its next scheduled time, at most twice per run. A backup whose snapshot still verifies for the destination continues with the upload.
- Macs without five-minute snapshot recovery retry a failed store snapshot after 15 minutes and then 60 minutes, with at most three attempts per scheduled backup and a final cutoff at 23:58 local time.
- Fast search now fits up to 7,340,032 notes. Doctor and BrainBar warn at 85% of either the note limit or the limit on allocated slots (#2057).
- Python writes reuse SQL fingerprints and stop tracing finished transactions to avoid growing overhead on reused connections.
- BrainBar checks for build changes every five seconds without starting Python each time a ready installation is unchanged. It repeats the full check within three minutes.
- The release check now rejects Homebrew formula drift and requires the exact package-specific reason for an older BrainBar cask.
- Stop treating T3 agent messages, task results, scheduled prompts, PR watch updates and system notifications as user corrections.
- Scrub secrets before queueing failed stop-hook writes and emitting alarm text. If scrubbing fails, withhold the text and record the failure.
- Incremental T3 imports read only new and changed messages of threads they have checked before, also while the session grows.

## [1.6.37] - 2026-12-26

The times below are the middle of repeated runs on an M4 with invented notes, on a busy machine, each pull request measured alone. None of them was measured on an installed Mac.

### Changed
- The memory look-up before each prompt reads only the names that the words of this prompt can match, instead of all names, and prints the same text. The whole hook went from 78-107 to 36-59 ms. **The package does not contain the two changed hook files. They are copied by hand, and until then an installed Mac keeps its old hook.** The package alone brings one part of the gain, also to the old hook: a library of about 30 ms is loaded only for a prompt with a Hebrew word (#2039).
- A search reads the nearest notes only until its list is full, reads their vectors once instead of twice, and goes through the known names once instead of once per word. Ids, order and scores stay the same. With 500,000 notes a whole request went from 363 to 244 ms in one run and from 561 to 359 ms in another. A question of common words gains less. The time log names three more stages, and BrainBar must be updated too to show them (#2041).
- A question that looks like a file name, such as `main.py`, and questions with "history of", "how did i" or "where was i" now use the search helper's in-memory copy of the vectors too. Answers stay the same, except that on a store without SQLite's statistics notes at exactly the same distance can change places. With 509,000 notes a file question went from 820-1,000 to 150-223 ms. These routes still ignore the caller's tag, source, date and importance filters, as before (#2044).
- A search with a tag starts from the notes that have both the words and the tag, in the search helper and in BrainBar's own search. For up to 1,000 exact tag entries with text index pointers, the helper uses those entries so a tag like `bug` need not score every `bug-report`. A finished search gives the same ids, order and scores. With 500,000 notes the text part of a rare tag with a common word went from about 605 ms, where the time limit cut it off, to 6-9 ms. A common tag with a long question can still be cut at the helper's 600 ms. The answer then carries a mark for that, but only for a client that asked for the timing data; any other client is not told. The older way still runs when more than 200,000 notes have both, for a tag without a letter or digit, and in the search helper for a tag that JSON may hold as something else than text, such as `1` or `1.5`. Search by meaning still looks for the tag only among the nearest notes and can miss some (#2043).
- The text part of a plain question in the search helper scores only the notes that can reach the list. A finished search gives the same ids and order. With 500,000 notes, 12 plain questions went from 189-214 to 96-119 ms. Questions of two or three words gain little, and a question of only common words can still run out of its 600 ms. When the significant words exceed 500,000 matches together and the rarest has 20,001–180,000, the helper first ranks notes with that word and another significant word. If the clock stops while reading notes, completed batches can still contribute. BrainBar's own search is not changed by this (#2042).

### Fixed
- The weekly decay job now skips notes archived or replaced while a batch is running, including in dry-run counts.

## [1.6.36] - 2026-12-25

### Changed
- A search no longer waits for a whole batch of new notes to be embedded. The search helper answers waiting searches between the model's layers, one at a time, and the batch's vectors stay the same. Once searches have held a batch for 5 seconds it runs to its end, so new notes keep advancing, more slowly while searches keep coming. On an M4 with 180,000 invented notes, the middle search during a batch went from 2,582 to 246 ms on the processor and from 530 to 112 ms on the graphics chip. That is a bench, not an installed Mac (#2035).
- After a write by another program, fast search reads only the chunks of binary vectors that got new notes instead of all of them, and it compares the vectors faster, with up to three threads. Results and their order stay the same. It still reads everything after a rebuild, a vacuum, a full writable open of the store, or when its own check fails. On an M4 with 400,000 invented notes, this one step after a new note went from about 50 to about 4 ms. That is a bench, not an installed Mac (#2036).

### Fixed
- BrainBar sends subscribed agents the note as it was stored, and `brain_update` answers with the tags as stored. Both used the text the caller sent, so a credential that was scrubbed from the store could still go out. When queued notes with the same text but different tags are replayed together, the subscribers of each now get a push, not only those of the first (#2027).
- Release checks only, the app is unchanged: the release tests no longer fail when the test run is more than an hour old or because `uname` was missing from their test path, and five source files now select their own tests before a push instead of the full suite (#2030).

## [1.6.35] - 2026-12-25

### Added
- `BRAINLAYER_MASK_PERSONAL_NUMBERS=labelled` masks labelled ID and bank account numbers when text is stored. It is off by default, and notes already stored stay as they are. `brainlayer doctor` shows the value in effect (#2013).
- `brainlayer mask-at-rest` (prepare, apply, verify, undo) replaces labelled credentials inside a store and can put them back. `apply` and `undo` are dry runs unless given `--apply` (#2017).
- `brainlayer repair-vectors` (census, run, check, undo) repairs notes whose stored vector came from another model, which vector search cannot find. `run` and `undo` are dry runs unless given `--apply`, and `brainlayer doctor` warns about such notes. The two old BGE-M3 scripts and `reembed-backfill` now refuse to write another model's vectors into a store, and the offline ChromaDB importer embeds such vectors again and no longer stores zeros for a text it cannot embed (#2018).
- The nightly transcript backup covers more agent tools, all listed in one table, and leaves out logins it recognizes by name. The health check turns red and names a tool whose sessions are not backed up. T3's own database and the Cursor app's `state.vscdb` are not covered yet (#2021).
- The optional health relay sends critical alerts on after 5 minutes in plain words, repeats an open alert every 2 hours until someone acknowledges it, and says once when it clears. It can also call a webhook. The relay is installed separately; upgrading BrainLayer does not update it (#2023).

### Changed
- Fast search compares a query with one in-memory copy of the binary vectors instead of asking sqlite-vec each time, and keeps the same order for equal distances. It falls back to sqlite-vec when that copy cannot be used (#2012).
- The Python test job in CI has a longer time limit (#2020).

### Fixed
- Fast search keeps the text matches it has already ranked when its 600 ms run out. A search of only common words can still end with no text matches (#2014).
- The secret scrubber keeps finding names, and references that only name a setting, readable. It masks chat-bot tokens of the common shape without a label (#2015).
- One slow `brain_search` no longer holds up other BrainBar clients. The local fallback stops after about 8 seconds and says that the search was cut short instead of answering "No results found" (#2016).
- Writer telemetry and the watcher's archive check no longer drop SQLite's lock on the store while the same process is using it (#2019).
- With personal-number masking on, a label and its number are also masked when they sit in neighbouring tags, and a bank word before a site name counts as a bank label (#2022).
- Jobs that can hold the store's write lock, and the watcher, no longer run as macOS background jobs, which a busy Mac can starve while other writers wait. They give way through `Nice`, and an upgrade changes jobs that are already installed (#2024).
- A BrainBar search test no longer fails by chance when another thread takes a connection number. The app is unchanged (#2025).
- The daily backup's load limit follows the Mac's core count and the 5-minute load average. Once the last verified backup is more than 26 hours old (`BRAINLAYER_BACKUP_OVERDUE_HOURS`), a run no longer waits for load or memory pressure, and one alarm stays up until a new backup is verified. Low disk space or another job's lock can still stop it, and the alarm says so. A run that fails while the backup is that old raises the same alarm and says why. Only this Mac's own receipts count. A bad number in a `BRAINLAYER_BACKUP_HEAVY_*` setting logs a warning and uses the default instead of stopping every backup (#2026).

## [1.6.34] - 2026-12-24

### Added
- The `brainlayer-scrub` command masks personal numbers it recognizes by their format. Stored memories stay unchanged (#2006).

### Fixed
- Nightly and weekly maintenance let recent writes drain from the queue before pausing other jobs. Deferred runs normally retry after nine minutes (#2009).
- Fast search now gives full-text matching and the opening-words lookup a shared 600 ms, up from 50 ms (#2010).

## [1.6.33] - 2026-12-24

### Added
- Create `~/.config/brainlayer/entity-cards-off` to hide entity cards in prompt hooks while keeping ranked notes. Cards are on by default (#2004).

### Fixed
- Interactive search finds a note by its opening words, including one- to three-word queries and notes saved before embedding, even when shorter partial matches crowd it out (#2002).
- The secret scrubber catches labelled values in escaped JSON, both Notion token formats, values spanning scan windows, and a second labelled value beside a known token. Short `key` and `stable_key` identifiers stay readable (#2003).
- The write queue now filters near-duplicate candidates to the incoming note's UTC week before ranking them. In a replay of 500 paired writes, mean and worst-case processing times fell while the median rose, excluding commits and embedding (#2005).

## [1.6.32] - 2026-12-23

### Fixed
- When a search names a known entity, the notes now come from the normal ranked search instead of a separate entity-only search. The entity card, when requested, is added beside them instead of replacing them. (#2000)

### Changed
- The [search benchmark](scripts/search_latency_bench.py) distinguishes verified misses from answers found by a local fallback. The [latency guide](docs/search-latency.md) includes the 23 December runs on 1.6.31. (#1999)

## [1.6.31] - 2026-12-22

### Added
- BrainBar measures each stage of every search. Clients receive timings in `result._meta.ms` only when they set `params._meta["brainlayer/timing"]` to JSON `true`. All other search replies stay unchanged.
- `initialize` now reports the app's build commit in `serverInfo.gitCommit`.
- [The search benchmark](scripts/search_latency_bench.py) runs 50 fixed questions through the installed client. See [Measuring BrainBar search latency](docs/search-latency.md) for instructions and how to read the results.

This release measures search latency. It does not make search faster.

## [1.6.30] - 2026-12-22

### Fixed
- A job that died on December 19 left the first M4 slot locked, so the daily backup deferred on December 20 and 21. On an Apple M4 (or with `BRAINLAYER_BACKUP_HEAVY_HOST=m4`) and the default locks, the backup now tries the second slot when the first is held. It still defers if both are held and never reclaims either lock. BrainBar now says when a stopped job still holds a slot; the backup log names each slot and what is known about its holder (#1994).
- A queued upload that finds its snapshot already verified on Drive now finishes successfully without reporting “Database backup failed”. CI now runs the backup model check when any pinned backup source changes (#1995).

## [1.6.29] - 2026-12-11

### Keep the search helper on CPU while nobody is at the Mac, and warn when the Drive backup is late

- The BrainBar search helper loads its MPS copy of the embedding model only while someone is using the Mac (#1992). After `BRAINLAYER_HYBRID_MPS_PRESENT_IDLE_S` (default 600 s) with no keyboard or mouse input, or when the idle time cannot be read, queries and batches run on the CPU copy and a loaded MPS copy is released. On an unattended Mac the helper therefore embeds and indexes on CPU (the in-process passage fallback, used only when the helper is unavailable, still encodes on MPS when available): the M1's daily 14:00 index pass commits about 5,000-6,000 chunks instead of about 10,000, so its backlog shrinks more slowly. `BRAINLAYER_HYBRID_MPS_POLICY=always` restores the 1.6.28 behaviour; `never` keeps the helper on CPU.
- When today's local backup is verified and its Drive copy is still unverified after `BRAINLAYER_BACKUP_DRIVE_LATE_HOURS` (default 6), BrainBar shows one amber `backup-drive-late` notice; it clears when Drive verifies or hands off to the midnight missed-day warning (#1991).
- Changed from 1.6.28: an unreadable `job-alerts.json` (a read error, invalid JSON, or JSON that is not an object) is no longer replaced at midnight by a file holding only the missed-day alert (which lost every other alert in it). That file is left byte-identical, a warning names it, and the missed day stays queued until a tick finds the file readable (#1991). A valid object with one damaged entry (for example `{"other-job": 1}`) is not protected: the next alert write still drops that entry.

## [1.6.28] - 2026-12-11

### Halve BrainLayer's memory: one embedder per Mac, leak fixes, a memory scoreboard

- Each Mac keeps one embedding model: the BrainBar search helper serves embeddings for the other BrainLayer processes, holds a CPU copy when idle, and releases its MPS copy after `BRAINLAYER_HYBRID_IDLE_UNLOAD_S` (300 s) without use (#1986). A manual `brainlayer reembed-backfill` run still loads its own model while it runs.
- BrainBar no longer holds every BrainBus line in memory, and frees a closed window's views (#1988).
- `scripts/memory_scoreboard.py` reports BrainLayer processes' memory, read-only, on either Mac; failed probes mark totals partial instead of reading as zero (#1984).
- A backup that keeps deferring behind the heavy-work gate raises one alarm (#1987).
- The calendar index survives a reboot instead of re-embedding everything (#1989). A checkpoint written by an older release still replays once after this upgrade, and a system without file birth times replays when its device identity changes.
- The retirement guard keeps working when httpx is not installed (#1985).

## [1.6.27] - 2026-12-09

### Keep failed schedule edits and identify BrainLayer to MCP clients

- A failed BrainBar schedule Save keeps the user's edit and shows the error, including when saving an On/Off change (#1979). If another client changed the schedule first, the Save reports the conflict and shows the newer schedule instead of the edit.
- MCP `initialize` identifies BrainLayer with its title, description, website, purple SVG icon and release version, while preserving the `brainbar` server name and both backup status fields. The registry manifest carries valid package arguments and socket configuration; `brainlayer mcp-stdio-bridge` launches the existing bridge, and the README carries the PyPI ownership marker for a later MCP registry publication (#1981).

## [1.6.26] - 2026-12-07

### Keep slow BrainBar searches alive and admit overdue M4 backups

- The health-check canary and its heal ping use the intended 10-second default, covering the 6-second hybrid search budget plus 4 seconds of margin. Memory pressure holds both helper recycling and daemon restarts, and local heal logs record the pressure level and ping outcome (#1977).
- Dated M4 backup retries measure their six-hour pressure window from the scheduled due time, so same-day retries past that window can run while disk and lock checks still apply. On macOS, backup admission uses the kernel memory-pressure level instead of retained swap usage; BrainBar describes that wait as “this Mac is busy.” Non-macOS swap gating is unchanged (#1978).

## [1.6.25] - 2026-12-06

### Schedule BrainLayer jobs individually in BrainBar and the CLI

- In BrainBar Jobs, set each scheduled job's time and On/Off state and save it independently. Each row explains what its job does and shows the next run from the saved schedule. Always-running jobs explain why they have no schedule, and Backups describes what it backs up (#1975).
- Use `brainlayer schedule list --schema 2` and `brainlayer schedule set --schema 2` for per-job schedules, including the weekday for weekly jobs. Every schema 2 save must pass the row's current revision with `--if-revision`; a save without one is refused. The shared schema 1 schedule stays available to older clients until the first schema 2 save; after that it is read-only, even if the job times later match again (#1973).

## [1.6.24] - 2026-12-05

### BrainBar's tabs, Activity chart and agents read cleanly, and scheduled M4 backups run first

- The Activity chart draws saves, session lines and reads on one scale with one labelled axis, so a taller mark always means a bigger number (#1968).
- On macOS 26 and later, the tab strip's empty padding at both ends is trimmed so it no longer exceeds the gap between tabs (#1969).
- Pressing on the tab strip, dragging and letting go lands on the tab under the pointer in one motion, including past the end of the strip. Only one highlight shows at a time, and hovering another tab no longer shows a second pill (#1971).
- The "Your agents" popover shows each provider's logo, as the pipeline strip does, and names the Cursor provider "Grok Build" (#1970).
- The scheduled M4 database snapshot runs before indexing, and a deferred snapshot is retried the same day (#1965).
- A Homebrew update that breaks Node no longer stops BrainBar; the update receipt reports the failure while the verified BrainBar keeps running (#1960).
- Equivalent local pre-push runs share one passing full-suite result, and two timing checks tolerate slow runners (#1964, #1963).

## [1.6.23] - 2026-12-04

### BrainBar tracks swipe progress and BrainLayer makes backup schedules editable

- BrainBar's tab highlight moves with the page during a horizontal swipe. It settles with the page on release and returns with it when the swipe is cancelled (#1955).
- Use `brainlayer schedule list` and `brainlayer schedule set backup` to choose a maintenance and backup time, turn automatic runs off or on, or restore the default. Schedule changes are recoverable and refuse to run during maintenance. Saved settings survive keg upgrades, and BrainBar shows a verified disabled schedule as Off (#1956).
- In BrainBar’s Backups and Jobs pages, change the backup time and turn automatic runs off or on. Changes save in the order you make them, and the reason for a failed save stays visible (#1957).

## [1.6.22] - 2026-12-03

### BrainBar uses native tabs and gives each Activity chart its own scale

- A slow horizontal swipe tracks only as far as the neighbouring page and settles on the page the selection shows (#1949).
- The page tabs and the 1 h / 3 h / 24 h Activity switch use one native segmented control. macOS draws selection, press and focus (#1950).
- The Diagnostics window uses BrainBar's shared palette and type. Light mode uses the app background, and clipboard failures use the same red as other errors (#1952).
- Overview → Activity shows saves and reads by agents in the upper chart and session lines in the lower chart. Each chart has its own scale (#1947).
- CI allows the hosted macOS Swift job to run for up to 45 minutes (#1951).

## [1.6.21] - 2026-12-03

### The watcher publishes health snapshots during long polls and `doctor --read-only` skips write probes and alarm emission

- BrainBar's window and VoiceBar use the same glass tab control from one shared file (#1939)
- Drawers that already sit on glass host their tabs at the toolbar's 36 pt height (#1945)
- BrainBar checks its instance-lock file before writing its PID: a symlink, a non-regular file, another owner, an extra hard link or a file writable by group or others is refused (#1943)
- Upgrades refuse a malformed maintenance schedule. Only a daily schedule with whole-number Hour and Minute is accepted, so an empty schedule, which launchd would run every minute, is refused (#1941)
- The watcher publishes `watcher-health.json` snapshots during long polls. `updated_at` advances only on committed progress or a completed poll, so blocked work can still be marked stale. Queue writes sync once per batch (#1942)
- `brainlayer doctor --read-only` skips the write probe and alarm emission and uses a guarded snapshot when available. A flat ten-second queue sample with backlog alone is a warning. Unmeasurable drain progress can still be fatal (#1944)
- CI: changes to the service supervisor run the macOS launchd policy job, which now fails when a required test skips (#1946)

## [1.6.20] - 2026-12-02

### Upgrades accept the 14:00 backup schedule, the backup holds the heavy slot only for its snapshot, and BrainBar's agents column centres a running harness's logo and count

- Upgrades reconcile the maintenance job's new 14:00 schedule instead of refusing with "explicit replan required"; an existing install keeps its current launcher type (#1937)
- Release the backup heavy slot before the Drive upload; the lock now names its owner, and the snapshot window follows the configured calendar start, so the 14:00 run takes its snapshot (#1934)
- BrainBar: in the agents column, a running harness's logo and count are centred together; idle logos unchanged (#1938)
- Name installer-owned BrainLayer jobs on a first install where the Golems job app is available, so Login Items lists them by name; existing installs keep their launcher until a later adoption release (#1931)
- Verify BrainBar ZIPs for tags that predate the verifier (#1933)
- Skip the real-child resource-policy tests when the suite runs niced, and run them on the macOS CI job (#1935)
- Docs: UI work names both design skills in the PR body (#1926)

## [1.6.19] - 2026-12-01

### BrainBar's tabs follow your swipe in Apple's glass, future updates (from 1.6.19 on) no longer crash a background Python, and the updater's backup copies stop counting as a second BrainBar

- BrainBar: a running Cursor is silver, not pink (#1925)
- Keep updater and release copies out of BrainBar discovery (#1929)
- Stop BrainBar from launching Python during updates. This takes effect from the next update; the 1.6.18 → 1.6.19 update may still show the dialog once (#1930).
- BrainBar page tabs follow the swipe on the system's glass (#1924)

Carried forward from 1.6.18: Run the nightly backup calendar at 14:00 instead of 03:15 (#1928).

## [1.6.18] - 2026-12-01

- Add resumable Drive archiving with verified copies, protected-file rules and live-reference checks (#1919).
- Add `brainlayer-scrub` to filter stdin using secret patterns and a local SHA256 index (#1923).
- Run the maintenance calendar, which carries the nightly database backup, at 14:00 instead of 03:15 (#1928).

## [1.6.17] - 2026-11-30

### BrainBar shows running agents on both Macs through T3 Code, uses Apple's native tab controls, and says why a backup is waiting

- Fix Codex counts when a descriptor is revoked (#1911)
- Check after each install that exactly one BrainBar app is visible to Spotlight and LaunchServices, at /Applications/BrainBar.app (#1916)
- BrainBar: the Activity chart keeps one range while the picked range loads (#1914)
- fix(backup): count reclaimable disk, an unslotted upload, no two-snapshot deadlock (#1918)
- Explain why BrainBar backups are waiting (#1913)
- Count running T3 agents on both Macs in BrainBar (#1912)
- Put BrainBar's page tabs on the system segmented control (#1920)
- Put BrainBar's 1 h / 3 h / 24 h range switch on Apple's segmented control (#1921)
- BrainBar's agents panel shows both Macs (#1915)

## [1.6.16] - 2026-11-29

### BrainBar no longer idles at a full CPU core: the menu-bar icon stops redrawing itself when its appearance has not changed

- fix(brainbar): stop idle CPU caused by status icon redraw feedback (#1909)

## [1.6.15] - 2026-11-29

### BrainBar's Activity chart draws equal counts at equal heights, with a labelled scale for each half; the running-agents count holds up under large tool output, other users' processes and odd files; Codex's running count is blue and a running Antigravity shows its real logo colours; and the watchdog's update-custody check now actually reaches the running watchdog

- BrainBar Activity chart: equal counts draw equal heights, and each half's scale is labelled (#1901)
- fix(brainbar): bound and verify running-agent samples (#1904)
- BrainBar: Codex is blue, and a running Antigravity wears its real logo colours (#1905)
- fix(install): consolidate refreshes the supervisor-run script copies (the #1891 deploy gap) (#1906)
- fix(relay): a sleeping Mac's watcher is not stale (#1907)

## [1.6.14] - 2026-11-28

### BrainBar's tabs now follow your fingers on the trackpad and settle on one spring; the Pipeline's line captions sit on their lines and the Drive and Local copy panels fit their content; the Pipeline shows how many agents are running per harness; the Activity range switch uses the same glass selector; BrainBar's watchdog and health check no longer restart it during an update

- health check: do not restart BrainBar after a failed search check while the Mac is under memory pressure (#1887)
- BrainBar tells a client its tool list changed after expand_palette (#1888)
- Let waiting M1 backups reserve the next heavy-work slot (#1890)
- fix(brainbar): keep supervisor revival out of update custody (#1891)
- fix(health): defer BrainBar heals while the updater holds custody (#1895)
- fix(backup): report clone corruption only for SQLite corruption errors (#1893)
- fix(setup): report MCP bridge exits instead of BrokenPipeError (#1892)
- Health heal holds no longer exhaust the circuit breaker (#1894)
- BrainBar's tabs follow the fingers (#1896)
- BrainBar release integration: captions, popovers, agents, range switch (#1902)

## [1.6.13] - 2026-11-27

### BrainBar's in-app update now stops BrainBar itself before replacing it and comes back serving (the 1.6.12 update could leave memory down), and the Pipeline's Google Drive node shows a running upload cleanly in every state

- BrainBar: finish pending-store drains before closing SQLite (#1881)
- test(cli): keep stats timing check reliable on shared CI runners (#1876)
- fix(supervisor): recover when a recorded group exits during identity checks (#1877)
- fix(backup): isolate clone alerts and report recovery corruption (#1879)
- fix(calendar): show nightly progress while backup uploads run (#1878)
- fix(backup): reclaim verified raws before disk admission (#1880)
- Backup alert stops saying "waiting" once the heavy-work gate lets the backup run (#1885)
- BrainBar: Google Drive shows a running upload cleanly, in every upload state (#1886)
- BrainBar in-app update stops the running app before replacing it, and hands off to the new keg's helper (#1884)

## [1.6.12] - 2026-11-24

### BrainBar can update itself (check, offer, install with backup and restore, relaunch), has one design, swipes between Overview, Backups and Jobs, counts how often agents read from memory, and no longer marks a backup lane unread because of old log rows

- Explain local transcript archive retention holds (#1855)
- test: allow concurrent origin/main fast-forwards during pytest (#1865)
- fix(supervisor): handle exited-process ESRCH during Linux procfs reads (#1868)
- Snapshot daily backups with consistent APFS clones (#1867)
- test: stop reading an empty orphan PID file (#1843)
- Run release tag steps in disposable detached worktrees (#1857)
- fix(BrainBar): tighten Pipeline spacing and clear station hovers (#1869)
- Keep verified local backup copies without pruning Drive (#1859)
- feat(brainbar): show the Google Drive backup rule in Settings (per Mac; cleanup off) (#1864)
- fix(release): sign only from main: signing environment, ratchet gate on the exact release SHA (#1819)
- test(backup): defuse the 2026-11-24 date bomb in the clone integrity test (#1872)
- feat(backup): show the configured Drive retention rule (#1862)
- fix(brainbar): keep old Sessions backup rows from marking history unread (#1874)
- BrainBar: two-finger swipe moves between Overview, Backups and Jobs (#1870)
- feat(brainbar): add pinned update control and recoverable installer (#1871)
- ci(swift): TEMPORARY raise the Swift job cap 25 -> 35 min (row to bring it under 10) (#1882)
- Remove the Classic app design (#1873)
- Activity: distinguish session ingestion from agents reading memory (#1875)

## [1.6.11] - 2026-11-23

### BrainBar checks its status at once after the Mac wakes and says so while it checks, in both designs, and its backup lanes stay truthful unattended (a retention error is a dated failure; a stalled upload says it stalled)

- fix: keep BrainBar search warm and recycle only its helper (#1850)
- fix(brainbar): backup lanes stay truthful unattended (dated retention errors, stalled uploads say so) (#1854)
- fix: confirm health relay faults after wake before reporting blocked (#1844)
- fix(formal): refresh watcher ingest coverage pin after queued input (#1849)
- fix(backup): explain Mac sleep in backup progress and receipts (#1856)
- fix(brainbar): check status at once after the Mac wakes, say so while checking, and log the wake (#1858)
- feat(t3): stop storing text covered by provider sessions (#1846)
- test(brainbar): synchronize pending-store drain tests (#1861)
- fix(backup): serialize daily backups behind the fleet heavy gate (#1851)
- fix(brainbar): New design shows Checking after sleep and the wake-timeout reason (#1863)

## [1.6.10] - 2026-11-22

### BrainBar's new design is now the default (Classic stays one click away in Settings), with the owner's first-look fixes and the last spec gaps

- fix(t3-ingest): preserve each V2 source's held replay start (#1845)
- fix(ci): raise unit-test deadline to 3000 seconds (#1848)
- fix(dedupe): new session text never folds into a T3 mirror row (#1837)
- fix(watcher): retain queued mid-turn user messages (#1847)
- fix(brainbar): clarify pipeline work and fit New pages (#1838)
- feat: reversibly hide historical T3 thinking (#1841)
- feat(brainbar): backup work in progress (spec gaps 22, 23) (#1839)
- feat(brainbar): explain the model, one Diagnostics place, the settings-file reveal (spec gaps 21, 26, 12) (#1840)
- fix(brainbar): owner first-look fixes (bubbles, pages, New default, scale labels) (#1852)

## [1.6.9] - 2026-11-21

### BrainBar offers the new design behind a Classic/New switch; Classic remains the default

- test(zst): prevent timed flushes from racing the checkpoint guard test (#1834)
- test(brainbar): drive native menu work from tracking entry (#1832)
- feat(brainbar): the new design behind a Classic/New switch (#1812)

## [1.6.8] - 2026-11-21

### A returned transcript is revived above its tombstone, so a checkpoint is never dropped in silence

- perf(t3-ingest): stop loading the embedding model; the hotlane embeds new T3 rows (#1826)
- fix(watcher): revive returned plain transcripts above tombstones (#1835)
- feat(t3): a session memory shows its T3 thread (title, project, link) through a side table (#1830)
- feat(ingest): agents' thinking is stored but kept out of default search (both paths) (#1824)

## [1.6.7] - 2026-11-20

### A T3 session that T3 never links is indexed after a bounded hold, not counted as a stall

- fix(watcher): a T3 session that is never linked is indexed after a bounded hold, not counted as a stall (#1831)

## [1.6.6] - 2026-11-19

### A /side fork no longer re-reads its parent's copied transcript; the watcher shows catch-up as amber, not red

- perf(t3-ingest): bounded fallback after T3 prunes the event log; per-phase timing (#1822)
- perf(watcher): catch up on a large transcript in minutes while every other session keeps its turn (#1827)
- fix(watcher): a forked chat starts at its fork point; the shared part is not read again (#1828)

## [1.6.5] - 2026-11-17

### t3-ingest reads only what changed; amber checks are notices, not needs-you; the backup sweep sees recovery staging

- feat(brainbar): notify once per new fault episode (#1810)
- fix(brainbar): amber checks are notices under R31 (#1815)
- test(brainbar): close the R31 follow-ups from #1815 (#1816)
- feat(ci): sign and notarize the Golems approval helper (#1814)
- fix(ci): require commit objects for approval helper signing (#1817)
- fix(backup): local sweep sees recovery-* staging; reconcile one identical Drive copy among same-named objects (#1818)
- perf(t3-ingest): read only what changed, with a bookmark on T3's event log (#1820)

## [1.6.4] - 2026-11-15

### The activation monitor never hangs on lsof; the new BrainBar menu by default

- fix(ingest): warn when growing transcripts have no recognised records (#1808)
- Use the brain icon when the new menu is enabled (#1807)
- feat(brainbar): turn the new menu on by default (#1809)
- fix(brainbar): activation monitor never hangs on lsof; timeouts are unknown, not refusals (#1811)

## [1.6.3] - 2026-11-14

### The new BrainBar menu, behind a switch in Settings

- Wait for BrainBar test completion signals (#1803)
- fix(menu): preserve unknown failure streaks (#1798)
- fix(menu): keep near-midnight times on the correct day (#1804)
- feat(brainbar): adapt live status to the menu input (#1794)
- Offer the live BrainBar menu behind a default-off switch (#1805)

## [1.6.2] - 2026-11-14

### Search health canary waits for the hybrid budget

- fix(brainbar): P2c — close four gaps in the menu function's safety net (R2-B1, R2-B2, R2-N1, CodeRabbit x2) (#1790)
- ci: run the menu function's exhaustive suite only when the menu function can have changed (#1796)
- docs(brainbar): describe the owner's note in plain words in the menu review notes (#1799)
- Give the search health canary time for fallback (#1800)

## [1.6.1] - 2026-11-13

### Ingest proof fix, Antigravity indexing, native BrainBar menu

- feat(brainbar): menu presentation core, final guard and invariant test (P1 of 5) (#1785)
- feat(brainbar): P2 — the needs rows of the eleven contract cases, with I3 widened by sentence (#1787)
- feat(watcher): index Antigravity (agy), the current Gemini agent, under source gemini (#1786)
- feat(brainbar): one closed registry of every menu sentence, each with its truth condition (P2b) (#1788)
- test(activation): isolate clocks from background threads (#1754)
- fix(cli): make `brainlayer dashboard` exit 1 when the dashboard is absent (#1759)
- fix(plugin): keep queued observations when BrainBar rejects a store (#1762)
- fix(lint): stop ignoring F821 and delete the split dead benchmark helper (#1758)
- fix(kg): bind traverse() relation filter in placeholder order (#1761)
- fix(scripts): make score_entity_health honor its --db and --contracts flags (#1763)
- chore: remove 22 stale review-scratch files from the repo root (#1760)
- Keep the last vector backlog count after restart (#1792)
- ci: give the Swift job 25 minutes (its test step alone takes 11.5) (#1791)
- Close AGY test resources (#1793)
- feat(brainbar): the M menu drawn natively from the presentation value, captured off-screen in all 17 states (menu PR 1) (#1789)
- fix(ingest): the ingest check reads the watcher's stall signals (closes #1780's 4 green shapes) (#1783)

## [1.6.0] - 2026-11-13

### Receipts for old JSONL archives; typed status fields for the new BrainBar UI

- feat(verdict): typed check fields for the BrainBar UI (seam PR-1) (#1779)
- fix(backup): reconcile receipts for JSONL archives staged before #1776 (#1778)
- feat(formal): prove when the ingest check leaves green (TLA+ + real-code replay) — 5 shapes fail today (#1780)

## [1.5.99] - 2026-11-12

### Hardening (Today card measurable, embedding backlog drains on a busy Mac)

- fix(backup): retain local JSONL archives until verified and 14 days old (#1776)
- fix(hotlane): guarantee backlog progress under sustained machine load (#1774)
- fix(observability): keep deadline-bound reader off throttled I/O (#1775)

## [1.5.98] - 2026-11-12

### Hardening (no false lines, no sleep false alarms)

- fix: exclude Mac sleep from BrainBar freshness alarms (#1766)
- test: cover EntityCache timer owner lifetime (#1771)
- test(calendar): tolerate process scheduling latency in release gates (#1772)
- docs: correct operational facts and dated test counts (#1769)
- fix(observability): index Today aggregate reads (#1770)

## [1.5.97] - 2026-11-11

### Hardening (no false lines)

- fix(calendar): alert unfinished backups and retry transient status errors (#1757)
- test: make calendar and backup suites independent of the wall clock (#1765)
- fix(brainbar): show failed Today reads and align rendered status reasons (#1756)
- fix(drive): take the grant's lifetime from Google, not a guess (#1745)
- fix(drive): retain grants through incomplete lifetime metadata (#1752)
- fix(health): a small draining embedding queue is not something to look at (#1748)
- fix(drive): verify grant status and expose unknown lifetime (#1755)
- fix(calendar): preserve deferred backup alert policy (#1767)

## [1.5.96] - 2026-11-10

### Hardening

- fix(alerts): a replacing step's success clears the replaced step's alert (#1744)
- fix(ci): the allowlist ratchet reads its base from history it actually has (#1747)
- fix(calendar): retry a pending database backup upload the same day (#1743)
- fix(doctor): version check compares what is installed, not dev checkouts (#1746)
- fix(supervisor): keep status responsive and defer transport outages (#1749)

## [1.5.95] - 2026-11-09

### Search

- BrainBar's production server now uses the router's 6 s hybrid budget. It still passed 0.8 s, so installed 1.5.94 served 0/20 live agent searches through hybrid (#1741).

## [1.5.94] - 2026-11-09

### Search

- Restore native hybrid routing with bounded vector reads: unscoped BrainBar calls run as the orchestrator consumer instead of deny-all, point reads replace vec0 IN-scans, and the helper budget rises to 6 s (#1725).
- Bound filtered KNN sizing and expose the fallback route in compact `_meta` (#1717).
- Scope linked worktrees to their canonical repository, so search from inside a worktree finds the repo's memory (#1713).

### Health

- Doctor: per-probe synthetic vectors, so residual probes no longer tie with the round-trip probe and raise a false FATAL (#1739).

### CI and tests

- Take the required swift (macos-15) skip on Linux when brain-bar is unchanged (#1738).
- Gate the macOS retirement and no-enrichment ratchets to the paths they guard (#1709).
- Require pre-push test mappings for new source modules (#1723).
- Preserve watcher WAL across Codex scratch reads in tests (#1735).

## [1.5.93] - 2026-11-09

### Codex .jsonl.zst ingest

- Bounded decoder and read-only reconciliation (#1708).
- Isolate bounded tailer and terminal record quarantine (#1710).
- Preserve archive resume and author attribution (#1727).
- Persist confirmed archive admission and report held checkpoints (#1728).
- Validate streamed provenance without retaining header payloads (#1729).
- Reconcile manifest candidates and dedup outcomes atomically (#1730).
- Require durable complete manifest replay receipts (#1731).
- Expose bounded backfill CLI and retain archive headers (#1732).
- Preserve Codex author context in manifest replay (#1736).
- test(zst): retain bounded acceptance guards (#1733; landed via #1736)

### Other changes

- fix(backup): resume committed bytes after transient Drive HTTP failures (#1726)
- Close backup supervisor signal lifecycle windows (#1705).
- Bound unmapped changed-only checks with smoke tests (#1721).
- Retry bounded supervisor status reads before steps (#1711).
- Align legacy author-model fixture with safe resume (#1720).
- Carry Codex turn_context author model across realtime reads (#1651).
- Surface failed progress with a fresh heartbeat (#1707).
- Deleted JSONL is not a parse alarm; verify bytes before resuming a same-inode path; name real log files (#1656).
- Bound EOF drain while requests remain unsent (#1691).
- Compact status menu and Dashboard attention list (#1698).

## [1.5.92] - 2026-11-08

- BrainBar no longer asks to reconnect Drive for a Production OAuth app (#1677).
- Count Codex threads hosted by app-server in the Agents row (#1687).
- BrainBar reads recent history and tolerates partially written history lines (#1679).
- Indexing retries unresolved backlog files (#1680).
- Model #1685's strict weekly receipt read and re-pin backup-verdict at main 5fda86d2 (#1699).
- Pending-store replay drops queue rows only after a WAL durability barrier (#1653).
- Retry brief staging lock contention (#1684).
- Give the replacement supervisor a load-tolerant readiness grace (#1697).
- Don't judge p95 latency from 4 samples (#1695).
- Pure-deletion filter requires patch structure, so prose is kept (S45) (#1672).
- Leave supervised timeout to parent (#1688).
- Tell a stalled embedding backlog apart from one paused by machine load (#1686).
- Bound T3 alarm counters to retained hourly totals (S43) (#1673).
- A full-suite branch push gets the release-gate budget (#1694).
- Copy-only realtime writer rehearsal script for #1661 (S44b) (#1674).
- Durably replace trimmed queue files (#1689).
- Rotate runs.jsonl before the history reader's 4 MiB window (#1693).
- Publish merged files exclusively from hashed bytes (#1690).
- Reject damaged weekly cleanup receipts (#1685).
- Record who holds the maintenance lock (names the holder on a busy hold) (#1671).
- Unify consent deadline parsing (#1683).
- Admit one helper worker at a time (#1682).
- Preserve instance lock on release (#1678).
- Stop hotlane tests renicing the suite process; guard the whole suite (#1676).
- Give a tag-only push a 5400s release-gate budget (#1675).

## [1.5.91] - 2026-11-07

### BrainBar
- The status card shows one plain line per problem, each saying what happens next and whether anything is needed from you (#1663). A failed nightly index used to appear three times (job alert, calendar result, retry line); it is now one line. A disk measurement that could not be taken reads "Couldn't check backup disk space. Rechecks every 5 min. Nothing to do."
- `brain_entity` resolves names case-insensitively before falling back to substring matches (#1632); served `brain_store` accepts an optional self-reported `caller_model` (#1643); compact `brain_search` rows stay under the wire-size gate while probes read the served shape (#1648, includes #1638).

### Index
- A backlog that drains every night no longer fails the nightly index (#1662). The stall alarm compared each pass with the all-time minimum, so four passes that each indexed more than arrived (M1, 11-02→11-05) still ended "index exited 1". A pass now fails only when it made no progress; a backlog that keeps outgrowing indexing prints a non-failing `INDEX_BACKLOG_GROWING` line.
- The first calendar run refuses a missing database explicitly; `bootstrap-db` creates one atomically (#1640). Per-turn authoring model is recorded for Claude Code and Codex chunks (#1639).

### Health
- A busy Mac no longer turns the backup disk check amber (#1666): when the measurement times out under load, the last real measurement (up to 30 min old) is reused and labelled as such.
- Maintenance exits 70 for real failures and 75 only for deliberate deferrals, and the calendar and BrainBar match each outcome to its run (#1641). `jobs restart --verify` allows for ExitTimeOut and startup settling (#1636).

### Data
- Runtime schema changes are recorded in `migration_events` in the same transaction as the change, and the FTS repair (tables, triggers, backfill, row-id map) is atomic (#1642, Refs #618). The startup WAL checkpoint still runs only after the one-time chunk-origin backfill.
- `content_hash` is rewritten by every content-changing dedupe merge, with an explicit copy-only repair command (#1637, Refs #623); DB-copy proof and runbook in #1649 (rehearsed on a real M1 copy: 166 stale → 0, fingerprints equal).

### Backup and Drive
- A busy maintenance lock at 04:00 defers the maintenance step instead of aborting the night (#1668). On the M4 on 11-07 that abort skipped jsonl-backup, wal-checkpoint and backup-daily, so no backup ran; an inherited lease that cannot be re-locked still aborts.
- One elapsed deadline covers the calendar kill through the snapshot timeout receipt (#1647). A retryable Google token-endpoint failure (5xx/429) is temporary, not "invalid" (#1633). Scrub-at-rest refusals name a value-free cause and gate (#1645).

### Tests, CI and formal
- CalendarGuard models the supervisor's stall-grace extensions and the TLA+ source pins are current (#1665); CI forwards INT/TERM/HUP to the suite group (#1646); pre-push maps `t3_provenance.py` (#1630); flaky admission-wait bound fixed (#1664); test-only hardening #1631, #1634, #1635.

### Also in this release
- fix(scrub-at-rest): refuse quiesce without quiet-window run budget (Refs #1073) (#1644).
- fix(backup): structured BrainBar busy contract + same-epoch snapshot status (Refs #1413) (#1650).
- fix(backup): hash retained stalls only where used; surface the disk-full deadlock in BrainBar (Refs #1385) (#1654).
- feat(search): optional user-config lexical alias source on both brain_search paths (Refs #995) (#1655).
- test(#1377): proof fixtures for weekly VACUUM deadline and hold release (report-only) (#1659).
- fix(watcher): isolate non-UUID realtime chunk ids by full stem + project (future ingest only) (#1661).
- fix(ci): run_with_deadline kills past-deadline suites again on macOS without waitid (#1669).
- fix(hooks): exclude retired chunks from ambient session-start and prompt context (#1670).

## [1.5.90] - 2026-11-04

### Backup
- The nightly Drive upload survives slow or contended uplinks (#1622). 8 MiB chunks with a fixed 120 s per-request deadline were aborted and resent from zero whenever a chunk needed longer (an 8 MiB PUT at ~45 KB/s needs ~180 s), so a slow night never confirmed a byte. Chunks are now 64 MiB, deadlines scale to a 32 KiB/s floor rate (bounded by the run deadline), and the receipt records progress every 30 s (confirmed bytes, rate, retries, probes, deadline hits). Probe-before-retransmit and resumability are unchanged.
- `python -m brainlayer.backup_daily --help` (or any unknown argument) prints usage and exits instead of starting a production backup (#1626, Fixes #1438). A bare invocation and the explicit `run` verb still run a backup; every production caller passes no arguments.

### Supervisor
- Periodic jobs keep running across Mac sleep (#1624). Deadlines now count time asleep, missed ticks coalesce into one run, and a delayed or blocked periodic run logs its reason. Process and cleanup deadlines stay monotonic.

### BrainBar
- A stale health verdict shows amber "Health check stale since HH:mm" instead of falling back to a red dot from old calendar history (#1624). A last-known red stays red; plan §3d (the dot is the outcome verdict) holds.

### MCP
- Same-length core tool labels steer deep, multi-source recall to the brain-worker sub-agent while `brain_store` stays direct (#1621; skill-creator w24 eval: 0/15 → 15/15 deep-recall delegation on Opus).

### Drive
- Offline `brainlayer backup auth --status` names the local reconnect deadline when consent expires within two days (#1623, Fixes #1364).
- A Google-rejected refresh (`invalid_grant`) names the known local consent deadline and says it is not Google's revocation time (#1627, Fixes #1343).

### T3 provenance
- `unavailable`, `schema_drift` and `linkage_invalid` runtime alarms log on change plus hourly reminders instead of CRITICAL every poll (~2.9k lines/day); every observation still raises (#1628, Fixes #1402).

### Tests
- Supervisor shutdown assertions carry the child's stderr tail (#1625, Fixes #1362).

## [1.5.89] - 2026-11-03

### Maintenance
- A busy nightly WAL checkpoint no longer fails the night (#1619). After bounded TRUNCATE retries stay busy (readers open), the step runs a PASSIVE checkpoint, reports "deferred" and exits 0; the 15-minute fallback truncates later. Real errors and a WAL above 4 GiB still fail.

### BrainBar
- The menu starts clean (#1615). A job alert superseded by a later success clears (a successful fallback checkpoint clears the busy alert); older timed alerts show dimmed as "Earlier: …" and do not count in the header. Alert times live in a sibling `job-alerts.times.json`; `job-alerts.json` stays a plain string map so older BrainBar builds read it unchanged. While a Drive upload is running, the database row says "Uploading to Drive since HH:mm".

### Bridge
- The MCP stdio bridge logs each reconnect to BrainBar, and a disconnect error says the request outcome is unknown (#1616, shipped in 1.5.88's tree).

## [1.5.88] - 2026-11-03

### Supervisor
- Policy-only launcher changes now reach already-consolidated Macs (#1617). `install.sh consolidate` journals a launcher plist transition when the only differences are `ProcessType`, `Nice`, `LowPriorityIO` or `SoftResourceLimits`, publishes it, restarts only the changed launcher, and records the new configuration hash. It runs before a keg upgrade continues in the same invocation. Any other launcher difference still refuses with "explicit replan required". It refuses without changes while the nightly calendar or a maintenance/backup lock is active.
- This delivers 1.5.87's maintenance change (#1612): on the next consolidate the maintenance launcher moves from `ProcessType=Background` to `Standard`, so the nightly Drive upload is no longer throttled.

### Tests
- Pre-push maps `wal_checkpoint.py` to its real tests instead of falling back to the full suite (#1614).

## [1.5.87] - 2026-11-03

### Maintenance
- The nightly Drive upload is no longer throttled (#1612). The maintenance LaunchAgent ran as `ProcessType=Background`, which clamps every thread to the lowest scheduling band and background-class networking; a 10.7 GB upload ran at about 0.1-0.3 MB/s. The template now uses `ProcessType=Standard`, keeping `Nice 10` and per-step low-priority disk I/O. On an already-consolidated Mac, the next `install.sh consolidate` applies it through the journaled policy reconcile (#1607).
- The backup receipt records the upload thread's real scheduler priority and QoS (`upload_thread_policy`), so a throttled upload is visible in the receipt instead of reading as "default".

## [1.5.86] - 2026-11-03

### BrainBar
- The menu and the dashboard tell one story (#1610).
  - The header says "All good" only when every check is green and there are no notes; otherwise "Memory safe · N things to look at".
  - One problem is one line: the nightly backup chain (snapshot alert, full-maintenance alert, the maintenance job failure and the snapshot diagnostic) becomes "Nightly backup failed N nights in a row — last: … · next try …".
  - At most 3 problem lines, then "+N more — Open Dashboard".
  - The Backups card shows an amber dot and "last run failed …" for a backup whose last nightly run failed, even while its verified copy is still inside the window, so the card and the menu agree.
  - The Today card shows a small "not measured yet today" instead of a large dash.
- The Drive "reconnect" warning clears as soon as Drive is re-approved (#1609). BrainBar re-reads Drive status when the token file changes and when the menu or dashboard opens; before, only every 30 minutes.

## [1.5.85] - 2026-11-02

### Supervisor
- Resource policy follows the keg. On an already-consolidated Mac, `install.sh consolidate` re-derives each component's `Nice`, `LowPriorityIO`, `ProcessType` and `SoftResourceLimits` from the new keg's launchd templates, through a journaled policy-reconcile transition. Before this, `supervisor/jobs.json` kept whatever policy it was first copied with, so plist policy changes never deployed.
  - Only those four keys change. Commands, environment, paths and schedules stay journal-pinned, and every existing custody check still refuses a manifest change the reconcile did not journal.
  - A crash at any point leaves the old or the new verifiable state. Recovery restarts the supervisor and requires readiness. A TLA+ model is checked with TLC in CI.
  - A component with no keg template keeps its pinned policy and is logged. Off macOS, pinned policies are kept, because the templates carry Darwin-only keys (#1607).
- This delivers 1.5.84's hotlane change (#1604). On the next install, the hotlane's `LowPriorityIO` flips to false, and the supervisor resets the inherited disk-I/O throttle, so a throttled reader no longer holds the SQLite write lock in front of foreground writers.

## [1.5.84] - 2026-11-02

The pipes rebuild. The BrainBar dot now answers one question, "is my memory at risk, or has a pipe stopped, right now?", from outcomes, not from job events. The rules behind it are model-checked.

### Health and the BrainBar dot
- The dot is the outcome verdict: a pure function of the measured facts (verified local and offsite copies, transcripts, Drive auth, integrity, ingest, embedding, stores, search, disk, monitor). A failed or skipped job alone is a note, never a red dot. Checks it cannot observe are unknown, not red (#1583, #1587, #1588).
- Backup receipts are authoritative. Revocation (`verification_error`, `drive_md5_match: false`) beats any persisted maximum, and a local copy removed after a verified upload still counts as safe (#1589, #1595). Abandoned and superseded snapshots do not count (#1596).
- Recovery needs evidence. Red on ingest, stores or search clears only after 2 consecutive observed good checks; an amber-age tick, an unobserved tick or a wake-grace tick does not count (#1600).
- Wake grace is one window per stall episode, never renewed, so a Mac that sleeps between short wakes can no longer keep a stalled embedder, a stuck store queue or a dead watcher green (#1602).
- BrainBar renders the verdict and publishes its UI status. Fresh verdicts drive the dot, while the Swift diagnostic rows stay visible (#1584, #1585).

### Backup and maintenance
- The nightly backup lifts the darwin-background CPU and disk throttling it inherited from launchd. Integrity was running 7.4× and zstd 14× slower under it, which caused the nightly timeouts. Receipts record the run's own `io_policy`, `iopol` and `darwin_background`, including on reuse (#1597).
- A verified archive with the same date is reused instead of failing the nightly with a target conflict (#1599).
- A bounded read-only snapshot primitive (`VACUUM INTO` from a read-only connection) is added, and rollback failures are reported (#1592, #1593).
- Weekly VACUUM is optional: below a 10% freelist it is not needed, and with no fresh snapshot it is deferred without raising a maintenance alert (#1582).

### Hotlane and embeddings
- A busy writer slot never discards computed vectors. They carry to the next cycle, and the `BusyError` contract is kept (#1594).
- CPU budget: the hotlane runs at nice 20 with torch threads capped (2 on M4, 1 on M1). The backlog yields under high load or a `hotlane.pause` marker without losing or duplicating vectors, keeps store-queue backpressure, and still gets one batch every 300 s. A rolling CPU producer and an installed-Mac ratchet row measure CPU only while the backlog runs (#1605).
- The hotlane is no longer disk-I/O throttled: `LowPriorityIO` is explicitly false, so the supervisor resets the inherited throttle. A throttled reader holding the write lock was blocking foreground writers (#1604).
- Merging into an existing chunk no longer deletes its vector unless the embedding input changed (#1590), and redelivering an identical original is idempotent (#1591).

### Doctor
- Supervisor children are recognized, and the source version checks run (#1581). A fresh embedding backlog no longer reads as a fatal lag (#1586).

### Verification
- A TLA+ model of backup → snapshot → VACUUM → dot, plus the hotlane's grace and hysteresis, is checked with TLC in CI. Every bug fixed tonight reproduces as a counterexample at its pre-fix commit, and the fixed code conforms to the model tick for tick across 3,000 simulated behaviours per check (#1601).
- Every bug fixed tonight is a lint rule or ratchet row, including a suite guard that stops tests writing the real home's job alerts or logs (#1603). The recovery oracle converges before its timeout (#1598).

## [1.5.83] - 2026-11-01

### Doctor
- `brainlayer doctor`'s index-completeness census reads the routing, FTS and vector tables from one read snapshot. Before, each statement took its own autocommit snapshot, so chunks committed mid-census showed up as false `index_completeness_aux_to_chunk` / `vector_parity_gap` findings. That stopped the 1.5.82 M4 install. The snapshot closes with SQL `ROLLBACK`, so Python 3.12+ `autocommit=True` callers are covered too (#1576).

### BrainBar
- While its window is open, BrainBar is a regular app: it shows in the Dock and in Cmd-Tab, and the Dock icon brings the window back, even when minimized. Closing the last window returns it to menu-bar only. `LSUIElement` stays on, so launch is unchanged.
- The window's size and position survive quit and relaunch. Geometry events that arrive after a quit or close begins no longer overwrite the saved frame (#1577).

### Backup
- The raw-reclaim compress path records per-chunk stage timings: raw read and hash, compress, archive write and full fsync, punch, block reduction, volume delta, free floor, and final hash. They go into the backup receipt as `chunk_stage_seconds`, and a progress line every 8 chunks means a run killed at its timeout still leaves partial timings. Measurement only: ordering, durability, chunk size and timeouts are unchanged. This is for the M1's nightly backup timeouts (#1578).

Release scope: Python package + Homebrew formula + BrainBar app 1.5.83 (cask)

## [1.5.82] - 2026-11-01

### Backup
- Choose how to prove a raw-snapshot reclaim from the staging volume's APFS snapshot inventory, probed once per backup. With no snapshot, the per-file block drop proves the reclaim even while unrelated writers allocate on the same volume. That was the cause of the 2026-10-31 and 2026-11-01 nightly failures on the M4: the blocks dropped by 64 MiB, while another process consumed about 250 MB during the check. With a snapshot, or if the probe is uncertain, the re-sampled volume check still applies. The no-block-release abort and the 2 GiB free-space floor are unchanged, and the receipt records `reclaim_basis` (#1574).

Release scope: Python package + Homebrew formula + BrainBar app 1.5.82 (cask)

## [1.5.81] - 2026-10-31

### Backup
- Re-check free space for up to 2 seconds before stopping a backup on the raw-reclaim check, instead of failing on one immediate reading. The block-release check, the 2 GiB free-space floor and a lasting shortfall still stop it. A stopped backup now reads "Latest backup stopped; last verified backup: <date>" with the measured detail, the same on the status line, the job alert and the Backups page (#1569).

### BrainBar
- Show "Retry failed steps" only when pressing it would retry something. Otherwise say in plain words what happens next and when ("runs again automatically tonight during scheduled maintenance, after 04:30"), keep a refused retry's reason, and show only progress while a retry runs (#1570).
- Associate the health-relay LaunchAgent with BrainBar, so it groups under the app in Login Items (#1568).

### Knowledge graph
- Add `python -m brainlayer.linkedin_import`, which imports a LinkedIn connections export as people and companies with `works_at` and `linkedin_connection` relations. It is copy-only unless run with `--live --confirm-sha256`, re-runs are idempotent, identity merges are guarded against joining different people, and output contains counts only (#1572).

### Tests
- Measure the recovery-oracle ack p95 over 100 real admissions instead of 6, so one slow fsync no longer fails CI; the 500 ms bounds are unchanged (#1571).

Release scope: Python package + Homebrew formula + BrainBar app 1.5.81 (cask)

## [1.5.80] - 2026-10-31

### Health relay
- Deliver durable, append-only alerts to the lead's inbox, with unique event identities and safe local writes. Missing or inaccessible sources no longer stop delivery or clear an incident, and stale or unverifiable bootstrap state is refused (#1541, #1542, #1543).
- Read M1 health over SSH, including badge, watcher and pause signals. Keep muted incidents open, handle deferred stale checks, harden configuration and probes, and reconcile migrated escalation identities (#1545, #1546, #1552).
- Escalate only user-visible outages that remain unacknowledged for over 30 minutes; backup alerts stay in the lead's collab (#1549, #1558).

### Nightly maintenance and recovery
- Retry failed daytime-safe steps under calendar custody, with confirmation and a clear outcome in BrainBar. Steps that need the nightly window remain deferred (#1555, #1556).

### WAL growth fixes
- Reclaim the weekly VACUUM's WAL before releasing the maintenance hold (#1554).
- Add an independent checkpoint fallback that releases calendar, backup and maintenance admission probes before SQLite work. Known limit: a WAL over 1 GB is alerted, not reclaimed, until the nightly run (#1565).
- Apply a shared WAL recycle policy to the supported Python writer paths and BrainBar: a 256 MB default recycle limit, with separate checkpoint defaults for Python and interactive BrainBar writes. The limit applies after WAL reset, not while readers pin the WAL; remaining raw writer paths are follow-up work (#1566).

### BrainBar panels that no longer mislead
- Clear a failed night after complete recovery, preserve distinct runner failures, and name the steps that actually failed or were deferred (#1550, #1553).
- Show one cause for an abandoned night without step details, and use one status truth across the icon, menu, Jobs row and Dashboard (#1559, #1560).
- Treat a routine partial vector scan as normal, explain when an unconfirmed BrainBar database blocks backup, and count saved memories rather than agent activity in the memory chart (#1562, #1563, #1564).

### Updater
- Preserve Gatekeeper approval across upgrades and check the linked BrainLayer keg rather than the first installed version (#1548, #1561).

### Backup
- Skip transcript sources that disappear during bundling (#1544).

### Tests
- Pin backup reclaim capability and bound producer completion on Darwin; make lock-recovery and recovery-oracle tests wait for the writes they own (#1547, #1551, #1557).

Release scope: Python package + Homebrew formula + BrainBar app 1.5.80 (cask)

## [1.5.79] - 2026-10-28

### Fixed
- Increase the supervisor guard timeout from 30 to 120 seconds and make it configurable (#1537).
- Preserve BrainBar legacy ownership when checking processes for termination (#1521).
- Tolerate torn process-list rows during activation scans (#1538).
- Emit one notification per incident (#1539).
- Tolerate host stalls with an absolute guard grace period (#1536).

Release scope: Python package + Homebrew formula + BrainBar app 1.5.79 (cask)

## [1.5.78] - 2026-10-27

### Fixed
- A killed or abandoned nightly run is recorded once as an abandoned nightly event, counts as a failure, and is retried by the next scheduled run. A torn journal line or alert-write failure no longer blocks a run (#1517).
- BrainBar shows a dot only when no verified Drive copy exists within 36 hours, backup age has been unknown for over 60 minutes, the daemon or watcher is killed (including a watcher silent for over 15 minutes), or maintenance fails on two consecutive nights. A single failure shows a dated notice without a dot. “No action needed” and the three-failures/14-days masking are removed (#1518).
- Blocking calendar I/O runs off the heartbeat loop, with a 120-second budget per operation so the guard can still kill and reap a stuck worker. Compute the backup budget before spawning its worker (#1519).
- Before each timeout kill, queue a best-effort `supervisor_guard_timeout` row (parent and birth identity, mode, heartbeat age, process groups and reason) for `guard-events.jsonl` in the supervisor and calendar custody directories; the write finishes after the kill and can be dropped, and never delays the kill. The supervisor also records overdue operations that suppress heartbeats (#1520).

Release scope: Python package + Homebrew formula + BrainBar app 1.5.78 (cask)

### Upgrade note
- The legacy-ownership kill check (#1521) is NOT included in 1.5.78. Machines using legacy ownership should wait for that fix.

## [1.5.77] - 2026-10-26

### Fixed
- Maintenance observability now validates the schedule plist and reports unusable schedules instead of treating them as healthy (#1510).
- Health checks determine supervisor ownership from migration state, and healing keeps paused workers from being stranded (#1511).
- BrainBar uses one status snapshot across its icon, menu, dashboard, jobs and backups. Dots indicate real failures; a deferred weekly maintenance stays neutral unless maintenance has failed on three consecutive scheduled runs or no weekly maintenance has succeeded for more than 14 days. High Contrast changes re-render the icon (#1512). A newer verified backup copy clears an earlier backup-failure streak (#1515).
- After a verified Drive upload, backup removes the local archive only when checksum and custody checks pass; older archives must also match the current file's MD5. A weekly pin is released the day after it was set (#1507).

### Tests
- Make the store busy-retry regression deterministic so lock contention is checked reliably (#1513).
- Isolate the disk-space purge-poll test's fake clock so other threads' sleeps cannot leak into it (#1516).

Release scope: Python package + Homebrew formula + BrainBar app 1.5.77 (cask)

## [1.5.76] - 2026-10-26

### Fixed
- Use `brainlayer disk --json` as the disk truth: it reports available space, free-now space, and purgeable-space estimates with their measurement source (#1503). Disk descriptions mark estimated values with `≈` (#1505).
- Backup preflight now escalates the macOS purge request from urgency 3 to urgency 4 when free-now space is short but Available is enough (#1503). Urgency 4 is unverified on a real purge; this release does not claim that runtime qualification.
- On staging volumes that support hole punching (APFS), backup now needs about 24 GB instead of about 34 GB for a 22 GB database; other filesystems keep the previous budget. Streaming compression reduces peak headroom while preserving the snapshot and verification gates (#1504).
- Avoid false backup aborts on short final reclaim chunks on APFS, while retaining per-file block and free-space-floor checks. Stop retrying Drive downloads after the local decoder closes its pipe (#1506, the release gate).

### Release scope
- Python package and Homebrew formula release only. Retain BrainBar 1.5.75 and its existing cask; the batch has no BrainBar source changes.

## [1.5.70] - 2026-10-22

### Fixed
- The supervisor keeps sending heartbeats while starting children or writing their custody records, so slow disk and process startup no longer make its own guard kill it and repeatedly restart the watcher. These operations run off the event loop with one custody writer; a stuck operation still stops heartbeats after its 120-second budget. Guard readiness now allows 30 seconds for interpreter startup and reports why it failed (#1464).
- A child whose start identity cannot be established is marked failed and its gated wrapper is reaped without running the command. The supervisor retries with backoff instead of crashing its heartbeat loop. Unexpected startup-task failures are also recorded per child (#1465).

### Tests and CI
- Concurrent pytest children use separate temporary directories for retention cleanup (#1452). The iCloud backup naming test freezes its clock (#1458), the BrainBar store-budget test checks the selected lock policy with debug-only hooks (#1461), and the activation lock test isolates its clock and lock doubles from other threads (#1463).
- The disposable recovery oracle adds interrupted-index, encoder failure/stall, drain-restart and bounded catch-up checks, with negative controls. The known MERGED stale-vector case remains a strict expected failure tracked in #1450; this adds coverage rather than fixing that defect (#1457).
- Swift CI has a 15-minute job budget, and changed-only pushes map workflow changes to their owning Python checks (#1462).

### Upgrade notes
- Formula-only supervisor hotfix: BrainLayer moves to 1.5.70; the BrainBar app and cask stay at 1.5.69.

## [1.5.69] - 2026-10-22

### Fixed
- The calendar runner keeps its watchdog heartbeat alive while a step finishes: receipt fsync, alert locking and macOS notifications run off the event loop, so slow completion work no longer makes the guard kill the runner and lose every later step after an index timeout. Completion writes finish even if cancellation arrives, and runner failures and cleanup errors still produce a summary (#1440).
- BrainBar's job-log links open the actual log for every calendar step, including index, backup snapshot, P0 counter, WAL checkpoint, decay and FTS repair. The log directory follows the calendar's `--logs-dir` from its LaunchAgent or supervisor configuration, with the usual logs directory as the fallback. A step that has not written its log yet says so (#1437).
- The Watcher chart shows "Updating…" when database activity makes flow counts temporarily unavailable but watcher health is still known. Stale or missing health stays amber or red with a matching status message; "Evidence unavailable" is reserved for an absence of watcher evidence (#1437).
- The Watcher chart's tooltip and accessibility text now include the reason and heartbeat age when the watcher needs attention or has stopped (#1442).

### Changed
- Developer tooling: app bundles, release extracts, build output and pytest temporary files now live under `<worktree>/.build.noindex/`, which Spotlight excludes and worktree removal cleans up. `docs.local/` is text-only, enforced by `scripts/check_stray_apps.py` (#1435).

### Upgrade notes
- Full release: the formula and the BrainBar app (cask) both move to 1.5.69.

## [1.5.68] - 2026-10-21

### Fixed
- BrainBar no longer shows a false red menu-bar dot on a healthy Mac. The health check now runs under the supervisor, but BrainBar only looked for its old LaunchAgent plist, so it reported "Badge freshness unknown: cadence unknown" and went red. BrainBar now reads the cadence from that plist first, then from the `com.brainlayer.health-check` entry in the supervisor's `jobs.json` (skipped when the entry is `enabled: false`). A cadence from 30 to 3600 seconds is used as-is; anything else falls back to 300 seconds. An unknown cadence on its own no longer raises an alarm; a badge older than twice the cadence still shows "Needs attention" and the red dot. The menu's status line is capped at 60 characters (was 72), and its tooltip keeps the full reason (#1433).
- BrainBar's Jobs page no longer paints healthy notes amber. Informational owner notes (for example `com.brainlayer.maintenance · last result: ok` or `Supervisor component … · PID …`) are plain neutral text. Failed jobs, configured-off jobs and runs that succeeded with warnings keep the amber ⚠, and a note nobody classified defaults to amber (#1430).
- When that night's weekly maintenance ran in place of the nightly and finished ok, the nightly row says "Nightly covered by weekly" and its last-run cell on Jobs and Backups reads "Covered by weekly · <time>". It used to say "Not yet run under the supervisor" or "No calendar run recorded". Coverage counts only for the same scheduled night, and only when the journal order shows the weekly after any nightly result. A missing scheduled date or missing order fails closed to the nightly's own result, and a later night with no nightly run goes back to the nightly's own failed or not-yet-run state. The weekly row now shows its own `last result: ok` (#1430, #1420).
- The Dashboard's job-status refresh works again. Its 60-second timer was created inside the view body and replaced on every re-render, so it never fired, and the Dashboard could keep showing a stale "things need you" from the sample taken when it opened. A single loop owned by the view's lifetime now samples on open and then every 60 seconds (#1430).
- The DB-copy dot and wording follow the copy's age. When observability reports backups `stale`, a verified offsite DB copy older than the freshness window turns the Dashboard's DB dot and the Backups recovery check red. The DB-copy codes read as sentences ("The database copy in Google Drive is older than N hours", "No verified database copy in Google Drive", …) instead of "DB backup error: …" (#1430; fixes #1420).
- BrainBar's local-copy listing recognizes zstd snapshots (`YYYY-MM-DD.db.zst`) as well as `.db` and legacy `.db.gz`. This Swift change merged with #1421 in 1.5.67, but 1.5.67 was formula-only, so this is the first BrainBar app that ships it (#1421).
- Health alerts for repeated scheduled-job failures give the real count. Nightly maintenance (`com.brainlayer.maintenance`) now reads `com.brainlayer.maintenance: failed N nights in a row; last exit E`. N is the actual streak, not the fixed heal-attempt constant (3), and the exit appears once; the text no longer says "crashloop". Other scheduled (interval) jobs report their real `N failed runs`. A run still in progress is never counted and never clears an alert, and a completed run behind a live one is counted exactly once. Alert and clear thresholds are unchanged, and so are daemon heal attempts and their wording. Alerts saved before this fix, which carry no count, keep their old text (#1427).
- T3 ingest: every exception text written to `t3-health.json` is now scrubbed with the at-rest secret scrubber (`scrub_for_storage`) before it is cut to 500 characters, matching what #1424 did for the indexing-failure record. This covers reader failures (`failures[].error`), the SQLite schema race (`failures[].sqlite_error`) and the source-selection failure (`failures[].message`). Codes, error types, alert reasons and the re-raised alarm are unchanged (#1429).

### Tests
- The recency checkpoint test in `tests/test_consumer_scoping.py` freezes its clock at 2026-06-15, so its May/June fixtures no longer swap order as the real date moves on. Test-only; no runtime change (#1432).

### Upgrade notes
- Full release: the formula and the BrainBar app (cask) both move to 1.5.68. The app is the first since 1.5.66.
- `BRAINLAYER_SUPERVISOR_JOBS_PATH` overrides where BrainBar reads the supervisor's `jobs.json` (default `~/.local/share/brainlayer/supervisor/jobs.json`). `BRAINLAYER_HEALTH_CHECK_PLIST_PATH` still names the LaunchAgent plist, which is checked first.

## [1.5.67] - 2026-10-20

### Changed
- DB snapshots are compressed with the zstd CLI (`zstd -3 -T0 --check`) to `YYYY-MM-DD.db.zst` instead of Python gzip -6 (about 12 s against 8+ minutes on the real 20.7 GB snapshot). Every reader (verify, restore, raw cleanup, resume, retention, observability, the weekly gate, eval snapshot materialization) accepts both `.db.zst` and legacy `.db.gz`. Local and opt-in Drive retention keep the newest verified copy of each format; on Drive only an object whose exact file ID has an `uploaded` + `verified` receipt counts as verified, and an unreadable log trashes nothing (#1421).

### Fixed
- The snapshot timeout is sized from the database (DB + WAL) at 200 s per GB, rounded up to five minutes, with a 45-minute floor and a 90-minute ceiling, instead of a flat 45 minutes that killed the 20.75 GB MBP snapshot on 2026-10-20. The backup's own deadline fires up to 60 s inside the calendar budget so its timeout receipt is written before the calendar stops the process group (#1419).
- Backup observability `freshness` covers the offsite DB copy as well as transcripts: a missing, unverified or stale DB copy makes `freshness` `stale`; its reason is reported in `error_type` when no more specific error is already set (#1417).
- The receipt journal reader skips and counts non-JSON lines. The known `drive upload progress: N/M bytes` lines are counted as noise, not uncertainty; a journal with no readable receipt fails with `BackupReceiptUnreadableError` and keeps the journal and all local snapshots (#1418).
- T3 ingest: a chunk or conversation id that the at-rest secret scrubber would rewrite (for example a thread named `...-mockapi-r1`) falls back to a stable `t3:sha256:<digest>:<i>` id (a digest of the thread id for `conversation_id`); the original `message_id`, `t3_thread_id` and `source_uri` stay in metadata, and ordinary ids are unchanged. This clears the `t3_ingest_unhealthy` `indexing_failure` (`chunk identifier requires redaction`) that had blocked T3 indexing since 2026-10-18. The `t3_indexing_failure` health record now carries the underlying `error`, scrubbed before truncation to 500 characters (#1424).

### Upgrade notes
- Formula-only release: the BrainBar app and its cask stay at 1.5.66. #1421 also widens BrainBar's local-copy listing to `.db.zst`; that Swift change is on main but NOT shipped, so until the next BrainBar release the app's local-copy listing does not recognize `.db.zst` snapshots.
- The tap formula gains `depends_on "zstd"`. If no zstd binary is found, the snapshot falls back to gzip and records `compressor_fallback` in its receipt.
- `BRAINLAYER_BACKUP_COMPRESSOR=gzip` rolls back to `.db.gz` output; any value other than `zstd` or `gzip` is refused.
- `BRAINLAYER_BACKUP_ZSTD_PATH` names the zstd binary (absolute and executable, or the run fails); otherwise `/opt/homebrew/bin/zstd`, `/usr/local/bin/zstd`, then `PATH` are tried, because launchd jobs run with `PATH=/usr/bin:/bin`.
- `BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS` keeps its meaning as an explicit override that replaces the sized default; leave it unset to get the size-derived budget. Either way the step is still clipped to finish before 06:00.
- Restore drill: decompress new snapshots with `zstd -d`; legacy `.db.gz` snapshots still use `gunzip`.
- A stale or unverified offsite DB copy now shows as stale `freshness` in observability, even when transcripts are covered.

## [1.5.66] - 2026-10-19

### Fixed
- Weekly VACUUM is gated on a fresh, restore-checked local snapshot instead of an offsite copy, and the Drive upload runs after maintenance; live scrubbing keeps its 24-hour offsite-backup contract (#1401).
- BrainBar shows verified idle transcript backups and pending DB uploads as neutral states across Backups, Dashboard and Jobs. A recent local snapshot cannot hide a stale offsite copy, and unrelated DB or weekly maintenance errors no longer turn covered transcripts red (#1406; closes #1396, #1398).
- The backup capacity gate is sized by the largest per-phase peak (raw copy, gzip, Drive download, restore) instead of a raw+restore sum; a lost-response retry gets its own explicit capacity check (#1408).
- A BrainBar "snapshot already in progress" rejection no longer releases or unlinks an earlier, still-running VACUUM INTO target; the run fails with `BrainBarSnapshotBusyError` and the next run reserves the surviving attempt's growth (#1411).
- Maintenance writer holds get a capped deadline (`BRAINLAYER_MAINTENANCE_HOLD_MAX_S`) that falls before the maintenance window closes, and supervisor ticks enforce overdue holds with generation-tied escalation. VACUUM starts only when its size-based estimate fits inside the hold, and is interrupted via SQLite progress callbacks before the hold cutoff; the non-interruptible final copy-back is bounded by the calendar cut and the supervisor watchdog (#1409).
- The calendar index pass backs off and retries on a lost writer-busy race inside its existing budget, resuming from its checkpoint, instead of exiting 75 `resident-writer-busy` (#1410).
- Isolated test HOMEs no longer accumulate copies of the vite-plus node runtime: a test HOME over 32 MiB fails its test, and pytest keeps temp trees only for failures (#1412).

### Changed
- Release the BrainLayer formula and BrainBar app together. This is the first BrainBar app build to ship the Settings watcher-heartbeat re-read from #1400 (merged in 1.5.65, which was formula-only).

### Upgrade notes
- Weekly calendar order is now index → backup-snapshot → weekly maintenance → … → backup upload.
- New environment knobs: `BRAINLAYER_BACKUP_LOCAL_MAX_AGE_HOURS` (local snapshot freshness for the weekly gate, default 6), `BRAINLAYER_MAINTENANCE_HOLD_MAX_S` (writer-hold cap, default 3600), `BRAINLAYER_VACUUM_SECONDS_PER_GB` (VACUUM duration estimate, default 30).
- Observability schema v2 adds optional `backups.local_snapshot` and `transcript_attempt` evidence; schema v1 is unchanged.
- BrainBar app: new neutral backup states (idle transcript coverage, pending upload).

## [1.5.65] - 2026-10-18

### Fixed
- A transient `ps` timeout or OS error during the BrainBar activation process scan defers activation instead of raising a false "activation monitor refused" alert. A scan alert is raised after 12 consecutive scan failures, provided both BrainBar jobs are unloaded at the time of the alert; the next successful scan clears it (#1399).
- A persistent non-scan `OSError` no longer flaps the activation alert (cleared after each successful scan, then re-reported every tick). A legacy `BrainBar activation monitor refused: [Errno …]` alert is cleared once, by a one-shot migration on the first successful scan; later errno failures stay raised (#1403).
- The `t3_runtime_linkage_pending` CRITICAL alarm is deduplicated: emission happens once per file/state transition with hourly reminders, backed by a durable per-file status in `t3-linkage-status/` beside the resolved DB. Every pending observation still raises and ingestion still defers (#1400).

### Documentation
- Health-check guide: an idle machine (no new transcripts, old last-store timestamp, flat drain totals with an empty queue) is healthy; the MCP canary passes with zero results. Adds regression tests and the 2026-10-18 idle-machine audit (#1397).

### Upgrade notes
- The BrainBar Settings watcher-heartbeat re-read from #1400 is on main but NOT shipped: it needs a BrainBar app release.
- Formula-only release: BrainBar and its cask remain at 1.5.61.

## [1.5.64] - 2026-10-18

### Added
- Add explicit MCP-verified BrainBar activation and supervisor recovery after deferred cask activation (#1392).

### Fixed
- Verify running BrainBar executable identity against the installed bundle and re-arm automatic activation after reinstall (#1393).

### Upgrade notes
- New `brainlayer brainbar activate` (MCP-verified, idempotent). The BrainLayer supervisor re-activates BrainBar automatically after a cask upgrade or reinstall (once per installed build; never while Homebrew is running; failure raises a job alert).
- Pairs with the upcoming tap cask change whose postflight no longer launches BrainBar (#1391), so macOS can carry the previous version's approval forward and upgrades need no click. Native no-consent/real-MCP acceptance remains outstanding; this release alone does not guarantee no consent prompt.
- Automatic activation requires the formula's always-on supervisor and both cask labels to be unloaded. Manual activation and `brainbar verify-running` provide explicit activation and installed-build verification after Homebrew returns.
- Formula-only release: BrainBar and its cask remain at 1.5.61.

## [1.5.63] - 2026-10-18

### Fixed
- Remove uncompressed VACUUM backup snapshots only after their gzip replacement is verified and durable (#1387).

### Upgrade notes
- After its `.db.gz` is durable (F_FULLFSYNC + directory fsync) and proven to match (own run: gzip size + SQLite header; leftovers from earlier runs: full SHA-256 of the decompressed gzip equals the raw), the uncompressed VACUUM snapshot is removed; otherwise both are kept and the receipt / capacity errors name the retained raw.
- Formula-only release: BrainBar and its cask remain at 1.5.61.

## [1.5.62] - 2026-10-18

### Fixed
- Resume stalled Drive backup uploads and preserve local snapshots until a newer backup is uploaded and verified (#1384).

### Upgrade notes
- The next backup run resumes a stalled upload of the same unchanged snapshot when it is less than 36 hours old (default); its upload session is saved privately with mode 0600.
- A stalled local backup is deleted only after a newer backup is uploaded and verified. If disk capacity is insufficient, the run fails with an explicit error naming the retained file instead of deleting it.
- Receipts carry `snapshot_created_at`; backup reuse and observability measure age from that snapshot time. Legacy receipts fall back to the filename date at UTC midnight.
- Formula-only release: BrainBar and its cask remain at 1.5.61.

## [1.5.61] - 2026-10-18

### Fixed
- Retry calendar watch status timeouts within the existing readiness deadline (#1361).
- Isolate Drive consent capture readers from installed production paths (#1369).
- Include calendar jobs in BrainBar health and retain measured failures while observability loads (#1353).
- Explain calendar maintenance substitutions and deferrals in BrainBar (#1354).
- Checkpoint bounded calendar index passes, yield to resident writers, and bound custody with stalled-yield escalation (#1371).
- Skip empty scrubbed chunks without aborting CLI or T3 indexing (#1372).
- Defer nightly Drive upload until maintenance finishes while preserving weekly daily-backup reuse (#1375).
- Keep BrainBar attention stable and explain index deferrals (#1376).
- Converge calendar backlog, isolate resource faults, version checkpoints, and escalate repeated deferrals (#1380).

### Changed
- Integrate the calendar, Drive capture, BrainBar health, maintenance, and index checkpoint fixes (#1373).
- Integrate calendar ordering, BrainBar attention, and index convergence with aligned regression tests (#1382).
- Release the BrainLayer formula and BrainBar app together.

### Upgrade notes
- The first calendar index pass after upgrading replays every file once while it builds the new checkpoint (`index-checkpoint-*.json` beside the DB); later passes resume. `INDEX_PIPELINE_VERSION` (currently 1) only gates resuming appended files and quarantine history.
- Calendar step order now differs on nightly and weekly nights: nightly maintenance precedes daily Drive upload; weekly nights retain the daily-backup receipt dependency.


### Operator-visible
- New index stdout/alarm tokens: `INDEX_CHECKPOINTED`, `INDEX_BACKLOG_STALLED`, `INDEX_FILE_QUARANTINED`, `INDEX_PASS_CAP_REACHED`, `INDEX_RESOURCE_FAILED` / `INDEX_RESOURCE_SKIPPED`.
- New tunables: `BRAINLAYER_INDEX_QUARANTINE_PASSES`, `BRAINLAYER_INDEX_STALL_PASSES`, and `BRAINLAYER_INDEX_CALENDAR_BUDGET_S`.
- Files can be quarantined after repeated deterministic failures. See [index convergence](docs/operations/index-convergence.md) for the procedure to clear quarantine and retry.

## [1.5.60] - 2026-10-18

### Fixed
- Exit the MCP stdio bridge when its parent exits (#1344).
- Stabilize backup identity resolution and expose read-only prior inventory (#1346).
- Bind backup retention to upload ancestry and preserve receipts (#1347).
- Surface expiring Drive consent in BrainBar before backups fail (#1348).
- Run SSH harness probes in the existing Aqua session, scope credentials and Cursor trust, validate receipt parents, and distinguish agy diagnostics from tool inventory (#1329, #1330, #1333, #1334).
- Report unavailable Codex App probes as skipped and clear inherited T3 attribution for Codex CLI probes (#1335, #1336).
- Restrict session cleanup to recorded owned MCP orphans without sending signals; add signal-path regression coverage (#1337, #1338).
- Keep replay fixture work and cleanup privately owned, with independent target-completion evidence (#1366).

### Changed
- Release the BrainLayer formula and BrainBar app together.

## [1.5.59] - 2026-10-16

### Fixed
- Let formula-upgrade consolidation proceed when the idle calendar has an empty custody journal with a drifted boot timestamp, while retaining custody locks and nonempty-record checks (#1320).
- Show the underlying cause when consolidation fails, alongside the rollback result (#1320).
- Isolate harness-probe configuration fixtures from the caller's ambient CODEX_HOME (#1324).
- Require both harness runtime test companions before narrowing test scope, and accept transport proof only for the canonical BrainBar socket (#1331).

### Changed
- Add a required live harness-probe deploy gate and release-receipt evidence for search, store, refind, ingest, and transport (#1322).
- Exercise the existing Codex app context and guard agy probes against authentication flows (#1323).
- Run T3 probes through an existing authenticated MCP caller context (#1327).
- Formula-only release; BrainBar remains at 1.5.57.

## [1.5.58] - 2026-10-15

### Fixed
- Avoid supervisor restart loops during formula upgrades when the migration receipt still names the previous keg; uncertain process identity stays critical and does not authorize a restart (#1316).
- Prevent supervisor-owned health checks from kickstarting their parent, preserving failed-heal attempts and retry backoff (#1317).

### Changed
- Require calendar idle before a formula upgrade, immediate consolidation afterward, and verification before the cask; document the expected warning and prior-keg rollback if the supervisor loops (#1318).
- Formula-only release; BrainBar remains at 1.5.57.

## [1.5.57] - 2026-10-15

### Fixed
- Installing or upgrading the BrainBar cask no longer force-kills the freshly started BrainBar app and daemon (EtanHey/homebrew-layers#123).
- Keep native tests from opening Finder or using the real desktop workspace (#1305).
- Recognize the consolidated supervisor in health checks; keep critical warnings while allowing known jobs to retain their restart limits and recovery progress (#1306, #1312).
- Show the supervisor's running, scheduled and failed jobs accurately in BrainBar (#1307).
- Keep chart tooltips inside compact cards without covering the next section (#1309).
- Skip supervisor-owned jobs during bulk restarts so package upgrades use the consolidation path (#1310).
- Show a brief Copied confirmation for Technical details (#1311).
- Identify the latest verified transcript archive as its Drive file ID (#1313).

### Changed
- Share dependency downloads across regression jobs while keeping installations and checks independent (#1308).
- Release the BrainLayer formula and BrainBar cask together.

## [1.5.56] - 2026-10-14

### Fixed
- Keep transport counts and alerts measurable when a receipt updates during a slow health scan (#1303).

### Changed
- Formula-only release; BrainBar remains at 1.5.55.

## [1.5.55] - 2026-10-14

### Added
- Supervisor and maintenance calendar launchers with shared process custody, watchdog health adapters, maintenance leases and component-aware CLI/jobs actions.
- Durable LaunchAgent consolidation and post-success revert, including archived preimages, disabled/load-state preservation, interrupted-transaction recovery and explicit installer activation/rollback commands.
- BrainBar transport counters, schema-v2 observability, historical failure latching and reconnect-deficit alerts for persistent clients left behind after restart.

### Fixed
- Pin legacy MCP/socat configurations to the reconnecting stdio bridge while preserving direct routes; report unsafe or foreign bridge targets.
- Make supervisor recovery, timeout diagnostics, legacy OFF routing and source-only pre-push sweep selection fail visibly instead of silently dropping state or coverage.
- Refuse unsafe/foreign transport receipts, preserve shutdown evidence on bounded SIGTERM/SIGINT, and ignore expired or previous-boot reconnect baselines without discarding valid request counters or incidents.
- Treat operator backup folders as inert; only exact journaled migration archive names trigger missing-journal custody refusal.
- Retry one search virtual-table constructor schema race (#1291).

### Changed
- Run every migration/revert crash shard in a separate required CI job while retaining complete local pre-push coverage.
- Release process: ship the Python formula and BrainBar cask together, verifying the formula keg's signatures before installing the BrainBar cask. Consolidation activation remains an explicit operator action.

## [1.5.48] - 2026-10-06

### Fixed
- Maintenance backup readiness and fleet quiescence safeguards (#1071, #1076).

### Changed
- Queue pre-push and release test suites through the shared heavy-suite lock (#1074).

## [1.5.47] - 2026-10-05
- BrainBar maintenance/job alerts: show each alert once per screen with its actual reason and Show log, clear it after a clean run, and use amber warnings for moderate warm-search latency (#1061, #1062).
- Backups: rename verification to Recovery checks, centre status dots, and consolidate the Config file path row (#1064).
- MCP correctness: preserve full expandable neighbor IDs and advertise only implemented recall modes (#1055).
- MCP output: retain both summary and preview in compact results; reduce framing while preserving canonical IDs, scores and dates, with the hybrid compact wire-size gate at or below pre-#1058 bytes (#1058, #1068).
- At-rest scrub reliability: settle process exit before writing, name refusal gates with value-free diagnostics, and preserve CLI exit status in the run wrapper (#1063).
- Credential scrubbing: extend provider and labeled-credential coverage while preserving non-credential identifiers (#1054).
- Test reliability: isolate backup poll-timing patches and check initial FTS telemetry independently of timing-ranked samples (#1051, #1052).

## [1.5.46] - 2026-10-01

- #1039: BrainBar’s Maintenance card renders a deliberate skip neutrally and unknown evidence as unknown.
- #1035: `brainlayer doctor` flags a shadowing CLI on PATH.
- #1041, #1045, #1048: Security: harden credential scrubbing and cloud-send redaction, add an at-rest scrub command, and scrub the canonical chunk-insert and hook write paths.

## [1.5.45] - 2026-09-30

- #1011: Collapsing Dashboard Details reflows the visible content without leaving unused space.
- #1013, #1014, #1024: One watcher-health model drives the Dashboard and Settings states, with malformed health details rejected instead of presented as truth.
- #1015, #1016: Backups show each installed schedule, last and next run, and the latest local database snapshot or transcript archive, with Reveal and Copy actions.
- #1018: BrainBar accepts the daemon inside its own running app bundle.
- #1019, #1025, #1026: Agent counts use the executable's kernel path and original argv[0] to exclude app helpers and non-session roles. Dashboard adds “Agent writes (24 h)” for agent `brain_store` writes only.
- #1020, #1021: BrainBar uses one window with a status item and a Dashboard-first sidebar; General settings are folded into that navigation.
- #1027, #1030: Database and transcript backups use a BrainLayer-owned Drive token; migration copies the legacy token without deleting it. `brainlayer backup auth` adds browser reconnect and JSON status for the seven-day consent, including a day-6 expiry warning.
- #1031: Backup and maintenance failures raise durable alerts with recovery notices; stale transcript-backup temporary bundles are cleaned only after the backup lock is free.
- #1028: BrainBar gains a bounded Google Drive access model over the backup-auth CLI, including consent timeout and stale-read guards.
- #1029: BrainBar shows Reconnect Google Drive on the Backups page and in the Dashboard attention banner.

## [1.5.44] - 2026-09-29

- #993: BrainBar diagnostics now use unified logging, while lifecycle events go to an owner-only `~/Library/Logs/BrainBar/lifecycle.log`. A rotating mode-0600 debug file is enabled only by `BRAINBAR_DEBUG_LOG=1`; request payloads are never logged.
- #994: Privacy: remaining evaluation and result exports are untracked, and personal entries are removed from shipped data.
- #997: Privacy: personal spelling variants are removed from BrainBar source; user-specific aliases load from optional local config.
- #998: Privacy: real people are removed from shipped defaults and LLM prompt examples; person seeds load from optional local config.
- #1002: Weekly maintenance waits a bounded time for an in-flight daily backup and reuses its verified result. Destructive steps start only inside the quiet window; scheduled FTS repair uses a read-only check, and every scheduled job's CLI has a guard test.
- #1004: The test gate has per-test and overall deadlines that name the stuck test. A concurrent search test no longer hangs in multi-threaded OpenBLAS matrix multiplication.
- #1005: BrainBarDaemon survives an MCP client closing before its connection is accepted; SIGPIPE is ignored and the failed response write is handled as EPIPE.
- #1008: Weekly backup rechecks for a completed, verified daily backup after acquiring the backup lock, preventing a duplicate multi-gigabyte copy.

## [1.5.43] - 2026-09-28

- #987: BrainBar Runtime "Agents" no longer counts app-bundled helpers, including the Codex Computer Use helper, as sessions. Bundle membership comes from the kernel's executable path (fixes #984).
- #988: Security: session-enrichment tool stats, model-authored dictionary keys (including NER relation properties), and nested or escaped JSON are secret-scrubbed before storage.

## [1.5.42] - 2026-09-28

- #974: Advanced → Embedding model now shows the configured model, live hotlane status and process memory instead of permanent "unavailable" rows.
- #976: Runtime Daemon and Last seen rows follow the live BrainLayer daemon across restarts.
- #977: Runtime agent activity counts real CLI sessions with a per-CLI breakdown instead of inflated process totals.
- #979: An unmeasurable daemon state reads neutral "Unknown — reason" instead of a false "Down".

## [1.5.41] - 2026-09-27

- #970: BrainBar no longer kills a healthy BrainLayer daemon when the Mac wakes, preventing MCP disconnects in every Claude seat. The watchdog uses a sleep-aware heartbeat and probes the socket before any restart.

## [1.5.40] - 2026-09-27

- #958: Scrub secrets before every cloud-LLM call and from LLM output before it is saved.
- #959: Recognize and redact Groq, Tailscale and Vercel key families.
- #960: Keep secret-label scanning linear-time on long inputs and redact secrets behind JSON-quoted labels.
- #961: Resolve overlapping secret findings efficiently so inputs with many redactions no longer stall scrubbing.
- #962: Scrub secrets before storage on every ingest path, including BrainBar store and its deferred queue, queue drain, index and digest, with shared tests keeping Swift and Python scrubbing in agreement.

## [1.5.39] - 2026-09-24

- #940: BrainBar's Jobs panel shows each job's real status, last run and next run, with a one-line cause on every "Needs attention" badge; a launchd counter reset reads "Awaiting next run".
- #941: BrainBar reports FTS5 and Trigram coverage against the indexes search actually routes to, and shows vector drain as "Not measured" instead of an estimate borrowed from enrichment.
- #943: When observability is stale, BrainBar keeps the last measured counts, labelled with their measurement time, and shows paused enrichment as "Enrichment paused · N queued".
- #944: Remove BrainBar's Search, Quick Capture and Knowledge Graph UI; MCP search and store are unchanged.
- #945: The Hotlane toggle in BrainBar Settings now actually enables and disables the `com.brainlayer.hotlane-brainbar` job.
- #946: Document which launchd job the Hotlane toggle controls.
- #947: Hotlane keeps its backlog cursor when a write hits a busy or locked database, and its schedule allows a 16-vector batch every 7 seconds.
- #948: Database backups ask macOS to purge purgeable space before the snapshot when raw free space is short, and refuse before writing if it still is not enough.
- #949: Remove the code left unused by the retired BrainBar Search, Quick Capture and Knowledge Graph UI.
- #950: The unit test suite can no longer reach the production BrainBar socket.
- #951: Database backups record a launchd stop and a lock refusal as themselves, and wait up to 30 seconds for purged space to be released.
- #952: A `brain_store` made while a backup snapshot is running is queued and saved once the backup finishes (`STORED (deferred)`), instead of failing.
- #953: Remove personal-data exports from the repository, and add a CI guard against adding them back.
- #954: A Drive backup upload that finished is no longer recorded as failed when the connection resets afterwards; interrupted uploads ask Drive for its offset before re-sending.
- #957: The embedding hotlane runs at Standard priority (Nice 10) instead of Background, which held embedding at scheduler priority 4; the hotlane plist is re-rendered only by `install.sh hotlane-brainbar`, not by a formula upgrade.

## [1.5.38] - 2026-09-23

- #939: Make the database backup's free-space check measure macOS available capacity with a protected raw floor, and give transcript backups a 2-hour limit.

## [1.5.37] - 2026-09-23

- #905: Quarantine the #891 socket-notification CI flake behind an opt-in test.
- #927: Keep long BrainBar Details facts visible in flat rows.
- #932: Add semantic BrainBar status tokens and enforce the 9 pt text floor.
- #934: Stabilize the BrainBar panel frame and scroll anchor across Details toggles.
- #936: Keep BrainBar dashboard card shapes steady across data states.
- #937: Open BrainBar Dashboard and Settings through URL routes.

## [1.5.36] - 2026-09-23

- #909: Expose backup import dependency failures in observability diagnostics.
- #910: Respect deliberately paused launchd jobs in health checks.
- #911: Accept an empty corpus in the canary health check.
- #912: Use the query-embedding interface for digest passage retrieval.
- #913: Keep BrainBar ingest charts readable at rest.
- #914: Declare required runtime dependencies and gate installed module and hook imports.
- #915: Contain inherited Git repository variables in hook tests.
- #916: Unify Settings inside the BrainBar panel.
- #917: Isolate Git reads when maintenance classifies installed code.
- #918: Preserve the SQLite error when an index dedupe savepoint disappears.
- #919: Retain BrainBar coverage fills while toggling Details.
- #920: Add the BrainBar Settings sidebar and section layout.
- #921: Restart loaded BrainLayer jobs after upgrade with verification.
- #922: Cap installed BrainLayer job logs.
- #923: Align BrainBar badge paths and confirm API-key replacement.
- #924: Report stalled drain progress without hiding a stale heartbeat.
- #925: Show measured search and store receipts in BrainBar.
- #926: Disclose Settings locality and model residency in BrainBar.
- #928: Harden BrainBar's first-run badge and API-key confirmation.
- #929: Self-heal failed BrainLayer jobs with badge escalation.
- #930: Preserve self-heal state across uncertain health checks.
- #931: Present honest signal-coverage counts in BrainBar.
- #933: Verify installed keg native-library loadability alongside signatures.

## [1.0.0] - 2026-02-19

### Added
- Initial open-source release as BrainLayer (formerly Zikaron)
- Semantic search across AI conversation history (sqlite-vec + bge-large-en-v1.5)
- 10-field LLM enrichment pipeline (Ollama / MLX backends)
- Brain graph visualization (HDBSCAN clustering + UMAP 3D layout)
- MCP server with 7 tools (+ 14 backward-compatible aliases) for Claude Code, Zed, Cursor
- Interactive setup wizard (`brainlayer init`)
- Centralized artifact storage (`~/.local/share/brainlayer/storage/`)
- Multi-source indexing: Claude Code, WhatsApp, YouTube, Markdown, Claude Desktop
- Communication style analysis pipeline
- Obsidian vault export
- FastAPI daemon with 25+ HTTP endpoints
- GitHub Actions CI/CD with PyPI publishing
- PII sanitization pipeline for safe cloud processing
- Source-aware enrichment thresholds
