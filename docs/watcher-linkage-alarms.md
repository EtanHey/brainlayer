# Watcher heartbeat and T3 linkage alarms

BrainBar checks `updated_at` in the canonical `watcher-health.json`, beside the
watcher's resolved database (or `BRAINLAYER_WATCHER_HEALTH_PATH`). Settings rereads
that file every 30 seconds while mounted, independently of supervisor job sampling.
A missing heartbeat for more than five minutes remains a real degraded state.
This reader fix requires a BrainBar app release.

A T3-origin Codex file that T3's own database does not link yet is held for a limited time:
`BRAINLAYER_T3_LINKAGE_HOLD_S`, 24 hours by default, counted from the start of the session. The start is
read from the session's id; if the id holds no time, the file's last change counts, so the hold can last longer.
In that time every retry raises `t3_runtime_linkage_pending` and ingestion retains the
deferred input. After it, the watcher indexes the session with the class `t3-unlinked`. Only alarm
emission backs off: once per file/state transition, with hourly reminders. Appending
transcript data does not reset backoff; a changed session or projection selection does.

Status is persisted beside the resolved BrainLayer DB in
`t3-linkage-status/<sha256-of-absolute-source-path>.json`. Each record includes `path`,
`code`, `state` (`pending` or `resolved`), `fingerprint`, `first_seen_at`, and (when pending)
`last_alert_at` in Unix seconds. Status contains no transcript content. Resolution
updates the record; recurrence immediately alerts again. Corrupt records are reported
and repaired; failed status writes or a busy status lock stay loud and never suppress
the pending exception. The alarm change ships with the Python formula.

## Notes waiting for a successful write

When a flush fails, `watcher-health.json` reports the number of affected files in
`flush_failure_count`. The `flush_failures` list shows up to 100 file paths with the
most retained records. Each `retained_count` includes the failed record and any
later records already read from that file. Unread bytes stay on disk. No note
text appears in this list. A held record raises `file_ingestion_failure` immediately.
The health file counts plain-text recoveries after classification or chunking errors
in `plain_text_fallbacks_total` since startup.

Keep the transcript and offsets intact because deleting or replacing the source can
lose the only copy of a held note after restart. The watcher retries transient faults
on the next poll, but a code fix needs an update and a watcher restart from the last
durable checkpoint, and there is no way to skip a single note. A failure in one
record lets other files proceed. A queue publication failure holds the entire
batch and leaves the heartbeat unchanged. Before the first confirmed progress
or completed poll there is no heartbeat file to update.

A later re-read can add a second row if normal chunk boundaries differ from the
line breaks used to recover a long turn.
If the file disappears, the watcher keeps the alert until the held note is saved
or the watcher restarts.
A fault behind a T3 linkage hold can make each retry publish the batch one note
at a time, including notes from other files, for up to 24 hours by default.
