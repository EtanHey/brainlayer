# Daily backup admission

The daily LaunchAgent (`scripts/launchd/com.brainlayer.backup-daily.plist`, 03:17)
and the maintenance calendar invoke `brainlayer.backup_daily`. Its parent waits
for admission before spawning the supervised backup child. Parent custody covers
the entire phase; the child also serializes staging work with `.backup.lock`.

Snapshot/all admission uses atomic `mkdir`. By default, M1 uses `~/.m1-heavy.lock`
and other hosts use `~/.m4-heavy.lock`. If the initial CPU brand probe fails,
admission defers. A second, stricter probe enables `~/.m4-heavy-2.lock` only for
Apple M4. If that probe fails, only the first slot is available.
`BRAINLAYER_BACKUP_HEAVY_HOST=m4` skips both probes and enables both default
slots. Setting `BRAINLAYER_BACKUP_HEAVY_LOCK_PATH` limits admission to that one path.

With both slots enabled, the backup tries the second when the first is held.
Lock contention defers an attempt only when both tries fail. Memory pressure,
load, disk space or the deadline can still defer it with a free slot.
When both are held, the log names each slot, its holder when known, and whether it is
gone when that can be determined; a missing owner file leaves the holder unknown.
BrainBar shows a short summary instead. With one slot, no holder is named.

The backup never reclaims another job's lock. Each acquisition and release writes
`brainlayer backup_daily took HH:MM` or `released HH:MM` to the host's heavy log.

Each owned lock contains an atomically published `owner` file in the fleet format:
`lane=brainlayer-backup job=<job_key> pid=<pid> start=<ISO8601>`. Release removes
that file before removing the directory, including SIGTERM/SIGINT unwinding.
On macOS, `kern.memorystatus_vm_pressure_level` must be **under 2** by default
(1 normal, 2 warning, 4 critical). Unreadable or unexpected levels fail closed
with a reason. Allocated swap is ignored because it can remain high after pressure
ends. Other platforms keep the swap limit of **under 9 GiB**.
The 5-minute load average must stay **under two per core** for snapshot/all: 20 on 10 cores. A
platform without load averages counts as an unreadable load and defers.
Upload-only skips memory-pressure/load checks and fleet reservations, taking
the private `~/.brainlayer-backup-upload.lock` and its own log instead.
All phases require capacity for the phase peak plus a host
reserve: **40 GiB on M4, zero extra on M1**. macOS counts available capacity
for important usage, including reclaimable space, toward that requirement;
other platforms count free-now only. The gate calls the existing
`_peak_backup_required_bytes` with the current DB size, estimated compressed
size and full-verify schedule. On confirmed APFS source/staging volumes it uses
the [planned clone peak](backup-apfs-clone.md); otherwise it uses the conservative
non-reclaiming VACUUM peak. A failed clone rechecks the larger fallback budget.
That helper already includes the backup's 2 GiB raw floor, counted exactly once.
On macOS, a separate free-now check must cover that floor-inclusive peak and
retained clone growth reserves. Capacity is measured before and under parent
custody. Reclamation counts only after verified local cleanup and remeasurement.
For upload, the nonblocking staging probe follows each disk check. A snapshot
that wins staging custody after admission also defers the child with exit 75,
including between drain iterations; it writes no failure receipt or failure alert.
Peak allocation is phase-aware. Snapshot-only reserves the clone or VACUUM
snapshot/compression peak, with no Drive download/restore. Upload-only creates neither file: the
existing archive is already counted in measured free space. Pending receipt
metadata selects its verification budget without hashing payloads or changing
the journal. Streaming hash verification allocates no local payload; legacy
verification reserves a DB-sized restore and, on full verification, a downloaded
archive. A batch reserves the largest candidate's additional space; an explicit
recovery target reserves only that target. The existing 2 GiB floor is retained.
The 44 GiB build/install floor does not apply to backups.
Failed or unreadable probes defer work. Pressure is probed before taking a lock,
then rechecked under it; only admitted work logs took/released. A held lock is
never removed, including a stale one.
Only orc may clear another lane's stale lock after its age/process checks.

For snapshot/all on M1 only, the gate participates in the binding `~/.m1-heavy.next`
reservation protocol (orc, 26 November 2026). It publishes
`brainlayer-backup <job_key> <pid> <ISO time>` when the slot is absent or empty,
only after resource probes pass and a held lock blocks admission. A failed
resource probe on the next retry withdraws its owned reservation. A foreign reservation blocks
admission even with a free lock. The gate may reclaim it only after observing
the lock free for **more than ten minutes**; observing a held lock resets that
timer, as does a change in reservation content, device, inode or nanosecond
modification time. Reclamation rechecks that same identity immediately before
unlinking. An old reservation timestamp alone is insufficient evidence. This may
conservatively add ten minutes after a gate restart.
Publication uses a temporary file in the same directory and an exclusive hard
link, so a foreign reservation published concurrently cannot be overwritten.
Empty slots are removed with the same identity check before exclusive publication.
Symlinks and non-regular reservation files
defer admission and are never followed. Real admission, after the post-lock probes,
removes the backup's own reservation. A post-lock pressure or disk bounce removes the owned
reservation before releasing custody and sleeping, so another lane can take the next
slot immediately. Reservations are held only while resources permit admission and
a foreign heavy lock is blocking it. Deadline, signal and exception unwinding also remove it if its
content still matches. A replacement belonging to another lane is retained.
Cleanup checks content and file identity, then checks identity again with lstat
immediately before unlink. POSIX path-based unlink still has a final scheduling
window after that check; it does not provide atomic compare-and-delete.
SIGKILL/power loss can leave a reservation for the stale-slot rule to handle.
M4 neither reads nor writes `.next`.

For snapshot/all, the parent retries every ten minutes within a six-hour pressure window, logging
each reason. A dated M4 snapshot measures that window from its occurrence's due
time, so a recovery retry after due plus six hours can admit immediately. Dated
snapshots retry admission at most every 15 seconds; recovery admission itself
remains bounded to 15 seconds. Runs without a dated occurrence measure the window
from their own gate start. At the end of that window it runs despite memory pressure/load, but
still waits for and takes the host lock. It logs that it is running past the
window and the last deferral reason. This prevents pressure alone from causing
a missed nightly backup. A window counted from a process or a due time cannot see that earlier runs
gave up too, so the gate also reads the age of this Mac's last verified backup from the backup log, on
every try and once more under the lock. Past `BRAINLAYER_BACKUP_OVERDUE_HOURS` (26) snapshot/all
ignore memory pressure and load at once, and `backup-overdue-deferral-alarm` shows until a newer
backup is verified; [Backup Strategy](backup-strategy.md) has the rule and its fail direction. A long
wait can therefore show two alarms: `<job>-deferral-alarm` for the length of the wait (6 hours or 144
deferrals) and the overdue alarm for the age of the backup. **The disk reserve is never waived**: a disk shortage
continues to defer past the pressure window and alerts with "needs N GiB, has
M GiB". The maintenance calendar takes a snapshot on every night before maintenance,
then runs upload last as a separate phase. Snapshot/compression releases the fleet
heavy lock before upload acquires its private upload lock. A failed or deferred
snapshot defers that run's upload with `snapshot-incomplete`; upload-only recovery
continues to use its existing receipt admission. Direct `phase=all` invocations
retain their whole-phase custody.
The first deferral raises a durable `backup-daily` (or `backup-snapshot`) job
alert naming its reason and start time. It survives a stop, SIGKILL or power
loss while the backup waits. Every deferral atomically
refreshes the same alert to its current disk, pressure, lock or time-window
cause without clearing it or sending repeat notices. When the gate admits the
run, including past the pressure window, it clears the alert only if this
invocation raised a wait, so a running upload is never reported as waiting; the
heavy log keeps the last reason. The backup's end then clears it on success or
records "Database backup failed". A child deferral (exit 75) preserves the current
alert, including without a calendar deadline. An alert this invocation did not raise (for
example, the previous night's failure when this run never waited) stays until
that end.
A calendar admission deadline
can still return exit 75 while preserving the alert: pressure overrides cannot
extend the calendar's hard budget or preempt another lane's lock. Admission
reserves the phase's expected work duration beside the snapshot receipt
reserve: 40 minutes for snapshot, 30 for upload, 70 for all. These configurable
estimates cover the review's observed snapshot/verify/compression and upload
ranges; actual network completion remains variable. A smaller available budget
defers to the next window with an alert; it never shrinks the expected duration
to fit the remaining time. Time spent waiting is subtracted from the child's
timeout so it cannot overrun the calendar's outer budget. A weekly snapshot
can spend its budget waiting and cause later maintenance steps to defer past
the quiet window; this preserves fleet admission even on that night. Signals
unwind an owned lock after the supervisor
has reaped its child. SIGKILL/power loss may leave the lock for orc to assess.

Configuration (numeric values must be finite and positive, except the host
reserve which also accepts zero; anything else logs a warning and uses the default):

| Environment variable | Default |
| --- | --- |
| `BRAINLAYER_BACKUP_HEAVY_HOST` | CPU detection; `m1` or `m4` replaces it, and `m4` also enables the second slot |
| `BRAINLAYER_BACKUP_HEAVY_LOCK_PATH` | `~/.<host>-heavy.lock`; setting it leaves only that one slot |
| `BRAINLAYER_BACKUP_HEAVY_LOG_PATH` | `~/.<host>-heavy.log`; snapshot/all only |
| `BRAINLAYER_BACKUP_UPLOAD_LOCK_PATH` | `~/.brainlayer-backup-upload.lock`; upload-only private custody |
| `BRAINLAYER_BACKUP_UPLOAD_LOG_PATH` | Upload lock path with `.log` suffix; never defaults to the fleet heavy log |
| `BRAINLAYER_BACKUP_HEAVY_WINDOW_SECONDS` | 21600; from due time for dated M4 snapshots, otherwise gate start |
| `BRAINLAYER_BACKUP_HEAVY_RETRY_SECONDS` | 600 |
| `BRAINLAYER_BACKUP_HEAVY_PRESSURE_LEVEL` | 2; macOS kernel memory-pressure level |
| `BRAINLAYER_BACKUP_HEAVY_SWAP_GIB` | 9; other platforms only |
| `BRAINLAYER_BACKUP_HEAVY_LOAD` | Two per core (20 on 10 cores), against the 5-minute average |
| `BRAINLAYER_BACKUP_OVERDUE_HOURS` | 26; age of the last verified backup past which snapshot/all ignore memory pressure/load and the overdue alarm shows |
| `BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB` | 40 on M4, 0 on M1; extra reserve above peak |
| `BRAINLAYER_BACKUP_HEAVY_EXPECTED_SNAPSHOT_SECONDS` | 2400 |
| `BRAINLAYER_BACKUP_HEAVY_EXPECTED_UPLOAD_SECONDS` | 1800 |
| `BRAINLAYER_BACKUP_HEAVY_EXPECTED_ALL_SECONDS` | 4200 |

Focused tests use fake resource probes and deterministic time with real lock
directories inside `.build.noindex/pytest`. They never run a real backup or open
the live database.
