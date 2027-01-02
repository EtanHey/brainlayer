# Memory scoreboard

`scripts/memory_scoreboard.py` measures how much memory BrainLayer holds on a Mac. Every PR in
the memory-halving lane reports this script's before and after on both Macs. It is read-only,
stdlib only, runs under Python 3.9+, and does not import `brainlayer`.

## Run it

```bash
# This Mac
python3 scripts/memory_scoreboard.py                     # snapshot table
python3 scripts/memory_scoreboard.py --json              # snapshot JSON
python3 scripts/memory_scoreboard.py --watch 900 --interval 10   # peaks over 15 min

# The other Mac, with the script on stdin (nothing to install there)
ssh m1 'python3 -' < scripts/memory_scoreboard.py
ssh m1 'python3 - --watch 900 --interval 10' < scripts/memory_scoreboard.py
```

`brainlayer index` runs once a day, as the first step of the maintenance calendar run:
`com.brainlayer.maintenance` starts `brainlayer maintenance-calendar` every 60 s, and the
calendar starts its run at the installed plist's `StartCalendarInterval` (14:00 on both Macs as
of 2026-12-10; the index pass seen that day started about 14:14 on the M4). The calendar gives the
index step up to 30 minutes plus an unwind margin. The repo also ships
`scripts/launchd/com.brainlayer.index.plist` (03:15), but it was not installed or loaded on
either Mac on 2026-12-10 (`launchctl list`), so check `launchctl list | grep brainlayer` before
relying on it. To measure an index pass, start a `--watch` of 45 to 60 minutes just before the
calendar start. A pid that appears mid-window counts.

## What it prints

One row per BrainLayer process: pid, ppid, kind, elapsed time, `phys_footprint` (`fp_mb`, or
`peak_mb` over a watch window), its lifetime peak, the compressed part (`top`), the Metal
`IOAccelerator (graphics)` size, `map_mb` (clean file-backed pages, which `phys_footprint` does
not count), the evidence that it likely holds an embedder copy, any failed probes, its working
folder and its listening sockets.

The `TOTAL` line carries the BrainLayer footprint and compressed sums, `embedder_copies_likely`
with each pid's evidence, `other_brainlayer_mb`, the system compressor size in GB (`vm_stat`
"Pages occupied by compressor" x page size; start, peak and end in `--watch`),
`kern.memorystatus_vm_pressure_level` (1 normal, 2 warning, 4 critical), `unknown_rows`,
`exited` and `discovery_errors`. In `--watch` the footprint figure is the peak of the
simultaneous total over the window, and `other_brainlayer_mb_at_peak` is the
`other-brainlayer` part of that same sample, so it can be subtracted from it.

## When a probe fails

A total is never quietly short. If `footprint`, `top` or `lsof` fails for a process that is
still alive, its row stays with `-` for the unknown values and the failed probe named under
`probe_errors`; every total that row could change gets a trailing `+` (a lower bound, for example
`brainlayer_footprint_mb=7764+`), and JSON carries `"partial": true`. A process that exited
between discovery and measurement is dropped and counted in `exited` (`exited_pids` in JSON).
A `pgrep` match that is gone before `ps` runs is counted there too, and also listed in
`exited_unclassified_pids`: it was never classified, so it may not have been a BrainLayer
process. An embedder count that may be short (`+`) also makes the report `"partial": true`.

Discovery failures count too. `pgrep` exit 1 means no match; any other exit, or a `pgrep` that
could not run, is recorded under `discovery_errors` (kind and exit code), and so is a `ps` that
could not run or that left out a pid that is still alive. Processes may then be missing
altogether, so every total in that report gets a `+`. Patterns go to `pgrep -f --` so one that
starts with `-` is never read as an option.

`--watch` samples on a fixed grid (start, start + interval, ...) and stops only after a
sample that started at or after the end of the window, so a slow sample cannot cut the window
short. After a sample that overran one or more slots, the next sample starts at once and the one
after it is back on the grid: with a 10 s interval and a first sample ending at 25 s, samples
start at 0, 25, 30, 40 s and so on.

## How processes are found

`pgrep -f <pattern>` per kind, pids only; the kind is the first pattern that matched, checked
against the short executable name so a shell that only mentions a service is not counted. The
script never reads or prints a command line. Kinds: hybrid helper, hotlane, index, watch,
drain, maintenance supervisor, t3-ingest, maintenance job, backup, BrainBar daemon, BrainBar
GUI, MCP stdio bridges, and `other-brainlayer` (any other python process whose arguments
mention brainlayer, such as an ad-hoc CLI or a test run; it is inside the total and printed
separately so it can be discounted).

## Embedder copies

`embedder_copies_likely` is a heuristic, not proof of identity or residency. A process counts
when its Metal category is at least 512 MB (evidence `metal=<MB>`, assumed to be the model on
MPS) or it memory-maps the `BAAI/bge-large-en-v1.5` weights file, at least 100 MB (evidence
`weights_mmap=<GB>`, the model on CPU). Only the weights file counts: lsof names the HF cache
blob, so a blob counts only when a snapshot link named `model.safetensors`, `pytorch_model.bin`
or `model.onnx` points at it. A tokenizer blob never counts, and neither does a path that no
longer exists. If a row's probes failed and no evidence was found, the count gets a trailing
`+`.

Checked against the live M4 on 2026-12-10: the hybrid helper and the index pass showed 2057 MB
and 3089 MB of Metal and no mapped weights; the hotlane showed no Metal and the 1.3 GB
`model.safetensors` blob mapped. A CPU copy's weights sit mostly in clean file-backed pages, so
its `fp_mb` understates it; read `map_mb` beside it.
