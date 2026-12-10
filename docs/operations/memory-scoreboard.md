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

`brainlayer index` runs from the maintenance calendar about every 30 minutes, so a `--watch`
window of 15 to 30 minutes usually covers one index pass. A pid that appears mid-window counts.

## What it prints

One row per BrainLayer process: pid, ppid, kind, elapsed time, `phys_footprint` (`fp_mb`, or
`peak_mb` over a watch window), its lifetime peak, the compressed part (`top`), the Metal
`IOAccelerator (graphics)` size, `map_mb` (clean file-backed pages, which `phys_footprint` does
not count), whether it holds an embedder copy, its working folder and its listening sockets.

The `TOTAL` line carries the BrainLayer footprint and compressed sums, `embedder_copies` with
their pids, `other_brainlayer_mb`, the system compressor size in GB (`vm_stat` "Pages occupied
by compressor" x page size; start, peak and end in `--watch`), and
`kern.memorystatus_vm_pressure_level` (1 normal, 2 warning, 4 critical).

## How processes are found

`pgrep -f <pattern>` per kind, pids only; the kind is the first pattern that matched, checked
against the short executable name so a shell that only mentions a service is not counted. The
script never reads or prints a command line. Kinds: hybrid helper, hotlane, index, watch,
drain, maintenance supervisor, t3-ingest, maintenance job, backup, BrainBar daemon, BrainBar
GUI, MCP stdio bridges, and `other-brainlayer` (any other python process whose arguments
mention brainlayer, such as an ad-hoc CLI or a test run; it is inside the total and printed
separately so it can be discounted).

## Embedder copies

A process holds a resident `BAAI/bge-large-en-v1.5` copy when either its Metal category is at
least 512 MB (the model on MPS) or it memory-maps the model's weights blob of at least 100 MB
(the model on CPU, safetensors mmap). Checked against the live M4 on 2026-12-10: the hybrid
helper and the index pass showed 2057 MB and 3089 MB of Metal and no mapped weights; the
hotlane showed no Metal and the 1.3 GB weights blob mapped. A CPU copy's weights sit mostly in
clean file-backed pages, so its `fp_mb` understates it; read `map_mb` beside it.
