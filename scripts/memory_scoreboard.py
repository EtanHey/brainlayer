#!/usr/bin/env python3
"""BrainLayer memory scoreboard: how much memory BrainLayer holds on this Mac.

Stdlib only, Python 3.9+, no ``brainlayer`` import, read-only. It runs the same
way on either Mac, including over ssh with the script on stdin::

    python3 scripts/memory_scoreboard.py                  # snapshot table
    python3 scripts/memory_scoreboard.py --json           # snapshot JSON
    python3 scripts/memory_scoreboard.py --watch 600 --interval 10
    ssh m1 'python3 -' < scripts/memory_scoreboard.py
    ssh m1 'python3 - --watch 600 --interval 10' < scripts/memory_scoreboard.py

Processes are found with ``pgrep -f <pattern>`` (pids only). The kind comes
from which pattern matched. The script never reads or prints a command line:
``ps`` is asked only for pid, ppid, elapsed time and the short executable name.

Per process: ``footprint -p`` (phys_footprint, its lifetime peak, the
IOAccelerator category), ``top -l 1 -stats pid,mem,cmprs`` (compressed part),
``lsof -p`` (working folder, owned unix sockets, TCP listen ports, and whether
the bge-large weights file is memory-mapped).

``embedder_copies_likely`` is a heuristic, not proof: a process counts when its
Metal (``IOAccelerator (graphics)``) category is at least ``MPS_EMBEDDER_MB``
(assumed to be the model on MPS) or it memory-maps the bge-large weights file
itself (``model.safetensors`` / ``pytorch_model.bin`` / ``model.onnx``, at least
``MODEL_WEIGHTS_MIN_BYTES``; never a tokenizer blob, never a vanished path).
Each counted pid prints its evidence. Checked on 2026-12-10 against the
live M4: the hybrid helper and the index pass showed 2057 MB / 3089 MB Metal
and no mapped weights; the hotlane showed no Metal and the 1.3 GB weights blob
mapped. A CPU copy's weights sit mostly in clean file-backed pages, which
``phys_footprint`` does not count, so ``map_mb`` (footprint's clean
"mapped file" size) is printed beside it.

Every run also prints the SYSTEM compressor size (``vm_stat`` "Pages occupied
by compressor" x page size, GB) next to BrainLayer's own compressed sum; in
``--watch`` mode at start, peak and end of the window.

``other_brainlayer_mb`` is any other python process whose arguments mention
brainlayer (an ad-hoc CLI run, a test run in a checkout). It is inside the
total and printed separately so a reader can discount it.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Tuple

# (kind, pgrep -f pattern, allowed short executable name regex). Order matters:
# the first kind whose pattern matches a pid owns it. The executable-name check
# keeps shells and agent CLIs whose arguments merely mention a pattern out.
PYTHON_COMM = r"(?i)^python"
KINDS: List[Tuple[str, str, str]] = [
    ("hybrid-helper", r"brainbar_hybrid_helper", PYTHON_COMM),
    ("hotlane", r"hotlane_brainbar_daemon", PYTHON_COMM),
    ("index", r"brainlayer index( |$)", PYTHON_COMM),
    ("watch", r"brainlayer watch( |$)", PYTHON_COMM),
    ("drain", r"brainlayer drain( |$)", PYTHON_COMM),
    (
        "maintenance-supervisor",
        r"brainlayer daemon( |$)|brainlayer maintenance-calendar( |$)|brainlayer\.supervisor",
        PYTHON_COMM,
    ),
    ("t3-ingest", r"brainlayer ingest-t3( |$)", PYTHON_COMM),
    (
        "maintenance-job",
        r"-m brainlayer\.(maintenance|log_cap)( |$)|throughput-watchdog"
        r"|brainlayer (observability|health-check|decay|t3-audit|p0-counter|repair-fts|wal-checkpoint)( |$)",
        PYTHON_COMM,
    ),
    (
        "backup",
        r"lib/brainlayer/(backup-daily|jsonl-backup)\.sh|-m brainlayer\.(backup_daily|jsonl_backup)( |$)",
        r"(?i)^(python|bash)",
    ),
    ("brainbar-daemon", r"BrainBar\.app/Contents/MacOS/BrainBarDaemon", r"^BrainBarDaemon"),
    ("brainbar-gui", r"BrainBar\.app/Contents/MacOS/BrainBar( |$)", r"^BrainBar$"),
    ("mcp-bridge", r"brainlayer-mcp-stdio-bridge", PYTHON_COMM),
    ("other-brainlayer", r"brainlayer", PYTHON_COMM),
]

MPS_EMBEDDER_MB = 512.0
MODEL_DIR_MARKER = "models--BAAI--bge-large-en-v1.5"
MODEL_WEIGHTS_MIN_BYTES = 100 * 1024 * 1024
WEIGHTS_NAMES = frozenset({"model.safetensors", "pytorch_model.bin", "model.onnx"})
HOME = os.path.expanduser("~")

_UNIT_MB = {
    "B": 1.0 / (1024 * 1024),
    "K": 1.0 / 1024,
    "KB": 1.0 / 1024,
    "M": 1.0,
    "MB": 1.0,
    "G": 1024.0,
    "GB": 1024.0,
    "T": 1024.0 * 1024,
    "TB": 1024.0 * 1024,
}


Runner = Callable[[List[str]], Tuple[Optional[int], str]]


def _run_status(argv: List[str], timeout: float = 30.0) -> Tuple[Optional[int], str]:
    """Run a probe; (exit code or None if it could not run / timed out, stdout)."""
    try:
        proc = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, ""
    return proc.returncode, proc.stdout or ""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def size_to_mb(text: str) -> Optional[float]:
    """'2747 MB', '8928 KB', '0 B', '475M', '1.2G', '986K+' -> MB."""
    match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?B?)[+-]?\s*$", text.strip())
    if not match:
        return None
    unit = match.group(2) or "B"
    return float(match.group(1)) * _UNIT_MB[unit]


def parse_elapsed(etime: str) -> Optional[int]:
    """ps etime '[[dd-]hh:]mm:ss' -> seconds."""
    etime = etime.strip()
    match = re.match(r"^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)$", etime)
    if not match:
        return None
    days, hours, minutes, seconds = (int(g) if g else 0 for g in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def parse_footprint(text: str) -> Dict[str, Optional[float]]:
    """Parse `footprint -p PID` summary output."""
    out: Dict[str, Optional[float]] = {
        "footprint_mb": None,
        "footprint_lifetime_peak_mb": None,
        "ioaccel_graphics_mb": 0.0,
        "mapped_file_clean_mb": 0.0,
    }
    for line in text.splitlines():
        stripped = line.strip()
        match = re.match(r"^phys_footprint:\s*(.+)$", stripped)
        if match:
            out["footprint_mb"] = size_to_mb(match.group(1))
            continue
        match = re.match(r"^phys_footprint_peak:\s*(.+)$", stripped)
        if match:
            out["footprint_lifetime_peak_mb"] = size_to_mb(match.group(1))
            continue
        if out["footprint_mb"] is None:
            match = re.search(r"Footprint:\s*([0-9.]+ [KMGT]?B)", stripped)
            if match:
                out["footprint_mb"] = size_to_mb(match.group(1))
                continue
        match = re.match(
            r"^([0-9.]+ [KMGT]?B)\s+([0-9.]+ [KMGT]?B)\s+[0-9.]+ [KMGT]?B\s+\d+\s+(.+)$",
            stripped,
        )
        if match and match.group(3) == "IOAccelerator (graphics)":
            out["ioaccel_graphics_mb"] = size_to_mb(match.group(1))
        elif match and match.group(3) == "mapped file":
            # Clean file-backed pages (e.g. CPU safetensors weights). Not in phys_footprint.
            out["mapped_file_clean_mb"] = size_to_mb(match.group(2))
    return out


def parse_vm_stat(text: str) -> Optional[float]:
    """`vm_stat` -> system compressor size in GB ("Pages occupied by compressor" x page size)."""
    page = re.search(r"page size of (\d+) bytes", text)
    occupied = re.search(r"^Pages occupied by compressor:\s*(\d+)\.?\s*$", text, re.MULTILINE)
    if not page or not occupied:
        return None
    return int(occupied.group(1)) * int(page.group(1)) / (1024.0**3)


def parse_top(text: str) -> Dict[int, Dict[str, Optional[float]]]:
    """Parse `top -l 1 -stats pid,mem,cmprs` rows -> {pid: {mem_mb, compressed_mb}}."""
    rows: Dict[int, Dict[str, Optional[float]]] = {}
    in_table = False
    for line in text.splitlines():
        parts = line.split()
        if parts[:3] == ["PID", "MEM", "CMPRS"]:
            in_table = True
            continue
        if not in_table or len(parts) < 3 or not parts[0].isdigit():
            continue
        rows[int(parts[0])] = {"mem_mb": size_to_mb(parts[1]), "compressed_mb": size_to_mb(parts[2])}
    return rows


def parse_lsof(text: str) -> Dict[str, object]:
    """Parse `lsof -p PID -P -n -FftnT` field output.

    Returns the working folder, owned unix socket paths, TCP listen addresses
    and memory-mapped (``txt``) paths under the bge-large model folder.
    """
    cwd: Optional[str] = None
    unix: set = set()
    listen: set = set()
    model_maps: set = set()
    fd = ftype = name = None
    tcp_listen = False

    def flush() -> None:
        nonlocal cwd
        if fd is None or name is None:
            return
        if fd == "cwd":
            cwd = name
        elif ftype == "unix" and name.startswith("/"):
            unix.add(name)
        elif ftype in ("IPv4", "IPv6") and tcp_listen:
            listen.add(name)
        elif fd == "txt" and MODEL_DIR_MARKER in name:
            model_maps.add(name)

    for line in text.splitlines():
        if not line:
            continue
        tag, value = line[0], line[1:]
        if tag in ("p", "f"):
            flush()
            fd = value if tag == "f" else None
            ftype = name = None
            tcp_listen = False
        elif tag == "t":
            ftype = value
        elif tag == "n":
            name = value
        elif tag == "T" and value == "ST=LISTEN":
            tcp_listen = True
    flush()
    return {
        "cwd": cwd,
        "unix_sockets": sorted(unix),
        "tcp_listen": sorted(listen),
        "model_maps": sorted(model_maps),
    }


def parse_ps(text: str) -> Dict[int, Dict[str, object]]:
    """Parse `ps -o pid=,ppid=,etime=,ucomm=` rows."""
    rows: Dict[int, Dict[str, object]] = {}
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        rows[int(parts[0])] = {
            "ppid": int(parts[1]) if parts[1].isdigit() else None,
            "elapsed": parts[2],
            "elapsed_s": parse_elapsed(parts[2]),
            "comm": parts[3].strip(),
        }
    return rows


def classify(matches: Dict[str, List[int]], ps_rows: Dict[int, Dict[str, object]]) -> Dict[int, str]:
    """Assign each pid the first kind whose pattern matched it and whose executable fits."""
    owned: Dict[int, str] = {}
    for kind, _pattern, comm_re in KINDS:
        for pid in matches.get(kind, []):
            if pid in owned or pid not in ps_rows:
                continue
            if re.search(comm_re, str(ps_rows[pid]["comm"])):
                owned[pid] = kind
    return owned


def _weights_size(path: str) -> Optional[int]:
    """Size of `path` if it is the model's weights file, else None.

    lsof names the resolved HF cache blob (``blobs/<sha>``), so a blob counts
    only when a snapshot link named like a weights file points at it. A tokenizer
    or config blob, or a path that no longer exists, is never weights.
    """
    real = os.path.realpath(path)
    try:
        size = os.stat(real).st_size
    except OSError:
        return None
    if os.path.basename(path) in WEIGHTS_NAMES:
        return size
    idx = path.find(MODEL_DIR_MARKER)
    if idx < 0:
        return None
    root = path[: idx + len(MODEL_DIR_MARKER)]
    links = glob.glob(os.path.join(root, "snapshots", "*", "*")) + glob.glob(
        os.path.join(root, "snapshots", "*", "onnx", "*")
    )
    for link in links:
        if os.path.basename(link) in WEIGHTS_NAMES and os.path.realpath(link) == real:
            return size
    return None


def embedder_evidence(
    ioaccel_mb: Optional[float],
    model_maps: List[str],
    weights_size: Callable[[str], Optional[int]] = _weights_size,
) -> Optional[str]:
    """Evidence that this process likely holds a resident bge-large copy, or None.

    A heuristic, not proof of identity: a large Metal allocation is assumed to be
    the model on MPS; a mapped weights file is the model on CPU.
    """
    if ioaccel_mb is not None and ioaccel_mb >= MPS_EMBEDDER_MB:
        return "metal=%.0fMB" % ioaccel_mb
    for path in model_maps:
        size = weights_size(path)
        if size is not None and size >= MODEL_WEIGHTS_MIN_BYTES:
            return "weights_mmap=%.1fGB" % (size / 1024.0**3)
    return None


def short_path(path: Optional[str]) -> Optional[str]:
    if path and (path == HOME or path.startswith(HOME + os.sep)):
        return "~" + path[len(HOME) :]
    return path


DiscoveryErrors = List[Dict[str, object]]


def discover(
    run: Runner = _run_status,
    pid_alive: Callable[[int], bool] = _pid_alive,
    self_pid: Optional[int] = None,
) -> Tuple[Dict[int, str], Dict[int, Dict[str, object]], DiscoveryErrors, List[int]]:
    """Find BrainLayer pids. A failed discovery probe is recorded, never read as
    "no processes": pgrep exit 1 means no match; any other nonzero exit, or a
    pgrep that could not run, is an error. ps is in error when it could not run
    or a discovered pid that is still alive is missing from its rows. A pid that
    pgrep found and that exited before ps is returned as vanished (it was never
    classified, so it may not have been a BrainLayer process)."""
    matches: Dict[str, List[int]] = {}
    errors: DiscoveryErrors = []
    me = os.getpid() if self_pid is None else self_pid
    for kind, pattern, _comm in KINDS:
        code, out = run(["pgrep", "-f", "--", pattern])
        if code not in (0, 1):
            errors.append({"probe": "pgrep", "kind": kind, "code": code})
        pids = [int(p) for p in out.split() if p.isdigit()]
        matches[kind] = [p for p in pids if p != me]
    all_pids = sorted({p for pids in matches.values() for p in pids})
    if not all_pids:
        return {}, {}, errors, []
    code, out = run(["ps", "-o", "pid=,ppid=,etime=,ucomm=", "-p", ",".join(str(p) for p in all_pids)])
    ps_rows = parse_ps(out)
    absent = [pid for pid in all_pids if pid not in ps_rows]
    missing = [pid for pid in absent if pid_alive(pid)]
    vanished = [pid for pid in absent if pid not in missing]
    if code is None or missing:
        errors.append({"probe": "ps", "code": code, "missing_live_pids": len(missing)})
    return classify(matches, ps_rows), ps_rows, errors, vanished


def sample(
    run: Runner = _run_status,
    pid_alive: Callable[[int], bool] = _pid_alive,
    weights_size: Callable[[str], Optional[int]] = _weights_size,
    self_pid: Optional[int] = None,
) -> Dict[str, object]:
    """One snapshot. A probe that fails for a live pid keeps the row with nulls and
    a ``probe_errors`` entry, and the totals say they are partial; only a pid that
    is gone is dropped, and it is listed in ``exited_pids``."""
    kinds, ps_rows, discovery_errors, vanished = discover(run, pid_alive, self_pid)
    pids = sorted(kinds)
    top_rows: Dict[int, Dict[str, Optional[float]]] = {}
    if pids:
        argv = ["top", "-l", "1", "-stats", "pid,mem,cmprs"]
        for pid in pids:
            argv += ["-pid", str(pid)]
        top_rows = parse_top(run(argv)[1])
    procs: List[Dict[str, object]] = []
    exited: List[int] = []
    for pid in pids:
        errors: List[str] = []
        fp = parse_footprint(run(["footprint", "-p", str(pid)])[1])
        if fp["footprint_mb"] is None:
            if not pid_alive(pid):
                exited.append(pid)  # exited between discovery and measurement
                continue
            errors.append("footprint")
            fp = {key: None for key in fp}
        lsof_code, lsof_out = run(["lsof", "-p", str(pid), "-P", "-n", "-FftnT"])
        lsof = parse_lsof(lsof_out)
        if lsof_code != 0 or lsof["cwd"] is None:
            errors.append("lsof")
        compressed = top_rows.get(pid, {}).get("compressed_mb")
        if compressed is None:
            errors.append("top")
        evidence = embedder_evidence(fp["ioaccel_graphics_mb"], lsof["model_maps"], weights_size)  # type: ignore[arg-type]
        row = ps_rows[pid]
        procs.append(
            {
                "pid": pid,
                "ppid": row["ppid"],
                "kind": kinds[pid],
                "elapsed": row["elapsed"],
                "elapsed_s": row["elapsed_s"],
                "cwd": short_path(lsof["cwd"]),  # type: ignore[arg-type]
                "unix_sockets": [short_path(s) for s in lsof["unix_sockets"]],  # type: ignore[union-attr]
                "tcp_listen": lsof["tcp_listen"],
                "footprint_mb": _r(fp["footprint_mb"]),
                "footprint_lifetime_peak_mb": _r(fp["footprint_lifetime_peak_mb"]),
                "compressed_mb": _r(compressed),
                "ioaccel_graphics_mb": _r(fp["ioaccel_graphics_mb"]),
                "mapped_file_clean_mb": _r(fp["mapped_file_clean_mb"]),
                "embedder_evidence": evidence,
                # Evidence could not be gathered, so this row may hide a copy.
                "embedder_unknown": evidence is None and ("footprint" in errors or "lsof" in errors),
                "probe_errors": errors,
            }
        )
    return {
        "host": socket.gethostname().split(".")[0],
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "pressure_level": _pressure(run),
        "system_compressor_gb": _r2(parse_vm_stat(run(["vm_stat"])[1])),
        "processes": procs,
        # Exits after classification, plus pgrep matches gone before ps (never
        # classified; also listed alone in exited_unclassified_pids).
        "exited_pids": sorted(exited + vanished),
        "exited_unclassified_pids": vanished,
        "discovery_errors": discovery_errors,
        "totals": totals(procs, discovery_errors),
    }


def _r(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 1)


def _r2(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 2)


def _pressure(run: Runner = _run_status) -> Optional[int]:
    text = run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"])[1].strip()
    return int(text) if text.isdigit() else None


def _sum_known(procs: List[Dict[str, object]], key: str) -> Tuple[Optional[float], bool]:
    """(sum of known values, True if any row's value is unknown)."""
    values = [p.get(key) for p in procs]
    known = [float(v) for v in values if v is not None]  # type: ignore[arg-type]
    return _r(sum(known)), len(known) < len(values)


def totals(procs: List[Dict[str, object]], discovery_errors: Optional[DiscoveryErrors] = None) -> Dict[str, object]:
    """Sums over known values. A failed discovery probe means processes may be
    missing altogether, so every total is then a lower bound."""
    missed = bool(discovery_errors)
    embedders = [p for p in procs if p.get("embedder_evidence")]
    footprint, footprint_partial = _sum_known(procs, "footprint_mb")
    compressed, compressed_partial = _sum_known(procs, "compressed_mb")
    mapped, mapped_partial = _sum_known(procs, "mapped_file_clean_mb")
    other, other_partial = _sum_known([p for p in procs if p["kind"] == "other-brainlayer"], "footprint_mb")
    embedder_partial = missed or any(p.get("embedder_unknown") for p in procs)
    footprint_partial = footprint_partial or missed
    compressed_partial = compressed_partial or missed
    mapped_partial = mapped_partial or missed
    other_partial = other_partial or missed
    return {
        "footprint_mb": footprint,
        "footprint_partial": footprint_partial,
        "compressed_mb": compressed,
        "compressed_partial": compressed_partial,
        "mapped_file_clean_mb": mapped,
        "mapped_file_partial": mapped_partial,
        "other_brainlayer_mb": other,
        "other_brainlayer_partial": other_partial,
        "embedder_copies_likely": len(embedders),
        "embedder_copies_partial": embedder_partial,
        "embedder_pids": [p["pid"] for p in embedders],
        "embedder_evidence": {str(p["pid"]): p["embedder_evidence"] for p in embedders},
        "unknown_rows": sum(1 for p in procs if p.get("probe_errors")),
        "discovery_errors": len(discovery_errors or []),
        "partial": footprint_partial or compressed_partial or mapped_partial or other_partial or embedder_partial,
        "process_count": len(procs),
    }


def _peak(old: object, new: object) -> Optional[float]:
    present = [float(v) for v in (old, new) if v is not None]  # type: ignore[arg-type]
    return max(present) if present else None


def watch(
    window_s: float,
    interval_s: float,
    sampler: Optional[Callable[[], Dict[str, object]]] = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Dict[str, object]:
    """Sample on absolute deadlines (start, start+interval, ...) for the whole window.

    Sampling stops only after a sample that STARTED at or after the window's
    deadline, so the window is always covered to its end, however long a sample
    takes. After a slow sample that overran one or more slots, the next sample
    starts at once and the one after it is back on the grid (interval 10, a
    first sample ending at 25 -> samples at 0, 25, 30, 40, ...). Reports per-process and simultaneous-total peaks.
    """
    take = sampler or sample
    start = clock()
    deadline = start + window_s
    slot = 0
    samples: List[Dict[str, object]] = []
    peaks: Dict[int, Dict[str, object]] = {}
    exited: List[int] = []
    while True:
        began = clock()
        snap = take()
        samples.append(snap)
        exited.extend(p for p in snap.get("exited_pids", []) if p not in exited)  # type: ignore[union-attr]
        for proc in snap["processes"]:  # type: ignore[union-attr]
            pid = proc["pid"]
            seen = peaks.get(pid)
            if seen is None:
                seen = dict(proc)
                seen["first_seen"] = snap["timestamp"]
                seen["footprint_peak_mb"] = proc["footprint_mb"]
                seen["compressed_peak_mb"] = proc["compressed_mb"]
                seen["probe_errors"] = list(proc.get("probe_errors") or [])
                peaks[pid] = seen
            else:
                seen["footprint_peak_mb"] = _peak(seen["footprint_peak_mb"], proc["footprint_mb"])
                seen["compressed_peak_mb"] = _peak(seen["compressed_peak_mb"], proc["compressed_mb"])
                seen["footprint_lifetime_peak_mb"] = proc["footprint_lifetime_peak_mb"] or seen.get(
                    "footprint_lifetime_peak_mb"
                )
                for key in ("ioaccel_graphics_mb", "mapped_file_clean_mb"):
                    seen[key] = _peak(seen.get(key), proc.get(key))
                seen["embedder_evidence"] = seen.get("embedder_evidence") or proc.get("embedder_evidence")
                unknown = bool(seen.get("embedder_unknown")) or bool(proc.get("embedder_unknown"))
                seen["embedder_unknown"] = unknown and not seen["embedder_evidence"]
                for err in proc.get("probe_errors") or []:
                    if err not in seen["probe_errors"]:
                        seen["probe_errors"].append(err)
            seen["last_seen"] = snap["timestamp"]
        if began >= deadline:
            break
        now = clock()
        slot += 1
        next_at = start + slot * interval_s
        if next_at < now:
            # Missed slots: sample once now, then go back to the grid
            # (start + k * interval), not to now + interval.
            slot = int((now - start) // interval_s)
            next_at = now
        next_at = min(next_at, deadline)
        if next_at > now:
            sleep(next_at - now)
    peak_snap = max(samples, key=lambda s: float(s["totals"]["footprint_mb"] or 0))  # type: ignore[index]
    procs = [peaks[pid] for pid in sorted(peaks)]
    last = samples[-1]
    sample_totals = [s["totals"] for s in samples]
    return {
        "mode": "watch",
        "host": last["host"],
        "timestamp": samples[0]["timestamp"],
        "end_timestamp": last["timestamp"],
        "window_s": window_s,
        "interval_s": interval_s,
        "sample_count": len(samples),
        "pressure_level": last["pressure_level"],
        "pressure_level_max": _max_or_none(s["pressure_level"] for s in samples),
        "system_compressor_gb": {
            "start": samples[0]["system_compressor_gb"],
            "peak": _max_or_none(s["system_compressor_gb"] for s in samples),
            "end": last["system_compressor_gb"],
        },
        "processes": procs,
        "exited_pids": exited,
        "totals": {
            "peak_footprint_mb": peak_snap["totals"]["footprint_mb"],  # type: ignore[index]
            "peak_at": peak_snap["timestamp"],
            "other_brainlayer_mb_at_peak": peak_snap["totals"]["other_brainlayer_mb"],  # type: ignore[index]
            "other_brainlayer_partial_at_peak": peak_snap["totals"]["other_brainlayer_partial"],  # type: ignore[index]
            "peak_compressed_mb": _max_or_none(t["compressed_mb"] for t in sample_totals),  # type: ignore[index]
            "peak_mapped_file_clean_mb": _max_or_none(t["mapped_file_clean_mb"] for t in sample_totals),  # type: ignore[index]
            "embedder_copies_likely_max": max(int(t["embedder_copies_likely"]) for t in sample_totals),  # type: ignore[index]
            "embedder_pids_seen": [p["pid"] for p in procs if p.get("embedder_evidence")],
            "embedder_copies_partial": any(t["embedder_copies_partial"] for t in sample_totals),  # type: ignore[index]
            "sum_of_process_peaks_mb": _r(sum(float(p["footprint_peak_mb"] or 0) for p in procs)),
            "unknown_rows": sum(1 for p in procs if p.get("probe_errors")),
            "discovery_errors": sum(int(t.get("discovery_errors") or 0) for t in sample_totals),  # type: ignore[union-attr]
            "partial": any(t["partial"] for t in sample_totals),  # type: ignore[index]
            "process_count_seen": len(procs),
        },
    }


def _max_or_none(values) -> Optional[float]:  # type: ignore[no-untyped-def]
    present = [v for v in values if v is not None]
    return max(present) if present else None


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return "%.0f" % value
    return str(value)


def render_table(report: Dict[str, object]) -> str:
    is_watch = report.get("mode") == "watch"
    fp_key = "footprint_peak_mb" if is_watch else "footprint_mb"
    cm_key = "compressed_peak_mb" if is_watch else "compressed_mb"
    header = [
        "pid",
        "ppid",
        "kind",
        "elapsed",
        "peak_mb" if is_watch else "fp_mb",
        "life_peak_mb",
        "cmprs_mb",
        "metal_mb",
        "map_mb",
        "embedder_likely",
        "probe_errors",
        "cwd",
        "sockets/ports",
    ]
    rows = [header]
    for p in report["processes"]:  # type: ignore[union-attr]
        sockets = list(p.get("unix_sockets") or []) + list(p.get("tcp_listen") or [])
        evidence = p.get("embedder_evidence") or ("unknown" if p.get("embedder_unknown") else None)
        rows.append(
            [
                _fmt(p["pid"]),
                _fmt(p["ppid"]),
                _fmt(p["kind"]),
                _fmt(p["elapsed"]),
                _fmt(p[fp_key]),
                _fmt(p["footprint_lifetime_peak_mb"]),
                _fmt(p[cm_key]),
                _fmt(p["ioaccel_graphics_mb"]),
                _fmt(p.get("mapped_file_clean_mb")),
                _fmt(evidence),
                ",".join(p.get("probe_errors") or []) or "-",
                _fmt(p["cwd"]),
                ",".join(sockets) or "-",
            ]
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(header) - 1)]
    lines = []
    for r in rows:
        lines.append("  ".join(r[i].ljust(widths[i]) for i in range(len(widths))) + "  " + r[-1])
    lines.append(totals_line(report))
    return "\n".join(lines)


def _gb(value: object) -> str:
    return "-" if value is None else "%.2f" % float(value)  # type: ignore[arg-type]


def _mb(value: object, partial: object = False) -> str:
    """MB total; a trailing '+' means some rows were unknown, so it is a lower bound."""
    return _fmt(value) + ("+" if partial else "")


def _pids(pids: object) -> str:
    return ",".join(str(p) for p in pids) or "-"  # type: ignore[union-attr]


def totals_line(report: Dict[str, object]) -> str:
    t = report["totals"]  # type: ignore[assignment]
    exited = report.get("exited_pids") or []
    if report.get("mode") == "watch":
        comp = report["system_compressor_gb"]  # type: ignore[assignment]
        return (
            "TOTAL host=%s window=%ss samples=%s %s..%s peak_footprint_mb=%s (at %s) other_brainlayer_mb_at_peak=%s "
            "peak_compressed_mb=%s peak_mapped_file_mb=%s embedder_copies_likely_max=%s embedder_pids_seen=%s "
            "system_compressor_gb=start:%s,peak:%s,end:%s pressure_max=%s unknown_rows=%s exited=%s discovery_errors=%s"
            % (
                report["host"],
                _fmt(report["window_s"]),
                report["sample_count"],
                report["timestamp"],
                report["end_timestamp"],
                _mb(t["peak_footprint_mb"], t["partial"]),  # type: ignore[index]
                t["peak_at"],  # type: ignore[index]
                _mb(t["other_brainlayer_mb_at_peak"], t["other_brainlayer_partial_at_peak"]),  # type: ignore[index]
                _mb(t["peak_compressed_mb"], t["partial"]),  # type: ignore[index]
                _mb(t["peak_mapped_file_clean_mb"], t["partial"]),  # type: ignore[index]
                _mb(t["embedder_copies_likely_max"], t["embedder_copies_partial"]),  # type: ignore[index]
                _pids(t["embedder_pids_seen"]),  # type: ignore[index]
                _gb(comp["start"]),  # type: ignore[index]
                _gb(comp["peak"]),  # type: ignore[index]
                _gb(comp["end"]),  # type: ignore[index]
                _fmt(report["pressure_level_max"]),
                t["unknown_rows"],  # type: ignore[index]
                len(exited),  # type: ignore[arg-type]
                t["discovery_errors"],  # type: ignore[index]
            )
        )
    evidence = t["embedder_evidence"]  # type: ignore[index]
    return (
        "TOTAL host=%s ts=%s brainlayer_footprint_mb=%s compressed_mb=%s mapped_file_mb=%s "
        "other_brainlayer_mb=%s embedder_copies_likely=%s embedder_evidence=%s system_compressor_gb=%s "
        "pressure=%s unknown_rows=%s exited=%s discovery_errors=%s"
        % (
            report["host"],
            report["timestamp"],
            _mb(t["footprint_mb"], t["footprint_partial"]),  # type: ignore[index]
            _mb(t["compressed_mb"], t["compressed_partial"]),  # type: ignore[index]
            _mb(t["mapped_file_clean_mb"], t["mapped_file_partial"]),  # type: ignore[index]
            _mb(t["other_brainlayer_mb"], t["other_brainlayer_partial"]),  # type: ignore[index]
            _mb(t["embedder_copies_likely"], t["embedder_copies_partial"]),  # type: ignore[index]
            ",".join("%s:%s" % kv for kv in evidence.items()) or "-",  # type: ignore[union-attr]
            _gb(report["system_compressor_gb"]),
            _fmt(report["pressure_level"]),
            t["unknown_rows"],  # type: ignore[index]
            len(exited),  # type: ignore[arg-type]
            t["discovery_errors"],  # type: ignore[index]
        )
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="memory_scoreboard.py",
        description="Read-only BrainLayer memory scoreboard for this Mac (stdlib only, Python 3.9+).",
        epilog="Over ssh: ssh m1 'python3 - --watch 600 --interval 10' < scripts/memory_scoreboard.py",
    )
    parser.add_argument("--watch", type=float, metavar="SECONDS", help="sample for SECONDS and report peaks")
    parser.add_argument("--interval", type=float, default=5.0, metavar="N", help="seconds between samples (default 5)")
    parser.add_argument("--json", action="store_true", help="machine-readable JSON instead of the table")
    args = parser.parse_args(argv)
    if args.watch is not None and (args.watch <= 0 or args.interval <= 0):
        parser.error("--watch and --interval must be positive")
    report = watch(args.watch, args.interval) if args.watch else sample()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_table(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
