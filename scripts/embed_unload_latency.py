#!/usr/bin/env python3
"""Measure embedder first-query latency after an idle unload, and its memory cost.

Standalone: no database, no BrainBar, no network. Loads `BAAI/bge-large-en-v1.5` through
`brainlayer.embeddings.EmbeddingModel` (the code the BrainBar helper runs), then reports:

- cold load + first query (fresh process, torch imported but no weights)
- warm query latency (median of N)
- passage batch latency and MPS driver memory before/after empty_cache
- phys_footprint at each stage (`footprint -p <own pid>`)
- first query after `unload()` (weights re-read from the OS page cache), repeated

Usage: python scripts/embed_unload_latency.py [--json out.json] [--reloads 5] [--device mps|cpu]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time


def footprint_mb() -> float | None:
    try:
        out = subprocess.run(
            ["/usr/bin/footprint", "-p", str(os.getpid())], capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"Footprint:\s*([0-9.]+)\s*(KB|MB|GB)", out)
    if not match:
        return None
    value, unit = float(match.group(1)), match.group(2)
    return round(value * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[unit], 1)


def mps_driver_mb(torch_module) -> float | None:
    try:
        return round(torch_module.mps.driver_allocated_memory() / 1024**2, 1)
    except Exception:
        return None


def timed(fn):
    started = time.perf_counter()
    result = fn()
    return result, round((time.perf_counter() - started) * 1000, 1)


# Synthetic, deterministic passages (no personal data): sentence soup of ~1,500 and ~8,000 chars.
_WORDS = (
    "index vector memory search worker lead review socket batch query passage embedding helper "
    "daemon latency footprint cache weights reload idle window canary hybrid lexical rerank"
).split()


def passage(seed: int, chars: int) -> str:
    out, i = [], seed
    while sum(len(w) + 1 for w in out) < chars:
        out.append(_WORDS[(i * 7 + 3) % len(_WORDS)])
        i += 1
    return " ".join(out)[:chars]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="write the result JSON here too")
    parser.add_argument("--reloads", type=int, default=5)
    parser.add_argument("--warm-queries", type=int, default=10)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    result: dict = {
        "host": platform.node().split(".")[0],
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "pid": os.getpid(),
        "load_avg": os.getloadavg(),
        "footprint_mb": {"start": footprint_mb()},
    }

    started = time.perf_counter()
    import torch

    result["import_torch_ms"] = round((time.perf_counter() - started) * 1000, 1)
    import brainlayer.embeddings as emb

    result["torch"] = torch.__version__
    result["footprint_mb"]["torch_imported"] = footprint_mb()

    model = emb.EmbeddingModel(device=args.device)
    _, ms = timed(lambda: model.embed_query("cold start query"))
    result["cold_load_first_query_ms"] = ms
    result["device"] = model._resolved_device
    result["footprint_mb"]["loaded"] = footprint_mb()
    result["mps_driver_mb_loaded"] = mps_driver_mb(torch)

    warm = [timed(lambda i=i: model.embed_query(f"warm query number {i}"))[1] for i in range(args.warm_queries)]
    result["warm_query_ms"] = {"median": statistics.median(warm), "max": max(warm), "all": warm}

    for label, chars in (("typical_1500", 1500), ("max_8192", 8192)):
        texts = [passage(i, chars) for i in range(32)]
        model_obj = model._load_model()
        started = time.perf_counter()
        model_obj.encode(texts, batch_size=32, convert_to_numpy=True, show_progress_bar=False)
        encode_ms = round((time.perf_counter() - started) * 1000, 1)
        peak = mps_driver_mb(torch)
        fp_before = footprint_mb()
        emb._empty_mps_cache()
        result[f"batch32_{label}"] = {
            "encode_ms": encode_ms,
            "mps_driver_mb_before_empty_cache": peak,
            "mps_driver_mb_after_empty_cache": mps_driver_mb(torch),
            "footprint_mb_before_empty_cache": fp_before,
            "footprint_mb_after_empty_cache": footprint_mb(),
        }
        del model_obj  # a live reference here would keep the weights alive through unload()

    model.unload()
    time.sleep(1)
    result["footprint_mb"]["after_unload"] = footprint_mb()
    result["mps_driver_mb_after_unload"] = mps_driver_mb(torch)

    reloads = []
    for i in range(args.reloads):
        _, ms = timed(lambda i=i: model.embed_query(f"first query after unload {i}"))
        reloads.append(ms)
        if i == 0:
            result["footprint_mb"]["reloaded"] = footprint_mb()
        model.unload()
    result["first_query_after_unload_ms"] = {
        "median": statistics.median(reloads),
        "max": max(reloads),
        "all": reloads,
    }
    time.sleep(3)  # Metal returns freed pages asynchronously; footprint settles within ~3 s
    result["footprint_mb"]["end_unloaded"] = footprint_mb()

    # CPU idle tier: weights mmap'd from the safetensors file stay clean, file-backed pages,
    # so a resident CPU copy adds ~nothing to phys_footprint.
    cpu = emb.EmbeddingModel(device="cpu")
    _, construct_ms = timed(cpu._load_model)
    _, first_ms = timed(lambda: cpu.embed_query("first cpu query after idle"))
    cpu_warm = [timed(lambda i=i: cpu.embed_query(f"cpu warm query {i}"))[1] for i in range(args.warm_queries)]
    time.sleep(3)
    result["cpu_tier"] = {
        "construct_ms": construct_ms,
        "first_query_ms": first_ms,
        "warm_query_median_ms": statistics.median(cpu_warm),
        "warm_query_max_ms": max(cpu_warm),
        "footprint_mb_resident": footprint_mb(),
        "torch_threads": torch.get_num_threads(),
    }

    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        with open(args.json, "w") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
