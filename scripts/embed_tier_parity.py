#!/usr/bin/env python3
"""Do CPU-tier query vectors retrieve the same top-10 as MPS-tier ones? (helper idle tier check)

Run against a COPY of a real database, never the canonical one. Queries are sampled from the copy
itself (real user messages, short/medium/long, plus code-ish lines from ai_code chunks); only
counts are printed unless --show-queries is given, so no memory text lands in a log or PR.

For each query: embed with EmbeddingModel(device="cpu") and EmbeddingModel(device="mps"), then
compare the top-10 chunk ids from the vector-only search and from the hybrid (RRF) search.

Usage: python scripts/embed_tier_parity.py --db <copy.db> [--per-bucket 10] [--json out.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from brainlayer.sqlite_uri import readonly_uri

CANONICAL = Path.home() / ".local" / "share" / "brainlayer" / "brainlayer.db"


def sample_queries(db: Path, per_bucket: int) -> list[tuple[str, str]]:
    import apsw

    conn = apsw.Connection(readonly_uri(db), flags=apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI)
    buckets = {
        "short": ("user_message", 8, 40),
        "medium": ("user_message", 41, 300),
        "long": ("user_message", 301, 2000),
    }
    out: list[tuple[str, str]] = []
    for name, (ctype, lo, hi) in buckets.items():
        rows = conn.execute(
            "SELECT content FROM chunks WHERE content_type = ? AND length(content) BETWEEN ? AND ? "
            "ORDER BY rowid DESC LIMIT ?",
            (ctype, lo, hi, per_bucket * 40),
        ).fetchall()
        picked = rows[:: max(1, len(rows) // per_bucket)][:per_bucket]
        out.extend((name, row[0]) for row in picked)
    rows = conn.execute(
        "SELECT content FROM chunks WHERE content_type = 'ai_code' AND length(content) > 80 "
        "ORDER BY rowid DESC LIMIT ?",
        (per_bucket * 40,),
    ).fetchall()
    code = []
    for (content,) in rows[:: max(1, len(rows) // per_bucket)]:
        line = next((ln.strip() for ln in content.splitlines() if len(ln.strip()) > 20), "")
        if line:
            code.append(("code", line[:200]))
    out.extend(code[:per_bucket])
    conn.close()
    return out


def content_keys(conn, ids: list[str]) -> list[str]:
    """Hash of each chunk's text, so duplicate copies of the same text compare equal."""
    keys = []
    for cid in ids:
        row = conn.execute("SELECT content FROM chunks WHERE id = ?", (cid,)).fetchone()
        keys.append(hashlib.sha256((row[0] if row else "").encode()).hexdigest())
    return keys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--per-bucket", type=int, default=10)
    parser.add_argument("--json")
    parser.add_argument("--show-queries", action="store_true")
    args = parser.parse_args(argv)
    if args.db.expanduser().resolve() == CANONICAL.resolve():
        print("refusing the canonical database: run against a copy", file=sys.stderr)
        return 2

    from brainlayer.embeddings import EmbeddingModel
    from brainlayer.vector_store import VectorStore

    queries = sample_queries(args.db, args.per_bucket)
    cpu, mps = EmbeddingModel(device="cpu"), EmbeddingModel(device="mps")
    store = VectorStore(args.db, readonly=True)
    import apsw

    conn = apsw.Connection(readonly_uri(args.db), flags=apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI)

    rows = []
    for bucket, query in queries:
        v_cpu, v_mps = cpu.embed_query(query), mps.embed_query(query)
        res_cpu = store.search(query_embedding=v_cpu, n_results=10)
        res_mps = store.search(query_embedding=v_mps, n_results=10)
        vec_cpu, vec_mps = res_cpu["ids"][0], res_mps["ids"][0]
        hyb_cpu = store.hybrid_search(query_embedding=v_cpu, query_text=query, n_results=10)["ids"][0]
        hyb_mps = store.hybrid_search(query_embedding=v_mps, query_text=query, n_results=10)["ids"][0]
        max_diff = max(abs(a - b) for a, b in zip(v_cpu, v_mps))
        row = {
            "bucket": bucket,
            "chars": len(query),
            "max_abs_diff": max_diff,
            "vector_top10_equal": vec_cpu == vec_mps,
            "vector_same_set": set(vec_cpu) == set(vec_mps),
            # A tie between duplicate chunks (same text, same vector) can order differently on
            # float noise below 1e-6; what the reader sees is the text at each rank.
            "vector_same_content_per_rank": content_keys(conn, vec_cpu) == content_keys(conn, vec_mps),
            "vector_distance_max_diff": max(
                (abs(a - b) for a, b in zip(res_cpu["distances"][0], res_mps["distances"][0])), default=0.0
            ),
            "hybrid_top10_equal": hyb_cpu == hyb_mps,
            "hybrid_same_set": set(hyb_cpu) == set(hyb_mps),
            "n_vector": len(vec_mps),
            "n_hybrid": len(hyb_mps),
        }
        if args.show_queries:
            row["query"] = query
        rows.append(row)

    summary = {
        "queries": len(rows),
        "by_bucket": {b: sum(r["bucket"] == b for r in rows) for b in ("short", "medium", "long", "code")},
        "vector_top10_exact": sum(r["vector_top10_equal"] for r in rows),
        "vector_same_set_rank_swap": sum(r["vector_same_set"] and not r["vector_top10_equal"] for r in rows),
        "vector_same_content_per_rank": sum(r["vector_same_content_per_rank"] for r in rows),
        "vector_distance_max_diff": max(r["vector_distance_max_diff"] for r in rows),
        "hybrid_top10_exact": sum(r["hybrid_top10_equal"] for r in rows),
        "hybrid_same_set_rank_swap": sum(r["hybrid_same_set"] and not r["hybrid_top10_equal"] for r in rows),
        "max_abs_diff": max(r["max_abs_diff"] for r in rows),
    }
    result = {"summary": summary, "rows": rows}
    print(json.dumps(summary, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
