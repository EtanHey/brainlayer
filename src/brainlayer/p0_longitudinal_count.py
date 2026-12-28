"""Daily P0 audit-recursion counter for the post-PR287 longitudinal window."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from brainlayer.paths import get_db_path
from brainlayer.sqlite_uri import readonly_uri

SINCE = "2026-05-16T16:56:00+03:00"
DEFAULT_LOG_DIR = Path.home() / ".brainlayer-p0-counter"

P0_SQL = """
WITH normalized AS (
    SELECT
        created_at,
        ltrim(content, char(9) || char(10) || char(11) || char(12) || char(13) || char(32)) AS content
    FROM chunks
)
SELECT date(datetime(created_at)) AS day, COUNT(*) AS new_audit_chunks
FROM normalized
WHERE datetime(created_at) > datetime(?)
  AND (content GLOB '┌─brain_search:*'
       OR content GLOB '┌─brain_*:*'
       OR content GLOB '┌─entity:*'
       OR content GLOB '┌─ entity:*'
       OR content GLOB '┌─ entity search:*'
       OR content GLOB '┌─ brain_search:*'
       OR content GLOB '┌─ brain_*:*'
       OR content GLOB '*"jsonrpc"*"2.0"*'
       OR content GLOB '*MCP BrainLayer Memory: Invalid JSON-RPC*')
GROUP BY day
ORDER BY day;
""".strip()


def _db_path() -> Path:
    return get_db_path().expanduser()


def _log_dir() -> Path:
    return Path(os.environ.get("BRAINLAYER_P0_COUNTER_DIR", DEFAULT_LOG_DIR)).expanduser()


def _sqlite_error_message(exc: sqlite3.Error) -> str:
    return f"{type(exc).__name__}: {exc}"


def _run_count_with_error(db_path: Path, since: str = SINCE) -> tuple[list[dict[str, object]], str | None]:
    try:
        conn = sqlite3.connect(readonly_uri(db_path), uri=True, timeout=5)
    except sqlite3.Error as exc:
        return [], _sqlite_error_message(exc)
    try:
        conn.execute("PRAGMA query_only=true")
        conn.execute("PRAGMA busy_timeout=5000")
        return [
            {"day": day, "new_audit_chunks": int(count)} for day, count in conn.execute(P0_SQL, (since,)).fetchall()
        ], None
    except sqlite3.Error as exc:
        return [], _sqlite_error_message(exc)
    finally:
        conn.close()


def run_count(db_path: Path, since: str = SINCE) -> list[dict[str, object]]:
    rows, error = _run_count_with_error(db_path, since)
    if error is not None:
        raise sqlite3.OperationalError(error)
    return rows


def build_payload(db_path: Path, now: datetime | None = None) -> dict[str, object]:
    rows, count_error = _run_count_with_error(db_path)
    total = sum(int(row["new_audit_chunks"]) for row in rows)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    since = datetime.fromisoformat(SINCE)
    elapsed_seconds = max(0.0, (now - since).total_seconds())
    elapsed_days = int(elapsed_seconds // 86400)
    verdict_ready = count_error is None and elapsed_days >= 7
    structural_fix = count_error is None and verdict_ready and total == 0
    return {
        "generated_at": now.isoformat(),
        "since": SINCE,
        "db_path": str(db_path),
        "count_error": count_error,
        "sql": P0_SQL,
        "sql_params": [SINCE],
        "rows": rows,
        "total_new_audit_chunks": total,
        "elapsed_days": elapsed_days,
        "verdict_ready": verdict_ready,
        "structural_fix_p_lt_0_001": structural_fix,
        "brain_store_verdict_content": (
            f"P0 longitudinal counter verdict: 0 audit-recursion chunks across 7 days "
            f"since {SINCE}; structural fix p<0.001 per R51."
            if structural_fix
            else None
        ),
    }


def main() -> int:
    db_path = _db_path()
    log_dir = _log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    payload = build_payload(db_path)
    output_path = log_dir / f"{datetime.now().date().isoformat()}.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_path": str(output_path), **payload}, ensure_ascii=False))
    return 1 if payload["count_error"] is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
