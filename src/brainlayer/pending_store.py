"""Identity and transactional bookkeeping shared with BrainDatabase.flushPendingStores."""

import hashlib
import logging


def queue_id(item: dict, index: int) -> str:
    for name in ("queue_id", "chunk_id", "supersedes", "source"):
        if item.get(name) is not None and not isinstance(item[name], str):
            raise ValueError("invalid pending identifier")
    explicit = (item.get("queue_id") or "").strip()
    if explicit:
        return explicit

    # BrainDatabase.deterministicPendingStoreQueueID uses length-prefixed UTF-8,
    # little-endian 64-bit integers and FNV-1a. Hash before scrubbing or trimming.
    value = 0xCBF29CE484222325

    def mix(data: bytes) -> None:
        nonlocal value
        for byte in data:
            value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF

    def integer(number: int) -> None:
        mix(number.to_bytes(8, "little", signed=True))

    def string(text: str) -> None:
        data = text.encode()
        integer(len(data))
        mix(data)

    string(item["content"])
    tags = item.get("tags") or []
    integer(len(tags))
    for tag in tags:
        string(tag)
    importance = 5 if item.get("importance") is None else item["importance"]
    if isinstance(importance, float) and importance.is_integer():
        importance = int(importance)
    integer(importance)
    string("mcp" if item.get("source") is None else item["source"])
    integer(index)
    return f"brainbar-pending-{value:016x}"


def reservation_id(item: dict, key: str) -> str:
    return item.get("chunk_id") or "manual-" + hashlib.sha256(key.encode()).hexdigest()[:32]


def _has_receipts(cursor) -> bool:
    return bool(cursor.execute("SELECT 1 FROM sqlite_master WHERE name='brainbar_deferred_receipts'").fetchone())


def receipt_target(cursor, chunk_id: str) -> str:
    if _has_receipts(cursor):
        row = cursor.execute(
            "SELECT chunk_id FROM brainbar_deferred_receipts WHERE receipt_id=? "
            "AND NOT EXISTS (SELECT 1 FROM chunks WHERE id=?)",
            (chunk_id, chunk_id),
        ).fetchone()
        if row:
            return row[0]
    return chunk_id


def delivered(cursor, key: str) -> str | None:
    if _has_receipts(cursor):
        link = cursor.execute("SELECT chunk_id FROM brainbar_deferred_receipts WHERE queue_id=?", (key,)).fetchone()
        if link:
            return link[0]
    row = cursor.execute(
        "SELECT id FROM chunks WHERE json_valid(metadata) AND json_extract(metadata, '$.brainbar_queue_id')=? LIMIT 1",
        (key,),
    ).fetchone()
    return row[0] if row else None


def matches_reservation(cursor, key: str, promised: str | None, kept: str) -> bool:
    """Legacy queue IDs omit the reserved ID and can repeat across files."""
    if not promised:
        return True
    if _has_receipts(cursor):
        link = cursor.execute("SELECT receipt_id FROM brainbar_deferred_receipts WHERE queue_id=?", (key,)).fetchone()
        if link:
            kept = link[0]  # A merge delivered the receipt, not the canonical row's ID.
    if promised == kept:
        return True
    logging.getLogger(__name__).warning("Pending note retained because this delivery belongs to another reservation")
    return False


def link_receipt(cursor, key: str, promised: str, kept: str) -> None:
    # Same lazy table as BrainDatabase.linkDeferredReceipt. Preserve the first
    # delivery's metadata when a second queue entry resolves to the same note.
    cursor.execute(
        "CREATE TABLE IF NOT EXISTS brainbar_deferred_receipts ("
        "receipt_id TEXT PRIMARY KEY NOT NULL, queue_id TEXT UNIQUE NOT NULL, chunk_id TEXT NOT NULL)"
    )
    cursor.execute(
        "INSERT INTO brainbar_deferred_receipts(receipt_id,queue_id,chunk_id) VALUES (?,?,?)",
        (promised, key, kept),
    )


def is_personal_content(chunk: dict) -> bool:
    if (chunk.get("content_type") or "").lower() in {"journal", "note", "bookmark"}:
        return True
    content = (chunk.get("content") or "").lower()
    return any(
        word in content for word in ("health", "family", "relationship", "finance", "personal", "therapy", "medical")
    )


def retirement_target(conn, old: str, kept: str) -> tuple[str | None, str | None]:
    """Return the resolved id or the reason it cannot be retired in this transaction."""
    from .dedupe import active_own_chunk_exists

    old = receipt_target(conn.cursor(), old)
    if old == kept:
        return None, "same_note"
    row = conn.execute("SELECT content,content_type FROM chunks WHERE id=?", (old,)).fetchone()
    if row is None:
        return None, "not_found"
    if not active_own_chunk_exists(conn, old) or not active_own_chunk_exists(conn, kept):
        return None, "not_active"
    content, kind = row
    if is_personal_content({"content": content, "content_type": kind}):
        logging.getLogger(__name__).warning("Personal note retained old_id=%s new_id=%s", old, kept)
        return None, "personal"
    return old, None


def retire(store, old: str, kept: str) -> tuple[str | None, str | None]:
    target, reason = retirement_target(store.conn, old, kept)
    if target is not None:
        if store.supersede_chunk(target, kept):
            return target, None
        # Refused before any write. The queued note must still land, so keep both notes.
        reason = "not_active"
    if reason == "not_active":
        logging.getLogger(__name__).warning("Queued replacement skipped old_id=%s new_id=%s: not active", old, kept)
    return None, reason
