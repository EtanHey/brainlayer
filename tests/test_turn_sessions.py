"""A repeat is searchable once, but belongs to each session that said it."""

import importlib.util
from pathlib import Path

import pytest

from brainlayer import dedupe, drain, queue_io, watcher_bridge
from brainlayer.ingest.codex_manifest import _resolved_candidate
from brainlayer.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]
A = "11111111-2222-4333-8444-555555555555"
B = "22222222-3333-4444-8555-666666666666"
TEXT = "While the controller is running, fire the alarm when queue_depth < 100. Check the gauge after every delivery."
DAY = {A: "2026-12-21T12:00:00Z", B: "2026-12-22T12:00:00Z"}


def turn(session, text=TEXT, **extra):
    digest = dedupe.normalized_exact_hash(text)[:16]
    return {
        "kind": "watcher_chunk",
        "chunk_id": watcher_bridge._realtime_chunk_id(session, "orchard", digest),
        "content": text,
        "source_file": f"orchard/{session}.jsonl",
        "source_class": "cli-agent",
        "project": "orchard",
        "conversation_id": session,
        "source_end_offset": 318 if session == A else 804,
        "queued_at": 100.0,
        "sender": "assistant",
        "content_type": "assistant_text",
        "created_at": DAY[session],
        **extra,
    }


@pytest.fixture(params=["new-store", "older-store"])
def store(tmp_path, monkeypatch, request):
    assert Path(drain.__file__).resolve() == ROOT / "src/brainlayer/drain.py"
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "1")
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    with VectorStore(tmp_path / "turns.db") as db:
        drain._ensure_watcher_liveness_schema(db.conn)
        if request.param == "older-store":
            # A store that grew up through the releases has none of these (seen on a real one).
            for index in ("idx_chunks_current_active", "idx_chunks_source_project"):
                db.conn.execute(f"DROP INDEX IF EXISTS {index}")
            for column in ("valid_from", "invalid_at", "sys_period_start", "sys_period_end"):
                db.conn.execute(f"ALTER TABLE chunks DROP COLUMN {column}")
            db._has_invalid_at = False
        yield db


def cycle(store):
    folder = Path(store.db_path).parent
    return drain.drain_once(
        db_path=store.db_path,
        queue_dir=folder / "queue",
        log_path=folder / "drain.log",
        pause_sentinel_path=folder / "pause",
        embed_fn=lambda _: [1.0] + [0.0] * 1023,
    )


def recall(store, session):
    # Run BrainBar's actual session query without a live daemon.
    swift = (ROOT / "brain-bar/Sources/BrainBar/BrainDatabase.swift").read_text()
    query = swift.split("func recallSession(", 1)[1].split('let sql = """', 1)[1].split('"""', 1)[0]
    rows = store.conn.execute(query.replace(r"\(sourceClassSelect)", "source_class"), (session, 20))
    return [(r[0], r[1], r[5]) for r in rows]


def pair(store, later=TEXT):
    a, b = turn(A), turn(B, later)
    for event in (a, b):
        assert drain._apply_watcher(store.conn, event).chunk_id
    return a, b


@pytest.mark.parametrize("first,second", [(A, B), (B, A)])
def test_in_batch_recall_and_one_search_hit(store, first, second):
    a, b = turn(first), turn(second)
    queue_io.enqueue_jsonl_batch([a, b], source="watcher")
    assert cycle(store) == 2
    assert recall(store, first) == [(a["chunk_id"], TEXT, DAY[first])]
    assert recall(store, second) == [(b["chunk_id"], TEXT, DAY[second])]
    assert store.conn.execute(
        "SELECT seen_count, last_seen_at FROM chunks WHERE id=?", (a["chunk_id"],)
    ).fetchone() == (2, DAY[B])
    assert store.conn.execute(
        "SELECT aggregated_into, status, source_file, source_end_offset, sender, source_class FROM chunks WHERE id=?",
        (b["chunk_id"],),
    ).fetchone() == (a["chunk_id"], "superseded", b["source_file"], b["source_end_offset"], "assistant", "cli-agent")
    for table in ("chunk_vectors", "chunk_vectors_binary"):
        assert list(store.conn.execute(f"SELECT chunk_id FROM {table}")) == [(a["chunk_id"],)]
    assert store.search(query_text="alarm")["ids"][0] == [a["chunk_id"]]
    assert store.hybrid_search(query_text="alarm", query_embedding=None)["ids"][0] == [a["chunk_id"]]


def test_expand_owns_id_and_neighbours(store):
    a, b = turn(A), turn(B)
    before = turn(B, "The east gate needs another lock before the orchard opens to visitors.")
    after = turn(B, "The crew can leave when the rain stops and the last truck has returned.")
    for event in (a, before, b, after):
        drain._apply_watcher(store.conn, event)
    target = store.get_context(b["chunk_id"])["target"]
    assert (target["id"], target["source_file"]) == (b["chunk_id"], b["source_file"])
    # Native expansion uses session + rowid for turns without a position.
    swift = (ROOT / "brain-bar/Sources/BrainBar/BrainDatabase.swift").read_text().split("func expandChunk(", 1)[1]
    rowid, session = store.conn.execute(
        "SELECT rowid, conversation_id FROM chunks WHERE id=?", (b["chunk_id"],)
    ).fetchone()
    for side, expected in (("before", before), ("after", after)):
        sql = swift.split(f'let {side}SQL = "', 1)[1].split('"', 1)[0]
        sql = sql.replace(r"\(sourceClassSelect)", "source_class").replace(r"\(senderSelect)", "sender")
        assert [r[0] for r in store.conn.execute(sql, (1000, session, rowid, 3))] == [expected["chunk_id"]]
    history = store.get_chunk(b["chunk_id"], include_archived=True)
    assert (history["id"], history["created_at"]) == (b["chunk_id"], DAY[B])


@pytest.mark.parametrize("fts", [False, True])
def test_dated_history_finds_the_later_turn(store, fts):
    a, b = pair(store)
    search = store.hybrid_search if fts else store.search
    query = dict(query_text="alarm", project_filter="orchard", date_from="2026-12-22", date_to="2026-12-22")
    if fts:
        query["query_embedding"] = None
    assert search(**query, include_archived=True)["ids"][0] == [b["chunk_id"]]
    assert search(query_text="alarm", **({"query_embedding": None} if fts else {}))["ids"][0] == [a["chunk_id"]]


@pytest.mark.parametrize("variant", ["operator", "near"])
def test_changed_text_is_an_independent_search_result(store, variant):
    if variant == "operator":
        left, right = TEXT, TEXT.replace("<", ">")
        assert dedupe.normalized_exact_hash(left) == dedupe.normalized_exact_hash(right)
    else:
        left = " ".join(f"token{i}" for i in range(100))
        right = left.replace("token0", "changed0")
    a, b = turn(A, left), turn(B, right)
    queue_io.enqueue_jsonl_batch([a, b], source="watcher")
    assert cycle(store) == 2
    assert list(store.conn.execute("SELECT conversation_id, content, seen_count FROM chunks ORDER BY id")) == [
        (A, left, 1),
        (B, right, 1),
    ]
    assert store.search(query_text="alarm" if variant == "operator" else "changed0", date_from="2026-12-22")["ids"][
        0
    ] == [b["chunk_id"]]
    assert store.conn.execute("SELECT count(*) FROM chunk_vectors").fetchone() == (2,)


@pytest.mark.parametrize("reader", ["writer", "manifest"])
def test_closer_other_session_does_not_hide_own_near_turn(store, reader):
    words = " ".join(f"token{i}" for i in range(100))
    a = turn(A, words.replace("token0", "changed0"))
    b = turn(B, words.replace("token99", "changedh99"))
    incoming = turn(B, words, source_end_offset=900)
    for row, distance in [(a, 2), (b, 3)]:
        assert dedupe.is_near_duplicate(row["content"], words)
        assert (dedupe.simhash64(row["content"]) ^ dedupe.simhash64(words)).bit_count() == distance
        drain._apply_watcher(store.conn, row)
    if reader == "manifest":
        assert _resolved_candidate(store.conn, incoming) == (b["chunk_id"], b["source_file"], "writer_simhash")
    else:
        assert drain._apply_watcher(store.conn, incoming).chunk_id == b["chunk_id"]
        counts = list(store.conn.execute("SELECT conversation_id, seen_count FROM chunks ORDER BY rowid"))
        assert counts == [(A, 1), (B, 2)]


def test_replayed_own_row_beats_same_session_near_retry(store):
    words = " ".join(f"token{i}" for i in range(100))
    original = turn(B, words)
    drain._apply_watcher(store.conn, original)
    drain._apply_rewind_archive(
        store.conn,
        dict(
            source_file=original["source_file"], conversation_id=B, old_offset=804, new_offset=0, rewind_detected_at=101
        ),
    )
    # The closest hit belongs to A. Retrying within B would return the other wording.
    drain._apply_watcher(store.conn, turn(A, words.replace("token0", "changed0")))
    local = turn(B, words.replace("token99", "changedh99"), queued_at=102.0)
    drain._apply_watcher(store.conn, local)
    retry = dict(original, source_end_offset=910, queued_at=103.0)
    assert drain._apply_watcher(store.conn, retry).chunk_id == original["chunk_id"]
    assert store.get_chunk(original["chunk_id"])["content"] == words
    assert not list(store.conn.execute("SELECT * FROM chunk_id_alias"))


def test_stop_hook_publishes_a_turn_in_each_session(store):
    spec = importlib.util.spec_from_file_location("stop_hook", ROOT / "hooks/brainbar-stop-index.py")
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    for session in (A, B):
        assert hook.publish_turn({"transcript_path": f"orchard/{session}.jsonl"}, session, TEXT, "When?") is None
    files = {path: path.read_bytes() for path in (Path(store.db_path).parent / "queue").glob("*.jsonl")}
    assert cycle(store) == 2
    expected = f"User: When?\n\nAssistant: {TEXT}"
    assert [row[1] for row in recall(store, A)] == [expected]
    assert [row[1] for row in recall(store, B)] == [expected]
    assert store.conn.execute("SELECT count(*) FROM chunk_vectors").fetchone() == (1,)
    for path, saved in files.items():
        path.write_bytes(saved)
    assert cycle(store) == 2
    assert store.conn.execute("SELECT sum(seen_count) FROM chunks").fetchone() == (3,)


def test_replaying_the_later_file_does_not_count_it_again(store):
    a, b = turn(A), turn(B)
    queue_io.enqueue_jsonl_batch([a], source="watcher")
    assert cycle(store) == 1
    path = queue_io.enqueue_jsonl_batch([b], source="watcher")
    saved = path.read_bytes()
    assert cycle(store) == 1
    path.write_bytes(saved)
    assert cycle(store) == 1 and not path.exists()
    assert list(store.conn.execute("SELECT id, seen_count FROM chunks ORDER BY id")) == [
        (a["chunk_id"], 2),
        (b["chunk_id"], 1),
    ]
    assert not list(store.conn.execute("SELECT * FROM chunk_id_alias"))


def test_retrying_an_entire_watcher_batch_keeps_the_original_sightings(store):
    path = queue_io.enqueue_jsonl_batch([turn(A), turn(B)], source="watcher")
    saved = path.read_bytes()
    assert cycle(store) == 2
    path.write_bytes(saved)
    assert cycle(store) == 2
    assert list(store.conn.execute("SELECT conversation_id, seen_count FROM chunks ORDER BY rowid")) == [(A, 2), (B, 1)]
    assert store.conn.execute("SELECT count(*) FROM dedupe_audit").fetchone() == (1,)


def test_reading_the_same_source_offsets_again_is_not_a_new_sighting(store):
    a, b = pair(store)
    # A reread publishes a fresh batch. Only the time it entered the queue changes.
    for event in (a, b):
        drain._apply_watcher(store.conn, dict(event, queued_at=102.0))
    assert list(store.conn.execute("SELECT seen_count, source_last_queued_at FROM chunks ORDER BY rowid")) == [
        (2, 102.0),
        (1, 102.0),
    ]
    # The same words at a new offset still count.
    drain._apply_watcher(store.conn, dict(a, queued_at=103.0, source_end_offset=912))
    assert store.conn.execute("SELECT seen_count FROM chunks WHERE id=?", (a["chunk_id"],)).fetchone() == (3,)


def test_legacy_alias_remains_an_alias(store):
    a, b = turn(A), turn(B)
    drain._apply_watcher(store.conn, a)
    store.conn.execute(
        "INSERT INTO chunk_id_alias(old_chunk_id, canonical_chunk_id, deprecated_at) VALUES(?,?,datetime('now'))",
        (b["chunk_id"], a["chunk_id"]),
    )
    assert drain._apply_watcher(store.conn, b).chunk_id == a["chunk_id"]
    assert store.resolve_chunk_id(b["chunk_id"]) == a["chunk_id"]
    assert _resolved_candidate(store.conn, b) == (a["chunk_id"], a["source_file"], "writer_alias")
    assert not recall(store, B)


def test_manifest_skips_only_after_own_turn_is_committed(store):
    a, b = turn(A), turn(B)
    drain._apply_watcher(store.conn, a)
    assert _resolved_candidate(store.conn, b) is None
    drain._apply_watcher(store.conn, b)
    assert _resolved_candidate(store.conn, b) == (b["chunk_id"], b["source_file"], "own_id")


@pytest.mark.parametrize("native", ["original", "other"])
def test_codex_identity_survives_a_different_filename(store, native):
    a = turn(A, metadata={"codex_native_session_id": "original"})
    b = turn(B, metadata={"codex_native_session_id": native})
    drain._apply_watcher(store.conn, a)
    same = native == "original"
    assert (_resolved_candidate(store.conn, b) is not None) == same
    # Both files can be queued before either is committed. The writer must
    # reach the same conclusion as the recovery reader.
    result = drain._apply_watcher(store.conn, b)
    assert result.chunk_id == (a if same else b)["chunk_id"]
    assert list(store.conn.execute("SELECT conversation_id, aggregated_into FROM chunks ORDER BY rowid")) == (
        [(A, None)] if same else [(A, None), (B, a["chunk_id"])]
    )
    assert _resolved_candidate(store.conn, b) is not None


def moved(event):
    return dict(event, chunk_id="moved", source_file="archive/moved.jsonl", conversation_id="moved", queued_at=120.0)


@pytest.mark.parametrize("reverse", [False, True])
def test_moved_kept_turn_survives_queue_replay(store, reverse):
    a = turn(A)
    b = turn(B, metadata={"codex_native_session_id": B})
    first, second = (moved(b), b) if reverse else (b, moved(b))
    drain._apply_watcher(store.conn, a)
    assert _resolved_candidate(store.conn, first) is None
    path = queue_io.enqueue_jsonl_batch([first, second], source="watcher")
    saved = path.read_bytes()
    assert cycle(store) == 2
    path.write_bytes(saved)  # Commit succeeded, queue retirement did not.
    assert cycle(store) == 2
    assert list(
        store.conn.execute("SELECT id, aggregated_into, seen_count, source_end_offset FROM chunks ORDER BY rowid")
    ) == [(a["chunk_id"], None, 2, 318), (first["chunk_id"], a["chunk_id"], 1, 804)]
    for event in (first, second):
        assert _resolved_candidate(store.conn, event)[0] == first["chunk_id"]
    assert store.conn.execute("SELECT count(*) FROM dedupe_audit").fetchone() == (1,)


def test_moved_turn_with_unchanged_conversation_refreshes_position(store):
    a, b = pair(store)
    copy = dict(moved(b), conversation_id=B, source_end_offset=700)
    assert _resolved_candidate(store.conn, copy)[:2] == (b["chunk_id"], b["source_file"])
    assert drain._apply_watcher(store.conn, copy).chunk_id == b["chunk_id"]
    assert store.conn.execute(
        "SELECT aggregated_into, source_end_offset, source_last_queued_at FROM chunks WHERE id=?", (b["chunk_id"],)
    ).fetchone() == (a["chunk_id"], 700, 120.0)
    later = dict(b, chunk_id="second", source_end_offset=999)
    assert _resolved_candidate(store.conn, later) is None
    assert drain._apply_watcher(store.conn, later).chunk_id == "second"


def test_moved_turn_manifest_matches_writer(store):
    for session in (A, B):
        event = turn(session, metadata={"codex_native_session_id": session})
        drain._apply_watcher(store.conn, event)
        copy = dict(moved(event), chunk_id="new-" + session)
        match = _resolved_candidate(store.conn, copy)
        assert match and match[:2] == (event["chunk_id"], event["source_file"])
        assert drain._apply_watcher(store.conn, copy).chunk_id == event["chunk_id"]
    assert store.conn.execute(
        "SELECT source_last_queued_at FROM chunks WHERE aggregated_into IS NOT NULL"
    ).fetchone() == (120.0,)


@pytest.mark.parametrize(
    "change",
    [
        {"created_at": "2026-12-22T12:01:00Z", "source_end_offset": 999},
        {"project": "pear"},
        {"content_type": "user_message"},
        {"source_class": "subagent"},
        {"source_class": "agent-thinking"},
        {"content_class": "operational"},
        {"content": TEXT.replace("<", ">")},
        {"metadata": {"codex_native_session_id": "other"}},
    ],
)
def test_moved_turn_does_not_absorb_another_saying_or_scope(store, change):
    a = turn(A)
    b = turn(B, metadata={"codex_native_session_id": B})
    for event in (a, b):
        drain._apply_watcher(store.conn, event)
    other = dict(moved(b), **change)
    assert _resolved_candidate(store.conn, other) is None
    assert drain._apply_watcher(store.conn, other).chunk_id == other["chunk_id"]
    assert _resolved_candidate(store.conn, other)[0] == other["chunk_id"]


def test_a_decision_and_knowledge_share_default_visibility(store):
    a = turn(A, content_class="decision")
    b = turn(B, content_class="knowledge")
    for event in (a, b):
        drain._apply_watcher(store.conn, event)
    assert list(store.conn.execute("SELECT content_class, aggregated_into FROM chunks ORDER BY rowid")) == [
        ("decision", None),
        ("knowledge", a["chunk_id"]),
    ]


def test_archive_reconciliation_queues_once_per_session(store, monkeypatch, tmp_path):
    from brainlayer import telemetry

    monkeypatch.setattr(telemetry, "emit_watcher_flush", lambda **kw: None)
    monkeypatch.setattr(watcher_bridge, "resolve_t3_sources", lambda *_: [])
    monkeypatch.setattr(watcher_bridge, "t3_app_codex_session_ids", lambda *_: set())
    flush = watcher_bridge.create_flush_callback(store.db_path, arbitrated=True)

    def entry(session):
        return dict(
            type="assistant",
            sessionId=session,
            message=dict(role="assistant", content=TEXT),
            timestamp=DAY[session],
            _source_file=str(tmp_path / "projects" / "orchard" / f"{session}.jsonl"),
            _line_end_offset=318,
            _archive_reconciliation=True,
        )

    for session in (A, B):
        assert flush([entry(session)]).inserted == 1
        assert cycle(store) == 1
    assert flush([entry(A), entry(B)]).inserted == 0
    assert cycle(store) == 0
    assert len(recall(store, B)) == 1


def test_canonical_rewind_does_not_remove_the_other_session(store):
    a, b = pair(store)
    drain._apply_rewind_archive(
        store.conn,
        dict(source_file=a["source_file"], conversation_id=A, old_offset=318, new_offset=0, rewind_detected_at=101),
    )
    assert store.get_chunk(a["chunk_id"]) is None
    assert recall(store, B) == [(b["chunk_id"], TEXT, DAY[B])]
    assert store.get_chunk(b["chunk_id"], include_archived=True)["archived_at"] is None


def test_moved_turn_requires_a_live_end_to_its_lineage(store):
    a, b = pair(store)
    copy = dict(moved(b), conversation_id=B)
    middle = turn(B, conversation_id="middle", chunk_id="middle", source_file="orchard/middle.jsonl")
    drain._apply_watcher(store.conn, middle)
    store.conn.execute("UPDATE chunks SET aggregated_into='middle' WHERE id=?", (b["chunk_id"],))
    assert _resolved_candidate(store.conn, copy) == (b["chunk_id"], b["source_file"], "kept_turn")
    if store._has_invalid_at:
        store.conn.execute("UPDATE chunks SET invalid_at=? WHERE id=?", (DAY[B], a["chunk_id"]))
        assert _resolved_candidate(store.conn, copy) is None
        store.conn.execute("UPDATE chunks SET invalid_at=NULL WHERE id=?", (a["chunk_id"],))
    for parent in ("missing", b["chunk_id"]):
        store.conn.execute("UPDATE chunks SET aggregated_into=? WHERE id='middle'", (parent,))
        assert _resolved_candidate(store.conn, copy) is None


def test_moved_turn_after_target_rewind_is_searchable_once(store):
    from types import SimpleNamespace

    from brainlayer.ingest.codex_manifest import _new_receipt, _plan_window

    preview = []

    def plan(entries):
        preview.extend(entries)
        return SimpleNamespace(skipped=0, deferred_entries=[])

    a = turn(A)
    b = turn(B, metadata={"codex_native_session_id": B})
    drain._apply_watcher(store.conn, a)
    drain._apply_watcher(store.conn, b)
    copy = moved(b)
    candidate = {key: value for key, value in copy.items() if key not in {"kind", "queued_at"}}
    candidate["value_type"] = "text"
    assert _resolved_candidate(store.conn, copy) == (b["chunk_id"], b["source_file"], "kept_turn")
    drain._apply_rewind_archive(
        store.conn,
        dict(source_file=a["source_file"], conversation_id=A, old_offset=318, new_offset=0, rewind_detected_at=101),
    )
    assert store.search(query_text="alarm")["ids"][0] == []
    assert _resolved_candidate(store.conn, copy) is None
    first = _new_receipt(1)
    _plan_window(plan, [candidate], preview, first, store.conn, dry_run=False)
    assert first["queued_chunk_ids"] == ["moved"]
    assert cycle(store) == 1
    assert store.search(query_text="alarm")["ids"][0] == ["moved"]
    assert _resolved_candidate(store.conn, copy) == ("moved", copy["source_file"], "own_id")
    second = _new_receipt(1)
    _plan_window(plan, [candidate], preview, second, store.conn, dry_run=False)
    assert second["queued"] == cycle(store) == 0
    assert drain._apply_watcher(store.conn, copy).chunk_id == "moved"
    assert list(store.conn.execute("SELECT id, seen_count FROM chunks ORDER BY rowid")) == [
        (a["chunk_id"], 2),
        (b["chunk_id"], 1),
        ("moved", 1),
    ]


def test_reintroduced_turn_after_its_own_rewind_keeps_lineage(store):
    a, b = pair(store)
    drain._apply_rewind_archive(
        store.conn,
        dict(source_file=b["source_file"], conversation_id=B, old_offset=804, new_offset=0, rewind_detected_at=101),
    )
    retry = dict(b, source_end_offset=910, queued_at=102.0)
    assert _resolved_candidate(store.conn, retry) is None
    assert drain._apply_watcher(store.conn, retry).chunk_id == b["chunk_id"]
    assert _resolved_candidate(store.conn, retry) == (b["chunk_id"], b["source_file"], "own_id")
    assert store.conn.execute(
        "SELECT status, aggregated_into, archived_at, source_end_offset FROM chunks WHERE id=?", (b["chunk_id"],)
    ).fetchone() == ("superseded", a["chunk_id"], None, 910)


def test_an_original_that_returns_after_another_took_its_place_stays_its_own_row(store):
    """It already has a row, so it can neither be filed under the newer original nor inserted again."""
    a, b = turn(A), turn(B)
    c = turn(B, conversation_id="third", chunk_id="third", source_file="orchard/third.jsonl")
    drain._apply_watcher(store.conn, b)
    drain._apply_watcher(store.conn, a)
    drain._apply_rewind_archive(
        store.conn,
        dict(source_file=b["source_file"], conversation_id=B, old_offset=804, new_offset=0, rewind_detected_at=101),
    )
    drain._apply_watcher(store.conn, c)
    assert drain._apply_watcher(store.conn, dict(b, source_end_offset=910, queued_at=102.0)).chunk_id == b["chunk_id"]
    rows = store.conn.execute(
        "SELECT id, status, aggregated_into, archived_at, seen_count, source_end_offset FROM chunks ORDER BY rowid"
    ).fetchall()
    assert rows == [
        (b["chunk_id"], "active", None, None, 3, 910),
        (a["chunk_id"], "superseded", b["chunk_id"], None, 1, 318),
        ("third", "active", None, None, 1, 804),
    ]
    assert not list(store.conn.execute("SELECT * FROM chunk_id_alias"))


def test_a_kept_turn_read_again_at_a_new_place_is_not_counted(store):
    a, b = pair(store)
    drain._apply_watcher(store.conn, dict(b, source_end_offset=700, queued_at=103.0))
    assert list(
        store.conn.execute(
            "SELECT id, aggregated_into, seen_count, source_end_offset, source_last_queued_at FROM chunks ORDER BY rowid"
        )
    ) == [(a["chunk_id"], None, 2, 318, 100.0), (b["chunk_id"], a["chunk_id"], 1, 700, 103.0)]
    assert store.conn.execute("SELECT count(*) FROM dedupe_audit").fetchone() == (1,)


def test_shared_insert_rolls_back_with_the_canonical_count(store):
    import apsw

    a, b = turn(A), turn(B)
    drain._apply_watcher(store.conn, a)
    store.conn.execute(
        "CREATE TEMP TRIGGER fail_audit BEFORE INSERT ON dedupe_audit BEGIN SELECT RAISE(ABORT,'test rollback'); END"
    )
    with pytest.raises(apsw.ConstraintError, match="test rollback"):
        drain._apply_watcher(store.conn, b)
    assert list(store.conn.execute("SELECT id, seen_count FROM chunks")) == [(a["chunk_id"], 1)]
    assert not list(store.conn.execute("SELECT * FROM chunk_id_alias"))


def test_same_normalized_bucket_can_have_two_searchable_originals(store):
    a, b = pair(store, TEXT.replace("<", ">"))
    c = turn(B, b["content"], conversation_id="third", chunk_id="third", source_file="third.jsonl")
    drain._apply_watcher(store.conn, c)
    assert list(store.conn.execute("SELECT id, aggregated_into, seen_count FROM chunks ORDER BY rowid")) == [
        (a["chunk_id"], None, 1),
        (b["chunk_id"], None, 2),
        ("third", b["chunk_id"], 1),
    ]


@pytest.mark.parametrize(
    "scope",
    [
        {"project": None},
        {"content_type": "user_message"},
        {"source_class": "subagent"},
        {"source_class": "agent-thinking"},
        {"content_class": "operational"},
    ],
)
def test_class_and_scope_boundaries_require_an_ordinary_row(store, scope):
    drain._apply_watcher(store.conn, turn(A))
    b = turn(B, **scope)
    drain._apply_watcher(store.conn, b)
    own = store.get_chunk(b["chunk_id"])
    assert (own["id"], own["status"]) == (b["chunk_id"], "active")
    assert store.conn.execute("SELECT sum(seen_count) FROM chunks").fetchone() == (2,)


def test_session_alias_and_manual_note_semantics_are_unchanged(store):
    a, b = turn(A), turn(B, conversation_id=A)
    drain._apply_watcher(store.conn, a)
    assert drain._apply_watcher(store.conn, b).chunk_id == a["chunk_id"]
    assert store.resolve_chunk_id(b["chunk_id"]) == a["chunk_id"]
    for session in (A, B):
        result = drain._apply_store(
            store.conn,
            dict(
                chunk_id="note-" + session,
                content="Check the lock on the shed.",
                conversation_id=session,
                project="orchard",
                memory_type="note",
            ),
        )
        assert result.chunk_id == "note-" + A


def test_clean_text_and_null_project_share_one_vector(store, monkeypatch):
    from brainlayer import number_mask
    from brainlayer.chunk_write import canonical_content_hash
    from brainlayer.health_check import MISSING_EMBEDDINGS_SQL
    from brainlayer.reembed_backfill import count_unvectored_chunks

    monkeypatch.delenv("BRAINLAYER_ENV_FILE", raising=False)
    monkeypatch.setenv(number_mask.SETTING, "labelled")
    # A watcher turn queued before masking was enabled. Its id must not be made from the number.
    clean = "Bank account [personal-number] is recorded at the orchard."
    events = [turn(A, clean, project=None)]
    b = turn(B, clean.replace("[personal-number]", "12345678"), project=None)
    events.append(b)
    queue_io.enqueue_jsonl_batch(events, source="watcher")
    assert cycle(store) == 2
    assert store.get_chunk(b["chunk_id"], include_archived=True) is None
    row = store.get_chunk(turn(B, clean, project=None)["chunk_id"], include_archived=True)
    assert (row["content"], row["aggregated_into"]) == (clean, events[0]["chunk_id"])
    assert store.conn.execute("SELECT content_hash FROM chunks ORDER BY rowid").fetchall() == [
        (canonical_content_hash(clean),),
        (None,),
    ]
    assert count_unvectored_chunks(store) == store.conn.execute(MISSING_EMBEDDINGS_SQL).fetchone()[0] == 0
    assert count_unvectored_chunks(store, include_inactive=True) == 1


def test_hook_compares_scrubbed_bytes_and_keeps_findings(store):
    import json

    for session in (A, B):
        body = "Assistant: Replace the test value " + "ghp_" + session[0] * 32 + " before sharing the record."
        drain._apply_hook(store.conn, dict(stop_turn=True, session_id=session, content=body, created_at=DAY[session]))
    rows = list(store.conn.execute("SELECT id, content, metadata, aggregated_into FROM chunks ORDER BY rowid"))
    assert len(rows) == 2 and rows[1][3] == rows[0][0]
    assert rows[0][1] == rows[1][1] and "ghp_" not in rows[0][1]
    assert json.loads(rows[1][2])["secret_scrub_redactions"] == ["github"]


def test_recheck_after_a_writer_commits_between_probe_and_lock(store, monkeypatch):
    a, b = turn(A), turn(B)
    probe = drain._probe_duplicates

    def gate(conn, events):
        snapshot = probe(conn, events)
        assert snapshot[1][0].hit is None
        with store.conn:
            drain._apply_watcher(store.conn, a)
        return snapshot

    queue_io.enqueue_jsonl_batch([b], source="watcher")
    monkeypatch.setattr(drain, "_probe_duplicates", gate)
    assert cycle(store) == 1
    assert list(store.conn.execute("SELECT id, aggregated_into FROM chunks ORDER BY rowid")) == [
        (a["chunk_id"], None),
        (b["chunk_id"], a["chunk_id"]),
    ]


def test_merge_dry_run_and_undo_leave_session_history_alone(tmp_path, monkeypatch):
    from brainlayer import chunk_origin_wipe, dedupe_merge
    from brainlayer.chunk_write import insert_canonical_chunk

    monkeypatch.setattr(chunk_origin_wipe, "account_home", lambda: tmp_path / "account")
    path = tmp_path / "disposable.db"
    with VectorStore(path) as db:
        drain._ensure_watcher_liveness_schema(db.conn)
        a, b = pair(db)
        for key in ("one", "two"):
            insert_canonical_chunk(db.conn, dict(id=key, conversation_id=A, content="Same-session control."))
        before = list(db.conn.execute("SELECT * FROM chunks ORDER BY id"))
    # No APSW connection is open while the repair uses sqlite3.
    dry = dedupe_merge.merge_duplicates(path, git_sha="a" * 40)
    assert dry.held_reasons == {"cross_conversation": 1}
    assert dry.would_archive_losers == 1
    assert dedupe_merge.merge_duplicates(path, git_sha="a" * 40, apply=True).losers_archived == 1
    assert dedupe_merge.rollback_migration(path)["chunks_restored"] == 2
    with VectorStore(path) as db:
        assert list(db.conn.execute("SELECT * FROM chunks ORDER BY id")) == before
        assert db.get_chunk(b["chunk_id"], include_archived=True)["aggregated_into"] == a["chunk_id"]


KEYS = "content_hash, dedupe_hash, simhash, simhash_band_0, simhash_band_1, simhash_band_2, simhash_band_3"


@pytest.mark.parametrize("twin", [False, True], ids=["only_text", "behind_a_normalized_twin"])
def test_a_common_text_costs_no_more_than_a_rare_one(store, twin):
    """Counts pages, not time. Both lookups of a turn once read every earlier copy of its text."""
    import apsw

    numbers = iter(range(1, 10_000))

    def say(text):
        session = f"{next(numbers):08d}-0000-4000-8000-000000000000"
        name = watcher_bridge._realtime_chunk_id(session, "orchard", dedupe.normalized_exact_hash(text)[:16])
        event = turn(B, text, conversation_id=session, chunk_id=name, source_file=f"orchard/{session}.jsonl")
        kinds = (apsw.SQLITE_DBSTATUS_CACHE_HIT, apsw.SQLITE_DBSTATUS_CACHE_MISS)
        before = sum(store.conn.status(kind)[0] for kind in kinds)
        assert drain._apply_watcher(store.conn, event).chunk_id == name
        return sum(store.conn.status(kind)[0] for kind in kinds) - before

    rare = [TEXT.replace("alarm", f"alarm{n}") for n in range(21)]
    with store.conn:
        for text, copies in [(TEXT, 400), *((text, 2) for text in rare)]:
            if twin:
                say(text.replace("<", ">"))
            for _ in range(copies):
                say(text)
        costs = sorted((say(TEXT), say(text)) for text in rare)
    common, seldom = (sorted(column)[10] for column in zip(*costs, strict=True))
    assert common < 1.25 * seldom, (common, seldom)
    assert store.conn.execute(f"SELECT DISTINCT {KEYS} FROM chunks WHERE aggregated_into IS NOT NULL").fetchall() == [
        (None,) * 7
    ]
    assert store.conn.execute("SELECT max(seen_count) FROM chunks").fetchone() == (421,)


def test_a_shared_turn_that_repairs_the_first_row_renews_later_lookups(store):
    """The kept row names no lookup keys, so the rest of the batch is checked against the row it belongs to."""
    words = " ".join(f"token{i}" for i in range(100))
    a = turn(A, words)
    drain._apply_watcher(store.conn, a)
    bands = ", ".join(f"simhash_band_{i} = NULL" for i in range(4))
    store.conn.execute(f"UPDATE chunks SET simhash = NULL, {bands}")  # an old row without them
    near = turn(A, words.replace("token0", "changed0"), source_end_offset=900, created_at=DAY[A])
    queue_io.enqueue_jsonl_batch([turn(B, words), near], source="watcher")
    assert cycle(store) == 2
    assert store.resolve_chunk_id(near["chunk_id"]) == a["chunk_id"]
    assert store.conn.execute("SELECT count(*), max(seen_count) FROM chunks").fetchone() == (2, 3)


def test_recomputing_lookup_keys_leaves_kept_turns_without_them(store):
    a, b = pair(store)
    path = Path(store.db_path)
    store.close()
    dedupe.resimhash_dedupe_database(path)
    dedupe.backfill_dedupe_database(path)
    with VectorStore(path) as db:
        rows = dict((r[0], r[1:]) for r in db.conn.execute(f"SELECT id, {KEYS} FROM chunks"))
        assert None not in rows[a["chunk_id"]] and rows[b["chunk_id"]] == (None,) * 7


def test_a_row_stored_without_its_parent_keeps_its_lookup_keys(store):
    """upsert_chunks does not store aggregated_into, so its row is an original and must be found again."""
    note = {"content": TEXT, "source_file": "orchard/notes.md", "project": "orchard", "content_type": "note"}
    store.upsert_chunks([{**note, "id": "one", "aggregated_into": "parent"}], [None])
    store.upsert_chunks([{**note, "id": "two"}], [None])
    rows = store.conn.execute(f"SELECT id, aggregated_into, {KEYS} FROM chunks").fetchall()
    assert len(rows) == 1 and rows[0][:2] == ("one", None) and None not in rows[0][2:]
