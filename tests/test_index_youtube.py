"""Exercise single-video previews without YouTube or an embedding model."""

import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def video(tmp_path, monkeypatch, isolate_brainlayer_runtime_paths):
    import brainlayer
    from brainlayer.vector_store import VectorStore

    root = Path(__file__).resolve().parents[1]
    assert Path(brainlayer.__file__).resolve().parent == root / "src/brainlayer"
    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "youtube_transcript_api", SimpleNamespace(YouTubeTranscriptApi=object))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec = importlib.util.spec_from_file_location("index_youtube", root / "scripts/index_youtube.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.extract_video_info = Mock(return_value={"id": "invented123", "title": "Synthetic"})
    script.get_transcript_via_api = Mock(return_value=[{"text": "New text", "start": 0, "duration": 1}])
    script.get_transcript_via_download = script.get_transcript_from_info = Mock(side_effect=AssertionError)
    script.embed_chunks = Mock(side_effect=AssertionError)
    script.VectorStore = Mock(wraps=VectorStore)
    transcript = tmp_path / "invented.json"
    transcript.write_text(json.dumps([{"speaker": "a", "text": "New text", "start": 0, "end": 1}]))
    db = tmp_path / "video.db"
    argv = ["index_youtube.py", "https://www.youtube.com/watch?v=invented123", "--db", str(db)]
    monkeypatch.setattr(sys, "argv", argv)
    return script, db, transcript


def seed(db):
    from brainlayer.vector_store import VectorStore

    store = VectorStore(db)
    try:
        old = {"id": "old", "source_file": "youtube:invented123", "source": "youtube", "content": "Old text"}
        store.upsert_chunks([old], [[0.25] * 1024])
    finally:
        store.close()


def snapshot(db):
    from brainlayer.vector_store import VectorStore

    store = VectorStore(db, readonly=True)
    try:
        chunks = list(store.conn.execute("SELECT id, CAST(content AS BLOB) FROM chunks"))
        vectors = list(store.conn.execute("SELECT chunk_id, embedding FROM chunk_vectors"))
        return chunks, vectors
    finally:
        store.close()


@pytest.mark.parametrize("replace", [True, False])
def test_preview_preserves_store(video, caplog, replace):
    script, db, transcript = video
    seed(db)
    before = snapshot(db)
    assert before[0] == [("old", b"Old text")]
    assert before[1][0][0] == "old" and len(before[1][0][1]) == 4096
    sys.argv.extend(["--diarized-transcript", str(transcript), "--dry-run"])
    if replace:
        sys.argv.append("--replace")
    with caplog.at_level(logging.INFO, logger=script.log.name):
        script.main()
    assert snapshot(db) == before
    script.VectorStore.assert_not_called()
    script.embed_chunks.assert_not_called()
    assert "Would index 1 chunks" in caplog.text
    assert "A: New text" in caplog.text
    assert ("Would replace" in caplog.text) == replace


def test_preview_without_local_transcript_creates_no_database(video, caplog):
    script, db, _ = video
    sys.argv.extend(["--replace", "--dry-run", "--resume"])
    with caplog.at_level(logging.INFO, logger=script.log.name):
        script.main()
    assert not db.exists()
    script.embed_chunks.assert_not_called()
    assert "Would index 1 chunks" in caplog.text


def test_replace_writes_new_chunk_and_vector(video):
    script, db, transcript = video
    seed(db)
    script.embed_chunks.side_effect = lambda chunks: [SimpleNamespace(chunk=c, embedding=[0.5] * 1024) for c in chunks]
    sys.argv.extend(["--diarized-transcript", str(transcript), "--replace"])
    script.main()
    chunks, vectors = snapshot(db)
    assert chunks == [("youtube:invented123:0", b"A: New text")]
    assert [row[0] for row in vectors] == ["youtube:invented123:0"]
    script.embed_chunks.assert_called_once()


def replacement_snapshot(db):
    from brainlayer.vector_store import VectorStore

    store = VectorStore(db, readonly=True)
    try:
        return (
            dict(store.conn.execute("SELECT id, CAST(content AS BLOB) FROM chunks")),
            dict(store.conn.execute("SELECT chunk_id, embedding FROM chunk_vectors")),
            dict(store.conn.execute("SELECT chunk_id, embedding FROM chunk_vectors_binary")),
        )
    finally:
        store.close()


@pytest.fixture
def existing_videos(video):
    from brainlayer.vector_store import VectorStore

    script, db, transcript = video
    rows = [
        ("youtube:invented123:0", "Old introduction"),
        ("youtube:invented123:2", "Obsolete ending"),
        ("youtube:unrelated99:0", "Separate video"),
    ]
    chunks = [
        {"id": key, "source_file": key.rsplit(":", 1)[0], "source": "youtube", "content": text} for key, text in rows
    ]
    store = VectorStore(db)
    try:
        store.upsert_chunks(chunks, [[-0.25] * 1024 for _ in rows])
    finally:
        store.close()
    before = replacement_snapshot(db)
    assert before[0] == {key: text.encode() for key, text in rows}
    assert before[1].keys() == before[2].keys() == before[0].keys()
    assert all(len(blob) == 4096 for blob in before[1].values())
    assert all(len(blob) == 128 for blob in before[2].values())
    return script, db, transcript, before


def test_replace_missing_transcript_keeps_previous_index(existing_videos):
    script, db, _, before = existing_videos
    script.get_transcript_via_api.return_value = None
    script.get_transcript_via_download = Mock(return_value=None)
    script.get_transcript_from_info = Mock(return_value=None)
    sys.argv.append("--replace")
    script.main()
    script.get_transcript_from_info.assert_called_once()
    script.embed_chunks.assert_not_called()
    assert replacement_snapshot(db) == before


@pytest.mark.parametrize("diarized", [False, True])
def test_replace_embedding_error_keeps_previous_index(existing_videos, diarized):
    script, db, transcript, before = existing_videos
    sys.argv.append("--replace")
    if diarized:
        sys.argv.extend(["--diarized-transcript", str(transcript)])
    script.embed_chunks.side_effect = RuntimeError("synthetic embedding failure")
    with pytest.raises(RuntimeError, match="synthetic embedding failure"):
        script.main()
    assert replacement_snapshot(db) == before


def synthetic_embeddings(chunks):
    return [SimpleNamespace(chunk=chunk, embedding=[0.5] * 1024) for chunk in chunks]


def test_replace_rechecks_repeated_chapters_and_rolls_back_aliases(video):
    import apsw

    from brainlayer.dedupe import write_alias
    from brainlayer.vector_store import VectorStore

    script, db, _ = video
    script.embed_chunks.side_effect = synthetic_embeddings
    script.extract_video_info.return_value["chapters"] = [
        {"title": str(i), "start_time": 10 * i, "end_time": 10 * (i + 1)} for i in range(3)
    ]
    repeated = "This show is brought to you by the local garden society."
    segments = [{"text": repeated, "start": i * 10, "duration": 4} for i in range(3)]
    script.get_transcript_via_api.return_value = segments
    first, second, third = (f"youtube:invented123:{i}" for i in range(3))
    with VectorStore(db) as store:
        script.index_single_video(sys.argv[1], store)
        assert store.resolve_chunk_id(second) == store.resolve_chunk_id(third) == first
        write_alias(store.conn, old_chunk_id="another-source", canonical_chunk_id=first)
        segments.pop()
        segments[0]["text"] = "Tomatoes grow best when the overnight temperatures stay warm."
        segments[1]["text"] = "Blue whales migrate between feeding grounds and warmer waters."
        store.conn.execute("""
            CREATE TEMP TRIGGER fail_after_clear BEFORE INSERT ON chunks
            BEGIN SELECT RAISE(ABORT, 'interrupted replacement'); END
        """)
        with pytest.raises(apsw.ConstraintError, match="interrupted replacement"):
            script.index_single_video(sys.argv[1], store, replace=True)
        assert store.resolve_chunk_id(second) == store.resolve_chunk_id(third) == first
        assert store.get_chunk(first)["content"] == repeated
        store.conn.execute("DROP TRIGGER fail_after_clear")

        assert script.index_single_video(sys.argv[1], store, replace=True) == 2
        assert list(store.conn.execute("SELECT id, content FROM chunks ORDER BY position")) == [
            (first, segments[0]["text"]),
            (second, segments[1]["text"]),
        ]
        assert set(store.conn.execute("SELECT chunk_id FROM chunk_vectors")) == {(first,), (second,)}
        assert store.get_chunk(third) is None
        assert store.resolve_chunk_id("another-source") == first


def test_replace_second_write_failure_rolls_back_entire_video(existing_videos, monkeypatch):
    import apsw

    from brainlayer import vector_store

    script, db, transcript, before = existing_videos
    # Ordinary upserts would commit the first chunk before attempting the second.
    monkeypatch.setattr(vector_store, "_index_txn_batch_size", lambda: 1)
    store = vector_store.VectorStore(db)
    try:
        store.conn.execute("""
            CREATE TRIGGER fail_second_chunk BEFORE INSERT ON chunks
            WHEN NEW.id = 'youtube:invented123:1' AND EXISTS (
                SELECT 1 FROM chunks WHERE id = 'youtube:invented123:0' AND content = 'First new section'
            )
            BEGIN
                SELECT RAISE(ABORT, 'synthetic second write failure');
            END
        """)
    finally:
        store.close()
    monkeypatch.setattr(script, "TARGET_CHUNK_CHARS", 15)
    monkeypatch.setattr(script, "CHUNK_OVERLAP_CHARS", 0)
    transcript.write_text(json.dumps([{"text": "First new section"}, {"text": "Second new section"}]))
    script.embed_chunks.side_effect = synthetic_embeddings
    sys.argv.extend(["--replace", "--diarized-transcript", str(transcript)])
    with pytest.raises(apsw.ConstraintError, match="synthetic second write failure"):
        script.main()
    assert replacement_snapshot(db) == before


def test_replace_removes_stale_vectors_and_keeps_other_video(existing_videos):
    script, db, _, before = existing_videos
    script.embed_chunks.side_effect = synthetic_embeddings
    sys.argv.append("--replace")
    script.main()
    after = replacement_snapshot(db)
    current = "youtube:invented123:0"
    other = "youtube:unrelated99:0"
    for old, new in zip(before, after, strict=True):
        assert set(new) == {current, other}
        assert new[other] == old[other]
        assert new[current] != old[current]
    assert after[0][current] == b"New text"


@pytest.mark.parametrize("option", ["--channel", "--playlist"])
@pytest.mark.parametrize("resume", [False, True])
def test_collection_preview_creates_no_database(video, caplog, option, resume):
    script, db, _ = video
    listing = [{"id": "invented123", "title": "Synthetic", "url": sys.argv[1]}]
    script.list_channel_videos = script.list_playlist_videos = Mock(return_value=listing)
    sys.argv[1:2] = [option, "invented-list", "--dry-run"]
    if resume:
        sys.argv.append("--resume")
    with caplog.at_level(logging.INFO, logger=script.log.name):
        script.main()
    assert not db.exists()
    assert "Would index 1 chunks" in caplog.text
    script.embed_chunks.assert_not_called()


@pytest.mark.parametrize("option", ["--channel", "--playlist"])
def test_collection_preview_resumes_readonly(existing_videos, caplog, option):
    script, db, _, before = existing_videos
    listing = [{"id": "invented123", "title": "Synthetic", "url": sys.argv[1]}]
    script.list_channel_videos = script.list_playlist_videos = Mock(return_value=listing)
    sys.argv[1:2] = [option, "invented-list", "--dry-run", "--resume"]
    with caplog.at_level(logging.INFO, logger=script.log.name):
        script.main()
    script.VectorStore.assert_called_once_with(db, readonly=True)
    assert "SKIP (already indexed): Synthetic" in caplog.text
    script.extract_video_info.assert_not_called()
    script.embed_chunks.assert_not_called()
    assert replacement_snapshot(db) == before


@pytest.mark.parametrize("option", ["--channel", "--playlist"])
def test_collection_preview_without_resume_skips_store(existing_videos, caplog, option):
    script, db, _, before = existing_videos
    listing = [{"id": "invented123", "title": "Synthetic", "url": sys.argv[1]}]
    script.list_channel_videos = script.list_playlist_videos = Mock(return_value=listing)
    sys.argv[1:2] = [option, "invented-list", "--dry-run", "--replace"]
    with caplog.at_level(logging.INFO, logger=script.log.name):
        script.main()
    script.VectorStore.assert_not_called()
    assert "Would index 1 chunks" in caplog.text
    assert "Would replace" not in caplog.text
    script.embed_chunks.assert_not_called()
    assert replacement_snapshot(db) == before


@pytest.mark.parametrize("failure", ["rejected", "foreign_id", "foreign_duplicate"])
def test_replacement_cannot_partially_admit_or_mutate_another_source(existing_videos, monkeypatch, failure):
    from brainlayer import vector_store

    _, db, _, before = existing_videos
    source = "youtube:invented123"
    chunks = [
        {"id": f"{source}:0", "source_file": source, "content": "Fresh first section", "source": "youtube"},
        {"id": f"{source}:1", "source_file": source, "content": "Another section", "source": "youtube"},
    ]
    if failure == "rejected":
        monkeypatch.setattr(
            vector_store, "reject_recursive_mcp_output", Mock(side_effect=[None, ValueError("rejected")])
        )
    elif failure == "foreign_id":
        chunks[1]["id"] = "youtube:unrelated99:0"
    else:
        chunks[1]["content"] = "Separate video"
        with vector_store.VectorStore(db, readonly=True) as reader:
            chunks[1]["project"], chunks[1]["content_type"] = reader.conn.execute(
                "SELECT project, content_type FROM chunks WHERE id = 'youtube:unrelated99:0'"
            ).fetchone()
    with vector_store.VectorStore(db) as store, pytest.raises(ValueError, match="rejected|another source"):
        store.upsert_chunks(chunks, [[0.5] * 1024] * 2, replace_source_file=source)
    assert replacement_snapshot(db) == before


# Rotating a cycle with three repeated boundary words preserves every four-word
# shingle while changing the exact text. Confirm the actual lookup below.
NOTE_TEXT = "cobalt lanterns guide winter sailors past quiet harbors cobalt lanterns guide"
NEAR_TEXT = "lanterns guide winter sailors past quiet harbors cobalt lanterns guide winter"
DISTINCT_TEXT = "Freshwater reeds shelter nesting birds"


@pytest.fixture
def near_note(existing_videos):
    from brainlayer.dedupe import find_duplicate
    from brainlayer.vector_store import VectorStore

    script, db, transcript, _ = existing_videos
    scope = {
        "project": "invented-project",
        "content_type": "assistant_text",
        "created_at": "2026-01-14T00:00:00+00:00",
    }
    note = dict(scope, id="note", source_file="invented-note", source="manual", content=NOTE_TEXT)
    with VectorStore(db) as store:
        store.upsert_chunks([note], [[-0.75] * 1024])
        hit, _ = find_duplicate(
            store.conn,
            chunk_id="youtube:invented123:1",
            content=NEAR_TEXT,
            hidden=False,
            exclude_sources=("t3",),
            **scope,
        )
        assert hit is not None and (hit.canonical_chunk_id, hit.mechanism) == ("note", "simhash")
        original = store.conn.execute("SELECT * FROM chunks WHERE id = 'note'").fetchone()
    before = replacement_snapshot(db)
    assert tuple(map(len, before)) == (4, 4, 4)
    script.extract_video_info.return_value.update(
        upload_date="20260114", chapters=[{"start_time": 0, "end_time": 1}, {"start_time": 1, "end_time": 2}]
    )
    script.embed_chunks.side_effect = synthetic_embeddings
    sys.argv.extend(["--project", scope["project"]])
    return script, db, transcript, before, original


def test_ordinary_upsert_merges_near_note(near_note):
    from brainlayer.vector_store import VectorStore

    script, db, _, _, _ = near_note
    script.extract_video_info.return_value["id"] = "freshvideo1"
    script.get_transcript_via_api.return_value = [{"text": NEAR_TEXT, "start": 0, "duration": 1}]
    with VectorStore(db) as store:
        seen = store.conn.execute("SELECT COALESCE(seen_count, 1) FROM chunks WHERE id = 'note'").fetchone()[0]
        assert script.index_single_video(sys.argv[1], store, "invented-project") == 1
        assert store.conn.execute("SELECT seen_count FROM chunks WHERE id = 'note'").fetchone()[0] == seen + 1
        assert not store.conn.execute("SELECT 1 FROM chunks WHERE id = 'youtube:freshvideo1:0'").fetchone()


@pytest.mark.parametrize("diarized", [False, True])
@pytest.mark.parametrize("all_skipped", [False, True])
def test_replace_skips_foreign_near_note(near_note, caplog, diarized, all_skipped):
    from brainlayer.vector_store import VectorStore

    script, db, transcript, before, original = near_note
    texts = [NEAR_TEXT] if all_skipped else [DISTINCT_TEXT, NEAR_TEXT]
    segments = [{"text": text, "start": i, "end": i + 1, "duration": 1} for i, text in enumerate(texts)]
    sys.argv.append("--replace")
    if diarized:
        transcript.write_text(json.dumps(segments))
        sys.argv.extend(["--diarized-transcript", str(transcript)])
    else:
        script.get_transcript_via_api.return_value = segments
    with caplog.at_level(logging.INFO, logger=script.log.name):
        script.main()
    after = replacement_snapshot(db)
    with VectorStore(db, readonly=True) as reader:
        assert reader.conn.execute("SELECT * FROM chunks WHERE id = 'note'").fetchone() == original
    if all_skipped:
        assert after == before
        assert "kept existing" in caplog.text.lower()
    else:
        assert tuple(map(len, after)) == (3, 3, 3)
        for old, new in zip(before, after, strict=True):
            assert set(new) == {"note", "youtube:unrelated99:0", "youtube:invented123:0"}
            for key in ("note", "youtube:unrelated99:0"):
                assert new[key] == old[key]
            assert new["youtube:invented123:0"] != old["youtube:invented123:0"]
        assert after[0]["youtube:invented123:0"] == DISTINCT_TEXT.encode()
    assert f"accepted={int(not all_skipped)}" in caplog.text
    assert "skipped_duplicates=1" in caplog.text
    assert "lanterns" not in caplog.text


@pytest.mark.parametrize("different_project", [False, True])
def test_replace_foreign_alias_still_aborts_after_near_match(near_note, different_project):
    from brainlayer.dedupe import write_alias
    from brainlayer.vector_store import VectorStore

    script, db, _, before, original = near_note
    with VectorStore(db) as store:
        write_alias(store.conn, old_chunk_id="youtube:invented123:1", canonical_chunk_id="note")
    if different_project:
        # A new project bypasses text dedupe but must not shadow an existing alias.
        sys.argv[-1] = "different-project"
    script.get_transcript_via_api.return_value = [
        {"text": NEAR_TEXT, "start": 0, "duration": 1},
        {"text": DISTINCT_TEXT, "start": 1, "duration": 1},
    ]
    sys.argv.append("--replace")
    with pytest.raises(ValueError, match="another source"):
        script.main()
    assert replacement_snapshot(db) == before
    with VectorStore(db, readonly=True) as reader:
        assert reader.get_chunk("youtube:invented123:1")["id"] == "note"
        assert reader.conn.execute("SELECT * FROM chunks WHERE id = 'note'").fetchone() == original
