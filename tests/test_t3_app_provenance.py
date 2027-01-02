import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

import brainlayer.watcher_bridge as watcher_bridge
from brainlayer.agent_provenance import classify_provenance
from brainlayer.alarm import BrainLayerAlarm
from brainlayer.watcher import JSONLWatcher, WatchRoot
from brainlayer.watcher_bridge import create_flush_callback


def _state_db(tmp_path: Path, runtime_rows: list[tuple[str, str, str]]) -> Path:
    path = tmp_path / "state.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE provider_session_runtime (
                thread_id TEXT PRIMARY KEY,
                provider_name TEXT NOT NULL,
                resume_cursor_json TEXT NOT NULL,
                runtime_payload_json TEXT
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO provider_session_runtime
                (thread_id, provider_name, resume_cursor_json, runtime_payload_json)
            VALUES (?, ?, ?, ?)
            """,
            [
                (thread_id, provider_name, resume_cursor_json, "{}")
                for thread_id, provider_name, resume_cursor_json in runtime_rows
            ],
        )
    return path


def _codex_source(tmp_path: Path, session_id: str) -> Path:
    return tmp_path / "home" / ".codex" / "sessions" / "2026" / "08" / f"rollout-2026-08-01-{session_id}.jsonl"


def test_plain_codex_working_on_t3layer_is_not_tagged_as_t3_app(tmp_path: Path) -> None:
    state_db = _state_db(
        tmp_path,
        [("another-t3-thread", "codex", json.dumps({"threadId": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"}))],
    )

    decision = classify_provenance(
        str(_codex_source(tmp_path, "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")),
        t3_state_db=state_db,
    )

    assert (decision.provenance_tag, decision.search_policy) == ("codex-session", "KEEP")


def test_t3_app_initiated_codex_session_is_tagged_distinctly(tmp_path: Path) -> None:
    session_id = "019fb03f-0650-7f53-850b-921246951edc"
    state_db = _state_db(
        tmp_path,
        [("5ca576df-592c-406f-a8f1-7db9c56d36c9", "codex", json.dumps({"threadId": session_id}))],
    )

    decision = classify_provenance(str(_codex_source(tmp_path, session_id)), t3_state_db=state_db)

    assert (decision.provenance_tag, decision.search_policy) == ("t3-app-session", "KEEP")
    assert decision.source_class == "cli-agent"


def test_t3_app_linkage_outranks_recon_content_signature(tmp_path: Path) -> None:
    session_id = "019fb03f-0650-7f53-850b-921246951edc"
    state_db = _state_db(
        tmp_path,
        [("5ca576df-592c-406f-a8f1-7db9c56d36c9", "codex", json.dumps({"threadId": session_id}))],
    )

    decision = classify_provenance(
        str(_codex_source(tmp_path, session_id)),
        content="Task for brain-worker: mine the transcript.",
        t3_state_db=state_db,
    )

    assert decision.provenance_tag == "t3-app-session"


def test_new_t3_app_codex_ingestion_gets_distinct_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session_id = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    state_db = _state_db(
        tmp_path,
        [("5ca576df-592c-406f-a8f1-7db9c56d36c9", "codex", json.dumps({"threadId": session_id}))],
    )
    monkeypatch.setenv("BRAINLAYER_T3_STATE_DB", str(state_db))
    source_file = _codex_source(tmp_path, session_id)
    flush = create_flush_callback(db_path=tmp_path / "brainlayer.db", arbitrated=False)

    result = flush(
        [
            {
                "type": "user",
                "message": {
                    "content": [{"type": "text", "text": "T3 app sessions must retain their explicit origin."}]
                },
                "timestamp": "2026-08-01T12:00:00Z",
                "_source_file": str(source_file),
                "_line_end_offset": 100,
            }
        ]
    )

    assert result.inserted == 1
    with sqlite3.connect(tmp_path / "brainlayer.db") as conn:
        assert conn.execute("SELECT provenance_class, source_class FROM chunks").fetchone() == (
            "t3-app-session",
            "cli-agent",
        )


def test_watcher_loads_t3_session_ids_once_per_flush(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session_id = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    state_db = _state_db(
        tmp_path,
        [("5ca576df-592c-406f-a8f1-7db9c56d36c9", "codex", json.dumps({"threadId": session_id}))],
    )
    calls: list[Path] = []

    def load_once(path: Path) -> set[str]:
        calls.append(path)
        return {session_id}

    monkeypatch.setenv("BRAINLAYER_T3_STATE_DB", str(state_db))
    monkeypatch.setattr(watcher_bridge, "t3_app_codex_session_ids", load_once)
    source_file = _codex_source(tmp_path, session_id)
    flush = create_flush_callback(db_path=tmp_path / "brainlayer.db", arbitrated=False)

    result = flush(
        [
            {
                "type": "user",
                "message": {"content": [{"type": "text", "text": "First T3 watcher message."}]},
                "timestamp": "2026-08-01T12:00:00Z",
                "_source_file": str(source_file),
                "_line_end_offset": 100,
            },
            {
                "type": "user",
                "message": {"content": [{"type": "text", "text": "Second T3 watcher message."}]},
                "timestamp": "2026-08-01T12:00:01Z",
                "_source_file": str(source_file),
                "_line_end_offset": 200,
            },
        ]
    )

    assert result.inserted == 2
    assert calls == [state_db]


def test_partially_installed_t3_does_not_stop_plain_claude_ingestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_db = tmp_path / "state.sqlite"
    with sqlite3.connect(state_db) as conn:
        conn.execute("CREATE TABLE unrelated_bootstrap_state (id INTEGER PRIMARY KEY)")

    monkeypatch.setenv("BRAINLAYER_T3_STATE_DB", str(state_db))
    source_file = (
        tmp_path / "home" / ".claude" / "projects" / "-Users-etanheyman-Gits-brainlayer" / "plain-session.jsonl"
    )
    flush = create_flush_callback(db_path=tmp_path / "brainlayer.db", arbitrated=False)

    result = flush(
        [
            {
                "type": "user",
                "message": {"content": [{"type": "text", "text": "Keep ordinary Claude ingestion available."}]},
                "timestamp": "2026-08-01T12:00:00Z",
                "_source_file": str(source_file),
                "_line_end_offset": 100,
            }
        ]
    )

    assert result.inserted == 1
    with sqlite3.connect(tmp_path / "brainlayer.db") as conn:
        assert conn.execute("SELECT provenance_class FROM chunks").fetchone()[0] == "direct-session"


def test_t3_linkage_alarm_defers_recon_codex_but_confirms_plain_claude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    state_db = tmp_path / "state.sqlite"
    queue_dir = tmp_path / "queue"
    with closing(sqlite3.connect(state_db)) as conn:
        conn.execute("CREATE TABLE unrelated_bootstrap_state (id INTEGER PRIMARY KEY)")
        conn.commit()

    monkeypatch.setenv("BRAINLAYER_T3_STATE_DB", str(state_db))
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))
    codex_source = _codex_source(tmp_path, session_id)
    claude_source = (
        tmp_path / "home" / ".claude" / "projects" / "-Users-etanheyman-Gits-brainlayer" / "plain-session.jsonl"
    )
    codex_entry = {
        "type": "user",
        "message": {"content": [{"type": "text", "text": "Task for brain-worker: mine the transcript."}]},
        "timestamp": "2026-08-01T12:00:01Z",
        "_source_file": str(codex_source),
        "_line_end_offset": 555,
    }
    flush = create_flush_callback(arbitrated=True)

    def queued_events() -> list[dict[str, object]]:
        return [
            json.loads(line)
            for queue_file in queue_dir.glob("*.jsonl")
            for line in queue_file.read_text(encoding="utf-8").splitlines()
        ]

    degraded_result = flush(
        [
            {
                "type": "user",
                "message": {"content": [{"type": "text", "text": "Keep ordinary Claude ingestion available."}]},
                "timestamp": "2026-08-01T12:00:00Z",
                "_source_file": str(claude_source),
                "_line_end_offset": 100,
            },
            codex_entry,
        ]
    )

    assert degraded_result.inserted == 1
    assert dict(degraded_result) == {str(claude_source): 100}
    assert [(event["source_file"], event["provenance_class"]) for event in queued_events()] == [
        (str(claude_source), "direct-session")
    ]

    with closing(sqlite3.connect(state_db)) as conn:
        conn.execute(
            """
            CREATE TABLE provider_session_runtime (
                thread_id TEXT PRIMARY KEY,
                provider_name TEXT NOT NULL,
                resume_cursor_json TEXT NOT NULL,
                runtime_payload_json TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO provider_session_runtime
                (thread_id, provider_name, resume_cursor_json, runtime_payload_json)
            VALUES (?, ?, ?, ?)
            """,
            ("t3-thread", "codex", json.dumps({"threadId": session_id}), "{}"),
        )
        conn.commit()

    recovered_result = flush([codex_entry])

    assert recovered_result.inserted == 1
    assert dict(recovered_result) == {str(codex_source): 555}
    assert {event["source_file"]: event["provenance_class"] for event in queued_events()} == {
        str(claude_source): "direct-session",
        str(codex_source): "t3-app-session",
    }


def test_watcher_retries_deferred_t3_codex_without_advancing_across_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    state_db = tmp_path / "state.sqlite"
    queue_dir = tmp_path / "queue"
    registry_path = tmp_path / "offsets.json"
    with closing(sqlite3.connect(state_db)) as conn:
        conn.execute("CREATE TABLE unrelated_bootstrap_state (id INTEGER PRIMARY KEY)")
        conn.commit()

    monkeypatch.setenv("BRAINLAYER_T3_STATE_DB", str(state_db))
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))

    codex_source = _codex_source(tmp_path, session_id)
    codex_source.parent.mkdir(parents=True)

    def sized_codex_record(text: str, byte_length: int) -> bytes:
        entry = {
            "role": "user",
            "content": text,
            "timestamp": "2026-08-01T12:00:01Z",
        }
        encoded = (json.dumps(entry) + "\n").encode()
        padding = byte_length - len(encoded)
        assert padding >= 0
        entry["content"] += "x" * padding
        encoded = (json.dumps(entry) + "\n").encode()
        assert len(encoded) == byte_length
        return encoded

    first_codex_record = sized_codex_record("Task for brain-worker: mine the transcript. ", 555)
    later_codex_record = sized_codex_record("Later T3 record must wait behind the deferred gap. ", 192)
    codex_source.write_bytes(first_codex_record)

    claude_source = (
        tmp_path / "home" / ".claude" / "projects" / "-Users-etanheyman-Gits-brainlayer" / "plain-session.jsonl"
    )
    claude_source.parent.mkdir(parents=True)
    claude_record = (
        json.dumps(
            {
                "type": "user",
                "message": {"content": [{"type": "text", "text": "Keep ordinary Claude ingestion available."}]},
                "timestamp": "2026-08-01T12:00:00Z",
            }
        )
        + "\n"
    ).encode()
    claude_source.write_bytes(claude_record)

    watcher = JSONLWatcher(
        watch_roots=[
            WatchRoot("claude", claude_source.parents[1]),
            WatchRoot("codex", codex_source.parents[3]),
        ],
        registry_path=registry_path,
        on_flush=create_flush_callback(arbitrated=True),
        batch_size=2,
        flush_interval_ms=0,
    )

    def queued_events() -> list[dict[str, object]]:
        return [
            json.loads(line)
            for queue_file in queue_dir.glob("*.jsonl")
            for line in queue_file.read_text(encoding="utf-8").splitlines()
        ]

    assert watcher.poll_once() == 2
    assert [(event["source_file"], event["provenance_class"]) for event in queued_events()] == [
        (str(claude_source), "direct-session")
    ]
    assert watcher.registry.get(str(claude_source))[0] == len(claude_record)
    assert watcher.registry.get(str(codex_source))[0] == 0
    assert watcher._tailers[str(codex_source)].offset == 555
    assert [entry["_line_end_offset"] for entry in watcher.indexer._deferred] == [555]

    with codex_source.open("ab") as handle:
        handle.write(later_codex_record)

    assert watcher.poll_once() == 0
    assert watcher.registry.get(str(codex_source))[0] == 0
    assert watcher._tailers[str(codex_source)].offset == 555
    assert [entry["_line_end_offset"] for entry in watcher.indexer._deferred] == [555]

    with closing(sqlite3.connect(state_db)) as conn:
        conn.execute(
            """
            CREATE TABLE provider_session_runtime (
                thread_id TEXT PRIMARY KEY,
                provider_name TEXT NOT NULL,
                resume_cursor_json TEXT NOT NULL,
                runtime_payload_json TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO provider_session_runtime
                (thread_id, provider_name, resume_cursor_json, runtime_payload_json)
            VALUES (?, ?, ?, ?)
            """,
            ("t3-thread", "codex", json.dumps({"threadId": session_id}), "{}"),
        )
        conn.commit()

    assert watcher.poll_once() == 0
    assert watcher.registry.get(str(codex_source))[0] == 555
    assert watcher.poll_once() == 1
    codex_events = sorted(
        (event for event in queued_events() if event["source_file"] == str(codex_source)),
        key=lambda event: int(event["source_end_offset"]),
    )
    assert [(event["source_end_offset"], event["provenance_class"]) for event in codex_events] == [
        (555, "t3-app-session"),
        (747, "t3-app-session"),
    ]
    assert watcher.registry.get(str(codex_source))[0] == 747
    assert watcher.indexer._buffer == []


def test_canonical_systems_codex_session_uses_runtime_cursor_linkage(tmp_path: Path) -> None:
    session_id = "019fb03f-0650-7f53-850b-921246951edc"
    state_db = _state_db(
        tmp_path,
        [("5ca576df-592c-406f-a8f1-7db9c56d36c9", "codex", json.dumps({"threadId": session_id}))],
    )

    decision = classify_provenance(str(_codex_source(tmp_path, session_id)), t3_state_db=state_db)

    assert decision.provenance_tag == "t3-app-session"
    assert "runtime cursor" in decision.reason


def test_missing_runtime_schema_raises_loud_alarm(tmp_path: Path) -> None:
    state_db = tmp_path / "state.sqlite"
    with sqlite3.connect(state_db) as conn:
        conn.execute("CREATE TABLE projection_thread_sessions (provider_session_id TEXT)")

    with pytest.raises(BrainLayerAlarm, match="t3_runtime_schema_drift"):
        classify_provenance(
            str(_codex_source(tmp_path, "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")),
            t3_state_db=state_db,
        )


def _v2_state(tmp_path, payloads):
    path = _state_db(tmp_path, [])  # retained legacy tables must not win explicit V2 selection
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE orchestration_v2_projection_provider_threads (provider_thread_id TEXT, provider TEXT, payload_json TEXT, driver TEXT, provider_instance_id TEXT)"
        )
        conn.executemany(
            "INSERT INTO orchestration_v2_projection_provider_threads VALUES (?, ?, ?, ?, ?)",
            [
                (
                    str(i),
                    provider,
                    json.dumps(payload),
                    payload.get("driver", provider) if isinstance(payload, dict) else provider,
                    provider,
                )
                for i, (provider, payload) in enumerate(payloads)
            ],
        )
    return path


def _header(source, identity, **fields):
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps({"type": "session_meta", "payload": {"id": identity, **fields}}) + "\n")


@pytest.mark.parametrize("instance", ["codex", "codex-personal"])
def test_v2_links_parent_and_head_by_header_never_filename(tmp_path, monkeypatch, instance):
    from brainlayer.t3_provenance import t3_app_codex_session_ids

    parent = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    head = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    unrelated = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    state = _v2_state(
        tmp_path,
        [
            (
                instance,
                {
                    "driver": "codex",
                    "providerInstanceId": instance,
                    "nativeThreadRef": {"driver": "codex", "nativeId": parent},
                    "nativeConversationHeadRef": {"driver": "codex", "nativeId": head},
                },
            ),
            ("claude", {"nativeThreadRef": {"driver": "claude", "nativeId": unrelated}}),
        ],
    )
    monkeypatch.setenv("BRAINLAYER_T3_PROJECTION_VERSION", "2")
    assert t3_app_codex_session_ids(state) == {parent, head}
    source = _codex_source(tmp_path, unrelated)
    _header(source, parent, session_id=parent, originator="T3 Code")
    decision = classify_provenance(str(source), t3_state_db=state)
    assert (decision.provenance_tag, decision.source_class) == ("t3-app-session", "cli-agent")
    _header(source, head)
    assert classify_provenance(str(source), t3_state_db=state).source_class == "cli-agent"
    _header(source, unrelated, originator="codex_cli_rs", cwd="/code/t3code")
    assert (
        classify_provenance(str(source), content="T3 Code brain-worker", t3_state_db=state).source_class == "cli-agent"
    )
    _header(source, unrelated, originator="T3 Code")
    with pytest.raises(BrainLayerAlarm, match="t3_runtime_linkage_pending"):
        classify_provenance(str(source), t3_state_db=state)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"nativeThreadRef": []},
        {"nativeThreadRef": {"driver": "claude", "nativeId": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"}},
        {"nativeThreadRef": {"driver": "codex", "nativeId": "bad"}},
        {"nativeConversationHeadRef": {"driver": "codex", "nativeId": 3}},
    ],
)
def test_v2_malformed_linkage_fails_closed(tmp_path, payload):
    from brainlayer.t3_provenance import t3_app_codex_session_ids

    state = _v2_state(tmp_path, [("codex", payload)])
    with pytest.raises(BrainLayerAlarm, match="t3_runtime_linkage_invalid"):
        t3_app_codex_session_ids(state, projection_version=2)


@pytest.mark.parametrize(
    "record",
    [
        {"type": "user"},
        {"type": "session_meta", "payload": {"id": "bad"}},
        {
            "type": "session_meta",
            "payload": {
                "id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
                "session_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
            },
        },
    ],
)
def test_v2_invalid_header_defers_instead_of_filename_guess(tmp_path, record):
    from brainlayer.t3_provenance import codex_header_identity

    source = _codex_source(tmp_path, "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(record) + "\n")
    with pytest.raises(BrainLayerAlarm, match="t3_session_identity_invalid"):
        codex_header_identity(source)
    source.write_bytes(b"x" * (1024 * 1024 + 1))
    with pytest.raises(BrainLayerAlarm, match="t3_session_identity_invalid"):
        codex_header_identity(source)


def test_v2_header_cache_invalidates_rewrite(tmp_path):
    from brainlayer.t3_provenance import codex_header_identity

    source = _codex_source(tmp_path, "cccccccc-cccc-4ccc-8ccc-cccccccccccc")
    cache = {}
    first = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    second = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    _header(source, first)
    assert codex_header_identity(source, cache)[0] == first
    _header(source, second, originator="T3 Code")
    assert codex_header_identity(source, cache) == (second, True)


def test_v2_flush_deferral_recovery_and_queue_class(tmp_path, monkeypatch):
    session = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    source = _codex_source(tmp_path, "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
    _header(source, session, originator="T3 Code")
    state = _state_db(tmp_path, [])
    monkeypatch.setenv("BRAINLAYER_T3_STATE_DB", str(state))
    monkeypatch.setenv("BRAINLAYER_T3_PROJECTION_VERSION", "2")
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    flush = create_flush_callback(arbitrated=True)
    entry = {
        "type": "user",
        "message": {
            "content": [
                {"type": "text", "text": "This settled T3 message must retain its origin and survive recovery."}
            ]
        },
        "timestamp": "2026-10-09T00:00:00Z",
        "_source_file": str(source),
        "_line_end_offset": 300,
    }
    failed = flush([entry])
    assert failed.inserted == 0 and dict(failed) == {}
    assert failed.deferred_entries == [entry]
    with sqlite3.connect(state) as conn:
        conn.execute(
            "CREATE TABLE orchestration_v2_projection_provider_threads (provider_thread_id TEXT, provider TEXT, payload_json TEXT)"
        )
        conn.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads VALUES (?, ?, ?)",
            (
                "t3",
                "codex",
                json.dumps({"driver": "codex", "nativeThreadRef": {"driver": "codex", "nativeId": session}}),
            ),
        )
    recovered = flush([entry])
    assert recovered.inserted == 1 and dict(recovered) == {str(source): 300}
    events = [
        json.loads(line) for path in (tmp_path / "queue").glob("*.jsonl") for line in path.read_text().splitlines()
    ]
    assert [(item["source_class"], item["provenance_class"]) for item in events] == [("cli-agent", "t3-app-session")]
    source.write_text('{"type":"session_meta","payload":{"id":"bad"}}\n')
    retry = flush([{**entry, "_line_end_offset": 400}])
    assert retry.inserted == 0 and dict(retry) == {} and len(retry.deferred_entries) == 1


def test_memory_reader_stays_excluded_before_v2_header_lookup(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_T3_PROJECTION_VERSION", "2")
    source = tmp_path / ".claude/projects/code/subagents/brain-worker/agent.jsonl"
    decision = classify_provenance(str(source), t3_linked_session_ids=set())
    assert (decision.source_class, decision.search_policy) == ("brain-worker", "OUT")


def test_v2_persisted_t3_is_default_visible_and_exactly_readable(tmp_path, monkeypatch):
    from brainlayer.vector_store import VectorStore

    session = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    state = _v2_state(tmp_path, [("codex", {"nativeThreadRef": {"driver": "codex", "nativeId": session}})])
    source = _codex_source(tmp_path, "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
    _header(source, session)
    monkeypatch.setenv("BRAINLAYER_T3_STATE_DB", str(state))
    monkeypatch.setenv("BRAINLAYER_T3_PROJECTION_VERSION", "2")
    destination = tmp_path / "destination.db"
    flush = create_flush_callback(db_path=destination, arbitrated=False)
    result = flush(
        [
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "text",
                            "text": "T3VisibilityNeedle preserves this exact settled personal message.",
                        }
                    ]
                },
                "timestamp": "2026-10-09T00:00:00Z",
                "_source_file": str(source),
                "_line_end_offset": 300,
            }
        ]
    )
    assert result.inserted == 1
    store = VectorStore(destination)
    row = store.conn.execute("SELECT id,source_class,provenance_class FROM chunks").fetchone()
    assert row[1:] == ("cli-agent", "t3-app-session")
    assert store.search(query_text="T3VisibilityNeedle", n_results=20)["ids"][0] == [row[0]]
    assert store.get_context(row[0])["target"]["id"] == row[0]
    assert store.search(query_text="T3VisibilityNeedle", n_results=20, include_hidden_source_classes=True)["ids"][
        0
    ] == [row[0]]
    store.close()


def test_v2_selection_missing_schema_and_invalid_version_alarm(tmp_path):
    from brainlayer.t3_provenance import t3_app_codex_session_ids

    state = _state_db(tmp_path, [])
    with pytest.raises(BrainLayerAlarm, match="t3_runtime_schema_drift"):
        t3_app_codex_session_ids(state, projection_version=2)
    with pytest.raises(BrainLayerAlarm, match="t3_runtime_selection_invalid"):
        t3_app_codex_session_ids(state, projection_version=3)
    with pytest.raises(BrainLayerAlarm, match="t3_runtime_unavailable"):
        t3_app_codex_session_ids(tmp_path / "missing.sqlite", projection_version=2)


def test_default_provider_linkage_prefers_v2_and_unions_legacy(tmp_path, monkeypatch):
    from brainlayer.t3_provenance import t3_app_codex_session_ids

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("BRAINLAYER_T3_PROJECTION_VERSION", raising=False)
    monkeypatch.delenv("BRAINLAYER_T3_STATE_DB", raising=False)
    root = tmp_path / ".t3/userdata"
    root.mkdir(parents=True)
    modern_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    legacy_id = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    modern = _v2_state(
        tmp_path, [("codex", {"driver": "codex", "nativeThreadRef": {"driver": "codex", "nativeId": modern_id}})]
    )
    modern.rename(root / "statev2.sqlite")
    legacy = _state_db(tmp_path, [("legacy-thread", "codex", json.dumps({"threadId": legacy_id}))])
    legacy.rename(root / "state.sqlite")
    assert t3_app_codex_session_ids() == {modern_id, legacy_id}


def test_fork_header_uses_own_id_with_verified_parent_identity(tmp_path):
    from brainlayer.t3_provenance import codex_header_identity

    own = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    parent = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    source = tmp_path / "fork.jsonl"
    source.write_text(
        json.dumps(
            {
                "type": "session_meta",
                "payload": {
                    "id": own,
                    "session_id": parent,
                    "parent_thread_id": parent,
                    "source": {"subagent": {"thread_spawn": {"parent_thread_id": parent}}},
                },
            }
        )
        + "\n"
    )
    assert codex_header_identity(source) == (own, False)


def test_fork_header_rejects_disagreeing_parent(tmp_path):
    from brainlayer.t3_provenance import codex_header_identity

    source = tmp_path / "fork.jsonl"
    _header(
        source,
        "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        session_id="bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
        parent_thread_id="cccccccc-cccc-4ccc-8ccc-cccccccccccc",
    )
    with pytest.raises(BrainLayerAlarm, match="t3_session_identity_invalid"):
        codex_header_identity(source)


def test_explicit_env_v2_source_detects_projection_without_version(tmp_path, monkeypatch):
    from brainlayer.t3_provenance import t3_app_codex_session_ids

    own = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    state = _v2_state(
        tmp_path, [("codex", {"driver": "codex", "nativeThreadRef": {"driver": "codex", "nativeId": own}})]
    )
    monkeypatch.setenv("BRAINLAYER_T3_STATE_DB", str(state))
    monkeypatch.delenv("BRAINLAYER_T3_PROJECTION_VERSION", raising=False)
    assert t3_app_codex_session_ids() == {own}


@pytest.mark.parametrize("matching_parent", [True, False])
def test_nested_subagent_header_carries_root_session_and_immediate_parent(tmp_path, matching_parent):
    from brainlayer.t3_provenance import codex_header_identity

    own = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    parent = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    root = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    source = tmp_path / "nested.jsonl"
    payload = {
        "id": own,
        "session_id": root,
        "parent_thread_id": parent,
        "source": {"subagent": {"thread_spawn": {"parent_thread_id": parent if matching_parent else root, "depth": 2}}},
    }
    source.write_text(json.dumps({"type": "session_meta", "payload": payload}) + "\n")
    if matching_parent:
        assert codex_header_identity(source) == (own, False)
    else:
        with pytest.raises(BrainLayerAlarm, match="t3_session_identity_invalid"):
            codex_header_identity(source)
