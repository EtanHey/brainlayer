import asyncio
import json
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest
from mcp.types import CallToolResult, TextContent

from brainlayer.brainbar_hybrid_helper import HybridSearchHelper, TieredEmbedder


@pytest.fixture(autouse=True)
def _clear_rerank_switch(monkeypatch):
    monkeypatch.delenv("BRAINLAYER_RERANK", raising=False)


def test_warm_preloads_embedding_without_running_hybrid_search(monkeypatch, tmp_path):
    calls = []

    class FakeModel:
        loaded = False

        def embed_query(self, text):
            calls.append(("embed_query", text))
            return [0.1, 0.2, 0.3]

    class FakeStore:
        def hybrid_search(self, **kwargs):
            calls.append(("hybrid_search", kwargs))
            raise AssertionError("warmup must not run a full hybrid search")

    monkeypatch.setattr("brainlayer.mcp._shared._get_search_vector_store", lambda: FakeStore())

    helper = HybridSearchHelper(
        socket_path=tmp_path / "helper.sock",
        db_path=tmp_path / "test.db",
        embedder_factory=lambda idle_s: TieredEmbedder(idle_s, active=FakeModel(), idle=FakeModel()),
    )
    helper.warm()

    assert calls == [("embed_query", "brainbar hybrid helper warmup")]


def test_status_reports_helper_readiness(tmp_path):
    helper = HybridSearchHelper(socket_path=tmp_path / "helper.sock", db_path=tmp_path / "brain.db")

    assert helper._handle_request({"method": "status"}) == {"ok": True, "ready": False, "rerank": {"state": "absent"}}

    helper._ready = True

    assert helper._handle_request({"method": "status"}) == {"ok": True, "ready": True, "rerank": {"state": "absent"}}


def test_helper_does_not_bind_socket_until_warm_finishes(tmp_path):
    socket_path = Path(tempfile.gettempdir()) / f"bl-hh-{uuid.uuid4().hex[:8]}.sock"
    try:
        socket_path.unlink()
    except FileNotFoundError:
        pass
    helper = HybridSearchHelper(socket_path=socket_path, db_path=tmp_path / "brain.db")
    warm_started = threading.Event()
    allow_warm_to_finish = threading.Event()

    def slow_warm():
        warm_started.set()
        assert not socket_path.exists()
        allow_warm_to_finish.wait(timeout=2)
        helper.stop()

    helper.warm = slow_warm  # type: ignore[method-assign]
    thread = threading.Thread(target=helper.serve_forever)
    thread.start()
    try:
        assert warm_started.wait(timeout=1)
        time.sleep(0.05)
        assert not socket_path.exists()
    finally:
        allow_warm_to_finish.set()
        thread.join(timeout=2)
        helper.stop()
        try:
            socket_path.unlink()
        except FileNotFoundError:
            pass


def test_warm_does_not_sleep_for_hybrid_search_retries(monkeypatch, tmp_path):
    calls = []

    class FakeModel:
        loaded = False

        def embed_query(self, text):
            calls.append(("embed_query", text))
            return [0.1, 0.2, 0.3]

    class FakeStore:
        def hybrid_search(self, **kwargs):
            calls.append(kwargs)
            raise AssertionError("warmup must not retry a full hybrid search")

    monkeypatch.setattr("brainlayer.mcp._shared._get_search_vector_store", lambda: FakeStore())

    helper = HybridSearchHelper(
        socket_path=tmp_path / "helper.sock",
        db_path=tmp_path / "test.db",
        embedder_factory=lambda idle_s: TieredEmbedder(idle_s, active=FakeModel(), idle=FakeModel()),
    )
    helper.warm()

    assert calls == [("embed_query", "brainbar hybrid helper warmup")]


def test_helper_routes_brain_search_to_python_mcp_with_source_all_default(monkeypatch, tmp_path):
    calls = []

    async def fake_brain_search(**kwargs):
        calls.append(kwargs)
        return (
            [TextContent(type="text", text="hybrid result manual-a0b8a")],
            {"query": kwargs["query"], "results": [{"chunk_id": "manual-a0b8a"}]},
        )

    monkeypatch.setattr("brainlayer.mcp.search_handler._brain_search", fake_brain_search)

    helper = HybridSearchHelper(socket_path=tmp_path / "helper.sock", db_path=tmp_path / "test.db")
    response = helper._handle_request(
        {
            "method": "brain_search",
            "arguments": {
                "query": "techgym speakers workshop",
                "num_results": 3,
                "project": "brainlayer",
                "tag": "speakers-workshop",
                "importance_min": 8,
                "detail": "compact",
            },
        }
    )

    assert response["metadata"].pop("ms")["t"] >= 0
    assert response == {
        "ok": True,
        "text": "hybrid result manual-a0b8a",
        "metadata": {
            "structuredContent": {
                "query": "techgym speakers workshop",
                "results": [{"chunk_id": "manual-a0b8a"}],
            },
            "limits": ["speakers-workshop", None, None, None, 8],
        },
    }
    assert calls == [
        {
            "query": "techgym speakers workshop",
            "project": "brainlayer",
            "source": "all",
            "tag": "speakers-workshop",
            "importance_min": 8,
            "agent_id": None,
            "num_results": 3,
            "max_results": 10,
            "detail": "compact",
            "allow_helper_route": False,
            "brainbar_helper_fast_profile": True,
        }
    ]


def test_helper_preserves_agent_id_for_brain_search(monkeypatch, tmp_path):
    calls = []

    async def fake_brain_search(**kwargs):
        calls.append(kwargs)
        return (
            [TextContent(type="text", text="hybrid result")],
            {"query": kwargs["query"], "results": []},
        )

    monkeypatch.setattr("brainlayer.mcp.search_handler._brain_search", fake_brain_search)

    helper = HybridSearchHelper(socket_path=tmp_path / "helper.sock", db_path=tmp_path / "test.db")
    response = helper._handle_request(
        {
            "method": "brain_search",
            "arguments": {
                "query": "agent scoped query",
                "agent_id": "codex-test-agent",
            },
        }
    )

    assert response["ok"] is True
    assert len(calls) == 1
    assert calls[0]["agent_id"] == "codex-test-agent"


def test_helper_preserves_brain_search_mcp_error(monkeypatch, tmp_path):
    async def fake_brain_search(**_kwargs):
        return CallToolResult(content=[TextContent(type="text", text="Invalid detail='verbose'")], is_error=True)

    monkeypatch.setattr("brainlayer.mcp.search_handler._brain_search", fake_brain_search)

    helper = HybridSearchHelper(socket_path=tmp_path / "helper.sock", db_path=tmp_path / "test.db")
    response = helper._handle_request({"method": "brain_search", "arguments": {"query": "x"}})

    assert response["metadata"].pop("ms")["t"] >= 0
    assert response == {
        "ok": True,
        "text": "Invalid detail='verbose'",
        "metadata": {},
        "isError": True,
    }


@pytest.mark.parametrize("via_helper", [True, False])
@pytest.mark.parametrize("failing", ["first", "second", "both", "neither"])
@pytest.mark.parametrize(
    "query, first, second",
    [
        ("harbour.py", "_file_timeline", "_recall"),
        ("broke harbour.py", "_regression", "_recall"),
        ("what am I working on", "_current_context", "_think"),
    ],
)
def test_one_failed_lookup_leaves_the_other_ones_answer(
    query, first, second, failing, via_helper, monkeypatch, tmp_path
):
    from brainlayer.mcp import _shared, search_handler

    asked = []

    def lookup(name, position):
        async def answer(**_):
            asked.append(name)
            if failing in (position, "both"):
                return _shared._error_result(f"{name} error: disk is full")
            content = [_shared._text_content(f"{position} answer")]
            return content if name in ("_file_timeline", "_regression") else (content, {"results": []})

        return answer

    monkeypatch.setattr(search_handler, first, lookup(first, "first"))
    monkeypatch.setattr(search_handler, second, lookup(second, "second"))
    if via_helper:
        helper = HybridSearchHelper(socket_path=tmp_path / "helper.sock", db_path=tmp_path / "test.db")
        response = helper._handle_request({"method": "brain_search", "arguments": {"query": query}})
        assert response["ok"] is True
        error = response.get("isError", False)
        text = response["text"]
    else:
        result = asyncio.run(search_handler._brain_search(query=query, allow_helper_route=False))
        error = isinstance(result, CallToolResult) and result.is_error
        text = "\n".join(block.text for block in (result.content if error else result))

    assert asked == [first, second]
    assert error == (failing == "both")
    if failing == "both":
        assert text == f"{first} error: disk is full"
    elif failing == "neither":
        assert text == "first answer\nsecond answer"
    else:
        answer, notice = text.split("\n")
        assert answer == ("second answer" if failing == "first" else "first answer")
        assert "try again" in notice.lower()
        assert "disk" not in notice and "_" not in notice and "harbour" not in notice


def test_content_text_extracts_single_dict_text():
    assert HybridSearchHelper._content_text({"type": "text", "text": "dict text"}) == "dict text"


def test_read_line_rejects_oversized_chunk_before_newline():
    class FakeSocket:
        def __init__(self):
            self.chunks = [b"x" * 1_000_001 + b"\n"]

        def recv(self, _size):
            return self.chunks.pop(0) if self.chunks else b""

    with pytest.raises(ValueError, match="request exceeds 1MB"):
        HybridSearchHelper._read_line(FakeSocket())


def test_handle_connection_ignores_client_disconnect_on_response(monkeypatch, tmp_path):
    helper = HybridSearchHelper(socket_path=tmp_path / "helper.sock", db_path=tmp_path / "test.db")
    monkeypatch.setattr(helper, "_read_line", lambda _conn: b'{"method":"brain_search","arguments":{"query":"x"}}')
    monkeypatch.setattr(helper, "_handle_request", lambda _request: {"ok": True, "text": "result", "metadata": {}})

    class ClosedSocket:
        def sendall(self, _payload):
            raise BrokenPipeError("client disconnected")

    helper._handle_connection(ClosedSocket())


_SYNTHETIC_PAYLOAD = "zqx-synthetic-query-4471 sk-ant-api03-SYNTHETICTOKEN0000000000000000000000000000"


def test_handle_connection_returns_error_class_never_exception_text(monkeypatch, tmp_path):
    """PR #993 B3: the Swift client logs this field, so it must carry a fixed class only."""
    helper = HybridSearchHelper(socket_path=tmp_path / "helper.sock", db_path=tmp_path / "test.db")
    monkeypatch.setattr(helper, "_read_line", lambda _conn: b'{"method":"brain_search","arguments":{"query":"x"}}')

    def failing_request(_request):
        raise ValueError(f"could not search for {_SYNTHETIC_PAYLOAD}")

    monkeypatch.setattr(helper, "_handle_request", failing_request)

    sent: list[bytes] = []

    class RecordingSocket:
        def sendall(self, payload):
            sent.append(payload)

    helper._handle_connection(RecordingSocket())

    assert len(sent) == 1
    raw = sent[0].decode("utf-8")
    assert "zqx-synthetic-query-4471" not in raw
    assert "SYNTHETICTOKEN" not in raw
    assert json.loads(raw) == {"ok": False, "error": "ValueError"}


def test_handle_connection_error_class_for_undecodable_request(monkeypatch, tmp_path):
    helper = HybridSearchHelper(socket_path=tmp_path / "helper.sock", db_path=tmp_path / "test.db")
    monkeypatch.setattr(helper, "_read_line", lambda _conn: f"not json {_SYNTHETIC_PAYLOAD}".encode())

    sent: list[bytes] = []

    class RecordingSocket:
        def sendall(self, payload):
            sent.append(payload)

    helper._handle_connection(RecordingSocket())

    response = json.loads(sent[0].decode("utf-8"))
    assert response == {"ok": False, "error": "JSONDecodeError"}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("q-0123456789ab", "q-0123456789ab"),
        ("q-0123456789AB", "q-0123456789AB"),
        (_SYNTHETIC_PAYLOAD, None),
        ("q-0123456789ab-and-more", None),
        (12345, None),
        (None, None),
    ],
)
def test_profile_query_id_accepts_only_the_generated_shape(raw, expected):
    """PR #993 B1: a client-chosen _profile_query_id must not reach the profiling sink."""
    assert HybridSearchHelper._accepted_profile_query_id(raw) == expected


def test_python_mcp_brain_search_never_forwards_a_client_profile_query_id(monkeypatch):
    """PR #993 round 2 B1 guard: the Python MCP boundary builds its _brain_recall call from
    named fields only, so a client `_profile_query_id` never becomes a profile id there.
    The helper's only other caller is BrainBar's router, which now always generates the id."""
    import asyncio

    import brainlayer.mcp as mcp_module
    from brainlayer.mcp.palette import ToolPalette

    monkeypatch.setattr(mcp_module, "_tool_palette", ToolPalette("full"))
    monkeypatch.setenv("BRAINLAYER_SEARCH_PROFILE", "1")
    client_value = "q-c0ffee00c0de"
    received: list[dict] = []

    async def fake_brain_recall(**kwargs):
        received.append(kwargs)
        return []

    monkeypatch.setattr(mcp_module, "_brain_recall", fake_brain_recall)
    asyncio.run(mcp_module.call_tool("brain_search", {"query": client_value, "_profile_query_id": client_value}))

    assert len(received) == 1
    kwargs = received[0]
    assert "profile_query_id" not in kwargs
    assert "_profile_query_id" not in kwargs
    assert [key for key, value in kwargs.items() if value == client_value] == ["query"]


def test_concurrent_request_timings_are_private(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from brainlayer import search_profile

    barrier = Barrier(2)
    monkeypatch.delenv("BRAINLAYER_SEARCH_PROFILE", raising=False)

    async def fake_search(**kwargs):
        search_profile.emit("search.helper", "embed", dur_ms=float(kwargs["query"]))
        barrier.wait(timeout=3)
        return [], {"results": []}

    monkeypatch.setattr("brainlayer.mcp.search_handler._brain_search", fake_search)

    def run(value):
        helper = HybridSearchHelper(socket_path=tmp_path / "unused.sock", db_path=tmp_path / "unused.db")
        return helper._handle_request({"method": "brain_search", "arguments": {"query": str(value)}})

    with ThreadPoolExecutor(2) as pool:
        answers = list(pool.map(run, [12, 34]))
    assert [a["metadata"]["ms"]["e"] for a in answers] == [12, 34]
