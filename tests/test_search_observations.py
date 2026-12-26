import asyncio
import contextvars
import threading
from unittest.mock import Mock

import pytest

from brainlayer import search_profile
from brainlayer.brainbar_hybrid_helper import HybridSearchHelper, MpsPresencePolicy, TieredEmbedder
from brainlayer.mcp import search_handler
from tests.test_embed_service import FakeModel
from tests.test_search_profile import FakeSearchStore


@pytest.mark.parametrize("outcome", ["timeout", "cancel", "error"])
def test_rejected_encode_cannot_publish_observations(monkeypatch, outcome):
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    request = contextvars.ContextVar("request")
    seen = []

    class Encoder(FakeModel):
        resolved_device = "cpu"

        def embed_query(self, query):
            seen.append(request.get(None))
            started.set()
            try:
                if outcome == "error":
                    raise RuntimeError("fixture")
                assert release.wait(5)
                return super().embed_query(query)
            finally:
                finished.set()

    tiers = TieredEmbedder(300, FakeModel(), Encoder(), presence=MpsPresencePolicy("auto", 600, lambda: 601))
    monkeypatch.setattr(search_handler, "_get_vector_store", FakeSearchStore)
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: tiers)
    monkeypatch.setattr(search_handler, "_embed_timeout_ms", lambda: 1 if outcome == "timeout" else 5000)

    async def run():
        request.set("fixture")
        loop = asyncio.get_running_loop()
        submit = loop.run_in_executor

        def submit_started(*args):
            # Start the real worker before the timeout is armed. It cannot
            # return a vector until the caller has finished handling the stop.
            future = submit(*args)
            assert started.wait(5)
            if outcome == "cancel":
                loop.call_soon(asyncio.current_task().cancel)
            return future

        monkeypatch.setattr(loop, "run_in_executor", submit_started)
        try:
            if outcome == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await search_handler._search(query="fixture")
            else:
                _, data = await search_handler._search(query="fixture")
                assert data["search_mode"] == "fts_fallback"
                assert data["fallback_reason"] == (
                    "embed_timeout" if outcome == "timeout" else "embed_error:RuntimeError"
                )
                assert "e" in stages
            if outcome != "error":
                assert search_handler._EMBED_IN_FLIGHT.locked()
            return stages.copy()
        finally:
            release.set()

    with search_profile.collect() as stages:
        search_profile.observation("presence", "present")
        at_stop = asyncio.run(run())  # Drains the executor before we inspect the final profile.
    assert seen == ["fixture"] and finished.is_set()
    assert not search_handler._EMBED_IN_FLIGHT.locked()
    assert stages == at_stop
    assert stages["presence"] == "present" and "device" not in stages


@pytest.mark.asyncio
@pytest.mark.parametrize("reading,device", [(601, "cpu"), (1, "mps"), (None, None)])
async def test_accepted_encode_merges_observations(monkeypatch, reading, device):
    active, idle = FakeModel(), FakeModel()
    active._load_model()
    active.resolved_device, idle.resolved_device = "mps", device
    tiers = TieredEmbedder(300, active, idle, presence=MpsPresencePolicy("auto", 600, lambda: reading))
    monkeypatch.setattr(search_handler, "_get_vector_store", FakeSearchStore)
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: tiers)
    with search_profile.collect() as stages:
        search_profile.observation("presence", "away")
        search_profile.observation("device", "cpu")
        search_profile.observation("retry", 1)
        _, data = await search_handler._search(query="fixture")
    assert data["search_mode"] == "hybrid" and stages["retry"] == 1 and "e" in stages
    assert (stages["presence"], stages["device"]) == (("away", "cpu") if reading == 601 else (None, None))


@pytest.mark.parametrize("entity", [False, True])
def test_helper_reports_the_model_that_served_this_request(monkeypatch, tmp_path, entity):
    store = FakeSearchStore()
    ranked = Mock(wraps=store.hybrid_search)
    monkeypatch.setattr(store, "hybrid_search", ranked)
    readings = iter([1, 2, 601, None])
    policy = MpsPresencePolicy("auto", 600, lambda: next(readings))
    active, idle = FakeModel(), FakeModel()
    active.resolved_device, idle.resolved_device = "mps", "cpu"
    tiers = TieredEmbedder(300, active, idle, presence=policy)
    helper = HybridSearchHelper(socket_path=tmp_path / "unused", db_path=tmp_path / "unused.db")
    helper._embedder = tiers
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: tiers)
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    entities = [{"id": "e1", "name": "fixture"}] if entity else []
    monkeypatch.setattr(search_handler, "_detect_entities", lambda *_: entities)
    monkeypatch.setattr(search_handler, "_kg_facts_sql", lambda *a, **kw: [{"source": "fixture"}])
    monkeypatch.setattr(search_handler, "_expanded_fts_query", lambda *_a, **_kw: None)

    def call():
        ranked.reset_mock()
        prior_encodes = len(active.calls) + len(idle.calls)
        reply = helper._handle_request({"method": "brain_search", "arguments": {"query": "fixture"}})
        assert len(active.calls) + len(idle.calls) == prior_encodes + 1
        ranked.assert_called_once()
        assert ranked.call_args.kwargs["entity_id"] is None
        data = reply["metadata"]["structuredContent"]
        assert data["total"] == 1
        assert data.get("entity") == ("fixture" if entity else None)
        ms = reply["metadata"]["ms"]
        assert ms.keys() >= {"e", "g", "p"}
        return ms.get("device"), ms.get("presence")

    # A present user can still get CPU on the first call. Residency alone
    # also misattributes a query just before the MPS copy is released.
    assert call() == ("cpu", "present")
    active._load_model()
    assert call() == ("mps", "present")
    assert call() == ("cpu", "away")
    idle.resolved_device = "unrecognized"
    assert call() == (None, None)
    assert active.loaded


def test_no_device_from_policy_or_a_failed_encode():
    class Broken(FakeModel):
        resolved_device = "cpu"

        def embed_query(self, query):
            raise RuntimeError

    tiers = TieredEmbedder(300, FakeModel(), Broken(), presence=MpsPresencePolicy("never", 600, lambda: 0))
    with search_profile.collect() as stages, pytest.raises(RuntimeError):
        tiers.embed_query("fixture")
    assert "device" not in stages and "presence" not in stages


@pytest.mark.parametrize("filtered", [True, False])
def test_observe_binary_retry_only_when_executed(filtered):
    from tests.test_brainbar_helper_fast_profile import RecordingBinaryStore

    store = RecordingBinaryStore()
    store._has_source_class = filtered
    with search_profile.collect() as stages:
        store._binary_search(query_embedding=[0.1, 0.2], n_results=50, brainbar_helper_fast_profile=True)
    assert stages["retry"] == int(filtered)
    assert len(store.cursor.calls) == 1 + int(filtered)


def test_interrupted_fts_is_visible_even_with_semantic_hits():
    from tests.test_brainbar_helper_fast_profile import RecordingCursor, RecordingHybridStore

    store = RecordingHybridStore(RecordingCursor(interrupt_fts=True))
    with search_profile.collect() as stages:
        result = store.hybrid_search(
            query_embedding=[0.1, 0.2], query_text="timebox fixture", n_results=5, brainbar_helper_fast_profile=True
        )
    assert result["ids"][0]
    assert stages["ftsInterrupted"] == 1


@pytest.mark.parametrize("passes", [(True, False), (False, True), (False, False)])
def test_retry_covers_all_binary_passes_in_one_request(passes):
    from tests.test_brainbar_helper_fast_profile import RecordingBinaryStore

    store = RecordingBinaryStore()
    with search_profile.collect() as stages:
        assert "retry" not in stages
        for elapsed, filtered in enumerate(passes, start=1):
            store._has_source_class = filtered
            store._binary_search(query_embedding=[0.1, 0.2], n_results=50, brainbar_helper_fast_profile=True)
            search_profile.emit("fixture", "binary_knn", dur_ms=elapsed)
        assert len(store.cursor.calls) == len(passes) + sum(passes)
        assert stages["k"] == 3
        assert stages["retry"] == int(any(passes))

    with search_profile.collect() as fresh:
        assert "retry" not in fresh
        store._has_source_class = False
        store._binary_search(query_embedding=[0.1, 0.2], n_results=50, brainbar_helper_fast_profile=True)
        assert fresh == {"retry": 0}


@pytest.mark.parametrize("readings", [(1, 601), (None, 601), (601, None)])
def test_multiple_encodes_cannot_hide_unknown_or_changed_presence(readings):
    samples = iter(readings)
    policy = MpsPresencePolicy("auto", 600, lambda: next(samples))
    active, idle = FakeModel(), FakeModel()
    active.resolved_device, idle.resolved_device = "mps", "cpu"
    active._load_model()
    tiers = TieredEmbedder(300, active, idle, presence=policy)
    with search_profile.collect() as stages:
        tiers.embed_query("first")
        tiers.embed_query("second")
    assert stages.get("presence") is None
    assert stages.get("device") == (None if readings[0] == 1 else "cpu")


def test_file_route_records_embedding_and_counts_only_related_results(monkeypatch, tmp_path):
    from scripts.search_latency_bench import answer_count

    class FileStore(FakeSearchStore):
        def get_file_timeline(self, *args, **kwargs):
            return [{"action": "read", "file_path": "fixture.py"}]

    idle = FakeModel()
    idle.resolved_device = "cpu"
    tiers = TieredEmbedder(300, FakeModel(), idle, presence=MpsPresencePolicy("auto", 600, lambda: 601))
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: tiers)
    monkeypatch.setattr(search_handler, "_get_vector_store", FileStore)
    monkeypatch.setattr(search_handler, "_extract_file_path", lambda _: "fixture.py")
    helper = HybridSearchHelper(socket_path=tmp_path / "unused", db_path=tmp_path / "unused.db")
    reply = helper._handle_request(
        {"method": "brain_search", "arguments": {"query": "fixture", "consumer": "orchestrator"}}
    )
    stages = reply["metadata"]["ms"]
    assert stages["e"] >= 0 and stages["device"] == "cpu" and stages["presence"] == "away"
    assert "retry" not in stages
    assert "### File History" in reply["text"]
    result = {"_meta": {"s": "h"}, "content": [{"type": "text", "text": reply["text"]}]}
    assert answer_count(result, "c07") == 1


def test_helper_reports_binary_retry_in_one_implicit_entity_search(monkeypatch, tmp_path):
    from tests.test_brainbar_helper_fast_profile import (
        RecordingBinaryStore,
        RecordingCursor,
        RecordingHybridStore,
        _fts_row,
    )

    binary = RecordingBinaryStore()
    binary._has_source_class = True

    store = RecordingHybridStore(RecordingCursor(rows_by_table={"chunks_fts": [_fts_row("lexical-hit")]}))
    monkeypatch.setattr(store, "has_chunks", lambda: True, raising=False)
    monkeypatch.setattr(store, "_binary_search", binary._binary_search)
    ranked = Mock(wraps=store.hybrid_search)
    monkeypatch.setattr(store, "hybrid_search", ranked)
    model = FakeModel()
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: model)
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_detect_entities", lambda *_: [{"id": "e1", "name": "fixture"}])
    monkeypatch.setattr(search_handler, "_kg_facts_sql", lambda *a, **kw: [])
    monkeypatch.setattr(search_handler, "_expanded_fts_query", lambda *_a, **_kw: None)
    helper = HybridSearchHelper(socket_path=tmp_path / "unused", db_path=tmp_path / "unused.db")
    reply = helper._handle_request(
        {"method": "brain_search", "arguments": {"query": "fixture", "project": "brainlayer", "consumer": "worker"}}
    )
    assert model.calls == [("query", "fixture")]
    ranked.assert_called_once()
    assert ranked.call_args.kwargs["entity_id"] is None
    assert [params[1] for _, params in binary.cursor.calls] == [400, 4096]
    data = reply["metadata"]["structuredContent"]
    assert "entity" not in data and data["total"] == 1
    assert data["results"][0]["chunk_id"] == "lexical-hit"
    stages = reply["metadata"]["ms"]
    assert stages["k"] >= 0 and stages["retry"] == 1
