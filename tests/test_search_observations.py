import pytest

from brainlayer import search_profile
from brainlayer.brainbar_hybrid_helper import HybridSearchHelper, MpsPresencePolicy, TieredEmbedder
from brainlayer.mcp import search_handler
from tests.test_embed_service import FakeModel
from tests.test_search_profile import FakeSearchStore


@pytest.mark.parametrize("entity", [False, True])
def test_helper_reports_the_model_that_served_this_request(monkeypatch, tmp_path, entity):
    class Store(FakeSearchStore):
        def kg_hybrid_search(self, **kwargs):
            return {"chunks": self.hybrid_search()}

    readings = iter([1, 2, 601, None])
    policy = MpsPresencePolicy("auto", 600, lambda: next(readings))
    active, idle = FakeModel(), FakeModel()
    active.resolved_device, idle.resolved_device = "mps", "cpu"
    tiers = TieredEmbedder(300, active, idle, presence=policy)
    helper = HybridSearchHelper(socket_path=tmp_path / "unused", db_path=tmp_path / "unused.db")
    helper._embedder = tiers
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: tiers)
    monkeypatch.setattr(search_handler, "_get_vector_store", Store)
    monkeypatch.setattr(search_handler, "_detect_entities", lambda *_: [{"name": "fixture"}] if entity else [])
    monkeypatch.setattr(search_handler, "_kg_facts_sql", lambda *a, **kw: [])
    monkeypatch.setattr(search_handler, "_expanded_fts_query", lambda *_a, **_kw: None)

    def call():
        reply = helper._handle_request({"method": "brain_search", "arguments": {"query": "fixture"}})
        assert reply["metadata"]["structuredContent"]["total"] == 1
        ms = reply["metadata"]["ms"]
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


def test_helper_keeps_retry_when_empty_entity_lookup_falls_through(monkeypatch, tmp_path):
    from tests.test_brainbar_helper_fast_profile import RecordingBinaryStore

    binary = RecordingBinaryStore()

    class Store(FakeSearchStore):
        def kg_hybrid_search(self, **kwargs):
            binary._has_source_class = True
            return {"chunks": self.hybrid_search()}

        def hybrid_search(self, **kwargs):
            result = binary._binary_search(query_embedding=[0.1, 0.2], n_results=50, brainbar_helper_fast_profile=True)
            search_profile.emit("fixture", "binary_knn", dur_ms=1)
            if binary._has_source_class:
                binary._has_source_class = False
                return result
            return super().hybrid_search()

    model = FakeModel()
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: model)
    monkeypatch.setattr(search_handler, "_get_vector_store", Store)
    monkeypatch.setattr(search_handler, "_detect_entities", lambda *_: [{"name": "fixture"}])
    monkeypatch.setattr(search_handler, "_kg_facts_sql", lambda *a, **kw: [])
    monkeypatch.setattr(search_handler, "_expanded_fts_query", lambda *_a, **_kw: None)
    helper = HybridSearchHelper(socket_path=tmp_path / "unused", db_path=tmp_path / "unused.db")
    reply = helper._handle_request({"method": "brain_search", "arguments": {"query": "fixture"}})
    assert len(binary.cursor.calls) == 3
    assert reply["metadata"]["structuredContent"]["total"] == 1
    stages = reply["metadata"]["ms"]
    assert stages["k"] == 2 and stages["retry"] == 1
