"""The BrainBar helper idles on a CPU copy, promotes to MPS on demand, and drops MPS when idle.

Memory lane 10 Dec 2026: a 60 s keep-warm ping held ~2 GB of MPS weights resident around the
clock. The helper now serves the first query after idle from a CPU (mmap) copy, promotes in the
accept-loop gap, and releases the MPS weights after BRAINLAYER_HYBRID_IDLE_UNLOAD_S. The 5-minute
health canary encodes on the resident tier and must neither promote nor reset the idle clock.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from brainlayer import embed_service, embeddings
from brainlayer.brainbar_hybrid_helper import HybridSearchHelper, TieredEmbedder
from tests.test_embed_service import FakeModel


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _tiers(idle_s=300.0):
    clock = Clock()
    active, idle = FakeModel("active"), FakeModel("idle")
    return TieredEmbedder(idle_s, active=active, idle=idle, clock=clock), active, idle, clock


def test_first_query_after_idle_runs_on_cpu_then_promotes_in_the_gap():
    tiers, active, idle, _clock = _tiers()
    tiers.warm()
    assert idle.loaded and not active.loaded

    tiers.embed_query("first question")
    assert idle.calls[-1] == ("query", "first question")
    assert not active.loaded, "promotion must not run inside the request"

    assert tiers.promote_if_pending() is True
    assert active.loaded and active.loads == 1
    tiers.embed_query("second question")
    assert active.calls[-1] == ("query", "second question")


def test_idle_window_releases_active_weights_and_the_next_query_reloads():
    tiers, active, idle, clock = _tiers(idle_s=300)
    tiers.embed_query("q1")
    tiers.promote_if_pending()
    clock.now += 299
    assert tiers.demote_if_idle() is False and active.loaded
    clock.now += 2
    assert tiers.demote_if_idle() is True
    assert not active.loaded and active.unloads == 1

    tiers.embed_query("after idle")
    assert idle.calls[-1] == ("query", "after idle")
    assert tiers.promote_if_pending() is True
    assert active.loaded and active.loads == 2


def test_passages_always_run_on_the_active_tier():
    tiers, active, idle, clock = _tiers()
    tiers.warm()
    vectors = tiers.embed_texts(["stored passage"], 16)
    assert active.loaded and active.calls == [("texts", ["stored passage"])]
    assert vectors == active.embed_texts(["stored passage"])
    clock.now += 200
    tiers.embed_texts(["another"], 16)
    clock.now += 200
    assert tiers.demote_if_idle() is False, "a passage batch resets the idle clock"


def test_canary_never_promotes_or_keeps_mps_warm():
    tiers, active, idle, clock = _tiers(idle_s=300)
    tiers.warm()

    # Idle: the canary encodes for real on the CPU tier and leaves no promotion behind.
    tiers.serving_canary = True
    tiers.embed_query(embed_service.HEALTH_CANARY_QUERY)
    tiers.serving_canary = False
    assert idle.calls[-1] == ("query", embed_service.HEALTH_CANARY_QUERY)
    assert tiers.promote_if_pending() is False and not active.loaded

    # Active: canaries every 5 minutes must not stop the idle release.
    tiers.embed_query("real question")
    tiers.promote_if_pending()
    for _ in range(3):
        clock.now += 150
        tiers.serving_canary = True
        tiers.embed_query(embed_service.HEALTH_CANARY_QUERY)
        tiers.serving_canary = False
    assert active.calls[-1] == ("query", embed_service.HEALTH_CANARY_QUERY), "canary encodes, no cache"
    assert tiers.demote_if_idle() is True, "canary queries must not reset the idle clock"


def test_canary_fails_loudly_when_the_model_cannot_load():
    class BrokenModel(FakeModel):
        def _load_model(self):
            raise OSError("model files missing")

    tiers = TieredEmbedder(300, active=FakeModel("active"), idle=BrokenModel("idle"), clock=Clock())
    tiers.serving_canary = True
    with pytest.raises(OSError):
        tiers.embed_query(embed_service.HEALTH_CANARY_QUERY)


def test_helper_marks_only_the_health_canary(tmp_path, monkeypatch):
    seen = []
    tiers, active, idle, _clock = _tiers()
    helper = HybridSearchHelper(tmp_path / "h.sock", tmp_path / "db")
    helper._embedder = tiers

    async def fake_brain_search(**kwargs):
        seen.append((kwargs["query"], tiers.serving_canary))
        tiers.embed_query(kwargs["query"])
        return ([SimpleNamespace(text="ok")], {"results": []})

    monkeypatch.setattr("brainlayer.mcp.search_handler._brain_search", fake_brain_search)
    canary = {"query": embed_service.HEALTH_CANARY_QUERY, "num_results": 1, "source": "all", "consumer": "orchestrator"}
    asyncio.run(helper._search(canary))
    asyncio.run(helper._search({**canary, "num_results": 5}))
    asyncio.run(helper._search({"query": "ordinary", "num_results": 1}))
    assert seen == [
        (embed_service.HEALTH_CANARY_QUERY, True),
        (embed_service.HEALTH_CANARY_QUERY, False),
        ("ordinary", False),
    ]
    assert tiers.serving_canary is False


def test_health_check_canary_query_is_the_one_the_helper_recognises():
    from brainlayer import health_check

    assert health_check.DEFAULT_CANARY_QUERY == embed_service.HEALTH_CANARY_QUERY
    assert health_check.HealthCheckConfig(db_path="x").canary_query == embed_service.HEALTH_CANARY_QUERY


def test_idle_tick_promotes_then_demotes(tmp_path):
    tiers, active, idle, clock = _tiers(idle_s=300)
    helper = HybridSearchHelper(tmp_path / "h.sock", tmp_path / "db")
    helper._embedder = tiers
    helper._keep_warm_if_due = lambda: None  # type: ignore[method-assign]
    tiers.embed_query("q")
    helper._idle_tick()
    assert active.loaded
    clock.now += 301
    helper._idle_tick()
    assert not active.loaded


def test_embed_requests_are_validated_and_answered(tmp_path):
    tiers, active, _idle, _clock = _tiers()
    helper = HybridSearchHelper(tmp_path / "h.sock", tmp_path / "db")
    helper._embedder = tiers

    response = helper._handle_request({"method": "embed_passages", "texts": ["a", "b"], "batch_size": 16})
    assert response["ok"] and response["count"] == 2
    assert embed_service.decode_vectors(response, 2) == [active.embed_texts(["a"])[0], active.embed_texts(["b"])[0]]
    query = helper._handle_request({"method": "embed_query", "query": "q"})
    assert query["ok"] and query["count"] == 1

    for bad in (
        {"method": "embed_passages", "texts": []},
        {"method": "embed_passages", "texts": "not a list"},
        {"method": "embed_passages", "texts": [1, 2]},
        {"method": "embed_passages", "texts": ["x"] * (embed_service.MAX_SERVICE_TEXTS + 1)},
        {"method": "embed_passages", "texts": ["x"], "batch_size": 0},
        {"method": "embed_query", "query": 3},
    ):
        with pytest.raises(ValueError):
            helper._handle_request(bad)


def test_pointer_is_published_while_serving_and_retracted_on_exit(tmp_path):
    helper = HybridSearchHelper(tmp_path / "helper.sock", tmp_path / "db" / "brain.db")
    (tmp_path / "db").mkdir()
    helper._publish_embed_pointer()
    pointer = tmp_path / "db" / "embed.sock"
    assert pointer.is_symlink() and pointer.readlink() == (tmp_path / "helper.sock").absolute()
    helper._retract_embed_pointer()
    assert not pointer.exists() and not pointer.is_symlink()


def test_pointer_of_a_newer_helper_is_not_retracted(tmp_path):
    helper = HybridSearchHelper(tmp_path / "old.sock", tmp_path / "brain.db")
    helper._publish_embed_pointer()
    newer = HybridSearchHelper(tmp_path / "new.sock", tmp_path / "brain.db")
    newer._publish_embed_pointer()
    helper._retract_embed_pointer()
    assert (tmp_path / "embed.sock").readlink() == (tmp_path / "new.sock").absolute()


def test_embedding_model_unload_releases_and_reloads(monkeypatch):
    import sentence_transformers

    built = []

    class FakeST:
        def __init__(self, name, device=None, **kwargs):
            built.append(device)

    monkeypatch.delenv(embeddings.FORBID_MODEL_LOAD_ENV, raising=False)
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeST)
    model = embeddings.EmbeddingModel(device="cpu")
    assert model.unload() is False
    first = model._load_model()
    assert model.loaded and model.resolved_device == "cpu"
    assert model.unload() is True and not model.loaded
    assert model._load_model() is not first and built == ["cpu", "cpu"]


def test_helper_logging_makes_tier_changes_visible_on_stderr(capsys):
    import logging

    from brainlayer import brainbar_hybrid_helper as helper_module

    names = (helper_module.LOGGER.name, *helper_module._EMBEDDER_LOGGERS)
    saved = {
        name: (logging.getLogger(name).level, logging.getLogger(name).propagate, list(logging.getLogger(name).handlers))
        for name in names
    }
    try:
        helper_module._configure_embedder_logging()
        helper_module._configure_embedder_logging()  # idempotent: one handler, one line per event
        clock = SimpleNamespace(t=0.0)
        tiered = TieredEmbedder(5.0, active=FakeModel(), idle=FakeModel(), clock=lambda: clock.t)
        tiered.embed_query("first")
        tiered.promote_if_pending()
        clock.t = 10.0
        tiered.demote_if_idle()
        err = capsys.readouterr().err
        assert err.count("promoted embedder to its active tier") == 1
        assert err.count("released active embedder weights") == 1
        assert all(len(logging.getLogger(name).handlers) == len(saved[name][2]) + 1 for name in names)
    finally:
        for name, (level, propagate, handlers) in saved.items():
            target = logging.getLogger(name)
            target.setLevel(level)
            target.propagate = propagate
            target.handlers[:] = handlers


def test_reloads_read_the_local_cache_only(monkeypatch):
    """After the first load, idle-tier reloads never go back to the Hub (it blocked the accept loop)."""
    import sentence_transformers

    calls = []

    class FakeST:
        def __init__(self, name, device=None, **kwargs):
            calls.append((device, kwargs.get("local_files_only", False)))

    monkeypatch.delenv(embeddings.FORBID_MODEL_LOAD_ENV, raising=False)
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeST)
    monkeypatch.setattr(embeddings, "_loaded_model_names", set())
    cpu = embeddings.EmbeddingModel(device="cpu")
    mps = embeddings.EmbeddingModel(device="mps")
    monkeypatch.setattr(embeddings, "apply_mps_memory_cap", lambda *a, **k: None)
    cpu._load_model()
    mps._load_model()  # the other tier's first load: the process already has the files
    mps.unload()
    mps._load_model()
    assert calls == [("cpu", False), ("mps", True), ("mps", True)]


def test_local_only_reload_fails_fast_when_the_cache_is_gone(monkeypatch):
    import sentence_transformers

    calls = []

    class FakeST:
        def __init__(self, name, device=None, **kwargs):
            calls.append(kwargs.get("local_files_only", False))
            if kwargs.get("local_files_only"):
                raise OSError("not cached")

    monkeypatch.delenv(embeddings.FORBID_MODEL_LOAD_ENV, raising=False)
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeST)
    monkeypatch.setattr(embeddings, "_loaded_model_names", {embeddings.DEFAULT_MODEL})
    model = embeddings.EmbeddingModel(device="cpu")
    with pytest.raises(embeddings.LocalReloadUnavailable):
        model._load_model()
    assert calls == [True] and not model.loaded  # no second, network-reaching attempt
