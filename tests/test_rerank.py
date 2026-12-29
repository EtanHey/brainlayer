import pytest

from brainlayer import rerank, search_profile
from brainlayer.brainbar_hybrid_helper import HybridSearchHelper
from brainlayer.store import store_memory
from brainlayer.vector_store import VectorStore
from tests.test_helper_tiered_embedder import _tiers


@pytest.mark.embedding_model
def test_reference():
    from brainlayer import rerank

    if not rerank.folder().exists():
        pytest.skip("Pinned Ettin snapshot is not cached")
    import numpy as np
    import sentence_transformers
    import torch

    old_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        direct = rerank.Scorer("cpu")
        reference = sentence_transformers.CrossEncoder(
            str(rerank.folder()), max_length=256, device="cpu", local_files_only=True
        )
        errors = []
        for i in range(11):
            query = f"Where is the orange tree {i}?" if i % 2 == 0 else f"איפה העץ {i}?"
            texts = [""] + [
                f"tree {j} in garden {i + j} "
                + ("print(x) # עץ orange " if j % 2 else "branches and leaves ") * (j * j // 4)
                for j in range(1, 20)
            ]
            actual = direct.score(query, texts)
            expected = reference.predict([(query, t) for t in texts], batch_size=20, show_progress_bar=False)
            errors.append(max(abs(np.array(actual) - expected)))
            assert np.argsort(actual).tolist() == np.argsort(expected).tolist(), errors
            assert direct.score(query, [texts[1]])[0] == pytest.approx(actual[1], abs=0.0001)
        print("220 pairs max absolute difference", max(errors))
        assert max(errors) < 0.0001
    finally:
        torch.set_num_threads(old_threads)


@pytest.fixture
def notes(tmp_path):
    db = VectorStore(tmp_path / "notes.db")
    try:
        for i in range(27):
            store_memory(db, None, f"preface orchard latest tree marker{i} leaf{i}", "note")
        yield db
    finally:
        db.close()


def search(db, scorer=None, n=5, query="orchard", **kwargs):
    return db.hybrid_search(
        query_embedding=None, query_text=query, n_results=n, scorer=scorer, warm_rrf=True, **kwargs
    )["ids"][0]


def reverse_scores(query, texts):
    assert len(texts) == 20
    return list(range(20))


def test_window_and_cache(notes):
    baseline = search(notes, n=25)
    assert len(baseline) == 25
    assert search(notes, reverse_scores, 25) == baseline[:20][::-1] + baseline[20:]
    assert search(notes, reverse_scores) == search(notes, reverse_scores, 20)[:5] == baseline[19:14:-1]
    assert search(notes) == baseline[:5]


@pytest.mark.parametrize("query", ["", "latest orchard"])
def test_skip(notes, query):
    calls = []

    def unexpected(*args):
        calls.append(args)

    assert search(notes, unexpected, query=query) == search(notes, query=query)
    assert not calls


def test_opening(notes):
    first = store_memory(notes, None, "orchard " + "branch " * 90, "note")["id"]
    assert search(notes, reverse_scores)[0] == first


def test_failure(notes, tmp_path, monkeypatch, caplog):
    helper = HybridSearchHelper(tmp_path / "helper.sock", tmp_path / "notes.db")
    tiers, *_ = _tiers()
    helper._embedder = tiers
    calls = []

    class Broken:
        def __init__(self, device):
            calls.append(device)
            raise ValueError("bad weights")

    monkeypatch.setattr(rerank, "Scorer", Broken)
    monkeypatch.setattr(rerank, "availability", lambda: {"state": "unchecked"})
    monkeypatch.setattr(notes, "_queue_retrieval_strengthening", lambda ids: None)
    with search_profile.collect() as stages:
        result = search(notes, tiers.search_scorer())
    assert tiers.search_scorer() is None
    with search_profile.collect() as fallback:
        assert search(notes, tiers.search_scorer()) == result
        assert "c" not in fallback
        assert search(notes, tiers.search_scorer()) == result
        assert fallback["c"] == 1
    assert calls == ["cpu"]
    assert stages["x"] >= 0
    assert helper._handle_request({"method": "status"})["rerank"]["state"] == "failed"
    assert caplog.text.count("ValueError") == 1


def test_tiers(monkeypatch):
    tiers, active, idle, clock = _tiers()
    devices = []

    class Fake:
        def __init__(self, device):
            self.device = device

        def score(self, q, ts):
            assert tiers._lock._is_owned()
            if q == "a":
                devices.append(self.device)
            return [1.0] * len(ts)

    monkeypatch.setattr(rerank, "Scorer", Fake)
    tiers.score("a", ["b"])
    assert not active.loaded
    tiers.embed_query("a")
    tiers.promote_if_pending()
    tiers.score("a", ["b"])
    monkeypatch.setattr(tiers, "_mps_allowed", lambda: False)
    tiers.score("a", ["b"])
    clock.now += 301
    tiers.demote_if_idle()
    assert devices == ["cpu", "mps", "cpu"]
    assert tiers.reranker.mps is None and tiers.reranker.cpu.device == "cpu"


def test_guard():
    with pytest.raises(RuntimeError, match="BRAINLAYER_FORBID"):
        rerank.Scorer("cpu")


@pytest.mark.parametrize(
    "order,on,expected",
    [("relevance", True, True), ("origin", True, True), ("relevance", False, False), ("relevance", None, False)],
)
def test_helper_only(tmp_path, notes, monkeypatch, order, on, expected):
    from brainlayer.mcp import search_handler

    seen = []
    original = notes.hybrid_search

    def record(**kwargs):
        seen.append(kwargs["scorer"])
        return original(**kwargs)

    monkeypatch.setattr(notes, "hybrid_search", record)
    helper = HybridSearchHelper(tmp_path / "h.sock", tmp_path / "db")
    tiers, *_ = _tiers()
    helper._embedder = tiers
    monkeypatch.setenv("BRAINLAYER_RERANK", "off" if on is False else "on")
    if on is not None:
        monkeypatch.setattr(rerank, "availability", lambda: {"state": "unchecked"})
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: notes)
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: tiers)
    response = helper._handle_request(
        {"method": "brain_search", "arguments": {"query": "orchard", "project": "garden", "order": order}}
    )
    assert not response.get("isError")
    assert seen == [tiers.score if expected else None]
    assert search_handler.helper_scorer.get() is None


def test_profile(notes, monkeypatch):
    monkeypatch.setattr(notes, "_read_agent_profile", lambda _: ({"profile": {}}, False))
    assert search(notes, reverse_scores, agent_id="writer") == search(notes, agent_id="writer")


def test_noise(tmp_path):
    db = VectorStore(tmp_path / "tags.db")
    try:
        bad = store_memory(db, None, "row orchard forbidden", "note", tags=["quarantined"])["id"]
        good = store_memory(db, None, "row orchard visible", "note")["id"]
        calls = []

        def prefer_noise(q, texts):
            calls.append(texts)
            return [float("forbidden" in t) for t in texts]

        assert search(db, prefer_noise) == [good, bad]
        assert len(calls) == 1
    finally:
        db.close()


def test_check_and_fetch(tmp_path, monkeypatch):
    import hashlib

    import huggingface_hub
    from typer.testing import CliRunner

    from brainlayer.cli import app
    from brainlayer.doctor import DoctorResult, _check_reranker

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(
        rerank, "HASHES", {"a": hashlib.sha256(b"a").hexdigest(), "b": hashlib.sha256(b"b").hexdigest()}
    )
    report = DoctorResult("", True, 0)
    _check_reranker(report)
    assert report.issues[-1].code == "rerank_absent"
    root = rerank.folder()
    root.mkdir(parents=True)
    (root / "a").write_bytes(b"a")
    with pytest.raises(FileNotFoundError):
        rerank.check()
    (root / "b").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        rerank.check()
    _check_reranker(report)
    assert report.issues[-1].severity == "warning"
    requests = []

    def download(model, name, **kwargs):
        assert model == rerank.MODEL and kwargs == dict(revision=rerank.REVISION, token=False, cache_dir=tmp_path)
        requests.append(name)
        (root / name).write_bytes(name.encode())

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    runner = CliRunner()
    assert runner.invoke(app, ["rerank-model", "--check"]).exit_code == 1
    assert not requests
    assert runner.invoke(app, ["rerank-model", "--fetch"]).exit_code == 0
    assert runner.invoke(app, ["rerank-model", "--check"]).exit_code == 0
    assert requests == ["a", "b"]


def test_score_error_retries(notes, monkeypatch):
    tiers, _, _, clock = _tiers()
    monkeypatch.setattr(rerank, "availability", lambda: {"state": "unchecked"})

    class Model:
        def __init__(self, device):
            self.device = device

        def score(self, q, texts):
            return [float("nan")] * len(texts)

    monkeypatch.setattr(rerank, "Scorer", Model)
    assert search(notes, tiers.score) == search(notes)
    assert tiers.reranker.status()["cause"] == "score ValueError"
    monkeypatch.setattr(Model, "score", staticmethod(reverse_scores))
    assert tiers.search_scorer() is None
    clock.now += 301
    assert search(notes, tiers.search_scorer()) == search(notes, n=20)[::-1][:5]
    assert tiers.reranker.status()["state"] == "loaded"


def test_vector_only_without_question(tmp_path):
    from tests.test_hybrid_search import _insert_chunk

    vector = [1.0] + [0.0] * 1023
    db = VectorStore(tmp_path / "vector.db")
    db._binary_index_available = False  # The fixture inserts float vectors only.
    try:
        for i in range(3):
            _insert_chunk(db, chunk_id=f"leaf-{i}", content=f"green leaf {i}", embedding=vector)
        calls = []

        def score(q, texts):
            calls.append(q)
            return [1.0] * len(texts)

        result = db.hybrid_search(query_text="", query_embedding=vector, n_results=3, scorer=score)
        assert len(result["ids"][0]) == 3
        assert not calls
    finally:
        db.close()


def test_idle_releases_mps():
    tiers, active, _, clock = _tiers()
    tiers.embed_query("tree")
    assert tiers.promote_if_pending()
    tiers.reranker.mps = object()
    clock.now += 301
    assert tiers.demote_if_idle()
    assert tiers.reranker.mps is None and not active.loaded


@pytest.mark.parametrize("first_ranked", [False, True])
def test_adjacent_cache_keys(notes, first_ranked, monkeypatch):
    from brainlayer.search_repo import clear_hybrid_search_cache

    monkeypatch.setattr(notes, "_queue_retrieval_strengthening", lambda ids: None)
    baseline = search(notes, n=20)
    clear_hybrid_search_cache()
    with search_profile.collect() as stages:
        first = search(notes, reverse_scores if first_ranked else None)
        second = search(notes, None if first_ranked else reverse_scores)
    assert (first, second) == (
        (baseline[::-1][:5], baseline[:5]) if first_ranked else (baseline[:5], baseline[::-1][:5])
    )
    assert "c" not in stages
    with search_profile.collect() as stages:
        assert search(notes, None if first_ranked else reverse_scores) == second
    assert stages["c"] == 1


def test_absent_then_installed(notes, monkeypatch):
    tiers, *_ = _tiers()
    monkeypatch.setattr(notes, "_queue_retrieval_strengthening", lambda ids: None)
    baseline = search(notes, n=20)
    assert tiers.search_scorer() is None
    with search_profile.collect() as stages:
        for _ in range(2):
            assert search(notes, tiers.search_scorer()) == baseline[:5]
    assert stages["c"] == 1 and "x" not in stages
    assert tiers.reranker.status()["state"] == "absent"
    monkeypatch.setattr(rerank, "availability", lambda: {"state": "unchecked"})
    monkeypatch.setattr(rerank, "Scorer", lambda _: type("Fake", (), {"score": staticmethod(reverse_scores)})())
    assert search(notes, tiers.search_scorer()) == baseline[::-1][:5]


def test_hash_once(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setattr(rerank, "folder", lambda: tmp_path)
    monkeypatch.setattr(rerank, "HASHES", {"tiny": hashlib.sha256(b"good").hexdigest()})
    path = tmp_path / "tiny"
    path.write_bytes(b"good")
    calls = []
    original = hashlib.sha256

    def track(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(rerank.hashlib, "sha256", track)
    rerank.check()
    rerank.check()
    assert len(calls) == 1
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError):
        rerank.check()
    assert len(calls) == 2


@pytest.mark.parametrize("repair", [True, False])
def test_repair(tmp_path, monkeypatch, repair):
    import hashlib

    import huggingface_hub
    from typer.testing import CliRunner

    from brainlayer.cli import app

    monkeypatch.setattr(rerank, "folder", lambda: tmp_path)
    monkeypatch.setattr(rerank, "HASHES", {name: hashlib.sha256(b"ok").hexdigest() for name in ["good", "wrong.bin"]})
    (tmp_path / "good").write_bytes(b"ok")
    (tmp_path / "wrong.bin").write_bytes(b"bad")
    forced = []

    def download(model, name, **kw):
        assert kw["token"] is False and kw["revision"] == rerank.REVISION
        if kw.get("force_download"):
            forced.append(name)
            if repair:
                (tmp_path / name).write_bytes(b"ok")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    result = CliRunner().invoke(app, ["rerank-model", "--fetch"])
    assert forced == ["wrong.bin"]
    assert result.exit_code == (0 if repair else 1)
    if not repair:
        assert "wrong.bin" in result.output


def test_gap_and_idle(monkeypatch):
    tiers, active, _, clock = _tiers()
    events = []

    class Fake:
        def __init__(self, device):
            assert device == "cpu" or active.loaded
            self.device = device
            events.append("load " + device)

        def score(self, q, texts):
            if q == "question":
                events.append(self.device)
            return [1.0] * len(texts)

    monkeypatch.setattr(rerank, "Scorer", Fake)
    monkeypatch.setattr(rerank, "availability", lambda: {"state": "unchecked"})
    tiers.warm()
    assert events == ["load cpu"]

    def ask():
        tiers.embed_query("question")
        tiers.search_scorer()("question", ["tree"])

    ask()
    assert tiers.promote_if_pending()
    assert events == ["load cpu", "cpu", "load mps"]
    ask()
    clock.now += 301
    assert tiers.demote_if_idle()
    ask()
    assert events == ["load cpu", "cpu", "load mps", "mps", "cpu"]


def test_backoff(notes, monkeypatch):
    tiers, _, _, clock = _tiers()
    calls = []

    def broken(device):
        calls.append(device)
        raise ValueError("bad")

    monkeypatch.setattr(rerank, "availability", lambda: {"state": "unchecked"})
    monkeypatch.setattr(rerank, "Scorer", broken)
    tiers.warm()
    assert calls == ["cpu"]
    assert tiers.search_scorer() is None
    assert tiers.reranker.status()["state"] == "failed"
    assert calls == ["cpu"]
    clock.now += 301
    search(notes, tiers.search_scorer())
    assert calls == ["cpu", "cpu"]


@pytest.mark.asyncio
async def test_origin_handler_ignores_scorer(monkeypatch):
    from brainlayer.mcp import search_handler
    from tests.test_search_handler import RecordingSearchStore

    store = RecordingSearchStore()
    tiers, *_ = _tiers()
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: tiers)
    token = search_handler.helper_scorer.set(tiers.score)
    try:
        await search_handler._search(query="orchard", order="origin")
        assert store.hybrid_kwargs["scorer"] is None
    finally:
        search_handler.helper_scorer.reset(token)


@pytest.mark.parametrize("fail_at", ["load", "warmup"])
def test_mps_load_failure_keeps_cpu(monkeypatch, fail_at):
    tiers, active, _, clock = _tiers()
    loads = []

    class Fake:
        def __init__(self, device):
            loads.append(device)
            self.device = device
            if device == "mps" and fail_at == "load":
                raise RuntimeError("allocation failed")

        def score(self, q, texts):
            if self.device == "mps":
                raise RuntimeError("kernel failed")
            return [1.0] * len(texts)

    monkeypatch.setattr(rerank, "Scorer", Fake)
    monkeypatch.setattr(rerank, "availability", lambda: {"state": "unchecked"})
    tiers.warm()
    tiers.serving_canary = True
    tiers.embed_query("health")
    assert not tiers.promote_if_pending() and not active.loaded
    tiers.serving_canary = False
    tiers.embed_query("tree")
    assert tiers.promote_if_pending()
    assert tiers.search_scorer()("tree", ["leaf"]) == [1.0]
    assert tiers.reranker.status()["device"] == "cpu"
    assert tiers.reranker.status()["mps_failure"]["state"] == "failed"
    tiers.embed_query("tree")
    tiers.promote_if_pending()
    assert loads == ["cpu", "mps"]
    clock.now += 301
    tiers.embed_query("tree")
    tiers.promote_if_pending()
    assert loads == ["cpu", "mps", "mps"]


class Words:
    def __init__(self):
        self.work = 0

    def encode_batch(self, texts, add_special_tokens):
        import re
        from types import SimpleNamespace

        self.work += sum(map(len, texts))
        return [SimpleNamespace(offsets=[m.span() for m in re.finditer(r"\w+", t)]) for t in texts]


@pytest.mark.parametrize("word", ["orchard", "פרדס"])
def test_late_part(word):
    text = "leaf " * 500 + word
    assert rerank.parts(Words(), word, [text]) == ["leaf " * 251 + word]
    tied = word + " " + text
    assert rerank.parts(Words(), word, [tied]) == [tied]
    assert rerank.parts(Words(), word + " question" * 500, [text]) == ["leaf " * 63 + word]


def test_bounded_parts():
    tokenizer = Words()
    note = "xy " * 5000 + "z " * 50000 + " orchard"
    result = rerank.parts(tokenizer, "xy orchard", [note])
    assert tokenizer.work < 40000
    assert result[0].startswith("xy")
    assert len(result[0]) < 40000


def test_copies_after_scoring(tmp_path, monkeypatch):
    db = VectorStore(tmp_path / "copies.db")
    try:
        names = ["opening", "first", "copy", "other", "missing", "noise"]
        ids = {
            name: store_memory(
                db,
                None,
                ("orchard opening" if name == "opening" else f"row orchard {name}"),
                "note",
                tags=["quarantine"] if name == "noise" else [],
            )["id"]
            for name in names
        }
        vectors = {ids[n]: v for n, v in zip(names, [[0, 0, 1], [1, 0, 0], [0.96, 0.28, 0], [0, 1, 0]])}
        reads = []

        def load(keys):
            reads.extend(keys)
            return {k: vectors[k] for k in keys if k in vectors}

        monkeypatch.setattr(db, "_load_chunk_embeddings", load)

        def scores(q, texts):
            return [dict(first=10, copy=9, other=8, opening=-1, missing=7, noise=20)[t.split()[-1]] for t in texts]

        assert search(db, scores, n=5) == [ids[n] for n in ("opening", "first", "other", "missing", "copy")]
        assert sorted(reads) == sorted(ids.values())
    finally:
        db.close()


def test_file_switch(notes, tmp_path, monkeypatch):
    path = tmp_path / "settings"
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(path))
    monkeypatch.setenv("BRAINLAYER_RERANK", "off")
    tiers, *_ = _tiers()
    from types import SimpleNamespace

    tiers.reranker.cpu = SimpleNamespace(score=reverse_scores)
    path.write_text("BRAINLAYER_RERANK=on\n")
    baseline = search(notes, n=20)
    assert search(notes, tiers.search_scorer()) == baseline[::-1][:5]
    path.write_text("export BRAINLAYER_RERANK=off\n")
    assert search(notes, tiers.search_scorer()) == baseline[:5]
    path.rename(tmp_path / "saved")
    path.mkdir()
    assert tiers.search_scorer() is None
    assert tiers.reranker.status()["settings_error"]
    path.rmdir()
    path.write_text("BRAINLAYER_RERANK=on\n")
    assert search(notes, tiers.search_scorer()) == baseline[::-1][:5]
    assert "settings_error" not in tiers.reranker.status()


def test_incomplete_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(rerank, "folder", lambda: tmp_path)
    monkeypatch.setattr(rerank, "HASHES", {"a": "a", "b": "b"})
    (tmp_path / "a").touch()
    tiers, *_ = _tiers()
    assert tiers.search_scorer() is None
    assert tiers.reranker.status()["state"] == "absent"
    (tmp_path / "b").touch()
    assert tiers.search_scorer() is not None


@pytest.mark.parametrize("failed", ["cpu", "mps"])
def test_device_failure(failed, monkeypatch):
    tiers, active, _, clock = _tiers()

    class Model:
        def __init__(self, device):
            self.device = device

        def score(self, q, texts):
            if self.device == failed:
                raise RuntimeError("failed")
            return [2.0]

    active.loaded = True
    tiers.reranker.cpu = Model("cpu")
    tiers.reranker.mps = Model("mps")
    if failed == "cpu":
        monkeypatch.setattr(tiers, "_mps_allowed", lambda: False)
        with pytest.raises(RuntimeError):
            tiers.score("q", ["a"])
        monkeypatch.setattr(tiers, "_mps_allowed", lambda: True)
        assert tiers.reranker.mps is not None
    assert tiers.search_scorer()("q", ["a"]) == [2.0]
    status = tiers.reranker.status()
    assert status["state"] == "loaded"
    assert status["device"] != failed
    assert status[failed + "_failure"]["cause"] == "score RuntimeError"


def test_unreleased_line():
    from pathlib import Path

    text = (Path(__file__).parents[1] / "CHANGELOG.md").read_text()
    assert text.count("## [Unreleased]") == 1
    assert "rerank-model --fetch" in text.split("## [1.6.48]")[0]


def test_distinct_word_weights():
    text = "common " * 300 + "leaf " * 300 + "rare"
    assert rerank.parts(Words(), "COMMON rare", [text, "common"])[0] == "leaf " * 250 + "rare"
    assert rerank.parts(Words(), "common rare", [text])[0] == text


def test_switch_reads_only_changes(tmp_path, monkeypatch):
    from brainlayer import number_mask

    path = tmp_path / "switch"
    path.write_text("BRAINLAYER_RERANK=on")
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(path))
    monkeypatch.setenv("BRAINLAYER_RERANK", "off")
    reads = []
    original = number_mask.setting_in

    def counted(data, name):
        reads.append(name)
        return original(data, name)

    monkeypatch.setattr(number_mask, "setting_in", counted)
    assert rerank.enabled() and rerank.enabled()
    assert len(reads) == 1
    path.rename(tmp_path / "previous")
    path.mkdir()
    assert rerank.enabled()
    assert rerank.Resident().status()["settings_error"]


@pytest.mark.embedding_model
def test_late_passage_reaches_model():
    if not rerank.folder().exists():
        pytest.skip("Pinned Ettin snapshot is not cached")
    model = rerank.Scorer("cpu")
    q = "orchard"
    text = "green leaf " * 400 + "orchard"
    chosen = rerank.parts(model.plain, q, [text])[0]
    assert len(chosen) < len(text) and chosen.endswith("orchard")
    assert model.score(q, [text]) == pytest.approx(model.score(q, [chosen]), abs=1e-5)
