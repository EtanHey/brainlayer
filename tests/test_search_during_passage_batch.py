"""A search waits for one step of a passage batch, never for the batch.

Measured 25 Dec 2026 (M4, 180,000 invented notes): while notes were being embedded a search took
2.3 to 2.8 s instead of 0.14 s, because the helper answers one connection at a time and a batch of
16 notes held it for 3.3 to 3.8 s. The batch now pauses between the model's layers and the helper
answers whoever is waiting. Every test holds a batch in the middle with a latch, over the real
accept loop and a real socket.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import brainbar_hybrid_helper as helper_module
from brainlayer import embed_service, embeddings
from brainlayer.brainbar_hybrid_helper import HybridSearchHelper, MpsPresencePolicy, TieredEmbedder
from tests.test_embed_service import FakeModel

LATCH_S = 10.0


class HeldModel(FakeModel):
    """Its passage batch keeps taking steps until the test lets it finish."""

    def __init__(self, name: str):
        super().__init__(name)
        self.in_batch = threading.Event()
        self.finish = threading.Event()
        self.steps = 0
        self.go = threading.Event()  # cleared: the batch parks before its next pause
        self.go.set()
        self.parked = threading.Event()

    def embed_texts(self, texts, batch_size=64, *, between_steps=None):
        self.in_batch.set()
        try:
            end = time.monotonic() + LATCH_S
            while not self.finish.is_set() and time.monotonic() < end:
                self.steps += 1
                time.sleep(0.002)
                if not self.go.is_set():
                    self.parked.set()
                    self.go.wait(LATCH_S)
                if between_steps is not None:
                    between_steps()
            return super().embed_texts(texts, batch_size)
        finally:
            self.in_batch.clear()


def _connect(path) -> socket.socket:
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(LATCH_S)
    client.connect(str(path))
    return client


def _send(path, request: dict) -> socket.socket:
    client = _connect(path)
    client.sendall(json.dumps(request).encode() + b"\n")
    return client


def _receive(client: socket.socket, timeout: float = LATCH_S) -> dict | None:
    """The answer, or None when the helper closed without one."""
    client.settimeout(timeout)
    data = b""
    with client:
        while not data.endswith(b"\n"):
            part = client.recv(1 << 20)
            if not part:
                return None
            data += part
    return json.loads(data)


BATCH = {"method": "embed_passages", "texts": ["one", "two"], "batch_size": 16}
SEARCH = {"method": "brain_search", "arguments": {"query": "where", "num_results": 5}}


@pytest.fixture
def running(tmp_path):
    started = []

    def start(presence=None, search_seconds=0.0, **kwargs):
        path = Path(f"/tmp/bl-batch-{os.getpid()}-{uuid.uuid4().hex[:8]}.sock")
        active, idle = HeldModel("active"), HeldModel("idle")
        tiers = TieredEmbedder(300, active=active, idle=idle, presence=presence)
        helper = HybridSearchHelper(path, tmp_path / "brain.db", **kwargs)
        ready = threading.Event()
        searched_on = []
        search_started, search_go = threading.Event(), threading.Event()
        search_go.set()

        async def search(_arguments):
            # As search_handler does it: the question is encoded on an executor thread.
            searched_on.append(threading.get_ident())
            search_started.set()
            search_go.wait(LATCH_S)
            await asyncio.get_running_loop().run_in_executor(None, tiers.embed_query, "where")
            await asyncio.sleep(search_seconds)
            return "found", None, False

        def warm():
            helper._embedder = tiers
            helper._ready = True

        helper.warm = warm
        helper._search = search
        helper._keep_warm_if_due = lambda: None
        helper._publish_embed_pointer = ready.set
        thread = threading.Thread(target=helper.serve_forever, daemon=True)
        thread.start()
        assert ready.wait(LATCH_S)
        run = SimpleNamespace(
            helper=helper, path=path, active=active, idle=idle, tiers=tiers, thread=thread, searched_on=searched_on
        )
        run.search_started, run.search_go = search_started, search_go
        started.append(run)
        return run

    yield start
    for run in started:
        run.active.go.set()
        run.search_go.set()
        run.active.finish.set()
        run.idle.finish.set()
        run.helper.stop()
        run.thread.join(LATCH_S)
        assert not run.thread.is_alive()


def _hold_batch(run) -> socket.socket:
    client = _send(run.path, BATCH)
    assert run.active.in_batch.wait(LATCH_S)
    return client


@pytest.mark.parametrize(
    "request_line",
    [SEARCH, {"method": "embed_query", "query": "where"}, {"method": "status"}],
    ids=["search", "question", "status"],
)
def test_a_waiting_request_is_answered_before_the_batch_ends(running, request_line):
    run = running()
    batch = _hold_batch(run)

    answer = _receive(_send(run.path, request_line), timeout=3)

    assert answer["ok"]
    assert run.active.in_batch.is_set(), "the batch must still be running"
    run.active.finish.set()
    done = _receive(batch)
    assert embed_service.decode_vectors(done, 2) == FakeModel().embed_texts(BATCH["texts"])


def test_searches_stay_on_the_accept_loop_thread(running):
    """The store's sqlite connections must keep being used by one thread."""
    run = running()
    _receive(_send(run.path, SEARCH))
    batch = _hold_batch(run)
    _receive(_send(run.path, SEARCH), timeout=3)
    run.active.finish.set()
    _receive(batch)
    assert run.searched_on == [run.thread.ident] * 2


def test_a_second_batch_keeps_its_turn_and_searches_still_pass(running):
    run = running()
    first = _hold_batch(run)
    second = _send(run.path, {**BATCH, "texts": ["three"]})
    assert _receive(_send(run.path, SEARCH), timeout=3)["ok"]
    assert [kind for kind, _ in run.active.calls if kind == "texts"] == []
    run.active.finish.set()
    assert _receive(first)["count"] == 2
    assert _receive(second)["count"] == 1
    assert [value for kind, value in run.active.calls if kind == "texts"] == [["one", "two"], ["three"]]


def test_a_broken_request_during_a_batch_is_reported_and_harms_nobody(running):
    run = running()
    batch = _hold_batch(run)
    client = _connect(run.path)
    client.sendall(b"not json\n")
    assert _receive(client, timeout=3) == {"ok": False, "error": "JSONDecodeError"}
    run.active.finish.set()
    assert _receive(batch)["ok"]


def test_a_batch_advances_under_constant_searching(running):
    run = running()
    batch = _hold_batch(run)
    stop = threading.Event()

    def search_without_pause():
        while not stop.is_set():
            _receive(_send(run.path, SEARCH))

    searchers = [threading.Thread(target=search_without_pause, daemon=True) for _ in range(3)]
    for searcher in searchers:
        searcher.start()
    try:
        before, answered = run.active.steps, len(run.searched_on)
        deadline = time.monotonic() + LATCH_S
        while run.active.steps < before + 20 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert run.active.steps >= before + 20
        assert len(run.searched_on) > answered
        run.active.finish.set()
        assert _receive(batch)["ok"]
    finally:
        stop.set()
        for searcher in searchers:
            searcher.join(LATCH_S)


def test_searches_cannot_hold_one_batch_for_more_than_five_seconds(running):
    """With the shipped limit: under nonstop searching a longer one starves new notes."""
    run = running(search_seconds=2.6)
    batch = _hold_batch(run)
    for _ in range(2):  # the second is still let in after 2.6 s; together they use up the 5 s
        assert _receive(_send(run.path, SEARCH), timeout=6)["ok"]
    late = _send(run.path, SEARCH)
    before, deadline = run.active.steps, time.monotonic() + 3
    while run.active.steps < before + 20 and len(run.searched_on) == 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(run.searched_on) == 2, "a third search was let into the batch"
    assert run.active.steps >= before + 20
    run.active.finish.set()
    assert _receive(batch)["ok"]
    assert _receive(late)["ok"]


def _three_searches_at_one_pause(run) -> list[socket.socket]:
    """All three are waiting before the batch reaches its next pause."""
    run.active.go.clear()
    assert run.active.parked.wait(LATCH_S)
    clients = [_send(run.path, SEARCH) for _ in range(3)]
    run.active.go.set()
    return clients


def test_one_pause_does_not_answer_everyone_waiting_past_the_limit(running, monkeypatch):
    """CodeRabbit on #2035: 16 accepted at once were all answered, whatever the limit said."""
    monkeypatch.setattr(helper_module, "_MAX_BATCH_HELD_SECONDS", 0.05)
    run = running(search_seconds=0.1)  # one search alone uses up the limit
    batch = _hold_batch(run)
    first, *others = _three_searches_at_one_pause(run)
    assert _receive(first)["ok"]
    before, end = run.active.steps, time.monotonic() + LATCH_S
    while run.active.steps < before + 5 and time.monotonic() < end:
        time.sleep(0.002)
    assert run.active.steps >= before + 5
    assert len(run.searched_on) == 1, "another search was started before the batch went on"
    run.active.finish.set()
    assert _receive(batch)["ok"]
    assert all(_receive(client)["ok"] for client in others), "those not let in must keep their place"


def test_stop_during_a_search_lets_no_other_waiting_search_in(running):
    run = running()
    run.search_go.clear()
    batch = _hold_batch(run)
    first, *others = _three_searches_at_one_pause(run)
    assert run.search_started.wait(LATCH_S)
    run.helper.stop()
    run.search_go.set()
    assert _receive(first)["ok"]
    run.active.finish.set()
    assert _receive(batch)["count"] == 2
    run.thread.join(LATCH_S)
    assert not run.thread.is_alive()
    assert len(run.searched_on) == 1
    for client in others:
        client.close()


def test_a_client_that_sends_slowly_cannot_hold_a_batch(running, monkeypatch):
    """Each part comes in time, the whole request does not."""
    monkeypatch.setattr(helper_module, "_CONNECTION_TIMEOUT_SECONDS", 0.5)
    run = running()
    batch = _hold_batch(run)
    slow, given_up = _connect(run.path), threading.Event()

    def drip():
        while not given_up.wait(0.05):
            try:
                slow.sendall(b" ")
            except OSError:
                return

    sender = threading.Thread(target=drip, daemon=True)
    sender.start()
    try:
        assert _receive(slow, timeout=4) == {"ok": False, "error": "TimeoutError"}
    finally:
        given_up.set()
        sender.join(LATCH_S)
    run.active.finish.set()
    assert _receive(batch)["ok"]


def test_the_time_of_other_searches_does_not_count_against_a_batch(running):
    expired = []
    run = running(request_deadline_seconds=1.5, on_deadline_expired=expired.append, search_seconds=0.6)
    batch = _hold_batch(run)
    for _ in range(3):
        assert _receive(_send(run.path, SEARCH), timeout=3)["ok"]
    run.active.finish.set()
    assert _receive(batch)["ok"]
    assert expired == []


def test_a_wedged_batch_still_trips_its_own_deadline(running):
    expired = []
    tripped = threading.Event()
    run = running(request_deadline_seconds=0.3, on_deadline_expired=lambda info: (expired.append(info), tripped.set()))
    batch = _hold_batch(run)
    assert _receive(_send(run.path, SEARCH), timeout=3)["ok"]  # a pause must not disarm it
    assert tripped.wait(5)
    assert expired[0]["request_descriptor"]["method"] == "embed_passages"
    assert expired[0]["elapsed_seconds"] >= 0.29
    run.active.finish.set()
    _receive(batch)


def test_a_wedged_search_inside_a_batch_is_named_not_the_batch(running):
    expired = []
    run = running(request_deadline_seconds=0.3, on_deadline_expired=expired.append, search_seconds=0.8)
    batch = _hold_batch(run)
    _receive(_send(run.path, SEARCH), timeout=3)
    run.active.finish.set()
    _receive(batch)
    assert [info["request_descriptor"]["method"] for info in expired] == ["brain_search"]


def test_an_ordinary_stop_lets_the_batch_finish_and_nobody_new_in(running):
    run = running()
    batch = _hold_batch(run)
    queued = _send(run.path, {**BATCH, "texts": ["three"]})
    assert _receive(_send(run.path, SEARCH), timeout=3)["ok"]  # so the queued batch was taken in too
    # Parked between two pauses: a stop that lands inside a pause may still let one waiting search in.
    run.active.go.clear()
    assert run.active.parked.wait(LATCH_S)
    run.helper.stop()
    late = _send(run.path, SEARCH)
    run.active.finish.set()
    run.active.go.set()
    assert _receive(batch)["count"] == 2
    run.thread.join(LATCH_S)
    assert not run.thread.is_alive()
    assert len(run.searched_on) == 1
    for client in (queued, late):
        try:
            assert _receive(client) is None
        except ConnectionResetError:
            pass


def test_a_client_that_leaves_costs_nothing_after_the_current_step(running):
    run = running()
    _hold_batch(run).close()
    deadline = time.monotonic() + 5
    while run.active.in_batch.is_set() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert not run.active.in_batch.is_set(), "the batch must be abandoned, not finished for nobody"
    assert not run.active.finish.is_set() and run.active.calls == []
    assert _receive(_send(run.path, SEARCH), timeout=3)["ok"]


def test_a_client_that_only_finished_sending_gets_its_numbers(running):
    run = running()
    batch = _hold_batch(run)
    batch.shutdown(socket.SHUT_WR)
    assert _receive(_send(run.path, SEARCH), timeout=3)["ok"]
    run.active.finish.set()
    assert _receive(batch)["count"] == 2


def test_the_presence_rule_holds_while_a_batch_is_half_done(running):
    """The user leaves mid-batch: questions go to the CPU copy, and MPS is dropped after the batch."""
    idle_seconds = [5.0]
    run = running(presence=MpsPresencePolicy("auto", 600, lambda: idle_seconds[0]))
    run.active._load_model()
    batch = _hold_batch(run)
    idle_seconds[0] = 9999.0
    assert _receive(_send(run.path, {"method": "embed_query", "query": "away"}), timeout=3)["ok"]
    assert ("query", "away") in run.idle.calls
    assert run.active.loaded and run.active.unloads == 0
    run.active.finish.set()
    assert _receive(batch)["ok"]
    _receive(_send(run.path, {"method": "status"}))
    assert run.active.unloads == 1 and not run.active.loaded


# --- the pause itself, on real torch layers ------------------------------------------------------


class LayeredModel:
    """A SentenceTransformer's shape: encode() runs a batch through encoder layers."""

    def __init__(self, layers: int = 4):
        import torch

        torch.manual_seed(1)
        self.layers = torch.nn.ModuleList(torch.nn.Linear(8, 8) for _ in range(layers))
        self._transformer = SimpleNamespace(auto_model=SimpleNamespace(encoder=SimpleNamespace(layer=self.layers)))

    def __getitem__(self, index):
        return [self._transformer][index]

    def encode(self, texts, **_kwargs):
        import torch

        with torch.inference_mode():
            x = torch.tensor([[float(ord(c)) for c in text.ljust(8)[:8]] for text in texts])
            for layer in self.layers:
                x = layer(x)
            return x.numpy()


def _layered():
    model = embeddings.EmbeddingModel(device="cpu")
    model._model, model._resolved_device = LayeredModel(), "cpu"
    return model


def test_a_batch_pauses_before_every_layer_and_a_nested_question_does_not():
    model = _layered()
    plain, question = model.embed_texts(["ab", "cd"]), model.embed_query("q")
    nested = []

    assert model.embed_texts(["ab", "cd"], between_steps=lambda: nested.append(model.embed_query("q"))) == plain

    assert nested == [question] * 4
    model.embed_texts(["ab"])
    assert len(nested) == 4, "the hooks must be gone after the batch"


def test_an_abandoned_batch_leaves_the_model_usable():
    model = _layered()
    plain = model.embed_texts(["ab"])

    def leave():
        raise helper_module._BatchClientGone

    with pytest.raises(RuntimeError, match="Failed to embed text batch"):
        model.embed_texts(["ab"], between_steps=leave)
    assert model.embed_texts(["ab"]) == plain


@pytest.mark.embedding_model
def test_real_model_keeps_every_byte_when_a_batch_pauses():
    """Real bge-large, notes of mixed length, a question answered in every pause, on each device."""
    import numpy as np

    notes = [f"note {i} about paused batches. " * (1 + (i * 11) % 60) for i in range(16)]
    for device in {"cpu", embeddings.default_device()}:
        model = embeddings.EmbeddingModel(device=device)
        plain = np.asarray(model.embed_texts(notes, 16), dtype=np.float32)
        question = model.embed_query("what pauses")
        nested = []
        paused = np.asarray(
            model.embed_texts(notes, 16, between_steps=lambda: nested.append(model.embed_query("what pauses"))),
            dtype=np.float32,
        )
        assert len(nested) == 24
        assert paused.tobytes() == plain.tobytes()
        assert all(vector == question for vector in nested)
        model.unload()
