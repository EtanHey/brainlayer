"""The helper's MPS copy follows the person at the keyboard (orc ruling, 11 Dec 2026).

On a Mac nobody is using (no HID input for BRAINLAYER_HYBRID_MPS_PRESENT_IDLE_S, or a headless Mac)
the helper keeps its embedder on the CPU tier: no promotion, queries and passage batches encode on
CPU, and an MPS copy that is already loaded is released at the next accept-loop gap. With someone
present, the 10 Dec tiering is unchanged. The idle-time source is injected: no real ioreg here.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from brainlayer import brainbar_hybrid_helper as helper_module
from brainlayer import embed_service
from brainlayer.brainbar_hybrid_helper import (
    HybridSearchHelper,
    MpsPresencePolicy,
    TieredEmbedder,
    UserIdleProbe,
)
from tests.test_embed_service import FakeModel


@pytest.fixture(autouse=True)
def _clear_rerank_switch(monkeypatch):
    monkeypatch.delenv("BRAINLAYER_RERANK", raising=False)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Idle:
    """Injected user-idle source; seconds since the last HID input, or None when unreadable."""

    def __init__(self, seconds):
        self.seconds = seconds

    def __call__(self):
        return self.seconds


def _tiers(user_idle_s, mode="auto", present_idle_s=600.0, idle_unload_s=300.0):
    clock = Clock()
    source = Idle(user_idle_s)
    policy = MpsPresencePolicy(mode=mode, present_idle_s=present_idle_s, user_idle_s=source)
    active, idle = FakeModel("active"), FakeModel("idle")
    tiers = TieredEmbedder(idle_unload_s, active=active, idle=idle, clock=clock, presence=policy)
    return tiers, active, idle, clock, source


# --- away: CPU only ---------------------------------------------------------------------------


def test_away_query_runs_on_cpu_and_never_promotes():
    tiers, active, idle, _clock, _src = _tiers(user_idle_s=3600)
    tiers.warm()
    tiers.embed_query("question while nobody is here")
    assert idle.calls[-1] == ("query", "question while nobody is here")
    assert tiers.promote_if_pending() is False
    assert not active.loaded and active.loads == 0


def test_away_passage_batches_run_on_cpu():
    tiers, active, idle, _clock, _src = _tiers(user_idle_s=3600)
    vectors = tiers.embed_texts(["stored passage"], 16)
    assert idle.calls[-1] == ("texts", ["stored passage"])
    assert vectors == idle.embed_texts(["stored passage"])
    tiers.embed_chunks([SimpleNamespace(content="chunk text")])
    assert idle.calls[-1] == ("chunks", ["chunk text"])
    assert not active.loaded and active.loads == 0, "no MPS copy is loaded for an away batch"


def test_away_releases_a_loaded_mps_copy_at_the_next_gap():
    tiers, active, idle, clock, src = _tiers(user_idle_s=5)
    tiers.embed_query("present question")
    assert tiers.promote_if_pending() is True and active.loaded

    src.seconds = 601  # the person walked away
    clock.now += 1  # far inside the 300 s idle-unload window
    tiers.embed_query("query in the gap before release")
    assert idle.calls[-1] == ("query", "query in the gap before release"), "away queries skip the MPS copy"
    assert tiers.demote_if_idle() is True
    assert not active.loaded and active.unloads == 1


def test_unreadable_idle_time_counts_as_away_and_logs_once(caplog):
    tiers, active, idle, _clock, _src = _tiers(user_idle_s=None)
    with caplog.at_level(logging.WARNING, logger=helper_module.LOGGER.name):
        tiers.embed_query("q1")
        tiers.embed_texts(["p"], 16)
        tiers.embed_query("q2")
        assert tiers.promote_if_pending() is False
    assert not active.loaded
    assert idle.calls[-1] == ("query", "q2")
    unreadable = [r for r in caplog.records if "user idle time" in r.getMessage()]
    assert len(unreadable) == 1


def test_raising_idle_source_counts_as_away():
    def broken():
        raise OSError("ioreg missing")

    policy = MpsPresencePolicy(mode="auto", present_idle_s=600, user_idle_s=broken)
    assert policy.mps_allowed() is False


# --- present: today's path --------------------------------------------------------------------


def test_present_keeps_todays_promote_batch_and_idle_unload():
    tiers, active, idle, clock, _src = _tiers(user_idle_s=30)
    tiers.warm()
    tiers.embed_query("first")
    assert idle.calls[-1] == ("query", "first")
    assert tiers.promote_if_pending() is True and active.loaded
    tiers.embed_texts(["passage"], 16)
    assert active.calls[-1] == ("texts", ["passage"])
    clock.now += 299
    assert tiers.demote_if_idle() is False
    clock.now += 2
    assert tiers.demote_if_idle() is True


def test_returning_user_gets_promotion_again():
    tiers, active, _idle, _clock, src = _tiers(user_idle_s=3600)
    tiers.embed_query("away")
    assert tiers.promote_if_pending() is False
    src.seconds = 2
    tiers.embed_query("back at the keyboard")
    assert tiers.promote_if_pending() is True and active.loaded


def test_canary_still_never_promotes_when_present():
    tiers, active, idle, _clock, _src = _tiers(user_idle_s=1)
    tiers.serving_canary = True
    tiers.embed_query(embed_service.HEALTH_CANARY_QUERY)
    tiers.serving_canary = False
    assert idle.calls[-1] == ("query", embed_service.HEALTH_CANARY_QUERY)
    assert tiers.promote_if_pending() is False and not active.loaded


# --- override env -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "user_idle_s", "allowed"),
    [
        ("always", 99999, True),
        ("always", None, True),
        ("never", 0, False),
        ("auto", 10, True),
        ("auto", 700, False),
        ("AUTO", 10, True),
        ("bogus", 10, True),  # unknown value -> auto
        ("bogus", 700, False),
        (None, 10, True),  # unset -> auto
        (None, 700, False),
    ],
)
def test_policy_env_override(monkeypatch, raw, user_idle_s, allowed):
    if raw is None:
        monkeypatch.delenv("BRAINLAYER_HYBRID_MPS_POLICY", raising=False)
    else:
        monkeypatch.setenv("BRAINLAYER_HYBRID_MPS_POLICY", raw)
    monkeypatch.delenv("BRAINLAYER_HYBRID_MPS_PRESENT_IDLE_S", raising=False)
    policy = MpsPresencePolicy.from_env(user_idle_s=Idle(user_idle_s))
    assert policy.present_idle_s == 600.0
    assert policy.mps_allowed() is allowed


def test_never_and_always_modes_do_not_read_idle_time():
    # Count calls instead of raising: mps_allowed() treats a raising source as "unreadable", so an
    # exception here would be swallowed and the test could never fail.
    for mode, expected in (("never", False), ("always", True)):
        calls = []

        def counting_source():
            calls.append(mode)
            return 0.0

        policy = MpsPresencePolicy(mode=mode, present_idle_s=600, user_idle_s=counting_source)
        assert policy.mps_allowed() is expected
        assert calls == [], f"{mode} mode must not read the idle time"


def test_present_idle_threshold_env(monkeypatch):
    monkeypatch.setenv("BRAINLAYER_HYBRID_MPS_PRESENT_IDLE_S", "120")
    monkeypatch.delenv("BRAINLAYER_HYBRID_MPS_POLICY", raising=False)
    assert MpsPresencePolicy.from_env(user_idle_s=Idle(119)).mps_allowed() is True
    assert MpsPresencePolicy.from_env(user_idle_s=Idle(120)).mps_allowed() is False


def test_always_mode_is_todays_behaviour_even_when_away():
    tiers, active, _idle, _clock, _src = _tiers(user_idle_s=99999, mode="always")
    tiers.embed_texts(["p"], 16)
    assert active.loaded and active.calls[-1] == ("texts", ["p"])


def test_tiered_embedder_without_a_policy_keeps_todays_behaviour():
    active, idle = FakeModel("active"), FakeModel("idle")
    tiers = TieredEmbedder(300, active=active, idle=idle, clock=Clock())
    tiers.embed_texts(["p"], 16)
    assert active.calls[-1] == ("texts", ["p"])


# --- the probe --------------------------------------------------------------------------------


def test_probe_caches_and_never_reads_inside_the_ttl():
    reads = []
    clock = Clock()

    def reader():
        reads.append(clock.now)
        return 42.0

    probe = UserIdleProbe(reader=reader, ttl_s=5.0, clock=clock, background=False)
    assert probe() == 42.0
    clock.now += 4
    assert probe() == 42.0 + 4, "the cached reading ages with the clock"
    assert len(reads) == 1
    clock.now += 2
    probe()
    assert len(reads) == 2


def test_probe_unreadable_returns_none():
    probe = UserIdleProbe(reader=lambda: None, ttl_s=5.0, clock=Clock(), background=False)
    assert probe() is None


def test_probe_background_refresh_never_blocks_the_caller():
    import threading

    gate = threading.Event()
    clock = Clock()
    values = iter([10.0, 20.0])

    def reader():
        value = next(values)
        if value == 20.0:
            gate.wait(5)
        return value

    probe = UserIdleProbe(reader=reader, ttl_s=5.0, clock=clock, background=True)
    probe.refresh()  # synchronous first reading (helper warm-up)
    clock.now += 6
    assert probe() == pytest.approx(16.0), "stale: returns the aged last reading, refresh runs off-thread"
    gate.set()
    probe.join_refresh(5)
    assert probe() == pytest.approx(20.0)


def test_parse_hid_idle_time():
    sample = '    | |   "HIDIdleTime" = 17771157411708\n    | |   "Other" = 1\n'
    assert helper_module._parse_hid_idle_seconds(sample) == pytest.approx(17771.157411708)
    assert helper_module._parse_hid_idle_seconds("no such key") is None


def test_default_helper_factory_wires_the_presence_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_HYBRID_MPS_POLICY", "never")
    helper = HybridSearchHelper(tmp_path / "h.sock", tmp_path / "db")
    assert helper._embedder_factory == helper._default_embedder_factory
    built = helper._default_embedder_factory(300, active=FakeModel("active"), idle=FakeModel("idle"))
    assert isinstance(built.presence, MpsPresencePolicy) and built.presence.mode == "never"
    built.embed_texts(["p"], 16)
    assert not built.active.loaded


# --- Codex r1 on #1992: the away release must not wait for an accept-timeout gap -------------


def _short_socket_path():
    import tempfile
    import uuid
    from pathlib import Path

    return Path(tempfile.gettempdir()) / f"bl-mps-{uuid.uuid4().hex[:8]}.sock"


def test_away_release_runs_between_continuous_requests_through_the_real_serve_loop(tmp_path, monkeypatch):
    """An index pass sends passages back to back, so the accept loop never times out.

    With MPS loaded and the user gone, the copy must still be released between two completed
    requests (never while one holds the embedder), using only the cached presence reading.
    """
    import json
    import socket
    import threading
    import time

    # No accept-timeout gap can occur during this test: only the between-requests path can release.
    monkeypatch.setattr(helper_module, "_ACCEPT_TIMEOUT_SECONDS", 30.0)

    in_request = threading.Event()
    unloads_during_request = []

    class Model(FakeModel):
        def embed_texts(self, texts, batch_size=64, *, between_steps=None):
            in_request.set()
            try:
                return super().embed_texts(texts, batch_size)
            finally:
                in_request.clear()

        def unload(self):
            unloads_during_request.append(in_request.is_set())
            return super().unload()

    source = Idle(5)
    reads = []

    def reader():
        reads.append(source.seconds)
        return source.seconds

    # A real probe whose cache never goes stale here: every request must use the cached reading.
    probe = UserIdleProbe(reader=reader, ttl_s=1e9, clock=Clock(), background=False)
    policy = MpsPresencePolicy(mode="auto", present_idle_s=600, user_idle_s=probe)
    active, idle = Model("active"), Model("idle")
    tiers = TieredEmbedder(300, active=active, idle=idle, clock=Clock(), presence=policy)

    sock_path = _short_socket_path()
    helper = HybridSearchHelper(sock_path, tmp_path / "brain.db")

    def warm():
        tiers.warm()  # takes the first presence reading, outside any request
        helper._embedder = tiers
        helper._ready = True

    helper.warm = warm  # type: ignore[method-assign]
    helper._keep_warm_if_due = lambda: None  # type: ignore[method-assign]
    helper._publish_embed_pointer = lambda: None  # type: ignore[method-assign]
    server = threading.Thread(target=helper.serve_forever, daemon=True)
    server.start()

    def connect():
        # The socket path exists after bind() but before listen(), so a connect can be refused
        # briefly at startup: retry until a bounded deadline, then fail loudly.
        deadline = time.monotonic() + 5.0
        while True:
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.settimeout(5)
            try:
                client.connect(str(sock_path))
                return client
            except (FileNotFoundError, ConnectionRefusedError):
                client.close()
                if time.monotonic() >= deadline:
                    raise
                threading.Event().wait(0.01)

    def call(payload):
        with connect() as client:
            client.sendall(json.dumps(payload).encode() + b"\n")
            data = b""
            while not data.endswith(b"\n"):
                chunk = client.recv(65536)
                if not chunk:
                    break
                data += chunk
        return json.loads(data)

    try:
        # Present: a passage batch loads the MPS copy (today's path).
        assert call({"method": "embed_passages", "texts": ["present"], "batch_size": 16})["ok"]
        assert active.loaded

        # The person leaves; an index pass keeps the helper busy with back-to-back batches.
        source.seconds = 3600
        probe.refresh()  # stands in for the probe's background refresh
        for i in range(20):
            response = call({"method": "embed_passages", "texts": [f"away {i}"], "batch_size": 16})
            assert response["ok"] and response["count"] == 1
        assert idle.calls[-1] == ("texts", ["away 19"]), "away batches encode on the CPU tier"
        assert not active.loaded, "the MPS copy must be released between continuous requests"
        assert active.unloads == 1
        assert unloads_during_request == [False], "never released while a request holds the embedder"
        status = call({"method": "status"})
        assert status == {"ok": True, "ready": True, "rerank": {"state": "absent"}}
        assert reads == [5, 3600], "requests read only the cached presence, never the system probe"
    finally:
        helper.stop()
        # Wake the 30 s accept so the loop sees the stop. No reply is expected: a stopping loop may
        # close this connection unanswered, so read nothing back.
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as waker:
                waker.settimeout(1)
                waker.connect(str(sock_path))
        except OSError:
            pass
        server.join(timeout=5)
        assert not server.is_alive()


def test_invalid_present_idle_env_warns_and_uses_the_default(monkeypatch, caplog):
    monkeypatch.delenv("BRAINLAYER_HYBRID_MPS_POLICY", raising=False)
    for bad in ("soon", "-5", "0", "nan"):
        monkeypatch.setenv("BRAINLAYER_HYBRID_MPS_PRESENT_IDLE_S", bad)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=helper_module.LOGGER.name):
            policy = MpsPresencePolicy.from_env(user_idle_s=Idle(10))
        assert policy.present_idle_s == 600.0
        assert any("BRAINLAYER_HYBRID_MPS_PRESENT_IDLE_S" in r.getMessage() for r in caplog.records), bad
