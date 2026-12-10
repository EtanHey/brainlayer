"""The search canary fails loudly when the helper answered without a query vector.

Before 10 Dec 2026 an embedding model that could not load turned every hybrid search into an
FTS-only answer (`fallback_reason: embed_error:<Class>`) and the canary still passed. The helper
now idles on a CPU copy and reloads weights on demand, so a broken model must be visible: the
canary goes red (search check) without a heal, since restarting BrainBar cannot fix a model.
"""

from __future__ import annotations

import pytest

import brainlayer.health_check as health
from tests.test_stability_health_check import _clock_at, _make_db, _ps_output_stub


def _response(search_mode="hybrid", reason=None, text_notice=False):
    structured = {"total": 1, "results": [{"chunk_id": "c1"}], "search_mode": search_mode}
    if reason:
        structured["fallback_reason"] = reason
    text = "<brain_search>\n- ID: c1\n</brain_search>"
    if text_notice and reason:
        text += f"\nSearch mode: FTS fallback ({reason}); vector embedding was skipped."
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [{"type": "text", "text": text}], "structuredContent": structured},
    }


@pytest.mark.parametrize(
    "response,expected",
    [
        (_response(), None),
        (_response("fts_fallback", "embed_timeout"), None),
        (_response("fts_fallback", "embed_busy"), None),
        (_response("fts_fallback", "embed_error:OSError"), "embed_error:OSError"),
        (_response("fts_fallback", "embed_error:RuntimeError", text_notice=True), "embed_error:RuntimeError"),
    ],
)
def test_embed_failure_is_read_from_structured_content(response, expected):
    text = response["result"]["content"][0]["text"]
    assert health._canary_embed_failure(text, response["result"]) == expected


def test_embed_failure_is_read_from_the_brainbar_notice_alone():
    text = "results...\nSearch mode: FTS fallback (embed_error:OSError); vector embedding was skipped."
    assert health._canary_embed_failure(text, {}) == "embed_error:OSError"


def test_canary_without_vectors_is_red_and_not_healed(tmp_path):
    db = tmp_path / "brain.db"
    _make_db(db, total=3, vector_rows=3)
    commands = []

    def runner(args):
        commands.append(args)
        import subprocess

        return subprocess.CompletedProcess(args, 0, "pid = 123" if args[:2] == ["launchctl", "print"] else "S", "")

    config = health.HealthCheckConfig(db_path=db, state_path=tmp_path / "state", heal=True)
    result = health.run_health_check(
        config,
        ps_output_fn=_ps_output_stub(""),
        socket_request_fn=lambda *_: _response("fts_fallback", "embed_error:OSError"),
        command_runner=runner,
        now_fn=_clock_at(25),
    )
    assert result.canary_ok is False
    assert result.canary_status == "embed_failed"
    assert "brain_search_canary_embed_failed" in [issue.code for issue in result.issues]
    assert not any("brainbar-daemon" in action for action in result.actions)
    assert not any(args[:2] == ["launchctl", "kickstart"] and "brainbar-daemon" in args[-1] for args in commands)


def test_healthy_hybrid_canary_still_passes(tmp_path):
    db = tmp_path / "brain.db"
    _make_db(db, total=3, vector_rows=3)
    config = health.HealthCheckConfig(db_path=db, state_path=tmp_path / "state", heal=False)
    result = health.run_health_check(
        config,
        ps_output_fn=_ps_output_stub(""),
        socket_request_fn=lambda *_: _response(),
        now_fn=_clock_at(25),
    )
    assert result.canary_ok is True and result.canary_status == "results"
