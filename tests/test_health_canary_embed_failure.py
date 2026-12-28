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


@pytest.fixture
def probe(tmp_path):
    import json
    import subprocess

    db = tmp_path / "brain.db"
    _make_db(db, total=3, vector_rows=3)
    config = health.HealthCheckConfig(
        db_path=db, state_path=tmp_path / "state", badge_state_path=tmp_path / "badge", heal=True
    )
    commands = []

    def runner(args):
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, "pid = 123" if args[:2] == ["launchctl", "print"] else "S", "")

    minutes = iter(range(5, 60, 5))

    def tick(reason, *, cut=None, rows=True):
        response = _response()
        result = response["result"]
        del result["structuredContent"]
        route = {"s": "l", "why": reason, "note": "private"}
        if cut:
            route["cut"] = cut
        if not rows:
            result["content"][0]["text"] = "Search stopped early"
        if reason is not None:
            result["_meta"] = {"s": "h"} if reason == "served" else route

        def request(*_):
            if reason == "transport":
                raise ConnectionError("offline")
            return response

        config.heal = reason != "transport"
        check = health.run_health_check(
            config,
            ps_output_fn=_ps_output_stub(""),
            socket_request_fn=request,
            command_runner=runner,
            now_fn=_clock_at(next(minutes)),
        )
        state = json.loads(config.state_path.read_text())
        badge = json.loads(config.badge_state_path.read_text())
        search = next(item for item in badge["verdict"]["checks"] if item["name"] == "search")
        assert search["state"] == state["verdict"]["checks"]["search"]["state"]
        issues = [issue for issue in check.issues if issue.code.startswith("brain_search_canary")]
        assert "private" not in search["note"]
        assert search["context_codes"] == sorted(issue.code for issue in issues)
        return check, issues, search, state.get("canary_helper_failures", 0)

    yield tick
    assert not any(
        args[0] in ("kill", "pkill") or "kickstart" in args and "brainbar-daemon" in args[-1] for args in commands
    )


def test_repeated_helper_errors_keep_search_live_and_recover(probe):
    for n in range(1, 4):
        check, issues, search, count = probe("helper_error")
        assert check.canary_ok and check.canary_result_count == 1
        assert search["fails"] == 0 and count == n
        assert search["state"] == ("amber" if n == 3 else "green")
        if n < 3:
            assert not issues and not search["note"] and check.canary_status == "results"
        else:
            assert len(issues) == 1
            assert issues[0].code == "brain_search_canary_helper_failed"
            assert issues[0].severity == "critical"
            assert "BrainBar answered" in issues[0].message and issues[0].message in search["note"]
    assert probe("helper_error")[2]["since"] == search["since"]
    _, issues, search, count = probe("helper_busy")
    assert not issues and search["state"] == "green" and count == 4
    assert probe("helper_error")[1]
    assert probe("served")[3] == 0
    assert not probe("helper_error")[1]


def test_restart_between_failures_does_not_hide_a_crashing_helper(probe):
    for n in (1, 2):
        assert probe("helper_error")[3] == n
        assert probe("not_ready")[3] == n
    assert probe("helper_error")[1]


def test_neutral_responses_hold_without_alerting(probe):
    probe("helper_error")
    for reason in (None, [], "helper_updating", "budget_exceeded", "helper_busy", "helper_not_eligible"):
        _, issues, search, count = probe(reason)
        assert not issues and count == 1 and search["state"] == "green"
    assert probe("transport")[3] == probe("transport")[3] == 1
    _, issues, search, count = probe("helper_error")
    assert not issues and count == 2 and search["fails"] == 0 and search["state"] != "red"


@pytest.mark.parametrize("cut", ["database_error", "time_limit"])
def test_cut_without_rows_is_not_an_answer(probe, cut):
    probe("helper_error")
    probe("helper_error")
    check, issues, search, count = probe("helper_error", cut=cut, rows=False)
    assert not check.canary_ok and check.canary_result_count == 0 and count == 3
    assert search["fails"] == 1 and "BrainBar answered" not in search["note"]
    assert {i.code for i in issues} == {"brain_search_canary_failed", "brain_search_canary_helper_failed"}


@pytest.mark.parametrize(
    "route",
    [
        None,
        [],
        "helper_error",
        1,
        {},
        {"s": "l"},
        {"why": "helper_error"},
        {"s": ["l"], "why": "helper_error"},
        {"s": "l", "why": ["helper_error"]},
        {"s": "h", "why": "helper_error"},
        {"s": "h"},
        *(
            {"s": "l", "why": why}
            for why in (
                "helper_no_limits",
                "empty_results",
                "not_ready",
                "helper_updating",
                "helper_busy",
                "budget_exceeded",
                "helper_not_eligible",
                "helper_error:private",
            )
        ),
    ],
)
def test_only_an_explicit_local_helper_error_counts(route):
    state = {"canary_helper_failures": 2}
    assert health._canary_helper_streak(state, route) == 0
    served = isinstance(route, dict) and (
        route.get("s") == "h" or route.get("why") in ("empty_results", "helper_no_limits")
    )
    assert state.get("canary_helper_failures", 0) == (0 if served else 2)
