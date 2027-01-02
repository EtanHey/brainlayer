"""Exercise the public CLI through a process speaking the bridge protocol. No user corpus."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import search_profile
from scripts import search_latency_bench as bench

# Last six requests are deliberately empty. The router retries an empty helper
# result locally and returns text only. Three other requests did find local hits on main.
BRIDGE = r"""
import json,sys,time
mode=sys.argv[1]
for line in sys.stdin:
    request=json.loads(line)
    if "id" not in request:
        assert request["method"]=="notifications/initialized"
        ready=True
        continue
    i=request["id"]
    if mode=="deadline":
        with open(sys.argv[0]+".received","a") as log:
            print(i,file=log)
    if i==0:
        result={"serverInfo":{"gitCommit":"a"*40, "version":"1.6.31"}}
    else:
        params=request["params"]
        assert ready and params["name"]=="brain_search" and params["_meta"]=={"brainlayer/timing":True}
        assert set(params["arguments"]) <= {"query","project","tag"}
        ms=dict.fromkeys("wekvfrhgpu",0)
        ms.update(t=1,k=1)
        meta={"s":"h","ms":ms,"d":"cpu","i":"away","b":0}
        if mode.startswith("flat_"):
            meta["f"]="load" if i==1 else "reuse"
            if mode=="flat_invalid" and i==2: meta["f"]=["private"]
            if mode=="flat_missing" and i==29: meta.pop("f")
            if mode=="flat_fallback" and i==2: meta["f"]="fallback"
            if mode=="flat_control" and i==45: meta["f"]="fallback"
        data={"total":1,"results":[{"chunk_id":"private"}],"search_mode":"hybrid"}
        hit='## "fixture" 1/1\nlegend\n- ID: private|1|fixture\nP: private'
        empty='## Search results for "fixture" - 0 of 0 shown\n\nNo results found.'
        result={"_meta":meta,"structuredContent":data,"content":[{"type":"text","text":hit}]}
        if i==29:
            result.pop("structuredContent")
            result["content"][0]["text"]="## Recall: fixture\n\n### Related Knowledge\n- private"
            if mode=="file_miss": result["content"][0]["text"]="No recall data found for 'fixture'."
            if mode=="file_unknown": result["content"][0]["text"]="private"
            if mode=="file_error": result["content"][0]["text"]="File timeline error: private\n"+result["content"][0]["text"]
            if mode=="file_quote": result["content"][0]["text"]+=" No recall data found for 'fixture'."
        if (i>=45 and mode!="invented") or (mode=="main_routes" and i in (6,41,44)) or (mode=="lost_match" and i==2):
            meta.update(s="l",why="empty_results")
            ms.update(l=1,t=2)
            result.pop("structuredContent")
            if i>=45: result["content"][0]["text"]=empty
        if i==45:
            if mode=="busy": meta["why"]="helper_busy"
            if mode=="budget": meta["why"]="budget_exceeded"
            if mode=="interrupted_control": meta["x"]=1
            if mode=="no_route": meta.pop("why")
            if mode=="no_local": ms.pop("l"); ms["t"]=1
            if mode=="no_embed": ms.pop("e")
            if mode=="no_retry": meta.pop("b")
            if mode=="no_idle": meta.pop("i")
            if mode=="no_device": meta.pop("d")
            if mode=="missing_stage": ms.pop("v")
            if mode=="wrong_total": ms["t"]=1
            if mode=="cached_control": ms["c"]=1
            if mode=="extra_block": result["content"].append({"type":"text","text":hit})
            if mode=="unknown_control": meta.pop("s")
            if mode=="wrong_control": meta["why"]="helper_error"
            if mode=="no_cache": ms.pop("h")
            if mode=="no_text": result["content"]=[]
            if mode=="bad_cache": ms["c"]=False
            if mode=="error_control": result["isError"]=True
            if mode=="rpc_error":
                print(json.dumps({"id":i,"error":{"message":"private"}}),flush=True)
                continue
            if mode=="local_hit": result["content"][0]["text"]=hit
            if mode=="contradiction": result["structuredContent"]=data
            if mode=="appended_hit": result["content"][0]["text"]+="\n- ID: private"
            if mode=="timeout": time.sleep(10)
            if mode=="partial": break
        if mode=="named_stages":
            ms.update(s=0.1,q=0.2,n=0.3)
            ms["t"]+=0.6
        if mode=="warm": ms["c"]=1
        if i==1:
            if mode=="empty": data.update(total=0,results=[])
            if mode=="quoted_empty": result["content"][0]["text"]+=" quotes "+empty
            if mode=="empty_envelope": result["content"][0]["text"]=empty
            if mode=="silent": result.pop("structuredContent")
            if mode=="local": meta.update(s="l",why="helper_busy")
            if mode=="unknown": meta.pop("s")
            if mode=="missing": ms.pop("v")
            if mode=="device": meta.pop("d")
            if mode=="error": result.update(isError=True)
            if mode=="fallback": data.update(search_mode="fts_fallback",fallback_reason="embed_timeout")
            if mode=="session": data.update(degraded=True,session_enrichment_degraded=True)
            if mode=="kg": data.update(kg_degraded=True)
            if mode=="interrupt": meta["x"]=1
            if mode=="overlap": ms["o"]=1
            if mode=="fake_hit": data.update(results=[{}])
            if mode=="missing_total": data.pop("total")
            if mode=="silent_text": result["content"]=[]
            if mode=="empty_text": result["content"][0]["text"]="No results found."
            if mode=="different_total": data.update(total=2)
            if mode=="present": meta["i"]="present"
            if mode=="wrong_detail": data.update(search_mode="other", entity="fixture")
    print(json.dumps({"id":i,"result":result}),flush=True)
"""


def invoke(monkeypatch, capsys, tmp_path, mode):
    bridge = tmp_path / "bridge"
    bridge.write_text(f"#!{sys.executable}\nimport sys\nsys.argv.append({mode!r})\n" + BRIDGE)
    bridge.chmod(0o700)
    monkeypatch.setattr(bench, "BRIDGE", str(bridge))
    monkeypatch.setattr(bench, "probe", lambda *args: "other" if mode == "wrong_chip" else "Apple M4 Max")
    monkeypatch.setattr(bench, "snapshot", lambda: {"idle_s": None if mode == "idle_unknown" else 1200.0})
    argv = ["bench", "--ratchet", ("b" if mode == "wrong_sha" else "a") * 40]
    if mode == "timeout":
        argv.extend(["--timeout", "0.5"])
    if mode == "deadline":
        argv.extend(["--limit", "60"])
    monkeypatch.setattr(sys, "argv", argv)
    if mode == "workload":
        monkeypatch.setattr(bench, "QUESTIONS", list(reversed(bench.QUESTIONS)))
    if mode in ("slow", "tail", "boundary", "masked"):
        # A slower median in the frozen 40 must fail even if three recovered
        # answers make the 43-answer headline faster. No real sleeps.
        matched = [i for i in range(2, 45) if i not in (6, 41, 44)]
        elapsed = dict.fromkeys(range(1, 51), 10)
        slow = {"slow": 40, "tail": 3, "boundary": 2, "masked": 21}[mode]
        elapsed.update(dict.fromkeys(matched[:slow], 4000 if mode != "masked" else 3400))
        clock = iter([0, 0] + [t for i, ms in elapsed.items() for t in (i * 5, i * 5, i * 5 + ms / 1000)])
        monkeypatch.setattr(bench, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    code = bench.main()
    captured = capsys.readouterr()
    assert "private" not in captured.out + captured.err
    return code, json.loads(captured.out)


@pytest.mark.parametrize("completed", [0, 44], ids=["after-initialize", "before-first-control"])
def test_session_deadline_before_send(monkeypatch, capsys, tmp_path, completed):
    # Session start, initialize, then start/admission/reply for each successful search.
    clock = iter([0, 0] + [t for i in range(completed) for t in (i, i + 0.125, i + 0.25)])
    monkeypatch.setattr(bench, "time", SimpleNamespace(monotonic=lambda: next(clock, 60)))
    code, report = invoke(monkeypatch, capsys, tmp_path, "deadline")

    received = (tmp_path / "bridge.received").read_text().splitlines()
    assert received == [str(i) for i in range(completed + 1)]  # RPC 0 is initialization.
    assert code == 1 and report["partial"] and report["errors"] == 1
    assert report["stop"] == "TimeoutError" and report["stopped_at"] == bench.QUESTIONS[completed]["id"]
    assert report["ratchet"]["status"] == "RED" and report["ratchet"]["comparison"] == "INCOMPARABLE"
    assert report["attempted"] == len(report["rows"]) == completed
    assert report["unattempted"] == 50 - completed
    assert "failed_attempt" not in report
    assert report["routes"] == ({"helper": completed} if completed else {})
    assert report["invalid_controls"] == report["expected_empty"] == 0
    assert report["missing_stages"] == dict.fromkeys(bench.REQUIRED, 0)
    assert report["missing_observations"] == {"device": 0, "presence": 0, "retry": 0}
    if completed:
        assert report["all"]["e2e"]["p50"] == 250


def test_quoted_empty_envelope_is_a_helper_answer(monkeypatch, capsys, tmp_path):
    code, report = invoke(monkeypatch, capsys, tmp_path, "quoted_empty")
    first = report["first"]
    assert first["route"] == "helper" and first["outcome"] == "helper_answer"
    assert first["results"] == 1 and not first["empty"]
    assert report["unexpected_empty"] == 0 and report["empty"] == report["expected_empty"] == 6
    assert code == 0 and report["ratchet"]["status"] == "GREEN"


@pytest.mark.parametrize("mode", ["flat_ok", "flat_invalid", "flat_missing", "flat_fallback", "flat_control", "ok"])
def test_flat_evidence_is_separate_from_durations_and_baseline(monkeypatch, capsys, tmp_path, mode):
    code, report = invoke(monkeypatch, capsys, tmp_path, mode)
    gate = report["ratchet"]
    native = mode in ("flat_fallback", "flat_control")
    unknown = 50 if mode == "ok" else int(mode in ("flat_invalid", "flat_missing"))
    loads = int(mode != "ok")
    assert report["flat_counts"] == {
        "load": loads,
        "reuse": 50 - unknown - loads - int(native),
        "fallback": int(native),
        "unknown": unknown,
    }
    assert report["first"]["flat"] == ("load" if loads else "unknown")
    assert report["rows"][1]["ms"]["f"] == 0
    assert gate["matched"]["n"] == 40 and report["expected_empty"] == 6
    assert gate["flat_comparison"] == ("GREEN" if mode == "flat_ok" else "INCOMPARABLE")
    assert gate["comparison"] == ("INCOMPARABLE" if native else "GREEN")
    assert code == int(native)


@pytest.mark.parametrize("mode", ["ok", "named_stages"])
def test_optional_stages_count_toward_the_router_total(monkeypatch, capsys, tmp_path, mode):
    code, report = invoke(monkeypatch, capsys, tmp_path, mode)
    assert code == 0 and report["ratchet"]["status"] == "GREEN"
    assert all(row["observed"] for row in report["rows"])
    named = {key: stage["p50"] for key, stage in report["all"].items() if key in "sqn"}
    assert named == ({"s": 0.1, "q": 0.2, "n": 0.3} if mode == "named_stages" else {})


def test_bench_and_router_know_every_helper_stage():
    letters = set(search_profile._KEYS.values())
    router = Path("brain-bar/Sources/BrainBar/SearchProfileLogger.swift").read_text()
    allowed = re.search(r"for key in \[([^]]+)\] where helper", router)[1]
    assert letters == set(re.findall(r'"(\w)"', allowed))
    assert letters <= set(bench.STAGES)


@pytest.mark.parametrize("mode", ["ok", "boundary", "main_routes", "invented", "file_quote"])
def test_control_contract(monkeypatch, capsys, tmp_path, mode):
    code, report = invoke(monkeypatch, capsys, tmp_path, mode)
    passed = mode in ("ok", "boundary", "file_quote")
    assert code == (0 if passed else 1)
    gate = report["ratchet"]
    assert gate["status"] == ("GREEN" if passed else "RED")
    assert report["attempted"] == report["all"]["e2e"]["n"] == 50
    assert report["first"] == report["rows"][0]
    assert report["empty"] == report["expected_empty"] == (0 if mode == "invented" else 6)
    if mode == "invented":
        assert gate["health"] == "RED" and gate["comparison"] == "INCOMPARABLE"
        assert report["invalid_controls"] == 6
        assert report["summary"]["helper"]["e2e"]["n"] == 43
        return
    assert gate["matched"]["n"] == 40 and gate["comparison"] == "GREEN"
    assert report["summary"]["helper"]["e2e"]["n"] == (43 if passed else 40)
    assert report["routes"]["empty_results"] == (6 if passed else 9)
    assert report["local_answers"] == (0 if passed else 3)
    assert gate["health"] == ("GREEN" if passed else "DEGRADED")
    assert report["rows"][28]["results"] == 1


@pytest.mark.parametrize(
    "mode",
    [
        "busy",
        "budget",
        "interrupted_control",
        "no_route",
        "no_local",
        "no_embed",
        "no_retry",
        "no_idle",
        "no_device",
        "missing_stage",
        "wrong_total",
        "cached_control",
        "extra_block",
        "unknown_control",
        "wrong_control",
        "no_cache",
        "no_text",
        "bad_cache",
        "error_control",
        "rpc_error",
        "local_hit",
        "contradiction",
        "appended_hit",
        "timeout",
        "partial",
    ],
)
def test_control_requires_complete_miss(monkeypatch, capsys, tmp_path, mode):
    code, report = invoke(monkeypatch, capsys, tmp_path, mode)
    assert code == 1 and report["ratchet"]["status"] == "RED"
    assert report["ratchet"]["comparison"] == "INCOMPARABLE"
    if mode in ("timeout", "partial"):
        assert report["attempted"] == 45 and report["unattempted"] == 5
        assert report["flat_counts"]["unknown"] == report["attempted"]
        assert report["failed_attempt"]["route"] == ("timeout" if mode == "timeout" else "error")
        assert report["errors"] == 1 and sum(report["routes"].values()) == 45
        assert report["expected_empty"] == 0 and report["invalid_controls"] == 1
        assert report["missing_stages"]["k"] == 1
        assert report["missing_observations"]["retry"] == 1
    else:
        assert report["expected_empty"] == 5 and report["invalid_controls"] == 1
        if mode in ("busy", "budget", "interrupted_control"):
            assert report["empty"] == 6  # Still an empty reply, but no credit.
        if mode in ("no_device", "no_idle", "no_retry"):
            assert sum(report["missing_observations"].values()) == 1


@pytest.mark.parametrize(
    "mode",
    [
        "warm",
        "empty",
        "silent",
        "local",
        "unknown",
        "missing",
        "device",
        "error",
        "fallback",
        "session",
        "kg",
        "interrupt",
        "wrong_sha",
        "wrong_chip",
        "workload",
        "slow",
        "tail",
        "masked",
        "lost_match",
        "file_miss",
        "file_unknown",
        "file_error",
        "overlap",
        "fake_hit",
        "missing_total",
        "silent_text",
        "empty_text",
        "empty_envelope",
        "different_total",
        "present",
        "wrong_detail",
        "idle_unknown",
    ],
)
def test_unhealthy_or_incomparable_run(monkeypatch, capsys, tmp_path, mode):
    code, report = invoke(monkeypatch, capsys, tmp_path, mode)
    assert code == 1 and report["ratchet"]["status"] == "RED"
    gate = report["ratchet"]
    if mode in ("slow", "tail", "masked"):
        assert gate["comparison"] == "RED" and gate["health"] == "GREEN"
        if mode == "masked":
            assert gate["matched"]["p50"] == 3400 and gate["headline"]["p50"] == 10
        if mode == "tail":
            assert gate["matched"]["p50"] == 10 and gate["matched"]["p95"] == 4000
    else:
        assert gate["comparison"] == "INCOMPARABLE"
    if mode in ("empty", "file_miss", "silent_text", "empty_text", "empty_envelope"):
        assert report["empty"] == 7 and report["unexpected_empty"] == 1
    if mode == "local":
        assert report["routes"]["helper_busy"] == 1
    if mode == "session":
        assert report["routes"]["session_enrichment_degraded"] == 1
