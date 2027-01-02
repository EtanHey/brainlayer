import json
import sys
from types import SimpleNamespace

import pytest

from scripts import search_latency_bench as bench

FAKE = """
import sys,json,time
mode=sys.argv[1]
for line in sys.stdin:
    msg=json.loads(line)
    if msg["method"]=="notifications/initialized":
        ready=True
        continue
    i=msg["id"]
    if not i:
        result={"serverInfo":{"version":"1.6.29","gitCommit":"abc123"}}
    else:
        assert msg["params"]["_meta"] == {"brainlayer/timing": True}
        assert ready and msg["params"]["name"]=="brain_search"
        if mode=="stall" and i==2: time.sleep(10)
        meta={"s":"h"}
        if mode=="router_only": meta["ms"]={"t":i}
        elif mode!="old":
            meta["ms"]={"t":i,"h":0,"e":1,"private":42}
            if i<=10 or i>50 or mode=="warm": meta["ms"]["c"]=1
        if i in (3,4): meta.update(s="l",why="helper_busy" if i==3 else "empty_results")
        result={"_meta":meta,"content":[{"text":"private - 0 of 0 shown" if i==4 else "private"}]}
        if i==5: result={"isError":True}
        if i==6: result["structuredContent"]={"search_mode":"fts_fallback"}
    print(json.dumps({"id":i,"result":result}),flush=True)
"""


@pytest.fixture(autouse=True)
def no_probe(monkeypatch):
    monkeypatch.setattr(bench, "probe", lambda *_: "")


def test_latency_groups(monkeypatch):
    # Deadline, initialize, then start/deadline/end per RPC. Elapsed ms equals the id.
    clock = iter([0, 0] + [t for i in range(1, 51) for t in (i, i, i + i / 1000)])
    monkeypatch.setattr(bench, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    assert len({q["id"] for q in bench.QUESTIONS}) == len(bench.QUESTIONS) == 50
    report = bench.run(1, 2, 60, [sys.executable, "-c", FAKE, "new"])
    assert not report["partial"]
    assert report["first"]["cached"]
    assert report["errors"] == report["empty"] == 1
    groups = report["summary"]
    assert groups["helper"]["t"] == {"n": 40, "p50": 30, "p95": 48, "max": 50}
    assert groups["helper"]["e2e"] == groups["helper"]["t"]
    assert groups["helper_cached"]["t"] == {"n": 5, "p50": 8, "p95": 10, "max": 10}
    assert groups["helper_busy"]["t"]["n"] == groups["empty_results"]["t"]["n"] == 1
    assert groups["embed_fallback"]["t"]["n"] == 1
    assert "private" not in json.dumps(report)


def test_router_total_without_helper_timing():
    report = bench.run(1, 2, 5, [sys.executable, "-c", FAKE, "router_only"])
    assert report["headline"]["uncached"] == 0
    assert report["summary"]["helper_unknown_cache"]["t"]["n"] == 45


def test_old_bridge():
    report = bench.run(2, 2, 5, [sys.executable, "-c", FAKE, "old"])
    assert report["version"] == "1.6.29"
    assert report["stages"] == "unavailable"
    assert len(report["rows"]) == 100
    assert report["summary"]["helper_unknown_cache"]["e2e"]["n"] == 95
    assert report["headline"]["uncached"] == 0


@pytest.mark.parametrize("mode,n", [("new", 40), ("warm", 0)])
def test_repeated_pass_headline(mode, n):
    report = bench.run(2, 2, 5, [sys.executable, "-c", FAKE, mode])
    assert report["headline"]["uncached"] == n
    assert report["headline"]["cached"] == 95 - n
    assert report["headline"]["status"] == ("available" if n else "too few uncached answers")


def test_thin_headline(monkeypatch, capsys):
    summary = {"helper": {"e2e": bench.stats([123.456] * 19)}}
    report = dict(
        summary=summary, headline=bench.headline(summary), stages="available", partial=False, errors=0, empty=0
    )
    monkeypatch.setattr(bench, "run", lambda *_: report)
    monkeypatch.setattr(sys, "argv", ["bench"])
    assert bench.main() == 0
    output = capsys.readouterr()
    assert "too few uncached answers" in output.err and "123.456" not in output.err
    assert json.loads(output.out)["headline"]["uncached"] == 19


@pytest.mark.parametrize("timeout,limit", [(0.5, 4), (4, 0.5)])
def test_partial(timeout, limit):
    report = bench.run(1, timeout, limit, [sys.executable, "-c", FAKE, "stall"])
    assert report["partial"] and report["stop"] == "TimeoutError"
    assert len(report["rows"]) == 1 and report["errors"] == 1
    assert "private" not in json.dumps(report)
