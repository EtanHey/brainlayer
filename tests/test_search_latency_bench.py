import json
import sys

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
        assert ready and msg["params"]["name"]=="brain_search"
        if mode=="stall" and i==2: time.sleep(10)
        meta={"s":"h"}
        if mode!="old": meta["ms"]={"t":i,"e":1,"c":1,"private":42}
        if i in (3,4): meta.update(s="l",why="helper_busy" if i==3 else "empty_results")
        result={"_meta":meta,"content":[{"text":"private - 0 of 0 shown" if i==4 else "private"}]}
        if i==5: result={"isError":True}
        if i==6: result["structuredContent"]={"search_mode":"fts_fallback"}
    print(json.dumps({"id":i,"result":result}),flush=True)
"""


@pytest.fixture(autouse=True)
def no_probe(monkeypatch):
    monkeypatch.setattr(bench, "probe", lambda *_: "")


def test_latency_groups():
    assert len({q["id"] for q in bench.QUESTIONS}) == len(bench.QUESTIONS) == 50
    report = bench.run(1, 2, 5, [sys.executable, "-c", FAKE, "new"])
    assert not report["partial"]
    assert report["first"]["cached"]
    assert report["errors"] == report["empty"] == 1
    groups = report["summary"]
    assert groups["helper"]["t"] == {"n": 45, "p50": 28, "p95": 48, "max": 50}
    assert groups["helper_busy"]["t"]["n"] == groups["empty_results"]["t"]["n"] == 1
    assert groups["embed_fallback"]["t"]["n"] == 1
    assert "private" not in json.dumps(report)


def test_old_bridge():
    report = bench.run(2, 2, 5, [sys.executable, "-c", FAKE, "old"])
    assert report["version"] == "1.6.29"
    assert report["stages"] == "unavailable"
    assert len(report["rows"]) == 100
    assert report["summary"]["helper"]["e2e"]["n"] == 95


@pytest.mark.parametrize("timeout,limit", [(0.5, 4), (4, 0.5)])
def test_partial(timeout, limit):
    report = bench.run(1, timeout, limit, [sys.executable, "-c", FAKE, "stall"])
    assert report["partial"] and report["stop"] == "TimeoutError"
    assert len(report["rows"]) == 1 and report["errors"] == 1
    assert "private" not in json.dumps(report)
