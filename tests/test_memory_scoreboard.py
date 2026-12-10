"""Parsers of scripts/memory_scoreboard.py against captured footprint/top/lsof/vm_stat output.

No live processes: every input is a fixture under tests/fixtures/memory_scoreboard/.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "memory_scoreboard.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "memory_scoreboard"

_spec = importlib.util.spec_from_file_location("memory_scoreboard", SCRIPT)
assert _spec and _spec.loader
msb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(msb)


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


@pytest.mark.parametrize(
    ("text", "mb"),
    [
        ("2747 MB", 2747.0),
        ("8928 KB", 8928 / 1024),
        ("0 B", 0.0),
        ("475M", 475.0),
        ("1.5G", 1536.0),
        ("986K+", 986 / 1024),
        ("garbage", None),
    ],
)
def test_size_to_mb(text, mb):
    assert msb.size_to_mb(text) == pytest.approx(mb) if mb is not None else msb.size_to_mb(text) is None


@pytest.mark.parametrize(
    ("etime", "seconds"),
    [
        ("00:30", 30),
        ("35:46", 35 * 60 + 46),
        ("10:34:36", 10 * 3600 + 34 * 60 + 36),
        ("01-04:50:11", 28 * 3600 + 50 * 60 + 11),
    ],
)
def test_parse_elapsed(etime, seconds):
    assert msb.parse_elapsed(etime) == seconds


def test_footprint_helper_on_mps():
    fp = msb.parse_footprint(fixture("footprint_helper_mps.txt"))
    assert fp["footprint_mb"] == 2778.0
    assert fp["footprint_lifetime_peak_mb"] == 3140.0
    assert fp["ioaccel_graphics_mb"] == 2057.0
    # The plain "IOAccelerator" row (64 KB) must not be read as the graphics row.
    assert msb.embedder_evidence(fp["ioaccel_graphics_mb"], []) == "metal=2057MB"


def test_footprint_hotlane_on_cpu():
    fp = msb.parse_footprint(fixture("footprint_hotlane_cpu.txt"))
    assert fp["footprint_mb"] == 938.0
    assert fp["ioaccel_graphics_mb"] < msb.MPS_EMBEDDER_MB
    # CPU weights live in clean file-backed pages, outside phys_footprint.
    assert fp["mapped_file_clean_mb"] == 1178.0
    assert msb.embedder_evidence(fp["ioaccel_graphics_mb"], []) is None


def test_footprint_empty_output_means_process_gone():
    assert msb.parse_footprint("")["footprint_mb"] is None


def test_top_rows():
    rows = msb.parse_top(fixture("top_two_pids.txt"))
    assert set(rows) == {93070, 35052}
    assert rows[93070]["mem_mb"] == 2778.0
    assert rows[93070]["compressed_mb"] == 692.0
    assert rows[35052]["compressed_mb"] == 341.0


def test_lsof_hotlane():
    out = msb.parse_lsof(fixture("lsof_hotlane.txt"))
    assert out["cwd"] == "/opt/homebrew/Cellar/brainlayer/1.6.27/libexec/venv/lib/python3.13/site-packages"
    assert out["unix_sockets"] == []  # a connected client end has no path
    assert out["tcp_listen"] == ["127.0.0.1:52000"]  # the ESTABLISHED socket is not a listener
    assert len(out["model_maps"]) == 2
    weights = {p: 1_340_000_000 for p in out["model_maps"] if p.endswith("ae7")}
    assert msb.embedder_evidence(0.0, out["model_maps"], weights_size=weights.get) == "weights_mmap=1.2GB"
    tokenizer_only = [p for p in out["model_maps"] if p.endswith("tokenizer")]
    assert msb.embedder_evidence(0.0, tokenizer_only, weights_size=weights.get) is None


def test_lsof_helper_socket():
    out = msb.parse_lsof(fixture("lsof_helper.txt"))
    assert out["cwd"] == "/"
    assert out["unix_sockets"] == ["/tmp/brainbar-hybrid-91045.sock"]
    assert out["model_maps"] == []


def _hf_cache(tmp_path, weights_bytes=150 * 1024 * 1024):
    """A real HF cache layout: snapshot links -> blobs; weights blob is a sparse file."""
    root = tmp_path / "hub" / "models--BAAI--bge-large-en-v1.5"
    (root / "blobs").mkdir(parents=True)
    snap = root / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    weights = root / "blobs" / "aaa"
    with open(weights, "wb") as handle:
        handle.truncate(weights_bytes)
    tokenizer = root / "blobs" / "bbb"
    with open(tokenizer, "wb") as handle:
        handle.truncate(weights_bytes)  # big, but not weights
    (snap / "model.safetensors").symlink_to("../../blobs/aaa")
    (snap / "tokenizer.json").symlink_to("../../blobs/bbb")
    return weights, tokenizer


def test_weights_size_counts_only_the_weights_blob(tmp_path):
    weights, tokenizer = _hf_cache(tmp_path)
    assert msb._weights_size(str(weights)) == 150 * 1024 * 1024
    assert msb._weights_size(str(tokenizer)) is None  # tokenizer blob, however large
    assert msb.embedder_evidence(0.0, [str(tokenizer)]) is None
    assert msb.embedder_evidence(0.0, [str(weights)]) == "weights_mmap=0.1GB"


def test_vanished_weights_path_does_not_count(tmp_path):
    weights, _tokenizer = _hf_cache(tmp_path)
    weights.unlink()
    assert msb._weights_size(str(weights)) is None
    assert msb.embedder_evidence(None, [str(weights)]) is None


def test_vm_stat_compressor_gb():
    gb = msb.parse_vm_stat(fixture("vm_stat.txt"))
    occupied = int(re.search(r"Pages occupied by compressor:\s*(\d+)", fixture("vm_stat.txt")).group(1))
    assert gb == pytest.approx(occupied * 16384 / 1024**3)
    assert msb.parse_vm_stat("") is None


def test_classify_first_kind_and_executable_check():
    ps_rows = msb.parse_ps(fixture("ps.txt"))
    assert ps_rows[91048]["comm"] == "BrainBar"
    assert ps_rows[93070]["ppid"] == 91045
    matches = {
        "hybrid-helper": [93070],
        "hotlane": [35052],
        "brainbar-gui": [91048],
        "backup": [94521],  # a bash whose args name the backup script
        "mcp-bridge": [4680],
        "other-brainlayer": [93070, 35052, 4680],
    }
    kinds = msb.classify(matches, ps_rows)
    assert kinds[93070] == "hybrid-helper"
    assert kinds[35052] == "hotlane"
    assert kinds[91048] == "brainbar-gui"
    assert kinds[94521] == "backup"
    assert kinds[4680] == "mcp-bridge"
    # A shell matching a python-only pattern is not counted.
    assert msb.classify({"hotlane": [94521]}, ps_rows) == {}


def _proc(pid, kind, fp, cmprs, evidence=None, mapped=0.0, errors=()):
    return {
        "pid": pid,
        "ppid": 1,
        "kind": kind,
        "elapsed": "00:10",
        "elapsed_s": 10,
        "cwd": "/",
        "unix_sockets": [],
        "tcp_listen": [],
        "footprint_mb": fp,
        "footprint_lifetime_peak_mb": fp,
        "compressed_mb": cmprs,
        "ioaccel_graphics_mb": 0.0,
        "mapped_file_clean_mb": mapped,
        "embedder_evidence": evidence,
        "embedder_unknown": False,
        "probe_errors": list(errors),
    }


def test_totals_and_table():
    procs = [
        _proc(1, "hybrid-helper", 2778.0, 555.0, "metal=2057MB"),
        _proc(2, "hotlane", 1077.0, 521.0, "weights_mmap=1.2GB", 1188.0),
        _proc(3, "other-brainlayer", 30.0, 2.0),
    ]
    totals = msb.totals(procs)
    assert totals["footprint_mb"] == 3885.0
    assert totals["compressed_mb"] == 1078.0
    assert totals["mapped_file_clean_mb"] == 1188.0
    assert totals["other_brainlayer_mb"] == 30.0
    assert totals["embedder_copies_likely"] == 2
    assert totals["embedder_pids"] == [1, 2]
    assert totals["partial"] is False and totals["unknown_rows"] == 0
    report = {
        "host": "mac",
        "timestamp": "t",
        "pressure_level": 1,
        "system_compressor_gb": 9.69,
        "processes": procs,
        "exited_pids": [],
        "totals": totals,
    }
    last = msb.render_table(report).splitlines()[-1]
    assert "brainlayer_footprint_mb=3885 " in last
    assert "embedder_copies_likely=2 " in last
    assert "embedder_evidence=1:metal=2057MB,2:weights_mmap=1.2GB" in last
    assert "system_compressor_gb=9.69" in last and "unknown_rows=0 exited=0" in last


# ---- probe failures (review round 1, BLOCKING 2) ----------------------------

HELPER_LSOF = "p93070\nfcwd\ntDIR\nn/\n"


class FakeRunner:
    """Answers probes from canned outputs.

    `fail` names probes that exit 1 with no output (a tool, or (tool, arg));
    `override` maps the same keys to an exact (exit code, stdout).
    """

    def __init__(self, fail=(), top_pids=(93070, 35052), override=None, other_pid=None):
        self.fail = set(fail)
        self.top_pids = top_pids
        self.override = dict(override or {})
        self.other_pid = other_pid
        self.calls = []

    def _forced(self, tool, argv):
        for key in [tool] + [(tool, arg) for arg in argv]:
            if key in self.override:
                return self.override[key]
            if key in self.fail:
                return (1, "")
        return None

    def __call__(self, argv):
        self.calls.append(list(argv))
        tool = argv[0]
        forced = self._forced(tool, argv)
        if forced is not None:
            return forced
        if tool == "pgrep":
            found = {"brainbar_hybrid_helper": "93070\n", "hotlane_brainbar_daemon": "35052\n"}
            if self.other_pid:
                found["brainlayer"] = "%d\n" % self.other_pid
            out = found.get(argv[-1], "")
            return (0 if out else 1, out)
        if tool == "ps":
            rows = "93070 91045 01-04:49:58 Python\n35052 90503 10:34:36 Python\n"
            if self.other_pid:
                rows += "%d 1 00:30 python3.13\n" % self.other_pid
            return (0, rows)
        if tool == "top":
            pids = list(self.top_pids) + ([self.other_pid] if self.other_pid else [])
            rows = "".join("%d  100M 50M\n" % pid for pid in pids)
            return (0, "Processes: 2 total\n\nPID    MEM   CMPRS\n" + rows)
        if tool == "footprint":
            name = "footprint_hotlane_cpu.txt" if argv[-1] == "35052" else "footprint_helper_mps.txt"
            return (0, fixture(name))
        if tool == "lsof":
            return (0, fixture("lsof_hotlane.txt") if argv[2] == "35052" else HELPER_LSOF)
        if tool == "vm_stat":
            return (0, fixture("vm_stat.txt"))
        if tool == "sysctl":
            return (0, "1\n")
        raise AssertionError(argv)


TEST_SELF_PID = 1  # never one of FakeRunner's canned pids


def _sample(runner, alive=lambda pid: True, self_pid=TEST_SELF_PID):
    return msb.sample(
        run=runner,
        pid_alive=alive,
        weights_size=lambda p: 1_340_000_000 if p.endswith("ae7") else None,
        self_pid=self_pid,
    )


def test_sample_is_independent_of_the_test_runner_pid(monkeypatch):
    monkeypatch.setattr(msb.os, "getpid", lambda: 35052)  # pytest worker collides with a canned pid
    assert [p["pid"] for p in _sample(FakeRunner())["processes"]] == [35052, 93070]


def test_production_self_filter_is_kept():
    assert [p["pid"] for p in _sample(FakeRunner(), self_pid=35052)["processes"]] == [93070]


def test_sample_all_probes_ok():
    snap = _sample(FakeRunner())
    assert [p["pid"] for p in snap["processes"]] == [35052, 93070]
    assert snap["totals"]["partial"] is False
    assert snap["totals"]["embedder_copies_likely"] == 2
    assert snap["exited_pids"] == []


def test_footprint_failure_on_live_pid_keeps_row_and_marks_partial():
    snap = _sample(FakeRunner(fail={("footprint", "35052")}))
    rows = {p["pid"]: p for p in snap["processes"]}
    assert 35052 in rows, "a live pid whose probe failed must not vanish from the totals"
    assert rows[35052]["footprint_mb"] is None
    assert "footprint" in rows[35052]["probe_errors"]
    t = snap["totals"]
    assert t["footprint_partial"] is True and t["partial"] is True and t["unknown_rows"] == 1
    assert t["footprint_mb"] == 2778.0  # only the known row
    last = msb.render_table(snap).splitlines()[-1]
    assert "brainlayer_footprint_mb=2778+ " in last and "unknown_rows=1" in last


def test_footprint_failure_on_exited_pid_drops_it_and_says_so():
    snap = _sample(FakeRunner(fail={("footprint", "35052")}), alive=lambda pid: pid != 35052)
    assert [p["pid"] for p in snap["processes"]] == [93070]
    assert snap["exited_pids"] == [35052]
    assert snap["totals"]["partial"] is False
    assert "exited=1" in msb.render_table(snap).splitlines()[-1]


def test_missing_top_row_is_unknown_compressed_not_zero():
    snap = _sample(FakeRunner(top_pids=(93070,)))
    rows = {p["pid"]: p for p in snap["processes"]}
    assert rows[35052]["compressed_mb"] is None and "top" in rows[35052]["probe_errors"]
    assert snap["totals"]["compressed_partial"] is True
    assert "compressed_mb=50+ " in msb.render_table(snap).splitlines()[-1]


def test_lsof_failure_without_metal_makes_embedder_count_a_lower_bound():
    snap = _sample(FakeRunner(fail={("lsof", "35052")}))
    rows = {p["pid"]: p for p in snap["processes"]}
    assert rows[35052]["embedder_evidence"] is None and rows[35052]["embedder_unknown"] is True
    assert snap["totals"]["embedder_copies_partial"] is True
    assert "embedder_copies_likely=1+ " in msb.render_table(snap).splitlines()[-1]


# ---- discovery and partial marking (review round 2) --------------------------


def test_pgrep_error_is_not_read_as_no_processes():
    """pgrep exit 2 (bad pattern) or a pgrep that could not run used to yield
    complete-looking totals with the processes silently missing."""
    for code in (2, None):
        snap = _sample(FakeRunner(override={("pgrep", "hotlane_brainbar_daemon"): (code, "")}))
        assert snap["discovery_errors"] == [{"probe": "pgrep", "kind": "hotlane", "code": code}]
        t = snap["totals"]
        assert t["partial"] is True and t["footprint_partial"] is True and t["embedder_copies_partial"] is True
        last = msb.render_table(snap).splitlines()[-1]
        assert "brainlayer_footprint_mb=2778+ " in last and "discovery_errors=1" in last


def test_pgrep_no_match_is_not_an_error():
    snap = _sample(FakeRunner())
    assert snap["discovery_errors"] == []
    assert "discovery_errors=0" in msb.render_table(snap).splitlines()[-1]


def test_ps_failure_marks_report_partial():
    snap = _sample(FakeRunner(override={"ps": (None, "")}))
    assert snap["processes"] == []
    assert snap["discovery_errors"][0]["probe"] == "ps"
    last = msb.render_table(snap).splitlines()[-1]
    assert "brainlayer_footprint_mb=0+ " in last and "embedder_copies_likely=0+ " in last


def test_ps_missing_a_live_pid_marks_report_partial():
    ps_one = (0, "93070 91045 01-04:49:58 Python\n")
    snap = _sample(FakeRunner(override={"ps": ps_one}))
    assert snap["discovery_errors"] == [{"probe": "ps", "code": 0, "missing_live_pids": 1}]
    gone = _sample(FakeRunner(override={"ps": ps_one}), alive=lambda pid: pid != 35052)
    assert gone["discovery_errors"] == []  # an exited pid is not a probe failure


def test_exit_between_pgrep_and_ps_is_reported():
    ps_one = (0, "93070 91045 01-04:49:58 Python\n")
    gone = _sample(FakeRunner(override={"ps": ps_one}), alive=lambda pid: pid != 35052)
    assert gone["exited_pids"] == [35052]
    assert gone["exited_unclassified_pids"] == [35052]
    assert gone["discovery_errors"] == []
    assert "exited=1 " in msb.render_table(gone).splitlines()[-1]


def test_pgrep_pattern_is_never_read_as_an_option():
    """`-m brainlayer.maintenance` passed bare made macOS pgrep exit 2, so the
    maintenance-job kind never matched (found live by the round-2 check)."""
    runner = FakeRunner()
    _sample(runner)
    pgreps = [c for c in runner.calls if c[0] == "pgrep"]
    assert len(pgreps) == len(msb.KINDS)
    assert all(c[:3] == ["pgrep", "-f", "--"] for c in pgreps)
    assert any(c[3].startswith("-") for c in pgreps)


def test_lsof_nonzero_exit_counts_even_with_a_cwd_line():
    partial_lsof = (1, "p35052\nfcwd\ntDIR\nn/\n")  # cwd emitted, then lsof failed
    snap = _sample(FakeRunner(override={("lsof", "35052"): partial_lsof}))
    rows = {p["pid"]: p for p in snap["processes"]}
    assert "lsof" in rows[35052]["probe_errors"]
    assert rows[35052]["embedder_unknown"] is True
    assert "embedder_copies_likely=1+ " in msb.render_table(snap).splitlines()[-1]


def test_embedder_uncertainty_makes_the_report_partial():
    snap = _sample(FakeRunner(fail={("lsof", "35052")}))
    t = snap["totals"]
    assert t["embedder_copies_partial"] is True
    assert t["footprint_partial"] is False and t["compressed_partial"] is False  # field flags unchanged
    assert t["partial"] is True


def test_other_brainlayer_total_keeps_its_partial_flag():
    snap = _sample(FakeRunner(other_pid=4680, fail={("footprint", "4680")}))
    t = snap["totals"]
    assert t["other_brainlayer_partial"] is True and t["other_brainlayer_mb"] == 0.0
    assert "other_brainlayer_mb=0+ " in msb.render_table(snap).splitlines()[-1]
    ok = _sample(FakeRunner(other_pid=4680))
    assert ok["totals"]["other_brainlayer_partial"] is False
    assert "other_brainlayer_mb=2778 " in msb.render_table(ok).splitlines()[-1]


# ---- watch scheduling (review round 1, BLOCKING 1) ---------------------------


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        assert seconds >= 0
        self.now += seconds


def _snap(procs, comp, ts):
    return {
        "host": "mac",
        "timestamp": ts,
        "pressure_level": 1,
        "system_compressor_gb": comp,
        "processes": procs,
        "exited_pids": [],
        "totals": msb.totals(procs),
    }


def test_watch_covers_the_whole_window_when_samples_are_slow():
    """15 s window, 10 s interval, 6 s per sample: the old loop returned after one
    sample at 6 s and missed a pid that appears late in the window."""
    clock = FakeClock()
    starts = []

    def slow_sampler():
        starts.append(clock.now)
        clock.now += 6.0
        procs = [_proc(1, "hybrid-helper", 2700.0, 500.0, "metal=2057MB")]
        if clock.now > 12:
            procs.append(_proc(7, "index", 3700.0, 400.0, "metal=3089MB"))
        return _snap(procs, 9.0 + clock.now / 10, "t%.0f" % clock.now)

    report = msb.watch(15.0, 10.0, sampler=slow_sampler, clock=clock, sleep=clock.sleep)
    assert starts == [0.0, 10.0, 16.0]
    assert starts[-1] >= 15.0, "the final sample must start at or after the deadline"
    assert 7 in [p["pid"] for p in report["processes"]]
    assert report["totals"]["embedder_copies_likely_max"] == 2


def test_watch_samples_on_absolute_deadlines():
    clock = FakeClock()
    starts = []

    def quick_sampler():
        starts.append(clock.now)
        clock.now += 1.0
        return _snap([_proc(1, "hybrid-helper", 2700.0, 500.0)], 9.0, "t")

    msb.watch(30.0, 10.0, sampler=quick_sampler, clock=clock, sleep=clock.sleep)
    assert starts == [0.0, 10.0, 20.0, 30.0]  # no drift from sample duration


def _unknown(pid):
    row = _proc(pid, "hotlane", 900.0, 300.0)
    row["embedder_unknown"] = True
    row["probe_errors"] = ["lsof"]
    return row


def _run_watch(rows_per_sample):
    clock = FakeClock()
    seq = iter(rows_per_sample)

    def sampler():
        rows = next(seq, None)
        assert rows is not None, "watch took more samples than the window allows"
        return _snap(rows, 9.0, "t")

    return msb.watch(float(len(rows_per_sample) - 1), 1.0, sampler=sampler, clock=clock, sleep=clock.sleep)


def test_watch_keeps_embedder_uncertainty_in_either_sample_order():
    plain = _proc(2, "hotlane", 900.0, 300.0)
    for order in ([[plain], [_unknown(2)]], [[_unknown(2)], [plain]]):
        row = _run_watch(order)["processes"][0]
        assert row["embedder_unknown"] is True, order
    evidence = _proc(2, "hotlane", 900.0, 300.0, "weights_mmap=1.2GB")
    assert _run_watch([[_unknown(2)], [evidence]])["processes"][0]["embedder_unknown"] is False


def test_watch_returns_to_the_absolute_grid_after_a_slow_sample():
    """interval 10, first sample ends at 25: samples at 0, 25, then back on the
    grid at 30 and 40 (the old scheduler went 0, 25, 35, 40)."""
    clock = FakeClock()
    starts = []

    def sampler():
        starts.append(clock.now)
        clock.now += 25.0 if not starts[:-1] else 1.0
        return _snap([_proc(1, "hybrid-helper", 2700.0, 500.0)], 9.0, "t")

    msb.watch(40.0, 10.0, sampler=sampler, clock=clock, sleep=clock.sleep)
    assert starts == [0.0, 25.0, 30.0, 40.0]


def test_watch_reports_other_brainlayer_at_the_peak_sample():
    report = _run_watch(
        [
            [_proc(1, "hybrid-helper", 2700.0, 500.0), _proc(5, "other-brainlayer", 40.0, 1.0)],
            [_proc(1, "hybrid-helper", 2900.0, 500.0), _proc(5, "other-brainlayer", 70.0, 1.0)],
            [_proc(1, "hybrid-helper", 2600.0, 500.0), _proc(5, "other-brainlayer", 90.0, 1.0)],
        ]
    )
    assert report["totals"]["peak_footprint_mb"] == 2970.0
    assert report["totals"]["other_brainlayer_mb_at_peak"] == 70.0
    assert "other_brainlayer_mb_at_peak=70 " in msb.render_table(report).splitlines()[-1]


def test_watch_tracks_peaks_and_late_pids():
    clock = FakeClock()
    seq = iter(
        [
            ([_proc(1, "hybrid-helper", 2700.0, 500.0, "metal=2057MB")], 9.0),
            (
                [
                    _proc(1, "hybrid-helper", 2600.0, 600.0, "metal=2057MB"),
                    _proc(7, "index", 3700.0, 400.0, "metal=3089MB"),
                ],
                11.5,
            ),
            ([_proc(1, "hybrid-helper", 2650.0, 550.0, "metal=2057MB")], 10.0),
        ]
    )

    def sampler():
        item = next(seq, None)
        assert item is not None, "watch took more samples than the window allows"
        procs, comp = item
        return _snap(procs, comp, "t%d" % len(procs))

    report = msb.watch(window_s=2.0, interval_s=1.0, sampler=sampler, clock=clock, sleep=clock.sleep)
    assert report["sample_count"] == 3
    by_pid = {p["pid"]: p for p in report["processes"]}
    assert by_pid[1]["footprint_peak_mb"] == 2700.0
    assert by_pid[1]["compressed_peak_mb"] == 600.0
    assert by_pid[7]["kind"] == "index"  # appeared mid-window, still counted
    assert report["totals"]["peak_footprint_mb"] == 6300.0
    assert report["totals"]["embedder_copies_likely_max"] == 2
    assert report["totals"]["embedder_pids_seen"] == [1, 7]
    assert report["system_compressor_gb"] == {"start": 9.0, "peak": 11.5, "end": 10.0}
    assert "system_compressor_gb=start:9.00,peak:11.50,end:10.00" in msb.render_table(report)


def test_script_never_reads_command_lines():
    """The guard hook blocks it and command lines can carry keys."""
    src = SCRIPT.read_text()
    code = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("#"))
    for banned in ('"command"', '"args"', "command=", "args=", '"-a"', '"-lf"', '"-fl"', '"-af"', "/proc/"):
        assert banned not in code, banned
    assert re.search(r'"ps", "-o", "pid=,ppid=,etime=,ucomm="', code)


SYNTHETIC_HOMES = {"/home/u/"}  # the only home path the fixtures may carry


def test_fixtures_carry_no_real_home_path():
    """Checks content, not pytest's (temporary) HOME, so a capture from any
    account is caught."""
    for path in FIXTURES.iterdir():
        homes = set(re.findall(r"/(?:Users|home)/[^/\s]+/", path.read_text()))
        assert homes <= SYNTHETIC_HOMES, (path.name, homes - SYNTHETIC_HOMES)


@pytest.mark.parametrize(
    ("argv", "kind"),
    [
        (
            "/opt/homebrew/opt/brainlayer/libexec/venv/bin/python -m brainlayer daemon --manifest jobs.json",
            "maintenance-supervisor",
        ),
        ("python -m brainlayer maintenance-calendar --state-dir x", "maintenance-supervisor"),
        ("python /opt/homebrew/bin/brainlayer index", "index"),
        ("python /opt/homebrew/bin/brainlayer watch --poll 30", "watch"),
        ("python /opt/homebrew/bin/brainlayer ingest-t3", "t3-ingest"),
        ("bash /home/u/.local/lib/brainlayer/backup-daily.sh", "backup"),
        ("python -m brainlayer.jsonl_backup", "backup"),
        ("python -m brainlayer.maintenance --light", "maintenance-job"),
        ("python /x/brainbar_hybrid_helper.py --socket s", "hybrid-helper"),
        ("python /x/hotlane_brainbar_daemon.py --interval 1.0", "hotlane"),
    ],
)
def test_patterns_match_service_command_shapes(argv, kind):
    hits = [k for k, pattern, _comm in msb.KINDS if re.search(pattern, argv)]
    assert hits and hits[0] == kind


@pytest.mark.parametrize(
    ("argv", "comm", "pattern_hits"),
    [
        # The backup pattern is anchored to the installed script path, so a grep never matches it.
        ("zsh -c grep -n backup-daily scripts/launchd/com.brainlayer.backup-daily.plist", "zsh", []),
        # This one does match the index pattern; only the executable check stops it.
        ("rg 'brainlayer index --dry-run' docs", "rg", ["index"]),
    ],
)
def test_patterns_skip_shells_that_only_mention_a_service(argv, comm, pattern_hits):
    hits = [k for k, pattern, _comm in msb.KINDS if k != "other-brainlayer" and re.search(pattern, argv)]
    assert hits == pattern_hits
    ps_rows = {1: {"ppid": 0, "elapsed": "0:01", "elapsed_s": 1, "comm": comm}}
    assert msb.classify({kind: [1] for kind in hits}, ps_rows) == {}
