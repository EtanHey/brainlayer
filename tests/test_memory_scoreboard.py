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
    assert msb.embedder_signal(fp["ioaccel_graphics_mb"], []) == "mps"


def test_footprint_hotlane_on_cpu():
    fp = msb.parse_footprint(fixture("footprint_hotlane_cpu.txt"))
    assert fp["footprint_mb"] == 938.0
    assert fp["ioaccel_graphics_mb"] < msb.MPS_EMBEDDER_MB
    # CPU weights live in clean file-backed pages, outside phys_footprint.
    assert fp["mapped_file_clean_mb"] == 1178.0
    assert msb.embedder_signal(fp["ioaccel_graphics_mb"], []) is None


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
    sizes = {p: (1_340_000_000 if p.endswith("ae7") else 700_000) for p in out["model_maps"]}
    assert msb.embedder_signal(0.0, out["model_maps"], file_size=sizes.get) == "mmap"
    small_only = [p for p in out["model_maps"] if p.endswith("tokenizer")]
    assert msb.embedder_signal(0.0, small_only, file_size=sizes.get) is None


def test_lsof_helper_socket():
    out = msb.parse_lsof(fixture("lsof_helper.txt"))
    assert out["cwd"] == "/"
    assert out["unix_sockets"] == ["/tmp/brainbar-hybrid-91045.sock"]
    assert out["model_maps"] == []


def test_vanished_weights_path_still_counts():
    assert (
        msb.embedder_signal(None, ["/gone/models--BAAI--bge-large-en-v1.5/blobs/x"], file_size=lambda p: None) == "mmap"
    )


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


def _proc(pid, kind, fp, cmprs, embedder=None, mapped=0.0):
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
        "embedder": embedder,
    }


def test_totals_and_table():
    procs = [
        _proc(1, "hybrid-helper", 2778.0, 555.0, "mps"),
        _proc(2, "hotlane", 1077.0, 521.0, "mmap", 1188.0),
        _proc(3, "other-brainlayer", 30.0, None),
    ]
    totals = msb.totals(procs)
    assert totals["footprint_mb"] == 3885.0
    assert totals["compressed_mb"] == 1076.0
    assert totals["mapped_file_clean_mb"] == 1188.0
    assert totals["other_brainlayer_mb"] == 30.0
    assert totals["embedder_copies"] == 2
    assert totals["embedder_pids"] == [1, 2]
    report = {
        "host": "mac",
        "timestamp": "t",
        "pressure_level": 1,
        "system_compressor_gb": 9.69,
        "processes": procs,
        "totals": totals,
    }
    table = msb.render_table(report)
    last = table.splitlines()[-1]
    assert (
        "embedder_copies=2" in last and "system_compressor_gb=9.69" in last and "brainlayer_footprint_mb=3885" in last
    )


def test_watch_tracks_peaks_and_late_pids(monkeypatch):
    snaps = iter(
        [
            {"processes": [_proc(1, "hybrid-helper", 2700.0, 500.0, "mps")], "comp": 9.0},
            {
                "processes": [_proc(1, "hybrid-helper", 2600.0, 600.0, "mps"), _proc(7, "index", 3700.0, 400.0, "mps")],
                "comp": 11.5,
            },
            {"processes": [_proc(1, "hybrid-helper", 2650.0, 550.0, "mps")], "comp": 10.0},
        ]
    )

    def fake_sample():
        snap = next(snaps)
        procs = snap["processes"]
        return {
            "host": "mac",
            "timestamp": "t%d" % len(procs),
            "pressure_level": 1,
            "system_compressor_gb": snap["comp"],
            "processes": procs,
            "totals": msb.totals(procs),
        }

    clock = iter([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    monkeypatch.setattr(msb, "sample", fake_sample)
    monkeypatch.setattr(msb.time, "time", lambda: next(clock))
    monkeypatch.setattr(msb.time, "sleep", lambda s: None)
    report = msb.watch(window_s=3.0, interval_s=1.0)
    assert report["sample_count"] == 3
    by_pid = {p["pid"]: p for p in report["processes"]}
    assert by_pid[1]["footprint_peak_mb"] == 2700.0
    assert by_pid[1]["compressed_peak_mb"] == 600.0
    assert by_pid[7]["kind"] == "index"  # appeared mid-window, still counted
    assert report["totals"]["peak_footprint_mb"] == 6300.0
    assert report["totals"]["embedder_copies_max"] == 2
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


def test_fixtures_carry_no_real_home_path():
    home = str(Path.home())
    for path in FIXTURES.iterdir():
        assert home not in path.read_text(), path.name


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
    first = next(k for k, pattern, _comm in msb.KINDS if re.search(pattern, argv))
    assert first == kind


@pytest.mark.parametrize(
    "argv",
    [
        "zsh -c grep -n backup-daily scripts/launchd/com.brainlayer.backup-daily.plist",
        "rg 'brainlayer index' docs",
    ],
)
def test_patterns_skip_shells_that_only_mention_a_service(argv):
    hits = [k for k, pattern, _comm in msb.KINDS if k != "other-brainlayer" and re.search(pattern, argv)]
    assert hits in ([], ["index"])  # an rg mentioning "brainlayer index" is stopped by the executable check
    if hits:
        ps_rows = {1: {"ppid": 0, "elapsed": "0:01", "elapsed_s": 1, "comm": "rg"}}
        assert msb.classify({"index": [1]}, ps_rows) == {}
