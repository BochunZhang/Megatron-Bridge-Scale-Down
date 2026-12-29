# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the H800 persistent bitmap probe's offline timing analysis."""

import csv
import re
import runpy
import sqlite3
from itertools import product
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]
ANALYSIS = runpy.run_path(str(ROOT / "examples/scale-down/05-design/nccl-persistent-search/h800-bitmap/analyze.py"))
pytestmark = pytest.mark.unit


def test_red_matched_points(monkeypatch, tmp_path: Path) -> None:
    """One historical operating point per direction and CTA, with matched V4/V5 samples."""
    suite = ROOT / "examples/scale-down/05-design/nccl-persistent-search/h800-bitmap"
    monkeypatch.syspath_prepend(str(suite))
    app = runpy.run_path(str(suite / "t50.py"))
    source = (suite / "latency.cu").read_text()
    for op, name in (("ag", "ag"), ("rs", "rsPause")):
        expected = ",".join(map(str, app["BEST"][op]))
        assert f"{name}[]={{" + expected + "};" in source
    quiet, trials, links = {}, [], []
    for c in range(1, 5):
        for run in range(-1, 4):
            keys = app["_red_keys"](c, run)
            assert len(keys) == (240 if run < 0 else 32)
            for mode, op, cycles, i in keys:
                v5 = int(mode.endswith("v5"))
                r = dict(
                    ctas=c,
                    op=op,
                    cycles=cycles,
                    repeat=i,
                    profiled=int(run >= 0),
                    mode=mode,
                    jitter=i,
                    order=(i + v5) % 2,
                    status="miss" if v5 and i == 0 else "ok",
                    or_path_ns=100 - v5,
                )
                trials.append(r)
                if run < 0:
                    quiet[c, op, cycles, i, mode] = 10 - v5
                else:
                    links.append(dict(**r, rank="sum", link_status="ok", t50_ns=50 - v5, t50_lo_ns=10, t50_hi_ns=90))
    app["_red_summary"](tmp_path, trials, links, quiet)
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    assert all(r["or_path_ns_n"] == "59" and r["profile_gpu_sum_t50_ns_n"] == "31" for r in rows)
    assert float(rows[0]["or_path_ns_delta"]) == -1 and rows[0]["v5_miss"] == "1"
    trials[0]["jitter"] = -1
    with pytest.raises(ValueError, match="Mismatched"):
        app["_red_summary"](tmp_path, trials, links, quiet)


@pytest.mark.parametrize(
    "config",
    [
        ROOT / "examples/scale-down/05-design/nccl-persistent-search/h800-bitmap/t50.config",
        ROOT / "examples/scale-down/04-motivation/06-ag-rs-pause/gb200.config",
    ],
    ids=["h800", "gb200"],
)
def test_t50_metric_alias(config: Path) -> None:
    """Nsight Systems requires a file-based metric set alias to match the file stem."""
    assert [s.split(":", 1)[1].strip() for s in config.read_text().splitlines() if s.startswith("- alias:")] == [
        config.stem
    ]


def test_t50_wide_matrix(monkeypatch) -> None:
    """The capture binary and analysis must agree on the expanded sweep."""
    suite = ROOT / "examples/scale-down/05-design/nccl-persistent-search/h800-bitmap"
    monkeypatch.syspath_prepend(str(suite))
    app = runpy.run_path(str(suite / "t50.py"))
    delays = re.search(r"if\(wide\) delays=\{([0-9,]+)\}", (suite / "latency.cu").read_text())
    assert delays and tuple(map(int, delays[1].split(","))) == app["WIDE"]
    assert len(set(app["WIDE"])) == 19 and max(app["WIDE"]) == 32768


def test_nvlink_half_rate(monkeypatch, tmp_path: Path) -> None:
    """Reject isolated dips, gaps and missing recovery and align all four clocks."""
    suite = ROOT / "examples/scale-down/05-design/nccl-persistent-search/h800-bitmap"
    monkeypatch.syspath_prepend(str(suite))
    app = runpy.run_path(str(suite / "t50.py"))
    points = [(t, 5000 * (30 if t == 0 or 15000 <= t < 500000 else 100)) for t in range(-120000, 700000, 5000)]
    window = app["_window"](points, 0, 500000)
    summed = app["_sum_links"]([window] * 4)
    result = app["half_rate"](summed, 0, 1000, 500000)
    assert result["base_GBps"] == 400
    assert (result["t50_lo_ns"], result["t50_ns"], result["t50_hi_ns"]) == (14000, 17000, 20000)
    assert app["half_rate"]([b for b in window if b[0] != 5000], 0, 1000, 500000)["link_status"] == "gap"
    assert app["half_rate"](window[:60], 0, 1000, 500000)["link_status"] == "no_recovery"
    db = sqlite3.connect(":memory:")
    db.executescript("""
    create table TARGET_INFO_GPU(uuid,pwGpuId);
    create table TARGET_INFO_GPU_METRICS(typeId,metricId,metricName);
    create table GPU_METRICS(timestamp,typeId,metricId,value);
    create table CUPTI_ACTIVITY_KIND_KERNEL(start,end,demangledName,streamId,deviceId);
    create table StringIds(id,value);
    insert into StringIds values(1,'waitWorkers()'),(2,'foreground()');
    insert into TARGET_INFO_GPU_METRICS values(259,5,'NVLink RX Requests User Data [Bytes]');
    insert into GPU_METRICS values(42,259,5,500);
    """)
    db.executemany("insert into TARGET_INFO_GPU values (?,?)", [(f"GPU-0{i}", 3 - i) for i in range(4)])
    (tmp_path / "profile.log").write_text("".join(f"DEVICE_UUID {i} 0{i}\n" for i in range(4)))
    for t in range(0, 20_000_000, 1_000_000):
        db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,1,1,0)", (t, t + 100))
        db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,2,1,0)", (t + 500, t + 500500))
    data, spans = app["_traffic"](db, tmp_path)
    assert data[0, "ag"] == [(42, 500)] and spans[0] == (100, 500, 500500)
    db.close()


@pytest.mark.parametrize("ctas", [1, 2, 3, 4])
@pytest.mark.parametrize("warps", [15, 16])
def test_warp_sweep_coverage(ctas: int, warps: int) -> None:
    workers = ctas * warps
    rows = []
    for rank in range(4):
        for w in range(workers):
            tiles = len(range(w, 32768, workers))
            rows.append(
                dict(
                    rank=rank,
                    warp=w,
                    jitter=10000,
                    pre_write=1000,
                    work_begin=1200,
                    work_end=501200,
                    or_begin=1400,
                    or_end=1600,
                    and_begin=502000,
                    and_end=502100,
                    pre_lo=0,
                    pre_hi=0,
                    post_lo=0,
                    post_hi=0,
                    completed=tiles,
                    reads=tiles - 1,
                    abort_reads=0,
                    last=2000 + w,
                    seen=3000 + w,
                    resume=502400,
                    next=503000,
                    tile=5,
                    resumed_tile=5,
                )
            )
    assert sum(r["completed"] for r in rows) == 4 * 32768
    trial = ANALYSIS["flag_trial"]
    result = trial(rows, fence=True, sweep_workers=workers)
    assert result["observed"] == 4 * workers and result["stop_ns"] == 1900 + workers - 1
    with pytest.raises(ValueError, match="coverage"):
        trial(rows[:-1], fence=True, sweep_workers=workers)
    rows[-1]["completed"] += 1
    with pytest.raises(ValueError, match="Bad flag"):
        trial(rows, fence=True, sweep_workers=workers)


def test_warp_controller_counts() -> None:
    check = ANALYSIS["_sweep_events"]
    rows = [dict(rank=i, event_ms=1 + i, polls=3, checks=32768 - 45, jitter=1) for i in range(4)]
    assert check(rows, "shared15-v1", 3, 0)["event_ms"] == 4
    with pytest.raises(ValueError, match="route"):
        check(rows, "direct15-v1", 3, 0)
    rows[0]["polls"] = 0
    with pytest.raises(ValueError, match="route"):
        check(rows, "shared15-v1", 3, 0)


def test_stream_flag_bounds_and_misses() -> None:
    """A rank offset and a bracketed stream write both contribute to the interval."""
    epoch = 1_800_000_000_000_000_000
    rows = []
    for rank, warp in product(range(4), range(16)):
        offset = rank * 1000
        t = epoch - offset
        rows.append(
            dict(
                rank=rank,
                warp=warp,
                jitter=10000,
                pre_write=epoch,
                work_begin=epoch + 600,
                work_end=epoch + 500600,
                or_begin=epoch + 400,
                or_end=epoch + 800,
                and_begin=epoch + 501000,
                and_end=epoch + 502000,
                pre_lo=offset - 20,
                pre_hi=offset + 20,
                post_lo=offset - 10,
                post_hi=offset + 10,
                completed=2048,
                reads=2048,
                abort_reads=0,
                last=t + 1000 + rank * 100,
                seen=t + 3000 + rank * 100,
                resume=t + 503000,
                next=t + 504000,
                tile=5,
                resumed_tile=5,
            )
        )
    trial = ANALYSIS["flag_trial"]
    result = trial(rows)
    assert result["status"] == "ok" and result["observed"] == 64
    assert (result["issue_tail_lo_ns"], result["issue_tail_ns"], result["issue_tail_hi_ns"]) == (880, 1100, 1320)
    assert result["stop_ns"] == 3100 and result["write_span_ns"] == 400
    assert trial(rows, fence=True)["and_to_next_ns"] == 3000
    rows[1]["resume"] = epoch + 400000
    assert trial(rows, fence=True)["status"] == "early_resume"
    rows[1]["resume"] = epoch + 503000
    rows[-1]["seen"] = epoch - 3000 + 500599
    assert trial(rows)["status"] == "uncertain_or_late"
    rows[-1]["seen"] = 0
    assert trial(rows) == {"observed": 63, "status": "miss"}
    rows[0]["abort_reads"] = 1
    with pytest.raises(ValueError, match="Bad flag replay"):
        trial(rows)


def test_fence_control_matrix(tmp_path: Path) -> None:
    """Require per-rank events, no host reads and the matching adjacent variant."""
    with (tmp_path / "events.csv").open("w") as f:
        f.write("mode,op,cycles,repeat,rank,event_ms,plan_ns,abort_reads,bitmap_reads\n")
        for m, op, cycles, rep, rank in product(range(5), ("ag", "rs"), (0, 2816, 8192, 16384), range(60), range(4)):
            reads = 2048 + int(cycles > 0) if m else 0
            f.write(f"v{m},{op},{cycles},{rep},{rank},{10 - m + rank},{int(m > 0)},0,{reads}\n")
    ANALYSIS["analyze_baseline"](tmp_path, fence=True)
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40
    assert rows[2]["reference"] == "v1" and rows[2]["faster_pairs"] == "60"
    path = tmp_path / "events.csv"
    path.write_text(path.read_text().replace(",0,2048\n", ",1,2048\n", 1))
    with pytest.raises(ValueError, match="Invalid event"):
        ANALYSIS["analyze_baseline"](tmp_path, fence=True)


def test_external_event_baseline(tmp_path: Path) -> None:
    modes = ("raw", "clock", "clock64gap", "full", "full64gap")
    with (tmp_path / "events.csv").open("w") as f:
        f.write("mode,op,cycles,repeat,rank,event_ms,plan_ns,abort_reads,bitmap_reads\n")
        for m, op, cycles, rep, rank in product(range(5), ("ag", "rs"), (0, 2816, 8192, 16384), range(12), range(4)):
            ms = (1, 12, 2, 14, 3)[m] + rank
            abort = (0, 2048, 32, 2048, 32)[m]
            f.write(f"{modes[m]},{op},{cycles},{rep},{rank},{ms},{int(m > 0)},{abort},{2048 if m >= 3 else 0}\n")
    ANALYSIS["analyze_baseline"](tmp_path)
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40
    assert float(rows[0]["event_ms"]) == 4
    assert float(rows[2]["paired_delta_us_per_step"]) == -10000 / 2048
    assert rows[4]["faster_pairs"] == "12"
    with (tmp_path / "events.csv").open("a") as f:
        f.write("raw,ag,0,0,0,1,0,0,0\n")
    with pytest.raises(ValueError, match="Invalid event"):
        ANALYSIS["analyze_baseline"](tmp_path)


def test_cost_controls(tmp_path: Path) -> None:
    modes = ("clock", "local", "acquire", "full")
    with (tmp_path / "cost.csv").open("w") as f:
        f.write("mode,op,cycles,repeat,rank,warp,start_ns,end_ns,reads\n")
        for m, op, cycles, rep, worker in product(
            range(4), ("ag", "rs"), (0, 2816, 8192, 16384), range(12), range(64)
        ):
            end = 10000 + 2048 * m + rep
            f.write(f"{modes[m]},{op},{cycles},{rep},{worker // 16},{worker % 16},1,{end},{2048 if m else 0}\n")
    ANALYSIS["analyze_cost"](tmp_path)
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 32
    assert all(float(r["added_ns_per_step"]) == (0 if r["mode"] == "clock" else 1) for r in rows)


def test_resume_invariant_to_timer_origin() -> None:
    """Moving all device timers by a large common epoch must preserve sub-microsecond differences."""
    trial = ANALYSIS["trial"]

    def sample(origin: int) -> dict:
        return trial(
            [
                dict(
                    rank=i // 16,
                    warp=i % 16,
                    mode="poll",
                    jitter=10000,
                    set_ns=origin,
                    set_return_ns=origin + 32,
                    all_ack_ns=origin + 1024,
                    clear_ns=origin + 27008,
                    clear_return_ns=origin + 27040,
                    first_ns=origin - 128,
                    last_ns=origin + 64,
                    seen_ns=origin + 512,
                    resume_ns=origin + 27136,
                    next_ns=origin + 27232 + (64 if i == 127 else 0),
                    pre_lo=0,
                    pre_hi=0,
                    post_lo=0,
                    post_hi=0,
                    checkpoint=4,
                    resumed_tile=4,
                    total=2048,
                    completed=2048,
                )
                for i in range(128)
            ]
        )

    assert sample(1024)["resume_ns"] == sample(1_800_000_000_000_000_000)["resume_ns"] == 288


@pytest.mark.parametrize("gpus", [4, 8])
def test_smoke_pairs_and_warp_coverage(tmp_path: Path, gpus: int) -> None:
    """Pair by repeat even with shuffled rows and reject missing ranks."""
    with (tmp_path / "warps.csv").open("w") as active, (tmp_path / "quiet.csv").open("w") as quiet:
        active.write(
            "mode,op,cycles,repeat,rank,warp,jitter,pre_lo,pre_hi,post_lo,post_hi,set_ns,set_return_ns,"
            "all_ack_ns,clear_ns,clear_return_ns,first_ns,last_ns,seen_ns,resume_ns,next_ns,end_ns,"
            "checkpoint,resumed_tile,completed,total\n"
        )
        quiet.write("mode,op,cycles,repeat,rank,warp,start_ns,end_ns,reads\n")
        for mode, op, cycles, rep in product(
            ("continuous", "poll", "periodic"), ("rs", "ag"), (0, 2816, 8192, 16384), range(12)
        ):
            faster = mode == "continuous" and cycles > 0
            for rank, warp in product(range(gpus), range(16)):
                key = f"{mode},{op},{cycles},{rep},{rank},{warp}"
                seen = 1800 + rep - 100 * faster
                active.write(
                    f"{key},{10000 + rep},0,0,0,0,1000,1100,2400,28000,28100,500,900,{seen},29000,30000,"
                    "40000,2,2,2048,2048\n"
                )
                quiet.write(f"{key},1000,{22000 + rank},{4096 if faster else 2048}\n")
    analyze = ANALYSIS["analyze"]
    analyze(tmp_path, smoke_gpus=gpus)
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24
    assert all(float(row["quiet_ns_p50"]) == 21000 + gpus - 1 for row in rows)
    assert max(float(row["reads_per_tile_p50"]) for row in rows) == 2
    with (tmp_path / "effects.csv").open() as f:
        effects = list(csv.DictReader(f))
    assert len(effects) == 80
    for row in effects:
        faster = row["mode"] == "continuous" and row["cycles"] != "0" and row["metric"] == "stop_ns"
        assert float(row["median_ns"]) == (-100 if faster else 0)
        assert int(row["faster_pairs"]) == (12 if faster else 0)
    with pytest.raises(ValueError, match="coverage"):
        analyze(tmp_path, smoke_gpus=12 - gpus)
    (tmp_path / "quiet.csv").write_text("mode,op,cycles,repeat,rank,warp,start_ns,end_ns,reads\n")
    with pytest.raises(ValueError, match="Missing untriggered control"):
        analyze(tmp_path, smoke_gpus=gpus)


def test_bitmap_response_intervals(monkeypatch) -> None:
    """Keep timestamp precision and require overlapping zero payload on all four ranks."""
    suite = ROOT / "examples/scale-down/04-motivation/06-ag-rs-pause"
    monkeypatch.syspath_prepend(str(suite))
    app = runpy.run_path(str(suite / "response.py"))
    base = 1_798_531_323_000_000_000
    h = dict(work_end=base, and_begin=base + 2880, and_end=base + 3200)
    assert app["_recovery"](h, 4128.5) == 7008.5
    series = {str(rank): [(i, i + 5000, float(i < rank * 5000)) for i in range(0, 450000, 5000)] for rank in range(4)}
    assert app["_zero"](series, 6000) == 12000
    series["0"].pop(5)
    assert app["_zero"](series, 6000) is None
    del series["0"]
    assert app["_zero"](series, 6000) is None
