# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the H800 persistent bitmap probe's offline timing analysis."""

import csv
import runpy
from itertools import product
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]
ANALYSIS = runpy.run_path(str(ROOT / "examples/scale-down/05-design/nccl-persistent-search/h800-bitmap/analyze.py"))
pytestmark = pytest.mark.unit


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
