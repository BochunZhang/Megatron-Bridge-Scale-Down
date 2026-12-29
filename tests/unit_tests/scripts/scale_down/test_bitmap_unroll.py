# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the GB200 and H800 Shared15 unroll sweep."""

import csv
import importlib.util
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parents[4]
SUITE = ROOT / "examples/scale-down/04-motivation/06-ag-rs-pause/unroll"
HOPPER = ROOT / "examples/scale-down/05-design/nccl-persistent-search/h800-bitmap"
pytestmark = pytest.mark.unit


@pytest.fixture
def sweep(monkeypatch):
    """Load the launcher and its sibling scripts without leaking import state."""
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for name in ("response", "t50", "analyze"):
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]
    spec = importlib.util.spec_from_file_location("bitmap_unroll", SUITE / "sweep.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("u", [1, 2, 4, 8])
@pytest.mark.parametrize("c", [1, 2, 3, 4])
def test_worker_layout(sweep, u, c):
    """Every warp must process the correct number of logical bytes, including the tail."""
    rows = []
    for rank in range(4):
        for warp in range(15 * c):
            tiles = len(range(warp, (128 << 20) // (32 * 16 * u), 15 * c))
            rows.append(
                dict(
                    rank=rank,
                    warp=warp,
                    completed=tiles,
                    reads=tiles - 1,
                    abort_reads=0,
                    tile=3,
                    resumed_tile=3,
                    pre_write=1000,
                    work_begin=1400,
                    work_end=501400,
                    or_begin=1300,
                    or_end=1500,
                    and_begin=501500,
                    and_end=501600,
                    last=1700,
                    seen=2000,
                    resume=501700,
                    next=502400,
                    shared_begin=1600,
                    shared_end=1610,
                    pre_lo=-50,
                    pre_hi=50,
                    post_lo=-30,
                    post_hi=30,
                )
            )
    assert sum(r["completed"] for r in rows) * 512 * u == 4 * (128 << 20)
    metrics = sweep._timing(rows, u, c)
    assert metrics["stop_us"] == pytest.approx(0.85)
    assert metrics["recovery_us"] == pytest.approx(1)
    with pytest.raises(ValueError, match="coverage"):
        sweep._timing(rows[:-1], u, c)
    rows[-1]["completed"] -= 1
    with pytest.raises(ValueError, match="tile"):
        sweep._timing(rows, u, c)


def test_disjoint_tuning_and_holdout(sweep):
    """Different pauses must not change per-repeat jitter or payload seed."""
    ids = set()
    for stage, n in sweep.REPEATS.items():
        plan = sweep._plan(stage, 2, {"ag": [0, 0, 1024], "rs": [512]})
        assert len(plan) == n * 3
        assert len({(r[2], r[3], r[4]) for r in plan if r[0] == "ag"}) == n
        assert not ids.intersection(r[2] for r in plan)
        ids.update(r[2] for r in plan)
    for op in sweep.OPS:
        for c in range(1, 5):
            for u in sweep.WIDTHS:
                grid = sweep._grid(u, c, op)
                assert grid[0] == 0 and sweep.t50.BEST[op][c - 1] in grid
                assert sweep.t50.BEST[op][c - 1] * u // 8 in grid


def test_selection_and_holdout(sweep, tmp_path):
    """Check peak retention, independent matching and fail-closed bandwidth qualification."""
    stats = {}
    for u in sweep.WIDTHS:
        for pause, bw, stop in [(0, 100 * u, 12), (128, 96 * u, 9), (256, 94 * u, 4), (512, 95, 10)]:
            stats["ag", 1, u, pause] = dict(
                op="ag",
                ctas=1,
                unroll=u,
                cycles=pause,
                bus_GBps=bw,
                stop_us_p95=stop,
                stop_us_p50=stop - 1,
                recovery_us_p95=8,
            )
    choices = sweep._select(stats, "ag", 1)
    for u, choice in choices.items():
        assert choice == dict(peak=100 * u, target=95, fast=128, matched=512)
        extra = sweep._refine(stats, "ag", 1, u, choice)
        assert extra and not set(extra).intersection({0, 128, 256, 512})
    stats["ag", 1, 4, 512]["bus_GBps"] = 86
    (tmp_path / "device.txt").write_text("h800")
    sweep._report(tmp_path, {("ag", 1, u): v for u, v in choices.items()}, stats)
    with (tmp_path / "device-comparison.csv").open() as f:
        matched = [r for r in csv.DictReader(f) if r["role"] == "matched"]
    assert len(matched) == 4
    assert [r["unroll"] for r in matched if r["qualified"] == "False"] == ["4"]
    assert all(r["all_widths_qualified"] == "False" for r in matched)


def test_link_silence_uses_request_origin(sweep: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep T50 on the trace clock and measure silence from the request on every GPU."""
    data = {}
    spans = []
    for index, op in enumerate(("ag", "rs")):
        a = 10**18 + index * 1000000
        spans.append((a, a + 6000, a + 506000))
        for rank in range(4):
            # The last GPU stops at 25 us for AG and keeps a trickle of traffic for RS.
            quiet = 1 if op == "rs" and rank == 3 else 0
            data[rank, op] = [
                (a + t, quiet if 10000 + rank * 5000 <= t < 505000 else 500) for t in range(-120000, 690000, 5000)
            ]
    sqlite3.connect(tmp_path / "metrics.sqlite").close()
    monkeypatch.setattr(sweep.t50, "_traffic", lambda *args, **kwargs: (data, spans + spans))
    ag: dict[str, object] = {"op": "ag"}
    rs: dict[str, object] = {"op": "rs"}
    sweep._links(tmp_path, [ag, rs])
    assert ag["t50_us"] == rs["t50_us"] == 14.5
    assert ag["link_status"] == "ok"
    assert ag["zero_us"] == 22
    assert ag["zero_from_request_us"] == 25
    assert rs["link_status"] == "no_silence"
    assert rs["zero_us"] is rs["zero_from_request_us"] is None


@pytest.mark.parametrize("device", ["gb200", "h800"])
def test_device_entries(device):
    """Both entries reject missing arguments and their matching config names resolve."""
    entry = SUITE / f"{device}.sh"
    for p in [entry, SUITE / "common.sh", HOPPER / "submit.sh", HOPPER / "h800.sbatch"]:
        subprocess.run(["bash", "-n", str(p)], check=True)
    assert subprocess.run(["bash", str(entry)], capture_output=True).returncode == 2
    cfg = SUITE.parent / "gb200.config" if device == "gb200" else HOPPER / "t50.config"
    assert f"- alias: {cfg.stem}" in cfg.read_text().splitlines()
    assert ("GB100" if device == "gb200" else "GH100") in cfg.read_text()


@pytest.mark.parametrize("device", ["gb200", "h800"])
def test_two_stage_workflow(sweep, tmp_path, monkeypatch, device):
    """Run both orchestration phases with deterministic simulated device and Nsys records."""
    (tmp_path / "device.txt").write_text(device)
    config = SUITE.parent / "gb200.config" if device == "gb200" else HOPPER / "t50.config"
    measured = {}

    def simulate(root, stage, c, u, choices, metric_set):
        assert metric_set == config
        folder = root / stage / f"u{u}-c{c}"
        folder.mkdir(parents=True)
        (folder / "run.log").write_text("BITMAP_OUTPUTS_VERIFIED\n")
        plan = sweep._plan(stage, c, choices)
        rows = []
        for op, p, rep, jitter, seed in plan:
            row = dict(
                op=op,
                ctas=c,
                unroll=u,
                cycles=p,
                repeat=rep,
                jitter=jitter,
                seed=seed,
                stop_us=u + 0.5,
                stop_upper_us=u + 1,
                handoff_us=u / 3,
                or_us=0.3,
                recovery_us=6.0,
            )
            if stage != "capture":
                row["ms"] = sweep.BUS_MB / (100 + u) * (1 + p / 8000)
            rows.append(row)
        measured[folder] = plan, rows
        return rows

    def load(folder, u, c, plan, profile):
        saved, rows = measured[folder]
        assert saved == plan and profile == (folder.parent.name == "capture")
        assert all(r["unroll"] == u and r["ctas"] == c for r in rows)
        return rows

    def capture(folder, rows):
        for r in rows:
            invalid = r["unroll"] == 2 and r["repeat"] == 4000
            r.update(link_status="gap" if invalid else "ok", t50_us=8.5, zero_us=None if invalid else 12.0)

    monkeypatch.setattr(sweep, "_measure", simulate)
    monkeypatch.setattr(sweep, "_device", load)
    monkeypatch.setattr(sweep, "_links", capture)
    monkeypatch.setattr(sweep.subprocess, "run", lambda *a, **kw: None)
    sweep.main("gpu", tmp_path, config)
    assert len(measured) == 64
    assert (tmp_path / "device-comparison.csv").is_file()
    assert not (tmp_path / "vs-u8.csv").exists()
    sweep.main("post", tmp_path, config)
    with (tmp_path / "vs-u8.csv").open() as f:
        comparisons = list(csv.DictReader(f))
    assert len(comparisons) == 72
    for r in comparisons:
        assert int(r["stop_us_pairs"]) == 32
        assert float(r["stop_us_gain_p50"]) == 8 - int(r["unroll"])
        assert int(r["zero_us_pairs"]) == (15 if r["unroll"] == "2" else 16)
    assert device.upper() in (tmp_path / "report.md").read_text()
