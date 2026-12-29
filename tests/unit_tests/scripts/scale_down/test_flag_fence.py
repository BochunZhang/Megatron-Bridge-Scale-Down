# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the four-CTA GPU 0 flag comparison."""

import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import pytest


SUITE = Path(__file__).resolve().parents[4] / "examples/scale-down/04-motivation/06-ag-rs-pause/flag-fence"
pytestmark = pytest.mark.unit


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for name in ("sweep", "response", "t50", "analyze"):
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]
    spec = importlib.util.spec_from_file_location("fence", SUITE / "measure.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "stage,cycles,n", [("primary", (0, 768), 32), ("knee", (512, 576), 32), ("capture", (0, 768, 512, 576), 16)]
)
def test_paired_plan(probe, stage, cycles, n):
    groups = defaultdict(list)
    for path, cycle, rep, jitter, seed in probe._plan(stage):
        assert cycle in cycles and 250000 <= jitter <= 300000
        groups[cycle, rep, jitter, seed].append(path)
    assert len(groups) == len(cycles) * n
    assert all(sorted(paths) == [0, 1, 2] for paths in groups.values())
    assert len(set(map(tuple, groups.values()))) == 6


@pytest.mark.parametrize("path", [0, 1, 2])
def test_last_local_and_clock_bounds(probe, path):
    rows = []
    for rank in range(4):
        for w in range(60):
            tiles = len(range(w, 32768, 60))
            rows.append(
                dict(
                    rank=rank,
                    warp=w,
                    path=path,
                    completed=tiles,
                    reads=tiles,
                    abort_reads=0,
                    tile=12,
                    resumed_tile=12,
                    pre_write=1000,
                    observed=1400,
                    post_write=1500 if path else 0,
                    or_begin=1600,
                    or_end=1700,
                    work_begin=30000,
                    work_end=530000,
                    and_begin=531000,
                    and_end=531500,
                    shared_begin=2000,
                    shared_end=2100,
                    last=1950,
                    seen=2300,
                    resume=533000,
                    next=534000,
                    pre_lo=0,
                    pre_hi=0,
                    post_lo=0,
                    post_hi=0,
                )
            )
    rows[59]["seen"] = 3000
    rows[-1].update(seen=11000, pre_lo=-200, pre_hi=200, post_lo=-300, post_hi=100)
    values = probe._timing(rows)
    assert values["local"] == 2 and values["after_or"] == 1.4
    assert values["group"] == 9.95 and values["group_lo"] == 9.7 and values["group_hi"] == 10.2
    assert values["post_to_observe"] == (-0.1 if path else None)
    rows[60]["resume"] = 500000
    with pytest.raises(ValueError, match="Early resume"):
        probe._timing(rows)
    rows[60].update(resume=533000, resumed_tile=13)
    with pytest.raises(ValueError, match="cursor"):
        probe._timing(rows)


def test_signed_link_transition_and_recovery(probe):
    bins = [(i, i + 5000, 500 if i < -5000 or i >= 550000 else 0) for i in range(-120000, 710000, 5000)]
    assert probe._rx(bins, 550000) == (500, -5000, "ok")
    assert probe._rx(bins[:-40], 550000)[2] == "recovery"
    del bins[30]
    assert probe._rx(bins, 550000)[2] == "gap"


def test_pairing_preserves_sign(probe):
    rows = [
        dict(arm=arm, cycles=0, repeat=i, jitter=270000, seed=i, **dict.fromkeys(probe.LATENCIES, j + i))
        for i in range(32)
        for j, arm in enumerate("ABC")
    ]
    pairs = list(probe._pairs(rows, [0]))
    assert [p["local_p50"] for p in pairs] == [-1, -2, -1]
    rows[-1]["seed"] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        list(probe._pairs(rows, [0]))
