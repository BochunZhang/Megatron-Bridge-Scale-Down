# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the H800 pause experiment."""

import csv
from itertools import product

import pause_report as report
import pytest


pytestmark = pytest.mark.unit


def _warps(mode="stream", shift=0):
    return [
        dict(
            cta=b,
            warp=w,
            step=12 + b,
            pre=shift + 1000,
            post=0 if mode == "stream" else shift + 1100,
            foreground=shift + 3000,
            clear=shift + 503000,
            observed=shift + (2000 if mode == "stream" else 1500) + b,
            park=shift + (3200 if mode == "stream" else 2700) + b * 16 + w,
            released=shift + 504000,
            resume=shift + 505000 + w,
        )
        for b, w in product(range(4), range(16))
    ]


@pytest.mark.parametrize("bad", ["missing", "duplicate", "late", "early", "step", "mixed", "post"])
def test_bad_warp(bad):
    """Do not count an incomplete or inconsistent local pause."""
    rows = _warps()
    if bad == "missing":
        rows.pop()
    elif bad == "duplicate":
        rows[-1] = rows[0]
    elif bad == "late":
        rows[-1]["park"] = rows[-1]["clear"]
    elif bad == "early":
        rows[-1]["resume"] = rows[-1]["clear"] - 1
    elif bad == "step":
        rows[-1]["step"] += 1
    elif bad == "mixed":
        rows[-1]["observed"] += 1
    else:
        rows[0]["post"] = 1500
    with pytest.raises(ValueError):
        report._local("stream", rows)


def test_summary(tmp_path, monkeypatch):
    """Check per-rank maxima, warmup exclusion, paired timing and validation."""
    monkeypatch.setattr(report, "REPS", range(-2, 2))
    events, warps = [], []
    for rep, mode, rank in product(report.REPS, report.MODES, report.RANKS):
        key = dict(rep=rep, mode=mode, rank=rank)
        ms = (1 + rank) * (2 if mode == "armed" else 1)
        events.append(dict(**key, seed=rep + 10, delay_ns=256000, ms=ms if rep >= 0 else 100))
        if mode in ("stream", "tail"):
            warps.extend(dict(**key, **w) for w in _warps(mode, 10**14 * rank))
    report._write(tmp_path / "events.csv", events)
    report._write(tmp_path / "warps.csv", warps)
    report.analyze(tmp_path)
    with (tmp_path / "summary.csv").open() as f:
        rows = {(x["mode"], x["rank"], x["metric"]): x for x in csv.DictReader(f)}
    assert all(int(x["n"]) == 2 for x in rows.values())
    assert float(rows["armed", "slowest", "change_vs_baseline_pct"]["p50"]) == -50
    assert float(rows["baseline", "slowest", "effective_GBs"]["p50"]) == 2**30 / 4e6
    assert float(rows["stream", "3", "request_to_all_us"]["p50"]) == 2.263
    assert float(rows["stream", "2", "first_seen_to_all_us"]["p95"]) == 1.263
    assert float(rows["stream_minus_tail", "1", "request_to_all_us"]["p50"]) == pytest.approx(0.5)
    events[-1]["seed"] += 1
    report._write(tmp_path / "events.csv", events)
    with pytest.raises(ValueError, match="Unmatched"):
        report.analyze(tmp_path)
