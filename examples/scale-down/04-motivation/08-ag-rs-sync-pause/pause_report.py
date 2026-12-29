# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check pause/resume records and quantify per-GPU response and paired throughput."""

import csv
import math
import statistics
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path


MODES = ("baseline", "armed", "stream", "tail")
REPS = range(-2, 32)
RANKS = range(4)
BYTES = 2 * 4 * (128 << 20)


def _read(path):
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = int(row.pop("rep")), row.pop("mode"), int(row.pop("rank"))
            yield key, {k: float(v) if k == "ms" else int(v) for k, v in row.items()}


def _write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def _local(mode, rows):
    by_warp = {(x["cta"], x["warp"]): x for x in rows}
    if len(rows) != 64 or by_warp.keys() != set(product(range(4), range(16))):
        raise ValueError("Expected all 64 distinct communication warps")
    first = rows[0]
    pre, post, fg, clear = (first[k] for k in ("pre", "post", "foreground", "clear"))
    if not (0 < pre <= fg and clear >= fg + 500_000 and (post == 0 if mode == "stream" else pre <= post <= fg)):
        raise ValueError("Invalid publication or hold interval")
    for (b, w), x in by_warp.items():
        if any(x[k] != first[k] for k in ("pre", "post", "foreground", "clear")):
            raise ValueError("Mixed control requests")
        if any(x[k] != by_warp[b, 0][k] for k in ("observed", "released")):
            raise ValueError("Mixed CTA transitions")
        if not (1 < x["step"] <= 1024 and x["step"] == by_warp[b, w % 8]["step"]):
            raise ValueError("AG/RS pause step mismatch")
        if not (pre <= x["observed"] <= x["park"] < clear <= x["released"] <= x["resume"]):
            raise ValueError("Warp missed pause or resumed early")
    seen = min(x["observed"] for x in rows)
    last = max(x["park"] for x in rows)
    return {
        "request_to_all_us": (last - pre) / 1000,
        "request_to_first_seen_us": (seen - pre) / 1000,
        "first_seen_to_all_us": (last - seen) / 1000,
        "request_to_ag_us": (max(x["park"] for x in rows if x["warp"] < 8) - pre) / 1000,
        "request_to_rs_us": (max(x["park"] for x in rows if x["warp"] >= 8) - pre) / 1000,
        "all_parked_us": (min(x["resume"] for x in rows) - last) / 1000,
        "clear_to_all_resumed_us": (max(x["resume"] for x in rows) - clear) / 1000,
    }


def _stats(mode, rank, metric, values):
    return {
        "mode": mode,
        "rank": rank,
        "metric": metric,
        "n": len(values),
        "p50": statistics.median(values),
        "p95": statistics.quantiles(values, n=100, method="inclusive")[94],
        "max": max(values),
    }


def analyze(root: Path) -> None:
    """Validate every replay, exclude warmups and write per-trial and summary CSVs."""
    events = {}
    inputs = {}
    for key, row in _read(root / "events.csv"):
        if key in events or not math.isfinite(row["ms"]) or row["ms"] <= 0:
            raise ValueError(f"Duplicate or invalid event {key}")
        pair = row["seed"], row["delay_ns"]
        if inputs.setdefault(key[0], pair) != pair or not 250_000 <= pair[1] <= 300_000:
            raise ValueError(f"Unmatched input or delay {key}")
        events[key] = row["ms"]
    if events.keys() != set(product(REPS, MODES, RANKS)):
        raise ValueError("Incomplete event matrix")

    groups = defaultdict(list)
    for key, row in _read(root / "warps.csv"):
        groups[key].append(row)
    if groups.keys() != set(product(REPS, MODES[2:], RANKS)):
        raise ValueError("Incomplete pause matrix")

    trials, latency, summary = [], [], []
    for rep in REPS:
        elapsed = {m: max(events[rep, m, r] for r in RANKS) for m in MODES}
        for mode in MODES:
            if rep >= 0:
                trials.append(
                    {
                        "rep": rep,
                        "mode": mode,
                        "ms": elapsed[mode],
                        "effective_GBs": BYTES / (1e6 * elapsed[mode]),
                        "change_vs_baseline_pct": 100 * (elapsed["baseline"] / elapsed[mode] - 1),
                        "extra_vs_armed_us": 1000 * (elapsed[mode] - elapsed["armed"]),
                    }
                )
        for rank in RANKS:
            for mode in MODES[2:]:
                local = _local(mode, groups[rep, mode, rank])
                if rep >= 0:
                    latency.append({"rep": rep, "mode": mode, "rank": rank, **local})
    for mode in MODES:
        for metric in ("ms", "effective_GBs", "change_vs_baseline_pct", "extra_vs_armed_us"):
            summary.append(_stats(mode, "slowest", metric, [t[metric] for t in trials if t["mode"] == mode]))
    for rank in RANKS:
        paired = {}
        for mode in MODES[2:]:
            samples = [s for s in latency if s["rank"] == rank and s["mode"] == mode]
            for metric in sorted(samples[0].keys() - {"mode", "rank", "rep"}):
                summary.append(_stats(mode, rank, metric, [s[metric] for s in samples]))
            paired[mode] = {s["rep"]: s["request_to_all_us"] for s in samples}
        delta = [v - paired["tail"][rep] for rep, v in paired["stream"].items()]
        summary.append(_stats("stream_minus_tail", rank, "request_to_all_us", delta))
    _write(root / "trials.csv", trials)
    _write(root / "latency.csv", latency)
    _write(root / "summary.csv", summary)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
