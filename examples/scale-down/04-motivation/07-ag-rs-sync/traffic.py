# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extract per-GPU NVLink progress over the common part of each replay."""

import csv
import math
import sqlite3
import sys
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from itertools import pairwise
from pathlib import Path

from analyze import read_layout


METRICS = {"ag": "NVLink RX Requests User Data", "rs": "NVLink TX Responses User Data"}


def _integrate(points: list[tuple[int, float]], start: int, stop: int) -> tuple[list[float], int]:
    """Integrate counters in ten equal time bins with fractional boundary weights."""
    bins = [0.0] * 10
    a = bisect_right(points, (start, math.inf)) - 1
    b = bisect_right(points, (stop, math.inf))
    if a < 0 or b == len(points) and points[-1][0] < stop:
        return bins, -1
    bad = 0
    for (x, value), (y, _) in pairwise(points[a : b + 1]):
        if not 2500 <= y - x <= 7500:
            bad += 1
            continue
        lo, hi = max(x, start), min(y, stop)
        while lo < hi:
            i = (lo - start) * 10 // (stop - start)
            end = min(hi, start + ((i + 1) * (stop - start) + 9) // 10)
            bins[i] += value * (end - lo) / (y - x)
            lo = end
    return bins, bad


def _summarize(db: sqlite3.Connection, root: Path) -> None:
    n, ctas = read_layout(root)
    with (root / "profile.csv").open() as f:
        runs = [r for r in csv.DictReader(f) if r["phase"] == "profile" and r["rank"] == "0"]
    if len(runs) != 53 * 4 or len({(r["rep"], r["case"]) for r in runs}) != len(runs):
        raise ValueError("Incomplete profiling replay schedule")
    if any(int(r.get("ctas", 1)) != ctas for r in runs):
        raise ValueError("Unexpected CTA count in profile.csv")
    kernels = defaultdict(list)
    for device, start, end, grid, block in db.execute("""
        SELECT k.deviceId,k.start,k.end,k.gridX,k.blockX
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
        WHERE s.value LIKE '%syncPair<%' ORDER BY k.start"""):
        if (grid, block) != (ctas, 512):
            raise ValueError("Unexpected kernel layout")
        kernels[device].append((start, end))
    if len(kernels) != n or any(len(v) != len(runs) for v in kernels.values()):
        raise ValueError(f"Unexpected kernel counts {[len(v) for v in kernels.values()]}")
    # Compare all cards over the same physical interval. Each graph has one kernel.
    spans: list[tuple[int, int]] = []
    for group in zip(*kernels.values(), strict=True):
        start, end = max(a for a, _ in group), min(b for _, b in group)
        if end <= start or (spans and spans[-1][1] >= start):
            raise ValueError("Invalid common window")
        spans.append((start, end))

    by_uuid = {
        u.lower().removeprefix("gpu-").replace("-", ""): gpu
        for u, gpu in db.execute("SELECT uuid,pwGpuId FROM TARGET_INFO_GPU")
        if u
    }
    devices = {}
    for line in (root / "profile.log").read_text().splitlines():
        if line.startswith("DEVICE_UUID "):
            _, rank_text, u = line.split()
            devices[by_uuid[u]] = int(rank_text)
    if set(devices.values()) != set(range(n)):
        raise ValueError("Invalid UUID mapping")
    ids = {}
    for typ, mid, name in db.execute("SELECT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS"):
        for op, base in METRICS.items():
            if (typ & 255) in devices and name in (base, base + " [Bytes]", base + " Bytes"):
                ids[typ, mid] = devices[typ & 255], op
    if len(ids) != 2 * n or len(set(ids.values())) != 2 * n:
        raise ValueError(f"Missing or ambiguous metrics {ids}")
    data = defaultdict(list)
    for t, typ, mid, v in db.execute("SELECT timestamp,typeId,metricId,value FROM GPU_METRICS"):
        if (typ, mid) in ids and v is not None and math.isfinite(v) and v >= 0:
            data[ids[typ, mid]].append((t, v))
    for points in data.values():
        points.sort()
    with (root / "traffic.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(
            ["case", "rep", "rank", "op", "start_ns", "end_ns", "bad_bins", *[f"b{i}" for i in range(10)], "ctas"]
        )
        for r, (a, b) in zip(runs, spans, strict=True):
            for rank in range(n):
                for op in METRICS:
                    bins, bad = _integrate(data[rank, op], a, b)
                    out.writerow([r["case"], r["rep"], rank, op, a, b, bad, *bins, ctas])


if __name__ == "__main__":
    job = Path(sys.argv[1]).resolve()
    with closing(sqlite3.connect(f"file:{job}/metrics.sqlite?mode=ro", uri=True)) as conn:
        _summarize(conn, job)
