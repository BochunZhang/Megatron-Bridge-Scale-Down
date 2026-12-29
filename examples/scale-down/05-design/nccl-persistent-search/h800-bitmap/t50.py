# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure V4 controller handoff, group stop and sustained NVLink half-rate timing."""

import csv
import math
import sqlite3
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
from itertools import pairwise, product
from pathlib import Path
from statistics import median, quantiles

from analyze import OPS, _sweep_events, _sweep_groups, _write, flag_trial


DELAYS = (0, 256, 512, 1024, 1536, 2048, 2816, 4096, 8192, 16384)
WIDE = (
    0,
    768,
    1024,
    3584,
    4096,
    4608,
    5120,
    6144,
    7168,
    8192,
    9216,
    10240,
    11264,
    12288,
    14336,
    16384,
    20480,
    24576,
    32768,
)
METRICS = {"ag": "NVLink RX Requests User Data", "rs": "NVLink TX Responses User Data"}
MODE = "shared15-v4"


def _latency(rows, ctas):
    r = rows[0]
    result = flag_trial(rows, fence=True, sweep_workers=15 * ctas)
    first = r["pre_write"]
    width = min(r["work_begin"], r["or_begin"] or r["work_begin"]) - first
    for rank in range(4):
        group = [x for x in rows if x["rank"] == rank]
        if not all(x["seen"] for x in group):
            continue
        dt = max(x["seen"] for x in group) - first
        a = group[0]
        lo = dt + min(a["pre_lo"], a["post_lo"]) - width
        hi = dt + max(a["pre_hi"], a["post_hi"])
        result[f"rank{rank}_seen_ns"] = (lo + hi) / 2
        result[f"rank{rank}_lo_ns"] = lo
        result[f"rank{rank}_hi_ns"] = hi
        for block in range(ctas):
            workers = [x for x in group if x["warp"] % ctas == block]
            begin, end = workers[0]["shared_begin"], workers[0]["shared_end"]
            if not 0 < begin <= end or any((x["shared_begin"], x["shared_end"]) != (begin, end) for x in workers):
                raise ValueError("Invalid controller publication")
            last = max(x["seen"] for x in workers)
            if rank == block == 0:
                result.update(
                    local_store_first_ns=min(x["seen"] for x in workers) - begin,
                    local_store_last_ns=last - begin,
                    local_store_last_lo_ns=max(0, last - end),
                    local_seen_ns=last - first - width / 2,
                    local_issue_ns=max(0, max(x["last"] for x in workers) - first - width / 2),
                    or_path_ns=r["or_end"] - r["or_begin"],
                    or_end_to_store_ns=begin - r["or_end"],
                )
    return result


def _traffic(db, folder, delays=DELAYS):
    def uuid(s):
        return s.lower().removeprefix("gpu-").replace("-", "")

    by_uuid = {uuid(u): gpu for u, gpu in db.execute("SELECT uuid,pwGpuId FROM TARGET_INFO_GPU") if u}
    devices = {}
    for line in (folder / "profile.log").read_text(errors="replace").splitlines():
        if line.startswith("DEVICE_UUID "):
            _, rank, u = line.split()
            devices[by_uuid[uuid(u)]] = int(rank)
    if set(devices.values()) != set(range(4)):
        raise ValueError(f"Invalid rank map {devices}")
    ids = {}
    for typ, mid, name in db.execute("SELECT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS"):
        for op, base in METRICS.items():
            if (typ & 255) in devices and name in (base, base + " [Bytes]", base + " Bytes"):
                ids[typ, mid] = (devices[typ & 255], op)
    data = defaultdict(list)
    for t, typ, mid, val in db.execute("SELECT timestamp,typeId,metricId,value FROM GPU_METRICS"):
        if (typ, mid) in ids and val is not None and math.isfinite(val) and val >= 0:
            data[ids[typ, mid]].append((t, val))
    for points in data.values():
        points.sort()
    # The driver write is queued between these two GPU kernels on the same stream.
    kernels = list(
        db.execute("""SELECT k.start,k.end,s.value,k.streamId,k.deviceId
         FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
         WHERE s.value LIKE '%waitWorkers(%' OR s.value LIKE '%foreground(%' ORDER BY k.start""")
    )
    if len(kernels) != 4 * len(delays):
        raise ValueError(f"{folder}: unexpected number of control kernels {len(kernels)}")
    spans = []
    for wait, work in zip(kernels[::2], kernels[1::2]):
        if (
            "waitWorkers(" not in wait[2]
            or "foreground(" not in work[2]
            or wait[3:] != work[3:]
            or not wait[0] < wait[1] <= work[0] < work[1]
            or work[1] - work[0] < 490000
        ):
            raise ValueError("Wrong control stream or timing")
        spans.append((wait[1], work[0], work[1]))
    return data, spans


def _window(points, a, end):
    # Raw bytes at sample t cover [t, next t), as in the Hopper metric parser.
    left = bisect_left(points, (a - 120000,))
    right = bisect_right(points, (end + 180000, math.inf))
    return [(x, y, v / (y - x)) for (x, v), (y, _) in pairwise(points[left:right]) if y > x]


def _sum_links(windows):
    # Weight each GPU by its overlap with the reference GPU's sample bin.
    bins = []
    if not all(windows):
        return bins
    cursors = [0] * 4
    for x, y, _ in windows[0]:
        total = 0
        for i, series in enumerate(windows):
            while cursors[i] < len(series) and series[cursors[i]][1] <= x:
                cursors[i] += 1
            j = cursors[i]
            if j >= len(series) or series[j][0] > x:
                break
            while j < len(series) and series[j][0] < y:
                low, high, v = series[j]
                if not 2500 <= high - low <= 7500:
                    break
                total += v * (min(y, high) - max(x, low))
                j += 1
            else:
                if j and series[j - 1][1] >= y:
                    continue
            break
        else:
            bins.append((x, y, total / (y - x)))
    return bins


def half_rate(bins: list, a: int, b: int, end: int) -> dict:
    """Return the first of three consecutive low intervals, bounded by write and sample times."""
    pre = [v for x, y, v in bins if a - 100000 <= x and y <= a - 10000 and 2500 <= y - x <= 7500]
    if len(pre) < 10 or median(pre) <= 0:
        return dict(link_status="no_baseline")
    base = median(pre)
    result = dict(base_GBps=base, step_ns=median(y - x for x, y, v in bins))
    after = [v for x, y, v in bins if end + 50000 <= x and y <= end + 150000 and 2500 <= y - x <= 7500]
    if len(after) < 6 or median(after) < base * 0.5:
        return dict(result, link_status="no_recovery")
    streak = 0
    prev = None
    for x, y, v in bins:
        if y <= a or y > end:
            continue
        if (prev is None and x > a) or (prev is not None and x != prev) or not 2500 <= y - x <= 7500:
            return dict(result, link_status="gap")
        prev = y
        if v > base / 2:
            streak = 0
            continue
        if not streak:
            first, last = x, y
        streak += 1
        if streak == 3:
            return dict(
                result,
                link_status="ok",
                t50_ns=max(0, ((first - a) + (last - b)) / 2),
                t50_lo_ns=max(0, first - b),
                t50_hi_ns=max(0, last - a),
                confirmed_ns=y - a,
            )
    return dict(result, link_status="no_crossing")


def _collect(directory, delays, samples):
    """Validate sweep, link and calibration records separately before combining them."""
    trials = []
    links = []
    quiet = {}
    for ctas in range(1, 5):
        root = directory / f"cta{ctas}"
        keys = set()
        for key, rows in _sweep_groups(root / "events.csv", ctas):
            m, o, c, i = key
            if key in keys:
                raise ValueError("Duplicate event")
            keys.add(key)
            quiet[ctas, o, c, i, m] = _sweep_events(rows, m, ctas, c)["event_ms"]
        if keys != set(product([MODE], OPS, delays, range(30))) | set(product(["raw16"], OPS, [0], range(30))):
            raise ValueError("Incomplete quiet matrix")
        for run in range(-1, 8):
            folder = root if run < 0 else root / f"p{run}"
            seen = set()
            if run >= 0:
                with closing(sqlite3.connect(f"file:{folder}/metrics.sqlite?mode=ro", uri=True)) as db:
                    data, spans = _traffic(db, folder, delays)
            previous = 0
            for index, (key, rows) in enumerate(_sweep_groups(folder / "flag.csv", ctas)):
                mode, op, cycles, i = key
                values = [{k: int(v) for k, v in r.items() if k not in ("mode", "op")} for r in rows]
                if key in seen or values[0]["pre_write"] <= previous:
                    raise ValueError("Duplicate or unordered trial")
                seen.add(key)
                previous = values[0]["pre_write"]
                meta = dict(ctas=ctas, op=op, cycles=cycles, repeat=i, profiled=int(run >= 0))
                result = _latency(values, ctas)
                trials.append(dict(**meta, **result))
                if run < 0:
                    continue
                a, b, end = spans[index]
                windows = [_window(data[rank, op], a, end) for rank in range(4)]
                for rank, bins in enumerate([*windows, _sum_links(windows)]):
                    samples.writerows(
                        (ctas, op, cycles, i, rank if rank < 4 else "sum", x - a, y - a, b - a, v) for x, y, v in bins
                    )
                    links.append(
                        dict(
                            **meta,
                            rank=str(rank) if rank < 4 else "sum",
                            write_gap_ns=b - a,
                            **half_rate(bins, a, b, end),
                        )
                    )
            if seen != set(product([MODE], OPS, delays, range(30) if run < 0 else [run])):
                raise ValueError("Incomplete flag matrix")
    _write(directory / "trials.csv", trials)
    _write(directory / "links.csv", links)
    return trials, links, quiet


def analyze(directory: Path) -> None:
    """Report CTA-local, cross-rank and sampled link latencies independently."""
    profile = (directory / "experiment.txt").read_text().strip()
    delays = {"t50 4": DELAYS, "t50-wide 4": WIDE}[profile]
    with (directory / "samples.csv").open("w", newline="") as f:
        samples = csv.writer(f)
        samples.writerow(["ctas", "op", "cycles", "repeat", "rank", "begin_ns", "end_ns", "write_gap_ns", "GBps"])
        trials, links, quiet = _collect(directory, delays, samples)
    summary = []
    for c, o, cy in product(range(1, 5), OPS, delays):

        def matches(r):
            return (r["ctas"], r["op"], r["cycles"]) == (c, o, cy)

        def times(p, mode=MODE):
            return [quiet[c, o, p, i, mode] for i in range(30)]

        ms = times(cy)
        bw = 402.653184 / median(ms)
        ratios = [zero / v for zero, v in zip(times(0), ms)]
        row = dict(
            ctas=c,
            op=o,
            cycles=cy,
            busbw=bw,
            raw_busbw=402.653184 / median(times(0, "raw16")),
            retained=median(ratios),
            retained_p05=quantiles(ratios, n=20, method="inclusive")[0],
        )
        for profile in (0, 1):
            group = [r for r in trials if matches(r) and r["profiled"] == profile]
            valid = [r for r in group if r["status"] == "ok"]
            prefix = "profile_" if profile else ""
            row[prefix + "valid"] = len(valid)
            for field in (
                "local_store_first_ns",
                "local_store_last_ns",
                "local_store_last_lo_ns",
                "local_seen_ns",
                "local_issue_ns",
                "publish_ns",
                "and_to_next_ns",
                "or_path_ns",
                "or_end_to_store_ns",
                "issue_tail_ns",
                "stop_ns",
                "stop_lo_ns",
                "stop_hi_ns",
                "write_span_ns",
                *(f"rank{n}_seen_ns" for n in range(4)),
            ):
                _stats(row, prefix + field, [r[field] for r in valid])
        for scope in ("0", "1", "2", "3", "sum", "max"):
            group = [r for r in links if matches(r) and r["link_status"] == "ok"]
            if scope == "max":
                chosen = []
                for i in range(8):
                    ranks = [r for r in group if r["repeat"] == i and r["rank"] != "sum"]
                    if len(ranks) == 4:
                        chosen.append({k: max(r[k] for r in ranks) for k in ("t50_ns", "t50_lo_ns", "t50_hi_ns")})
            else:
                chosen = [r for r in group if r["rank"] == scope]
            row[f"gpu_{scope}_n"] = len(chosen)
            for k in ("t50_ns", "t50_lo_ns", "t50_hi_ns"):
                _stats(row, f"gpu_{scope}_{k}", [r[k] for r in chosen])
        summary.append(row)
    _write(directory / "summary.csv", summary)
    if not any(r["gpu_sum_n"] for r in summary):
        raise ValueError("No valid four-rank NVLink samples, inspect links.csv")


def _stats(row, field, values):
    if values:
        row[field + "_p50"] = median(values)
    if len(values) > 1:
        row[field + "_p95"] = quantiles(values, n=100, method="inclusive")[94]


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
