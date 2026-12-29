# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate the native four-CTA experiment, including the actual graph launches."""

import csv
import logging
import math
import re
import sqlite3
import sys
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from statistics import median, quantiles


MODES = ("ag", "rs", "ag_then_rs", "rs_then_ag", "ag_parallel_rs", "rs_parallel_ag")
OPS = {"AllGather_STMC": "ag", "ReduceScatter_LDMC": "rs"}
RANKS = range(4)
NAMES = {
    f"NVLink {direction} {packet} {kind} Data [Bytes]": f"{direction}_{packet}_{kind}".lower()
    for direction in ("RX", "TX")
    for packet in ("Requests", "Responses")
    for kind in ("User", "Protocol")
}
LOGGER = logging.getLogger(__name__)


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_events(root: Path, phase: str, count: int, *, ranks: range, warmup: int) -> tuple[list, list[dict]]:
    """Validate order, seed, coverage and correctness markers for all local ranks."""
    log = (root / f"{phase}.log").read_text()
    if sorted(map(int, re.findall(r"^VERIFIED rank=(\d+)$", log, re.M))) != list(ranks):
        raise ValueError(f"{phase}: missing correctness marker")
    records = []
    reference = []
    for rank in ranks:
        with (root / f"{phase}-{rank}.csv").open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != (warmup + count) * len(MODES):
            raise ValueError("Incomplete replay count")
        schedule = []
        for i, row in enumerate(rows):
            rep, pos = divmod(i, len(MODES))
            rep -= warmup
            mode, ms = row["mode"], float(row["ms"])
            if (int(row["rep"]), int(row["position"]), int(row["rank"])) != (rep, pos, rank) or not 0 < ms < math.inf:
                raise ValueError(f"Event mismatch {row}")
            schedule.append((rep, mode, row["seed"]))
            if rep >= 0:
                records.append(row)
        for i in range(0, len(rows), len(MODES)):
            group = schedule[i : i + len(MODES)]
            if {m for _, m, _ in group} != set(MODES) or len({s for _, _, s in group}) != 1:
                raise ValueError("Missing mode, duplicate mode or unmatched data")
        if reference and schedule != reference:
            raise ValueError("Ranks replayed different orders or data")
        reference = schedule
    return [(r, m) for r, m, _ in reference if r >= 0], records


def _events(root: Path, phase: str, count: int) -> tuple[list, dict]:
    schedule, rows = read_events(root, phase, count, ranks=RANKS, warmup=3)
    times = defaultdict(list)
    for row in rows:
        times[int(row["rep"]), row["mode"]].append(float(row["ms"]))
    return schedule, {key: max(v) for key, v in times.items()}


def _kernels(db: sqlite3.Connection, schedule: list, pids: dict) -> list[dict]:
    streams = defaultdict(list)
    for pid, start, stop, grid, block, name in db.execute("""
        SELECT (k.globalPid >> 24) & 16777215,k.start,k.end,k.gridX,k.blockX,s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
        WHERE s.value LIKE '%AllGather_STMC%' OR s.value LIKE '%ReduceScatter_LDMC%'
        ORDER BY k.start"""):
        if (grid, block) != (4, 512) or pid not in pids or stop <= start:
            raise ValueError(f"Invalid kernel {pid} {grid} {block}")
        op = next(op for label, op in OPS.items() if label in name)
        streams[pids[pid]].append((op, start, stop))
    data = []
    for rank in sorted(pids.values()):
        k = 0
        previous = 0
        for rep, mode in schedule:
            expected = {mode} if mode in ("ag", "rs") else {"ag", "rs"}
            pair = streams[rank][k : k + len(expected)]
            k += len(expected)
            if {op for op, _, _ in pair} != expected or pair[0][1] < previous:
                raise ValueError(f"Unexpected kernel sequence {rank} {mode} {pair}")
            spans = {op: (a, b) for op, a, b in pair}
            previous = max(b for _, _, b in pair)
            overlap = max(0, min(b for _, _, b in pair) - max(a for _, a, _ in pair)) if len(pair) == 2 else 0
            if "_then_" in mode and (pair[0][0] != mode[:2] or overlap):
                raise ValueError(f"Serial graph violated order {rank} {mode} {pair}")
            if "_parallel_" in mode and not overlap:
                raise ValueError(f"Parallel graph did not overlap {rank} {mode} {pair}")
            ag, rs = (spans.get(op, (None, None)) for op in ("ag", "rs"))
            data.append(
                dict(
                    rep=rep,
                    mode=mode,
                    rank=rank,
                    start=pair[0][1],
                    end=previous,
                    ag_start=ag[0],
                    ag_end=ag[1],
                    rs_start=rs[0],
                    rs_end=rs[1],
                    overlap_ns=overlap,
                )
            )
        if k != len(streams[rank]):
            raise ValueError("Extra collective kernels")
    return data


def _interval(points: list, start: int, stop: int) -> tuple[float, int]:
    # The samples at t cover [t, next t), matching the preceding AG/RS sweep.
    a, b = bisect_right(points, (start, math.inf)) - 1, bisect_right(points, (stop, math.inf))
    if a < 0 or not points or points[-1][0] < stop:
        return 0, -1
    total, bad = 0.0, 0
    for (x, v), (y, _) in pairwise(points[a : b + 1]):
        if not 5000 <= y - x <= 15000:
            bad += 1
            continue
        total += v * (min(y, stop) - max(x, start)) / (y - x)
    return total / (stop - start), bad


def _traffic(db: sqlite3.Connection, kernels: list, devices: dict) -> list[dict]:
    by_type = defaultdict(dict)
    for typ, mid, name in db.execute("SELECT DISTINCT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS"):
        if name in NAMES and (typ & 255) in devices:
            by_type[typ][mid] = NAMES[name]
    if len(by_type) != len(devices) or {devices[t & 255] for t in by_type} != set(devices.values()):
        raise ValueError("Missing GPU counters")
    result = []
    for typ, counters in by_type.items():
        if len(counters) != 8 or set(counters.values()) != set(NAMES.values()):
            raise ValueError(f"Unexpected NVLink counters {counters}")
        rank = devices[typ & 255]
        samples = defaultdict(list)
        for t, mid, v in db.execute(
            "SELECT timestamp,metricId,value FROM GPU_METRICS WHERE typeId=? ORDER BY timestamp", (typ,)
        ):
            if mid in counters and v is not None and math.isfinite(v) and v >= 0:
                samples[counters[mid]].append((t, v))
        for k in kernels:
            if k["rank"] != rank:
                continue
            spans = {"whole": (k["start"], k["end"])}
            if k["overlap_ns"]:
                spans["overlap"] = max(k["ag_start"], k["rs_start"]), min(k["ag_end"], k["rs_end"])
            for region, (a, b) in spans.items():
                values = {name: _interval(samples[name], a, b) for name in NAMES.values()}
                valid = all(bad == 0 for _, bad in values.values())
                rates = {name: v if valid else None for name, (v, _) in values.items()}
                result.append(
                    dict(
                        rep=k["rep"],
                        mode=k["mode"],
                        rank=rank,
                        region=region,
                        start=a,
                        end=b,
                        valid=int(valid),
                        **rates,
                    )
                )
    return result


def profile_windows(root: Path, schedule: list, *, ranks: range, version: int) -> tuple[list, list]:
    """Match one host's CUDA processes and GPU metrics to its global rank slice."""
    lines = re.findall(
        rf"^DEVICE (\d+) (\d+) ([0-9a-f]+) nccl={version} driver=\d+$", (root / "profile.log").read_text(), re.M
    )
    pids = {int(p): int(r) for r, p, _ in lines}
    uuids = {u: int(r) for r, _, u in lines}
    if len(pids) != len(ranks) or len(uuids) != len(ranks) or set(pids.values()) != set(ranks):
        raise ValueError("Missing or duplicate processes or devices")
    with closing(sqlite3.connect(f"file:{root}/metrics.sqlite?mode=ro", uri=True)) as db:
        devices = {}
        for uuid, gpu in db.execute("SELECT uuid,pwGpuId FROM TARGET_INFO_GPU WHERE uuid IS NOT NULL"):
            key = uuid.lower().removeprefix("gpu-").replace("-", "")
            if key in uuids:
                devices[gpu] = uuids[key]
        if set(devices.values()) != set(ranks):
            raise ValueError("Missing GPUs in Nsight Systems device mapping")
        kernels = _kernels(db, schedule, pids)
        return kernels, _traffic(db, kernels, devices)


def report(root: Path) -> None:
    """Keep no-profiler event times separate from Nsys timing and link counters."""
    _, times = _events(root, "time", 30)
    schedule, _ = _events(root, "profile", 10)
    pin = root / "native-version.txt"
    version = {"2.32.2": 23202, "2.32.3": 23203}[pin.read_text().strip()] if pin.exists() else 23202
    kernels, links = profile_windows(root, schedule, ranks=RANKS, version=version)
    _write(root / "kernels.csv", kernels)
    _write(root / "traffic.csv", links)
    _write(root / "trials.csv", [dict(rep=r, mode=m, max_rank_ms=t) for (r, m), t in times.items()])
    summary = []
    for mode in MODES:
        t = [times[r, mode] for r in range(30)]
        base = mode.replace("_parallel_", "_then_")
        pair = [100 * (v / times[r, base] - 1) for r, v in enumerate(t)] if base != mode else []
        rows = [k for k in kernels if k["mode"] == mode]
        stats = dict(
            mode=mode,
            ms=median(t),
            p95_ms=quantiles(t, n=20, method="inclusive")[-1],
            change_pct=median(pair) if pair else None,
            faster=sum(d < 0 for d in pair) if pair else None,
            overlap_ms=median(k["overlap_ns"] for k in rows) / 1e6,
        )
        for op in ("ag", "rs"):
            durations = [(k[op + "_end"] - k[op + "_start"]) / 1e6 for k in rows if k[op + "_end"] is not None]
            stats[op + "_kernel_ms"] = median(durations) if durations else None
        for region in ("whole", "overlap"):
            good = [x for x in links if x["mode"] == mode and x["region"] == region and x["valid"]]
            stats[region + "_valid"] = len(good)
            for direction in ("rx", "tx"):
                for kind in ("user", "protocol"):
                    rates = [x[f"{direction}_requests_{kind}"] + x[f"{direction}_responses_{kind}"] for x in good]
                    stats[f"{region}_{direction}_{kind}_GBs"] = median(rates) if rates else None
        summary.append(stats)
        LOGGER.info("%s", stats)
    _write(root / "summary.csv", summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    report(Path(sys.argv[1]).resolve())
