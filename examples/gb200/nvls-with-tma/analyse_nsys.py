# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export per-GPU GB200 and H800 bandwidth samples intersecting verified single-CTA kernels."""

import argparse
import csv
import json
import math
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean, median


KERNELS = {
    "ag": "ncclSymkDevKernel_AllGather_STMC",
    "rs": "ncclSymkDevKernel_ReduceScatter_LDMC_sum_bf16",
    "upstream-ag": "ncclSymkDevKernel_AllGather_TmaSTMC",
}
# Resolve CUDA_VISIBLE_DEVICES separately for each torchrun process.
QUERY = """
SELECT CASE WHEN o.matches=1 THEN o.gpuId WHEN o.matches IS NULL THEN p.gpuId END,
       k.start, k.end, k.gridX*k.gridY*k.gridZ, s.value
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
LEFT JOIN (SELECT pid,cudaId,min(gpuId) gpuId,count(DISTINCT gpuId) matches
           FROM TARGET_INFO_CUDA_DEVICE WHERE gpuId IS NOT NULL GROUP BY pid,cudaId) o
  ON o.pid=((k.globalPid >> 24) & 16777215) AND o.cudaId=k.deviceId
LEFT JOIN (SELECT DISTINCT pid,gpuId FROM TARGET_INFO_CUDA_DEVICE WHERE gpuId IS NOT NULL) p
  ON p.pid=((k.globalPid >> 24) & 16777215) AND p.gpuId=k.deviceId
WHERE s.value LIKE '%nccl%' ORDER BY k.start
"""
COUNTERS = ["DRAM Read [Sectors]", "DRAM Write [Sectors]"] + [
    f"NVLink {direction} {kind} User Data [Bytes]" for direction in ("RX", "TX") for kind in ("Requests", "Responses")
]
FIELDS = [
    f"{key}_{unit}"
    for key in ("hbm_read", "hbm_write", "hbm", "nvlink_rx", "nvlink_tx", "nvlink")
    for unit in ("GBs", "pct")
]


def _samples(db: sqlite3.Connection, kernel: str, iters: int, frequency: int, *, gpus: int, model: str) -> list[dict]:
    windows = defaultdict(list)
    for gpu, start, end, grid, name in db.execute(QUERY):
        if gpu is None or grid != 1 or name != kernel or start >= end:
            raise ValueError(f"Unexpected GPU {gpu} launch {name} grid={grid}, expected {kernel} grid=1")
        windows[gpu].append((start, end))
    if len(windows) != gpus or any(len(spans) != iters for spans in windows.values()):
        raise ValueError(f"Expected {gpus} GPUs with {iters} {kernel} kernels each")
    nvlink = {"GB200": 900, "H800": 200}[model]
    peaks = {
        gpu: bw / 1e9
        for gpu, name, bw in db.execute("SELECT id,name,memoryBandwidth FROM TARGET_INFO_GPU")
        if bw and bw > 0 and model in name
    }
    ids = {}
    for tid, mid, metric in db.execute("SELECT DISTINCT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS"):
        if tid & 255 in windows and metric in COUNTERS:
            ids[tid, mid] = COUNTERS.index(metric)
    if len(ids) != len(COUNTERS) * gpus or any(
        {v for (t, _), v in ids.items() if t & 255 == gpu} != set(range(6)) for gpu in windows
    ):
        raise ValueError("Need six raw HBM/NVLink counter series per GPU")
    readings = defaultdict(lambda: defaultdict(dict))
    for tid, mid, ts, value in db.execute("SELECT typeId,metricId,timestamp,value FROM GPU_METRICS"):
        if (tid, mid) in ids:
            series = readings[tid & 255][ts]
            idx = ids[tid, mid]
            if idx in series and series[idx] != value:
                raise ValueError(f"Conflicting samples at {ts}")
            series[idx] = value
    rows = []
    for gpu, spans in sorted(windows.items()):
        if gpu not in peaks:
            raise ValueError(f"Missing {model} HBM bandwidth metadata for GPU {gpu}")
        data = readings[gpu]
        times = sorted(data)
        for step, (start, end) in enumerate(spans):
            covered = 0
            for i in range(max(1, bisect_right(times, start)), min(len(times), bisect_right(times, end) + 1)):
                left, right = times[i - 1], times[i]
                dt = right - left
                overlap = min(end, right) - max(start, left)
                values = data[right]
                if (
                    overlap <= 0
                    or dt > 1.5e9 / frequency
                    or len(values) != 6
                    or any(v is None or not math.isfinite(v) or v < 0 for v in values.values())
                ):
                    continue
                read, write, rq, rp, tq, tp = [values[j] / dt for j in range(6)]
                read *= 32
                write *= 32
                rx, tx = rq + rp, tq + tp
                row = dict(gpu=gpu, step=step, start_ns=left, end_ns=right, overlap_ns=overlap)
                for name, rate, peak in (
                    ("hbm_read", read, peaks[gpu]),
                    ("hbm_write", write, peaks[gpu]),
                    ("hbm", read + write, peaks[gpu]),
                    ("nvlink_rx", rx, nvlink),
                    ("nvlink_tx", tx, nvlink),
                    ("nvlink", rx + tx, 2 * nvlink),
                ):
                    row[name + "_GBs"] = rate
                    row[name + "_pct"] = 100 * rate / peak
                rows.append(row)
                covered += overlap
            if covered < 0.95 * (end - start):
                raise ValueError(f"GPU {gpu} step {step} metric coverage below 95%")
    return rows


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


SMEM_KIB = {"stock-rs": 0, "smem-a1-rs": 0, "smem-b1-rs": 227, "smem-b2-rs": 227, "smem-a2-rs": 0}


def _check_smem_launch(db: sqlite3.Connection, case: str) -> None:
    # The pinned SM90 stock LDMC kernel has 72 registers per thread and no static SMEM.
    launches = set(
        db.execute(
            "SELECT DISTINCT gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,staticSharedMemory,dynamicSharedMemory "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=StringIds.id WHERE value LIKE '%nccl%'"
        )
    )
    if launches != {(1, 1, 1, 512, 1, 1, 72, 0, SMEM_KIB[case] * 1024)}:
        raise ValueError(f"Unexpected stock RS launch for {case}: {launches}")


def _smem_pairs(timings: dict[str, dict]) -> list[dict]:
    # A and B use the same library. The original stock reference is separate.
    libraries = {timing["lib"] for case, timing in timings.items() if case != "stock-rs"}
    if len(libraries) != 1 or timings["stock-rs"]["lib"] in libraries:
        raise ValueError("Expected one control library and a distinct stock reference")
    pairs = []
    for label, indices in (("AB", (1,)), ("BA", (2,)), ("pooled", (1, 2))):
        rates = {}
        for arm in ("a", "b"):
            durations = []
            for i in indices:
                timing = timings[f"smem-{arm}{i}-rs"]
                ranks = timing["rank_us"]
                if len(ranks) != 4 or any(len(samples) != timing["iters"] for samples in ranks):
                    raise ValueError("Incomplete rank timings for stock RS")
                durations.extend(max(row) for row in zip(*ranks, strict=True))
            rates[arm] = timings["stock-rs"]["mib"] * 2**20 * 0.75 / (median(durations) * 1000)
        pairs.append(
            dict(
                pair=label, zero_GBs=rates["a"], reserved_GBs=rates["b"], delta_pct=100 * (rates["b"] / rates["a"] - 1)
            )
        )
    return pairs


def main() -> None:
    """Compare profiled event timings and kernel-window hardware rates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--frequency", type=int, default=50000)
    args = parser.parse_args()
    root = args.directory
    summary = []
    comparison = []
    stock = {}
    reference = None
    manifest = root / "rs-cases.txt"
    ws = root / "ws-modes.txt"
    smem = root / "stock-smem-cases.txt"
    smem_timings = {}
    baseline = "stock-rs" if manifest.exists() or smem.exists() else "stock-ag"
    baselines = list(root.glob(f"nvls-*-{baseline}/{baseline}-profile.json"))
    if len(baselines) != 1:
        raise ValueError("Expected one stock result directory")
    base = json.loads(baselines[0].read_text())
    model = next(name for name in ("GB200", "H800") if name in base["model"])
    cases = ["stock-ag", "stock-rs", "hybrid-ag", "hybrid-rs"]
    if model == "GB200":
        cases.append("upstream-ag")
    if manifest.exists():
        cases = manifest.read_text().splitlines()
        if not cases or cases[0] != "stock-rs" or len(set(cases)) != len(cases):
            raise ValueError("Invalid sweep manifest")
    if ws.exists():
        modes = ws.read_text().splitlines()
        if manifest.exists() or modes[:2] != ["stock", "hybrid"] or len(set(modes)) != len(modes):
            raise ValueError("Invalid WS manifest")
        cases = [f"{mode}-{op}" for mode in modes for op in ("ag", "rs")]
    if smem.exists():
        cases = smem.read_text().splitlines()
        if manifest.exists() or ws.exists() or cases != list(SMEM_KIB) or model != "H800" or base["gpus"] != 4:
            raise ValueError("Invalid four-H800 stock RS SMEM matrix")
    hybrid = {}
    direct = {}
    for case in cases:
        op = case.split("-")[-1]
        warps, stages, wait = 16, None, None
        teams = kib = None
        if case.startswith("ws-"):
            _, team, tile, depth, _ = case.split("-")
            teams, kib, stages = int(team[1:]), int(tile[1:]), int(depth[1:])
        elif case.startswith("w"):
            w, depth, wait, _ = case.split("-")
            warps, stages = int(w[1:]), int(depth[1:])
        directory = root / f"nvls-{base['gpus']}gpu-{base['mib']}MiB-bf16-{case}"
        timing = json.loads((directory / f"{case}-profile.json").read_text())
        if any(timing[key] != base[key] for key in ("gpus", "model", "mib", "iters", "warmup")):
            raise ValueError(f"Mismatched configuration for {case}")
        if not timing["profiled"] or timing["op"] != op:
            raise ValueError(f"Expected profiled {op} timings for {case}")
        path = directory / f"{case}.sqlite"
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            if smem.exists():
                _check_smem_launch(db, case)
                smem_timings[case] = timing
            if manifest.exists() or ws.exists():
                blocks = set(
                    db.execute(
                        "SELECT DISTINCT blockX, dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL "
                        "JOIN StringIds ON shortName=StringIds.id WHERE value LIKE '%nccl%'"
                    )
                )
                if len(blocks) != 1 or next(iter(blocks))[0] != warps * 32:
                    raise ValueError(f"Unexpected block shape for {case}: {blocks}")
                required = teams * kib * stages * 1024 if teams else warps * (stages or 0) * 4096
                if next(iter(blocks))[1] < required:
                    raise ValueError(f"Missing shared memory for {case}")
            rows = _samples(
                db, KERNELS.get(case, KERNELS[op]), timing["iters"], args.frequency, gpus=timing["gpus"], model=model
            )
        devices = sorted({row["gpu"] for row in rows})
        config = (devices, timing["mib"], timing["iters"])
        if reference is not None and reference != config:
            raise ValueError("GPU set, size or iteration count changed between cases")
        reference = config
        _write(directory / f"{case}-timeseries.csv", rows)
        per_gpu = []
        for gpu in devices:
            samples = [row for row in rows if row["gpu"] == gpu]
            duration = sum(row["overlap_ns"] for row in samples)
            avg = {key: sum(row[key] * row["overlap_ns"] for row in samples) / duration for key in FIELDS}
            summary.append(dict(case=case, gpu=gpu, covered_ns=duration, **avg))
            per_gpu.append(avg)
        rate = timing["bus_GBs"]
        if case.startswith("stock"):
            stock[op] = rate
        if case.startswith("hybrid"):
            hybrid[op] = rate
        if stages == 0:
            direct[warps] = rate
        comparison.append(
            dict(
                case=case,
                warps=warps if manifest.exists() or ws.exists() or smem.exists() else None,
                **({"dynamic_smem_KiB": SMEM_KIB[case], "registers_per_thread": 72} if smem.exists() else {}),
                tma_warps=teams,
                tile_KiB=kib,
                vs_hybrid_pct=100 * (rate / hybrid[op] - 1) if teams else None,
                stages=stages,
                wait=wait,
                vs_direct_pct=100 * (rate / direct[warps] - 1) if manifest.exists() else None,
                gpus=timing["gpus"],
                model=model,
                mib=timing["mib"],
                median_us=timing["median_us"],
                bus_GBs=rate,
                delta_pct=100 * (rate / stock[op] - 1),
                **{k: mean(row[k] for row in per_gpu) for k in FIELDS},
            )
        )
    if smem.exists():
        _write(root / "stock-smem-pairs.csv", _smem_pairs(smem_timings))
    _write(root / "gpu_metrics.csv", summary)
    _write(root / "comparison.csv", comparison)


if __name__ == "__main__":
    main()
