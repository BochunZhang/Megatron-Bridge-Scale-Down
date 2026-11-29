# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify GPU overlap and summarize collective bandwidth and Nsight GPU metrics."""

import argparse
import csv
import json
import logging
import math
import re
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import NamedTuple


LOGGER = logging.getLogger(__name__)
ROUNDS = 10
LABEL = re.compile(r"nvls-gemm/(\d+)/(\d+)/(ag|rs|gemm/\d+)")
GRAPH_LABEL = re.compile(r"nvls-gemm-graph/(\d+)/(\d+)/(\d+)")
COLLECTIVES = {
    "ag": "ncclSymkDevKernel_AllGather_STMC",
    "rs": "ncclSymkDevKernel_ReduceScatter_LDMC_sum_bf16",
}
TRAFFIC = {
    "hbm_read": ("DRAM Read",),
    "hbm_write": ("DRAM Write",),
    "nvlink_rx_user": ("NVLink RX Requests User Data", "NVLink RX Responses User Data"),
    "nvlink_tx_user": ("NVLink TX Requests User Data", "NVLink TX Responses User Data"),
}
NVLINK_PEAK_GB_PER_S = 900.0  # GB200 per GPU, per direction.

Interval = tuple[int, int]
OutputRow = dict[str, int | float | str | None]
Launches = dict[tuple[int, int, str], list["Kernel"]]


class Kernel(NamedTuple):
    """One CUDA kernel on the physical GPU identified by Nsight Systems."""

    start: int
    end: int
    pid: int
    gpu: int
    stream: int
    name: str
    ctas: int


def _kernel_records(db: sqlite3.Connection, *, graph_replay: bool) -> list[tuple]:
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if graph_replay:
        api_rows = """
            SELECT a.start, a.globalTid, a.correlationId FROM {table} a
            JOIN StringIds s ON s.id = a.nameId
            WHERE s.value GLOB 'cudaGraphLaunch*' OR s.value GLOB 'cuGraphLaunch*'
        """
    else:
        api_rows = "SELECT start, globalTid, correlationId FROM {table}"
    api = " UNION ".join(
        api_rows.format(table=table)
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
        if table in tables
    )
    if not api:
        raise ValueError("Trace has no CUDA API activities to correlate with NVTX ranges")
    graph_columns = ", k.graphId, k.graphNodeId" if graph_replay else ""
    query = f"""
        WITH api AS ({api}), launches AS (
            SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value) AS label
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE ?
        ), mapping AS (
            SELECT pid, cudaId, MIN(gpuId) AS gpu, COUNT(DISTINCT gpuId) AS matches
            FROM TARGET_INFO_CUDA_DEVICE WHERE gpuId IS NOT NULL GROUP BY pid, cudaId
        ), physical AS (
            SELECT DISTINCT pid, gpuId FROM TARGET_INFO_CUDA_DEVICE WHERE gpuId IS NOT NULL
        )
        SELECT DISTINCT l.label, k.start, k.end, (k.globalPid >> 24) & 16777215,
               CASE WHEN m.matches = 1 THEN m.gpu WHEN m.matches IS NULL THEN p.gpuId END,
               k.streamId, s.value, k.gridX * k.gridY * k.gridZ, k.correlationId{graph_columns}
        FROM launches l
        JOIN api a ON l.globalTid = a.globalTid AND a.start >= l.start AND a.start < l.end
        JOIN CUPTI_ACTIVITY_KIND_KERNEL k
          ON a.correlationId = k.correlationId AND (a.globalTid >> 24) = (k.globalPid >> 24)
        JOIN StringIds s ON s.id = k.shortName
        LEFT JOIN mapping m ON m.pid = ((k.globalPid >> 24) & 16777215) AND m.cudaId = k.deviceId
        LEFT JOIN physical p ON p.pid = ((k.globalPid >> 24) & 16777215) AND p.gpuId = k.deviceId
        ORDER BY k.start, k.end
    """
    prefix = "nvls-gemm-graph/%" if graph_replay else "nvls-gemm/%"
    return db.execute(query, (prefix,)).fetchall()


def _eager_kernels(db: sqlite3.Connection) -> Launches:
    kernels = defaultdict(list)
    for label, *values, _ in _kernel_records(db, graph_replay=False):
        match = LABEL.fullmatch(label)
        kernel = Kernel(*values)
        if match is None or kernel.end <= kernel.start or kernel.gpu is None:
            raise ValueError(f"Invalid CUDA launch for {label}: {kernel}")
        rank, trial, operation = match.groups()
        kernels[int(rank), int(trial), operation].append(kernel)
    return dict(kernels)


def _graph_kernels(db: sqlite3.Connection, labels: list[str]) -> tuple[Launches, int]:
    replays = {}
    counts = set()
    for label in labels:
        match = GRAPH_LABEL.fullmatch(label)
        if match is None:
            raise ValueError(f"Invalid CUDA Graph replay range {label}")
        rank, trial, count = map(int, match.groups())
        if (rank, trial) in replays:
            raise ValueError(f"Multiple CUDA Graph replay ranges for rank {rank}, round {trial}")
        replays[rank, trial] = label
        counts.add(count)
    if len(counts) != 1:
        raise ValueError(f"CUDA Graph GEMM count varies across replay ranges: {sorted(counts)}")
    gemm_count = counts.pop()
    by_label = defaultdict(list)
    for label, *values, correlation, graph, node in _kernel_records(db, graph_replay=True):
        kernel = Kernel(*values)
        if kernel.gpu is None or kernel.end <= kernel.start or not graph or not node:
            raise ValueError(f"Invalid CUDA Graph kernel for {label}: {kernel}, graph={graph}, node={node}")
        by_label[label].append((kernel, correlation, graph, node))

    kernels = defaultdict(list)
    captures = {}
    collective_ops = {name: op for op, name in COLLECTIVES.items()}
    for (rank, trial), label in replays.items():
        launches = by_label[label]
        # In node tracing, every child kernel has the parent GraphLaunch
        # correlation ID. Node IDs stay fixed as the captured graph replays.
        parents = {(kernel.pid, correlation, graph) for kernel, correlation, graph, _ in launches}
        if len(parents) != 1:
            raise ValueError(f"Expected one CUDA Graph launch with traced kernel nodes for {label}, got {parents}")
        nodes = {node: kernel.name for kernel, _, _, node in launches}
        if len(nodes) != len(launches):
            raise ValueError(f"Duplicate CUDA Graph kernel nodes for {label}")
        pid, _, graph = next(iter(parents))
        signature = (pid, graph, nodes)
        if captures.setdefault(rank, signature) != signature:
            raise ValueError(f"CUDA Graph or traced node inventory changed for {label}")
        for kernel, _, _, _ in launches:
            op = collective_ops.get(kernel.name)
            if op is None:
                if "nccl" in kernel.name.lower():
                    raise ValueError(f"Unexpected NCCL CUDA Graph kernel for {label}: {kernel.name}")
                op = "gemm"
            kernels[rank, trial, op].append(kernel)
        compute_nodes = len(kernels.get((rank, trial, "gemm"), ()))
        if compute_nodes < gemm_count or (not gemm_count and compute_nodes):
            raise ValueError(f"Declared {gemm_count} GEMMs in {label}, found {compute_nodes} compute kernel nodes")
    return dict(kernels), gemm_count


def _kernels(db: sqlite3.Connection) -> tuple[Launches, int | None]:
    labels = defaultdict(list)
    for (label,) in db.execute("""
        SELECT COALESCE(n.text, s.value) FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
        WHERE n.end IS NOT NULL AND (COALESCE(n.text, s.value) LIKE 'nvls-gemm-graph/%'
                                     OR COALESCE(n.text, s.value) LIKE 'nvls-gemm/%')
    """):
        labels[label.partition("/")[0]].append(label)
    graph = labels["nvls-gemm-graph"]
    if graph:
        if labels["nvls-gemm"]:
            raise ValueError("Trace contains both eager and CUDA Graph launch ranges")
        return _graph_kernels(db, graph)
    return _eager_kernels(db), None


def _union(intervals: list[Interval]) -> list[Interval]:
    result: list[Interval] = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def _intersection(window: Interval, spans: list[Interval]) -> list[Interval]:
    start, end = window
    return [(max(start, lo), min(end, hi)) for lo, hi in spans if lo < end and hi > start]


def _duration(spans: list[Interval]) -> int:
    return sum(end - start for start, end in spans)


def _rounds(
    kernels: Launches, *, ranks: int, rank_offset: int, payload: int, gemm_count: int, graph_replay: bool
) -> tuple[list[OutputRow], dict[tuple[int, int, str], list[Interval]], list[str]]:
    collectives = list(COLLECTIVES)
    gemms = ["gemm"] if graph_replay and gemm_count else [f"gemm/{index}" for index in range(gemm_count)]
    captured_ranks = range(rank_offset, rank_offset + ranks)
    expected = {(rank, trial, op) for rank in captured_ranks for trial in range(ROUNDS) for op in collectives + gemms}
    if kernels.keys() != expected:
        raise ValueError(
            f"Missing launch ranges {sorted(expected - kernels.keys())[:6]}; "
            f"unexpected ranges {sorted(kernels.keys() - expected)[:6]}"
        )
    workers = set()
    rows: list[OutputRow] = []
    windows: dict[tuple[int, int, str], list[Interval]] = {}
    overlap_errors = []
    starts = defaultdict(list)
    finishes = defaultdict(list)
    for rank in captured_ranks:
        identities = {
            (k.pid, k.gpu) for trial in range(ROUNDS) for op in collectives + gemms for k in kernels[rank, trial, op]
        }
        if len(identities) != 1:
            raise ValueError(f"Rank {rank} did not stay in one process on one GPU: {identities}")
        pid, gpu = identities.pop()
        if any(pid == caller or gpu == device for caller, device in workers):
            raise ValueError(f"Multiple ranks share process {pid} or physical GPU {gpu}")
        workers.add((pid, gpu))
        for trial in range(ROUNDS):
            for op, name in COLLECTIVES.items():
                launches = kernels[rank, trial, op]
                if len(launches) != 1 or launches[0].name != name:
                    raise ValueError(f"Rank {rank}, round {trial}, expected one {name}, found {launches}")
            ag = kernels[rank, trial, "ag"][0]
            rs = kernels[rank, trial, "rs"][0]
            mm = [k for op in gemms for k in kernels[rank, trial, op]]
            if not graph_replay:
                mm_streams = {k.stream for k in mm}
                if ag.stream == rs.stream or (gemms and (len(mm_streams) != 1 or mm_streams & {ag.stream, rs.stream})):
                    raise ValueError(f"Rank {rank}, round {trial}, AG, RS and GEMM must use distinct streams")
            starts[trial].append(min(k.start for k in (ag, rs, *mm)))
            finishes[trial].append(max(k.end for k in (ag, rs, *mm)))
            rs_span = (rs.start, rs.end)
            ag_rs = _intersection(rs_span, [(ag.start, ag.end)])
            mm_spans = _union([(k.start, k.end) for k in mm])
            triple = _intersection(ag_rs[0], mm_spans) if ag_rs else []
            if not ag_rs or (gemms and not triple):
                overlap_errors.append(f"rank {rank}, round {trial}")
            windows[gpu, trial, "rs"] = [rs_span]
            windows[gpu, trial, "ag_rs"] = ag_rs
            if gemms:
                windows[gpu, trial, "ag_rs_gemm"] = triple
            rs_ns = rs.end - rs.start
            rows.append(
                {
                    "rank": rank,
                    "gpu": gpu,
                    "round": trial,
                    "ag_ctas": ag.ctas,
                    "rs_ctas": rs.ctas,
                    "ag_start_ns": ag.start,
                    "ag_end_ns": ag.end,
                    "rs_start_ns": rs.start,
                    "rs_end_ns": rs.end,
                    "gemm_start_ns": mm_spans[0][0] if mm else None,
                    "gemm_end_ns": mm_spans[-1][1] if mm else None,
                    "gemm_active_ns": _duration(mm_spans),
                    "ag_logical_gb_per_s": payload / (ag.end - ag.start),
                    "rs_logical_gb_per_s": payload / rs_ns,
                    "rs_overlap_ag_pct": _duration(ag_rs) / rs_ns * 100,
                    "rs_overlap_gemm_pct": _duration(_intersection(rs_span, mm_spans)) / rs_ns * 100,
                    "rs_overlap_ag_gemm_pct": _duration(triple) / rs_ns * 100,
                }
            )
    for trial in range(1, ROUNDS):
        if min(starts[trial]) < max(finishes[trial - 1]):
            raise ValueError(f"Round {trial} started before all GPU work from round {trial - 1} finished")
    return rows, windows, overlap_errors


def _metric_names(raw: bool) -> dict[str, tuple[str, ...]]:
    names = {}
    for key, parts in TRAFFIC.items():
        if raw:
            suffix = " [Sectors]" if key.startswith("hbm") else " [Bytes]"
            names[key] = tuple(name + suffix for name in parts)
        else:
            names[key] = tuple(
                name + (" Bandwidth" if key.startswith("hbm") else "") + " [Throughput %]" for name in parts
            )
    return names


def _metric_rows(
    db: sqlite3.Connection, windows: dict[tuple[int, int, str], list[Interval]], frequency: int
) -> list[OutputRow]:
    gpu_ids = {gpu for gpu, _, _ in windows}
    metadata = {
        gpu: (name, rate) for gpu, name, rate in db.execute("SELECT id, name, memoryBandwidth FROM TARGET_INFO_GPU")
    }
    counters = defaultdict(dict)
    for tid, mid, name in db.execute("SELECT DISTINCT typeId, metricId, metricName FROM TARGET_INFO_GPU_METRICS"):
        gpu = tid & 255
        if gpu in gpu_ids:
            counters[gpu].setdefault(name, set()).add((tid, mid))
    peaks = {}
    source = {}
    selected = {}
    for gpu in sorted(gpu_ids):
        device_name, hbm_bps = metadata.get(gpu, ("", None))
        if not device_name or "GB200" not in device_name or not hbm_bps or hbm_bps <= 0:
            raise ValueError(f"GPU {gpu} is missing GB200 bandwidth metadata")
        peaks[gpu] = {"hbm": hbm_bps / 1e9, "nvlink": NVLINK_PEAK_GB_PER_S}
        names = _metric_names(raw=True)
        raw = all(name in counters[gpu] for group in names.values() for name in group)
        names = _metric_names(raw)
        source[gpu] = "sampled_bytes" if raw else "estimated_from_throughput_pct"
        selected[gpu] = names
        for name in (name for group in names.values() for name in group):
            if len(counters[gpu].get(name, ())) != 1:
                raise ValueError(f"GPU {gpu} needs one sample series for {name}")
    series = {
        next(iter(counters[gpu][name])): name
        for gpu, names in selected.items()
        for group in names.values()
        for name in group
    }
    readings = defaultdict(lambda: defaultdict(dict))
    max_gap = 1.5e9 / frequency
    bounds = [span for spans in windows.values() for span in spans]
    query = "SELECT typeId, metricId, timestamp, value FROM GPU_METRICS WHERE timestamp BETWEEN ? AND ?"
    start = min(a for a, _ in bounds) - math.ceil(max_gap)
    end = max(b for _, b in bounds) + math.ceil(max_gap)
    for tid, mid, ts, value in db.execute(query, (start, end)):
        name = series.get((tid, mid))
        if name is None:
            continue
        ts_readings = readings[tid & 255][ts]
        if name in ts_readings and ts_readings[name] != value:
            raise ValueError(f"GPU {tid & 255} has conflicting values for {name} at {ts} ns")
        ts_readings[name] = value

    rows = []
    for gpu in sorted(gpu_ids):
        names = selected[gpu]
        required = {name for group in names.values() for name in group}
        timestamps = sorted(readings[gpu])
        for (_, trial, region), spans in sorted((key, value) for key, value in windows.items() if key[0] == gpu):
            totals = dict.fromkeys(TRAFFIC, 0.0)
            covered_ns = samples = 0
            for span in spans:
                first, last = span
                left = max(0, bisect_right(timestamps, first) - 1)
                right = bisect_right(timestamps, last)
                for before, after in pairwise(timestamps[left : right + 1]):
                    dt = after - before
                    part = min(last, after) - max(first, before)
                    values = readings[gpu][after]
                    if (
                        part <= 0
                        or dt > max_gap
                        or not required <= values.keys()
                        or any(
                            values[name] is None or not math.isfinite(values[name]) or values[name] < 0
                            for name in required
                        )
                    ):
                        continue
                    covered_ns += part
                    samples += 1
                    for key, group in names.items():
                        peak = peaks[gpu][key.split("_", 1)[0]]
                        value = sum(values[name] for name in group)
                        if source[gpu] == "sampled_bytes":
                            bytes_per_ns = value * (32 if key.startswith("hbm") else 1) / dt
                        else:
                            bytes_per_ns = value * peak / 100
                        totals[key] += bytes_per_ns * part
            span_ns = _duration(spans)
            row: OutputRow = {
                "gpu": gpu,
                "round": trial,
                "region": region,
                "source": source[gpu],
                "hbm_peak_gb_per_s": peaks[gpu]["hbm"],
                "nvlink_peak_per_direction_gb_per_s": peaks[gpu]["nvlink"],
                "window_ns": span_ns,
                "sampled_ns": covered_ns,
                "sample_intervals": samples,
                "coverage_pct": covered_ns / span_ns * 100 if span_ns else 0.0,
            }
            totals["hbm_total"] = totals["hbm_read"] + totals["hbm_write"]
            for key, count in totals.items():
                peak = peaks[gpu][key.split("_", 1)[0]]
                row[f"{key}_gb_per_s"] = count / covered_ns if covered_ns else None
                row[f"{key}_pct_of_peak"] = count / covered_ns / peak * 100 if covered_ns else None
            rows.append(row)
    return rows


def _summary(
    rounds: list[OutputRow],
    metrics: list[OutputRow],
    *,
    ranks: int,
    rank_offset: int,
    payload: int,
    mode: str,
    gemm_count: int,
    graph_replay: bool,
    frequency: int,
    overlap_errors: list[str],
) -> dict:
    def per_round(op: str) -> list[float]:
        result = []
        for trial in range(ROUNDS):
            rows = [row for row in rounds if row["round"] == trial]
            span = max(int(row[f"{op}_end_ns"]) for row in rows) - min(int(row[f"{op}_start_ns"]) for row in rows)
            result.append(payload / span)
        return result

    regions = defaultdict(list)
    for row in metrics:
        regions[row["region"]].append(row)
    bandwidth = {}
    for op in COLLECTIVES:
        values = per_round(op)
        bandwidth[op] = {"rounds": values, "median": median(values), "min": min(values), "max": max(values)}
    return {
        "mode": mode,
        "launch_mode": "cuda_graph" if graph_replay else "eager",
        "ranks": ranks,
        "rank_offset": rank_offset,
        "round_count": ROUNDS,
        "gemms_per_round": gemm_count,
        "gpu_metrics_frequency_hz": frequency,
        "logical_payload_bytes_per_rank": payload,
        "overlap_valid": not overlap_errors,
        "missing_overlap": overlap_errors,
        "bandwidth_scope": (
            "Logical payload over earliest kernel start to latest kernel finish across ranks captured in this trace"
        ),
        "collective_logical_gb_per_s": bandwidth,
        "gpu_metric_medians": {
            region: {
                key: median(values) if (values := [row[key] for row in rows if row[key] is not None]) else None
                for key in rows[0]
                if key.endswith(("_gb_per_s", "_pct_of_peak")) or key == "coverage_pct"
            }
            for region, rows in regions.items()
        },
    }


def _write_csv(path: Path, rows: list[OutputRow]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """Read one Nsight SQLite export and write the per-round and aggregate reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", type=Path, required=True)
    parser.add_argument("--size-mib", type=int, required=True)
    parser.add_argument("--ranks", type=int, required=True, help="Number of ranks captured in this trace")
    parser.add_argument("--rank-offset", type=int, default=0, help="First global rank captured in this trace")
    parser.add_argument("--mode", choices=("gemm", "no-gemm"), required=True)
    parser.add_argument("--gemm-count", type=int, help="Expected GEMMs per round in GEMM mode (infer if omitted)")
    parser.add_argument("--frequency-hz", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if min(args.size_mib, args.frequency_hz) <= 0 or args.ranks < 2:
        parser.error("Expected positive size and frequency, and at least two ranks")
    if args.rank_offset < 0:
        parser.error("Expected nonnegative rank offset")
    if args.gemm_count is not None and args.gemm_count <= 0:
        parser.error("Expected positive GEMM count")
    payload = args.size_mib << 20
    try:
        with closing(sqlite3.connect(f"{args.sqlite.resolve().as_uri()}?mode=ro", uri=True)) as db:
            kernels, graph_count = _kernels(db)
            graph_replay = graph_count is not None
            gemm_count = 0
            if graph_count is not None:
                gemm_count = graph_count
                if bool(gemm_count) != (args.mode == "gemm"):
                    raise ValueError(f"CUDA Graph declares {gemm_count} GEMMs in {args.mode} mode")
                if gemm_count and args.gemm_count is not None and gemm_count != args.gemm_count:
                    raise ValueError(f"CUDA Graph declares {gemm_count} GEMMs, expected {args.gemm_count}")
            elif args.mode == "gemm":
                gemm_count = args.gemm_count or len({op for _, _, op in kernels if op.startswith("gemm/")})
                if not gemm_count:
                    raise ValueError("GEMM mode requires at least one captured GEMM launch")
            rounds, windows, overlap_errors = _rounds(
                kernels,
                ranks=args.ranks,
                rank_offset=args.rank_offset,
                payload=payload,
                gemm_count=gemm_count,
                graph_replay=graph_replay,
            )
            _write_csv(args.output_dir / "rounds.csv", rounds)
            metrics = _metric_rows(db, windows, args.frequency_hz)
        _write_csv(args.output_dir / "gpu_metrics.csv", metrics)
        summary = _summary(
            rounds,
            metrics,
            ranks=args.ranks,
            rank_offset=args.rank_offset,
            payload=payload,
            mode=args.mode,
            gemm_count=gemm_count,
            graph_replay=graph_replay,
            frequency=args.frequency_hz,
            overlap_errors=overlap_errors,
        )
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if overlap_errors:
            raise ValueError(f"Missing requested GPU overlap for {len(overlap_errors)} launches: {overlap_errors[:6]}")
        for gpu in {row["gpu"] for row in rounds}:
            if not any(row["gpu"] == gpu and row["region"] == "rs" and row["sampled_ns"] for row in metrics):
                raise ValueError(f"GPU {gpu} has no valid HBM/NVLink samples during RS")
    except (OSError, ValueError, sqlite3.Error) as error:
        LOGGER.error("Nsight analysis failed: %s", error)
        return 1
    LOGGER.info(
        "Median RS logical bandwidth across captured ranks %d–%d: %.2f GB/s",
        args.rank_offset,
        args.rank_offset + args.ranks - 1,
        summary["collective_logical_gb_per_s"]["rs"]["median"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
