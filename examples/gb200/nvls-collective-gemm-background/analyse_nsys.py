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
DEFAULT_ROUNDS = 10
COMPUTE_NAMES = {"gemm": "GEMM", "rmsnorm": "RMSNorm"}
BACKGROUND_GEMM = "background_gemm"
DELAY_KERNEL = re.compile(r"(?:^|::|\s)spin_kernel(?:\(.*\))?$")
TMA_AG_KERNEL = "ncclSymkDevKernel_AllGather_TmaSTMC"
COLLECTIVE_OPS = {
    "ncclSymkDevKernel_AllGather_STMC": "ag",
    TMA_AG_KERNEL: "ag",
    "ncclSymkDevKernel_ReduceScatter_LDMC_sum_bf16": "rs",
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
Launches = dict[tuple[int, int, str], list["Activity"]]


class Activity(NamedTuple):
    """A CUDA kernel or a source-side copy on a physical GPU."""

    start: int
    end: int
    pid: int
    gpu: int
    stream: int
    name: str
    ctas: int
    bytes: int
    green_context: int = 0


def _activity_records(
    db: sqlite3.Connection, *, compute: str, graph_replay: bool, copies: bool = False
) -> list[tuple]:
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    activity_tables = ("MEMCPY", "MEMCPY2") if copies else ("KERNEL",)
    activity_rows = []
    for suffix in activity_tables:
        table = f"CUPTI_ACTIVITY_KIND_{suffix}"
        if table not in tables:
            continue
        columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        graph_fields = ""
        if graph_replay:
            graph_fields = ", " + ", ".join(
                f"{'k.' + column if column in columns else 'NULL'} AS {column}"
                for column in ("graphId", "graphNodeId")
            )
        if copies:
            values = "'CE payload' AS name, 0 AS ctas, k.bytes"
            joins = ""
            conditions = "WHERE k.bytes > 4"
            if "srcDeviceId" in columns:
                conditions += " AND (k.srcDeviceId IS NULL OR k.srcDeviceId < 0 OR k.srcDeviceId = k.deviceId)"
        else:
            values = "s.value AS name, k.gridX * k.gridY * k.gridZ AS ctas, 0 AS bytes"
            joins = "JOIN StringIds s ON s.id = k.shortName"
            conditions = ""
        green_context = "COALESCE(k.greenContextId, 0)" if not copies and "greenContextId" in columns else "0"
        activity_rows.append(
            f"SELECT k.start, k.end, k.globalPid, k.deviceId, k.streamId, {values}, {green_context} AS greenContextId, "
            f"k.correlationId{graph_fields} "
            f"FROM {table} k {joins} {conditions}"
        )
    if not activity_rows:
        return []
    activities = " UNION ".join(activity_rows)
    api_tables = [table for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER") if table in tables]
    if graph_replay:
        api_tables = [
            table for table in api_tables if "nameId" in {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        ]
        api_rows = """
            SELECT a.start, a.globalTid, a.correlationId FROM {table} a
            JOIN StringIds s ON s.id = a.nameId
            WHERE s.value GLOB 'cudaGraphLaunch*' OR s.value GLOB 'cuGraphLaunch*'
        """
    else:
        api_rows = "SELECT start, globalTid, correlationId FROM {table}"
    api = " UNION ".join(api_rows.format(table=table) for table in api_tables)
    if not api:
        raise ValueError("Trace has no CUDA API activities usable for NVTX launch correlation")
    graph_columns = ", k.graphId, k.graphNodeId" if graph_replay else ""
    query = f"""
        WITH api AS ({api}), launches AS (
            SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value) AS label
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE ?
        ), activities AS ({activities}), mapping AS (
            SELECT pid, cudaId, MIN(gpuId) AS gpu, COUNT(DISTINCT gpuId) AS matches
            FROM TARGET_INFO_CUDA_DEVICE WHERE gpuId IS NOT NULL GROUP BY pid, cudaId
        ), physical AS (
            SELECT DISTINCT pid, gpuId FROM TARGET_INFO_CUDA_DEVICE WHERE gpuId IS NOT NULL
        )
        SELECT DISTINCT l.label, k.start, k.end, (k.globalPid >> 24) & 16777215,
               CASE WHEN m.matches = 1 THEN m.gpu WHEN m.matches IS NULL THEN p.gpuId END,
               k.streamId, k.name, k.ctas, k.bytes, k.greenContextId, k.correlationId{graph_columns}
        FROM launches l
        JOIN api a ON l.globalTid = a.globalTid AND a.start >= l.start AND a.start < l.end
        JOIN activities k
          ON a.correlationId = k.correlationId AND (a.globalTid >> 24) = (k.globalPid >> 24)
        LEFT JOIN mapping m ON m.pid = ((k.globalPid >> 24) & 16777215) AND m.cudaId = k.deviceId
        LEFT JOIN physical p ON p.pid = ((k.globalPid >> 24) & 16777215) AND p.gpuId = k.deviceId
        ORDER BY k.start, k.end
    """
    prefix = f"nvls-{compute}"
    pattern = f"{prefix}-graph/%" if graph_replay else f"{prefix}/%/ag-ce/%" if copies else f"{prefix}/%"
    records = db.execute(query, (pattern,)).fetchall()
    if not (copies and graph_replay):
        return records
    # The same copy can appear in MEMCPY and MEMCPY2, with graph metadata
    # present only in the newer record. Its source activity counts once.
    unique = {}
    for record in records:
        identity, metadata = record[:-2], record[-2:]
        previous = unique.get(identity, (None, None))
        if any(left and right and left != right for left, right in zip(previous, metadata, strict=True)):
            raise ValueError(f"Conflicting CUDA Graph identities for CE AG copy: {record}")
        unique[identity] = tuple(left or right for left, right in zip(previous, metadata, strict=True))
    return [identity + metadata for identity, metadata in unique.items()]


def _ce_shard_bytes(shards: set[int | None]) -> int | None:
    if len(shards) > 1:
        raise ValueError(f"AG paths or shard sizes vary across launch ranges: {shards}")
    shard = next(iter(shards), None)
    if shard is not None and shard <= 4:
        raise ValueError(f"Invalid CE AG shard size {shard} bytes")
    return shard


def _eager_kernels(db: sqlite3.Connection, labels: list[str], *, compute: str) -> tuple[Launches, int | None]:
    operations = rf"ag|rs|{compute}/\d+"
    if compute == "gemm":
        operations += rf"|{BACKGROUND_GEMM}/\d+"
    op_label = re.compile(rf"nvls-{compute}/(\d+)/(\d+)/({operations})")
    ce_label = re.compile(rf"nvls-{compute}/(\d+)/(\d+)/ag-ce/(\d+)")
    ce_labels = {}
    shards: set[int | None] = set()
    for label in labels:
        ce = ce_label.fullmatch(label)
        if ce is not None:
            rank, trial, shard = map(int, ce.groups())
            if (rank, trial) in ce_labels.values():
                raise ValueError(f"Duplicate CE AG launch range {label}")
            ce_labels[label] = (rank, trial)
            shards.add(shard)
        elif (match := op_label.fullmatch(label)) is not None and match[3] == "ag":
            shards.add(None)
    shard = _ce_shard_bytes(shards)
    kernels = defaultdict(list)
    for label, *values, _ in _activity_records(db, compute=compute, graph_replay=False):
        if label in ce_labels:
            raise ValueError(f"Unexpected CUDA kernel inside CE AG launch range {label}: {Activity(*values)}")
        match = op_label.fullmatch(label)
        kernel = Activity(*values)
        if match is None or kernel.end <= kernel.start or kernel.gpu is None:
            raise ValueError(f"Invalid CUDA launch for {label}: {kernel}")
        rank, trial, operation = match.groups()
        kernels[int(rank), int(trial), operation].append(kernel)
    if shard is not None:
        for label, *values, _ in _activity_records(db, compute=compute, graph_replay=False, copies=True):
            if label not in ce_labels:
                raise ValueError(f"Invalid CE AG launch range {label}")
            copy = Activity(*values)
            if copy.end <= copy.start or copy.gpu is None:
                raise ValueError(f"Invalid CE AG activity for {label}: {copy}")
            rank, trial = ce_labels[label]
            kernels[rank, trial, "ag"].append(copy)
    return dict(kernels), shard


def _graph_kernels(
    db: sqlite3.Connection, labels: list[str], *, compute: str, delay_count: int = 0
) -> tuple[Launches, int, int | None]:
    graph_label = re.compile(rf"nvls-{compute}-graph/(\d+)/(\d+)/(\d+)(?:/ce/(\d+))?")
    compute_name = COMPUTE_NAMES[compute]
    replays = {}
    counts = set()
    shards: set[int | None] = set()
    for label in labels:
        match = graph_label.fullmatch(label)
        if match is None:
            raise ValueError(f"Invalid CUDA Graph replay range {label}")
        rank, trial, count = map(int, match.groups()[:3])
        shards.add(int(match[4]) if match[4] is not None else None)
        if (rank, trial) in replays:
            raise ValueError(f"Multiple CUDA Graph replay ranges for rank {rank}, round {trial}")
        replays[rank, trial] = label
        counts.add(count)
    if len(counts) != 1:
        raise ValueError(f"CUDA Graph {compute_name} count varies across replay ranges: {sorted(counts)}")
    compute_count = counts.pop()
    shard = _ce_shard_bytes(shards)
    by_label = defaultdict(list)
    activities = _activity_records(db, compute=compute, graph_replay=True)
    if shard is not None:
        activities.extend(_activity_records(db, compute=compute, graph_replay=True, copies=True))
    for label, *values, correlation, graph, node in activities:
        activity = Activity(*values)
        if activity.gpu is None or activity.end <= activity.start or (not activity.bytes and (not graph or not node)):
            raise ValueError(f"Invalid CUDA Graph activity for {label}: {activity}, graph={graph}, node={node}")
        by_label[label].append((activity, correlation, graph, node))

    kernels = defaultdict(list)
    captures = {}
    for (rank, trial), label in replays.items():
        launches = by_label[label]
        # In node tracing, every child kernel has the parent GraphLaunch
        # correlation ID. Node IDs stay fixed as the captured graph replays.
        parents = {(activity.pid, correlation) for activity, correlation, _, _ in launches}
        graph_ids = {graph for _, _, graph, _ in launches if graph}
        if len(parents) != 1 or len(graph_ids) > 1:
            raise ValueError(
                f"Expected one CUDA Graph launch with traced nodes for {label}, got {parents} and graphs {graph_ids}"
            )
        kernel_names = [(node, activity.name) for activity, _, _, node in launches if not activity.bytes]
        nodes = dict(kernel_names)
        copy_nodes = {node for activity, _, _, node in launches if activity.bytes and node}
        if len(nodes) != len(kernel_names) or nodes.keys() & copy_nodes:
            raise ValueError(f"Duplicate CUDA Graph kernel nodes for {label}")
        pid, _ = next(iter(parents))
        # Copy-only graphs may have no graph ID in the export. The parent
        # launch still correlates each payload copy with its replay range.
        signature = (pid, next(iter(graph_ids), None), nodes, copy_nodes)
        if captures.setdefault(rank, signature) != signature:
            raise ValueError(f"CUDA Graph or traced node inventory changed for {label}")
        delay_nodes = 0
        for kernel, _, _, _ in launches:
            if kernel.bytes:
                kernels[rank, trial, "ag"].append(kernel)
                continue
            if delay_count and DELAY_KERNEL.search(kernel.name):
                delay_nodes += 1
                continue
            op = COLLECTIVE_OPS.get(kernel.name)
            if op == "ag" and shard is not None:
                raise ValueError(f"Unexpected AG kernel inside CE CUDA Graph launch range {label}: {kernel.name}")
            if op is None:
                if "nccl" in kernel.name.lower():
                    raise ValueError(f"Unexpected NCCL CUDA Graph kernel for {label}: {kernel.name}")
                op = compute
            kernels[rank, trial, op].append(kernel)
        if delay_nodes != delay_count:
            raise ValueError(f"Expected {delay_count} delay kernels in {label}, found {delay_nodes}")
        compute_nodes = len(kernels.get((rank, trial, compute), ()))
        if compute_nodes < compute_count or (not compute_count and compute_nodes):
            raise ValueError(
                f"Declared {compute_count} {compute_name}s in {label}, found {compute_nodes} compute kernel nodes"
            )
    return dict(kernels), compute_count, shard


def _kernels(
    db: sqlite3.Connection, *, compute: str = "gemm"
) -> tuple[Launches, int | None, int | None, dict[str, float], dict[str, int], bool]:
    prefix = f"nvls-{compute}"
    labels = defaultdict(list)
    for (label,) in db.execute(
        """
        WITH ranges AS (
            SELECT COALESCE(n.text, s.value) AS label
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
            WHERE n.end IS NOT NULL
        )
        SELECT label FROM ranges WHERE label LIKE ? OR label LIKE ? OR label LIKE ? OR label LIKE ? OR label = ?
        """,
        (f"{prefix}/%", f"{prefix}-graph/%", f"{prefix}-delay-us/%", f"{prefix}-green/%", f"{prefix}-rs-tma-store"),
    ):
        labels[label.partition("/")[0]].append(label)
    delay_labels = set(labels[f"{prefix}-delay-us"])
    if len(delay_labels) > 1:
        raise ValueError(f"Operation delays vary across captured ranks: {sorted(delay_labels)}")
    delays_us = {}
    if delay_labels:
        delay_label = delay_labels.pop()
        _, *values = delay_label.split("/")
        if len(values) not in (2, 3):
            raise ValueError(f"Invalid operation delay range {delay_label}")
        try:
            delays = dict(zip(("ag", "rs", compute)[: len(values)], map(float, values), strict=True))
        except ValueError as error:
            raise ValueError(f"Invalid operation delay range {delay_label}") from error
        if any(not math.isfinite(value) or value < 0 for value in delays.values()):
            raise ValueError(f"Invalid operation delay range {delay_label}")
        delays_us = {op: value for op, value in delays.items() if value > 0}
    green_labels = set(labels[f"{prefix}-green"])
    green_sms = {}
    if green_labels:
        if (
            len(green_labels) != 1
            or (match := re.fullmatch(rf"{prefix}-green/(\d+)/(\d+)", next(iter(green_labels)))) is None
        ):
            raise ValueError(f"Invalid or inconsistent green context ranges: {sorted(green_labels)}")
        green_sms = {op: sms for op, sms in zip(("ag", "rs"), map(int, match.groups()), strict=True) if sms > 0}
    rs_tma_store = bool(labels[f"{prefix}-rs-tma-store"])
    graph = labels[f"{prefix}-graph"]
    if graph:
        if labels[prefix]:
            raise ValueError("Trace contains both eager and CUDA Graph launch ranges")
        kernels, compute_count, shard = _graph_kernels(db, graph, compute=compute, delay_count=len(delays_us))
        return kernels, compute_count, shard, delays_us, green_sms, rs_tma_store
    kernels, shard = _eager_kernels(db, labels[prefix], compute=compute)
    return kernels, None, shard, delays_us, green_sms, rs_tma_store


def _ag_transport(kernels: Launches, *, ag_shard_bytes: int | None) -> str | None:
    if ag_shard_bytes is not None:
        return "ce-multicast"
    names = {activity.name for (_, _, op), activities in kernels.items() if op == "ag" for activity in activities}
    if len(names) > 1:
        raise ValueError(f"AllGather kernel varies across captured launches: {sorted(names)}")
    if not names:
        return None
    return "tma-stmc" if TMA_AG_KERNEL in names else "stmc"


def _green_context_ids(kernels: Launches, green_sms: dict[str, int]) -> dict[int, dict[str, int]]:
    by_rank: dict[int, dict[str, int]] = defaultdict(dict)
    for (rank, trial, name), activities in kernels.items():
        op = name.partition("/")[0]
        partition = op if op in green_sms else "remaining"
        ids = {activity.green_context for activity in activities if not activity.bytes}
        if not ids:
            continue  # Copy-engine activities do not use SMs.
        if len(ids) != 1 or 0 in ids:
            raise ValueError(f"Rank {rank}, round {trial}, expected one green context for {name}, found {ids}")
        context = ids.pop()
        if by_rank[rank].setdefault(partition, context) != context:
            raise ValueError(f"Rank {rank}, round {trial}, green context changed within the {partition} partition")
    for rank, partitions in by_rank.items():
        if len(set(partitions.values())) != len(partitions):
            raise ValueError(f"Rank {rank} reused a green context across disjoint partitions: {partitions}")
    return dict(by_rank)


def _union(intervals: list[Interval]) -> list[Interval]:
    result: list[Interval] = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def _intersection(windows: list[Interval], spans: list[Interval]) -> list[Interval]:
    return [(max(start, lo), min(end, hi)) for start, end in windows for lo, hi in spans if lo < end and hi > start]


def _duration(spans: list[Interval]) -> int:
    return sum(end - start for start, end in spans)


def _rounds(
    kernels: Launches,
    *,
    ranks: int,
    rank_offset: int,
    round_count: int,
    payload: int,
    collectives: tuple[str, ...],
    compute_count: int,
    graph_replay: bool,
    ag_shard_bytes: int | None,
    compute: str = "gemm",
    background_gemm_count: int = 0,
) -> tuple[list[OutputRow], dict[tuple[int, int, str], list[Interval]], list[str]]:
    compute_ops = (
        (compute,) if graph_replay and compute_count else tuple(f"{compute}/{index}" for index in range(compute_count))
    )
    background_ops = tuple(f"{BACKGROUND_GEMM}/{index}" for index in range(background_gemm_count))
    operations = collectives + compute_ops + background_ops
    captured_ranks = range(rank_offset, rank_offset + ranks)
    trials = range(round_count)
    expected = {(rank, trial, op) for rank in captured_ranks for trial in trials for op in operations}
    if kernels.keys() != expected:
        raise ValueError(
            f"Missing launch ranges {sorted(expected - kernels.keys())[:6]}; "
            f"unexpected ranges {sorted(kernels.keys() - expected)[:6]}"
        )
    multicast_spans = {}
    if ag_shard_bytes is not None:
        if "ag" not in collectives:
            raise ValueError("Trace declares CE AllGather with --no-ag")
        if payload % ag_shard_bytes or payload // ag_shard_bytes < captured_ranks.stop:
            raise ValueError(f"CE AG shard size {ag_shard_bytes} does not fit {payload} bytes and captured ranks")
        for trial in trials:
            multicast_spans[trial] = _union(
                [(copy.start, copy.end) for rank in captured_ranks for copy in kernels[rank, trial, "ag"]]
            )
    workers = set()
    rows: list[OutputRow] = []
    windows: dict[tuple[int, int, str], list[Interval]] = {}
    overlap_errors = []
    starts = defaultdict(list)
    finishes = defaultdict(list)
    metric_region = collectives[-1] if collectives else compute
    for rank in captured_ranks:
        identities = {(k.pid, k.gpu) for trial in trials for op in operations for k in kernels[rank, trial, op]}
        if len(identities) != 1:
            raise ValueError(f"Rank {rank} did not stay in one process on one GPU: {identities}")
        pid, gpu = identities.pop()
        if any(pid == caller or gpu == device for caller, device in workers):
            raise ValueError(f"Multiple ranks share process {pid} or physical GPU {gpu}")
        workers.add((pid, gpu))
        for trial in trials:
            by_op = {op: kernels[rank, trial, op] for op in collectives}
            for op, launches in by_op.items():
                if op == "ag" and ag_shard_bytes is not None:
                    copied = sum(copy.bytes for copy in launches)
                    if any(copy.bytes <= 4 for copy in launches) or copied != ag_shard_bytes:
                        raise ValueError(
                            f"Rank {rank}, round {trial}, expected {ag_shard_bytes} CE AG shard bytes, found {copied}"
                        )
                    continue
                if len(launches) != 1 or COLLECTIVE_OPS.get(launches[0].name) != op:
                    raise ValueError(
                        f"Rank {rank}, round {trial}, expected one symmetric {op.upper()} kernel, found {launches}"
                    )
            if compute_ops:
                by_op[compute] = [k for op in compute_ops for k in kernels[rank, trial, op]]
            if background_ops:
                by_op[BACKGROUND_GEMM] = [k for op in background_ops for k in kernels[rank, trial, op]]
            if not graph_replay:
                streams = [{(k.green_context, k.stream) for k in launches} for launches in by_op.values()]
                if any(len(ids) != 1 for ids in streams) or len(set().union(*streams)) != len(streams):
                    raise ValueError(f"Rank {rank}, round {trial}, enabled operations must use distinct streams")
            spans = {op: _union([(k.start, k.end) for k in launches]) for op, launches in by_op.items()}
            starts[trial].append(min(span[0][0] for span in spans.values()))
            finishes[trial].append(max(span[-1][1] for span in spans.values()))
            ag_spans = spans.get("ag", [])
            rs_spans = spans.get("rs", [])
            compute_spans = spans.get(compute, [])
            # Every captured CE multicast source writes to all ranks, including
            # during gaps in this rank's own copy activity.
            ag_activity = multicast_spans.get(trial, ag_spans)
            ag_rs = _intersection(rs_spans, ag_activity)
            rs_compute = _intersection(rs_spans, compute_spans)
            triple = _intersection(ag_rs, compute_spans)
            windows[gpu, trial, metric_region] = ag_activity if metric_region == "ag" else spans[metric_region]
            if len(collectives) == 2:
                windows[gpu, trial, "ag_rs"] = ag_rs
                if compute_ops:
                    windows[gpu, trial, f"ag_rs_{compute}"] = triple
                overlap = triple if compute_ops else ag_rs
            elif collectives and compute_ops:
                overlap = rs_compute if metric_region == "rs" else _intersection(ag_activity, compute_spans)
                windows[gpu, trial, f"{metric_region}_{compute}"] = overlap
            else:
                overlap = None
            if overlap is not None and not overlap:
                overlap_errors.append(f"rank {rank}, round {trial}")
            background_fields: OutputRow = {}
            if background_ops:
                background_spans = spans[BACKGROUND_GEMM]
                background_overlap = _intersection(compute_spans, background_spans)
                overlap_ns = _duration(background_overlap)
                windows[gpu, trial, BACKGROUND_GEMM] = background_spans
                windows[gpu, trial, "gemm_background_gemm"] = background_overlap
                background_fields = {
                    "background_gemm_start_ns": background_spans[0][0],
                    "background_gemm_end_ns": background_spans[-1][1],
                    "background_gemm_active_ns": _duration(background_spans),
                    "gemm_overlap_background_gemm_ns": overlap_ns,
                    "gemm_overlap_background_gemm_pct": overlap_ns / _duration(compute_spans) * 100,
                }
            ag_start, ag_end = (ag_spans[0][0], ag_spans[-1][1]) if ag_spans else (None, None)
            rs_ns = _duration(rs_spans)
            rows.append(
                {
                    "rank": rank,
                    "gpu": gpu,
                    "round": trial,
                    "ag_ctas": by_op["ag"][0].ctas if ag_spans and ag_shard_bytes is None else None,
                    "rs_ctas": by_op["rs"][0].ctas if rs_spans else None,
                    "ag_start_ns": ag_start,
                    "ag_end_ns": ag_end,
                    "ag_shard_bytes": ag_shard_bytes,
                    "ag_payload_active_ns": _duration(ag_spans) if ag_shard_bytes is not None else None,
                    "ag_payload_span_logical_gb_per_s": (
                        payload / (ag_activity[-1][1] - ag_activity[0][0]) if ag_shard_bytes is not None else None
                    ),
                    "rs_start_ns": rs_spans[0][0] if rs_spans else None,
                    "rs_end_ns": rs_spans[-1][1] if rs_spans else None,
                    f"{compute}_start_ns": compute_spans[0][0] if compute_spans else None,
                    f"{compute}_end_ns": compute_spans[-1][1] if compute_spans else None,
                    f"{compute}_active_ns": _duration(compute_spans),
                    "ag_logical_gb_per_s": (
                        payload / (ag_end - ag_start)
                        if ag_shard_bytes is None and ag_start is not None and ag_end is not None
                        else None
                    ),
                    "rs_logical_gb_per_s": payload / rs_ns if rs_ns else None,
                    "rs_overlap_ag_pct": _duration(ag_rs) / rs_ns * 100 if rs_ns and ag_spans else None,
                    f"rs_overlap_{compute}_pct": _duration(rs_compute) / rs_ns * 100 if rs_ns else None,
                    f"rs_overlap_ag_{compute}_pct": _duration(triple) / rs_ns * 100 if rs_ns and ag_spans else None,
                    **background_fields,
                }
            )
    for trial in range(1, round_count):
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
    round_count: int,
    payload: int,
    collectives: tuple[str, ...],
    mode: str,
    compute: str,
    compute_count: int,
    graph_replay: bool,
    ag_transport: str | None,
    ag_shard_bytes: int | None,
    rs_tma_store: bool,
    frequency: int,
    overlap_errors: list[str],
) -> dict:
    def per_round(op: str) -> list[float]:
        result = []
        for trial in range(round_count):
            rows = [row for row in rounds if row["round"] == trial]
            span = max(int(row[f"{op}_end_ns"]) for row in rows) - min(int(row[f"{op}_start_ns"]) for row in rows)
            result.append(payload / span)
        return result

    regions = defaultdict(list)
    for row in metrics:
        regions[row["region"]].append(row)
    bandwidth = {}
    for op in collectives:
        if op == "ag" and ag_shard_bytes is not None:
            continue
        values = per_round(op)
        bandwidth[op] = {"rounds": values, "median": median(values), "min": min(values), "max": max(values)}
    ce_ag = {}
    if ag_shard_bytes is not None:
        values = per_round("ag")
        ce_ag = {
            "ag_payload_span_logical_gb_per_s": {
                "rounds": values,
                "median": median(values),
                "min": min(values),
                "max": max(values),
            },
            "ag_shard_bytes": ag_shard_bytes,
            "ag_payload_span_scope": (
                "Full logical AG output bytes over the first-to-last CE payload copy across captured source ranks. "
                "Overlap uses the union of captured payload intervals. AG synchronization is outside this measurement."
            ),
        }
    return {
        "mode": mode,
        "collectives": collectives,
        "ag_transport": ag_transport,
        "rs_transport": ("ldmc-tma-store" if rs_tma_store else "ldmc") if "rs" in collectives else None,
        "launch_mode": "cuda_graph" if graph_replay else "eager",
        "ranks": ranks,
        "rank_offset": rank_offset,
        "round_count": round_count,
        f"{compute}s_per_round": compute_count,
        "gpu_metrics_frequency_hz": frequency,
        "logical_payload_bytes_per_rank": payload if collectives else None,
        "overlap_valid": not overlap_errors,
        "missing_overlap": overlap_errors,
        "bandwidth_scope": (
            "Logical payload over earliest kernel start to latest kernel finish across ranks captured in this trace"
        ),
        "collective_logical_gb_per_s": bandwidth,
        **ce_ag,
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


def main(*, compute: str = "gemm") -> int:
    """Read one Nsight SQLite export and write the per-round and aggregate reports."""
    compute_name = COMPUTE_NAMES[compute]
    no_compute = f"no-{compute}"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", type=Path, required=True)
    parser.add_argument("--size-mib", type=int, help="Full AG output or RS input per rank, required for collectives")
    parser.add_argument("--ranks", type=int, required=True, help="Number of ranks captured in this trace")
    parser.add_argument("--rank-offset", type=int, default=0, help="First global rank captured in this trace")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="Expected measured rounds (default: 10)")
    parser.add_argument("--mode", choices=(compute, no_compute), required=True)
    parser.add_argument("--no-ag", dest="ag", action="store_false", help="Expect no AllGather")
    parser.add_argument("--no-rs", dest="rs", action="store_false", help="Expect no ReduceScatter")
    parser.add_argument(
        f"--{compute}-count",
        dest="compute_count",
        type=int,
        help=f"Expected {compute_name} calls per round in {compute_name} mode (infer if omitted)",
    )
    if compute == "gemm":
        parser.add_argument("--background-gemm-count", type=int, help="Expected full-size background GEMMs per round")
    else:
        parser.set_defaults(background_gemm_count=None)
    parser.add_argument("--frequency-hz", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    collectives = tuple(op for op, enabled in (("ag", args.ag), ("rs", args.rs)) if enabled)
    has_compute = args.mode == compute
    enabled_ops = (*collectives, compute) if has_compute else collectives
    if not enabled_ops:
        parser.error(f"Expect AllGather, ReduceScatter, or {compute_name}")
    if (args.size_mib is None and collectives) or (args.size_mib is not None and args.size_mib <= 0):
        parser.error("A positive --size-mib is required for collective traces")
    if min(args.frequency_hz, args.ranks, args.rounds) <= 0:
        parser.error("Expected positive frequency, captured rank count, and round count")
    if args.rank_offset < 0:
        parser.error("Expected nonnegative rank offset")
    if args.compute_count is not None and args.compute_count <= 0:
        parser.error(f"Expected positive {compute_name} count")
    if args.background_gemm_count is not None and (args.background_gemm_count <= 0 or not has_compute or collectives):
        parser.error("--background-gemm-count must be positive and requires --mode gemm --no-ag --no-rs")
    payload = (args.size_mib or 0) << 20
    metric_region = collectives[-1] if collectives else compute
    try:
        with closing(sqlite3.connect(f"{args.sqlite.resolve().as_uri()}?mode=ro", uri=True)) as db:
            kernels, graph_count, ag_shard_bytes, delays_us, green_sms, rs_tma_store = _kernels(db, compute=compute)
            if rs_tma_store and not args.rs:
                raise ValueError("Trace declares an RS TMA store with --no-rs")
            if delays_us.keys() - set(enabled_ops):
                raise ValueError("Trace declares a delay for a disabled operation")
            if (not has_compute and green_sms.keys() - set(collectives)) or (
                "ag" in green_sms and ag_shard_bytes is not None
            ):
                raise ValueError("Trace declares an SM partition incompatible with the workload")
            graph_replay = graph_count is not None
            if args.background_gemm_count and graph_replay:
                raise ValueError("--background-gemm-count requires an eager trace")
            compute_count = 0
            if graph_count is not None:
                compute_count = graph_count
                if bool(compute_count) != has_compute:
                    raise ValueError(f"CUDA Graph declares {compute_count} {compute_name}s in {args.mode} mode")
                if compute_count and args.compute_count is not None and compute_count != args.compute_count:
                    raise ValueError(
                        f"CUDA Graph declares {compute_count} {compute_name}s, expected {args.compute_count}"
                    )
            elif has_compute:
                compute_count = args.compute_count or len({op for _, _, op in kernels if op.startswith(f"{compute}/")})
                if not compute_count:
                    raise ValueError(f"{compute_name} mode requires at least one captured {compute_name} launch")
            rounds, windows, overlap_errors = _rounds(
                kernels,
                ranks=args.ranks,
                rank_offset=args.rank_offset,
                round_count=args.rounds,
                payload=payload,
                collectives=collectives,
                compute_count=compute_count,
                graph_replay=graph_replay,
                ag_shard_bytes=ag_shard_bytes,
                compute=compute,
                background_gemm_count=args.background_gemm_count or 0,
            )
            ag_transport = _ag_transport(kernels, ag_shard_bytes=ag_shard_bytes)
            green_context_ids = _green_context_ids(kernels, green_sms) if green_sms else {}
            _write_csv(args.output_dir / "rounds.csv", rounds)
            metrics = _metric_rows(db, windows, args.frequency_hz)
        _write_csv(args.output_dir / "gpu_metrics.csv", metrics)
        summary = _summary(
            rounds,
            metrics,
            ranks=args.ranks,
            rank_offset=args.rank_offset,
            round_count=args.rounds,
            payload=payload,
            collectives=collectives,
            mode=args.mode,
            compute=compute,
            compute_count=compute_count,
            graph_replay=graph_replay,
            ag_transport=ag_transport,
            ag_shard_bytes=ag_shard_bytes,
            rs_tma_store=rs_tma_store,
            frequency=args.frequency_hz,
            overlap_errors=overlap_errors,
        )
        if delays_us:
            summary["delay_us"] = delays_us
        if green_sms:
            summary.update(green_sms=green_sms, green_context_ids=green_context_ids)
        if args.background_gemm_count:
            overlap_pct = [row["gemm_overlap_background_gemm_pct"] for row in rounds]
            summary["background_gemms_per_round"] = args.background_gemm_count
            summary["gemm_overlap_background_gemm_pct"] = {
                "median": median(overlap_pct),
                "min": min(overlap_pct),
                "max": max(overlap_pct),
            }
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if overlap_errors and not delays_us:
            raise ValueError(f"Missing requested GPU overlap for {len(overlap_errors)} launches: {overlap_errors[:6]}")
        for gpu in {row["gpu"] for row in rounds}:
            if not any(row["gpu"] == gpu and row["region"] == metric_region and row["sampled_ns"] for row in metrics):
                raise ValueError(f"GPU {gpu} has no valid HBM/NVLink samples during {metric_region.upper()}")
    except (OSError, ValueError, sqlite3.Error) as error:
        LOGGER.error("Nsight analysis failed: %s", error)
        return 1
    bandwidth = summary["collective_logical_gb_per_s"].get(metric_region)
    if bandwidth is not None:
        LOGGER.info(
            "Median %s logical bandwidth across captured ranks %d–%d: %.2f GB/s",
            metric_region.upper(),
            args.rank_offset,
            args.rank_offset + args.ranks - 1,
            bandwidth["median"],
        )
    else:
        LOGGER.info("Wrote Nsight analysis to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
