# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attribute CUDA Graph nodes and per-device Nsys counters to measured replays."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import sqlite3
import subprocess
import sys
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile, ZipFile


# Share the byte conversions and normalization denominators with the GB200 HBM study.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "gb200/hbm-conflict"))
from analyse_ce_hbm_overlap import (  # noqa: E402
    _RAW_METRICS,
    _TRAFFIC_COUNTERS,
    _sample_values,
    _traffic_metrics,
    _weighted_metrics,
)
from analyse_hbm_conflict import Sample, overlap_ns  # noqa: E402


sys.path.insert(0, str(Path(__file__).resolve().parent))
from ce_trace import _ce_channels, _ce_payloads  # noqa: E402
from stock_nccl import STOCK_SYNC_EVENTS  # noqa: E402


_LOG = logging.getLogger(__name__)
_TABLES = (
    "^NVTX_EVENTS$,^StringIds$,^CUPTI_ACTIVITY_KIND_RUNTIME$,^CUPTI_ACTIVITY_KIND_KERNEL$,"
    "^CUPTI_ACTIVITY_KIND_MEMCPY$,^TARGET_INFO_GPU$,^TARGET_INFO_GPU_METRICS$,^GPU_METRICS$"
)
_COMM = "ncclSymkDevKernel_Persistent_Multimem_Plan"
_STOCK = "stock-2.32.3"
_STOCK_KERNELS = {
    "ag": "ncclSymkDevKernel_AllGather_STMC",
    "rs": "ncclSymkDevKernel_ReduceScatter_LDMC_sum_bf16",
}
_FAKE_FIELDS = ("fake_rank", "rank_is_fake", "rs_pause_site", "plan_specialized")
_RMSNORM_SHAPES = {"rmsnorm": (98304, 256, 0), "rmsnorm_hidden": (4096, 5120, 0)}
_H800_SHAPES = {
    "gemm_with_margin": (4096, 17408, 5120),
    "gemm_more_wave_with_margin": (4096, 6144, 5120),
    **_RMSNORM_SHAPES,
}
_H800_COUNTERS = {key: names for key, names in _TRAFFIC_COUNTERS.items() if not key.startswith("c2c_")}
_H800_RAW = {name for names in _H800_COUNTERS.values() for name in names}
_LAUNCHES = """
    SELECT COALESCE(v.text, t.value), r.globalTid >> 24, r.correlationId
    FROM NVTX_EVENTS v LEFT JOIN StringIds t ON v.textId=t.id
    JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.globalTid=v.globalTid AND r.start BETWEEN v.start AND v.end
    JOIN StringIds s ON s.id=r.nameId
    WHERE COALESCE(v.text,t.value) LIKE 'influence/%' AND s.value LIKE 'cudaGraphLaunch%'
"""
_NODES = """
    SELECT k.globalPid >> 24 AS pid, k.correlationId, k.deviceId, k.graphId, k.graphNodeId, k.streamId,
           k.start, k.end,
           s.value AS name, k.gridX*k.gridY*k.gridZ AS grid, k.blockX*k.blockY*k.blockZ AS threads,
           k.clusterX*k.clusterY*k.clusterZ AS cluster, k.maxActiveClusters AS slots,
           k.dynamicSharedMemory AS smem
    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
    WHERE k.graphId>0 AND k.graphNodeId>0 ORDER BY k.start
"""


def _replays(db, cfgs, channels):
    # Correlation IDs repeat across processes. NVTX describes the launch, not the GPU time span.
    launches = {}
    for label, pid, correlation in db.execute(_LAUNCHES):
        _, rank, mode, value, repeat = label.split("/")
        key = (int(rank), mode, int(value), int(repeat))
        if (pid, correlation) in launches:
            raise ValueError(f"Duplicate graph launch {label}")
        launches[pid, correlation] = key
    expected = {
        (rank, mode, value, repeat)
        for rank, cfg in cfgs.items()
        for mode, value in cfg["cases"]
        for repeat in range(cfg["groups"])
    }
    if set(launches.values()) != expected or len(launches) != len(expected):
        raise ValueError("Missing or duplicate NVTX/graph launches. Check capture and rank metadata")
    replays = defaultdict(list)
    for node in db.execute(_NODES):
        key = launches.get((node["pid"], node["correlationId"]))
        if key is not None:
            replays[key].append(node)
    if set(replays) != expected:
        raise ValueError("Missing graph nodes. Use --cuda-graph-trace=node")
    payloads = _ce_payloads(db, launches, cfgs, channels) if channels is not None else {}
    for key, nodes in replays.items():
        if key[1] == "ce_ag":
            copy = payloads.get(key)
            if copy is None or any(copy[k] != nodes[0][k] for k in ("deviceId", "graphId")):
                raise ValueError(f"Missing or mismatched CE AG payload for replay {key}")
            yield key, nodes, copy
        else:
            yield key, nodes, None


def _rs_pause_position(cfgs):
    positions = {cfg.get("rs_pause_position", "unknown") for cfg in cfgs.values()}
    if positions == {"none"} and all(cfg.get("comm_variant") == _STOCK for cfg in cfgs.values()):
        return "none"
    if len(positions) != 1 or not positions <= {"before-stg", "after-stg", "unknown"}:
        raise ValueError(f"Unknown or inconsistent RS pause position: {positions}")
    return positions.pop()


def _check_fake_ranks(cfgs: dict[int, dict[str, Any]], variant: str) -> None:
    # A node's trace need not contain the selected global rank. Older V6
    # manifests predate rank selection and always ran fake communication.
    first = next(iter(cfgs.values()))
    target = first.get("fake_rank", "all")
    # Before BF16 specialization both roles always used the generic kernel.
    specialized = first.get("plan_specialized", False)
    for rank, cfg in cfgs.items():
        if type(specialized) is not bool or cfg.setdefault("plan_specialized", False) is not specialized:
            raise ValueError(f"Inconsistent V6 Plan specialization on rank {rank}")
        if variant == "v6-fake":
            cfg.setdefault("fake_rank", "all")
            cfg.setdefault("rank_is_fake", True)
            if target != "all":
                raise ValueError("Expected all fake ranks for v6-fake")
        elif type(cfg.get("fake_rank")) is not int or not 0 <= cfg["fake_rank"] < cfg["world"]:
            raise ValueError(f"Invalid global fake rank on rank {rank}")
        is_fake = target == "all" or target == rank
        if (
            cfg.get("fake_rank") != target
            or cfg.get("rank_is_fake") is not is_fake
            or cfg.get("rs_pause_position") != "after-stg"
            or cfg.get("rs_pause_site") != ("after-xor" if is_fake else "after-stg")
            or any(mode == "ce_ag" for mode, _ in cfg["cases"])
        ):
            raise ValueError(f"Inconsistent V6 fake rank, RS pause site or CE schedule on rank {rank}")


def _split_nodes(nodes, mode, cfg):
    stock = cfg.get("comm_variant") == _STOCK
    marker = "nccl" if stock else _COMM
    comm = [n for n in nodes if marker in n["name"]]
    idle = [n for n in nodes if "fsdpPlaceholder" in n["name"]]
    if len(comm) != int(mode in {"ag", "rs"}) or len(idle) != int(mode == "placeholder"):
        raise ValueError(f"Unexpected background kernels for {mode}")
    bg = (comm or idle or [None])[0]
    if comm and stock and not re.search(rf"\b{_STOCK_KERNELS[mode]}\b", bg["name"]):
        raise ValueError(f"Expected stock {_STOCK_KERNELS[mode]}, observed {bg['name']}")
    if comm and cfg.get("comm_variant") in ("v6-fake", "v6-mixed"):
        if cfg["plan_specialized"]:
            suffix = "_Fake_BF16" if cfg["rank_is_fake"] else "_Real_BF16"
        else:
            suffix = "" if cfg["rank_is_fake"] else "_Real"
        if not re.search(rf"\b{_COMM}{suffix}\b", bg["name"]):
            raise ValueError(f"Persistent Plan kernel disagrees on rank {cfg['rank']}, expected {_COMM}{suffix}")
    # Older single-CTA rank manifests did not store direction-specific widths.
    width = cfg.get(f"{mode}_ctas", 1) if comm else 1
    if bg and (
        bg["grid"] != width
        or bg["threads"] != 512
        or (idle and bg["smem"] != 131072)
        # Stock uses NCCL's native CGA policy. Only a persistent Plan requires one cluster.
        or (comm and not stock and bg["cluster"] != width)
    ):
        raise ValueError(f"Unexpected CTA geometry for {mode}, expected {width} CTAs, observed {dict(bg)}")
    ops = [n for n in nodes if n is not bg and not (idle and "FillFunctor<int>" in n["name"])]
    if len(ops) != cfg["kernels"] or len({(n["name"], n["grid"], n["cluster"]) for n in ops}) != 1:
        raise ValueError(
            f"Expected {cfg['kernels']} matching single-kernel calls, observed {[n['name'] for n in ops]}"
        )
    # Older NVJET captures can have intersecting intervals even on one graph
    # stream. Their timestamps still have to be ordered in both directions.
    if (
        any(n["end"] <= n["start"] for n in nodes)
        or len({n["graphId"] for n in nodes}) != 1
        # H800 graph replay can assign different streams across external event boundaries.
        or (cfg.get("platform") != "h800" and len({n["streamId"] for n in ops}) != 1)
        or len({n["graphNodeId"] for n in ops}) != len(ops)
        or any(a["start"] >= b["start"] or a["end"] >= b["end"] for a, b in pairwise(ops))
    ):
        raise ValueError("Invalid node interval or unordered compute graph")
    if ("rmsnorm_fwd" in ops[0]["name"].lower()) != (cfg["variant"] in _RMSNORM_SHAPES):
        raise ValueError(f"Unexpected compute kernel {ops[0]['name']}")
    return ops, bg


def _read_metrics(db, windows):
    # Keep raw traffic counters for interval arithmetic. Only SM Active is a percentage.
    # Nsys exports the GB/s and Throughput % tracks under the same base names.
    names = {
        (t, i): name
        for t, i, name in db.execute("SELECT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS")
        if name in _RAW_METRICS
        or name in ("SM Active [Throughput %]", "SM Active Throughput %")
        or name.endswith((" [Sectors]", " [Bytes]", " Sectors", " Bytes"))
    }
    intervals = {}
    for gpu, spans in windows.items():
        spans.sort()
        intervals[gpu] = ([s for s, _, _ in spans], spans)
    samples = defaultdict(list)
    for timestamp, type_id, metric, value in db.execute("SELECT timestamp,typeId,metricId,value FROM GPU_METRICS"):
        gpu = type_id & 255
        if gpu not in intervals or (type_id, metric) not in names:
            continue
        starts, spans = intervals[gpu]
        index = bisect_right(starts, timestamp) - 1
        if index >= 0 and timestamp <= spans[index][1]:
            samples[spans[index][2]].append(Sample(timestamp, names[type_id, metric], value))
    return samples


def _hopper_traffic(counts, duration):
    # No C2C counters, SM Active or GB200 peak-bandwidth denominators on H800.
    totals = {
        "dram_total": counts["dram_read"] + counts["dram_write"],
        "nvlink_total_user": counts["nvlink_rx_user"] + counts["nvlink_tx_user"],
    }
    values = {}
    for key, count in (counts | totals).items():
        values[f"{key}_bytes"] = count
        values[f"{key}_gbps"] = count / duration
    return values


def _metrics(samples, ops, period, *, platform="gb200"):
    raw = _sample_values(samples)
    hopper = platform == "h800"
    counters = _H800_COUNTERS if hopper else _TRAFFIC_COUNTERS
    required = _H800_RAW if hopper else _RAW_METRICS
    rows = []
    # The .sum counters describe [timestamp, next timestamp). Discard partial edges.
    for start, end in pairwise(sorted(raw)):
        values = raw[start]
        if values.keys() != required or any(v is None or not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError(f"Invalid HBM/NVLink sample at {start} ns")
        counts = {
            key: sum(values[n] for n in names) * (32 if key.startswith("dram_") else 1)
            for key, names in counters.items()
        }
        if hopper:
            traffic = _hopper_traffic(counts, end - start)
        else:
            traffic = {"sm_active_pct": values["SM Active"], **_traffic_metrics(counts, end - start)}
        hits = [i for i, op in enumerate(ops, 1) if op["start"] < end and start < op["end"]]
        index = None
        if len(hits) == 1:
            op = ops[hits[0] - 1]
            if op["start"] <= start and end <= op["end"]:
                index = hits[0]
        rows.append(
            dict(
                index=index,
                start_ns=start,
                end_ns=end,
                rx_requests_bytes=values["NVLink RX Requests User Data"],
                tx_responses_bytes=values["NVLink TX Responses User Data"],
                **traffic,
            )
        )
    times = [ops[0]["start"], *sorted(raw), ops[-1]["end"]]
    if not rows or any(b - a > 1.5 * period for a, b in pairwise(times)):
        raise ValueError("Missing GPU metrics or sampling gap. Inspect the report and --metric frequency")
    return rows


def _rates(shape, ns):
    m, n, k = shape
    size = 2 * (m * k + k * n + m * n) if k else 2 * (2 * m * n + n) + 4 * m
    return {"us": ns / 1000, "logical_gbps": size / ns, "tflops": 2 * m * n * k / ns / 1000 if k else None}


def _geometry(op, *, platform="gb200"):
    grid, cluster, slots = op["grid"], op["cluster"], op["slots"]
    # Only the measured 2-CTA / one CTA per SM geometry supports this specific sensitivity model.
    waves = after = None
    if platform == "gb200" and cluster == 2 and slots == 76 and op["smem"] > 116736:
        waves = math.ceil(grid / (2 * slots))
        after = math.ceil(grid / (2 * (slots - 1)))
    return dict(
        kernel=op["name"],
        grid=grid,
        threads=op["threads"],
        cluster=cluster,
        slots=slots,
        dyn_smem=op["smem"],
        waves_model=waves,
        waves_minus_one_slot_model=after,
    )


def _write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(groups):
    rows, baselines = [], {}
    for key, records in groups.items():
        rank, mode, _ = key
        first = records[0]
        if len({(r["kernel"], r["grid"], r["cluster"]) for r in records}) != 1:
            raise ValueError(f"Kernel changed within case {key}")
        row = {
            k: first[k]
            for k in (
                "variant",
                "platform",
                "comm_variant",
                "compute_sync",
                "rs_pause_position",
                "world",
                "full_bytes",
                "gemm_sm_target",
                "rmsnorm_fwd_margin",
                "ag_ctas",
                "rs_ctas",
                "background_ctas",
                "background_kernel",
                "background_cluster",
                "ce_channel",
                "ce_payload_bytes",
                "ce_granularity_bytes",
                "ce_chunks",
                "rank",
                "mode",
                "pause",
                "kernel",
                "grid",
                "cluster",
                "slots",
                "waves_model",
                "waves_minus_one_slot_model",
            )
        }
        if "fake_rank" in first:
            row.update({field: first[field] for field in _FAKE_FIELDS})
        if "stock_sync" in first:
            row["stock_sync"] = first["stock_sync"]
        row.update(groups=len(records), valid_groups=sum(r["valid"] for r in records))
        valid = row["valid_groups"] == len(records)
        for field in first:
            if field in {
                "us",
                "tflops",
                "comm_us",
                "ce_gap_us",
                "ce_payload_overlap_pct",
                "overlap_pct",
                "mean_kernel_us",
                "intersection_us",
                "gap_us",
            } or field.endswith(("_gbps", "_pct_of_nominal")):
                row[field] = median(r[field] for r in records) if valid and first[field] is not None else None
        if mode == "solo":
            baselines[rank] = row
        base = baselines[rank]
        row["same_kernel_as_solo"] = (row["kernel"], row["grid"]) == (base["kernel"], base["grid"])
        row["slowdown_pct"] = 100 * (row["us"] / base["us"] - 1) if valid else None
        row["throughput_loss_pct"] = 100 * (1 - base["us"] / row["us"]) if valid else None
        rows.append(row)
    return rows


def _analyse_sqlite(path: Path, report: Path, nsys: str) -> None:
    out = report.parent
    cfgs = {cfg["rank"]: cfg for cfg in (json.loads(p.read_text()) for p in out.glob("rank*.json"))}
    if not cfgs:
        raise ValueError("Missing rank*.json next to the report")
    sync_modes = {cfg.get("compute_sync", "legacy") for cfg in cfgs.values()}
    if sync_modes not in ({"legacy"}, {"external_event"}):
        raise ValueError(f"Unknown or inconsistent compute synchronization: {sync_modes}")
    compute_sync = sync_modes.pop()
    rs_pause_position = _rs_pause_position(cfgs)
    variants = {cfg.get("comm_variant", "real") for cfg in cfgs.values()}
    if variants not in ({"real"}, {_STOCK}, {"v6-fake"}, {"v6-mixed"}):
        raise ValueError(f"Unknown or inconsistent communication variant: {variants}")
    comm_variant = variants.pop()
    if comm_variant == _STOCK:
        # The original stock reports only recorded launch_event. Require its
        # exact value even when inferring the old synchronization mode.
        stock_sync = next(iter(cfgs.values())).get("stock_sync", "launch-event")
        for rank, cfg in cfgs.items():
            if (
                stock_sync not in STOCK_SYNC_EVENTS
                or cfg.get("stock_sync", "launch-event") != stock_sync
                or "launch_event" not in cfg
                or cfg["launch_event"] != STOCK_SYNC_EVENTS[stock_sync]
            ):
                raise ValueError(f"Unknown or inconsistent stock NCCL synchronization on rank {rank}")
    if comm_variant in ("v6-fake", "v6-mixed"):
        _check_fake_ranks(cfgs, comm_variant)
    platforms = {cfg.get("platform", "gb200") for cfg in cfgs.values()}
    if platforms not in ({"h800"}, {"gb200"}):
        raise ValueError(f"Unknown or inconsistent GPU platform: {platforms}")
    platform = platforms.pop()
    for rank, cfg in cfgs.items():
        if comm_variant == _STOCK and (
            platform != "gb200"
            or compute_sync != "external_event"
            or rs_pause_position != "none"
            or cfg.get("nccl", [])[:3] != [2, 32, 3]
            or cfg.get("plan_entry_bytes") != 0
            or cfg.get("ce_backend") is not None
            or cfg.get("ce_granularities_bytes")
            or cfg["cases"] != [["solo", 0], ["placeholder", 0], ["ag", 0], ["rs", 0]]
        ):
            raise ValueError(f"Expected stock NCCL 2.32.3 with zero pause and no CE or Plan on rank {rank}")
        if platform == "h800":
            shape = _H800_SHAPES.get(cfg["variant"])
            if (
                comm_variant == "real"
                or compute_sync != "external_event"
                or cfg["world"] not in (4, 8)
                or set(cfgs) != set(range(cfg["world"]))
                or cfg.get("sm_count") != 132
                or cfg.get("clock_policy") != "observed"
                or tuple(cfg["shape"]) != shape
                or cfg.get("gemm_sm_target") != (131 if shape[2] else None)
                or cfg.get("gemm_margin") != ("1" if shape[2] else None)
                or cfg.get("rmsnorm_fwd_margin") != 1
                or cfg.get("rmsnorm_bwd_margin") != 1
            ):
                raise ValueError(f"Expected a complete H800 V6 margin-1 run, check rank {rank}")
        expected = _RMSNORM_SHAPES.get(cfg["variant"])
        if expected is not None and tuple(cfg["shape"]) != expected:
            raise ValueError(f"Unexpected {cfg['variant']} shape on rank {rank}: {cfg['shape']}, expected {expected}")
    channels = None
    if any(mode == "ce_ag" for cfg in cfgs.values() for mode, _ in cfg["cases"]):
        if out.name == "node0" and 0 not in cfgs:
            raise ValueError("Missing rank 0 metadata for CE AG hardware channel verification")
        # The first whole-shard reports only stored ["ce_ag", 0] in cases.
        granularities = next(iter(cfgs.values())).get("ce_granularities_bytes", [0])
        for cfg in cfgs.values():
            if (
                cfg.get("ce_mc_self_import") != 1
                or cfg.get("ce_backend", "direct") != "direct"
                or not granularities
                or len(set(granularities)) != len(granularities)
                or not all(0 <= n <= cfg["full_bytes"] // cfg["world"] for n in granularities)
                or cfg.get("ce_granularities_bytes", [0]) != granularities
                or [n for mode, n in cfg["cases"] if mode == "ce_ag"] != granularities
            ):
                raise ValueError("Expected identical direct CE AG granularities and rank 0 self-import on every rank")
        channels = _ce_channels(report, nsys)
    windows, replays = defaultdict(list), {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        devices = {
            uuid.lower().removeprefix("gpu-"): (device, gpu)
            for uuid, device, gpu in db.execute("SELECT uuid,id,pwGpuId FROM TARGET_INFO_GPU")
        }
        for key, nodes, copy in _replays(db, cfgs, channels):
            rank, mode, _, _ = key
            cfg = cfgs[rank]
            device, gpu = devices[cfg["uuid"].lower()]
            if any(n["deviceId"] != device for n in nodes):
                raise ValueError(f"GPU UUID and graph device disagree on rank {rank}")
            ops, bg = _split_nodes(nodes, mode, cfg)
            if compute_sync == "external_event":
                for index, (prev, current) in enumerate(pairwise(ops), 1):
                    if current["start"] < prev["end"]:
                        raise ValueError(
                            f"Serial compute overlap in replay {key}: kernel {index + 1} started "
                            f"{prev['end'] - current['start']} ns before kernel {index} finished"
                        )
            windows[gpu].append((ops[0]["start"], ops[-1]["end"], key))
            replays[key] = ops, copy or bg
        samples = _read_metrics(db, windows)

    kernels, groups = [], defaultdict(list)
    with (out / "samples.csv").open("w", newline="") as f:
        writer = None
        for key, (ops, bg) in replays.items():
            rank, mode, value, repeat = key
            cfg = cfgs[rank]
            ce = mode == "ce_ag"
            label = dict(
                variant=cfg["variant"],
                platform=platform,
                comm_variant=comm_variant,
                compute_sync=compute_sync,
                rs_pause_position=rs_pause_position,
                rank=rank,
                mode=mode,
                pause=None if ce else value,
                repeat=repeat,
                world=cfg["world"],
                full_bytes=cfg["full_bytes"],
                gemm_sm_target=cfg.get("gemm_sm_target"),
                rmsnorm_fwd_margin=cfg.get("rmsnorm_fwd_margin", 1),
                ag_ctas=cfg.get("ag_ctas", 1),
                rs_ctas=cfg.get("rs_ctas", 1),
                background_ctas=bg["grid"] if bg and not ce else 0,
                background_kernel=bg["name"] if bg and not ce else None,
                background_cluster=bg["cluster"] if bg and not ce else None,
                ce_channel="Async Memcpy" if ce else None,
                ce_payload_bytes=bg["bytes"] if ce else None,
                ce_granularity_bytes=value if ce else None,
                ce_chunks=bg["chunks"] if ce else None,
            )
            if comm_variant in ("v6-fake", "v6-mixed"):
                label.update({field: cfg[field] for field in _FAKE_FIELDS})
            if comm_variant == _STOCK:
                label["stock_sync"] = stock_sync
            rows = _metrics(samples.pop(key, []), ops, 1e9 / cfg["metric_hz"], platform=platform)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=[*label, *rows[0]])
                writer.writeheader()
            writer.writerows(label | row for row in rows)
            start_ns, end_ns = ops[0]["start"], ops[-1]["end"]
            span = end_ns - start_ns
            total = sum(op["end"] - op["start"] for op in ops)
            gaps = sum(max(0, b["start"] - a["end"]) for a, b in pairwise(ops))
            overlap = max(0, min(end_ns, bg["end"]) - max(start_ns, bg["start"])) if bg else 0
            geometry = _geometry(ops[0], platform=platform)
            for index, op in enumerate(ops, 1):
                start, end = op["start"], op["end"]
                duration = end - start
                covered = max(0, min(end, bg["end"]) - max(start, bg["start"])) if bg else 0
                kernels.append(
                    dict(
                        **label,
                        index=index,
                        stream_id=op["streamId"],
                        graph_node=op["graphNodeId"],
                        start_ns=start,
                        end_ns=end,
                        overlap_pct=100 * covered / duration,
                        ce_payload_overlap_pct=100 * overlap_ns(start, end, bg["busy"]) / duration if ce else None,
                        **_rates(cfg["shape"], duration),
                        **geometry,
                    )
                )
            comm_ns = bg["end"] - bg["start"] if mode in ("ag", "rs", "ce_ag") else None
            # Compare complete AG spans (including deliberate chunk gaps) just like SM pauses.
            # Keep actual DMA activity separate so gaps do not inflate payload coverage.
            ce_busy = overlap_ns(start_ns, end_ns, bg["busy"]) if ce else None
            ce_gap = comm_ns - sum(end - start for start, end in bg["busy"]) if ce else None
            sampled_ns = rows[-1]["end_ns"] - rows[0]["start_ns"]
            if platform == "h800":
                counts = {k: sum(row[f"{k}_bytes"] for row in rows) for k in _H800_COUNTERS}
                counters = _hopper_traffic(counts, sampled_ns)
            else:
                counters = _weighted_metrics(rows)
            for channel in ("rx_requests", "tx_responses"):
                counters[f"{channel}_gbps"] = sum(row[f"{channel}_bytes"] for row in rows) / sampled_ns
            valid = bg is None or (overlap == span and (not ce or ce_busy > 0))
            direction_active_pct = None
            if comm_ns:
                channel = "tx_responses" if mode == "rs" else "rx_requests"
                valid &= counters[f"{channel}_gbps"] > 0
                # A resident Plan can be waiting at a barrier without moving payload.
                # Show time with >10 GB/s separately from the kernel coverage test.
                active_ns = sum(
                    r["end_ns"] - r["start_ns"]
                    for r in rows
                    if r[f"{channel}_bytes"] > 10 * (r["end_ns"] - r["start_ns"])
                )
                direction_active_pct = 100 * active_ns / sampled_ns
            groups[key[:3]].append(
                dict(
                    **label,
                    valid=valid,
                    **_rates(cfg["shape"], span / len(ops)),
                    **geometry,
                    span_us=span / 1000,
                    mean_kernel_us=total / len(ops) / 1000,
                    gap_us=gaps / 1000,
                    intersection_us=(total + gaps - span) / 1000,
                    overlap_pct=100 * overlap / span,
                    ce_payload_overlap_pct=100 * ce_busy / span if ce else None,
                    ce_gap_us=ce_gap / 1000 if ce else None,
                    direction_active_pct=direction_active_pct,
                    background_start_ns=bg["start"] if bg else None,
                    background_end_ns=bg["end"] if bg else None,
                    compute_start_minus_comm_start_us=(start_ns - bg["start"]) / 1000 if comm_ns else None,
                    compute_start_minus_comm_end_us=(start_ns - bg["end"]) / 1000 if comm_ns else None,
                    comm_us=comm_ns / 1000 if comm_ns else None,
                    comm_bus_gbps=cfg["full_bytes"] * (cfg["world"] - 1) / cfg["world"] / comm_ns if comm_ns else None,
                    sample_count=len(rows),
                    **counters,
                )
            )
    _write(out / "kernels.csv", kernels)
    _write(out / "groups.csv", [row for records in groups.values() for row in records])
    summary = _summarize(groups)
    _write(out / "summary.csv", summary)
    if any(row["groups"] != row["valid_groups"] for row in summary):
        if comm_variant == _STOCK:
            for mode in ("ag", "rs"):
                runs = [r for (_, op, _), records in groups.items() if op == mode for r in records]
                _LOG.warning(
                    "%s %s rank_replays=%d comm_finished_before_compute=%d compute_started_first=%d",
                    stock_sync,
                    mode.upper(),
                    len(runs),
                    sum(r["compute_start_minus_comm_end_us"] >= 0 for r in runs),
                    sum(r["compute_start_minus_comm_start_us"] < 0 for r in runs),
                )
        raise ValueError(
            "Incomplete overlap or no directional NVLink traffic. Check groups.csv for late payload or early completion"
        )
    if not all(row["same_kernel_as_solo"] for row in summary):
        raise ValueError(
            "Compute kernel or grid differs from solo. Do not attribute this delta to communication alone"
        )
    _LOG.info("Validated %d replays. See %s", len(replays), out / "summary.csv")


def analyse(path: Path, *, nsys_bin: str | None = None) -> None:
    """Analyse an Nsys report or SQLite export using the rank JSONs next to it."""
    candidates = (
        Path(__file__).resolve().parents[4] / "NsightSystems-2026.6.1/bin/nsys",
        Path("/Applications/NVIDIA Nsight Systems.app/Contents/MacOS/nsys"),
    )
    nsys = nsys_bin or os.environ.get("NSYS_BIN") or next((str(p) for p in candidates if p.is_file()), "nsys")
    if path.suffix != ".nsys-rep":
        _analyse_sqlite(path, path.with_suffix(".nsys-rep"), nsys)
        return
    # Keep only one temporary export, even when processing a multi-node sweep.
    with TemporaryDirectory(prefix="gb200-nsys-") as staging:
        database = Path(staging) / "trace.sqlite"
        subprocess.run(
            [nsys, "export", "--type=sqlite", f"--tables={_TABLES}", f"--output={database}", str(path.resolve())],
            check=True,
        )
        _analyse_sqlite(database, path, nsys)


def _analyse_reports(source: Path, *, nsys_bin: str | None) -> None:
    if source.is_dir():
        reports = sorted(source.rglob("*.nsys-rep"))
    else:
        destination = source.with_suffix("")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Already extracted? Run analyse.py {destination} to reanalyse")
        with ZipFile(source) as archive, TemporaryDirectory(dir=source.parent) as temp:
            staging = Path(temp) / "unpacked"
            names = archive.namelist()
            for name in names:
                if name.startswith("/") or ".." in Path(name).parts or "\\" in name:
                    raise ValueError(f"Invalid archive path: {name}")
            manifest = json.loads(archive.read("manifest.json"))
            paths = sorted(name for name in names if name.endswith(".nsys-rep"))
            if paths != sorted(manifest["reports"]) or len(set(names)) != len(names):
                raise ValueError("Archive contents disagree with manifest.json")
            archive.extractall(staging)
            staging.rename(destination)
            reports = [destination / name for name in paths]
            for node in manifest["incomplete"]:
                _LOG.warning("Missing profile data for %s", node)
    if not reports:
        raise ValueError(f"No .nsys-rep reports in {source}")
    if len({path.parent for path in reports}) != len(reports):
        raise ValueError("Multiple reports in one node directory would overwrite the same CSVs. Select one report")
    failed = []
    for report in reports:
        _LOG.info("Analysing %s", report)
        try:
            analyse(report, nsys_bin=nsys_bin)
        except (ValueError, OSError, sqlite3.Error, KeyError, subprocess.CalledProcessError) as exc:
            _LOG.error("%s: %s", report, exc)
            failed.append(report)
    if failed:
        raise ValueError(f"{len(failed)}/{len(reports)} reports failed. Inspect the errors above")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Simplified ZIP, unpacked directory, .nsys-rep or .sqlite file")
    parser.add_argument("--nsys-bin", help="Nsight Systems CLI used to export .nsys-rep")
    logging.basicConfig(level=logging.INFO)
    args = parser.parse_args()
    if args.trace.is_dir() or args.trace.suffix == ".zip":
        try:
            _analyse_reports(args.trace.resolve(strict=True), nsys_bin=args.nsys_bin)
        except (OSError, ValueError, BadZipFile, KeyError) as exc:
            parser.error(str(exc))
    else:
        analyse(args.trace, nsys_bin=args.nsys_bin)
