# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate node 0 Nsys traces and plot rank 0 compute against concurrent NVLink traffic."""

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
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory

from sm_tail import SAMPLE_FIELDS, TailRule, add_tail_options, measure_replay, sm_intervals
from sweep import (
    LEGACY_SUITES,
    LEGACY_TEN,
    MARGIN_BASELINES,
    MODEL,
    OLD,
    PASSIVE_VARIANTS,
    POINTWISE,
    ROOT,
    SHAPES,
    Point,
    model_ctas,
)


# Share the exact NVTX correlation, UUID mapping convention and interval
# accounting with 04/02. Its fixed 512-thread validation does not apply here.
sys.path.insert(0, str(OLD))
from analyse import _STOCK_KERNELS, _TABLES, _metrics, _read_metrics, _replays  # noqa: E402


_STYLES = {
    "gemm": ("FC2 dX", "#136dac", "o"),
    "gemm_dw": ("FC2 dW", "#008478", "P"),
    "gemm_sensitive": ("O dX", "#d6541a", "s"),
    "gemm_sensitive_margin": ("O dX + margin", "#8051a6", "D"),
    "rmsnorm": ("Q RMSNorm", "#008472", "^"),
    "rmsnorm_hidden": ("Hidden RMSNorm", "#b33870", "v"),
    "q_copy": ("Q copy", "#20518a", "h"),
    "attn_gate": ("Attention gate", "#854d97", "<"),
    "residual_add": ("Residual add", "#62772e", "X"),
    "swiglu": ("SwiGLU", "#b84614", ">"),
    "swiglu_bwd": ("SwiGLU backward", "#117d88", "p"),
}


def _family(variant: str) -> str:
    if variant.removesuffix("_recv_only") in POINTWISE:
        return "Pointwise"
    return "GEMM" if SHAPES[variant][2] else "RMSNorm"


def _matches_kernel(variant: str, name: str) -> bool:
    """Check demangled ATen names and Inductor op names without pinning the launch geometry."""
    workload = variant.removesuffix("_recv_only")
    name = name.lower()
    if workload == "q_copy":
        return "direct_copy_kernel_cuda" in name
    if workload == "residual_add":
        return "cudafunctor_add" in name
    if workload in POINTWISE:
        if "triton_poi_fused" not in name or "mul" not in name:
            return False
        if workload == "attn_gate":
            return "sigmoid" in name and "silu" not in name and "backward" not in name
        return "silu" in name and ("cat" in name) == (workload == "swiglu_bwd")
    if workload.startswith("rmsnorm"):
        return "rmsnorm_fwd" in name
    return any(token in name for token in ("nvjet", "gemm", "cutlass", "cublas"))


def _metadata(directory: Path) -> dict:
    files = sorted(directory.glob("rank*.json"))
    configs = [json.loads(p.read_text()) for p in files]
    for path, config in zip(files, configs, strict=True):
        if path.name != f"rank{config['rank']}.json":
            raise ValueError(f"Rank number disagrees with {path}")
    cfgs = {cfg["rank"]: cfg for cfg in configs}
    if 0 not in cfgs:
        raise ValueError(f"Missing node 0 rank metadata at {directory / 'rank0.json'}")
    expected_ranks = set(range(cfgs[0]["local_world"]))
    if set(cfgs) != expected_ranks:
        raise ValueError(
            f"Invalid rank metadata in {directory}, missing {sorted(expected_ranks - cfgs.keys())}, "
            f"extra {sorted(cfgs.keys() - expected_ranks)}"
        )
    local = {"rank", "uuid", "launches"}
    common = {k: v for k, v in cfgs[0].items() if k not in local}
    if any({k: v for k, v in cfg.items() if k not in local} != common for cfg in configs):
        raise ValueError("Different configurations on the traced ranks")
    cfg = cfgs[0]
    # Reports predating --one-by-one always used external event edges.
    for conf in configs:
        conf.setdefault("compute_sync", "external_event")
    points = [Point(**p) for p in cfg["points"]]
    reserve = max(p.ctas for p in points)
    margin = cfg["gemm_margin"]
    variants = cfg.get("suite_variants", LEGACY_TEN)
    if (
        cfg["world"] not in MODEL
        or cfg["world"] % cfg["local_world"]
        or len({c["uuid"] for c in configs}) != len(configs)
        or cfg["sync"] != "after_open_all_ctas"
        or list(cfg["nccl"][:3]) != [2, 32, 3]
        or not cfg["nccl_sha256"]
        or cfg["sm_mhz_before"] != 1800
        or cfg["sm_mhz_after"] != 1800
        or variants not in (list(SHAPES), *LEGACY_SUITES)
        or cfg["variant"] not in variants
        or tuple(cfg["shape"]) != SHAPES[cfg["variant"]]
        or cfg["recv_only"] != (cfg["variant"] in PASSIVE_VARIANTS)
        or cfg["compute_sync"] not in ("back_to_back", "external_event")
        or cfg["kernels"] < 1
        or cfg["groups"] < 1
        or (margin is not None) != (cfg["variant"] in MARGIN_BASELINES)
        or (margin is not None and not 1 <= margin < 152)
        or cfg["gemm_sm_target"] != (152 - margin if margin else None)
        or cfg["rmsnorm_fwd_margin"] != reserve
        or cfg["rmsnorm_bwd_margin"] != reserve
        or cfg["rmsnorm_bwd_executed"]
        or points[0] != Point("solo", 0, 0, False)
        or cfg["cases"] != [[p.op, p.key] for p in points]
    ):
        raise ValueError("Invalid sweep metadata, clocks, geometry or margins")
    for p in points[1:]:
        if p.op not in ("ag", "rs") or not (1 <= p.ctas <= 64 and 1 <= p.warps <= 32):
            raise ValueError(f"Invalid point {p}")
        if p.model and (p.ctas, p.warps) != (model_ctas(cfg["world"], cfg["full_bytes"])[int(p.op == "rs")], 16):
            raise ValueError(f"Incorrect model anchor {p}")
    expected = [(p.op, p.key, i) for p in points for i in range(cfg["groups"])]
    for rank, conf in cfgs.items():
        launches = conf["launches"]
        if [(r["op"], r["key"], r["repeat"]) for r in launches] != expected:
            raise ValueError(f"Missing or reordered launch data on rank {rank}")
        for i, event in enumerate(launches):
            passive = rank == 0 and cfg["recv_only"]
            count = event["key"] // 100
            if (
                len(event["sm_ids"]) != (0 if passive else count)
                or len(event["rank1_notifications"]) != (count if passive else 0)
                or (passive and 1 in cfgs and event["rank1_notifications"] != cfgs[1]["launches"][i]["sm_ids"])
            ):
                raise ValueError(f"Wrong CTA notifications on rank {rank} for {event}")
    return cfgs


def _split(nodes: list, *, point: Point, passive: bool, cfg: dict) -> tuple[list, dict | None]:
    comm = [n for n in nodes if "nccl" in n["name"].lower()]
    if len(comm) != int(point.op != "solo" and not passive):
        raise ValueError(f"Unexpected communication kernel count for {point}, passive={passive}")
    bg = comm[0] if comm else None
    if bg and (
        not re.search(rf"\b{_STOCK_KERNELS[point.op]}\b", bg["name"])
        or (bg["grid"], bg["threads"]) != (point.ctas, point.warps * 32)
    ):
        raise ValueError(f"Wrong STMC/LDMC kernel or CTA/warp geometry for {point}: {dict(bg)}")
    ops = [n for n in nodes if n is not bg]
    if (
        len(ops) != cfg["kernels"]
        or len({n["graphId"] for n in nodes}) != 1
        or len({n["graphNodeId"] for n in ops}) != len(ops)
        or any(n["end"] <= n["start"] for n in nodes)
        or any(a["start"] >= b["start"] or a["end"] >= b["end"] for a, b in pairwise(ops))
    ):
        raise ValueError(f"Unexpected or unordered compute kernels for {point}")
    for kernel in ops:
        if not _matches_kernel(cfg["variant"], kernel["name"]):
            raise ValueError(f"Unexpected kernel for {cfg['variant']} at {point}: {kernel['name']}")
    if cfg["compute_sync"] == "external_event" and any(a["end"] > b["start"] for a, b in pairwise(ops)):
        raise ValueError(f"Overlapping compute kernels in --one-by-one replay for {point}")
    if bg and bg["start"] > ops[0]["start"]:
        raise ValueError(f"Compute started before the communication kernel for {point}")
    return ops, bg


def _traffic(samples: list, *, op: str, passive: bool, min_gbps: float) -> tuple[float | None, str]:
    if op == "solo":
        return 0.0, "kept"
    if not samples:
        return None, "no_sample"
    rates = []
    for row in samples:
        dt = row["end_ns"] - row["start_ns"]
        if op == "ag":
            main = row["rx_requests_bytes"]
            initiated = row["nvlink_tx_user_bytes"] - row["tx_responses_bytes"]
        else:
            main = row["tx_responses_bytes"]
            initiated = row["nvlink_rx_user_bytes"] - row["rx_requests_bytes"]
        if passive and initiated / dt > 10:
            raise ValueError(f"Unexpected rank 0 {op} payload in passive mode")
        rates.append(main / dt)
    return median(rates), "kept" if min(rates) > min_gbps else "inactive"


def _read_replay_metrics(db: sqlite3.Connection, windows: dict) -> dict:
    """Merge intersecting padded windows before using the single-owner reader."""
    merged, members = defaultdict(list), defaultdict(list)
    for gpu, spans in windows.items():
        ranges = merged[gpu]
        for start, end, key in sorted(spans):
            if ranges and start <= ranges[-1][1]:
                left, right, owner = ranges[-1]
                ranges[-1] = (left, max(right, end), owner)
            else:
                owner = key
                ranges.append((start, end, owner))
            members[owner].append((start, end, key))
    samples = _read_metrics(db, merged)
    for owner, spans in members.items():
        if len(spans) == 1:
            continue
        source = sorted(samples.pop(owner, []), key=lambda s: s.timestamp)
        times = [s.timestamp for s in source]
        for start, end, key in spans:
            samples[key] = source[bisect_left(times, start) : bisect_right(times, end)]
    return samples


def _rows(
    db: sqlite3.Connection,
    cfgs: dict,
    *,
    min_gbps: float = 0.0,
    rule: TailRule = TailRule(),
    sample_writer=None,
    tails: list[dict] | None = None,
) -> list[dict]:
    cfg = cfgs[0]
    points = {(p.op, p.key): p for p in (Point(**data) for data in cfg["points"])}
    devices = {
        uuid.lower().removeprefix("gpu-"): (device, gpu)
        for uuid, device, gpu in db.execute("SELECT uuid,id,pwGpuId FROM TARGET_INFO_GPU")
    }
    launches = {(r["op"], r["key"], r["repeat"]): r for r in cfg["launches"]}
    geometry, runs, windows, peer = {}, {}, defaultdict(list), {}
    period = 1e9 / cfg["metric_hz"]
    for key, nodes, _ in _replays(db, cfgs, None):
        rank, op, identifier, repeat = key
        device, gpu = devices[cfgs[rank]["uuid"].lower()]
        if any(n["deviceId"] != device for n in nodes):
            raise ValueError(f"GPU UUID mismatch on rank {rank}")
        point = points[op, identifier]
        ops, bg = _split(nodes, point=point, passive=cfg["recv_only"] and rank == 0, cfg=cfg)
        for kernel in ops:
            signature = tuple(kernel[k] for k in ("name", "grid", "threads", "cluster", "smem"))
            if geometry.setdefault(rank, signature) != signature:
                raise ValueError(f"Compute kernel or geometry changed on rank {rank} at {point}")
        if rank == 1 and cfg["recv_only"] and bg:
            peer[op, identifier, repeat] = bg
        # Keep the samples straddling the first and last edges for inspection.
        # The original traffic analysis below still sees its exact old window.
        runs[key] = (point, ops, bg, gpu)
        windows[gpu].append((ops[0]["start"] - 2 * period, ops[-1]["end"] + 2 * period, key))
    samples = _read_replay_metrics(db, windows)
    rows = []
    for key, (point, ops, bg, gpu) in runs.items():
        rank, op, identifier, repeat = key
        raw = samples.pop(key, [])
        sm = sm_intervals(raw, ops, period_ns=period)
        measurements = measure_replay(ops, sm, metric_hz=cfg["metric_hz"], rule=rule)
        identity = dict(
            world=cfg["world"],
            variant=cfg["variant"],
            compute_sync=cfg["compute_sync"],
            op=op,
            ctas=point.ctas,
            warps=point.warps,
            repeat=repeat,
            rank=rank,
            gpu_id=gpu,
        )
        if sample_writer is not None:
            sample_writer.writerows(identity | s for s in sm)
        if tails is not None:
            tails.extend(
                dict(**identity, compute_kernel=k["name"], **m) for k, m in zip(ops, measurements, strict=True)
            )
        if rank != 0:
            continue
        # _metrics also returns boundary and multi-hit samples with index=None.
        # Reassign by time so a long overlapping tail cannot delete its successor's samples.
        samples_in_run = []
        if op != "solo":
            active = [s for s in raw if ops[0]["start"] <= s.timestamp <= ops[-1]["end"]]
            samples_in_run = _metrics(active, ops, period)
        event = launches[op, identifier, repeat]
        # Only compare timestamps in the same node 0 report. Rank 1's
        # collective brackets the passive run when this GPU is traced.
        reference = bg or peer.get((op, identifier, repeat))
        cadence = cfg["compute_sync"] == "back_to_back" and len(ops) > 1
        for index, kernel in enumerate(ops, 1):
            start, end = kernel["start"], kernel["end"]
            following = ops[index]["start"] if index < len(ops) else None
            intervals = [s for s in samples_in_run if start <= s["start_ns"] and s["end_ns"] <= end]
            gbps, reason = _traffic(intervals, op=op, passive=cfg["recv_only"], min_gbps=min_gbps)
            if reference and not (reference["start"] <= start and end <= reference["end"]):
                reason = "uncovered"

            # Keep the full-kernel checks above, even when the tail is hidden
            # by the next launch. Count each counter interval at most once
            # in the plotted statistic, and never attribute an idle gap.
            timing_end = following if cadence else end
            timing_reason, timing_gbps, timing_samples = reason, gbps, len(intervals)
            if timing_end is None:
                timing_reason, timing_gbps, timing_samples = "last_kernel", None, 0
            elif cadence:
                window = [s for s in intervals if s["end_ns"] <= timing_end]
                timing_samples = len(window)
                timing_gbps, window_reason = _traffic(window, op=op, passive=cfg["recv_only"], min_gbps=min_gbps)
                if reference and timing_end > reference["end"]:
                    timing_reason = "uncovered"
                elif reason == "kept":
                    timing_reason = window_reason
            rows.append(
                dict(
                    world=cfg["world"],
                    variant=cfg["variant"],
                    compute_sync=cfg["compute_sync"],
                    timing="start_interval" if cadence else "kernel_duration",
                    min_gbps=min_gbps,
                    op=op,
                    ctas=point.ctas,
                    warps=point.warps,
                    total_warps=point.warps * point.ctas,
                    model=point.model,
                    passive=cfg["recv_only"],
                    gemm_margin=cfg["gemm_margin"],
                    rmsnorm_margin=cfg["rmsnorm_fwd_margin"],
                    full_bytes=cfg["full_bytes"],
                    repeat=repeat,
                    **measurements[index - 1],
                    sm_count=len(set(event["sm_ids"])),
                    compute_kernel=kernel["name"],
                    grid=kernel["grid"],
                    threads=kernel["threads"],
                    cluster=kernel["cluster"],
                    comm_us=(bg["end"] - bg["start"]) / 1000 if bg else None,
                    coverage_rank=0 if bg else 1 if reference else None,
                    start_gap_us=(kernel["start"] - bg["start"]) / 1000 if bg else None,
                    samples=len(intervals),
                    reason=reason,
                    gbps=gbps,
                    compute_us=(end - start) / 1000,
                    next_start_us=(following - start) / 1000 if following is not None else None,
                    overlap_next_us=max(0, end - following) / 1000 if following is not None else None,
                    gap_next_us=max(0, following - end) / 1000 if following is not None else None,
                    timing_us=(timing_end - start) / 1000 if timing_end is not None else None,
                    timing_samples=timing_samples,
                    timing_gbps=timing_gbps,
                    timing_reason=timing_reason,
                )
            )
    return rows


def _summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    # A partially covered replay must not change which solo positions we
    # compare against. Keep the last kernel as a duration and drain diagnostic.
    # Index all reports first so that margin and plain O dX share the same
    # no-margin reference even when the margin trace was supplied first.
    cases = defaultdict(list)
    for r in rows:
        sweep = r["world"], r["compute_sync"], r["timing"], r["full_bytes"]
        cases[sweep, r["variant"], r["op"], r["ctas"], r["warps"]].append(r)
    solos = {
        (sweep, variant): {(r["repeat"], r["index"]): r for r in group}
        for (sweep, variant, op, _, _), group in cases.items()
        if op == "solo"
    }
    replays, summary = [], []
    for (sweep, variant, op, _, _), group in cases.items():
        reference = MARGIN_BASELINES.get(variant, variant)
        solo = solos.get((sweep, reference))
        if not solo and op == "solo":
            logging.warning("DP%d: include %s to compute relative timings for %s", sweep[0], reference, variant)
        base = {
            k: group[0][k]
            for k in (
                "world",
                "variant",
                "op",
                "ctas",
                "warps",
                "total_warps",
                "model",
                "passive",
                "gemm_margin",
                "rmsnorm_margin",
                "full_bytes",
                "compute_sync",
                "timing",
                "min_gbps",
                "sm_tail_ratio",
                "sm_tail_min_samples",
            )
        }
        base["baseline_variant"] = reference
        by_repeat = defaultdict(list)
        for r in group:
            by_repeat[r["repeat"]].append(r)
        runs = []
        for repeat, items in sorted(by_repeat.items()):
            items.sort(key=lambda r: r["index"])
            valid = [r for r in items if r["timing_reason"] == "kept"]
            baseline = [solo[repeat, r["index"]]["timing_us"] for r in valid] if solo else []
            span = (items[-1]["end_ns"] - items[0]["start_ns"]) / 1000
            solo_span = (solo[repeat, len(items)]["end_ns"] - solo[repeat, 1]["start_ns"]) / 1000 if solo else None
            runs.append(
                dict(
                    **base,
                    repeat=repeat,
                    kept=sum(r["reason"] == "kept" for r in items),
                    total=len(items),
                    timing_kept=len(valid),
                    timing_total=sum(r["timing_us"] is not None for r in items),
                    solo_us=median(baseline) if baseline else None,
                    compute_us=median(r["timing_us"] for r in valid) if valid else None,
                    gbps=median(r["timing_gbps"] for r in valid) if valid else None,
                    span_us=span,
                    span_per_kernel_us=span / len(items),
                    solo_span_us=solo_span,
                    last_kernel_us=items[-1]["compute_us"],
                    last_sm_tail_status=items[-1]["sm_tail_status"],
                    last_sm_tail_us=items[-1]["sm_tail_us"],
                    last_sm_low_us=items[-1]["sm_low_us"],
                    last_sm_samples=items[-1]["sm_samples"],
                    sm_tails=sum(r["sm_tail_status"] == "detected" for r in items),
                    overlap_us=sum(r["overlap_next_us"] or 0 for r in items),
                    gap_us=sum(r["gap_next_us"] or 0 for r in items),
                )
            )
        replays.extend(runs)
        # Weight replays equally. Keep raw duration percentiles and the
        # end-to-end cost of fully covered groups alongside the main curve.
        matched = [r for r in runs if r["timing_kept"]]
        full = [r for r in runs if r["kept"] == r["total"] and r["timing_kept"] == r["timing_total"]]
        raw = [r["compute_us"] for r in group if r["reason"] == "kept"]
        tails = [r["sm_tail_us"] for r in group if r["sm_tail_status"] == "detected"]
        last_tails = [r["last_sm_tail_us"] for r in runs if r["last_sm_tail_status"] == "detected"]
        evaluable = {"detected", "short_dip", "not_detected"}
        solo_us = median(r["solo_us"] for r in matched) if matched and solo else None
        latency = median(r["compute_us"] for r in matched) if matched else None
        summary.append(
            dict(
                **base,
                sm_min=min(r["sm_count"] for r in group),
                sm_max=max(r["sm_count"] for r in group),
                kept=len(raw),
                total=len(group),
                timing_kept=sum(r["timing_kept"] for r in runs),
                timing_total=sum(r["timing_total"] for r in runs),
                valid_replays=len(matched),
                full_replays=len(full),
                replays=len(runs),
                solo_us=solo_us,
                compute_us=latency,
                gbps=median(r["gbps"] for r in matched) if matched else None,
                slowdown_pct=100 * (latency / solo_us - 1) if solo_us is not None else None,
                kernel_median_us=median(raw) if raw else None,
                kernel_p95_us=quantiles(raw, n=100, method="inclusive")[94] if len(raw) > 1 else None,
                kernel_max_us=max(raw) if raw else None,
                sm_tails=len(tails),
                sm_evaluable=sum(r["sm_tail_status"] in evaluable for r in group),
                sm_tail_median_us=median(tails) if tails else None,
                sm_masked=sum(r["sm_end_masked"] for r in group),
                last_sm_tails=len(last_tails),
                last_sm_evaluable=sum(r["last_sm_tail_status"] in evaluable for r in runs),
                last_sm_tail_median_us=median(last_tails) if last_tails else None,
                span_per_kernel_us=median(r["span_per_kernel_us"] for r in full) if full else None,
                span_slowdown_pct=100
                * (median(r["span_us"] for r in full) / median(r["solo_span_us"] for r in full) - 1)
                if full and solo
                else None,
            )
        )
    return replays, summary


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def _plot(rows: list[dict], out: Path, *, by_warp: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.fonttype"] = "none"
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Use separate linear axes so that a long RMSNorm tail does not flatten the GEMM curves.
    panels = sorted({(r["world"], _family(r["variant"])) for r in rows})
    ops = [op for op in ("ag", "rs") if any(r["op"] == op for r in rows)]
    metric = "Start-to-start interval" if rows[0]["timing"] == "start_interval" else "Kernel duration"
    mode = "one-by-one" if rows[0]["compute_sync"] == "external_event" else "back-to-back"
    fig, axes = plt.subplots(len(panels), len(ops), figsize=(6.4 * len(ops), 3.15 * len(panels) + 1.6), squeeze=False)
    title = "NVLink bandwidth by communication warp count" if by_warp else f"{metric} vs. solo"
    fig.suptitle(title, weight="bold", fontsize=15, y=0.985)
    labels = {}
    for i, (world, family) in enumerate(panels):
        for j, op in enumerate(ops):
            ax = axes[i, j]
            direction = "AG · RX requests" if op == "ag" else "RS · TX responses"
            ax.set_title(f"{world} GPUs   /   {family}   /   {direction}", loc="left", fontsize=11)
            ax.axhline(0, color="#8194a3", lw=0.8)
            ax.set_axisbelow(True)
            ax.grid(color="#e2e8ed", lw=0.7)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_xlabel("Active ranks · warps per GPU" if by_warp else "Rank 0 NVLink (GB/s)")
            ax.set_ylabel("Rank 0 NVLink (GB/s)" if by_warp else "Vs. solo (%)")
            subset = [
                r
                for r in rows
                if r["world"] == world
                and r["op"] == op
                and _family(r["variant"]) == family
                and r["timing_kept"]
                and (by_warp or r["slowdown_pct"] is not None)
            ]
            anchor = next((r for r in subset if r["model"]), None)
            if anchor:
                ax.set_title(f"Model  {anchor['ctas']} × 16", loc="right", fontsize=9, color="#455969")
            if not subset and not by_warp:
                ax.text(0.5, 0.55, "No matched solo data", transform=ax.transAxes, ha="center")
            for variant in SHAPES:
                points = [r for r in subset if r["variant"] == variant]
                if not points:
                    continue
                workload = PASSIVE_VARIANTS.get(variant, variant)
                name, color, marker = _STYLES[workload]
                passive = variant in PASSIVE_VARIANTS
                labels[workload] = Line2D([], [], color=color, marker=marker, ls="", label=name)
                x, y = ("total_warps", "gbps") if by_warp else ("gbps", "slowdown_pct")
                for cta in sorted({r["ctas"] for r in points}):
                    series = sorted((r for r in points if r["ctas"] == cta), key=lambda r: r["warps"])
                    ax.plot(
                        [r[x] for r in series],
                        [r[y] for r in series],
                        color=color,
                        marker=marker,
                        ls="--" if passive else "-",
                        mfc="white" if passive else color,
                        lw=1.1,
                        ms=4,
                        alpha=0.82,
                    )
                    if len({r["ctas"] for r in points if not r["model"]}) > 1 and len(series) > 1:
                        peak = series[-1]
                        ax.annotate(
                            f"{cta}c",
                            (peak[x], peak[y]),
                            xytext=(4, 3),
                            textcoords="offset points",
                            color=color,
                            fontsize=7,
                        )
                    for r in series:
                        if r["model"]:
                            ax.scatter(r[x], r[y], s=90, fc="none", ec=color, lw=1.3, zorder=4)
            ax.set_xlim(left=0)
    for passive, name in ((False, "Rank 0 active"), (True, "Rank 0 passive")):
        if any(r["passive"] == passive for r in rows):
            labels[name] = Line2D(
                [],
                [],
                color="#344757",
                marker="o",
                ls="--" if passive else "-",
                mfc="white" if passive else "#344757",
                label=name,
            )
    if any(r["model"] for r in rows):
        labels["anchor"] = Line2D([], [], marker="o", mfc="none", color="#344757", ls="", ms=9, label="Model layout")
    height = fig.get_figheight()
    has_margin = not by_warp and any(r["variant"] in MARGIN_BASELINES for r in rows)
    legend_y = 0.40 if has_margin else 0.26
    columns = 4 if len(ops) > 1 else 2
    fig.legend(
        handles=list(labels.values()),
        loc="lower center",
        ncol=columns,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, legend_y / height),
    )
    fig.text(
        0.5,
        0.08 / height,
        f"Rank 0  ·  {mode}  ·  {metric.lower()}  ·  each line uses a fixed CTA count"
        + ("\nO dX + margin vs. no-margin solo in the same rank 0 mode" if has_margin else ""),
        ha="center",
        fontsize=8,
        color="#455969",
    )
    bottom = legend_y + 0.18 + 0.22 * math.ceil(len(labels) / columns)
    fig.tight_layout(rect=(0, bottom / height, 1, 1 - 0.42 / height))
    stem = "warps-bandwidth" if by_warp else "bandwidth-slowdown"
    for fmt in ("png", "svg"):
        fig.savefig(out / f"{stem}.{fmt}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def sweep_controls(cfg: dict[str, object]) -> dict[str, object]:
    """Return the settings that must match between variants in one batch."""
    controls = {
        k: cfg[k]
        for k in ("nccl_sha256", "full_bytes", "metric_hz", "points", "kernels", "groups", "warmup", "compute_sync")
    }
    controls["suite_variants"] = cfg.get("suite_variants")
    if cfg["gemm_margin"] is not None:
        controls["gemm_margin"] = cfg["gemm_margin"]
    return controls


def check_sweep(cfg: dict[str, object], controls: dict[str, object]) -> None:
    """Check common settings and the margin shared by the two O dX margin reports."""
    for key, value in sweep_controls(cfg).items():
        if controls.setdefault(key, value) != value:
            raise ValueError(f"Cannot overlay unmatched sweeps at DP{cfg['world']} {cfg['variant']}: {key} differs")


class MissingTimingSamples(ValueError):
    """A report was analysed, but some sweep points have no usable timing samples."""


def _read_report(path, *, nsys, cfgs, min_gbps, rule, writer, tails):
    with TemporaryDirectory(prefix="ag-rs-") as temp:
        sql = path
        if path.suffix == ".nsys-rep":
            sql = Path(temp) / "trace.sqlite"
            subprocess.run(
                [nsys, "export", "--type=sqlite", f"--tables={_TABLES}", f"--output={sql}", str(path.resolve())],
                check=True,
            )
        with closing(sqlite3.connect(sql.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            return _rows(db, cfgs, min_gbps=min_gbps, rule=rule, sample_writer=writer, tails=tails)


def analyse_reports(
    paths: list[Path],
    *,
    out: Path,
    nsys_bin: str | None,
    render: bool,
    min_gbps: float = 0.0,
    rule: TailRule = TailRule(),
) -> None:
    """Analyse an explicit report set, optionally skipping figures on a collection host."""
    candidates = (
        ROOT / "NsightSystems-2026.6.1/bin/nsys",
        Path("/Applications/NVIDIA Nsight Systems.app/Contents/MacOS/nsys"),
    )
    nsys = nsys_bin or next((str(p) for p in candidates if p.is_file()), "nsys")
    if not math.isfinite(min_gbps) or min_gbps < 0:
        raise ValueError("Expected a finite non-negative --min-gbps")
    kernels, seen = [], set()
    controls: dict[int, dict[str, object]] = {}
    modes = set()
    tails = []
    out.mkdir(parents=True, exist_ok=True)
    # Stream raw samples across reports, keeping memory bounded by one report.
    with TemporaryDirectory(dir=out) as scratch:
        sample_file = Path(scratch) / "sm_active.csv"
        with sample_file.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SAMPLE_FIELDS)
            writer.writeheader()
            for path in paths:
                cfgs = _metadata(path.parent)
                cfg = cfgs[0]
                modes.add((cfg["compute_sync"], cfg["kernels"] == 1))
                if len(modes) != 1:
                    raise ValueError("Analyse different compute synchronization or single-kernel controls separately")
                case = cfg["world"], cfg["variant"]
                check_sweep(cfg, controls.setdefault(cfg["world"], {}))
                if case in seen:
                    raise ValueError(f"Select only one batch per GPU count and operator: {case}")
                seen.add(case)
                rows = _read_report(
                    path, nsys=nsys, cfgs=cfgs, min_gbps=min_gbps, rule=rule, writer=writer, tails=tails
                )
                kernels.extend(rows)
        sample_file.replace(out / "sm_active.csv")
    replays, summary = _summarize(kernels)
    _write(out / "sm_tails.csv", tails)
    _write(out / "kernels.csv", kernels)
    _write(out / "replays.csv", replays)
    _write(out / "summary.csv", summary)
    if render:
        for mode in (False, True):
            _plot(summary, out, by_warp=mode)
    missing = [r for r in summary if not r["timing_kept"]]
    shared = [r for r in summary if not r["passive"] and r["sm_min"] < r["ctas"]]
    if shared:
        logging.warning("%d points have fewer distinct SM IDs than CTAs. See sm_min and sm_max", len(shared))
    logging.info("Kept %d/%d kernels", sum(r["kept"] for r in summary), len(kernels))
    logging.info(
        "Kept %d/%d timing samples", sum(r["timing_kept"] for r in summary), sum(r["timing_total"] for r in summary)
    )
    logging.info(
        "SM Active tails on traced GPUs: %d detected, %d on last kernels, %d total kernels",
        sum(t["sm_tail_status"] == "detected" for t in tails),
        sum(t["is_last"] and t["sm_tail_status"] == "detected" for t in tails),
        len(tails),
    )
    if missing:
        raise MissingTimingSamples(f"{len(missing)} points have no valid samples. Inspect kernels.csv")


def main() -> None:
    """Accept one or more batch directories, node 0 reports or SQLite exports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--nsys-bin", default=os.getenv("NSYS_BIN"))
    parser.add_argument(
        "--min-gbps", type=float, default=0, help="Require each complete traffic interval above this rate"
    )
    add_tail_options(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    paths = [p for src in args.sources for p in (sorted(src.rglob("*.nsys-rep")) if src.is_dir() else [src])]
    if not paths:
        parser.error("No .nsys-rep files found")
    try:
        analyse_reports(
            paths,
            out=args.out,
            nsys_bin=args.nsys_bin,
            render=True,
            min_gbps=args.min_gbps,
            rule=TailRule(args.sm_tail_ratio, args.sm_tail_min_samples),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    logging.info("Results in %s", args.out)


if __name__ == "__main__":
    main()
