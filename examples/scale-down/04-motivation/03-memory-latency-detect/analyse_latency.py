# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Join raw dependent reads to Nsight Systems graph nodes on their own device."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from statistics import median

import numpy as np
import rmsnorm_hidden
from latency_index import BATCH, WARPS, read_index
from sensor import MHZ, STAMPS


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02-comm-influence-on-kernels"))
import analyse as base  # noqa: E402


_LOG = logging.getLogger(__name__)
_SQL = """
    SELECT COALESCE(v.text, label.value) AS label, k.deviceId, k.greenContextId AS green,
           k.graphId, k.graphNodeId, k.streamId, k.start, k.end, s.value AS name,
           k.gridX*k.gridY*k.gridZ AS grid, k.blockX*k.blockY*k.blockZ AS threads,
           k.clusterX*k.clusterY*k.clusterZ AS cluster, k.dynamicSharedMemory AS smem
    FROM NVTX_EVENTS v LEFT JOIN StringIds label ON v.textId=label.id
    JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.globalTid=v.globalTid AND r.start BETWEEN v.start AND v.end
    JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=r.correlationId AND k.globalPid>>24=r.globalTid>>24
    JOIN StringIds s ON s.id=k.demangledName
    WHERE COALESCE(v.text,label.value) LIKE 'latency/%'
    ORDER BY k.start
"""
_STATS = ("mean_ns", "p50_ns", "p95_ns", "p99_ns")


def _alignment(anchors, stamps):
    """Interpolate between GPU timestamp brackets, retaining a conservative boundary guard."""
    if len(anchors) != 2 * STAMPS or len(stamps) != len(anchors):
        raise ValueError("Missing clock anchors")
    if any(b < a for a, b in zip(anchors, anchors[1:])):
        raise ValueError("Non-monotone GPU anchors")
    offsets = [(s["start"] + s["end"]) // 2 - a for a, s in zip(anchors, stamps, strict=True)]
    x0, x1 = anchors[STAMPS - 1], anchors[STAMPS]
    y0, y1 = median(offsets[:STAMPS]), median(offsets[STAMPS:])
    span = x1 - x0
    if span <= 0 or abs(y1 - y0) > 5000 + span * 0.0005:
        raise ValueError("Clock anchors disagree across replay")
    scale = 1 + (y1 - y0) / span
    origin = x0 + y0
    # Include one microsecond for possible globaltimer quantization and each anchor's
    # full uncertainty about where inside the stamp kernel the timer was read.
    guard = 1000 + max(
        abs(origin + (a - x0) * scale - edge)
        for a, s in zip(anchors, stamps, strict=True)
        for edge in (s["start"], s["end"])
    )
    return x0, origin, scale, int(np.ceil(guard))


def _intervals(nodes, cfg, mode):
    work = [n for n in nodes if n["graphId"] and n["graphNodeId"]]
    if mode == "idle":
        if work:
            raise ValueError("Unexpected idle graph")
        ops, bg = [], None
    elif mode.endswith("_only"):
        width = cfg[mode.removesuffix("_only") + "_ctas"]
        if (
            len(work) != 1
            or base._COMM not in work[0]["name"]
            or (work[0]["grid"], work[0]["cluster"], work[0]["threads"]) != (width, width, 512)
        ):
            raise ValueError(f"Invalid communication-only graph for {mode}")
        ops, bg = [], work[0]
    else:
        # 02 classifies graph nodes by operator family. Preserve the actual variant in all reports.
        family = cfg | {"variant": "rmsnorm"} if cfg["variant"] == "rmsnorm_hidden" else cfg
        ops, bg = base._split_nodes(work, mode, family)
    probes = [n for n in nodes if "edroProbe" in n["name"]]
    stamps = [n for n in nodes if "edroStamp" in n["name"]]
    work_ids = {n["green"] for n in work + stamps}
    if len(work_ids) != 1 or not all(work_ids):
        raise ValueError(f"Work did not run in one Green Context: {work_ids}")
    if cfg["probe_enabled"]:
        if len(probes) != 1 or not probes[0]["green"] or probes[0]["green"] in work_ids:
            raise ValueError("Probe is missing or shares the work Green Context")
        if (probes[0]["grid"], probes[0]["threads"]) != (2, 64) or len(stamps) != 2 * STAMPS:
            raise ValueError("Unexpected probe geometry or missing stamps")
        if not probes[0]["start"] <= stamps[0]["start"] < stamps[-1]["end"] <= probes[0]["end"]:
            raise ValueError("Probe did not cover replay")
        if any(n["start"] < stamps[STAMPS - 1]["end"] or n["end"] > stamps[STAMPS]["start"] for n in work):
            raise ValueError("Graph outside timestamp brackets")
    elif probes or stamps:
        raise ValueError("Unexpected probe in control")
    if bg and any(n["start"] < bg["start"] or n["end"] > bg["end"] for n in ops):
        raise ValueError(f"{mode} does not cover all compute kernels. Increase --size-mib")
    spans = [(n["start"], n["end"]) for n in ops or ([bg] if bg else [])]
    if mode == "idle":
        spans = [(stamps[STAMPS - 1]["end"], stamps[STAMPS]["start"])]
    if any(end <= start for start, end in spans):
        raise ValueError("Invalid interval")
    return ops, bg, spans, stamps, (work_ids.pop(), probes[0]["green"] if probes else None)


def _select(raw, spans, alignment):
    """Sort each warp's reads into true kernel windows. Reject gaps and ambiguous edges."""
    epoch, origin, scale, guard = alignment
    times = np.rint((raw[:, :2] - epoch) * scale).astype(np.int64) + origin
    start, end = times.T
    cycles = raw[:, 3] - raw[:, 2]
    if np.any(end < start) or np.any(start[1:] < end[:-1]) or np.any(cycles <= 0) or np.any(raw[1:, 2] < raw[:-1, 3]):
        raise ValueError("Invalid GPU timestamp sequence")
    if start[0] > spans[0][0] + guard or end[-1] < spans[-1][1] - guard:
        raise ValueError("Incomplete sensor coverage")
    elapsed = int(raw[-1, 1] - raw[0, 0])
    if elapsed >= 100_000:
        observed_mhz = 1000 * (raw[-1, 3] - raw[0, 2]) / elapsed
        if abs(observed_mhz / MHZ - 1) > 0.02:
            raise ValueError(f"Probe observed {observed_mhz:.1f} MHz, expected {MHZ} MHz")
    # Attribute a sample at most once when adjacent NVJET intervals intersect in the report.
    cursor = BATCH
    parts = []
    for lo, hi in spans:
        first = max(cursor, int(np.searchsorted(start, lo + guard)))
        last = int(np.searchsorted(end, hi - guard, side="right"))
        parts.append(cycles[first:last])
        cursor = max(cursor, last)
    return parts


def _stats(cycles):
    if cycles is None:
        return dict(samples=0, mean_cycles=None, **dict.fromkeys(_STATS))
    if len(cycles) == 0:
        raise ValueError("No complete reads inside kernel after timestamp guard")
    ns = cycles * (1000 / MHZ)
    p50, p95, p99 = np.percentile(ns, [50, 95, 99])
    return dict(
        samples=len(cycles),
        mean_cycles=float(cycles.mean()),
        mean_ns=float(ns.mean()),
        p50_ns=p50,
        p95_ns=p95,
        p99_ns=p99,
    )


def _rs_bandwidth(rows, span):
    """Measure TX response bytes per ns over the RS kernel and its middle 60%."""
    start, end = span
    edge = (end - start) / 5
    middle = [r for r in rows if r["start_ns"] >= start + edge and r["end_ns"] <= end - edge]
    full = sum(r["tx_responses_bytes"] for r in rows) / (end - start)
    if not middle:
        return full, None
    return full, sum(r["tx_responses_bytes"] for r in middle) / (middle[-1]["end_ns"] - middle[0]["start_ns"])


def _summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["rank"], row["mode"], row["pause"]].append(row)
    summary = {}
    for key, runs in groups.items():
        keys = ("rank", "variant", "mode", "pause", "compute_sync", "rs_pause_position", "compute_kernel", "grid")
        record = {f: runs[0][f] for f in keys}
        for field in (*_STATS, "compute_us", "span_per_call_us", "comm_us", "rs_full_tx_gbps", "rs_mid60_tx_gbps"):
            record[field] = median(r[field] for r in runs) if all(r[field] is not None for r in runs) else None
        record.update(
            samples=sum(r["samples"] for r in runs),
            groups=len(runs),
            rs_mid60_drop_pct=None,
            vs_idle_ns=None,
            vs_compute_pct=None,
            span_vs_solo_pct=None,
            vs_comm_pct=None,
            interaction_ns=None,
        )
        summary[key] = record
    for (rank, mode, pause), row in summary.items():
        if mode == "rs_only" and row["rs_mid60_tx_gbps"] is not None:
            baseline = summary.get((rank, mode, 0), {}).get("rs_mid60_tx_gbps")
            if baseline:
                row["rs_mid60_drop_pct"] = 100 * (1 - row["rs_mid60_tx_gbps"] / baseline)
        if row["span_per_call_us"] is not None:
            solo_us = summary[rank, "solo", 0]["span_per_call_us"]
            row["span_vs_solo_pct"] = (row["span_per_call_us"] / solo_us - 1) * 100
        value = row["p50_ns"]
        if value is None:
            continue
        idle = summary[rank, "idle", 0]["p50_ns"]
        row["vs_idle_ns"] = value - idle
        if mode in ("ag", "rs"):
            solo = summary[rank, "solo", 0]["p50_ns"]
            comm = summary[rank, mode + "_only", pause]["p50_ns"]
            row.update(
                vs_compute_pct=(value / solo - 1) * 100,
                vs_comm_pct=(value / comm - 1) * 100,
                interaction_ns=value - solo - comm + idle,
            )
    return list(summary.values())


def analyse(path: Path) -> None:
    """Check every replay and write per-kernel, per-replay and per-rank results."""
    out = path.parent
    cfgs, records = {}, {}
    for meta in sorted(out.glob("rank*.json")):
        cfg = json.loads(meta.read_text())
        if cfg["variant"] == "rmsnorm_hidden" and tuple(cfg["shape"]) != rmsnorm_hidden.SHAPE:
            raise ValueError(f"Unexpected hidden RMSNorm shape in {meta}")
        if cfg["partitions"] != {"probe": 2, "remaining": 150} or (cfg["sm_mhz_before"], cfg["sm_mhz_after"]) != (
            MHZ,
            MHZ,
        ):
            raise ValueError(f"Invalid SM partition or frequency in {meta}")
        cfgs[cfg["rank"]] = cfg
        records.update(read_index(out, cfg))

    sync_modes = {cfg.get("compute_sync", "legacy") for cfg in cfgs.values()}
    if sync_modes not in ({"legacy"}, {"external_event"}):
        raise ValueError(f"Unknown or inconsistent compute synchronization: {sync_modes}")
    compute_sync = sync_modes.pop()
    rs_pause_position = base._rs_pause_position(cfgs)
    replays, windows = {}, defaultdict(list)
    contexts, geometry = {}, {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        devices = {
            uuid.lower().removeprefix("gpu-"): (device, gpu)
            for uuid, device, gpu in db.execute("SELECT uuid,id,pwGpuId FROM TARGET_INFO_GPU")
        }
        launches = defaultdict(list)
        for node in db.execute(_SQL):
            _, rank, mode, pause, repeat = node["label"].split("/")
            launches[int(rank), mode, int(pause), int(repeat)].append(node)
        if not records or records.keys() != launches.keys():
            raise ValueError("Missing or unexpected NVTX replays")
        for key, nodes in launches.items():
            rank, mode, _, _ = key
            cfg = cfgs[rank]
            device, gpu = devices[cfg["uuid"].lower()]
            if any(n["deviceId"] != device for n in nodes):
                raise ValueError("Graph device does not match rank UUID")
            ops, bg, spans, stamps, ids = _intervals(nodes, cfg, mode)
            if compute_sync == "external_event":
                for i, (prev, current) in enumerate(pairwise(ops), 1):
                    overlap = prev["end"] - current["start"]
                    if overlap > 0:
                        raise ValueError(f"Replay {key}: compute kernels {i} and {i + 1} overlap by {overlap} ns")
            if contexts.setdefault(rank, ids) != ids:
                raise ValueError(f"Green Context changed for {key}")
            if ops:
                signature = (ops[0]["name"], ops[0]["grid"], ops[0]["cluster"])
                if geometry.setdefault(rank, signature) != signature:
                    raise ValueError(f"Compute kernel changed for {key}")
            windows[gpu].append((spans[0][0], spans[-1][1], key))
            replays[key] = ops, bg, spans, stamps
        metrics = base._read_metrics(db, windows)

    groups, kernels = [], []
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = None
        for key, (ops, bg, spans, stamps) in replays.items():
            rank, mode, pause, repeat = key
            cfg, item = cfgs[rank], records[key]
            label = dict(
                rank=rank,
                variant=cfg["variant"],
                mode=mode,
                pause=pause,
                repeat=repeat,
                compute_sync=compute_sync,
                rs_pause_position=rs_pause_position,
            )
            metric_ops = ops or [dict(start=spans[0][0], end=spans[-1][1])]
            rows = base._metrics(metrics.pop(key, []), metric_ops, 1e9 / cfg["metric_hz"])
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=[*label, *rows[0]])
                writer.writeheader()
            writer.writerows(label | row for row in rows)
            if mode.startswith(("ag", "rs")):
                direction = "rx_requests_bytes" if mode.startswith("ag") else "tx_responses_bytes"
                if not any(r[direction] > 0 for r in rows):
                    raise ValueError(f"No directional NVLink traffic in {key}")

            full_tx, mid_tx = _rs_bandwidth(rows, spans[0]) if mode == "rs_only" else (None, None)
            cycles = [None] * len(spans)
            alignment = (None,) * 4
            if cfg["probe_enabled"]:
                alignment = _alignment(item["anchors"], stamps)
                per_warp = []
                for w in range(WARPS):
                    raw = np.memmap(
                        out / f"rank{rank}-warp{w}.bin",
                        dtype="<i8",
                        mode="r",
                        shape=(item["counts"][w], 4),
                        offset=32 * item["offsets"][w],
                    )
                    per_warp.append(_select(raw, spans, alignment))
                cycles = [np.concatenate(parts) for parts in zip(*per_warp, strict=True)]
            for i, ((lo, hi), values) in enumerate(zip(spans, cycles, strict=True)):
                kernels.append(
                    dict(
                        **label,
                        index=i,
                        start_ns=lo,
                        end_ns=hi,
                        duration_us=(hi - lo) / 1000,
                        gap_before_ns=lo - spans[i - 1][1] if i else None,
                        **_stats(values),
                    )
                )
            groups.append(
                dict(
                    **label,
                    compute_kernel=ops[0]["name"] if ops else None,
                    grid=ops[0]["grid"] if ops else None,
                    compute_us=median((hi - lo) / 1000 for lo, hi in spans) if ops else None,
                    span_per_call_us=(spans[-1][1] - spans[0][0]) / len(ops) / 1000 if ops else None,
                    comm_us=(bg["end"] - bg["start"]) / 1000 if bg and mode != "placeholder" else None,
                    rs_full_tx_gbps=full_tx,
                    rs_mid60_tx_gbps=mid_tx,
                    work_green=contexts[rank][0],
                    probe_green=contexts[rank][1],
                    epoch_ns=alignment[0],
                    trace_origin_ns=alignment[1],
                    scale=alignment[2],
                    guard_ns=alignment[3],
                    **_stats(np.concatenate(cycles) if cfg["probe_enabled"] else None),
                )
            )
    base._write(out / "latency-kernels.csv", kernels)
    base._write(out / "latency-groups.csv", groups)
    base._write(out / "latency-summary.csv", _summary(groups))
    _LOG.info("Validated %d replays. See %s", len(groups), out / "latency-summary.csv")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    analyse(parser.parse_args().sqlite)
