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
from analyse_hbm_conflict import Sample  # noqa: E402


_LOG = logging.getLogger(__name__)
_TABLES = (
    "^NVTX_EVENTS$,^StringIds$,^CUPTI_ACTIVITY_KIND_RUNTIME$,^CUPTI_ACTIVITY_KIND_KERNEL$,"
    "^TARGET_INFO_GPU$,^TARGET_INFO_GPU_METRICS$,^GPU_METRICS$"
)
_COMM = "ncclSymkDevKernel_Persistent_Multimem_Plan"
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


def _replays(db, cfgs):
    # Correlation IDs repeat across processes. NVTX describes the launch, not the GPU time span.
    launches = {}
    for label, pid, correlation in db.execute(_LAUNCHES):
        _, rank, mode, pause, repeat = label.split("/")
        key = (int(rank), mode, int(pause), int(repeat))
        if (pid, correlation) in launches:
            raise ValueError(f"Duplicate graph launch {label}")
        launches[pid, correlation] = key
    expected = {
        (rank, mode, pause, repeat)
        for rank, cfg in cfgs.items()
        for mode, pause in cfg["cases"]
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
    return replays


def _split_nodes(nodes, mode, cfg):
    comm = [n for n in nodes if _COMM in n["name"]]
    idle = [n for n in nodes if "fsdpPlaceholder" in n["name"]]
    if len(comm) != int(mode in {"ag", "rs"}) or len(idle) != int(mode == "placeholder"):
        raise ValueError(f"Unexpected background kernels for {mode}")
    bg = (comm or idle or [None])[0]
    # Older single-CTA rank manifests did not store direction-specific widths.
    width = cfg.get(f"{mode}_ctas", 1) if comm else 1
    if bg and (
        bg["grid"] != width
        or bg["threads"] != 512
        or (idle and bg["smem"] != 131072)
        or (comm and bg["cluster"] != width)
    ):
        raise ValueError(f"Unexpected CTA geometry for {mode}, expected {width} CTAs, observed {dict(bg)}")
    ops = [n for n in nodes if n is not bg and not (idle and "FillFunctor<int>" in n["name"])]
    if len(ops) != cfg["kernels"] or len({(n["name"], n["grid"], n["cluster"]) for n in ops}) != 1:
        raise ValueError(
            f"Expected {cfg['kernels']} matching single-kernel calls, observed {[n['name'] for n in ops]}"
        )
    # Successive NVJET intervals can intersect in Nsys even on one graph stream.
    # Check the sequence directly and charge elapsed time only once per replay.
    if (
        any(n["end"] <= n["start"] for n in nodes)
        or len({n["graphId"] for n in nodes}) != 1
        or len({n["streamId"] for n in ops}) != 1
        or len({n["graphNodeId"] for n in ops}) != len(ops)
        or any(a["start"] >= b["start"] or a["end"] >= b["end"] for a, b in pairwise(ops))
    ):
        raise ValueError("Invalid node interval or unordered compute graph")
    if ("rmsnorm_fwd" in ops[0]["name"].lower()) != (cfg["variant"] == "rmsnorm"):
        raise ValueError(f"Unexpected compute kernel {ops[0]['name']}")
    return ops, bg


def _read_metrics(db, windows):
    # Scan the counters once. Long pauses can leave many samples after the compute train.
    names = {
        (t, i): name for t, i, name in db.execute("SELECT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS")
    }
    intervals = {}
    for gpu, spans in windows.items():
        spans.sort()
        intervals[gpu] = ([s for s, _, _ in spans], spans)
    samples = defaultdict(list)
    for timestamp, type_id, metric, value in db.execute("SELECT timestamp,typeId,metricId,value FROM GPU_METRICS"):
        gpu = type_id & 255
        if gpu not in intervals:
            continue
        starts, spans = intervals[gpu]
        index = bisect_right(starts, timestamp) - 1
        if index >= 0 and timestamp <= spans[index][1]:
            samples[spans[index][2]].append(Sample(timestamp, names[type_id, metric], value))
    return samples


def _metrics(samples, ops, period):
    raw = _sample_values(samples)
    rows = []
    # The .sum counters describe [timestamp, next timestamp). Discard partial edges.
    for start, end in pairwise(sorted(raw)):
        values = raw[start]
        if values.keys() != _RAW_METRICS or any(v is None or not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError(f"Invalid HBM/NVLink sample at {start} ns")
        counts = {
            key: sum(values[n] for n in names) * (32 if key.startswith("dram_") else 1)
            for key, names in _TRAFFIC_COUNTERS.items()
        }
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
                sm_active_pct=values["SM Active"],
                rx_requests_bytes=values["NVLink RX Requests User Data"],
                tx_responses_bytes=values["NVLink TX Responses User Data"],
                **_traffic_metrics(counts, end - start),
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


def _geometry(op):
    grid, cluster, slots = op["grid"], op["cluster"], op["slots"]
    # Only the measured 2-CTA / one CTA per SM geometry supports this specific sensitivity model.
    waves = after = None
    if cluster == 2 and slots == 76 and op["smem"] > 116736:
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
        rank, mode, pause = key
        first = records[0]
        if len({(r["kernel"], r["grid"], r["cluster"]) for r in records}) != 1:
            raise ValueError(f"Kernel changed within case {key}")
        row = {
            k: first[k]
            for k in (
                "variant",
                "world",
                "full_bytes",
                "gemm_sm_target",
                "rmsnorm_fwd_margin",
                "ag_ctas",
                "rs_ctas",
                "background_ctas",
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
        row.update(groups=len(records), valid_groups=sum(r["valid"] for r in records))
        valid = row["valid_groups"] == len(records)
        for field in first:
            if field in {
                "us",
                "tflops",
                "comm_us",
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


def _analyse_sqlite(path: Path, out: Path) -> None:
    cfgs = {cfg["rank"]: cfg for cfg in (json.loads(p.read_text()) for p in out.glob("rank*.json"))}
    if not cfgs:
        raise ValueError("Missing rank*.json next to the report")
    windows, replays = defaultdict(list), {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        devices = {
            uuid.lower().removeprefix("gpu-"): (device, gpu)
            for uuid, device, gpu in db.execute("SELECT uuid,id,pwGpuId FROM TARGET_INFO_GPU")
        }
        for key, nodes in _replays(db, cfgs).items():
            rank, mode, _, _ = key
            cfg = cfgs[rank]
            device, gpu = devices[cfg["uuid"].lower()]
            if any(n["deviceId"] != device for n in nodes):
                raise ValueError(f"GPU UUID and graph device disagree on rank {rank}")
            ops, bg = _split_nodes(nodes, mode, cfg)
            windows[gpu].append((ops[0]["start"], ops[-1]["end"], key))
            replays[key] = ops, bg
        samples = _read_metrics(db, windows)

    kernels, groups = [], defaultdict(list)
    with (out / "samples.csv").open("w", newline="") as f:
        writer = None
        for key, (ops, bg) in replays.items():
            rank, mode, pause, repeat = key
            cfg = cfgs[rank]
            label = dict(
                variant=cfg["variant"],
                rank=rank,
                mode=mode,
                pause=pause,
                repeat=repeat,
                world=cfg["world"],
                full_bytes=cfg["full_bytes"],
                gemm_sm_target=cfg.get("gemm_sm_target"),
                rmsnorm_fwd_margin=cfg.get("rmsnorm_fwd_margin", 1),
                ag_ctas=cfg.get("ag_ctas", 1),
                rs_ctas=cfg.get("rs_ctas", 1),
                background_ctas=bg["grid"] if bg else 0,
            )
            rows = _metrics(samples.pop(key, []), ops, 1e9 / cfg["metric_hz"])
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=[*label, *rows[0]])
                writer.writeheader()
            writer.writerows(label | row for row in rows)
            start_ns, end_ns = ops[0]["start"], ops[-1]["end"]
            span = end_ns - start_ns
            total = sum(op["end"] - op["start"] for op in ops)
            gaps = sum(max(0, b["start"] - a["end"]) for a, b in pairwise(ops))
            overlap = max(0, min(end_ns, bg["end"]) - max(start_ns, bg["start"])) if bg else 0
            geometry = _geometry(ops[0])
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
                        **_rates(cfg["shape"], duration),
                        **geometry,
                    )
                )
            comm_ns = bg["end"] - bg["start"] if mode in ("ag", "rs") else None
            counters = _weighted_metrics(rows)
            sampled_ns = rows[-1]["end_ns"] - rows[0]["start_ns"]
            for channel in ("rx_requests", "tx_responses"):
                counters[f"{channel}_gbps"] = sum(row[f"{channel}_bytes"] for row in rows) / sampled_ns
            valid = bg is None or overlap == span
            direction_active_pct = None
            if comm_ns:
                channel = "rx_requests" if mode == "ag" else "tx_responses"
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
                    direction_active_pct=direction_active_pct,
                    background_start_ns=bg["start"] if bg else None,
                    background_end_ns=bg["end"] if bg else None,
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
    if path.suffix != ".nsys-rep":
        _analyse_sqlite(path, path.parent)
        return

    candidates = (
        Path(__file__).resolve().parents[4] / "NsightSystems-2026.6.1/bin/nsys",
        Path("/Applications/NVIDIA Nsight Systems.app/Contents/MacOS/nsys"),
    )
    nsys = nsys_bin or os.environ.get("NSYS_BIN") or next((str(p) for p in candidates if p.is_file()), "nsys")
    # Keep only one temporary export, even when processing a multi-node sweep.
    with TemporaryDirectory(prefix="gb200-nsys-") as staging:
        database = Path(staging) / "trace.sqlite"
        subprocess.run(
            [nsys, "export", "--type=sqlite", f"--tables={_TABLES}", f"--output={database}", str(path.resolve())],
            check=True,
        )
        _analyse_sqlite(database, path.parent)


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
