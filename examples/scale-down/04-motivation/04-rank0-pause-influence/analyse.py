# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extract rank 0 GEMM and RMSNorm durations and traffic from separate AG and RS sweeps."""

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
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from rank0_workloads import NCCL_DIR, SHAPES, SM_COUNTS, experiment_identity, gemm_margin


_LOG = logging.getLogger(__name__)
_TABLES = (
    "^NVTX_EVENTS$,^StringIds$,^CUPTI_ACTIVITY_KIND_RUNTIME$,^CUPTI_ACTIVITY_KIND_KERNEL$,"
    "^TARGET_INFO_GPU$,^TARGET_INFO_GPU_METRICS$,^GPU_METRICS$"
)
_LAUNCHES = """
    SELECT COALESCE(v.text,t.value), r.globalTid >> 24, r.correlationId
    FROM NVTX_EVENTS v LEFT JOIN StringIds t ON v.textId=t.id
    JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.globalTid=v.globalTid AND r.start BETWEEN v.start AND v.end
    JOIN StringIds s ON s.id=r.nameId
    WHERE (COALESCE(v.text,t.value) GLOB 'rank0_comm/0/*' OR COALESCE(v.text,t.value) GLOB 'rank0_ag/0/*')
      AND s.value LIKE 'cudaGraphLaunch%'
"""
_NODES = """
    SELECT k.globalPid >> 24 AS pid, k.correlationId, k.deviceId, k.graphId, k.graphNodeId,
           k.start, k.end, s.value AS name, k.gridX*k.gridY*k.gridZ AS grid,
           k.blockX*k.blockY*k.blockZ AS threads, k.clusterX*k.clusterY*k.clusterZ AS cluster,
           k.dynamicSharedMemory AS smem
    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
    WHERE k.graphId>0 AND k.graphNodeId>0 ORDER BY k.start
"""
_COUNTERS = {
    "NVLink RX Requests User Data": ("rx_requests_gbps", 1),
    "NVLink TX Requests User Data": ("tx_requests_gbps", 1),
    "NVLink RX Responses User Data": ("rx_responses_gbps", 1),
    "NVLink TX Responses User Data": ("tx_responses_gbps", 1),
    "DRAM Read": ("dram_read_gbps", 32),
    "DRAM Write": ("dram_write_gbps", 32),
}


def _validate(cfg: dict) -> None:
    variant, directions = experiment_identity(cfg)
    platform = cfg.get("platform", "gb200")
    sms = SM_COUNTS[platform]
    if platform == "h800" and (cfg["world"] not in (4, 8) or "variant" not in cfg):
        raise ValueError("Expected a single-node H800 run")
    if "platform" in cfg and (
        cfg.get("sm_count") != sms or cfg.get("clock_policy") != ("observed" if platform == "h800" else "locked_1800")
    ):
        raise ValueError(f"Unexpected {platform} SM count or clock policy")
    if (
        tuple(cfg["shape"]) != SHAPES[variant]
        or not cfg["cuda_graph"]
        or not cfg["launch_comm_first"]
        or cfg["compute_sync"] != "external_event"
        or cfg["gemm_margin"] != gemm_margin(variant)
        or cfg.get("gemm_sm_target") != (sms - 1 if gemm_margin(variant) else None)
        or cfg["plan_entry_bytes"] != 112
    ):
        raise ValueError(f"Unexpected rank 0 configuration for {variant}")
    if "variant" in cfg or "rs" in directions or "nccl_dir" in cfg:
        sdk = cfg.get("nccl_dir", "")
        if (
            (Path(sdk).name != "build-sm_90" if platform == "h800" else sdk != NCCL_DIR)
            or cfg.get("rs_pause_position") != "after-stg"
            or not re.fullmatch("[0-9a-f]{64}", cfg.get("nccl_sha256", ""))
            or cfg["nccl"][:3] != [2, 32, 3]
        ):
            raise ValueError("Missing or incorrect V5 after-STG evidence")
    expected = [["solo", 0], ["placeholder", 0]]
    cycles = {}
    for direction in directions:
        values = [p for mode, p in cfg["cases"] if mode == direction]
        if (
            0 not in values
            or len(set(values)) != len(values)
            or not all(type(p) is int and 0 <= p <= 0xFFFFFFFF for p in values)
            or cfg[f"{direction}_ctas"] not in (1, 2, 4, 6, 8)
        ):
            raise ValueError(f"Invalid {direction} schedule or missing zero-pause reference")
        cycles[direction] = values
        expected.extend([direction, p] for p in values)
    if cfg["cases"] != expected:
        raise ValueError("Collective order does not match the experiment")
    if "variant" in cfg:
        margin = max(cfg[f"{direction}_ctas"] for direction in directions)
        if (
            cfg.get("rmsnorm_fwd_margin") != margin
            or cfg.get("rmsnorm_bwd_margin") != margin
            or cfg.get("rmsnorm_bwd_executed") is not False
        ):
            raise ValueError("Inconsistent RMSNorm margin or execution direction")
    if len(cfg["ranks"]) != cfg["world"] or len({r["uuid"] for r in cfg["ranks"]}) != cfg["world"]:
        raise ValueError("Missing or duplicate GPUs")
    for rank, row in enumerate(cfg["ranks"]):
        for direction in ("ag", "rs"):
            values = cycles.get(direction, [])
            if row["rank"] != rank or row.get(f"{direction}_cycles", []) != (
                values if rank == 0 else [0] * len(values)
            ):
                raise ValueError(f"Incorrect encoded {direction.upper()} pauses on rank {rank}")
        clocks = (row["sm_mhz_before"], row["sm_mhz_after"])
        if any(type(mhz) is not int or mhz <= 0 or (platform == "gb200" and mhz != 1800) for mhz in clocks):
            raise ValueError(f"Unexpected SM clock on rank {rank}")


def _replays(db, cfg, device):
    expected = {(m, p, r) for m, p in cfg["cases"] for r in range(cfg["groups"])}
    launches = {}
    for label, pid, correlation in db.execute(_LAUNCHES):
        if "variant" in cfg:
            _, _, variant, mode, pause, repeat = label.split("/")
            if variant != cfg["variant"]:
                raise ValueError(f"NVTX variant disagrees with run.json: {label}")
        else:
            _, _, mode, pause, repeat = label.split("/")
        if (pid, correlation) in launches:
            raise ValueError(f"Duplicate rank 0 launch {label}")
        launches[pid, correlation] = mode, int(pause), int(repeat)
    if len(launches) != len(expected) or set(launches.values()) != expected:
        raise ValueError("Missing or duplicate rank 0 graph launches")
    nodes = defaultdict(list)
    for row in db.execute(_NODES):
        key = launches.get((row["pid"], row["correlationId"]))
        if key is not None:
            if row["deviceId"] != device or row["start"] >= row["end"]:
                raise ValueError(f"Wrong rank 0 GPU or invalid kernel interval for {key}")
            nodes[key].append(row)
    geometry = None
    for key in sorted(expected):
        mode = key[0]
        group = nodes[key]
        plan = [n for n in group if "ncclSymkDevKernel_Persistent_Multimem_Plan" in n["name"]]
        idle = [n for n in group if "fsdpPlaceholder" in n["name"]]
        if len(plan) != int(mode in ("ag", "rs")) or len(idle) != int(mode == "placeholder"):
            raise ValueError(f"Incorrect background for {key}")
        bg = (plan or idle or [None])[0]
        if bg and (
            bg["threads"] != 512
            or (idle and (bg["grid"] != 1 or bg["smem"] != 131072))
            or (plan and (bg["grid"] != cfg[f"{mode}_ctas"] or bg["cluster"] != cfg[f"{mode}_ctas"]))
        ):
            raise ValueError(f"Wrong CTA configuration for {key}")
        ops = [n for n in group if n is not bg and not (idle and "FillFunctor<int>" in n["name"])]
        if (
            len(ops) != cfg["kernels"]
            or len({n["graphId"] for n in group}) != 1
            or len({n["graphNodeId"] for n in ops}) != len(ops)
            or any(a["end"] > b["start"] for a, b in pairwise(ops))
        ):
            raise ValueError(f"Missing, extra or overlapping compute kernels for {key}")
        for op in ops:
            if ("rmsnorm_fwd" in op["name"].lower()) != (cfg["shape"][2] == 0):
                raise ValueError(f"Unexpected compute kernel for {key}: {op['name']}")
            signature = tuple(op[k] for k in ("name", "grid", "threads", "cluster", "smem"))
            if geometry is None:
                geometry = signature
            if signature != geometry:
                raise ValueError(f"Compute kernel or geometry changed for {key}")
        yield key, ops, bg


def _counters(db, gpu):
    names = {}
    for type_id, metric, name in db.execute("SELECT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS"):
        if type_id & 255 != gpu:
            continue
        for suffix in (" [Sectors]", " [Bytes]", " Sectors", " Bytes"):
            name = name.removesuffix(suffix)
        if name in _COUNTERS:
            names[type_id, metric] = _COUNTERS[name]
    values = defaultdict(dict)
    for stamp, type_id, metric, value in db.execute(
        "SELECT timestamp,typeId,metricId,value FROM GPU_METRICS WHERE (typeId & 255)=?", (gpu,)
    ):
        if (type_id, metric) in names:
            field, scale = names[type_id, metric]
            if field in values[stamp] or value is None or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid rank 0 counter at {stamp}")
            values[stamp][field] = value * scale
    return sorted(values), values


def _rates(shape, us):
    # Use the same logical bytes as 02. RMSNorm also writes one FP32 rsigma per row.
    m, n, k = shape
    size = 2 * (m * k + k * n + m * n) if k else 2 * (2 * m * n + n) + 4 * m
    return dict(
        logical_gbps=size / (us * 1000) if us else None,
        tflops=2 * m * n * k / (us * 1e6) if k and us else None,
    )


def _kernels(db, cfg):
    uuid = cfg["ranks"][0]["uuid"].lower()
    devices = [
        (device, gpu)
        for uid, device, gpu in db.execute("SELECT uuid,id,pwGpuId FROM TARGET_INFO_GPU")
        if uid.lower().removeprefix("gpu-") == uuid
    ]
    if len(devices) != 1:
        raise ValueError("Cannot map rank 0 UUID to one Nsys device")
    device, gpu = devices[0]
    stamps, values = _counters(db, gpu)
    # Legacy AG-only reports may have no response counters.
    required = {field for field, _ in _COUNTERS.values() if "responses" not in field or cfg.get("rs_ctas")}
    max_gap = 1.5e9 / cfg["metric_hz"]
    for (mode, pause, repeat), ops, bg in _replays(db, cfg, device):
        for index, op in enumerate(ops, 1):
            a, b = op["start"], op["end"]
            times = stamps[bisect_left(stamps, a) : bisect_right(stamps, b)]
            if any(y - x > max_gap for x, y in pairwise([a, *times, b])):
                raise ValueError(f"GPU metrics gap at {a}")
            # Only use complete [t_i, t_i+1) samples inside this kernel, excluding event gaps.
            samples = []
            for start, end in pairwise(times):
                if not required.issubset(values[start]):
                    raise ValueError(f"Incomplete GPU metrics at {start}")
                samples.append({k: count / (end - start) for k, count in values[start].items()})
            covered = bg is None or bg["start"] <= a < b <= bg["end"]
            reason = "kept"
            if not covered:
                reason = "uncovered"
            elif not samples:
                reason = "no_sample"
            elif mode == "ag" and min(s["rx_requests_gbps"] for s in samples) <= 10:
                reason = "inactive_rx"
            elif mode == "rs" and min(s["tx_responses_gbps"] for s in samples) <= 10:
                reason = "inactive_tx"
            rates = {
                field: median(s[field] for s in samples) if samples and all(field in s for s in samples) else None
                for field, _ in _COUNTERS.values()
            }
            yield dict(
                platform=cfg.get("platform", "gb200"),
                variant=cfg.get("variant", "gemm"),
                mode=mode,
                rank0_pause=pause,
                other_pause=0,
                repeat=repeat,
                index=index,
                start_ns=a,
                end_ns=b,
                kernel_us=(b - a) / 1000,
                **_rates(cfg["shape"], (b - a) / 1000),
                kernel=op["name"],
                grid=op["grid"],
                samples=len(samples),
                decision=reason,
                ag_us=(bg["end"] - bg["start"]) / 1000 if mode == "ag" else None,
                rs_us=(bg["end"] - bg["start"]) / 1000 if mode == "rs" else None,
                **rates,
            )


def _summary(rows, cfg):
    results = []
    for mode, pause in cfg["cases"]:
        all_ops = [r for r in rows if (r["mode"], r["rank0_pause"]) == (mode, pause)]
        kept = [r for r in all_ops if r["decision"] == "kept"]
        fields = ["kernel_us", *(f for f, _ in _COUNTERS.values())]
        stats = {
            field: median(r[field] for r in kept) if kept and all(r[field] is not None for r in kept) else None
            for field in fields
        }
        us = stats["kernel_us"]
        results.append(
            dict(
                platform=cfg.get("platform", "gb200"),
                variant=cfg.get("variant", "gemm"),
                gemm_margin=cfg["gemm_margin"],
                rmsnorm_fwd_margin=cfg.get("rmsnorm_fwd_margin") if not cfg["shape"][2] else None,
                kernel=all_ops[0]["kernel"],
                grid=all_ops[0]["grid"],
                mode=mode,
                rank0_pause=pause,
                other_pause=0,
                total=len(all_ops),
                kept=len(kept),
                kept_groups=len({r["repeat"] for r in kept}),
                all_kernel_us=median(r["kernel_us"] for r in all_ops),
                **_rates(cfg["shape"], us),
                ag_us=median(r["ag_us"] for r in all_ops) if mode == "ag" else None,
                rs_us=median(r["rs_us"] for r in all_ops) if mode == "rs" else None,
                **stats,
            )
        )
    solo = results[0]["kernel_us"]
    unpaused = {r["mode"]: r["kernel_us"] for r in results if r["rank0_pause"] == 0}
    for row in results:
        us = row["kernel_us"]
        row["vs_solo_pct"] = 100 * (us / solo - 1) if us and solo else None
        for mode in ("ag", "rs"):
            base = unpaused.get(mode)
            row[f"vs_{mode}0_pct"] = 100 * (us / base - 1) if row["mode"] == mode and us and base else None
    return results


def _analyse(database: Path, out: Path) -> None:
    cfg = json.loads((out / "run.json").read_text())
    _validate(cfg)
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = list(_kernels(db, cfg))
    summary = _summary(rows, cfg)
    for name, records in (("rank0-kernels.csv", rows), ("rank0-summary.csv", summary)):
        with (out / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    for row in summary:
        _LOG.info(
            "%s %s pause=%d  %s us  %s  kept=%d/%d",
            row["variant"],
            row["mode"],
            row["rank0_pause"],
            row["kernel_us"],
            f"{row['tflops']} TFLOP/s" if cfg["shape"][2] else f"{row['logical_gbps']} logical GB/s",
            row["kept"],
            row["total"],
        )
    if any(not row["kept"] for row in summary):
        raise ValueError("No usable kernels for one or more cases. Inspect rank0-kernels.csv")


def _reports(source: Path) -> list[Path]:
    """Expand a simplify archive once and find the matching node0 reports."""
    if source.is_file() and source.suffix == ".zip":
        destination = source.with_suffix("")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Already extracted? Pass {destination} to analyse.py")
        with ZipFile(source) as archive, TemporaryDirectory(dir=source.parent) as temp:
            names = archive.namelist()
            if len(names) != len(set(names)) or any(
                name.startswith("/") or ".." in Path(name).parts or "\\" in name for name in names
            ):
                raise ValueError("Invalid paths in the simplify archive")
            manifest = json.loads(archive.read("manifest.json"))
            reports = [name for name in names if name.endswith(".nsys-rep")]
            if not reports or manifest["node"] != 0 or sorted(reports) != sorted(manifest["reports"]):
                raise ValueError("Nsys reports disagree with manifest.json")
            for name in reports:
                node = Path(name).parent
                if node.name != "node0" or str(node / "run.json") not in names:
                    raise ValueError(f"Expected node0 report and run.json: {name}")
            staged = Path(temp) / "unpacked"
            archive.extractall(staged)
            staged.rename(destination)
        source = destination
    if source.is_file():
        return [source]
    reports = sorted(p for p in source.rglob("*.nsys-rep") if p.parent.name == "node0")
    if not reports or len({p.parent for p in reports}) != len(reports):
        raise ValueError(f"Expected one report per node0 directory under {source}")
    return reports


def main() -> None:
    """Analyze a simplify ZIP, unpacked directory, node0 report or SQLite export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--nsys-bin", default=os.getenv("NSYS_BIN"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    path = args.report.resolve(strict=True)
    if path.suffix == ".sqlite":
        _analyse(path, path.parent)
        return
    candidates = (
        Path(__file__).resolve().parents[4] / "NsightSystems-2026.6.1/bin/nsys",
        Path("/Applications/NVIDIA Nsight Systems.app/Contents/MacOS/nsys"),
    )
    nsys = args.nsys_bin or next((str(p) for p in candidates if p.is_file()), "nsys")
    failed = []
    for report in _reports(path):
        _LOG.info("Analysing %s", report)
        try:
            with TemporaryDirectory() as temp:
                database = Path(temp) / "trace.sqlite"
                subprocess.run(
                    [nsys, "export", "--type=sqlite", f"--tables={_TABLES}", f"--output={database}", str(report)],
                    check=True,
                )
                _analyse(database, report.parent)
        except (KeyError, OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
            failed.append(report)
            _LOG.error("%s: %s", report, exc)
    if failed:
        raise ValueError(f"Analysis failed for {len(failed)} reports. Inspect the errors above.")


if __name__ == "__main__":
    main()
