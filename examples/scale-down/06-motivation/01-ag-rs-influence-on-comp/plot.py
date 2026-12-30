# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate node 0 Nsys traces and plot rank 0 compute against concurrent NVLink traffic."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
from collections import defaultdict
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from sweep import MODEL, OLD, ROOT, SHAPES, Point


# Share the exact NVTX correlation, UUID mapping convention and interval
# accounting with 04/02. Its fixed 512-thread validation does not apply here.
sys.path.insert(0, str(OLD))
from analyse import _STOCK_KERNELS, _TABLES, _metrics, _read_metrics, _replays  # noqa: E402


_STYLES = {
    "gemm": ("GEMM", "#136dac", "o"),
    "gemm_sensitive": ("SM-sensitive GEMM", "#d6541a", "s"),
    "rmsnorm": ("Q RMSNorm", "#008472", "^"),
    "gemm_sensitive_margin": ("SM-sensitive + margin", "#8051a6", "D"),
    "gemm_recv_only": ("GEMM, passive rank 0", "#876422", "v"),
}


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
    points = [Point(**p) for p in cfg["points"]]
    reserve = max(p.ctas for p in points)
    if (
        cfg["world"] not in MODEL
        or cfg["world"] % cfg["local_world"]
        or len({c["uuid"] for c in configs}) != len(configs)
        or cfg["sync"] != "after_open_all_ctas"
        or list(cfg["nccl"][:3]) != [2, 32, 3]
        or not cfg["nccl_sha256"]
        or cfg["sm_mhz_before"] != 1800
        or cfg["sm_mhz_after"] != 1800
        or tuple(cfg["shape"]) != SHAPES[cfg["variant"]]
        or cfg["recv_only"] != (cfg["variant"] == "gemm_recv_only")
        or bool(cfg["gemm_margin"]) != (cfg["variant"] == "gemm_sensitive_margin")
        or cfg["gemm_sm_target"] != (152 - cfg["gemm_margin"] if cfg["gemm_margin"] else None)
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
        if p.model and (p.ctas, p.warps) != (MODEL[cfg["world"]][int(p.op == "rs")], 16):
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
        or any(a["end"] > b["start"] for a, b in pairwise(ops))
        or any(("rmsnorm_fwd" in n["name"].lower()) != (cfg["variant"] == "rmsnorm") for n in ops)
    ):
        raise ValueError(f"Unexpected or overlapping compute kernels for {point}")
    if bg and bg["start"] > ops[0]["start"]:
        raise ValueError(f"Compute started before the communication kernel for {point}")
    return ops, bg


def _traffic(samples: list, *, op: str, passive: bool) -> tuple[float | None, str]:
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
    return median(rates), "kept" if min(rates) > 0 else "inactive"


def _rows(db: sqlite3.Connection, cfgs: dict) -> list[dict]:
    cfg = cfgs[0]
    points = {(p.op, p.key): p for p in (Point(**data) for data in cfg["points"])}
    devices = {
        uuid.lower().removeprefix("gpu-"): (device, gpu)
        for uuid, device, gpu in db.execute("SELECT uuid,id,pwGpuId FROM TARGET_INFO_GPU")
    }
    launches = {(r["op"], r["key"], r["repeat"]): r for r in cfg["launches"]}
    geometry, runs, windows, peer = {}, {}, defaultdict(list), {}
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
        if rank == 0:
            runs[key] = (point, ops, bg)
            if op != "solo":
                windows[gpu].append((ops[0]["start"], ops[-1]["end"], key))
    samples = _read_metrics(db, windows)
    rows = []
    for key, (point, ops, bg) in runs.items():
        _, op, identifier, repeat = key
        by_kernel = defaultdict(list)
        if op != "solo":
            for sample in _metrics(samples[key], ops, 1e9 / cfg["metric_hz"]):
                by_kernel[sample["index"]].append(sample)
        event = launches[op, identifier, repeat]
        # Only compare timestamps in the same node 0 report. Rank 1's
        # collective brackets the passive run when this GPU is traced.
        reference = bg or peer.get((op, identifier, repeat))
        for index, kernel in enumerate(ops, 1):
            intervals = by_kernel[index]
            gbps, reason = _traffic(intervals, op=op, passive=cfg["recv_only"])
            if reference and not (reference["start"] <= kernel["start"] and kernel["end"] <= reference["end"]):
                reason = "uncovered"
            rows.append(
                dict(
                    world=cfg["world"],
                    variant=cfg["variant"],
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
                    index=index,
                    sm_count=len(set(event["sm_ids"])),
                    compute_kernel=kernel["name"],
                    grid=kernel["grid"],
                    threads=kernel["threads"],
                    cluster=kernel["cluster"],
                    start_ns=kernel["start"],
                    end_ns=kernel["end"],
                    comm_us=(bg["end"] - bg["start"]) / 1000 if bg else None,
                    coverage_rank=0 if bg else 1 if reference else None,
                    start_gap_us=(kernel["start"] - bg["start"]) / 1000 if bg else None,
                    samples=len(intervals),
                    reason=reason,
                    gbps=gbps,
                    compute_us=(kernel["end"] - kernel["start"]) / 1000,
                )
            )
    return rows


def _summarize(rows: list[dict]) -> list[dict]:
    solo = median(r["compute_us"] for r in rows if r["op"] == "solo")
    cases = defaultdict(list)
    for r in rows:
        cases[r["op"], r["ctas"], r["warps"]].append(r)
    result = []
    for group in cases.values():
        kept = [r for r in group if r["reason"] == "kept"]
        latency = median(r["compute_us"] for r in kept) if kept else None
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
            )
        }
        result.append(
            dict(
                **base,
                sm_min=min(r["sm_count"] for r in group),
                sm_max=max(r["sm_count"] for r in group),
                kept=len(kept),
                total=len(group),
                solo_us=solo,
                compute_us=latency,
                gbps=median(r["gbps"] for r in kept) if kept else None,
                slowdown_pct=100 * (latency / solo - 1) if latency else None,
            )
        )
    return result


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

    worlds = sorted({r["world"] for r in rows})
    ops = [op for op in ("ag", "rs") if any(r["op"] == op for r in rows)]
    fig, axes = plt.subplots(len(worlds), len(ops), figsize=(6.4 * len(ops), 3.15 * len(worlds) + 1.6), squeeze=False)
    title = "NVLink bandwidth by communication warp count" if by_warp else "Compute slowdown during AG and RS"
    fig.suptitle(title, weight="bold", fontsize=15, y=0.985)
    labels = {}
    for i, world in enumerate(worlds):
        for j, op in enumerate(ops):
            ax = axes[i, j]
            direction = "AG · RX requests" if op == "ag" else "RS · TX responses"
            model_ctas = MODEL[world][int(op == "rs")]
            ax.set_title(f"{world} GPUs   /   {direction}", loc="left", fontsize=11)
            ax.axhline(0, color="#8194a3", lw=0.8)
            ax.set_axisbelow(True)
            ax.grid(color="#e2e8ed", lw=0.7)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_xlabel("Active ranks · warps per GPU" if by_warp else "Rank 0 NVLink (GB/s)")
            ax.set_ylabel("Rank 0 NVLink (GB/s)" if by_warp else "Vs. solo (%)")
            subset = [r for r in rows if r["world"] == world and r["op"] == op and r["kept"]]
            if any(r["model"] for r in subset):
                ax.set_title(f"Model  {model_ctas} × 16", loc="right", fontsize=9, color="#455969")
            if not by_warp and any(r["slowdown_pct"] > 50 for r in subset):
                # RMSNorm can be hundreds of percent slower while GEMM changes by single digits.
                ax.set_yscale("symlog", linthresh=10, linscale=0.8)
                ax.set_ylabel("Vs. solo (%) · symlog")
            for variant, (name, color, marker) in _STYLES.items():
                points = [r for r in subset if r["variant"] == variant]
                if not points:
                    continue
                labels[variant] = Line2D([], [], color=color, marker=marker, lw=1.3, label=name)
                x, y = ("total_warps", "gbps") if by_warp else ("gbps", "slowdown_pct")
                for cta in sorted({r["ctas"] for r in points}):
                    series = sorted((r for r in points if r["ctas"] == cta), key=lambda r: r["warps"])
                    ax.plot(
                        [r[x] for r in series],
                        [r[y] for r in series],
                        color=color,
                        marker=marker,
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
    if any(r["model"] for r in rows):
        labels["anchor"] = Line2D([], [], marker="o", mfc="none", color="#344757", ls="", ms=9, label="Model layout")
    fig.legend(
        handles=list(labels.values()),
        loc="lower center",
        ncol=3 if len(ops) > 1 else 2,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.026),
    )
    fig.text(
        0.5,
        0.01,
        "Rank 0 medians  ·  lines follow warp count at fixed CTA count  ·  c = CTAs per active GPU",
        ha="center",
        fontsize=8,
        color="#455969",
    )
    height = fig.get_figheight()
    fig.tight_layout(rect=(0, (0.84 if len(ops) > 1 else 1.03) / height, 1, 1 - 0.42 / height))
    stem = "warps-bandwidth" if by_warp else "bandwidth-slowdown"
    for fmt in ("png", "svg"):
        fig.savefig(out / f"{stem}.{fmt}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def sweep_controls(cfg: dict) -> dict:
    """Return the settings that must match between variants in one batch."""
    return {k: cfg[k] for k in ("nccl_sha256", "full_bytes", "metric_hz", "points", "kernels", "groups", "warmup")}


def analyse_reports(paths: list[Path], *, out: Path, nsys_bin: str | None, render: bool) -> None:
    """Analyse an explicit report set, optionally skipping figures on a collection host."""
    candidates = (
        ROOT / "NsightSystems-2026.6.1/bin/nsys",
        Path("/Applications/NVIDIA Nsight Systems.app/Contents/MacOS/nsys"),
    )
    nsys = nsys_bin or next((str(p) for p in candidates if p.is_file()), "nsys")
    kernels, summary, seen = [], [], set()
    controls = {}
    for path in paths:
        cfgs = _metadata(path.parent)
        cfg = cfgs[0]
        case = cfg["world"], cfg["variant"]
        control = sweep_controls(cfg)
        if controls.setdefault(cfg["world"], control) != control:
            raise ValueError(f"Cannot overlay unmatched sweeps at {case}")
        if case in seen:
            raise ValueError(f"Select only one batch per GPU count and operator: {case}")
        seen.add(case)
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
                rows = _rows(db, cfgs)
            kernels.extend(rows)
            summary.extend(_summarize(rows))
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "kernels.csv", kernels)
    _write(out / "summary.csv", summary)
    if render:
        for mode in (False, True):
            _plot(summary, out, by_warp=mode)
    missing = [r for r in summary if not r["kept"]]
    shared = [r for r in summary if not r["passive"] and r["sm_min"] < r["ctas"]]
    if shared:
        logging.warning("%d points have fewer distinct SM IDs than CTAs. See sm_min and sm_max", len(shared))
    logging.info("Kept %d/%d kernels", sum(r["kept"] for r in summary), len(kernels))
    if missing:
        raise ValueError(f"{len(missing)} points have no valid samples. Inspect kernels.csv")


def main() -> None:
    """Accept one or more batch directories, node 0 reports or SQLite exports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--nsys-bin", default=os.getenv("NSYS_BIN"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    paths = [p for src in args.sources for p in (sorted(src.rglob("*.nsys-rep")) if src.is_dir() else [src])]
    if not paths:
        parser.error("No .nsys-rep files found")
    try:
        analyse_reports(paths, out=args.out, nsys_bin=args.nsys_bin, render=True)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    logging.info("Results in %s", args.out)


if __name__ == "__main__":
    main()
