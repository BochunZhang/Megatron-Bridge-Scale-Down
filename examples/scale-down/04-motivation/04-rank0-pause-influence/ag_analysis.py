# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare rank 0 AG requests against the common pause on each GPU traced on node0."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sqlite3
import subprocess
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import analyse as trace


_LOG = logging.getLogger(__name__)


def _save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})


def _node_ranks(db, cfg):
    # Global rank, CUDA ordinal and the GPU counter ID are three different identifiers.
    uuids = {uid.lower().removeprefix("gpu-") for (uid,) in db.execute("SELECT uuid FROM TARGET_INFO_GPU")}
    ranks = [r["rank"] for r in cfg["ranks"] if r["uuid"].lower() in uuids]
    launches = db.execute(trace._LAUNCHES, ("rank0_comm/*", "rank0_ag/*"))
    traced = {int(label.split("/")[1]) for label, _, _ in launches}
    if set(ranks) != traced:
        raise ValueError(f"GPU UUIDs match ranks {ranks}, but NVTX launches cover {sorted(traced)}")
    if len(ranks) < 2 or ranks[0] != 0:
        raise ValueError("Expected rank 0 and at least one peer GPU on node0")
    devices = [trace._device(db, cfg, rank) for rank in ranks]
    if any(len(set(ids)) != len(ranks) for ids in zip(*devices)):
        raise ValueError("Duplicate CUDA or GPU metrics device IDs on node0")
    return ranks


def _inspect(db, cfg, rank):
    device, gpu = trace._device(db, cfg, rank)
    intervals = trace._rank_intervals(db, cfg, rank, gpu, ("rx_requests_gbps", "tx_requests_gbps"))
    for (mode, pause, repeat), ops, bg in trace._replays(db, cfg, device, rank=rank):
        if mode not in ("ag", "solo", "placeholder"):
            continue
        fields = trace._case_fields(cfg, mode, pause)
        key = dict(
            variant=cfg.get("variant", "gemm"),
            mode=mode,
            requested_pause=pause,
            rank0_pause=fields["rank0_pause"],
            rank=rank,
            local_pause=fields["rank0_pause" if rank == 0 else "other_pause"],
            repeat=repeat,
        )
        plan = rx = tx = volume_ok = None
        if mode == "ag":
            plan = (bg["end"] - bg["start"]) / 1000
            tx, rx, volume_ok = trace._ag_volume(intervals, bg, cfg, rank, (mode, pause, repeat))
        kernels = []
        for i, op in enumerate(ops, 1):
            samples, decision, rates = trace._kernel_metrics(intervals, mode, bg, op)
            if decision == "uncovered":
                raise ValueError(f"Background does not cover {key} kernel {i}")
            kernels.append(
                dict(
                    **key,
                    index=i,
                    start_ns=op["start"],
                    end_ns=op["end"],
                    kernel_us=(op["end"] - op["start"]) / 1000,
                    samples=samples,
                    kept=decision == "kept",
                    rx_gbps=rates["rx_requests_gbps"],
                    tx_gbps=rates["tx_requests_gbps"],
                )
            )
        durations = [k["kernel_us"] for k in kernels]
        active_times = [k["kernel_us"] for k in kernels if k["kept"]]
        replay = dict(
            **key,
            first_ns=ops[0]["start"],
            last_ns=ops[-1]["end"],
            mean_us=mean(durations),
            median_us=median(durations),
            kept=len(active_times),
            kept_median_us=median(active_times) if active_times else None,
            kept_mean_us=mean(active_times) if active_times else None,
            sum_us=sum(durations),
            first5_us=mean(durations[:5]),
            last5_us=mean(durations[-5:]),
            ag_plan_us=plan,
            ag_rx_bytes=rx,
            ag_tx_bytes=tx,
            ag_volume_ok=volume_ok,
        )
        yield replay, kernels


def _summarize(key, kernels, groups):
    variant, mode, pause, rank = key
    times = [k["kernel_us"] for k in kernels]
    kept = [k for k in kernels if k["kept"]]
    if not kept:
        raise ValueError(f"No usable kernels for {key}")
    means = [g["mean_us"] for g in groups]
    if mode == "ag":
        duration = median(g["ag_plan_us"] for g in groups)
        valid = all(g["ag_volume_ok"] for g in groups)
    else:
        duration = valid = None
    return dict(
        variant=variant,
        mode=mode,
        requested_pause=pause,
        rank0_pause=groups[0]["rank0_pause"],
        rank=rank,
        local_pause=groups[0]["local_pause"],
        count=len(times),
        mean_us=mean(times),
        median_us=median(times),
        replay_mean_min_us=min(means),
        replay_mean_max_us=max(means),
        first5_us=mean(g["first5_us"] for g in groups),
        last5_us=mean(g["last5_us"] for g in groups),
        kept=len(kept),
        kept_mean_us=mean(k["kernel_us"] for k in kept),
        kept_median_us=median(k["kernel_us"] for k in kept),
        ag_plan_us=duration,
        ag_volume_ok=valid,
        kept_rx_gbps=median(k["rx_gbps"] for k in kept) if valid else None,
        kept_tx_gbps=median(k["tx_gbps"] for k in kept) if valid else None,
    )


def _change(value, baseline):
    return 100 * (value / baseline - 1)


def _tables(out, meta, replays, kernels):
    stats = {k: _summarize(k, rows, replays[k]) for k, rows in kernels.items()}
    wide = []
    for (variant, mode, pause, rank), row in stats.items():
        row.update(
            mean_delta_us=None,
            mean_delta_pct=None,
            median_delta_pct=None,
            kept_median_delta_pct=None,
            ag_plan_delta_pct=None,
        )
        if mode != "ag":
            continue
        base = stats[variant, mode, 0, rank]
        row["mean_delta_us"] = row["mean_us"] - base["mean_us"]
        for metric in ("mean", "median", "kept_median", "ag_plan"):
            row[metric + "_delta_pct"] = _change(row[metric + "_us"], base[metric + "_us"])
    for variant in sorted(meta["reports"]):
        for pause in meta["pauses"]:
            by_rank = {r: stats[variant, "ag", pause, r] for r in meta["ranks"]}
            row = dict(
                variant=variant,
                requested_pause=pause,
                rank0_pause=by_rank[0]["rank0_pause"],
                other_pause=meta["base_pause"],
            )
            for metric in ("mean", "median", "kept_median"):
                field = metric + "_us"
                for r, item in by_rank.items():
                    row[f"r{r}_{field}"] = item[field]
                    row[f"r{r}_{metric}_delta_pct"] = item[metric + "_delta_pct"]
                # Compare means of per-rank times, not a pool biased by different kept counts.
                peers = mean(by_rank[r][field] for r in by_rank if r)
                base = mean(stats[variant, "ag", 0, r][field] for r in by_rank if r)
                row["peers_" + field] = peers
                row["peers_" + metric + "_delta_pct"] = _change(peers, base)
            row.update(r0_ag_plan_us=by_rank[0]["ag_plan_us"], r0_ag_plan_delta_pct=by_rank[0]["ag_plan_delta_pct"])
            wide.append(row)
    _save(out / "ag-sweep.csv", wide)
    _save(out / "rank-summary.csv", [stats[k] for k in sorted(stats)])
    _save(out / "replays.csv", [r for k in sorted(replays) for r in replays[k]])
    _save(out / "kernels.csv", [r for k in sorted(kernels) for r in kernels[k]])
    if "rmsnorm" in meta["reports"]:
        _positions(out, meta["compare_pause"])


def _positions(out, compare_pause):
    """Keep the same kernel positions across ranks, including low-traffic observations."""
    samples = defaultdict(list)
    with (out / "kernels.csv").open() as stream:
        for row in csv.DictReader(stream):
            pause = int(row["requested_pause"])
            if (
                row["variant"] == "rmsnorm"
                and row["mode"] == "ag"
                and row["rank"] != "0"
                and pause in (0, compare_pause)
            ):
                samples[pause, int(row["index"])].append(row)
    data = []
    for (pause, index), group in sorted(samples.items()):
        data.append(
            dict(
                requested_pause=pause,
                rank0_pause=int(group[0]["rank0_pause"]),
                index=index,
                count=len(group),
                kept=sum(r["kept"] == "True" for r in group),
                kernel_us=mean(float(r["kernel_us"]) for r in group),
                rx_gbps=mean(float(r["rx_gbps"]) for r in group) if all(r["rx_gbps"] for r in group) else None,
            )
        )
    with (out / "q-positions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def _batch(cfg, ranks, compare_pause):
    pauses = sorted(p for mode, p in cfg["cases"] if mode == "ag")
    if len(pauses) < 2:
        raise ValueError("Expected a base reference and at least one nonzero AG request")
    if compare_pause is None:
        compare_pause = 4096 if 4096 in pauses and cfg.get("base_pause", 0) < 4096 else pauses[-1]
    if compare_pause not in pauses[1:]:
        raise ValueError(f"Choose --compare-pause from {pauses[1:]}")
    return dict(
        platform=cfg.get("platform", "gb200"),
        world=cfg["world"],
        ranks=ranks,
        pauses=pauses,
        base_pause=cfg.get("base_pause", 0),
        compare_pause=compare_pause,
        ag_ctas=cfg["ag_ctas"],
        full_bytes=cfg["full_bytes"],
        groups=cfg["groups"],
        kernels=cfg["kernels"],
        metric_hz=cfg["metric_hz"],
        nccl_sha256=cfg.get("nccl_sha256"),
    )


def _analyse(reports, out, *, nsys_bin, compare_pause):
    replays, kernels = defaultdict(list), defaultdict(list)
    batch = None
    sources = {}
    for report in reports:
        cfg = json.loads((report.parent / "run.json").read_text())
        trace._validate(cfg)
        variant = cfg.get("variant", "gemm")
        if variant in sources:
            raise ValueError(f"Duplicate {variant} run. Select one run per operator.")
        _LOG.info("Analysing %s", report.name)
        with (
            trace._database(report, nsys_bin) as database,
            closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db,
        ):
            db.row_factory = sqlite3.Row
            ranks = _node_ranks(db, cfg)
            current = _batch(cfg, ranks, compare_pause)
            if batch is not None and batch != current:
                changed = [k for k in current if current[k] != batch[k]]
                raise ValueError(f"Incompatible {variant} run: {changed}")
            batch = current
            sources[variant] = dict(
                report=report.name, run=report.parent.parent.name, uuids={r: cfg["ranks"][r]["uuid"] for r in ranks}
            )
            for rank in ranks:
                for replay, rows in _inspect(db, cfg, rank):
                    key = (variant, replay["mode"], replay["requested_pause"], rank)
                    replays[key].append(replay)
                    kernels[key].extend(rows)
    if not batch:
        raise ValueError("No AG reports found")
    meta = dict(**batch, reports=sources)
    _tables(out, meta, replays, kernels)
    (out / "ag-report.json").write_text(json.dumps(meta, indent=2) + "\n")


def main() -> None:
    """Read a simplify ZIP, extracted suite, report or SQLite file and write the local-rank AG comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Simplify ZIP, directory, .nsys-rep or .sqlite")
    parser.add_argument("-o", "--output", type=Path, help="Output directory for this batch")
    parser.add_argument(
        "--compare-pause", type=int, help="Highlight an AG pause request and compare against the common base"
    )
    parser.add_argument("--nsys-bin", default=os.getenv("NSYS_BIN"))
    parser.add_argument("--plot", action="store_true", help="Also render PNG and SVG with Matplotlib")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    source = args.source.resolve()
    out = args.output or (
        source / "ag-analysis" if source.is_dir() else source.with_name(source.stem + "-ag-analysis")
    )
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as temp, TemporaryDirectory(dir=out.parent) as staging:
            reports = trace._reports(source.resolve(strict=True), extract_to=Path(temp) / "suite")
            stage = Path(staging)
            _analyse(reports, stage, nsys_bin=args.nsys_bin, compare_pause=args.compare_pause)
            if args.plot:
                from plot_ag import plot

                plot(stage)
            if (out / "ag-report.json").is_file():
                stale = [
                    path.name
                    for path in out.iterdir()
                    if path.name.startswith(("ag-by-rank", "ag-trends", "q-positions"))
                    and path.suffix in (".png", ".svg", ".csv")
                    and not (stage / path.name).exists()
                ]
                if stale:
                    raise ValueError(f"Use --plot or a fresh output directory to avoid stale results: {stale}")
            out.mkdir(exist_ok=True)
            for file in stage.iterdir():
                file.replace(out / file.name)
        _LOG.info("Wrote AG comparison to %s", out)
    except (
        BadZipFile,
        ImportError,
        KeyError,
        OSError,
        ValueError,
        sqlite3.Error,
        subprocess.CalledProcessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
