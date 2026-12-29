# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GB200 node coordinator and global bandwidth reports for the native NCCL benchmark."""

import json
import logging
import os
import re
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from statistics import median, quantiles

import ranks
import report


LOGGER = logging.getLogger(__name__)


def _interval(row: dict, op: str) -> tuple[float, float] | None:
    a, b = row[f"{op}_begin"], row[f"{op}_end"]
    if row["mode"] in ("ag", "rs") and row["mode"] != op:
        if a or b:
            raise ValueError("Unexpected timing for an inactive collective")
        return None
    if not 0 <= float(a) < float(b) <= float(row["ms"]):
        raise ValueError(f"Bad {op} interval {row}")
    return float(a), float(b)


def _trial(group: list[dict], *, size_mib: int, world: int) -> dict:
    row = group[0]
    rep, mode = int(row["rep"]), row["mode"]
    if sorted(int(x["rank"]) for x in group) != list(range(world)):
        raise ValueError("Missing or duplicate global ranks")
    if len({(x["position"], x["seed"]) for x in group}) != 1:
        raise ValueError("Hosts disagree on inputs or replay order")
    ms = max(float(x["ms"]) for x in group)
    durations = defaultdict(list)
    overlaps = []
    for x in group:
        spans = {op: _interval(x, op) for op in ("ag", "rs")}
        for op, span in spans.items():
            if span:
                durations[op].append(span[1] - span[0])
        a, b = spans["ag"], spans["rs"]
        if a and b:
            if mode.startswith("rs"):
                a, b = b, a
            overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
            if "_then_" in mode and a[1] > b[0]:
                raise ValueError(f"Incorrect serial order {x}")
            if "_parallel_" in mode and overlap <= 0:
                raise ValueError(f"Stream intervals did not overlap {x}")
            overlaps.append(overlap)
    # Bytes / ms / 10^6 gives decimal GB/s. The pair spans both complete tensors.
    unit = (size_mib << 20) / 1e6
    stats = dict(
        rep=rep,
        mode=mode,
        ms=ms,
        effective_GBs=len(durations) * unit / ms,
        min_stream_overlap_ms=min(overlaps, default=0.0),
    )
    for op in ("ag", "rs"):
        active = max(durations[op], default=0.0)
        stats[op + "_ms"] = active or None
        stats[op + "_GBs"] = unit / active if active else None
    return stats


def timing(root: Path, rows: list[dict], *, size_mib: int, world: int, rounds: int) -> None:
    """Aggregate the slowest device interval per replay, then compare matched orders."""
    groups = defaultdict(list)
    for row in rows:
        groups[int(row["rep"]), row["mode"]].append(row)
    if groups.keys() != {(i, m) for i in range(rounds) for m in report.MODES}:
        raise ValueError("Incomplete or unexpected replay matrix")
    trials = {key: _trial(group, size_mib=size_mib, world=world) for key, group in groups.items()}
    report._write(root / "trials.csv", list(trials.values()))
    summary = []
    LOGGER.info("mode                  P50 ms   P95 ms  AG GB/s  RS GB/s  effective GB/s   speedup")
    for mode in report.MODES:
        items = [trials[i, mode] for i in range(rounds)]
        elapsed = [x["ms"] for x in items]
        stats = dict(
            mode=mode,
            gpus=world,
            size_mib=size_mib,
            ctas_per_op=4,
            max_ctas=8 if "_parallel_" in mode else 4,
            p50_ms=median(elapsed),
            p95_ms=quantiles(elapsed, n=20, method="inclusive")[-1] if rounds > 1 else elapsed[0],
        )
        for k in ("ag_ms", "rs_ms", "ag_GBs", "rs_GBs", "effective_GBs", "min_stream_overlap_ms"):
            stats[k] = median(x[k] for x in items) if items[0][k] is not None else None
        ratios = []
        if "_parallel_" in mode:
            base = mode.replace("_parallel_", "_then_")
            ratios = [trials[i, base]["ms"] / elapsed[i] for i in range(rounds)]
        stats["paired_speedup"] = median(ratios) if ratios else None
        stats["wins"] = sum(x > 1 for x in ratios) if ratios else None
        summary.append(stats)
        ag, rs, speed = (
            f"{stats[k]:.3f}" if stats[k] is not None else "-" for k in ("ag_GBs", "rs_GBs", "paired_speedup")
        )
        LOGGER.info(
            "%-19s %8.3f %8.3f %8s %8s %14.2f %9s",
            mode,
            stats["p50_ms"],
            stats["p95_ms"],
            ag,
            rs,
            stats["effective_GBs"],
            speed,
        )
    report._write(root / "summary.csv", summary)


def _profile(root: Path, hosts: list, world: int, rounds: int) -> None:
    if any(h[0] != hosts[0][0] for h in hosts):
        raise ValueError("Different profile schedules")
    kernels = [k for _, ks, _ in hosts for k in ks]
    links = [v for _, _, ls in hosts for v in ls]
    report._write(root / "kernels.csv", kernels)
    report._write(root / "traffic.csv", links)
    summary = []
    for mode in report.MODES:
        k = [x for x in kernels if x["mode"] == mode]
        if len(k) != world * rounds:
            raise ValueError(f"Incomplete profile for {mode}")
        for region in ("whole", "overlap") if "_parallel_" in mode else ("whole",):
            valid = [x for x in links if x["mode"] == mode and x["region"] == region and x["valid"]]
            if not valid:
                raise ValueError(f"No valid NVLink samples for {mode}/{region}")
            stats = dict(
                mode=mode,
                region=region,
                valid=len(valid),
                total=len(k),
                kernel_overlap_ms=median(x["overlap_ns"] for x in k) / 1e6,
            )
            for direction in ("rx", "tx"):
                for kind in ("user", "protocol"):
                    stats[f"{direction}_{kind}_GBs"] = median(
                        x[f"{direction}_requests_{kind}"] + x[f"{direction}_responses_{kind}"] for x in valid
                    )
            summary.append(stats)
            LOGGER.info(
                "%s %s RX/TX user %.2f / %.2f GB/s, valid %d/%d",
                mode,
                region,
                stats["rx_user_GBs"],
                stats["tx_user_GBs"],
                len(valid),
                len(k),
            )
    report._write(root / "nvlink.csv", summary)


def main(phase: str) -> None:
    """Coordinate node-local workers. Only the host control path uses Gloo."""
    root = Path.cwd()
    settings = {
        k: int(os.environ[f"AGRS_{k}"])
        for k in ("GPUS", "NNODES", "SIZE_MIB", "ROUNDS", "PROFILE_ROUNDS", "WARMUP", "VERSION", "PROFILE")
    }
    world, nodes, node = settings["GPUS"], settings["NNODES"], int(os.environ["NODE_RANK"])
    local = world // nodes
    group = range(node * local, (node + 1) * local)
    dist = None
    broadcast = barrier = None
    if nodes > 1:
        import torch
        import torch.distributed as dist

        dist.init_process_group("gloo", rank=node, world_size=nodes, timeout=timedelta(seconds=300))
        configs = [None] * nodes
        dist.all_gather_object(configs, (settings, phase, os.environ["AGRS_BUILD_KEY"]))
        if any(c != configs[0] for c in configs):
            raise ValueError("Inconsistent configuration or source files across nodes")

        def broadcast(data: bytes) -> bytes:
            values = torch.tensor(list(data), dtype=torch.uint8)
            dist.broadcast(values, src=0)
            return bytes(values.tolist())

        barrier = dist.barrier
    try:
        run = "time" if phase == "time" else "profile"
        count = settings["ROUNDS"] if run == "time" else settings["PROFILE_ROUNDS"]
        if phase != "post":
            with (root / f"{run}.log").open("x") as stream:
                ranks.main(
                    root / "native",
                    run,
                    local_ranks=group,
                    broadcast=broadcast,
                    barrier=barrier,
                    log_fd=stream.fileno(),
                )
        schedule, rows = report.read_events(root, run, count, ranks=group, warmup=settings["WARMUP"])
        log = (root / f"{run}.log").read_text()
        devices = re.findall(r"^DEVICE (\d+) \d+ ([0-9a-f]{32}) nccl=(\d+) driver=\d+$", log, re.M)
        if sorted(int(rank) for rank, _, version in devices if int(version) == settings["VERSION"]) != list(group):
            raise ValueError("Incomplete device list or NCCL version mismatch")
        if phase == "post":
            payload = (schedule, *report.profile_windows(root, schedule, ranks=group, version=settings["VERSION"]))
        else:
            payload = rows if phase == "time" else schedule
        hosts = [([u for _, u, _ in devices], payload)]
        if dist is not None:
            gathered = [None] * nodes if node == 0 else None
            dist.gather_object(hosts[0], gathered, dst=0)
            hosts = gathered
        if node == 0:
            if len({u for uuids, _ in hosts for u in uuids}) != world:
                raise ValueError("Duplicate GPUs across ranks")
            results = [part for _, part in hosts]
            if phase == "time":
                (root / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
                events = [row for part in results for row in part]
                report._write(root / "events.csv", events)
                timing(root, events, size_mib=settings["SIZE_MIB"], world=world, rounds=count)
            elif phase == "post":
                _profile(root, results, world, count)
            elif any(s != results[0] for s in results):
                raise ValueError("Inconsistent profile schedules")
        if dist is not None:
            dist.barrier()
    finally:
        if dist is not None:
            dist.destroy_process_group()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(sys.argv[1])
