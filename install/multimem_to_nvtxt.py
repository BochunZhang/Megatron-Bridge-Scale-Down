# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Convert the per-rank device task CSV files to Nsight Systems 2026.6 NVTXT ranges."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sqlite3
from collections import defaultdict, deque
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path


KERNEL = "ncclSymkDevKernel_Persistent_Multimem_Kernel"
AG = "ncclSymkRun_AllGather_STMC"
COLORS = {"ncclSymkRun_ReduceScatter_LDMC": "0xFF187CB0", AG: "0xFF11805C"}
AG_STYLES = {
    "9": ("BF16", "0xFFE58C16"),
    "10": ("FP8 E4M3", COLORS[AG]),
    "11": ("FP8 E5M2", COLORS[AG]),
}


ClockPoints = list[tuple[int, int, float | None]]


def clock_paths(db: sqlite3.Connection) -> dict[str, list[ClockPoints]]:
    """Find a measured conversion chain from each GPU clock to session nanoseconds."""
    domains = dict(db.execute("SELECT lower(timeDomainUuid), clockName FROM TIME_DOMAIN"))
    edges: dict[str, dict[str, ClockPoints]] = defaultdict(lambda: defaultdict(list))
    for src, dst, x, y, rate in db.execute(
        "SELECT lower(sourceTimeDomainUuid), lower(targetTimeDomainUuid), sourceTimestamp, "
        "targetTimestamp, rateRatio FROM TIME_SYNCHRONIZATION ORDER BY sourceTimestamp"
    ):
        edges[src][dst].append((x, y, rate))

    paths: dict[str, list[ClockPoints]] = {}
    for gpu, name in domains.items():
        if name != "HwPtimer":
            continue
        queue: deque[tuple[str, list[ClockPoints]]] = deque([(gpu, [])])
        seen = {gpu}
        while queue:
            node, path = queue.popleft()
            if domains[node] == "SessionNs":
                paths[gpu] = path
                break
            for target, points in edges.get(node, {}).items():
                if target not in seen:
                    seen.add(target)
                    queue.append((target, [*path, points]))
    return paths


def session_time(timestamp: int, path: list[ClockPoints]) -> int:
    """Use exact integer anchors. Avoid rounding absolute GPU nanoseconds to doubles."""
    value = Fraction(timestamp)
    for points in path:
        if len(points) == 1 and points[0][2] is not None:
            x, y, rate = points[0]
            value = y + (value - x) * Fraction(str(rate))
            continue
        for (x0, y0, _), (x1, y1, _) in zip(points, points[1:]):
            if x0 <= value <= x1 and x1 > x0 and y1 > y0:
                value = y0 + (value - x0) * Fraction(y1 - y0, x1 - x0)
                break
        else:
            raise ValueError("Timestamp outside measured clock calibration interval")
    return round(value)


def _task_style(row: dict[str, str], training_dtype: str | None) -> tuple[str, str]:
    """Distinguish parameter precision from the NCCL byte transport type."""
    name = row["name"]
    if name != AG or not training_dtype:
        return name, COLORS[name]
    dtype = row["dtype"]
    # FSDP stores float8 weights in uint8 buckets. Other recipes can use
    # byte storage for different formats, so never infer FP8 from width alone.
    if dtype == "1" and training_dtype == "fp8-linear-fp8-dpa" and row.get("label", "").startswith("FSDP AG "):
        precision, color = "FP8", COLORS[AG]
    elif dtype in AG_STYLES:
        precision, color = AG_STYLES[dtype]
    else:
        return name, COLORS[name]
    return f"{precision} AllGather / {name}", color


def convert(db: sqlite3.Connection, rows: Iterable[dict[str, str]], *, training_dtype: str | None = None) -> str:
    """Validate every task against its physical GPU and enclosing CUPTI kernel."""
    paths = clock_paths(db)
    kernels: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for gpu, start, end, count in db.execute(
        "SELECT lower(g.uuid), k.start, k.end, k.gridX FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN TARGET_INFO_GPU g ON g.id=k.deviceId JOIN StringIds n ON n.id=k.demangledName "
        "WHERE n.value=? ORDER BY k.start",
        (KERNEL,),
    ):
        kernels[gpu].append((start, end, count))
    if not kernels:
        raise ValueError("No persistent multimem kernel in this report")
    launches: dict[str, dict[int, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    ranks: dict[int, str] = {}
    for row in rows:
        gpu = row["gpu_uuid"].lower().removeprefix("gpu-")
        rank = int(row["rank"])
        if rank < 0 or ranks.setdefault(rank, gpu) != gpu:
            raise ValueError("Inconsistent rank / GPU mapping")
        launches[gpu][int(row["launch_id"])].append(row)
    if set(launches) != set(kernels) or len(ranks) != len(kernels):
        raise ValueError("Expected traces for exactly the GPUs in this capture")

    events = [
        "TimeBase = Relative",
        "ProcessId = 100",
        'SetFileDisplayName, "Persistent multimem tasks"',
        "@RangeStartEnd, Start, End, ThreadId, Color, Message",
    ]
    named: set[int] = set()
    for rank, gpu in sorted(ranks.items()):
        if gpu not in paths or set(launches[gpu]) != set(range(len(kernels[gpu]))):
            raise ValueError(f"Missing calibrated clock or launch on rank {rank}")
        for launch, (begin, end, count) in enumerate(kernels[gpu]):
            if count not in (1, 2, 4, 6, 8):
                raise ValueError(f"Unexpected grid size {count}")
            tasks: dict[int, dict[int, dict[str, str]]] = defaultdict(dict)
            for row in launches[gpu][launch]:
                ticket, cta = int(row["ticket"]), int(row["cta"])
                if cta in tasks[ticket]:
                    raise ValueError("Duplicate task/CTA")
                tasks[ticket][cta] = row
            if set(tasks) != set(range(1, len(tasks) + 1)):
                raise ValueError("Non-contiguous completion tickets")
            # Split grids have one contiguous RS prefix and one AG suffix.
            # Both start at the grid boundary, preserving order within each half.
            width = len(tasks[1])
            split = width * 2 == count
            if width not in (1, 2, 4, 6, 8) or (not split and width != count):
                raise ValueError("Missing CTA timestamps")
            previous = [begin, begin]
            saw_gather = False
            sms: dict[int, int] = {}
            for ticket, lanes in sorted(tasks.items()):
                is_ag = next(iter(lanes.values()))["name"] == AG
                if split and ((not is_ag and saw_gather) or (is_ag and ticket == 1)):
                    raise ValueError("Missing CTA timestamps or invalid split order")
                saw_gather |= is_ag
                cohort = int(split and is_ag)
                first = cohort * width
                if set(lanes) != set(range(first, first + width)):
                    raise ValueError("Missing CTA timestamps")
                if len({(r["name"], r["dtype"], r["op"], r.get("label")) for r in lanes.values()}) != 1:
                    raise ValueError("CTAs disagree on task")
                latest = previous[cohort]
                for cta, row in sorted(lanes.items()):
                    name, sm = row["name"], int(row["sm"])
                    if name not in COLORS or sm < 0 or sms.setdefault(cta, sm) != sm:
                        raise ValueError("Unknown task or CTA moved between SMs")
                    left, right = (session_time(int(row[key]), paths[gpu]) for key in ("start", "end"))
                    if not previous[cohort] <= left < right <= end:
                        raise ValueError(
                            f"Invalid time bounds on rank {rank}, grid {launch}, task {ticket}, CTA {cta}"
                        )
                    latest = max(latest, right)
                    tid = 1000 + rank * 8 + cta
                    if tid not in named:
                        events.append(f'NameOsThread, 100, {tid}, "rank {rank} / CTA {cta}"')
                        named.add(tid)
                    message, color = _task_style(row, training_dtype)
                    events.append(f'RangeStartEnd, {left}, {right}, {tid}, {color}, "{message}"')
                previous[cohort] = latest
            # CTA identities remain distinct even when the GPU co-schedules them on an SM.
            if split and not saw_gather:
                raise ValueError("Missing gather timestamps in split grid")
    return "\n".join(events) + "\n"


def main() -> None:
    """Write NVTXT for ImportNvtxt from a single Nsight Systems capture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--launch-json", type=Path, help="Matching FSDP launch.json for precision-specific AG labels")
    args = parser.parse_args()
    rows = []
    for path in args.traces:
        with path.open(newline="") as trace:
            rows.extend(csv.DictReader(trace))
    training_dtype = json.loads(args.launch_json.read_text())["dtype"] if args.launch_json else None
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        contents = convert(db, rows, training_dtype=training_dtype)
    with args.output.open("x") as output:
        output.write(contents)
    logging.info("Exported %d per-CTA task intervals", len(rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
