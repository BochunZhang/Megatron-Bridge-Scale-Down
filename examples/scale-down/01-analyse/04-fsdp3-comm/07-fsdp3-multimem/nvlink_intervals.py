# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export GPU-wide directional NVLink samples from the NVLink-only Nsight set."""

import csv
import math
import sqlite3
import statistics
import sys
from collections import defaultdict
from contextlib import closing
from itertools import groupby
from pathlib import Path


COLUMNS = {
    f"NVLink {direction} {packet} {kind} Data [Bytes]": direction
    for direction in ("RX", "TX")
    for packet in ("Requests", "Responses")
    for kind in ("User", "Protocol")
}
PERIOD_NS = 50_000


def export(db: sqlite3.Connection, output: Path, *, gpus: int, peak_gb_s: float) -> None:
    """Sum the four byte counters per direction using each actual sample interval."""
    if not math.isfinite(peak_gb_s) or peak_gb_s <= 0:
        raise ValueError("Expected a positive peak in GB/s per direction")
    definitions = defaultdict(dict)
    for group, metric, name in db.execute("SELECT DISTINCT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS"):
        if name in COLUMNS:
            counters = definitions[group]
            if name in counters.values() or metric in counters:
                raise ValueError(f"Duplicate NVLink metric {group} {name}")
            counters[metric] = name
    if len({group & 255 for group in definitions}) != gpus or len(definitions) != gpus:
        raise ValueError(f"Expected NVLink samples from {gpus} GPUs, found {len(definitions)}")
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "gpu",
                "start_ns",
                "end_ns",
                "duration_ns",
                "status",
                "peak_gb_s",
                "rx_bytes",
                "rx_gb_s",
                "rx_pct",
                "tx_bytes",
                "tx_gb_s",
                "tx_pct",
            ]
        )
        for group, names in sorted(definitions.items()):
            if set(names.values()) != COLUMNS.keys():
                raise ValueError(f"Missing a directional NVLink counter for type {group}")
            gpu = group & 255
            previous = None
            intervals = []
            valid = 0
            samples = db.execute(
                "SELECT timestamp,metricId,value FROM GPU_METRICS WHERE typeId=? "
                "AND metricId IN (?,?,?,?,?,?,?,?) ORDER BY timestamp",
                (group, *names),
            )
            for end, rows in groupby(samples, key=lambda row: row[0]):
                # Bytes at t cover the interval ending at t. First sample has no left edge.
                values = [(metric, value) for _, metric, value in rows]
                if previous is None:
                    previous = end
                    continue
                elapsed = end - previous
                intervals.append(elapsed)
                status = "ok"
                if elapsed > 1.5 * PERIOD_NS:
                    status = "gap"
                elif (
                    len(values) != len(names)
                    or set(dict(values)) != set(names)
                    or any(v is None or not math.isfinite(v) or v < 0 for _, v in values)
                ):
                    status = "invalid"
                row = [gpu, previous, end, elapsed, status, peak_gb_s]
                if status == "ok":
                    valid += 1
                    for direction in ("RX", "TX"):
                        total = math.fsum(v for k, v in values if COLUMNS[names[k]] == direction)
                        rate = total / elapsed
                        row.extend([total, rate, 100 * rate / peak_gb_s])
                else:
                    row.extend([""] * 6)
                writer.writerow(row)
                previous = end
            if not valid or not 0.9 * PERIOD_NS <= statistics.median(intervals) <= 1.1 * PERIOD_NS:
                raise ValueError(f"GPU {gpu} has no usable 20 kHz series")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        export(connection, path.with_name("nvlink-intervals.csv"), gpus=int(sys.argv[2]), peak_gb_s=float(sys.argv[3]))
