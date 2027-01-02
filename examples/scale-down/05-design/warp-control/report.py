# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-zero NVLink user bytes over complete kernel-interior sampling intervals."""

import bisect
import csv
import logging
import math
import os
import sqlite3
import sys
from statistics import median


def require(ok: bool, detail: object) -> None:
    """Reject incomplete measurements."""
    if not ok:
        raise ValueError(detail)


def report(path: str, n: int, unified: bool = False, paired: bool = False) -> None:
    """Compare matched NCCL and worker kernels on GPU zero."""
    variants = ("nccl", "quiet", "trace") if unified else ("nccl", "worker")
    if paired:
        variants = ("raw", "loads", "quiet", "trace")
    if not unified:
        with open("timing.csv") as f:
            timing = list(csv.DictReader(f))
    db = sqlite3.connect(path)
    names = {}
    for kind, metric, name in db.execute("SELECT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS"):
        if kind & 255 == 0:
            names[name.removesuffix(" [Bytes]").removesuffix(" Bytes")] = (kind, metric)
    counters = {}
    for direction in ("RX", "TX"):
        for packet in ("Requests", "Responses"):
            key = f"NVLink {direction} {packet} User Data"
            times, values = zip(
                *db.execute(
                    "SELECT timestamp,value FROM GPU_METRICS WHERE typeId=? AND metricId=? ORDER BY timestamp",
                    names[key],
                )
            )
            counters[direction, packet] = times, values
    kernels = db.execute(
        """
        SELECT k.start,k.end,k.gridX,k.blockX,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.demangledName WHERE k.deviceId=0
        AND (s.value LIKE ? OR s.value LIKE ?) ORDER BY k.start
    """,
        ("%pairedControl%", "%syncPair%")
        if paired
        else ("%unified%" if unified else "%warpCollective%", "%ncclSymkDevKernel%"),
    ).fetchall()
    operations = (("ag_rs", "syncPair"),) if paired else (("ag", "AllGather_STMC"), ("rs", "ReduceScatter_LDMC"))
    require(len(kernels) == len(operations) * len(variants) * (n + 1), (len(kernels), kernels[:4]))
    with open("bandwidth.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["op", "variant", "sample", "ctas", "kernel_ns", "rx_GBs", "tx_GBs", "samples"])
        for op, target in operations:
            expected = kernels[0][2]
            if not unified:
                rows = [r for r in timing if r["op"] == op]
                require(len(rows) == n, op)
                for col in ("stop_ns", "exit_ns", "first_issue_ns", "all_issue_ns"):
                    data = sorted(int(r[col]) for r in rows)
                    logging.info("%s %s p50=%s p95=%s", op, col, median(data), data[math.ceil(0.95 * n) - 1])
                expected = int(rows[0]["blocks"])
            for sample in range(-1, n):
                for variant in variants:
                    start, end, blocks, threads, name = kernels.pop(0)
                    if paired:
                        baseline = variant in ("raw", "loads")
                        require(("syncPair" if baseline else "pairedControl") in name, name)
                        require(
                            threads == (512 if baseline else 544)
                            and blocks == int(os.environ.get("MBARRIER_CTAS", "10")),
                            (name, blocks, threads),
                        )
                    else:
                        require(
                            (target if variant == "nccl" else "unified" if unified else "warpCollective") in name, name
                        )
                        require(threads == 512 and blocks == expected, (name, blocks, threads))
                    if sample < 0:
                        logging.info("%s %s CTA=%s", op, name[:120], blocks)
                        continue
                    rates = []
                    for direction in ("RX", "TX"):
                        times, values = counters[direction, "Requests"]
                        other, responses = counters[direction, "Responses"]
                        a, b = bisect.bisect_left(times, start), bisect.bisect_right(times, end) - 1
                        require(b > a and times[a : b + 1] == other[a : b + 1], (start, end, a, b))
                        require(all(0 < times[i] - times[i - 1] <= 15000 for i in range(a + 1, b + 1)), "gap")
                        rates.append(
                            (sum(values[a + 1 : b + 1]) + sum(responses[a + 1 : b + 1])) / (times[b] - times[a])
                        )
                    require(min(rates) > 0, rates)
                    writer.writerow([op, variant, sample, blocks, end - start, *rates, b - a])
    with open("bandwidth.csv") as f:
        results = list(csv.DictReader(f))
    for op, _ in operations:
        for variant in variants:
            rows = [r for r in results if (r["op"], r["variant"]) == (op, variant)]
            rates = [median(float(r[c]) for r in rows) for c in ("rx_GBs", "tx_GBs")]
            logging.info("%s %s RX %.2f TX %.2f GB/s", op, variant, *rates)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    report(sys.argv[1], int(sys.argv[2]), sys.argv[3:] in (["unified"], ["mbarrier"]), sys.argv[3:] == ["mbarrier"])
