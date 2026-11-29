# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check priority-copy NVTX ranges against CUDA activity in an Nsight SQLite export."""

import argparse
import csv
import logging
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path


_LOG = logging.getLogger(__name__)
_COPY_PREFIXES = (
    "activation.offload.dx",
    "activation.reload.dy",
    "activation.offload.",
    "activation.reload.",
    "fsdp.weight.h2d ",
    "fsdp.weight.prefetch_h2d ",
    "fsdp.cpu_grad.d2h ",
)
_SQL = """
WITH labelled_api AS (
    SELECT DISTINCT r.correlationId, r.globalTid >> 24 AS process,
                    COALESCE(n.text, s.value) AS label
    FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
    JOIN NVTX_EVENTS AS n ON n.globalTid = r.globalTid
        AND n.start <= r.start AND r.end <= n.end
    LEFT JOIN StringIds AS s ON s.id = n.textId
    WHERE %s
)
SELECT event.globalPid, event.deviceId, event.streamId, api.label,
       event.start, event.end, %s
FROM labelled_api api
JOIN %s event ON (event.globalPid >> 24) = api.process AND event.correlationId = api.correlationId
"""


def _read(db, table, size_column):
    labels = " OR ".join("COALESCE(n.text, s.value) GLOB ?" for _ in _COPY_PREFIXES)
    return db.execute(_SQL % (labels, size_column, table), tuple(prefix + "*" for prefix in _COPY_PREFIXES))


def _prefix(label):
    return next(prefix for prefix in _COPY_PREFIXES if label.startswith(prefix))


def _analyze(db, path, chunk_bytes):
    totals = defaultdict(lambda: [0, 0, 0, 0])
    lanes = defaultdict(set)
    for pid, device, stream, label, start, end, size in _read(db, "CUPTI_ACTIVITY_KIND_MEMCPY", "event.bytes"):
        prefix = _prefix(label)
        stat = totals[pid, device, prefix]
        stat[0] += 1
        stat[1] += size
        stat[2] = max(stat[2], size)
        stat[3] += end - start
        lanes[pid, device, stream].add(prefix)
    if not totals:
        raise ValueError("no priority copy ranges with correlated memcpy activity")
    unexpected = list(_read(db, "CUPTI_ACTIVITY_KIND_KERNEL", "0"))
    if unexpected:
        raise ValueError(f"found {len(unexpected)} GPU kernels launched inside the copy submission ranges")
    # Activation paths may have a direct fallback for layouts unsuitable for pure DMA.
    # Only enforce chunk limits on dedicated priority copy streams.
    scheduled_lanes = {
        lane
        for lane, prefixes in lanes.items()
        if prefixes
        & {
            "fsdp.weight.prefetch_h2d ",
            "fsdp.weight.h2d ",
            "activation.offload.dx",
            "activation.reload.dy",
        }
    }
    for pid, device, stream, label, _, _, size in _read(db, "CUPTI_ACTIVITY_KIND_MEMCPY", "event.bytes"):
        if (pid, device, stream) in scheduled_lanes and size > chunk_bytes:
            raise ValueError(f"GPU {device}: {label} issued {size} bytes, limit {chunk_bytes}")
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("process", "gpu", "operation", "chunks", "bytes", "max_chunk_bytes", "sum_dma_ns"))
        for key, stat in sorted(totals.items()):
            writer.writerow((*key, *stat))
    return {operation.rstrip(" .") for _, _, operation in totals}


def main():
    """Export a per-process copy summary and fail when required copy paths are absent."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--chunk-bytes", type=int, default=4 * 1024**2)
    parser.add_argument("--require", choices=[prefix.rstrip(" .") for prefix in _COPY_PREFIXES], action="append")
    args = parser.parse_args()
    output = args.output or args.sqlite.with_suffix(".copy.csv")
    try:
        with closing(sqlite3.connect(f"{args.sqlite.resolve().as_uri()}?mode=ro", uri=True)) as db:
            found = _analyze(db, output, args.chunk_bytes)
        missing = set(args.require or ()) - found
        if missing:
            raise ValueError(f"missing required copy paths {sorted(missing)}")
    except (sqlite3.Error, ValueError, OSError) as error:
        _LOG.error("%s", error)
        return 1
    _LOG.info("Copy activity %s", output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
