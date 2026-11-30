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


def _check_weight_cast(db, mode):
    markers = {
        "offline": "fsdp.cpu_optimizer.publish bucket=*",
        "online": "fsdp.weight.online_cast bucket=*",
    }
    sql = """
        SELECT DISTINCT n.globalTid >> 24
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
        WHERE COALESCE(n.text, s.value) GLOB ? AND n.end > n.start
    """
    copy_processes = {
        pid >> 24
        for pid, _, _, label, *_ in _read(db, "CUPTI_ACTIVITY_KIND_MEMCPY", "event.bytes")
        if label.startswith(("fsdp.weight.h2d ", "fsdp.weight.prefetch_h2d "))
    }
    expected = set(db.execute(sql, (markers[mode],)))
    opposite = "offline" if mode == "online" else "online"
    if not copy_processes or not {(pid,) for pid in copy_processes} <= expected:
        raise ValueError(f"missing weight H2D or {mode} cast NVTX ranges on a training process")
    if db.execute(sql, (markers[opposite],)).fetchone():
        raise ValueError(f"found an unexpected {opposite} cast NVTX range")


def _analyze(db, path, chunk_bytes, required=(), *, shared_h2d=False):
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
    if shared_h2d:
        weight_streams = {lane for lane, labels in lanes.items() if "fsdp.weight.prefetch_h2d " in labels}
        activation_streams = {lane for lane, labels in lanes.items() if "activation.reload." in labels}
        if not weight_streams or not weight_streams <= activation_streams:
            raise ValueError("parameter prefetch and activation reload did not share the priority H2D stream")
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
        lane = (pid, device, stream)
        operation = _prefix(label).rstrip(" .")
        if (lane in scheduled_lanes or operation in required) and size > chunk_bytes:
            raise ValueError(f"GPU {device}: {label} issued {size} bytes, limit {chunk_bytes}")
        if operation == "fsdp.cpu_grad.d2h" and operation in required and "activation.offload.dx" not in lanes[lane]:
            raise ValueError(f"GPU {device}: main-gradient D2H did not use the priority dx copy stream")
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
    parser.add_argument("--weight-cast", choices=("offline", "online"))
    parser.add_argument("--shared-h2d", action="store_true", help="check that weight prefetch shares activation H2D")
    args = parser.parse_args()
    output = args.output or args.sqlite.with_suffix(".copy.csv")
    try:
        with closing(sqlite3.connect(f"{args.sqlite.resolve().as_uri()}?mode=ro", uri=True)) as db:
            found = _analyze(db, output, args.chunk_bytes, args.require or (), shared_h2d=args.shared_h2d)
            if args.weight_cast:
                _check_weight_cast(db, args.weight_cast)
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
