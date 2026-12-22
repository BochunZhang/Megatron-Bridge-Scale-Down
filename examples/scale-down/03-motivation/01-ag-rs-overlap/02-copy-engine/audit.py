# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check device channels and global round ordering, including rank zero's proxy."""

import csv
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "01-analyse/04-fsdp3-comm/07-fsdp3-multimem"))
from nvlink_intervals import export  # noqa: E402
from verify_ce_multimem import _channels  # noqa: E402


def audit(db: sqlite3.Connection, directory: Path, *, devices: int, ctas: int, chunk: int) -> None:
    """Require exactly ten full-size multicast exchanges and ten RS grids on every GPU."""
    log = (directory / "run.log").read_text()
    proxy = re.search(r"CE_PROXY pid=(\d+) logical=1 uuid=(\S+)", log)
    owner = re.search(r"CE_TRAIN pid=\d+ logical=0 uuid=(\S+) proxy=(\d+)", log)
    if not proxy or not owner or proxy.groups() != owner.groups()[::-1]:
        raise ValueError("Proxy UUID/PID mismatch")
    if sorted(map(int, re.findall(r"PASS rank=(\d+)", log))) != list(range(devices)):
        raise ValueError("Missing rank validation")
    channels = _channels(directory / "timeline.json")
    part = (1 << 30) // devices
    size = chunk << 20 if chunk else part
    copies = [[] for _ in range(devices)]
    kernels = [[] for _ in range(devices)]
    for gpu, start, end, grid, name in db.execute(
        "SELECT deviceId,start,end,gridX,value FROM CUPTI_ACTIVITY_KIND_KERNEL "
        "JOIN StringIds ON shortName=id ORDER BY start"
    ):
        if "Persistent_M" not in name or grid != ctas:
            raise ValueError(f"Unexpected SM kernel {name}, grid {grid}")
        kernels[gpu].append((start, end))
    with (directory / "channels.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["rank", "start_ns", "end_ns", "bytes", "channel", "pid"])
        for device, start, end, length, pid in db.execute(
            "SELECT deviceId,start,end,bytes,(globalPid >> 24) & 16777215 "
            "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE bytes>4 ORDER BY start"
        ):
            rank = 0 if pid == int(proxy[1]) else device
            channel = channels.get((device, start, end - start, length))
            writer.writerow([rank, start, end, length, channel, pid])
            if length != size or channel != "Async Memcpy" or (rank == 0 and pid != int(proxy[1])):
                raise ValueError(f"Rank {rank} invalid payload {length} on {channel}")
            copies[rank].append((start, end))
    count = part // size
    if any(len(k) != 10 for k in kernels) or any(len(c) != count * 10 for c in copies):
        raise ValueError(f"Unexpected RS/AG counts {list(map(len, kernels))} {list(map(len, copies))}")
    with (directory / "rounds.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["round", "rank", "ag_start_ns", "ag_end_ns", "rs_start_ns", "rs_end_ns", "overlap_ns"])
        previous = -1
        for i in range(10):
            finish = previous
            for rank in range(devices):
                a = copies[rank][i * count][0]
                b = copies[rank][(i + 1) * count - 1][1]
                r, s = kernels[rank][i]
                overlap = min(b, s) - max(a, r)
                writer.writerow([i + 1, rank, a, b, r, s, overlap])
                if min(a, r) < previous or overlap <= 0:
                    raise ValueError(f"Round {i + 1} rank {rank} out of order or no overlap")
                finish = max(finish, b, s)
            previous = finish


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    n, cta, mib = map(int, sys.argv[2:])
    with closing(sqlite3.connect((folder / "trace.sqlite").as_uri() + "?mode=ro", uri=True)) as conn:
        export(conn, folder / "nvlink-intervals.csv", gpus=n, peak_gb_s=200)
        audit(conn, folder, devices=n, ctas=cta, chunk=mib)
