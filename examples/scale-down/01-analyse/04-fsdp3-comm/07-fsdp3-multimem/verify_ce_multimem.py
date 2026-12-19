# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Qwen 27B BF16 graph payload sizes, copy channels and RS order per GPU."""

import csv
import html
import json
import logging
import mmap
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path


_LOG = logging.getLogger(__name__)
_TRACK = re.compile(rb'"Path":"[^"]*/CudaDevices/(\d+)/[^"]*/Streams/\d+/Memory/Memcpy/\d+"')
_ELEMENTS = b'"ViewDataElements":'


def _channels(path: Path) -> dict:
    # A full timeline is several GB. Decode only individual memcpy tracks.
    channels = {}
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for track in _TRACK.finditer(data):
            gpu = int(track[1])
            offset = data.find(_ELEMENTS, track.end(), track.end() + 65536)
            if offset < 0:
                raise ValueError(f"Missing memcpy events on GPU {gpu}")
            offset += len(_ELEMENTS)
            end = data.find(b"]", offset)
            # Tooltips may themselves contain brackets.
            while end >= 0:
                try:
                    events = json.loads(data[offset : end + 1])
                    break
                except json.JSONDecodeError:
                    end = data.find(b"]", end + 1)
            else:
                raise ValueError("Truncated memcpy timeline")
            for item in events:
                if item["Text"].endswith(" (destination)"):
                    continue
                tooltip = html.unescape(item["Tooltip"]).replace("\xa0", " ")
                size = re.search(r"memcpy (\d+) bytes", tooltip)
                channel = re.search(r"Channel type: ([^<]+)", tooltip)
                if size:
                    key = (gpu, item["Start"], item["Duration"], int(size[1]))
                    channels[key] = channel[1].strip() if channel else "unknown"
    return channels


def _verify(
    db: sqlite3.Connection,
    channels: dict,
    dp: int,
    granularity: int,
    output: Path,
    proxy_pid: int | None = None,
    direct_control: bool = False,
) -> None:
    # Eight layers, four microbatches. Each layer appears in both forward and backward.
    # Padding of the registered BF16 bucket depends on DP size.
    shard = {4: 160327680, 8: 80424960}[dp]
    parts = [shard]
    if granularity:
        parts = [min(granularity, shard - pos) for pos in range(0, shard, granularity)]
    failures = []
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["gpu", "start_ns", "duration_ns", "bytes", "channel", "pid", "device"])
        for gpu in range(dp):
            kernels = db.execute(
                "SELECT start, end, gridX, value FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id "
                "WHERE deviceId=? AND (value LIKE '%Persistent%' OR value LIKE '%AllGather%') ORDER BY start",
                (gpu,),
            ).fetchall()
            if len(kernels) != 36 or any("AllGather" in name or grid != 16 // dp for _, _, grid, name in kernels):
                failures.append(f"GPU {gpu} unexpected RS grid or AG kernel")
                continue
            # Ignore the separate output gradient buffer copy (2.54 GB), tiny bookkeeping and sync flags.
            # The helper and training rank 1 both use local ordinal 1.
            # Assign the helper by process ID before comparing timestamps against rank 0 RS.
            if proxy_pid is not None and gpu == 0:
                predicate, args = "(globalPid >> 24) & 16777215 = ?", (proxy_pid,)
            else:
                predicate, args = "deviceId=? AND ((globalPid >> 24) & 16777215) != ?", (gpu, proxy_pid or -1)
            copies = db.execute(
                "SELECT start, end, bytes, copyKind, deviceId, (globalPid >> 24) & 16777215 "
                f"FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE {predicate} AND bytes BETWEEN 1048576 AND 1073741824 "
                "ORDER BY start",
                args,
            ).fetchall()
            counts = Counter()
            for start, end, size, kind, device, pid in copies:
                channel = channels.get((device, start, end - start, size), "unknown")
                writer.writerow([gpu, start, end - start, size, channel, pid, device])
                counts[channel, kind] += 1
            _LOG.info("GPU %d payload channels %s", gpu, counts)
            if not counts or any(ch != "Async Memcpy" for ch, _ in counts):
                if not (
                    direct_control
                    and gpu == 0
                    and counts
                    and all(ch in {"Compute", "Async Memcpy"} for ch, _ in counts)
                ):
                    failures.append(f"GPU {gpu} missing hardware CE evidence")
            if sum(size == parts[-1] for _, _, size, *_ in copies) != 64:
                failures.append(f"GPU {gpu} unexpected count of layer copies")
            for mb in range(4):
                for index in range(9 * mb + 1, 9 * mb + 7):
                    rs_end, next_rs = kernels[index][1], kernels[index + 1][0]
                    sizes = [size for start, end, size, *_ in copies if rs_end <= start < end <= next_rs]
                    if sizes != parts:
                        failures.append(f"GPU {gpu} after RS {index} expected {parts}, got {sizes}")
    if failures:
        raise ValueError(failures)
    _LOG.info("Verified %d GPUs, RS followed by multicast with layer parts %s", dp, parts)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    database, timeline, devices, chunk, report = sys.argv[1:]
    directory = Path(report).parent
    control = directory.name.startswith("direct-")
    proxy_pid = None
    if (directory.parent / "proxy.sha256").exists() and not control:
        log = next(directory.glob("*/node0/train.log")).read_text()
        train = re.search(r"CE_TRAIN pid=(\d+) logical=0 uuid=(\S+) proxy=(\d+)", log)
        worker = re.search(r"CE_PROXY pid=(\d+) logical=1 uuid=(\S+)", log)
        if not train or not worker or train[2] != worker[2] or train[3] != worker[1]:
            raise ValueError("Training and proxy PID/UUID records disagree")
        proxy_pid = int(worker[1])
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as connection:
        _verify(connection, _channels(Path(timeline)), int(devices), int(chunk), Path(report), proxy_pid, control)
