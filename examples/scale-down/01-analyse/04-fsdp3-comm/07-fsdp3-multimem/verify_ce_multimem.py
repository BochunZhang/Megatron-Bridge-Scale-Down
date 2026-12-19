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


def _verify(db: sqlite3.Connection, channels: dict, dp: int, granularity: int, output: Path) -> None:
    # Eight layers, four microbatches. Each layer appears in both forward and backward.
    shard = 643399680 // dp
    parts = [shard]
    if granularity:
        parts = [min(granularity, shard - pos) for pos in range(0, shard, granularity)]
    failures = []
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["gpu", "start_ns", "duration_ns", "bytes", "channel"])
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
            copies = db.execute(
                "SELECT start, end, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                "WHERE deviceId=? AND bytes BETWEEN 1048576 AND 1073741824 ORDER BY start",
                (gpu,),
            ).fetchall()
            counts = Counter()
            for start, end, size, kind in copies:
                channel = channels.get((gpu, start, end - start, size), "unknown")
                writer.writerow([gpu, start, end - start, size, channel])
                counts[channel, kind] += 1
            _LOG.info("GPU %d payload channels %s", gpu, counts)
            if not counts or set(counts) != {("Async Memcpy", 8)}:
                failures.append(f"GPU {gpu} missing hardware CE evidence or unexpected unicast")
            if sum(size == parts[-1] for _, _, size, _ in copies) < 64:
                failures.append(f"GPU {gpu} missing layer copies")
            for mb in range(4):
                for index in range(9 * mb + 1, 9 * mb + 7):
                    rs_end, next_rs = kernels[index][1], kernels[index + 1][0]
                    sizes = [size for start, end, size, _ in copies if rs_end <= start < end <= next_rs]
                    if sizes != parts:
                        failures.append(f"GPU {gpu} after RS {index} expected {parts}, got {sizes}")
    if failures:
        raise ValueError(failures)
    _LOG.info("Verified all %d GPUs, RS followed by CE multicast with layer parts %s", dp, parts)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    database, timeline, devices, chunk, report = sys.argv[1:]
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as connection:
        _verify(connection, _channels(Path(timeline)), int(devices), int(chunk), Path(report))
