# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify CE payload sizes, synchronization writes and hardware channels in Nsys traces."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from itertools import groupby
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "gb200/hbm-conflict"))
from analyse_ce_hbm import _hardware_channels  # noqa: E402
from analyse_hbm_conflict import merge_intervals  # noqa: E402


def _memcpy_tracks(stream):
    # With small CE chunks even a single track can be hundreds of MiB. Skip
    # GenericLines and decode each ViewDataElements entry once, in bounded batches.
    header = re.compile(r'"Path":\s*"([^"]+)"|"ViewDataElements":\s*\[')
    separator = re.compile(r"[\s,]*")
    decoder = json.JSONDecoder()
    buf = path = ""
    in_events = False
    while block := stream.read(1 << 20):
        buf += block
        pos = 0
        while pos < len(buf):
            if not in_events:
                match = header.search(buf, pos)
                if not match:
                    pos = max(pos, len(buf) - 4096)
                    break
                pos = match.end()
                if match[1]:
                    path = match[1]
                elif "/Memory/Memcpy/" in path:
                    in_events = True
                continue
            items = []
            while len(items) < 1024:
                pos = separator.match(buf, pos).end()
                if buf.startswith("]", pos):
                    pos += 1
                    in_events = False
                    break
                try:
                    item, pos = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    break  # A single event straddles a block boundary.
                items.append(item)
            if items:
                yield {"Path": path, "Rows": [{"ViewDataElements": items}]}
            if in_events and len(items) < 1024:
                break
        buf = buf[pos:]
    if in_events:
        raise ValueError("Truncated DumpTimeline memcpy track")


def _ce_channels(report, nsys):
    if not report.is_file():
        raise ValueError(f"CE AG hardware channel verification needs the original {report.name} beside the SQLite")
    directory = Path(shutil.which(nsys) or nsys).resolve().parent
    candidates = [directory / "DumpTimeline", *directory.parent.glob("host-linux-*/DumpTimeline")]
    tool = os.getenv("DUMP_TIMELINE") or next((p for p in candidates if os.access(p, os.X_OK)), None)
    tool = tool or shutil.which("DumpTimeline")
    if not tool:
        raise ValueError(
            "Set DUMP_TIMELINE to verify CE AG hardware channels, or use --report-only and analyse locally"
        )
    cmd = [tool, "--input", str(report), "--full", "--format=n,d", "--show-all", "--correlation=0"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8") as process:
        channels = _hardware_channels({"GenericHierarchyRows": _memcpy_tracks(process.stdout)})
        if process.wait():
            raise ValueError(f"DumpTimeline failed for {report}")
    return channels


def _ce_payloads(db, launches, cfgs, channels):
    payloads = {}
    records = db.execute("""
        SELECT globalPid >> 24 AS pid, correlationId, deviceId, graphId, graphNodeId, streamId,
               start, end, bytes, copyKind, srcDeviceId
        FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE graphId > 0
        ORDER BY globalPid, correlationId, start, end
    """)
    for launch, rows in groupby(records, lambda r: (r["pid"], r["correlationId"])):
        key = launches.get(launch)
        if key is None or key[1] != "ce_ag":
            continue
        cfg = cfgs[key[0]]
        shard = cfg["full_bytes"] // cfg["world"]
        chunk = key[2] or shard
        count = (shard + chunk - 1) // chunk
        copies = list(rows)
        first, last = copies[0], copies[-1]
        # V4 emits one 4-byte ready write and one 4-byte complete write.
        # A payload remainder can itself be 4 bytes. Identify flags by position.
        if len(copies) <= 2:
            raise ValueError(f"Missing or mismatched CE AG payload for replay {key}")
        if (
            len(copies) != count + 2
            or first["bytes"] != 4
            or last["bytes"] != 4
            or len({c["graphNodeId"] for c in copies}) != len(copies)
            or len({(c["deviceId"], c["graphId"], c["streamId"]) for c in copies}) != 1
        ):
            raise ValueError(f"Expected one V4 CE ready/complete pair and {count} payload chunks for replay {key}")
        device = first["deviceId"]
        intervals = []
        for index, copy in enumerate(copies[1:-1]):
            expected = min(chunk, shard - index * chunk)
            if (
                copy["bytes"] != expected
                or copy["copyKind"] not in (8, 10)  # DtoD or PtoP
                or copy["srcDeviceId"] not in (None, device)
                or not copy["graphNodeId"]
                or copy["end"] <= copy["start"]
            ):
                raise ValueError(f"Expected one V4 CE chunk of {expected} bytes at {key}/{index}, got {dict(copy)}")
            # SQLite packs the timeline's OS PID into bits 24..47 of globalPid.
            identity = (copy["pid"] & 0xFFFFFF, device, copy["start"], copy["end"], copy["bytes"])
            observed = channels.pop(identity, None)
            if observed != {"Async Memcpy"}:
                raise ValueError(
                    f"CE AG {key} chunk {index} GPU {device} requires Async Memcpy, observed {observed or 'unknown'}"
                )
            intervals.append((copy["start"], copy["end"]))
        busy = merge_intervals(intervals)
        payloads[key] = dict(
            deviceId=device,
            graphId=first["graphId"],
            start=busy[0][0],
            end=busy[-1][1],
            bytes=shard,
            chunks=count,
            busy=busy,
        )
    return payloads
