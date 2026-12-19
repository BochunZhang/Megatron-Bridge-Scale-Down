# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Join proxy and rank copy records to Nsight hardware channel tooltips."""

import logging
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from verify_ce_multimem import _channels


logging.basicConfig(level=logging.INFO)
database, timeline, devices = sys.argv[1:]
root = Path(database).parent
dp = int(devices)
log = next(root.glob("*/node0/train.log")).read_text()
proxy = int(re.search(r"CE_PROXY pid=(\d+) logical=1", log)[1])
shard = {4: 160327680, 8: 80424960}[dp]
size = {"whole": shard, "small": 32768, "256KiB": 262144, "512KiB": 524288}[root.name.split("-")[-1]]
tail = shard % size or size
channels = _channels(Path(timeline))
counts = [Counter() for _ in range(dp)]
tails = [0] * dp
with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as db:
    for device, start, duration, n, pid in db.execute(
        "SELECT deviceId,start,end-start,bytes,(globalPid >> 24) & 16777215 "
        "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=10 AND bytes IN (?,?)", (size, tail)
    ):
        gpu = 0 if pid == proxy else device
        counts[gpu][channels.get((device, start, duration, n), "unknown")] += 1
        tails[gpu] += n == tail
for gpu, counter in enumerate(counts):
    logging.info("%s GPU%d layer tails=%d/32 channels=%s", root.name, gpu, tails[gpu], counter)
if any(t != 32 for t in tails) or any(set(c) != {"Async Memcpy"} for c in counts):
    raise ValueError("Missing CE evidence or non-CE payload found")
