# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure paired layer RS and multicast copy intervals in two-microbatch traces."""

import logging
import re
import sqlite3
import sys
from pathlib import Path
from statistics import median


logging.basicConfig(level=logging.INFO)
db = sqlite3.connect(sys.argv[1])
dp = int(sys.argv[2])
root = Path(sys.argv[1]).parent
log = next(root.glob("*/node0/train.log")).read_text()
worker = re.search(r"CE_PROXY pid=(\d+) logical=1 uuid=(\S+)", log)
train = re.search(r"CE_TRAIN pid=(\d+) logical=0 uuid=(\S+) proxy=(\d+)", log)
assert worker and train and worker[2] == train[2] and worker[1] == train[3]
shard = {4: 160327680, 8: 80424960}[dp]
chunk = {"whole": shard, "small": 32768, "256KiB": 262144, "512KiB": 524288}[root.name.split("-")[-1]]
parts = [min(chunk, shard - i) for i in range(0, shard, chunk)]
columns = [row[1] for row in db.execute("pragma table_info(CUPTI_ACTIVITY_KIND_MEMCPY)")]
logging.info("%s %s", root.name, columns)
channel = "channelType" if "channelType" in columns else "NULL"
for gpu in range(dp):
    rs = db.execute(
        "SELECT start,end,gridX,value FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id "
        "WHERE deviceId=? AND (value LIKE '%Persistent%' OR value LIKE '%AllGather%') ORDER BY start",
        (gpu,),
    ).fetchall()
    assert len(rs) == 18 and all("Persistent" in k and g == 16 // dp for _, _, g, k in rs), rs
    pid = "((globalPid >> 24) & 16777215)"
    pred = f"{pid}={int(worker[1])}" if gpu == 0 else f"deviceId={gpu} AND {pid}!={int(worker[1])}"
    copies = db.execute(
        f"SELECT start,end,bytes,copyKind,{channel} FROM CUPTI_ACTIVITY_KIND_MEMCPY "
        f"WHERE {pred} AND copyKind=10 AND bytes IN (?,?) ORDER BY start", (chunk, parts[-1])
    ).fetchall()
    logging.info("GPU%d count=%d kind/channel=%s", gpu, len(copies), set(row[3:] for row in copies))
    layers = []
    for j, x in enumerate(copies):
        if x[2] == parts[-1]:
            group = copies[j + 1 - len(parts):j + 1]
            assert [item[2] for item in group] == parts
            layers.append((group[0][0], group[-1][1]))
    logging.info("GPU%d layer count=%d", gpu, len(layers))
    rows = []
    for i in [*range(1, 7), *range(10, 16)]:
        a, b = rs[i][:2]
        window = [x for x in layers if rs[i - 1][1] <= x[0] and x[1] <= rs[i + 1][0] and x[1] > a]
        if len(window) != 1:
            logging.warning("GPU%d RS%d unmatched %d/%d", gpu, i, len(window), len(parts))
            continue
        c, d = window[0]
        overlap = max(0, min(d, b) - max(a, c))
        rows.append(((b-a)/1000, (d-c)/1000, overlap/1000, shard*(dp-1)/(b-a), shard*(dp-1)/(d-c)))
    if rows:
        logging.info("%s GPU%d n=%d RS_us AG_us overlap_us RS_GBs AG_GBs %s", root.name, gpu,
                     len(rows), [round(median(v), 2) for v in zip(*rows)])
