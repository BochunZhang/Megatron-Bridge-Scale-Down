# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Pair middle-layer backward kernels with concurrent persistent plans."""

import csv
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path


out = Path("results/03-motivation/gb200-pause-analysis")
out.mkdir(exist_ok=True)
tmp = tempfile.TemporaryDirectory()
rows = []
for p in sorted(
    out.with_name("gb200-pause-simplify").glob("*/*/node0"), key=lambda p: list(map(int, re.findall(r"\d+", str(p))))
):
    d = json.loads((p / "launch.json").read_text())
    dp = d["data_parallel_size"]
    c = int(d["nccl_sym_ctas"])
    i = int(p.parent.name[:2])
    assert (
        "status=0" in (p / "run_info.txt").read_text()
        and d["global_batch_size"] == 4 * dp
        and d["fsdp3_ag_rs_overlap"] == (i in (2, 3, 5))
    )
    ag, rs = map(int, re.search(r"ag(\d+)-rs(\d+)", p.parent.name).groups())
    command = (p / "command.txt").read_text()
    assert f"NCCL_SYM_AG_STMC_PAUSE_CYCLES={ag} " in command
    assert f"NCCL_SYM_RS_LDMC_PAUSE_CYCLES={rs} " in command
    assert rs == (0 if i == 3 else ag // 2)
    file = Path(sys.argv[1] if len(sys.argv) > 1 else tmp.name) / f"dp{dp}-cta{c}-{i:02}-{ag}-{rs}.sqlite"
    if not file.exists():
        subprocess.run(
            ["nsys", "export", "-t", "sqlite", "-o", str(file), str(next(p.glob("*.nsys-rep")))], check=True
        )
    db = sqlite3.connect(file)
    for gpu in range(4):
        kernels = db.execute(
            """select start,end,streamId,gridX,value from CUPTI_ACTIVITY_KIND_KERNEL
            join StringIds on shortName=id where deviceId=? order by start""",
            (gpu,),
        ).fetchall()
        starts = [k for k in kernels if k[3] == 2176 and k[4].startswith("nvjet")]
        plans = [k for k in kernels if k[4].startswith("ncclSym")]
        assert len(starts) == 32, (file, gpu, len(starts))
        used = set()
        for j, (t, _, stream, _, _) in enumerate(starts):
            mb, idx = divmod(j, 8)
            if idx in (0, 7):
                continue
            layer = [k for k in kernels if k[2] == stream and k[0] >= t][:26]
            grids = [k[3] for k in layer]
            assert grids == [
                2176,
                2720,
                139264,
                448,
                5440,
                456,
                160,
                20480,
                1056,
                960,
                24576,
                32,
                32,
                64,
                4096,
                4096,
                608,
                8,
                608,
                8,
                4864,
                448,
                2240,
                456,
                160,
                20480,
            ], (file, gpu, j, grids)
            assert "dkdv_bwd" in layer[13][4] and layer[23][4].startswith("rmsnorm_bwd")
            plan = min(plans, key=lambda k: abs(k[0] - t))
            assert plan not in used and plan[2] != stream and plan[3] == c * (1 + (i in (2, 3, 5))), (
                file,
                gpu,
                j,
                plan,
            )
            used.add(plan)
            # Merge overlapping timestamps and omit idle gaps between kernels.
            busy = overlap = 0
            last = t
            for x, y, *_ in layer:
                left = max(last, x)
                busy += max(0, y - left)
                overlap += max(0, min(y, plan[1]) - max(left, plan[0]))
                last = max(last, y)
            assert last <= starts[j + 1][0] and overlap > 0
            rows.append(
                [
                    dp,
                    c,
                    i,
                    gpu,
                    mb + 1,
                    8 - idx,
                    t,
                    plan[0],
                    (plan[1] - plan[0]) / 1e6,
                    busy / 1e6,
                    (last - t) / 1e6,
                    overlap / 1e6,
                    ag,
                    rs,
                    (starts[j + 1][0] - t) / 1e6,
                ]
            )
    db.close()
with (out / "layers.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "dp cta case gpu microbatch layer compute_start_ns comm_start_ns comm_ms compute_ms span_ms overlap_ms ag rs interval_ms".split()
    )
    w.writerows(rows)
