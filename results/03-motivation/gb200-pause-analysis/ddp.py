# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Validate GB200 DDP middle layers and record backward active time."""

import csv
import json
import sqlite3
import subprocess
import tempfile
from pathlib import Path


out = Path(__file__).parent
rows = []
for p in sorted(out.with_name("gb200-ddp-simplify").glob("*/ddp/node0")):
    config = json.loads((p / "launch.json").read_text())
    dp = config["data_parallel_size"]
    assert config["global_batch_size"] == dp * 4 and int(config["num_layers"]) == 8
    assert config["cuda_graph_impl"] == "transformer_engine" and "status=0" in (p / "run_info.txt").read_text()
    command = (p / "command.txt").read_text()
    for flag in ("overlap_grad_reduce", "overlap_param_gather"):
        assert f"ddp.{flag}=false" in command and f"comm_overlap.{flag}=false" in command
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "trace.sqlite"
        (report,) = p.glob("*.nsys-rep")
        subprocess.run(["nsys", "export", "-t", "sqlite", "-o", file, report], check=True)
        db = sqlite3.connect(file)
        for gpu in range(4):
            kernels = db.execute(
                """select start,end,streamId,gridX,value from CUPTI_ACTIVITY_KIND_KERNEL
                 join StringIds on shortName=id where deviceId=? order by start""",
                (gpu,),
            ).fetchall()
            starts = [k for k in kernels if k[3] == 2176 and k[4].startswith("nvjet")]
            comm = [k for k in kernels if "nccl" in k[4].lower()]
            assert len(starts) == 32 and comm
            for j, (t, _, stream, *_) in enumerate(starts):
                mb, idx = divmod(j, 8)
                if idx in (0, 7):
                    continue
                layer = [k for k in kernels if k[2] == stream and t <= k[0] < starts[j + 1][0]][:26]
                assert [k[3] for k in layer] == [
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
                ]
                assert "dkdv_bwd" in layer[13][4] and layer[23][4].startswith("rmsnorm_bwd")
                end = layer[-1][1]
                assert end <= starts[j + 1][0] and not any(x < end and y > t for x, y, *_ in comm), (dp, gpu, j)
                last = t
                busy = 0
                for x, y, *_ in layer:
                    busy += max(0, y - max(last, x))
                    last = max(last, y)
                rows.append([dp, gpu, mb + 1, 8 - idx, t, busy / 1e6, (end - t) / 1e6])
        db.close()
assert len(rows) == 288
with (out / "ddp-layers.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("dp gpu microbatch layer compute_start_ns compute_ms span_ms".split())
    w.writerows(sorted(rows))
