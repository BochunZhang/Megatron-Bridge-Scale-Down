# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Pair middle-layer backward kernels with concurrent persistent plans."""

import csv
import json
import re
import sqlite3
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path


out = Path("results/03-motivation/gb200-analysis")
out.mkdir(exist_ok=True)
tmp = tempfile.TemporaryDirectory()
rows = []
for p in sorted(
    out.with_name("gb200-simplify").glob("*/*/node0"), key=lambda p: list(map(int, re.findall(r"\d+", str(p))))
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
    file = Path(sys.argv[1] if len(sys.argv) > 1 else tmp.name) / f"dp{dp}-cta{c}-{i:02}.sqlite"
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
                ]
            )
    db.close()
with (out / "layers.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "dp cta case gpu microbatch layer compute_start_ns comm_start_ns comm_ms compute_ms span_ms overlap_ms".split()
    )
    w.writerows(rows)
table = [
    "| DP / CTA | 01 串行 | 02 重叠 | 03 重叠 AG 暂停 | 04 串行双暂停 | 05 重叠双暂停 |",
    "|---|---:|---:|---:|---:|---:|",
]
for dp, c in dict.fromkeys(tuple(r[:2]) for r in rows):
    cells = []
    for case in range(1, 6):
        sample = [r for r in rows if r[:3] == [dp, c, case]]
        assert len(sample) == 96
        cells.append(" / ".join(f"{st.mean(r[col] for r in sample):.2f}" for col in (8, 9)))
    table.append(f"| {dp} / {c} | " + " | ".join(cells) + " |")
(out / "matrix.md").write_text("# 中间层 backward 每层平均通信时间 / 计算时间（ms）\n\n" + "\n".join(table) + "\n")
with (out / "matrix.md").open("a") as f:
    f.write(
        """
每格左侧为与本层同时启动的 NCCL persistent 计划时间，右侧为本层 backward 计算流 26 个 kernel 的活跃时间并集，排除等待间隙。两者有重叠，不可相加。01、04 的串行指 AG 与 RS 之间串行。通信可能服务相邻层。

层号从 1 开始，去掉首尾层，保留 L2–L7。每格取 node0 四卡 × 4 个 microbatch × 6 层的算术均值。每卡按 32 个 MLP 反向 GEMM 起点切分，按反向顺序映射层号，检查 gridX 序列、Flash Attention backward、RMSNorm backward 和通信 grid。仅适用于这批 8 层报告。

## 辅助检查：每层平均跨度（ms，含层内等待）

从首个 backward GEMM 启动到末尾残差加法结束。可用来判断通信短于整层计算时是否仍有空隙。空隙不能全部归因于通信。

""".replace("辅助检查：", "辅助检查 · ")
    )
    f.write("\n".join(table[:2]) + "\n")
    for dp, c in dict.fromkeys(tuple(r[:2]) for r in rows):
        spans = [st.mean(r[10] for r in rows if r[:3] == [dp, c, k]) for k in range(1, 6)]
        f.write(f"| {dp} / {c} | " + " | ".join(f"{v:.2f}" for v in spans) + " |\n")
    f.write(
        "\n[逐层样本](layers.csv) 包含起点、活跃时间、跨度和实际重叠时间。在仓库根目录将 nsys 加入 PATH，执行 `PYENV_VERSION=scale-down python results/03-motivation/gb200-analysis/backward.py` 复算。\n"
    )
