# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Measure GB200 post-RS gradient accumulation and its overlap with middle layers."""

import csv
import re
import sqlite3
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path


out = Path(__file__).resolve().parent
grid = {4: 91290, 8: 45900, 16: 22950, 32: 11730, 64: 6120}
tmp = tempfile.TemporaryDirectory()
cache = Path(sys.argv[1] if len(sys.argv) > 1 else tmp.name)
cache.mkdir(exist_ok=True)


def _busy(intervals):
    last = total = 0
    for x, y in sorted(intervals):
        total += max(0, y - max(x, last))
        last = max(y, last)
    return total


def _measure(db, gpu, dp):
    kernels = db.execute(
        """select start,end,streamId,gridX,value from CUPTI_ACTIVITY_KIND_KERNEL
        join StringIds on demangledName=id where deviceId=? order by start""",
        (gpu,),
    ).fetchall()
    starts = [k for k in kernels if k[3] == 2176 and k[4].startswith("nvjet")]
    adds = [k for k in kernels if k[3] == grid[dp] and "CUDAFunctor_add<c10::BFloat16>" in k[4]]
    assert len(starts) == len(adds) == 32, (dp, gpu, len(starts), len(adds))
    for j, (t, _, stream, *_) in enumerate(starts):
        idx = j % 8
        if idx in (0, 7):
            continue
        stop = starts[j + 1][0]
        layer = [k for k in kernels if k[2] == stream and t <= k[0] < stop][:26]
        assert len(layer) == 26 and "dkdv_bwd" in layer[13][4] and "rmsnorm_bwd" in layer[23][4]
        assert layer[-1][1] <= stop and adds[j][0] >= layer[-1][1], (dp, gpu, j)
        work = [(k[0], k[1]) for k in layer]
        # A layer's own add follows RS. An earlier layer's add may execute in this window.
        concurrent = [(max(t, x), min(stop, y)) for x, y, *_ in adds if x < stop and y > t]
        active = _busy(work)
        union = _busy(work + concurrent)
        yield active, adds[j][1] - adds[j][0], _busy(concurrent), union


with (out / "summary.csv").open() as f:
    baseline = {tuple(int(r[k]) for k in ("dp", "cta", "ag", "case", "rs")): r for r in csv.DictReader(f)}
results = {}
for source in ("gb200-simplify", "gb200-pause-simplify"):
    for report in sorted(out.with_name(source).glob("*/*/node0/*.nsys-rep")):
        dp, c = map(int, re.search(r"gpu(\d+)-cta(\d+)", report.name).groups())
        mode = int(report.parents[1].name[:2])
        if source == "gb200-simplify" and dp != 4 and mode > 2:
            continue
        ag, rs = map(int, re.search(r"ag(\d+)-rs(\d+)", report.name).groups())
        key = dp, c, ag, mode, rs
        assert key not in results
        base = baseline[key]
        assert "main_grads_dtype=None, grad_comm_dtype=torch.bfloat16" in report.with_name("train.log").read_text()
        file = cache / (report.stem + ".sqlite")
        if not file.exists():
            subprocess.run(["nsys", "export", "-t", "sqlite", "-o", file, report], check=True)
        db = sqlite3.connect(file)
        samples = [v for gpu in range(4) for v in _measure(db, gpu, dp)]
        db.close()
        assert len(samples) == 96
        compute, add, concurrent, union = [st.mean(v) / 1e6 for v in zip(*samples)]
        assert abs(compute - float(base["compute_ms"])) < 1e-8
        ddp = float(base["ddp_ms"]) if base["ddp_ms"] else None
        total = compute + add
        results[key] = [
            float(base["comm_ms"]),
            compute,
            add,
            total,
            concurrent,
            union,
            ddp,
            100 * (total / ddp - 1) if ddp else None,
            100 * (union / ddp - 1) if ddp else None,
        ]
assert results.keys() == baseline.keys()
with (out / "accumulation.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "dp cta ag case rs comm_ms compute_ms layer_add_ms sum_ms window_add_ms union_ms ddp_ms sum_vs_ddp_pct union_vs_ddp_pct".split()
    )
    for k, v in sorted(results.items()):
        w.writerow([*k, *v])

lines = [
    "# GB200 中间层 backward 计入梯度累加",
    "沿用[原矩阵](matrix.md)的 95 组实验，单位 ms。每组 node0 四卡 × 四个 microbatch × L2–L7，共 96 个窗口。01/04 为串行，02/03/05 为重叠。配置间 GPU 和图捕获方式可能不同，百分比只表示观测差异。",
    "所有报告的混合精度策略均为 main_grads_dtype=None、grad_comm_dtype=torch.bfloat16。每卡按 DP 对应的 gridX 筛选 CUDAFunctor_add<c10::BFloat16>，要求恰好 32 次，剔除 gridX=20480 的残差加法和首尾的大词表梯度。DDP 的权重梯度累积已融合，不再另加。",
    "按层合计按反向执行顺序将 32 个分片 add 配给 32 个层，取本层计算活跃时间加本层 add 时长。它衡量累计工作，可能重复计入与相邻层并发的时间。层归属由顺序推断。",
    "窗口并集从本层反向首个 GEMM 到下一层反向首个 GEMM，合并本层 26 个计算 kernel 和窗口内所有分片 add 的活跃区间。窗口 add 可能来自上一层，跨界时只取交集。并集排除空闲和单独通信，不能代替含等待的层耗时。两个 Δ 分别相对同 DP 的 DDP 计算均值。",
]
for d, cta in sorted({k[:2] for k in results}):
    ref = results[d, cta, 0, 1, 0][6]
    lines.append(f"## DP{d} · CTA{cta}" + (f" · DDP {ref:.4f} ms" if ref else " · 无 DDP 对照"))
    table = [
        "| 模式 | AG/RS | 通信 / 原计算 | 本层 add | 按层合计 | Δ | 窗口 add | 窗口并集 | Δ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (dp, c, ag, i, rs), v in sorted(results.items()):
        if (dp, c) != (d, cta):
            continue
        m, b, a, total, concurrent, u, _, ds, du = v
        delta = f"{ds:+.2f}%" if ref else "—"
        change = f"{du:+.2f}%" if ref else "—"
        table.append(
            f"| {i:02} | {ag}/{rs} | {m:.4f} / {b:.4f} | {a:.4f} | {total:.4f} | {delta} | {concurrent:.4f} | {u:.4f} | {change} |"
        )
    lines.append("\n".join(table))
lines.append(
    "在原报告目录和 summary.csv 就绪后，将 nsys 加入 PATH，执行 PYENV_VERSION=scale-down python accumulation.py，可选首参数指定本批 SQLite 缓存目录。[完整 CSV](accumulation.csv)"
)
(out / "accumulation.md").write_text("\n\n".join(lines) + "\n")
