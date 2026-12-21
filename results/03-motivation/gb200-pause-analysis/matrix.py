# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Summarize middle-layer training timings from backward.py."""

import csv
import statistics as st
from collections import defaultdict
from pathlib import Path


out = Path(__file__).parent
samples = defaultdict(list)
with (out / "ddp-layers.csv").open() as f:
    for r in csv.DictReader(f):
        samples[int(r["dp"])].append(r)
assert set(samples) == {4, 8, 32} and all(len(v) == 96 for v in samples.values())
ddp = {d: st.mean(float(r["compute_ms"]) for r in v) for d, v in samples.items()}
spans = {d: st.mean(float(r["span_ms"]) for r in v) for d, v in samples.items()}
with (out.with_name("gb200-analysis") / "summary.csv").open() as f:
    presets = {(int(r["dp"]), int(r["cta"]), int(r["case"])): (int(r["ag"]), int(r["rs"])) for r in csv.DictReader(f)}
groups = defaultdict(list)
for source in [out, out.with_name("gb200-analysis")]:
    with (source / "layers.csv").open() as f:
        for r in csv.DictReader(f):
            dp, c, i = (int(r[k]) for k in ("dp", "cta", "case"))
            if source != out and i > 2 and dp != 4:
                continue
            ag, rs = presets[dp, c, i] if source != out else (int(r["ag"]), int(r["rs"]))
            groups[dp, c, ag, i, rs].append(r)
assert len(groups) == 95 and all(len(g) == 96 for g in groups.values())
stats = {}
for key, g in sorted(groups.items()):
    stats[key] = [st.mean(float(r[k]) for r in g) for k in ("comm_ms", "compute_ms", "span_ms", "overlap_ms")]
with (out / "summary.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "dp cta ag case rs comm_ms compute_ms span_ms overlap_ms ratio ddp_ms compute_vs_ddp_pct ddp_span_ms span_vs_ddp_pct".split()
    )
    for key, v in stats.items():
        base = ddp.get(key[0])
        w.writerow(
            [
                *key,
                *v,
                v[0] / v[1],
                base,
                100 * (v[1] / base - 1) if base else None,
                spans.get(key[0]),
                100 * (v[2] / spans[key[0]] - 1) if base else None,
            ]
        )

lines = [
    "# GB200 中间层 backward 的 pause 扫描",
    "[DP4 CTA2 的 00 无重叠基线](no-overlap.md) · [计入 RS 后独立梯度累加的对照表](accumulation.md) · 下表保留原计算流口径。",
    "Qwen3.5-27B，8 层，BF16 FSDP3，序列 4096，MBS 1。每格为通信 ms / backward 计算 ms（两者均值之比）。加粗表示同一 DP、CTA 下纯计算均值最低，★ 表示含等待的层跨度最短。按未舍入值排名。",
    "03 仅暂停 AG，RS 为 0。04 和 05 同时暂停 AG 和 RS，RS 周期为 AG 的一半。串行和重叠均指 AG 与 RS 的关系。零暂停行来自前一批 gb200-simplify 实验，仅供参考，不参与标记。",
]
lines.extend(
    [
        "## DDP 对照",
        "DDP 的 288 个层窗口均未见 NCCL kernel 重叠。计算表百分比相对同 DP 的 DDP 计算均值，跨度表百分比相对 DDP 跨度。DP4 只有前一批固定档，DP8、32 使用前一批无暂停和本批扫描。DP16、64 缺少对照。DDP 使用 TE 局部图，FSDP-3 使用整步图，DP8 CTA2 抽查发现 GEMM 内核不同，不能把差值完全归因于通信。",
    ]
)
overview = [
    "| DP / CTA | DDP 计算 ms | 01 串行 | 04 最短计算（AG/RS） | 02 重叠 | 03/05 最短计算（AG/RS） |",
    "|---|---:|---:|---:|---:|---:|",
]
for dp, c in sorted(set(k[:2] for k in stats)):
    if dp not in ddp:
        continue
    cells = []
    for modes in ((1,), (4,), (2,), (3, 5)):
        k = min((k for k in stats if k[:2] == (dp, c) and k[3] in modes), key=lambda k: stats[k][1])
        m, b = stats[k][:2]
        suffix = f" · {k[3]:02} {k[2]}/{k[4]}" if k[2] else ""
        cells.append(f"{m:.3f} / {b:.3f} ({b / ddp[dp] - 1:+.2%}){suffix}")
    overview.append(f"| {dp} / {c} | {ddp[dp]:.3f} | " + " | ".join(cells) + " |")
lines.append("\n".join(overview))
ratios = {k: v[1] / ddp[k[0]] for k, v in stats.items() if k[0] in ddp}
worst = max(ratios, key=ratios.get)
dp, c, ag, i, rs = worst
_, busy, span, _ = stats[worst]
lines.append(
    f"{len(ratios)} 个有 DDP 对照的配置中，纯计算平均时间为 DDP 的 {min(ratios.values()):.2%}–{ratios[worst]:.2%}。"
    f"最高的是 DP{dp} CTA{c} 的 {i:02}（AG/RS {ag}/{rs}），计算 {busy:.3f} vs {ddp[dp]:.3f} ms，"
    f"跨度 {span:.3f} vs {spans[dp]:.3f} ms（{span / spans[dp] - 1:+.1%}）。两种后端的差值不能直接解释为通信损失或恢复率。"
)
for dp, c in sorted(set(k[:2] for k in stats)):
    subset = {k: v for k, v in stats.items() if k[:2] == (dp, c) and k[2]}
    best = [min(subset, key=lambda k: subset[k][j]) for j in (1, 2)]
    lines.append(f"## DP{dp} · CTA{c}")
    if dp in ddp:
        lines.append(f"DDP 计算 {ddp[dp]:.3f} ms，含等待跨度 {spans[dp]:.3f} ms。")
    for j, k in enumerate(best, 1):
        v = subset[k]
        label = ["", "纯计算", "含等待跨度"][j]
        lines.append(f"{label}最短为 {k[3]:02}，AG/RS {k[2]}/{k[4]}，计算 {v[1]:.3f} ms，跨度 {v[2]:.3f} ms。")
    for span in (False, True):
        table = ["| AG 周期 | 03 重叠 AG 暂停 | 04 串行双暂停 | 05 重叠双暂停 |", "|---:|---:|---:|---:|"]
        for a in sorted({k[2] for k in subset} | {0}):
            cells = []
            for i in (3, 4, 5):
                if not a and i == 3:
                    cells.append("—")
                    continue
                k = (dp, c, a, i if a else i - 3, 0 if i == 3 else a // 2)
                m, b, s, _ = stats[k]
                val = f"{s:.3f}" if span else f"{m:.3f} / {b:.3f} ({m / b:.2f}×)"
                if span and dp in ddp:
                    val += f" {s / spans[dp] - 1:+.2%}"
                if not span and dp in ddp:
                    val += f" {b / ddp[dp] - 1:+.2%}"
                if k == best[0] and not span:
                    val = f"**{val}**"
                cells.append(val + (" ★" if k == best[1] else ""))
            table.append(f"| {a} | " + " | ".join(cells) + " |")
        lines.extend(["**含等待的层跨度（ms）**" if span else "**通信 / 计算（ms）**", "\n".join(table)])
lines.extend(
    [
        "## 测量方法",
        "每格取 node0 四卡 × 4 个 microbatch × L2–L7 共 96 个样本的算术平均。单次捕获，样本共享同一步。以反向 MLP GEMM 为起点，校验 26 个计算 kernel 的序列，取活跃区间并集。跨度从首个 GEMM 到残差加法结束，含层内空隙。通信取起点最近且重叠的 ncclSym 计划，可能服务相邻层。两项不可相加，比值也不表示阻塞比例。",
        "将 nsys 加入 PATH，在仓库根目录用 PYENV_VERSION=scale-down python 先准备 gb200-analysis 目录下的 layers.csv 和 summary.csv，再依次运行 [ddp.py](ddp.py)、[backward.py](backward.py) 和 [matrix.py](matrix.py)。[DDP 逐层记录](ddp-layers.csv) · [汇总](summary.csv)",
    ]
)
(out / "matrix.md").write_text("\n\n".join(lines) + "\n")
