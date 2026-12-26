# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render local-rank AG comparison tables without re-exporting the Nsys reports."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle


_LABELS = {
    "gemm": "FC2 dX",
    "gemm_with_margin": "FC2 dX · margin 1",
    "gemm_more_wave": "O dX",
    "gemm_more_wave_with_margin": "O dX · margin 1",
    "rmsnorm": "Q RMSNorm",
    "rmsnorm_hidden": "Hidden RMSNorm",
}
_INK, _MUTED = "#132F44", "#455D72"
_COLORS = ["#2459AC", "#E57530", "#923D85", "#008471", "#796126", "#48849B"]


def _read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def _save(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=155)
    fig.savefig(out / (name + ".svg"), metadata={"Date": None})


def _peer_ranks(meta):
    return [rank for rank in meta["ranks"] if rank != meta.get("pause_rank", 0)]


def _matrix(out, meta, series, *, filtered):
    field = "kept_median" if filtered else "mean"
    title = "AG 活跃期间的 kernel 耗时中位数" if filtered else "全部计算 kernel 的平均耗时"
    ranks, pauses = meta["ranks"], meta["pauses"][1:]
    highlight = meta["compare_pause"]
    nrows = len(series) * (len(ranks) + 0.4)
    w, h = max(11, 5 + 0.91 * len(pauses)), 2.6 + 0.35 * nrows
    fig = Figure(figsize=(w, h))
    fig.text(0.035, 1 - 0.54 / h, title, fontsize=20, weight="bold")
    fig.text(
        0.035,
        1 - 1 / h,
        f"{meta['platform'].upper()}  /  DP{meta['world']}  /  node0    "
        f"仅调整 rank {meta.get('pause_rank', 0)}，其他卡保持 {meta.get('base_pause', 0)} cycles。各行对比本卡基础档。",
        fontsize=11,
        color=_MUTED,
    )
    ax = fig.add_axes([0.032, 0.75 / h, 0.94, 1 - 2.0 / h])
    ax.set(xlim=(-4.9, len(pauses) + 0.05), ylim=(nrows - 0.65, -1.65))
    ax.axis("off")

    def label(x, y, text, *, bold=False, left=False, color=_INK):
        ax.text(
            x,
            y,
            text,
            ha="left" if left else "center",
            va="center",
            fontsize=10.5,
            color=color,
            weight="bold" if bold else "normal",
        )

    label(-4.85, -1, "计算算子", left=True, color=_MUTED)
    label(-1.85, -1, "Rank", color=_MUTED)
    label(-0.72, -1, "基础档 (µs)", color=_MUTED)
    for j, pause in enumerate(pauses):
        label(j + 0.5, -1, str(pause), bold=pause == highlight)
    for group, (name, rows) in enumerate(series.items()):
        y = group * (len(ranks) + 0.4)
        label(-4.85, y + (len(ranks) - 1) / 2, name, left=True, bold=True)
        for i, rank in enumerate(ranks):
            label(-1.85, y + i, str(rank), bold=rank == meta.get("pause_rank", 0))
            label(-0.72, y + i, format(float(rows[0][f"r{rank}_{field}_us"]), ".2f"))
            for j, row in enumerate(rows[1:]):
                v = float(row[f"r{rank}_{field}_delta_pct"])
                strength = min(1, math.log1p(abs(v) / 3) / math.log1p(100 / 3))
                dark = to_rgb("#05547A" if v < 0 else "#BA4716")
                tint = tuple(a + strength * (b - a) for a, b in zip(to_rgb("#F5F7F9"), dark))
                ax.add_patch(Rectangle((j + 0.012, y + i - 0.48), 0.976, 0.96, fc=tint, ec="none"))
                label(
                    j + 0.5,
                    y + i,
                    f"{v:+.1f}" if abs(v) >= 0.05 else "0.0",
                    color="white" if strength > 0.64 else _INK,
                )
        ax.add_patch(Rectangle((pauses.index(highlight), y - 0.51), 1, len(ranks) + 0.02, fill=False, ec=_INK, lw=1))
    fig.text(
        0.035,
        0.33 / h,
        f"列为 AG 请求值，实际取请求值和基础值中的较大者   ·   耗时变化 (%)   ·   蓝色更快，橙色更慢   ·   方框标出 {highlight}",
        color=_MUTED,
        fontsize=10,
    )
    _save(fig, out, "ag-by-rank" if filtered else "ag-by-rank-mean")


def _style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D8E3EA", lw=0.8)


def _trends(out, meta, series):
    fig = Figure(figsize=(16, 5.4))
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.057, right=0.98, top=0.68, bottom=0.21, wspace=0.26)
    target = meta.get("pause_rank", 0)
    observed = target if target in meta["ranks"] else 0
    fig.text(0.037, 0.89, f"只调整 rank {target} 时，node0 计算与通信的耗时变化", fontsize=20, weight="bold")
    titles = [
        f"rank {observed} 计算耗时变化 (%)",
        f"固定暂停的 {len(_peer_ranks(meta))} 张卡计算耗时变化 (%)",
        f"rank {observed} 的 AG Plan 时长 (ms)",
    ]
    fields = [f"r{observed}_kept_median_delta_pct", "peers_kept_median_delta_pct", f"r{observed}_ag_plan_us"]
    for i, (ax, title, field) in enumerate(zip(axes, titles, fields, strict=True)):
        _style(ax)
        ax.set_title(title, loc="left", pad=12, fontsize=12, weight="bold")
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5, integer=True))
        ax.axvline(meta["compare_pause"], color="#889BAA", ls="--", lw=1)
        if i != 2:
            ax.axhline(0, color="#889BAA", lw=0.8)
        for j, (name, rows) in enumerate(series.items()):
            ax.plot(
                meta["pauses"],
                [float(r[field]) / (1000 if i == 2 else 1) for r in rows],
                color=_COLORS[j],
                label=name,
                marker="os^Dxv"[j],
                ms=4,
                lw=1.8,
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.03, 0.85),
        ncol=len(series),
        frameon=False,
        fontsize=10.5,
    )
    fig.text(
        0.037,
        0.05,
        f"横轴为 rank {target} 的 AG 请求值 (SM cycles)，基础暂停 {meta.get('base_pause', 0)}，虚线标出 {meta['compare_pause']}。"
        "计算取 AG 活跃期中位数，其他卡等权平均。前两幅图纵轴范围不同。",
        color=_MUTED,
        fontsize=11,
    )
    _save(fig, out, "ag-trends")


def _positions(out, meta):
    rows = _read(out / "q-positions.csv")
    fig = Figure(figsize=(12.6, 5.3))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.081, right=0.978, wspace=0.19, bottom=0.215, top=0.70)
    base = meta.get("base_pause", 0)
    fig.text(0.043, 0.887, f"Q RMSNorm   /   node0 上固定暂停 {base} cycles 的卡", fontsize=18, weight="bold")
    for pause, color in [(0, "#225791"), (meta["compare_pause"], "#CE5723")]:
        block = [r for r in rows if int(r.get("requested_pause", r["rank0_pause"])) == pause]
        for ax, field in zip(axes, ["kernel_us", "rx_gbps"], strict=True):
            ax.plot(
                [int(r["index"]) for r in block],
                [float(r[field] or "nan") for r in block],
                lw=2,
                marker="o" if pause == 0 else "s",
                ms=5,
                color=color,
                label=f"rank {meta.get('pause_rank', 0)} AG 请求 {pause}，实际 {max(base, pause)}",
            )
    for ax, title in zip(axes, ["同一位置的平均计算耗时 (µs)", "同一位置的 NVLink RX Requests (GB/s)"], strict=True):
        _style(ax)
        ax.set_title(title, loc="left", pad=12, fontsize=13, weight="bold")
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=10, integer=True))
        ax.set_ylim(bottom=0)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.035, 0.85),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.043,
        0.058,
        f"横轴为 kernel 序号，每点统计 {len(_peer_ranks(meta))} 张卡 × {meta['groups']} 次回放，保留全部样本。RX 先取各 kernel 内完整采样区间的中位数，再取均值。",
        color=_MUTED,
        fontsize=10.5,
    )
    _save(fig, out, "q-positions")


def _sync_only(out, meta, series):
    """Show absolute measurements. There is no full-payload reference in this mode."""
    fig = Figure(figsize=(13, 5.5))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.71, bottom=0.15, wspace=0.23)
    fig.text(
        0.04, 0.9, f"AG   /   rank {meta['pause_rank']} 仅同步，其他卡正常发送   /   node0", fontsize=18, weight="bold"
    )
    for ax, metric, title in zip(
        axes, ("mean_us", "ag_plan_us"), ("计算 kernel 均值 (µs)", "AG Plan 中位数 (µs)"), strict=True
    ):
        _style(ax)
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.set_xlabel("全局 rank")
        positions = range(len(meta["ranks"]))
        ax.set_xticks(positions, meta["ranks"])
        width = 0.8 / len(series)
        for i, (name, rows) in enumerate(series.items()):
            x = [j + (i - (len(series) - 1) / 2) * width for j in positions]
            ax.bar(
                x, [float(rows[0][f"r{rank}_{metric}"]) for rank in meta["ranks"]], width, label=name, color=_COLORS[i]
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.035, 0.87),
        ncol=len(series),
        frameon=False,
    )
    _save(fig, out, "ag-sync-only")


def plot(out: Path) -> None:
    """Render the AG sweep and, if measured, the Q RMSNorm position comparison."""
    meta = json.loads((out / "ag-report.json").read_text())
    rows = _read(out / "ag-sweep.csv")
    series = {_LABELS[v]: [r for r in rows if r["variant"] == v] for v in meta["reports"]}
    for name, block in series.items():
        if [int(r.get("requested_pause", r["rank0_pause"]) or 0) for r in block] != meta["pauses"]:
            raise ValueError(f"Invalid AG sweep for {name}")
    installed = {font.name for font in fontManager.ttflist}
    fonts = ["PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "Hiragino Sans GB", "SimHei"]
    with mpl.rc_context(
        {
            "font.family": ["DejaVu Sans"] + [font for font in fonts if font in installed][:1],
            "text.color": _INK,
            "axes.titlecolor": _INK,
            "xtick.color": _MUTED,
            "ytick.color": _MUTED,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "ag-pause",
        }
    ):
        if meta.get("sync_only"):
            _sync_only(out, meta, series)
            return
        _matrix(out, meta, series, filtered=True)
        _matrix(out, meta, series, filtered=False)
        _trends(out, meta, series)
        if "rmsnorm" in meta["reports"]:
            _positions(out, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory produced by ag_analysis.py")
    plot(parser.parse_args().output)
