# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize four-GPU --red data, with optional Nsys samples from t50.py."""

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path
from statistics import median

from analyze import _sweep_events, _sweep_groups, _write
from t50 import BEST, RED_MODES, _latency, _red_keys, _stats


def _zero(series, gap):
    """First concurrent silent window. Keep all four quiet through 450 us of the 500 us hold."""
    starts = []
    for rank in range(4):
        bins = series.get(str(rank), [])
        if not bins or bins[0][0] > 0 or bins[-1][1] < 450000:
            return None
        start = None
        prev = None
        for x, y, value in bins:
            if y <= 0 or x >= 450000:
                continue
            if not 2500 <= y - x <= 7500 or (prev is not None and prev != x):
                return None
            prev = y
            if value != 0:
                start = None
            elif start is None:
                start = x
        if start is None:
            return None
        starts.append(start)
    latest = max(starts)
    if latest + 15000 > 450000:
        return None
    return max(0, latest - gap / 2)


def _links(root):
    groups = defaultdict(dict)
    with (root / "links.csv").open() as f:
        for r in csv.DictReader(f):
            key = (int(r["ctas"]), r["op"], r["mode"], int(r["repeat"]))
            if r["rank"] in groups[key]:
                raise ValueError("Duplicate link")
            groups[key][r["rank"]] = r
    samples = defaultdict(lambda: defaultdict(list))
    with (root / "samples.csv").open() as f:
        for r in csv.DictReader(f):
            if r["rank"] != "sum":
                key = (int(r["ctas"]), r["op"], r["mode"], int(r["repeat"]))
                samples[key][r["rank"]].append((int(r["begin_ns"]), int(r["end_ns"]), float(r["GBps"])))
    if len(groups) != 512:
        raise ValueError("Incomplete --red link matrix")
    with (root / "trials.csv").open() as f:
        for trial in csv.DictReader(f):
            if trial["profiled"] != "1":
                continue
            c, op, mode, i = int(trial["ctas"]), trial["op"], trial["mode"], int(trial["repeat"])
            key = (c, op, mode, i)
            rows = groups.pop(key)
            if set(rows) != {"0", "1", "2", "3", "sum"}:
                raise ValueError("Incomplete link ranks")
            row = dict(ctas=c, op=op, mode=mode, repeat=i, status=trial["status"])
            row["link_status"] = (
                ",".join(f"{k}={v['link_status']}" for k, v in rows.items() if v["link_status"] != "ok") or "ok"
            )
            if row["status"] == row["link_status"] == "ok":
                total = rows["sum"]
                row["t50"] = float(total["t50_ns"])
                row["slowest"] = max(float(rows[str(j)]["t50_ns"]) for j in range(4))
                row["zero"] = _zero(samples[key], int(total["write_gap_ns"]))
            yield row
    if groups:
        raise ValueError("Unmatched links")


def _recovery(h, and_to_next_ns):
    # Subtract epoch-scale integer timestamps before adding a fractional interval.
    if not h["work_end"] <= h["and_begin"] <= h["and_end"]:
        raise ValueError("Invalid AND timestamps")
    return (h["and_begin"] - h["work_end"]) + and_to_next_ns


def _device(root, handoffs):
    for c in range(1, 5):
        path = root / f"cta{c}"
        events = list(_sweep_groups(path / "events.csv", c))
        flags = list(_sweep_groups(path / "flag.csv", c))
        expected = _red_keys(c, -1)
        if len(events) != len(flags) or len(flags) != len(expected) or {k for k, _ in flags} != expected:
            raise ValueError("Incomplete --red device matrix")
        for index, ((key, rows), (event, times)) in enumerate(zip(flags, events)):
            mode, op, cycles, i = key
            other, paired = flags[index ^ 1]
            if (
                event != key
                or other[1:] != key[1:]
                or rows[0]["jitter"] != paired[0]["jitter"]
                or times[0]["jitter"] != rows[0]["jitter"]
            ):
                raise ValueError("Mismatched device pair")
            ms = _sweep_events(times, mode, c, cycles)["event_ms"]
            values = [{k: int(v) for k, v in r.items() if k not in ("mode", "op")} for r in rows]
            result = _latency(values, c)
            meta = dict(ctas=c, op=op, mode=mode, repeat=i)
            row = dict(**meta, order=index % 2, quiet_ms=ms, status=result["status"])
            if result["status"] == "ok":
                h = values[0]
                row.update(
                    issue=result["issue_tail_ns"],
                    stop=result["stop_ns"],
                    recovery=_recovery(h, result["and_to_next_ns"]),
                )
                for rank in range(4):
                    for block in range(c):
                        workers = [x for x in values if x["rank"] == rank and x["warp"] % c == block]
                        delays = sorted(x["seen"] - x["shared_begin"] for x in workers)
                        handoffs.append(
                            dict(
                                **meta,
                                rank=rank,
                                block=block,
                                first_ns=delays[0],
                                middle_ns=delays[7],
                                last_ns=delays[14],
                                spread_ns=delays[-1] - delays[0],
                                after=sum(x["last"] > x["shared_begin"] for x in workers),
                            )
                        )
            yield row


def report(root: Path, *, device: bool) -> None:
    """Write per-trial evidence and P50/P95 summaries without modifying raw inputs."""
    if (root / "experiment.txt").read_text().strip() != "red 4":
        raise ValueError("Expected four-GPU --red")
    handoffs = []
    trials = list(_device(root, handoffs))
    links = [] if device else list(_links(root))
    _write(root / "device_trials.csv", trials)
    _write(root / "handoffs.csv", handoffs)
    by_rank = defaultdict(list)
    for h in handoffs:
        by_rank[h["op"], h["ctas"], h["mode"], h["rank"]].append(h)
    timing = []
    for (op, c, mode, rank), observations in sorted(by_rank.items()):
        stats = dict(op=op, ctas=c, mode=mode, rank=rank, n=len(observations))
        for name in ("first_ns", "middle_ns", "last_ns", "spread_ns"):
            _stats(stats, name, [r[name] for r in observations])
        timing.append(stats)
    _write(root / "warp-summary.csv", timing)
    if not device:
        _write(root / "silence.csv", links)
    fields = ["issue", "stop", "recovery"] + ([] if device else ["t50", "slowest", "zero"])
    lines = [
        "# Shared15 四卡响应",
        "",
        "每格为 P50 / P95（µs）和有效数。常规每项 60 轮，链路每项 32 轮。带宽单位 GB/s。",
        "",
        "|方向|CTA|周期|版本|BusBW|末批标记|全组观察|业务结束至续传|"
        + ("" if device else "合计 T50|最慢卡 T50|持续零流量起点|"),
        "|---" * (5 + len(fields)) + "|",
    ]
    summary = []
    for op, pauses in BEST.items():
        for c, cycles in enumerate(pauses, 1):
            for mode in RED_MODES:

                def matches(r, c=c, op=op, mode=mode):
                    return (r["ctas"], r["op"], r["mode"]) == (c, op, mode)

                group = list(filter(matches, trials))
                profile = list(filter(matches, links))
                if sum(r["order"] for r in group) != 30 or (
                    not device and {r["repeat"] for r in profile} != set(range(32))
                ):
                    raise ValueError("Bad balance or coverage")
                row = dict(
                    op=op, ctas=c, cycles=cycles, mode=mode, busbw=402.653184 / median(r["quiet_ms"] for r in group)
                )
                cells = [op.upper(), str(c), str(cycles), mode[-2:], f"{row['busbw']:.2f}"]
                for field in fields:
                    values = [r[field] / 1000 for r in group + profile if r.get(field) is not None]
                    row[field + "_n"] = len(values)
                    _stats(row, field + "_us", values)
                    cells.append(
                        f"{median(values):.2f} / {row.get(field + '_us_p95', float('nan')):.2f} ({len(values)})"
                        if values
                        else "— (0)"
                    )
                lines.append("|" + "|".join(cells) + "|")
                summary.append(row)
    name = "device" if device else "response"
    _write(root / (name + ".csv"), summary)
    lines.extend(
        [
            "",
            "置位时刻用 GPU 0 时间区间中点估计。末批标记不代表链路排空。恢复以业务结束到全组下一批标记计。",
            "零流量按四卡目标计数器同步持续为零至 450 µs 估计。T50 与零流量受采样粒度限制。缺失项请检查逐轮状态。",
        ]
    )
    (root / (name + ".md")).write_text("\n".join(lines) + "\n")
    logging.info("\n%s", "\n".join(lines))
    if any(row[f + "_n"] != (60 if f in fields[:3] else 32) for row in summary for f in fields):
        logging.warning("Incomplete response metrics. Inspect device_trials.csv and capture diagnostics.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", action="store_true")
    args = parser.parse_args()
    report(args.directory, device=args.device)
