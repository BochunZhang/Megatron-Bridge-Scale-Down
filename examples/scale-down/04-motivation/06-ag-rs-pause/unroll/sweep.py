# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune per-tile pauses on the four-GPU Shared15 V5 probe and measure held-out settings."""

import csv
import hashlib
import logging
import math
import os
import random
import shutil
import sqlite3
import subprocess
import sys
from collections import defaultdict
from contextlib import closing
from itertools import groupby
from pathlib import Path
from statistics import median, quantiles


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import response  # noqa: E402
import t50  # noqa: E402


LOG = logging.getLogger(__name__)
WIDTHS = (1, 2, 4, 8)
OPS = ("ag", "rs")
STEPS = (0, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576)
REPEATS = {"coarse": 6, "refine": 6, "confirm": 32, "capture": 16}
OFFSET = {"coarse": 1000, "refine": 2000, "confirm": 3000, "capture": 4000}
RETAIN = 0.95
TOLERANCE = 0.05
BUS_MB = 402.653184  # 128 MiB per rank x three peers
TABLES = "^StringIds$,^CUPTI_ACTIVITY_KIND_KERNEL$,^GPU_METRICS$,^TARGET_INFO_GPU_METRICS$,^TARGET_INFO_GPU$"


def _write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _p95(values):
    return quantiles(values, n=100, method="inclusive")[94]


def _grid(u, c, op):
    # Include both the original U8 period and the same cycles per logical byte.
    old = t50.BEST[op][c - 1]
    return sorted({0, old, old * u // 8, *(v for v in STEPS if v <= max(8192, 24576 * u // 8))})


def _plan(stage, c, points):
    rows = []
    for i in range(REPEATS[stage]):
        rep = OFFSET[stage] + i
        choices = [(op, v) for op in OPS for v in sorted(set(points[op]))]
        random.Random(20261229 + rep + c * 10000).shuffle(choices)
        for op, cycles in choices:
            rng = random.Random(rep * 10 + OPS.index(op))
            rows.append((op, cycles, rep, rng.randint(250000, 300000), rng.getrandbits(32)))
    return rows


def _groups(path):
    with path.open() as f:
        for key, group in groupby(csv.DictReader(f), lambda r: (r["op"], int(r["cycles"]), int(r["repeat"]))):
            records = []
            for r in group:
                if r["mode"] != "shared15-v5":
                    raise ValueError("Expected Shared15 V5")
                records.append(
                    {k: int(v) if k != "event_ms" else float(v) for k, v in r.items() if k not in ("mode", "op")}
                )
            yield key, records


def _timing(rows, u, c, *, gpus=4, worker_warps=15):
    """Check the actual tile count, then apply the same clock bounds as the original probe."""
    workers = worker_warps * c
    tiles = (128 << 20) // (512 * u)
    if len(rows) != gpus * workers or any((r["rank"], r["warp"]) != divmod(i, workers) for i, r in enumerate(rows)):
        raise ValueError("Bad rank or worker coverage")
    h = rows[0]
    base = h["pre_write"]
    width = min(h["work_begin"], h["or_begin"]) - base
    fields = ("pre_write", "work_begin", "work_end", "or_begin", "or_end", "and_begin", "and_end")
    if not (base > 0 and h["work_end"] >= h["work_begin"] + 500000 and h["work_begin"] >= base):
        raise ValueError("Invalid foreground timestamps")
    if not h["or_begin"] or any(not r["seen"] for r in rows):
        raise ValueError("Missed pause")
    if not (
        base <= h["or_begin"] <= h["or_end"] <= h["and_begin"] <= h["and_end"] and h["work_end"] <= h["and_begin"]
    ):
        raise ValueError("Invalid publication order")
    for r in rows:
        count = 1 + (tiles - 1 - r["warp"]) // workers
        if (
            r["completed"] != count
            or r["abort_reads"]
            or r["reads"] < count - 1
            or not 0 < r["tile"] == r["resumed_tile"] < count
            or not 0 < r["last"] <= r["seen"] < r["resume"] <= r["next"]
            or not 0 < r["shared_begin"] <= r["shared_end"]
            or r["pre_lo"] > r["pre_hi"]
            or r["post_lo"] > r["post_hi"]
            or any(r[k] != h[k] for k in fields)
        ):
            raise ValueError("Invalid tile cursor, clock, or checkpoint")
        if r["resume"] + max(r["pre_hi"], r["post_hi"]) < h["work_end"]:
            raise ValueError("Early resume")

    def midpoint(r, field, origin):
        return r[field] - origin + (min(r["pre_lo"], r["post_lo"]) + max(r["pre_hi"], r["post_hi"])) / 2

    upper = max(r["seen"] - base + max(r["pre_hi"], r["post_hi"]) for r in rows)
    if upper >= h["work_end"] - base:
        raise ValueError("Uncertain or late stop")
    return dict(
        stop_us=(max(midpoint(r, "seen", base) for r in rows) - width / 2) / 1000,
        stop_upper_us=upper / 1000,
        handoff_us=max(r["seen"] - r["shared_begin"] for r in rows) / 1000,
        recovery_us=max(midpoint(r, "next", h["work_end"]) for r in rows) / 1000,
        or_us=(h["or_end"] - h["or_begin"]) / 1000,
    )


def _device(folder, u, c, plan, profile):
    flags = _groups(folder / "flag.csv")
    events = _groups(folder / "events.csv")
    for op, pause, rep, jitter, seed in plan:
        key = op, pause, rep
        found, rows = next(flags)
        if found != key or any(r["ctas"] != c or r["jitter"] != jitter for r in rows):
            raise ValueError("Flag rows disagree with plan")
        row = dict(op=op, ctas=c, unroll=u, cycles=pause, repeat=rep, jitter=jitter, seed=seed)
        row.update(_timing(rows, u, c))
        if not profile:
            identity, times = next(events)
            if identity != key or [r["rank"] for r in times] != list(range(4)):
                raise ValueError("Missing quiet event or rank")
            minimum = (128 << 20) // (512 * u) - 15 * c
            if any(
                r["ctas"] != c
                or r["jitter"] != jitter
                or r["checks"] < minimum
                or r["polls"] < c
                or not 0 < r["event_ms"] < math.inf
                for r in times
            ):
                raise ValueError("Invalid quiet event")
            row.update(
                ms=max(r["event_ms"] for r in times),
                checks=sum(r["checks"] for r in times),
                polls=sum(r["polls"] for r in times),
            )
        yield row
    if next(flags, None) or next(events, None):
        raise ValueError("Extra trials")


def _links(folder, rows):
    with closing(sqlite3.connect(f"file:{folder}/metrics.sqlite?mode=ro", uri=True)) as db:
        data, spans = t50._traffic(db, folder, requests=len(rows) + 2)
    for row, (a, b, end) in zip(rows, spans[:-2], strict=True):
        windows = [t50._window(data[r, row["op"]], a, end) for r in range(4)]
        info = [t50.half_rate(w, a, b, end) for w in [*windows, t50._sum_links(windows)]]
        errors = [f"{i}={x['link_status']}" for i, x in enumerate(info) if x["link_status"] != "ok"]
        # _zero measures its 450 us window from the end of waitWorkers, not trace start.
        relative = {str(i): [(x - a, y - a, v) for x, y, v in window] for i, window in enumerate(windows)}
        zero = response._zero(relative, b - a)
        if zero is None:
            errors.append("no_silence")
        row.update(
            link_status=",".join(errors) or "ok",
            write_gap_us=(b - a) / 1000,
            t50_us=info[-1].get("t50_ns", math.nan) / 1000,
            zero_us=None if errors else zero / 1000,
            zero_from_request_us=None if errors else (zero + (b - a) / 2) / 1000,
        )


def _measure(root, stage, c, u, choices, config):
    folder = root / stage / f"u{u}-c{c}"
    folder.mkdir(parents=True)
    plan = _plan(stage, c, choices)
    if not plan:
        raise ValueError("Empty plan")
    LOG.info("%s %s trials=%d", stage, folder.name, len(plan))
    with (folder / "plan.txt").open("w") as f:
        for op, cycles, i, jitter, seed in plan:
            f.write(f"{OPS.index(op)} {cycles} {i} {jitter} {seed}\n")
    binary = root / f"u{u}"
    env = dict(os.environ, LD_LIBRARY_PATH=f"{binary}:{os.environ.get('LD_LIBRARY_PATH', '')}")
    profile = stage == "capture"
    cmd = [str(binary / "latency"), "--red", str(folder), str(c), "0" if profile else "-1"]
    if profile:
        cmd = [
            "nsys",
            "profile",
            "--trace=cuda",
            "--sample=none",
            "--cpuctxsw=none",
            "--cuda-event-trace=false",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--cuda-graph-trace=node",
            "--gpu-metrics-devices=cuda-visible",
            f"--gpu-metrics-set=file:{config}",
            "--gpu-metrics-frequency=200000",
            f"--output={folder / 'metrics'}",
            "--export=none",
            "--stats=false",
            *cmd,
        ]
    log = folder / "run.log"
    with log.open("w") as f:
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    if "BITMAP_OUTPUTS_VERIFIED" not in log.read_text().splitlines():
        raise ValueError(f"Missing output verification in {folder}")
    rows = list(_device(folder, u, c, plan, profile))
    if profile:
        if not (folder / "metrics.nsys-rep").stat().st_size:
            raise ValueError(f"Empty Nsys capture in {folder}")
    _write(folder / "trials.csv", rows)
    return rows


def _stats(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["op"], r["ctas"], r["unroll"], r["cycles"]].append(r)
    summary = {}
    for key, items in sorted(groups.items()):
        op, c, u, p = key
        rec = dict(op=op, ctas=c, unroll=u, cycles=p, n=len(items))
        if "ms" in items[0]:
            rec["bus_GBps"] = BUS_MB / median(r["ms"] for r in items)
        for col in (
            "stop_us",
            "stop_upper_us",
            "handoff_us",
            "recovery_us",
            "or_us",
            "t50_us",
            "zero_us",
            "zero_from_request_us",
        ):
            if col in items[0]:
                v = [r[col] for r in items if r[col] is not None and math.isfinite(r[col])]
                rec[col + "_n"] = len(v)
                rec[col + "_p50"] = median(v) if v else None
                rec[col + "_p95"] = _p95(v) if len(v) > 1 else None
        summary[key] = rec
    return summary


def _select(summary, op, c):
    candidates = {u: [r for (o, n, w, _), r in summary.items() if (o, n, w) == (op, c, u)] for u in WIDTHS}
    peaks = {u: max(r["bus_GBps"] for r in values) for u, values in candidates.items()}
    target = RETAIN * min(peaks.values())
    result = {}
    for u, points in candidates.items():
        eligible = [r for r in points if r["bus_GBps"] >= RETAIN * peaks[u]]
        fast = min(eligible, key=lambda r: (r["stop_us_p95"], r["recovery_us_p95"], -r["bus_GBps"], r["cycles"]))
        nearest = min(points, key=lambda r: (abs(r["bus_GBps"] - target), r["stop_us_p95"], r["cycles"]))
        result[u] = dict(target=target, peak=peaks[u], fast=fast["cycles"], matched=nearest["cycles"])
    return result


def _refine(summary, op, c, u, selection):
    by_pause = {p: r["bus_GBps"] for (o, n, w, p), r in summary.items() if (o, n, w) == (op, c, u)}
    target = selection["target"]
    grid = sorted(by_pause)
    more = set()
    for left, right in zip(grid, grid[1:]):
        crosses = (by_pause[left] - target) * (by_pause[right] - target) <= 0
        if crosses or selection["fast"] in (left, right):
            more.update(round((left + (right - left) * i / 4) / 16) * 16 for i in range(1, 4))
        if crosses and by_pause[left] != by_pause[right]:
            # Interpolate event duration rather than throughput between adjacent pauses.
            ratio = (1 / target - 1 / by_pause[left]) / (1 / by_pause[right] - 1 / by_pause[left])
            more.add(round((left + (right - left) * ratio) / 16) * 16)
    if by_pause[grid[-1]] > target:
        more.update((grid[-1] * 3 // 2, grid[-1] * 2, 65536))
    if not more.difference(grid):
        more.add(next(i for i in range(16, 65537, 16) if i not in by_pause))
    return sorted(more.difference(grid))


def _report(root, settings, confirmed, captured=None):
    table = []
    for (op, c, u), chosen in sorted(settings.items()):
        for label, p in (("zero", 0), ("fast", chosen["fast"]), ("matched", chosen["matched"])):
            key = op, c, u, p
            r = confirmed[key]
            bw = r["bus_GBps"]
            ok = label == "zero" or (
                bw >= chosen["peak"] * RETAIN if label == "fast" else abs(bw / chosen["target"] - 1) <= TOLERANCE
            )
            entry = dict(role=label, **r, peak=chosen["peak"], target=chosen["target"], qualified=ok)
            if captured:
                entry.update(
                    {"link_" + k: v for k, v in captured[key].items() if k not in ("op", "ctas", "unroll", "cycles")}
                )
            table.append(entry)
    for row in table:
        group = [r for r in table if (r["op"], r["ctas"], r["role"]) == (row["op"], row["ctas"], row["role"])]
        row["all_widths_qualified"] = len(group) == len(WIDTHS) and all(r["qualified"] for r in group)
    prefix = "" if captured else "device-"
    _write(root / f"{prefix}comparison.csv", table)
    head = [
        f"# {(root / 'device.txt').read_text().strip().upper()} Shared15 V5",
        "",
        "Confirmed quiet BusBW and pause response by workload. Times in µs.",
        "The same cycles can serve more than one role. Only qualified rows meet the holdout bandwidth criterion.",
        "",
        "|Op|CTA|U|Role|Cycles|GB/s|Stop P50|Stop P95|Recovery P95|Qualified|Group OK|T50 P50|Silence P95|Valid silence|",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---:|---:|---|",
    ]
    for r in table:

        def metric(key):
            return "-" if r.get(key) is None else f"{r[key]:.3f}"

        head.append(
            f"|{r['op']}|{r['ctas']}|{r['unroll']}|{r['role']}|{r['cycles']}|{r['bus_GBps']:.2f}|"
            f"{r['stop_us_p50']:.3f}|{r['stop_us_p95']:.3f}|{r['recovery_us_p95']:.3f}|{r['qualified']}|"
            f"{r['all_widths_qualified']}|{metric('link_t50_us_p50')}|{metric('link_zero_us_p95')}|"
            f"{r.get('link_zero_us_n', '-')}/{r.get('link_n', '-')}|"
        )
    (root / f"{prefix}report.md").write_text("\n".join(head) + "\n")
    return table


def _paired(table, confirmed, captured):
    """Compare each width to U8 with the same phase, repeat, seed and request jitter."""
    raw = {}
    for stage, rows in (("confirm", confirmed), ("capture", captured)):
        for r in rows:
            key = (stage, r["op"], r["ctas"], r["unroll"], r["cycles"], r["repeat"])
            if key in raw:
                raise ValueError("Duplicate measurement")
            raw[key] = r
    reference = {(r["op"], r["ctas"], r["role"]): r for r in table if r["unroll"] == 8}
    for row in table:
        if row["unroll"] == 8:
            continue
        op, c, role = row["op"], row["ctas"], row["role"]
        baseline = reference[op, c, role]
        result = dict(
            op=op,
            ctas=c,
            role=role,
            unroll=row["unroll"],
            cycles=row["cycles"],
            reference_cycles=baseline["cycles"],
            all_widths_qualified=row["all_widths_qualified"],
            bus_delta_pct=100 * (row["bus_GBps"] / baseline["bus_GBps"] - 1),
        )
        for stage, fields in (("confirm", ("stop_us", "recovery_us")), ("capture", ("t50_us", "zero_us"))):
            gains = {f: [] for f in fields}
            for i in range(REPEATS[stage]):
                first, second = [
                    raw[stage, op, c, r["unroll"], r["cycles"], OFFSET[stage] + i] for r in (baseline, row)
                ]
                if first["jitter"] != second["jitter"] or first["seed"] != second["seed"]:
                    raise ValueError("Mismatched pair")
                if stage == "capture" and (first["link_status"] != "ok" or second["link_status"] != "ok"):
                    continue
                for f in fields:
                    gains[f].append(first[f] - second[f])
            for f, deltas in gains.items():
                result[f + "_pairs"] = len(deltas)
                result[f + "_gain_p50"] = median(deltas) if deltas else None
                result[f + "_wins"] = sum(x > 0 for x in deltas)
        yield result


def _run(root, config):
    tune = []
    settings = {}
    summary = {}
    for index, stage in enumerate(REPEATS):
        rows = []
        for c in range(1, 5):
            order = list(WIDTHS)
            offset = (c + index - 1) % 4
            for u in order[offset:] + order[:offset]:
                if stage == "coarse":
                    points = {o: _grid(u, c, o) for o in OPS}
                elif stage == "refine":
                    points = {o: _refine(summary, o, c, u, settings[o, c, u]) for o in OPS}
                else:
                    points = {o: sorted({0, settings[o, c, u]["fast"], settings[o, c, u]["matched"]}) for o in OPS}
                rows.extend(_measure(root, stage, c, u, points, config))
        _write(root / f"{stage}.csv", rows)
        if stage in ("coarse", "refine"):
            tune.extend(rows)
            summary = _stats(tune)
            settings = {(o, c, u): v for o in OPS for c in range(1, 5) for u, v in _select(summary, o, c).items()}
            _write(root / "tuning.csv", list(summary.values()))
            _write(root / "settings.csv", [dict(op=o, ctas=c, unroll=u, **v) for (o, c, u), v in settings.items()])
        elif stage == "confirm":
            confirmed = _stats(rows)
            _report(root, settings, confirmed)
        LOG.info("COMPLETE %s", stage)
    with (root / "evidence.sha256").open("w") as f:
        for path in sorted(root.glob("*/u*-c*/*")):
            if path.is_file() and path.name != "profile.log":
                digest = hashlib.sha256()
                with path.open("rb") as data:
                    for chunk in iter(lambda: data.read(1 << 20), b""):
                        digest.update(chunk)
                f.write(f"{digest.hexdigest()}  {path.relative_to(root)}\n")


def _post(root):
    """Rebuild all selected points from verified raw trials and include both profiling guards."""
    with (root / "settings.csv").open() as f:
        settings = {
            (r["op"], int(r["ctas"]), int(r["unroll"])): dict(
                fast=int(r["fast"]), matched=int(r["matched"]), peak=float(r["peak"]), target=float(r["target"])
            )
            for r in csv.DictReader(f)
        }
    confirmed = []
    captured = []
    for c in range(1, 5):
        for u in WIDTHS:
            points = {o: {0, settings[o, c, u]["fast"], settings[o, c, u]["matched"]} for o in OPS}
            for stage in ("confirm", "capture"):
                folder = root / stage / f"u{u}-c{c}"
                plan = _plan(stage, c, points)
                rows = list(_device(folder, u, c, plan, stage == "capture"))
                if stage == "confirm":
                    confirmed.extend(rows)
                    continue
                shutil.copyfile(folder / "run.log", folder / "profile.log")
                subprocess.run(
                    [
                        "nsys",
                        "export",
                        "--type",
                        "sqlite",
                        "--force-overwrite=true",
                        f"--tables={TABLES}",
                        "--output",
                        str(folder / "metrics.sqlite"),
                        str(folder / "metrics.nsys-rep"),
                    ],
                    check=True,
                )
                _links(folder, rows)
                captured.extend(rows)
    _write(root / "links.csv", captured)
    table = _report(root, settings, _stats(confirmed), _stats(captured))
    _write(root / "vs-u8.csv", list(_paired(table, confirmed, captured)))
    invalid = sum(r["link_status"] != "ok" for r in captured)
    if invalid:
        LOG.warning("Incomplete link samples: %d / %d. Check links.csv", invalid, len(captured))
    if not any(r["link_status"] == "ok" for r in captured):
        raise ValueError("No usable link metrics")


def main(phase: str, root: Path, config: Path) -> None:
    """Run calibration and validation on GPUs or analyze saved measurements on CPUs."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if phase == "gpu":
        _run(root, config)
    elif phase == "post":
        _post(root)
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
