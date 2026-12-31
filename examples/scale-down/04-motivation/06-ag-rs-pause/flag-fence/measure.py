# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paired Shared15 V5 measurements. Use pre_write as the origin in all three arms."""

import csv
import logging
import math
import random
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from itertools import islice
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "unroll"))
import sweep  # noqa: E402


LOG = logging.getLogger(__name__)
CYCLES = (0, 768, 512, 576)
STAGES = {"primary": CYCLES[:2], "knee": CYCLES[2:], "diagnostic": (0,), "capture": CYCLES}
NORMAL = ("primary", "knee")
LATENCIES = ("local", "group", "observe", "before_or", "after_or", "foreground", "recovery")


def _plan(stage):
    for i in range(16 if stage == "capture" else 32):
        rep = 4000 + i if stage == "capture" else i
        rng = random.Random(20261229 + rep)
        jitter, seed = rng.randint(250000, 300000), rng.getrandbits(32)
        choices = [(p, c) for c in STAGES[stage] for p in (range(1) if stage == "diagnostic" else range(3))]
        rng.shuffle(choices)
        for path, cycles in choices:
            yield path, cycles, rep, jitter, seed


def _encode(stage):
    return "".join(" ".join(map(str, point)) + "\n" for point in _plan(stage))


def _run(root, stage):
    folder = root / stage
    folder.mkdir()
    (folder / "plan.txt").write_text(_encode(stage))
    arg = {"capture": "0", "diagnostic": "-2"}.get(stage, "-1")
    command = [str(root / "u8/latency"), "--red", str(folder), "4", arg]
    if stage == "capture":
        command = [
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
            f"--gpu-metrics-set=file:{HERE.parent / 'gb200.config'}",
            "--gpu-metrics-frequency=200000",
            f"--output={folder / 'metrics'}",
            "--export=none",
            "--stats=false",
            *command,
        ]
    LOG.info("START %s %s", stage, " ".join(command))
    with (folder / "run.log").open("x") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def _take(reader, n, point):
    path, cycles, rep, jitter, _ = point
    rows = []
    for r in islice(reader, n):
        if r.pop("mode") != "shared15-v5" or r.pop("op") != "ag":
            raise ValueError("Wrong mode")
        row = {k: float(v) if k == "event_ms" else int(v) for k, v in r.items()}
        if (row["path"], row["cycles"], row["repeat"], row["jitter"], row["ctas"]) != (path, cycles, rep, jitter, 4):
            raise ValueError("Plan mismatch")
        rows.append(row)
    if len(rows) != n:
        raise ValueError("Missing samples")
    return rows


def _timing(rows, *, gpus=4, ctas=4, worker_warps=15):
    # Reuse coverage, cursor, pause, clock and output-order checks. Discard the old midpoint stop.
    workers = ctas * worker_warps
    checked = sweep._timing(rows, 8, ctas, gpus=gpus, worker_warps=worker_warps)
    h = rows[0]
    pre = h["pre_write"]
    obs, post, start = h["observed"], h["post_write"], h["or_begin"]
    if not pre <= obs <= start or (not pre <= post <= h["work_begin"] if h["path"] else post != 0):
        raise ValueError("Bad publication markers")
    if any((r["observed"], r["post_write"]) != (obs, post) for r in rows):
        raise ValueError("Inconsistent publication markers")

    def lower(r):
        return min(r["pre_lo"], r["post_lo"])

    def upper(r):
        return max(r["pre_hi"], r["post_hi"])

    for r in rows:
        if r["shared_begin"] > r["seen"] or r["seen"] + upper(r) < pre:
            raise ValueError("Bad worker transition")
        if r["rank"] == 0 and (lower(r) or upper(r)):
            raise ValueError("Bad local clock")
    local = max(r["seen"] for r in rows[:workers])
    group = max((r["seen"] - pre) + (lower(r) + upper(r)) / 2 for r in rows)
    return dict(
        pre_write=pre,
        work_begin=h["work_begin"],
        work_end=h["work_end"],
        store=(post - pre) / 1000 if post else None,
        post_to_observe=(obs - post) / 1000 if post else None,
        observe=(obs - pre) / 1000,
        observe_to_or=(start - obs) / 1000,
        before_or=(start - pre) / 1000,
        or_interval=checked["or_us"],
        after_or=(local - start) / 1000,
        local=(local - pre) / 1000,
        group=group / 1000,
        group_lo=max(r["seen"] - pre + lower(r) for r in rows) / 1000,
        group_hi=checked["stop_upper_us"],
        foreground=(h["work_begin"] - pre) / 1000,
        recovery=checked["recovery_us"],
        clear_to_and=(h["and_begin"] - h["work_end"]) / 1000,
        resume_margin_lo=min(r["resume"] - h["work_end"] + lower(r) for r in rows) / 1000,
        **{f"cta{b}": (rows[b]["shared_begin"] - pre) / 1000 for b in range(ctas)},
        last_issue=(max(r["last"] for r in rows[:workers]) - pre) / 1000,
        handoff=max(r["seen"] - r["shared_begin"] for r in rows[:workers]) / 1000,
    )


def _trials(root, stage):
    folder = root / stage
    if (folder / "plan.txt").read_text() != _encode(stage):
        raise ValueError("Unexpected plan")
    if "BITMAP_OUTPUTS_VERIFIED" not in (folder / "run.log").read_text(errors="replace").splitlines():
        raise ValueError("Missing output verification")
    previous = 0
    with (folder / "flag.csv").open() as f, (folder / "events.csv").open() as e:
        flags, events = csv.DictReader(f), csv.DictReader(e)
        for path, cyc, rep, jitter, seed in _plan(stage):
            ids = [2 * rep + (rep // 2 + i) % 2 for i in range(2)] if stage == "diagnostic" else [rep]
            for idx in ids:
                point = path, cyc, idx, jitter, seed
                row = dict(arm="ABC"[path], cycles=cyc, repeat=idx, jitter=jitter, seed=seed)
                row.update(_timing(_take(flags, 240, point)))
                if row["pre_write"] <= previous:
                    raise ValueError("Non-monotone trials")
                previous = row["pre_write"]
                if stage in NORMAL:
                    ranks = _take(events, 4, point)
                    if [r["rank"] for r in ranks] != list(range(4)) or any(
                        r["checks"] < 32768 - 60 or r["polls"] < 4 or not 0 < r["event_ms"] < math.inf for r in ranks
                    ):
                        raise ValueError("Invalid quiet replay")
                    row["ms"] = max(r["event_ms"] for r in ranks)
                yield row
        if next(flags, None) or next(events, None):
            raise ValueError("Extra trial")


def _diagnostic(root):
    with (root / "diagnostic/brackets.csv").open() as f:
        records = list(csv.DictReader(f))
    times = {(int(r["loaded"]), int(r["repeat"]), int(r["write"])): float(r["elapsed_us"]) for r in records}
    if len(times) != len(records) or len(times) != 128 or any(not 0 <= x < math.inf for x in times.values()):
        raise ValueError("Invalid event controls")
    for load in (0, 1):
        pairs = [(times[load, i, 0], times[load, i, 1]) for i in range(32)]
        yield dict(
            loaded=load,
            n=len(pairs),
            empty_us=median(a for a, b in pairs),
            write_us=median(b for a, b in pairs),
            paired_us=median(b - a for a, b in pairs),
            paired_p95=sweep._p95([b - a for a, b in pairs]),
        )


def _summaries(rows, cycles):
    for c in cycles:
        for arm in "ABC":
            group = [r for r in rows if r["cycles"] == c and r["arm"] == arm]
            bw = sweep.BUS_MB / median(r["ms"] for r in group)
            if arm == "A":
                reference = bw
            result = dict(
                cycles=c,
                arm=arm,
                n=len(group),
                bus_GBps=bw,
                retention_pct=100 * bw / reference,
                within_10=sum(r["local"] < 10 for r in group),
                min_resume_margin=min(r["resume_margin_lo"] for r in group),
            )
            for field in (
                *LATENCIES,
                "store",
                "post_to_observe",
                "observe_to_or",
                "or_interval",
                "group_lo",
                "group_hi",
                "clear_to_and",
                "handoff",
                "last_issue",
                "cta0",
                "cta1",
                "cta2",
                "cta3",
            ):
                v = [r[field] for r in group if r[field] is not None]
                result[field + "_p50"] = median(v) if v else None
                result[field + "_p95"] = sweep._p95(v) if v else None
            yield result


def _pairs(rows, cycles):
    by_key = {(r["cycles"], r["arm"], r["repeat"]): r for r in rows}
    for c in cycles:
        for a, b in ("AB", "AC", "BC"):
            pairs = [(by_key[c, a, i], by_key[c, b, i]) for i in range(32)]
            if any((x["seed"], x["jitter"]) != (y["seed"], y["jitter"]) for x, y in pairs):
                raise ValueError("Unmatched repeats")
            result = dict(cycles=c, gain=f"{a}-{b}", pairs=len(pairs))
            for field in LATENCIES:
                v = [x[field] - y[field] for x, y in pairs]
                result[field + "_p50"] = median(v)
                result[field + "_p95"] = sweep._p95(v)
                result[field + "_wins"] = sum(t > 0 for t in v)
            yield result


def _rx(bins, end):
    """Return baseline, recovery and signed start of sustained silence in a pre_write-relative window."""

    def rates(a, b):
        return [v for x, y, v in bins if a <= x < y <= b and 2500 <= y - x <= 7500]

    pre = rates(-100000, -10000)
    if len(pre) < 10 or median(pre) <= 0:
        return None, None, "baseline"
    base = median(pre)
    after = rates(50000 + end, 150000 + end)
    if len(after) < 6 or median(after) < 0.5 * base:
        return base, None, "recovery"
    stop = last = None
    for x, y, v in bins:
        if y <= -10000 or x >= 450000:
            continue
        if not 2500 <= y - x <= 7500 or (x > -10000 if last is None else last != x):
            return base, None, "gap"
        last = y
        if v:
            stop = None
        elif stop is None:
            stop = x
    if last is None or last < 450000 or stop is None or stop > 435000:
        return base, None, "silence"
    return base, stop, "ok"


def _extract(root, rows):
    folder = root / "capture"
    shutil.copyfile(folder / "run.log", folder / "profile.log")
    subprocess.run(
        [
            "nsys",
            "export",
            "--type",
            "sqlite",
            f"--tables={sweep.TABLES}",
            "--output",
            str(folder / "metrics.sqlite"),
            str(folder / "metrics.nsys-rep"),
        ],
        check=True,
    )
    with closing(sqlite3.connect(f"file:{folder}/metrics.sqlite?mode=ro", uri=True)) as db:
        data, spans = sweep.t50._traffic(db, folder, requests=len(rows) + 2)
    with (root / "rx.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "rank", "start_ns", "end_ns", "GBps"])
        markers = []
        for i, (r, (wait_end, fg, end)) in enumerate(zip(rows, spans[:-2], strict=True)):
            origin = fg - (r["work_begin"] - r["pre_write"])
            residual = (end - fg) - (r["work_end"] - r["work_begin"])
            markers.append(
                dict(
                    trial=i,
                    pre_write=r["pre_write"],
                    wait_end=wait_end,
                    fg=fg,
                    end=end,
                    estimated_origin=origin,
                    residual_ns=residual,
                )
            )
            for rank in range(4):
                for a, b, v in sweep.t50._window(data[rank, "ag"], origin, end):
                    w.writerow([i, rank, a - origin, b - origin, v])
        sweep._write(root / "alignment.csv", markers)


def _links(root, rows):
    with (root / "alignment.csv").open() as f:
        markers = list(csv.DictReader(f))
    bins = [[[] for _ in range(4)] for _ in rows]
    with (root / "rx.csv").open() as f:
        for r in csv.DictReader(f):
            bins[int(r["trial"])][int(r["rank"])].append((int(r["start_ns"]), int(r["end_ns"]), float(r["GBps"])))
    for i, (row, marker) in enumerate(zip(rows, markers, strict=True)):
        m = {k: int(v) for k, v in marker.items()}
        if m["trial"] != i or m["pre_write"] != row["pre_write"]:
            raise ValueError("Trace order mismatch")
        origin = m["estimated_origin"]
        info = [_rx(window, m["end"] - origin) for window in bins[i]]
        errors = [f"{rank}-{status}" for rank, (_, _, status) in enumerate(info) if status != "ok"]
        if abs(m["residual_ns"]) > 5000:
            errors.append("alignment")
        row.update(
            wait_exit_us=(m["wait_end"] - origin) / 1000,
            exit_to_fg_us=(m["fg"] - m["wait_end"]) / 1000,
            alignment_us=m["residual_ns"] / 1000,
            status=",".join(errors) or "ok",
            silence_us=None if errors else max(z for _, z, _ in info) / 1000,
            **{f"rx{rank}": v for rank, (v, _, _) in enumerate(info)},
        )
        row["rx_mean"] = None if any(v is None for v, _, _ in info) else sum(v for v, _, _ in info) / 4
    for c in CYCLES:
        for arm in "ABC":
            group = [r for r in rows if (r["cycles"], r["arm"]) == (c, arm)]
            summary = dict(cycles=c, arm=arm, n=len(group))
            for key in (
                "rx_mean",
                "rx0",
                "rx1",
                "rx2",
                "rx3",
                "wait_exit_us",
                "exit_to_fg_us",
                "alignment_us",
                "silence_us",
            ):
                v = [r[key] for r in group if r[key] is not None]
                summary[key + "_n"] = len(v)
                summary[key + "_p50"] = median(v) if v else None
                summary[key + "_p95"] = sweep._p95(v) if len(v) > 1 else None
            yield summary


def main(root: Path, *, run: bool) -> None:
    """Run on GB200 or recompute from the verified ZIP with no GPU or profiler."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    normal = []
    for stage in STAGES:
        if run:
            _run(root, stage)
        rows = list(_trials(root, stage))
        if stage in NORMAL:
            normal.extend(rows)
            cycles = sorted({r["cycles"] for r in normal})
            sweep._write(root / "trials.csv", normal)
            sweep._write(root / "summary.csv", list(_summaries(normal, cycles)))
            sweep._write(root / "paired.csv", list(_pairs(normal, cycles)))
        elif stage == "diagnostic":
            sweep._write(root / "costs.csv", list(_diagnostic(root)))
        else:
            if run:
                _extract(root, rows)
            summary = list(_links(root, rows))
            sweep._write(root / "links.csv", rows)
            sweep._write(root / "link-summary.csv", summary)
            if any(not r["silence_us_n"] for r in summary):
                raise ValueError("Missing usable link group, inspect links.csv")
        LOG.info("VERIFIED %s trials=%d", stage, len(rows))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("run", "analyze"):
        raise SystemExit("Usage: measure.py run|analyze RUN")
    main(Path(sys.argv[2]).resolve(), run=sys.argv[1] == "run")
