# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Summarize paired trials. The independent unit is a complete graph replay."""

import argparse
import csv
import math
import random
from itertools import groupby, product
from pathlib import Path
from statistics import median, quantiles


DELAYS = (0, 512, 1536, 2816, 5632, 8192, 16384)
MODES = ("poll", "exit")
OPS = ("ag", "rs")
REPEATS = 60
SMOKE_MODES = ("poll", "continuous", "periodic")
SMOKE_DELAYS = (0, 2816, 8192, 16384)
SMOKE_REPEATS = 12
WARPS = 16
TILES = 2048


def _check_coverage(rows: list[dict], gpus: int, workers: int = WARPS) -> None:
    if (
        gpus not in (4, 8)
        or len(rows) != gpus * workers
        or {(r["rank"], r["warp"]) for r in rows} != set(product(range(gpus), range(workers)))
    ):
        raise ValueError("Incomplete rank/warp coverage")


def trial(rows: list[dict], *, gpus: int = 8) -> dict:
    """Bracket timestamps on the requesting GPU. Never subtract raw clocks on two GPUs."""
    head = rows[0]
    t0 = head["set_ns"]
    _check_coverage(rows, gpus)
    common = ("set_ns", "all_ack_ns", "clear_ns", "jitter", "set_return_ns", "clear_return_ns")
    if not t0 <= head["set_return_ns"] <= head["all_ack_ns"] <= head["clear_ns"] - 25000:
        raise ValueError("Invalid request or release order")
    if any(
        any(r[k] != head[k] for k in common)
        or not (
            r["total"] == r["completed"] == TILES
            and 0 < r["checkpoint"] == r["resumed_tile"] < TILES
            and 0 < r["first_ns"] <= r["last_ns"] <= r["seen_ns"] < r["resume_ns"] <= r["next_ns"]
        )
        for r in rows
    ):
        raise ValueError("Incorrect tile, timestamp or replay identity")

    def limits(row: dict, field: str) -> tuple[int, int]:
        base = row[field] - t0
        lo, hi = min(row["pre_lo"], row["post_lo"]), max(row["pre_hi"], row["post_hi"])
        if lo > hi or row["seen_ns"] + hi < t0 or row["seen_ns"] + lo > head["all_ack_ns"]:
            raise ValueError("Calibration inconsistent with causality")
        return base + lo, base + hi

    record = dict(jitter=head["jitter"], all_ack_ns=head["all_ack_ns"] - t0, or_issue_ns=head["set_return_ns"] - t0)
    for name, field in (("stop", "seen_ns"), ("issue_tail", "last_ns"), ("exit", "end_ns")):
        if name == "exit" and head["mode"] != "exit":
            continue
        values = [limits(row, field) for row in rows]
        for suffix, latency in (
            ("_lo", max(lo for lo, hi in values)),
            ("_hi", max(hi for lo, hi in values)),
            ("", max((lo + hi) / 2 for lo, hi in values)),
        ):
            record[f"{name}{suffix}_ns"] = max(0, latency)
    record["local_stop_ns"] = max(r["seen_ns"] for r in rows if r["rank"] == 0) - t0
    record["remote_stop_ns"] = max(sum(limits(r, "seen_ns")) / 2 for r in rows if r["rank"] != 0)
    # Subtract absolute GPU timestamps as integers before introducing a float.
    # At ~1.8e18 ns a double cannot resolve individual timer ticks.
    clear_delay = head["clear_ns"] - t0
    record["resume_ns"] = max(sum(limits(r, "next_ns")) for r in rows) / 2 - clear_delay
    record["clock_span_ns"] = max(max(r["pre_hi"], r["post_hi"]) - min(r["pre_lo"], r["post_lo"]) for r in rows)
    return record


def _write(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in records for k in row)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


def _interval(values):
    rng = random.Random(20261228)
    dist = sorted(median(rng.choices(values, k=len(values))) for _ in range(2000))
    return median(values), dist[49], dist[1949]


def _quiet(rows: list[dict], *, gpus: int) -> dict:
    _check_coverage(rows, gpus)
    spans = {(r["rank"], r["start_ns"], r["end_ns"]) for r in rows}
    if len(spans) != gpus or any(not 0 < start < end for _, start, end in spans):
        raise ValueError("Inconsistent untriggered Plan duration")
    for row in rows:
        if row["mode"] == "clock":
            if row["reads"]:
                raise ValueError("Clock control read bitmap")
        elif row["reads"] < TILES or (
            (row["mode"] not in ("continuous", "periodic") or not row["cycles"]) and row["reads"] != TILES
        ):
            raise ValueError("Unexpected untriggered bitmap read count")
    duration = max(end - start for _, start, end in spans)
    return dict(
        quiet_ns=duration,
        shard_GBps=TILES * WARPS * 4096 / duration,
        reads_per_tile=sum(r["reads"] for r in rows) / (len(rows) * TILES),
    )


def _load(path: Path, *, gpus: int, quiet: bool) -> dict:
    trials = {}
    with path.open(newline="") as f:

        def convert(r):
            return {k: v if k in ("op", "mode") else int(v) for k, v in r.items()}

        for key, group in groupby(
            map(convert, csv.DictReader(f)), lambda r: (r["mode"], r["op"], r["cycles"], r["repeat"])
        ):
            if key in trials:
                raise ValueError("Duplicate trial")
            trials[key] = (_quiet if quiet else trial)(list(group), gpus=gpus)
    return trials


def analyze(directory: Path, *, smoke_gpus: int | None = None) -> None:
    """Validate every row before publishing per-trial and paired quantiles."""
    modes, delays, repeats = MODES, DELAYS, REPEATS
    trials = _load(directory / "warps.csv", gpus=smoke_gpus or 8, quiet=False)
    if smoke_gpus is not None:
        modes, delays, repeats = SMOKE_MODES, SMOKE_DELAYS, SMOKE_REPEATS
        quiet = _load(directory / "quiet.csv", gpus=smoke_gpus, quiet=True)
        if quiet.keys() != trials.keys():
            raise ValueError("Missing untriggered control")
        for key, result in trials.items():
            result.update(quiet[key])
    if trials.keys() != set(product(modes, OPS, delays, range(repeats))):
        raise ValueError("Incomplete or unexpected matrix")
    records = [dict(mode=m, op=o, cycles=c, repeat=i, **r) for (m, o, c, i), r in trials.items()]
    summary = []
    effects = []
    for mode, cycles in product(modes, delays):
        for op in OPS:
            obs = [trials[mode, op, cycles, i] for i in range(repeats)]
            row = dict(mode=mode, op=op, cycles=cycles, n=repeats)
            for k in obs[0]:
                values = [r[k] for r in obs]
                row[k + "_p50"] = median(values)
                row[k + "_p95"] = quantiles(values, n=100, method="inclusive")[94]
            summary.append(row)
            if smoke_gpus is not None and mode != "poll":
                baseline = [trials["poll", op, cycles, i] for i in range(repeats)]
                if any(x["jitter"] != y["jitter"] for x, y in zip(obs, baseline)):
                    raise ValueError("Policy jitter mismatch")
                for metric in ("stop_ns", "issue_tail_ns", "all_ack_ns", "resume_ns", "quiet_ns"):
                    delta = [x[metric] - y[metric] for x, y in zip(obs, baseline)]
                    effects.append(
                        dict(
                            mode=mode,
                            op=op,
                            cycles=cycles,
                            metric=metric,
                            contrast="minus_poll",
                            median_ns=median(delta),
                            faster_pairs=sum(d < 0 for d in delta),
                            n=repeats,
                        )
                    )
        if any(
            trials[mode, "ag", cycles, i]["jitter"] != trials[mode, "rs", cycles, i]["jitter"] for i in range(repeats)
        ):
            raise ValueError("AG/RS jitter mismatch")
        if smoke_gpus is not None:
            continue
        for metric in ("stop_ns", "issue_tail_ns", "all_ack_ns"):

            def values(op, c):
                return [trials[mode, op, c, i][metric] for i in range(REPEATS)]

            ag, rs = values("ag", cycles), values("rs", cycles)
            a0, r0 = values("ag", 0), values("rs", 0)
            for contrast, samples in (
                ("ag_minus_0", [x - y for x, y in zip(ag, a0)]),
                ("rs_minus_0", [x - y for x, y in zip(rs, r0)]),
                ("ag_minus_rs", [x - y for x, y in zip(ag, rs)]),
                ("interaction", [(x - y) - (u - v) for x, y, u, v in zip(ag, a0, rs, r0)]),
            ):
                center, lo, hi = _interval(samples)
                effects.append(
                    dict(
                        mode=mode,
                        cycles=cycles,
                        metric=metric,
                        contrast=contrast,
                        median_ns=center,
                        bootstrap_low_ns=lo,
                        bootstrap_high_ns=hi,
                    )
                )
    _write(directory / "trials.csv", records)
    _write(directory / "summary.csv", summary)
    _write(directory / "effects.csv", effects)


def analyze_cost(directory: Path) -> None:
    """Compare adjacent read policies within each matched replay round."""
    modes = ("clock", "local", "acquire", "full")
    trials = _load(directory / "cost.csv", gpus=4, quiet=True)
    if trials.keys() != set(product(modes, OPS, SMOKE_DELAYS, range(SMOKE_REPEATS))):
        raise ValueError("Incomplete cost matrix")
    records, summary = [], []
    for op, cycles in product(OPS, SMOKE_DELAYS):
        previous = []
        for mode in modes:
            times = [trials[mode, op, cycles, i]["quiet_ns"] for i in range(SMOKE_REPEATS)]
            deltas = [t - p for t, p in zip(times, previous or times)]
            for i, (duration, delta) in enumerate(zip(times, deltas)):
                records.append(dict(mode=mode, op=op, cycles=cycles, repeat=i, quiet_ns=duration, delta_ns=delta))
            summary.append(
                dict(
                    mode=mode,
                    op=op,
                    cycles=cycles,
                    n=len(times),
                    plan_ms=median(times) / 1e6,
                    plan_p95_ms=quantiles(times, n=100, method="inclusive")[94] / 1e6,
                    ns_per_step=median(times) / TILES,
                    added_ns_per_step=median(deltas) / TILES,
                )
            )
            previous = times
    _write(directory / "trials.csv", records)
    _write(directory / "summary.csv", summary)


def analyze_baseline(directory: Path, *, fence: bool = False) -> None:
    """Compare per-replay maximum rank-local CUDA Event spans."""
    modes = ("v0", "v1", "v2", "v3", "v4") if fence else ("raw", "clock", "clock64gap", "full", "full64gap")
    repeats = REPEATS if fence else SMOKE_REPEATS
    observations = {}
    with (directory / "events.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            mode = row["mode"]
            key = mode, row["op"], int(row["cycles"]), int(row["repeat"]), int(row["rank"])
            ms = float(row["event_ms"])
            raw = mode == modes[0]
            abort = 0 if raw or fence else TILES // 64 if mode.endswith("64gap") else TILES
            reads = int(row["bitmap_reads"])
            if fence and not raw:
                valid_reads = reads == TILES if key[2] == 0 else reads >= TILES
            else:
                valid_reads = reads == (TILES if mode.startswith("full") else 0)
            if (
                key in observations
                or not math.isfinite(ms)
                or ms <= 0
                or int(row["abort_reads"]) != abort
                or not valid_reads
                or (int(row["plan_ns"]) != 0 if raw else int(row["plan_ns"]) <= 0)
            ):
                raise ValueError("Invalid event or control path")
            observations[key] = ms
    if observations.keys() != set(product(modes, OPS, SMOKE_DELAYS, range(repeats), range(4))):
        raise ValueError("Incomplete event matrix")
    records, summary = [], []
    for op, cycles in product(OPS, SMOKE_DELAYS):
        times = {}
        for index, mode in enumerate(modes):
            if fence:
                reference = modes[max(0, index - 1)]
            else:
                reference = mode.removesuffix("64gap") if mode.endswith("64gap") else "raw"
            times[mode] = [max(observations[mode, op, cycles, i, rank] for rank in range(4)) for i in range(repeats)]
            delta = [a - b for a, b in zip(times[mode], times[reference])]
            for i, ms in enumerate(times[mode]):
                records.append(
                    dict(
                        mode=mode, op=op, cycles=cycles, repeat=i, event_ms=ms, reference=reference, delta_ms=delta[i]
                    )
                )
            center = median(times[mode])
            summary.append(
                dict(
                    mode=mode,
                    op=op,
                    cycles=cycles,
                    n=repeats,
                    event_ms=center,
                    us_per_step=center * 1000 / TILES,
                    shard_GBps=TILES * WARPS * 4096 / (center * 1e6),
                    reference=reference,
                    paired_delta_us_per_step=median(delta) * 1000 / TILES,
                    faster_pairs=sum(x < 0 for x in delta),
                )
            )
    _write(directory / "trials.csv", records)
    _write(directory / "summary.csv", summary)


def flag_trial(rows: list[dict], *, fence: bool = False, sweep_workers: int | None = None) -> dict:
    """Bound the group last issue and last observed pause relative to the GPU 0 write."""
    _check_coverage(rows, 4, sweep_workers or WARPS)
    h = rows[0]
    common = ("pre_write", "work_begin", "work_end", "or_begin", "or_end", "and_begin", "and_end", "jitter")
    if not 0 < h["pre_write"] <= h["work_begin"] <= h["work_end"] - 500_000:
        raise ValueError("Bad stream timestamps")
    if h["or_begin"] and not (
        h["pre_write"] <= h["or_begin"] <= h["or_end"] <= h["and_begin"] <= h["and_end"]
        and h["work_end"] <= h["and_begin"]
    ):
        raise ValueError("Bad publication order")
    observed = []
    for r in rows:
        tiles = 1 + (TILES * WARPS - 1 - r["warp"]) // sweep_workers if sweep_workers else TILES
        if (
            any(r[k] != h[k] for k in common)
            or r["completed"] != tiles
            or r["reads"] < tiles - int(sweep_workers is not None)
            or r["abort_reads"]
            or r["pre_lo"] > r["pre_hi"]
            or r["post_lo"] > r["post_hi"]
        ):
            raise ValueError("Bad flag replay or calibration")
        if not r["seen"]:
            continue
        if not (0 < r["last"] <= r["seen"] < r["resume"] <= r["next"] and 0 < r["tile"] == r["resumed_tile"] < tiles):
            raise ValueError("Bad flag checkpoint")
        observed.append(r)
    result = dict(observed=len(observed), status="miss")
    if not h["or_begin"] or len(observed) != len(rows):
        return result

    # Use integer differences before converting epoch-scale timers to floats.
    t0 = h["pre_write"]
    width = min(h["work_begin"], h["or_begin"]) - t0
    result["write_span_ns"] = width
    result["publish_ns"] = h["or_begin"] - t0 - width / 2

    def bounds(row: dict, field: str) -> tuple[int, int]:
        dt = row[field] - t0
        return dt + min(row["pre_lo"], row["post_lo"]), dt + max(row["pre_hi"], row["post_hi"])

    if any(bounds(r, "seen")[1] < 0 for r in rows):
        raise ValueError("Clock calibration violates causality")
    if any(bounds(r, "resume")[1] < h["work_end"] - t0 for r in rows):
        if fence:
            result["status"] = "early_resume"
            return result
        raise ValueError("Clock calibration violates causality")
    if fence:
        result["and_to_next_ns"] = max(sum(bounds(r, "next")) for r in rows) / 2 - (h["and_begin"] - t0)
    for field, metric in (("last", "issue_tail"), ("seen", "stop")):
        spans = [bounds(r, field) for r in rows]
        result[metric + "_lo_ns"] = max(0, max(lo for lo, hi in spans) - width)
        result[metric + "_hi_ns"] = max(0, max(hi for lo, hi in spans))
        result[metric + "_ns"] = max(0, (max(lo + hi for lo, hi in spans) - width) / 2)
    result["status"] = "ok" if result["stop_hi_ns"] < h["work_end"] - t0 else "uncertain_or_late"
    return result


def analyze_flag(directory: Path, *, fence: bool = False) -> None:
    """Keep missed or late requests in the denominator and separate from latency samples."""
    trials = {}
    with (directory / "flag.csv").open(newline="") as f:
        rows = ({k: v if k == "op" else int(v) for k, v in r.items()} for r in csv.DictReader(f))
        for key, group in groupby(rows, lambda r: (r["op"], r["cycles"], r["repeat"])):
            if key in trials:
                raise ValueError("Duplicate flag trial")
            trials[key] = flag_trial(list(group), fence=fence)
    if trials.keys() != set(product(OPS, SMOKE_DELAYS, range(REPEATS))):
        raise ValueError("Incomplete flag matrix")
    _write(directory / "trials.csv", [dict(op=o, cycles=c, repeat=i, **v) for (o, c, i), v in trials.items()])
    summary = []
    for op, cycles in product(OPS, SMOKE_DELAYS):
        group = [trials[op, cycles, i] for i in range(REPEATS)]
        valid = [r for r in group if r["status"] == "ok"]
        row = dict(
            op=op,
            cycles=cycles,
            n=REPEATS,
            valid=len(valid),
            miss=sum(r["status"] == "miss" for r in group),
            uncertain_or_late=sum(r["status"] == "uncertain_or_late" for r in group),
        )
        if fence:
            row["early_resume"] = sum(r["status"] == "early_resume" for r in group)
        if valid:
            for k in (
                "issue_tail_ns",
                "issue_tail_lo_ns",
                "issue_tail_hi_ns",
                "stop_ns",
                "stop_lo_ns",
                "stop_hi_ns",
                "write_span_ns",
                "publish_ns",
                *(("and_to_next_ns",) if fence else ()),
            ):
                values = [r[k] for r in valid]
                row[k + "_p50"] = median(values)
                if len(values) > 1:
                    row[k + "_p95"] = quantiles(values, n=100, method="inclusive")[94]
        summary.append(row)
    _write(directory / "summary.csv", summary)


def analyze_fence(directory: Path) -> None:
    """Join quiet bandwidth with the corresponding notification outcomes."""
    analyze_baseline(directory, fence=True)
    with (directory / "summary.csv").open(newline="") as f:
        summary = list(csv.DictReader(f))
    for mode in ("v1", "v2", "v3", "v4"):
        path = directory / mode
        analyze_flag(path, fence=True)
        with (path / "summary.csv").open(newline="") as f:
            metrics = {(r["op"], r["cycles"]): r for r in csv.DictReader(f)}
        for row in summary:
            if row["mode"] == mode:
                row.update(metrics[row["op"], row["cycles"]])
    _write(directory / "summary.csv", summary)


SWEEP_REPEATS = 30
SWEEP_DELAYS = (0, 16384)
SWEEP_GATES = tuple(f"{layout}-v{v}" for layout in ("direct16", "direct15", "shared15") for v in range(1, 5))
SWEEP_MODES = ("raw16", "raw15", "clock15", "static15", *SWEEP_GATES)


def _sweep_workers(mode: str, ctas: int) -> int:
    return ctas * (16 if mode.split("-")[0].endswith("16") else 15)


def _sweep_events(rows: list[dict], mode: str, ctas: int, cycles: int) -> dict:
    if sorted(int(r["rank"]) for r in rows) != list(range(4)):
        raise ValueError("Missing or duplicate rank")
    workers = _sweep_workers(mode, ctas)
    minimum = TILES * WARPS - workers
    times = []
    polls = []
    checks = []
    for row in rows:
        ms = float(row["event_ms"])
        reads, controller = int(row["checks"]), int(row["polls"])
        if mode.startswith(("raw", "clock")):
            counts_ok = reads == 0
        else:
            counts_ok = reads >= minimum if cycles else reads == minimum
        if (
            not math.isfinite(ms)
            or ms <= 0
            or not counts_ok
            or (controller < ctas if mode.startswith("shared") else controller != 0)
            or row["jitter"] != rows[0]["jitter"]
        ):
            raise ValueError("Invalid sweep timing, route or pairing")
        times.append(ms)
        polls.append(controller)
        checks.append(reads)
    return dict(event_ms=max(times), jitter=int(rows[0]["jitter"]), checks=sum(checks), controller_polls=sum(polls))


def _sweep_groups(path: Path, ctas: int):
    with path.open(newline="") as f:
        for key, group in groupby(
            csv.DictReader(f), lambda r: (r["mode"], r["op"], int(r["cycles"]), int(r["repeat"]))
        ):
            rows = list(group)
            if any(int(r["ctas"]) != ctas for r in rows):
                raise ValueError("Mismatch between CTA directory and data")
            yield key, rows


def analyze_warp(directory: Path) -> None:
    """Compare matched four-rank timings and flag trials, retaining incomplete stops."""
    records, summary = [], []
    for ctas in (1, 2, 3, 4):
        root = directory / f"cta{ctas}"
        times = {}
        for key, group in _sweep_groups(root / "events.csv", ctas):
            if key in times:
                raise ValueError("Duplicate quiet trial")
            times[key] = _sweep_events(group, key[0], ctas, key[2])
        if times.keys() != set(product(SWEEP_MODES, OPS, SWEEP_DELAYS, range(SWEEP_REPEATS))):
            raise ValueError("Incomplete quiet sweep")
        seen = set()
        for key, group in _sweep_groups(root / "flag.csv", ctas):
            if key in seen or key not in times or int(group[0]["jitter"]) != times[key]["jitter"]:
                raise ValueError("Unmatched pause trial")
            seen.add(key)
            data = [{k: int(v) for k, v in r.items() if k not in ("mode", "op")} for r in group]
            times[key].update(flag_trial(data, fence=True, sweep_workers=_sweep_workers(key[0], ctas)))
        if seen != set(product(SWEEP_GATES, OPS, SWEEP_DELAYS, range(SWEEP_REPEATS))):
            raise ValueError("Incomplete pause sweep")
        for (mode, op, cycles, i), measurement in times.items():
            if measurement["jitter"] != times["raw16", op, cycles, i]["jitter"]:
                raise ValueError("Unpaired layout jitter")
            records.append(dict(ctas=ctas, mode=mode, op=op, cycles=cycles, repeat=i, **measurement))
        for mode, op, cycles in product(SWEEP_MODES, OPS, SWEEP_DELAYS):
            obs = [times[mode, op, cycles, i] for i in range(SWEEP_REPEATS)]
            ms = median(r["event_ms"] for r in obs)
            shard = TILES * WARPS * 4096 / (1e6 * ms)
            reference = (
                mode.replace("shared15", "direct15")
                if mode.startswith("shared")
                else (
                    "clock15"
                    if mode == "static15" or mode.startswith("direct15")
                    else "raw15"
                    if mode == "clock15"
                    else "raw16"
                )
            )
            ref = [times[reference, op, cycles, i] for i in range(SWEEP_REPEATS)]
            delta = [a["event_ms"] - b["event_ms"] for a, b in zip(obs, ref)]
            row = dict(
                ctas=ctas,
                mode=mode,
                op=op,
                cycles=cycles,
                n=len(obs),
                event_ms=ms,
                shard_GBps=shard,
                algbw_GBps=4 * shard,
                busbw_GBps=3 * shard,
                reference=reference,
                paired_delta_ms=median(delta),
                faster_pairs=sum(v < 0 for v in delta),
                checks_p50=median(r["checks"] for r in obs),
                controller_polls_p50=median(r["controller_polls"] for r in obs),
            )
            if mode in SWEEP_GATES:
                valid = [r for r in obs if r["status"] == "ok"]
                for status in ("ok", "miss", "uncertain_or_late", "early_resume"):
                    row[status] = sum(r["status"] == status for r in obs)
                for metric in (
                    "issue_tail_ns",
                    "stop_ns",
                    "and_to_next_ns",
                    "write_span_ns",
                    "issue_tail_lo_ns",
                    "issue_tail_hi_ns",
                    "stop_lo_ns",
                    "stop_hi_ns",
                ):
                    values = [r[metric] for r in valid]
                    if values:
                        row[metric + "_p50"] = median(values)
                    if len(values) > 1:
                        row[metric + "_p95"] = quantiles(values, n=100, method="inclusive")[94]
                if mode.startswith("shared"):
                    paired = [(a, b) for a, b in zip(obs, ref) if a["status"] == b["status"] == "ok"]
                    row["paired_valid"] = len(paired)
                    if paired:
                        for metric in ("issue_tail_ns", "stop_ns"):
                            row["paired_delta_" + metric] = median(a[metric] - b[metric] for a, b in paired)
            summary.append(row)
    _write(directory / "trials.csv", records)
    _write(directory / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--smoke-gpus", type=int, choices=(4, 8))
    profile.add_argument("--cost", action="store_true")
    profile.add_argument("--baseline", action="store_true")
    profile.add_argument("--flag", action="store_true")
    profile.add_argument("--fence", action="store_true")
    profile.add_argument("--warp", action="store_true")
    args = parser.parse_args()
    if args.warp:
        analyze_warp(args.directory)
    elif args.fence:
        analyze_fence(args.directory)
    elif args.flag:
        analyze_flag(args.directory)
    elif args.baseline:
        analyze_baseline(args.directory)
    elif args.cost:
        analyze_cost(args.directory)
    else:
        analyze(args.directory, smoke_gpus=args.smoke_gpus)
