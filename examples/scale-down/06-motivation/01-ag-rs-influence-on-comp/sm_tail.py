# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure visible low-SM suffixes and rescore a summary ZIP without Nsight Systems."""

from __future__ import annotations

import argparse
import csv
import io
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from statistics import median
from zipfile import ZipFile


REPLAY_KEYS = ("world", "variant", "compute_sync", "op", "ctas", "warps", "repeat", "rank", "gpu_id")
SAMPLE_FIELDS = (*REPLAY_KEYS, "start_ns", "end_ns", "sm_active_pct", "indices", "index", "scope")
_SM_NAMES = {"SM Active", "SM Active [Throughput %]", "SM Active Throughput %"}


@dataclass(frozen=True)
class TailRule:
    """A sustained SM drop relative to the same kernel's first half."""

    ratio: float = 0.5
    min_samples: int = 2

    def __post_init__(self) -> None:
        if not 0 < self.ratio < 1 or self.min_samples < 1:
            raise ValueError("Expected 0 < --sm-tail-ratio < 1 and --sm-tail-min-samples >= 1")


def add_tail_options(parser: argparse.ArgumentParser) -> None:
    """Use the same detector settings for original traces and offline rescoring."""
    parser.add_argument(
        "--sm-tail-ratio",
        type=float,
        default=TailRule.ratio,
        help="Low SM Active fraction of the reference median (default 0.5)",
    )
    parser.add_argument(
        "--sm-tail-min-samples",
        type=int,
        default=TailRule.min_samples,
        help="Minimum consecutive low intervals at the end (default 2)",
    )


def sm_intervals(samples: list, ops: list, *, period_ns: float) -> list[dict]:
    """Keep each SM sample once, including mixed and partial edge intervals."""
    values = {}
    for sample in samples:
        if sample.metric not in _SM_NAMES:
            continue
        t, value = sample.timestamp, sample.value
        if t in values and values[t] != value:
            raise ValueError(f"Conflicting SM Active values at {t} ns")
        values[t] = float(value) if value is not None else None
    stamps = sorted(values)
    result = []
    for i, start in enumerate(stamps):
        end = stamps[i + 1] if i + 1 < len(stamps) else None
        if start >= ops[-1]["end"] or (end is not None and end <= ops[0]["start"]):
            continue
        value = values[start]
        hits = [j for j, k in enumerate(ops, 1) if k["end"] > start and (end is None or k["start"] < end)]
        index = None
        if end is None or end - start > 1.5 * period_ns:
            scope = "gap"
        elif value is None or not math.isfinite(value) or not 0 <= value <= 100:
            scope = "invalid"
        elif not hits:
            scope = "idle"
        elif len(hits) > 1:
            scope = "mixed"
        elif start < ops[hits[0] - 1]["start"] or end > ops[hits[0] - 1]["end"]:
            scope = "boundary"
        else:
            index = hits[0]
            scope = "exclusive"
        result.append(
            dict(
                start_ns=start,
                end_ns=end,
                sm_active_pct=value,
                indices="|".join(map(str, hits)),
                index=index,
                scope=scope,
            )
        )
    return result


def classify_tail(
    samples: list[dict], *, visible_end: int, masked: bool, gap: bool, period_ns: float, rule: TailRule
) -> dict:
    """Classify a single kernel using only complete, unshared SM intervals.

    A following compute kernel can mask the end. Preserve the observed low
    run in that case, but never claim an attributable duration for the tail.
    """
    n = len(samples)
    result = dict(
        sm_tail_ratio=rule.ratio,
        sm_tail_min_samples=rule.min_samples,
        sm_samples=n,
        sm_reference_pct=None,
        sm_threshold_pct=None,
        sm_low_samples=0,
        sm_low_us=None,
        sm_tail_status="insufficient",
        sm_tail_start_ns=None,
        sm_tail_end_ns=None,
        sm_tail_mean_pct=None,
        sm_tail_us=None,
    )
    if gap:
        result["sm_tail_status"] = "gap"
        return result
    if not samples:
        return result
    if visible_end - samples[-1]["end_ns"] > 1.5 * period_ns or any(
        a["end_ns"] != b["start_ns"] for a, b in zip(samples, samples[1:])
    ):
        result["sm_tail_status"] = "gap"
        return result
    if n < 2 + rule.min_samples:
        return result
    reference = median(s["sm_active_pct"] for s in samples[: max(2, n // 2)])
    threshold = rule.ratio * reference
    result.update(sm_reference_pct=reference, sm_threshold_pct=threshold)
    if reference <= 0:
        result["sm_tail_status"] = "no_reference"
        return result
    first = n
    while first and samples[first - 1]["sm_active_pct"] <= threshold:
        first -= 1
    count = n - first
    low_ns = samples[-1]["end_ns"] - samples[first]["start_ns"] if count else 0
    result.update(sm_low_samples=count, sm_low_us=low_ns / 1000)
    if masked:
        result["sm_tail_status"] = "overlap"
    elif first < 2:
        result["sm_tail_status"] = "insufficient"
    elif count < rule.min_samples:
        result["sm_tail_status"] = "short_dip" if count else "not_detected"
    else:
        weighted = sum((s["end_ns"] - s["start_ns"]) * s["sm_active_pct"] for s in samples[first:])
        result.update(
            sm_tail_status="detected",
            sm_tail_start_ns=samples[first]["start_ns"],
            sm_tail_end_ns=samples[-1]["end_ns"],
            sm_tail_mean_pct=weighted / low_ns,
            sm_tail_us=low_ns / 1000,
        )
    return result


def measure_replay(ops: list, intervals: list[dict], *, metric_hz: int, rule: TailRule) -> list[dict]:
    """Annotate all compute kernels, including the last, without filtering by NVLink rate."""
    exclusive = defaultdict(list)
    gaps = set()
    for interval in intervals:
        if interval["scope"] in ("gap", "invalid"):
            gaps.update(int(i) for i in interval["indices"].split("|") if i)
        if interval["index"] is not None:
            exclusive[interval["index"]].append(interval)
    results = []
    for i, op in enumerate(ops):
        next_start = ops[i + 1]["start"] if i + 1 < len(ops) else None
        masked = next_start is not None and next_start < op["end"]
        visible_end = next_start if masked else op["end"]
        fields = classify_tail(
            exclusive[i + 1],
            visible_end=visible_end,
            masked=masked,
            gap=i + 1 in gaps,
            period_ns=1e9 / metric_hz,
            rule=rule,
        )
        results.append(
            dict(
                index=i + 1,
                is_last=next_start is None,
                start_ns=op["start"],
                end_ns=op["end"],
                metric_hz=metric_hz,
                sm_visible_end_ns=visible_end,
                sm_end_masked=masked,
                sm_input_gap=i + 1 in gaps,
                **fields,
            )
        )
    return results


def _key(row: dict) -> tuple:
    return tuple(row[field] for field in REPLAY_KEYS)


def rescore(source: Path, *, output: Path, rule: TailRule) -> None:
    """Read one summary ZIP in replay order and write a fresh per-kernel CSV."""
    with (
        ZipFile(source) as archive,
        archive.open("analysis/sm_active.csv") as raw,
        archive.open("analysis/sm_tails.csv") as kernels,
    ):
        groups = iter(groupby(csv.DictReader(io.TextIOWrapper(raw)), _key))
        current = next(groups, None)
        rows = []
        for key, replay in groupby(csv.DictReader(io.TextIOWrapper(kernels)), _key):
            originals = list(replay)
            ops = [dict(start=int(r["start_ns"]), end=int(r["end_ns"])) for r in originals]
            intervals = []
            if current and current[0] == key:
                for s in current[1]:
                    if s["scope"] in ("exclusive", "invalid", "gap"):
                        intervals.append(
                            dict(
                                start_ns=int(s["start_ns"]),
                                end_ns=int(s["end_ns"]) if s["end_ns"] else None,
                                sm_active_pct=float(s["sm_active_pct"]) if s["sm_active_pct"] else None,
                                index=int(s["index"]) if s["index"] else None,
                                indices=s["indices"],
                                scope=s["scope"],
                            )
                        )
                current = next(groups, None)
            scored = measure_replay(ops, intervals, metric_hz=int(originals[0]["metric_hz"]), rule=rule)
            for row, fields in zip(originals, scored, strict=True):
                if int(row["index"]) != fields["index"] or int(row["sm_samples"]) != fields["sm_samples"]:
                    raise ValueError(f"SM sample counts or kernel order differ in replay {key}")
                rows.append(row | fields)
        if current or not rows:
            raise ValueError("Unmatched SM samples or missing kernel rows")
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    add_tail_options(parser)
    args = parser.parse_args()
    try:
        rescore(args.zip, output=args.out, rule=TailRule(args.sm_tail_ratio, args.sm_tail_min_samples))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
