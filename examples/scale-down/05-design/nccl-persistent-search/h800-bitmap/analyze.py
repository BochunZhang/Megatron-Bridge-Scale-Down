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

import csv
import random
import sys
from itertools import groupby, product
from pathlib import Path
from statistics import median, quantiles


DELAYS = (0, 512, 1536, 2816, 5632, 8192, 16384)
MODES = ("poll", "exit")
OPS = ("ag", "rs")
REPEATS = 60


def trial(rows: list[dict]) -> dict:
    """Bracket timestamps on the requesting GPU. Never subtract raw clocks on two GPUs."""
    head = rows[0]
    t0 = head["set_ns"]
    if len(rows) != 128 or {(r["rank"], r["warp"]) for r in rows} != set(product(range(8), range(16))):
        raise ValueError("Incomplete rank/warp coverage")
    common = ("set_ns", "all_ack_ns", "clear_ns", "jitter", "set_return_ns", "clear_return_ns")
    if not t0 <= head["set_return_ns"] <= head["all_ack_ns"] <= head["clear_ns"] - 25000:
        raise ValueError("Invalid request or release order")
    if any(
        any(r[k] != head[k] for k in common)
        or not (
            r["total"] == r["completed"] == 2048
            and 0 < r["checkpoint"] == r["resumed_tile"] < 2048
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


def analyze(directory: Path) -> None:
    """Validate every row before publishing per-trial and paired quantiles."""
    trials = {}
    with (directory / "warps.csv").open(newline="") as f:

        def convert(r):
            return {k: v if k in ("op", "mode") else int(v) for k, v in r.items()}

        for key, group in groupby(
            map(convert, csv.DictReader(f)), lambda r: (r["mode"], r["op"], r["cycles"], r["repeat"])
        ):
            if key in trials:
                raise ValueError("Duplicate trial")
            trials[key] = trial(list(group))
    if trials.keys() != set(product(MODES, OPS, DELAYS, range(REPEATS))):
        raise ValueError("Incomplete or unexpected matrix")
    records = [dict(mode=m, op=o, cycles=c, repeat=i, **r) for (m, o, c, i), r in trials.items()]
    summary = []
    effects = []
    for mode, cycles in product(MODES, DELAYS):
        for op in OPS:
            obs = [trials[mode, op, cycles, i] for i in range(REPEATS)]
            row = dict(mode=mode, op=op, cycles=cycles, n=REPEATS)
            for k in obs[0]:
                values = [r[k] for r in obs]
                row[k + "_p50"] = median(values)
                row[k + "_p95"] = quantiles(values, n=100, method="inclusive")[94]
            summary.append(row)
        if any(
            trials[mode, "ag", cycles, i]["jitter"] != trials[mode, "rs", cycles, i]["jitter"] for i in range(REPEATS)
        ):
            raise ValueError("AG/RS jitter mismatch")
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


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
