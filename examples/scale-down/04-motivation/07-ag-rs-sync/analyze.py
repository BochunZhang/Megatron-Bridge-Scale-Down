# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check replay coverage and keep timing, warp progress and NVLink evidence separate."""

import csv
import logging
import math
import sys
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from itertools import accumulate, product
from operator import itemgetter
from pathlib import Path
from statistics import median, quantiles


LOGGER = logging.getLogger(__name__)
CASES = range(53)
TIMES = range(30)
PROBES = range(4)
CaseLabels = dict[int, tuple[str, str, int]]
RoundTimes = dict[tuple[int, int], float]


def read_layout(root: Path) -> tuple[int, int]:
    """Read ranks and fused CTA count, including jobs predating the mode field."""
    fields = (root / "experiment.txt").read_text().split()
    if not fields or len(fields) > 3:
        raise ValueError("Invalid experiment metadata")
    n = int(fields[0])
    mode = fields[2] if len(fields) == 3 else "sync"
    if n not in (4, 8) or mode not in ("sync", "sync4", "paired4") or (mode == "paired4" and n != 4):
        raise ValueError("Unexpected sync experiment")
    return n, 1 if mode == "sync" else 4


def _rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open() as stream:
        yield from csv.DictReader(stream)


def _write(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _p95(values: list[float]) -> float:
    return quantiles(values, n=20, method="inclusive")[-1]


def _events(path: Path, n: int, *, ctas: int = 1) -> tuple[CaseLabels, RoundTimes]:
    labels: CaseLabels = {}
    times: dict[tuple[str, int, int, int], float] = {}
    seeds: dict[tuple[str, int], str] = {}
    profile = path.name == "profile.csv"
    counts = {"warm": 2, "profile": 4} if profile else {"warm": 2, "time": 30, "trace": 4}
    for row in _rows(path):
        if int(row.get("ctas", 1)) != ctas:
            raise ValueError(f"Unexpected CTA count in {path.name}")
        phase = row["phase"]
        idx, rep, rank = (int(row[k]) for k in ("case", "rep", "rank"))
        key = phase, idx, rep, rank
        label = row["mode"], row["order"], int(row["param"])
        ms = float(row["ms"])
        if key in times or not 0 < ms < math.inf or labels.setdefault(idx, label) != label:
            raise ValueError(f"Invalid event {key}")
        if seeds.setdefault((phase, rep), row["seed"]) != row["seed"]:
            raise ValueError(f"Mismatched round inputs {key}")
        times[key] = ms
    expected = {
        (phase, idx, rep, rank)
        for phase, count in counts.items()
        for idx, rep, rank in product(CASES, range(count), range(n))
    }
    if times.keys() != expected or len(set(labels.values())) != len(CASES) or labels[0] != ("raw", "none", 0):
        raise ValueError("Incomplete event matrix")
    return labels, {
        (c, r): max(times["profile" if profile else "time", c, r, g] for g in range(n))
        for c, r in product(CASES, PROBES if profile else TIMES)
    }


def _progress(path: Path, n: int, *, ctas: int = 1) -> dict[int, dict[str, float]]:
    gaps, tails = defaultdict(list), defaultdict(list)
    latest: dict[tuple[int, int, int, int, int], tuple[int, int, int]] = {}
    for row in _rows(path):
        idx, rep, rank, pair, tile, a, b = (
            int(row[k]) for k in ("case", "rep", "rank", "pair", "tile", "ag_ns", "rs_ns")
        )
        key = idx, rep, rank, int(row.get("cta", 0)), pair
        t, x, y = latest.get(key, (0, 0, 0))
        if tile != t + 32 or min(a - x, b - y) <= 0:
            raise ValueError(f"Invalid sample {key} at tile {tile}")
        gaps[idx].append(abs(a - b) / 1000)
        latest[key] = tile, a, b
    if latest.keys() != set(product(CASES, PROBES, range(n), range(ctas), range(8))) or any(
        t != 4096 // ctas for t, _, _ in latest.values()
    ):
        raise ValueError("Incomplete warp trace")
    for idx, rep, rank in product(CASES, PROBES, range(n)):
        pairs = [latest[idx, rep, rank, cta, w] for cta, w in product(range(ctas), range(8))]
        # Same GPU timer only. Positive indicates the last AG marker was later.
        tails[idx].append((max(a for _, a, _ in pairs) - max(b for _, _, b in pairs)) / 1000)
    return {
        idx: dict(
            gap_us=median(gaps[idx]),
            gap_p95_us=_p95(gaps[idx]),
            tail_us=median(tails[idx]),
            abs_tail_us=median(map(abs, tails[idx])),
        )
        for idx in CASES
    }


def _links(path: Path, n: int, *, ctas: int = 1) -> dict[int, dict[str, float | None]]:
    bins = {}
    spans: dict[tuple[int, int], tuple[int, int]] = {}
    for row in _rows(path):
        if int(row.get("ctas", 1)) != ctas:
            raise ValueError("Unexpected CTA count in traffic.csv")
        key = int(row["case"]), int(row["rep"]), int(row["rank"]), row["op"]
        span = int(row["start_ns"]), int(row["end_ns"])
        if span[1] <= span[0] or spans.setdefault(key[:2], span) != span:
            raise ValueError(f"Invalid common NVLink window {key}")
        values = [float(row[f"b{i}"]) for i in range(10)]
        if key in bins or any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError(f"Invalid NVLink data {key}")
        bins[key] = None if int(row["bad_bins"]) or not sum(values) else values
    if bins.keys() != set(product(CASES, PROBES, range(n), ("ag", "rs"))):
        raise ValueError("Incomplete NVLink capture")
    result: dict[int, dict[str, float | None]] = {}
    for idx in CASES:
        lead, peak, totals, early = [], [], [], []
        for r, g in product(PROBES, range(n)):
            a, b = (bins[idx, r, g, op] for op in ("ag", "rs"))
            if a is None or b is None:
                continue
            delta = [100 * (x / sum(a) - y / sum(b)) for x, y in zip(accumulate(a), accumulate(b), strict=True)]
            lead.append(delta[4])
            peak.append(max(map(abs, delta)))
            totals.append((sum(a) / (1 << 20), sum(b) / (1 << 20)))
            start, end = spans[idx, r]
            early.append((2 * sum(a[:5]) / (end - start), 2 * sum(b[:5]) / (end - start)))
        result[idx] = dict(
            valid_links=len(lead),
            half_lead_pp=median(lead) if lead else None,
            max_gap_pp=median(peak) if peak else None,
            rx_mib=median(x for x, _ in totals) if totals else None,
            tx_mib=median(y for _, y in totals) if totals else None,
            first_half_rx_GBs=median(x for x, _ in early) if early else None,
            first_half_tx_GBs=median(y for _, y in early) if early else None,
        )
    return result


def summarize(root: Path) -> None:
    """Recompute summary.csv and trials.csv from a local copy of the job outputs."""
    n, ctas = read_layout(root)
    if "SYNC_OUTPUTS_VERIFIED" not in (root / "time.log").read_text().splitlines():
        raise ValueError("Missing GPU correctness marker")
    labels, t = _events(root / "events.csv", n, ctas=ctas)
    gaps = _progress(root / "progress.csv", n, ctas=ctas)
    links = {}
    if (root / "traffic.csv").exists():
        if "SYNC_OUTPUTS_VERIFIED" not in (root / "profile.log").read_text().splitlines():
            raise ValueError("Missing profile correctness marker")
        if _events(root / "profile.csv", n, ctas=ctas)[0] != labels:
            raise ValueError("Profile changed case labels")
        links = _links(root / "traffic.csv", n, ctas=ctas)
    else:
        LOGGER.warning("No NVLink export. Timing and software progress only.")
    summary, trials = [], []
    best = min((c for c in CASES if labels[c][0] == "pause"), key=lambda c: median(t[c, r] for r in TIMES))
    for c in CASES:
        label = dict(case=c, mode=labels[c][0], order=labels[c][1], param=labels[c][2], ctas=ctas)
        times = [t[c, r] for r in TIMES]
        # Same per-GPU full-tensor byte convention as the native AG+RS pairs.
        rates = [2 * n * (128 << 20) / (ms * 1e6) for ms in times]
        for r in TIMES:
            trials.append(dict(**label, rep=r, ms=t[c, r], effective_GBs=rates[r]))
        summary.append(
            dict(
                **label,
                ms=median(times),
                p95_ms=_p95(times),
                effective_GBs=median(rates),
                vs_raw_pct=median(100 * (t[c, r] / t[0, r] - 1) for r in TIMES),
                vs_static_pct=median(100 * (t[c, r] / t[best, r] - 1) for r in TIMES),
                wins_static=sum(t[c, r] < t[best, r] for r in TIMES),
                **gaps[c],
                **links.get(c, {}),
            )
        )
    _write(root / "summary.csv", sorted(summary, key=itemgetter("ms")))
    _write(root / "trials.csv", trials)
    LOGGER.info("Checked %d cases, %d ranks, best sampled static case %d", len(summary), n, best)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    summarize(Path(sys.argv[1]))
