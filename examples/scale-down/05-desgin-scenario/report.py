# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize interleaved solo, concurrent and controlled GPU trials."""

import csv
import logging
import sys
from statistics import median


def summarize(n: int, selected: int, paired: bool = False, isolated: bool = False) -> None:
    """Report median GPU windows in microseconds after verifying the matrix."""
    with open("samples.csv") as f:
        rows = list(csv.DictReader(f))
    for scenario in [selected] if selected else [1, 2, 3]:
        for op in ("ag_rs",) if paired else ("ag", "rs"):
            group = [r for r in rows if r["scenario"] == str(scenario) and r["op"] == op]
            durations = []
            for trial in [2] if isolated else range(3):
                part = [r for r in group if r["trial"] == str(trial)]
                if sorted(int(r["sample"]) for r in part) != list(range(n)):
                    raise ValueError((scenario, op, trial))
                durations.append(median(int(r["foreground_ns"]) for r in part) / 1000)
            keys = ["start_ns", "local_stop_ns", "stop_lo_ns", "stop_hi_ns", "first_lo_ns", "all_hi_ns"]
            control = [median(int(r[key]) for r in part) / 1000 for key in keys]
            if isolated:
                logging.info(
                    "%d %s isolated start=%.3f local=%.3f stop=[%.3f,%.3f] firstLo=%.3f allHi=%.3f us",
                    scenario,
                    op,
                    *control,
                )
                continue
            logging.info(
                "%d %s solo=%.3f concurrent=%.3f controlled=%.3f start=%.3f local=%.3f stop=[%.3f,%.3f] firstLo=%.3f allHi=%.3f us",
                scenario,
                op,
                *durations,
                *control,
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    summarize(int(sys.argv[1]), int(sys.argv[2]), *[bool(int(x)) for x in sys.argv[3:]])
