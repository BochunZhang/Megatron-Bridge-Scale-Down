# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Choose the measured traced layout with highest bidirectional floor."""

import csv
import sys
from pathlib import Path
from statistics import median
from zipfile import ZipFile


def select(directory: Path) -> int:
    """Require the whole sweep before choosing the maximum, breaking ties by CTA count."""
    scores = {}
    with (directory / "sweep.csv").open("w") as output:
        writer = csv.writer(output)
        writer.writerow(["ctas", "variant", "rx_GBs", "tx_GBs", "min_GBs", "kernel_us"])
        for count in (4, 8, 10, 12, 16, 20, 24, 32):
            (path,) = directory.glob(f"mbarrier-4-0-c{count}-*.zip")
            with ZipFile(path) as archive:
                if archive.read("exit.rc").strip() != b"0":
                    raise ValueError(path)
                rows = list(csv.DictReader(archive.read("bandwidth.csv").decode().splitlines()))
            for variant in ("raw", "loads", "quiet", "trace"):
                samples = [row for row in rows if row["variant"] == variant]
                if not samples or any(int(row["ctas"]) != count for row in samples):
                    raise ValueError((path, variant))
                rx, tx, ns = [median(float(row[k]) for row in samples) for k in ("rx_GBs", "tx_GBs", "kernel_ns")]
                writer.writerow([count, variant, rx, tx, min(rx, tx), ns / 1000])
                if variant == "trace":
                    scores[count] = min(rx, tx)
    return max(scores, key=scores.get)


if __name__ == "__main__":
    sys.stdout.write(str(select(Path(sys.argv[1]))))
