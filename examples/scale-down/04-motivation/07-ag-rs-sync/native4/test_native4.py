# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic checks for the four-device graph audit."""

import csv
import sqlite3
from contextlib import closing

import pytest
import report


pytestmark = pytest.mark.unit


def _db():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE StringIds(id,value);
        INSERT INTO StringIds VALUES (1,'ncclSymkDevKernel_AllGather_STMC'),(2,'ncclSymkDevKernel_ReduceScatter_LDMC');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid,start,end,gridX,blockX,demangledName);
    """)
    for rank in range(4):
        for a, b, op in [(0, 300, 1), (301, 600, 2), (700, 1000, 2), (710, 900, 1)]:
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,4,512,?)", ((10 + rank) << 24, a, b, op))
    return db


def _check(db):
    return report._kernels(db, [(0, "ag_then_rs"), (0, "rs_parallel_ag")], {10 + r: r for r in range(4)})


def test_effective_overlap():
    with closing(_db()) as db:
        rows = _check(db)
        assert [row["overlap_ns"] for row in rows] == [0, 190] * 4


@pytest.mark.parametrize("update", ["gridX=2", "blockX=256", "start=299 WHERE start=301", "end=710 WHERE start=700"])
def test_reject_wrong_layout_or_order(update):
    with closing(_db()) as db:
        db.execute(f"UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET {update}")
        with pytest.raises(ValueError):
            _check(db)


def test_integrate_and_mark_gaps():
    samples = [(i * 10000, i * 10000) for i in range(5)]
    assert report._interval(samples, 5000, 25000) == (1, 0)
    assert report._interval(samples, 0, 41000)[1] == -1
    assert report._interval(samples[:2] + samples[3:], 0, 40000)[1] == 1


def test_round_pairing(tmp_path):
    (tmp_path / "time.log").write_text("".join(f"VERIFIED rank={r}\n" for r in range(4)))
    for r in range(4):
        with (tmp_path / f"time-{r}.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["rep", "position", "mode", "seed", "rank", "ms"])
            for rep in range(-3, 1):
                for i, mode in enumerate(report.MODES):
                    writer.writerow([rep, i, mode, rep + 100, r, r + 1])
    schedule, times = report._events(tmp_path, "time", 1)
    assert len(schedule) == 6 and times[0, "ag_then_rs"] == 4
    path = tmp_path / "time-3.csv"
    path.write_text(path.read_text().replace(",100,", ",111,"))
    with pytest.raises(ValueError, match="different orders or data"):
        report._events(tmp_path, "time", 1)
