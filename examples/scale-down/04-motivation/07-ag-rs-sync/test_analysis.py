# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic checks for the standalone AG/RS microbenchmark."""

import csv
import sqlite3
import subprocess
from contextlib import closing
from itertools import product
from pathlib import Path

import analyze
import pytest
import traffic


pytestmark = pytest.mark.unit


def test_paired_layout(tmp_path):
    path = tmp_path / "experiment.txt"
    path.write_text("4 env paired4\n")
    assert analyze.read_layout(tmp_path) == (4, 4)
    path.write_text("8 env paired4\n")
    with pytest.raises(ValueError, match="sync experiment"):
        analyze.read_layout(tmp_path)


@pytest.mark.parametrize("ctas", [1, 4])
def test_tile_partition(ctas, tmp_path):
    # Compile the same index function used by the device loop, without CUDA.
    binary = tmp_path / "check"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            f"-DAGRS_SYNC_CTAS={ctas}",
            "-I",
            str(Path(__file__).parent),
            "-x",
            "c++",
            "-",
            "-o",
            str(binary),
        ],
        input="""
        #include "sync_layout.h"
        #include <cassert>

        int main() {
            static_assert(Steps * Ctas == 4096 && Points * Ctas == 128);
            for (unsigned rank = 0; rank < 8; ++rank) {
                bool seen[Bytes / Tile] = {};
                for (unsigned cta = 0; cta < Ctas; ++cta)
                    for (unsigned step = 0; step < Steps; ++step)
                        for (unsigned pair = 0; pair < Pairs; ++pair) {
                            unsigned tile = tileIndex(rank, cta, pair, step);
                            assert(tile < Bytes / Tile && !seen[tile]);
                            seen[tile] = true;
                        }
                for (bool used : seen) assert(used);
            }
        }
        """,
        text=True,
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def test_weighted_windows():
    points = [(5000 * i, 10000) for i in range(12)]
    bins, bad = traffic._integrate(points, 2500, 52500)
    assert not bad and bins == [10000] * 10
    assert traffic._integrate(points[:4] + points[5:], 2500, 52500)[1] == 1
    assert traffic._integrate(points[1:], 2500, 52500)[1] == -1


def test_profile_order_and_missing_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(analyze, "CASES", range(2))
    path = tmp_path / "links.csv"
    with path.open("w") as f:
        w = csv.writer(f)
        w.writerow(["case", "rep", "rank", "op", "start_ns", "end_ns", "bad_bins", *[f"b{i}" for i in range(10)]])
        for c, r, op in product(range(2), range(4), ["ag", "rs"]):
            data = [3] * 5 + [1] * 5
            if (op == "ag") == bool(c):
                data.reverse()
            w.writerow([c, r, 0, op, 100, 110, int(r == 2), *data])
    links = analyze._links(path, 1)
    assert links[0]["half_lead_pp"] == 50
    assert links[0]["first_half_rx_GBs"] == 3
    assert links[0]["first_half_tx_GBs"] == 1
    assert links[1]["half_lead_pp"] == -50
    assert links[0]["valid_links"] == links[1]["valid_links"] == 3
    with path.open("a") as f:
        f.write("0,0,0,ag,100,110,0," + ",".join(["1"] * 10) + "\n")
    with pytest.raises(ValueError, match="Invalid NVLink data"):
        analyze._links(path, 1)


def test_complete_and_missing_trace(tmp_path, monkeypatch):
    monkeypatch.setattr(analyze, "CASES", range(1))
    path = tmp_path / "progress.csv"
    with path.open("w") as f:
        w = csv.writer(f)
        w.writerow(["rep", "case", "rank", "pair", "tile", "ag_ns", "rs_ns"])
        for r, p, t in product(range(4), range(8), range(32, 4097, 32)):
            w.writerow([r, 0, 0, p, t, t * 100, t * 100 + 5000])
    result = analyze._progress(path, 1)[0]
    assert result["gap_us"] == result["abs_tail_us"] == 5
    assert result["tail_us"] == -5
    path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="Incomplete warp trace"):
        analyze._progress(path, 1)


def test_sync4_summary_and_missing_cta(tmp_path, monkeypatch):
    monkeypatch.setattr(analyze, "CASES", range(2))
    (tmp_path / "experiment.txt").write_text("4 gb200 sync4\n")
    (tmp_path / "time.log").write_text("SYNC_OUTPUTS_VERIFIED\n")
    with (tmp_path / "events.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["phase", "rep", "case", "seed", "mode", "order", "param", "rank", "ms", "ctas"])
        for phase, count in [("warm", 2), ("time", 30), ("trace", 4)]:
            for rep, c, rank in product(range(count), range(2), range(4)):
                w.writerow([phase, rep, c, rep, "raw" if c == 0 else "pause", "none", c, rank, rank + 1, 4])
    path = tmp_path / "progress.csv"
    with path.open("w") as f:
        w = csv.writer(f)
        w.writerow(["rep", "case", "rank", "cta", "pair", "tile", "ag_ns", "rs_ns"])
        for cta, c, r, g, p, t in product(range(4), range(2), range(4), range(4), range(8), range(32, 1025, 32)):
            # AG finishes last on CTA 3, RS on CTA 0. The rank tail must use both.
            w.writerow([r, c, g, cta, p, t, t * 100 + cta * 1000, t * 100 + (3 - cta) * 2000])
    analyze.summarize(tmp_path)
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    for row in rows:
        assert row["ctas"] == "4" and float(row["tail_us"]) == -3
        assert float(row["effective_GBs"]) == pytest.approx(2 * (512 << 20) / 4e6)
    with pytest.raises(ValueError, match="CTA count"):
        analyze._events(tmp_path / "events.csv", 4, ctas=1)
    path.write_text("\n".join(line for line in path.read_text().splitlines() if line.split(",")[3] != "3"))
    with pytest.raises(ValueError, match="Incomplete warp trace"):
        analyze.summarize(tmp_path)


def test_sync4_profile_grid(tmp_path):
    (tmp_path / "experiment.txt").write_text("4 h800 sync4\n")
    (tmp_path / "profile.log").write_text("".join(f"DEVICE_UUID {g} abc{g}\n" for g in range(4)))
    runs = list(product(range(4), range(53)))
    with (tmp_path / "profile.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["phase", "rank", "rep", "case", "ctas"])
        w.writerows(("profile", 0, r, c, 4) for r, c in runs)
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE StringIds(id,value);
            INSERT INTO StringIds VALUES (1,'syncPair<...>');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(deviceId,start,end,gridX,blockX,demangledName);
            CREATE TABLE TARGET_INFO_GPU(uuid,pwGpuId);
            CREATE TABLE TARGET_INFO_GPU_METRICS(typeId,metricId,metricName);
            CREATE TABLE GPU_METRICS(timestamp,typeId,metricId,value);
        """)
        for g in range(4):
            db.execute("INSERT INTO TARGET_INFO_GPU VALUES (?,?)", (f"abc{g}", g))
            db.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,4,512,1)",
                [(g, i * 60000, i * 60000 + 50000) for i in range(len(runs))],
            )
            for m, name in enumerate(traffic.METRICS.values()):
                db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?,?,?)", (g, m, name))
                db.executemany(
                    "INSERT INTO GPU_METRICS VALUES (?,?,?,10000)",
                    [(t, g, m) for t in range(0, len(runs) * 60000, 5000)],
                )
        traffic._summarize(db, tmp_path)
        links = analyze._links(tmp_path / "traffic.csv", 4, ctas=4)
        assert all(row["valid_links"] == 16 for row in links.values())
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=1 WHERE deviceId=3")
        with pytest.raises(ValueError, match="kernel layout"):
            traffic._summarize(db, tmp_path)


def test_slowest_rank_and_identical_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(analyze, "CASES", range(2))
    path = tmp_path / "events.csv"
    with path.open("w") as f:
        w = csv.writer(f)
        w.writerow(["phase", "rep", "case", "seed", "mode", "order", "param", "rank", "ms"])
        for phase, count in [("warm", 2), ("time", 30), ("trace", 4)]:
            for rep, c, rank in product(range(count), range(2), range(4)):
                w.writerow([phase, rep, c, rep, "raw" if c == 0 else "pause", "none", c, rank, rank + 1])
    assert analyze._events(path, 4)[1][1, 23] == 4
    path.write_text(path.read_text().replace("time,23,1,23,", "time,23,1,15,", 1))
    with pytest.raises(ValueError, match="Mismatched round inputs"):
        analyze._events(path, 4)
