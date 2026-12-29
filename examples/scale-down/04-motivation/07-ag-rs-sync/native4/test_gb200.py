# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GB200 launcher, global timing and local profiler tests with no GPU dependencies."""

import csv
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import gb200
import pytest
import report


pytestmark = pytest.mark.unit
SCRIPT = Path(__file__).resolve().parents[1] / "run_gb200.sh"


def _dry(*args, **env):
    return subprocess.run(
        ["bash", str(SCRIPT), "--dry-run", *args],
        env={"PATH": os.environ["PATH"], **env},
        capture_output=True,
        text=True,
    )


def test_default_launch(tmp_path):
    run = _dry("--output-dir", str(tmp_path / "dry"))
    assert run.returncode == 0, run.stderr
    assert "sm_100 gpus=4 nodes=1 node_rank=0 local_gpus=4" in run.stdout
    assert "shard_bytes=134217728" in run.stdout
    assert "NCCL_SYM_CTAS=4 serial=4 parallel=4+4" in run.stdout
    assert "AllGather_STMC;reducescatter:ReduceScatter_LDMC" in run.stdout
    assert not (tmp_path / "dry").exists()


@pytest.mark.parametrize("total", [4, 8])
def test_fused_sync4(total):
    run = _dry("--sync4", "--gpu", str(total), "--profile")
    assert run.returncode == 0, run.stderr
    assert f"gpus={total} nodes=1" in run.stdout
    assert "shard_bytes=134217728" in run.stdout
    assert "mode=sync4 ctas=4 threads=512 pairs_per_cta=8 steps=1024 cases=53" in run.stdout
    assert "warmup=2 rounds=30 profile=1 profile_rounds=4" in run.stdout
    assert "parallel=4+4" not in run.stdout


@pytest.mark.parametrize("total", [8, 16, 32, 64])
def test_multiple_nodes(total):
    run = _dry("--gpu", str(total), "--profile", RANK="1", DLC_MASTER_ADDR="head", CUDA_VISIBLE_DEVICES="3,2,1,0")
    assert run.returncode == 0, run.stderr
    assert f"gpus={total} nodes={total // 4} node_rank=1 local_gpus=4 master=head:" in run.stdout
    assert f"shard_bytes={512 * 2**20 // total}" in run.stdout
    assert "CUDA_VISIBLE_DEVICES=3,2,1,0" in run.stdout
    assert "profile=1" in run.stdout


@pytest.mark.parametrize(
    "args",
    [
        ("--gpu", "2"),
        ("--gpu", "8"),
        ("--gpu", "8", "--nnodes", "3"),
        ("--gpu", "4", "--node-rank", "1"),
        ("--size-mib", "0"),
        ("--gpu", "3", "--size-mib", "512"),
        ("--master-port", "65536"),
        ("--cta", "2"),
        ("--rounds", "0"),
        ("--sync4", "--gpu", "8", "--nnode", "2"),
        ("--sync4", "--gpu", "3"),
        ("--sync4", "--size-mib", "1024"),
        ("--sync4", "--profile-rounds", "10"),
    ],
)
def test_invalid_launch(args):
    assert _dry(*args).returncode == 2


def _row(mode, rank):
    # Slowest AG and slowest RS are on different nodes.
    ag, rs = 1 + int(rank == 7), 2 + int(rank == 0)
    a = b = 0
    if mode == "rs_then_ag":
        a = rs
    elif mode == "ag_then_rs":
        b = ag
    active_ag, active_rs = mode != "rs", mode != "ag"
    return dict(
        mode=mode,
        rank=rank,
        seed=0,
        position=report.MODES.index(mode),
        rep=0,
        ms=max(a + ag if active_ag else 0, b + rs if active_rs else 0),
        ag_begin=str(a) if active_ag else "",
        ag_end=str(a + ag) if active_ag else "",
        rs_begin=str(b) if active_rs else "",
        rs_end=str(b + rs) if active_rs else "",
    )


def test_bandwidth(tmp_path):
    rows = [_row(mode, rank) for mode in report.MODES for rank in range(8)]
    gb200.timing(tmp_path, rows, size_mib=512, world=8, rounds=1)
    with (tmp_path / "summary.csv").open() as f:
        result = {r["mode"]: r for r in csv.DictReader(f)}
    unit = 512 * 2**20 / 1e6
    for op in ("ag", "rs"):
        assert float(result[op]["effective_GBs"]) == float(result[op][op + "_GBs"])
    for first, last in (("ag", "rs"), ("rs", "ag")):
        serial = result[first + "_then_" + last]
        parallel = result[first + "_parallel_" + last]
        assert serial["max_ctas"] == "4" and parallel["max_ctas"] == "8"
        assert float(serial["effective_GBs"]) == pytest.approx(2 * unit / 4)
        assert float(parallel["ag_GBs"]) == pytest.approx(unit / 2)
        assert float(parallel["rs_GBs"]) == pytest.approx(unit / 3)
        assert float(parallel["effective_GBs"]) == pytest.approx(2 * unit / 3)
        assert float(parallel["paired_speedup"]) == pytest.approx(4 / 3)


def test_missing_rank_or_false_overlap():
    rows = [_row("ag_parallel_rs", r) for r in range(8)]
    with pytest.raises(ValueError, match="global ranks"):
        gb200._trial(rows[:-1], size_mib=512, world=8)
    rows[0].update(rs_begin="1", rs_end="3")
    with pytest.raises(ValueError, match="overlap"):
        gb200._trial(rows, size_mib=512, world=8)


def test_nonzero_host_rank_mapping():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE StringIds(id,value);
            INSERT INTO StringIds VALUES (1,'AllGather_STMC'),(2,'ReduceScatter_LDMC');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid,start,end,gridX,blockX,demangledName);
            CREATE TABLE TARGET_INFO_GPU_METRICS(typeId,metricId,metricName);
            CREATE TABLE GPU_METRICS(typeId,timestamp,metricId,value);
        """)
        for op in (1, 2):
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,4,512,?)", (12 << 24, op * 10000, 40000, op)
            )
        for i, name in enumerate(report.NAMES):
            db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (259,?,?)", (i, name))
            db.executemany(
                "INSERT INTO GPU_METRICS VALUES (259,?,?,?)", [(t, i, 10000) for t in range(0, 50000, 10000)]
            )
        ks = report._kernels(db, [(0, "ag_parallel_rs")], {12: 7})
        links = report._traffic(db, ks, {3: 7})
        assert [(r["rank"], r["region"]) for r in links] == [(7, "whole"), (7, "overlap")]
        assert all(r["valid"] and r["tx_responses_user"] == 1 for r in links)
