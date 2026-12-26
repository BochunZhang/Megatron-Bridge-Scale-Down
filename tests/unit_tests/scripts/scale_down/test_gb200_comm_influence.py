# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the GB200 motivation launchers and SQLite processing."""

import csv
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit
SUITE = Path(__file__).resolve().parents[4] / "examples/scale-down/04-motivation/02-comm-influence-on-kernels"


def _launch(variant, *args, rank="0"):
    env = dict(os.environ, MASTER_ADDR="localhost", NODE_RANK=rank, NVTE_EXT_MARGIN_SM="8", NNODES="1")
    return subprocess.run(
        ["bash", SUITE / f"run_gb200_comm_influence_on_{variant}.sh", "--dry-run", *args],
        capture_output=True,
        text=True,
        env=env,
    )


@pytest.mark.parametrize("variant", ["gemm", "gemm_more_wave", "gemm_more_wave_with_margin", "rmsnorm"])
def test_schedule(variant):
    result = _launch(variant, "--gpu", "8", "--nnode", "2", "--pause", "0,512")
    assert result.returncode == 0, result.stderr
    assert "solo -> placeholder -> AG(0,512) -> RS(0,512)" in result.stdout
    assert "--ag-cta 1 --rs-cta 1" in result.stdout
    assert "1800 MHz" in result.stdout
    assert "groups=5 kernels=10 full=8192" in result.stdout
    assert "GEMM margin=" + ("1 " if variant.endswith("margin") else "unset ") in result.stdout
    assert "--nnodes=2 --nproc_per_node=4" in result.stdout
    assert "--cuda-graph-trace=node" in result.stdout
    assert "gb200-ce-hbm-metrics.config" in result.stdout


@pytest.mark.parametrize("variant", ["gemm", "gemm_more_wave", "gemm_more_wave_with_margin", "rmsnorm"])
def test_asymmetric_ctas(variant):
    result = _launch(variant, "--gpu", "8", "--nnode", "2", "--ag-cta", "2", "--rs-cta", "4")
    assert result.returncode == 0, result.stderr
    assert "--ag-cta 2 --rs-cta 4" in result.stdout
    assert "dp8-ag2-rs4-" in result.stdout
    assert "RMSNorm margin=4" in result.stdout
    assert "GEMM margin=" + ("1 " if variant.endswith("margin") else "unset ") in result.stdout


def test_shared_cta_and_override():
    assert "--ag-cta 6 --rs-cta 6" in _launch("gemm", "--gpu", "4", "--cta", "6").stdout
    result = _launch("rmsnorm", "--gpu", "4", "--ag-ctas", "8", "--cta", "2")
    assert "--ag-cta 8 --rs-cta 2" in result.stdout
    assert "RMSNorm margin=8" in result.stdout


def test_per_direction_and_node_scope():
    args = ("--gpu", "32", "--nnode", "8", "--ag-pause", "0,4096", "--rs-pause", "0,2048")
    result = _launch("rmsnorm", *args, rank="1")
    assert "AG(0,4096) -> RS(0,2048)" in result.stdout and "--node_rank=1" in result.stdout
    assert "--cuda-graph-trace" not in result.stdout
    assert "--cuda-graph-trace=node" in _launch("gemm", *args, "--nsys", "all", rank="1").stdout


@pytest.mark.parametrize(
    "args",
    [
        ("--nnode", "3"),
        ("--groups", "0"),
        ("--cta", "3"),
        ("--ag-cta", "0"),
        ("--rs-cta", "16"),
        ("--pause", "0,0"),
        ("--pause", "4294967296"),
        ("--pause", "1024", "--ag-pause", "0"),
        ("--size-mib", "65536"),
        ("--metric", "-1"),
    ],
)
def test_invalid_sweep(args):
    assert _launch("gemm", "--gpu", "8", *args).returncode == 2


def _report(folder):
    path = folder / "trace.sqlite"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1,'cudaGraphLaunch_v10000'),(2,'nvjet_sm100_NNT'),(3,'fsdpPlaceholder'),
            (4,'ncclSymkDevKernel_Persistent_Multimem_Plan'),(5,'FillFunctor<int>');
        CREATE TABLE TARGET_INFO_GPU(uuid,id,pwGpuId);
        CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,globalTid,correlationId,nameId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,deviceId,graphId,graphNodeId,correlationId,
            demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,clusterX,clusterY,clusterZ,maxActiveClusters,
            dynamicSharedMemory);
        CREATE TABLE TARGET_INFO_GPU_METRICS(typeId,metricId,metricName);
        CREATE TABLE GPU_METRICS(timestamp,typeId,metricId,value);
    """)
    cases = [["solo", 0], ["placeholder", 0], ["ag", 1024], ["rs", 2048]]
    names = [
        "SM Active [Throughput %]",
        "DRAM Read [Sectors]",
        "DRAM Write [Sectors]",
        "C2C RX User Data [Bytes]",
        "C2C TX User Data [Bytes]",
        "NVLink RX Requests User Data [Bytes]",
        "NVLink RX Responses User Data [Bytes]",
        "NVLink TX Requests User Data [Bytes]",
        "NVLink TX Responses User Data [Bytes]",
    ]
    for rank in (0, 1):
        cfg = dict(
            variant="gemm_more_wave",
            rank=rank,
            uuid=f"uuid{rank}",
            cases=cases,
            ag_ctas=2,
            rs_ctas=4,
            rmsnorm_fwd_margin=4,
            kernels=2,
            shape=[4096, 6144, 5120],
            groups=1,
            metric_hz=100000,
            world=4,
            full_bytes=8192 << 20,
        )
        (folder / f"rank{rank}.json").write_text(json.dumps(cfg))
        pid = (42 + rank) << 24
        gpu = 3 - rank
        db.execute("INSERT INTO TARGET_INFO_GPU VALUES (?,?,?)", (cfg["uuid"], rank, gpu))
        for idx, name in enumerate(names):
            db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?,?,?)", (256 + gpu, idx, name))
        for correlation, (mode, pause) in enumerate(cases, 1):
            t = correlation * 1000000
            duration = 100000 if mode == "solo" else 110000
            label = f"influence/{rank}/{mode}/{pause}/0"
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,NULL)", (t - 20, t + 300000, pid + 1, label))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,1)", (t - 10, pid + 1, correlation))
            query = "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,1,1,?,?,?,1,1,?,1,1,?,1,1,76,?)"
            for i in range(2):
                db.execute(
                    query, (t + i * duration, t + (i + 1) * duration, pid, rank, correlation, 2, 1056, 256, 2, 217400)
                )
            if mode != "solo":
                idle = mode == "placeholder"
                width = {"placeholder": 1, "ag": 2, "rs": 4}[mode]
                db.execute(
                    query,
                    (
                        t - 1,
                        t + 250000,
                        pid,
                        rank,
                        correlation,
                        3 if idle else 4,
                        width,
                        512,
                        0 if idle else width,
                        131072 if idle else 0,
                    ),
                )
                if idle:
                    db.execute(query, (t + 225000, t + 226000, pid, rank, correlation, 5, 1, 32, 0, 0))
            for time in range(t, t + 2 * duration + 1, 10000):
                for idx, value in enumerate([90, 100000 * (rank + 1), 25000, 0, 0, 900000, 0, 0, 450000]):
                    db.execute("INSERT INTO GPU_METRICS VALUES (?,?,?,?)", (time, 256 + gpu, idx, value))
    db.commit()
    db.close()
    return path


def _analyse(trace):
    return subprocess.run([sys.executable, SUITE / "analyse.py", trace], capture_output=True, text=True)


def test_counter_units_graph_correlation_and_waves(tmp_path):
    result = _analyse(_report(tmp_path))
    assert result.returncode == 0, result.stderr
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    for row in rows:
        assert row["ag_ctas"] == "2" and row["rs_ctas"] == "4"
        assert int(row["background_ctas"]) == {"solo": 0, "placeholder": 1, "ag": 2, "rs": 4}[row["mode"]]
        assert row["waves_model"] == "7" and row["waves_minus_one_slot_model"] == "8"
        assert float(row["dram_total_gbps"]) == 400 + 320 * int(row["rank"])
        assert float(row["nvlink_rx_user_gbps"]) == 90
        assert float(row["nvlink_tx_user_pct_of_nominal"]) == 5
        if row["mode"] != "solo":
            assert float(row["slowdown_pct"]) == pytest.approx(10)
            assert float(row["throughput_loss_pct"]) == pytest.approx(100 / 11)
            assert float(row["overlap_pct"]) == 100
    assert len((tmp_path / "kernels.csv").read_text().splitlines()) == 17


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=start+1000 WHERE demangledName=4", "Incomplete overlap"),
        ("UPDATE GPU_METRICS SET value=0 WHERE metricId=5", "no directional NVLink traffic"),
        ("UPDATE GPU_METRICS SET value=0 WHERE metricId=8", "no directional NVLink traffic"),
        ("DELETE FROM GPU_METRICS WHERE metricId=2", "Invalid HBM/NVLink sample"),
        ("DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=2", "Missing or duplicate"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=2 WHERE demangledName=3", "Unexpected CTA geometry"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=4 WHERE demangledName=4", "Unexpected CTA geometry for ag"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET clusterX=2 WHERE demangledName=4", "Unexpected CTA geometry for rs"),
    ],
)
def test_reject_bad_traces(tmp_path, change, error):
    path = _report(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute(change)
    result = _analyse(path)
    assert result.returncode != 0 and error in result.stderr
