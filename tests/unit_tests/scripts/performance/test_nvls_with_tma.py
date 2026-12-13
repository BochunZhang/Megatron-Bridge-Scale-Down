# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import runpy
import sqlite3
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit
ANALYSIS = runpy.run_path(str(Path(__file__).resolve().parents[4] / "examples/gb200/nvls-with-tma/analyse_nsys.py"))


@pytest.mark.parametrize(("model", "gpus", "peak"), [("GB200", 4, 900), ("H800", 4, 200), ("H800", 8, 200)])
def test_single_cta_counters(model: str, gpus: int, peak: int) -> None:
    """Resolve remapped GPUs and weight partial sampling intervals."""
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE StringIds(id,value);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid,deviceId,start,end,gridX,gridY,gridZ,shortName);
        CREATE TABLE TARGET_INFO_CUDA_DEVICE(pid,cudaId,gpuId);
        CREATE TABLE TARGET_INFO_GPU(id,name,memoryBandwidth);
        CREATE TABLE TARGET_INFO_GPU_METRICS(typeId,metricId,metricName);
        CREATE TABLE GPU_METRICS(typeId,metricId,timestamp,value);
    """)
    kernel = ANALYSIS["KERNELS"]["ag"]
    db.execute("INSERT INTO StringIds VALUES (1,?)", (kernel,))
    for pid in range(gpus):
        gpu = 7 - pid
        db.execute("INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (?,0,?)", (pid, gpu))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,0,5000,35000,1,1,1,1)", (pid << 24,))
        db.execute("INSERT INTO TARGET_INFO_GPU VALUES (?,?,8000000000000)", (gpu, model))
        for mid, name in enumerate(ANALYSIS["COUNTERS"]):
            db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?,?,?)", (256 + gpu, mid, name))
            for ts in (0, 20000, 40000):
                db.execute("INSERT INTO GPU_METRICS VALUES (?,?,?,?)", (256 + gpu, mid, ts, 20000 * (mid + 1)))
    samples = ANALYSIS["_samples"]
    rows = samples(db, kernel, 1, 50000, gpus=gpus, model=model)
    assert len(rows) == 2 * gpus
    assert {row["gpu"] for row in rows} == set(range(8 - gpus, 8))
    assert all(row["overlap_ns"] == 15000 for row in rows)
    assert rows[0]["hbm_GBs"] == 96
    assert rows[0]["hbm_pct"] == pytest.approx(1.2)
    assert rows[0]["nvlink_rx_GBs"] == 7
    assert rows[0]["nvlink_tx_GBs"] == 11
    assert rows[0]["nvlink_pct"] == pytest.approx(900 / peak)
    db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=2")
    with pytest.raises(ValueError, match="grid=2"):
        samples(db, kernel, 1, 50000, gpus=gpus, model=model)
    db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=1")
    db.execute("DELETE FROM GPU_METRICS WHERE timestamp=20000")
    with pytest.raises(ValueError, match="coverage"):
        samples(db, kernel, 1, 50000, gpus=gpus, model=model)
    db.execute("DELETE FROM TARGET_INFO_GPU_METRICS WHERE metricId=1")
    with pytest.raises(ValueError, match="six raw"):
        samples(db, kernel, 1, 50000, gpus=gpus, model=model)
    db.close()


def test_pipeline_matrix() -> None:
    """Keep each depth paired with its direct control and fit Hopper SMEM."""
    import subprocess

    launcher = Path(__file__).resolve().parents[4] / "examples/gb200/nvls-with-tma/run_nvls_with_tma.sh"
    output = subprocess.check_output(
        ["bash", str(launcher), "--rs-sweep", "--dry-run", "--gpus", "4"],
        text=True,
        env={"PATH": "/bin:/usr/bin"},
    )
    lines = [line for line in output.splitlines() if "nsys profile" in line]
    assert len(lines) == 26
    assert "stock-rs" in lines[0]
    for warps in (8, 12, 16):
        for stages in range(5):
            for wait in ["direct"] if not stages else ["full", "read"]:
                name = f"w{warps}-s{stages}-{wait}-rs"
                matching = [line for line in lines if name in line]
                if stages * warps * 4 > 227:
                    assert not matching
                    continue
                assert len(matching) == 1
                assert f"NCCL_TMA_RS_WARPS={warps} " in matching[0]
                assert f"NCCL_TMA_RS_STAGES={stages} " in matching[0]
                assert f"NCCL_TMA_RS_READ_WAIT={int(wait == 'read')} " in matching[0]
