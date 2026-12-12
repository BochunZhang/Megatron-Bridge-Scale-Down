# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import runpy
import sqlite3
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit
ANALYSIS = runpy.run_path(str(Path(__file__).resolve().parents[4] / "examples/gb200/nvls-with-tma/analyse_nsys.py"))


def test_single_cta_counters() -> None:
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
    for pid in range(4):
        gpu = 7 - pid
        db.execute("INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (?,0,?)", (pid, gpu))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,0,5000,35000,1,1,1,1)", (pid << 24,))
        db.execute("INSERT INTO TARGET_INFO_GPU VALUES (?,'GB200',8000000000000)", (gpu,))
        for mid, name in enumerate(ANALYSIS["COUNTERS"]):
            db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?,?,?)", (256 + gpu, mid, name))
            for ts in (0, 20000, 40000):
                db.execute("INSERT INTO GPU_METRICS VALUES (?,?,?,?)", (256 + gpu, mid, ts, 20000 * (mid + 1)))
    samples = ANALYSIS["_samples"]
    rows = samples(db, kernel, 1, 50000)
    assert len(rows) == 8
    assert {row["gpu"] for row in rows} == {4, 5, 6, 7}
    assert all(row["overlap_ns"] == 15000 for row in rows)
    assert rows[0]["hbm_GBs"] == 96
    assert rows[0]["hbm_pct"] == pytest.approx(1.2)
    assert rows[0]["nvlink_rx_GBs"] == 7
    assert rows[0]["nvlink_tx_GBs"] == 11
    assert rows[0]["nvlink_pct"] == 1
    db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=2")
    with pytest.raises(ValueError, match="grid=2"):
        samples(db, kernel, 1, 50000)
    db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=1")
    db.execute("DELETE FROM GPU_METRICS WHERE timestamp=20000")
    with pytest.raises(ValueError, match="coverage"):
        samples(db, kernel, 1, 50000)
    db.execute("DELETE FROM TARGET_INFO_GPU_METRICS WHERE metricId=1")
    with pytest.raises(ValueError, match="six raw"):
        samples(db, kernel, 1, 50000)
    db.close()
