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


def test_ws_matrix(tmp_path: Path) -> None:
    """Check AG/RS pairs, mode-specific libraries, and memory bounds."""
    import subprocess

    launcher = Path(__file__).resolve().parents[4] / "examples/gb200/nvls-with-tma/run_nvls_with_tma.sh"
    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/bash\nfor i in {0..3}; do echo "$i, GPU-a$i, NVIDIA H800"; done\n')
    smi.chmod(0o755)
    cmd = ["bash", str(launcher), "--ws-sweep", "--dry-run", "--gpus", "4"]
    env = {"PATH": f"{tmp_path}:/bin:/usr/bin"}
    output = subprocess.check_output(cmd, text=True, env=env)
    lines = [line for line in output.splitlines() if "nsys profile" in line]
    assert len(lines) == 22
    for op in ("ag", "rs"):
        for mode, suffix in (("stock", ""), ("hybrid", "-tma-ag-rs")):
            baseline = next(line for line in lines if f"{mode}-{op}-profile.json" in line)
            assert f"nccl-2.32.3{suffix}/build-sm_90" in baseline
            assert "NCCL_WS_TEAMS=" not in baseline
        for teams, kib in [(1, 4), (1, 16), (1, 32), (2, 16), (4, 16)]:
            for stages in (2, 4):
                name = f"ws-t{teams}-k{kib}-s{stages}-{op}"
                matches = [line for line in lines if f"{name}-profile.json" in line]
                if teams * kib * stages > 227:
                    assert not matches
                    continue
                assert len(matches) == 1
                assert "nccl-2.32.3-tma-ws/build-sm_90" in matches[0]
                assert f"NCCL_WS_TEAMS={teams} NCCL_WS_KIB={kib} NCCL_WS_STAGES={stages}" in matches[0]
                assert "NCCL_SYM_CTAS=1" in matches[0]
    assert subprocess.run([*cmd, "--rs-sweep"], env=env, check=False).returncode != 0


def test_ws_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare against the matching op and reject a fallback without the WS reservation."""
    import csv
    import json
    import sys

    modes = ["stock", "hybrid", "ws-t2-k16-s4"]
    (tmp_path / "ws-modes.txt").write_text("\n".join(modes))
    for mode, speed in zip(modes, [100, 80, 120], strict=True):
        for op in ("ag", "rs"):
            case = f"{mode}-{op}"
            folder = tmp_path / f"nvls-4gpu-1024MiB-bf16-{case}"
            folder.mkdir()
            timing = dict(
                gpus=4,
                mib=1024,
                model="NVIDIA H800",
                iters=5,
                warmup=5,
                profiled=True,
                op=op,
                bus_GBs=speed if op == "ag" else speed / 2,
                median_us=1000,
            )
            (folder / f"{case}-profile.json").write_text(json.dumps(timing))
            path = folder / f"{case}.sqlite"
            with sqlite3.connect(path) as db:
                db.executescript("""
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(blockX,dynamicSharedMemory,shortName);
                    CREATE TABLE StringIds(id,value);
                    INSERT INTO StringIds VALUES (1,'ncclSymkDevKernel');
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (512,232448,1);
                """)
    main = ANALYSIS["main"]
    rows = [dict(gpu=gpu, overlap_ns=10, **dict.fromkeys(ANALYSIS["FIELDS"], 1)) for gpu in range(4)]
    monkeypatch.setitem(main.__globals__, "_samples", lambda *args, **kwargs: rows)
    monkeypatch.setattr(sys, "argv", ["analyse_nsys.py", str(tmp_path)])
    main()
    with (tmp_path / "comparison.csv").open() as stream:
        comparison = list(csv.DictReader(stream))
    assert len(comparison) == 6
    for row in comparison[-2:]:
        assert float(row["delta_pct"]) == pytest.approx(20)
        assert float(row["vs_hybrid_pct"]) == pytest.approx(50)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET dynamicSharedMemory=0")
    with pytest.raises(ValueError, match="Missing shared memory"):
        main()


def test_stock_smem_abba(tmp_path: Path) -> None:
    """Pin the BF16 RS launch and keep A/B on the same binary in both orders."""
    import subprocess

    launcher = Path(__file__).resolve().parents[4] / "examples/gb200/nvls-with-tma/run_nvls_with_tma.sh"
    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/bash\nfor i in {0..3}; do echo "$i, GPU-a$i, NVIDIA H800"; done\n')
    smi.chmod(0o755)
    cmd = ["bash", str(launcher), "--stock-rs-smem", "--dry-run"]
    env = {"PATH": f"{tmp_path}:/bin:/usr/bin"}
    output = subprocess.check_output(cmd, text=True, env=env)
    lines = [line for line in output.splitlines() if "nsys profile" in line]
    expected = [("stock-rs", 0), ("smem-a1-rs", 0), ("smem-b1-rs", 227), ("smem-b2-rs", 227), ("smem-a2-rs", 0)]
    assert list(ANALYSIS["SMEM_KIB"].items()) == expected
    assert len(lines) == 5
    for line, (case, kib) in zip(lines, expected, strict=True):
        assert f"/{case}-profile.json " in line
        assert "--op rs --mib 1024 --iters 5 --warmup 5" in line
        assert "NCCL_SYM_CTAS=1" in line
        if case == "stock-rs":
            assert "NCCL_STOCK_RS_SMEM_KIB=" not in line
            assert "nccl-2.32.3/build-sm_90/lib" in line
        else:
            assert f"NCCL_STOCK_RS_SMEM_KIB={kib} " in line
            assert "nccl-2.32.3-stock-rs-smem/build-sm_90/lib" in line
    assert subprocess.run([*cmd, "--ws-sweep"], env=env, check=False).returncode != 0


def test_stock_smem_validation() -> None:
    """Fail on wrong launch, mismatched libraries or truncated measurement sets."""
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,
                                               staticSharedMemory,dynamicSharedMemory,shortName);
        CREATE TABLE StringIds(id,value);
        INSERT INTO StringIds VALUES (1,'ncclSymkDevKernel_ReduceScatter_LDMC_sum_bf16');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1,1,1,512,1,1,72,0,232448,1);
    """)
    check = ANALYSIS["_check_smem_launch"]
    check(db, "smem-b1-rs")
    with pytest.raises(ValueError, match="Unexpected stock RS"):
        check(db, "smem-a1-rs")
    db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET registersPerThread=68")
    with pytest.raises(ValueError, match="Unexpected stock RS"):
        check(db, "smem-b2-rs")
    db.close()
    timings = {
        case: dict(
            mib=1024,
            iters=5,
            lib="stock" if case == "stock-rs" else "control",
            rank_us=[[1] * 5] * 3 + [[200 if kib else 100] * 5],
        )
        for case, kib in ANALYSIS["SMEM_KIB"].items()
    }
    pairs = ANALYSIS["_smem_pairs"]
    assert [row["delta_pct"] for row in pairs(timings)] == [-50.0] * 3
    timings["smem-b2-rs"]["lib"] = "other"
    with pytest.raises(ValueError, match="control library"):
        pairs(timings)
    timings["smem-b2-rs"]["lib"] = "control"
    timings["smem-a2-rs"]["rank_us"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        pairs(timings)
