# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side checks for the standalone global rank 0 AG and RS pause experiments."""

import csv
import json
import math
import os
import runpy
import shlex
import shutil
import sqlite3
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import pytest


pytestmark = pytest.mark.unit
SUITE = Path(__file__).resolve().parents[4] / "examples/scale-down/04-motivation/04-rank0-ag-gemm"
MEASURE = runpy.run_path(str(SUITE / "measure.py"))
ANALYSE = runpy.run_path(str(SUITE / "analyse.py"))


def _launch(*args, node=0, mode="ag"):
    return subprocess.run(
        ["bash", SUITE / f"run_gb200_rank0_{mode}_gemm.sh", "--dry-run", "--gpu", "32", "--nnode", "8", *args],
        env=dict(os.environ, NODE_RANK=str(node), MASTER_ADDR="localhost"),
        capture_output=True,
        text=True,
    )


def test_global_rank_zero_and_other_nodes():
    for node in (0, 1):
        result = _launch(node=node)
        assert result.returncode == 0, result.stderr
        command = shlex.split(result.stdout.splitlines()[-1])
        assert ("profile" in command) == (node == 0)
        assert f"--node_rank={node}" in command and "--nproc_per_node=4" in command
        assert str(SUITE / "measure.py") in command
        assert "--rs-pause" not in command and "--ce-granularity-bytes" not in command
        cycles = command[command.index("--ag-pause") + 1]
        assert list(map(int, cycles.split(","))) == [*range(0, 4097, 512), 5120, 6144, 7168, 7680]
        cases = MEASURE["_schedule"](cycles, rank=node * 4)
        assert cases[:2] == [("solo", 0, 0), ("placeholder", 0, 0)]
        assert len(cases) == 15
        assert all(m == "ag" and actual == (0 if node else p) for m, p, actual in cases[2:])
    assert "rank 0 cycles=0,3072,3584" in _launch("--pause", "3072,3584").stdout


@pytest.mark.parametrize("mode", ["rs", "ag_rs"])
def test_rank0_rs_schedule_and_library(mode):
    result = _launch(mode=mode)
    assert result.returncode == 0, result.stderr
    assert f"{MEASURE['NCCL_DIR']}/build/lib/libnccl.so.2, rs_pause_position=after-stg" in result.stdout
    assert "-qwen03" not in result.stdout
    command = shlex.split(result.stdout.splitlines()[-1])
    rs = command[command.index("--rs-pause") + 1]
    assert list(map(int, rs.split(","))) == [*range(0, 2049, 256), 3072, 3584, 4096, 4608]
    assert ("--ag-pause" in command) == (mode == "ag_rs")
    ag = "0,512" if mode == "ag_rs" else None
    for rank in (0, 1, 4, 31):
        cases = MEASURE["_schedule"](ag, rank=rank, rs_pauses="512")
        assert cases[-2:] == [("rs", 0, 0), ("rs", 512, 0 if rank else 512)]
        assert len(cases) == (6 if ag else 4)
    assert _launch("--rs-pause", "256,256", mode=mode).returncode == 2


@pytest.mark.parametrize("bad", ["0,0", "-1", "0,", "4294967296", "03"])
def test_invalid_pause(bad):
    assert _launch("--ag-pause", bad).returncode == 2


def test_plan_checks_actual_encoded_cycles_and_qos():
    plan = bytearray(112)
    struct.pack_into("<II", plan, 96, 3072, 0)
    check = MEASURE["_check_plan"]
    assert check(plan, expected=3072) == 3072
    with pytest.raises(RuntimeError):
        check(plan, expected=0)
    plan[100] = 1
    with pytest.raises(RuntimeError):
        check(plan, expected=3072)
    plan[100] = 0
    plan[80] = 1
    assert check(plan, expected=3072, mode="rs") == 3072
    with pytest.raises(RuntimeError, match="collective"):
        check(plan, expected=3072, mode="ag")


def _fixture(folder, *, include_rs=False):
    cases = [["solo", 0], ["placeholder", 0], ["ag", 0], ["ag", 3072]]
    cfg = dict(
        experiment="rank0-ag-gemm",
        shape=list(MEASURE["SHAPE"]),
        world=4,
        groups=1,
        kernels=2,
        ag_ctas=1,
        metric_hz=100000,
        cuda_graph=True,
        launch_comm_first=True,
        compute_sync="external_event",
        gemm_margin=None,
        plan_entry_bytes=112,
        cases=cases,
        ranks=[
            dict(rank=i, uuid=f"uuid{i}", sm_mhz_before=1800, sm_mhz_after=1800, ag_cycles=[0, 3072 if i == 0 else 0])
            for i in range(4)
        ],
    )
    if include_rs:
        cases.extend([["rs", 0], ["rs", 3072]])
        cfg.update(
            experiment="rank0-ag-rs-gemm",
            rs_ctas=2,
            nccl_dir=MEASURE["NCCL_DIR"],
            nccl_sha256="f" * 64,
            rs_pause_position="after-stg",
            nccl=[2, 32, 3],
        )
        for row in cfg["ranks"]:
            row["rs_cycles"] = [0, 3072 if row["rank"] == 0 else 0]
    (folder / "run.json").write_text(json.dumps(cfg))
    path = folder / "trace.sqlite"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1,'cudaGraphLaunch_v10000'),(2,'nvjet_sm100_NNT'),(3,'fsdpPlaceholder'),
            (4,'ncclSymkDevKernel_Persistent_Multimem_Plan');
        CREATE TABLE TARGET_INFO_GPU(uuid,id,pwGpuId);
        INSERT INTO TARGET_INFO_GPU VALUES ('uuid0',2,3), ('uuid1',0,1);
        CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,globalTid,correlationId,nameId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,deviceId,graphId,graphNodeId,correlationId,
            demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,clusterX,clusterY,clusterZ,dynamicSharedMemory);
        CREATE TABLE TARGET_INFO_GPU_METRICS(typeId,metricId,metricName);
        INSERT INTO TARGET_INFO_GPU_METRICS VALUES (259,1,'NVLink RX Requests User Data [Bytes]'),
            (259,2,'NVLink TX Requests User Data [Bytes]'),(259,3,'DRAM Read [Sectors]'),(259,4,'DRAM Write [Sectors]');
        CREATE TABLE GPU_METRICS(timestamp,typeId,metricId,value);
    """)
    if include_rs:
        db.execute("""INSERT INTO TARGET_INFO_GPU_METRICS VALUES (259,5,'NVLink RX Responses User Data [Bytes]'),
                    (259,6,'NVLink TX Responses User Data [Bytes]')""")
    pid = 42 << 24
    for corr, (mode, pause) in enumerate(cases, 1):
        t = 1_000_000 * corr
        prefix = "rank0_comm" if include_rs else "rank0_ag"
        label = f"{prefix}/0/{mode}/{pause}/0"
        db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,NULL)", (t - 20, t + 300000, pid + 1, label))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,1)", (t - 10, pid + 1, corr))
        duration = (100000, 105000, 130000, 110000, 120000, 100000)[corr - 1]
        insert = "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,2,1,?,?,?,?,1,1,?,1,1,?,1,1,?)"
        for i in range(2):
            start = t + i * (duration + 5000)
            db.execute(insert, (start, start + duration, pid, i + 1, corr, 2, 2176, 256, 2, 213280))
        if mode != "solo":
            idle = mode == "placeholder"
            width = 2 if mode == "rs" else 1
            db.execute(
                insert,
                (
                    t - 1,
                    t + 300000,
                    pid,
                    3,
                    corr,
                    3 if idle else 4,
                    width,
                    512,
                    0 if idle else width,
                    131072 if idle else 0,
                ),
            )
        for stamp in range(t, t + 300000, 10000):
            rx = 0 if mode == "rs" or (pause and stamp == t) else 7200000
            counters = [rx, 120000 if pause else 240000, 125000, 250000]
            if include_rs:
                counters.extend([170000, 0 if mode != "rs" or (pause and stamp == t) else 6500000])
            for metric, value in enumerate(counters, 1):
                db.execute("INSERT INTO GPU_METRICS VALUES (?,259,?,?)", (stamp, metric, value))
    db.commit()
    db.close()
    return path


def test_gpu0_gemm_speed_excludes_gaps_and_low_traffic(tmp_path):
    ANALYSE["_analyse"](_fixture(tmp_path), tmp_path)
    with (tmp_path / "rank0-summary.csv").open() as f:
        solo, idle, base, paused = csv.DictReader(f)
    assert solo["kernel_us"] == "100.0" and idle["kernel_us"] == "105.0" and base["kernel_us"] == "130.0"
    assert (paused["total"], paused["kept"], paused["kernel_us"]) == ("2", "1", "110.0")
    assert float(paused["vs_solo_pct"]) == pytest.approx(10)
    assert float(paused["vs_ag0_pct"]) == pytest.approx(100 * (110 / 130 - 1))
    assert float(paused["tflops"]) == pytest.approx(2 * math.prod(MEASURE["SHAPE"]) / 110e6)
    assert (paused["rx_requests_gbps"], paused["tx_requests_gbps"]) == ("720.0", "12.0")
    assert (paused["dram_read_gbps"], paused["dram_write_gbps"]) == ("400.0", "800.0")


def test_rs_uses_tx_responses_and_its_own_zero(tmp_path):
    trace = _fixture(tmp_path, include_rs=True)
    ANALYSE["_analyse"](trace, tmp_path)
    with (tmp_path / "rank0-summary.csv").open() as f:
        _, _, _, ag, base, rs = csv.DictReader(f)
    assert ag["vs_rs0_pct"] == rs["vs_ag0_pct"] == ""
    assert (rs["kept"], rs["tx_responses_gbps"], rs["rx_responses_gbps"]) == ("1", "650.0", "17.0")
    assert base["kernel_us"] == "120.0" and rs["kernel_us"] == "100.0"
    assert float(rs["vs_rs0_pct"]) == pytest.approx(100 * (100 / 120 - 1))
    assert rs["rs_us"] and not rs["ag_us"]
    config = tmp_path / "run.json"
    data = json.loads(config.read_text())
    data["rs_pause_position"] = "before-stg"
    with pytest.raises(ValueError, match="after-STG"):
        ANALYSE["_validate"](data)
    data["rs_pause_position"] = "after-stg"
    data["ranks"][3]["rs_cycles"][1] = 3072
    with pytest.raises(ValueError, match="RS pauses on rank 3"):
        ANALYSE["_validate"](data)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("UPDATE GPU_METRICS SET value=0 WHERE metricId=1", "No usable"),
        ("DELETE FROM GPU_METRICS WHERE timestamp=4010000", "metrics gap"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=1 WHERE correlationId=3 AND demangledName=2", "geometry"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET deviceId=0", "Wrong rank 0"),
        ("DELETE FROM NVTX_EVENTS WHERE start<1500000", "graph launches"),
    ],
)
def test_reject_invalid_trace(tmp_path, change, reason):
    path = _fixture(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute(change)
    with pytest.raises(ValueError, match=reason):
        ANALYSE["_analyse"](path, tmp_path)


def test_reject_peer_using_rank0_pause(tmp_path):
    trace = _fixture(tmp_path)
    config = tmp_path / "run.json"
    data = json.loads(config.read_text())
    data["ranks"][1]["ag_cycles"] = [0, 3072]
    config.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="on rank 1"):
        ANALYSE["_analyse"](trace, tmp_path)


@pytest.mark.parametrize("scenario", ["success", "mismatch", "failure", "wrong_build"])
def test_two_node_launcher(tmp_path, scenario):
    """Use the real file barriers with stand-ins for both GPU hosts."""
    core = tmp_path / "megatron/core"
    fsdp = core / "distributed/fsdp/src/megatron_fsdp"
    fsdp.mkdir(parents=True)
    (core / "full_cuda_graph.py").write_text("active_plan_storage")
    (fsdp / "multimem.py").write_text("ncclMultimemPlanRecordFirst MultimemGraphBatch")
    (fsdp / "sm_placeholder.cu").touch()
    (fsdp / "sm_placeholder.py").touch()
    root = tmp_path / "bridge"
    src = SUITE.parents[3]
    suite = root / SUITE.relative_to(src)
    shutil.copytree(SUITE, suite, ignore=shutil.ignore_patterns("__pycache__"))
    for path in (
        "examples/scale-down/04-motivation/benchmark_sync.sh",
        "examples/gb200/hbm-conflict/gb200-ce-hbm-metrics.config",
        *(
            f"scripts/scale-down/common/{name}.sh"
            for name in ("gloo_socket_ifname", "launch_barrier", "run_timestamp_and_logs", "nvidia_gpu_info")
        ),
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / path, root / path)
    lib = root / MEASURE["NCCL_DIR"] / "build/lib/libnccl.so.2"
    lib.parent.mkdir(parents=True)
    marker = "NCCL version 2.32.3-persistent-multimem-ag-rs-v5-after-stg+cuda"
    lib.write_text(marker if scenario != "wrong_build" else marker.replace("v5-after-stg", "v4-wait"))
    alternate = root / (MEASURE["NCCL_DIR"] + "-qwen03") / "build/lib/libnccl.so.2"
    alternate.parent.mkdir(parents=True)
    alternate.write_text(marker)
    for name, script in {
        "ip": "echo '1: bond1'",
        "git": "echo stub",
        "nvidia-smi": """
            case $* in
                *--query-gpu=index*) for i in 0 1 2 3; do echo "$i, GPU-$i, NVIDIA GB200"; done ;;
                *--reset-gpu-clocks*) touch "$RESULTS_ROOT/reset-$NODE_RANK" ;;
            esac""",
        "stdbuf": "exec sleep 20",
        "uv": """
            if [[ $* == *torch.distributed.run* ]]; then
                [[ $FSDP3_PERSISTENT_NCCL_LIB == "$EXPECTED_LIB" && $* == *--rs-pause* ]] || exit 42
                touch "$RESULTS_ROOT/launched-$NODE_RANK"
                [[ $SCENARIO == failure && $NODE_RANK == 1 ]] && exit 37
                echo evidence > "${!#}/run.json"
            else
                echo GPU-0,GPU-1,GPU-2,GPU-3
            fi""",
        "nsys": """
            if [[ $1 == --version ]]; then echo version; exit; fi
            while [[ $1 != uv ]]; do
                if [[ $1 == --output=* ]]; then echo report > "${1#--output=}.nsys-rep"; fi
                shift || exit 1
            done
            exec "$@" """,
    }.items():
        binary = tmp_path / name
        binary.write_text("#!/usr/bin/env bash\n" + script + "\n")
        binary.chmod(0o755)

    results = tmp_path / "results"

    def launch(rank):
        env = dict(
            os.environ,
            PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            SCENARIO=scenario,
            NODE_RANK=str(rank),
            MASTER_ADDR="localhost",
            RUN_TIME="20261226-120000",
            RESULTS_ROOT=str(results),
            FSDP3_SYNC_TIMEOUT_SECONDS="8",
            FSDP3_PERSISTENT_NCCL_LIB=str(alternate),
            EXPECTED_LIB=str(lib),
            MEGATRON_LM_DIR=str(tmp_path),
            NSYS_BIN=str(tmp_path / "nsys"),
            CUDA_VISIBLE_DEVICES="0,1,2,3",
        )
        return subprocess.run(
            [
                "bash",
                suite / "run_gb200_rank0_ag_rs_gemm.sh",
                "--gpu",
                "8",
                "--nnode",
                "2",
                "--report-only",
                "--rs-pause",
                "0" if scenario == "mismatch" and rank else "0,512",
            ],
            env=env,
            text=True,
            capture_output=True,
            timeout=20,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        processes = list(pool.map(launch, range(2)))
    assert all((p.returncode == 0) == (scenario == "success") for p in processes), processes
    assert len(list(results.glob("launched-*"))) == (0 if scenario in ("mismatch", "wrong_build") else 2)
    assert len(list(results.glob("reset-*"))) == (0 if scenario == "wrong_build" else 2)
    if scenario == "failure":
        assert processes[1].returncode == 37


def test_simplify_only_node0_and_requested_runs(tmp_path):
    runs = []
    for i, op in enumerate(("ag", "rs", "ag-rs")):
        run = tmp_path / f"dp32-ag1-{i}"
        runs.append(run)
        node = run / "node0"
        node.mkdir(parents=True)
        (run / "node1").mkdir()
        (run / "node1/benchmark.log").write_text("do not include")
        (node / "run.json").write_text(json.dumps({"experiment": f"rank0-{op}-gemm"}))
        (node / f"gb200-rank0-{op}-gemm.nsys-rep").write_bytes(b"report bytes")
        for name in (
            "other.nsys-rep",
            "command.txt",
            "benchmark.log",
            "clocks.csv",
            "trace.sqlite",
            "rank0-kernels.csv",
            "nccl.log",
            "rank0-summary.csv",
        ):
            (node / name).write_text(name)
        (node / "extensions").mkdir()
        (node / "extensions/object.so").write_bytes(b"binary")
        os.utime(run, (1000 + i, 1000 + i))
    output = tmp_path / "selected.zip"
    cmd = [sys.executable, SUITE / "simplify.py", runs[0], runs[1] / "node0", "-o", output]
    subprocess.run(cmd, check=True)
    with ZipFile(output) as z:
        expected = {"manifest.json"}
        for run, mode in zip(runs, ("ag", "rs")):
            prefix = f"{run.name}/node0/"
            expected.update(
                prefix + name
                for name in (
                    "command.txt",
                    "run.json",
                    "clocks.csv",
                    "benchmark.log",
                    "rank0-summary.csv",
                    f"gb200-rank0-{mode}-gemm.nsys-rep",
                )
            )
            assert z.read(prefix + f"gb200-rank0-{mode}-gemm.nsys-rep") == b"report bytes"
        assert set(z.namelist()) == expected
        assert len(json.loads(z.read("manifest.json"))["reports"]) == 2
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    latest = tmp_path / "latest.zip"
    subprocess.run([sys.executable, SUITE / "simplify.py", "--results-root", tmp_path, "-o", latest], check=True)
    with ZipFile(latest) as z:
        assert all(n == "manifest.json" or n.startswith("dp32-ag1-2/node0/") for n in z.namelist())


def test_simplify_rejects_missing_node0_report(tmp_path):
    node = tmp_path / "node0"
    node.mkdir()
    (node / "run.json").write_text('{"experiment":"rank0-rs-gemm"}')
    archive = tmp_path / "partial.zip"
    result = subprocess.run([sys.executable, SUITE / "simplify.py", node, "-o", archive], capture_output=True)
    assert result.returncode == 2 and not archive.exists()
