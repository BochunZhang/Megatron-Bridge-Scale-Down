"""Host-only checks for the GB200 Edro recorder, launch matrix and trace join."""

import csv
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest


pytestmark = pytest.mark.unit
SUITE = Path(__file__).resolve().parents[4] / "examples/scale-down/04-motivation/03-memory-latency-detect"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(SUITE), *sys.path])
    for name in ("sensor", "analyse", "analyse_latency"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import analyse_latency
    import sensor

    return sensor, analyse_latency


def _launch(variant, *args):
    return subprocess.run(
        ["bash", SUITE / f"run_gb200_memory_latency_{variant}.sh", "--dry-run", "--gpu", "4", *args],
        text=True,
        capture_output=True,
        env=dict(os.environ, NNODES="1", NVTE_EXT_MARGIN_SM="99"),
    )


@pytest.mark.parametrize(
    "variant,margin",
    [
        ("gemm", 2),
        ("gemm_more_wave", 2),
        ("gemm_more_wave_with_margin", 3),
        ("rmsnorm", 2),
        ("rmsnorm_hidden", 2),
    ],
)
def test_schedule(variant, margin):
    result = _launch(variant, "--pause", "0,512", "--ag-cta", "2", "--rs-cta", "4")
    assert result.returncode == 0, result.stderr
    assert f"GEMM margin={margin} RMSNorm margin=6" in result.stdout
    assert "probe=2 SM, work=150 SM, recording=on" in result.stdout
    assert "--cuda-graph-trace=node" in result.stdout
    assert "--probe-capacity 1048576" in result.stdout
    assert "AG only + overlap (0,512)" in result.stdout
    assert "03-memory-latency-detect" in result.stdout
    if variant == "rmsnorm_hidden":
        assert "Hidden RMSNorm 4096x5120, target=146 SM" in result.stdout
        assert "--variant rmsnorm_hidden " in result.stdout
        assert "latency_rmsnorm_hidden_probe_on" in result.stdout


def test_hidden_rmsnorm_calls(modules, monkeypatch):
    _, ana = modules
    torch, tex = MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformer_engine_torch", tex)
    torch.randn.side_effect = [MagicMock(), MagicMock()]
    torch.empty_like.side_effect = [MagicMock(), MagicMock()]
    shape, calls, checks = ana.rmsnorm_hidden.build(2, "cuda:0", margin=6)
    assert shape == (4096, 5120, 0) and len(calls) == len(checks) == 2
    assert calls[0].args[0] is not calls[1].args[0]
    assert calls[0].args[3] is not calls[1].args[3]
    for launch in calls:
        launch()
    torch.randn.assert_called_with((4096, 5120), dtype=torch.bfloat16, device="cuda:0")
    assert tex.rmsnorm_fwd.call_count == 2
    for invocation in tex.rmsnorm_fwd.call_args_list:
        assert invocation.args[2] == 1e-6
        assert invocation.args[4:] == (None, tex.DType.kBFloat16, 6, True)


def test_same_resources_without_sampling():
    result = _launch("rmsnorm", "--probe-off")
    assert result.returncode == 0
    assert "probe=2 SM, work=150 SM, recording=off" in result.stdout
    assert "RMSNorm margin=3" in result.stdout
    assert "--probe-off" in result.stdout


@pytest.mark.parametrize(
    "args",
    [("--probe-capacity", "500"), ("--probe-capacity", "0"), ("--cta", "3"), ("--pause", "0,0"), ("--rs-pause", "-1")],
)
def test_bad_launch(args):
    assert _launch("gemm", *args).returncode == 2


def test_recorder_and_residency(tmp_path, modules):
    sensor, _ = modules
    data = np.arange(4 * 64 * 4, dtype="<u8").reshape(4, 64, 4)
    with ExitStack() as cleanup:
        rec = sensor.Recorder(tmp_path, 0, cleanup)
        rec.begin(("solo", 0, 0))
        rec.drain(data, [32, 32, 0, 32])
        assert (tmp_path / "rank0-warp0.bin").read_bytes() == data[0, :32].tobytes()
        assert len((tmp_path / "rank0-live.csv").read_text().splitlines()) == 4
        rec.drain(data, [32, 32, 0, 32])
        rec.drain(data, [64] * 4)
        with pytest.raises(ValueError, match="published count"):
            rec.drain(data, [32] * 4)
        rec.begin(("ag", 0, 0))
        assert rec.offsets == [64] * 4
        for w in range(4):
            assert (tmp_path / f"rank0-warp{w}.bin").read_bytes() == data[w].tobytes()
    info = [[64, sm, sm, 0] for sm in [2, 2, 5, 5]]
    assert sensor.verify_warps(info, [64] * 4) == [2, 2, 5, 5]
    with pytest.raises(ValueError, match="two SMs"):
        sensor.verify_warps(info[:2] * 2, [64] * 4)
    info[1][3] = 1
    with pytest.raises(ValueError, match="capacity"):
        sensor.verify_warps(info, [64] * 4)


def test_time_selection(modules):
    _, ana = modules
    start = np.arange(100, dtype="i8") * 1000
    data = np.stack([start, start + 500, start, start + np.arange(1, 101)], axis=1)
    result = ana._select(data, [(30000, 40000), (50000, 55000), (54000, 60000)], (0, 0, 1.0, 100))
    assert result[0].tolist() == list(range(33, 41))
    assert result[1].tolist() == list(range(52, 56))
    assert result[2].tolist() == list(range(56, 61))
    with pytest.raises(ValueError, match="anchors"):
        ana._alignment([1, 2, 3, 4, 5, 6], [dict(start=i * 10000, end=i * 10000 + 100) for i in range(6)])


def _fixture(folder, db, comm, variant="gemm"):
    db.executescript("""
        CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
        CREATE TABLE StringIds(id,value);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,globalTid,correlationId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,deviceId,greenContextId,graphId,
            graphNodeId,streamId,correlationId,demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,
            clusterX,clusterY,clusterZ,dynamicSharedMemory);
        CREATE TABLE TARGET_INFO_GPU(uuid,id,pwGpuId);
        CREATE TABLE TARGET_INFO_GPU_METRICS(typeId,metricId,metricName);
        CREATE TABLE GPU_METRICS(timestamp,typeId,metricId,value);
        INSERT INTO TARGET_INFO_GPU VALUES ('gpu-xyz',0,2);
    """)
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
    db.executemany("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (258,?,?)", enumerate(names))
    cases = ["idle", "solo", "placeholder", "ag_only", "ag", "rs_only", "rs"]
    cfg = dict(
        rank=0,
        uuid="xyz",
        variant=variant,
        shape={"gemm": [4096, 17408, 5120], "rmsnorm": [98304, 256, 0], "rmsnorm_hidden": [4096, 5120, 0]}[variant],
        kernels=2,
        ag_ctas=1,
        rs_ctas=1,
        groups=1,
        metric_hz=100000,
        cases=[[m, 0] for m in cases],
        probe_capacity=512,
        sm_mhz_before=1800,
        sm_mhz_after=1800,
        probe_enabled=True,
        partitions={"probe": 2, "remaining": 150},
    )
    (folder / "rank0.json").write_text(json.dumps(cfg))
    records, raw = [], []
    pid = 42 << 24
    for idx, mode in enumerate(cases):
        t = (idx + 1) * 1000000
        db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,NULL)", (t, t + 500000, pid + 1, f"latency/0/{mode}/0/0"))
        anchors = [50000, 52000, 54000, 350000, 352000, 354000]
        records.append(
            json.dumps(dict(mode=mode, pause=0, repeat=0, offsets=[512 * idx] * 4, counts=[512] * 4, anchors=anchors))
        )
        starts = np.arange(512) * 1000
        cycles = starts * 1800 // 1000
        raw.append(np.stack([starts, starts + 300, cycles, cycles + 360 + idx * 18], axis=1))
        nodes = [("edroProbe", 0, 510000, 2, 64, 0, 0)]
        nodes += [("edroStamp", a - 300, a + 300, 1, 1, 0, 0) for a in anchors]
        if mode != "idle" and not mode.endswith("only"):
            kernel = "Gemm" if variant == "gemm" else "rmsnorm_fwd_general_kernel"
            end = 298000 if mode == "rs" else 280000
            nodes.extend([(kernel, 100000, 180000, 512, 128, 1, 0), (kernel, 200000, end, 512, 128, 2, 0)])
        if mode not in ("idle", "solo"):
            idle = mode == "placeholder"
            nodes.append(("fsdpPlaceholder" if idle else comm, 80000, 320000, 1, 512, 3, 131072 if idle else 0))
        for n, (name, lo, hi, grid, threads, node, smem) in enumerate(nodes):
            corr = idx * 100 + n
            db.execute("INSERT INTO StringIds VALUES (?,?)", (corr, name))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)", (t + n, pid + 1, corr))
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,0,?,?,?,1,?,?,?,1,1,?,1,1,1,1,1,?)",
                (t + lo, t + hi, pid, 7 if not n else 8, int(bool(node)), node, corr, corr, grid, threads, smem),
            )
        db.executemany(
            "INSERT INTO GPU_METRICS VALUES (?,258,?,1)",
            ((t + ts, n) for ts in range(0, 500000, 10000) for n in range(len(names))),
        )
    (folder / "rank0-index.jsonl").write_text("\n".join(records))
    for w in range(4):
        np.concatenate(raw).astype("<i8").tofile(folder / f"rank0-warp{w}.bin")


@pytest.mark.parametrize("variant", ["gemm", "rmsnorm", "rmsnorm_hidden"])
def test_full_replay_analysis(modules, tmp_path, variant):
    _, ana = modules
    path = tmp_path / "trace.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        _fixture(tmp_path, db, ana.base._COMM, variant)
    ana.analyse(path)
    with (tmp_path / "latency-summary.csv").open() as f:
        rows = {r["mode"]: r for r in csv.DictReader(f)}
    assert len(rows) == 7
    assert rows["rs"]["variant"] == variant
    assert float(rows["rs"]["span_per_call_us"]) == pytest.approx(99)
    assert float(rows["rs"]["span_vs_solo_pct"]) == pytest.approx(10)
    assert float(rows["rs"]["vs_compute_pct"]) != pytest.approx(10)
    assert rows["rs_only"]["span_vs_solo_pct"] == ""
    assert float(rows["idle"]["p50_ns"]) == pytest.approx(200)
    assert float(rows["ag"]["p50_ns"]) == pytest.approx(240)
    assert float(rows["ag"]["interaction_ns"]) == pytest.approx(0)
    assert int(rows["solo"]["samples"]) == 2 * 4 * 77
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET greenContextId=8")
    with pytest.raises(ValueError, match="shares"):
        ana.analyse(path)
    (tmp_path / "rank0-warp1.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="raw file length"):
        ana.analyse(path)


def test_probe_off_and_failed_coverage(modules):
    _, ana = modules
    cfg = dict(probe_enabled=False, ag_ctas=1, kernels=1, variant="gemm")
    op = dict(
        start=10, end=20, name="Gemm", green=7, grid=128, threads=64, cluster=1, graphId=1, graphNodeId=2, streamId=1
    )
    bg = dict(op, name=ana.base._COMM, grid=1, threads=512, graphNodeId=1, start=0, end=15)
    with pytest.raises(ValueError, match="cover"):
        ana._intervals([bg, op], cfg, "ag")
    bg["end"] = 25
    assert ana._intervals([bg, op], cfg, "ag")[2] == [(10, 20)]
    op["green"] = 0
    with pytest.raises(ValueError, match="Green Context"):
        ana._intervals([bg, op], cfg, "ag")


def test_real_launch_path_with_stub_tools(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    core = tmp_path / "megatron/core"
    src = core / "distributed/fsdp/src/megatron_fsdp"
    src.mkdir(parents=True)
    (src / "sm_placeholder.py").write_text("SMPlaceholder")
    (src / "sm_placeholder.cu").write_text("// fake")
    (src / "multimem.py").write_text("MultimemGraphBatch ncclMultimemPlanRecordFirst bind_multimem_plan")
    (core / "full_cuda_graph.py").write_text("active_plan_storage")
    for name, body in {
        "nvidia-smi": """
            case $* in
                *--query-gpu=index*) for i in 0 1 2 3; do echo "$i, GPU-$i, NVIDIA GB200"; done ;;
                *--reset-gpu-clocks*) echo reset-clocks ;;
                *--lock-gpu-clocks*) echo lock-clocks ;;
                *) exit 30 ;;
            esac""",
        "git": "echo fixture",
        "sha256sum": "echo checksums",
        "uv": "echo GPU-0,GPU-1,GPU-2,GPU-3",
        "stdbuf": "exec sleep 10",
        "nvcc": '[[ $1 == --version ]] || touch "${!#}"',
        "c++": 'touch "${!#}"',
        "cuobjdump": "echo assembly",
        "nsys": """
            if [[ $1 == --version ]]; then echo fixture; exit; fi
            [[ $NVTE_EXT_MARGIN_SM == 3 && $NVTE_FWD_LAYERNORM_SM_MARGIN == 6 ]] || exit 33
            [[ $NVTE_BWD_LAYERNORM_SM_MARGIN == 6 && $* == *measure.py* ]] || exit 34
            for arg in "$@"; do
                if [[ $arg == --output=* ]]; then echo report > "${arg#--output=}.nsys-rep"; exit; fi
            done
            exit 31""",
    }.items():
        tool = tools / name
        tool.write_text("#!/usr/bin/env bash\n" + body + "\n")
        tool.chmod(0o755)
    env = dict(
        PATH=f"{tools}:{os.environ['PATH']}",
        MEGATRON_LM_DIR=str(tmp_path),
        CUDA_HOME=str(tmp_path),
        FSDP3_PERSISTENT_NCCL_LIB=os.devnull,
        NSYS_BIN=str(tools / "nsys"),
        RESULTS_ROOT=str(tmp_path / "results"),
    )
    result = subprocess.run(
        [
            "bash",
            SUITE / "suite.sh",
            "gemm_more_wave_with_margin",
            "--gpu",
            "4",
            "--ag-cta",
            "2",
            "--rs-cta",
            "4",
            "--report-only",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("reset-clocks") == 1
    node = next((tmp_path / "results").rglob("node0"))
    for filename in ("probe.so", "green_context.so", "probe.sass", "command.txt", "benchmark.log"):
        assert (node / filename).exists()
