"""Host-only checks for the GB200 Edro recorder, launch matrix and trace join."""

import csv
import importlib.util
import json
import os
import shlex
import sqlite3
import subprocess
import sys
from collections.abc import Iterable
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import MagicMock
from zipfile import ZipFile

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


def _launch(variant, *args, gpu="4"):
    return subprocess.run(
        ["bash", SUITE / f"run_gb200_memory_latency_{variant}.sh", "--dry-run", "--gpu", gpu, *args],
        text=True,
        capture_output=True,
        env=dict(os.environ, NNODES="1", NODE_RANK="0", MASTER_ADDR="localhost", NVTE_EXT_MARGIN_SM="99"),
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
    assert "gb200-hbm-nvlink.config" in result.stdout
    assert "compute_sync=external_event, compute boundaries per graph=9" in result.stdout
    assert "--rs-pause-position after-stg" in result.stdout
    assert "NCCL=v5-after-stg" in result.stdout
    assert "--probe-capacity 1048576" in result.stdout
    assert "AG only + overlap (0,512)" in result.stdout
    assert "03-memory-latency-detect" in result.stdout
    if variant == "rmsnorm_hidden":
        assert "Hidden RMSNorm 4096x5120, target=146 SM" in result.stdout
        assert "--variant rmsnorm_hidden " in result.stdout
        assert "latency_rmsnorm_hidden_probe_on" in result.stdout


@pytest.mark.parametrize(
    "variant", ["gemm", "gemm_more_wave", "gemm_more_wave_with_margin", "rmsnorm", "rmsnorm_hidden"]
)
def test_dp32_default_pause_sweep(variant):
    result = _launch(variant, "--nnode", "8", gpu="32")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout.splitlines()[-1])
    ag = command[command.index("--ag-pause") + 1]
    rs = command[command.index("--rs-pause") + 1]
    assert list(map(int, ag.split(","))) == [*range(0, 4097, 512), 5120, 6144, 7168, 7680]
    assert list(map(int, rs.split(","))) == [*range(0, 2049, 256), 3072, 3584, 4096, 4608]


def test_rs_only_pause_selection():
    result = _launch("rmsnorm", "--rs-only", "--rs-pause", "0,4096", "--rs-pause-position", "before-stg")
    assert result.returncode == 0, result.stderr
    assert "RS only (0,4096)" in result.stdout and "solo ->" not in result.stdout
    assert "NCCL=v4-wait" in result.stdout and "boundaries per graph=0" in result.stdout
    assert "--rs-only" in shlex.split(result.stdout.splitlines()[-1])
    assert _launch("rmsnorm", "--rs-only", "--ag-pause", "0").returncode == 2
    assert _launch("rmsnorm", "--rs-pause-position", "invalid").returncode == 2


@pytest.mark.parametrize("mode", ["solo", "placeholder", "ag", "rs"])
def test_compute_completion_inside_graph(modules, monkeypatch, mode):
    torch = MagicMock()
    monkeypatch.setenv("MEGATRON_LM_DIR", "unused")
    for name in (
        "torch.distributed",
        "transformer_engine",
        "transformer_engine.pytorch",
        "transformer_engine.pytorch.cpp_extensions.gemm",
        "transformer_engine_torch",
        "ce_multicast",
        "multimem",
        "sm_placeholder",
        "green_context",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.setitem(sys.modules, "torch", torch)
    ref = importlib.util.spec_from_file_location(
        "benchmark", SUITE.parent / "02-comm-influence-on-kernels/benchmark.py"
    )
    base = importlib.util.module_from_spec(ref)
    monkeypatch.setitem(sys.modules, "benchmark", base)
    ref.loader.exec_module(base)
    spec = importlib.util.spec_from_file_location("latency_worker", SUITE / "measure.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    trace = []
    compute, background, placeholder = MagicMock(), MagicMock(), MagicMock()
    ready = background.record_event.return_value
    events = [MagicMock(), MagicMock()]
    torch.cuda.Event.side_effect = events
    for i, event in enumerate(events):
        event.record.side_effect = lambda stream, i=i: trace.append(("record", i, stream))
    compute.wait_event.side_effect = lambda event: trace.append(("wait", event))
    placeholder.start.side_effect = lambda: trace.append("start")
    placeholder.stop.side_effect = lambda: trace.append("stop")
    base.MultimemGraphBatch.return_value.wait.side_effect = lambda ticket, stream: trace.append("join")
    calls = [lambda i=i: trace.append(i) for i in range(3)]
    assert worker._serial_calls([], compute) == []
    assert worker._serial_calls(calls[:1], compute) == calls[:1]
    steps = worker._serial_calls(calls, compute)
    torch.cuda.Event.assert_called_with(external=True)
    assert torch.cuda.Event.call_count == 2
    base._capture(
        calls=steps,
        mode=mode,
        pause=0,
        ctas=1,
        placeholder=placeholder,
        lib=MagicMock(),
        entry_bytes=32,
        group=MagicMock(),
        comm=1,
        tasks={"ag": 1, "rs": 2},
        compute=compute,
        background=background,
    )
    expected = [0, ("record", 0, compute), ("wait", events[0]), 1, ("record", 1, compute), ("wait", events[1]), 2]
    if mode in ("ag", "rs"):
        expected = [("wait", ready), *expected, "join"]
    elif mode == "placeholder":
        expected = ["start", *expected, "stop"]
    assert trace == expected
    torch.cuda.synchronize.assert_not_called()
    compute.synchronize.assert_not_called()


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


def _fixture(folder, db, comm, variant="gemm", *, rs_only=False):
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
    cases = ["idle", "rs_only"] if rs_only else ["idle", "solo", "placeholder", "ag_only", "ag", "rs_only", "rs"]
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


@pytest.mark.parametrize("position", ["before-stg", "after-stg"])
def test_rs_only_bandwidth_and_position(modules, tmp_path, position):
    _, ana = modules
    path = tmp_path / "trace.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        _fixture(tmp_path, db, ana.base._COMM, "rmsnorm", rs_only=True)
        db.execute("UPDATE GPU_METRICS SET value=5000000 WHERE metricId=8")
        db.execute("UPDATE GPU_METRICS SET value=0 WHERE metricId=8 AND timestamp<2120000")
    meta = tmp_path / "rank0.json"
    meta.write_text(json.dumps(json.loads(meta.read_text()) | {"rs_pause_position": position, "rs_only": True}))
    ana.analyse(path)
    with (tmp_path / "latency-summary.csv").open() as f:
        rows = {r["mode"]: r for r in csv.DictReader(f)}
    assert set(rows) == {"idle", "rs_only"}
    assert rows["idle"]["rs_mid60_tx_gbps"] == ""
    rs = rows["rs_only"]
    assert rs["rs_pause_position"] == position
    assert float(rs["rs_mid60_tx_gbps"]) == pytest.approx(500)
    assert float(rs["rs_full_tx_gbps"]) == pytest.approx(500 * 20 / 24)
    assert float(rs["rs_mid60_drop_pct"]) == 0


def test_rs_pause_drop_uses_same_rank_baseline(modules):
    _, ana = modules
    control = dict(
        **ana._stats(None),
        rank=0,
        variant="rmsnorm",
        mode="rs_only",
        pause=0,
        compute_sync="external_event",
        rs_pause_position="after-stg",
        compute_kernel=None,
        grid=None,
        compute_us=None,
        span_per_call_us=None,
        comm_us=12000,
        rs_full_tx_gbps=490,
        rs_mid60_tx_gbps=500,
    )
    limited = dict(control, pause=4096, rs_mid60_tx_gbps=300)
    result = ana._summary([limited, control, dict(limited, rank=1)])
    drops = {(r["rank"], r["pause"]): r["rs_mid60_drop_pct"] for r in result}
    assert drops[0, 4096] == pytest.approx(40)
    assert drops[1, 4096] is None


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
    assert rows["rs"]["compute_sync"] == "legacy"
    assert rows["rs"]["rs_pause_position"] == "unknown"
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


def test_serial_compute_timing_and_legacy_reports(modules, tmp_path):
    _, ana = modules
    path = tmp_path / "trace.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        _fixture(tmp_path, db, ana.base._COMM)
    meta = tmp_path / "rank0.json"
    legacy = meta.read_text()
    meta.write_text(json.dumps(json.loads(legacy) | {"compute_sync": "external_event"}))
    ana.analyse(path)
    with (tmp_path / "latency-kernels.csv").open() as f:
        solo = [row for row in csv.DictReader(f) if row["mode"] == "solo"]
    assert [r["gap_before_ns"] for r in solo] == ["", "20000"]
    assert all(r["compute_sync"] == "external_event" for r in solo)
    boundary = int(solo[0]["end_ns"])
    node = int(solo[1]["start_ns"])
    update = "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=? WHERE graphNodeId=2 AND start=?"
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute(update, (boundary, node)).rowcount == 1
    ana.analyse(path)  # Touching intervals are valid.
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute(update, (boundary - 1, boundary)).rowcount == 1
    with pytest.raises(ValueError, match="compute kernels 1 and 2 overlap by 1 ns"):
        ana.analyse(path)
    meta.write_text(legacy)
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
    library = tmp_path / "libnccl.so.2"
    library.write_bytes(b"NCCL version 2.32.3-persistent-multimem-ag-rs-v5-after-stg+cuda13.0")
    env = dict(
        PATH=f"{tools}:{os.environ['PATH']}",
        MEGATRON_LM_DIR=str(tmp_path),
        CUDA_HOME=str(tmp_path),
        FSDP3_PERSISTENT_NCCL_LIB=str(library),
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


def _collect(source: Path, output: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, SUITE / "simplify.py", source, "-o", output, *args],
        capture_output=True,
        text=True,
    )


def _mock_node(run: Path, node_id: int, ranks: Iterable[int], *, probe: bool = True, trace: bool = True) -> Path:
    node = run / f"node{node_id}"
    node.mkdir(parents=True)
    for name in (
        "command.txt",
        "clocks.csv",
        "benchmark.log",
        "latency-summary.csv",
        "latency-kernels.csv",
        "latency-groups.csv",
        "metrics.csv",
        "trace.sqlite",
        "probe.so",
    ):
        (node / name).write_text("fixture")
    if trace:
        (node / "trace.nsys-rep").write_bytes(b"fake report")
    for rank in ranks:
        cfg = dict(
            rank=rank, probe_enabled=probe, cases=[["solo", 0]], groups=1, probe_capacity=256, sm_mhz_after=1800
        )
        (node / f"rank{rank}.json").write_text(json.dumps(cfg))
        item: dict[str, object] = dict(mode="solo", pause=0, repeat=0)
        if probe:
            item.update(counts=[64] * 4, offsets=[0] * 4, anchors=list(range(6)))
            for w in range(4):
                (node / f"rank{rank}-warp{w}.bin").write_bytes(bytes([rank, w]) * 1024)
            (node / f"rank{rank}-live.csv").write_text("live")
        (node / f"rank{rank}-index.jsonl").write_text(json.dumps(item) + "\n")
    return node


def test_simplify_dp32_all_ranks_and_filters(tmp_path: Path) -> None:
    root = tmp_path / "gb200"
    parent = root / "latency_rmsnorm_hidden_probe_on"
    run = parent / "dp32-ag1-rs1-test"
    for n in range(8):
        _mock_node(run, n, range(4 * n, 4 * n + 4))
    _mock_node(parent / "dp4-ag1-rs1-test", 0, range(4))
    _mock_node(parent / "dp32-ag1-rs4-test", 0, range(4))
    node = run / "node0"
    (node / "rank99-live.csv").symlink_to(node / "benchmark.log")
    out = tmp_path / "default.zip"
    result = _collect(tmp_path, out, "--gpu", "32", "--cta", "1")
    assert result.returncode == 0 and "Incomplete" not in result.stderr, result.stderr
    prefix = node.relative_to(tmp_path)
    with ZipFile(out) as archive:
        assert archive.testzip() is None
        assert sorted(archive.namelist()) == [str(prefix / "rank0-live.csv"), str(prefix / "trace.nsys-rep")]
        assert archive.read(str(prefix / "rank0-live.csv")) == b"live"
        assert archive.read(str(prefix / "trace.nsys-rep")) == b"fake report"

    out = tmp_path / "all.zip"
    result = _collect(tmp_path, out, "--gpu", "32", "--cta", "1", "--full")
    assert result.returncode == 0, result.stderr
    assert "Download:" in result.stderr
    with ZipFile(out) as archive:
        assert archive.testzip() is None
        info = json.loads(archive.read("manifest.json"))
        assert not info["incomplete"] and len(info["reports"]) == 8
        files = archive.namelist()
        assert sum(p.endswith(".bin") for p in files) == 128
        assert sum(p.endswith("-index.jsonl") for p in files) == 32
        assert sum(p.endswith("-live.csv") for p in files) == 32
        assert sum(p.endswith("latency-summary.csv") for p in files) == 8
        assert not any(p.endswith((".sqlite", ".so")) for p in files)
        assert archive.read(str(run.relative_to(tmp_path) / "node7/rank31-warp3.bin")) == bytes([31, 3]) * 1024
    original = out.read_bytes()
    assert _collect(run, out).returncode == 2
    assert out.read_bytes() == original
    assert _collect(tmp_path, tmp_path / "absent.zip", "--gpu", "16").returncode == 2


def test_simplify_default_without_replay_data(tmp_path: Path) -> None:
    parent = tmp_path / "gb200/latency_gemm_probe_on"
    node = parent / "dp4-ag1-rs1-first/node0"
    node.mkdir(parents=True)
    (node / "trace.nsys-rep").write_bytes(b"report")
    (node / "rank0-live.csv").write_text("live")
    retry = _mock_node(parent / "dp4-ag1-rs1-retry", 0, range(2))
    (retry / "rank0-live.csv").unlink()
    other = _mock_node(retry.parent, 1, [2, 3])
    out = tmp_path / "traces.zip"
    result = _collect(parent, out, "--nsys", "all")
    assert result.returncode == 0, result.stderr
    assert "missing rank0-live.csv" in result.stderr and "missing rank metadata" not in result.stderr
    with ZipFile(out) as archive:
        assert set(archive.namelist()) == {
            str(path.relative_to(tmp_path))
            for path in (
                node / "trace.nsys-rep",
                node / "rank0-live.csv",
                retry / "trace.nsys-rep",
                other / "trace.nsys-rep",
            )
        }


def test_simplify_partial_and_compact(tmp_path: Path) -> None:
    run = tmp_path / "gb200/latency_gemm_probe_on/dp4-ag2-rs4-test"
    node = _mock_node(run, 0, range(2))
    _mock_node(run, 1, [2], trace=False)
    (node / "rank1-warp0.bin").write_bytes(b"truncated")
    out = tmp_path / "partial.zip"
    result = _collect(run, out, "--full", "--nsys", "node0")
    assert result.returncode == 0
    with ZipFile(out) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert len(manifest["reports"]) == 1
        issues = " ".join(manifest["incomplete"])
        assert "raw file length" in issues and "missing ranks [3]" in issues
        assert "expected one Nsys" not in issues
    out = tmp_path / "compact.zip"
    assert _collect(node, out, "--summary-only").returncode == 0
    with ZipFile(out) as archive:
        assert json.loads(archive.read("manifest.json"))["summary_only"]
        assert not any(p.endswith((".bin", ".nsys-rep", ".jsonl", "-live.csv")) for p in archive.namelist())
        assert any(p.endswith("node0/latency-summary.csv") for p in archive.namelist())


def test_simplify_probe_off(tmp_path: Path) -> None:
    run = tmp_path / "gb200/latency_rmsnorm_probe_off/dp4-ag1-rs1-example"
    node = _mock_node(run, 0, range(4), probe=False)
    output = tmp_path / "control.zip"
    result = _collect(run.parent, output)
    assert result.returncode == 0 and "Incomplete" not in result.stderr, result.stderr
    with ZipFile(output) as archive:
        assert archive.namelist() == [str(node.relative_to(tmp_path) / "trace.nsys-rep")]
    output = tmp_path / "control-full.zip"
    result = _collect(run.parent, output, "--full")
    assert result.returncode == 0, result.stderr
    with ZipFile(output) as archive:
        assert not json.loads(archive.read("manifest.json"))["incomplete"]
        assert not any(p.endswith(".bin") for p in archive.namelist())


def test_simplify_round_trip(modules, tmp_path):
    _, ana = modules
    node = tmp_path / "gb200/latency_rmsnorm_hidden_probe_on/dp4-ag1-rs1-example/node0"
    node.mkdir(parents=True)
    trace = node / "test.sqlite"
    with closing(sqlite3.connect(trace)) as db, db:
        _fixture(node, db, ana.base._COMM, variant="rmsnorm_hidden")
    # Use the synthetic SQLite as the payload stand-in for Nsys export on the receiving machine.
    (node / "test.nsys-rep").write_bytes(trace.read_bytes())
    ana.analyse(trace)
    expected = (node / "latency-summary.csv").read_bytes()
    (node / "latency-summary.csv").unlink()
    output = tmp_path / "download.zip"
    result = _collect(node, output, "--full")
    assert result.returncode == 0, result.stderr
    with ZipFile(output) as archive:
        assert not json.loads(archive.read("manifest.json"))["incomplete"]
        archive.extractall(tmp_path / "received")
    restored = tmp_path / "received" / node.relative_to(tmp_path)
    assert not (restored / "test.sqlite").exists()
    (restored / "test.nsys-rep").rename(restored / "test.sqlite")
    ana.analyse(restored / "test.sqlite")
    assert (restored / "latency-summary.csv").read_bytes() == expected
