# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side checks for the standalone single-rank AG and RS pause experiments."""

import csv
import importlib.util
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
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest


pytestmark = pytest.mark.unit
SUITE = Path(__file__).resolve().parents[4] / "examples/scale-down/04-motivation/04-rank0-pause-influence"
with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(SUITE))
    MEASURE = runpy.run_path(str(SUITE / "benchmark.py"))
    ANALYSE = runpy.run_path(str(SUITE / "analyse.py"))
SHAPES = {
    "gemm": (4096, 17408, 5120),
    "gemm_more_wave": (4096, 6144, 5120),
    "gemm_more_wave_with_margin": (4096, 6144, 5120),
    "rmsnorm": (98304, 256, 0),
    "rmsnorm_hidden": (4096, 5120, 0),
}


def _launch(*args, node=0, variant="gemm"):
    return subprocess.run(
        [
            "bash",
            SUITE / f"run_gb200_rank0_pause_influence_on_{variant}.sh",
            "--dry-run",
            "--gpu",
            "32",
            "--nnode",
            "8",
            *args,
        ],
        env=dict(os.environ, NODE_RANK=str(node), MASTER_ADDR="localhost", NVTE_EXT_MARGIN_SM="7"),
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "config",
    [
        SUITE.parents[2] / "gb200/nvls-collective-gemm-background/gb200-hbm-nvlink.config",
        SUITE.parents[2] / "gb200/nvls-collective-gemm-background/hopper-hbm-nvlink.config",
        SUITE / "h800-user-data.config",
    ],
)
def test_nvlink_trace_submetrics(config: Path) -> None:
    import yaml

    profile = yaml.safe_load(config.read_text())["metricSets"][0]
    rows = {row["name"]: row["metrics"] for row in profile["displayRows"]}
    metrics = {item["name"]: item for item in profile["metrics"]}
    for direction in ("TX", "RX"):
        for kind in ("Requests", "Responses"):
            name = f"NVLink {direction} {kind} User Data"
            assert name in rows[f"NVLink {direction} User Data"]
            units = {item["name"]: item for item in metrics[name]["subMetrics"]}
            assert units["Bytes"]["suffix"] == ".sum"
            assert units["GB/s"]["suffix"] == ".sum.per_second"
            assert units["GB/s"]["multiplier"] == 1e-9
            assert units["Throughput %"]["suffix"] == ".avg.pct_of_peak_sustained_elapsed"


@pytest.mark.parametrize("variant", SHAPES)
def test_operator_launchers(variant):
    result = _launch("--ag-cta", "2", "--rs-cta", "4", variant=variant)
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout.splitlines()[-1])
    assert command[command.index("--variant") + 1] == variant
    assert "--ag-pause" in command and "--rs-pause" in command
    assert command[command.index("--base-pause") + 1] == "0"
    assert result.stdout.count("Separate CE AG control: direct multicast, 0 CTA, 1 MiB") == 1
    assert "--export=none" in command and "--stats=false" in command
    assert any(arg.endswith("/gb200-hbm-nvlink.config") for arg in command)
    assert f"/gb200/rank0_pause_influence_on_{variant}/dp32-ag2-rs4-base-pause-0-" in result.stdout
    assert f"gb200-rank0-pause-ag-rs-{variant}-base-pause-0" in result.stdout
    margin = "1" if variant.endswith("_with_margin") else "unset"
    assert f"GEMM margin={margin} RMSNorm margin=4" in result.stdout
    assert "x".join(str(d) for d in SHAPES[variant] if d) in result.stdout


@pytest.mark.parametrize("variant", SHAPES)
def test_h800_single_node(variant, monkeypatch):
    monkeypatch.delenv("NCCL_PREFIX", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    launcher = ["bash", SUITE / f"run_h800_rank0_pause_influence_on_{variant}.sh", "--dry-run"]
    result = subprocess.run(launcher, capture_output=True, text=True, check=True)
    command = shlex.split(result.stdout.splitlines()[-1])
    assert "H800 DP=8" in result.stdout and "monitor clocks only" in result.stdout
    assert "build-sm_90/lib/libnccl.so.2" in result.stdout
    assert "--nproc_per_node=8" in command and "--gpu-metrics-devices=0" in command
    assert any(arg.endswith("/hopper-hbm-nvlink.config") for arg in command)
    assert command[command.index("--platform") + 1] == "h800"
    assert command[command.index("--variant") + 1] == variant
    assert command[command.index("--ag-pause") + 1] == "0,512,1024,1536,3072"
    assert command[command.index("--rs-pause") + 1] == "0,1024,2048,2560,3072"
    assert f"/h800/rank0_pause_influence_on_{variant}/dp8-ag1-rs1-base-pause-0-" in result.stdout
    assert f"h800-rank0-pause-ag-rs-{variant}-base-pause-0" in result.stdout
    assert subprocess.run([*launcher, "--nnode", "2"], capture_output=True).returncode == 2
    assert subprocess.run([*launcher, "--gpu", "16"], capture_output=True).returncode == 2


@pytest.mark.parametrize("variant", SHAPES)
def test_effective_margins(variant, monkeypatch):
    if variant == "gemm_more_wave_with_margin":
        monkeypatch.setenv("NVTE_EXT_MARGIN_SM", "1")
    else:
        monkeypatch.delenv("NVTE_EXT_MARGIN_SM", raising=False)
    monkeypatch.setenv("NVTE_FWD_LAYERNORM_SM_MARGIN", "4")
    monkeypatch.setenv("NVTE_BWD_LAYERNORM_SM_MARGIN", "4")
    monkeypatch.setenv("NVTE_NORM_FWD_USE_CUDNN", "0")
    MEASURE["_check_environment"](variant, 4)
    for name in ("NVTE_FWD_LAYERNORM_SM_MARGIN", "NVTE_BWD_LAYERNORM_SM_MARGIN", "NVTE_EXT_MARGIN_SM"):
        with monkeypatch.context() as change:
            change.setenv(name, "9")
            with pytest.raises(RuntimeError, match=name):
                MEASURE["_check_environment"](variant, 4)


def test_h800_margin_one_matrix(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("NVTE_EXT_MARGIN_SM", "7")
    output = subprocess.check_output(["bash", SUITE / "h800.sbatch", "--dry-run", "profile-margin1"], text=True)
    commands = [shlex.split(line) for line in output.splitlines() if "torch.distributed.run" in line]
    variants = [cmd[cmd.index("--variant") + 1] for cmd in commands]
    assert variants == ["gemm_with_margin", "gemm_more_wave_with_margin", "rmsnorm", "rmsnorm_hidden"]
    assert len({MEASURE["SHAPES"][v] for v in variants}) == 4
    assert MEASURE["SHAPES"]["gemm_with_margin"] == SHAPES["gemm"]
    assert output.count("GEMM margin=1 RMSNorm margin=1") == 2
    assert output.count("RMSNorm margin=1 (forward only)") == 4
    for cmd in commands:
        assert "--gpu-metrics-devices=cuda-visible" in cmd and "--all-rank-metrics" in cmd
        assert "--nproc_per_node=8" in cmd and "--cuda-graph-trace=node" in cmd
        assert "--gpu-metrics-frequency=100000" in cmd
        assert any(arg.endswith("/h800-user-data.config") for arg in cmd)
        for op in ("ag", "rs"):
            assert cmd[cmd.index(f"--{op}-cta") + 1] == "1"
            assert cmd[cmd.index(f"--{op}-pause") + 1] == "0,4096,8192,16384"
    metrics = (SUITE / "h800-user-data.config").read_text()
    assert "nvltx__bytes_packet_request_data_user" in metrics and "protocol" not in metrics.lower()
    for rank in range(8):
        cycles = "0,4096,8192,16384"
        cases = MEASURE["_schedule"](cycles, rank=rank, rs_pauses=cycles)
        assert cases[:2] == [("solo", 0, 0), ("placeholder", 0, 0)]
        assert len(cases) == 11 and cases[-1] == ("ce_ag", 1 << 20, 0)
        assert [local for _, _, local in cases[2:-1]] == ([0, 4096, 8192, 16384] * 2 if rank == 0 else [0] * 8)


@pytest.mark.parametrize("variant", SHAPES)
def test_workload_shapes_margin_and_distinct_operands(variant, monkeypatch):
    torch, tex, gemm = Mock(), Mock(), Mock()
    torch.randn.side_effect = lambda *a, **kw: MagicMock()
    torch.empty.side_effect = lambda *a, **kw: MagicMock()
    torch.rsqrt.return_value = MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformer_engine_torch", tex)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.cpp_extensions.gemm", gemm)
    calls, checks = MEASURE["_workload"](variant, 2, "cuda:0", rmsnorm_margin=4)
    assert len(checks) == len(calls) == 2
    m, n, k = SHAPES[variant]
    assert torch.randn.call_args_list[0].args[0] == (m, k or n)
    assert torch.empty.call_args.args[0] == (m, n)
    for fn in calls:
        fn()
    if k:
        assert torch.randn.call_args.args[0] == (k, n)
        first, second = gemm.general_gemm.call_args_list
        assert first.kwargs["layout"] == "NN" and first.kwargs["grad"] is True
        assert first.kwargs["out"] is not second.kwargs["out"]
        tex.rmsnorm_fwd.assert_not_called()
    else:
        first, second = tex.rmsnorm_fwd.call_args_list
        assert first.args[2] == 1e-6 and first.args[3] is not second.args[3]
        assert first.args[-2:] == (4, True)
        assert torch.zeros.call_args.args == (n,)
        gemm.general_gemm.assert_not_called()


def test_global_rank_zero_and_other_nodes():
    for node in (0, 1):
        result = _launch("--op", "ag", node=node)
        assert result.returncode == 0, result.stderr
        command = shlex.split(result.stdout.splitlines()[-1])
        assert ("profile" in command) == (node == 0)
        assert f"--node_rank={node}" in command and "--nproc_per_node=4" in command
        assert str(SUITE / "benchmark.py") in command
        assert "--rs-pause" not in command and "--ce-granularity-bytes" not in command
        cycles = command[command.index("--ag-pause") + 1]
        assert list(map(int, cycles.split(","))) == [*range(0, 4097, 512), 5120, 6144, 7168, 7680]
        cases = MEASURE["_schedule"](cycles, rank=node * 4)
        assert cases[:2] == [("solo", 0, 0), ("placeholder", 0, 0)]
        assert len(cases) == 16 and cases[-1] == ("ce_ag", 1 << 20, 0)
        assert all(m == "ag" and actual == (0 if node else p) for m, p, actual in cases[2:-1])
    assert "rank 0 cycles=0,3072,3584" in _launch("--pause", "3072,3584").stdout


def test_pause_only_one_global_rank_across_nodes():
    for node in (0, 1, 7):
        result = _launch("--pause-rank", "5", "--ag-pause", "512,1024", "--rs-pause", "2048", node=node)
        assert result.returncode == 0, result.stderr
        command = shlex.split(result.stdout.splitlines()[-1])
        assert command[command.index("--pause-rank") + 1] == "5"
        assert command[command.index("--base-pause") + 1] == "0"
        assert "global rank 5 (node 1, local rank 1)" in result.stdout
        assert "All ranks except global rank 5 cycles=0" in result.stdout
        assert "-base-pause-0-pause-rank-5-" in result.stdout
        assert ("profile" in command) == (node == 0)
    for rank in range(32):
        cases = MEASURE["_schedule"]("512,1024", rank=rank, rs_pauses="2048", pause_rank=5)
        assert [local for _, _, local in cases] == ([0, 0, 0, 512, 1024, 0, 2048, 0] if rank == 5 else [0] * 8)
    for invalid in ("-1", "32", "1,2", "00", "abc"):
        assert _launch("--pause-rank", invalid).returncode == 2


def test_h800_sbatch_forwards_pause_rank():
    cmd = ["bash", SUITE / "h800.sbatch", "--dry-run", "profile-margin1", "--pause-rank", "7", "--base-pause", "0"]
    output = subprocess.check_output(cmd, text=True)
    assert output.count("--pause-rank 7") == 4
    assert output.count("rank 7 cycles=0,4096,8192,16384") == 8
    assert output.count("All ranks except global rank 7 cycles=0") == 4


@pytest.mark.parametrize("op", ["ag", "rs", "both"])
def test_sync_only_has_no_sweep_or_ce(op):
    result = _launch("--pause-rank", "5", "--sync-only", "--op", op)
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout.splitlines()[-1])
    assert "--sync-only" in command and "-pause-rank-5-sync-only-" in result.stdout
    assert "No CE AG control" in result.stdout
    directions = ["ag", "rs"] if op == "both" else [op]
    for mode in directions:
        assert command[command.index(f"--{mode}-pause") + 1] == "0"
    for rank in (0, 1, 5, 31):
        cases = MEASURE["_schedule"](
            None if op == "rs" else "0", rank=rank, rs_pauses=None if op == "ag" else "0", pause_rank=5, sync_only=True
        )
        assert cases == [(mode, 0, 0) for mode in ("solo", "placeholder", *directions)]
    assert _launch("--sync-only", "--op", op, "--pause", "0,512").returncode == 2
    assert _launch("--sync-only", "--op", op, "--base-pause", "512").returncode == 2
    with pytest.raises(ValueError, match="zero pause"):
        MEASURE["_schedule"]("0,512", rank=1, sync_only=True)


def test_h800_sync_only_matrix():
    command = ["bash", SUITE / "h800.sbatch", "--dry-run", "profile-margin1", "--pause-rank", "3", "--sync-only"]
    result = subprocess.check_output(command, text=True)
    assert result.count("Sync-only: global rank 3") == 4
    assert result.count("--sync-only") == 4 and "4096,8192" not in result


@pytest.mark.parametrize(("mode", "count"), [("ag", 1048576), ("rs", 524288)])
def test_sync_only_preserves_barrier_task_and_zeros_only_target_length(mode, count):
    # Distinct nonzero bytes make accidental changes outside nElts visible.
    data = bytearray(range(112))
    struct.pack_into("<Q", data, 24, count)
    struct.pack_into("<I", data, 80, int(mode == "rs"))
    struct.pack_into("<II", data, 96, 0, 0)
    for rank in range(4):
        plan = MEASURE["_sync_plan"](bytes(data), mode=mode, shard_bytes=1 << 20, skip_payload=rank == 2)
        assert plan[:24] == data[:24] and plan[32:] == data[32:]
        assert struct.unpack_from("<Q", plan, 24)[0] == (0 if rank == 2 else count)
    with pytest.raises(RuntimeError, match="work length"):
        MEASURE["_sync_plan"](bytes(data), mode=mode, shard_bytes=2 << 20, skip_payload=True)
    data[96] = 1
    with pytest.raises(RuntimeError, match="cycles"):
        MEASURE["_sync_plan"](bytes(data), mode=mode, shard_bytes=1 << 20, skip_payload=True)
    expected = [MEASURE["_expected_output"](mode, index=i, world=4, sync_rank=2) for i in range(4)]
    assert expected == ([1, 2, -1, 4] if mode == "ag" else [6, 10, -1, 10])


@pytest.mark.parametrize("mode", ["rs", "both"])
def test_rank0_rs_schedule_and_library(mode):
    result = _launch("--op", mode)
    assert result.returncode == 0, result.stderr
    assert f"{MEASURE['NCCL_DIR']}/build/lib/libnccl.so.2, rs_pause_position=after-stg" in result.stdout
    assert "-qwen03" not in result.stdout
    command = shlex.split(result.stdout.splitlines()[-1])
    rs = command[command.index("--rs-pause") + 1]
    assert list(map(int, rs.split(","))) == [*range(0, 2049, 256), 3072, 3584, 4096, 4608]
    assert ("--ag-pause" in command) == (mode == "both")
    ag = "0,512" if mode == "both" else None
    for rank in (0, 1, 4, 31):
        cases = MEASURE["_schedule"](ag, rank=rank, rs_pauses="512")
        assert cases[-3:-1] == [("rs", 0, 0), ("rs", 512, 0 if rank else 512)]
        assert cases[-1] == ("ce_ag", 1 << 20, 0)
        assert len(cases) == (7 if ag else 5)
    assert _launch("--op", mode, "--rs-pause", "256,256").returncode == 2


@pytest.mark.parametrize("bad", ["0,0", "-1", "0,", "4294967296", "03"])
def test_invalid_pause(bad):
    assert _launch("--ag-pause", bad).returncode == 2
    assert _launch("--base-pause", bad).returncode == 2


@pytest.mark.parametrize("base", [0, 1024, 4096])
def test_nsys_pause_name_matches_launch_metadata_and_zip(tmp_path, base):
    result = _launch("--op", "ag", "--base-pause", str(base))
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout.splitlines()[-1])
    stem = Path(next(arg.removeprefix("--output=") for arg in command if arg.startswith("--output=")))
    cfg = dict(platform="gb200", experiment="rank0-ag-gemm", base_pause=base, pause_rank=0, sync_only=False)
    cfg["nsys_report"] = MEASURE["report_name"](cfg)
    assert cfg["nsys_report"] == stem.name + ".nsys-rep" == f"gb200-rank0-pause-ag-gemm-base-pause-{base}.nsys-rep"
    assert ANALYSE["experiment_identity"](cfg) == ("gemm", ("ag",))
    with pytest.raises(ValueError, match="Nsys report name"):
        ANALYSE["experiment_identity"](cfg | {"base_pause": base + 1})
    node = tmp_path / stem.parent.parent.name / "node0"
    node.mkdir(parents=True)
    (node / "run.json").write_text(json.dumps(cfg))
    (node / cfg["nsys_report"]).write_bytes(b"report")
    archive = tmp_path / "capture.zip"
    subprocess.run([sys.executable, SUITE / "simplify.py", node, "-o", archive], check=True)
    with ZipFile(archive) as z:
        (report,) = json.loads(z.read("manifest.json"))["reports"]
        assert Path(report).name == cfg["nsys_report"]


def test_nsys_group_shows_effective_cycles_and_distinguishes_requests():
    group = MEASURE["_nvtx_group"]
    cfg = dict(base_pause=1024, pause_rank=0, sync_only=False)
    assert group(cfg, "ag", 512) == "rank0-pause-1024 / base-pause-1024 / ag / requested-512"
    assert group(cfg, "ag", 0) != group(cfg, "ag", 512)
    assert group(cfg, "rs", 4096) == "rank0-pause-4096 / base-pause-1024 / rs / requested-4096"
    assert group(cfg, "ce_ag", 1 << 20) == "ce_ag-1048576-bytes"
    cfg.update(pause_rank=2, base_pause=0, sync_only=True)
    assert group(cfg, "ag", 0) == "rank2-sync-only / base-pause-0 / ag"


def test_base_pause_applies_to_sm_only_and_keeps_requests():
    for rank in (0, 1, 4, 31):
        cases = MEASURE["_schedule"]("512,1024,2048", rank=rank, rs_pauses="0,3072", base_pause=1024)
        assert cases == [
            ("solo", 0, 0),
            ("placeholder", 0, 0),
            ("ag", 0, 1024),
            ("ag", 512, 1024),
            ("ag", 1024, 1024),
            ("ag", 2048, 1024 if rank else 2048),
            ("rs", 0, 1024),
            ("rs", 3072, 1024 if rank else 3072),
            ("ce_ag", 1048576, 0),
        ]
    for bad in (-1, 1 << 32):
        with pytest.raises(ValueError, match="base pause"):
            MEASURE["_schedule"]("0", rank=1, base_pause=bad)
    result = _launch("--base-pause", "1024", "--pause", "512,1024,2048", node=1)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("rank 0 cycles=1024,1024,1024,2048") == 2
    assert "Global ranks 1..31 cycles=1024" in result.stdout
    assert "--base-pause 1024" in result.stdout
    assert "/dp32-ag1-rs1-base-pause-1024-" in result.stdout
    assert _launch("--size-mib", "31").returncode == 2
    assert _launch("--size-mib", "32", "--base-pause", "4294967295").returncode == 0
    matrix = subprocess.check_output(
        ["bash", SUITE / "h800.sbatch", "--dry-run", "profile-margin1", "--base-pause", "2048"], text=True
    )
    assert matrix.count("--base-pause 2048") == 4
    paths = [line for line in matrix.splitlines() if line.startswith("Results: ")]
    assert len(paths) == 4 and all("/dp8-ag1-rs1-base-pause-2048-" in path for path in paths)


def test_ce_control_uses_one_mib_for_initialization_and_overlap(monkeypatch):
    monkeypatch.syspath_prepend(str(SUITE.parent / "02-comm-influence-on-kernels"))
    import ce_graph

    events = []
    torch, edges, task, lib, compute, background = (Mock() for _ in range(6))
    torch.cuda.graph.return_value = nullcontext()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "ce_multicast", SimpleNamespace(_check_nccl=Mock()))
    monkeypatch.setattr(ce_graph, "load_ce_ready", lambda: edges)
    lib.ncclMultimemCeAllGather.side_effect = lambda *args: events.append(("copy", args[2], args[3])) or 0
    task.send.nbytes = 3 << 20
    edges.wait_ready.side_effect = lambda *args: events.append(("ready", args[-1]))
    compute.wait_stream.side_effect = lambda stream: events.append("complete")
    size = MEASURE["CE_GRANULARITY_BYTES"]
    helper = ce_graph._init_ce(lib, 1, task, background, granularity=size)
    background.synchronize.assert_called_once()
    graph, plan = ce_graph._capture_ce(
        calls=[lambda: events.append("compute")],
        lib=lib,
        comm=1,
        task=task,
        compute=compute,
        background=background,
        edges=helper,
        granularity=size,
    )
    assert plan is None and graph == torch.cuda.CUDAGraph.return_value
    assert events == [("copy", 3 << 20, 1 << 20)] * 3 + [("ready", 1 << 20), "compute", "complete"]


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


def _fixture(folder, *, include_rs=False, variant=None, pause_rank=0):
    cases = [["solo", 0], ["placeholder", 0], ["ag", 0], ["ag", 3072]]
    cfg = dict(
        experiment="rank0-ag-gemm",
        shape=list(SHAPES[variant or "gemm"]),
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
            dict(
                rank=i,
                uuid=f"uuid{i}",
                sm_mhz_before=1800,
                sm_mhz_after=1800,
                ag_cycles=[0, 3072 if i == pause_rank else 0],
            )
            for i in range(4)
        ],
    )
    if pause_rank:
        cfg["pause_rank"] = pause_rank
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
            row["rs_cycles"] = row["ag_cycles"].copy()
    if variant:
        assert include_rs
        margin = variant.endswith("_with_margin")
        cfg.update(
            variant=variant,
            experiment=f"rank0-ag-rs-{variant}",
            gemm_margin="1" if margin else None,
            gemm_sm_target=151 if margin else None,
            rmsnorm_fwd_margin=2,
            rmsnorm_bwd_margin=2,
            rmsnorm_bwd_executed=False,
        )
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
    if variant and variant.startswith("rmsnorm"):
        db.execute("UPDATE StringIds SET value='rmsnorm_fwd_general_kernel' WHERE id=2")
    pid = 42 << 24
    for corr, (mode, pause) in enumerate(cases, 1):
        t = 1_000_000 * corr
        prefix = "rank0_comm" if include_rs else "rank0_ag"
        label = f"{prefix}/0/" + (f"{variant}/" if variant else "") + f"{mode}/{pause}/0"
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


def _add_peer(db, *, rank, device, metric):
    db.execute(
        "INSERT INTO NVTX_EVENTS SELECT start,end,globalTid+?,replace(text,'comm/0/',?),textId "
        "FROM NVTX_EVENTS WHERE globalTid >> 24=42",
        (rank << 24, f"comm/{rank}/"),
    )
    db.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME SELECT start,globalTid+?,correlationId,nameId "
        "FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid >> 24=42",
        (rank << 24,),
    )
    db.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL SELECT start,end,globalPid+?, ?,graphId,graphNodeId,"
        "correlationId,demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,clusterX,clusterY,clusterZ,"
        "dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=2",
        (rank << 24, device),
    )
    db.execute(
        "INSERT INTO TARGET_INFO_GPU_METRICS SELECT ?,metricId,metricName FROM TARGET_INFO_GPU_METRICS "
        "WHERE typeId=259",
        (metric,),
    )
    db.execute(
        "INSERT INTO GPU_METRICS SELECT timestamp,?,metricId,value FROM GPU_METRICS WHERE typeId=259",
        (metric,),
    )


def _control_fixture(folder, monkeypatch, *, base, pause_rank=0):
    path = _fixture(folder, include_rs=True, variant="rmsnorm", pause_rank=pause_rank)
    config = folder / "run.json"
    cfg = json.loads(config.read_text())
    cfg.update(
        base_pause=base,
        pause_rank=pause_rank,
        full_bytes=6 << 20,
        local_world=4,
        ce_granularity_bytes=1 << 20,
        ce_backend="direct",
        ce_mc_self_import=1,
        all_rank_metrics=True,
    )
    cfg["cases"].append(["ce_ag", 1 << 20])
    for row in cfg["ranks"]:
        for name in ("ag_cycles", "rs_cycles"):
            row[name] = [max(p, base) for p in row[name]]
    config.write_text(json.dumps(cfg))
    tracks = []
    with sqlite3.connect(path) as db:
        db.executescript("""
            INSERT INTO NVTX_EVENTS SELECT start+6000000,end+6000000,globalTid,
                replace(text,'solo/0','ce_ag/1048576'),NULL FROM NVTX_EVENTS WHERE text LIKE '%/solo/%';
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME SELECT start+6000000,globalTid,7,nameId
                FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=1;
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL SELECT start+6000000,end+6000000,globalPid,deviceId,7,graphNodeId,
                7,demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,clusterX,clusterY,clusterZ,dynamicSharedMemory
                FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId=1;
            INSERT INTO GPU_METRICS SELECT timestamp+6000000,typeId,metricId,value
                FROM GPU_METRICS WHERE timestamp<2000000;
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,globalPid,deviceId,graphId,graphNodeId,
                correlationId,bytes,copyKind,srcDeviceId,streamId);
            INSERT INTO TARGET_INFO_GPU VALUES ('uuid2',1,0),('uuid3',3,2);
        """)
        for rank, device, metric in [(0, 2, 259), (1, 0, 257), (2, 1, 256), (3, 3, 258)]:
            if rank:
                _add_peer(db, rank=rank, device=device, metric=metric)
            copies = [
                (6999800, 6999900, 4),
                (6999990, 7120000, 1 << 20),
                (7120010, 7240000, 1 << 19),
                (7240010, 7240020, 4),
            ]
            items = []
            for node, (start, end, size) in enumerate(copies, 3):
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,7,?,7,?,8,?,5)",
                    (start, end, (42 + rank) << 24, device, node, size, device),
                )
                items.append(
                    dict(
                        Start=start,
                        Duration=end - start,
                        Text="Memcpy DtoD",
                        Tooltip=f"memcpy {size} bytes<br>Channel type: Async Memcpy<br>",
                    )
                )
            tracks.append(
                dict(
                    Path=f"/Processes/{42 + rank}/CudaDevices/{device}/Contexts/1/Streams/5/Memory/Memcpy/",
                    Rows=[dict(ViewDataElements=items)],
                )
            )
    path.with_suffix(".nsys-rep").write_text(json.dumps({"GenericHierarchyRows": tracks}))
    tool = folder / "DumpTimeline"
    tool.write_text('#!/bin/bash\ncat "$2"\n')
    tool.chmod(0o755)
    monkeypatch.setenv("DUMP_TIMELINE", str(tool))
    return path


@pytest.mark.parametrize("base", [0, 1024, 4096])
def test_control_trace_and_requested_vs_effective_cycles(tmp_path, monkeypatch, base):
    trace = _control_fixture(tmp_path, monkeypatch, base=base)
    ANALYSE["_analyse"](trace, tmp_path)
    with (tmp_path / "rank0-summary.csv").open() as stream:
        solo, idle, ag_base, ag, rs_base, rs, ce = csv.DictReader(stream)
    for row in (solo, idle, ce):
        assert row["other_pause"] == row["rank0_pause"] == "0" and not row["requested_pause"]
    assert (ce["mode"], ce["ce_granularity_bytes"], ce["ce_chunks"], ce["kept"]) == ("ce_ag", "1048576", "2", "2")
    assert not ce["ag_us"] and not ce["rs_us"] and not ce["vs_sm_base_pct"]
    for ref, test in [(ag_base, ag), (rs_base, rs)]:
        assert ref["requested_pause"] == "0" and ref["rank0_pause"] == str(base)
        assert test["requested_pause"] == "3072" and test["rank0_pause"] == str(max(3072, base))
        assert ref["other_pause"] == test["other_pause"] == str(base)
        assert ref["total"] == test["total"] == "2"
        assert float(test["vs_sm_base_pct"]) == pytest.approx(
            100 * (float(test["kernel_us"]) / float(ref["kernel_us"]) - 1)
        )
        assert bool(test[f"vs_{test['mode']}0_pct"]) == (base == 0)
    with (tmp_path / "all-rank-replays.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 28
    for row in rows:
        assert row["local_pause"] == row["rank0_pause" if row["rank"] == "0" else "other_pause"]
    out = tmp_path / "ag"
    subprocess.run([sys.executable, SUITE / "ag_analysis.py", trace, "-o", out], check=True)
    with (out / "ag-sweep.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["requested_pause"] for r in rows] == ["0", "3072"]
    assert [r["rank0_pause"] for r in rows] == [str(base), str(max(3072, base))]


def test_nonzero_target_plan_validation_and_metrics(tmp_path, monkeypatch):
    trace = _control_fixture(tmp_path, monkeypatch, base=0, pause_rank=2)
    ANALYSE["_analyse"](trace, tmp_path)
    with (tmp_path / "all-rank-replays.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 28
    for row in rows:
        assert row["pause_rank"] == "2"
        assert row["other_pause"] == row["rank0_pause"] == "0"
        assert row["target_pause"] == (row["requested_pause"] or "0")
        assert row["local_pause"] == (row["target_pause"] if row["rank"] == "2" else "0")
    cfg = json.loads((tmp_path / "run.json").read_text())
    for invalid in (-1, 4, True, "2"):
        with pytest.raises(ValueError, match="pause rank"):
            ANALYSE["_validate"](cfg | {"pause_rank": invalid})
    cfg["ranks"][0]["ag_cycles"][1] = 3072
    with pytest.raises(ValueError, match="AG pauses on rank 0"):
        ANALYSE["_validate"](cfg)


def test_control_rejects_bad_plan_and_ce_evidence(tmp_path, monkeypatch):
    trace = _control_fixture(tmp_path, monkeypatch, base=1024)
    cfg = json.loads((tmp_path / "run.json").read_text())
    for bad in ({"ce_granularity_bytes": 0}, {"ce_mc_self_import": 0}, {"cases": cfg["cases"][:-1]}):
        with pytest.raises(ValueError):
            ANALYSE["_validate"](cfg | bad)
    for rank in (0, 2):
        cfg["ranks"][rank]["rs_cycles"][0] = 0
        with pytest.raises(ValueError, match=f"RS pauses on rank {rank}"):
            ANALYSE["_validate"](cfg)
        cfg["ranks"][rank]["rs_cycles"][0] = 1024
    report = trace.with_suffix(".nsys-rep")
    original = report.read_text()
    report.write_text(original.replace("Async Memcpy", "Compute"))
    with pytest.raises(ValueError, match="requires Async Memcpy"):
        ANALYSE["_analyse"](trace, tmp_path)
    report.write_text(original)
    with sqlite3.connect(trace) as db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=512 WHERE graphNodeId=4 AND deviceId=1")
    with pytest.raises(ValueError, match="1048576 bytes"):
        ANALYSE["_analyse"](trace, tmp_path)


@pytest.mark.parametrize("pause_rank", [0, 3])
def test_direct_rank_metrics_and_volume_check(tmp_path, pause_rank):
    trace = _fixture(tmp_path, include_rs=True, variant="gemm_more_wave_with_margin", pause_rank=pause_rank)
    cfg = json.loads((tmp_path / "run.json").read_text())
    cfg.update(
        platform="h800",
        variant="gemm_with_margin",
        experiment="rank0-ag-rs-gemm_with_margin",
        shape=SHAPES["gemm"],
        sm_count=132,
        clock_policy="observed",
        nccl_dir="build-sm_90",
        gemm_sm_target=131,
        full_bytes=4 * 29 * 240000,
        all_rank_metrics=True,
    )
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    with sqlite3.connect(trace) as db:
        db.execute("UPDATE NVTX_EVENTS SET text=replace(text,'gemm_more_wave_with_margin','gemm_with_margin')")
        db.execute("UPDATE GPU_METRICS SET value=960000 WHERE metricId=1 AND timestamp<5000000")
        db.execute("UPDATE GPU_METRICS SET value=240000 WHERE metricId=2")
        db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (259,7,'NVLink TX Requests Protocol Data [Bytes]')")
        db.execute("INSERT INTO GPU_METRICS SELECT timestamp,typeId,7,999999 FROM GPU_METRICS WHERE metricId=2")
        db.execute("INSERT INTO TARGET_INFO_GPU VALUES ('uuid2',1,0), ('uuid3',3,2)")
        for rank, device, metric in [(1, 0, 257), (2, 1, 256), (3, 3, 258)]:
            _add_peer(db, rank=rank, device=device, metric=metric)
            # Change the send rate inside kernel 2, compensating earlier so total user bytes stay fixed.
            db.execute(
                "UPDATE GPU_METRICS SET value=value+? WHERE typeId=? AND metricId=2 AND timestamp BETWEEN 4120000 AND 4210000",
                (rank * 10000, metric),
            )
            db.execute(
                "UPDATE GPU_METRICS SET value=value-? WHERE typeId=? AND metricId=2 AND timestamp BETWEEN 4000000 AND 4090000",
                (rank * 10000, metric),
            )
    ANALYSE["_analyse"](trace, tmp_path)
    with (tmp_path / "all-rank-summary.csv").open() as f:
        row = list(csv.DictReader(f))[3]
    assert row["ag_volume_ok"] == "True"
    assert float(row["rank0_tx_requests_gbps"]) == 24
    assert float(row["target_tx_requests_gbps"]) == 24 + pause_rank
    assert float(row["peers_tx_requests_gbps"]) == (25 if pause_rank else 26)
    with sqlite3.connect(trace) as db:
        db.execute("UPDATE GPU_METRICS SET value=value*0.75 WHERE typeId=256 AND metricId=2")
    ANALYSE["_analyse"](trace, tmp_path)
    with (tmp_path / "all-rank-summary.csv").open() as f:
        row = list(csv.DictReader(f))[3]
    assert row["ag_volume_ok"] == "False" and not row["peers_tx_requests_gbps"]
    with sqlite3.connect(trace) as db:
        db.execute("DELETE FROM GPU_METRICS WHERE typeId=256")
    with pytest.raises(ValueError, match="Missing metrics for rank 2"):
        ANALYSE["_analyse"](trace, tmp_path)


def test_gpu0_gemm_speed_excludes_gaps_and_low_traffic(tmp_path):
    ANALYSE["_analyse"](_fixture(tmp_path), tmp_path)
    with (tmp_path / "rank0-summary.csv").open() as f:
        solo, idle, base, paused = csv.DictReader(f)
    assert solo["kernel_us"] == "100.0" and idle["kernel_us"] == "105.0" and base["kernel_us"] == "130.0"
    assert (paused["total"], paused["kept"], paused["kernel_us"]) == ("2", "1", "110.0")
    assert float(paused["vs_solo_pct"]) == pytest.approx(10)
    assert float(paused["vs_ag0_pct"]) == pytest.approx(100 * (110 / 130 - 1))
    assert float(paused["tflops"]) == pytest.approx(2 * math.prod(SHAPES["gemm"]) / 110e6)
    assert (paused["rx_requests_gbps"], paused["tx_requests_gbps"]) == ("720.0", "12.0")
    assert (paused["dram_read_gbps"], paused["dram_write_gbps"]) == ("400.0", "800.0")


@pytest.mark.parametrize("variant", SHAPES)
def test_operator_metadata_and_rates(tmp_path, variant):
    trace = _fixture(tmp_path, include_rs=True, variant=variant)
    ANALYSE["_analyse"](trace, tmp_path)
    with (tmp_path / "rank0-summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and {row["variant"] for row in rows} == {variant}
    m, n, k = SHAPES[variant]
    if k:
        assert float(rows[0]["tflops"]) == pytest.approx(2 * m * n * k / 100e6)
    else:
        assert rows[0]["tflops"] == ""
        assert float(rows[0]["logical_gbps"]) == pytest.approx((2 * (2 * m * n + n) + 4 * m) / 100000)
    cfg = json.loads((tmp_path / "run.json").read_text())
    for bad in ({"shape": [1, 2, 3]}, {"gemm_margin": "7"}, {"rmsnorm_bwd_margin": 3}):
        with pytest.raises(ValueError):
            ANALYSE["_validate"](cfg | bad)
    with sqlite3.connect(trace) as db:
        db.execute("UPDATE NVTX_EVENTS SET text=replace(text,?,?)", (f"/{variant}/", "/other/"))
    with pytest.raises(ValueError, match="NVTX variant"):
        ANALYSE["_analyse"](trace, tmp_path)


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


def test_h800_clocks_and_sm_checks(tmp_path):
    _fixture(tmp_path, include_rs=True, variant="gemm_more_wave_with_margin")
    cfg = json.loads((tmp_path / "run.json").read_text())
    cfg["ranks"][0].update(sm_mhz_before=1980, sm_mhz_after=1830)
    with pytest.raises(ValueError, match="SM clock"):
        ANALYSE["_validate"](cfg)
    cfg.update(platform="h800", sm_count=132, clock_policy="observed", nccl_dir="build-sm_90", gemm_sm_target=131)
    ANALYSE["_validate"](cfg)
    for bad in ({"sm_count": 152}, {"gemm_sm_target": 151}, {"nccl_dir": "build"}, {"clock_policy": "locked_1800"}):
        with pytest.raises(ValueError):
            ANALYSE["_validate"](cfg | bad)
    cfg["ranks"][1]["sm_mhz_before"] = 0
    with pytest.raises(ValueError, match="SM clock"):
        ANALYSE["_validate"](cfg)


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


@pytest.mark.parametrize(
    "scenario",
    [
        "success",
        "sync_only",
        "mismatch",
        "base_mismatch",
        "rank_mismatch",
        "sync_mismatch",
        "failure",
        "wrong_build",
        "margin",
        "norm",
    ],
)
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
        "examples/gb200/nvls-collective-gemm-background/gb200-hbm-nvlink.config",
        "examples/gb200/hbm-conflict/ce_multicast.py",
        *(
            f"examples/scale-down/04-motivation/02-comm-influence-on-kernels/{name}"
            for name in ("ce_graph.py", "ce_ready.cc", "ce_trace.py")
        ),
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
            if [[ $* == *analyse.py* || $* == *sqlite* ]]; then exit 47; fi
            if [[ $* == *torch.distributed.run* ]]; then
                [[ $FSDP3_PERSISTENT_NCCL_LIB == "$EXPECTED_LIB" && $* == *--rs-pause* ]] || exit 42
                [[ $NVTE_FWD_LAYERNORM_SM_MARGIN == 4 && $NVTE_BWD_LAYERNORM_SM_MARGIN == 4 ]] || exit 43
                [[ $NVTE_NORM_FWD_USE_CUDNN == 0 && $* == *"--variant $EXPECTED_VARIANT "* ]] || exit 44
                [[ $NCCL_CE_MC_SELF_IMPORT == 1 && $NCCL_ENQUEUE_REARCH_ENABLE == 0 ]] || exit 49
                if [[ $SCENARIO == sync_only ]]; then
                    [[ $* == *--sync-only* && $* == *"--pause-rank 5 "* ]] || exit 50
                else
                    echo "CE multicast rank 0 self-imported FABRIC handle" > "${!#}/nccl-test.log"
                fi
                if [[ $SCENARIO == margin ]]; then
                    [[ $NVTE_EXT_MARGIN_SM == 1 ]] || exit 45
                else
                    [[ -z $NVTE_EXT_MARGIN_SM ]] || exit 46
                fi
                touch "$RESULTS_ROOT/launched-$NODE_RANK"
                [[ $SCENARIO == failure && $NODE_RANK == 1 ]] && exit 37
                echo evidence > "${!#}/run.json"
            else
                echo GPU-0,GPU-1,GPU-2,GPU-3
            fi""",
        "nsys": """
            if [[ $1 == --version ]]; then echo version; exit; fi
            [[ $1 == profile && $* == *--export=none* && $* == *--stats=false* ]] || exit 48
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
    variant = {"norm": "rmsnorm_hidden", "margin": "gemm_more_wave_with_margin"}.get(scenario, "gemm")

    def launch(rank):
        if scenario in ("sync_only", "sync_mismatch"):
            settings = ["--pause-rank", "5", "--pause", "0"]
            if scenario == "sync_only" or rank:
                settings.append("--sync-only")
        else:
            settings = [
                "--rs-pause",
                "0" if scenario == "mismatch" and rank else "0,512",
                "--base-pause",
                "512" if scenario == "base_mismatch" and rank else "256",
                "--pause-rank",
                "4" if scenario == "rank_mismatch" and rank else "0",
            ]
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
            EXPECTED_VARIANT=variant,
            NVTE_EXT_MARGIN_SM="8",
            MEGATRON_LM_DIR=str(tmp_path),
            NSYS_BIN=str(tmp_path / "nsys"),
            CUDA_VISIBLE_DEVICES="0,1,2,3",
        )
        return subprocess.run(
            [
                "bash",
                suite / f"run_gb200_rank0_pause_influence_on_{variant}.sh",
                "--gpu",
                "8",
                "--nnode",
                "2",
                *(["--report-only"] if scenario == "margin" and rank == 1 else []),
                "--ag-cta",
                "2",
                "--rs-cta",
                "4",
                *settings,
            ],
            env=env,
            text=True,
            capture_output=True,
            timeout=20,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        processes = list(pool.map(launch, range(2)))
    success = scenario in {"success", "margin", "norm", "sync_only"}
    assert all((p.returncode == 0) == success for p in processes), processes
    assert len(list(results.glob("launched-*"))) == (2 if success or scenario == "failure" else 0)
    assert len(list(results.glob("reset-*"))) == (0 if scenario == "wrong_build" else 2)
    if success:
        (report,) = results.rglob("*.nsys-rep")
        tag = "0-pause-rank-5-sync-only" if scenario == "sync_only" else "256"
        assert report.parent.parent.name == f"dp8-ag2-rs4-base-pause-{tag}-20261226-120000"
        assert report.name == f"gb200-rank0-pause-ag-rs-{variant}-base-pause-{tag}.nsys-rep"
        assert report.parent.name == "node0" and (report.parent / "run.json").is_file()
        assert not list(results.rglob("*.sqlite")) and not list(results.rglob("rank0-*.csv"))
    if scenario == "failure":
        assert processes[1].returncode == 37
    if scenario.endswith("_mismatch"):
        assert all("schedule mismatch" in p.stdout for p in processes)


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


def test_simplify_selects_and_preserves_base_pause(tmp_path):
    for base in (1024, 0):
        node = tmp_path / f"dp32-ag1-rs1-base-pause-{base}-20261226-120000" / "node0"
        node.mkdir(parents=True)
        (node / "run.json").write_text(json.dumps(dict(experiment="rank0-ag-rs-gemm", base_pause=base)))
        (node / "gb200-rank0-ag-rs-gemm.nsys-rep").write_bytes(b"report")
        os.utime(node.parent, (2000 - base, 2000 - base))
    subprocess.run(
        [sys.executable, SUITE / "simplify.py", "--results-root", tmp_path, "--base-pause", "1024"], check=True
    )
    (archive,) = tmp_path.glob("*.zip")
    assert "-base-pause-1024-" in archive.name
    with ZipFile(archive) as z:
        (report,) = json.loads(z.read("manifest.json"))["reports"]
        assert report.startswith("dp32-ag1-rs1-base-pause-1024-20261226-120000/node0/")


def test_simplify_selects_pause_rank_and_defaults_legacy_to_zero(tmp_path):
    for rank, tag in ((0, ""), (2, "-pause-rank-2")):
        node = tmp_path / f"dp4-ag1-base-pause-0{tag}-20261226-120000" / "node0"
        node.mkdir(parents=True)
        cfg = {"experiment": "rank0-ag-gemm"}
        if rank:
            cfg["pause_rank"] = rank
        (node / "run.json").write_text(json.dumps(cfg))
        (node / "gb200-rank0-ag-gemm.nsys-rep").write_bytes(b"report")
    for rank in (0, 2):
        cmd = [sys.executable, SUITE / "simplify.py", "--results-root", tmp_path, "--pause-rank", str(rank)]
        subprocess.run(cmd, check=True)
    for pattern, rank in (("*-base-pause-0-[0-9]*.zip", 0), ("*-pause-rank-2-*.zip", 2)):
        (archive,) = tmp_path.glob(pattern)
        with ZipFile(archive) as z:
            (report,) = json.loads(z.read("manifest.json"))["reports"]
            assert json.loads(z.read(str(Path(report).parent / "run.json"))).get("pause_rank", 0) == rank


def test_simplify_keeps_sync_only_separate(tmp_path):
    for sync in (False, True):
        tag = "-sync-only" if sync else ""
        node = tmp_path / f"dp4-ag1-base-pause-0-pause-rank-3{tag}-20261226-120000" / "node0"
        node.mkdir(parents=True)
        (node / "run.json").write_text(json.dumps(dict(experiment="rank0-ag-gemm", pause_rank=3, sync_only=sync)))
        (node / "gb200-rank0-ag-gemm.nsys-rep").write_bytes(b"report")
        os.utime(node.parent, (2000 + sync, 2000 + sync))
    for sync in (False, True):
        output = tmp_path / f"{sync}.zip"
        cmd = [sys.executable, SUITE / "simplify.py", "--results-root", tmp_path, "--pause-rank", "3", "-o", output]
        subprocess.run(cmd + (["--sync-only"] if sync else []), check=True)
        with ZipFile(output) as z:
            (report,) = json.loads(z.read("manifest.json"))["reports"]
            assert ("-sync-only-" in report) == sync


def test_simplify_rejects_missing_node0_report(tmp_path):
    node = tmp_path / "node0"
    node.mkdir()
    (node / "run.json").write_text('{"experiment":"rank0-rs-gemm"}')
    archive = tmp_path / "partial.zip"
    result = subprocess.run([sys.executable, SUITE / "simplify.py", node, "-o", archive], capture_output=True)
    assert result.returncode == 2 and not archive.exists()


@pytest.mark.parametrize("platform", ["gb200", "h800"])
def test_pack_and_analyse_five_operators_with_identical_run_names(tmp_path, platform):
    root = tmp_path / "results"
    dp = 8 if platform == "h800" else 32
    for variant in SHAPES:
        run = root / platform / f"rank0_pause_influence_on_{variant}" / f"dp{dp}-ag1-rs2-20261226-120000"
        node = run / "node0"
        node.mkdir(parents=True)
        # A fake exporter copies these SQLite fixtures to the requested output.
        trace = _fixture(node, include_rs=True, variant=variant)
        if platform == "h800":
            meta = node / "run.json"
            cfg = json.loads(meta.read_text())
            cfg.update(platform="h800", sm_count=132, clock_policy="observed", nccl_dir="build-sm_90", world=dp)
            cfg["ranks"].extend(dict(cfg["ranks"][1], rank=i, uuid=f"uuid{i}") for i in range(4, dp))
            if cfg["gemm_margin"]:
                cfg["gemm_sm_target"] = 131
            meta.write_text(json.dumps(cfg))
        trace.rename(node / f"{platform}-rank0-ag-rs-{variant}.nsys-rep")
        (run / "node1").mkdir()
        (run / "node1/peer.nsys-rep").write_bytes(b"other")
        (run.parent / "dp4-ag1-rs2-newer").mkdir()
    archive = tmp_path / "suite.zip"
    subprocess.run(
        [
            sys.executable,
            SUITE / "simplify.py",
            "--results-root",
            root,
            "--platform",
            platform,
            "--gpu",
            str(dp),
            "--ag-cta",
            "1",
            "--rs-cta",
            "2",
            "-o",
            archive,
        ],
        check=True,
    )
    with ZipFile(archive) as z:
        assert len(json.loads(z.read("manifest.json"))["reports"]) == 5
        assert all(name == "manifest.json" or "/node0/" in name for name in z.namelist())
    nsys = tmp_path / "fake-nsys"
    nsys.write_text(
        '#!/usr/bin/env bash\nfor arg in "$@"; do if [[ $arg == --output=* ]]; then cp "${!#}" "${arg#--output=}"; exit; fi; done\nexit 1\n'
    )
    nsys.chmod(0o755)
    subprocess.run([sys.executable, SUITE / "analyse.py", archive, "--nsys-bin", nsys], check=True)
    summaries = list(archive.with_suffix("").rglob("rank0-summary.csv"))
    assert len(summaries) == 5
    assert {next(csv.DictReader(p.read_text().splitlines()))["variant"] for p in summaries} == set(SHAPES)
    with pytest.raises(FileExistsError):
        ANALYSE["_reports"](archive)


def _ag_peer_fixture(folder, *, pause_rank=0):
    path = _fixture(folder, include_rs=True, variant="rmsnorm", pause_rank=pause_rank)
    meta = folder / "run.json"
    cfg = json.loads(meta.read_text())
    cfg["full_bytes"] = 4 * 29 * 240000
    meta.write_text(json.dumps(cfg))
    with sqlite3.connect(path) as db:
        # Keep volume constant even when the first counter interval has no RX.
        db.execute("UPDATE GPU_METRICS SET value=960000 WHERE metricId=1 AND timestamp<5000000")
        db.execute("UPDATE GPU_METRICS SET value=240000 WHERE metricId=2")
        db.execute("INSERT INTO TARGET_INFO_GPU VALUES ('uuid3',1,0)")
        _add_peer(db, rank=1, device=0, metric=257)
        _add_peer(db, rank=3, device=1, metric=256)
        db.execute("UPDATE GPU_METRICS SET value=0 WHERE metricId=1 AND typeId=257 AND timestamp=4000000")
        db.execute("UPDATE GPU_METRICS SET value=1920000 WHERE metricId=1 AND typeId=257 AND timestamp=4010000")
        db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=end+10000 WHERE deviceId=0 AND correlationId=4 AND graphNodeId=2"
        )
        db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=end-20000 WHERE deviceId=1 AND correlationId=4 AND graphNodeId=2"
        )
    return path


def test_sync_only_ag_and_rs_evidence(tmp_path):
    path = _ag_peer_fixture(tmp_path)
    meta = tmp_path / "run.json"
    cfg = json.loads(meta.read_text())
    shard = cfg["full_bytes"] // cfg["world"]
    cfg.update(
        sync_only=True, pause_rank=1, base_pause=0, replay_sync="gloo_barrier", local_world=4, all_rank_metrics=True
    )
    cfg["cases"] = [[m, p] for m, p in cfg["cases"] if p == 0]
    for row in cfg["ranks"]:
        count = 0 if row["rank"] == 1 else shard
        row.update(ag_cycles=[0], rs_cycles=[0], plan_nelts=dict(ag=count, rs=count // 2))
    meta.write_text(json.dumps(cfg))
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM NVTX_EVENTS WHERE text LIKE '%/3072/%'")
        db.execute("UPDATE NVTX_EVENTS SET text=replace(text, '/ag/0/', '/ag/sync-only-r1/')")
        db.execute("UPDATE NVTX_EVENTS SET text=replace(text, '/rs/0/', '/rs/sync-only-r1/')")
        db.execute("INSERT INTO TARGET_INFO_GPU VALUES ('uuid2',3,2)")
        _add_peer(db, rank=2, device=3, metric=258)
        db.execute("UPDATE GPU_METRICS SET value=720000 WHERE metricId=1 AND timestamp BETWEEN 3000000 AND 3299999")
        db.execute(
            "UPDATE GPU_METRICS SET value=0 WHERE metricId=2 AND typeId=257 AND timestamp BETWEEN 3000000 AND 3299999"
        )
    ANALYSE["_analyse"](path, tmp_path)
    with (tmp_path / "all-rank-summary.csv").open() as stream:
        _, _, ag, rs = csv.DictReader(stream)
    assert ag["ag_volume_ok"] == "True" and float(ag["target_tx_requests_gbps"]) == 0
    assert float(ag["peers_tx_requests_gbps"]) == 24
    assert ag["sync_only"] == rs["sync_only"] == "True"
    with (tmp_path / "rank0-summary.csv").open() as stream:
        assert all(not row["vs_sm_base_pct"] and not row["requested_pause"] for row in csv.DictReader(stream))
    for rank, count in ((1, shard), (3, 0)):
        cfg["ranks"][rank]["plan_nelts"]["ag"] = count
        with pytest.raises(ValueError, match=f"Plan lengths on rank {rank}"):
            ANALYSE["_validate"](cfg)
        cfg = json.loads(meta.read_text())
    with pytest.raises(ValueError, match="sync-only run"):
        ANALYSE["_validate"](cfg | {"ce_granularity_bytes": 1048576})
    out = tmp_path / "analysis"
    plot = ["--plot"] if importlib.util.find_spec("matplotlib") else []
    subprocess.run([sys.executable, SUITE / "ag_analysis.py", path, "-o", out, *plot], check=True)
    if plot:
        assert (out / "ag-sync-only.svg").is_file()
    assert not (out / "ag-trends.svg").exists()
    with (out / "ag-sweep.csv").open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["sync_only"] == "True" and not row["peers_mean_delta_pct"]
    with sqlite3.connect(path) as db:
        db.execute("UPDATE GPU_METRICS SET value=240000 WHERE metricId=2 AND typeId=257")
    ANALYSE["_analyse"](path, tmp_path)
    with (tmp_path / "all-rank-summary.csv").open() as stream:
        assert list(csv.DictReader(stream))[2]["ag_volume_ok"] == "False"
    with sqlite3.connect(path) as db:
        db.execute("UPDATE NVTX_EVENTS SET text=replace(text, 'sync-only-r1', 'sync-only-r2')")
    with pytest.raises(ValueError, match="NVTX sync-only rank"):
        ANALYSE["_analyse"](path, tmp_path)


def test_ag_peers_use_local_windows_and_equal_rank_weights(tmp_path):
    path = _ag_peer_fixture(tmp_path)
    out = tmp_path / "analysis"
    subprocess.run([sys.executable, SUITE / "ag_analysis.py", path, "-o", out], check=True)
    meta = json.loads((out / "ag-report.json").read_text())
    assert meta["ranks"] == [0, 1, 3] and meta["world"] == 4
    assert meta["compare_pause"] == 3072
    with (out / "ag-sweep.csv").open() as stream:
        base, paused = csv.DictReader(stream)
    assert base["rank0_pause"] == "0" and float(base["peers_mean_us"]) == 130
    assert "r2_mean_us" not in paused
    assert float(paused["r0_kept_median_us"]) == 110
    assert float(paused["r1_mean_us"]) == 115 and float(paused["r1_kept_median_us"]) == 120
    assert float(paused["r3_kept_median_us"]) == 100
    assert float(paused["peers_kept_median_us"]) == 110
    assert float(paused["peers_mean_delta_pct"]) == pytest.approx(100 * (107.5 / 130 - 1))
    with (out / "kernels.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24 and all(r["mode"] != "rs" for r in rows)
    assert all(r["local_pause"] == "0" for r in rows if r["rank"] != "0")
    with (out / "q-positions.csv").open() as stream:
        positions = list(csv.DictReader(stream))
    assert len(positions) == 4 and positions[2]["kept"] == "1" and positions[2]["count"] == "2"
    with (out / "replays.csv").open() as stream:
        assert all(r["ag_volume_ok"] == "True" for r in csv.DictReader(stream) if r["mode"] == "ag")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("DELETE FROM GPU_METRICS WHERE typeId=257", "Missing metrics for rank 1"),
        ("DELETE FROM TARGET_INFO_GPU WHERE id=0", "NVTX launches"),
        ("UPDATE GPU_METRICS SET value=0 WHERE typeId=257 AND metricId=1", "No usable kernels"),
    ],
)
def test_ag_peers_reject_invalid_measurements(tmp_path, change, message):
    path = _ag_peer_fixture(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute(change)
    out = tmp_path / "analysis"
    result = subprocess.run(
        [sys.executable, SUITE / "ag_analysis.py", path, "-o", out], text=True, capture_output=True
    )
    assert result.returncode == 2 and message in result.stderr
    assert not (out / "ag-sweep.csv").exists()


@pytest.mark.parametrize("pause_rank", [0, 1, 2])
def test_ag_peer_archive_plot_subset(tmp_path, pause_rank):
    pytest.importorskip("matplotlib")
    path = _ag_peer_fixture(tmp_path, pause_rank=pause_rank)
    archive = tmp_path / "sweep.zip"
    prefix = "dp4/node0/"
    name = prefix + "trace.nsys-rep"
    with ZipFile(archive, "w") as z:
        z.write(path, name)
        z.write(tmp_path / "run.json", prefix + "run.json")
        z.writestr("manifest.json", json.dumps(dict(node=0, reports=[name])))
    exporter = tmp_path / "export"
    exporter.write_text(
        '#!/usr/bin/env bash\nfor arg in "$@"; do if [[ $arg == --output=* ]]; then cp "${!#}" "${arg#--output=}"; exit; fi; done\nexit 1\n'
    )
    exporter.chmod(0o755)
    out = tmp_path / "sweep-ag-analysis"
    subprocess.run([sys.executable, SUITE / "ag_analysis.py", archive, "--plot", "--nsys-bin", exporter], check=True)
    assert not archive.with_suffix("").exists()
    assert not list(out.glob("*.sqlite"))
    with (out / "ag-sweep.csv").open() as stream:
        _, paused = csv.DictReader(stream)
    assert paused["pause_rank"] == str(pause_rank) and paused["target_pause"] == "3072"
    assert paused["rank0_pause"] == ("0" if pause_rank else "3072")
    # Only ranks 0, 1 and 3 were traced. A remote target must not exclude any of them.
    peers = [us for rank, us in ((0, 110), (1, 120), (3, 100)) if rank != pause_rank]
    assert float(paused["peers_kept_median_us"]) == pytest.approx(sum(peers) / len(peers))
    with (out / "q-positions.csv").open() as stream:
        assert all(int(row["count"]) == len(peers) for row in csv.DictReader(stream))
    for name in ("ag-by-rank", "ag-by-rank-mean", "ag-trends", "q-positions"):
        assert (out / f"{name}.png").stat().st_size > 0
        root = ElementTree.parse(out / f"{name}.svg")
        labels = " ".join("".join(node.itertext()) for node in root.findall(".//{*}text"))
        assert "3072" in labels and "4096" not in labels
        assert f"rank {pause_rank}" in labels
