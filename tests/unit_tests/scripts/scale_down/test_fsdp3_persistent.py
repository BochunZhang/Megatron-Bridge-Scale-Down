# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check persistent multimem launchers without a GPU or an installed NCCL build."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / "examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem"


@pytest.mark.parametrize(
    "script,gpu,build,n_fsdp",
    [
        ("01_baseline.sh", "GB200", "build", 2),
        ("01_baseline.sh", "H800", "build-sm_90", 4),
        ("02_tp_with_fsdp3.sh", "H800", "build-sm_90", 2),
    ],
)
@pytest.mark.parametrize(
    "flags",
    [
        (),
        ("--persistent",),
        ("--persistent", "--cuda-graph", "off"),
        ("--launch-comm-first",),
        ("--persistent", "--launch-comm-first"),
    ],
)
def test_persistent_flags(tmp_path, monkeypatch, script, gpu, build, n_fsdp, flags):
    monkeypatch.delenv("CUDA_GRAPH", raising=False)
    inventory = "\n".join(f"{i}, GPU-{i:08d}, NVIDIA {gpu}" for i in range(8))
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/bash\nprintf '%s\\n' {shlex.quote(inventory)}\n")
    smi.chmod(0o755)
    for name in (
        "CUDA_VISIBLE_DEVICES",
        "FSDP3_PERSISTENT_NCCL_LIB",
        "MEGATRON_LM_DIR",
        "NCCL_ALGO",
        "NCCL_SYM_KERNEL",
        "NCCL_SYM_CTAS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("NVTE_BWD_LAYERNORM_SM_MARGIN", "2")
    run = subprocess.run(
        ["bash", str(SCRIPTS / script), *flags, "--dry-run"], cwd=ROOT, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    commands = [shlex.split(line) for line in run.stderr.splitlines() if line.startswith("command:")]
    if script.startswith("02"):
        ddp = commands.pop(0)
        assert "NVTE_BWD_LAYERNORM_SM_MARGIN=2" in ddp
        assert "ddp.use_megatron_fsdp=false" in ddp
        assert "ddp.average_in_collective=false" in ddp
        assert all("ddp.fsdp3_" not in arg and "persistent-multimem-ag-rs" not in arg for arg in ddp)
    assert len(commands) == n_fsdp
    for command in commands:
        assert "ddp.data_parallel_sharding_strategy=optim_grads_params" in command
        assert "ddp.nccl_ub=true" in command
        assert "ddp.average_in_collective=true" in command
        fused = "--persistent" in flags
        if script.startswith("02"):
            assert f"NVTE_BWD_LAYERNORM_SM_MARGIN={4 if fused else 2}" in command
        assert ("ddp.fsdp3_persistent_kernel_rs_ag=true" in command) == fused
        assert ("ddp.fsdp3_launch_comm_first=true" in command) == ("--launch-comm-first" in flags)
        assert ("ddp.fsdp3_all_gather_after_previous_layer_gradient_accumulation=true" in command) != fused
        libraries = [a for a in command if a.startswith("LD_PRELOAD=")]
        assert len(libraries) == int(fused)
        trace_paths = [arg for arg in command if arg.startswith("FSDP3_MULTIMEM_TRACE_DIR=")]
        graph = fused and "--launch-comm-first" not in flags and "off" not in flags
        assert ("model.cuda_graph_impl=full_iteration" in command) == graph
        assert ("ddp.megatron_fsdp_cuda_graph_mode=true" in command) == graph
        assert len(trace_paths) == int(fused and not graph)
        if fused and not graph:
            assert trace_paths[0].endswith("/node0/multimem")
        if fused:
            assert f"/nccl-2.32.3-persistent-multimem-ag-rs/{build}/lib/libnccl.so.2" in libraries[0]


@pytest.mark.unit
def test_bf16_rs_filter_rejects_conflicting_precision():
    run = subprocess.run(
        ["bash", str(SCRIPTS / "01_baseline.sh"), "--bf16-rs-only", "--fp32-rs-only"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2
    assert "--bf16-rs-only and --fp32-rs-only are mutually exclusive" in run.stderr


@pytest.mark.unit
@pytest.mark.parametrize("gpus,tp", [(4, 1), (8, 2), (8, 1)])
@pytest.mark.parametrize("override", [None, 8])
def test_hopper_bf16_rs_matrix(tmp_path, monkeypatch, gpus, tp, override):
    inventory = "\n".join(f"{i}, GPU-{i:08d}, NVIDIA H800" for i in range(gpus))
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/bash\nprintf '%s\\n' {shlex.quote(inventory)}\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path))
    for key in ("CUDA_VISIBLE_DEVICES", "NCCL_SYM_CTAS", "MEGATRON_LM_DIR", "FSDP3_PERSISTENT_NCCL_LIB"):
        monkeypatch.delenv(key, raising=False)
    if override is not None:
        monkeypatch.setenv("NCCL_SYM_CTAS", str(override))
    if tp == 1:
        runs = [["01_baseline.sh", "--bf16-rs-only"]]
    else:
        runs = [["02_tp_with_fsdp3.sh", "--fsdp3-tp-overlap-only", *opts] for opts in (["--bf16"], [])]
    commands = []
    for script, *args in runs:
        run = subprocess.run(
            ["bash", str(SCRIPTS / script), *args, "--persistent", "--launch-comm-first", "--dry-run"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0, run.stderr
        commands.extend(shlex.split(line) for line in run.stderr.splitlines() if line.startswith("command:"))
    assert len(commands) == 2
    for command, fp8 in zip(commands, (False, True), strict=True):
        assert f"--nproc_per_node={gpus}" in command
        assert f"model.tensor_model_parallel_size={tp}" in command
        assert f"train.global_batch_size={4 * (gpus // tp)}" in command
        assert ("comm_overlap.tp_comm_overlap=true" in command) == (tp == 2)
        assert ("mixed_precision.fp8_dot_product_attention=true" in command) == fp8
        assert "ddp.data_parallel_sharding_strategy=optim_grads_params" in command
        assert "ddp.average_in_collective=true" in command
        assert "ddp.fsdp3_persistent_kernel_rs_ag=true" in command
        assert "ddp.fsdp3_launch_comm_first=true" in command
        expected = override or (4 if gpus // tp == 4 else 2)
        assert f"NVTE_BWD_LAYERNORM_SM_MARGIN={expected}" in command
        if override is None:
            assert not any(arg.startswith("MCORE_FSDP_PERSISTENT_CTAS=") for arg in command)
        else:
            assert f"MCORE_FSDP_PERSISTENT_CTAS={override}" in command
        assert next(arg for arg in command if arg.startswith("ddp.megatron_fsdp_grad_comm_dtype=")).endswith(
            "name:bf16}"
        )


@pytest.mark.parametrize(
    "tp,gpus,ctas,qos",
    [(1, 4, 4, False), (1, 8, 2, False), (2, 8, 4, False), (2, 8, 4, True), (2, 8, 1, True)],
)
@pytest.mark.parametrize("warp", [True, False])
def test_dual_hopper_qos_cli(tmp_path, monkeypatch, tp, gpus, ctas, qos, warp):
    monkeypatch.delenv("CUDA_GRAPH", raising=False)
    inventory = "\n".join(f"{i}, GPU-{i:08d}, NVIDIA H800" for i in range(gpus))
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/bash\nprintf '%s\\n' {shlex.quote(inventory)}\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("NCCL_SYM_CTAS", str(ctas))
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path))
    case = ["01_baseline.sh", "--bf16-rs-only"] if tp == 1 else ["02_tp_with_fsdp3.sh"]
    cmd = [
        "bash",
        str(SCRIPTS / case[0]),
        *case[1:],
        "--dry-run",
        *(["--fsdp3-warp-specialization", "8", "8"] if warp else ["--fsdp3-ag-rs-overlap"]),
        "--fsdp3-ag-pause-cycles",
        "128",
        "--fsdp3-rs-pause-cycles",
        "256",
        "--nvlink-only",
    ]
    if qos:
        cmd.append("--fsdp3-enable-qos-tensor-parallel-awareness")
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    commands = [shlex.split(line) for line in run.stderr.splitlines() if line.startswith("command:")]
    assert len(commands) == (1 if tp == 2 else 2)
    for args in commands:
        assert "ddp.fsdp3_persistent_kernel_rs_ag=true" in args
        assert "ddp.fsdp3_ag_rs_overlap=true" in args
        assert "model.cuda_graph_impl=full_iteration" in args
        assert ("ddp.fsdp3_enable_qos_tensor_parallel_awareness=true" in args) == qos
        assert ("comm_overlap.tp_comm_overlap=true" in args) == (tp == 2)
        assert f"MCORE_FSDP_PERSISTENT_CTAS={ctas}" in args
        assert not any(arg.startswith(("NCCL_SYM_CTAS=", "NCCL_SYM_KERNEL=", "NCCL_ALGO=")) for arg in args)
        assert "fsdp_edge_collectives=nccl" in run.stderr
        assert f"NVTE_BWD_LAYERNORM_SM_MARGIN={ctas if warp else 2 * ctas}" in args
        if warp:
            assert "ddp.fsdp3_ag_warps=8" in args and "ddp.fsdp3_rs_warps=8" in args
        assert "NCCL_SYM_AG_STMC_PAUSE_CYCLES=128" in args
        assert "NCCL_SYM_RS_LDMC_PAUSE_CYCLES=256" in args
        assert "--gpu-metrics-frequency=20000" in args
        assert f"--gpu-metrics-set=file:{SCRIPTS}/nvlink.config" in args
        assert "dist.create_all_gather_group=false" in args
        assert all(len(part) <= 255 for arg in args if arg.startswith("--output=") for part in arg.split("/"))


def test_edge_collectives_keep_nccl_defaults(tmp_path, monkeypatch):
    """Check the environment reaching the actual worker, including inherited settings."""
    env_probe = tmp_path / "uv"
    env_probe.write_text(
        """#!/bin/bash
set -eu
if [[ " $* " == *" torch.distributed.run "* ]]; then
    while [[ $1 != env ]]; do shift; done
    exec "$@"
fi
[[ $MCORE_FSDP_PERSISTENT_CTAS == 2 ]]
keys=(NCCL_SYM_CTAS NCCL_ALGO NCCL_SYM_KERNEL NCCL_SYM_CE_THRESHOLD NCCL_SYM_AG_STMC_CHANNELS NCCL_SYM_RS_LDMC_CHANNELS)
for key in "${keys[@]}"; do
    [[ -z ${!key+x} ]] || exit 5
done
echo 'verified stock boundary environment'
"""
    )
    env_probe.chmod(0o755)
    (tmp_path / "ip").write_text("#!/bin/bash\necho '1: lo inet 127.0.0.1/8'\n")
    (tmp_path / "ip").chmod(0o755)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.delenv("NCCL_ALGO", raising=False)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("FSDP3_PERSISTENT_NCCL_LIB", str(tmp_path / "libnccl.so.2"))
    (tmp_path / "libnccl.so.2").touch()
    monkeypatch.setenv("NCCL_SYM_CTAS", "2")
    monkeypatch.setenv("NCCL_SYM_KERNEL", "AllGather:AllGather_STMC")
    monkeypatch.setenv("NCCL_SYM_AG_STMC_CHANNELS", "1")
    monkeypatch.setenv("NCCL_SYM_RS_LDMC_CHANNELS", "1")
    monkeypatch.setenv("NCCL_SYM_CE_THRESHOLD", "1000")
    run = subprocess.run(
        [
            "bash",
            str(SCRIPTS.parent / "run_pretrain_fsdp3.sh"),
            "--model",
            "27b",
            "--seq-length",
            "4096",
            "--fsdp",
            "3",
            "--symmetric",
            "--multimem",
            "--persistent",
            "--cuda-graph",
            "on",
            "--launch-comm-first",
            "--fsdp3-strong-sync",
            "--profile",
            "none",
            "--results-root",
            str(tmp_path),
            "--keep-gpu-clocks",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert "verified stock boundary environment" in run.stdout + run.stderr


def test_nvlink_metrics_alias_matches_profile_filename():
    config = SCRIPTS / "nvlink.config"
    aliases = [
        line.split(":", 1)[1].strip()
        for line in config.read_text().splitlines()
        if line.strip().startswith("- alias:")
    ]
    assert aliases == [config.stem]


def test_nvlink_interval_totals_and_missing_counter(tmp_path):
    import csv
    import runpy
    import sqlite3

    module = runpy.run_path(str(SCRIPTS / "nvlink_intervals.py"))
    db = sqlite3.connect(":memory:")
    db.executescript(
        "CREATE TABLE GPU_METRICS(typeId,metricId,timestamp,value);"
        "CREATE TABLE TARGET_INFO_GPU_METRICS(typeId,metricId,metricName);"
    )
    for i, (key, direction) in enumerate(module["COLUMNS"].items()):
        db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES(257,?,?)", (i, key))
        for end in [0, 50_000, 100_000, 200_000]:
            if end == 100_000 and not i:
                continue
            db.execute("INSERT INTO GPU_METRICS VALUES(257,?,?,?)", (i, end, 1250000 if direction == "RX" else 625000))
    output = tmp_path / "metrics.csv"
    module["export"](db, output, gpus=1, peak_gb_s=200)
    db.close()
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["status"] for row in rows] == ["ok", "invalid", "gap"]
    assert float(rows[0]["rx_pct"]) == 50 and float(rows[0]["tx_gb_s"]) == 50
    assert rows[1]["rx_pct"] == rows[2]["tx_gb_s"] == ""


@pytest.mark.parametrize("graph,impl", [("off", "none"), ("on", "full_iteration")])
def test_warp_specialization(tmp_path, monkeypatch, graph, impl):
    monkeypatch.setenv("FSDP3_PERSISTENT_NCCL_LIB", str(tmp_path / "libnccl.so.2"))
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("NCCL_SYM_CTAS", "2")
    args = [
        "bash",
        str(SCRIPTS.parent / "run_pretrain_fsdp3.sh"),
        "--model",
        "27b",
        "--seq-length",
        "1024",
        "--fsdp",
        "3",
        "--cuda-graph",
        graph,
        "--dry-run",
        "--fsdp3-warp-specialization",
    ]
    run = subprocess.run([*args, "6", "10"], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    output = run.stdout + run.stderr
    for flag in (
        "ddp.fsdp3_persistent_kernel_rs_ag=true",
        "ddp.fsdp3_ag_rs_overlap=true",
        "ddp.fsdp3_ag_warps=6",
        "ddp.fsdp3_rs_warps=10",
        f"cuda_graph_impl={impl}",
        "warp-ag6-rs10",
    ):
        assert flag in output
    invalid = subprocess.run([*args, "8", "9"], cwd=ROOT, capture_output=True, text=True)
    assert invalid.returncode == 2 and "summing to 8 or 16" in invalid.stderr
