# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate DiT profiling with synthetic Hopper and GB200 inventories."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]
BASELINE = ROOT / "examples/scale-down/01-analyse/04-fsdp3-comm/08-qwen-image-2.1/01_baseline.sh"


@pytest.mark.parametrize("dp", [4, 8])
def test_matrix(tmp_path, monkeypatch, dp):
    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/bash\nfor n in {0..7}; do echo "$n, GPU-abcd-$n, NVIDIA H800"; done\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,6,5,4,3,2,1,0")
    for name in ("NCCL_SYM_CTAS", "CUDA_DEVICE_MAX_CONNECTIONS", "CUDA_DEVICE_MAX_COPY_CONNECTIONS"):
        monkeypatch.delenv(name, raising=False)
    process = subprocess.run(
        ["bash", str(BASELINE), "--gpu", str(dp), "--layer", "8", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    commands = [shlex.split(line)[1:] for line in process.stderr.splitlines() if line.startswith("command:")]
    assert len(commands) == 3
    for size, cmd in zip([512, 768, 1024], commands, strict=True):
        pos = cmd.index(str(ROOT / "scripts/training/run_qwen_image_21.py"))
        assert cmd[pos + 1 : pos + 4] == [str(size), "8", "1"]
        assert {
            "--gpu-metrics-frequency=20000",
            "--cuda-graph-trace=node",
            "CUDA_DEVICE_MAX_CONNECTIONS=32",
            "CUDA_DEVICE_MAX_COPY_CONNECTIONS=32",
            f"MCORE_FSDP_PERSISTENT_CTAS={16 // dp}",
            f"NVTE_BWD_LAYERNORM_SM_MARGIN={16 // dp}",
            "model.cuda_graph_impl=full_iteration",
            "model.gradient_accumulation_fusion=true",
            "ddp.megatron_fsdp_cuda_graph_mode=true",
            "model.cuda_graph_warmup_steps=3",
            "rerun_state_machine.check_for_nan_in_loss=false",
            "--gpu-metrics-devices=cuda-visible",
            f"--nproc_per_node={dp}",
            f"train.global_batch_size={4 * dp}",
            f"model.seq_length={256 + (size // 16) ** 2}",
            "model.num_layers=8",
            "ddp.data_parallel_sharding_strategy=optim_grads_params",
            "ddp.fsdp3_persistent_kernel_rs_ag=true",
            "ddp.fsdp3_ag_rs_overlap=false",
            "ddp.megatron_fsdp_grad_comm_dtype={_target_:megatron.bridge.utils.activation_map.str_to_dtype,name:bf16}",
            "dist.create_all_gather_group=false",
            "dist.create_reduce_scatter_group=false",
            "profiling.profile_step_start=7",
            "profiling.profile_step_end=8",
        } <= set(cmd)
        assert any(arg.endswith("/nvlink.config") for arg in cmd)


def test_invalid_layer():
    run = subprocess.run(["bash", str(BASELINE), "--layer", "0", "--dry-run"], capture_output=True, text=True)
    assert run.returncode == 2 and "--layer" in run.stderr


def test_raw_report_only(tmp_path, monkeypatch):
    for name, body in {
        "ip": "echo '1: lo inet 127.0.0.1'",
        "nvidia-smi": 'for n in {0..3}; do echo "$n, GPU-abcd-$n, NVIDIA GB200"; done',
        "nsys": """
if [[ $1 == --version ]]; then echo 'NVIDIA Nsight Systems version 2026.6.1'; exit 0; fi
[[ $1 == profile && -z ${FSDP3_MULTIMEM_TRACE_DIR:-} ]] || exit 1
for arg in "$@"; do
    if [[ $arg == --output=* ]]; then echo report > "${arg#--output=}.nsys-rep"; fi
done
""",
    }.items():
        binary = tmp_path / name
        binary.write_text("#!/bin/bash\n" + body + "\n")
        binary.chmod(0o755)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("NSYS_BIN", str(tmp_path / "nsys"))
    monkeypatch.setenv("FSDP3_PERSISTENT_NCCL_LIB", str(tmp_path / "libnccl.so.2"))
    (tmp_path / "libnccl.so.2").touch()
    monkeypatch.setenv("FSDP3_MULTIMEM_TRACE_DIR", str(tmp_path / "inherited"))
    out = tmp_path / "results"
    args = ["bash", str(BASELINE), "--resolution", "512", "--output-dir", str(out)]
    subprocess.run(args, check=True)
    reports = list(out.rglob("*.nsys-rep"))
    assert len(reports) == 1
    node = reports[0].parent
    assert "status=0" in (node / "run_info.txt").read_text()
    assert not any(out.rglob("*.sqlite")) and not any(out.rglob("*.csv"))
    assert not (node / "multimem").exists()
    command = (node / "command.txt").read_text()
    assert "--export=none" in command and "--stats=false" in command
    assert "FSDP3_MULTIMEM_TRACE_DIR=" not in command
    opt_in = subprocess.run([*args, "--dry-run", "--postprocess"], check=True, capture_output=True, text=True)
    assert "FSDP3_MULTIMEM_TRACE_DIR=" not in opt_in.stderr
    assert "nsys_postprocess=true" in opt_in.stderr
    eager = subprocess.run(
        [*args, "--dry-run", "--postprocess", "--cuda-graph", "off"], check=True, capture_output=True, text=True
    )
    assert "FSDP3_MULTIMEM_TRACE_DIR=" in eager.stderr
    assert "model.cuda_graph_impl=none" in eager.stderr and "--cuda-graph-trace" not in eager.stderr
    assert "model.gradient_accumulation_fusion=false" in eager.stderr
    unfused = subprocess.run(
        [*args, "--dry-run", "--gradient-accumulation-fusion", "off"], check=True, capture_output=True, text=True
    )
    assert "model.cuda_graph_impl=full_iteration" in unfused.stderr
    assert "model.gradient_accumulation_fusion=false" in unfused.stderr
    assert "model.gradient_accumulation_fusion=true" not in unfused.stderr


@pytest.mark.parametrize(
    "model,dp,ctas",
    [
        ("H800", 3, 4),
        ("H100", 4, 4),
        ("H200", 8, 2),
        ("GB200", 4, 6),
        ("GB200", 6, 4),
        ("GB200", 8, 4),
        ("GB200", 16, 2),
        ("GB200", 32, 1),
        ("GB200", 72, 1),
    ],
)
def test_max_visible_and_ctas(tmp_path, monkeypatch, model, dp, ctas):
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f'#!/bin/bash\nfor n in {{0..{dp - 1}}}; do echo "$n, GPU-abcd-$n, NVIDIA {model}"; done\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    for name in ("NCCL_SYM_CTAS", "CUDA_VISIBLE_DEVICES", "NVTE_BWD_LAYERNORM_SM_MARGIN"):
        monkeypatch.delenv(name, raising=False)
    args = ["bash", str(BASELINE), "--resolution", "512", "--dry-run"]
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    cmd = shlex.split(next(line for line in result.stderr.splitlines() if line.startswith("command:")))
    assert {
        f"--nproc_per_node={dp}",
        f"MCORE_FSDP_PERSISTENT_CTAS={ctas}",
        f"train.global_batch_size={4 * dp}",
    } <= set(cmd)
    assert f"dp={dp}" in result.stderr.split()
    assert any(arg.startswith("NVTE_BWD_LAYERNORM_SM_MARGIN=") for arg in cmd) == model.startswith("H")
    if dp == 4:
        monkeypatch.setenv("NCCL_SYM_CTAS", "1")
        monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "12")
        custom = subprocess.run(args, check=True, capture_output=True, text=True)
        assert "MCORE_FSDP_PERSISTENT_CTAS=1" in custom.stderr and "CUDA_DEVICE_MAX_CONNECTIONS=12" in custom.stderr


@pytest.mark.parametrize("visible,requested", [(2, None), (4, "8")])
def test_requires_available_multimem_group(tmp_path, monkeypatch, visible, requested):
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f'#!/bin/bash\nfor n in {{0..{visible - 1}}}; do echo "$n, GPU-abcd-$n, NVIDIA H800"; done\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cmd = ["bash", str(BASELINE), "--dry-run"]
    if requested:
        cmd += ["--gpu", requested]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 2
    assert ("at least 3" if requested is None else "no greater than 4") in result.stderr


@pytest.mark.parametrize("dp", [4, 8])
@pytest.mark.parametrize("script", ["02_overlap_ag_rs.sh", "03_overlap_ag_rs_pause.sh"])
def test_hopper_overlap(tmp_path, monkeypatch, dp, script):
    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/bash\nfor n in {0..7}; do echo "$n, GPU-abcd-$n, NVIDIA H800"; done\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NCCL_SYM_CTAS", raising=False)
    monkeypatch.setenv("NCCL_SYM_RS_LDMC_PAUSE_CYCLES", "123")
    result = subprocess.run(
        ["bash", str(BASELINE.with_name(script)), "--gpu", str(dp), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    commands = [shlex.split(line) for line in result.stderr.splitlines() if line.startswith("command:")]
    pauses = range(0, 8193, 1024) if script.startswith("03") else [0]
    expected = [(pause, size) for pause in pauses for size in (512, 768, 1024)]
    outputs = set()
    for cmd, (pause, size) in zip(commands, expected, strict=True):
        assert {
            f"MCORE_FSDP_PERSISTENT_CTAS={16 // dp}",
            f"NVTE_BWD_LAYERNORM_SM_MARGIN={32 // dp}",
            f"NCCL_SYM_AG_STMC_PAUSE_CYCLES={pause}",
            "NCCL_SYM_RS_LDMC_PAUSE_CYCLES=0",
            "model.cuda_graph_impl=full_iteration",
            "model.gradient_accumulation_fusion=true",
            "ddp.fsdp3_ag_rs_overlap=true",
        } <= set(cmd)
        assert "ddp.fsdp3_ag_rs_overlap=false" not in cmd
        output = next(arg for arg in cmd if arg.startswith("--output="))
        assert f"/{size}x{size}/" in output
        outputs.add(output)
    assert len(outputs) == len(expected)
