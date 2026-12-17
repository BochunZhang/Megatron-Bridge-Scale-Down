# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate the six DiT profiler launches on a synthetic Hopper inventory."""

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
    monkeypatch.delenv("NCCL_SYM_CTAS", raising=False)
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
    assert "FSDP3_MULTIMEM_TRACE_DIR=" in opt_in.stderr
