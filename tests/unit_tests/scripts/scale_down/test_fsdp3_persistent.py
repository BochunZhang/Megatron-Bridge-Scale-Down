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
    "flags", [(), ("--persistent",), ("--launch-comm-first",), ("--persistent", "--launch-comm-first")]
)
def test_persistent_flags(tmp_path, monkeypatch, script, gpu, build, n_fsdp, flags):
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
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path))
    run = subprocess.run(
        ["bash", str(SCRIPTS / script), *flags, "--dry-run"], cwd=ROOT, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    commands = [shlex.split(line) for line in run.stderr.splitlines() if line.startswith("command:")]
    if script.startswith("02"):
        ddp = commands.pop(0)
        assert "ddp.use_megatron_fsdp=false" in ddp
        assert all("ddp.fsdp3_" not in arg and "persistent-multimem-ag-rs" not in arg for arg in ddp)
    assert len(commands) == n_fsdp
    for command in commands:
        assert "ddp.data_parallel_sharding_strategy=optim_grads_params" in command
        assert "ddp.nccl_ub=true" in command
        fused = "--persistent" in flags
        assert ("ddp.fsdp3_persistent_kernel_rs_ag=true" in command) == fused
        assert ("ddp.fsdp3_launch_comm_first=true" in command) == ("--launch-comm-first" in flags)
        assert ("ddp.fsdp3_all_gather_after_previous_layer_gradient_accumulation=true" in command) != fused
        libraries = [a for a in command if a.startswith("LD_PRELOAD=")]
        assert len(libraries) == int(fused)
        trace_paths = [arg for arg in command if arg.startswith("FSDP3_MULTIMEM_TRACE_DIR=")]
        assert len(trace_paths) == int(fused)
        if fused:
            assert trace_paths[0].endswith("/node0/multimem")
        if fused:
            assert f"/nccl-2.32.3-persistent-multimem-ag-rs/{build}/lib/libnccl.so.2" in libraries[0]
