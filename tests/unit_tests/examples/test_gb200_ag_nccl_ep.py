# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shlex
import subprocess
from pathlib import Path

import pytest


EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
LAUNCHER = EXAMPLES / "scale-down/01-analyse/04-fsdp3-comm/06-qos/03-ag-nccl-ep.sh"
BENCHMARK = EXAMPLES / "gb200/nvls-collective-gemm-background/benchmark_ag_nccl_ep.py"


@pytest.mark.unit
@pytest.mark.parametrize("profile", ["none", "nsys"])
def test_ag_nccl_ep_launcher_selects_stmc_on_four_gpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7,8")
    monkeypatch.setenv("NCCL_LIB", "")
    monkeypatch.setenv("NSYS_BIN", "/opt/nsight/bin/nsys")
    output = tmp_path / "ag-ep"
    result = subprocess.run(
        ["bash", str(LAUNCHER), "--profile", profile, "--size-mib", "512", "--output-dir", str(output), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    args = shlex.split(result.stdout)
    assert not output.exists()
    assert args[:3] == ["env", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=4,5,6,7"]
    assert "NCCL_SYM_KERNEL=allgather:AllGather_STMC" in args
    assert "NCCL_SYM_TMA_ENABLE=0" in args
    assert "--nproc-per-node=4" in args
    assert str(BENCHMARK) in args
    assert args[args.index("--size-mib") + 1] == "512"
    assert ("--profile" in args) == (profile == "nsys")
    assert ("--gpu-metrics-devices=cuda-visible" in args) == (profile == "nsys")
