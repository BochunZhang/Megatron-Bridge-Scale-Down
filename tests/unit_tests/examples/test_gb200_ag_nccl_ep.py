# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shlex
import subprocess
from pathlib import Path

import pytest


GB200_EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "gb200"
QOS = GB200_EXAMPLES / "nvls-collective-qos"
LAUNCHER = QOS / "03-ag-nccl-ep.sh"
BENCHMARK = QOS / "benchmark_ag_nccl_ep.py"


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


@pytest.mark.unit
@pytest.mark.parametrize("sms", [None, "8"])
def test_ag_nccl_ep_builds_shared_green_context_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sms: str | None
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("CUDA_HOME", "/opt/cuda")
    monkeypatch.setenv("CXX", "c++")
    output = tmp_path / "green"
    command = ["bash", str(LAUNCHER), "--profile", "none", "--output-dir", str(output), "--dry-run", "--green-ag"]
    if sms is not None:
        command.append(sms)
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    build, launch = map(shlex.split, result.stdout.splitlines())
    assert not output.exists()
    lib = str(output / "green_context.so")
    assert build[0] == "c++"
    assert "-I/opt/cuda/include" in build
    assert str(GB200_EXAMPLES / "nvls-collective-gemm-background/green_context.cc") in build
    assert build[-2:] == ["-o", lib]
    assert launch[launch.index("--green-lib") + 1] == lib
    assert launch[launch.index("--green-ag") + 1 :] == ([] if sms is None else [sms])
