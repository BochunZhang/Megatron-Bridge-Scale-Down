# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shlex
import subprocess
from pathlib import Path

import pytest


GB200 = Path(__file__).resolve().parents[3] / "examples" / "gb200"
QOS = GB200 / "nvls-collective-qos"


@pytest.mark.unit
@pytest.mark.parametrize("profile", ["none", "nsys"])
def test_p2p_qos_dry_run_selects_both_directions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7,8")
    monkeypatch.setenv("NCCL_LIB", "")
    monkeypatch.setenv("NSYS_BIN", "/opt/nsight/bin/nsys")
    output = tmp_path / "p2p"
    result = subprocess.run(
        [
            "bash",
            str(QOS / "run_gb200_p2p.sh"),
            "--profile",
            profile,
            "--output-dir",
            str(output),
            "--green-ag",
            "--green-rs",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    build, push, pull = map(shlex.split, result.stdout.splitlines())
    assert not output.exists()
    assert str(GB200 / "nvls-collective-gemm-background/green_context.cc") in build
    for command, mode, read_enable in ((push, "push", 0), (pull, "pull", 1)):
        assert "CUDA_VISIBLE_DEVICES=4,5,6,7" in command
        assert "--nproc-per-node=4" in command
        assert f"NCCL_P2P_READ_ENABLE={read_enable}" in command
        assert {"NCCL_P2P_USE_CUDA_MEMCPY=0", "NCCL_P2P_LL_THRESHOLD=0"} <= set(command)
        assert "NCCL_SYM_KERNEL=allgather:AllGather_STMC;reducescatter:ReduceScatter_LDMC" in command
        assert str(QOS / "benchmark_p2p.py") in command
        assert command[command.index("--workload") + 1] == mode
        assert command[command.index("--output-dir") + 1] == str(output / mode)
        assert command[command.index("--p2p-size-mib") + 1] == "64"
        green_args = [str(output / "green_context.so"), "--green-ag", "--green-rs"]
        if profile == "nsys":
            green_args.append("--profile")
        assert command[command.index("--green-lib") + 1 :] == green_args
        report_prefix = output / mode / f"p2p-{mode}-ag-rs-1024MiB-64MiB-per-peer-10rounds-green-ag-green-rs"
        report_args = [arg for arg in command if arg.startswith("--output=")]
        assert report_args == ([f"--output={report_prefix}"] if profile == "nsys" else [])
