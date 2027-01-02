# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen 09 worker settings, ABI checks and timing comparisons."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[4]
_BASE = _ROOT / "examples/scale-down/03-motivation/02-fsdp3-influence-on-training"
_END = "05-qwen-27b-end-to-end"
_CASES = (
    "01-serial",
    "02-overlap",
    "warp-8-8",
    "mbarrier-8-8",
    "warp-6-6",
    "mbarrier-6-6",
    "warp-4-4",
    "mbarrier-4-4",
)
_INSTALLER = _ROOT / "install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh"


def _tool(path: Path, body: str) -> None:
    path.write_text("#!/bin/bash\n" + body + "\n")
    path.chmod(0o755)


def _launch(
    root: Path,
    *,
    device: str,
    gpu: int,
    suite: str = _END,
    args: tuple[str, ...] = ("--dry-run",),
    experiment: str = "09",
) -> subprocess.CompletedProcess[str]:
    local = 4 if device == "gb200" else gpu
    _tool(root / "nvidia-smi", f'for ((i=0; i<{local}; ++i)); do echo "$i, GPU-$i, {device.upper()}"; done')
    _tool(root / "ip", "echo 1: lo inet 127.0.0.1/8; echo 2: bond1 inet 10.0.0.1/8")
    env = {
        "PATH": f"{root}:{os.environ['PATH']}",
        "HOME": str(root),
        "RUN_TIME": "261231-193000",
        "MASTER_ADDR": "localhost",
        "NODE_RANK": "0",
        "NCCL_MULTIMEM_MBARRIER": "1",
        "MCORE_FSDP_FWD_AG_PAUSE_CYCLES": "123",
        "MCORE_FSDP_BWD_AG_PAUSE_CYCLES": "456",
    }
    if "--dry-run" not in args:
        env.update(MEGATRON_LM_DIR=str(root), FSDP3_PERSISTENT_NCCL_LIB=str(root / "mock.so"))
    (entry,) = (_BASE / suite).glob(f"run_{device}_{experiment}_*.sh")
    return subprocess.run(
        ["bash", str(entry), "--gpu", str(gpu), "--nnode", str(gpu // local), "--results-root", str(root), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize(
    "device,gpu,suite,depth,widths",
    [
        ("gb200", 8, _END, 48, (4, 2)),
        ("gb200", 16, _END, 64, (2, 4)),
        ("gb200", 16, "03-qwen-27b", 8, (2, 4)),
        ("gb200", 32, _END, 64, (1, 2)),
        ("gb200", 64, _END, 64, (1, 2)),
        ("h800", 4, _END, 6, (4, 2)),
        ("h800", 8, _END, 10, (2,)),
        ("gb200", 4, "03-qwen-27b", 8, (6, 2)),
        ("h800", 8, "03-qwen-27b", 8, (2,)),
    ],
)
def test_mbarrier_workers(
    tmp_path: Path, device: str, gpu: int, suite: str, depth: int, widths: tuple[int, ...]
) -> None:
    run = _launch(tmp_path, device=device, gpu=gpu, suite=suite)
    output = run.stdout + run.stderr
    assert run.returncode == 0, output
    workers = [shlex.split(line) for line in output.splitlines() if line.startswith("command:")]
    assert len(workers) == len(_CASES) * len(widths)
    assert output.count("gpu_clocks=system") == len(workers)
    if suite == _END:
        assert f"{_END}-sync/" in output
    for index, worker in enumerate(workers):
        case = _CASES[index % len(_CASES)]
        ctas = widths[index // len(_CASES)]
        assert any(f"/dp{gpu}-cta{ctas}-09-" in arg for arg in worker)
        assert any(f"/{case}-ag0-rs0/" in arg for arg in worker)
        assert {
            f"model.num_layers={depth}",
            "model.cuda_graph_impl=full_iteration",
            "ddp.fsdp3_launch_comm_first=true",
            "ddp.fsdp3_strong_sync=true",
            "ddp.fsdp3_persistent_kernel_rs_ag=true",
            f"NVTE_FWD_LAYERNORM_SM_MARGIN={ctas}",
            f"NVTE_BWD_LAYERNORM_SM_MARGIN={2 * ctas if case == '02-overlap' else ctas}",
            f"MCORE_FSDP_PERSISTENT_CTAS={ctas}",
            "NCCL_SYM_AG_STMC_PAUSE_CYCLES=0",
            "NCCL_SYM_RS_LDMC_PAUSE_CYCLES=0",
            f"NCCL_MULTIMEM_MBARRIER={int(case.startswith('mbarrier-'))}",
        } <= set(worker)
        assert ("ddp.fsdp3_ag_rs_overlap=true" in worker) == (case != "01-serial")
        for name in ("ag", "rs"):
            prefix = f"ddp.fsdp3_{name}_warps="
            expected = [prefix + case[-1]] if case in _CASES[2:] else []
            assert [arg for arg in worker if arg.startswith(prefix)] == expected
        assert not any(x.startswith(("NCCL_SYM_CTAS=", "MCORE_FSDP_FWD_", "MCORE_FSDP_BWD_")) for x in worker)
        build = "build-sm_90" if device == "h800" else "build"
        assert any(x.endswith(f"-mbarrier/{build}/lib/libnccl.so.2") for x in worker)


@pytest.mark.parametrize(
    "device,gpu,suite,extra,count",
    [
        ("gb200", 16, _END, ("--lock",), 16),
        ("gb200", 16, _END, ("--cta", "4", "--lock"), 8),
        ("gb200", 32, _END, ("--lock",), 16),
        ("h800", 8, "03-qwen-27b", ("--cta", "1", "--lock"), 8),
    ],
)
def test_reverse_preserves_commands(
    tmp_path: Path, device: str, gpu: int, suite: str, extra: tuple[str, ...], count: int
) -> None:
    def commands(*options: str) -> list[str]:
        run = _launch(tmp_path, device=device, gpu=gpu, suite=suite, args=("--dry-run", *extra, *options))
        output = run.stdout + run.stderr
        assert run.returncode == 0, output
        assert output.count("gpu_clocks=1800,1800") == count
        return [line for line in output.splitlines() if line.startswith("command:")]

    forward = commands()
    assert len(forward) == count
    assert commands("--reverse") == forward[::-1]


def test_original_overlap_and_rejections(tmp_path: Path) -> None:
    rejected = _launch(tmp_path, device="gb200", gpu=8, experiment="01", args=("--dry-run", "--reverse"))
    assert rejected.returncode == 2 and "--reverse requires 09" in rejected.stderr
    old = _launch(tmp_path, device="gb200", gpu=8, experiment="01")
    output = old.stdout + old.stderr
    assert old.returncode == 0 and output.count("command:") == 3
    assert "03-overlap-ag-pause-ag28672-rs0" in output and "NCCL_MULTIMEM_MBARRIER=" not in output
    assert "ddp.fsdp3_strong_sync=false" in output
    run = _launch(tmp_path, device="gb200", gpu=8, args=("--dry-run", "--pause", "256"))
    assert run.returncode != 0 and "Invalid --pause" in run.stderr
    core = tmp_path / "megatron/core/distributed/fsdp/src/megatron_fsdp/fsdp3_communication.py"
    core.parent.mkdir(parents=True)
    (tmp_path / "megatron/core/__init__.py").touch()
    _tool(tmp_path / "uv", 'shift 2; exec "$@"')
    core.write_text("MCORE_FSDP_PERSISTENT_CTAS")
    run = _launch(tmp_path, device="h800", gpu=4, args=())
    assert run.returncode != 0 and "launch_standard" in run.stderr
    core.write_text("MCORE_FSDP_PERSISTENT_CTAS launch_standard")
    (tmp_path / "mock.so").touch()
    _tool(
        tmp_path / "nm",
        "echo ncclMultimemStartEx ncclMultimemPlanRecordFirst ncclMultimemStartWarp ncclMultimemPlanRecordWarp",
    )
    run = _launch(tmp_path, device="h800", gpu=4, args=())
    assert run.returncode != 0 and "lacks ncclMultimemWarpMbarrier" in run.stderr
    with (tmp_path / "nm").open("a") as nm:
        nm.write("echo ncclMultimemWarpMbarrier\n")
    run = _launch(tmp_path, device="h800", gpu=4, args=())
    assert run.returncode != 0 and "lacks ncclMultimemSupportsWarpPair" in run.stderr


@pytest.mark.parametrize("variant", ["--fake-comm", "--legacy-launch", "--qwen03"])
def test_mbarrier_installer_rejects_other_patches(variant: str) -> None:
    result = subprocess.run(
        ["bash", str(_INSTALLER), "--patch-only", "--mbarrier", variant], capture_output=True, text=True
    )
    assert result.returncode != 0 and "--mbarrier requires" in result.stderr


@pytest.mark.parametrize("no_sm_margin", [False, True])
def test_mbarrier_summary(tmp_path: Path, no_sm_margin: bool) -> None:
    options = ("--no-sm-margin",) if no_sm_margin else ()
    run = _launch(tmp_path, device="h800", gpu=4, args=("--dry-run", "--cta", "1", *options))
    assert run.returncode == 0
    commands = [s for s in (run.stdout + run.stderr).splitlines() if s.startswith("command:")]
    for index, (case, command) in enumerate(zip(_CASES, commands, strict=True)):
        node = tmp_path / f"{case}-ag0-rs0/node0"
        node.mkdir(parents=True)
        (node / "command.txt").write_text(command)
        (node / "run_info.txt").write_text("status=0\n")
        (node / "launch.json").write_text(
            json.dumps(
                {
                    "fsdp_persistent_ctas": "1",
                    "fsdp3_warp_mbarrier": str(int(case.startswith("mbarrier-"))),
                    "fsdp3_ag_warps": int(case[-1]) if index >= 2 else 0,
                    "fsdp3_rs_warps": int(case[-1]) if index >= 2 else 0,
                    "fsdp3_ag_rs_overlap": index > 0,
                    "fsdp_cpu_offload": [],
                }
            )
        )
        (node / "report.nsys-rep").touch()
        (node / "train.log").write_text(
            "CUDA graph capture done for training!!!\n"
            + "".join(
                f"iteration {i}/ 10 | elapsed time per iteration (ms): {80 if case.startswith('mbarrier-') and i in (5, 6, 10) else 100} | lm loss: 1.1 |\n"
                for i in range(1, 11)
            )
        )
    nsys = tmp_path / "nsys"
    _tool(
        nsys,
        'if [[ $* == *"/mbarrier-"* ]]; then echo Persistent_Multimem_Kernel_warp_mbarrier; else echo Persistent_Multimem_Kernel_warp_specialization; fi',
    )
    cmd = [sys.executable, str(_BASE / "script/summarize_mbarrier.py"), str(tmp_path), *options, "--nsys", str(nsys)]
    if no_sm_margin:
        assert subprocess.run([cmd[0], cmd[1], cmd[2]], capture_output=True).returncode != 0
    output = subprocess.run(cmd, capture_output=True, text=True)
    assert output.returncode == 0, output.stderr
    for w in (8, 6, 4):
        assert f"vs warp-{w}-{w}  throughput +25.00%  time reduction +20.00%" in output.stderr
    _tool(nsys, "echo Persistent_Multimem_Kernel_warp_specialization")
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    (node / "train.log").write_text("CUDA graph capture done for training!!!\n")
    assert subprocess.run(cmd[:-2], capture_output=True).returncode != 0


@pytest.mark.parametrize("cta", [1, 2])
def test_explicit_cta_and_lock(tmp_path: Path, cta: int) -> None:
    run = _launch(tmp_path, device="gb200", gpu=32, args=("--lock", "--dry-run", "--cta", str(cta)))
    output = run.stdout + run.stderr
    assert run.returncode == 0, output
    assert output.count("gpu_clocks=1800,1800") == len(_CASES)
    assert output.count(f"MCORE_FSDP_PERSISTENT_CTAS={cta} ") == len(_CASES)


@pytest.mark.parametrize("status", [0, 1])
def test_lock_visible_gpus_and_reset(tmp_path: Path, status: int) -> None:
    _tool(tmp_path / "uv", "cat >/dev/null; echo GPU-aaa,GPU-bbb")
    _tool(tmp_path / "nvidia-smi", f'echo "$*"; if [[ $* == *--lock-* ]]; then exit {status}; fi')
    run = subprocess.run(
        [
            "bash",
            "-ec",
            'source "$1"; lock_fsdp3_clocks 2; echo training',
            "bash",
            str(_BASE / "script/profile_fsdp3.sh"),
        ],
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    assert run.returncode == status
    assert run.stdout.splitlines() == [
        "-i GPU-aaa,GPU-bbb --lock-gpu-clocks=1800,1800",
        *(["training"] if status == 0 else []),
        "-i GPU-aaa,GPU-bbb --reset-gpu-clocks",
    ]
