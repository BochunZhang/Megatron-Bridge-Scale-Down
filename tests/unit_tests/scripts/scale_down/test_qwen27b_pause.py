# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GB200 pause sweep scheduling and report-only packaging."""

import os
import re
import subprocess
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit
CASES = (
    Path(__file__).resolve().parents[4]
    / "examples/scale-down/03-motivation/02-fsdp3-influence-on-training/02-qwen-27b"
)


def _run(root: Path, gpu: int, *args: str, entry: str = "run_gb200_pause.sh") -> str:
    for name, body in {
        "ip": "echo 1: lo inet 127.0.0.1/8",
        "nvidia-smi": 'for i in 0 1 2 3; do echo "$i, GPU-$i, GB200"; done',
        "nsys": """
if [[ $1 == --version ]]; then echo 'NVIDIA Nsight Systems version 2026.6.1'; exit; fi
[[ $1 == profile && " $* " == *" --export=none --stats=false "* ]] || exit 42
for arg in "$@"; do
    if [[ $arg == --output=* ]]; then echo report > "${arg#*=}.nsys-rep"; fi
done
echo training
""",
    }.items():
        script = root / name
        script.write_text("#!/bin/bash\n" + body + "\n")
        script.chmod(0o755)
    env = dict(
        PATH=f"{root}:{os.environ['PATH']}",
        HOME=str(root),
        MASTER_ADDR="localhost",
        NODE_RANK="0",
        RUN_TIME="261220-123456",
        NSYS_BIN=str(root / "nsys"),
        FSDP3_PERSISTENT_NCCL_LIB=str(root / "mock.so"),
    )
    (root / "mock.so").touch()
    command = ["bash", str(CASES / entry), "--gpu", str(gpu), "--nnode", str(gpu // 4), "--results-root", str(root)]
    result = subprocess.run([*command, *args], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout + result.stderr


@pytest.mark.parametrize("gpu,center", [(4, 3072), (8, 3072), (16, 3072), (32, 7168), (64, 16384)])
def test_sweep(tmp_path: Path, gpu: int, center: int) -> None:
    """Cover each historical balance point and use matching periods across cases."""
    output = _run(tmp_path, gpu, "--dry-run")
    rows = re.findall(r"mode=(\d+)-\S+ AG_pause=(\d+) RS_pause=(\d+)", output)
    periods = {int(ag) for _, ag, _ in rows}
    assert len(periods) == 5 and center in periods and 0 not in periods
    assert len(rows) == 15
    assert set(rows) == {
        (mode, str(ag), str(0 if mode == "03" else ag // 2)) for ag in periods for mode in ("03", "04", "05")
    }
    assert f"dp{gpu}-cta1-pause-261220-123456-simplify" in output
    assert output.count("nsys_postprocess=false") == 15
    assert output.count("--export=none --stats=false") == 15


@pytest.mark.parametrize("suffix,expected", [("", 1), ("_pause", 5)])
def test_report_only(tmp_path: Path, suffix: str, expected: int) -> None:
    """Exercise both launchers through report validation and simplify collection."""
    _run(tmp_path, 4, "--case", "5", entry=f"run_gb200{suffix}.sh")
    tag = "-pause" if suffix else ""
    compact = tmp_path / f"dp4-cta1{tag}-261220-123456-simplify"
    assert len(list(compact.glob("05-*/node0/*.nsys-rep"))) == expected
    assert len(list(compact.glob("05-*/node0/nvlink.config"))) == expected
    assert not list(tmp_path.rglob("*.csv"))
    assert not list(tmp_path.rglob("*.sqlite"))
