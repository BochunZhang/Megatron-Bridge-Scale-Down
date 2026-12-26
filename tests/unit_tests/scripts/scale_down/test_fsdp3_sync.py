# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual sweep loop with local processes replacing GPU launchers."""

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit
PROFILE = (
    Path(__file__).resolve().parents[4]
    / "examples/scale-down/03-motivation/02-fsdp3-influence-on-training/script/profile_fsdp3.sh"
)
LAUNCH = r"""
set -euo pipefail
source "$1"
legacy=true
launch_comm_first=true
strong_sync=true
schedule=(serial 0:0)
if [[ $SCENARIO == mismatch && $NODE_RANK == 1 ]]; then schedule=(0:0 serial); fi
bash() {
    if [[ $1 == */nvidia_gpu_info.sh ]]; then printf 'GB200\t4\n'; return; fi
    if [[ ${!#} == --print-result-dir ]]; then
        if [[ $SCENARIO == setup && $NODE_RANK == 1 ]]; then return 2; fi
        if [[ $NODE_RANK == 0 && $index == 0 ]]; then
            sleep 1
            touch "$RESULTS_ROOT/store-closed"
        fi
        echo "$RESULTS_ROOT/node$NODE_RANK"
        return
    fi
    [[ $MASTER_PORT == 28145 && -f $RESULTS_ROOT/store-closed ]] || return 99
    if [[ " $* " == *" --fsdp3-ag-rs-overlap "* ]]; then
        touch "$RESULTS_ROOT/overlap-$NODE_RANK"
        for ((i=0; i<NNODES; i++)); do [[ -f $RESULTS_ROOT/done-$i ]] || return 98; done
    else
        if [[ $NODE_RANK == 2 ]]; then sleep 1; fi
        touch "$RESULTS_ROOT/done-$NODE_RANK"
        if [[ $SCENARIO == failure && $NODE_RANK == 1 ]]; then return 17; fi
    fi
    return 0
}
profile_fsdp3 GB200 32 1
"""


def _launch(root: Path, scenario: str, rank: int) -> subprocess.CompletedProcess:
    env = dict(
        os.environ,
        NODE_RANK=str(rank),
        NNODES="8",
        MASTER_ADDR="localhost",
        MASTER_PORT="28145",
        GLOO_SOCKET_IFNAME="eth0",
        RESULTS_ROOT=str(root),
        SCENARIO=scenario,
        FSDP3_SYNC_TIMEOUT_SECONDS="2" if scenario == "missing" else "15",
    )
    return subprocess.run(
        ["bash", "-c", LAUNCH, "test", str(PROFILE)], env=env, text=True, capture_output=True, timeout=30
    )


@pytest.mark.parametrize("scenario", ["success", "failure", "setup", "mismatch"])
def test_group_advances_only_on_unanimous_success(tmp_path: Path, scenario: str) -> None:
    """Keep serial and overlap separate even when a worker fails before or during launch."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda rank: _launch(tmp_path, scenario, rank), range(8)))
    assert all((result.returncode == 0) == (scenario == "success") for result in results), results
    assert len(list(tmp_path.glob("done-*"))) == (8 if scenario in {"success", "failure"} else 0)
    assert len(list(tmp_path.glob("overlap-*"))) == (8 if scenario == "success" else 0)
    if scenario == "failure":
        assert all("node1" in result.stderr for result in results)


def test_missing_peer_and_stale_retry(tmp_path: Path) -> None:
    """A partial run cannot release a later invocation."""
    first = _launch(tmp_path, "missing", 0)
    assert first.returncode and "timeout waiting for node1" in first.stderr
    retry = _launch(tmp_path, "missing", 0)
    assert retry.returncode and "Refusing to reuse" in retry.stderr
    assert not list(tmp_path.glob("done-*"))
