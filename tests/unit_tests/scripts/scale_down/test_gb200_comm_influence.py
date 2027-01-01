# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the GB200 motivation launchers and SQLite processing."""

import csv
import ctypes
import importlib.util
import json
import os
import shlex
import shutil
import sqlite3
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock
from zipfile import ZIP_DEFLATED, ZipFile

import pytest


pytestmark = pytest.mark.unit
SUITE = Path(__file__).resolve().parents[4] / "examples/scale-down/04-motivation/02-comm-influence-on-kernels"
FAKE = SUITE.parent / "05-fake-comm-influence-on-kernels"
FAKE_LIBRARY = (
    "NCCL version 2.32.3-persistent-fake-comm+cuda13.0 NCCL_MULTIMEM_PDL NCCL_MULTIMEM_FAKE_RANK "
    "ncclSymkDevKernel_Persistent_Multimem_Plan_Fake_BF16 ncclSymkDevKernel_Persistent_Multimem_Plan_Real_BF16"
)
VARIANTS = ("gemm", "gemm_more_wave", "gemm_more_wave_with_margin", "rmsnorm", "rmsnorm_hidden")
NORMS = [("rmsnorm", 98304, 256), ("rmsnorm_hidden", 4096, 5120)]


def _launch(variant: str, *args: str, rank: str = "0") -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, MASTER_ADDR="localhost", NODE_RANK=rank, NVTE_EXT_MARGIN_SM="8", NNODES="1")
    return subprocess.run(
        ["bash", SUITE / f"run_gb200_comm_influence_on_{variant}.sh", "--dry-run", *args],
        capture_output=True,
        text=True,
        env=env,
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_schedule(variant):
    result = _launch(variant, "--gpu", "8", "--nnode", "2", "--pause", "0,512")
    assert result.returncode == 0, result.stderr
    assert "solo -> placeholder -> AG(0,512) -> RS(0,512) -> CE AG" in result.stdout
    assert result.stdout.count("CE AG(0,16MiB,4MiB,1MiB,256KiB,64KiB)") == 1
    assert "CE direct multicast, 0 CTA, NCCL_CE_MC_SELF_IMPORT=1" in result.stdout
    assert "granularity bytes=0,16777216,4194304,1048576,262144,65536" in result.stdout
    assert "--ag-cta 1 --rs-cta 1" in result.stdout
    assert "--rs-pause-position after-stg" in result.stdout
    assert "NCCL=v5-after-stg" in result.stdout
    assert "1800 MHz" in result.stdout
    assert "groups=2 kernels=10 full=8192" in result.stdout
    assert "--groups 2 --kernels 10" in result.stdout
    assert "--warmup 2" in result.stdout
    assert "Serial compute: 9 external event boundaries per graph" in result.stdout
    assert "GEMM margin=" + ("1 " if variant.endswith("margin") else "unset ") in result.stdout
    assert "--nnodes=2 --nproc_per_node=4" in result.stdout
    assert "--cuda-graph-trace=node" in result.stdout
    assert "--gpu-metrics-devices=" in result.stdout
    assert "--gpu-metrics-set=file:" in result.stdout and "gb200-hbm-nvlink.config" in result.stdout
    assert "--gpu-metrics-frequency=100000" in result.stdout
    assert "--export=none --stats=false" in result.stdout
    assert f"--variant {variant} " in result.stdout
    assert f"comm_influence_on_{variant}/" in result.stdout


@pytest.mark.parametrize("variant", VARIANTS)
def test_asymmetric_ctas(variant):
    result = _launch(variant, "--gpu", "8", "--nnode", "2", "--ag-cta", "2", "--rs-cta", "4")
    assert result.returncode == 0, result.stderr
    assert "--ag-cta 2 --rs-cta 4" in result.stdout
    assert "dp8-ag2-rs4-" in result.stdout
    assert "RMSNorm margin=4" in result.stdout
    if variant == "rmsnorm_hidden":
        assert "Hidden RMSNorm 4096x5120, target=148 SM" in result.stdout
    elif variant == "rmsnorm":
        assert "Q RMSNorm 98304x256, target=148 SM" in result.stdout
    assert "GEMM margin=" + ("1 " if variant.endswith("margin") else "unset ") in result.stdout


def test_replay_override_keeps_metrics_and_report_only() -> None:
    result = _launch("gemm", "--gpu", "4", "--groups", "5", "--metric", "50000")
    assert result.returncode == 0, result.stderr
    cmd = shlex.split(result.stdout.splitlines()[-1])
    assert cmd[cmd.index("--groups") + 1] == "5"
    assert cmd[cmd.index("--metric") + 1] == "50000"
    assert "--gpu-metrics-frequency=50000" in cmd
    assert "--export=none" in cmd and "--stats=false" in cmd


@pytest.mark.parametrize("variant", VARIANTS)
def test_stock_schedule(variant: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NCCL_STOCK_LIB", raising=False)
    result = _launch(variant, "--stock-nccl", "--gpu", "32", "--nnode", "8", "--cta", "4")
    assert result.returncode == 0, result.stderr
    assert "/nccl/nccl-2.32.3/build/lib/libnccl.so.2 NCCL_SYM_CTAS=4" in result.stdout
    assert "solo -> placeholder -> AllGather_STMC -> ReduceScatter_LDMC" in result.stdout
    assert "RMSNorm margin=4 groups=2 kernels=10" in result.stdout
    cmd = shlex.split(result.stdout.splitlines()[-1])
    assert "--stock-nccl" in cmd and "--ce-granularity-bytes" not in cmd
    assert "--gpu-metrics-frequency=100000" in cmd and "--cuda-graph-trace=node" in cmd
    assert "--export=none" in cmd and "--stats=false" in cmd
    assert cmd[cmd.index("--stock-sync") + 1] == "fork-join"
    assert "stock-2.32.3-fork-join-node0" in result.stdout
    for flag in ("--ag-pause", "--rs-pause"):
        assert cmd[cmd.index(flag) + 1] == "0"
    assert cmd[cmd.index("--rs-pause-position") + 1] == "none"


@pytest.mark.parametrize(
    "bad",
    [
        ("--ce-granularity", "0"),
        ("--rs-pause-position", "after-stg"),
        ("--pause", "0,512"),
        ("--ag-pause", "32"),
        ("--rs-pause", "32"),
        ("--rs-cta", "2"),
        ("--stock-sync", "unknown"),
    ],
)
def test_stock_invalid_options(bad: tuple[str, ...]) -> None:
    assert _launch("gemm", "--gpu", "32", *bad, "--stock-nccl").returncode == 2


def test_stock_sync_control() -> None:
    args = ("--gpu", "4", "--stock-sync", "launch-event")
    assert _launch("gemm", *args).returncode == 2
    result = _launch("gemm", *args, "--stock-nccl")
    assert result.returncode == 0, result.stderr
    cmd = shlex.split(result.stdout.splitlines()[-1])
    assert cmd[cmd.index("--stock-sync") + 1] == "launch-event"
    assert "stock-2.32.3-launch-event-node0" in result.stdout


def test_stock_per_call_ctas() -> None:
    result = _launch("rmsnorm", "--gpu", "8", "--ag-cta", "2", "--rs-cta", "4", "--pause", "0", "--stock-nccl")
    assert result.returncode == 0, result.stderr
    assert "NCCL_SYM_CTAS=per-call" in result.stdout and "RMSNorm margin=4" in result.stdout
    assert "--ag-cta 2 --rs-cta 4" in result.stdout


def test_shared_cta_and_override():
    assert "--ag-cta 6 --rs-cta 6" in _launch("gemm", "--gpu", "4", "--cta", "6").stdout
    result = _launch("rmsnorm", "--gpu", "4", "--ag-ctas", "8", "--cta", "2")
    assert "--ag-cta 8 --rs-cta 2" in result.stdout
    assert "RMSNorm margin=8" in result.stdout


@pytest.mark.parametrize("variant", VARIANTS)
def test_dp32_default_pauses(variant):
    result = _launch(variant, "--gpu", "32", "--nnode", "8")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout.splitlines()[-1])
    ag = command[command.index("--ag-pause") + 1]
    rs = command[command.index("--rs-pause") + 1]
    assert list(map(int, ag.split(","))) == [*range(0, 4097, 512), 5120, 6144, 7168, 7680]
    assert list(map(int, rs.split(","))) == [*range(0, 2049, 256), 3072, 3584, 4096, 4608]
    assert command[command.index("--ce-granularity-bytes") + 1] == "0,16777216,4194304,1048576,262144,65536"


def test_per_direction_and_node_scope():
    args = ("--gpu", "32", "--nnode", "8", "--ag-pause", "0,4096", "--rs-pause", "0,2048")
    result = _launch("rmsnorm", *args, rank="1")
    assert "AG(0,4096) -> RS(0,2048)" in result.stdout and "--node_rank=1" in result.stdout
    assert "--cuda-graph-trace" not in result.stdout
    assert "--cuda-graph-trace=node" in _launch("gemm", *args, "--nsys", "all", rank="1").stdout


def test_ce_granularity_independent_of_sm_pauses():
    result = _launch("rmsnorm", "--gpu", "4", "--ce-granularity", "1GiB,3MiB,512KiB,4096", "--pause", "0")
    assert result.returncode == 0, result.stderr
    assert "AG(0) -> RS(0) -> CE AG(1GiB,3MiB,512KiB,4096)" in result.stdout
    assert "--ce-granularity-bytes 1073741824,3145728,524288,4096" in result.stdout.replace("\\", "")
    small = _launch("gemm", "--gpu", "4", "--size-mib", "1")
    assert "CE AG(0,64KiB)" in small.stdout
    whole = _launch("gemm", "--gpu", "32", "--ce-granularity", "0")
    assert "CE AG(0)" in whole.stdout


@pytest.mark.parametrize(
    "args",
    [
        ("--nnode", "3"),
        ("--groups", "0"),
        ("--cta", "3"),
        ("--ag-cta", "0"),
        ("--rs-cta", "16"),
        ("--pause", "0,0"),
        ("--pause", "4294967296"),
        ("--pause", "1024", "--ag-pause", "0"),
        ("--ce-granularity", "256KiB,262144"),
        ("--ce-granularity", "0,"),
        ("--ce-granularity", "0,,1MiB"),
        ("--ce-granularity", "-64"),
        ("--ce-granularity", "0,2GiB"),
        ("--ce-granularity", "64K"),
        ("--size-mib", "65536"),
        ("--metric", "-1"),
    ],
)
def test_invalid_sweep(args):
    assert _launch("gemm", "--gpu", "8", *args).returncode == 2


def _mcore_fixture(root):
    core = root / "megatron/core"
    src = core / "distributed/fsdp/src/megatron_fsdp"
    src.mkdir(parents=True)
    (src / "sm_placeholder.py").write_text("class SMPlaceholder: pass\n")
    (src / "sm_placeholder.cu").write_text("// fixture\n")
    (src / "multimem.py").write_text("MultimemGraphBatch bind_multimem_plan ncclMultimemPlanRecordFirst\n")
    (core / "full_cuda_graph.py").write_text("active_plan_storage = None\n")
    return src


def _startup_env(tmp_path: Path) -> dict[str, str]:
    # Run the real non-dry launch path with local stand-ins for GPU tools and torchrun.
    repo = tmp_path / "bridge"
    relative = SUITE.relative_to(SUITE.parents[3])
    shutil.copytree(SUITE, repo / relative, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(SUITE.parent / "benchmark_sync.sh", (repo / relative).parent)
    common = Path("scripts/scale-down/common")
    (repo / common).mkdir(exist_ok=True, parents=True)
    for name in ("nvidia_gpu_info.sh", "run_timestamp_and_logs.sh", "gloo_socket_ifname.sh", "launch_barrier.sh"):
        shutil.copy2(SUITE.parents[3] / common / name, repo / common / name)
    tools = tmp_path / "bin"
    tools.mkdir(exist_ok=True)
    for name, body in {
        "nvidia-smi": """
            case $* in
                *--query-gpu=index*) for i in 0 1 2 3; do echo "$i, GPU-$i, NVIDIA GB200"; done ;;
                *--query-gpu=uuid,clocks.current.sm*)
                    for i in 3 2 1 0; do
                        if [[ $FAIL_CLOCK == "$NODE_RANK" && $i == 1 ]]; then
                            echo "GPU-1, 1132"
                        else
                            echo "GPU-$i, 1800"
                        fi
                    done ;;
                *"-q -d PERFORMANCE,POWER,TEMPERATURE,CLOCK"*) echo "Clocks Event Reasons: fixture" ;;
                *--reset-gpu-clocks*) echo reset-clocks ;;
                *--lock-gpu-clocks*)
                    touch "$RESULTS_ROOT/lock-$NODE_RANK"
                    if [[ $FAIL_SETUP == "$NODE_RANK" ]]; then exit 24; fi
                    echo lock-clocks ;;
                *) exit 30 ;;
            esac""",
        "ip": "echo '2: bond1 inet 10.0.0.1/8'",
        "git": "echo fixture-commit",
        "sha256sum": "echo fixture-checksums",
        "uv": """
            if [[ $4 == */gb200_clocks.py ]]; then
                exec "$FIXTURE_PYTHON" "$4" "$5"
            elif [[ -n $SYNC_RANK ]]; then
                # Hold the timestamp service open until a peer has finished local setup.
                if [[ $SYNC_RANK == 0 ]]; then
                    for ((i=0; i<100; i++)); do
                        [[ -f $RESULTS_ROOT/lock-1 ]] && break
                        sleep 0.05
                    done
                    [[ -f $RESULTS_ROOT/lock-1 ]] || exit 35
                    touch "$RESULTS_ROOT/store-closed"
                fi
                echo 20261226-120000
            elif [[ $* == *torch.distributed.run* ]]; then
                touch "$RESULTS_ROOT/launched-$NODE_RANK"
                [[ -f $RESULTS_ROOT/store-closed && $* == *--master_port=28145* ]] || exit 36
                if [[ $FAIL_RUN == "$NODE_RANK" ]]; then exit 37; fi
            else
                echo "GPU-0,GPU-1,GPU-2,GPU-3"
            fi""",
        "nvcc": '[[ $1 == --version ]] || touch "${!#}"',
        "c++": 'touch "${!#}"',
        "cuobjdump": "echo assembly",
        "stdbuf": "exec sleep 10",
        "nsys": """
            if [[ $1 == --version ]]; then echo fixture-nsys; exit; fi
            if [[ $1 == profile && -z $FAIL_PROFILE && " $* " == *" --export=none --stats=false "* ]]; then
                if [[ $NNODES != 1 ]]; then
                    (while [[ $1 != uv ]]; do shift || exit 38; done; "$@") || exit $?
                fi
                if [[ " $* " == *" --stock-nccl "* ]]; then
                    [[ $LD_PRELOAD == "$NCCL_STOCK_LIB:other.so" && -z $FSDP3_PERSISTENT_NCCL_LIB ]] || exit 40
                    [[ -z $NCCL_SYM_KERNEL && -z $NCCL_CE_MC_SELF_IMPORT && $NCCL_SYM_CTAS == 1 ]] || exit 41
                    [[ $NCCL_LAUNCH_ORDER_IMPLICIT == 0 && -z $NCCL_CTA_POLICY && -z $NCCL_ALGO ]] || exit 42
                elif [[ $* == *benchmark.py* ]]; then
                    [[ $NCCL_CE_MC_SELF_IMPORT == 1 && $NCCL_ENQUEUE_REARCH_ENABLE == 0 && -z $NCCL_CTA_POLICY ]] || exit 33
                    if [[ " $* " == *" --fake-comm "* ]]; then
                        [[ $NCCL_MULTIMEM_FAKE_COMM == 1 && ${LD_PRELOAD%%:*} == "$FSDP3_PERSISTENT_NCCL_LIB" ]] || exit 34
                    fi
                fi
                if [[ -z $SKIP_IMPORT ]]; then
                    echo 'CE multicast rank 0 self-imported FABRIC handle' > "$NCCL_DEBUG_FILE"
                fi
                for arg in "$@"; do
                    if [[ $arg == --output=* ]]; then echo report > "${arg#--output=}.nsys-rep"; exit; fi
                done
            fi
            echo "profile failed" >&2
            exit 31""",
    }.items():
        binary = tools / name
        binary.write_text("#!/usr/bin/env bash\n" + body + "\n")
        binary.chmod(0o755)
    library = tmp_path / "libnccl.so.2"
    library.write_bytes(b"NCCL version 2.32.3-persistent-multimem-ag-rs-v5-after-stg+cuda13.0")
    return dict(
        PATH=f"{tools}{os.pathsep}{os.environ['PATH']}",
        NODE_RANK="0",
        MASTER_ADDR="localhost",
        MASTER_PORT="28145",
        FSDP3_SYNC_TIMEOUT_SECONDS="10",
        CUDA_HOME=str(tmp_path),
        RUN_TIME="20261226-120000",
        RESULTS_ROOT=str(tmp_path / "results"),
        FSDP3_PERSISTENT_NCCL_LIB=str(library),
        NSYS_BIN=str(tools / "nsys"),
        FIXTURE_PYTHON=sys.executable,
    )


def _startup(tmp_path: Path, *args: str, nodes: int = 1, **overrides: str) -> subprocess.CompletedProcess[str]:
    env = _startup_env(tmp_path)
    env.update(overrides)
    return subprocess.run(
        [
            "bash",
            SUITE.relative_to(SUITE.parents[3]) / "run_gb200_comm_influence_on_gemm.sh",
            "--gpu",
            str(nodes * 4),
            "--nnode",
            str(nodes),
            "--ag-cta",
            "1",
            "--rs-cta",
            "1",
            *args,
        ],
        cwd=tmp_path / "bridge",
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize(
    "scenario",
    ["success", "latency", "setup", "clock", "mismatch", "fake_mismatch", "stock_mismatch", "worker"],
)
def test_multinode_launch_sync(tmp_path: Path, scenario: str) -> None:
    """Run the actual launchers with staggered timestamp clients and a single shared port."""
    env = _startup_env(tmp_path)
    if scenario not in ("mismatch", "fake_mismatch", "stock_mismatch"):
        env.pop("RUN_TIME")
    core = tmp_path / "megatron-lm"
    _mcore_fixture(core)
    env["MEGATRON_LM_DIR"] = str(core)
    entry = SUITE / "run_gb200_comm_influence_on_gemm_more_wave.sh"
    if scenario == "latency":
        entry = SUITE.parent / "03-memory-latency-detect/run_gb200_memory_latency_gemm_more_wave.sh"
    if scenario == "fake_mismatch":
        entry = FAKE / "run_gb200_fake_comm_influence_on_gemm_more_wave.sh"
        Path(env["FSDP3_PERSISTENT_NCCL_LIB"]).write_text(FAKE_LIBRARY)
    if scenario == "stock_mismatch":
        env["NCCL_STOCK_LIB"] = str(tmp_path / "stock.so")
        Path(env["NCCL_STOCK_LIB"]).write_text("NCCL version 2.32.3+cuda13.0")
    if scenario == "setup":
        env["FAIL_SETUP"] = "1"
    if scenario == "worker":
        env["FAIL_RUN"] = "1"
    if scenario == "clock":
        env["FAIL_CLOCK"] = "7"
        entry = SUITE / "run_gb200_sweep.sh"
    nodes = 8 if scenario in ("success", "clock") else 2

    def run(rank: int) -> subprocess.CompletedProcess[str]:
        args = ["--gpu", str(nodes * 4), "--nnode", str(nodes), "--report-only"]
        if scenario == "mismatch" and rank == 1:
            args.extend(["--ce-granularity", "0"])
        if scenario == "fake_mismatch":
            args.extend(["--fake-rank", str(rank)])
        if scenario == "stock_mismatch":
            args.extend(["--stock-nccl", "--stock-sync", "launch-event" if rank else "fork-join"])
        return subprocess.run(
            ["bash", entry, *args], env=dict(env, NODE_RANK=str(rank)), capture_output=True, text=True, timeout=25
        )

    with ThreadPoolExecutor(max_workers=nodes) as pool:
        results = list(pool.map(run, range(nodes)))
    root = tmp_path / "results"
    (sync,) = root.glob("gb200/*/dp*/.sync")
    started = scenario not in {"clock", "setup", "mismatch", "fake_mismatch", "stock_mismatch"}
    passed = scenario in {"success", "latency"}
    assert all((p.returncode == 0) == passed for p in results), results
    assert len(list(root.glob("launched-*"))) == (nodes if started else 0)
    assert ((sync / "before/decision").read_text().strip() == "ready") == started
    if started:
        assert all("ready for torchrun on localhost:28145" in p.stdout for p in results)
        assert ((sync / "after/decision").read_text().strip() == "ready") == passed
    else:
        assert not (sync / "after").exists()
    if not passed:
        failed_node = "node7" if scenario == "clock" else "node1"
        assert all(failed_node in p.stdout for p in results)
    if scenario == "clock":
        log = results[7].stdout
        assert "stage=clock-check" in log and "1132" in log and "GPU-1" in log
        assert log.index("Clocks Event Reasons") < log.index("reset-clocks")
        assert not list(root.rglob("clocks.csv"))
        assert not list(root.rglob("*.nsys-rep"))
        assert len(list(root.rglob("benchmark.log"))) == nodes
    if scenario == "setup":
        assert results[1].returncode == 24 and "stage=clock-lock" in results[1].stdout
    if scenario == "worker":
        assert results[1].returncode == 37 and "stage=benchmark" in results[1].stdout
        assert "stage=exit-sync" in results[0].stdout
    for rank, result in enumerate(results):
        assert result.stdout.count("reset-clocks") == int(scenario != "setup" or rank != 1)


def test_gb200_sweep_order() -> None:
    result = subprocess.check_output(
        ["bash", SUITE / "run_gb200_sweep.sh", "--dry-run", "--gpu", "32", "--nnode", "8"],
        env=dict(os.environ, RUN_TIME="", NODE_RANK="0", MASTER_ADDR="localhost"),
        text=True,
    )
    commands = [shlex.split(line) for line in result.splitlines() if "--variant " in line]
    assert [cmd[cmd.index("--variant") + 1] for cmd in commands] == list(VARIANTS) * 2
    assert ["--stock-nccl" in cmd for cmd in commands] == [False] * 5 + [True] * 5


@pytest.mark.parametrize("phase", ["before", "after"])
@pytest.mark.parametrize("local_failure", [True, False])
def test_clock_failure_reaches_peers(
    benchmark: ModuleType, monkeypatch: pytest.MonkeyPatch, phase: str, local_failure: bool
) -> None:
    benchmark.dist.get_world_size.return_value = 2
    benchmark.dist.get_rank.return_value = int(local_failure)
    diagnostics = Mock()
    monkeypatch.setattr(benchmark, "log_clock_diagnostics", diagnostics)
    monkeypatch.setattr(benchmark.subprocess, "check_output", Mock(return_value="1132" if local_failure else "1800"))

    def gather(errors: list[str | None], local: str | None) -> None:
        assert bool(local) == local_failure
        errors[:] = [None, local if local_failure else "rank 1 GPU-1: 1132 MHz"]

    benchmark.dist.all_gather_object.side_effect = gather
    with pytest.raises(RuntimeError, match=f"{phase} profiling failed.*rank 1.*1132"):
        benchmark._checked_clock(str(int(local_failure)), platform="gb200", phase=phase)
    assert diagnostics.call_count == int(local_failure)


def test_clock_query_timeout_and_recovery(benchmark: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    benchmark.dist.get_world_size.return_value = 1
    benchmark.dist.get_rank.return_value = 0

    def gather(errors: list[str | None], local: str | None) -> None:
        errors[0] = local

    benchmark.dist.all_gather_object.side_effect = gather
    timeout = subprocess.TimeoutExpired("nvidia-smi", 5)
    query = Mock(side_effect=[timeout, "1800"])
    monkeypatch.setattr(benchmark.subprocess, "check_output", query)
    monkeypatch.setattr(benchmark.subprocess, "run", Mock(side_effect=timeout))
    with pytest.raises(RuntimeError, match="rank 0 GPU-0.*timed out"):
        benchmark._checked_clock("0", platform="gb200", phase="before")
    assert benchmark._checked_clock("0", platform="gb200", phase="after") == 1800
    assert query.call_args.kwargs["timeout"] == 5


def test_clock_preflight_readings(benchmark: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    import gb200_clocks

    monkeypatch.setattr("gb200_clocks.time.sleep", Mock())
    query = Mock(side_effect=["GPU-0, 1132", "GPU-0, 1800"])
    monkeypatch.setattr(subprocess, "check_output", query)
    gb200_clocks._verify_clocks("GPU-0")
    assert query.call_count == 2
    for bad in ("", "GPU-0, 1800", "GPU-0, 1800\nGPU-0, 1800", "GPU-1, N/A", "GPU-2, 1800"):
        query.side_effect = [bad]
        with pytest.raises(ValueError):
            gb200_clocks._verify_clocks("GPU-0,GPU-1")


def test_pinned_run_missing_peer(tmp_path: Path) -> None:
    """Pinning RUN_TIME skips timestamp negotiation but still requires every launcher."""
    _mcore_fixture(tmp_path / "megatron-lm")
    result = _startup(tmp_path, "--report-only", nodes=2, FSDP3_SYNC_TIMEOUT_SECONDS="1")
    assert result.returncode == 1 and "timeout waiting for node1" in result.stdout
    assert "stage=launch-sync" in result.stdout and result.stdout.count("reset-clocks") == 1
    assert not list((tmp_path / "results").glob("launched-*"))


def test_stale_override_keeps_startup_log(tmp_path):
    _mcore_fixture(tmp_path / "bridge/3rdparty/Megatron-LM")
    explicit = tmp_path / "old"
    src = _mcore_fixture(explicit)
    (src / "multimem.py").write_text("MultimemGraphBatch bind_multimem_plan\n")
    for _ in range(2):
        result = _startup(tmp_path, MEGATRON_LM_DIR=str(explicit))
        assert result.returncode == 2, result.stdout
        assert "stage=mcore rc=2" in result.stdout
    logs = list((tmp_path / "results").glob("**/startup/node0-*/benchmark.log"))
    assert len(logs) == 2
    for log in logs:
        assert f"missing ncclMultimemPlanRecordFirst in {src}/multimem.py" in log.read_text()
        assert "stage=mcore rc=2" in log.read_text()


def test_submodule_fallback_and_failed_worker_log(tmp_path):
    _mcore_fixture(tmp_path / "megatron-lm")
    (tmp_path / "megatron-lm/megatron/core/full_cuda_graph.py").unlink()
    deployed = tmp_path / "bridge/3rdparty/Megatron-LM"
    _mcore_fixture(deployed)
    result = _startup(tmp_path, FAIL_PROFILE="1")
    assert result.returncode == 31, result.stdout + result.stderr
    logs = list((tmp_path / "results").rglob("benchmark.log"))
    assert len(logs) == 1 and "dp4-ag1-rs1-20261226-120000/node0" in str(logs[0])
    log = logs[0].read_text()
    assert "missing or unreadable" in log and "full_cuda_graph.py" in log
    assert f"MEGATRON_LM_DIR={deployed.resolve()}" in log
    assert "profile failed" in log and "stage=benchmark rc=31" in log
    assert log.count("reset-clocks") == 1


@pytest.mark.parametrize("args", [(), ("--report-only",), ("--nsys-report-only",)])
def test_report_only_skips_remote_sqlite(tmp_path: Path, args: tuple[str, ...]) -> None:
    _mcore_fixture(tmp_path / "megatron-lm")
    result = _startup(tmp_path, *args, NCCL_CE_MC_SELF_IMPORT="0", NCCL_CTA_POLICY="EFFICIENCY")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "for local analysis" in result.stdout
    assert len(list((tmp_path / "results").rglob("*.nsys-rep"))) == 1
    assert not list((tmp_path / "results").rglob("*.sqlite"))
    assert "rank 0 self-imported FABRIC handle" in result.stdout


@pytest.mark.parametrize("stock", [True, False])
def test_stock_library_and_preload(tmp_path: Path, stock: bool) -> None:
    _mcore_fixture(tmp_path / "megatron-lm")
    library = tmp_path / "sdk/libnccl.so.2"
    library.parent.mkdir()
    library.write_text("NCCL version 2.32.3+cuda13.0" if stock else "NCCL version 2.32.3-cta-pause+cuda13.0")
    result = _startup(
        tmp_path,
        "--stock-nccl",
        SKIP_IMPORT="1",
        NCCL_STOCK_LIB=str(library),
        LD_PRELOAD="/pause/libnccl.so.2:other.so",
        NCCL_SYM_KERNEL="other",
        NCCL_ALGO="Ring",
        NCCL_CTA_POLICY="ZERO",
    )
    if not stock:
        assert result.returncode == 2 and "Expected stock NCCL 2.32.3" in result.stdout
        assert "lock-clocks" not in result.stdout
        return
    assert result.returncode == 0, result.stdout + result.stderr
    node = next((tmp_path / "results").rglob("node0"))
    assert len(list(node.glob("*stock-2.32.3*.nsys-rep"))) == 1 and not list(node.glob("*.sqlite"))
    assert f"NCCL_STOCK_LIB={library} comm_variant=stock-2.32.3" in (node / "command.txt").read_text()


def test_wrong_rs_pause_build_fails_before_lock(tmp_path):
    _mcore_fixture(tmp_path / "megatron-lm")
    result = _startup(tmp_path, "--report-only", "--rs-pause-position", "before-stg")
    assert result.returncode == 2 and "Expected v4-wait for before-stg" in result.stdout
    assert "lock-clocks" not in result.stdout


def test_select_before_stg_build(tmp_path):
    _mcore_fixture(tmp_path / "megatron-lm")
    lib = tmp_path / "control.so"
    lib.write_bytes(b"NCCL version 2.32.3-persistent-multimem-ag-rs-v4-wait+cuda13.0")
    result = _startup(
        tmp_path, "--report-only", "--rs-pause-position", "before-stg", FSDP3_PERSISTENT_NCCL_LIB=str(lib)
    )
    assert result.returncode == 0, result.stdout
    node = next((tmp_path / "results").rglob("node0"))
    assert "rs_pause_position=before-stg persistent_version=v4-wait" in (node / "command.txt").read_text()
    assert "persistent_launch=legacy" in (node / "command.txt").read_text()
    assert len(list(node.glob("*before-stg*.nsys-rep"))) == 1


def test_aligned_launch_metadata(tmp_path: Path) -> None:
    _mcore_fixture(tmp_path / "megatron-lm")
    lib = tmp_path / "aligned.so"
    lib.write_bytes(b"NCCL version 2.32.3-persistent-multimem-ag-rs-v5-after-stg+cuda13.0\0NCCL_MULTIMEM_PDL")
    result = _startup(
        tmp_path,
        "--report-only",
        FSDP3_PERSISTENT_NCCL_LIB=str(lib),
        NCCL_MEM_SYNC_DOMAIN="0",
        NCCL_MULTIMEM_CLUSTER_SPREAD="1",
        NCCL_MULTIMEM_PDL="0",
        NCCL_MULTIMEM_SPECIALIZE="1",
        NCCL_NVLINK_UTIL_CENTRIC_SCHED_ENABLE="0",
    )
    assert result.returncode == 0, result.stdout
    command = next((tmp_path / "results").rglob("command.txt")).read_text()
    assert "persistent_launch=aligned NCCL_MEM_SYNC_DOMAIN=0 NCCL_MULTIMEM_CLUSTER_SPREAD=1" in command
    assert "NCCL_MULTIMEM_PDL=0 NCCL_MULTIMEM_SPECIALIZE=1 NCCL_NVLINK_UTIL_CENTRIC_SCHED_ENABLE=0" in command


def test_report_only_requires_creator_import(tmp_path):
    _mcore_fixture(tmp_path / "megatron-lm")
    result = _startup(tmp_path, "--report-only", SKIP_IMPORT="1")
    assert result.returncode == 2 and "stage=ce-self-import" in result.stdout


@pytest.fixture
def benchmark(monkeypatch):
    torch = Mock()
    torch.cuda.graph.return_value = nullcontext()
    monkeypatch.setenv("MEGATRON_LM_DIR", "unused")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for module in (
        "torch.distributed",
        "transformer_engine",
        "transformer_engine.pytorch",
        "transformer_engine_torch",
        "transformer_engine.pytorch.cpp_extensions.gemm",
        "multimem",
        "sm_placeholder",
    ):
        monkeypatch.setitem(sys.modules, module, Mock())
    monkeypatch.setitem(sys.modules, "torch", torch)
    ce_spec = importlib.util.spec_from_file_location(
        "ce_multicast", SUITE.parents[2] / "gb200/hbm-conflict/ce_multicast.py"
    )
    ce = importlib.util.module_from_spec(ce_spec)
    monkeypatch.setitem(sys.modules, "ce_multicast", ce)
    ce_spec.loader.exec_module(ce)
    spec = importlib.util.spec_from_file_location("influence_bench", SUITE / "benchmark.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    return bench


@pytest.mark.parametrize("variant,m,n", NORMS)
def test_rmsnorm_workloads(benchmark, variant, m, n):
    torch, tex = benchmark.torch, benchmark.tex
    torch.randn.side_effect = [MagicMock(), MagicMock()]
    torch.empty.side_effect = [MagicMock(), MagicMock()]
    shape, calls, checks = benchmark._workload(variant, 2, "cuda:0", rmsnorm_margin=4)
    assert shape == (m, n, 0) and len(calls) == len(checks) == 2
    assert calls[0].args[0] is not calls[1].args[0]
    assert calls[0].args[3] is not calls[1].args[3]
    torch.randn.assert_called_with((m, n), dtype=torch.bfloat16, device="cuda:0")
    torch.empty.assert_called_with((m, n), dtype=calls[1].args[0].dtype, device="cuda:0")
    torch.zeros.assert_called_with(n, dtype=calls[1].args[0].dtype, device="cuda:0")
    for call in calls:
        call()
    assert tex.rmsnorm_fwd.call_count == 2
    for invocation in tex.rmsnorm_fwd.call_args_list:
        assert invocation.args[2] == 1e-6
        assert invocation.args[4:] == (None, tex.DType.kBFloat16, 4, True)


@pytest.mark.parametrize("mode", ["solo", "placeholder", "ag", "rs", "ce_ag"])
def test_serial_compute_keeps_background_in_flight(benchmark, mode):
    trace = []
    compute, background, placeholder, edges, lib = (Mock() for _ in range(5))
    events = [Mock(), Mock()]
    benchmark.torch.cuda.Event.side_effect = events
    for index, event in enumerate(events):
        event.record.side_effect = lambda stream, i=index: trace.append(("record", i, stream))
    started = background.record_event.return_value
    compute.wait_event.side_effect = lambda event: trace.append(
        "ready" if event is started else ("wait", events.index(event))
    )
    placeholder.start.side_effect = lambda: trace.append("ready")
    placeholder.stop.side_effect = lambda: trace.append("join")
    benchmark.MultimemGraphBatch.return_value.wait.side_effect = lambda ticket, stream: trace.append("join")
    edges.wait_ready.side_effect = lambda *args: trace.append("ready")
    compute.wait_stream.side_effect = lambda stream: trace.append("join")
    lib.ncclMultimemCeAllGather.return_value = 0
    calls = [lambda i=i: trace.append(i) for i in range(3)]
    steps = benchmark._serial_calls(calls, compute)
    common = dict(calls=steps, lib=lib, comm=33, compute=compute, background=background)
    if mode == "ce_ag":
        benchmark._capture_ce(**common, task=Mock(), edges=edges, granularity=4096)
    else:
        benchmark._capture(
            **common,
            mode=mode,
            pause=0,
            ctas=1,
            placeholder=placeholder,
            entry_bytes=112,
            group=Mock(),
            tasks={"ag": Mock(), "rs": Mock()},
        )
    sequence = [0, ("record", 0, compute), ("wait", 0), 1, ("record", 1, compute), ("wait", 1), 2]
    assert trace == (sequence if mode == "solo" else ["ready", *sequence, "join"])
    assert [call.kwargs for call in benchmark.torch.cuda.Event.call_args_list] == [{"external": True}] * 2
    benchmark.torch.cuda.synchronize.assert_not_called()
    compute.synchronize.assert_not_called()
    background.synchronize.assert_not_called()


def test_single_kernel_needs_no_boundary(benchmark):
    calls = [Mock()]
    assert benchmark._serial_calls(calls, Mock()) == calls
    benchmark.torch.cuda.Event.assert_not_called()


@pytest.mark.parametrize("stock_sync", ["fork-join", "launch-event"])
@pytest.mark.parametrize("rs", [False, True])
def test_stock_launch_and_join(benchmark, rs: bool, stock_sync: str) -> None:
    compute, background, task, lib = (Mock() for _ in range(4))
    task.op = "sum" if rs else None
    task.descriptor.return_value = SimpleNamespace(send=10, recv=20, count=64, dtype=9, op=0)
    background.cuda_stream = 123
    started = background.record_event.return_value
    started.cuda_event = 456
    wait_launch = stock_sync == "launch-event"
    events = []
    background.wait_stream.side_effect = lambda stream: events.append(("fork", stream))
    compute.wait_event.side_effect = lambda event: events.append(("launch", event))
    compute.wait_stream.side_effect = lambda stream: events.append(("join", stream))

    def submit(*args):
        events.append("rs" if rs else "ag")
        assert args[:-1] == (10, 20, 64, 9, *((0,) if rs else ()), 42, 123)
        config = args[-1]._obj
        assert config.size == ctypes.sizeof(config) == 72
        assert config.magic == 0xCAFEBEEF and config.version == 23203
        assert config.launchCompletionEvent == (456 if wait_launch else None)
        assert config.minCTAs == config.maxCTAs == 2
        assert config.forceAlgSelection == 1 and config.algSelection == (b"SYMK_LDMC" if rs else b"SYMK_STMC")
        return 0

    fn = lib.ncclReduceScatterConfig if rs else lib.ncclAllGatherConfig
    fn.side_effect = submit
    kwargs = dict(
        calls=[lambda: events.append("first"), lambda: events.append("last")],
        stock_sync=stock_sync,
        lib=lib,
        comm=42,
        group=Mock(),
        task=task,
        ctas=2,
        compute=compute,
        background=background,
    )
    _, retained = benchmark._capture_stock(**kwargs)
    assert retained is (started if wait_launch else None)
    waits = [("launch", started)] if wait_launch else []
    assert events == [("fork", compute), "rs" if rs else "ag", *waits, "first", "last", ("join", background)]
    if not wait_launch:
        background.record_event.assert_not_called()
        compute.wait_event.assert_not_called()
    benchmark.torch.cuda.synchronize.assert_not_called()
    compute.synchronize.assert_not_called()
    background.synchronize.assert_not_called()
    fn.side_effect = None
    fn.return_value = 5
    with pytest.raises(RuntimeError, match="NCCL result 5"):
        benchmark._capture_stock(**kwargs)


def test_v4_ce_capture(monkeypatch, benchmark):
    bench = benchmark
    events = []
    edges = Mock()
    edges.wait_ready.side_effect = lambda *args: events.append(("ready", *args))
    monkeypatch.setitem(
        sys.modules, "torch.utils.cpp_extension", SimpleNamespace(CUDA_HOME="cuda", load=lambda **kwargs: edges)
    )
    monkeypatch.setenv("NCCL_CE_MC_SELF_IMPORT", "1")
    with pytest.raises(RuntimeError, match="v4-wait"):
        bench._bind_ce(SimpleNamespace())
    lib = Mock()
    monkeypatch.setenv("NCCL_CE_MC_SELF_IMPORT", "0")
    with pytest.raises(RuntimeError, match="SELF_IMPORT"):
        bench._bind_ce(lib)
    monkeypatch.setenv("NCCL_CE_MC_SELF_IMPORT", "1")
    bench._bind_ce(lib)
    lib.ncclMultimemCeAllGather.side_effect = lambda *args: events.append(("copy", *args)) or 0
    compute, bg = Mock(cuda_stream=11), Mock(cuda_stream=22)
    task = Mock()
    task.send.data_ptr.return_value, task.recv.data_ptr.return_value, task.send.nbytes = 100, 200, 8192
    bg.wait_stream.side_effect = lambda stream: events.append("fork")
    bg.synchronize.side_effect = lambda: events.append("initialized")
    compute.wait_stream.side_effect = lambda stream: events.append("join")
    helper = bench._init_ce(lib, 33, task, bg)
    copy = ("copy", 100, 200, 8192, 0, 33, 22)
    assert events == [copy, copy, "initialized"]
    for size in (0, 3000, 256):
        events.clear()
        bench._capture_ce(
            calls=[lambda: events.append("gemm")],
            lib=lib,
            comm=33,
            task=task,
            compute=compute,
            background=bg,
            edges=helper,
            granularity=size,
        )
        assert events == [
            "fork",
            ("copy", 100, 200, 8192, size, 33, 22),
            ("ready", 11, 100, 8192, size),
            "gemm",
            "join",
        ]
    lib.ncclMultimemCeAllGather.side_effect = None
    lib.ncclMultimemCeAllGather.return_value = 5
    with pytest.raises(RuntimeError, match="ncclMultimemCeAllGather"):
        bench._ce_ag(lib, 33, task, bg, granularity=4096)


def _report(folder, *, ce=(), serial=True, ranks=2):
    path = folder / "trace.sqlite"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1,'cudaGraphLaunch_v10000'),(2,'nvjet_sm100_NNT'),(3,'fsdpPlaceholder'),
            (4,'ncclSymkDevKernel_Persistent_Multimem_Plan'),(5,'FillFunctor<int>');
        CREATE TABLE TARGET_INFO_GPU(uuid,id,pwGpuId);
        CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,globalTid,correlationId,nameId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,deviceId,graphId,streamId,graphNodeId,correlationId,
            demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,clusterX,clusterY,clusterZ,maxActiveClusters,
            dynamicSharedMemory);
        CREATE TABLE TARGET_INFO_GPU_METRICS(typeId,metricId,metricName);
        CREATE TABLE GPU_METRICS(timestamp,typeId,metricId,value);
    """)
    cases = [["solo", 0], ["placeholder", 0], ["ag", 1024], ["rs", 2048]]
    if ce:
        cases.extend(["ce_ag", n] for n in ce)
        db.execute("""CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,globalPid,deviceId,graphId,graphNodeId,
                     correlationId,bytes,copyKind,srcDeviceId,streamId)""")
    names = [
        "SM Active [Throughput %]",
        "DRAM Read [Sectors]",
        "DRAM Write [Sectors]",
        "C2C RX User Data [Bytes]",
        "C2C TX User Data [Bytes]",
        "NVLink RX Requests User Data [Bytes]",
        "NVLink RX Responses User Data [Bytes]",
        "NVLink TX Requests User Data [Bytes]",
        "NVLink TX Responses User Data [Bytes]",
    ]
    for rank in range(ranks):
        cfg = dict(
            variant="gemm_more_wave",
            rank=rank,
            uuid=f"uuid{rank}",
            cases=cases,
            ag_ctas=2,
            rs_ctas=4,
            rmsnorm_fwd_margin=4,
            kernels=2,
            shape=[4096, 6144, 5120],
            groups=1,
            metric_hz=100000,
            world=4,
            full_bytes=8192 << 20,
        )
        if serial:
            cfg["compute_sync"] = "external_event"
        if ce:
            cfg["ce_mc_self_import"] = 1
            if ce != (0,):
                cfg.update(ce_backend="direct", ce_granularities_bytes=ce)
        (folder / f"rank{rank}.json").write_text(json.dumps(cfg))
        pid = (42 + rank) << 24
        gpu = 3 - rank
        db.execute("INSERT INTO TARGET_INFO_GPU VALUES (?,?,?)", (cfg["uuid"], rank, gpu))
        for idx, name in enumerate(names):
            db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?,?,?)", (256 + gpu, idx, name))
        for correlation, (mode, pause) in enumerate(cases, 1):
            t = correlation * 1000000
            duration = 100000 if mode == "solo" else 110000
            label = f"influence/{rank}/{mode}/{pause}/0"
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,NULL)", (t - 20, t + 300000, pid + 1, label))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,1)", (t - 10, pid + 1, correlation))
            query = "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,1,1,?,?,?,?,1,1,?,1,1,?,1,1,76,?)"
            for i in range(2):
                db.execute(
                    query,
                    (t + i * duration, t + (i + 1) * duration, pid, rank, i + 1, correlation, 2, 1056, 256, 2, 217400),
                )
            if mode == "ce_ag":
                shard = cfg["full_bytes"] // cfg["world"]
                chunk = pause or shard
                parts = [min(chunk, shard - pos) for pos in range(0, shard, chunk)]
                copies = [(-200, -100, 4)]
                for i, size in enumerate(parts):
                    start = -1 if not i else i * 250000 // len(parts) + 100
                    copies.append((start, (i + 1) * 250000 // len(parts), size))
                copies.append((250001, 250010, 4))
                for node, (offset, end, size) in enumerate(copies, 3):
                    db.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,1,?,?,?,10,?,7)",
                        (t + offset, t + end, pid, rank, node, correlation, size, rank),
                    )
            elif mode != "solo":
                idle = mode == "placeholder"
                width = {"placeholder": 1, "ag": 2, "rs": 4}[mode]
                db.execute(
                    query,
                    (
                        t - 1,
                        t + 250000,
                        pid,
                        rank,
                        3,
                        correlation,
                        3 if idle else 4,
                        width,
                        512,
                        0 if idle else width,
                        131072 if idle else 0,
                    ),
                )
                if idle:
                    db.execute(query, (t + 225000, t + 226000, pid, rank, 4, correlation, 5, 1, 32, 0, 0))
            for time in range(t, t + 2 * duration + 1, 10000):
                for idx, value in enumerate([90, 100000 * (rank + 1), 25000, 0, 0, 900000, 0, 0, 450000]):
                    db.execute("INSERT INTO GPU_METRICS VALUES (?,?,?,?)", (time, 256 + gpu, idx, value))
    db.commit()
    db.close()
    return path


def _analyse(trace, *args):
    return subprocess.run([sys.executable, SUITE / "analyse.py", trace, *args], capture_output=True, text=True)


def _ce_report(folder, monkeypatch, *, channel="Async Memcpy", ce=(0,), bad_index=0):
    trace = _report(folder, ce=ce)
    report = trace.with_suffix(".nsys-rep")
    tracks = []
    for rank in (0, 1):
        items = []
        with sqlite3.connect(trace) as db:
            copies = db.execute(
                "SELECT start,end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=? AND graphNodeId>3 ORDER BY start",
                (rank,),
            )
            for index, (start, end, size) in enumerate(copies):
                observed = channel if rank == 0 and index == bad_index else "Async Memcpy"
                items.append(
                    dict(
                        Start=start,
                        Duration=end - start,
                        Text="Memcpy PtoP (source)",
                        Tooltip=f"memcpy {size}&nbsp;bytes<br>Channel type: {observed}<br>",
                    )
                )
        items.append(dict(Start=4999999, Duration=250001, Text="Memcpy PtoP (destination)", Tooltip="Compute"))
        tracks.append(
            dict(
                Path=f"/Processes/{42 + rank}/CudaDevices/{rank}/Contexts/1/Streams/7/Memory/Memcpy/10;",
                Rows=[dict(ViewDataElements=items)],
            )
        )
    # Split a track across a read boundary, as in the multi-GiB DumpTimeline output.
    report.write_text(json.dumps({"padding": "x" * (2**20 - 155), "GenericHierarchyRows": tracks}))
    tool = folder / "DumpTimeline"
    tool.write_text('#!/usr/bin/env bash\n[[ $1 == --input ]] && cat "$2"\n')
    tool.chmod(0o755)
    monkeypatch.setenv("DUMP_TIMELINE", str(tool))
    return trace


@pytest.mark.parametrize("variant,m,n", NORMS)
def test_rmsnorm_analysis_with_ce(tmp_path, monkeypatch, variant, m, n):
    trace = _ce_report(tmp_path, monkeypatch, ce=(0, 768 << 20))
    for path in tmp_path.glob("rank*.json"):
        cfg = json.loads(path.read_text())
        cfg.update(variant=variant, shape=[m, n, 0])
        path.write_text(json.dumps(cfg))
    with sqlite3.connect(trace) as db:
        db.execute("UPDATE StringIds SET value='rmsnorm_fwd_general_kernel' WHERE id=2")
    result = _analyse(trace)
    assert result.returncode == 0, result.stderr
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["mode"] for r in rows} == {"solo", "placeholder", "ag", "rs", "ce_ag"}
    assert all(r["variant"] == variant and r["tflops"] == "" for r in rows)
    assert {r["ce_chunks"] for r in rows if r["mode"] == "ce_ag"} == {"1", "3"}
    solo = next(r for r in rows if r["mode"] == "solo")
    assert float(solo["logical_gbps"]) == pytest.approx((4 * m * n + 2 * n + 4 * m) / 100000)
    path = tmp_path / "rank0.json"
    cfg = json.loads(path.read_text())
    cfg["variant"] = "rmsnorm" if variant == "rmsnorm_hidden" else "rmsnorm_hidden"
    path.write_text(json.dumps(cfg))
    result = _analyse(trace)
    assert result.returncode != 0 and "shape on rank" in result.stderr


def test_ce_ag_channel_and_payload_overlap(tmp_path, monkeypatch):
    trace = _ce_report(tmp_path, monkeypatch)
    result = _analyse(trace)
    assert result.returncode == 0, result.stderr
    for name in ("kernels", "groups", "samples", "summary"):
        with (tmp_path / f"{name}.csv").open() as f:
            rows = [row for row in csv.DictReader(f) if row["mode"] == "ce_ag"]
        assert {r["rank"] for r in rows} == {"0", "1"}
        for row in rows:
            assert row["background_ctas"] == "0" and row["ag_ctas"] == "2"
            assert row["ce_channel"] == "Async Memcpy" and int(row["ce_payload_bytes"]) == 2 << 30
            if name in ("groups", "summary"):
                assert float(row["comm_us"]) == 250.001
                assert float(row["overlap_pct"]) == 100
                assert float(row["comm_bus_gbps"]) == pytest.approx((6 << 30) / 250001)
            if name == "summary":
                assert float(row["slowdown_pct"]) == pytest.approx(10)


def test_ce_sweep_keeps_chunk_gaps_and_tail_bytes(tmp_path, monkeypatch):
    sizes = (0, 768 << 20, (2 << 30) - 4, 1 << 20)
    trace = _ce_report(tmp_path, monkeypatch, ce=sizes)
    result = _analyse(trace)
    assert result.returncode == 0, result.stderr
    for name in ("kernels", "samples", "groups", "summary"):
        with (tmp_path / f"{name}.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["mode"] == "ce_ag" and r["rank"] == "0"]
        assert {int(r["ce_granularity_bytes"]) for r in rows} == set(sizes)
        assert all(r["pause"] == "" and int(r["ce_payload_bytes"]) == 2 << 30 for r in rows)
        if name in ("groups", "summary"):
            assert [int(r["ce_chunks"]) for r in rows] == [1, 3, 2, 2048]
            assert float(rows[1]["comm_us"]) == 250.001
            assert float(rows[1]["ce_gap_us"]) == pytest.approx(0.2)
            assert float(rows[1]["overlap_pct"]) == 100
            assert float(rows[1]["ce_payload_overlap_pct"]) == pytest.approx(100 * (220000 - 200) / 220000)


@pytest.mark.parametrize("size,index", [(768 << 20, 1), ((2 << 30) - 4, 1)])
def test_ce_reject_compute_in_middle_or_four_byte_tail(tmp_path, monkeypatch, size, index):
    trace = _ce_report(tmp_path, monkeypatch, ce=(size,), channel="Compute", bad_index=index)
    result = _analyse(trace)
    assert result.returncode != 0 and f"chunk {index} GPU 0 requires Async Memcpy" in result.stderr


@pytest.mark.parametrize(
    "change",
    [
        "DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE graphNodeId=5",
        "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=4 WHERE graphNodeId=5",
        "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=bytes+1 WHERE graphNodeId=6",
        "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET streamId=9 WHERE graphNodeId=5",
        "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=8 WHERE graphNodeId=3",
        "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=8 WHERE graphNodeId=7",
    ],
)
def test_ce_reject_invalid_chunk_or_barrier(tmp_path, monkeypatch, change):
    trace = _ce_report(tmp_path, monkeypatch, ce=(768 << 20,))
    with sqlite3.connect(trace) as db:
        db.execute(change)
    result = _analyse(trace)
    assert result.returncode != 0 and "Expected one V4 CE" in result.stderr


@pytest.mark.parametrize("channel", ["Compute", "unknown"])
def test_ce_reject_rank_zero_non_ce(tmp_path, monkeypatch, channel):
    result = _analyse(_ce_report(tmp_path, monkeypatch, channel=channel))
    assert result.returncode != 0 and "GPU 0 requires Async Memcpy" in result.stderr


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=0 AND bytes>4", "Missing or mismatched"),
        ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET graphId=2 WHERE deviceId=0", "Missing or mismatched"),
        ("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=1024 WHERE deviceId=0 AND bytes>4", "one V4 CE"),
        ("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY", "one V4 CE"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=4 WHERE correlationId=5", "Unexpected background"),
        (
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=start-2 WHERE correlationId=5 AND graphNodeId=1",
            "Incomplete overlap",
        ),
        ("UPDATE GPU_METRICS SET value=0 WHERE metricId=5 AND timestamp>=5000000", "no directional NVLink"),
    ],
)
def test_ce_reject_invalid_graph(tmp_path, monkeypatch, change, error):
    trace = _ce_report(tmp_path, monkeypatch)
    with sqlite3.connect(trace) as db:
        db.execute(change)
    result = _analyse(trace)
    assert result.returncode != 0 and error in result.stderr


def test_ce_reject_sqlite_alone(tmp_path, monkeypatch):
    trace = _ce_report(tmp_path, monkeypatch)
    trace.with_suffix(".nsys-rep").unlink()
    result = _analyse(trace)
    assert result.returncode != 0 and "original trace.nsys-rep" in result.stderr


def test_ce_node0_requires_creator_metadata(tmp_path, monkeypatch):
    node = tmp_path / "node0"
    node.mkdir()
    trace = _ce_report(node, monkeypatch)
    (node / "rank0.json").unlink()
    result = _analyse(trace)
    assert result.returncode != 0 and "Missing rank 0 metadata" in result.stderr


def _add_native_rates(trace: Path) -> None:
    # The SQLite export can store per-second readings before the GUI's display multiplier.
    with sqlite3.connect(trace) as db:
        for offset, unit, value in [(10, "[GB/s]", 90e9), (20, "[Throughput %]", 10)]:
            db.execute(
                """INSERT INTO TARGET_INFO_GPU_METRICS
                   SELECT typeId,metricId+?,replace(replace(metricName,'[Bytes]',?),'[Sectors]',?)
                   FROM TARGET_INFO_GPU_METRICS WHERE metricId IN (1,2,5,6,7,8)""",
                (offset, unit, unit),
            )
            db.execute(
                """INSERT INTO GPU_METRICS SELECT timestamp,typeId,metricId+?,?
                   FROM GPU_METRICS WHERE metricId IN (1,2,5,6,7,8)""",
                (offset, value),
            )


@pytest.mark.parametrize("native_rates", [False, True])
def test_counter_units_graph_correlation_and_waves(tmp_path: Path, native_rates: bool) -> None:
    trace = _report(tmp_path)
    if native_rates:
        _add_native_rates(trace)
    result = _analyse(trace)
    assert result.returncode == 0, result.stderr
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    for row in rows:
        assert row["ag_ctas"] == "2" and row["rs_ctas"] == "4"
        assert int(row["background_ctas"]) == {"solo": 0, "placeholder": 1, "ag": 2, "rs": 4}[row["mode"]]
        assert row["waves_model"] == "7" and row["waves_minus_one_slot_model"] == "8"
        assert float(row["dram_total_gbps"]) == 400 + 320 * int(row["rank"])
        assert float(row["nvlink_rx_user_gbps"]) == 90
        assert float(row["nvlink_tx_user_pct_of_nominal"]) == 5
        if row["mode"] != "solo":
            assert float(row["slowdown_pct"]) == pytest.approx(10)
            assert float(row["throughput_loss_pct"]) == pytest.approx(100 / 11)
            assert float(row["overlap_pct"]) == 100
    assert len((tmp_path / "kernels.csv").read_text().splitlines()) == 17
    with (tmp_path / "samples.csv").open() as f:
        sample = next(csv.DictReader(f))
    assert float(sample["sm_active_pct"]) == 90
    assert float(sample["nvlink_rx_user_gbps"]) == 90
    assert float(sample["nvlink_tx_user_gbps"]) == 45
    assert float(sample["nvlink_rx_user_pct_of_nominal"]) == 10
    assert float(sample["nvlink_tx_user_pct_of_nominal"]) == 5


@pytest.mark.parametrize("correlation", [1, 2, 3, 4, 5])
def test_serial_rejects_one_ns_compute_overlap(tmp_path, monkeypatch, correlation):
    trace = _ce_report(tmp_path, monkeypatch)
    with sqlite3.connect(trace) as db:
        db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=start-1 WHERE graphNodeId=2 AND correlationId=?",
            (correlation,),
        )
    result = _analyse(trace)
    assert result.returncode != 0
    assert "Serial compute overlap" in result.stderr and "1 ns before kernel 1 finished" in result.stderr


def test_serial_timing_separates_event_gaps(tmp_path):
    trace = _report(tmp_path)
    with sqlite3.connect(trace) as db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=start+5000 WHERE graphNodeId=2 AND correlationId=4")
    result = _analyse(trace)
    assert result.returncode == 0, result.stderr
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert all(row["compute_sync"] == "external_event" and float(row["intersection_us"]) == 0 for row in rows)
    rs = next(row for row in rows if row["mode"] == "rs")
    assert float(rs["gap_us"]) == 5
    assert float(rs["mean_kernel_us"]) == 107.5
    assert float(rs["us"]) == 110


def _stock_report(folder: Path, *, stock_sync: str | None = None) -> Path:
    trace = _report(folder)
    for path in folder.glob("rank*.json"):
        cfg = json.loads(path.read_text())
        cfg.update(
            cases=[["solo", 0], ["placeholder", 0], ["ag", 0], ["rs", 0]],
            comm_variant="stock-2.32.3",
            nccl=[2, 32, 3],
            rs_pause_position="none",
            plan_entry_bytes=0,
            launch_event=None if stock_sync == "fork-join" else "launchCompletionEvent",
        )
        if stock_sync is not None:
            cfg["stock_sync"] = stock_sync
        path.write_text(json.dumps(cfg))
    with sqlite3.connect(trace) as db:
        db.executescript("""
            UPDATE NVTX_EVENTS SET text=replace(replace(text,'ag/1024','ag/0'),'rs/2048','rs/0');
            INSERT INTO StringIds VALUES (6,'ncclSymkDevKernel_AllGather_STMC(ncclSymkDevWorkArgs4K)'),
                (7,'ncclSymkDevKernel_ReduceScatter_LDMC_sum_bf16(ncclSymkDevWorkArgs4K)');
            UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=correlationId+3,clusterX=1 WHERE demangledName=4;
        """)
    return trace


@pytest.mark.parametrize("stock_sync", [None, "launch-event", "fork-join"])
def test_stock_analysis(tmp_path: Path, stock_sync: str | None) -> None:
    result = _analyse(_stock_report(tmp_path, stock_sync=stock_sync))
    assert result.returncode == 0, result.stderr
    for name in ("samples", "kernels", "groups", "summary"):
        with (tmp_path / f"{name}.csv").open() as stream:
            rows = {r["mode"]: r for r in csv.DictReader(stream)}
        assert set(rows) == {"solo", "placeholder", "ag", "rs"}
        assert all(r["comm_variant"] == "stock-2.32.3" and r["rs_pause_position"] == "none" for r in rows.values())
        assert {r["stock_sync"] for r in rows.values()} == {stock_sync or "launch-event"}
        assert "AllGather_STMC" in rows["ag"]["background_kernel"]
        assert "ReduceScatter_LDMC_sum_bf16" in rows["rs"]["background_kernel"]
        assert rows["ag"]["background_ctas"] == "2" and rows["rs"]["background_ctas"] == "4"
        assert rows["rs"]["background_cluster"] == "1"


@pytest.mark.parametrize(
    "change",
    [
        {"stock_sync": "fork-join", "launch_event": None},
        {"stock_sync": "fork-join"},
        {"stock_sync": "invalid"},
        {"launch_event": None},
    ],
)
def test_stock_reject_mixed_or_invalid_sync(tmp_path: Path, change: dict[str, str | None]) -> None:
    trace = _stock_report(tmp_path)
    path = tmp_path / "rank1.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    result = _analyse(trace)
    assert result.returncode != 0 and "stock NCCL synchronization" in result.stderr


def test_stock_distinguishes_serial_and_late_communication(tmp_path: Path) -> None:
    trace = _stock_report(tmp_path, stock_sync="fork-join")
    with sqlite3.connect(trace) as db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=2990000,end=2999000 WHERE demangledName=6")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=4001000 WHERE demangledName=7")
    result = _analyse(trace)
    assert result.returncode != 0 and "Incomplete overlap" in result.stderr
    assert "fork-join AG rank_replays=2 comm_finished_before_compute=2 compute_started_first=0" in result.stderr
    assert "fork-join RS rank_replays=2 comm_finished_before_compute=0 compute_started_first=2" in result.stderr
    with (tmp_path / "groups.csv").open() as stream:
        rows = {r["mode"]: r for r in csv.DictReader(stream)}
    assert rows["ag"]["valid"] == rows["rs"]["valid"] == "False"
    assert float(rows["ag"]["compute_start_minus_comm_end_us"]) == 1
    assert float(rows["ag"]["overlap_pct"]) == 0
    assert float(rows["rs"]["compute_start_minus_comm_start_us"]) == -1
    assert 0 < float(rows["rs"]["overlap_pct"]) < 100
    with (tmp_path / "summary.csv").open() as stream:
        assert all(not r["slowdown_pct"] for r in csv.DictReader(stream) if r["mode"] in ("ag", "rs"))


@pytest.mark.parametrize(
    "change,error",
    [
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=4 WHERE demangledName=6", "Expected stock"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=6 WHERE demangledName=7", "Expected stock"),
        ("UPDATE StringIds SET value='ncclSymkDevKernel_ReduceScatter_LDMC_sum_f32' WHERE id=7", "Expected stock"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=1 WHERE demangledName=7", "Unexpected CTA geometry"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=start+1000 WHERE demangledName=6", "Incomplete overlap"),
    ],
)
def test_stock_reject_wrong_launch(tmp_path: Path, change: str, error: str) -> None:
    trace = _stock_report(tmp_path)
    with sqlite3.connect(trace) as db:
        db.execute(change)
    result = _analyse(trace)
    assert result.returncode != 0 and error in result.stderr


def test_reject_mixed_compute_sync(tmp_path):
    trace = _report(tmp_path)
    path = tmp_path / "rank0.json"
    cfg = json.loads(path.read_text())
    del cfg["compute_sync"]
    path.write_text(json.dumps(cfg))
    result = _analyse(trace)
    assert result.returncode != 0 and "inconsistent compute synchronization" in result.stderr


def test_reject_mixed_rs_pause_positions(tmp_path):
    trace = _report(tmp_path)
    for rank, position in enumerate(("before-stg", "after-stg")):
        path = tmp_path / f"rank{rank}.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"rs_pause_position": position}))
    result = _analyse(trace)
    assert result.returncode != 0 and "inconsistent RS pause position" in result.stderr


def test_legacy_replay_time_counts_intersections_and_gaps_once(tmp_path):
    trace = _report(tmp_path, serial=False)
    with sqlite3.connect(trace) as db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=start-15000 WHERE graphNodeId=2 AND correlationId=3")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=start+5000 WHERE graphNodeId=2 AND correlationId=4")
    result = _analyse(trace)
    assert result.returncode == 0, result.stderr
    with (tmp_path / "groups.csv").open() as f:
        groups = {r["mode"]: r for r in csv.DictReader(f)}
    assert groups["ag"]["compute_sync"] == "legacy"
    assert float(groups["ag"]["intersection_us"]) == 15
    assert float(groups["ag"]["mean_kernel_us"]) == 117.5
    assert float(groups["rs"]["gap_us"]) == 5
    for mode in ("ag", "rs"):
        assert float(groups[mode]["us"]) == 110
        assert float(groups[mode]["direction_active_pct"]) == 100
    with (tmp_path / "samples.csv").open() as f:
        shared = [r for r in csv.DictReader(f) if r["mode"] == "ag" and int(r["start_ns"]) == 3100000]
    assert len(shared) == 2 and all(r["index"] == "" for r in shared)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=start+1000 WHERE demangledName=4", "Incomplete overlap"),
        ("UPDATE GPU_METRICS SET value=0 WHERE metricId=5", "no directional NVLink traffic"),
        ("UPDATE GPU_METRICS SET value=0 WHERE metricId=8", "no directional NVLink traffic"),
        ("DELETE FROM GPU_METRICS WHERE metricId=2", "Invalid HBM/NVLink sample"),
        ("DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=2", "Missing or duplicate"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=2 WHERE demangledName=3", "Unexpected CTA geometry"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=4 WHERE demangledName=4", "Unexpected CTA geometry for ag"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET clusterX=2 WHERE demangledName=4", "Unexpected CTA geometry for rs"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET streamId=2 WHERE graphNodeId=2", "unordered compute"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=1 WHERE graphNodeId=2", "unordered compute"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=end+120000 WHERE graphNodeId=1", "unordered compute"),
    ],
)
def test_reject_bad_traces(tmp_path, change, error):
    path = _report(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute(change)
    result = _analyse(path)
    assert result.returncode != 0 and error in result.stderr


def _simplify(*args):
    return subprocess.run([sys.executable, SUITE / "simplify.py", *args], capture_output=True, text=True)


def test_simplify_all_variants_and_retries(tmp_path):
    nodes = []
    for variant in VARIANTS:
        for attempt in ("120000", "130000"):
            node = tmp_path / f"gb200/comm_influence_on_{variant}/dp32-ag1-rs1-20261226-{attempt}/node0"
            node.mkdir(parents=True)
            (node / "trace.nsys-rep").write_bytes(b"raw report")
            (node / "rank0.json").write_text("{}")
            nodes.append(node)
    result = _simplify(tmp_path, "--gpu", "32", "--ag-cta", "1", "--rs-cta", "1")
    assert result.returncode == 0, result.stderr
    with ZipFile(next(tmp_path.glob("*.zip"))) as archive:
        assert len(json.loads(archive.read("manifest.json"))["reports"]) == 2 * len(VARIANTS)
        assert archive.testzip() is None
        assert all(item.compress_type == ZIP_DEFLATED for item in archive.infolist())
    assert not list(tmp_path.rglob("*.sqlite"))
    assert _simplify(nodes[-1]).returncode == 0
    with ZipFile(next(nodes[-1].glob("*.zip"))) as archive:
        assert len(json.loads(archive.read("manifest.json"))["reports"]) == 1


def test_simplify_round_trip(tmp_path):
    relative = Path("gb200/comm_influence_on_gemm_more_wave/dp4-ag2-rs4-20261226-120000")
    source = tmp_path / "results"
    node = source / relative / "node0"
    node.mkdir(parents=True)
    trace = _report(node)
    assert _analyse(trace).returncode == 0
    (node / "trace.nsys-rep").write_bytes(b"raw report")
    (node / "extensions").mkdir()
    (node / "extensions/build.so").write_bytes(b"skip")
    for name in ("clocks.csv", "command.txt", "benchmark.log"):
        (node / name).write_text(name)
    other = node.with_name("node1")
    other.mkdir()
    (other / "rank2.json").write_text("{}")
    (other / "other.nsys-rep").write_bytes(b"second report")
    (node.parent.with_name("dp8-ag1-rs1-other") / "node0").mkdir(parents=True)
    package = tmp_path / "data.zip"
    result = _simplify("--results-root", source, "--gpu", "4", "--ag-cta", "2", "--rs-cta", "4", "-o", package)
    assert result.returncode == 0, result.stderr
    with ZipFile(package) as archive:
        names = archive.namelist()
        assert archive.read(str(relative / "node0/trace.nsys-rep")) == b"raw report"
        assert str(relative / "node1/rank2.json") in names
        assert len(json.loads(archive.read("manifest.json"))["reports"]) == 1
        assert not any(n.endswith((".sqlite", ".so", "samples.csv", "other.nsys-rep")) for n in names)
    assert _simplify(node.parent, "-o", package).returncode != 0
    all_nodes = tmp_path / "all.zip"
    assert _simplify(node.parent, "--nsys", "all", "-o", all_nodes).returncode == 0
    with ZipFile(all_nodes) as archive:
        assert str(relative / "node1/other.nsys-rep") in archive.namelist()

    # Stand in for Nsys export with the same SQLite fixture that produced the reference CSVs.
    nsys = tmp_path / "nsys"
    nsys.write_text(
        "#!/usr/bin/env bash\nset -eu\n[[ $1 == export && $2 == --type=sqlite && $3 == *GPU_METRICS* ]]\n"
        '[[ $(cat "$5") == "raw report" ]]\n'
        'echo "${4#--output=}" > "$0.out"\n'
        f'cp "{trace}" "${{4#--output=}}"\n'
    )
    nsys.chmod(0o755)
    result = _analyse(package, "--nsys-bin", nsys)
    assert result.returncode == 0, result.stderr
    dest = package.with_suffix("") / relative / "node0"
    for name in (
        "summary.csv",
        "groups.csv",
        "kernels.csv",
        "samples.csv",
        "clocks.csv",
        "benchmark.log",
        "command.txt",
    ):
        assert (dest / name).read_bytes() == (node / name).read_bytes()
    assert trace.is_file() and not Path((tmp_path / "nsys.out").read_text().strip()).exists()


def test_simplify_rejects_missing_inputs_and_unsafe_paths(tmp_path):
    run = tmp_path / "comm_influence_on_gemm/dp32-ag1-rs1-test"
    (run / "node0").mkdir(parents=True)
    (run / "node0/trace.sqlite").write_bytes(b"do not pack")
    package = tmp_path / "data.zip"
    assert _simplify(run, "-o", package).returncode != 0
    assert not package.exists()
    with ZipFile(package, "w") as archive:
        archive.writestr("../escape", "invalid")
    assert _analyse(package).returncode != 0
    assert not (tmp_path / "escape").exists() and not package.with_suffix("").exists()


@pytest.mark.parametrize("variant", VARIANTS)
def test_fake_pause_sweep(variant, monkeypatch):
    monkeypatch.delenv("RESULTS_ROOT", raising=False)
    monkeypatch.delenv("FSDP3_PERSISTENT_NCCL_LIB", raising=False)
    entry = FAKE / f"run_gb200_fake_comm_influence_on_{variant}.sh"
    options = ["--gpu", "32", "--nnode", "8", "--ag-cta", "2", "--rs-cta", "4"]
    env = dict(os.environ, MASTER_ADDR="localhost", NODE_RANK="0")
    result = subprocess.run(
        ["bash", entry, "--dry-run", *options], env=env, capture_output=True, text=True, check=True
    )
    assert "NCCL=persistent-fake-comm" in result.stdout and "CE AG" not in result.stdout
    assert "/nccl/nccl-2.32.3-persistent-fake-comm/build/lib/libnccl.so.2" in result.stdout
    cmd = shlex.split(result.stdout.splitlines()[-1])
    assert "--fake-comm" in cmd and "--ce-granularity-bytes" not in cmd
    assert cmd[cmd.index("--groups") + 1] == "5"
    assert "--export=none" not in cmd
    assert cmd[cmd.index("--fake-rank") + 1] == "all"
    assert any(arg.endswith("/gb200-hbm-nvlink.config") for arg in cmd)
    assert FAKE.name in cmd[cmd.index("--out") + 1]
    assert cmd[cmd.index("--rs-pause-position") + 1] == "after-stg"
    baseline = shlex.split(_launch(variant, *options).stdout.splitlines()[-1])
    for flag in ("--variant", "--ag-cta", "--rs-cta", "--ag-pause", "--rs-pause"):
        assert cmd[cmd.index(flag) + 1] == baseline[baseline.index(flag) + 1]


@pytest.mark.parametrize("bad", [("--ce-granularity", "0"), ("--rs-pause-position", "before-stg"), ("--stock-nccl",)])
def test_fake_rejects_real_only_options(bad):
    args = ["bash", FAKE / "suite.sh", "gemm", "--gpu", "4", "--dry-run", *bad]
    assert subprocess.run(args, capture_output=True).returncode == 2


@pytest.mark.parametrize("target", ["all", "0", "7"])
def test_fake_rank_global_selection(target: str) -> None:
    cmd = ["bash", str(FAKE / "suite.sh"), "gemm", "--gpu", "8", "--nnode", "2", "--dry-run", "--fake-rank", target]
    for node in ("0", "1"):
        env = dict(os.environ, MASTER_ADDR="localhost", NODE_RANK=node)
        output = subprocess.check_output(cmd, env=env, text=True)
        launch = shlex.split(output.splitlines()[-1])
        assert launch[launch.index("--fake-rank") + 1] == target
        assert "--nproc_per_node=4" in launch and "--ce-granularity-bytes" not in launch
    assert _launch("gemm", "--gpu", "8", "--fake-rank", target).returncode == 2


@pytest.mark.parametrize("target", ["-1", "4", "01", "0,1", "gpu0", "18446744073709551616"])
def test_fake_rank_invalid(target: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cmd = ["bash", str(FAKE / "suite.sh"), "gemm", "--gpu", "4", "--dry-run", "--fake-rank", target]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 2 and "--fake-rank" in result.stderr
    monkeypatch.syspath_prepend(str(FAKE))
    from fake_comm import resolve_fake_rank

    with pytest.raises(ValueError, match="global rank"):
        resolve_fake_rank(target, 4)


def test_fake_rank_worker_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(FAKE))
    from fake_comm import resolve_fake_rank

    monkeypatch.setenv("NCCL_MULTIMEM_FAKE_RANK", "-1")
    assert resolve_fake_rank("all", 4) is None
    with pytest.raises(ValueError, match="disagrees"):
        resolve_fake_rank("0", 4)
    monkeypatch.setenv("NCCL_MULTIMEM_FAKE_RANK", "7")
    assert resolve_fake_rank("7", 8) == 7
    with pytest.raises(ValueError, match="disagrees"):
        resolve_fake_rank("all", 8)


def test_fake_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(FAKE))
    from fake_comm import check_plan

    entry = bytearray(112)
    struct.pack_into("<III4xII", entry, 80, 1, 9, 0, 1234, 0)
    check_plan(bytes(entry), mode="rs", cycles=1234)
    with pytest.raises(RuntimeError, match="pause"):
        check_plan(bytes(entry), mode="rs", cycles=0)
    with pytest.raises(RuntimeError, match="Expected fake ag"):
        check_plan(bytes(entry), mode="ag", cycles=1234)
    for dtype, op in ((6, 0), (9, 4)):
        struct.pack_into("<III4xII", entry, 80, 1, dtype, op, 1234, 0)
        with pytest.raises(RuntimeError, match="Expected real rs BF16"):
            check_plan(bytes(entry), mode="rs", cycles=1234, is_fake=False)
    struct.pack_into("<III4xII", entry, 80, 0, 9, 0, 0, 0)
    check_plan(bytes(entry), mode="ag", cycles=0)


def test_fake_collective_guards(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(FAKE))
    from fake_comm import check_collective

    group = SimpleNamespace(size=lambda: 2)
    payload = torch.tensor([0x1000000, 0x1000001, 0x2000000, 0x2000001], dtype=torch.int32)
    ag = SimpleNamespace(op=None, recv=payload.view(torch.bfloat16))
    check_collective(ag, group)
    payload[-1] = 0
    with pytest.raises(RuntimeError, match="fake AG"):
        check_collective(ag, group)
    rs = SimpleNamespace(op="sum", recv=torch.full((8,), -1, dtype=torch.bfloat16))
    check_collective(rs, group)
    rs.recv[-1] = 3
    with pytest.raises(RuntimeError, match="Fake RS"):
        check_collective(rs, group)


@pytest.mark.parametrize("target", [0, 3])
def test_mixed_collective_guards(monkeypatch: pytest.MonkeyPatch, target: int) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(FAKE))
    from fake_comm import check_collective

    shards = torch.arange(1, 5, dtype=torch.bfloat16).repeat_interleave(8).view(4, 8)
    shards[target].view(torch.int32).copy_(torch.arange(4, dtype=torch.int32) ^ ((target + 1) << 24))
    ag = SimpleNamespace(op=None, recv=shards.flatten())
    group = Mock()
    group.size.return_value = 4
    for rank in range(4):
        group.rank.return_value = rank
        check_collective(ag, group, fake_rank=target)
        # Even destinations sum [1, 2, 1, 2], odd destinations sum [2, 3, 2, 3].
        expected = -1 if rank == target else (6, 10)[rank % 2]
        rs = SimpleNamespace(op="sum", recv=torch.full((8,), expected, dtype=torch.bfloat16))
        check_collective(rs, group, fake_rank=target)
        rs.recv[0] = 0
        with pytest.raises(RuntimeError, match="RS"):
            check_collective(rs, group, fake_rank=target)
    for sender in (target, (target + 1) % 4):
        corrupted = shards.clone()
        corrupted[sender, -1] = -1
        with pytest.raises(RuntimeError, match="AG"):
            check_collective(SimpleNamespace(op=None, recv=corrupted.flatten()), group, fake_rank=target)


@pytest.mark.parametrize(
    "version",
    ["persistent-multimem-ag-rs-v5-after-stg", "persistent-multimem-ag-rs-v6-fake", "persistent-fake-comm", None],
)
def test_fake_launch_checks_library_and_skips_ce(tmp_path: Path, version: str | None) -> None:
    env = _startup_env(tmp_path)
    repo = tmp_path / "bridge"
    relative = FAKE.relative_to(SUITE.parents[3])
    shutil.copytree(FAKE, repo / relative)
    _mcore_fixture(tmp_path / "megatron-lm")
    library = repo / "nccl/nccl-2.32.3-persistent-fake-comm/build/lib/libnccl.so.2"
    library.parent.mkdir(parents=True)
    library.write_text(FAKE_LIBRARY)
    if version is None:
        del env["FSDP3_PERSISTENT_NCCL_LIB"]
    else:
        library = Path(env["FSDP3_PERSISTENT_NCCL_LIB"])
        library.write_text(FAKE_LIBRARY.replace("persistent-fake-comm", version))
    cmd = ["bash", relative / "suite.sh", "rmsnorm", "--gpu", "4", "--pause", "0,512", "--report-only"]
    result = subprocess.run(cmd, env=dict(env, SKIP_IMPORT="1"), cwd=repo, capture_output=True, text=True, timeout=15)
    if version not in (None, "persistent-fake-comm"):
        assert result.returncode == 2 and "Expected persistent-fake-comm" in result.stdout
        assert "install-nccl-2.32.3-persistent-fake-comm.sh --arch sm_100 --host-test" in result.stdout
        assert not (tmp_path / "results/lock-0").exists()
    else:
        assert result.returncode == 0, result.stdout
        command = next((tmp_path / "results").rglob("command.txt")).read_text()
        assert f"FSDP3_PERSISTENT_NCCL_LIB={library}" in command
        assert "persistent_version=persistent-fake-comm" in command
        assert "persistent_launch=aligned" in command and "NCCL_MULTIMEM_SPECIALIZE=1" in command
        assert "NCCL_MULTIMEM_FAKE_COMM=1 rs_pause_site=after-xor" in command
        assert "NCCL_MULTIMEM_FAKE_RANK=-1" in command
        assert "--fake-comm" in command and "--ce-granularity-bytes" not in command


@pytest.mark.parametrize("supported", [False, True])
def test_mixed_launch_requires_rank_aware_library(tmp_path: Path, supported: bool) -> None:
    env = _startup_env(tmp_path)
    repo = tmp_path / "bridge"
    relative = FAKE.relative_to(SUITE.parents[3])
    shutil.copytree(FAKE, repo / relative)
    _mcore_fixture(tmp_path / "megatron-lm")
    marker = FAKE_LIBRARY if supported else FAKE_LIBRARY.replace("NCCL_MULTIMEM_FAKE_RANK", "")
    Path(env["FSDP3_PERSISTENT_NCCL_LIB"]).write_text(marker)
    cmd = ["bash", str(relative / "suite.sh"), "gemm", "--gpu", "4", "--fake-rank", "2", "--report-only"]
    result = subprocess.run(cmd, env=dict(env, SKIP_IMPORT="1"), cwd=repo, capture_output=True, text=True, timeout=15)
    if not supported:
        assert result.returncode == 2 and "lacks --fake-rank" in result.stdout
        assert not (tmp_path / "results/lock-0").exists()
        return
    assert result.returncode == 0, result.stdout
    command = next((tmp_path / "results").rglob("command.txt")).read_text()
    assert "NCCL_MULTIMEM_FAKE_RANK=2" in command and "--fake-rank 2" in command
    assert "v6-fake-rank2" in command


@pytest.mark.parametrize("role", ["Fake", "Real"])
def test_fake_bf16_preflight_and_generic_opt_out(tmp_path: Path, role: str) -> None:
    env = _startup_env(tmp_path)
    repo = tmp_path / "bridge"
    relative = FAKE.relative_to(SUITE.parents[3])
    shutil.copytree(FAKE, repo / relative)
    _mcore_fixture(tmp_path / "megatron-lm")
    # An older aligned library can advertise the NCCL parameter without specializing either role.
    library = Path(env["FSDP3_PERSISTENT_NCCL_LIB"])
    library.write_text(FAKE_LIBRARY.replace(f"_{role}_BF16", "") + " NCCL_MULTIMEM_SPECIALIZE")
    cmd = ["bash", str(relative / "suite.sh"), "gemm", "--gpu", "4", "--pause", "0", "--report-only"]
    result = subprocess.run(cmd, env=env, cwd=repo, capture_output=True, text=True, timeout=15)
    assert result.returncode == 2 and f"Missing {role} BF16 Plan" in result.stdout
    assert not (tmp_path / "results/lock-0").exists()
    env.update(NCCL_MULTIMEM_SPECIALIZE="0", SKIP_IMPORT="1")
    result = subprocess.run(cmd, env=env, cwd=repo, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout
    assert "NCCL_MULTIMEM_SPECIALIZE=0" in next((tmp_path / "results").rglob("command.txt")).read_text()


@pytest.mark.parametrize("specialized", [False, True])
def test_fake_analysis_separates_real_and_fake(tmp_path: Path, specialized: bool) -> None:
    trace = _report(tmp_path)
    for rank in (0, 1):
        path = tmp_path / f"rank{rank}.json"
        cfg = json.loads(path.read_text())
        cfg["rs_pause_position"] = "after-stg"
        if specialized:
            cfg["plan_specialized"] = True
        if rank == 0:
            cfg.update(comm_variant="v6-fake", rs_pause_site="after-xor")
        path.write_text(json.dumps(cfg))
    assert "inconsistent communication variant" in _analyse(trace).stderr
    cfg.update(comm_variant="v6-fake", rs_pause_site="after-xor")
    path.write_text(json.dumps(cfg))
    if specialized:
        with sqlite3.connect(trace) as db:
            db.execute("UPDATE StringIds SET value=value || '_Fake_BF16' WHERE id=4")
    result = _analyse(trace)
    assert result.returncode == 0, result.stderr
    for name in ("kernels", "groups", "samples", "summary"):
        with (tmp_path / f"{name}.csv").open() as stream:
            assert {row["comm_variant"] for row in csv.DictReader(stream)} == {"v6-fake"}
    cfg["plan_specialized"] = not specialized
    path.write_text(json.dumps(cfg))
    assert "Inconsistent V6 Plan specialization" in _analyse(trace).stderr


def _set_mixed_plan_kernels(trace: Path, target: int) -> None:
    with sqlite3.connect(trace) as db:
        db.execute("INSERT INTO StringIds VALUES (6,'ncclSymkDevKernel_Persistent_Multimem_Plan_Real')")
        db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=6 WHERE demangledName=4 AND deviceId!=?", (target,)
        )


@pytest.mark.parametrize("target", [0, 1, 3])
@pytest.mark.parametrize("specialized", [False, True])
def test_mixed_rank_analysis(tmp_path: Path, target: int, specialized: bool) -> None:
    # Only ranks 0 and 1 are profiled. The fake rank can be on a different node.
    trace = _report(tmp_path)
    _set_mixed_plan_kernels(trace, target)
    for rank in (0, 1):
        path = tmp_path / f"rank{rank}.json"
        cfg = json.loads(path.read_text())
        cfg.update(
            comm_variant="v6-mixed",
            fake_rank=target,
            rank_is_fake=rank == target,
            rs_pause_position="after-stg",
            rs_pause_site="after-xor" if rank == target else "after-stg",
        )
        if specialized:
            cfg["plan_specialized"] = True
        path.write_text(json.dumps(cfg))
    if specialized:
        assert "kernel disagrees" in _analyse(trace).stderr
        with sqlite3.connect(trace) as db:
            for name_id, role in ((4, "Fake"), (6, "Real")):
                name = f"void ncclSymkDevKernel_Persistent_Multimem_Plan_{role}_BF16<...>(...)"
                db.execute("UPDATE StringIds SET value=? WHERE id=?", (name, name_id))
    result = _analyse(trace)
    assert result.returncode == 0, result.stderr
    for name in ("kernels", "groups", "samples", "summary"):
        with (tmp_path / f"{name}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert {row["comm_variant"] for row in rows} == {"v6-mixed"}
        assert {row["fake_rank"] for row in rows} == {str(target)}
        assert {row["plan_specialized"] for row in rows} == {str(specialized)}
        for row in rows:
            fake = int(row["rank"]) == target
            assert row["rank_is_fake"] == str(fake)
            assert row["rs_pause_site"] == ("after-xor" if fake else "after-stg")
    with sqlite3.connect(trace) as db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=4 WHERE demangledName=6")
    assert "kernel disagrees" in _analyse(trace).stderr
    cfg["fake_rank"] = (target + 1) % 4
    path.write_text(json.dumps(cfg))
    assert "Inconsistent V6" in _analyse(trace).stderr


def test_h800_fake_rank_forwarded() -> None:
    output = subprocess.check_output(
        ["bash", FAKE / "h800.sbatch", "--dry-run", "profile-margin1", "--fake-rank", "3"], text=True
    )
    assert output.count("--fake-comm --fake-rank 3") == 4


@pytest.mark.parametrize("phase", ["profile", "profile-margin1"])
def test_h800_fake_matrix(phase, monkeypatch):
    for key in ("NCCL_PREFIX", "FSDP3_PERSISTENT_NCCL_LIB", "NNODES", "RESULTS_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NVTE_EXT_MARGIN_SM", "9")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    output = subprocess.check_output(["bash", FAKE / "h800.sbatch", "--dry-run", phase], text=True)
    commands = [shlex.split(line) for line in output.splitlines() if "torch.distributed.run" in line]
    assert [c[c.index("--variant") + 1] for c in commands] == [
        "gemm_with_margin",
        "gemm_more_wave_with_margin",
        "rmsnorm",
        "rmsnorm_hidden",
    ]
    assert output.count("nccl-2.32.3-persistent-fake-comm/build-sm_90/lib/libnccl.so.2") == 4
    assert output.count("GEMM margin=1 RMSNorm margin=1") == 2
    assert output.count("RMSNorm margin=1") == 4 and output.count("target=131 SM") == 4
    assert "1800 MHz" not in output
    for cmd in commands:
        assert "--fake-comm" in cmd and cmd[cmd.index("--platform") + 1] == "h800"
        assert "--gpu-metrics-devices=cuda-visible" in cmd and "--export=none" in cmd
        assert any(arg.endswith("/h800-user-data.config") for arg in cmd)
        assert "/h800/comm_influence_on_" in cmd[cmd.index("--out") + 1]
        for mode in ("ag", "rs"):
            pauses = cmd[cmd.index(f"--{mode}-pause") + 1]
            short = "0,512,1024,1536,3072" if mode == "ag" else "0,1024,2048,2560,3072"
            assert pauses == (short if phase == "profile" else "0") + ",4096,8192,16384"


def test_h800_fake_single_node_and_overrides():
    cmd = ["bash", FAKE / "suite.sh", "h800", "rmsnorm", "--gpu", "4", "--nnode", "1", "--dry-run"]
    result = subprocess.check_output(cmd, text=True)
    assert "fake AG(0,512,1024,2048,4096,8192,16384)" in result
    assert "fake RS(0,256,512,1024,2048,4096,8192,16384)" in result
    custom = subprocess.check_output([*cmd, "--cta", "2", "--ag-pause", "0,1", "--rs-pause", "0,42"], text=True)
    assert "fake AG(0,1) -> fake RS(0,42)" in custom and "RMSNorm margin=1" in custom
    for args in (["--gpu", "16"], ["--nnode", "2"], ["--rs-pause-position", "before-stg"]):
        assert subprocess.run([*cmd, *args], capture_output=True).returncode == 2
    assert subprocess.run([*cmd[:3], "gemm_more_wave", *cmd[4:]], capture_output=True).returncode == 2


def test_h800_fake_worker(benchmark, monkeypatch):
    args = SimpleNamespace(platform="h800", variant="gemm_with_margin", ag_cta=2, rs_cta=1, fake_comm=True)
    props = SimpleNamespace(name="NVIDIA H800", multi_processor_count=132, major=9, minor=0)
    for direction in ("FWD", "BWD"):
        monkeypatch.setenv(f"NVTE_{direction}_LAYERNORM_SM_MARGIN", "1")
    assert benchmark._validate_platform(args, props, 8) == 1
    for variant, n in (("gemm_with_margin", 17408), ("gemm_more_wave_with_margin", 6144)):
        assert benchmark._workload(variant, 0, "cuda:0", rmsnorm_margin=1)[0] == (4096, n, 5120)
    monkeypatch.setenv("NVTE_FWD_LAYERNORM_SM_MARGIN", "2")
    with pytest.raises(ValueError, match="MARGIN=1"):
        benchmark._validate_platform(args, props, 8)
    monkeypatch.setattr(benchmark.subprocess, "check_output", lambda *a, **kw: "1575")
    assert benchmark._clock("device", platform="h800") == 1575
    with pytest.raises(RuntimeError, match="clock"):
        benchmark._clock("device", platform="gb200")


@pytest.mark.parametrize("target", [None, 2])
def test_h800_fake_metrics_and_archive(tmp_path: Path, target: int | None) -> None:
    node = tmp_path / "h800/comm_influence_on_gemm_more_wave_with_margin/dp4-ag2-rs4-123/node0"
    node.mkdir(parents=True)
    trace = _report(node, ranks=4)
    if target is not None:
        _set_mixed_plan_kernels(trace, target)
    _add_native_rates(trace)
    for path in node.glob("rank*.json"):
        cfg = json.loads(path.read_text())
        cfg.update(
            platform="h800",
            variant="gemm_more_wave_with_margin",
            sm_count=132,
            clock_policy="observed",
            comm_variant="v6-fake",
            rs_pause_site="after-xor",
            rs_pause_position="after-stg",
            gemm_margin="1",
            gemm_sm_target=131,
            rmsnorm_fwd_margin=1,
            rmsnorm_bwd_margin=1,
        )
        if target is not None:
            cfg.update(
                comm_variant="v6-mixed",
                fake_rank=target,
                rank_is_fake=cfg["rank"] == target,
                rs_pause_site="after-xor" if cfg["rank"] == target else "after-stg",
            )
        path.write_text(json.dumps(cfg))
    with sqlite3.connect(trace) as db:
        db.execute("DELETE FROM GPU_METRICS WHERE metricId IN (0,3,4)")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET streamId=2 WHERE graphNodeId=2 AND correlationId>1")
    result = _analyse(trace)
    assert result.returncode == 0, result.stderr
    with (node / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16 and {r["platform"] for r in rows} == {"h800"}
    assert "c2c_rx_user_gbps" not in rows[0] and "dram_total_pct_of_nominal" not in rows[0]
    assert all(r["gemm_sm_target"] == "131" and not r["waves_model"] for r in rows)
    assert float(rows[0]["dram_total_gbps"]) == 400
    with sqlite3.connect(trace) as db:
        db.execute("DELETE FROM GPU_METRICS WHERE typeId=256 AND metricId=5")
    assert "Invalid HBM/NVLink sample" in _analyse(trace).stderr
    (node / "trace.nsys-rep").write_bytes(b"fixture")
    assert _simplify(tmp_path).returncode == 0
    with ZipFile(next(tmp_path.glob("h800-*.zip"))) as archive:
        assert json.loads(archive.read("manifest.json"))["reports"] == [
            (node / "trace.nsys-rep").relative_to(tmp_path).as_posix()
        ]
