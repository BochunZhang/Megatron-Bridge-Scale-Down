# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib.util
import shlex
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "gb200" / "nvls-collective-gemm-background"
RMSNORM_EXAMPLE = EXAMPLE.with_name("nvls-collective-rmsnorm-background")
_SPEC = importlib.util.spec_from_file_location("gb200_nvls_check_devices", EXAMPLE / "check_devices.py")
assert _SPEC is not None and _SPEC.loader is not None
check_devices = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check_devices)


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    spec = importlib.util.spec_from_file_location("gb200_nvls_gemm_background", EXAMPLE / "benchmark.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_dry_run_splits_gpus_across_hosts_and_forwards_green_requests(monkeypatch):
    monkeypatch.setenv("RUN_TIME", "20261201-123456")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth0")
    result = subprocess.run(
        [
            "bash",
            str(EXAMPLE / "run_benchmark.sh"),
            "--dry-run",
            "--gpus",
            "6",
            "--nnodes",
            "2",
            "--node-rank",
            "1",
            "--master-addr",
            "node0.example",
            "--master-port",
            "29500",
            "--profile-ranks",
            "4",
            "--size-mib",
            "1023",
            "--gemm",
            "--green-ag",
            "--green-rs",
            "16",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    _, clocks, launch = map(shlex.split, result.stdout.splitlines())
    assert clocks == ["nvidia-smi", "-i", "0,1,2", "--reset-gpu-clocks"]
    assert "--nproc_per_node=3" in launch
    assert "--nnodes=2" in launch
    wrapper = launch.index(str(EXAMPLE / "profile_rank.sh"))
    assert launch[wrapper + 1] == "4"
    assert launch[wrapper + 4] == "0,1,2"
    assert launch[launch.index("--gpus") + 1] == "6"
    case_dir = Path(launch[launch.index("--output-dir") + 1])
    assert case_dir.parent.name.startswith("ag-rs-")
    green = launch.index("--green-ag")
    assert launch[green : green + 3] == ["--green-ag", "--green-rs", "16"]


@pytest.mark.unit
def test_direct_hopper_metrics_dry_run_skips_clock_reset():
    output = subprocess.check_output(
        [
            "bash",
            str(EXAMPLE / "run_benchmark.sh"),
            "--dry-run",
            "--metrics-set",
            "gh100",
            "--gemm",
            "--nnodes",
            "1",
            "--node-rank",
            "0",
        ],
        text=True,
    )
    assert "--gpu-metrics-set=gh100" in shlex.split(output)
    assert "--reset-gpu-clocks" not in output


@pytest.mark.unit
@pytest.mark.parametrize("skip_clock_reset", ["true", "false"], ids=["hopper", "blackwell"])
def test_direct_capture_respects_preflight_clock_reset_flag(monkeypatch, tmp_path, skip_clock_reset):
    commands = {
        "uv": f"echo 'GPU_PREFLIGHT 20261201-123456 1,3 GPU-aaaa,GPU-bbbb {skip_clock_reset}'",
        "nvidia-smi": 'echo "$*"',
        "nsys": """\
if [ "$1" = --version ]; then
    echo fake-nsys
    exit 0
fi
for arg; do
    case "$arg" in
        --output=*) echo fake-report >"${arg#--output=}.nsys-rep"; exit 0 ;;
    esac
done
exit 1
""",
    }
    for name, body in commands.items():
        tool = tmp_path / name
        tool.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    log_root = tmp_path / "results"
    subprocess.run(
        [
            "bash",
            str(EXAMPLE / "run_benchmark.sh"),
            "--gpus",
            "2",
            "--nnodes",
            "1",
            "--node-rank",
            "0",
            "--gemm",
            "--no-ag",
            "--no-rs",
            "--metrics-set",
            "custom-metrics",
            "--nsys",
            str(tmp_path / "nsys"),
            "--log-dir",
            str(log_root),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    (case_dir,) = log_root.iterdir()
    assert next(case_dir.glob("*.nsys-rep")).read_text(encoding="utf-8") == "fake-report\n"
    clock_log = case_dir / "clock-reset.log"
    if skip_clock_reset == "true":
        assert not clock_log.exists()
    else:
        assert clock_log.read_text(encoding="utf-8") == "-i 1,3 --reset-gpu-clocks\n"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("flags", "ag_kernel", "library"),
    [
        pytest.param(["--tma-ag", "--no-rs"], "AllGather_TmaSTMC", None, id="ag-only"),
        pytest.param(
            ["--tma-rs", "--no-ag"],
            "AllGather_STMC",
            "nccl/nccl-2.32.3-rs-tma-store/build/lib/libnccl.so.2",
            id="rs-only",
        ),
        pytest.param(
            ["--tma-ag", "--tma-rs", "--cuda-graph", "--nccl-lib", "custom/libnccl.so.2"],
            "AllGather_TmaSTMC",
            "custom/libnccl.so.2",
            id="both-with-custom-library",
        ),
        pytest.param(
            ["--copy-engine", "--tma-rs"],
            None,
            "nccl/nccl-2.32.3-rs-tma-store/build/lib/libnccl.so.2",
            id="copy-engine-and-rs",
        ),
    ],
)
def test_tma_flags_select_nccl_kernel_and_library(monkeypatch, flags, ag_kernel, library):
    for name in ("LD_PRELOAD", "NCCL_LIB"):
        monkeypatch.delenv(name, raising=False)
    result = subprocess.run(
        [
            "bash",
            str(EXAMPLE / "run_benchmark.sh"),
            "--dry-run",
            "--gpus",
            "4",
            "--nnodes",
            "1",
            "--node-rank",
            "0",
            "--no-gemm",
            *flags,
        ],
        cwd=EXAMPLE.parents[2],
        check=True,
        capture_output=True,
        text=True,
    )
    launch = shlex.split(result.stdout.splitlines()[-1])
    sym_kernel = "reducescatter:ReduceScatter_LDMC"
    if ag_kernel is not None:
        sym_kernel = f"allgather:{ag_kernel};{sym_kernel}"
    assert f"NCCL_SYM_KERNEL={sym_kernel}" in launch
    assert f"NCCL_SYM_TMA_ENABLE={int('--tma-ag' in flags)}" in launch
    assert ("--nccl-lib" in launch) == (library is not None)
    if library is not None:
        path = str(EXAMPLE.parents[2] / library)
        assert f"LD_PRELOAD={path}" in launch
        assert launch[launch.index("--nccl-lib") + 1] == path
    name = Path(launch[launch.index("--output-dir") + 1]).name
    for flag in ("--tma-ag", "--tma-rs"):
        assert (flag in launch) == (flag in flags) == (flag[1:] in name)


@pytest.mark.unit
@pytest.mark.parametrize("flags", [("--tma-ag", "--copy-engine"), ("--tma-ag", "--no-ag"), ("--tma-rs", "--no-rs")])
def test_tma_flags_reject_incompatible_collectives(flags):
    result = subprocess.run(
        ["bash", str(EXAMPLE / "run_benchmark.sh"), "--dry-run", *flags], capture_output=True, text=True
    )
    assert result.returncode == 1
    assert flags[0] in result.stderr


@pytest.mark.unit
def test_tma_measurement_checks_nccl_version_and_routing(benchmark, tmp_path):
    path = tmp_path / "nccl.log"
    path.write_text("NCCL INFO NCCL version 2.32.3+cuda13.0\n", encoding="utf-8")
    assert not benchmark._uses_rs_tma_store(path)
    log = (
        "NCCL INFO NCCL version 2.32.3-rs-tma-store+cuda13.0\n"
        "NCCL INFO AllGather [Symmetric]: 262144 Bytes -> Kernel AllGather_TmaSTMC nchannels 1 nthreads 512 nWorks 1\n"
        "NCCL INFO ReduceScatter [Symmetric]: 262144 Bytes -> Kernel ReduceScatter_LDMC nchannels 1 nthreads 512 nWorks 1\n"
    )
    path.write_text(log, encoding="utf-8")
    assert benchmark._uses_rs_tma_store(path)
    expected = {"AllGather": "Symmetric/AllGather_TmaSTMC", "ReduceScatter": "Symmetric/ReduceScatter_LDMC"}
    benchmark._validate_nccl_routing(path, expected=expected, shard_bytes=262144)
    path.write_text(log.replace("AllGather_TmaSTMC", "AllGather_STMC"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="AllGather_STMC"):
        benchmark._validate_nccl_routing(path, expected=expected, shard_bytes=262144)


@pytest.mark.unit
def test_nccl_routing_checks_measured_launches_after_ep_bootstrap(benchmark, tmp_path):
    path = tmp_path / "nccl.log"
    path.write_text("NCCL INFO AllGather: 256 Bytes -> Algo Ring proto Simple\n", encoding="utf-8")
    start_offset = path.stat().st_size
    with path.open("a", encoding="utf-8") as log:
        log.write(
            "NCCL INFO AllGather [Symmetric]: 262144 Bytes -> Kernel AllGather_STMC\n"
            "NCCL INFO ReduceScatter [Symmetric]: 262144 Bytes -> Kernel ReduceScatter_LDMC\n"
        )
    expected = {"AllGather": "Symmetric/AllGather_STMC", "ReduceScatter": "Symmetric/ReduceScatter_LDMC"}
    benchmark._validate_nccl_routing(path, expected=expected, shard_bytes=262144, start_offset=start_offset)

    with path.open("a", encoding="utf-8") as log:
        log.write("NCCL INFO AllGather: 262144 Bytes -> Algo Ring proto Simple\n")
    with pytest.raises(RuntimeError, match="Ring/Simple"):
        benchmark._validate_nccl_routing(path, expected=expected, shard_bytes=262144, start_offset=start_offset)


@pytest.mark.unit
def test_nccl_routing_checks_fixed_communication_ctas(benchmark, tmp_path):
    path = tmp_path / "nccl.log"
    options = {
        "expected": {"AllGather": "Symmetric/AllGather_STMC"},
        "shard_bytes": 262144,
        "expected_ctas": {"AllGather": 3},
    }
    log = "NCCL INFO AllGather [Symmetric]: 262144 Bytes -> Kernel AllGather_STMC nchannels 3 nthreads 512 nWorks 1\n"
    path.write_text(log, encoding="utf-8")
    benchmark._validate_nccl_routing(path, **options)
    path.write_text(log.replace("nchannels 3", "nchannels 2"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Expected 3 CTAs for AllGather"):
        benchmark._validate_nccl_routing(path, **options)


@pytest.mark.unit
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("compute", ["gemm", "rmsnorm"])
def test_tma_trace_uses_collective_kernel_names_and_rs_marker(monkeypatch, graph, compute):
    spec = importlib.util.spec_from_file_location("gb200_nvls_gemm_analyse", EXAMPLE / "analyse_nsys.py")
    assert spec is not None and spec.loader is not None
    analyse = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyse)
    compute_count = int(compute == "rmsnorm")
    prefix = f"nvls-{compute}"
    ag = f"{prefix}-graph/0/0/{compute_count}" if graph else f"{prefix}/0/0/ag"
    rs = ag if graph else f"{prefix}/0/0/rs"
    records = [
        (ag, 10, 20, 1, 0, 1, "ncclSymkDevKernel_AllGather_TmaSTMC", 1, 0, 0, 1),
        (rs, 15, 25, 1, 0, 2, "ncclSymkDevKernel_ReduceScatter_LDMC_sum_bf16", 1, 0, 0, 1 if graph else 2),
    ]
    if compute_count:
        label = ag if graph else f"{prefix}/0/0/rmsnorm/0"
        records.append((label, 18, 24, 1, 0, 3, "rmsnorm_fwd_tuned_kernel", 1, 0, 0, 1 if graph else 3))
    if graph:
        records = [(*record, 1, node) for node, record in enumerate(records, start=1)]
    monkeypatch.setattr(analyse, "_activity_records", Mock(return_value=records))
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE NVTX_EVENTS (text, textId, end)")
        db.execute("CREATE TABLE StringIds (id, value)")
        db.executemany(
            "INSERT INTO NVTX_EVENTS VALUES (?, NULL, 99)",
            [(label,) for label in {f"{prefix}-rs-tma-store", *(record[0] for record in records)}],
        )
        kernels, graph_count, shard, _, _, rs_tma_store = analyse._kernels(db, compute=compute)
    assert rs_tma_store
    assert graph_count == (compute_count if graph else None)
    assert analyse._ag_transport(kernels, ag_shard_bytes=shard) == "tma-stmc"
    rows, windows, overlap_errors = analyse._rounds(
        kernels,
        ranks=1,
        rank_offset=0,
        round_count=1,
        payload=1 << 20,
        collectives=("ag", "rs"),
        compute_count=compute_count,
        graph_replay=graph,
        ag_shard_bytes=shard,
        compute=compute,
    )
    assert rows[0]["rs_overlap_ag_pct"] == 50
    if compute_count:
        assert rows[0]["rmsnorm_active_ns"] == 6
        assert rows[0]["rs_overlap_rmsnorm_pct"] == 60
        assert windows[0, 0, "ag_rs_rmsnorm"] == [(18, 20)]
    assert not overlap_errors


@pytest.mark.unit
@pytest.mark.parametrize("offset, overlap_ns", [(0, 8), (40, 0)], ids=["partial", "serialized"])
def test_background_gemm_trace_measures_foreground_overlap(monkeypatch, offset, overlap_ns):
    spec = importlib.util.spec_from_file_location("gb200_nvls_gemm_analyse", EXAMPLE / "analyse_nsys.py")
    assert spec is not None and spec.loader is not None
    analyse = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyse)
    records = [
        ("nvls-gemm/0/0/gemm/0", 10, 20, 1, 0, 1, "gemm_kernel", 1, 0, 0, 1),
        ("nvls-gemm/0/0/gemm/1", 27, 32, 1, 0, 1, "gemm_kernel", 1, 0, 0, 2),
        ("nvls-gemm/0/0/background_gemm/0", 12 + offset, 16 + offset, 1, 0, 2, "gemm_kernel", 1, 0, 0, 3),
        ("nvls-gemm/0/0/background_gemm/1", 19 + offset, 30 + offset, 1, 0, 2, "gemm_kernel", 1, 0, 0, 4),
    ]
    monkeypatch.setattr(analyse, "_activity_records", Mock(return_value=records))
    kernels, shard = analyse._eager_kernels(None, [record[0] for record in records], compute="gemm")
    rows, windows, overlap_errors = analyse._rounds(
        kernels,
        ranks=1,
        rank_offset=0,
        round_count=1,
        payload=0,
        collectives=(),
        compute_count=2,
        graph_replay=False,
        ag_shard_bytes=shard,
        background_gemm_count=2,
    )
    assert not overlap_errors
    assert rows[0]["gemm_active_ns"] == 15
    assert rows[0]["background_gemm_active_ns"] == 15
    assert rows[0]["background_gemm_start_ns"] == 12 + offset
    assert rows[0]["background_gemm_end_ns"] == 30 + offset
    assert rows[0]["gemm_overlap_background_gemm_ns"] == overlap_ns
    assert rows[0]["gemm_overlap_background_gemm_pct"] == pytest.approx(overlap_ns / 15 * 100)
    assert windows[0, 0, "gemm_background_gemm"] == ([(12, 16), (19, 20), (27, 30)] if overlap_ns else [])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("suite", "gpus", "metrics_set", "compute", "shape"),
    [
        pytest.param(
            EXAMPLE / "run_gb200_gemm_influnce_on_large_flow.sh",
            4,
            f"file:{EXAMPLE / 'gb200-hbm-nvlink.config'}",
            "gemm",
            "4096,8192,7168",
            id="gb200-4gpu",
        ),
        pytest.param(
            RMSNORM_EXAMPLE / "run_gb200_rmsnorm_influence_on_large_flow.sh",
            4,
            f"file:{EXAMPLE / 'gb200-hbm-nvlink.config'}",
            "rmsnorm",
            None,
            id="gb200-rmsnorm",
        ),
        pytest.param(EXAMPLE / "run_hopper_8gpu.sh", 8, "gh100", "gemm", "4096,8192,7168", id="hopper-8gpu"),
    ],
)
@pytest.mark.parametrize("log_dir", [None, "bench logs"], ids=["default-root", "custom-root"])
def test_large_flow_suite_writes_numbered_outputs(
    monkeypatch, tmp_path, suite, gpus, metrics_set, compute, shape, log_dir
):
    monkeypatch.setenv("RUN_TIME", "20261201-123456")
    monkeypatch.setenv("NNODES", "2")
    monkeypatch.setenv("NODE_RANK", "1")
    command = ["bash", str(suite), "--dry-run"]
    if log_dir is None:
        output_suite = suite.stem.replace("run_gb200_", f"run_gb200_{gpus}gpu_")
        log_root = EXAMPLE.parents[2] / "results" / "gb200" / suite.parent.name / output_suite
    else:
        command.extend(["--log-dir", log_dir])
        log_root = tmp_path / log_dir
    log_root_exists = log_root.exists()
    result = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    assert [cmd[0] for cmd in commands if cmd and cmd[0].isdigit()] == [f"{i:02d}" for i in range(1, 14)]
    launches = [cmd for cmd in commands if any(Path(arg).name == "benchmark.py" for arg in cmd)]
    assert sum("--reset-gpu-clocks" in cmd for cmd in commands) == (len(launches) if gpus == 4 else 0)
    enable = f"--{compute}"
    delay_compute = f"--delay-{compute}"
    expected_cases = [
        {f"--no-{compute}"},
        {enable, "--no-ag", "--no-rs"},
        {enable},
        {enable, "--cuda-graph"},
        {enable, "--no-rs"},
        {enable, "--no-rs", "--delay-ag"},
        {enable, "--no-rs", delay_compute},
        {enable, "--no-ag"},
        {enable, "--no-ag", "--delay-rs"},
        {enable, "--no-ag", delay_compute},
        {enable, "--green-ag", "--green-rs"},
        {enable, "--no-ag", "--no-rs", "--green-ag", "--green-rs"},
        {enable, delay_compute},
    ]
    shared_flags = set().union(*expected_cases)
    case_dirs = set()
    for number, (launch, expected) in enumerate(zip(launches, expected_cases, strict=True), start=1):
        assert set(launch) & shared_flags == expected
        assert f"--nproc_per_node={gpus}" in launch and "--standalone" in launch
        assert launch[launch.index("--gpus") + 1] == str(gpus)
        assert f"--gpu-metrics-devices={','.join(map(str, range(gpus)))}" in launch
        metric_file = next(
            value.removeprefix("--gpu-metrics-set=") for value in launch if value.startswith("--gpu-metrics-set=")
        )
        if metrics_set.startswith("file:"):
            assert Path(metric_file.removeprefix("file:")).resolve() == Path(metrics_set.removeprefix("file:"))
        else:
            assert metric_file == metrics_set
        assert launch[launch.index("--size-mib") + 1] == "1024"
        assert launch[launch.index(f"--{compute}-count") + 1] == "20"
        worker = next(Path(arg) for arg in launch if Path(arg).name == "benchmark.py")
        assert worker.resolve().parent == suite.parent
        if shape is None:
            assert "--gemm-shape" not in launch
        else:
            assert launch[launch.index("--gemm-shape") + 1] == shape
        assert ("--green-lib" in launch) == ("--green-ag" in expected)
        for delay in ("--delay-ag", "--delay-rs", delay_compute):
            if delay in launch:
                assert launch[launch.index(delay) + 1] == "10"
        case_dir = Path(launch[launch.index("--output-dir") + 1])
        assert case_dir.parent == log_root
        assert case_dir.name.startswith(f"{number:02d}-")
        assert case_dir.name.endswith(f"-gpu{gpus}-261201-123456")
        report_name = f"{case_dir.name}-node0"
        assert f"--output={case_dir / report_name}" in launch
        assert launch[launch.index("--case-name") + 1] == report_name
        case_dirs.add(case_dir)
    assert len(case_dirs) == 13
    assert log_root.exists() == log_root_exists


@pytest.mark.unit
@pytest.mark.parametrize(
    ("options", "case_ids", "background_count"),
    [
        pytest.param((), ("01", "02"), "20", id="matched-pair"),
        pytest.param(("--case-id", "02", "--background-gemm-count", "32"), ("02",), "32", id="single-case"),
    ],
)
def test_tp4_gemm_suite_keeps_the_same_foreground(monkeypatch, tmp_path, options, case_ids, background_count):
    monkeypatch.setenv("RUN_TIME", "20261201-123456")
    launcher = EXAMPLE / "run_gb200_gemm_influence_on_tp4_gemm.sh"
    log_root = tmp_path / "bench logs"
    result = subprocess.run(
        ["bash", str(launcher), "--dry-run", "--log-dir", str(log_root), "--gemm-count", "18", *options],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    launches = [cmd for cmd in commands if str(EXAMPLE / "benchmark.py") in cmd]
    assert tuple(cmd[0] for cmd in commands if cmd and cmd[0].isdigit()) == case_ids
    for case_id, launch in zip(case_ids, launches, strict=True):
        assert {"--gemm", "--no-ag", "--no-rs"}.issubset(launch)
        assert "--cuda-graph" not in launch
        assert launch[launch.index("--gemm-shape") + 1] == "4096,2048,7168"
        assert launch[launch.index("--gemm-count") + 1] == "18"
        output_dir = Path(launch[launch.index("--output-dir") + 1])
        assert output_dir.parent == log_root
        assert output_dir.name.startswith(f"{case_id}-gemm-only-gemms18-")
        if case_id == "01":
            assert "--background-gemm-count" not in launch
            assert "full-background-gemms" not in output_dir.name
        else:
            assert launch[launch.index("--background-gemm-count") + 1] == background_count
            assert f"-full-background-gemms{background_count}-" in output_dir.name
    assert not log_root.exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("script_name", "case_id"),
    [
        ("run_gb200_gemm_influnce_on_large_flow.sh", "13"),
        ("run_hopper_8gpu.sh", "08"),
        ("run_gb200_tma_influnce_on_large_flow.sh", "09"),
        ("run_gb200_tma_rs_store_influnce_on_large_flow.sh", "05"),
        ("run_hopper_8gpu_tma.sh", "05"),
        ("run_gb200_ce_influnce_on_large_flow.sh", "05"),
        ("run_hopper_8gpu_ce.sh", "03"),
    ],
)
def test_large_flow_suite_runs_only_selected_case(monkeypatch, tmp_path, script_name, case_id):
    monkeypatch.setenv("RUN_TIME", "20261201-123456")
    command = ["bash", str(EXAMPLE / script_name), "--dry-run", "--log-dir", "bench logs"]
    full_run = subprocess.check_output(command, cwd=tmp_path, text=True)
    single_run = subprocess.check_output([*command, "--case-id", case_id], cwd=tmp_path, text=True)
    commands = [shlex.split(line) for line in single_run.splitlines()]
    assert [cmd[0] for cmd in commands if cmd and cmd[0].isdigit()] == [case_id]
    assert sum(str(EXAMPLE / "benchmark.py") in cmd for cmd in commands) == 1
    assert single_run in full_run
    assert not (tmp_path / "bench logs").exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("suite", "case_id", "gpu_flag", "local_gpus", "host_args", "rendezvous"),
    [
        ("gemm", "05", "--gpus", 8, (), ("--standalone",)),
        ("tma", "09", "--gpu", 8, (), ("--standalone",)),
        ("tma_rs_store", "05", "--gpus", 8, (), ("--standalone",)),
        (
            "ce",
            "05",
            "--gpus",
            4,
            ("--nnodes", "2", "--node-rank", "1", "--master-addr", "node0.example", "--master-port", "29700"),
            ("--nnodes=2", "--node_rank=1", "--master_addr=node0.example", "--master_port=29701"),
        ),
    ],
)
def test_gb200_large_flow_suites_forward_gpu_count(
    monkeypatch, suite, case_id, gpu_flag, local_gpus, host_args, rendezvous
):
    monkeypatch.setenv("RUN_TIME", "20261201-123456")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth0")
    script = EXAMPLE / f"run_gb200_{suite}_influnce_on_large_flow.sh"
    result = subprocess.run(
        ["bash", str(script), gpu_flag, "8", *host_args, "--dry-run", "--case-id", case_id],
        check=True,
        capture_output=True,
        text=True,
    )
    launch = shlex.split(result.stdout.splitlines()[-1])
    assert set(rendezvous).issubset(launch)
    assert f"--nproc_per_node={local_gpus}" in launch
    assert f"--gpu-metrics-devices={','.join(map(str, range(local_gpus)))}" in launch
    assert launch[launch.index("--gpus") + 1] == "8"
    assert "-gpu8-" in launch[launch.index("--case-name") + 1]
    case_dir = Path(launch[launch.index("--output-dir") + 1])
    assert f"run_gb200_8gpu_{suite}_influnce_on_large_flow" in case_dir.parts


@pytest.mark.unit
@pytest.mark.parametrize(
    ("case_arg", "error"),
    [
        ([], "--case-id needs two digits"),
        (["5"], "--case-id needs two digits"),
        (["ab"], "--case-id needs two digits"),
        (["00"], "--case-id must be between 01 and 05"),
        (["06"], "--case-id must be between 01 and 05"),
    ],
)
def test_large_flow_suite_rejects_invalid_case_id(case_arg, error):
    script = EXAMPLE / "run_hopper_8gpu_tma.sh"
    result = subprocess.run(["bash", str(script), "--dry-run", "--case-id", *case_arg], capture_output=True, text=True)
    assert result.returncode == 1
    assert error in result.stderr
    assert not result.stdout


@pytest.mark.unit
@pytest.mark.parametrize(
    ("platform", "gpus", "build", "suite", "transport_flag"),
    [
        ("gb200", 4, "build", "tma", "--tma-ag"),
        ("gb200", 4, "build", "tma_rs_store", "--tma-rs"),
        ("gb200", 4, "build", "ce", "--copy-engine"),
        ("hopper", 8, "build-sm_90", "tma", "--tma-rs"),
        ("hopper", 8, "build-sm_90", "ce", "--copy-engine"),
    ],
)
def test_transport_suites_pair_cases_and_select_nccl_build(
    monkeypatch, tmp_path, platform, gpus, build, suite, transport_flag
):
    monkeypatch.setenv("RUN_TIME", "20261201-123456")
    for name in ("NCCL_LIB", "LD_PRELOAD"):
        monkeypatch.delenv(name, raising=False)
    script_name = (
        f"run_gb200_{suite}_influnce_on_large_flow" if platform == "gb200" else f"run_hopper_{gpus}gpu_{suite}"
    )
    script = EXAMPLE / f"{script_name}.sh"
    output_suite = script.stem.replace("run_gb200_", f"run_gb200_{gpus}gpu_")
    result = subprocess.run([str(script), "--dry-run"], cwd=tmp_path, check=True, capture_output=True, text=True)
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    launches = [cmd for cmd in commands if str(EXAMPLE / "benchmark.py") in cmd]
    assert sum("--reset-gpu-clocks" in cmd for cmd in commands) == (len(launches) if platform == "gb200" else 0)
    disabled_collective = "--no-ag" if transport_flag == "--tma-rs" else "--no-rs"
    expected = [
        {disabled_collective, "--no-gemm"},
        {disabled_collective, "--no-gemm", transport_flag},
        {disabled_collective, "--gemm"},
        {disabled_collective, "--gemm", transport_flag},
    ]
    if transport_flag == "--tma-ag":
        case_ids = (6, 7, 8, 9)
    else:
        case_ids = (1, 2, 3, 4, 5)
        expected.insert(0, {"--gemm", "--no-ag", "--no-rs"})
    flags = {"--gemm", "--no-gemm", "--no-ag", "--no-rs", "--tma-rs", "--tma-ag", "--copy-engine", "--cuda-graph"}
    metrics = "gh100" if platform == "hopper" else f"file:{EXAMPLE / 'gb200-hbm-nvlink.config'}"
    for number, launch, case_flags in zip(case_ids, launches, expected, strict=True):
        assert flags.intersection(launch) == case_flags
        assert f"--nproc_per_node={gpus}" in launch and "--standalone" in launch
        assert f"--gpu-metrics-set={metrics}" in launch
        assert launch[launch.index("--size-mib") + 1] == "1024"
        case_dir = Path(launch[launch.index("--output-dir") + 1])
        assert case_dir.parent.name == output_suite
        assert case_dir.name.startswith(f"{number:02d}-")
        if number == 1:
            assert "--nccl-lib" not in launch
            continue
        version = "2.32.3-rs-tma-store" if "--tma-rs" in case_flags else "2.32.3"
        library = EXAMPLE.parents[2] / f"nccl/nccl-{version}/{build}/lib/libnccl.so.2"
        assert f"LD_PRELOAD={library}" in launch
        assert launch[launch.index("--nccl-lib") + 1] == str(library)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("platform", "gpus", "ag_cap", "rs_cap"),
    [
        pytest.param("gb200", 4, 4, 6, id="gb200-4-default"),
        pytest.param("gb200", 8, 2, 4, id="gb200-8"),
        pytest.param("gb200", 16, 1, 2, id="gb200-16"),
        pytest.param("gb200", 32, 1, 1, id="gb200-32"),
        pytest.param("gb200", 64, 1, 1, id="gb200-64"),
        pytest.param("hopper", 8, 2, 2, id="h20-8"),
    ],
)
def test_comm_influence_suite_pairs_idle_and_active_partitions(monkeypatch, tmp_path, platform, gpus, ag_cap, rs_cap):
    monkeypatch.setenv("RUN_TIME", "20261201-123456")
    script_prefix = "run_gb200" if platform == "gb200" else "run_hopper_8gpu"
    script = EXAMPLE / f"{script_prefix}_comm_influnce_on_gemm.sh"
    gpu_args = ["--gpus", str(gpus)] if platform == "gb200" and gpus != 4 else []
    log_root = tmp_path / "bench logs"
    output = subprocess.check_output([str(script), "--dry-run", "--log-dir", str(log_root), *gpu_args], text=True)
    commands = [shlex.split(line) for line in output.splitlines()]
    launches = [cmd for cmd in commands if str(EXAMPLE / "benchmark.py") in cmd]
    partitions = [(ag, 0) for ag in range(1, ag_cap + 1)]
    partitions.extend((0, rs) for rs in range(1, rs_cap + 1))
    partitions.append((ag_cap, rs_cap))
    case_ids = [f"{i:02d}" for i in range(1, 2 * len(partitions) + 2)]
    assert [cmd[0] for cmd in commands if cmd and cmd[0].isdigit()] == case_ids
    assert sum("--reset-gpu-clocks" in cmd for cmd in commands) == (len(case_ids) if platform == "gb200" else 0)
    hopper = platform == "hopper"
    metrics_file = "hopper-hbm-nvlink.config" if hopper else "gb200-hbm-nvlink.config"
    assert (EXAMPLE / metrics_file).is_file()
    frequency_hz = "2000" if hopper else "20000"
    benchmark_defaults = {
        "--size-mib": "8192" if hopper else "4096",
        "--gemm-count": "10",
        "--rounds": "3" if hopper else "10",
        "--frequency-hz": frequency_hz,
    }
    for case_id, launch in zip(case_ids, launches, strict=True):
        assert "--gemm" in launch
        assert f"--nproc_per_node={gpus}" in launch and "--standalone" in launch
        assert f"--gpu-metrics-set=file:{EXAMPLE / metrics_file}" in launch
        assert f"--gpu-metrics-frequency={frequency_hz}" in launch
        assert launch[launch.index("--gpus") + 1] == str(gpus)
        for flag, value in benchmark_defaults.items():
            assert launch[launch.index(flag) + 1] == value
        case_dir = Path(launch[launch.index("--output-dir") + 1])
        assert case_dir.parent == log_root
        assert case_dir.name.startswith(f"{case_id}-")
    baseline = launches[0]
    disabled = {"--no-ag", "--no-rs"}
    assert disabled.issubset(baseline)
    assert {"--green-ag-ctas", "--green-rs-ctas", "--green-lib"}.isdisjoint(baseline)
    for (ag, rs), idle, active in zip(partitions, launches[1::2], launches[2::2], strict=True):
        assert disabled.issubset(idle)
        assert ("--no-ag" in active) == (ag == 0)
        assert ("--no-rs" in active) == (rs == 0)
        for launch in (idle, active):
            assert "--green-lib" in launch
            for flag, count in (("--green-ag-ctas", ag), ("--green-rs-ctas", rs)):
                assert (flag in launch) == (count > 0)
                if count:
                    assert launch[launch.index(flag) + 1] == str(count)
    assert not log_root.exists()


@pytest.mark.unit
@pytest.mark.parametrize("size_mib", ["8192", "8193"])
def test_comm_influence_suite_32_gpu_joint_case_payload_limit(monkeypatch, size_mib):
    monkeypatch.setenv("RUN_TIME", "20261201-123456")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth0")
    script = EXAMPLE / "run_gb200_comm_influnce_on_gemm.sh"
    result = subprocess.run(
        [
            str(script),
            "--dry-run",
            "--gpus",
            "32",
            "--nnodes",
            "8",
            "--node-rank",
            "7",
            "--master-addr",
            "node0.example",
            "--master-port",
            "29700",
            "--case-id",
            "07",
            "--size-mib",
            size_mib,
        ],
        capture_output=True,
        text=True,
    )
    if size_mib == "8193":
        assert result.returncode == 1
        assert "--size-mib must be in 1..8192" in result.stderr
        assert not result.stdout
        return

    result.check_returncode()
    launch = shlex.split(result.stdout.splitlines()[-1])
    assert {
        "--nnodes=8",
        "--node_rank=7",
        "--nproc_per_node=4",
        "--master_addr=node0.example",
        "--master_port=29701",
        "NCCL_MNNVL_ENABLE=1",
    }.issubset(launch)
    expected = {
        "--gpus": "32",
        "--size-mib": size_mib,
        "--gemm-count": "10",
        "--green-ag-ctas": "1",
        "--green-rs-ctas": "1",
    }
    for flag, value in expected.items():
        assert launch[launch.index(flag) + 1] == value
    case_dir = Path(launch[launch.index("--output-dir") + 1])
    assert case_dir.name == "node7"
    assert case_dir.parent.name.startswith("07-ag-rs-8192MiB-gemm-gemms10-green-ag1cta-green-rs1cta-")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("gpus", "ag", "rs", "pauses"),
    [
        (4, 4, 6, [0, 1024, 2560, 3072, 4096, 5120]),
        (8, 2, 4, [0, 1024, 2560, 3072, 4096, 5120]),
        (16, 1, 2, [0, 1024, 2560, 3072, 4096, 5120]),
        (32, 1, 1, [0, 4096, 6144, 7168, 8192, 10240]),
        (64, 1, 1, [0, 8192, 14336, 16384, 18432, 22528]),
    ],
)
def test_comm_pause_suite_scans_calibrated_points(monkeypatch, tmp_path, gpus, ag, rs, pauses):
    monkeypatch.setenv("RUN_TIME", "20261203-120000")
    monkeypatch.delenv("NCCL_LIB", raising=False)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    script = EXAMPLE / "run_gb200_comm_with_pause_influnce_on_gemm.sh"
    output = subprocess.check_output(
        [str(script), "--dry-run", "--gpus", str(gpus), "--log-dir", str(tmp_path)], text=True
    )
    launches = [shlex.split(line) for line in output.splitlines() if str(EXAMPLE / "benchmark.py") in line]
    configurations = [(ag, rs, None), *((ag, rs, cycles) for cycles in pauses)]
    if gpus in (4, 8):
        configurations.extend([(1, 1, None), *((1, 1, cycles) for cycles in (0, 256, 1024, 1536, 2048, 4096))])
    library = EXAMPLE.parents[2] / "nccl/nccl-2.32.3-cta-with-pause/build/lib/libnccl.so.2"
    for case_id, (launch, (ag_ctas, rs_ctas, cycles)) in enumerate(
        zip(launches, configurations, strict=True), start=1
    ):
        assert {"--gemm", "--cuda-graph", "--cuda-graph-trace=node"}.issubset(launch)
        assert launch[launch.index("--size-mib") + 1] == "4096"
        assert launch[launch.index("--gemm-count") + 1] == "10"
        assert launch[launch.index("--green-ag-ctas") + 1] == str(ag_ctas)
        assert launch[launch.index("--green-rs-ctas") + 1] == str(rs_ctas)
        case_dir = Path(launch[launch.index("--output-dir") + 1])
        assert case_dir.name == "node0" and case_dir.parent.name.startswith(f"{case_id:02d}-")
        if cycles is None:
            assert {"--no-ag", "--no-rs"}.issubset(launch)
            assert "--ag-pause-cycles" not in launch
        else:
            assert {"--no-ag", "--no-rs"}.isdisjoint(launch)
            assert launch[launch.index("--nccl-lib") + 1] == str(library)
            assert f"LD_PRELOAD={library}" in launch
            assert f"NCCL_SYM_AG_STMC_PAUSE_CYCLES={cycles}" in launch
            assert launch[launch.index("--ag-pause-cycles") + 1] == str(cycles)
            assert f"-ag-pause{cycles}cyc-" in case_dir.parent.name


@pytest.mark.unit
def test_comm_pause_suite_rejects_pause_library_without_cta_patch(tmp_path):
    script = EXAMPLE / "run_gb200_comm_with_pause_influnce_on_gemm.sh"
    library = tmp_path / "libnccl.so.2"
    library.write_bytes(b"NCCL version 2.32.3-pause+cuda13.0\n")
    result = subprocess.run(
        [str(script), "--case-id", "02", "--nccl-lib", str(library)], capture_output=True, text=True
    )
    assert result.returncode == 1
    assert "expected NCCL 2.32.3-cta-pause" in result.stderr
    assert not result.stdout


@pytest.mark.unit
def test_ag_pause_checks_loaded_build_and_cycle_count(benchmark, tmp_path):
    log = tmp_path / "nccl.log"
    log.write_text(
        "NCCL version 2.32.3-cta-pause+cuda13.0\nNCCL_SYM_AG_STMC_PAUSE_CYCLES set by environment to 5120.\n",
        encoding="utf-8",
    )
    benchmark._validate_ag_pause(log, 5120)
    with pytest.raises(RuntimeError, match="NCCL_SYM_AG_STMC_PAUSE_CYCLES=512 in"):
        benchmark._validate_ag_pause(log, 512)
    log.write_text("NCCL version 2.32.3+cuda13.0\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="2.32.3-cta-pause"):
        benchmark._validate_ag_pause(log, 0)


@pytest.mark.unit
def test_simplify_copies_only_node_zero_with_case_paths(tmp_path):
    source = tmp_path / "pause sweep"
    expected = [Path("01-baseline/node0/clock.log"), Path("run/02-pause/node0/traces/kernel.nsys-rep")]
    for relative in [*expected, Path("run/02-pause/node1/other.nsys-rep"), Path("readme.txt")]:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(relative), encoding="utf-8")
    command = [sys.executable, str(EXAMPLE / "simplify.py"), str(source)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    destination = tmp_path / "pause sweep-simplify"
    assert {path.relative_to(destination) for path in destination.rglob("*") if path.is_file()} == set(expected)
    for relative in expected:
        assert (destination / relative).read_bytes() == (source / relative).read_bytes()

    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2 and "Output already exists" in result.stderr
    assert (destination / expected[0]).read_bytes() == (source / expected[0]).read_bytes()


@pytest.mark.unit
def test_gemm_can_keep_disabled_collective_partitions_reserved(benchmark):
    args = argparse.Namespace(ag=False, rs=False, compute=True, green_ag=None, green_rs=16)
    assert benchmark._green_requests(args) == {"ag": None, "rs": 16}


@pytest.mark.unit
def test_preflight_maps_cuda_visible_gpus_to_physical_indices(monkeypatch):
    properties = [SimpleNamespace(uuid="cccc", major=9), SimpleNamespace(uuid="bbbb", major=10)]
    monkeypatch.setattr(check_devices.torch.cuda, "device_count", lambda: len(properties))
    monkeypatch.setattr(check_devices.torch.cuda, "get_device_properties", properties.__getitem__)
    inventory = SimpleNamespace(stdout="3, GPU-cccc\n0, GPU-aaaa\n2, GPU-bbbb\n")
    monkeypatch.setattr(check_devices.subprocess, "run", Mock(return_value=inventory))
    assert check_devices._visible_gpus() == [(2, "GPU-bbbb", 10), (3, "GPU-cccc", 9)]


@pytest.mark.unit
@pytest.mark.parametrize(("second_major", "flag"), [(9, "true"), (10, "false")])
def test_preflight_reports_whether_selected_gpus_include_hopper(monkeypatch, capsys, second_major, flag):
    devices = [(1, "GPU-aaaa", 10), (3, "GPU-bbbb", second_major)]
    monkeypatch.setattr(check_devices, "_check_devices", Mock(return_value=("20261201-123456", devices)))
    monkeypatch.setattr(
        check_devices.sys, "argv", ["check_devices.py", "--gpus", "2", "--nnodes", "1", "--node-rank", "0"]
    )
    check_devices.main()
    assert capsys.readouterr().out == f"GPU_PREFLIGHT 20261201-123456 1,3 GPU-aaaa,GPU-bbbb {flag}\n"


@pytest.mark.unit
@pytest.mark.parametrize("peer_devices", [1, 2])
def test_gpu_preflight_checks_each_host_before_selecting_devices(monkeypatch, peer_devices):
    local = [(1, "GPU-aaaa", 10), (2, "GPU-bbbb", 10), (3, "GPU-cccc", 9)]
    remote = [(0, "GPU-dddd", 9), (1, "GPU-eeee", 9)][:peer_devices]
    monkeypatch.setattr(check_devices, "_visible_gpus", lambda: local)
    monkeypatch.setattr(check_devices.dist, "init_process_group", Mock())
    cleanup = Mock()
    monkeypatch.setattr(check_devices.dist, "destroy_process_group", cleanup)

    def gather(hosts, report):
        hosts[:] = [report, ("other-host", 4, remote, None)]

    monkeypatch.setattr(check_devices.dist, "all_gather_object", gather)
    broadcast = Mock()
    monkeypatch.setattr(check_devices.dist, "broadcast_object_list", broadcast)
    monkeypatch.setenv("RUN_TIME", "20261201-123456")
    if peer_devices == 1:
        with pytest.raises(RuntimeError, match=r"node 1 \(other-host\): 1 visible GPUs, need 2"):
            check_devices._check_devices(4, nnodes=2, node_rank=0)
        broadcast.assert_not_called()
    else:
        assert check_devices._check_devices(4, nnodes=2, node_rank=0) == ("20261201-123456", local[:2])
        broadcast.assert_called_once_with(["20261201-123456"], src=0)
    cleanup.assert_called_once_with()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("world", "local_capability", "peer_capability", "expected_capability", "expected_ctas"),
    [
        pytest.param(4, (10, 0), (10, 0), (10, 0), (4, 6), id="gb200-4"),
        pytest.param(8, (10, 0), (10, 0), (10, 0), (2, 4), id="gb200-8"),
        pytest.param(12, (10, 0), (10, 0), (10, 0), (2, 2), id="gb200-12-even-ctas"),
        pytest.param(16, (10, 0), (10, 0), (10, 0), (1, 2), id="gb200-16"),
        pytest.param(4, (9, 0), (9, 0), (9, 0), (4, 4), id="h20-or-h800-4"),
        pytest.param(8, (9, 0), (9, 0), (9, 0), (2, 2), id="h20-or-h800-8"),
        pytest.param(16, (9, 0), (9, 0), (9, 0), (1, 1), id="hopper-16"),
        pytest.param(3, (10, 0), (9, 0), (9, 0), (6, 6), id="hopper-peer-lowers-cap"),
        pytest.param(4, (10, 3), (10, 0), (10, 0), (4, 6), id="blackwell-minor-versions"),
    ],
)
def test_green_default_uses_minimum_capability_of_selected_gpus(
    benchmark, monkeypatch, world, local_capability, peer_capability, expected_capability, expected_ctas
):
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(benchmark.dist, "get_world_size", lambda: world)
    monkeypatch.setattr(benchmark.torch.cuda, "device_count", lambda: 8)
    properties = Mock(return_value=SimpleNamespace(major=local_capability[0], minor=local_capability[1]))
    monkeypatch.setattr(benchmark.torch.cuda, "get_device_properties", properties)

    def gather(reports, report):
        assert report == (local_capability, None)
        reports[:] = [report, *([(peer_capability, None)] * (world - 1))]

    monkeypatch.setattr(benchmark.dist, "all_gather_object", gather)
    device, capability = benchmark._check_distributed_devices(world)
    assert device.index == 1
    properties.assert_called_once_with(1)
    assert capability == expected_capability
    size_mib = 1024 - 1024 % world
    ctas = tuple(
        benchmark._default_green_ctas(
            operation,
            world_size=world,
            shard_bytes=(size_mib << 20) // world,
            min_compute_capability=capability,
            compute_capability=local_capability,
        )
        for operation in ("ag", "rs")
    )
    assert ctas == expected_ctas
