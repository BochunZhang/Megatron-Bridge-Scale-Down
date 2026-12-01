# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib.util
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "gb200" / "nvls-collective-gemm-background"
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
@pytest.mark.parametrize(
    ("script_name", "gpus", "metrics_set"),
    [
        pytest.param(
            "run_gb200_4gpu_gemm_influnce_on_large_flow.sh",
            4,
            f"file:{EXAMPLE / 'gb200-hbm-nvlink.config'}",
            id="gb200-4gpu",
        ),
        pytest.param("run_hopper_8gpu.sh", 8, "gh100", id="hopper-8gpu"),
    ],
)
@pytest.mark.parametrize("log_dir", [None, "bench logs"], ids=["default-root", "custom-root"])
def test_large_flow_suite_writes_numbered_outputs(monkeypatch, tmp_path, script_name, gpus, metrics_set, log_dir):
    monkeypatch.setenv("RUN_TIME", "20261201-123456")
    monkeypatch.setenv("NNODES", "2")
    monkeypatch.setenv("NODE_RANK", "1")
    suite = EXAMPLE / script_name
    command = ["bash", str(suite), "--dry-run"]
    if log_dir is None:
        log_root = EXAMPLE.parents[2] / "results" / "gb200" / EXAMPLE.name / suite.stem
    else:
        command.extend(["--log-dir", log_dir])
        log_root = tmp_path / log_dir
    log_root_exists = log_root.exists()
    result = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    assert [cmd[0] for cmd in commands if cmd and cmd[0].isdigit()] == [f"{i:02d}" for i in range(1, 13)]
    launches = [cmd for cmd in commands if str(EXAMPLE / "benchmark.py") in cmd]
    expected_cases = [
        {"--no-gemm"},
        {"--gemm", "--no-ag", "--no-rs"},
        {"--gemm"},
        {"--gemm", "--cuda-graph"},
        {"--gemm", "--no-rs"},
        {"--gemm", "--no-rs", "--delay-ag"},
        {"--gemm", "--no-rs", "--delay-gemm"},
        {"--gemm", "--no-ag"},
        {"--gemm", "--no-ag", "--delay-rs"},
        {"--gemm", "--no-ag", "--delay-gemm"},
        {"--gemm", "--green-ag", "--green-rs"},
        {"--gemm", "--no-ag", "--no-rs", "--green-ag", "--green-rs"},
    ]
    shared_flags = set().union(*expected_cases)
    case_dirs = set()
    for number, (launch, expected) in enumerate(zip(launches, expected_cases, strict=True), start=1):
        assert set(launch) & shared_flags == expected
        assert f"--nproc_per_node={gpus}" in launch and "--standalone" in launch
        assert launch[launch.index("--gpus") + 1] == str(gpus)
        assert f"--gpu-metrics-devices={','.join(map(str, range(gpus)))}" in launch
        assert f"--gpu-metrics-set={metrics_set}" in launch
        assert launch[launch.index("--size-mib") + 1] == "1024"
        assert ("--green-lib" in launch) == ("--green-ag" in expected)
        for delay in ("--delay-ag", "--delay-rs", "--delay-gemm"):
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
    assert len(case_dirs) == 12
    assert log_root.exists() == log_root_exists


@pytest.mark.unit
def test_gemm_can_keep_disabled_collective_partitions_reserved(benchmark):
    args = argparse.Namespace(ag=False, rs=False, gemm=True, green_ag=None, green_rs=16)
    assert benchmark._green_requests(args) == {"ag": None, "rs": 16}


@pytest.mark.unit
def test_preflight_maps_cuda_visible_gpus_to_physical_indices(monkeypatch):
    uuids = ["cccc", "bbbb"]
    monkeypatch.setattr(check_devices.torch.cuda, "device_count", lambda: len(uuids))
    monkeypatch.setattr(
        check_devices.torch.cuda, "get_device_properties", lambda index: SimpleNamespace(uuid=uuids[index])
    )
    inventory = SimpleNamespace(stdout="3, GPU-cccc\n0, GPU-aaaa\n2, GPU-bbbb\n")
    monkeypatch.setattr(check_devices.subprocess, "run", Mock(return_value=inventory))
    assert check_devices._visible_gpus() == [(2, "GPU-bbbb"), (3, "GPU-cccc")]


@pytest.mark.unit
@pytest.mark.parametrize("peer_devices", [1, 2])
def test_gpu_preflight_checks_each_host_before_selecting_devices(monkeypatch, peer_devices):
    local = [(1, "GPU-aaaa"), (2, "GPU-bbbb"), (3, "GPU-cccc")]
    remote = [(0, "GPU-dddd"), (1, "GPU-eeee")][:peer_devices]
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
