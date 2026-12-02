# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import shlex
import subprocess
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


GB200_EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "gb200"
QOS = GB200_EXAMPLES / "nvls-collective-qos"
LAUNCHERS = (("0.2.0", QOS / "run_gb200_nccl_ep_v2.sh"), ("0.3.0", QOS / "run_gb200_nccl_ep_v3.sh"))
BENCHMARK = QOS / "benchmark_ag_nccl_ep.py"
NUMBERED_CASES = (
    "moe-only",
    "ag-dispatch",
    "ag-combine",
    "rs-dispatch",
    "rs-combine",
    "ag-rs-dispatch",
    "ag-rs-combine",
)


@pytest.mark.unit
@pytest.mark.parametrize("profile", ["none", "nsys"])
@pytest.mark.parametrize(("version", "launcher"), LAUNCHERS)
def test_ag_nccl_ep_launcher_selects_stmc_on_four_gpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str, version: str, launcher: Path
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7,8")
    monkeypatch.setenv("NCCL_LIB", "")
    monkeypatch.setenv("NSYS_BIN", "/opt/nsight/bin/nsys")
    output = tmp_path / "ag-ep"
    result = subprocess.run(
        [
            "bash",
            str(launcher),
            "--all-cases",
            "--profile",
            profile,
            "--size-mib",
            "512",
            "--rounds",
            "6",
            "--output-dir",
            str(output),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    args = shlex.split(result.stdout)
    assert not output.exists()
    assert args[:3] == ["env", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=4,5,6,7"]
    assert "NCCL_ALGO=AllGather:Ring;ReduceScatter:Ring" in args
    assert "NCCL_SYM_KERNEL=allgather:AllGather_STMC;reducescatter:ReduceScatter_LDMC" in args
    assert "NCCL_SYM_TMA_ENABLE=0" in args
    assert "--nproc-per-node=4" in args
    assert str(BENCHMARK) in args
    assert args[args.index("--nccl-ep-version") + 1] == version
    assert args[args.index("--size-mib") + 1] == "512"
    assert ("--profile" in args) == (profile == "nsys")
    assert ("--gpu-metrics-devices=cuda-visible" in args) == (profile == "nsys")
    report_prefix = output / f"ag-rs-nccl-ep-{version}-all-cases-512MiB-6rounds"
    report_args = [arg for arg in args if arg.startswith("--output=")]
    assert report_args == ([f"--output={report_prefix}"] if profile == "nsys" else [])


@pytest.mark.unit
@pytest.mark.parametrize(("version", "launcher"), LAUNCHERS)
@pytest.mark.parametrize(
    ("flag", "sym_kernel", "tma_enable", "ce_threshold"),
    [
        ("--copy-engine", "reducescatter:ReduceScatter_LDMC", 0, 0),
        ("--tma-ag", "allgather:AllGather_TmaSTMC;reducescatter:ReduceScatter_LDMC", 1, 9223372036854775807),
    ],
)
def test_ag_nccl_ep_launcher_selects_ag_transport(
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    launcher: Path,
    flag: str,
    sym_kernel: str,
    tma_enable: int,
    ce_threshold: int,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("NCCL_LIB", "")
    monkeypatch.setenv("RUN_TIME", "261202-123456")
    result = subprocess.run(
        [
            "bash",
            str(launcher),
            "--all-cases",
            "--gpus",
            "32",
            "--nnodes",
            "8",
            "--node-rank",
            "7",
            "--master-addr",
            "node0.example",
            "--profile",
            "nsys",
            "--size-mib",
            "512",
            "--dry-run",
            flag,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    args = shlex.split(result.stdout)
    assert flag in args[args.index(str(BENCHMARK)) + 1 :]
    assert "NCCL_ALGO=AllGather:Ring;ReduceScatter:Ring" in args
    assert f"NCCL_SYM_KERNEL={sym_kernel}" in args
    assert f"NCCL_SYM_TMA_ENABLE={tma_enable}" in args
    assert f"NCCL_SYM_CE_THRESHOLD={ce_threshold}" in args
    if flag == "--copy-engine":
        assert "NCCL_CE_INTRA_GPU_MEMCPY_ENABLE=1" in args
        assert "NCCL_CE_COLL_AG_MULTICAST_THRESHOLD=16777216" in args  # 512 MiB / 32 ranks.
    tag = flag.removeprefix("--")
    output = Path(args[args.index("--output-dir") + 1])
    assert output.parent.name == f"nsys-512MiB-{tag}-gpu32-261202-123456"
    assert output.name == "node7"
    assert f"--output={output}/ag-rs-nccl-ep-{version}-all-cases-512MiB-10rounds-{tag}" in args


@pytest.mark.unit
@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--copy-engine", "--tma-ag"], "are mutually exclusive"),
        (["--copy-engine", "--green-ag"], "--green-ag needs the AllGather CUDA kernel path"),
    ],
)
def test_ag_nccl_ep_launcher_rejects_incompatible_ag_modes(flags: list[str], message: str) -> None:
    result = subprocess.run(
        ["bash", str(QOS / "run_gb200_nccl_ep_v2.sh"), "--dry-run", *flags], capture_output=True, text=True
    )
    assert result.returncode == 2
    assert message in result.stderr


@pytest.mark.unit
@pytest.mark.parametrize(("version", "launcher"), LAUNCHERS)
@pytest.mark.parametrize(("gloo_override", "gloo_interface"), [("", "bond1"), ("eth0", "eth0")])
def test_ag_nccl_ep_launcher_uses_four_ranks_per_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    launcher: Path,
    gloo_override: str,
    gloo_interface: str,
) -> None:
    for name in ("NNODES", "NODE_RANK", "MASTER_ADDR", "GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RANK", "7")
    monkeypatch.setenv("DLC_MASTER_ADDR", "node0.example")
    monkeypatch.setenv("MASTER_PORT", "29700")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7,8")
    monkeypatch.setenv("GLOO_IFNAME", gloo_override)
    output = tmp_path / "ag-ep"
    result = subprocess.run(
        ["bash", str(launcher), "--all-cases", "--gpus", "32", "--output-dir", str(output), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    args = shlex.split(result.stdout)
    assert not output.exists()
    assert "--standalone" not in args
    assert "--nnodes=8" in args
    assert "--node-rank=7" in args
    assert "--master-addr=node0.example" in args
    assert "--master-port=29700" in args
    assert "--nproc-per-node=4" in args
    assert "CUDA_VISIBLE_DEVICES=4,5,6,7" in args
    assert f"GLOO_SOCKET_IFNAME={gloo_interface}" in args
    assert f"NCCL_SOCKET_IFNAME={gloo_interface}" in args
    assert "NCCL_MNNVL_ENABLE=1" in args
    assert args[args.index("--nccl-ep-version") + 1] == version
    assert args[args.index("--gpus") + 1] == "32"
    node_output = output / "node7"
    assert args[args.index("--output-dir") + 1] == str(node_output)
    assert f"--output={node_output}/ag-rs-nccl-ep-{version}-all-cases-1024MiB-10rounds" in args


@pytest.mark.unit
def test_nccl_ep_suite_has_numbered_siblings_and_a_port_for_each_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("NCCL_LIB", "")
    monkeypatch.setenv("RUN_TIME", "261202-123456")
    root = tmp_path / "suite results"
    result = subprocess.run(
        [
            "bash",
            str(LAUNCHERS[0][1]),
            "--copy-engine",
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
            "--log-dir",
            str(root),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    assert not root.exists()
    for index, (case, command) in enumerate(zip(NUMBERED_CASES, commands, strict=True)):
        case_id = f"{index + 1:02d}"
        stem = f"{case_id}-{case}-nccl-ep-0.2.0"
        output = root / f"{stem}-nsys-1024MiB-copy-engine-gpu32-261202-123456" / "node7"
        assert command[command.index("--case-id") + 1] == case_id
        assert command[command.index("--case") + 1] == case
        assert command[command.index("--output-dir") + 1] == str(output)
        assert f"--output={output}/{stem}-1024MiB-10rounds-copy-engine-gpu32-node7" in command
        assert {"--copy-engine", "--nproc-per-node=4", "--nnodes=8", f"--master-port={29700 + index}"} <= set(command)


@pytest.mark.unit
@pytest.mark.parametrize(("version", "launcher"), LAUNCHERS)
@pytest.mark.parametrize(("gpus", "hosts"), [("4", "1"), ("32", "8")])
@pytest.mark.parametrize(
    ("flags", "suffix"),
    [((), ""), (("--copy-engine",), "-copy-engine"), (("--tma-ag",), "-tma")],
)
def test_nccl_ep_numbered_results_default_to_transport_root(
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    launcher: Path,
    gpus: str,
    hosts: str,
    flags: tuple[str, ...],
    suffix: str,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("NCCL_LIB", "")
    result = subprocess.run(
        [
            "bash",
            str(launcher),
            "--case-id",
            "06",
            "--gpus",
            gpus,
            "--nnodes",
            hosts,
            "--node-rank",
            "0",
            "--master-addr",
            "node0.example",
            "--dry-run",
            *flags,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    args = shlex.split(result.stdout)
    output = Path(args[args.index("--output-dir") + 1])
    case_dir = output if hosts == "1" else output.parent
    assert case_dir.parent.name == f"nccl-ep-suite-{gpus}gpu{suffix}"
    assert case_dir.name.startswith(f"06-ag-rs-dispatch-nccl-ep-{version}-")


@pytest.mark.unit
@pytest.mark.parametrize(("version", "launcher"), LAUNCHERS)
def test_nccl_ep_case_id_selects_one_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, launcher: Path
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("NCCL_LIB", "")
    monkeypatch.setenv("RUN_TIME", "261202-123456")
    root = tmp_path / "single case"
    result = subprocess.run(
        [
            "bash",
            str(launcher),
            "--case-id",
            "06",
            "--gpus",
            "4",
            "--nnodes",
            "1",
            "--node-rank",
            "0",
            "--profile",
            "none",
            "--tma-ag",
            "--log-dir",
            str(root),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    (command,) = map(shlex.split, result.stdout.splitlines())
    assert not root.exists()
    assert command[command.index("--case-id") + 1] == "06"
    assert command[command.index("--case") + 1] == "ag-rs-dispatch"
    assert command[command.index("--output-dir") + 1] == str(
        root / f"06-ag-rs-dispatch-nccl-ep-{version}-none-1024MiB-tma-ag-261202-123456"
    )


@pytest.mark.unit
@pytest.mark.parametrize(("version", "launcher"), LAUNCHERS)
def test_ag_nccl_ep_builds_shared_green_context_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, launcher: Path
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("CUDA_HOME", "/opt/cuda")
    monkeypatch.setenv("CXX", "c++")
    output = tmp_path / "green"
    ep_home = tmp_path / "ep build"
    command = [
        "bash",
        str(launcher),
        "--all-cases",
        "--profile",
        "none",
        "--output-dir",
        str(output),
        "--nccl-ep-home",
        str(ep_home),
        "--dry-run",
        "--green-ag",
        "--green-rs",
        "8",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    build, launch = map(shlex.split, result.stdout.splitlines())
    assert not output.exists()
    lib = str(output / "green_context.so")
    assert build[0] == "c++"
    assert "-I/opt/cuda/include" in build
    assert str(GB200_EXAMPLES / "nvls-collective-gemm-background/green_context.cc") in build
    assert build[-2:] == ["-o", lib]
    assert launch[launch.index("--green-lib") + 1] == lib
    assert launch[launch.index("--green-ag") :] == ["--green-ag", "--green-rs", "8"]
    assert launch[launch.index("--nccl-ep-version") + 1] == version
    assert launch[launch.index("--nccl-ep-home") + 1] == str(ep_home)


@pytest.fixture
def ep_loader() -> ModuleType:
    spec = importlib.util.spec_from_file_location("qos_nccl_ep_loader", QOS / "nccl_ep_loader.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _installed_ep(home: Path, *, mtime: int) -> Path:
    library = home / "lib/libnccl_ep.so.0.3.0"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"stub")
    os.utime(library, ns=(mtime, mtime))
    (library.parent / "libnccl_ep.so").symlink_to(library.name)
    header = home / "include/nccl_ep/device/ht_ep.cuh"
    header.parent.mkdir(parents=True)
    header.touch()
    return library


@pytest.mark.unit
def test_v3_uses_latest_complete_installer_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ep_loader: ModuleType
) -> None:
    monkeypatch.setenv("NCCL_EP_HOME", "")
    monkeypatch.setenv("NCCL_EP_JIT_SOURCE_DIR", str(tmp_path / "previous"))
    monkeypatch.setattr(ep_loader, "EP_V3_BUILD_ROOT", tmp_path)
    older = tmp_path / "nccl-2.32.3.older"
    latest = tmp_path / "nccl-2.32.3.latest"
    _installed_ep(older, mtime=1_000_000_000)
    _installed_ep(latest, mtime=2_000_000_000)
    (tmp_path / "nccl-2.32.3.incomplete").mkdir()
    assert ep_loader.configure_nccl_ep("0.3.0", None) == latest.resolve()
    assert os.environ["NCCL_EP_HOME"] == str(latest.resolve())


@pytest.mark.unit
def test_v2_uses_bundled_build_when_the_shell_has_a_v3_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ep_loader: ModuleType
) -> None:
    monkeypatch.setenv("NCCL_EP_HOME", str(tmp_path))
    monkeypatch.setenv("NCCL_EP_JIT_SOURCE_DIR", str(tmp_path))
    assert ep_loader.configure_nccl_ep("0.2.0", None) is None
    assert "NCCL_EP_HOME" not in os.environ
    assert "NCCL_EP_JIT_SOURCE_DIR" not in os.environ


@pytest.mark.unit
def test_nccl_ep_checks_actual_native_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ep_loader: ModuleType
) -> None:
    library = _installed_ep(tmp_path, mtime=1_000_000_000).resolve()

    def get_version(pointer):
        pointer._obj.value = 300
        return 0

    monkeypatch.setattr(ep_loader, "_loaded_libraries", lambda: {library})
    monkeypatch.setattr(
        ep_loader.ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace(ncclEpGetVersion=get_version)
    )
    assert ep_loader.require_loaded_nccl_ep("0.3.0", home=tmp_path) == (library, "0.3.0")
    with pytest.raises(RuntimeError, match=r"Expected NCCL-EP 0\.2\.0, but .* reports 0\.3\.0"):
        ep_loader.require_loaded_nccl_ep("0.2.0", home=None)
