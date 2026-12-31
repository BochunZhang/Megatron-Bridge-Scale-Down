# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GB200, H20 and H800 pause sweep scheduling and report-only packaging."""

import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit
CASES = (
    Path(__file__).resolve().parents[4]
    / "examples/scale-down/03-motivation/02-fsdp3-influence-on-training/02-qwen-27b"
)


def _run(root: Path, gpu: int, *args: str, entry: str = "run_gb200_pause.sh", node: int = 0) -> str:
    device = Path(entry).name.removeprefix("run_").split("_")[0].split(".")[0].upper()
    local_gpus = {"GB200": 4, "H20": 8, "H800": gpu}[device]
    tools = root / f"tools-{node}"
    tools.mkdir(exist_ok=True)
    for name, body in {
        "ip": "echo 1: lo inet 127.0.0.1/8; echo 2: bond1 inet 10.0.0.1/8",
        "nvidia-smi": f'for ((i=0; i<{local_gpus}; i++)); do echo "$i, GPU-$i, {device}"; done',
        "nsys": """
if [[ $1 == --version ]]; then echo 'NVIDIA Nsight Systems version 2026.6.1'; exit; fi
[[ $1 == profile && " $* " == *" --export=none --stats=false "* ]] || exit 42
for arg in "$@"; do
    if [[ $arg == --output=* ]]; then echo report > "${arg#*=}.nsys-rep"; fi
done
echo training
""",
    }.items():
        script = tools / name
        script.write_text("#!/bin/bash\n" + body + "\n")
        script.chmod(0o755)
    env = dict(
        PATH=f"{tools}:{os.environ['PATH']}",
        HOME=str(root),
        MASTER_ADDR="localhost",
        NODE_RANK=str(node),
        FSDP3_SYNC_TIMEOUT_SECONDS="10",
        RUN_TIME="261220-123456",
        NSYS_BIN=str(tools / "nsys"),
        FSDP3_PERSISTENT_NCCL_LIB=str(root / "mock.so"),
    )
    (root / "mock.so").touch()
    nodes = max(1, gpu // local_gpus)
    command = ["bash", str(CASES / entry)]
    if args[:1] == ("--matched",):
        command.append(args[0])
        args = args[1:]
    if args and args[0].isdigit():
        env["RESULTS_ROOT"] = str(root)
    else:
        command.extend(["--gpu", str(gpu), "--nnode", str(nodes), "--results-root", str(root)])
    result = subprocess.run([*command, *args], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout + result.stderr


def test_h800_matched_sweep(tmp_path: Path) -> None:
    """Keep the two budget controls and verify actual 02 worker commands and per-case packages."""
    output = _run(tmp_path, 8, "--matched", entry="run_h800.sh")
    assert output.count("Matched ") == 21
    run = tmp_path / "dp8-matched-261220-123456"
    plan = (run / "plan.txt").read_text().splitlines()
    assert len((run / "devices.csv").read_text().splitlines()) == 8
    assert plan[:4] == ["serial:2:2:0", "overlap:1:2:0", "serial:2:4:0", "overlap:2:4:0"]
    assert plan[-1] == "serial:1:1:0"
    assert len(set(plan)) == len(plan) == 21
    assert [s.split(":")[1] for s in plan[4:-1]] == ["1", "2"] * 8
    assert {"overlap:1:2:6144", "overlap:2:4:11776", "overlap:2:4:14336"} <= set(plan)
    for spec in plan:
        mode, width, margin, pause = spec.split(":")
        overlap = mode == "overlap"
        fwd = "2" if overlap else width
        if overlap:
            assert int(margin) == 2 * int(width)
        label = f"{mode}-f{fwd}-b{width}-m{margin}-ag{pause}-rs0"
        node = tmp_path / f"{run.name}-simplify" / label / "node0"
        command = (node / "command.txt").read_text()
        assert len(list(node.glob("*.nsys-rep"))) == 1
        assert ("ddp.fsdp3_ag_rs_overlap=true" in command) == overlap
        assert ("MCORE_FSDP_FWD_CTAS=2" in command) == overlap
        assert ("MCORE_FSDP_FWD_AG_PAUSE_CYCLES=0" in command) == overlap
        assert {
            f"MCORE_FSDP_PERSISTENT_CTAS={width}",
            f"NCCL_SYM_AG_STMC_PAUSE_CYCLES={pause}",
            "NCCL_SYM_RS_LDMC_PAUSE_CYCLES=0",
            f"NVTE_FWD_LAYERNORM_SM_MARGIN={fwd}",
            f"NVTE_BWD_LAYERNORM_SM_MARGIN={margin}",
            f"NVTE_EXT_MARGIN_SM={margin}",
            "ddp.fsdp3_strong_sync=true",
            "ddp.fsdp3_launch_comm_first=true",
            "ddp.fsdp3_persistent_kernel_rs_ag=true",
            "model.cuda_graph_impl=full_iteration",
            "model.num_layers=8",
            "model.kv_channels=128",
            "train.global_batch_size=32",
        } <= set(command.split())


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


@pytest.mark.parametrize("gpu,cta,center", [(4, 1, 3328), (4, 2, 7168), (4, 4, 15616), (8, 1, 6144), (8, 2, 14336)])
@pytest.mark.parametrize("device", ["h20", "h800"])
def test_hopper_sweep(tmp_path: Path, device: str, gpu: int, cta: int, center: int) -> None:
    """Bracket each Hopper preset and keep all three modes on the same device subset."""
    output = _run(tmp_path, gpu, "--cta", str(cta), "--dry-run", entry=f"run_{device}_pause.sh")
    rows = re.findall(r"mode=(\d+)-\S+ AG_pause=(\d+) RS_pause=(\d+)", output)
    assert rows == [
        (mode, str(ag), str(0 if mode == "03" else ag // 2))
        for ag in (center * i // 4 for i in range(2, 7))
        for mode in ("03", "04", "05")
    ]
    expected = [str(cta if mode == "04" else 2 * cta) for mode, _, _ in rows]
    assert "NVTE_FWD_LAYERNORM_SM_MARGIN" not in output
    assert re.findall(r"NVTE_BWD_LAYERNORM_SM_MARGIN=(\d+)", output) == expected
    assert f"dp{gpu}-cta{cta}-pause-261220-123456-simplify" in output
    assert output.count("--export=none --stats=false") == 15
    assert output.count("model.kv_channels=128") == 15
    if device == "h20" and gpu == 4:
        assert "CUDA_VISIBLE_DEVICES=0,1,2,3" in output


@pytest.mark.parametrize("device", ["gb200", "h20", "h800"])
@pytest.mark.parametrize("suffix,expected", [("", 1), ("_pause", 5)])
def test_report_only(tmp_path: Path, device: str, suffix: str, expected: int) -> None:
    """Exercise both launchers through report validation and simplify collection."""
    _run(tmp_path, 4, "--case", "5", entry=f"run_{device}{suffix}.sh")
    tag = "-pause" if suffix else ""
    compact = tmp_path / f"dp4-cta1{tag}-261220-123456-simplify"
    assert len(list(compact.glob("05-*/node0/*.nsys-rep"))) == expected
    assert len(list(compact.glob("05-*/node0/nvlink.config"))) == expected
    assert not list(tmp_path.rglob("*.csv"))
    assert not list(tmp_path.rglob("*.sqlite"))


@pytest.mark.parametrize("device,gpu", [("gb200", 16), ("h20", 4), ("h800", 4), ("h800", 8)])
def test_ddp_baseline(tmp_path: Path, device: str, gpu: int) -> None:
    """Keep layer backward free of DP overlap and enable CUDA graphs."""
    output = _run(tmp_path, gpu, "--dry-run", entry=f"run_{device}_ddp.sh")
    assert f"dp{gpu}-ddp-261220-123456-simplify" in output
    assert output.count("--export=none --stats=false") == 1
    for flag in (
        "dist.use_megatron_fsdp=false",
        "ddp.use_megatron_fsdp=false",
        "ddp.use_distributed_optimizer=true",
        "ddp.overlap_grad_reduce=false",
        "comm_overlap.overlap_grad_reduce=false",
        "ddp.overlap_param_gather=false",
        "comm_overlap.overlap_param_gather=false",
        "optimizer.overlap_param_gather=false",
        "optimizer.overlap_param_gather_with_optimizer_step=false",
        "model.cuda_graph_impl=transformer_engine",
        "model.num_layers=8",
        f"train.global_batch_size={4 * gpu}",
    ):
        assert flag in output
    assert "fsdp3_persistent_kernel_rs_ag=true" not in output
    assert "ddp.fsdp3_strong_sync=true" not in output
    assert "overlap_grad_reduce=true" not in output


@pytest.mark.parametrize("device", ["gb200", "h20", "h800"])
def test_ddp_package(tmp_path: Path, device: str) -> None:
    """Collect a single DDP report and its NVLink sampling configuration."""
    _run(tmp_path, 4, entry=f"run_{device}_ddp.sh")
    node = tmp_path / "dp4-ddp-261220-123456-simplify/ddp/node0"
    assert len(list(node.glob("*-ddp-*.nsys-rep"))) == 1
    assert (node / "nvlink.config").exists()


@pytest.mark.parametrize("device,gpu", [("gb200", 8), ("h20", 4), ("h800", 4), ("h800", 8)])
def test_no_overlap(tmp_path: Path, device: str, gpu: int) -> None:
    """Case 00 retains serial persistent FSDP3 with completion waits in full-iteration graphs."""
    entry = f"run_{device}_no_overlap.sh"
    output = _run(tmp_path, gpu, "--cta", "2", "--dry-run", entry=entry)
    assert "mode=00-no-overlap AG_pause=0 RS_pause=0" in output
    assert "ddp.fsdp3_ag_rs_overlap=true" not in output
    assert "ddp.fsdp3_no_overlap=true" in output
    assert "ddp.fsdp3_persistent_kernel_rs_ag=true" in output
    assert "model.cuda_graph_impl=full_iteration" in output
    assert "ddp.fsdp3_strong_sync=true" in output
    assert "ddp.fsdp3_launch_comm_first=true" not in output
    assert f"dp{gpu}-cta2-no-overlap-261220-123456-simplify" in output
    assert output.count("--export=none --stats=false") == 1
    case = "00" if device == "h800" else "0"
    assert output == _run(tmp_path, gpu, "--case", case, "--cta", "2", "--dry-run", entry=f"run_{device}.sh")
    if device == "h800":
        assert "model.kv_channels=128" in output
        assert "bf16-fsdp3-persistent-H800" in output


@pytest.mark.parametrize("device", ["gb200", "h20", "h800"])
def test_compare_no_overlap(tmp_path: Path, device: str) -> None:
    """All three zero-pause policies share the job, without leaking the new flag."""
    _run(tmp_path, 4, "--compare", entry=f"run_{device}_no_overlap.sh")
    compact = tmp_path / "dp4-cta1-no-overlap-261220-123456-simplify"
    cases = sorted(compact.glob("*/node0/command.txt"))
    assert [p.parents[1].name for p in cases] == [
        "00-no-overlap-ag0-rs0",
        "01-serial-ag0-rs0",
        "02-overlap-ag0-rs0",
    ]
    for i, path in enumerate(cases):
        cmd = path.read_text()
        assert "NVTE_FWD_LAYERNORM_SM_MARGIN" not in cmd
        assert re.findall(r"NVTE_BWD_LAYERNORM_SM_MARGIN=(\d+)", cmd) == ([str(i)] if i else [])
        assert ("ddp.fsdp3_no_overlap=true" in cmd) == (i == 0)
        assert ("ddp.fsdp3_ag_rs_overlap=true" in cmd) == (i == 2)
        assert "model.cuda_graph_impl=full_iteration" in cmd
        assert "ddp.fsdp3_strong_sync=true" in cmd
        assert ("ddp.fsdp3_launch_comm_first=true" in cmd) == (i != 0)


@pytest.mark.parametrize("entry", ["run_gb200.sh", "run_h20_pause.sh", "run_h800_no_overlap.sh"])
def test_strong_sync(tmp_path: Path, entry: str) -> None:
    """Every FSDP3 schedule defaults to strong sync in a full-iteration graph."""
    args = ("--compare",) if "no_overlap" in entry else ("--case", "3")
    count = 5 if "_pause" in entry else 3 if "--compare" in args else 1
    output = _run(tmp_path, 4, *args, "--dry-run", entry=entry)
    assert output.count("ddp.fsdp3_strong_sync=true") == count
    assert output.count("model.cuda_graph_impl=full_iteration") == count
    assert output.count("ddp.megatron_fsdp_cuda_graph_mode=true") == count
    assert output.count("ddp.fsdp3_launch_comm_first=true") == count - int("--compare" in args)
    ungated = _run(tmp_path, 4, *args, "--fsdp3-strong-sync", "--no-launch-comm-first", "--dry-run", entry=entry)
    assert "ddp.fsdp3_launch_comm_first=true" not in ungated
    assert ungated.count("model.cuda_graph_impl=full_iteration") == count
    disabled = _run(tmp_path, 4, *args, "--no-fsdp3-strong-sync", "--dry-run", entry=entry)
    assert "ddp.fsdp3_strong_sync=true" not in disabled
    assert disabled.count("model.cuda_graph_impl=full_iteration") == count


@pytest.mark.parametrize("entry", ["run_gb200.sh", "run_h20_pause.sh", "run_h800_no_overlap.sh"])
def test_launch_comm_first(tmp_path: Path, entry: str) -> None:
    """Explicit launch waits retain full-iteration graphs independently of the GPU barrier."""
    args = ("--compare",) if "no_overlap" in entry else ("--case", "3")
    count = 5 if "_pause" in entry else 3 if "--compare" in args else 1
    for extra in [(), ("--no-fsdp3-strong-sync",)]:
        output = _run(tmp_path, 4, *args, *extra, "--launch-comm-first", "--dry-run", entry=entry)
        assert output.count("ddp.fsdp3_strong_sync=true") == (0 if extra else count)
        assert output.count("model.cuda_graph_impl=full_iteration") == count
        assert output.count("ddp.fsdp3_launch_comm_first=true") == count - int("--compare" in args)


def test_nsys_all_nodes(tmp_path: Path) -> None:
    """Keep both reports in the raw case and publish only node0 in simplify."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = [
            pool.submit(_run, tmp_path, 8, "--case", "1", "--nsys", "all", entry="run_gb200.sh", node=node)
            for node in range(2)
        ]
        for run in runs:
            run.result()

    case = tmp_path / "dp8-cta1-261220-123456-simplify/01-serial-ag0-rs0"
    assert {p.name for p in case.iterdir()} == {"node0"}
    assert len(list((case / "node0").glob("*-node0-*.nsys-rep"))) == 1
    assert not list(tmp_path.rglob("*.csv"))
    assert not list(tmp_path.rglob("*.sqlite"))
    raw = tmp_path / "dp8-cta1-261220-123456/01-serial-ag0-rs0"
    for node in range(2):
        (path,) = raw.glob(f"*/node{node}")
        assert len(list(path.glob(f"*-node{node}-*.nsys-rep"))) == 1
        assert (path / "nvlink.config").is_file()
        command = (path / "command.txt").read_text().replace("\\", "")
        ranks = ",".join(str(4 * node + i) for i in range(4))
        assert f"profiling.profile_ranks=[{ranks}]" in command


def test_nsys_defaults_to_node_zero(tmp_path: Path) -> None:
    """Leave other nodes unprofiled unless the job requests all nodes."""
    output = _run(tmp_path, 64, "--case", "1", "--dry-run", entry="run_gb200.sh", node=15)
    assert "/nsys profile " not in output
    assert "Nsys:" not in output


def test_nsys_last_node_dp64(tmp_path: Path) -> None:
    """The last GB200 node captures ranks 60 through 63 in its own report."""
    output = _run(tmp_path, 64, "--case", "1", "--nsys", "all", "--dry-run", entry="run_gb200.sh", node=15)
    assert "/nsys profile " in output
    assert "profiling.profile_ranks=[60,61,62,63]" in output.replace("\\", "")
    assert "-node15-261220-123456.nsys-rep" in output


def test_h800_positional_report_only(tmp_path: Path) -> None:
    """Legacy Slurm launches must also disable analysis exports."""
    output = _run(tmp_path, 8, "8", "1", "--dry-run", entry="run_h800.sh")
    assert output.count("--export=none --stats=false") == 3


@pytest.mark.parametrize("platform,widths", [("gb200", [6, 4, 2, 1]), ("h800", [4, 2, 1])])
def test_suite_result_layout(tmp_path: Path, platform: str, widths: list[int]) -> None:
    """Each CTA run has a matching node0 copy under the platform and experiment."""
    name = "02_fsdp_rs_reduce_sm_benefit"
    entry = f"../03-qwen-27b/run_{platform}_{name}.sh"
    _run(tmp_path, 4, entry=entry)
    raw = tmp_path / platform / name
    compact = tmp_path / platform / f"{name}_simplify"
    runs = {f"dp4-cta{width}-02-261220-123456" for width in widths}
    assert {p.name for p in raw.iterdir()} == runs
    assert {p.name for p in compact.iterdir()} == runs
    for run in runs:
        case = Path(run) / "rs-only-ag0-rs0"
        report = next((compact / case / "node0").glob("*.nsys-rep"))
        assert (compact / case / "node0/train.log").is_file()
        assert list((raw / case).rglob(report.name))


@pytest.mark.parametrize(
    "suite,args,periods",
    [
        ("03-qwen-27b", [], [0, 5120, 6144, 8192, 10240, 12288]),
        ("03-qwen-27b", ["--pause", "4096,14336"], [4096, 14336]),
        ("05-qwen-27b-end-to-end", [], [0, 2048, 3072, 3584, 4096, 5120]),
    ],
)
def test_suite_gb200_dp32_rs_pause(tmp_path: Path, suite: str, args: list[str], periods: list[int]) -> None:
    """Check the DP32 RS sweep and explicit overrides in the generated worker commands."""
    entry = f"../{suite}/run_gb200_03_fsdp_rs_slow_down_benefit.sh"
    output = _run(tmp_path, 32, "--dry-run", *args, entry=entry)
    workers = [line.split() for line in output.splitlines() if line.startswith("command:")]
    assert len(workers) == len(periods)
    for worker, rs in zip(workers, periods):
        assert {
            "MCORE_FSDP_PERSISTENT_CTAS=1",
            "NCCL_SYM_AG_STMC_PAUSE_CYCLES=0",
            f"NCCL_SYM_RS_LDMC_PAUSE_CYCLES={rs}",
        } <= set(worker)


def test_suite_detects_old_nccl_before_launch(tmp_path: Path) -> None:
    """Check mixed 6+6 CTA capability independently of the idle kernel."""
    entry = next((CASES.parent / "03-qwen-27b").glob("run_gb200_01_*.sh"))
    lib = tmp_path / "libnccl.so.2"
    lib.touch()
    nm = tmp_path / "nm"
    nm.write_text("#!/bin/bash\necho 'T ncclMultimemStartWarp'\n")
    nm.chmod(0o755)
    env = dict(PATH=f"{tmp_path}:{os.environ['PATH']}", FSDP3_PERSISTENT_NCCL_LIB=str(lib))
    result = subprocess.run(["bash", str(entry), "--gpu", "4"], env=env, text=True, capture_output=True)
    assert result.returncode == 2
    assert f"{lib} lacks ncclMultimemMaxSplitCtas" in result.stderr
    assert "--qwen03" in result.stderr
    assert "Training log:" not in result.stdout


@pytest.mark.parametrize("platform", ["gb200", "h800"])
def test_suite_warp_layouts_on_v4_wait(tmp_path: Path, platform: str) -> None:
    """Run all six mixed layouts with a simulated v4-wait library without Placeholder."""
    tools = tmp_path / "tools-0"
    tools.mkdir()
    nm = tools / "nm"
    nm.write_text("#!/bin/bash\nprintf 'T ncclMultimem%s\\n' StartEx PlanRecordFirst StartWarp PlanRecordWarp\n")
    nm.chmod(0o755)
    entry = f"../03-qwen-27b/run_{platform}_06_fsdp_warp_specification_benefit.sh"
    output = _run(tmp_path, 4, "--pause", "1024", entry=entry)
    cases = [line for line in output.splitlines() if line.startswith("DP=")]
    assert cases == [
        f"DP=4 CTA=1 warp-{ag}-{rs}-ag{pause}-rs0 margin=1/1"
        for ag, rs in [(8, 8), (6, 10), (4, 12)]
        for pause in (0, 1024)
    ]
    commands = list((tmp_path / platform).glob("*_simplify/*/*/node0/command.txt"))
    assert len(commands) == 6
    for command in commands:
        _, ag, rs, *_ = command.parents[1].name.split("-")
        text = command.read_text()
        assert f"ddp.fsdp3_ag_warps={ag} " in text
        assert f"ddp.fsdp3_rs_warps={rs} " in text


@pytest.mark.parametrize("platform", ["gb200", "h800"])
def test_suite_placeholder_with_original_v4_wait(tmp_path: Path, platform: str) -> None:
    """The SM extension only needs the original NCCL communication entry points."""
    tools = tmp_path / "tools-0"
    tools.mkdir()
    nm = tools / "nm"
    nm.write_text("#!/bin/bash\nprintf 'T ncclMultimem%s\\n' StartEx PlanRecordFirst\n")
    nm.chmod(0o755)
    entry = f"../03-qwen-27b/run_{platform}_00_fsdp_no_overlap_baseline.sh"
    output = _run(tmp_path, 4, "--placeholder-sms", "2", entry=entry)
    assert "clustered-2-ag0-rs0 margin=2/2" in output
    commands = sorted((tmp_path / platform).glob("*_simplify/*/*/node0/command.txt"))
    assert len(commands) == 2
    for sms, path in zip((0, 2), commands):
        assert f"ddp.fsdp3_placeholder_sms={sms}" in path.read_text()
        expected = [str(sms)] if platform == "h800" else []
        assert re.findall(r"NVTE_EXT_MARGIN_SM=(\d+)", path.read_text()) == expected


@pytest.mark.parametrize(
    "experiment,expected",
    [("01", [2, 4, 4]), ("02", [2, 1]), ("03", [1] * 6), ("04", [2, 1]), ("05", [1] * 6), ("06", [1] * 6)],
)
def test_suite_h800_gemm_margin(tmp_path: Path, experiment: str, expected: list[int]) -> None:
    """Each H800 worker command reserves the peak concurrent SM count."""
    entry = next((CASES.parent / "03-qwen-27b").glob(f"run_h800_{experiment}_*.sh"))
    output = _run(tmp_path, 8, "--dry-run", entry=str(entry))
    assert re.findall(r"TE GEMM NVTE_EXT_MARGIN_SM=(\d+)", output) == list(map(str, expected))


@pytest.mark.parametrize("gpu,widths", [(4, [(4, 4), (2, 2), (2, 1)]), (8, [(2, 2), (1, 1)])])
@pytest.mark.parametrize("channels", [128, 256])
def test_suite_h800_full_overlap(tmp_path: Path, gpu: int, widths: list[tuple[int, int]], channels: int) -> None:
    """Check zero-pause split AG/RS commands for the matched and default head widths."""
    entry = "../03-qwen-27b/run_h800_07_fsdp_ag_rs_reduce_sm.sh"
    args = ["--kv-channels", "128"] if channels == 128 else []
    output = _run(tmp_path, gpu, "--dry-run", *args, entry=entry)
    workers = [line for line in output.splitlines() if "ddp.fsdp3_ag_rs_overlap=true" in line]
    assert len(workers) == len(widths)
    for line, (f, b) in zip(workers, widths):
        assert {
            f"model.kv_channels={channels}",
            "ddp.data_parallel_sharding_strategy=optim_grads_params",
            "model.cuda_graph_impl=full_iteration",
            "ddp.fsdp3_launch_comm_first=true",
            "ddp.fsdp3_strong_sync=true",
            f"NVTE_EXT_MARGIN_SM={max(f, 2 * b)}",
            f"NVTE_FWD_LAYERNORM_SM_MARGIN={f}",
            f"NVTE_BWD_LAYERNORM_SM_MARGIN={2 * b}",
            f"MCORE_FSDP_FWD_CTAS={f}",
            f"MCORE_FSDP_PERSISTENT_CTAS={b}",
            "MCORE_FSDP_FWD_AG_PAUSE_CYCLES=0",
            "NCCL_SYM_AG_STMC_PAUSE_CYCLES=0",
            "NCCL_SYM_RS_LDMC_PAUSE_CYCLES=0",
        } <= set(line.split())


@pytest.mark.parametrize(
    "gpu,widths,forward,cycles",
    [
        (4, [6, 4, 2], 4, (1024, 1024, 512)),
        (8, [4, 2, 1], 2, (1024, 1536, 1024)),
        (16, [2, 1], 1, (2560, 3072, 1536)),
        (32, [1], 1, (6144, 7168, 3584)),
        (64, [1], 1, (8192, 8192, 4096)),
    ],
)
def test_suite_gb200_full_overlap(
    tmp_path: Path, gpu: int, widths: list[int], forward: int, cycles: tuple[int, int, int]
) -> None:
    """Verify actual worker arguments, including the independent forward settings."""
    for name in ("07_fsdp_ag_rs_reduce_sm", "08_fsdp_ag_rs_slow_down"):
        output = _run(tmp_path, gpu, "--dry-run", entry=f"../03-qwen-27b/run_gb200_{name}.sh")
        workers = [line for line in output.splitlines() if "ddp.fsdp3_ag_rs_overlap=true" in line]
        fa, ba, br = cycles
        expected = [(max(forward, c), c, 0, 0, 0) for c in widths]
        if name.startswith("08"):
            expected = [
                (forward, widths[-1], *triple) for triple in [(0, 0, 0), (fa, 0, 0), (fa, ba, 0), (fa, ba, br)]
            ]
        assert len(workers) == len(expected)
        for line, (f, b, af, ab, rs) in zip(workers, expected):
            assert {
                "ddp.data_parallel_sharding_strategy=optim_grads_params",
                "model.cuda_graph_impl=full_iteration",
                "ddp.fsdp3_launch_comm_first=true",
                "ddp.fsdp3_strong_sync=true",
                f"NVTE_FWD_LAYERNORM_SM_MARGIN={f}",
                f"NVTE_BWD_LAYERNORM_SM_MARGIN={2 * b}",
                f"MCORE_FSDP_FWD_CTAS={f}",
                f"MCORE_FSDP_FWD_AG_PAUSE_CYCLES={af}",
                f"MCORE_FSDP_PERSISTENT_CTAS={b}",
                f"NCCL_SYM_AG_STMC_PAUSE_CYCLES={ab}",
                f"NCCL_SYM_RS_LDMC_PAUSE_CYCLES={rs}",
            } <= set(line.split())
            assert "fsdp_all_gather_only=true" not in line


@pytest.mark.parametrize("sync", [False, True])
def test_publish_each_end_to_end_case(tmp_path: Path, sync: bool) -> None:
    """Publish both node0 views before starting the next training."""
    suite = "05-qwen-27b-end-to-end"
    name = "01_fsdp_ag_rs_overlap_benefit"
    entry = f"../{suite}/run_gb200_{name}.sh"
    args = ["--nsys", "all"]
    if sync:
        args.append("--sync")
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(_run, tmp_path, 8, *args, entry=entry, node=node) for node in range(2)]
        output, peer = [run.result() for run in runs]
    assert "Download:" not in peer
    root = tmp_path / (suite + ("-sync" if sync else "")) / "gb200"
    run = "dp8-cta4-01-261220-123456"
    launches = output.split("Training log: ")[1:]
    assert len(launches) == 3
    for launch in launches:
        raw = Path(launch.splitlines()[0])
        case = Path(run) / raw.relative_to(root / name / run).parts[0]
        compact = root / f"{name}_simplify" / case
        logs = root / f"{name}_log" / case
        assert f"Download: {compact}\n" in launch and f"Download: {logs}\n" in launch
        assert [p.relative_to(logs) for p in logs.rglob("*") if p.is_file()] == [Path("node0/train.log")]
        assert (
            raw.read_bytes() == (logs / "node0/train.log").read_bytes() == (compact / "node0/train.log").read_bytes()
        )
        assert len(list(compact.rglob("*.nsys-rep"))) == 1


@pytest.mark.parametrize("gpu,widths", [(8, [4, 2, 1]), (16, [2, 1]), (32, [1]), (64, [1])])
@pytest.mark.parametrize("sync", [False, True])
def test_end_to_end_baseline_and_split(tmp_path: Path, gpu: int, widths: list[int], sync: bool) -> None:
    """Check the DP-specific baseline and zero-pause overlap sweep at the worker boundary."""
    suite = "05-qwen-27b-end-to-end"
    args = ["--dry-run", "--sync"] if sync else ["--dry-run"]
    for name in ("00_fsdp_no_overlap_baseline", "07_fsdp_ag_rs_reduce_sm"):
        output = _run(tmp_path, gpu, *args, entry=f"../{suite}/run_gb200_{name}.sh")
        layers = 48 if gpu == 8 else 64
        workers = [line.split() for line in output.splitlines() if f"model.num_layers={layers}" in line]
        assert f"qwen35-27b-{layers}L-" in output
        baseline = name.startswith("00")
        cases = ([0, 1] if sync else [0]) if baseline else widths
        assert len(workers) == len(cases)
        parent = tmp_path / (suite + ("-sync" if sync else "")) / "gb200"
        for suffix in ("log", "simplify"):
            assert output.count(f"Planned download: {parent}/{name}_{suffix}/") == len(cases)
        for worker, count in zip(workers, cases):
            forward = count if baseline else max(count, 2 if gpu == 8 else 1)
            assert {
                "model.linear_attention_freq=1",
                "model.cuda_graph_impl=full_iteration",
                "ddp.fsdp3_launch_comm_first=true",
                f"ddp.fsdp3_strong_sync={str(sync).lower()}",
                f"NVTE_FWD_LAYERNORM_SM_MARGIN={forward}",
                f"NVTE_BWD_LAYERNORM_SM_MARGIN={count if baseline else 2 * count}",
            } <= set(worker)
            if baseline:
                assert "ddp.fsdp3_no_overlap=true" in worker
                assert f"ddp.fsdp3_placeholder_sms={count}" in worker
            else:
                assert {
                    "ddp.fsdp3_ag_rs_overlap=true",
                    f"MCORE_FSDP_PERSISTENT_CTAS={count}",
                    f"MCORE_FSDP_FWD_CTAS={forward}",
                    "MCORE_FSDP_FWD_AG_PAUSE_CYCLES=0",
                    "NCCL_SYM_AG_STMC_PAUSE_CYCLES=0",
                    "NCCL_SYM_RS_LDMC_PAUSE_CYCLES=0",
                } <= set(worker)


def test_end_to_end_placeholder_requires_sync(tmp_path: Path) -> None:
    """Reject explicit SM reservations before launching even the baseline."""
    entry = "../05-qwen-27b-end-to-end/run_gb200_00_fsdp_no_overlap_baseline.sh"
    args = ("--dry-run", "--placeholder-sms", "2")
    result = subprocess.run(
        ["bash", str(CASES / entry), "--gpu", "8", *args], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 2
    assert "--placeholder-sms requires --sync" in result.stderr
    output = _run(tmp_path, 8, *args, "--sync", entry=entry)
    assert "ddp.fsdp3_placeholder_sms=2" in output
    assert output.count("ddp.fsdp3_strong_sync=true") == 2


@pytest.mark.parametrize("gpu,counts", [(4, (5, 5, 9, 8)), (8, (5, 5, 11, 12))])
def test_h800_pause_margin(tmp_path: Path, gpu: int, counts: tuple[int, ...]) -> None:
    """Check all 60 workers including isolated forward and backward AG pacing."""
    directory = CASES.parent / "04-qwen-27b-pause-sweep"
    for group, count in zip(("01", "03", "05", "06"), counts):
        entry = next(directory.glob(f"run_h800_{group}_*.sh"))
        output = _run(tmp_path, gpu, "--dry-run", entry=str(entry))
        workers = [line.split() for line in output.splitlines() if "model.num_layers=" in line]
        assert len(workers) == count
        fwd = 16 // gpu if group == "01" else int(group != "03")
        bwd = 2 * fwd if group == "01" else 1
        for worker in workers:
            assert {
                "model.num_layers=8",
                "model.kv_channels=128",
                "model.cuda_graph_impl=full_iteration",
                "ddp.fsdp3_launch_comm_first=true",
                "ddp.fsdp3_strong_sync=true",
                f"NVTE_FWD_LAYERNORM_SM_MARGIN={fwd}",
                f"NVTE_BWD_LAYERNORM_SM_MARGIN={bwd}",
                f"NVTE_EXT_MARGIN_SM={bwd}",
            } <= set(worker)
            if group == "05":
                forward, backward = re.search(r"ag-only-fwd(\d+)-bwd(\d+)", " ".join(worker)).groups()
                assert "0" in (forward, backward)
                assert f"NCCL_SYM_AG_STMC_PAUSE_CYCLES={forward}" in worker
                assert f"MCORE_FSDP_BWD_AG_PAUSE_CYCLES={backward}" in worker


@pytest.mark.parametrize("gpu,layers,widths", [(4, 6, [4, 2, 1]), (8, 10, [2, 1])])
@pytest.mark.parametrize("sync", [False, True])
def test_h800_end_to_end(tmp_path: Path, gpu: int, layers: int, widths: list[int], sync: bool) -> None:
    """Match both sync modes at the worker boundary and isolate the placeholder."""
    suite = "05-qwen-27b-end-to-end"
    args = ["--dry-run", "--sync"] if sync else ["--dry-run"]
    floor = 8 // gpu
    margins = {
        "00": [(0, 0), (1, 1)] if sync else [(0, 0)],
        "01": [(widths[0], widths[0])] + [(widths[0], 2 * widths[0])] * 2,
        "02": [(0, c) for c in widths],
        "03": [(0, 1)] * 6,
        "04": [(c, c) for c in widths],
        "05": [(1, 1)] * 6,
        "06": [(1, 1)] * 6,
        "07": [(max(floor, c), 2 * c) for c in widths],
        "08": [(floor, 2 * floor)] * 4,
    }
    for group, pairs in margins.items():
        entry = next((CASES.parent / suite).glob(f"run_h800_{group}_*.sh"))
        output = _run(tmp_path, gpu, *args, entry=str(entry))
        workers = [line.split() for line in output.splitlines() if "model.num_layers=" in line]
        assert len(workers) == len(pairs)
        parent = tmp_path / (suite + ("-sync" if sync else "")) / "h800"
        assert output.count(f"Planned download: {parent}/") == 2 * len(pairs)
        for worker, (fwd, bwd) in zip(workers, pairs):
            assert {
                f"model.num_layers={layers}",
                "model.kv_channels=128",
                "model.cuda_graph_impl=full_iteration",
                "ddp.fsdp3_persistent_kernel_rs_ag=true",
                "ddp.fsdp3_launch_comm_first=true",
                f"ddp.fsdp3_strong_sync={str(sync).lower()}",
                f"NVTE_FWD_LAYERNORM_SM_MARGIN={fwd}",
                f"NVTE_BWD_LAYERNORM_SM_MARGIN={bwd}",
                f"NVTE_EXT_MARGIN_SM={max(fwd, bwd)}",
            } <= set(worker)
            if group == "00":
                assert f"ddp.fsdp3_placeholder_sms={fwd}" in worker
            if group in ("07", "08"):
                assert f"MCORE_FSDP_FWD_CTAS={fwd}" in worker
                assert f"MCORE_FSDP_PERSISTENT_CTAS={bwd // 2}" in worker
