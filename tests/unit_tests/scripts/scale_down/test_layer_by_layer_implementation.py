import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import venv
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]
LAYER_BY_LAYER = ROOT / "examples/scale-down/02-layer-by-layer"
IMPLEMENTATION = LAYER_BY_LAYER / "02-implement"
LAUNCHER = LAYER_BY_LAYER / "run_pretrain_layer_by_layer.sh"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("case", "options", "expected"),
    [
        (
            "27",
            (),
            {
                "--nnodes=1",
                "--nproc-per-node=4",
                "model.num_layers=8",
                "train.global_batch_size=64",
                "--cpuctxsw=system-wide",
                "profiling.profile_step_start=7",
                "profiling.profile_step_end=8",
            },
        ),
        *[
            (
                case,
                ("--node-rank", "15", "--master-addr", "leader.example", "--sample-multiplier", "16", "--train-iters", "5"),
                {
                    "--nnodes=16",
                    "--nproc-per-node=1",
                    "--node-rank=15",
                    "--master-addr=leader.example",
                    "CUDA_VISIBLE_DEVICES=0",
                    "model.num_layers=64",
                    "train.global_batch_size=4096",
                    "train.train_iters=5",
                    "profiling.profile_step_start=4",
                    "profiling.profile_step_end=5",
                    "layer_by_layer.recompute_group_size=8",
                    "--cpuctxsw=none",
                    f"layer_by_layer.copy_priority_backend={backend}",
                    'layer_by_layer.nvme_dir="/tmp/layer-by-layer-64-<unique>"',
                },
            )
            for case, backend in (("28", "cpu"), ("29", "gpu"), ("30", "gpu"))
        ],
    ],
)
def test_offload_benchmarks_use_full_width_and_expected_topology(tmp_path, case, options, expected):
    output = tmp_path / "benchmark outputs"
    env = {**os.environ, "PYTHON": sys.executable, "NSYS_BIN": "/example/NsightSystems-2026.6.1/bin/nsys"}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("LAYER_BY_LAYER_NSYS_CPU_CTXSW", None)
    result = subprocess.run(
        [
            "bash",
            str(IMPLEMENTATION / "run_tests.sh"),
            "--case",
            case,
            "--output-dir",
            str(output),
            *options,
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    command = set(shlex.split(result.stderr))
    assert expected <= command
    assert ("layer_by_layer.grouped_training=true" in command) is (case == "30")
    assert ("layer_by_layer.gradient_checkpoint_tier=cpu" in command) is (case == "30")
    assert ("layer_by_layer.prefetch_nvme_groups=true" in command) is (case in ("28", "29"))
    assert {
        "model.hf_model_id=Qwen/Qwen3.8-27B",
        "layer_by_layer.cpu_optimizer=grace_adam",
        "layer_by_layer.overlap_cpu_optimizer=true",
        "layer_by_layer.weight_cast=online",
        "layer_by_layer.gpu_optimizer_layers=1",
        "layer_by_layer.gpu_optimizer_embedding=true",
        "layer_by_layer.cuda_graph_level=2",
        "model.cuda_graph_warmup_steps=3",
        env["NSYS_BIN"],
        "--capture-range=cudaProfilerApi",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cuda-graph-trace=node",
        "profiling.use_nsys_profiler=true",
    } <= command
    assert "layer_by_layer.tiny=true" not in command
    assert "-graph_trace_node/" in result.stdout
    assert not output.exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("activation_tier", "gradient_tier"),
    [("nvme", "nvme"), ("nvme", "gpu"), ("gpu", "gpu"), ("gpu", "cpu"), ("cpu", "gpu")],
)
def test_grouped_benchmark_checkpoint_placements(tmp_path: Path, activation_tier: str, gradient_tier: str) -> None:
    result = subprocess.run(
        [
            "bash",
            str(IMPLEMENTATION / "run_tests.sh"),
            "--case",
            "30",
            "--activation-tier",
            activation_tier,
            "--gradient-checkpoint-tier",
            gradient_tier,
            "--output-dir",
            str(tmp_path),
            "--dry-run",
        ],
        env={
            **os.environ,
            "PYTHON": sys.executable,
            "CUDA_VISIBLE_DEVICES": "0",
            "NSYS_BIN": "/example/NsightSystems-2026.6.1/bin/nsys",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    command = shlex.split(result.stderr)
    activations = [word for word in command if word.startswith("layer_by_layer.activation_tier=")]
    gradients = [word for word in command if word.startswith("layer_by_layer.gradient_checkpoint_tier=")]
    assert activations == [f"layer_by_layer.activation_tier={activation_tier}"]
    assert gradients == [f"layer_by_layer.gradient_checkpoint_tier={gradient_tier}"]
    assert ("layer_by_layer.activation_policy=greedy" in command) is (activation_tier != "gpu")
    assert any(word.startswith("layer_by_layer.nvme_dir=") for word in command) is (activation_tier == "nvme")
    assert f"-act_{activation_tier}-grad_ckpt_{gradient_tier}-" in result.stdout
    assert any(word.startswith("--output=") and word.endswith(f"-grad_ckpt_{gradient_tier}") for word in command)


@pytest.mark.unit
def test_case_30_result_directories_fit_a_filesystem_component(tmp_path: Path) -> None:
    case = "30-nvme-grouped-training-throughput"
    output = tmp_path / "benchmark outputs"
    script = IMPLEMENTATION / f"{case}.sh"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    long_tolerance_prefix = "0." + "0" * 230
    variants = (
        [],
        ["--nnodes", "4"],
        ["--nnodes", "4", "--gradient-checkpoint-tier", "nvme"],
        ["--loss-atol", long_tolerance_prefix + "1"],
        ["--loss-atol", long_tolerance_prefix + "2"],
    )
    for options in variants:
        command = ["bash", str(script), "--print-result-dir", "--output-dir", str(output), *options]
        result = subprocess.run(
            command,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        result_dir = Path(result.stdout.strip())
        assert result_dir.parent.parent == output / case
        assert len(os.fsencode(result_dir.parent.name)) <= 200
        assert result_dir.name == "node0"
        assert not result_dir.exists()
        result_dir.mkdir(parents=True)
        if "--loss-atol" in options:
            assert subprocess.check_output(command, env=env, text=True).strip() == str(result_dir)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("case", "gpu_ids", "visible", "expected_mask", "gpus_per_node", "batch"),
    [
        ("27", "1,3", None, "1,3", 2, 96),
        ("28", "1", None, "1", 1, 48),
        ("28", "1", "2,5", "5", 1, 48),
        ("29", "1", "2,5", "5", 1, 48),
    ],
)
def test_offload_benchmarks_select_devices_per_host(
    tmp_path, case, gpu_ids, visible, expected_mask, gpus_per_node, batch
):
    env = {**os.environ, "PYTHON": sys.executable}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    result = subprocess.run(
        [
            "bash",
            str(IMPLEMENTATION / "run_tests.sh"),
            "--case",
            case,
            "--output-dir",
            str(tmp_path),
            "--nnodes",
            "3",
            "--node-rank",
            "2",
            "--master-addr",
            "leader.example",
            "--gpu-ids",
            gpu_ids,
            "--profile",
            "none",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    command = set(shlex.split(result.stderr))
    assert {
        "--nnodes=3",
        "--node-rank=2",
        f"--nproc-per-node={gpus_per_node}",
        f"CUDA_VISIBLE_DEVICES={expected_mask}",
        f"train.global_batch_size={batch}",
    } <= command
    assert "profiling.use_nsys_profiler=true" not in command
    assert ("CUDA_DEVICE_ORDER=PCI_BUS_ID" in command) == (visible is None)
    assert f"-gpus_{3 * gpus_per_node}-" in result.stdout
    assert result.stdout.rstrip().endswith("/node2")


@pytest.mark.unit
def test_nvme_offload_benchmark_requires_one_selected_gpu_per_host():
    result = subprocess.run(
        ["bash", str(IMPLEMENTATION / "28-nvme-offload-throughput.sh"), "--gpu-ids", "0,1", "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "one GPU per host" in result.stderr


@pytest.mark.unit
def test_throughput_uses_complete_non_warmup_steps(tmp_path):
    spec = importlib.util.spec_from_file_location("verify_case", IMPLEMENTATION / "verify_case.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    node = tmp_path / "node0"
    node.mkdir()
    (node / "train.log").write_text(
        "".join(
            f"iteration {step} / 6 | elapsed time per iteration (ms): {value}\n"
            for step, value in enumerate([9000, 8500, 7000, 1000, 800, 1200], start=1)
        )
        + "LAYER_BY_LAYER_PEAK_RSS rank=0 bytes=123\n"
    )
    module._write_throughput(
        node,
        {
            "seq_length": 4096,
            "global_batch_size": 64,
            "data_parallel_size": 4,
            "train_iters": 6,
            "cuda_graph_level": 0,
        },
    )
    result = json.loads((node / "throughput.json").read_text())
    assert result["step_ms"] == {"4": 1000, "5": 800, "6": 1200}
    assert result["median_tokens_per_second"] == 262144
    assert result["peak_rss_bytes_by_node_and_rank"] == {"node0": {"0": 123}}


@pytest.mark.unit
def test_nsys_uses_explicit_installation(tmp_path):
    fake = tmp_path / "nsys"
    fake.write_text("#!/usr/bin/env bash\nprintf '%s\\n' 'NVIDIA Nsight Systems version 2026.6.1.9'\n")
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    env.pop("NSYS_BIN", None)
    probe = ["bash", str(LAUNCHER), "--nsys-version-check", "2026.6.1"]
    default = subprocess.check_output([*probe[:2], "--nsys-binary", probe[-1]], env=env, text=True)
    assert Path(default.strip()) == ROOT / "NsightSystems-2026.6.1/bin/nsys"
    env["NSYS_BIN"] = "nsys"
    assert subprocess.run(probe, env=env, capture_output=True).returncode == 2
    env["NSYS_BIN"] = str(fake)
    assert subprocess.check_output(probe, env=env, text=True).strip().endswith("2026.6.1.9")
    assert subprocess.run([*probe[:-1], "2026.6.11"], env=env, capture_output=True).returncode == 2


@pytest.mark.unit
@pytest.mark.parametrize(("case", "cast"), [("02-offline-cast", "offline"), ("03-online-cast", "online")])
def test_cast_cases_compare_host_master_placement(tmp_path, case, cast):
    root = tmp_path / "results with spaces"
    script = IMPLEMENTATION / (case + ".sh")
    env = {**os.environ, "PYTHON": sys.executable, "NSYS_BIN": "/example/NsightSystems-2026.6.1/bin/nsys"}
    result = subprocess.run(
        ["bash", str(script), "--output-dir", str(root), "--dry-run"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    command = shlex.split(result.stderr)
    assert {
        env["NSYS_BIN"],
        "layer_by_layer.parameter_tier=cpu",
        "layer_by_layer.optimizer_tier=cpu",
        "layer_by_layer.cpu_optimizer=torch",
        f"layer_by_layer.weight_cast={cast}",
        "model.num_layers=8",
        "dataset.seq_length=4096",
        "train.train_iters=10",
        "profiling.nvtx_ranges=true",
        "profiling.profile_step_start=7",
        "profiling.profile_step_end=8",
    } <= set(command)
    assert any(argument.endswith("/scripts/training/run_recipe.py") for argument in command)
    assert not root.exists()


@pytest.mark.unit
def test_short_numbered_case_profiles_last_step(tmp_path):
    env = {**os.environ, "PYTHON": sys.executable, "NSYS_BIN": "/example/NsightSystems-2026.6.1/bin/nsys"}
    script = IMPLEMENTATION / "01-gpu-reference.sh"
    result = subprocess.run(
        ["bash", str(script), "--output-dir", str(tmp_path), "--steps", "2", "--dry-run"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert {"profiling.profile_step_start=1", "profiling.profile_step_end=2"} <= set(shlex.split(result.stderr))


@pytest.mark.unit
def test_cuda_graph_cases_launch_matched_nvme_workloads(tmp_path):
    output = tmp_path / "graph runs"
    nvme = tmp_path / "nvme scratch"
    result = subprocess.run(
        [
            "bash",
            str(IMPLEMENTATION / "run_tests.sh"),
            "--case",
            "24",
            "--case",
            "25",
            "--case",
            "26",
            "--nvme-dir",
            str(nvme),
            "--output-dir",
            str(output),
            "--profile",
            "none",
            "--dry-run",
        ],
        env={**os.environ, "PYTHON": sys.executable},
        check=True,
        capture_output=True,
        text=True,
    )
    targets = [line.partition("] ")[2] for line in result.stdout.splitlines()]
    commands = [shlex.split(line) for line in result.stderr.splitlines()]
    for level, (target, command) in enumerate(zip(targets, commands, strict=True)):
        model_dir = Path(target).parent
        assert model_dir.parent.name.startswith(f"{23 + level}-cuda-graph-")
        assert f"-cg_{f'level{level}' if level else 'off'}-" in model_dir.name
        expected_level = [f"layer_by_layer.cuda_graph_level={level}"] if level else []
        assert [arg for arg in command if arg.startswith("layer_by_layer.cuda_graph_level=")] == expected_level
        assert {
            "--nproc-per-node=4",
            "layer_by_layer.parameter_tier=cpu",
            "layer_by_layer.activation_tier=nvme",
            "layer_by_layer.optimizer_tier=gpu",
            "layer_by_layer.copy_chunk_bytes=0",
            "model.cuda_graph_warmup_steps=3",
            "dataset.create_attention_mask=false",
            "rerun_state_machine.check_for_nan_in_loss=false",
            "ddp.check_for_nan_in_grad=false",
            f"layer_by_layer.nvme_dir={json.dumps(str(nvme / 'layer-by-layer-8-<unique>'))}",
        } <= set(command)
    assert len(targets) == 4
    assert not output.exists()


@pytest.mark.unit
def test_cuda_graph_parity_resolves_and_requires_matched_eager_reference(tmp_path):
    launch = {
        "model_type": "dense",
        "num_layers": 8,
        "seq_length": 4096,
        "micro_batch_size": 1,
        "global_batch_size": 16,
        "data_parallel_size": 4,
        "train_iters": 5,
        "tiny": True,
        "parameter_tier": "cpu",
        "activation_tier": "nvme",
        "activation_nvme_backend": "native",
        "optimizer_tier": "gpu",
        "optimizer_backend": None,
        "overlap_cpu_optimizer": False,
        "recipe_overrides": ["layer_by_layer.copy_chunk_bytes=0"],
    }
    metrics = {
        "activation_policy": "lazy",
        "activation_nvme_backend": "native",
        "recompute": "full",
        "recompute_group_size": 1,
        "weight_cast": "offline",
        "copy_chunk_bytes": 0,
        "fsdp_nvme_backend": "native",
        "fsdp_nvme_optimizer_only": False,
        "fsdp_layer_by_layer_overlap_cpu_optimizer": False,
    }
    eager = tmp_path / "23-cuda-graph-eager/model_cg_off/node0"
    graphed = tmp_path / "24-cuda-graph-iteration/model_cg_level1/node0"
    for level, case in enumerate((eager, graphed)):
        case.mkdir(parents=True)
        (case / "launch.json").write_text(json.dumps({**launch, "cuda_graph_level": level}))
        loss_lines = "".join(f"iteration {step} / 5 | lm loss: {10 - step}\n" for step in range(1, 6))
        (case / "train.log").write_text(f"{loss_lines}LAYER_BY_LAYER_RESULT {json.dumps(metrics)}\n")
    (eager / "case_passed").touch()

    command = [
        sys.executable,
        str(IMPLEMENTATION / "verify_case.py"),
        str(graphed),
        "--reference",
        "23-cuda-graph-eager",
        "--reference-dir",
        str(eager),
        "--loss-atol",
        "0.002",
        "--loss-rtol",
        "0.001",
    ]
    subprocess.run(command, check=True)
    evidence = json.loads((graphed / "parity.json").read_text())
    assert evidence["max_abs_loss_delta"] == 0.0
    (eager / "launch.json").write_text(json.dumps({**launch, "parameter_tier": "gpu", "cuda_graph_level": 0}))
    rejected = subprocess.run(command, capture_output=True, text=True)
    assert rejected.returncode == 1
    assert "requires a matched eager reference" in rejected.stderr


@pytest.mark.unit
@pytest.mark.parametrize(
    ("case_name", "profile"),
    [("01-gpu-reference", "none"), ("27-cpu-offload-throughput", "none"), ("27-cpu-offload-throughput", "nsys")],
)
def test_numbered_case_launches_with_installed_megatron(tmp_path, case_name, profile):
    env_dir = tmp_path / "training-venv"
    venv.EnvBuilder(symlinks=True).create(env_dir)
    python = env_dir / "bin/python"
    packages = Path(
        subprocess.check_output(
            [str(python), "-c", "import sys, sysconfig; sys.stdout.write(sysconfig.get_path('purelib'))"],
            text=True,
        )
    )

    schedule = packages / "megatron/core/pipeline_parallel/schedules.py"
    schedule.parent.mkdir(parents=True)
    schedule.write_text("# Installed Megatron source used by this fixture.\n")
    dist = packages / "megatron_core-99.1.dist-info"
    dist.mkdir()
    dist.joinpath("METADATA").write_text("Name: megatron-core\nVersion: 99.1\n")
    revision = "ab" * 20
    dist.joinpath("direct_url.json").write_text(
        json.dumps(
            {"url": "https://example.invalid/megatron-lm.git", "vcs_info": {"vcs": "git", "commit_id": revision}}
        )
    )

    worker = packages / "torch/distributed/run.py"
    worker.parent.mkdir(parents=True)
    worker.write_text(
        """
import os
import sys
from pathlib import Path

from megatron.core.pipeline_parallel import schedules

assert sys.executable == os.environ["LBL_TEST_PYTHON"]
assert any(arg.endswith("/scripts/training/run_recipe.py") for arg in sys.argv)
assert sys.executable in sys.argv
assert Path(schedules.__file__) == Path(os.environ["LBL_TEST_SCHEDULE"])
sys.stdout.write(os.environ["LBL_TEST_TRAIN_LOG"])
"""
    )
    tools = tmp_path / "bin"
    tools.mkdir()
    ip = tools / "ip"
    ip.write_text("#!/usr/bin/env bash\nprintf '%s\\n' '2: eth0 inet 192.0.2.1/24'\n")
    ip.chmod(0o755)
    uv = tools / "uv"
    uv.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        '[[ " $* " == *" --active "* ]]\n'
        'while [[ "$1" != python ]]; do shift; done\n'
        "shift\n"
        'exec "$VIRTUAL_ENV/bin/python" "$@"\n'
    )
    uv.chmod(0o755)
    nsys = tools / "nsys"
    nsys.write_text(
        """#!/usr/bin/env bash
set -eu
if [[ "$1" == --version ]]; then
    echo 'NVIDIA Nsight Systems version 2026.6.1'
    exit 0
fi
# This fixture supports capture only. An export on the training node fails.
[[ "$1" == profile ]]
shift
output="" trace_mode=""
while [[ "$1" == --* ]]; do
    case "$1" in
        --output=*) output="${1#*=}";;
        --cuda-graph-trace=*) trace_mode="${1#*=}";;
    esac
    shift
done
[[ -n "$output" && "$trace_mode" == node ]]
"$@"
echo 'synthetic Nsight capture' > "$output.nsys-rep"
"""
    )
    nsys.chmod(0o755)

    # Exercise the real Bash entry points in a layout with no sibling checkout.
    examples = tmp_path / "bridge/examples/scale-down/02-layer-by-layer"
    cases = examples / "02-implement"
    cases.mkdir(parents=True)
    for script in (IMPLEMENTATION / f"{case_name}.sh", IMPLEMENTATION / "implementation_common.sh", LAUNCHER):
        shutil.copyfile(script, cases / script.name if script.parent == IMPLEMENTATION else examples / script.name)
    (examples / "sweep.py").symlink_to(LAYER_BY_LAYER / "sweep.py")
    (cases / "verify_case.py").symlink_to(IMPLEMENTATION / "verify_case.py")

    steps = 5 if case_name == "27-cpu-offload-throughput" else 2
    metrics = {
        "schedule": "layer_by_layer",
        "parameter_backend": "megatron_fsdp",
        "fsdp_strategy": "optim_grads_params",
        "fsdp_cpu_offload": [],
        "world_size": 4,
        "layers": 8,
        "steps": steps,
        "loss": 7.0,
        "peak_allocated_bytes": 1024,
        "peak_reserved_bytes": 2048,
        "parameter_tier": "gpu",
        "activation_tier": "gpu",
        "optimizer_tier": "gpu",
        "optimizer_backend": "FusedAdam",
        "activation_policy": "lazy",
        "recompute": "full",
        "recompute_group_size": 1,
        "weight_cast": "offline",
        "copy_chunk_bytes": 4194304,
        "activation_nvme_backend": "native",
        "fsdp_nvme_backend": "native",
        "fsdp_nvme_optimizer_only": False,
        "fsdp_layer_by_layer_overlap_cpu_optimizer": False,
    }
    if case_name == "27-cpu-offload-throughput":
        metrics.update(
            fsdp_cpu_offload=["weight", "gradient", "optimizer"],
            fsdp_cpu_grad_accumulation=False,
            fsdp_layer_by_layer_cpu_optimizer=True,
            fsdp_layer_by_layer_overlap_cpu_optimizer=True,
            clip_grad=0.0,
            parameter_tier="cpu",
            activation_tier="cpu",
            optimizer_tier="cpu",
            optimizer_backend="grace_adam",
            weight_cast="online",
            activation_policy="greedy",
            gpu_optimizer_layers=1,
            gpu_optimizer_embedding=True,
            cuda_graph_level=2,
            cuda_graph_warmup_steps=3,
            cuda_graph_replay_steps=2,
            cuda_graph_replays=32,
        )
    iterations = "".join(
        f"iteration {step} / {steps} | elapsed time per iteration (ms): {3000.0 if step < steps else 1000.0}"
        f" | lm loss: {steps + 7 - step}.0\n"
        for step in range(1, steps + 1)
    )
    env = {
        **os.environ,
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "VIRTUAL_ENV": str(env_dir),
        "NSYS_BIN": str(nsys),
        "LBL_TEST_PYTHON": str(python),
        "LBL_TEST_SCHEDULE": str(schedule),
        "LBL_TEST_TRAIN_LOG": f"{iterations}LAYER_BY_LAYER_RESULT {json.dumps(metrics)}\n",
    }
    env.pop("MEGATRON_LM_DIR", None)
    env.pop("PYTHON", None)
    env.pop("PYTHONPATH", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    results = tmp_path / "results"
    profile_args = ("--profile", "none") if profile == "none" else ()
    proc = subprocess.run(
        [
            "bash",
            str(cases / f"{case_name}.sh"),
            "--output-dir",
            str(results),
            *profile_args,
            "--steps",
            str(steps),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    (result,) = (results / case_name).glob("model_*/node0")
    assert (result / "case_passed").is_file()
    launch = json.loads((result / "launch.json").read_text())
    assert launch["megatron_core_version"] == "99.1"
    assert launch["python_executable"] == str(python)
    assert launch["profile"] == profile
    if case_name == "27-cpu-offload-throughput":
        assert launch["model"] == "Qwen/Qwen3.8-27B"
        assert launch["cuda_graph_level"] == 2
        if profile == "nsys":
            assert launch["nsys_cuda_graph_trace"] == "node"
            assert (result / launch["nsys_report"]).stat().st_size > 0
            assert not list(result.glob("*.sqlite"))
        else:
            throughput = json.loads((result / "throughput.json").read_text())
            assert throughput["step_ms"] == {"5": 1000.0}
            assert throughput["median_tokens_per_second"] == 262144
    assert (result / "megatron_lm_revision.txt").read_text().strip() == revision
    hashes = json.loads((result / "source_sha256.json").read_text())
    assert (
        hashes["megatron-lm/megatron/core/pipeline_parallel/schedules.py"]
        == hashlib.sha256(schedule.read_bytes()).hexdigest()
    )


@pytest.mark.unit
def test_trace_checks_weight_copy_and_rejects_opposite_cast():
    spec = importlib.util.spec_from_file_location("analyse_copy_trace", IMPLEMENTATION / "analyse_copy_trace.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with sqlite3.connect(":memory:") as db:
        db.executescript(
            """
            CREATE TABLE NVTX_EVENTS (globalTid, start, end, text, textId);
            CREATE TABLE StringIds (id, value);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (correlationId, globalTid, start, end);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
                correlationId, globalPid, deviceId, streamId, start, end, bytes
            );
            INSERT INTO NVTX_EVENTS VALUES (16777217, 1, 8, 'fsdp.weight.h2d bucket=0', NULL);
            INSERT INTO NVTX_EVENTS VALUES (16777217, 20, 29, 'fsdp.weight.online_cast bucket=0', NULL);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (4, 16777217, 3, 5);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (4, 16777216, 0, 2, 10, 15, 65536);
            """
        )
        module._check_weight_cast(db, "online")
        with pytest.raises(ValueError, match="missing weight H2D or offline"):
            module._check_weight_cast(db, "offline")
        db.execute("INSERT INTO NVTX_EVENTS VALUES (16777217, 50, 80, 'fsdp.cpu_optimizer.publish bucket=0', NULL)")
        with pytest.raises(ValueError, match="unexpected offline"):
            module._check_weight_cast(db, "online")


@pytest.mark.unit
def test_priority_trace_rejects_gradient_on_legacy_stream(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("analyse_copy_trace", IMPLEMENTATION / "analyse_copy_trace.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    copies = [
        (16777216, 0, 1, "activation.offload.dx", 10, 20, 16384),
        (16777216, 0, 2, "fsdp.cpu_grad.d2h bucket=0", 21, 25, 1048576),
    ]
    monkeypatch.setattr(
        module, "_read", lambda db, table, column: copies if table == "CUPTI_ACTIVITY_KIND_MEMCPY" else []
    )
    required = ("activation.offload.dx", "fsdp.cpu_grad.d2h")
    with pytest.raises(ValueError, match="limit 65536"):
        module._analyze(None, tmp_path / "trace.csv", 65536, required)
    copies[1] = (16777216, 0, 2, "fsdp.cpu_grad.d2h bucket=0", 21, 25, 65536)
    with pytest.raises(ValueError, match="did not use the priority dx copy stream"):
        module._analyze(None, tmp_path / "trace.csv", 65536, required)
    copies[1] = (16777216, 0, 1, "fsdp.cpu_grad.d2h bucket=0", 21, 25, 65536)
    assert module._analyze(None, tmp_path / "trace.csv", 65536, required) == set(required)
