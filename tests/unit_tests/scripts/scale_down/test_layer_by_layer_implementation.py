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
def test_numbered_case_launches_with_installed_megatron(tmp_path):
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

    # Exercise the real Bash entry points in a layout with no sibling checkout.
    examples = tmp_path / "bridge/examples/scale-down/02-layer-by-layer"
    cases = examples / "02-implement"
    cases.mkdir(parents=True)
    for script in (IMPLEMENTATION / "01-gpu-reference.sh", IMPLEMENTATION / "implementation_common.sh", LAUNCHER):
        shutil.copyfile(script, cases / script.name if script.parent == IMPLEMENTATION else examples / script.name)
    (examples / "sweep.py").symlink_to(LAYER_BY_LAYER / "sweep.py")
    (cases / "verify_case.py").symlink_to(IMPLEMENTATION / "verify_case.py")

    metrics = {
        "schedule": "layer_by_layer",
        "parameter_backend": "megatron_fsdp",
        "fsdp_strategy": "optim_grads_params",
        "fsdp_cpu_offload": [],
        "world_size": 4,
        "layers": 8,
        "steps": 2,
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
    env = {
        **os.environ,
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "VIRTUAL_ENV": str(env_dir),
        "LBL_TEST_PYTHON": str(python),
        "LBL_TEST_SCHEDULE": str(schedule),
        "LBL_TEST_TRAIN_LOG": (
            "iteration 1 / 2 | lm loss: 8.0\n"
            "iteration 2 / 2 | lm loss: 7.0\n"
            f"LAYER_BY_LAYER_RESULT {json.dumps(metrics)}\n"
        ),
    }
    env.pop("MEGATRON_LM_DIR", None)
    env.pop("PYTHON", None)
    env.pop("PYTHONPATH", None)
    results = tmp_path / "results"
    proc = subprocess.run(
        [
            "bash",
            str(cases / "01-gpu-reference.sh"),
            "--output-dir",
            str(results),
            "--profile",
            "none",
            "--steps",
            "2",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    (result,) = (results / "01-gpu-reference").glob("model_*/node0")
    assert (result / "case_passed").is_file()
    launch = json.loads((result / "launch.json").read_text())
    assert launch["megatron_core_version"] == "99.1"
    assert launch["python_executable"] == str(python)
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
