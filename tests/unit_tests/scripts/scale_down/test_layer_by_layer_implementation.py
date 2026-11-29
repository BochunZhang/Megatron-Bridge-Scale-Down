import importlib.util
import os
import shlex
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]
LAYER_BY_LAYER = ROOT / "examples/scale-down/02-layer-by-layer"
IMPLEMENTATION = LAYER_BY_LAYER / "02-implement"
LAUNCHER = LAYER_BY_LAYER / "run_pretrain_layer_by_layer.sh"


@pytest.mark.unit
def test_nsys_uses_explicit_installation(tmp_path):
    fake = tmp_path / "nsys"
    fake.write_text("#!/usr/bin/env bash\nprintf '%s\\n' 'NVIDIA Nsight Systems version 2026.4.1.9'\n")
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    env.pop("NSYS_BIN", None)
    probe = ["bash", str(LAUNCHER), "--nsys-version-check", "2026.4.1"]
    default = subprocess.check_output([*probe[:2], "--nsys-binary", probe[-1]], env=env, text=True)
    assert Path(default.strip()) == ROOT / "NsightSystems-2026.4.1/bin/nsys"
    env["NSYS_BIN"] = "nsys"
    assert subprocess.run(probe, env=env, capture_output=True).returncode == 2
    env["NSYS_BIN"] = str(fake)
    assert subprocess.check_output(probe, env=env, text=True).strip().endswith("2026.4.1.9")
    assert subprocess.run([*probe[:-1], "2026.4.11"], env=env, capture_output=True).returncode == 2


@pytest.mark.unit
@pytest.mark.parametrize(("case", "cast"), [("02-offline-cast", "offline"), ("03-online-cast", "online")])
def test_cast_cases_compare_host_master_placement(tmp_path, case, cast):
    root = tmp_path / "results with spaces"
    script = IMPLEMENTATION / (case + ".sh")
    env = {**os.environ, "PYTHON": sys.executable, "NSYS_BIN": "/example/NsightSystems-2026.4.1/bin/nsys"}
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
    env = {**os.environ, "PYTHON": sys.executable, "NSYS_BIN": "/example/NsightSystems-2026.4.1/bin/nsys"}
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
