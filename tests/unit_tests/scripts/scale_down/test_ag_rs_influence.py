# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for the single-collective GB200 sweep."""

import csv
import importlib
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock
from zipfile import ZipFile

import pytest


pytestmark = pytest.mark.unit
SUITE = Path(__file__).resolve().parents[4] / "examples/scale-down/06-motivation/01-ag-rs-influence-on-comp"
POINTWISE_KERNELS = {
    "q_copy": "void at::native::elementwise_kernel<at::native::direct_copy_kernel_cuda(c10::BFloat16)>",
    "attn_gate": "triton_poi_fused__to_copy_copy__mul_sigmoid_0",
    "residual_add": "void at::native::vectorized_elementwise_kernel<at::native::CUDAFunctor_add<c10::BFloat16>>",
    "swiglu": "triton_poi_fused_copy__mul_silu_split_0",
    "swiglu_bwd": "triton_poi_fused_add_cat_copy__mul_rsub_sigmoid_silu_split_0",
}


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(SUITE))
    for name in ("sweep", "analyse", "benchmark", "plot"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    loaded = [importlib.import_module(name) for name in ("sweep", "benchmark", "plot")]
    yield loaded
    for name in ("sweep", "analyse", "benchmark", "plot"):
        sys.modules.pop(name, None)


def _launch(gpus: int, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", SUITE / "run_gb200.sh", "--dry-run", "--gpu", str(gpus), "--nnode", str(gpus // 4), *args],
        env=dict(os.environ, NODE_RANK="0"),
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("world,ag,rs", [(4, 4, 6), (8, 2, 4), (16, 1, 2), (32, 1, 1), (64, 1, 1)])
def test_matrix(world: int, ag: int, rs: int) -> None:
    result = _launch(world)
    assert result.returncode == 0, result.stderr
    workloads = {
        "gemm": (4096, 17408, 5120),
        "gemm_dw": (5120, 17408, 4096),
        "gemm_sensitive": (4096, 6144, 5120),
        "gemm_sensitive_margin": (4096, 6144, 5120),
        "rmsnorm": (98304, 256, 0),
        "rmsnorm_hidden": (4096, 5120, 0),
        "q_copy": (4096, 6144, 0),
        "attn_gate": (4096, 6144, 0),
        "residual_add": (4096, 5120, 0),
        "swiglu": (4096, 17408, 0),
        "swiglu_bwd": (4096, 34816, 0),
    }
    variants = 2 * len(workloads)
    for op, count in (("AG", ag), ("RS", rs)):
        sweep = " ".join(f"{count}x{w}={count * w}{'*' if w == 16 else ''}" for w in range(16, 0, -1))
        assert result.stdout.count(f"{op} CTA x warps/CTA = total (* model)  {sweep}\n") == variants
    assert result.stdout.count("--nproc_per_node=4") == variants
    assert result.stdout.count("--cuda-graph-trace=node") == variants
    assert "GB200 1800 MHz" in result.stdout
    for workload, shape in workloads.items():
        margin = rs if workload == "gemm_sensitive_margin" else None
        for passive in (False, True):
            variant = workload + ("_recv_only" if passive else "")
            assert (
                f"DP{world} {variant} {shape} solo + 32 graphs  GEMM margin={margin}  RMSNorm margin={rs}"
                f"  rank0 passive={passive}  compute_sync=back_to_back"
            ) in result.stdout
            assert result.stdout.count(f"benchmark.py --variant {variant} ") == 1


def test_exact_total_warps_and_odd_ctas():
    result = _launch(8, "--variant", "gemm", "--cta", "model", "--warps", ",".join(map(str, range(16, 0, -1))))
    assert result.returncode == 0
    assert "2x16=32* 2x15=30 2x14=28" in result.stdout
    assert "2x2=4 2x1=2" in result.stdout
    result = _launch(64, "--variant", "rmsnorm", "--ag-cta", "3,7", "--rs-cta", "64", "--warps", "31,1")
    assert result.returncode == 0
    assert "3x31=93 3x1=3 7x31=217 7x1=7" in result.stdout
    assert "64x31=1984 64x1=64" in result.stdout


def test_one_by_one_and_small_message_controls() -> None:
    result = _launch(8, "--variant", "gemm_sensitive_recv_only", "--one-by-one", "--size-mib", "1")
    assert result.returncode == 0, result.stderr
    assert "rank0 passive=True  compute_sync=external_event" in result.stdout
    assert "RS CTA x warps/CTA = total (* model)  2x16=32*" in result.stdout
    assert "--one-by-one" in result.stdout
    result = _launch(4, "--variant", "gemm", "--cta", "1", "--warps", "32,2", "--no-model")
    assert result.returncode == 0 and result.stdout.count("1x32=32 1x2=2") == 2
    result = _launch(8, "--variant", "gemm_sensitive_margin_recv_only", "--gemm-margin", "9")
    assert result.returncode == 0 and "GEMM margin=9  RMSNorm margin=4  rank0 passive=True" in result.stdout


@pytest.mark.parametrize("variant", ["gemm", "gemm_recv_only", "gemm_dw", "gemm_dw_recv_only"])
def test_fc2_gemm_operands_and_reference(
    modules: list[ModuleType], monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    torch = pytest.importorskip("torch")
    _, bench, _ = modules
    gemm = Mock()
    monkeypatch.setitem(sys.modules, "transformer_engine_torch", Mock())
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.cpp_extensions.gemm", gemm)
    # Distinct dimensions expose transposition mistakes without allocating the training tensors.
    cfg = {"variant": variant, "shape": (13, 11, 7), "kernels": 2}
    calls, checks = bench._workload(cfg, "cpu")
    assert len(calls) == len(checks) == 2
    dw = variant.startswith("gemm_dw")
    for call, (sample, reference) in zip(calls, checks, strict=True):
        call()
        args, kwargs = gemm.general_gemm.call_args
        rhs, dy = args
        out = kwargs["out"]
        assert kwargs["layout"] == ("NT" if dw else "NN")
        assert kwargs["grad"] is True and kwargs["accumulate"] is False
        assert kwargs["out_dtype"] == out.dtype == dy.dtype == rhs.dtype == torch.bfloat16
        assert dy.shape == ((7, 13) if dw else (13, 7))
        assert rhs.shape == (7, 11) and out.shape == (13, 11)
        assert dy.is_contiguous() and rhs.is_contiguous()
        out.copy_(torch.einsum("km,kn->mn" if dw else "mk,kn->mn", dy.float(), rhs.float()))
        torch.testing.assert_close(sample, out[:8, :8])
        torch.testing.assert_close(reference, out[:8, :8])
    first, second = gemm.general_gemm.call_args_list
    assert first.kwargs["out"] is not second.kwargs["out"]
    assert all(a is not b for a, b in zip(first.args, second.args, strict=True))


@pytest.mark.parametrize("suffix", ["", "_recv_only"])
def test_q_copy_packed_groups(modules: list[ModuleType], suffix: str) -> None:
    torch = pytest.importorskip("torch")
    _, bench, _ = modules
    cfg = {"variant": "q_copy" + suffix, "shape": (9, 6144, 0), "kernels": 2}
    calls, checks = bench._workload(cfg, "cpu")
    assert len(calls) == len(checks) == 2
    assert calls[0].args[0].data_ptr() != calls[1].args[0].data_ptr()
    assert checks[0][0].data_ptr() != checks[1][0].data_ptr()
    for call, (sample, ref) in zip(calls, checks, strict=True):
        (q,) = call.args
        assert q.shape == (9, 1, 4, 1536)
        assert q.stride() == (14336, 14336, 3584, 1) and q.storage_offset() == 0
        assert sample.is_contiguous() and sample.dtype == q.dtype == torch.bfloat16
        sample.fill_(float("nan"))
        call()
        expected = q.reshape(9, 1, 24, 256)[:8].reshape(8, 6144)
        assert torch.equal(sample, expected) and torch.equal(ref, expected)


@pytest.mark.parametrize("name", ["attn_gate", "residual_add", "swiglu", "swiglu_bwd"])
@pytest.mark.parametrize("suffix", ["", "_recv_only"])
def test_pointwise_operands_and_reference(
    modules: list[ModuleType], monkeypatch: pytest.MonkeyPatch, name: str, suffix: str
) -> None:
    torch = pytest.importorskip("torch")
    _, bench, _ = modules
    # Exercise the expressions on CPU without requiring a compiler in unit tests.
    compile_fn = Mock(side_effect=lambda fn, **kwargs: fn)
    monkeypatch.setattr(torch, "compile", compile_fn)
    n = 22 if name == "swiglu_bwd" else 11
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        calls, checks = bench._workload({"variant": name + suffix, "shape": (9, n, 0), "kernels": 2}, "cpu")
    if name == "residual_add":
        compile_fn.assert_not_called()
    else:
        compile_fn.assert_called_once()
        assert compile_fn.call_args.kwargs["fullgraph"] is True
        assert compile_fn.call_args.kwargs["options"]["triton.cudagraphs"] is False
    assert len(calls) == len(checks) == 2
    assert calls[0].args[0].data_ptr() != calls[1].args[0].data_ptr()
    assert checks[0][0].data_ptr() != checks[1][0].data_ptr()
    for call, (sample, ref) in zip(calls, checks, strict=True):
        x = call.args[0].float()
        assert sample.shape == (8, n) and sample.dtype == call.args[0].dtype == torch.bfloat16
        if name.startswith("swiglu"):
            assert x.shape == (9, 22)
            gate, up = x.requires_grad_().chunk(2, dim=-1)
            expected = torch.nn.functional.silu(gate) * up
            if name == "swiglu_bwd":
                dy = call.keywords["dy"].float()
                assert dy.shape == (9, 11)
                (expected,) = torch.autograd.grad(expected, x, dy)
        else:
            other = (call.args[1] if name == "residual_add" else call.keywords["gate"]).float()
            assert x.shape == other.shape == (9, 11)
            expected = x + other if name == "residual_add" else x * other.sigmoid()
        sample.fill_(float("nan"))
        call()
        torch.testing.assert_close(ref, expected[:8].bfloat16())
        torch.testing.assert_close(sample, ref, atol=0.02, rtol=0.015)


def test_compute_dependencies(modules, monkeypatch):
    _, bench, _ = modules
    stream = Mock()
    events = Mock(side_effect=lambda **kwargs: Mock())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(Event=events)))
    calls = [Mock() for _ in range(3)]
    assert bench._compute_steps(calls, stream, one_by_one=False) == calls
    events.assert_not_called()
    steps = bench._compute_steps(calls, stream, one_by_one=True)
    assert steps[::3] == calls
    for step in steps:
        step()
    assert events.call_count == stream.wait_event.call_count == 2
    assert all(c.kwargs == {"external": True} for c in events.call_args_list)
    for call in stream.wait_event.call_args_list:
        call.args[0].record.assert_called_once_with(stream)


@pytest.mark.parametrize(
    "option,value", [("--warps", "33"), ("--warps", "1,1"), ("--cta", "0"), ("--rs-cta", "65"), ("--op", "ce")]
)
def test_reject_invalid_grid(option, value):
    assert _launch(8, option, value).returncode != 0


def test_ready_slots_and_missing_shards(modules):
    sweep, bench, _ = modules
    point = sweep.Point("ag", 2, 15, False)
    words = [(15 << 16) + 1, (15 << 16) + 156] + [0] * 62
    assert bench._sm_ids(words, point) == [0, 155]
    for i, bad in [(0, 0), (1, 16 << 16), (2, 1)]:
        broken = words.copy()
        broken[i] = bad
        with pytest.raises(RuntimeError):
            bench._sm_ids(broken, point)
    for op in ("ag", "rs"):
        assert bench._expected(op, index=0, world=8, passive=True) == -1
    assert bench._expected("ag", index=1, world=8, passive=True) == 2
    assert bench._expected("rs", index=3, world=8, passive=True) == 20


def _fixture(db: sqlite3.Connection, cfg: dict[str, Any]) -> None:
    # Time in ns. Fixed 10 us sampling with different response and request byte totals.
    db.executescript("""
    CREATE TABLE StringIds(id,value);
    CREATE TABLE NVTX_EVENTS(text,textId,globalTid,start,end);
    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid,start,correlationId,nameId);
    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid,correlationId,deviceId,graphId,graphNodeId,streamId,start,end,
        demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,clusterX,clusterY,clusterZ,maxActiveClusters,dynamicSharedMemory);
    CREATE TABLE TARGET_INFO_GPU(uuid,id,pwGpuId);
    CREATE TABLE TARGET_INFO_GPU_METRICS(typeId,metricId,metricName);
    CREATE TABLE GPU_METRICS(timestamp,typeId,metricId,value);
    INSERT INTO TARGET_INFO_GPU VALUES ('GPU-target',2,3);
    INSERT INTO StringIds VALUES (1,'cudaGraphLaunch_v10000'),(2,'gemm_kernel'),
      (3,'ncclSymkDevKernel_AllGather_STMC(args)'),(4,'ncclSymkDevKernel_ReduceScatter_LDMC_sum_bf16(args)');
    """)
    if cfg["variant"].startswith("rmsnorm"):
        db.execute("UPDATE StringIds SET value='rmsnorm_fwd_kernel' WHERE id=2")
    workload = cfg["variant"].removesuffix("_recv_only")
    if workload in POINTWISE_KERNELS:
        db.execute("UPDATE StringIds SET value=? WHERE id=2", (POINTWISE_KERNELS[workload],))
    names = [
        "SM Active [Throughput %]",
        "DRAM Read",
        "DRAM Write",
        "C2C RX User Data",
        "C2C TX User Data",
        "NVLink RX Requests User Data",
        "NVLink TX Requests User Data",
        "NVLink RX Responses User Data",
        "NVLink TX Responses User Data",
    ]
    for i, name in enumerate(names):
        db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (259,?,?)", (i, name))
    db.execute("INSERT INTO TARGET_INFO_GPU VALUES ('GPU-peer',3,4)")
    db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (260,0,'SM Active')")
    for i, (op, key) in enumerate(cfg["cases"], 1):
        base = i * 200000
        db.execute(
            "INSERT INTO NVTX_EVENTS VALUES (?,NULL,16777217,?,?)", (f"influence/0/{op}/{key}/0", base, base + 500)
        )
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (16777217,?,?,1)", (base + 1, i))
        insert = "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(16777216,?,2,?, ?,4,?,?, ?,?,1,1,?,1,1,1,1,1,76,0)"
        duration = 40000 if op == "solo" else 60000
        db.execute(insert, (i, i, 1, base + 10000, base + 10000 + duration, 2, 2176, 256))
        # A second process may have identical CUDA correlation IDs.
        db.execute(
            "INSERT INTO NVTX_EVENTS VALUES (?,NULL,33554433,?,?)", (f"influence/1/{op}/{key}/0", base, base + 500)
        )
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (33554433,?,?,1)", (base + 1, i))
        peer = insert.replace("16777216,?,2", "33554432,?,3")
        db.execute(peer, (i, i, 1, base + 10000, base + 10000 + duration, 2, 2176, 256))
        for t in range(base, base + 90001, 10000):
            db.execute("INSERT INTO GPU_METRICS VALUES (?,260,0,98)", (t,))
            if op == "solo":
                db.execute("INSERT INTO GPU_METRICS VALUES (?,259,0,95)", (t,))
        if op == "solo":
            continue
        db.execute(peer, (i, i, 2, base, base + 90000, 3 if op == "ag" else 4, key // 100, (key % 100) * 32))
        if not cfg["recv_only"]:
            db.execute(insert, (i, i, 2, base, base + 90000, 3 if op == "ag" else 4, key // 100, (key % 100) * 32))
        for t in range(base, base + 90001, 10000):
            for j in range(len(names)):
                value = {
                    0: 90 if t < base + 50000 else 20,
                    5: 4500000 if op == "ag" else 0,
                    8: 3300000 if op == "rs" else 0,
                }.get(j, 0)
                db.execute("INSERT INTO GPU_METRICS VALUES (?,259,?,?)", (t, j, value))


def _rank_metadata(
    sweep: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variant: str, world: int = 4
) -> tuple[dict[str, Any], dict[str, Any]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sweep",
            "--gpu",
            str(world),
            "--variant",
            variant,
            "--warps",
            "2",
            "--no-model",
            "--groups",
            "1",
            "--kernels",
            "1",
        ],
    )
    cfg = sweep.configuration(sweep.arguments())
    passive = cfg["recv_only"]
    cfg.update(
        rank=0,
        local_world=2,
        uuid="target",
        sync="after_open_all_ctas",
        sm_mhz_before=1800,
        sm_mhz_after=1800,
        nccl=[2, 32, 3],
        nccl_sha256="fixture",
        launches=[],
    )
    for op, key in cfg["cases"]:
        ids = list(range(key // 100))
        cfg["launches"].append(
            dict(op=op, key=key, repeat=0, sm_ids=[] if passive else ids, rank1_notifications=ids if passive else [])
        )
    (tmp_path / "rank0.json").write_text(json.dumps(cfg))
    peer = dict(
        cfg,
        rank=1,
        uuid="peer",
        launches=[
            dict(event, sm_ids=list(range(event["key"] // 100)), rank1_notifications=[]) for event in cfg["launches"]
        ],
    )
    (tmp_path / "rank1.json").write_text(json.dumps(peer))
    return cfg, peer


@pytest.mark.parametrize("name", POINTWISE_KERNELS)
def test_reject_wrong_pointwise_kernel(
    modules: list[ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    sweep, _, plot = modules
    cfg, _ = _rank_metadata(sweep, monkeypatch, tmp_path, name + "_recv_only")
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        _fixture(db, cfg)
        configs = plot._metadata(tmp_path)
        for other, kernel in POINTWISE_KERNELS.items():
            if other != name:
                db.execute("UPDATE StringIds SET value=? WHERE id=2", (kernel,))
                with pytest.raises(ValueError, match=f"Unexpected kernel for {name}"):
                    plot._rows(db, configs)
        db.execute("UPDATE StringIds SET value=? WHERE id=2", (POINTWISE_KERNELS[name],))
        db.execute("""
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL
            SELECT globalPid,correlationId,deviceId,graphId,3,streamId,end,end+1000,
                   demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,clusterX,clusterY,clusterZ,maxActiveClusters,dynamicSharedMemory
            FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE demangledName=2
        """)
        with pytest.raises(ValueError, match="Unexpected or unordered"):
            plot._rows(db, configs)


@pytest.mark.parametrize("variant", ["gemm", "gemm_recv_only", "gemm_sensitive_recv_only"])
def test_sqlite_to_plot(modules, monkeypatch, tmp_path, variant):
    sweep, _, plot = modules
    cfg, peer = _rank_metadata(sweep, monkeypatch, tmp_path, variant)
    passive = cfg["recv_only"]
    path = tmp_path / "trace.sqlite"
    with closing(sqlite3.connect(path)) as db:
        _fixture(db, cfg)
        db.commit()
    monkeypatch.setattr(sys, "argv", ["plot", str(path), "-o", str(tmp_path)])
    plot.main()
    with (tmp_path / "summary.csv").open() as f:
        summary = {r["op"]: r for r in csv.DictReader(f)}
    assert float(summary["rs"]["slowdown_pct"]) == 50
    assert float(summary["ag"]["gbps"]) == 450
    assert float(summary["rs"]["gbps"]) == 330
    assert int(summary["ag"]["sm_max"]) == (0 if passive else 4)
    assert summary["ag"]["last_sm_tail_median_us"] == "20.0"
    assert summary["solo"]["last_sm_tails"] == "0"
    with (tmp_path / "sm_tails.csv").open() as stream:
        tails = {(int(r["rank"]), r["op"]): r for r in csv.DictReader(stream)}
    assert len(tails) == 6
    assert tails[0, "ag"]["sm_tail_status"] == "detected"
    assert tails[0, "ag"]["sm_tail_start_ns"] == "450000"
    assert tails[1, "ag"]["sm_tail_status"] == tails[0, "solo"]["sm_tail_status"] == "not_detected"
    assert (tmp_path / "warps-bandwidth.svg").stat().st_size > 1000
    assert (tmp_path / "bandwidth-slowdown.png").stat().st_size > 1000
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        configs = plot._metadata(tmp_path)
        if passive:
            rows = plot._rows(db, configs)
            assert next(r for r in rows if r["op"] == "ag")["coverage_rank"] == 1
            peer["launches"][1]["sm_ids"][0] = 17
            (tmp_path / "rank1.json").write_text(json.dumps(peer))
            with pytest.raises(ValueError, match="notifications"):
                plot._metadata(tmp_path)
            db.execute("UPDATE GPU_METRICS SET value=300000 WHERE metricId=6")
            with pytest.raises(ValueError, match="Unexpected rank 0"):
                plot._rows(db, configs)
        else:
            db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=start+40000 WHERE demangledName=3")
            rows = plot._rows(db, configs)
            assert next(r for r in rows if r["op"] == "ag")["reason"] == "uncovered"
            db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET blockX=512 WHERE demangledName=3")
            with pytest.raises(ValueError, match="geometry"):
                plot._rows(db, configs)


def _collect(root: Path, *args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", SUITE / "simplify.sh", "--results-root", root, *args],
        capture_output=True,
        text=True,
    )


def test_download_latest_raw_and_detect_incomplete(modules, monkeypatch, tmp_path):
    sweep, _, _ = modules
    (tmp_path / "dp4-20261230-010000").mkdir()
    for world in (4, 8):
        batch = tmp_path / f"dp{world}-20261230-020000"
        for variant in sweep.SHAPES:
            node = batch / variant / "node0"
            _rank_metadata(sweep, monkeypatch, node, variant, world)
            (node / f"{variant}-dp{world}.nsys-rep").write_bytes(b"test trace")
            (node / "command.txt").write_text("command")
            (node / "benchmark.log").write_text("log")
            (node / "nccl-host.log").write_text("not selected")
            (node.parent / "node1").mkdir()
            (node.parent / "node1/rank2.json").write_text("{}")
    result = _collect(tmp_path, "--gpu", "4", "8", "--check-only")
    assert result.returncode == 0, result.stderr
    reports = 2 * len(sweep.SHAPES)
    assert f"Checked {reports} reports" in result.stderr
    assert not list(tmp_path.glob("*.zip"))
    result = _collect(tmp_path)
    assert result.returncode == 0, result.stderr
    (output,) = tmp_path.glob("ag-rs-dp4-dp8-raw-*.zip")
    with ZipFile(output) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert len(manifest["source_reports"]) == reports
        assert all(archive.read(p) == b"test trace" for p in manifest["source_reports"])
        assert len(archive.namelist()) == 5 * reports + 1
        assert all(
            "010000" not in name and "/node1/" not in name and "nccl-" not in name for name in archive.namelist()
        )
    assert _collect(tmp_path, "-o", output).returncode != 0
    (tmp_path / "dp8-20261230-030000").mkdir()
    result = _collect(tmp_path)
    assert result.returncode != 0 and "dp8-20261230-030000" in result.stderr
    assert list(tmp_path.glob("*.zip")) == [output]
    assert _collect(tmp_path, "--run", batch.name, "--check-only").returncode == 0
    (batch / "gemm/node0/rank1.json").unlink()
    (batch / "rmsnorm/node0/rmsnorm-dp8.nsys-rep").write_bytes(b"")
    result = _collect(tmp_path, "--run", batch.name)
    assert result.returncode != 0
    assert "rank metadata" in result.stderr and "rmsnorm-dp8.nsys-rep" in result.stderr


def test_summary_only_export_and_failure(
    modules: list[ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sweep, _, _ = modules
    for variant in sweep.SHAPES:
        node = tmp_path / "dp4-20261230-150000" / variant / "node0"
        cfg, _ = _rank_metadata(sweep, monkeypatch, node, variant)
        report = node / f"{variant}-dp4.nsys-rep"
        with closing(sqlite3.connect(report)) as db:
            _fixture(db, cfg)
            if variant == "gemm_sensitive_recv_only":
                db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=start+30000 WHERE correlationId=1")
            db.commit()
    # This fixture is already SQLite. Stand in only for the Nsys CLI export step.
    cli = tmp_path / "nsys"
    cli.write_text('#!/bin/sh\nset -eu\ntest "$1" = export\ncp "$5" "${4#--output=}"\n')
    cli.chmod(0o755)
    args = ("--summary-only", "--nsys-bin", cli)
    result = _collect(tmp_path, *args)
    assert result.returncode == 0, result.stderr
    (output,) = tmp_path.glob("ag-rs-dp4-summary-*.zip")
    with ZipFile(output) as archive:
        assert not any(name.endswith((".nsys-rep", ".sqlite")) for name in archive.namelist())
        for name in ("kernels", "replays", "summary", "sm_active", "sm_tails"):
            entries = csv.DictReader(archive.read(f"analysis/{name}.csv").decode().splitlines())
            assert {(r["variant"], r["op"]) for r in entries} == {
                (variant, op) for variant in sweep.SHAPES for op in ("solo", "ag", "rs")
            }
        for name in ("bandwidth-slowdown", "warps-bandwidth"):
            svg = archive.read(f"analysis/{name}.svg").decode()
            for label in (
                "FC2 dX",
                "FC2 dW",
                "Q RMSNorm",
                "Hidden RMSNorm",
                "Pointwise",
                "Q copy",
                "Attention gate",
                "Residual add",
                "SwiGLU",
                "SwiGLU backward",
                "Rank 0 passive",
                "Rank 0 active",
            ):
                assert label in svg
        original = archive.read("analysis/sm_tails.csv")
        sm = list(csv.DictReader(archive.read("analysis/sm_active.csv").decode().splitlines()))
        assert len(sm) == len(sweep.SHAPES) * 2 * (4 + 6 + 6) - 2
        assert {r["op"] for r in sm} == {"solo", "ag", "rs"}
        assert all(r["scope"] == "exclusive" for r in sm)
        assert [float(r["sm_active_pct"]) for r in sm if r["op"] == "ag" and r["rank"] == "0"] == (
            [90] * 4 + [20] * 2
        ) * len(sweep.SHAPES)
        assert json.loads(archive.read("manifest.json"))["sm_tail"] == {"ratio": 0.5, "min_samples": 2}
        rows = list(csv.DictReader(archive.read("analysis/summary.csv").decode().splitlines()))
        assert {r["op"]: float(r["gbps"]) for r in rows} == {"solo": 0, "ag": 450, "rs": 330}
        assert len(rows) == 3 * len(sweep.SHAPES)
        for row in rows:
            variant = row["variant"]
            assert row["passive"] == str(variant.endswith("_recv_only"))
            assert row["baseline_variant"] == variant.replace("_margin", "")
            assert float(row["solo_us"]) == (30 if row["baseline_variant"] == "gemm_sensitive_recv_only" else 40)
            if row["op"] != "solo":
                assert row["last_sm_tails"] == "1"
    rescored = tmp_path / "again.csv"
    subprocess.run([sys.executable, SUITE / "sm_tail.py", output, "-o", rescored], check=True)
    assert rescored.read_bytes() == original
    stricter = tmp_path / "stricter.csv"
    subprocess.run(
        [sys.executable, SUITE / "sm_tail.py", output, "--sm-tail-min-samples", "3", "-o", stricter], check=True
    )
    with stricter.open() as stream:
        tails = list(csv.DictReader(stream))
    assert next(r for r in tails if r["op"] == "rs" and r["rank"] == "0")["sm_tail_status"] == "short_dip"
    incomplete = tmp_path / "diagnostic.zip"
    result = _collect(tmp_path, *args, "--min-gbps", "400", "-o", incomplete)
    assert result.returncode == 1 and "Download" in result.stderr
    with ZipFile(incomplete) as archive:
        assert json.loads(archive.read("manifest.json"))["timing_status"] == "incomplete"
        assert archive.read("analysis/sm_tails.csv") == original
    cli.write_text("#!/bin/sh\nexit 1\n")
    failed = tmp_path / "failed.zip"
    assert _collect(tmp_path, *args, "-o", failed).returncode != 0
    assert report.is_file() and not failed.exists()


def test_margin_pair_rejects_different_sm_reservations(
    modules: list[ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sweep, _, plot = modules
    variants = ("gemm_sensitive_margin", "gemm_sensitive_margin_recv_only")
    controls: dict[str, object] = {}
    for variant in variants:
        node = tmp_path / "dp4-20261230-150000" / variant / "node0"
        _rank_metadata(sweep, monkeypatch, node, variant)
        (node / f"{variant}-dp4.nsys-rep").write_bytes(b"trace")
        plot.check_sweep(plot._metadata(node)[0], controls)
    for path in node.glob("rank*.json"):
        cfg = json.loads(path.read_text())
        cfg.update(gemm_margin=7, gemm_sm_target=145)
        path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="gemm_margin differs"):
        plot.check_sweep(plot._metadata(node)[0], controls)
    result = _collect(tmp_path, "--variant", *variants, "--check-only")
    assert result.returncode != 0 and "gemm_margin differs" in result.stderr


def test_margin_matches_plain_solo_across_reports(modules, monkeypatch, tmp_path, caplog):
    sweep, _, plot = modules
    paths = []
    for variant, solo_ns in (("gemm_sensitive_margin", 50000), ("gemm_sensitive", 40000)):
        node = tmp_path / variant
        cfg, _ = _rank_metadata(sweep, monkeypatch, node, variant)
        paths.append(node / "trace.sqlite")
        with closing(sqlite3.connect(paths[-1])) as db:
            _fixture(db, cfg)
            db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=start+? WHERE correlationId=1", (solo_ns,))
            db.commit()

    out = tmp_path / "analysis"
    plot.analyse_reports(paths[:1], out=out, nsys_bin=None, render=False)
    with (out / "summary.csv").open() as stream:
        margin_only = list(csv.DictReader(stream))
    assert "include gemm_sensitive" in caplog.text
    assert all(
        r["compute_us"] and not r["solo_us"] and not r["slowdown_pct"] and not r["span_slowdown_pct"]
        for r in margin_only
    )

    plot.analyse_reports(paths, out=out, nsys_bin=None, render=False)
    with (out / "summary.csv").open() as stream:
        rows = {(r["variant"], r["op"]): r for r in csv.DictReader(stream)}
    assert len(rows) == 6
    assert float(rows["gemm_sensitive", "solo"]["slowdown_pct"]) == 0
    for op, expected in (("solo", 25), ("ag", 50), ("rs", 50)):
        row = rows["gemm_sensitive_margin", op]
        assert row["baseline_variant"] == "gemm_sensitive"
        assert float(row["solo_us"]) == 40
        assert float(row["slowdown_pct"]) == float(row["span_slowdown_pct"]) == expected
    with (out / "replays.csv").open() as stream:
        assert all(float(r["solo_span_us"]) == 40 for r in csv.DictReader(stream))


def test_tail_overlap_and_traffic_windows(modules, monkeypatch, tmp_path):
    sweep, _, plot = modules
    cfg, _ = _rank_metadata(sweep, monkeypatch, tmp_path, "gemm_sensitive_recv_only")
    configs = plot._metadata(tmp_path)
    for conf in configs.values():
        conf["kernels"] = 3
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        _fixture(db, cfg)
        # Each graph starts at correlationId * 200 us. Solo starts 10 us
        # apart, AG and RS start 20 us apart. The last kernel drains for 40 us.
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE demangledName=2")
        for i in range(1, 4):
            base = i * 200000 + 10000
            step = 10000 if i == 1 else 20000
            for pid, device in [(16777216, 2), (33554432, 3)]:
                for index in range(3):
                    start = base + index * step
                    db.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,4,?,?,2,2176,1,1,256,1,1,1,1,1,76,0)",
                        (pid, i, device, i, 3 + index, start, start + (40000 if index == 2 else step + 10000)),
                    )
        db.execute("UPDATE GPU_METRICS SET value=1500000 WHERE metricId=5 AND timestamp>=430000 AND timestamp<450000")
        rows = plot._rows(db, configs)
        ag = [r for r in rows if r["op"] == "ag"]
        assert [r["compute_us"] for r in ag] == [30, 30, 40]
        assert [r["timing_us"] for r in ag] == [20, 20, None]
        assert [r["timing_gbps"] for r in ag] == [450, 150, None]
        assert [r["timing_samples"] for r in ag] == [2, 2, 0]
        assert [r["reason"] for r in ag] == ["kept"] * 3
        assert ag[-1]["timing_reason"] == "last_kernel"
        replays, summary = plot._summarize(rows)
        replay = next(r for r in replays if r["op"] == "ag")
        assert (replay["span_us"], replay["overlap_us"], replay["gap_us"]) == (80, 20, 0)
        point = next(r for r in summary if r["op"] == "ag")
        assert (point["timing_kept"], point["kept"]) == (2, 3)
        assert (point["compute_us"], point["kernel_median_us"], point["kernel_max_us"]) == (20, 30, 40)
        assert point["span_per_kernel_us"] == pytest.approx(80 / 3)
        assert point["slowdown_pct"] == 100
        assert point["span_slowdown_pct"] == pytest.approx(100 / 3)
        # A low-traffic sample in the long tail still fails the raw coverage gate.
        gated = plot._rows(db, configs, min_gbps=150)
        assert [r["timing_reason"] for r in gated if r["op"] == "ag"] == ["inactive", "inactive", "last_kernel"]
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=start+55000 WHERE demangledName=3")
        partial = plot._rows(db, configs)
        assert [r["reason"] for r in partial if r["op"] == "ag"] == ["kept", "uncovered", "uncovered"]
        _, summary = plot._summarize(partial)
        assert next(r for r in summary if r["op"] == "ag")["span_slowdown_pct"] is None
        # Only index 1 of AG remains eligible. Its baseline must come from
        # that position of plain O dX, even if another GPU count is present.
        margin = [dict(r, variant="gemm_sensitive_margin") for r in partial]
        plain = [
            dict(r, variant="gemm_sensitive", timing_us=8 if r["index"] == 1 else 12)
            for r in rows
            if r["op"] == "solo"
        ]
        other = [dict(r, world=8, timing_us=100) for r in plain]
        _, summary = plot._summarize(margin + plain + other)
        point = next(r for r in summary if r["op"] == "ag")
        assert point["solo_us"] == 8 and point["slowdown_pct"] == 150
        assert point["span_slowdown_pct"] is None
        for conf in configs.values():
            conf["compute_sync"] = "external_event"
        with pytest.raises(ValueError, match="one-by-one"):
            plot._rows(db, configs)


def test_legacy_five_variant_batch_and_sync_identity(modules, monkeypatch, tmp_path):
    sweep, _, plot = modules
    batch = tmp_path / "dp4-20261230-223300"
    for variant in ("gemm", "gemm_sensitive", "rmsnorm", "gemm_sensitive_margin", "gemm_recv_only"):
        node = batch / variant / "node0"
        _rank_metadata(sweep, monkeypatch, node, variant)
        (node / f"{variant}-dp4.nsys-rep").write_bytes(b"trace")
    result = _collect(tmp_path, "--check-only")
    assert result.returncode != 0 and "gemm_sensitive_recv_only" in result.stderr
    current = plot._metadata(node)[0]
    for path in batch.glob("*/node0/rank*.json"):
        cfg = json.loads(path.read_text())
        del cfg["suite_variants"]
        del cfg["compute_sync"]
        path.write_text(json.dumps(cfg))
    legacy = plot._metadata(node)[0]
    assert legacy["compute_sync"] == "external_event"
    assert plot.sweep_controls(current) != plot.sweep_controls(legacy)
    result = _collect(tmp_path, "--check-only")
    assert result.returncode == 0 and "Checked 5 reports" in result.stderr


@pytest.mark.parametrize("count,missing", [(10, "gemm_dw"), (12, "q_copy")])
def test_legacy_requires_matching_manifest_and_no_new_variants(
    modules: list[ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, count: int, missing: str
) -> None:
    sweep, _, _ = modules
    batch = tmp_path / "dp4-20261230-225500"
    old = list(sweep.SHAPES)[:12]
    if count == 10:
        old = [name for name in old if not name.startswith("gemm_dw")]
    for variant in old:
        node = batch / variant / "node0"
        _rank_metadata(sweep, monkeypatch, node, variant)
        (node / f"{variant}-dp4.nsys-rep").write_bytes(b"trace")
    result = _collect(tmp_path, "--check-only")
    assert result.returncode != 0 and f"{missing}_recv_only" in result.stderr
    for path in batch.glob("*/node0/rank*.json"):
        cfg = json.loads(path.read_text())
        cfg["suite_variants"] = old
        path.write_text(json.dumps(cfg))
    result = _collect(tmp_path, "--check-only")
    assert result.returncode == 0 and f"Checked {count} reports" in result.stderr
    (batch / missing).mkdir()
    result = _collect(tmp_path, "--check-only")
    assert result.returncode != 0 and missing in result.stderr


def test_interrupted_current_run_is_not_a_legacy_six_variant_run(
    modules: list[ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sweep, _, _ = modules
    batch = tmp_path / "dp4-20261230-224400"
    for variant in (
        "gemm",
        "gemm_sensitive",
        "rmsnorm",
        "gemm_sensitive_margin",
        "gemm_recv_only",
        "gemm_sensitive_recv_only",
    ):
        node = batch / variant / "node0"
        _rank_metadata(sweep, monkeypatch, node, variant)
        (node / f"{variant}-dp4.nsys-rep").write_bytes(b"trace")
    result = _collect(tmp_path, "--check-only")
    assert result.returncode != 0 and "rmsnorm_hidden_recv_only" in result.stderr
    for path in batch.glob("*/node0/rank*.json"):
        cfg = json.loads(path.read_text())
        del cfg["suite_variants"]
        path.write_text(json.dumps(cfg))
    result = _collect(tmp_path, "--check-only")
    assert result.returncode == 0 and "Checked 6 reports" in result.stderr


def test_sm_tail_attribution_masked_then_last(modules):
    from sm_tail import TailRule, measure_replay, sm_intervals

    ops = [dict(start=3, end=72), dict(start=60, end=149)]
    # Low bins in kernel 1 before a successor overlaps its end cannot
    # establish a terminal drop. A final edge across idle is also ambiguous.
    times = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 131, 140, 150]
    activity = [1, 90, 90, 90, 10, 10, 70, 90, 90, 90, 90, 90, 15, 10, 0, 0]
    samples = [SimpleNamespace(timestamp=t, metric="SM Active", value=v) for t, v in zip(times, activity, strict=True)]
    bins = sm_intervals(samples, ops, period_ns=10)
    assert len(bins) == 15
    assert bins[0]["scope"] == bins[-1]["scope"] == "boundary"
    assert bins[6]["scope"] == "mixed" and bins[6]["indices"] == "1|2"
    a, b = measure_replay(ops, bins, metric_hz=100000000, rule=TailRule())
    assert a["sm_end_masked"] and a["sm_tail_status"] == "overlap" and a["sm_tail_us"] is None
    assert a["sm_low_samples"] == 2
    assert b["is_last"] and b["sm_tail_status"] == "detected"
    assert (b["sm_tail_start_ns"], b["sm_tail_end_ns"], b["sm_tail_us"]) == (120, 140, 0.02)
    assert b["sm_tail_mean_pct"] == pytest.approx((11 * 15 + 9 * 10) / 20)


@pytest.mark.parametrize(
    "values,status",
    [
        ([95, 91, 15, 5], "detected"),
        ([95, 90, 15, 90], "not_detected"),
        ([95, 90, 80, 8], "short_dip"),
        ([0, 0, 0, 0], "no_reference"),
        ([90, 5], "insufficient"),
        ([90, 90, 20, None], "gap"),
    ],
)
def test_sm_tail_resolution(modules, values, status):
    from sm_tail import TailRule, measure_replay, sm_intervals

    ops = [dict(start=0, end=len(values) * 10)]
    samples = [
        SimpleNamespace(timestamp=i * 10, metric="SM Active [Throughput %]", value=v)
        for i, v in enumerate([*values, 0])
    ]
    bins = sm_intervals(samples, ops, period_ns=10)
    row = measure_replay(ops, bins, metric_hz=100000000, rule=TailRule())[0]
    assert row["sm_tail_status"] == status
    if status != "detected":
        assert row["sm_tail_us"] is None


def test_sm_tail_missing_ends_and_gaps(modules):
    from sm_tail import TailRule, measure_replay, sm_intervals

    ops = [dict(start=0, end=80)]
    samples = [
        SimpleNamespace(timestamp=t, metric="SM Active", value=90 if t < 30 else 10)
        for t in (0, 10, 20, 30, 40, 60, 70, 80)
    ]
    bins = sm_intervals(samples, ops, period_ns=10)
    assert bins[4]["scope"] == "gap"
    assert measure_replay(ops, bins, metric_hz=100000000, rule=TailRule())[0]["sm_tail_status"] == "gap"
    with pytest.raises(ValueError):
        TailRule(ratio=1)
    with pytest.raises(ValueError):
        TailRule(min_samples=0)


def test_last_sm_tail_survives_cadence_exclusion(modules, monkeypatch, tmp_path):
    sweep, _, plot = modules
    cfg, _ = _rank_metadata(sweep, monkeypatch, tmp_path, "gemm")
    configs = plot._metadata(tmp_path)
    for conf in configs.values():
        conf["kernels"] = 2
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        _fixture(db, cfg)
        db.executescript("""
        UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=start+10000 WHERE demangledName=2;
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL
            SELECT globalPid,correlationId,deviceId,graphId,3,streamId,start-20000,start,
                   demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,clusterX,clusterY,clusterZ,maxActiveClusters,dynamicSharedMemory
            FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE demangledName=2;
        """)
        rows = plot._rows(db, configs)
        last = next(r for r in rows if r["op"] == "ag" and r["is_last"])
        assert last["timing_reason"] == "last_kernel" and last["timing_us"] is None
        assert last["sm_tail_status"] == "detected" and last["sm_tail_us"] == 20
        replays, summary = plot._summarize(rows)
        assert next(r for r in replays if r["op"] == "ag")["last_sm_tail_us"] == 20
        assert next(r for r in summary if r["op"] == "ag")["last_sm_evaluable"] == 1


def test_nearby_replays_retain_edge_samples(modules, monkeypatch):
    _, _, plot = modules

    def read(db, windows):
        assert windows == {1: [(10, 60, "a")]}
        return {"a": [SimpleNamespace(timestamp=t) for t in (60, 40, 20, 30, 50, 10)]}

    monkeypatch.setattr(plot, "_read_metrics", read)
    result = plot._read_replay_metrics(None, {1: [(10, 40, "a"), (30, 60, "b")]})
    assert [s.timestamp for s in result["a"]] == [10, 20, 30, 40]
    assert [s.timestamp for s in result["b"]] == [30, 40, 50, 60]
