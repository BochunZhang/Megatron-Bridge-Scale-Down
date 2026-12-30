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
from zipfile import ZipFile

import pytest


pytestmark = pytest.mark.unit
SUITE = Path(__file__).resolve().parents[4] / "examples/scale-down/06-motivation/01-ag-rs-influence-on-comp"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(SUITE))
    for name in ("sweep", "analyse", "benchmark", "plot"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    loaded = [importlib.import_module(name) for name in ("sweep", "benchmark", "plot")]
    yield loaded
    for name in ("sweep", "analyse", "benchmark", "plot"):
        sys.modules.pop(name, None)


def _launch(gpus, *args):
    return subprocess.run(
        ["bash", SUITE / "run_gb200.sh", "--dry-run", "--gpu", str(gpus), "--nnode", str(gpus // 4), *args],
        env=dict(os.environ, NODE_RANK="0"),
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("world,ag,rs", [(4, 4, 6), (8, 2, 4), (16, 1, 2), (32, 1, 1), (64, 1, 1)])
def test_matrix(world, ag, rs):
    result = _launch(world)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("AG CTA x warps/CTA = total (* model)  " + f"{ag}x16={ag * 16}*") == 5
    assert result.stdout.count("RS CTA x warps/CTA = total (* model)  " + f"{rs}x16={rs * 16}*") == 5
    assert result.stdout.count("1x32=32 1x30=30") == 10
    assert result.stdout.count("1x2=2\n") == 10
    assert result.stdout.count("--nproc_per_node=4") == 5
    assert result.stdout.count("rank0 passive=True") == 1
    assert result.stdout.count("--cuda-graph-trace=node") == 5
    assert f"GEMM margin={rs}  RMSNorm margin={rs}" in result.stdout


def test_exact_total_warps_and_odd_ctas():
    result = _launch(8, "--variant", "gemm", "--cta", "model", "--warps", ",".join(map(str, range(16, 0, -1))))
    assert result.returncode == 0
    assert "2x16=32* 2x15=30 2x14=28" in result.stdout
    assert "2x2=4 2x1=2" in result.stdout
    result = _launch(64, "--variant", "rmsnorm", "--ag-cta", "3,7", "--rs-cta", "64", "--warps", "31,1")
    assert result.returncode == 0
    assert "3x31=93 3x1=3 7x31=217 7x1=7" in result.stdout
    assert "64x31=1984 64x1=64" in result.stdout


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


def _fixture(db, cfg):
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
    names = [
        "SM Active",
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
        if op == "solo":
            continue
        db.execute(peer, (i, i, 2, base, base + 90000, 3 if op == "ag" else 4, 1, 64))
        if not cfg["recv_only"]:
            db.execute(insert, (i, i, 2, base, base + 90000, 3 if op == "ag" else 4, 1, 64))
        for t in range(base, base + 90001, 10000):
            for j in range(len(names)):
                value = {5: 4500000 if op == "ag" else 0, 8: 3300000 if op == "rs" else 0}.get(j, 0)
                db.execute("INSERT INTO GPU_METRICS VALUES (?,259,?,?)", (t, j, value))


def _rank_metadata(sweep, monkeypatch, tmp_path, variant, world=4):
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
        ids = [9] if op != "solo" else []
        cfg["launches"].append(
            dict(op=op, key=key, repeat=0, sm_ids=[] if passive else ids, rank1_notifications=ids if passive else [])
        )
    (tmp_path / "rank0.json").write_text(json.dumps(cfg))
    peer = dict(
        cfg,
        rank=1,
        uuid="peer",
        launches=[
            dict(event, sm_ids=[9] if event["op"] != "solo" else [], rank1_notifications=[])
            for event in cfg["launches"]
        ],
    )
    (tmp_path / "rank1.json").write_text(json.dumps(peer))
    return cfg, peer


@pytest.mark.parametrize("variant", ["gemm", "gemm_recv_only"])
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
    assert int(summary["ag"]["sm_max"]) == int(not passive)
    assert (tmp_path / "warps-bandwidth.svg").stat().st_size > 1000
    assert (tmp_path / "bandwidth-slowdown.png").stat().st_size > 1000
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        configs = plot._metadata(tmp_path)
        if passive:
            rows = plot._rows(db, configs)
            assert next(r for r in rows if r["op"] == "ag")["coverage_rank"] == 1
            peer["launches"][1]["sm_ids"] = [17]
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


def _collect(root, *args):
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
    assert "Checked 10 reports" in result.stderr
    assert not list(tmp_path.glob("*.zip"))
    result = _collect(tmp_path)
    assert result.returncode == 0, result.stderr
    (output,) = tmp_path.glob("ag-rs-dp4-dp8-raw-*.zip")
    with ZipFile(output) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert len(manifest["source_reports"]) == 10
        assert all(archive.read(p) == b"test trace" for p in manifest["source_reports"])
        assert len(archive.namelist()) == 51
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


def test_summary_only_export_and_failure(modules, monkeypatch, tmp_path):
    sweep, _, _ = modules
    node = tmp_path / "dp4-20261230-150000/gemm/node0"
    cfg, _ = _rank_metadata(sweep, monkeypatch, node, "gemm")
    report = node / "gemm-dp4.nsys-rep"
    with closing(sqlite3.connect(report)) as db:
        _fixture(db, cfg)
        db.commit()
    # This fixture is already SQLite. Stand in only for the Nsys CLI export step.
    cli = tmp_path / "nsys"
    cli.write_text('#!/bin/sh\nset -eu\ntest "$1" = export\ncp "$5" "${4#--output=}"\n')
    cli.chmod(0o755)
    args = ["--variant", "gemm", "--summary-only", "--nsys-bin", cli]
    result = _collect(tmp_path, *args)
    assert result.returncode == 0, result.stderr
    (output,) = tmp_path.glob("ag-rs-dp4-summary-*.zip")
    with ZipFile(output) as archive:
        assert not any(name.endswith((".nsys-rep", ".sqlite")) for name in archive.namelist())
        assert "analysis/kernels.csv" in archive.namelist()
        rows = list(csv.DictReader(archive.read("analysis/summary.csv").decode().splitlines()))
        assert {r["op"]: float(r["gbps"]) for r in rows} == {"solo": 0, "ag": 450, "rs": 330}
    cli.write_text("#!/bin/sh\nexit 1\n")
    failed = tmp_path / "failed.zip"
    assert _collect(tmp_path, *args, "-o", failed).returncode != 0
    assert report.is_file() and not failed.exists()
