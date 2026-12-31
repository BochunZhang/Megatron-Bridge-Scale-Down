# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host validation for standalone and dynamic GPU pause markers."""

import csv
import hashlib
import importlib.util
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


SUITE = Path(__file__).resolve().parents[4] / "examples/scale-down/05-design/01-bitmap"
pytestmark = pytest.mark.unit


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for name in ("sweep", "response", "t50", "analyze"):
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]
    spec = importlib.util.spec_from_file_location("kernel_probe", SUITE / "measure.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matching_and_coverage(bench):
    identities = {}
    for stage, cases in bench.STAGES.items():
        plan = list(bench._plan(stage))
        assert len(plan) == len(cases) * 4 * 32
        assert len(set(p[:3] for p in plan)) == len(plan)
        assert all(c in (0, 768) for _, c, *_ in plan[: len(plan) // 2])
        for p, c, i, jitter, seed in plan:
            assert p in cases and c in bench.CYCLES and 250000 <= jitter <= 300000
            assert identities.setdefault(i, (jitter, seed)) == (jitter, seed)


@pytest.mark.parametrize("path", [3, 4, 5, 6])
def test_store_edges(bench, path):
    off = path != 3
    sample = dict(
        path=path,
        pre_write=1000,
        set_begin=2400,
        post_write=2440,
        work_begin=2500,
        work_end=502500,
        clear_begin=502600 if off else 0,
        clear_end=502640 if off else 0,
        observed=2600,
        and_begin=503000,
        set_hits=1,
        clear_hits=int(off),
    )
    assert bench._edges([sample])["dispatch"] == 1.4
    assert bench._edges([sample])["off_delay"] == (0.1 if off else None)
    with pytest.raises(ValueError, match="duplicate"):
        bench._edges([dict(sample, set_hits=2)])
    with pytest.raises(ValueError, match="exit"):
        bench._edges([dict(sample, clear_begin=502400)])
    with pytest.raises(ValueError, match="entry"):
        bench._edges([dict(sample, set_begin=2480)])
    with pytest.raises(ValueError, match="entry"):
        bench._edges([dict(sample, observed=2300)])
    assert bench._edges([dict(sample, observed=2420)])["on_to_observe"] == 0.02


def test_tail_exit_and_warmup(bench):
    sass = """Function : _Z11waitWorkersE
    /*0010*/ @P0 EXIT ;
    /*0020*/ STG.E.64 [R2.64+0x4], R6 ;
    /*0030*/ @!P0 EXIT ;
    /*0040*/ STG.E.64 [R2.64+0x2c], R4 ;
    /*0050*/ EXIT ;
    """
    log = "\n".join(
        [
            "NVBIT_PAUSE_TOOL_LOADED",
            "NVBIT_TARGET waitWorkers",
            "NVBIT_SITE value=1 offset=30 sass=@!P0 EXIT ;",
            "WAIT_EXIT_VERIFIED stamp=0 flag=0 set=0",
            "WAIT_EXIT_VERIFIED stamp=1 flag=1 set=1",
            "NVBIT_TARGET pausePlaceholder",
            "NVBIT_SITE value=0 offset=f0 sass=EXIT ;",
            "PLACEHOLDER_VERIFIED phase=3 set=1 clear=1",
            *(f"DEVICE_UUID {i} uuid{i}" for i in range(4)),
            *(f"VERIFIED phase=3 path={p} cycles={c} repeat={i}" for p, c, i, _, _ in bench._plan("tail")),
            "BITMAP_OUTPUTS_VERIFIED",
        ]
    )
    assert len(bench._check_log(log, "tail", sass=sass)) == 4
    for wrong in ("10", "50"):
        with pytest.raises(ValueError, match="Stream exit"):
            bench._check_log(log.replace("offset=30", f"offset={wrong}"), "tail", sass=sass)
    with pytest.raises(ValueError, match="negative control"):
        bench._check_log(log.replace("flag=0 set=0", "flag=1 set=1"), "tail", sass=sass)
    with pytest.raises(ValueError, match="target"):
        bench._check_log(log.replace("TARGET waitWorkers", "TARGET pausePlaceholder"), "tail", sass=sass)


def test_injection_proof(bench):
    log = "\n".join(
        [
            "NVBIT_PAUSE_TOOL_LOADED",
            "NVBIT_TARGET pausePlaceholder",
            "NVBIT_SITE value=1 offset=0",
            "NVBIT_SITE value=0 offset=f0",
            "PLACEHOLDER_VERIFIED phase=2 set=1 clear=1",
            *(f"DEVICE_UUID {i} uuid{i}" for i in range(4)),
            *(f"VERIFIED phase=2 path={p} cycles={c} repeat={i}" for p, c, i, _, _ in bench._plan("injected")),
            "BITMAP_OUTPUTS_VERIFIED",
        ]
    )
    assert len(bench._check_log(log, "injected")) == 4
    with pytest.raises(ValueError, match="sites"):
        bench._check_log(log.replace("value=0", "value=1"), "injected")
    with pytest.raises(ValueError, match="placeholder"):
        bench._check_log(log.replace("clear=1", "clear=0"), "injected")
    publisher = log + "\nBITMAP_MEASURE_START epoch=1 gpus=8 local=4 first=0"
    worker = "\n".join(
        [
            "BITMAP_MEASURE_START epoch=1 gpus=8 local=4 first=4",
            *(f"DEVICE_UUID {i} uuid{i}" for i in range(4, 8)),
            *(s for s in log.splitlines() if s.startswith("VERIFIED phase=")),
            "BITMAP_OUTPUTS_VERIFIED",
        ]
    )
    assert len(bench._check_log(publisher, "injected", peers=[worker], gpus=8)) == 8
    for invalid in (
        worker.replace("first=4", "first=0"),
        worker.replace("uuid4", "uuid0"),
        worker.replace("DEVICE_UUID 5", "DEVICE_UUID 1"),
        worker.replace("BITMAP_OUTPUTS_VERIFIED", ""),
        worker + "\nNVBIT_PAUSE_TOOL_LOADED",
    ):
        with pytest.raises(ValueError):
            bench._check_log(publisher, "injected", peers=[invalid], gpus=8)


def test_fallback_scoped_to_unsupported_hopper(bench):
    marker = "NVBIT_UNSUPPORTED_EXIT_LAYOUT"
    assert bench._unsupported("h800", "injected", marker)
    assert not bench._unsupported("gb200", "injected", marker)
    assert not bench._unsupported("h800", "native", marker)
    assert not bench._unsupported("h800", "injected", "Worker handshake timeout")
    assert not bench._unsupported("h800", "injected", f"PLACEHOLDER_VERIFIED\n{marker}")


@pytest.mark.parametrize("gpus,nodes", [(2, 1), (4, 1), (8, 1), (8, 2), (16, 4), (32, 8), (64, 16)])
def test_topology_dry_run(gpus, nodes, tmp_path):
    run = tmp_path / "probe"
    result = subprocess.run(
        ["bash", str(SUITE / "gb200.sh"), "a" * 40, str(run), "--dry-run", "--gpu", str(gpus), "--nnode", str(nodes)],
        env=dict(os.environ, NODE_RANK=str(nodes - 1)),
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"ranks={gpus - gpus // nodes}..{gpus - 1}" in result.stdout
    ag, rs = {2: (8, 12), 4: (4, 6), 8: (2, 4), 16: (1, 2), 32: (1, 1), 64: (1, 1)}[gpus]
    assert f"AG={ag} RS={rs}, warps/CTA=(16, 12, 8, 4)" in result.stdout
    assert "0 cycles" in result.stdout
    assert not run.exists()


@pytest.mark.parametrize(
    "env,args,expected",
    [
        ({}, ["shared"], "Set NODE_RANK"),
        ({"RANK": "1"}, [], "Set NEW_RUN"),
        ({"NODE_RANK": "0"}, [""], "NEW_RUN must not be empty"),
    ],
)
def test_multi_host_launch_errors(tmp_path: Path, env: dict[str, str], args: list[str], expected: str) -> None:
    sha = subprocess.check_output(["git", "-C", SUITE, "rev-parse", "HEAD"], text=True).strip()
    result = subprocess.run(
        ["bash", SUITE / "gb200.sh", sha, *args, "--gpu", "8", "--nnode", "2"],
        env={"PATH": os.environ["PATH"], **env},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == 2
    assert expected in result.stderr
    assert not list(tmp_path.iterdir())


def test_explicit_sha_mismatch_stops_before_sync(tmp_path: Path) -> None:
    result = subprocess.run(
        ["bash", SUITE / "gb200.sh", "0" * 40, "--gpu", "8", "--nnode", "2"],
        env={"PATH": os.environ["PATH"], "RANK": "1", "NEW_RUN": "shared"},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == 2
    assert "Bridge SHA mismatch" in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "env,args,expected",
    [
        ({"NEW_RUN": "env-dir"}, ["shared"], "shared"),
        ({"NEW_RUN": "env-dir"}, [], "env-dir"),
        ({"RUN_TIME": "20261231-103000"}, [], "results/scale-down/05-design/01-bitmap/gb200-dp8-20261231-103000"),
        ({}, [], "results/scale-down/05-design/01-bitmap/gb200-dp8-<shared-timestamp>"),
    ],
)
def test_two_host_run_directory(tmp_path: Path, env: dict[str, str], args: list[str], expected: str) -> None:
    for rank, ranks in enumerate(("0..3", "4..7")):
        result = subprocess.run(
            ["bash", SUITE / "gb200.sh", "a" * 40, *args, "--gpu", "8", "--nnode", "2", "--dry-run"],
            env={"PATH": os.environ["PATH"], "RANK": str(rank), **env},
            cwd=tmp_path,
            text=True,
            capture_output=True,
            check=True,
        )
        assert f"GPU/node=4 node={rank} ranks={ranks}" in result.stdout
        assert f"run={expected} " in result.stdout
    assert not list(tmp_path.iterdir())


def test_synchronized_run_refuses_existing_directory(tmp_path: Path) -> None:
    # Stub only the network probes. The launcher must pass the DLC host index and
    # the explicit node count to the timestamp helper before checking freshness.
    for name, body in {
        "ip": "echo '1: eth0 inet 192.0.2.1/24'",
        "uv": "[[ $SYNC_RANK == 0 && $SYNC_NNODES == 2 ]] && echo 20261231-103000",
    }.items():
        stub = tmp_path / name
        stub.write_text(f"#!/usr/bin/env bash\n{body}\n")
        stub.chmod(0o755)
    run = tmp_path / "results/scale-down/05-design/01-bitmap/gb200-dp8-20261231-103000"
    run.mkdir(parents=True)
    sha = subprocess.check_output(["git", "-C", SUITE, "rev-parse", "HEAD"], text=True).strip()
    result = subprocess.run(
        ["bash", SUITE / "gb200.sh", "--gpu", "8", "--nnode", "2"],
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}", "RANK": "0", "MASTER_ADDR": "head", "MASTER_PORT": "29500"},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == 2
    assert f"Bridge SHA={sha}" in result.stdout
    assert "Choose a new run directory" in result.stderr
    assert not list(run.iterdir())


@pytest.mark.parametrize(
    "old_version,pinned,rebuild,expected_rc",
    [
        ("13.0.88", False, "unused", 42),
        ("13.0.48", False, "13.0.88", 42),
        ("13.0.48", True, "unused", 1),
        ("13.0.48", False, "13.0.48", 1),
        ("13.0.48", False, "failed", 17),
    ],
)
def test_gb200_sdk_toolkit(tmp_path: Path, old_version: str, pinned: bool, rebuild: str, expected_rc: int) -> None:
    base = tmp_path / "results/gb200-pause-01"
    build = base / "sdk/build-bitmap-probe"
    for item in ("lib/libnccl_static.a", "lib/libnccl.so.2", "include/nccl.h"):
        (build / item).parent.mkdir(parents=True, exist_ok=True)
        (build / item).touch()
    (base / "toolkit.log").write_text(f"{old_version}\n")
    pin = b"12df1a11afad322be5a204a2db890161cbf8131d\n"
    (base / "nccl.txt").write_bytes(pin)
    (base / "build.sha256").write_text(f"{hashlib.sha256(pin).hexdigest()}  nccl.txt\n")

    # Stop at the NVBit build with a sentinel status after the real SDK checks.
    tools = tmp_path / "cuda/bin"
    tools.mkdir(parents=True)
    (tools / "nvcc").write_text("#!/bin/bash\necho 13.0.88\n")
    (tools / "bash").write_text(
        """#!/bin/bash
set -eu
case "$1" in
    */06-ag-rs-pause/gb200.sh)
        [[ $2 == build && $3 == "$PWD/shared15" && $NCCL_SOURCE == "$OLD_SDK/sdk" ]]
        [[ $REBUILD != failed ]] || exit 17
        cp -R "$OLD_SDK" "$3"
        echo "$REBUILD" > "$3/toolkit.log"
        ;;
    */nvbit.sh) exit 42 ;;
    *) exit 99 ;;
esac
"""
    )
    for tool in tools.iterdir():
        tool.chmod(0o755)
    run = tmp_path / "run"
    args = ["--base", str(base)] if pinned else []
    result = subprocess.run(
        ["bash", SUITE / "gb200.sh", "--gpu", "4", *args],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "CUDA_HOME": str(tools.parent),
            "NEW_RUN": str(run),
            "OLD_SDK": str(base),
            "REBUILD": rebuild,
        },
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == expected_rc, result.stderr
    assert (base / "toolkit.log").read_text() == f"{old_version}\n"
    assert (run / "sdk-build.log").exists() == (rebuild != "unused")
    if expected_rc == 42:
        selected = base if rebuild == "unused" else run / "shared15"
        assert str(selected / "sdk/build-bitmap-probe") in (run / "sdk.sha256").read_text()
    else:
        assert not (run / "sdk.sha256").exists()
        assert "-13.0.48" in result.stderr and "+13.0.88" in result.stderr


@pytest.mark.parametrize("gpus,nodes,rank", [(1, 1, 0), (8, 3, 0), (8, 2, 2), (32, 1, 0), (128, 32, 0)])
def test_reject_bad_topology(gpus, nodes, rank):
    cmd = ["bash", str(SUITE / "gb200.sh"), "--dry-run", "--gpu", str(gpus), "--nnode", str(nodes)]
    assert subprocess.run(cmd, env=dict(os.environ, NODE_RANK=str(rank)), capture_output=True).returncode == 2


@pytest.mark.parametrize("gpus", [2, 8, 32])
def test_global_worker_and_event_coverage(bench, gpus):
    point = next(bench._plan("tail", gpus=gpus))
    _, _, _, jitter, _ = point
    assert 50000 <= jitter <= 60000 if gpus == 2 else 250000 <= jitter <= 300000
    rows = []
    for rank in range(gpus):
        skew = rank * 1000000
        for warp in range(60):
            completed = 1 + (32767 - warp) // 60
            rows.append(
                dict(
                    rank=rank,
                    warp=warp,
                    pre_lo=-skew,
                    post_lo=-skew,
                    pre_hi=-skew,
                    post_hi=-skew,
                    completed=completed,
                    reads=completed,
                    abort_reads=0,
                    tile=7,
                    resumed_tile=7,
                    path=6,
                    pre_write=1000,
                    work_begin=4000,
                    work_end=504000,
                    observed=1200,
                    post_write=1150,
                    or_begin=1300,
                    or_end=1400,
                    and_begin=504100,
                    and_end=504200,
                    shared_begin=skew + 1500,
                    shared_end=skew + 1510,
                    last=skew + 1600,
                    seen=skew + 2000 + 100 * rank + warp,
                    resume=skew + 505000,
                    next=skew + 506000,
                )
            )
    result = bench.fence._timing(rows, gpus=gpus)
    assert result["local"] == 1.059
    assert result["group"] == (1059 + 100 * (gpus - 1)) / 1000
    assert result["recovery"] == 2
    with pytest.raises(ValueError, match="coverage"):
        bench.fence._timing(rows[:-60], gpus=gpus)
    rows[-1]["rank"] = 0
    with pytest.raises(ValueError, match="coverage"):
        bench.fence._timing(rows, gpus=gpus)


def test_compare_all_publication_paths_and_scale_bus_bytes(bench, tmp_path):
    rows = []
    for arm in "ACDNT":
        for c in bench.CYCLES:
            for i in range(bench.REPEATS):
                row = dict.fromkeys(bench.METRICS, 1.0)
                rows.append(dict(row, arm=arm, cycles=c, repeat=i, seed=i, jitter=270000, ms=2, resume_margin_lo=1))
    bench._tables(tmp_path, rows, gpus=8)
    with (tmp_path / "summary.csv").open() as f:
        for row in csv.DictReader(f):
            assert row["gpus"] == "8"
            assert float(row["bus_GBps"]) == 7 * (128 << 20) / 2e6
    with (tmp_path / "paired.csv").open() as f:
        gains = {r["gain"] for r in csv.DictReader(f)}
    assert {"C-D", "C-N", "C-T", "D-N", "D-T", "N-T"} <= gains


def test_multiple_hosts_share_plan_and_only_root_loads_nvbit(bench, tmp_path, monkeypatch):
    monkeypatch.setenv("BITMAP_SYNC_TIMEOUT", "5")
    monkeypatch.setenv("LD_PRELOAD", "foreign.so")
    observed = {}

    class FakeProcess:
        def __init__(self, command, *, env, stdout, stderr):
            node = int(env["BITMAP_NODE"])
            assert env["BITMAP_STAGE"] == str(tmp_path / "tail")
            assert Path(command[2], "plan.txt").read_text() == bench.matrix.text("tail", "gb200", 8)
            observed[node] = env.get("LD_PRELOAD")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def poll(self):
            return 0

        wait = poll

    monkeypatch.setattr(bench.subprocess, "Popen", FakeProcess)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(bench._launch, tmp_path, "tail", node=i, nodes=2, gpus=8, device="gb200") for i in (1, 0)]
        for task in tasks:
            task.result()
    assert observed == {0: str(tmp_path / "pause.so"), 1: None}
    assert (tmp_path / "tail/return-node1.txt").read_text() == "0\n"


@pytest.mark.parametrize("gpus,ag,rs", [(4, 4, 6), (8, 2, 4), (16, 1, 2), (32, 1, 1), (64, 1, 1)])
def test_bitmap_matrix(bench, gpus: int, ag: int, rs: int) -> None:
    matrix = bench.matrix
    points = [p for stage in matrix.STAGES for p in matrix.plan(stage, "gb200", gpus)]
    assert len(points) == 1280
    assert {(p.op, p.ctas, p.warps, matrix.ARMS[p.path], p.repeat) for p in points} == {
        (op, ctas, warps, arm, i)
        for op, ctas in (("ag", ag), ("rs", rs))
        for warps in (16, 12, 8, 4)
        for arm in "ABCDE"
        for i in range(32)
    }
    seeds = {}
    for p in points:
        assert p.workers == p.ctas * (p.warps - 1)
        assert seeds.setdefault(p.repeat, (p.seed, p.jitter)) == (p.seed, p.jitter)


@pytest.mark.parametrize("stage", ["native", "injected", "tail"])
def test_v2_capture_and_instrumentation(bench, stage: str) -> None:
    matrix = bench.matrix
    phase = list(matrix.STAGES).index(stage)
    sass = """Function : _Z11waitWorkersE
    /*0010*/ @P0 EXIT ;
    /*0020*/ STG.E.64 [R2.64+0x4], R6 ;
    /*0030*/ MOV R4, R6 ;
    /*0040*/ @!P0 EXIT ;
    /*0050*/ CS2R R6, SR_GLOBALTIMERLO ;
    /*0060*/ STG.E.STRONG.SYS [R2.64], R6 ;
    /*0070*/ EXIT ;
    """
    lines = [f"DEVICE_UUID {i} uuid{i}" for i in range(4)]
    if phase:
        lines += ["NVBIT_PAUSE_TOOL_LOADED"]
    if stage == "tail":
        lines += [
            "NVBIT_TARGET waitWorkers",
            "NVBIT_SITE value=1 offset=40 sass=@!P0 EXIT ;",
            "WAIT_EXIT_VERIFIED stamp=0 flag=0 set=0",
            "WAIT_EXIT_VERIFIED stamp=1 flag=1 set=1",
            "NVBIT_TARGET afterForeground",
            "NVBIT_SITE value=0 offset=0 sass=LDC",
        ]
    elif stage == "injected":
        lines += [
            "NVBIT_TARGET pausePlaceholder",
            "NVBIT_SITE value=1 offset=0 sass=LDC",
            "NVBIT_SITE value=0 offset=f0 sass=EXIT ;",
        ]
    lines.append(f"PLACEHOLDER_VERIFIED phase={phase} set={int(bool(phase))} clear={int(bool(phase))}")
    for op, ctas in (("ag", 4), ("rs", 6)):
        for warps in (16, 12, 8, 4):
            for rank in range(4):
                lines.append(f"LAYOUT rank={rank} op={op} ctas={ctas} warps={warps}")
    for p in matrix.plan(stage, "gb200", 4):
        lines.append(
            f"VERIFIED phase={phase} op={p.op} ctas={p.ctas} warps={p.warps} path={p.path} cycles=0 repeat={p.repeat}"
        )
    log = "\n".join(lines + ["BITMAP_OUTPUTS_VERIFIED"])
    assert len(bench._check_log(log, stage, device="gb200", sass=sass)) == 4
    for old, new in (
        ("ctas=6", "ctas=4"),
        ("warps=4", "warps=16"),
        ("cycles=0", "cycles=512"),
        ("afterForeground", "pausePlaceholder"),
        ("offset=40", "offset=10"),
        ("offset=0 ", "offset=10 "),
    ):
        if old in log:
            with pytest.raises(ValueError):
                bench._check_log(log.replace(old, new), stage, device="gb200", sass=sass)


def test_bitmap_v2_distinct_layout_tables(tmp_path: Path, bench) -> None:
    rows = []
    for stage in bench.matrix.STAGES:
        for p in bench.matrix.plan(stage, "gb200", 4):
            row = dict.fromkeys(bench.METRICS, 1.0)
            rows.append(
                dict(
                    row,
                    op=p.op,
                    ctas=p.ctas,
                    warps=p.warps,
                    workers_per_cta=p.warps - 1,
                    arm="ABCDE"[p.path],
                    cycles=0,
                    repeat=p.repeat,
                    seed=p.seed,
                    jitter=p.jitter,
                    ms=p.warps,
                    resume_margin_lo=1,
                    **{f"cta{b}": 0.5 for b in range(p.ctas)},
                )
            )
    bench._tables(tmp_path, rows, gpus=4)
    with (tmp_path / "summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    assert len(summary) == 40
    assert all(r["n"] == "32" and r["cycles"] == "0" and float(r["retention_pct"]) == 100 for r in summary)
    with (tmp_path / "paired.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 80 and sum(r["gain"] == "D-E" for r in pairs) == 8
    assert all(r["ctas"] == ("4" if r["op"] == "ag" else "6") for r in pairs)


@pytest.mark.parametrize("ctas,warps", [(1, 4), (2, 8), (4, 12), (6, 16), (12, 16)])
def test_v2_worker_coverage(bench, ctas: int, warps: int) -> None:
    workers = ctas * (warps - 1)
    rows = []
    for rank in range(2):
        for warp in range(workers):
            count = 1 + (32768 - 1 - warp) // workers
            rows.append(
                dict(
                    path=1,
                    rank=rank,
                    warp=warp,
                    pre_lo=0,
                    pre_hi=0,
                    post_lo=0,
                    post_hi=0,
                    pre_write=1000,
                    work_begin=4000,
                    work_end=504000,
                    observed=1300,
                    post_write=1200,
                    or_begin=1400,
                    or_end=1500,
                    and_begin=505000,
                    and_end=506000,
                    shared_begin=1600,
                    shared_end=1650,
                    last=1550,
                    seen=2000 + rank * 1000 + warp,
                    resume=506500,
                    next=507000,
                    tile=1,
                    resumed_tile=1,
                    completed=count,
                    reads=count - 1,
                    abort_reads=0,
                )
            )
    values = bench.fence._timing(rows, gpus=2, ctas=ctas, worker_warps=warps - 1)
    assert values["local"] == (1000 + workers - 1) / 1000
    assert values["group"] == (2000 + workers - 1) / 1000
    with pytest.raises(ValueError, match="coverage"):
        bench.fence._timing(rows[:-1], gpus=2, ctas=ctas, worker_warps=warps - 1)


@pytest.mark.parametrize("path", range(5))
def test_v2_set_unset_pair(bench, path: int) -> None:
    marked = int(path != 0)
    row = dict(
        path=path,
        pre_write=900,
        set_begin=1000 * marked,
        post_write=1100 * marked,
        work_begin=1300,
        work_end=501300,
        clear_begin=501400 * marked,
        clear_end=501500 * marked,
        observed=1200,
        and_begin=502000,
        set_hits=marked,
        clear_hits=marked,
    )
    values = bench._edges([row], paired=True)
    assert values["off_delay"] == (0.1 if marked else None)
    with pytest.raises(ValueError, match="duplicate"):
        bench._edges([dict(row, clear_hits=1 - marked)], paired=True)


def test_bitmap_trace_identity(bench) -> None:
    point = next(bench.matrix.plan("native", "gb200", 32))
    record = dict(
        mode="bitmap-v2",
        op=point.op,
        ctas="1",
        warps="16",
        path=str(point.path),
        repeat="0",
        jitter=str(point.jitter),
        cycles="0",
        event_ms="6.1",
    )
    assert bench.matrix.take([record.copy()], 1, point)[0]["event_ms"] == 6.1
    for field, wrong in (("mode", "shared15-v5"), ("op", "rs"), ("ctas", "4"), ("warps", "8"), ("cycles", "512")):
        with pytest.raises(ValueError):
            bench.matrix.take([{**record, field: wrong}], 1, point)
    with pytest.raises(ValueError, match="Missing samples"):
        bench.matrix.take([], 1, point)
