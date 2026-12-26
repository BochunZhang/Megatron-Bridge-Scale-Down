# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the GB200 motivation launchers and SQLite processing."""

import csv
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest


pytestmark = pytest.mark.unit
SUITE = Path(__file__).resolve().parents[4] / "examples/scale-down/04-motivation/02-comm-influence-on-kernels"


def _launch(variant, *args, rank="0"):
    env = dict(os.environ, MASTER_ADDR="localhost", NODE_RANK=rank, NVTE_EXT_MARGIN_SM="8", NNODES="1")
    return subprocess.run(
        ["bash", SUITE / f"run_gb200_comm_influence_on_{variant}.sh", "--dry-run", *args],
        capture_output=True,
        text=True,
        env=env,
    )


@pytest.mark.parametrize("variant", ["gemm", "gemm_more_wave", "gemm_more_wave_with_margin", "rmsnorm"])
def test_schedule(variant):
    result = _launch(variant, "--gpu", "8", "--nnode", "2", "--pause", "0,512")
    assert result.returncode == 0, result.stderr
    assert "solo -> placeholder -> AG(0,512) -> RS(0,512)" in result.stdout
    assert "--ag-cta 1 --rs-cta 1" in result.stdout
    assert "1800 MHz" in result.stdout
    assert "groups=5 kernels=10 full=8192" in result.stdout
    assert "GEMM margin=" + ("1 " if variant.endswith("margin") else "unset ") in result.stdout
    assert "--nnodes=2 --nproc_per_node=4" in result.stdout
    assert "--cuda-graph-trace=node" in result.stdout
    assert "gb200-ce-hbm-metrics.config" in result.stdout


@pytest.mark.parametrize("variant", ["gemm", "gemm_more_wave", "gemm_more_wave_with_margin", "rmsnorm"])
def test_asymmetric_ctas(variant):
    result = _launch(variant, "--gpu", "8", "--nnode", "2", "--ag-cta", "2", "--rs-cta", "4")
    assert result.returncode == 0, result.stderr
    assert "--ag-cta 2 --rs-cta 4" in result.stdout
    assert "dp8-ag2-rs4-" in result.stdout
    assert "RMSNorm margin=4" in result.stdout
    assert "GEMM margin=" + ("1 " if variant.endswith("margin") else "unset ") in result.stdout


def test_shared_cta_and_override():
    assert "--ag-cta 6 --rs-cta 6" in _launch("gemm", "--gpu", "4", "--cta", "6").stdout
    result = _launch("rmsnorm", "--gpu", "4", "--ag-ctas", "8", "--cta", "2")
    assert "--ag-cta 8 --rs-cta 2" in result.stdout
    assert "RMSNorm margin=8" in result.stdout


def test_per_direction_and_node_scope():
    args = ("--gpu", "32", "--nnode", "8", "--ag-pause", "0,4096", "--rs-pause", "0,2048")
    result = _launch("rmsnorm", *args, rank="1")
    assert "AG(0,4096) -> RS(0,2048)" in result.stdout and "--node_rank=1" in result.stdout
    assert "--cuda-graph-trace" not in result.stdout
    assert "--cuda-graph-trace=node" in _launch("gemm", *args, "--nsys", "all", rank="1").stdout


@pytest.mark.parametrize(
    "args",
    [
        ("--nnode", "3"),
        ("--groups", "0"),
        ("--cta", "3"),
        ("--ag-cta", "0"),
        ("--rs-cta", "16"),
        ("--pause", "0,0"),
        ("--pause", "4294967296"),
        ("--pause", "1024", "--ag-pause", "0"),
        ("--size-mib", "65536"),
        ("--metric", "-1"),
    ],
)
def test_invalid_sweep(args):
    assert _launch("gemm", "--gpu", "8", *args).returncode == 2


def _mcore_fixture(root):
    core = root / "megatron/core"
    src = core / "distributed/fsdp/src/megatron_fsdp"
    src.mkdir(parents=True)
    (src / "sm_placeholder.py").write_text("class SMPlaceholder: pass\n")
    (src / "sm_placeholder.cu").write_text("// fixture\n")
    (src / "multimem.py").write_text("MultimemGraphBatch bind_multimem_plan ncclMultimemPlanRecordFirst\n")
    (core / "full_cuda_graph.py").write_text("active_plan_storage = None\n")
    return src


def _startup(tmp_path, *args, **overrides):
    # Run the real non-dry launch path with local stand-ins for GPU tools and torchrun.
    repo = tmp_path / "bridge"
    relative = SUITE.relative_to(SUITE.parents[3])
    shutil.copytree(SUITE, repo / relative, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    common = Path("scripts/scale-down/common")
    (repo / common).mkdir(exist_ok=True, parents=True)
    for name in ("nvidia_gpu_info.sh", "run_timestamp_and_logs.sh", "gloo_socket_ifname.sh"):
        shutil.copy2(SUITE.parents[3] / common / name, repo / common / name)
    tools = tmp_path / "bin"
    tools.mkdir(exist_ok=True)
    for name, body in {
        "nvidia-smi": """
            case $* in
                *--query-gpu=index*) for i in 0 1 2 3; do echo "$i, GPU-$i, NVIDIA GB200"; done ;;
                *--reset-gpu-clocks*) echo reset-clocks ;;
                *--lock-gpu-clocks*) echo lock-clocks ;;
                *) exit 30 ;;
            esac""",
        "ip": "echo '2: bond1 inet 10.0.0.1/8'",
        "git": "echo fixture-commit",
        "sha256sum": "echo fixture-checksums",
        "uv": 'echo "GPU-0,GPU-1,GPU-2,GPU-3"',
        "stdbuf": "exec sleep 10",
        "nsys": """
            if [[ $1 == --version ]]; then echo fixture-nsys; exit; fi
            if [[ $1 == profile && " $* " == *" --export=none --stats=false "* ]]; then
                for arg in "$@"; do
                    if [[ $arg == --output=* ]]; then echo report > "${arg#--output=}.nsys-rep"; exit; fi
                done
            fi
            echo "profile failed" >&2
            exit 31""",
    }.items():
        binary = tools / name
        binary.write_text("#!/usr/bin/env bash\n" + body + "\n")
        binary.chmod(0o755)
    env = dict(
        PATH=f"{tools}{os.pathsep}{os.environ['PATH']}",
        NODE_RANK="0",
        MASTER_ADDR="localhost",
        RUN_TIME="20261226-120000",
        RESULTS_ROOT=str(tmp_path / "results"),
        FSDP3_PERSISTENT_NCCL_LIB=os.devnull,
        NSYS_BIN=str(tools / "nsys"),
    )
    env.update(overrides)
    return subprocess.run(
        [
            "bash",
            relative / "run_gb200_comm_influence_on_gemm.sh",
            "--gpu",
            "32",
            "--nnode",
            "8",
            "--ag-cta",
            "1",
            "--rs-cta",
            "1",
            *args,
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_stale_override_keeps_startup_log(tmp_path):
    _mcore_fixture(tmp_path / "bridge/3rdparty/Megatron-LM")
    explicit = tmp_path / "old"
    src = _mcore_fixture(explicit)
    (src / "multimem.py").write_text("MultimemGraphBatch bind_multimem_plan\n")
    for _ in range(2):
        result = _startup(tmp_path, MEGATRON_LM_DIR=str(explicit))
        assert result.returncode == 2, result.stdout
        assert "stage=mcore rc=2" in result.stdout
    logs = list((tmp_path / "results").glob("**/startup/node0-*/benchmark.log"))
    assert len(logs) == 2
    for log in logs:
        assert f"missing ncclMultimemPlanRecordFirst in {src}/multimem.py" in log.read_text()
        assert "stage=mcore rc=2" in log.read_text()


def test_submodule_fallback_and_failed_worker_log(tmp_path):
    _mcore_fixture(tmp_path / "megatron-lm")
    (tmp_path / "megatron-lm/megatron/core/full_cuda_graph.py").unlink()
    deployed = tmp_path / "bridge/3rdparty/Megatron-LM"
    _mcore_fixture(deployed)
    result = _startup(tmp_path)
    assert result.returncode == 31, result.stdout + result.stderr
    logs = list((tmp_path / "results").rglob("benchmark.log"))
    assert len(logs) == 1 and "dp32-ag1-rs1-20261226-120000/node0" in str(logs[0])
    log = logs[0].read_text()
    assert "missing or unreadable" in log and "full_cuda_graph.py" in log
    assert f"MEGATRON_LM_DIR={deployed.resolve()}" in log
    assert "profile failed" in log and "stage=benchmark rc=31" in log
    assert log.count("reset-clocks") == 1


def test_report_only_skips_remote_sqlite(tmp_path):
    _mcore_fixture(tmp_path / "megatron-lm")
    result = _startup(tmp_path, "--report-only")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "for local analysis" in result.stdout
    assert len(list((tmp_path / "results").rglob("*.nsys-rep"))) == 1
    assert not list((tmp_path / "results").rglob("*.sqlite"))


def _report(folder):
    path = folder / "trace.sqlite"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1,'cudaGraphLaunch_v10000'),(2,'nvjet_sm100_NNT'),(3,'fsdpPlaceholder'),
            (4,'ncclSymkDevKernel_Persistent_Multimem_Plan'),(5,'FillFunctor<int>');
        CREATE TABLE TARGET_INFO_GPU(uuid,id,pwGpuId);
        CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,globalTid,correlationId,nameId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,deviceId,graphId,streamId,graphNodeId,correlationId,
            demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,clusterX,clusterY,clusterZ,maxActiveClusters,
            dynamicSharedMemory);
        CREATE TABLE TARGET_INFO_GPU_METRICS(typeId,metricId,metricName);
        CREATE TABLE GPU_METRICS(timestamp,typeId,metricId,value);
    """)
    cases = [["solo", 0], ["placeholder", 0], ["ag", 1024], ["rs", 2048]]
    names = [
        "SM Active [Throughput %]",
        "DRAM Read [Sectors]",
        "DRAM Write [Sectors]",
        "C2C RX User Data [Bytes]",
        "C2C TX User Data [Bytes]",
        "NVLink RX Requests User Data [Bytes]",
        "NVLink RX Responses User Data [Bytes]",
        "NVLink TX Requests User Data [Bytes]",
        "NVLink TX Responses User Data [Bytes]",
    ]
    for rank in (0, 1):
        cfg = dict(
            variant="gemm_more_wave",
            rank=rank,
            uuid=f"uuid{rank}",
            cases=cases,
            ag_ctas=2,
            rs_ctas=4,
            rmsnorm_fwd_margin=4,
            kernels=2,
            shape=[4096, 6144, 5120],
            groups=1,
            metric_hz=100000,
            world=4,
            full_bytes=8192 << 20,
        )
        (folder / f"rank{rank}.json").write_text(json.dumps(cfg))
        pid = (42 + rank) << 24
        gpu = 3 - rank
        db.execute("INSERT INTO TARGET_INFO_GPU VALUES (?,?,?)", (cfg["uuid"], rank, gpu))
        for idx, name in enumerate(names):
            db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?,?,?)", (256 + gpu, idx, name))
        for correlation, (mode, pause) in enumerate(cases, 1):
            t = correlation * 1000000
            duration = 100000 if mode == "solo" else 110000
            label = f"influence/{rank}/{mode}/{pause}/0"
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,NULL)", (t - 20, t + 300000, pid + 1, label))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,1)", (t - 10, pid + 1, correlation))
            query = "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,1,1,?,?,?,?,1,1,?,1,1,?,1,1,76,?)"
            for i in range(2):
                db.execute(
                    query,
                    (t + i * duration, t + (i + 1) * duration, pid, rank, i + 1, correlation, 2, 1056, 256, 2, 217400),
                )
            if mode != "solo":
                idle = mode == "placeholder"
                width = {"placeholder": 1, "ag": 2, "rs": 4}[mode]
                db.execute(
                    query,
                    (
                        t - 1,
                        t + 250000,
                        pid,
                        rank,
                        3,
                        correlation,
                        3 if idle else 4,
                        width,
                        512,
                        0 if idle else width,
                        131072 if idle else 0,
                    ),
                )
                if idle:
                    db.execute(query, (t + 225000, t + 226000, pid, rank, 4, correlation, 5, 1, 32, 0, 0))
            for time in range(t, t + 2 * duration + 1, 10000):
                for idx, value in enumerate([90, 100000 * (rank + 1), 25000, 0, 0, 900000, 0, 0, 450000]):
                    db.execute("INSERT INTO GPU_METRICS VALUES (?,?,?,?)", (time, 256 + gpu, idx, value))
    db.commit()
    db.close()
    return path


def _analyse(trace, *args):
    return subprocess.run([sys.executable, SUITE / "analyse.py", trace, *args], capture_output=True, text=True)


def test_counter_units_graph_correlation_and_waves(tmp_path):
    result = _analyse(_report(tmp_path))
    assert result.returncode == 0, result.stderr
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    for row in rows:
        assert row["ag_ctas"] == "2" and row["rs_ctas"] == "4"
        assert int(row["background_ctas"]) == {"solo": 0, "placeholder": 1, "ag": 2, "rs": 4}[row["mode"]]
        assert row["waves_model"] == "7" and row["waves_minus_one_slot_model"] == "8"
        assert float(row["dram_total_gbps"]) == 400 + 320 * int(row["rank"])
        assert float(row["nvlink_rx_user_gbps"]) == 90
        assert float(row["nvlink_tx_user_pct_of_nominal"]) == 5
        if row["mode"] != "solo":
            assert float(row["slowdown_pct"]) == pytest.approx(10)
            assert float(row["throughput_loss_pct"]) == pytest.approx(100 / 11)
            assert float(row["overlap_pct"]) == 100
    assert len((tmp_path / "kernels.csv").read_text().splitlines()) == 17


def test_replay_time_counts_intersections_and_gaps_once(tmp_path):
    trace = _report(tmp_path)
    with sqlite3.connect(trace) as db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=start-15000 WHERE graphNodeId=2 AND correlationId=3")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=start+5000 WHERE graphNodeId=2 AND correlationId=4")
    result = _analyse(trace)
    assert result.returncode == 0, result.stderr
    with (tmp_path / "groups.csv").open() as f:
        groups = {r["mode"]: r for r in csv.DictReader(f)}
    assert float(groups["ag"]["intersection_us"]) == 15
    assert float(groups["ag"]["mean_kernel_us"]) == 117.5
    assert float(groups["rs"]["gap_us"]) == 5
    for mode in ("ag", "rs"):
        assert float(groups[mode]["us"]) == 110
        assert float(groups[mode]["direction_active_pct"]) == 100
    with (tmp_path / "samples.csv").open() as f:
        shared = [r for r in csv.DictReader(f) if r["mode"] == "ag" and int(r["start_ns"]) == 3100000]
    assert len(shared) == 2 and all(r["index"] == "" for r in shared)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=start+1000 WHERE demangledName=4", "Incomplete overlap"),
        ("UPDATE GPU_METRICS SET value=0 WHERE metricId=5", "no directional NVLink traffic"),
        ("UPDATE GPU_METRICS SET value=0 WHERE metricId=8", "no directional NVLink traffic"),
        ("DELETE FROM GPU_METRICS WHERE metricId=2", "Invalid HBM/NVLink sample"),
        ("DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=2", "Missing or duplicate"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=2 WHERE demangledName=3", "Unexpected CTA geometry"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=4 WHERE demangledName=4", "Unexpected CTA geometry for ag"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET clusterX=2 WHERE demangledName=4", "Unexpected CTA geometry for rs"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET streamId=2 WHERE graphNodeId=2", "unordered compute"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=1 WHERE graphNodeId=2", "unordered compute"),
        ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=end+120000 WHERE graphNodeId=1", "unordered compute"),
    ],
)
def test_reject_bad_traces(tmp_path, change, error):
    path = _report(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute(change)
    result = _analyse(path)
    assert result.returncode != 0 and error in result.stderr


def _simplify(*args):
    return subprocess.run([sys.executable, SUITE / "simplify.py", *args], capture_output=True, text=True)


def test_simplify_four_variants_and_retries(tmp_path):
    nodes = []
    for variant in ("gemm", "gemm_more_wave", "gemm_more_wave_with_margin", "rmsnorm"):
        for attempt in ("120000", "130000"):
            node = tmp_path / f"gb200/comm_influence_on_{variant}/dp32-ag1-rs1-20261226-{attempt}/node0"
            node.mkdir(parents=True)
            (node / "trace.nsys-rep").write_bytes(b"raw report")
            (node / "rank0.json").write_text("{}")
            nodes.append(node)
    result = _simplify(tmp_path, "--gpu", "32", "--ag-cta", "1", "--rs-cta", "1")
    assert result.returncode == 0, result.stderr
    with ZipFile(next(tmp_path.glob("*.zip"))) as archive:
        assert len(json.loads(archive.read("manifest.json"))["reports"]) == 8
        assert archive.testzip() is None
        assert all(item.compress_type == ZIP_DEFLATED for item in archive.infolist())
    assert not list(tmp_path.rglob("*.sqlite"))
    assert _simplify(nodes[-1]).returncode == 0
    with ZipFile(next(nodes[-1].glob("*.zip"))) as archive:
        assert len(json.loads(archive.read("manifest.json"))["reports"]) == 1


def test_simplify_round_trip(tmp_path):
    relative = Path("gb200/comm_influence_on_gemm_more_wave/dp4-ag2-rs4-20261226-120000")
    source = tmp_path / "results"
    node = source / relative / "node0"
    node.mkdir(parents=True)
    trace = _report(node)
    assert _analyse(trace).returncode == 0
    (node / "trace.nsys-rep").write_bytes(b"raw report")
    (node / "extensions").mkdir()
    (node / "extensions/build.so").write_bytes(b"skip")
    for name in ("clocks.csv", "command.txt", "benchmark.log"):
        (node / name).write_text(name)
    other = node.with_name("node1")
    other.mkdir()
    (other / "rank2.json").write_text("{}")
    (other / "other.nsys-rep").write_bytes(b"second report")
    (node.parent.with_name("dp8-ag1-rs1-other") / "node0").mkdir(parents=True)
    package = tmp_path / "data.zip"
    result = _simplify("--results-root", source, "--gpu", "4", "--ag-cta", "2", "--rs-cta", "4", "-o", package)
    assert result.returncode == 0, result.stderr
    with ZipFile(package) as archive:
        names = archive.namelist()
        assert archive.read(str(relative / "node0/trace.nsys-rep")) == b"raw report"
        assert str(relative / "node1/rank2.json") in names
        assert len(json.loads(archive.read("manifest.json"))["reports"]) == 1
        assert not any(n.endswith((".sqlite", ".so", "samples.csv", "other.nsys-rep")) for n in names)
    assert _simplify(node.parent, "-o", package).returncode != 0
    all_nodes = tmp_path / "all.zip"
    assert _simplify(node.parent, "--nsys", "all", "-o", all_nodes).returncode == 0
    with ZipFile(all_nodes) as archive:
        assert str(relative / "node1/other.nsys-rep") in archive.namelist()

    # Stand in for Nsys export with the same SQLite fixture that produced the reference CSVs.
    nsys = tmp_path / "nsys"
    nsys.write_text(
        "#!/usr/bin/env bash\nset -eu\n[[ $1 == export && $2 == --type=sqlite && $3 == *GPU_METRICS* ]]\n"
        '[[ $(cat "$5") == "raw report" ]]\n'
        'echo "${4#--output=}" > "$0.out"\n'
        f'cp "{trace}" "${{4#--output=}}"\n'
    )
    nsys.chmod(0o755)
    result = _analyse(package, "--nsys-bin", nsys)
    assert result.returncode == 0, result.stderr
    dest = package.with_suffix("") / relative / "node0"
    for name in (
        "summary.csv",
        "groups.csv",
        "kernels.csv",
        "samples.csv",
        "clocks.csv",
        "benchmark.log",
        "command.txt",
    ):
        assert (dest / name).read_bytes() == (node / name).read_bytes()
    assert trace.is_file() and not Path((tmp_path / "nsys.out").read_text().strip()).exists()


def test_simplify_rejects_missing_inputs_and_unsafe_paths(tmp_path):
    run = tmp_path / "comm_influence_on_gemm/dp32-ag1-rs1-test"
    (run / "node0").mkdir(parents=True)
    (run / "node0/trace.sqlite").write_bytes(b"do not pack")
    package = tmp_path / "data.zip"
    assert _simplify(run, "-o", package).returncode != 0
    assert not package.exists()
    with ZipFile(package, "w") as archive:
        archive.writestr("../escape", "invalid")
    assert _analyse(package).returncode != 0
    assert not (tmp_path / "escape").exists() and not package.with_suffix("").exists()
