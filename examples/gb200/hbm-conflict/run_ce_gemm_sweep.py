# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trace GPU 2 GEMM while NCCL copy engines multicast HBM shards."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "roofline"))

from run_gemm_sweep import (
    NSYS_DEFAULT,
    TRACE_GPU,
    add_sweep_options,
    capture_case,
    gemm_cases,
    gpu_environment,
    nsys_command,
    positive_int,
    prepare_output,
)


LOGGER = logging.getLogger(__name__)
_MULTICAST_THRESHOLD = 1 << 62
_AG_PATH = re.compile(r"NCCL INFO (AllGather(?: \[[^\]]+\])?: \d+ Bytes -> .*)")


def _gpu_ids(value: str) -> list[int]:
    gpus = [int(gpu) for gpu in value.split(",")]
    if not 3 <= len(gpus) <= 255 or min(gpus) < 0 or len(set(gpus)) != len(gpus) or TRACE_GPU not in gpus:
        raise argparse.ArgumentTypeError(f"select 3 to 255 distinct GPU indices including GPU {TRACE_GPU}")
    return gpus


def _ce_environment(args: argparse.Namespace, case_dir: Path) -> list[str]:
    interface = os.environ.get("GLOO_SOCKET_IFNAME") or "lo"
    environment = [
        f"GLOO_SOCKET_IFNAME={interface}",
        f"NCCL_SOCKET_IFNAME={os.environ.get('NCCL_SOCKET_IFNAME') or '=' + interface}",
        "NCCL_COMM_BLOCKING=1",
        "NCCL_CUMEM_ENABLE=1",
        "NCCL_CTA_POLICY=ZERO",
        "NCCL_WIN_ENABLE=1",
        "NCCL_NVLS_ENABLE=1",
        f"NCCL_CE_COLL_AG_MULTICAST_THRESHOLD={_MULTICAST_THRESHOLD}",
        "NCCL_CE_INTRA_GPU_MEMCPY_ENABLE=1",
        "NCCL_DEBUG=INFO",
        "NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING",
        f"NCCL_DEBUG_FILE={str(case_dir).replace('%', '%%')}/nccl-%h-%p.log",
    ]
    if args.nccl_lib is not None:
        preload = os.environ.get("LD_PRELOAD")
        library = args.nccl_lib.resolve()
        environment += [f"LD_PRELOAD={library}:{preload}" if preload else f"LD_PRELOAD={library}"]
        environment += [f"CE_HBM_EXPECTED_NCCL_LIB={library}"]
    return environment


def _validate_ce_path(case_dir: Path, *, shard_bytes: int) -> bool:
    expected = f"AllGather [Copy Engine]: {shard_bytes} Bytes -> cudaMemcpy; CE synchronization with NVLS"
    threshold_log = f"NCCL_CE_COLL_AG_MULTICAST_THRESHOLD set by environment to {_MULTICAST_THRESHOLD}."
    paths = set()
    threshold_seen = False
    for path in case_dir.glob("nccl-*.log"):
        log = path.read_text(encoding="utf-8", errors="replace")
        paths.update(_AG_PATH.findall(log))
        threshold_seen |= threshold_log in log
    if paths == {expected} and threshold_seen:
        return True
    LOGGER.error("NCCL logs did not confirm multicast CE AllGather in %s. Found %s", case_dir, sorted(paths))
    return False


def _run_worker(case_path: Path) -> None:
    import torch
    import torch.distributed as dist
    from ce_multicast import NcclCopyEngineAllGather
    from gemm_benchmark import Gemm
    from hbm_conflict_benchmark import _calibrate_sleep_cycles_per_us

    sys.path.insert(0, str(HERE.parent / "benchmark"))
    from mbench.gate import LaunchGate

    config = json.loads(case_path.read_text(encoding="utf-8"))
    local_rank = int(os.environ["LOCAL_RANK"])
    gpu = config["gpus"][local_rank]
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    try:
        with ExitStack() as cleanup:
            rank = dist.get_rank()
            collective = NcclCopyEngineAllGather(
                device, rank, dist.get_world_size(), config["ag_output_bytes"], host_input=False
            )
            cleanup.callback(collective.close)
            comm_stream = torch.cuda.Stream(device=device)
            gemm_stream = torch.cuda.Stream(device=device)
            gemm = None
            lead_cycles = 0
            if gpu == config["gemm_gpu"]:
                with torch.cuda.stream(gemm_stream):
                    gemm = Gemm(config, device)
                    gemm.warmup(config["warmup"])
                    if config["lead_us"]:
                        lead_cycles = round(config["lead_us"] * _calibrate_sleep_cycles_per_us())

            dist.barrier()
            with torch.cuda.stream(comm_stream):
                collective.run()
                collective.reset_output()
            torch.cuda.synchronize(device)

            gate = LaunchGate(timeout_s=30.0)
            cleanup.callback(gate.close)
            comm_start, gemm_done = torch.cuda.Event(), torch.cuda.Event()
            dist.barrier()
            with torch.cuda.nvtx.range(f"rank{rank:02d}-gpu{gpu}"):
                try:
                    gate.arm(comm_stream)
                    for index in range(config["gemm_rounds"]):
                        with torch.cuda.stream(comm_stream):
                            if gemm is not None:
                                if index:
                                    comm_stream.wait_event(gemm_done)
                                comm_start.record()
                            with torch.cuda.nvtx.range(f"comm{index:02d}"):
                                collective.run()
                        if gemm is not None:
                            with torch.cuda.stream(gemm_stream):
                                gemm_stream.wait_event(comm_start)
                                if lead_cycles:
                                    torch.cuda._sleep(lead_cycles)
                                gemm.enqueue(index)
                                gemm_done.record()
                    # Release only after every rank has queued the full batch.
                    dist.barrier()
                finally:
                    gate.release()

            torch.cuda.synchronize(device)
            if gate.watchdog_fired():
                raise RuntimeError(f"Rank {rank} timed out while queueing GEMM and CE work")
            collective.validate()
            if gemm is not None:
                gemm.validate()
            dist.barrier()
            if gemm is not None:
                gemm.save_result(case_path.parent, nccl_version=collective.version)
    finally:
        dist.destroy_process_group()


def main() -> int:
    """Capture HBM-source multicast AllGather overlapping GPU 2 GEMM."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpus", type=_gpu_ids, default="0,1,2,3", help="GPU indices in PCI bus order, including GPU 2"
    )
    parser.add_argument("--size-mib", type=positive_int, default=4096, help="Full AllGather output per GPU in MiB")
    parser.add_argument("--lead-us", type=int, default=100, help="Delay before GEMM to allow CE synchronization")
    parser.add_argument("--nccl-lib", type=Path, help="Optional libnccl.so.2 to preload")
    parser.add_argument("--nsys", default=os.environ.get("NSYS_BIN") or str(NSYS_DEFAULT))
    add_sweep_options(parser)
    args = parser.parse_args()
    args.gemm_rounds = args.gemm_rounds or 8
    size_bytes = args.size_mib << 20
    shard_bytes, remainder = divmod(size_bytes, len(args.gpus))
    if remainder:
        parser.error("the AllGather output size in bytes must be divisible by the GPU count")
    if args.lead_us < 0:
        parser.error("--lead-us must be nonnegative")
    if not args.dry_run and args.nccl_lib is not None and not args.nccl_lib.is_file():
        parser.error(f"--nccl-lib does not point to a library: {args.nccl_lib}")
    try:
        output = prepare_output(args, group="hbm-conflict/ce-gemm-sweep", profiler="nsys", binary=args.nsys)
    except (OSError, subprocess.CalledProcessError) as exc:
        LOGGER.error("Could not start the sweep. %s", exc)
        return 1

    failed = False
    for case in gemm_cases(args):
        case_dir = case.directory(output)
        command = [
            "env",
            "-u",
            "NCCL_ALGO",
            "-u",
            "NCCL_PROTO",
            *gpu_environment(args.gpus),
            *_ce_environment(args, case_dir),
            *nsys_command(args.nsys, case_dir),
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={len(args.gpus)}",
            str(Path(__file__).resolve()),
            "--worker",
            str(case_dir / "case.json"),
        ]
        metadata = case.metadata(args=args, gpus=args.gpus, gemm_gpu=TRACE_GPU)
        metadata.update(ag_output_bytes=size_bytes, ag_shard_bytes=shard_bytes, lead_us=args.lead_us)
        captured = capture_case(command, case_dir, metadata, profiler="nsys", dry_run=args.dry_run)
        if not captured or (not args.dry_run and not _validate_ce_path(case_dir, shard_bytes=shard_bytes)):
            failed = True
    return int(failed)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _run_worker(Path(sys.argv[2]))
    else:
        raise SystemExit(main())
