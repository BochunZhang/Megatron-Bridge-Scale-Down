# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one rank of a GEMM and copy-engine multicast AllGather case."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path


HERE = Path(__file__).resolve().parent


def _run_worker(case_path: Path) -> None:
    import torch
    import torch.distributed as dist
    from ce_multicast import NcclCopyEngineAllGather
    from hbm_conflict_benchmark import _calibrate_sleep_cycles_per_us

    sys.path[:0] = [str(HERE.parent / "roofline"), str(HERE.parent / "benchmark")]
    from gemm_benchmark import Gemm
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


def main() -> None:
    """Read the case configuration and run the torchrun worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    _run_worker(parser.parse_args().case)


if __name__ == "__main__":
    main()
