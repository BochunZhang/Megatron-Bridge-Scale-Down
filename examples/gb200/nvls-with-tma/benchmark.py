# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-CTA symmetric collectives on one GB200 or H800 node."""

import argparse
import json
import logging
import os
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist


def main() -> None:
    """Validate all ranks and time each operation with CUDA events."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=("ag", "rs"), required=True)
    parser.add_argument("--mib", type=int, default=1024)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.mib, args.iters, args.warmup) < 1:
        parser.error("sizes and iteration counts must be positive")
    logging.basicConfig(level=logging.INFO)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    loaded = {
        Path(fields[5]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if len(fields := line.split(maxsplit=5)) == 6 and Path(fields[5]).name.startswith("libnccl.so")
    }
    if loaded != {args.lib.resolve()} or torch.cuda.nccl.version()[:3] != (2, 32, 3):
        raise RuntimeError(f"Expected NCCL 2.32.3 from {args.lib}, found {loaded}")
    with ExitStack() as cleanup:
        dist.init_process_group("gloo")
        cleanup.callback(dist.destroy_process_group)
        rank = dist.get_rank()
        world = dist.get_world_size()
        if not 2 <= world <= 8 or torch.cuda.get_device_capability() not in ((9, 0), (10, 0)):
            raise RuntimeError("Expected 2–8 SM90 or SM100 ranks")
        if (args.mib << 20) % (4096 * world):
            raise ValueError("Each shard must contain whole 4 KiB tiles")
        group = dist.new_group(backend="nccl", device_id=device)
        cleanup.callback(dist.destroy_process_group, group)
        backend = group._get_backend(device)
        pool = torch.cuda.MemPool(backend.mem_allocator)
        count = args.mib * 2**19
        with torch.cuda.use_mem_pool(pool):
            full = torch.empty(count, device=device, dtype=torch.bfloat16)
            shard = torch.empty(count // world, device=device, dtype=torch.bfloat16)
        backend.register_mem_pool(pool, symm=True)
        cleanup.callback(backend.deregister_mem_pool, pool)
        cleanup.callback(torch.cuda.synchronize)
        ag = args.op == "ag"
        # Vary values across both positions and owners, keeping BF16 sums exact.
        pattern = torch.arange(count // world, device=device, dtype=torch.int32).remainder_(13).bfloat16()
        for epoch, steps in enumerate((args.warmup, args.iters), start=1):
            if ag:
                full.fill_(float("nan"))
                shard.copy_(pattern + rank + epoch)
            else:
                shard.fill_(float("nan"))
                for owner, chunk in enumerate(full.chunk(world)):
                    chunk.copy_(pattern + rank + owner + epoch)
            events = [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(steps)
            ]
            torch.cuda.synchronize()
            dist.barrier()
            capture = epoch == 2 and rank == 0
            if capture:
                torch.cuda.profiler.start()
                time.sleep(0.02)
            dist.barrier()
            with torch.cuda.nvtx.range(f"{args.op}/epoch-{epoch}"):
                for start, end in events:
                    start.record()
                    if ag:
                        dist.all_gather_into_tensor(full, shard, group=group)
                    else:
                        dist.reduce_scatter_tensor(shard, full, group=group)
                    end.record()
            torch.cuda.synchronize()
            dist.barrier()
            if capture:
                time.sleep(0.02)
                torch.cuda.profiler.stop()
            dist.barrier()
            if ag:
                valid = all(torch.equal(chunk, pattern + peer + epoch) for peer, chunk in enumerate(full.chunk(world)))
            else:
                valid = torch.equal(shard, world * pattern + (world * (rank + epoch) + world * (world - 1) // 2))
            if not valid:
                raise RuntimeError(f"Incorrect {args.op} on rank {rank}, epoch {epoch}")
        samples = [start.elapsed_time(end) * 1000 for start, end in events]
        times = [[] for _ in range(world)]
        dist.all_gather_object(times, samples)
        if rank == 0:
            us = median(max(row) for row in zip(*times, strict=True))
            result = dict(
                op=args.op,
                gpus=world,
                model=torch.cuda.get_device_name(),
                mib=args.mib,
                iters=args.iters,
                warmup=args.warmup,
                profiled=True,
                rank_us=times,
                median_us=us,
                bus_GBs=args.mib * 2**20 * (world - 1) / world / (us * 1000),
                lib=str(args.lib.resolve()),
            )
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            logging.getLogger(__name__).info("%s %.2f us, %.2f GB/s busbw", args.op, us, result["bus_GBs"])


if __name__ == "__main__":
    main()
