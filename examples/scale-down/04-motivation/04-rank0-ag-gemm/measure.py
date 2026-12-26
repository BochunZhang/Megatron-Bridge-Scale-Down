# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure BF16 GEMM during separate STMC AG and LDMC RS sweeps on global rank zero."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import struct
import subprocess
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path


_LOG = logging.getLogger(__name__)
SHAPE = (4096, 17408, 5120)
NCCL_DIR = "nccl/nccl-2.32.3-persistent-multimem-ag-rs-v5-after-stg"


def _schedule(ag_pauses: str | None, *, rank: int, rs_pauses: str | None = None) -> list[tuple[str, int, int]]:
    # The sweep coordinate is global. Never key graphs by the local value,
    # which is zero for every collective on every other rank.
    if ag_pauses is None and rs_pauses is None:
        raise ValueError("At least one collective must be selected")
    cases = [("solo", 0, 0), ("placeholder", 0, 0)]
    for mode, pauses in (("ag", ag_pauses), ("rs", rs_pauses)):
        if pauses is None:
            continue
        cycles = [int(p) for p in pauses.split(",")]
        if len(set(cycles)) != len(cycles) or not all(0 <= p <= 0xFFFFFFFF for p in cycles):
            raise ValueError(f"Expected unique uint32 {mode} pauses")
        if 0 not in cycles:
            cycles.insert(0, 0)
        cases.extend((mode, p, p if rank == 0 else 0) for p in cycles)
    return cases


def _clock(uuid: str) -> int:
    value = subprocess.check_output(
        ["nvidia-smi", "-i", f"GPU-{uuid}", "--query-gpu=clocks.current.sm", "--format=csv,noheader,nounits"],
        text=True,
    )
    if int(value) != 1800:
        raise RuntimeError(f"Expected 1800 MHz on GPU-{uuid}, observed {value.strip()}")
    return int(value)


def _check_plan(data: bytes, *, expected: int, mode: str = "ag") -> int:
    # Persistent V5 layout: 16-byte ready slot, 80-byte aligned MultimemTask,
    # uint32 pauseCycles and qos, then 8 bytes of tail padding.
    if len(data) != 112:
        raise RuntimeError(f"Unexpected NCCL Plan entry size {len(data)}")
    # ncclMultimemKind_t follows the 64-byte ncclSymkDevWork in the task.
    if struct.unpack_from("<I", data, 80)[0] != {"ag": 0, "rs": 1}[mode]:
        raise RuntimeError(f"Wrong encoded collective for {mode}")
    cycles, qos = struct.unpack_from("<II", data, 96)
    if (cycles, qos) != (expected, 0):
        raise RuntimeError(f"Expected {expected} cycles and QoS off, got {cycles} cycles and QoS={qos}")
    return cycles


def _nccl() -> ctypes.CDLL:
    # Never pass a ProcessGroupNCCL communicator to a second libnccl.
    sdk = Path(__file__).resolve().parents[4] / NCCL_DIR
    expected = (sdk / "build/lib/libnccl.so.2").resolve(strict=True)
    if (
        not expected.is_relative_to(sdk.resolve())
        or Path(os.environ["FSDP3_PERSISTENT_NCCL_LIB"]).resolve() != expected
    ):
        raise RuntimeError(f"Expected the V5 after-STG library inside {sdk}")
    libraries = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5]).name.startswith("libnccl.so"):
            libraries.add(Path(fields[5]).resolve())
    if libraries != {expected}:
        raise RuntimeError(f"Expected only {expected}, loaded {libraries}")
    lib = ctypes.CDLL(str(expected), mode=os.RTLD_NOW | os.RTLD_NOLOAD)
    lib.ncclGetErrorString.argtypes = [ctypes.c_int]
    lib.ncclGetErrorString.restype = ctypes.c_char_p
    return lib


def _run(args: argparse.Namespace, cleanup: ExitStack) -> None:
    import torch
    import torch.distributed as dist
    import transformer_engine
    from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm

    sys.path.insert(0, str(Path(os.environ["MEGATRON_LM_DIR"]) / "megatron/core/distributed/fsdp/src/megatron_fsdp"))
    from multimem import MultimemGraphBatch, MultimemOptions, MultimemTask, bind_multimem_plan
    from sm_placeholder import SMPlaceholder

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    cleanup.callback(dist.destroy_process_group)
    rank, world = dist.get_rank(), dist.get_world_size()
    props = torch.cuda.get_device_properties(device)
    if "GB200" not in props.name or props.multi_processor_count != 152:
        raise RuntimeError(f"Expected 152-SM GB200, got {props}")
    uuid = str(props.uuid).removeprefix("GPU-")
    lib = _nccl()
    entry_bytes = bind_multimem_plan(lib, launch_first=True)
    schedule = _schedule(args.ag_pause, rank=rank, rs_pauses=args.rs_pause)
    widths = {mode: width for mode, width in (("ag", args.ag_cta), ("rs", args.rs_cta)) if width is not None}
    if set(widths) != {mode for mode, _, _ in schedule[2:]}:
        raise ValueError("Each selected collective needs its own CTA count and pause list")
    experiment = "rank0-" + "-".join(widths) + "-gemm"
    cfg = dict(
        experiment=experiment,
        nccl_dir=NCCL_DIR,
        nccl_sha256=os.environ["RANK0_NCCL_SHA256"],
        rs_pause_position="after-stg",
        world=world,
        shape=SHAPE,
        full_bytes=args.size_mib << 20,
        cases=[(mode, p) for mode, p, _ in schedule],
        groups=args.groups,
        kernels=args.kernels,
        warmup=args.warmup,
        ag_ctas=args.ag_cta,
        rs_ctas=args.rs_cta,
        metric_hz=args.metric,
        compute_sync="external_event",
        cuda_graph=True,
        launch_comm_first=True,
        gemm_margin=os.getenv("NVTE_EXT_MARGIN_SM"),
        torch=torch.__version__,
        te=transformer_engine.__version__,
        cuda=torch.version.cuda,
        nccl=torch.cuda.nccl.version(),
        plan_entry_bytes=entry_bytes,
    )
    configs = [None] * world
    dist.all_gather_object(configs, cfg)
    if any(c != cfg for c in configs) or tuple(cfg["nccl"][:3]) != (2, 32, 3) or cfg["gemm_margin"] is not None:
        raise RuntimeError(f"Inconsistent schedule, unexpected NCCL version or GEMM margin: {cfg}")

    opts = dist.ProcessGroupNCCL.Options()
    opts.config.blocking = 1
    group = dist.new_group(backend="nccl", device_id=device, pg_options=opts)
    cleanup.callback(dist.destroy_process_group, group)
    backend = group._get_backend(device)
    comm = backend._comm_ptr()
    if not comm or group.rank() != rank:
        raise RuntimeError("Expected the full blocking NCCL group in global rank order")
    pool = torch.cuda.MemPool(backend.mem_allocator)
    tasks = {}
    elements = cfg["full_bytes"] // 2
    with torch.cuda.use_mem_pool(pool):
        if "ag" in widths:
            full = torch.empty(elements, dtype=torch.bfloat16, device=device)
            shard = torch.full((elements // world,), rank + 1, dtype=full.dtype, device=device)
            tasks["ag"] = MultimemTask(shard, full, None, "ag")
        if "rs" in widths:
            source = torch.empty(elements, dtype=torch.bfloat16, device=device)
            reduced = torch.empty(elements // world, dtype=source.dtype, device=device)
            # Destination-specific values with exact BF16 sums for up to 64 ranks.
            for peer, chunk in enumerate(source.chunk(world)):
                chunk.fill_(1 + rank % 2 + peer % 2)
            tasks["rs"] = MultimemTask(source, reduced, dist.ReduceOp.SUM, "rs")
    torch.cuda.synchronize()
    backend.register_mem_pool(pool, symm=True)
    cleanup.callback(backend.deregister_mem_pool, pool)
    placeholder = SMPlaceholder(1, device)
    from megatron.core.full_cuda_graph import FullCudaGraphWrapper

    if FullCudaGraphWrapper.active_plan_storage is not None:
        raise RuntimeError("Cannot nest the benchmark in a training capture")
    compute, background = torch.cuda.Stream(), torch.cuda.Stream(priority=-1)
    token = torch.zeros(1, device=device)
    torch.manual_seed(2026 + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    m, n, k = SHAPE
    calls, checks = [], []
    with torch.cuda.stream(compute):
        for _ in range(args.kernels):
            dy = torch.randn((m, k), dtype=torch.bfloat16, device=device)
            dx = torch.empty((m, n), dtype=dy.dtype, device=device)
            w = torch.randn((k, n), dtype=dy.dtype, device=device)
            calls.append(partial(general_gemm, w, dy, layout="NN", grad=True, out=dx, out_dtype=dy.dtype))
            checks.append((dx[:8, :8], (dy[:8].float() @ w[:, :8].float()).to(dy.dtype)))
            calls[-1]()
    torch.cuda.synchronize()

    def validate(direction: str) -> None:
        for actual, expected in checks:
            torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.02)
        if direction == "ag":
            for peer, chunk in enumerate(tasks["ag"].recv.chunk(world)):
                if not chunk.eq(peer + 1).all().item():
                    raise RuntimeError(f"Incorrect AG shard {peer}")
        elif direction == "rs":
            expected_sum = world * (1 + rank % 2) + world // 2
            if not tasks["rs"].recv.eq(expected_sum).all().item():
                raise RuntimeError(f"Incorrect RS sum on rank {rank}")

    graphs, encoded = {}, {mode: [] for mode in widths}
    cleanup.callback(graphs.clear)
    for mode, sweep, local in schedule:
        graph = torch.cuda.CUDAGraph()
        boundaries = [torch.cuda.Event(external=True) for _ in calls[1:]]
        plan = None
        if mode in tasks:
            host = torch.empty(entry_bytes, dtype=torch.uint8, pin_memory=True)
            plan = torch.empty_like(host, device=device)
            started = background.record_event()
        with torch.cuda.graph(graph, stream=compute):
            if mode == "placeholder":
                placeholder.start()
            elif mode in tasks:
                background.wait_stream(compute)
                batch = MultimemGraphBatch(
                    lib,
                    widths[mode],
                    MultimemOptions(ag_cycles=local if mode == "ag" else 0, rs_cycles=local if mode == "rs" else 0),
                    set(),
                    (host.data_ptr(), plan.data_ptr(), entry_bytes),
                    background,
                    [tasks[mode]],
                    group,
                    comm,
                    started=started,
                )
                compute.wait_event(started)
            for index, call in enumerate(calls):
                if index:
                    boundaries[index - 1].record(compute)
                    compute.wait_event(boundaries[index - 1])
                call()
            if mode == "placeholder":
                placeholder.stop()
            elif mode in tasks:
                batch.wait(1, compute)
        graphs[mode, sweep] = graph, plan, boundaries
        cleanup.callback(graph.reset)
        if mode in tasks:
            encoded[mode].append(_check_plan(bytes(host.tolist()), expected=local, mode=mode))
            plan.copy_(host)
            tasks[mode].recv.fill_(-1)
        for actual, _ in checks:
            actual.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()
        for _ in range(args.warmup):
            graph.replay()
        torch.cuda.synchronize()
        validate(mode)

    before = _clock(uuid)
    dist.barrier()
    torch.cuda.profiler.start()
    dist.barrier()
    for (mode, sweep), (graph, _, _) in graphs.items():
        for repeat in range(args.groups):
            dist.all_reduce(token, group=group)
            with torch.cuda.nvtx.range(f"rank0_comm/{rank}/{mode}/{sweep}/{repeat}"):
                graph.replay()
                torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.profiler.stop()
    after = _clock(uuid)
    for direction in tasks:
        validate(direction)
    evidence = dict(
        rank=rank,
        uuid=uuid,
        ag_cycles=encoded.get("ag", []),
        rs_cycles=encoded.get("rs", []),
        sm_mhz_before=before,
        sm_mhz_after=after,
    )
    ranks = [None] * world
    dist.all_gather_object(ranks, evidence)
    if rank == 0:
        (args.out / "run.json").write_text(json.dumps(dict(cfg, ranks=ranks), indent=2) + "\n")
        _LOG.info("Verified %d graphs on %d ranks", len(graphs), world)
    dist.barrier()
    cleanup.close()


def main() -> None:
    """Launch one worker per GPU via the dedicated shell launcher."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("size-mib", "groups", "kernels", "warmup", "metric"):
        parser.add_argument(f"--{option}", required=True, type=int)
    for mode in ("ag", "rs"):
        parser.add_argument(f"--{mode}-pause")
        parser.add_argument(f"--{mode}-cta", type=int, choices=(1, 2, 4, 6, 8))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    with ExitStack() as cleanup:
        _run(args, cleanup)


if __name__ == "__main__":
    main()
