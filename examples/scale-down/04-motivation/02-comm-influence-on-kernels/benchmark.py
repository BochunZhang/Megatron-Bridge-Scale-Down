# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay a complete GB200 compute group with configurable AG and RS CTA counts."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import transformer_engine
import transformer_engine.pytorch
import transformer_engine_torch as tex
from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm


# Use the same Plan ABI and placeholder implementation as Qwen, without a training job.
_MCORE = Path(os.environ["MEGATRON_LM_DIR"])
sys.path[:0] = [
    str(_MCORE / "megatron/core/distributed/fsdp/src/megatron_fsdp"),
    str(Path(__file__).resolve().parents[3] / "gb200/hbm-conflict"),
]
from ce_multicast import _loaded_nccl  # noqa: E402
from multimem import MultimemGraphBatch, MultimemOptions, MultimemTask, bind_multimem_plan  # noqa: E402
from sm_placeholder import SMPlaceholder  # noqa: E402


_LOG = logging.getLogger(__name__)


def _workload(variant, count, device, *, rmsnorm_margin):
    # Rotate disjoint operands within each replay, particularly for Q norm (48 MiB input).
    rms = variant == "rmsnorm"
    m, n, k = (4096 * 24, 256, 0) if rms else (4096, 17408 if variant == "gemm" else 6144, 5120)
    calls, checks = [], []
    for _ in range(count):
        x = torch.randn((m, k or n), dtype=torch.bfloat16, device=device)
        y = torch.empty((m, n), dtype=x.dtype, device=device)
        if rms:
            w = torch.zeros(n, dtype=x.dtype, device=device)
            call = partial(tex.rmsnorm_fwd, x, w, 1e-6, y, None, tex.DType.kBFloat16, rmsnorm_margin, True)
            rows = x[:8].float()
            ref = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + 1e-6)
        else:
            w = torch.randn((k, n), dtype=x.dtype, device=device)
            # TE uses column-major arguments. Both dX operations are dY @ W.
            call = partial(general_gemm, w, x, layout="NN", grad=True, out=y, out_dtype=x.dtype)
            ref = x[:8].float() @ w[:, :8].float()
        calls.append(call)
        checks.append((y[:8, : ref.shape[1]], ref.to(y.dtype)))
    return (m, n, k), calls, checks


def _symmetric_tasks(group, device, size, cleanup):
    backend = group._get_backend(device)
    comm = backend._comm_ptr()
    if not comm:
        raise RuntimeError("Expected an initialized blocking NCCL communicator")
    pool = torch.cuda.MemPool(backend.mem_allocator)
    with torch.cuda.use_mem_pool(pool):
        full = torch.empty(size // 2, device=device, dtype=torch.bfloat16)
        source = torch.empty_like(full)
        shard = torch.full((full.numel() // group.size(),), group.rank() + 1, device=device, dtype=full.dtype)
        result = torch.empty_like(shard)
    for peer, chunk in enumerate(source.chunk(group.size())):
        chunk.fill_(1 + group.rank() % 2 + peer % 2)
    torch.cuda.synchronize()
    backend.register_mem_pool(pool, symm=True)
    cleanup.callback(backend.deregister_mem_pool, pool)
    return comm, {
        "ag": MultimemTask(shard, full, None, "ag"),
        "rs": MultimemTask(source, result, dist.ReduceOp.SUM, "rs"),
    }


def _check_collective(task, group):
    if task.op is None:
        for peer, chunk in enumerate(task.recv.chunk(group.size())):
            if not chunk.eq(peer + 1).all().item():
                raise RuntimeError(f"Invalid BF16 AG shard {peer}")
    else:
        expected = group.size() * (1 + group.rank() % 2) + group.size() // 2
        if not task.recv.eq(expected).all().item():
            raise RuntimeError("Invalid BF16 RS sum")


def _capture(*, calls, mode, pause, ctas, placeholder, lib, entry_bytes, group, comm, tasks, compute, background):
    graph = torch.cuda.CUDAGraph()
    host = torch.empty(entry_bytes, dtype=torch.uint8, pin_memory=True)
    plan = torch.empty_like(host, device=compute.device)
    started = background.record_event()
    options = MultimemOptions(ag_cycles=pause if mode == "ag" else 0, rs_cycles=pause if mode == "rs" else 0)
    with torch.cuda.graph(graph, stream=compute):
        if mode == "placeholder":
            placeholder.start()
        elif mode in tasks:
            background.wait_stream(compute)
            batch = MultimemGraphBatch(
                lib,
                ctas,
                options,
                set(),
                (host.data_ptr(), plan.data_ptr(), entry_bytes),
                background,
                [tasks[mode]],
                group,
                comm,
                started=started,
            )
            # PlanRecordFirst signals CTA readiness. Waiting for batch.finished here would serialize.
            compute.wait_event(started)
        for call in calls:
            call()
        if mode == "placeholder":
            placeholder.stop()
        elif mode in tasks:
            batch.wait(1, compute)
    if mode in tasks:
        plan.copy_(host)
    return graph, plan


def _clock(uuid):
    mhz = subprocess.check_output(
        ["nvidia-smi", "-i", f"GPU-{uuid}", "--query-gpu=clocks.current.sm", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    if mhz != "1800":
        raise RuntimeError(f"Expected 1800 MHz, observed {mhz} on GPU-{uuid}")
    return int(mhz)


def _run(args, device, cleanup):
    rank = dist.get_rank()
    props = torch.cuda.get_device_properties(device)
    if "GB200" not in props.name or props.multi_processor_count != 152:
        raise RuntimeError(f"Expected 152-SM GB200, got {props}")
    uuid = str(props.uuid).removeprefix("GPU-")
    os.environ["CE_HBM_EXPECTED_NCCL_LIB"] = os.environ["FSDP3_PERSISTENT_NCCL_LIB"]
    lib = _loaded_nccl()
    entry_bytes = bind_multimem_plan(lib, launch_first=True)
    ctas = {"solo": 0, "placeholder": 1, "ag": args.ag_cta, "rs": args.rs_cta}
    rmsnorm_margin = max(args.ag_cta, args.rs_cta)
    cases = [("solo", 0), ("placeholder", 0)]
    for mode, values in (("ag", args.ag_pause), ("rs", args.rs_pause)):
        cases.extend((mode, int(cycles)) for cycles in values.split(","))
    cfg = {
        "variant": args.variant,
        "cases": cases,
        "groups": args.groups,
        "kernels": args.kernels,
        "full_bytes": args.size_mib << 20,
        "metric_hz": args.metric,
        "warmup": args.warmup,
        "world": dist.get_world_size(),
        "gemm_margin": os.getenv("NVTE_EXT_MARGIN_SM"),
        "gemm_sm_target": 151 if args.variant == "gemm_more_wave_with_margin" else None,
        "ag_ctas": args.ag_cta,
        "rs_ctas": args.rs_cta,
        "rmsnorm_fwd_margin": rmsnorm_margin,
        "torch": torch.__version__,
        "te": transformer_engine.__version__,
        "nccl": torch.cuda.nccl.version(),
        "cuda": torch.version.cuda,
        "plan_entry_bytes": entry_bytes,
    }
    configs = [None] * cfg["world"]
    dist.all_gather_object(configs, cfg)
    if any(other != cfg for other in configs):
        raise ValueError("Inconsistent schedule, libraries or margins across nodes")
    if tuple(cfg["nccl"][:3]) != (2, 32, 3) or cfg["gemm_margin"] != (
        "1" if args.variant == "gemm_more_wave_with_margin" else None
    ):
        raise RuntimeError(f"Unexpected NCCL or GEMM configuration: {cfg}")

    options = dist.ProcessGroupNCCL.Options()
    options.config.blocking = 1
    group = dist.new_group(backend="nccl", device_id=device, pg_options=options)
    cleanup.callback(dist.destroy_process_group, group)
    comm, tasks = _symmetric_tasks(group, device, cfg["full_bytes"], cleanup)
    placeholder = SMPlaceholder(ctas["placeholder"], device)
    # Initialize the MCore graph wrapper import outside capture.
    from megatron.core.full_cuda_graph import FullCudaGraphWrapper

    if FullCudaGraphWrapper.active_plan_storage is not None:
        raise RuntimeError("Standalone benchmark cannot run inside another graph capture")
    compute, background = torch.cuda.Stream(), torch.cuda.Stream(priority=-1)
    token = torch.zeros(1, device=device)
    torch.manual_seed(2026 + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(compute):
        shape, calls, checks = _workload(args.variant, args.kernels, device, rmsnorm_margin=rmsnorm_margin)
        for call in calls:
            call()
    torch.cuda.synchronize()
    graphs = {}
    # Reset graphs before releasing the captured plan pointers, then unregister the pool.
    cleanup.callback(graphs.clear)
    for mode, pause in cases:
        graph, plan = _capture(
            calls=calls,
            mode=mode,
            pause=pause,
            ctas=ctas[mode],
            placeholder=placeholder,
            lib=lib,
            entry_bytes=entry_bytes,
            group=group,
            comm=comm,
            tasks=tasks,
            compute=compute,
            background=background,
        )
        graphs[mode, pause] = (graph, plan)  # Keep each device descriptor alive until graph destruction.
        cleanup.callback(graph.reset)
        if mode in tasks:
            tasks[mode].recv.fill_(-1)
        for output, _ in checks:
            output.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()
        for _ in range(args.warmup):
            graph.replay()
        torch.cuda.synchronize()
        for output, expected in checks:
            torch.testing.assert_close(output, expected, rtol=0.015, atol=0.02)
        if mode in tasks:
            _check_collective(tasks[mode], group)

    cfg.update(rank=rank, uuid=uuid, shape=shape, sm_mhz_before=_clock(uuid))
    dist.barrier()
    torch.cuda.profiler.start()
    dist.barrier()
    for (mode, pause), (graph, _) in graphs.items():
        for repeat in range(args.groups):
            # GPU barrier before each replay, outside the graph and the measured kernel interval.
            dist.all_reduce(token, group=group)
            with torch.cuda.nvtx.range(f"influence/{rank}/{mode}/{pause}/{repeat}"):
                graph.replay()
                torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.profiler.stop()
    cfg["sm_mhz_after"] = _clock(uuid)
    for task in tasks.values():
        _check_collective(task, group)
    for output, expected in checks:
        torch.testing.assert_close(output, expected, rtol=0.015, atol=0.02)
    (args.out / f"rank{rank}.json").write_text(json.dumps(cfg, indent=2) + "\n")
    dist.barrier()
    cleanup.close()
    _LOG.info("rank %d validated %d cases, %d measured replays each", rank, len(cases), args.groups)


def main() -> None:
    """Launch one worker per GPU from suite.sh."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("variant", "ag-pause", "rs-pause"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("size-mib", "kernels", "groups", "warmup", "metric"):
        parser.add_argument(f"--{name}", type=int, required=True)
    for name in ("ag-cta", "rs-cta"):
        parser.add_argument(f"--{name}", type=int, choices=(1, 2, 4, 6, 8), default=1)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    with ExitStack() as cleanup:
        cleanup.callback(dist.destroy_process_group)
        _run(args, device, cleanup)


if __name__ == "__main__":
    main()
