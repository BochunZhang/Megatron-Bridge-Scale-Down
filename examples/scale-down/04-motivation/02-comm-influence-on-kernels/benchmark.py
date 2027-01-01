# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay a compute group with persistent or stock (02) or synthetic (05) collectives."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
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
    str(Path(__file__).resolve().parent),
    str(_MCORE / "megatron/core/distributed/fsdp/src/megatron_fsdp"),
    str(Path(__file__).resolve().parents[3] / "gb200/hbm-conflict"),
]
from ce_graph import _bind_ce, _capture_ce, _ce_ag, _init_ce, _serial_calls  # noqa: E402, F401
from ce_multicast import _loaded_nccl  # noqa: E402
from gb200_clocks import log_clock_diagnostics  # noqa: E402
from multimem import MultimemGraphBatch, MultimemOptions, MultimemTask, bind_multimem_plan  # noqa: E402
from sm_placeholder import SMPlaceholder  # noqa: E402
from stock_nccl import STOCK_SYNC_EVENTS, _bind_stock, _capture_stock  # noqa: E402


_LOG = logging.getLogger(__name__)


def _workload(variant, count, device, *, rmsnorm_margin):
    # Q normalizes each head separately. The residual stream normalizes one full token per row.
    if variant == "rmsnorm":
        m, n, k = 4096 * 24, 256, 0
    elif variant == "rmsnorm_hidden":
        m, n, k = 4096, 5120, 0
    else:
        m, n, k = 4096, 17408 if variant in ("gemm", "gemm_with_margin") else 6144, 5120
    # Rotate disjoint operands within each replay.
    calls, checks = [], []
    for _ in range(count):
        x = torch.randn((m, k or n), dtype=torch.bfloat16, device=device)
        y = torch.empty((m, n), dtype=x.dtype, device=device)
        if k == 0:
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
    plan = None
    if mode in tasks:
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


def _clock(uuid: str, *, platform: str = "gb200") -> int:
    mhz = subprocess.check_output(
        ["nvidia-smi", "-i", f"GPU-{uuid}", "--query-gpu=clocks.current.sm", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5 if platform == "gb200" else None,
    ).strip()
    if int(mhz) <= 0 or (platform == "gb200" and mhz != "1800"):
        raise RuntimeError(f"Unexpected {platform} clock {mhz} MHz on GPU-{uuid}")
    return int(mhz)


def _checked_clock(uuid: str, *, platform: str, phase: str) -> int:
    # A unilateral exception here would leave peers waiting at the next Gloo barrier.
    if platform != "gb200":
        return _clock(uuid, platform=platform)
    mhz = None
    error = None
    try:
        mhz = _clock(uuid, platform=platform)
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
        error = f"rank {dist.get_rank()} GPU-{uuid}: {exc}"
        log_clock_diagnostics(f"GPU-{uuid}")
    errors: list[str | None] = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    failures = [msg for msg in errors if msg is not None]
    if failures or mhz is None:
        raise RuntimeError(f"GB200 clock check {phase} profiling failed: " + " | ".join(failures))
    return mhz


def _validate_platform(args, props, world):
    hopper = args.platform == "h800"
    sm_count = 132 if hopper else 152
    if args.platform.upper() not in props.name or props.multi_processor_count != sm_count:
        raise RuntimeError(f"Expected {sm_count}-SM {args.platform}, got {props}")
    if hopper:
        if not args.fake_comm or (props.major, props.minor) != (9, 0) or world not in (4, 8):
            raise ValueError("H800 requires 4 or 8 SM90 GPUs and fake communication")
        if args.variant not in ("gemm_with_margin", "gemm_more_wave_with_margin", "rmsnorm", "rmsnorm_hidden"):
            raise ValueError("Expected an H800 margin-1 workload")
        for name in ("NVTE_FWD_LAYERNORM_SM_MARGIN", "NVTE_BWD_LAYERNORM_SM_MARGIN"):
            if os.getenv(name) != "1":
                raise ValueError(f"Expected {name}=1 on H800")
    elif args.variant == "gemm_with_margin":
        raise ValueError("gemm_with_margin requires H800")
    return 1 if hopper else max(args.ag_cta, args.rs_cta)


def _run(args, device, cleanup):
    rank = dist.get_rank()
    props = torch.cuda.get_device_properties(device)
    rmsnorm_margin = _validate_platform(args, props, dist.get_world_size())
    uuid = str(props.uuid).removeprefix("GPU-")
    lib_env = "NCCL_STOCK_LIB" if args.stock_nccl else "FSDP3_PERSISTENT_NCCL_LIB"
    os.environ["CE_HBM_EXPECTED_NCCL_LIB"] = os.environ[lib_env]
    lib = _loaded_nccl()
    if args.stock_nccl:
        _bind_stock(lib, stock_sync=args.stock_sync)
        entry_bytes = 0
    else:
        entry_bytes = bind_multimem_plan(lib, launch_first=True)
    check_collective: Callable[[MultimemTask, dist.ProcessGroup], None]
    if args.fake_comm:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "05-fake-comm-influence-on-kernels"))
        from fake_comm import check_collective as check_fake_collective
        from fake_comm import check_plan, resolve_fake_rank

        if args.rs_pause_position != "after-stg" or os.getenv("NCCL_MULTIMEM_FAKE_COMM") != "1":
            raise ValueError("V6 requires after-stg and NCCL_MULTIMEM_FAKE_COMM=1")
        fake_rank = resolve_fake_rank(args.fake_rank, dist.get_world_size())
        is_fake = fake_rank is None or rank == fake_rank
        check_collective = partial(check_fake_collective, fake_rank=fake_rank)
    else:
        if not args.stock_nccl:
            _bind_ce(lib)
        check_collective = _check_collective
    ctas = {"solo": 0, "placeholder": 1, "ag": args.ag_cta, "rs": args.rs_cta}
    reserve_gemm_sm = args.variant in ("gemm_with_margin", "gemm_more_wave_with_margin")
    cases = [("solo", 0), ("placeholder", 0)]
    for mode, values in (("ag", args.ag_pause), ("rs", args.rs_pause)):
        cases.extend((mode, int(cycles)) for cycles in values.split(","))
    granularities = [int(value) for value in args.ce_granularity_bytes.split(",")] if args.ce_granularity_bytes else []
    shard_bytes = (args.size_mib << 20) // dist.get_world_size()
    if len(set(granularities)) != len(granularities) or not all(0 <= n <= shard_bytes for n in granularities):
        raise ValueError(f"Invalid or duplicate CE chunk sizes for {shard_bytes} bytes: {granularities}")
    cases.extend(("ce_ag", n) for n in granularities)
    cfg = {
        "platform": args.platform,
        "sm_count": props.multi_processor_count,
        "clock_policy": "observed" if args.platform == "h800" else "locked_1800",
        "variant": args.variant,
        "cases": cases,
        "groups": args.groups,
        "kernels": args.kernels,
        "compute_sync": "external_event",
        "rs_pause_position": args.rs_pause_position,
        "full_bytes": args.size_mib << 20,
        "metric_hz": args.metric,
        "warmup": args.warmup,
        "world": dist.get_world_size(),
        "gemm_margin": os.getenv("NVTE_EXT_MARGIN_SM"),
        "gemm_sm_target": props.multi_processor_count - 1 if reserve_gemm_sm else None,
        "ag_ctas": args.ag_cta,
        "rs_ctas": args.rs_cta,
        "ce_mc_self_import": None if args.stock_nccl else int(os.environ["NCCL_CE_MC_SELF_IMPORT"]),
        "ce_backend": "direct" if granularities else None,
        "ce_granularities_bytes": granularities,
        "rmsnorm_fwd_margin": rmsnorm_margin,
        "rmsnorm_bwd_margin": int(os.environ["NVTE_BWD_LAYERNORM_SM_MARGIN"]),
        "rmsnorm_bwd_executed": False,
        "torch": torch.__version__,
        "te": transformer_engine.__version__,
        "nccl": torch.cuda.nccl.version(),
        "cuda": torch.version.cuda,
        "plan_entry_bytes": entry_bytes,
    }
    if args.stock_nccl:
        cfg.update(
            comm_variant="stock-2.32.3", stock_sync=args.stock_sync, launch_event=STOCK_SYNC_EVENTS[args.stock_sync]
        )
    elif args.fake_comm:
        cfg.update(
            comm_variant="v6-fake" if fake_rank is None else "v6-mixed",
            fake_rank="all" if fake_rank is None else fake_rank,
            plan_specialized=os.getenv("NCCL_MULTIMEM_SPECIALIZE", "1") == "1",
        )
    configs = [None] * cfg["world"]
    dist.all_gather_object(configs, cfg)
    if any(other != cfg for other in configs):
        raise ValueError("Inconsistent schedule, libraries or margins across nodes")
    if args.fake_comm:
        cfg.update(rank_is_fake=is_fake, rs_pause_site="after-xor" if is_fake else "after-stg")
    if tuple(cfg["nccl"][:3]) != (2, 32, 3) or cfg["gemm_margin"] != ("1" if reserve_gemm_sm else None):
        raise RuntimeError(f"Unexpected NCCL or GEMM configuration: {cfg}")

    options = dist.ProcessGroupNCCL.Options()
    options.config.blocking = 1
    group = dist.new_group(backend="nccl", device_id=device, pg_options=options)
    if not isinstance(group, dist.ProcessGroup):
        raise RuntimeError("Expected every global rank in the NCCL group")
    cleanup.callback(dist.destroy_process_group, group)
    if group.rank() != rank or group.size() != cfg["world"]:
        raise RuntimeError("Expected NCCL rank numbering to match the global ranks")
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
        for step in _serial_calls(calls, compute):
            step()
    torch.cuda.synchronize()
    graphs = {}
    # Reset graphs before releasing the captured plan pointers, then unregister the pool.
    cleanup.callback(graphs.clear)
    edges = _init_ce(lib, comm, tasks["ag"], background) if granularities else None
    for mode, value in cases:
        # Give every graph its own events. Only the compute branch waits on them.
        steps = _serial_calls(calls, compute)
        if args.stock_nccl and mode in tasks:
            graph, keepalive = _capture_stock(
                calls=steps,
                stock_sync=args.stock_sync,
                lib=lib,
                comm=comm,
                group=group,
                task=tasks[mode],
                ctas=ctas[mode],
                compute=compute,
                background=background,
            )
        elif mode == "ce_ag":
            graph, keepalive = _capture_ce(
                calls=steps,
                lib=lib,
                comm=comm,
                task=tasks["ag"],
                compute=compute,
                background=background,
                edges=edges,
                granularity=value,
            )
        else:
            graph, keepalive = _capture(
                calls=steps,
                mode=mode,
                pause=value,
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
        # Keep the Plan descriptor or stock launch event and serial events through graph.reset().
        graphs[mode, value] = (graph, keepalive, steps)
        cleanup.callback(graph.reset)
        task = tasks.get("ag" if mode == "ce_ag" else mode)
        if task is not None:
            if args.fake_comm:
                check_plan(bytes(keepalive.tolist()), mode=mode, cycles=value, is_fake=is_fake)
            task.recv.fill_(-1)
        for output, _ in checks:
            output.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()
        for _ in range(args.warmup):
            graph.replay()
        torch.cuda.synchronize()
        for output, expected in checks:
            torch.testing.assert_close(output, expected, rtol=0.015, atol=0.02)
        if task is not None:
            check_collective(task, group)

    cfg.update(
        rank=rank, uuid=uuid, shape=shape, sm_mhz_before=_checked_clock(uuid, platform=args.platform, phase="before")
    )
    dist.barrier()
    torch.cuda.profiler.start()
    dist.barrier()
    for (mode, value), (graph, _, _) in graphs.items():
        for repeat in range(args.groups):
            # GPU barrier before each replay, outside the graph and the measured kernel interval.
            dist.all_reduce(token, group=group)
            with torch.cuda.nvtx.range(f"influence/{rank}/{mode}/{value}/{repeat}"):
                graph.replay()
                torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.profiler.stop()
    cfg["sm_mhz_after"] = _checked_clock(uuid, platform=args.platform, phase="after")
    for task in tasks.values():
        check_collective(task, group)
    for output, expected in checks:
        torch.testing.assert_close(output, expected, rtol=0.015, atol=0.02)
    (args.out / f"rank{rank}.json").write_text(json.dumps(cfg, indent=2) + "\n")
    dist.barrier()
    cleanup.close()
    _LOG.info("rank %d validated %d cases, %d measured replays each", rank, len(cases), args.groups)


def main() -> None:
    """Launch one worker per GPU from suite.sh."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("gb200", "h800"), default="gb200")
    for name in ("variant", "ag-pause", "rs-pause"):
        parser.add_argument(f"--{name}", required=True)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--ce-granularity-bytes")
    backend.add_argument("--fake-comm", action="store_true")
    backend.add_argument("--stock-nccl", action="store_true")
    parser.add_argument("--stock-sync", choices=STOCK_SYNC_EVENTS, help="Stock NCCL graph synchronization (fork-join)")
    parser.add_argument("--fake-rank", help="all (default) or one global rank for --fake-comm")
    for name in ("size-mib", "kernels", "groups", "warmup", "metric"):
        parser.add_argument(f"--{name}", type=int, required=True)
    for name in ("ag-cta", "rs-cta"):
        parser.add_argument(f"--{name}", type=int, choices=(1, 2, 4, 6, 8), default=1)
    parser.add_argument("--rs-pause-position", choices=("before-stg", "after-stg", "none"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.stock_nccl != (args.rs_pause_position == "none"):
        parser.error("--rs-pause-position none is required exclusively for --stock-nccl")
    if args.stock_nccl and (args.platform != "gb200" or args.ag_pause != "0" or args.rs_pause != "0"):
        parser.error("--stock-nccl requires GB200 and zero AG/RS pause")
    if args.stock_nccl:
        args.stock_sync = args.stock_sync or "fork-join"
    elif args.stock_sync is not None:
        parser.error("--stock-sync requires --stock-nccl")
    if args.fake_rank is None:
        args.fake_rank = "all"
    elif not args.fake_comm:
        parser.error("--fake-rank requires --fake-comm")
    logging.basicConfig(level=logging.INFO)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    with ExitStack() as cleanup:
        cleanup.callback(dist.destroy_process_group)
        _run(args, device, cleanup)


if __name__ == "__main__":
    main()
