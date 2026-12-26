# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure BF16 compute with single-rank SM pause sweeps or a synchronization-only rank."""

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

from rank0_workloads import CE_GRANULARITY_BYTES, NCCL_DIR, SHAPES, SM_COUNTS, gemm_margin, report_name


_LOG = logging.getLogger(__name__)
_V5_NELTS = slice(24, 32)


def _check_environment(variant: str, margin: int) -> None:
    expected = {
        "NVTE_EXT_MARGIN_SM": gemm_margin(variant),
        "NVTE_FWD_LAYERNORM_SM_MARGIN": str(margin),
        "NVTE_BWD_LAYERNORM_SM_MARGIN": str(margin),
        "NVTE_NORM_FWD_USE_CUDNN": "0",
    }
    for name, value in expected.items():
        if os.getenv(name) != value:
            raise RuntimeError(f"Expected {name}={value}, got {os.getenv(name)}")


def _workload(variant, count, device, *, rmsnorm_margin):
    import torch
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm

    m, n, k = SHAPES[variant]
    calls, checks = [], []
    for _ in range(count):
        x = torch.randn((m, k or n), dtype=torch.bfloat16, device=device)
        y = torch.empty((m, n), dtype=x.dtype, device=device)
        if k:
            w = torch.randn((k, n), dtype=x.dtype, device=device)
            call = partial(general_gemm, w, x, layout="NN", grad=True, out=y, out_dtype=x.dtype)
            ref = x[:8].float() @ w[:, :8].float()
            sample = y[:8, :8]
        else:
            # Zero-centered gamma makes w=0 an effective unit scale.
            w = torch.zeros(n, dtype=x.dtype, device=device)
            call = partial(tex.rmsnorm_fwd, x, w, 1e-6, y, None, tex.DType.kBFloat16, rmsnorm_margin, True)
            rows = x[:8].float()
            ref = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + 1e-6)
            sample = y[:8]
        calls.append(call)
        checks.append((sample, ref.to(y.dtype)))
    return calls, checks


def _schedule(
    ag_pauses: str | None,
    *,
    rank: int,
    rs_pauses: str | None = None,
    base_pause: int = 0,
    pause_rank: int = 0,
    sync_only: bool = False,
) -> list[tuple[str, int, int]]:
    # Keep requested points distinct even when several clamp to the same local pause.
    if not 0 <= base_pause <= 0xFFFFFFFF:
        raise ValueError("Expected a uint32 base pause")
    if ag_pauses is None and rs_pauses is None:
        raise ValueError("At least one collective must be selected")
    cases = [("solo", 0, 0), ("placeholder", 0, 0)]
    for mode, pauses in (("ag", ag_pauses), ("rs", rs_pauses)):
        if pauses is None:
            continue
        cycles = [int(p) for p in pauses.split(",")]
        if sync_only and (base_pause or cycles != [0]):
            raise ValueError("Sync-only requires zero pause on all ranks")
        if len(set(cycles)) != len(cycles) or not all(0 <= p <= 0xFFFFFFFF for p in cycles):
            raise ValueError(f"Expected unique uint32 {mode} pauses")
        if 0 not in cycles:
            cycles.insert(0, 0)
        cases.extend((mode, p, max(p, base_pause) if rank == pause_rank else base_pause) for p in cycles)
    if not sync_only:
        cases.append(("ce_ag", CE_GRANULARITY_BYTES, 0))
    return cases


def _nvtx_group(cfg: dict, mode: str, sweep: int) -> str:
    """Label a group of replays without changing the per-replay correlation keys."""
    if mode not in ("ag", "rs"):
        return f"{mode}-{sweep}-bytes" if mode == "ce_ag" else mode
    base = cfg["base_pause"]
    rank = cfg["pause_rank"]
    if cfg["sync_only"]:
        return f"rank{rank}-sync-only / base-pause-{base} / {mode}"
    return f"rank{rank}-pause-{max(sweep, base)} / base-pause-{base} / {mode} / requested-{sweep}"


def _clock(uuid: str, *, platform: str) -> int:
    value = subprocess.check_output(
        ["nvidia-smi", "-i", f"GPU-{uuid}", "--query-gpu=clocks.current.sm", "--format=csv,noheader,nounits"],
        text=True,
    )
    if int(value) <= 0 or (platform == "gb200" and int(value) != 1800):
        raise RuntimeError(f"Unexpected {platform} SM clock on GPU-{uuid}: {value.strip()}")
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


def _sync_plan(data: bytes, *, mode: str, shard_bytes: int, skip_payload: bool) -> bytes:
    """Keep the V5 task and its two LSA barriers, changing only the selected rank's work length."""
    _check_plan(data, expected=0, mode=mode)
    # V5 MultimemPlanEntry.task.work starts at byte 16. After redOpArg, nElts
    # counts bytes for STMC and BF16 elements for LDMC. Both loops accept zero.
    count = shard_bytes if mode == "ag" else shard_bytes // 2
    if count <= 0 or struct.unpack("<Q", data[_V5_NELTS])[0] != count:
        raise RuntimeError(f"Unexpected V5 {mode} work length, expected {count}")
    if not skip_payload:
        return data
    plan = bytearray(data)
    plan[_V5_NELTS] = bytes(8)
    return bytes(plan)


def _expected_output(mode: str, *, index: int, world: int, sync_rank: int | None) -> int:
    """Return the expected AG shard or RS destination, including untouched sentinel regions."""
    if index == sync_rank:
        return -1
    if mode == "ag":
        return index + 1
    # A peer's LDMC still includes every input, including the sync-only rank's.
    return world * (1 + index % 2) + world // 2


def _nccl(platform: str) -> ctypes.CDLL:
    # Never pass a ProcessGroupNCCL communicator to a second libnccl.
    sdk = Path(__file__).resolve().parents[4] / NCCL_DIR
    prefix = sdk / "build"
    if platform == "h800":
        prefix = Path(os.environ["NCCL_PREFIX"]).resolve(strict=True)
        if prefix.name != "build-sm_90":
            raise RuntimeError(f"Expected the H800 build-sm_90 SDK, got {prefix}")
        sdk = prefix
    expected = (prefix / "lib/libnccl.so.2").resolve(strict=True)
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
    widths = {mode: width for mode, width in (("ag", args.ag_cta), ("rs", args.rs_cta)) if width is not None}
    if not widths or any((getattr(args, f"{mode}_pause") is not None) != (mode in widths) for mode in ("ag", "rs")):
        raise ValueError("Each selected collective needs its own CTA count and pause list")
    margin = max(widths.values())
    _check_environment(args.variant, margin)

    import torch
    import torch.distributed as dist
    import transformer_engine
    import transformer_engine.pytorch

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02-comm-influence-on-kernels"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "gb200/hbm-conflict"))
    from ce_graph import _bind_ce, _capture_ce, _init_ce, _serial_calls

    sys.path.insert(0, str(Path(os.environ["MEGATRON_LM_DIR"]) / "megatron/core/distributed/fsdp/src/megatron_fsdp"))
    from multimem import MultimemGraphBatch, MultimemOptions, MultimemTask, bind_multimem_plan
    from sm_placeholder import SMPlaceholder

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    cleanup.callback(dist.destroy_process_group)
    rank, world = dist.get_rank(), dist.get_world_size()
    if not 0 <= args.pause_rank < world:
        raise ValueError(f"Expected --pause-rank in [0, {world - 1}]")
    props = torch.cuda.get_device_properties(device)
    if args.platform.upper() not in props.name or props.multi_processor_count != SM_COUNTS[args.platform]:
        raise RuntimeError(f"Unexpected GPU for {args.platform}: {props}")
    if args.platform == "h800" and ((props.major, props.minor) != (9, 0) or world not in (4, 8)):
        raise RuntimeError(f"Expected 4 or 8 SM90 GPUs, got {world} × {props}")
    uuid = str(props.uuid).removeprefix("GPU-")
    lib = _nccl(args.platform)
    if not args.sync_only:
        _bind_ce(lib)
    entry_bytes = bind_multimem_plan(lib, launch_first=True)
    schedule = _schedule(
        args.ag_pause,
        rank=rank,
        rs_pauses=args.rs_pause,
        base_pause=args.base_pause,
        pause_rank=args.pause_rank,
        sync_only=args.sync_only,
    )
    sync_rank = args.pause_rank if args.sync_only else None
    if not args.sync_only and args.size_mib < world:
        raise ValueError("CE AG requires at least 1 MiB per rank")
    experiment = "rank0-" + "-".join(widths) + "-" + args.variant
    cfg = dict(
        experiment=experiment,
        platform=args.platform,
        sm_count=props.multi_processor_count,
        clock_policy="observed" if args.platform == "h800" else "locked_1800",
        nccl_dir=os.environ["NCCL_PREFIX"] if args.platform == "h800" else NCCL_DIR,
        nccl_sha256=os.environ["RANK0_NCCL_SHA256"],
        rs_pause_position="after-stg",
        world=world,
        local_world=int(os.environ["LOCAL_WORLD_SIZE"]),
        variant=args.variant,
        shape=SHAPES[args.variant],
        full_bytes=args.size_mib << 20,
        base_pause=args.base_pause,
        pause_rank=args.pause_rank,
        sync_only=args.sync_only,
        replay_sync="gloo_barrier" if args.sync_only else "nccl_all_reduce",
        cases=[(mode, p) for mode, p, _ in schedule],
        groups=args.groups,
        kernels=args.kernels,
        warmup=args.warmup,
        ag_ctas=args.ag_cta,
        rs_ctas=args.rs_cta,
        metric_hz=args.metric,
        all_rank_metrics=args.all_rank_metrics,
        compute_sync="external_event",
        cuda_graph=True,
        launch_comm_first=True,
        gemm_margin=os.getenv("NVTE_EXT_MARGIN_SM"),
        gemm_sm_target=props.multi_processor_count - 1 if gemm_margin(args.variant) else None,
        rmsnorm_fwd_margin=margin,
        rmsnorm_bwd_margin=margin,
        rmsnorm_bwd_executed=False,
        torch=torch.__version__,
        te=transformer_engine.__version__,
        cuda=torch.version.cuda,
        nccl=torch.cuda.nccl.version(),
        plan_entry_bytes=entry_bytes,
    )
    if not args.sync_only:
        cfg.update(
            ce_granularity_bytes=CE_GRANULARITY_BYTES,
            ce_backend="direct",
            ce_mc_self_import=int(os.environ["NCCL_CE_MC_SELF_IMPORT"]),
        )
    cfg["nsys_report"] = report_name(cfg)
    configs = [None] * world
    dist.all_gather_object(configs, cfg)
    if any(c != cfg for c in configs) or tuple(cfg["nccl"][:3]) != (2, 32, 3):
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
        # The independent CE control also needs AG buffers in an RS-only SM sweep.
        if "ag" in widths or not args.sync_only:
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
    token = None if args.sync_only else torch.zeros(1, device=device)
    torch.manual_seed(2026 + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(compute):
        calls, checks = _workload(args.variant, args.kernels, device, rmsnorm_margin=margin)
        for call in calls:
            call()
    torch.cuda.synchronize()

    def validate(direction: str) -> None:
        for actual, expected in checks:
            torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.02)
        if direction in ("ag", "ce_ag"):
            for peer, chunk in enumerate(tasks["ag"].recv.chunk(world)):
                value = _expected_output("ag", index=peer, world=world, sync_rank=sync_rank)
                if not chunk.eq(value).all().item():
                    raise RuntimeError(f"Incorrect AG shard {peer}")
        elif direction == "rs":
            expected_sum = _expected_output("rs", index=rank, world=world, sync_rank=sync_rank)
            if not tasks["rs"].recv.eq(expected_sum).all().item():
                raise RuntimeError(f"Incorrect RS sum on rank {rank}")

    edges = None if args.sync_only else _init_ce(lib, comm, tasks["ag"], background, granularity=CE_GRANULARITY_BYTES)
    plan_nelts = {}

    def capture(mode, local, steps):
        if mode == "ce_ag":
            return _capture_ce(
                calls=steps,
                lib=lib,
                comm=comm,
                task=tasks["ag"],
                compute=compute,
                background=background,
                edges=edges,
                granularity=CE_GRANULARITY_BYTES,
            )
        graph = torch.cuda.CUDAGraph()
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
            for step in steps:
                step()
            if mode == "placeholder":
                placeholder.stop()
            elif mode in tasks:
                batch.wait(1, compute)
        if mode in tasks:
            data = bytes(host.tolist())
            if args.sync_only:
                data = _sync_plan(
                    data, mode=mode, shard_bytes=cfg["full_bytes"] // world, skip_payload=rank == sync_rank
                )
                if rank == sync_rank:
                    host[_V5_NELTS].zero_()
            encoded[mode].append(_check_plan(data, expected=local, mode=mode))
            plan.copy_(host)
            if args.sync_only:
                actual = bytes(plan.tolist())
                if actual != data:
                    raise RuntimeError(f"Incorrect device Plan for {mode} on rank {rank}")
                plan_nelts[mode] = struct.unpack("<Q", actual[_V5_NELTS])[0]
        return graph, plan

    graphs, encoded = {}, {mode: [] for mode in widths}
    cleanup.callback(graphs.clear)
    for mode, sweep, local in schedule:
        steps = _serial_calls(calls, compute)
        graph, plan = capture(mode, local, steps)
        graphs[mode, sweep] = graph, plan, steps
        cleanup.callback(graph.reset)
        task = tasks.get("ag" if mode == "ce_ag" else mode)
        if task is not None:
            task.recv.fill_(-1)
        for actual, _ in checks:
            actual.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()
        for _ in range(args.warmup):
            graph.replay()
        torch.cuda.synchronize()
        validate(mode)

    if args.sync_only:
        # Require the measured replays to populate every real shard again.
        for task in tasks.values():
            task.recv.fill_(-1)
        torch.cuda.synchronize()
    before = _clock(uuid, platform=args.platform)
    dist.barrier()
    torch.cuda.profiler.start()
    dist.barrier()
    for (mode, sweep), (graph, _, _) in graphs.items():
        point = f"sync-only-r{sync_rank}" if args.sync_only and mode in tasks else str(sweep)
        with torch.cuda.nvtx.range(_nvtx_group(cfg, mode, sweep)):
            for repeat in range(args.groups):
                if args.sync_only:
                    dist.barrier()
                else:
                    dist.all_reduce(token, group=group)
                with torch.cuda.nvtx.range(f"rank0_comm/{rank}/{args.variant}/{mode}/{point}/{repeat}"):
                    graph.replay()
                    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.profiler.stop()
    after = _clock(uuid, platform=args.platform)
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
    if args.sync_only:
        evidence["plan_nelts"] = plan_nelts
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
    parser.add_argument("--platform", choices=SM_COUNTS, required=True)
    parser.add_argument("--variant", choices=SHAPES, required=True)
    parser.add_argument("--all-rank-metrics", action="store_true")
    parser.add_argument("--base-pause", type=int, default=0)
    parser.add_argument("--pause-rank", type=int, default=0, help="Global rank for the AG/RS pause sweep")
    parser.add_argument("--sync-only", action="store_true", help="Only synchronize on the selected rank in SM AG/RS")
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
