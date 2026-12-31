# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One standard symmetric collective and a sequence of compute kernels per CUDA graph."""

from __future__ import annotations

import ctypes as ct
import json
import logging
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any

from sweep import HEAD_DIM, OLD, POINTWISE, Q_GROUPS, ROOT, Point, arguments, configuration, schedule


if TYPE_CHECKING:
    import torch

    Workload = tuple[list[Callable[[], object]], list[tuple[torch.Tensor, torch.Tensor]]]


def _sm_ids(values: list[int], point: Point) -> list[int]:
    # Each word comes from thread 0 after the opening barrier. On passive
    # rank 0 these describe rank 1's CTAs, never local communication SMs.
    active = values[: point.ctas]
    if (
        len(values) != 64
        or any(values[point.ctas :])
        or any(word >> 16 != point.warps or (word & 0xFFFF) == 0 for word in active)
    ):
        raise RuntimeError(f"Invalid ready slots for {point}: {values}")
    return [(word & 0xFFFF) - 1 for word in active]


def _expected(op: str, *, index: int, world: int, passive: bool) -> int:
    if passive and index == 0:
        return -1
    if op == "ag":
        return index + 1
    # Every LDMC reads all registered inputs, including rank 0.
    return world * (1 + index % 2) + world // 2


def _attn_gate(x: torch.Tensor, *, gate: torch.Tensor, out: torch.Tensor) -> None:
    import torch

    out.copy_((x * torch.sigmoid(gate.float())).to(x.dtype))


def _swiglu(x: torch.Tensor, *, out: torch.Tensor) -> None:
    import torch

    gate, up = x.chunk(2, dim=-1)
    torch.mul(torch.nn.functional.silu(gate), up, out=out)


def _swiglu_bwd(x: torch.Tensor, *, dy: torch.Tensor, out: torch.Tensor) -> None:
    import torch

    gate, up = x.chunk(2, dim=-1)
    # As in fused_bias_swiglu.swiglu_back, keep both uses inside the
    # expression so that Inductor need not materialize a separate sigmoid.
    d_gate = dy * torch.sigmoid(gate) * (1 + gate * (1 - torch.sigmoid(gate))) * up
    torch.cat((d_gate, dy * torch.nn.functional.silu(gate)), dim=-1, out=out)


def _pointwise_workload(name: str, cfg: dict[str, Any], device: torch.device | str) -> Workload:
    import torch

    # Mirror MCore's jit_fuser expressions. Compile once outside graph capture
    # and write into stable buffers shared across the solo and concurrent graphs.
    functions: dict[str, Callable[..., None]] = {
        "attn_gate": _attn_gate,
        "swiglu": _swiglu,
        "swiglu_bwd": _swiglu_bwd,
    }
    if name in functions:
        fused = torch.compile(
            functions[name],
            fullgraph=True,
            dynamic=False,
            options={
                "triton.cudagraphs": False,
                "triton.unique_kernel_names": True,
                # Fuse the two derivative branches into one write to dFC1.
                "force_pointwise_cat": name == "swiglu_bwd",
            },
        )

    m, n, _ = cfg["shape"]
    randn = partial(torch.randn, device=device, dtype=torch.bfloat16)
    calls: list[Callable[[], object]] = []
    checks = []
    for _ in range(cfg["kernels"]):
        y = torch.empty((m, n), device=device, dtype=torch.bfloat16)
        call: Callable[[], object]
        if name == "q_copy":
            # SelfAttention.get_query_key_value_tensors packs [Q, gate, K, V]
            # per group. Merging the groups and heads forces a strided copy.
            width = n // Q_GROUPS
            packed = randn(m, 1, Q_GROUPS, 2 * width + 2 * HEAD_DIM)
            query = packed[..., :width]
            call = partial(y.view_as(query).copy_, query)
            ref = query[:8].reshape(-1, n)
        elif name == "residual_add":
            x, residual = randn(m, n), randn(m, n)
            call = partial(torch.add, x, residual, out=y)
            ref = x[:8].float() + residual[:8].float()
        elif name == "attn_gate":
            x, gate = randn(m, n), randn(m, n)
            call = partial(fused, x, gate=gate, out=y)
            ref = x[:8].float() * gate[:8].float().sigmoid()
        else:
            x = randn(m, 2 * n if name == "swiglu" else n)
            gate, up = x[:8].float().chunk(2, dim=-1)
            silu = gate * gate.sigmoid()
            if name == "swiglu":
                call = partial(fused, x, out=y)
                ref = silu * up
            else:
                dy = randn(m, n // 2)
                call = partial(fused, x, dy=dy, out=y)
                grad = dy[:8].float()
                d_gate = torch.ops.aten.silu_backward(grad * up, gate)
                ref = torch.cat((d_gate, grad * silu), dim=-1)
        calls.append(call)
        checks.append((y[:8], ref.to(y.dtype)))
    return calls, checks


def _workload(cfg: dict[str, Any], device: torch.device | str) -> Workload:
    name = cfg["variant"].removesuffix("_recv_only")
    if name in POINTWISE:
        return _pointwise_workload(name, cfg, device)

    import torch
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm

    m, n, k = cfg["shape"]
    wgrad = name == "gemm_dw"
    input_shape = (k, m) if wgrad else (m, k or n)
    calls: list[Callable[[], object]] = []
    checks = []
    for _ in range(cfg["kernels"]):
        x = torch.randn(input_shape, dtype=torch.bfloat16, device=device)
        y = torch.empty((m, n), dtype=x.dtype, device=device)
        if k:
            # TE takes column-major operands. Pass (X, dY) for dW = dY.T @ X, (W, dY) for dX = dY @ W.
            rhs = torch.randn((k, n), dtype=x.dtype, device=device)
            layout = "NT" if wgrad else "NN"
            call = partial(general_gemm, rhs, x, layout=layout, grad=True, accumulate=False, out=y, out_dtype=x.dtype)
            rows = x[:, :8].T if wgrad else x[:8]
            ref = rows.float() @ rhs[:, :8].float()
        else:
            w = torch.zeros(n, dtype=x.dtype, device=device)
            call = partial(tex.rmsnorm_fwd, x, w, 1e-6, y, None, tex.DType.kBFloat16, cfg["rmsnorm_fwd_margin"], True)
            rows = x[:8].float()
            ref = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + 1e-6)
        calls.append(call)
        checks.append((y[:8, : ref.shape[1]], ref.to(y.dtype)))
    return calls, checks


def _clock(uuid: str) -> int:
    mhz = subprocess.check_output(
        ["nvidia-smi", "-i", f"GPU-{uuid}", "--query-gpu=clocks.current.sm", "--format=csv,noheader,nounits"],
        text=True,
    )
    if int(mhz) != 1800:
        raise RuntimeError(f"Expected 1800 MHz on {uuid}, got {mhz.strip()}")
    return int(mhz)


def _compute_steps(calls, compute, *, one_by_one: bool):
    # The default captures adjacent calls on the same compute stream. Only
    # the strict control materializes event record/wait nodes between them.
    if not one_by_one:
        return calls
    from ce_graph import _serial_calls

    return _serial_calls(calls, compute)


def _run(args, cfg, device, cleanup):
    import torch
    import torch.distributed as dist
    import transformer_engine
    import transformer_engine.pytorch  # noqa: F401

    sys.path[:0] = [str(OLD), str(ROOT / "examples/gb200/hbm-conflict")]
    from ce_multicast import _check_nccl, _loaded_nccl

    rank, world = dist.get_rank(), dist.get_world_size()
    props = torch.cuda.get_device_properties(device)
    if world != args.gpu or "GB200" not in props.name or props.multi_processor_count != 152:
        raise RuntimeError(f"Expected {args.gpu} 152-SM GB200s, got {world} GPUs, local {props}")
    uuid = str(props.uuid).removeprefix("GPU-")
    os.environ["CE_HBM_EXPECTED_NCCL_LIB"] = os.environ["NCCL_SWEEP_LIB"]
    lib = _loaded_nccl()
    if tuple(torch.cuda.nccl.version()[:3]) != (2, 32, 3) or hasattr(lib, "ncclMultimemPlanRecordFirst"):
        raise RuntimeError("Expected NCCL 2.32.3-sym-cta-warp")
    capture = lib.ncclSymkSweepCapture
    ptr, num = ct.c_void_p, ct.c_int
    capture.argtypes = [ptr, num, ptr, ptr, ct.c_size_t, num, num, num, num, ptr, ct.POINTER(ct.c_size_t), ptr, ptr]
    capture.restype = num
    cfg.update(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        nccl=torch.cuda.nccl.version(),
        te=transformer_engine.__version__,
        nccl_sha256=os.environ["SWEEP_NCCL_SHA256"],
        sync="after_open_all_ctas",
        local_world=int(os.environ["LOCAL_WORLD_SIZE"]),
    )

    def agree(value):
        gathered = [None] * world
        dist.all_gather_object(gathered, value)
        if any(other != value for other in gathered):
            raise RuntimeError(f"Inconsistent experiment configuration or signal offset on rank {rank}")

    agree(cfg)
    opts = dist.ProcessGroupNCCL.Options()
    opts.config.blocking = 1
    group = dist.new_group(backend="nccl", device_id=device, pg_options=opts)
    cleanup.callback(dist.destroy_process_group, group)
    backend = group._get_backend(device)
    comm = backend._comm_ptr()
    if not comm or group.rank() != rank or group.size() != world:
        raise RuntimeError("Expected the complete group in global rank order")
    pool = torch.cuda.MemPool(backend.mem_allocator)
    buffers = {}
    size = cfg["full_bytes"] // 2
    shard = size // world
    with torch.cuda.use_mem_pool(pool):
        slots = torch.empty(64, dtype=torch.int32, device=device)
        if args.op != "rs":
            full = torch.empty(size, dtype=torch.bfloat16, device=device)
            buffers["ag"] = (torch.full((shard,), rank + 1, dtype=full.dtype, device=device), full)
        if args.op != "ag":
            source = torch.empty(size, dtype=torch.bfloat16, device=device)
            for peer, chunk in enumerate(source.chunk(world)):
                chunk.fill_(1 + rank % 2 + peer % 2)
            buffers["rs"] = (source, torch.empty(shard, dtype=source.dtype, device=device))
    torch.cuda.synchronize()
    backend.register_mem_pool(pool, symm=True)
    cleanup.callback(backend.deregister_mem_pool, pool)
    compute, background = torch.cuda.Stream(), torch.cuda.Stream(priority=-1)
    torch.manual_seed(2026 + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(compute):
        calls, checks = _workload(cfg, device)
        for call in calls:
            call()
    torch.cuda.synchronize()
    graphs = {}
    cleanup.callback(graphs.clear)
    local_passive = cfg["recv_only"] and rank == 0

    def validate(op: str) -> None:
        exact = cfg["variant"].removesuffix("_recv_only") in ("q_copy", "residual_add")
        for actual, reference in checks:
            torch.testing.assert_close(actual, reference, rtol=0 if exact else 0.015, atol=0 if exact else 0.02)
        if op in buffers:
            recv = buffers[op][1]
            parts = enumerate(recv.chunk(world)) if op == "ag" else [(rank, recv)]
            for index, part in parts:
                expected = _expected(op, index=index, world=world, passive=cfg["recv_only"])
                if not part.eq(expected).all().item():
                    raise RuntimeError(f"Incorrect {op} shard {index} on rank {rank}")

    def replay(point: Point, repeat: int) -> list[int]:
        # Gloo only. In particular, never issue an NCCL all-reduce on a
        # communicator whose multicast barriers have excluded rank 0.
        slots.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        label = f"influence/{rank}/{point.op}/{point.key}/{repeat}"
        # Stream memory waits do not expose their producer to the CUDA
        # scheduler. Bound a stalled replay even if the driver blocks in sync.
        signal.alarm(args.replay_timeout)
        try:
            with torch.cuda.nvtx.range(label) if repeat >= 0 else nullcontext():
                graphs[point][0].replay()
                torch.cuda.synchronize()
        finally:
            signal.alarm(0)
        dist.barrier()  # all remote writes retired before inspection or reset
        return _sm_ids(slots.tolist(), point)

    for point in schedule(args):
        graph = torch.cuda.CUDAGraph()
        steps = _compute_steps(calls, compute, one_by_one=args.one_by_one)
        offset = ct.c_size_t()
        with torch.cuda.graph(graph, stream=compute):
            if point.op in buffers:
                send, recv = buffers[point.op]
                if not local_passive:
                    background.wait_stream(compute)
                status = capture(
                    comm,
                    point.op == "rs",
                    send.data_ptr(),
                    recv.data_ptr(),
                    shard,
                    point.ctas,
                    point.warps,
                    point.model,
                    cfg["recv_only"],
                    slots.data_ptr(),
                    ct.byref(offset),
                    background.cuda_stream,
                    compute.cuda_stream,
                )
                _check_nccl(lib, status, "ncclSymkSweepCapture")
            for step in steps:
                step()
            if point.op in buffers and not local_passive:
                compute.wait_stream(background)
        graphs[point] = graph, steps
        cleanup.callback(graph.reset)
        if point.op in buffers:
            agree(offset.value)
            cfg["signal_offset"] = offset.value
            buffers[point.op][1].fill_(-1)
        for sample, _ in checks:
            sample.fill_(float("nan"))
        for _ in range(args.warmup):
            replay(point, -1)
        validate(point.op)

    for _, output in buffers.values():
        output.fill_(-1)
    for sample, _ in checks:
        sample.fill_(float("nan"))
    torch.cuda.synchronize()
    cfg.update(rank=rank, uuid=uuid, sm_mhz_before=_clock(uuid), launches=[])
    dist.barrier()
    torch.cuda.profiler.start()
    dist.barrier()
    for point in graphs:
        for repeat in range(args.groups):
            ids = replay(point, repeat)
            cfg["launches"].append(
                dict(
                    op=point.op,
                    key=point.key,
                    repeat=repeat,
                    sm_ids=[] if local_passive else ids,
                    rank1_notifications=ids if local_passive else [],
                )
            )
    dist.barrier()
    torch.cuda.profiler.stop()
    cfg["sm_mhz_after"] = _clock(uuid)
    for op in buffers:
        validate(op)
    (args.out / f"rank{rank}.json").write_text(json.dumps(cfg, indent=2) + "\n")
    dist.barrier()
    cleanup.close()
    logging.getLogger(__name__).info("Rank %d validated %d graphs", rank, len(graphs))


def main() -> None:
    """Set TE margins before loading TE or creating a CUDA context."""
    args = arguments()
    if not args.out:
        raise ValueError("Use run_gb200.sh to set the result directory")
    cfg = configuration(args)
    os.environ.pop("NVTE_EXT_MARGIN_SM", None)
    if cfg["gemm_margin"]:
        os.environ["NVTE_EXT_MARGIN_SM"] = str(cfg["gemm_margin"])
    os.environ["NVTE_FWD_LAYERNORM_SM_MARGIN"] = str(cfg["rmsnorm_fwd_margin"])
    os.environ["NVTE_BWD_LAYERNORM_SM_MARGIN"] = str(cfg["rmsnorm_bwd_margin"])
    os.environ["NVTE_NORM_FWD_USE_CUDNN"] = "0"
    import torch
    import torch.distributed as dist

    logging.basicConfig(level=logging.INFO)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    with ExitStack() as cleanup:
        cleanup.callback(dist.destroy_process_group)
        _run(args, cfg, device, cleanup)


if __name__ == "__main__":
    main()
