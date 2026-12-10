# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run selected symmetric NCCL collectives and a BF16 workload in lockstep."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import math
import os
import socket
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
from torch.cuda import nvtx


_GB200_EXAMPLES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_GB200_EXAMPLES / directory) for directory in ("hbm-conflict", "benchmark", "nvls-collective")]

from ce_multicast import _check_nccl, _loaded_nccl  # noqa: E402
from green_context import create_green_streams  # noqa: E402
from mbench.gate import LaunchGate  # noqa: E402
from nvls_collective_benchmark import (  # noqa: E402
    COPY_ENGINE_NVLS_SYNC,
    _calibrate_sleep_cycles_per_ms,
    launch_ctas,
    nccl_debug_path,
    parse_tuning_line,
)


logger = logging.getLogger(__name__)
TMA_AG_KERNEL = "AllGather_TmaSTMC"
RS_KERNEL = "ReduceScatter_LDMC"
RS_TMA_NCCL_VERSION = "2.32.3-rs-tma-store"
AG_PAUSE_NCCL_VERSION = "2.32.3-cta-pause"
MULTIMEM_PAUSE_NCCL_VERSION = "2.32.3-multimem-ag-rs"
AG_PAUSE_ENV = "NCCL_SYM_AG_STMC_PAUSE_CYCLES"
RS_PAUSE_ENV = "NCCL_SYM_RS_LDMC_PAUSE_CYCLES"
DEFAULT_ROUNDS = 10
DEFAULT_COMPUTE_COUNT = 20
RMSNORM_SHAPE = (4096, 7168)
RMSNORM_EPS = 1e-6
WARMUP_ROUNDS = 3
_NCCL_BFLOAT16 = 9
_NCCL_FLOAT32 = 7
_NCCL_SUM = 0
_Operation = tuple[str, torch.cuda.Stream, tuple[Callable[[], None], ...]]


class _NcclCollConfig(ctypes.Structure):
    # The append-only ncclCollConfig_v23200 layout in NCCL's public header.
    _fields_ = [
        ("size", ctypes.c_size_t),
        ("magic", ctypes.c_uint),
        ("version", ctypes.c_uint),
        ("ext", ctypes.c_void_p),
        ("min_ctas", ctypes.c_int),
        ("max_ctas", ctypes.c_int),
        ("nvls_ctas", ctypes.c_int),
        ("cga_cluster_size", ctypes.c_int),
        ("alg_selection", ctypes.c_char_p),
        ("force_alg_selection", ctypes.c_int),
        ("cta_policy", ctypes.c_int),
        ("user_profiler_tag", ctypes.c_uint64),
        ("launch_completion_event", ctypes.c_void_p),
    ]

    def __init__(self, *, launch_completion_event: int) -> None:
        # Initialize tuning fields to NCCL_COLLCONFIG_INITIALIZER defaults.
        undefined = -(2**31)
        super().__init__(
            size=ctypes.sizeof(type(self)),
            magic=0xCAFEBEEF,
            version=23200,
            min_ctas=undefined,
            max_ctas=undefined,
            nvls_ctas=undefined,
            cga_cluster_size=undefined,
            force_alg_selection=1,
            cta_policy=undefined,
            launch_completion_event=launch_completion_event,
        )


class _SymmetricCollective:
    def __init__(
        self,
        nccl: ctypes.CDLL,
        device: torch.device,
        *,
        name: str,
        size_bytes: int,
        priority: int,
        cleanup: ExitStack,
        stream: torch.cuda.Stream | None = None,
        cta_count: int | None = None,
        relaxed_coscheduling: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        options = dist.ProcessGroupNCCL.Options(is_high_priority_stream=True)
        options.config.blocking = 1
        if cta_count is not None:
            options.config.min_ctas = cta_count
            options.config.max_ctas = cta_count
        if relaxed_coscheduling:
            # Fine-grained legacy partitions can lack NCCL's default four-SM clusters.
            options.config.cga_cluster_size = 0
        group = dist.new_group(backend="nccl", device_id=device, pg_options=options)
        cleanup.callback(dist.destroy_process_group, group)
        backend = group._get_backend(device)
        self._comm = backend._comm_ptr()
        if not self._comm:
            raise RuntimeError(f"PyTorch did not initialize the {name} communicator")
        self._nccl = nccl
        self._name = name
        self.stream = stream if stream is not None else torch.cuda.Stream(device=device, priority=priority)

        self._rank = dist.get_rank()
        self._world = dist.get_world_size()
        self._nccl_dtype = _NCCL_FLOAT32 if dtype == torch.float32 else _NCCL_BFLOAT16
        elements = size_bytes // (4 if dtype == torch.float32 else 2)
        self._shard = elements // self._world
        pool = torch.cuda.MemPool(backend.mem_allocator)
        with torch.cuda.use_mem_pool(pool):
            if name == "ag":
                self._input = torch.full((self._shard,), self._rank + 1, dtype=torch.bfloat16, device=device)
                self.output = torch.empty(elements, dtype=torch.bfloat16, device=device)
            else:
                self._input = torch.empty(elements, dtype=dtype, device=device)
                for peer, shard in enumerate(self._input.split(self._shard)):
                    shard.fill_(1 + self._rank % 2 + peer % 2)
                self.output = torch.empty(self._shard, dtype=dtype, device=device)
        torch.cuda.synchronize(device)
        backend.register_mem_pool(pool, symm=True)
        cleanup.callback(backend.deregister_mem_pool, pool)

    def launch(self, *, launch_completion: torch.cuda.Event | None = None) -> None:
        """Enqueue the native collective on this communicator's high-priority stream."""
        args = (self._input.data_ptr(), self.output.data_ptr(), self._shard, self._nccl_dtype)
        if launch_completion is not None:
            if self._name != "ag":
                raise ValueError("The launch event is only wired for AllGather")
            if not launch_completion.cuda_event:
                raise ValueError("Record the launch-completion event once to initialize it")
            all_gather = self._nccl.ncclAllGatherConfig
            if all_gather.argtypes is None:
                all_gather.argtypes = [*self._nccl.ncclAllGather.argtypes, ctypes.POINTER(_NcclCollConfig)]
            config = _NcclCollConfig(launch_completion_event=launch_completion.cuda_event)
            result = all_gather(*args, self._comm, self.stream.cuda_stream, ctypes.byref(config))
            _check_nccl(self._nccl, result, "ncclAllGatherConfig")
        elif self._name == "ag":
            result = self._nccl.ncclAllGather(*args, self._comm, self.stream.cuda_stream)
            _check_nccl(self._nccl, result, "ncclAllGather")
        else:
            result = self._nccl.ncclReduceScatter(*args, _NCCL_SUM, self._comm, self.stream.cuda_stream)
            _check_nccl(self._nccl, result, "ncclReduceScatter")

    def validate(self) -> None:
        """Validate the full receiving buffer outside the timed region."""
        if self._name == "ag":
            expected = range(1, self._world + 1)
        else:
            expected = (self._world * (1 + self._rank % 2) + self._world // 2,)
        for shard, value in zip(self.output.split(self._shard), expected, strict=True):
            if not shard.eq(value).all().item():
                raise RuntimeError(f"rank {self._rank}: {self._name} result does not match {value}")


class _RoundTiming:
    def __init__(self, operations: list[_Operation], *, capture: bool) -> None:
        # Captured timing events must record timestamps on each replay.
        options = {"enable_timing": True, "external": True} if capture else {"enable_timing": True}
        self.origin = torch.cuda.Event(**options)
        self.done = torch.cuda.Event(**options)
        self.intervals = {
            name: (torch.cuda.Event(**options), torch.cuda.Event(**options)) for name, _, _ in operations
        }

    def read(self) -> dict[str, float]:
        """Return stream and origin-to-completion durations for a finished round."""
        return {
            **{f"{name}_ms": begin.elapsed_time(end) for name, (begin, end) in self.intervals.items()},
            **{f"{name}_completion_ms": self.origin.elapsed_time(end) for name, (_, end) in self.intervals.items()},
            "makespan_ms": self.origin.elapsed_time(self.done),
        }


_CapturedRound = tuple[torch.cuda.CUDAGraph, _RoundTiming]


def _enqueue_round(
    operations: list[_Operation],
    control: torch.cuda.Stream,
    timing: _RoundTiming,
    *,
    compute_name: str,
    capture: bool,
    round_index: int | None,
    ce_shard_bytes: int | None = None,
    delay_cycles: dict[str, int] | None = None,
) -> None:
    timing.origin.record(control)
    # In a capture the fork and join need internal dependency events.
    ready = control.record_event() if capture else timing.origin
    rank = dist.get_rank()
    for name, stream, launches in operations:
        begin, end = timing.intervals[name]
        with torch.cuda.stream(stream):
            stream.wait_event(ready)
            if delay_cycles and (cycles := delay_cycles.get(name, 0)) > 0:
                torch.cuda._sleep(cycles)
            begin.record(stream)
            for index, launch in enumerate(launches):
                operation = f"{name}/{index}" if name == compute_name else name
                if name == "ag" and ce_shard_bytes is not None:
                    operation = f"ag-ce/{ce_shard_bytes}"
                label = f"nvls-{compute_name}/{rank}/{round_index}/{operation}"
                with nvtx.range(label) if round_index is not None else nullcontext():
                    launch()
            end.record(stream)

    # Record all launches before joining any stream to the capture origin.
    for name, stream, _ in operations:
        if capture:
            control.wait_stream(stream)
        else:
            control.wait_event(timing.intervals[name][1])
    timing.done.record(control)


def _capture_round(
    operations: list[_Operation],
    control: torch.cuda.Stream,
    *,
    compute_name: str,
    cleanup: ExitStack,
    delay_cycles: dict[str, int] | None = None,
) -> _CapturedRound:
    graph = torch.cuda.CUDAGraph()
    timing = _RoundTiming(operations, capture=True)

    def reset_graph(_operations: list[_Operation], _timing: _RoundTiming) -> None:
        try:
            control.synchronize()
        finally:
            graph.reset()

    # Keep tensors and timing events alive until the graph has been destroyed.
    cleanup.callback(reset_graph, operations, timing)
    with torch.cuda.graph(graph, stream=control):
        _enqueue_round(
            operations,
            control,
            timing,
            compute_name=compute_name,
            capture=True,
            round_index=None,
            delay_cycles=delay_cycles,
        )
    return graph, timing


def _run_round(
    operations: list[_Operation],
    control: torch.cuda.Stream,
    gate: LaunchGate,
    *,
    compute_name: str,
    round_index: int | None,
    captured: _CapturedRound | None = None,
    ce_shard_bytes: int | None = None,
    delay_cycles: dict[str, int] | None = None,
) -> dict[str, float]:
    timing = _RoundTiming(operations, capture=False) if captured is None else captured[1]

    gate.arm(control)
    try:
        # Queue communication before compute. The same event releases all streams,
        # with NCCL on the higher-priority streams.
        if captured is None:
            _enqueue_round(
                operations,
                control,
                timing,
                compute_name=compute_name,
                capture=False,
                round_index=round_index,
                ce_shard_bytes=ce_shard_bytes,
                delay_cycles=delay_cycles,
            )
        else:
            graph, _ = captured
            compute_count = next((len(launches) for name, _, launches in operations if name == compute_name), 0)
            label = f"nvls-{compute_name}-graph/{dist.get_rank()}/{round_index}/{compute_count}"
            if ce_shard_bytes is not None:
                label += f"/ce/{ce_shard_bytes}"
            with torch.cuda.stream(control), nvtx.range(label) if round_index is not None else nullcontext():
                graph.replay()
        # Each rank queues the complete round before any GPU begins executing it.
        dist.barrier()
    finally:
        gate.release()

    if captured is None:
        timing.done.synchronize()
    else:
        control.synchronize()
    if gate.watchdog_fired():
        raise RuntimeError("CUDA launch gate timed out before the whole round was queued")
    # A local join is insufficient if another rank's compute is still running.
    dist.barrier()
    return timing.read()


def _require_graph_driver() -> None:
    driver = ctypes.CDLL("libcuda.so.1")
    version = ctypes.c_int()
    status = driver.cuDriverGetVersion(ctypes.byref(version))
    if status != 0 or version.value < 12090:
        raise RuntimeError(
            f"--cuda-graph needs CUDA driver API 12.9 or newer for concurrent NCCL graph launches "
            f"(cuDriverGetVersion status {status}, version code {version.value})"
        )


def _check_nccl_env(ce_shard_bytes: int | None, *, ag_kernel: str) -> None:
    sym_kernel = f"reducescatter:{RS_KERNEL}"
    if ce_shard_bytes is None:
        sym_kernel = f"allgather:{ag_kernel};{sym_kernel}"
    expected = {
        "NCCL_SYM_KERNEL": sym_kernel,
        "NCCL_LAUNCH_ORDER_IMPLICIT": "1",
    }
    if ag_kernel == TMA_AG_KERNEL:
        expected["NCCL_SYM_TMA_ENABLE"] = "1"
    if ce_shard_bytes is not None:
        expected.update(
            NCCL_NVLS_ENABLE="1", NCCL_WIN_ENABLE="1", NCCL_SYM_CE_THRESHOLD="0", NCCL_CE_INTRA_GPU_MEMCPY_ENABLE="1"
        )
    for key, value in expected.items():
        if os.environ.get(key) != value:
            raise RuntimeError(f"Set {key}={value!r} via the launcher")
    if ce_shard_bytes is not None:
        threshold_name = "NCCL_CE_COLL_AG_MULTICAST_THRESHOLD"
        threshold = os.environ.get(threshold_name, "")
        if not threshold.isdecimal() or int(threshold) < ce_shard_bytes:
            raise RuntimeError(
                f"--copy-engine needs {threshold_name} to be at least the shard size ({ce_shard_bytes})"
            )


def _uses_rs_tma_store(path: Path | None) -> bool:
    if path is None or not path.is_file():
        return False
    # The patched build and stock NCCL share a version code and a kernel name.
    banner = f"NCCL version {RS_TMA_NCCL_VERSION}+cuda"
    with path.open(encoding="utf-8", errors="replace") as log:
        return any(banner in line for line in log)


def _validate_pause_settings(path: Path, *, ag_cycles: int | None, rs_cycles: int | None) -> None:
    log = path.read_text(encoding="utf-8", errors="replace")
    versions = (MULTIMEM_PAUSE_NCCL_VERSION,)
    if rs_cycles is None:
        versions += (AG_PAUSE_NCCL_VERSION,)
    if not any(f"NCCL version {version}+cuda" in log for version in versions):
        raise RuntimeError(f"Expected NCCL {' or '.join(versions)} in {path}")
    for env, cycles in ((AG_PAUSE_ENV, ag_cycles), (RS_PAUSE_ENV, rs_cycles)):
        if cycles is not None and f"{env} set by environment to {cycles}." not in log:
            raise RuntimeError(f"Expected {env}={cycles} in {path}")


def _validate_nccl_routing(
    path: Path,
    *,
    expected: dict[str, str],
    shard_bytes: int,
    start_offset: int = 0,
    expected_ctas: dict[str, int] | None = None,
) -> None:
    seen: dict[str, set[tuple[str, int]]] = {func: set() for func in expected}
    tma_ag = expected.get("AllGather") == f"Symmetric/{TMA_AG_KERNEL}"
    with path.open("rb") as log:
        log.seek(start_offset)
        for raw_line in log:
            line = raw_line.decode("utf-8", errors="replace")
            if tma_ag and "kernel will not exercise TMA paths" in line:
                raise RuntimeError(f"NCCL reported that AllGather cannot use TMA in {path}")
            launch = parse_tuning_line(line)
            if launch is not None and launch[0] in seen:
                func, implementation, size = launch
                seen[func].add((implementation, size))
                if expected_ctas and func in expected_ctas:
                    actual_ctas = launch_ctas(line)
                    if actual_ctas != expected_ctas[func]:
                        raise RuntimeError(
                            f"Expected {expected_ctas[func]} CTAs for {func} in {path}, got {actual_ctas}"
                        )
    for func, implementation in expected.items():
        launches = {(implementation, shard_bytes)}
        if seen[func] != launches:
            raise RuntimeError(f"Expected {launches} for {func} in {path}, found {seen[func]}")


def _collective_bandwidth(
    timings_by_rank: list[list[dict[str, float]]], size_bytes: int, *, collectives: tuple[str, ...]
) -> dict[str, object]:
    """Aggregate completion latency and effective payload rate across all ranks."""
    rounds = []
    for index, rank_timings in enumerate(zip(*timings_by_rank, strict=True)):
        result: dict[str, int | float] = {"round": index}
        for op in collectives:
            key = f"{op}_completion_ms"
            result[key] = max(timing[key] for timing in rank_timings)
            result[f"{op}_algbw_gbps"] = size_bytes / (result[key] * 1e6)
        rounds.append(result)

    summary: dict[str, object] = {
        "world_size": len(timings_by_rank),
        "payload_bytes_per_collective": size_bytes,
        "bandwidth_unit": "GB/s",
        "time_basis": "Maximum rank-local CUDA event duration from round origin to collective completion",
        "rounds": rounds,
    }
    for op in collectives:
        key = f"{op}_algbw_gbps"
        rates = [row[key] for row in rounds]
        summary[key] = {"median": median(rates), "min": min(rates), "max": max(rates)}
    return summary


def _div_up(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _scheduled_ctas(shard_bytes: int, channels: int) -> int:
    # NCCL 2.32.3 partitions one symmetric work into 1024-byte cells.
    cells = _div_up(shard_bytes, 1024)
    return _div_up(cells, _div_up(cells, channels))


def _stmc_a2a_time_us(shard_bytes: int, *, world_size: int, ctas: int) -> float:
    # NCCL v2.32.3-1 lsa_a2a.cc uses the same STMC parameters for SM100 and SM103.
    active_ctas = _scheduled_ctas(shard_bytes, ctas)
    injection_us = shard_bytes / (active_ctas * 50.83e3)
    peak_us = world_size * shard_bytes / 715.1451e3
    return ctypes.c_float(8.3313 + (world_size - 1) * 0.0561 + max(injection_us, peak_us)).value


def _multimem_base_time_us(
    operation: str, *, shard_bytes: int, world_size: int, ctas: int, compute_capability: tuple[int, int]
) -> float:
    # NCCL v2.32.3-1 lsa_base.cc models both STMC and LDMC here.
    if compute_capability < (10, 0):
        base_us, sm_bw, peak_bw = 7.8, 44.0, 320.0
    else:
        base_us, sm_bw = 13.0, 55.0
        peak_bw = 650.0 if operation == "rs" else 600.0
    # This model's bandwidth constants are in GiB/s.
    scaled_ctas = ctas * (0.55 * world_size)
    bandwidth = peak_bw - sm_bw * math.log1p(math.expm1(peak_bw / sm_bw) * math.exp(-scaled_ctas))
    bus_bytes = (world_size - 1) * shard_bytes
    transfer_us = bus_bytes / (bandwidth * (1 << 30) / 1e6) - 1.0
    return base_us + (transfer_us if transfer_us >= 100.0 else math.log1p(math.exp(transfer_us)))


def _default_green_ctas(
    operation: str,
    *,
    world_size: int,
    shard_bytes: int,
    min_compute_capability: tuple[int, int],
    compute_capability: tuple[int, int],
) -> int:
    # Stock NCCL v2.32.3-1 lsa.cc with the launcher's default CTA settings:
    # consider one CTA and even counts, then pick the first within 2.5% of the upper-bound estimate.
    cta_budget = 16 if min_compute_capability < (10, 0) else 32
    cap = _div_up(cta_budget, world_size)
    candidates = (1, *range(2, cap + 1, 2))
    if operation == "ag" and world_size >= 2 and min_compute_capability in ((10, 0), (10, 3)):
        times = [_stmc_a2a_time_us(shard_bytes, world_size=world_size, ctas=ctas) for ctas in candidates]
    else:
        times = [
            _multimem_base_time_us(
                operation,
                shard_bytes=shard_bytes,
                world_size=world_size,
                ctas=ctas,
                compute_capability=compute_capability,
            )
            for ctas in candidates
        ]
    threshold = 1.025 * ctypes.c_float(times[-1]).value
    selected = next(ctas for ctas, time_us in zip(candidates, times, strict=True) if time_us <= threshold)
    return _scheduled_ctas(shard_bytes, selected)


def _green_requests(args: argparse.Namespace) -> dict[str, int | None]:
    requests = (("ag", args.ag, args.green_ag), ("rs", args.rs, args.green_rs))
    # Compute can use the same SM budget with the communication streams idle.
    return {name: sms for name, enabled, sms in requests if (enabled or args.compute) and sms != 0}


def _gemm_workload(
    shape: tuple[int, int, int], device: torch.device, generator: torch.Generator, *, layout: str = "nn"
) -> tuple[Callable[[], None], torch.Tensor, Callable[[], torch.Tensor]]:
    m, n, k = shape
    a = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=generator)
    b = torch.randn((n, k) if layout == "nt" else (k, n), dtype=torch.bfloat16, device=device, generator=generator)
    if layout == "nt":
        b = b.t()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    def launch() -> None:
        torch.mm(a, b, out=out)

    def reference() -> torch.Tensor:
        return (a[-4:].float() @ b[:, -4:].float()).to(out.dtype)

    return launch, out[-4:, -4:], reference


def _rmsnorm_workload(
    device: torch.device, generator: torch.Generator
) -> tuple[Callable[[], None], torch.Tensor, Callable[[], torch.Tensor]]:
    try:
        import transformer_engine.pytorch  # noqa: F401 - initialize Transformer Engine
        import transformer_engine_torch as tex
    except ImportError as exc:
        raise RuntimeError("The RMSNorm benchmark requires CUDA Transformer Engine") from exc

    inputs = torch.randn(RMSNORM_SHAPE, dtype=torch.bfloat16, device=device, generator=generator)
    weight = torch.randn(RMSNORM_SHAPE[1], dtype=torch.bfloat16, device=device, generator=generator)
    out = torch.empty_like(inputs)

    def launch() -> None:
        tex.rmsnorm_fwd(inputs, weight, RMSNORM_EPS, out, None, tex.DType.kBFloat16, 0, False)

    def reference() -> torch.Tensor:
        rows = inputs[-4:].float()
        inverse_rms = torch.rsqrt(rows.square().mean(dim=-1, keepdim=True) + RMSNORM_EPS)
        return (rows[:, -4:] * inverse_rms * weight[-4:].float()).to(out.dtype)

    return launch, out[-4:, -4:], reference


def _run(
    args: argparse.Namespace, device: torch.device, *, min_compute_capability: tuple[int, int], cleanup: ExitStack
) -> None:
    rank = dist.get_rank()
    size_bytes = args.size_mib * (1 << 20)
    world = dist.get_world_size()
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    props = torch.cuda.get_device_properties(device)
    compute_capability = (props.major, props.minor)
    collectives = tuple(name for name, enabled in (("ag", args.ag), ("rs", args.rs)) if enabled)
    if collectives and size_bytes % (world * 2) != 0:
        raise ValueError("Use a communication size divisible into equal BF16 shards across all ranks")
    compute_name = args.compute_name
    nvtx_prefix = f"nvls-{compute_name}"
    enabled_ops = (*collectives, compute_name) if args.compute else collectives
    green_requests = _green_requests(args)
    requested_delays = (("ag", args.delay_ag), ("rs", args.delay_rs), (compute_name, args.delay_compute))
    delays_us = {name: us for name, us in requested_delays if name in enabled_ops and us > 0}
    ce_shard_bytes = size_bytes // world if args.copy_engine else None
    ag_kernel = TMA_AG_KERNEL if args.tma_ag else "AllGather_STMC"
    compute_count = args.compute_count if args.compute else 0
    mode = compute_name if args.compute else f"no-{compute_name}"
    if len(collectives) == 2:
        workload = mode
    elif collectives:
        workload = f"{collectives[0]}-{mode}"
    else:
        workload = f"{compute_name}-only"
    execution = "graph" if args.cuda_graph else "eager"
    ag_transport = None
    transport_tag = ""
    if args.copy_engine:
        ag_transport = "ce-multicast"
        transport_tag = "ce-multicast-"
    elif args.tma_ag:
        ag_transport = "tma-stmc"
        transport_tag = "tma-ag-"
    elif args.ag:
        ag_transport = "stmc"
    if args.tma_rs:
        transport_tag += "tma-rs-"
    payload_tag = f"-{args.size_mib}MiB" if collectives else ""
    delay_tag = "".join(f"-{name}-delay{us}us" for name, us in delays_us.items())
    green_tag = ""
    cta_tag = f"-comm{args.comm_ctas}cta" if args.comm_ctas is not None else ""
    for name, sms in green_requests.items():
        if sms is None:
            green_tag += f"-green-{name}-auto"
        elif sms < 0:
            green_tag += f"-green-{name}{-sms}cta"
        else:
            green_tag += f"-green-{name}{sms}sm"
    shape = args.gemm_shape if compute_name == "gemm" else RMSNORM_SHAPE
    shape_tag = "x".join(map(str, shape))
    case_name = args.case_name or (
        f"{workload}-{execution}-{transport_tag}gpus{world}-node{rank // local_world}"
        f"{payload_tag}{delay_tag}{cta_tag}{green_tag}-"
        f"{compute_name}{shape_tag}-count{compute_count}-rounds{args.rounds}-{args.frequency_hz / 1000:g}kHz"
    )
    library = None
    nccl_version = None
    nccl_log = None
    rs_tma_store = False
    pause_requested = args.ag_pause_cycles is not None or args.rs_pause_cycles is not None
    communicators: dict[str, _SymmetricCollective] = {}
    low_priority, high_priority = torch.cuda.Stream.priority_range()
    green_streams, green_sms, green_partition_sms, green_auto_ctas = {}, {}, {}, {}
    green_fixed_ctas = {name: -sms for name, sms in green_requests.items() if sms is not None and sms < 0}
    fixed_comm_ctas = {name: green_fixed_ctas[name] for name in collectives if name in green_fixed_ctas}
    if args.comm_ctas is not None:
        fixed_comm_ctas = dict.fromkeys(collectives, args.comm_ctas)
    green_label = None
    relaxed_coscheduling = False
    if green_requests:
        green_auto_ctas = {
            name: _default_green_ctas(
                name,
                world_size=world,
                shard_bytes=size_bytes // world,
                min_compute_capability=min_compute_capability,
                compute_capability=compute_capability,
            )
            for name, sms in green_requests.items()
            if sms is None
        }
        green_streams, green_partition_sms, relaxed_coscheduling = create_green_streams(
            device,
            library=args.green_lib,
            reserved_sms=green_requests,
            auto_ctas=green_auto_ctas,
            priorities={name: low_priority if name == compute_name else high_priority for name in enabled_ops},
            cleanup=cleanup,
        )
        green_sms = {name: green_partition_sms[name] for name in green_requests}
        green_label = f"{nvtx_prefix}-green/{green_sms.get('ag', 0)}/{green_sms.get('rs', 0)}"
    if collectives:
        _check_nccl_env(ce_shard_bytes, ag_kernel=ag_kernel)
        if args.cuda_graph:
            _require_graph_driver()

        log_template = os.environ.get("NCCL_DEBUG_FILE")
        if log_template:
            nccl_log = nccl_debug_path(log_template, hostname=socket.gethostname(), pid=os.getpid())
        elif args.tma_ag or args.tma_rs or pause_requested or fixed_comm_ctas:
            raise RuntimeError(
                "Run the launcher to configure NCCL_DEBUG_FILE for TMA, pause, or fixed-CTA measurements"
            )
        nccl = _loaded_nccl()
        library = Path(nccl._name).resolve()
        if args.nccl_lib is not None and library != args.nccl_lib.resolve():
            raise RuntimeError(f"PyTorch loaded {library} instead of {args.nccl_lib}")
        version = ctypes.c_int()
        _check_nccl(nccl, nccl.ncclGetVersion(ctypes.byref(version)), "ncclGetVersion")
        nccl_version = version.value
        if nccl_version < 23203:
            raise RuntimeError(f"NCCL 2.32.3 or newer is required, got version code {nccl_version}")
        if args.rs:
            ag_signature = nccl.ncclAllGather.argtypes
            nccl.ncclReduceScatter.argtypes = [*ag_signature[:4], ctypes.c_int, *ag_signature[4:]]
        communicators = {
            name: _SymmetricCollective(
                nccl,
                device,
                name=name,
                size_bytes=size_bytes,
                priority=high_priority,
                cleanup=cleanup,
                stream=green_streams.get(name),
                cta_count=fixed_comm_ctas.get(name, green_auto_ctas.get(name)),
                relaxed_coscheduling=relaxed_coscheduling,
                dtype=torch.float32 if name == "rs" and args.rs_dtype == "fp32" else torch.bfloat16,
            )
            for name in collectives
        }
        rs_tma_store = args.rs and _uses_rs_tma_store(nccl_log)
        if args.tma_rs and not rs_tma_store:
            raise RuntimeError(f"--tma-rs requires the NCCL {RS_TMA_NCCL_VERSION} version banner. Loaded {library}")
    operations: list[_Operation] = [
        (name, collective.stream, (collective.launch,)) for name, collective in communicators.items()
    ]
    if delays_us:
        # NCCL's implicit launch ordering follows enqueue order across communicators.
        operations.sort(key=lambda operation: delays_us.get(operation[0], 0.0))

    if args.compute:
        generator = torch.Generator(device=device).manual_seed(2026 + rank)
        if compute_name == "gemm":
            launch_compute, sample, read_reference = _gemm_workload(
                args.gemm_shape, device, generator, layout=args.gemm_layout
            )
        else:
            launch_compute, sample, read_reference = _rmsnorm_workload(device, generator)
        compute_stream = green_streams.get(compute_name)
        if compute_stream is None:
            compute_stream = torch.cuda.Stream(device=device, priority=low_priority)
        operations.append((compute_name, compute_stream, (launch_compute,) * compute_count))

    # Connect each operation once before holding any CUDA stream behind the gate.
    for collective in communicators.values():
        collective.launch()
        collective.stream.synchronize()
    if args.compute:
        compute_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(compute_stream):
            launch_compute()
    torch.cuda.synchronize(device)
    delay_cycles = {}
    delay_label = None
    if delays_us:
        delay_ops = ("ag", "rs", compute_name) if compute_name in delays_us else ("ag", "rs")
        delay_label = f"{nvtx_prefix}-delay-us/" + "/".join(str(delays_us.get(name, 0.0)) for name in delay_ops)
        cycles_per_us = _calibrate_sleep_cycles_per_ms() / 1000
        for name, us in delays_us.items():
            cycles = us * cycles_per_us
            if cycles >= 1 << 63:
                raise ValueError(f"{name.upper()} delay exceeds CUDA sleep's cycle range")
            delay_cycles[name] = max(1, round(cycles))
    control = torch.cuda.Stream(device=device)
    gate = LaunchGate(timeout_s=30.0)
    cleanup.callback(gate.close)
    for _ in range(WARMUP_ROUNDS):
        _run_round(operations, control, gate, compute_name=compute_name, round_index=None, delay_cycles=delay_cycles)

    captured = None
    if args.cuda_graph:
        captured = _capture_round(
            operations, control, compute_name=compute_name, cleanup=cleanup, delay_cycles=delay_cycles
        )
        for _ in range(WARMUP_ROUNDS):
            _run_round(operations, control, gate, compute_name=compute_name, round_index=None, captured=captured)

    for collective in communicators.values():
        collective.output.zero_()
    if args.compute:
        reference = read_reference()
        sample.fill_(float("nan"))
    torch.cuda.synchronize(device)
    dist.barrier()

    capture_owner = args.profile_scope == "rank" or (args.profile_scope == "host" and device.index == 0)
    if capture_owner:
        torch.cuda.profiler.start()
    try:
        if capture_owner:
            time.sleep(2 / args.frequency_hz)
        dist.barrier()
        with (
            nvtx.range(f"{nvtx_prefix}-case/{case_name}"),
            nvtx.range(delay_label) if delay_label is not None else nullcontext(),
            nvtx.range(green_label) if green_label is not None else nullcontext(),
            nvtx.range(f"{nvtx_prefix}-rs-tma-store") if rs_tma_store else nullcontext(),
        ):
            timings = [
                _run_round(
                    operations,
                    control,
                    gate,
                    compute_name=compute_name,
                    round_index=index,
                    captured=captured,
                    ce_shard_bytes=ce_shard_bytes,
                    delay_cycles=delay_cycles,
                )
                for index in range(args.rounds)
            ]
    finally:
        if capture_owner:
            time.sleep(2 / args.frequency_hz)
            torch.cuda.profiler.stop()
    dist.barrier()

    for collective in communicators.values():
        collective.validate()
    if nccl_log is not None and pause_requested:
        _validate_pause_settings(nccl_log, ag_cycles=args.ag_pause_cycles, rs_cycles=args.rs_pause_cycles)
    if rank == 0 and nccl_log is not None:
        expected = {}
        if args.copy_engine:
            expected["AllGather"] = COPY_ENGINE_NVLS_SYNC
        elif args.tma_ag or "ag" in fixed_comm_ctas:
            expected["AllGather"] = f"Symmetric/{ag_kernel}"
        if rs_tma_store or "rs" in fixed_comm_ctas:
            expected["ReduceScatter"] = f"Symmetric/{RS_KERNEL}"
        if expected:
            expected_ctas = {
                func: fixed_comm_ctas[name]
                for name, func in (("ag", "AllGather"), ("rs", "ReduceScatter"))
                if name in fixed_comm_ctas
            }
            _validate_nccl_routing(
                nccl_log, expected=expected, shard_bytes=size_bytes // world, expected_ctas=expected_ctas
            )
    if args.compute:
        atol = 0.125 if compute_name == "gemm" else 0.002
        torch.testing.assert_close(sample, reference, rtol=0.02, atol=atol)
    case_data = {
        "case_name": case_name,
        "collectives": collectives,
        "copy_engine": args.copy_engine,
        "ag_transport": ag_transport,
        "rs_transport": ("ldmc-tma-store" if rs_tma_store else "ldmc") if args.rs else None,
        "rs_dtype": args.rs_dtype if args.rs else None,
        "cuda_graph": args.cuda_graph,
        f"{compute_name}s_per_round": compute_count,
        "round_count": args.rounds,
        "sample_frequency_hz": args.frequency_hz,
        "min_compute_capability": min_compute_capability,
    }
    if compute_name == "gemm":
        case_data["gemm_shape_mnk"] = shape if args.compute else None
        case_data["gemm_layout"] = args.gemm_layout if args.compute else None
    else:
        case_data["rmsnorm_shape"] = shape if args.compute else None
        case_data["rmsnorm_eps"] = RMSNORM_EPS if args.compute else None
    if args.ag_pause_cycles is not None:
        case_data["ag_pause_cycles"] = args.ag_pause_cycles
    if args.rs_pause_cycles is not None:
        case_data["rs_pause_cycles"] = args.rs_pause_cycles
    if args.comm_ctas is not None:
        case_data["comm_ctas"] = fixed_comm_ctas
    data = {
        **case_data,
        "rank": rank,
        "local_rank": device.index,
        "profile_scope": args.profile_scope,
        "world_size": world,
        "local_world_size": local_world,
        "gpu_name": props.name,
        "gpu_uuid": str(props.uuid),
        "gpu_compute_capability": compute_capability,
        "gpu_sm_count": props.multi_processor_count,
        "nccl_library": str(library) if library is not None else None,
        "nccl_version_code": nccl_version,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "payload_bytes_per_collective": size_bytes if collectives else None,
        "communication_priority": high_priority if collectives else None,
        f"{compute_name}_priority": low_priority if args.compute else None,
        "rounds": timings,
    }
    if delays_us:
        case_data["delay_us"] = delays_us
        data.update(delay_us=delays_us, delay_cycles=delay_cycles)
    if green_requests:
        case_data.update(green_sms=green_sms, green_auto_ctas=green_auto_ctas)
        data.update(
            green_sms=green_sms,
            green_auto_ctas=green_auto_ctas,
            green_partition_sms=green_partition_sms,
            green_relaxed_coscheduling=relaxed_coscheduling,
        )
    if green_fixed_ctas:
        case_data["green_fixed_ctas"] = data["green_fixed_ctas"] = green_fixed_ctas
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"timings.rank{rank:02d}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    if collectives:
        timings_by_rank: list[list[dict[str, float]]] | None = [[] for _ in range(world)] if rank == 0 else None
        dist.gather_object(timings, object_gather_list=timings_by_rank, dst=0)
        if timings_by_rank is not None:
            summary = _collective_bandwidth(timings_by_rank, size_bytes, collectives=collectives)
            summary.update(case_data)
            (args.output_dir / "collective_bandwidth.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
    logger.info(
        "rank %d validated %s after %d measured rounds",
        rank,
        ", ".join(op.upper() for op, _, _ in operations),
        args.rounds,
    )


def _gemm_shape(value: str) -> tuple[int, int, int]:
    try:
        m, n, k = (int(dimension) for dimension in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Specify the GEMM shape as M,N,K") from exc
    if min(m, n, k) <= 0:
        raise argparse.ArgumentTypeError("GEMM dimensions must be positive")
    return m, n, k


def _delay_us(value: str) -> float:
    delay = float(value)
    if not math.isfinite(delay):
        raise argparse.ArgumentTypeError("Expected a finite delay in microseconds")
    return max(0.0, delay)


def _check_distributed_devices(total_gpus: int | None) -> tuple[torch.device, tuple[int, int]]:
    world = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    visible = torch.cuda.device_count()
    error = None
    capability = None
    if total_gpus is not None and total_gpus != world:
        error = f"--gpus={total_gpus} but torchrun launched {world} ranks"
    elif not 0 <= local_rank < local_world <= visible:
        error = f"local rank {local_rank}, {local_world} local ranks, {visible} CUDA-visible GPUs"
    else:
        try:
            properties = torch.cuda.get_device_properties(local_rank)
            capability = (properties.major, properties.minor)
        except (AssertionError, RuntimeError) as exc:
            error = f"cannot query CUDA device {local_rank}: {exc}"
    report = (capability, error)
    reports = [report] * world
    dist.all_gather_object(reports, report)
    details = [f"rank {rank}: {failure}" for rank, (_, failure) in enumerate(reports) if failure is not None]
    if details:
        raise RuntimeError("Invalid distributed GPU allocation\n" + "\n".join(details))
    min_compute_capability = min(capability for capability, _ in reports if capability is not None)
    return torch.device("cuda", local_rank), min_compute_capability


def main(*, compute_name: str = "gemm") -> None:
    """Launch one measured case from torch.distributed.run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, help="Verify the total number of ranks launched by torchrun")
    parser.add_argument("--size-mib", type=int, default=1024)
    if compute_name == "gemm":
        parser.add_argument("--gemm-shape", type=_gemm_shape, default=(4096, 8192, 7168), metavar="M,N,K")
        parser.add_argument("--gemm-layout", choices=("nn", "nt"), default="nn")
    compute_label = "GEMM" if compute_name == "gemm" else "RMSNorm"
    parser.add_argument(
        f"--{compute_name}-count",
        dest="compute_count",
        type=int,
        default=DEFAULT_COMPUTE_COUNT,
        help=f"{compute_label} calls per measured round (default: %(default)s)",
    )
    parser.add_argument("--case-name", help="Case name recorded in the Nsight timeline and results")
    parser.add_argument("--no-ag", dest="ag", action="store_false", help="Skip AllGather")
    parser.add_argument("--no-rs", dest="rs", action="store_false", help="Skip ReduceScatter")
    for op, operation in (("ag", "AllGather"), ("rs", "ReduceScatter")):
        partition = parser.add_mutually_exclusive_group()
        partition.add_argument(
            f"--green-{op}",
            type=int,
            nargs="?",
            const=None,
            default=0,
            metavar="SMS",
            help=f"Reserve SMs for {operation}, including with --no-{op} in {compute_label} mode (bare flag: auto)",
        )
        partition.add_argument(
            f"--green-{op}-ctas",
            type=int,
            metavar="N",
            help=f"Fix {operation} at N CTAs and reserve at least N SMs",
        )
    parser.add_argument("--green-lib", type=Path, help="CUDA green context helper built by the launcher")
    parser.add_argument("--comm-ctas", type=int, metavar="N", help="Fix enabled collectives at N CTAs")
    parser.add_argument("--ag-pause-cycles", type=int, help="Verify the AllGather pause cycles set by the launcher")
    parser.add_argument(
        "--rs-pause-cycles", type=int, help="Verify the ReduceScatter pause cycles set by the launcher"
    )
    parser.add_argument("--rs-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument(
        "--delay-ag", type=_delay_us, default=0.0, metavar="US", help="Delay AllGather after round start"
    )
    parser.add_argument(
        "--delay-rs",
        "--delay",
        type=_delay_us,
        default=0.0,
        metavar="US",
        help="Delay ReduceScatter after round start",
    )
    parser.add_argument(
        f"--delay-{compute_name}",
        dest="delay_compute",
        type=_delay_us,
        default=0.0,
        metavar="US",
        help=f"Delay the first {compute_label} in each round",
    )
    parser.add_argument("--cuda-graph", action="store_true", help="Capture and replay one whole round per rank")
    parser.add_argument("--copy-engine", action="store_true", help="Use multicast copy engine for AllGather")
    parser.add_argument("--tma-ag", action="store_true", help="Use NCCL's AllGather_TmaSTMC")
    parser.add_argument("--tma-rs", action="store_true", help="Use the linked NCCL ReduceScatter_LDMC TMA store build")
    parser.add_argument(
        "--rounds", type=int, default=DEFAULT_ROUNDS, help="Timed rounds to execute and record (default: %(default)s)"
    )
    parser.add_argument(
        "--profile-scope",
        choices=("host", "rank", "off"),
        default="host",
        help="Use host leader profiling, profile this rank, or skip profiler API calls (default: %(default)s)",
    )
    parser.add_argument(
        "--frequency-hz", type=int, default=20000, help="Nsight GPU metric frequency for capture padding"
    )
    parser.add_argument("--nccl-lib", type=Path, help="Verify the NCCL library loaded for collective runs")
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(f"--{compute_name}", dest="compute", action="store_true")
    mode.add_argument(f"--no-{compute_name}", dest="compute", action="store_false")
    parser.set_defaults(compute_name=compute_name)
    args = parser.parse_args()
    if not (args.ag or args.rs or args.compute):
        parser.error(f"Enable AllGather, ReduceScatter, or {compute_label}")
    if args.copy_engine and not args.ag:
        parser.error("--copy-engine requires AllGather")
    if args.tma_ag and not args.ag:
        parser.error("--tma-ag requires AllGather")
    if args.tma_rs and not args.rs:
        parser.error("--tma-rs requires ReduceScatter")
    if args.tma_ag and args.copy_engine:
        parser.error("--tma-ag and --copy-engine are mutually exclusive")
    if args.comm_ctas is not None:
        if args.comm_ctas <= 0:
            parser.error("--comm-ctas must be positive")
        if args.copy_engine or not (args.ag or args.rs):
            parser.error("--comm-ctas requires CUDA kernel collectives")
        for op, request, ctas in (
            ("ag", args.green_ag, args.green_ag_ctas),
            ("rs", args.green_rs, args.green_rs_ctas),
        ):
            if request is None or (ctas is not None and ctas != args.comm_ctas):
                parser.error(f"Use --green-{op}-ctas {args.comm_ctas} to size a partition for --comm-ctas")
    if args.ag_pause_cycles is not None and (not args.ag or args.copy_engine):
        parser.error("--ag-pause-cycles requires the AllGather CUDA kernel path")
    if args.rs_pause_cycles is not None and (not args.rs or args.tma_rs):
        parser.error("--rs-pause-cycles requires the ReduceScatter_LDMC path")
    if args.rs_dtype == "fp32" and not args.rs:
        parser.error("--rs-dtype fp32 requires ReduceScatter")
    for op, env, cycles in (("ag", AG_PAUSE_ENV, args.ag_pause_cycles), ("rs", RS_PAUSE_ENV, args.rs_pause_cycles)):
        if cycles is None:
            continue
        if not 0 <= cycles <= 4294967295:
            parser.error(f"--{op}-pause-cycles needs a nonnegative uint32 cycle count")
        if args.nccl_lib is None or os.environ.get(env) != str(cycles):
            parser.error(f"Set --nccl-lib and {env} via the launcher")
    if any(sms is not None and sms < 0 for sms in (args.green_ag, args.green_rs)):
        parser.error("Green context SM counts must be nonnegative")
    for op, ctas in (("ag", args.green_ag_ctas), ("rs", args.green_rs_ctas)):
        if ctas is not None:
            if ctas <= 0:
                parser.error(f"--green-{op}-ctas must be positive")
            # Negative requests carry a CTA budget that the CUDA helper rounds to its SM granularity.
            setattr(args, f"green_{op}", -ctas)
    if args.copy_engine and args.green_ag != 0:
        parser.error("--green-ag needs the AllGather CUDA kernel path")
    if _green_requests(args) and args.green_lib is None:
        parser.error("Run the launcher to build --green-lib for green contexts")
    if args.gpus is not None and args.gpus <= 0:
        parser.error("--gpus must be positive")
    if args.size_mib <= 0 or not 10 <= args.frequency_hz <= 200000:
        parser.error("Use a positive communication size and a metric frequency of 10 to 200000 Hz")
    if args.compute_count <= 0:
        parser.error(f"--{compute_name}-count must be positive")
    if args.rounds <= 0:
        parser.error("--rounds must be positive")

    logging.basicConfig(level=logging.INFO)
    dist.init_process_group("gloo")
    try:
        device, min_compute_capability = _check_distributed_devices(args.gpus)
        if (args.ag or args.rs) and dist.get_world_size() < 3:
            raise RuntimeError("NCCL multicast collectives require at least three GPUs")
        if args.tma_ag and min_compute_capability < (10, 0):
            raise RuntimeError("--tma-ag requires compute capability 10.0 or newer on every rank")
        torch.cuda.set_device(device)
        with ExitStack() as cleanup:
            _run(args, device, min_compute_capability=min_compute_capability, cleanup=cleanup)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
