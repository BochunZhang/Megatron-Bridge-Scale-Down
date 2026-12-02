# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure NCCL-EP dispatch and combine with concurrent AG and RS."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import socket
import sys
from contextlib import ExitStack
from functools import partial
from itertools import pairwise
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist
import torch.nn.functional as F
from nccl_ep_loader import EP_VERSIONS, configure_nccl_ep, require_loaded_nccl_ep
from torch.cuda import nvtx


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nvls-collective-gemm-background"))

from benchmark import (  # noqa: E402
    COPY_ENGINE_NVLS_SYNC,
    DEFAULT_ROUNDS,
    RS_KERNEL,
    TMA_AG_KERNEL,
    WARMUP_ROUNDS,
    LaunchGate,
    _check_distributed_devices,
    _check_nccl,
    _check_nccl_env,
    _default_green_ctas,
    _loaded_nccl,
    _RoundTiming,
    _SymmetricCollective,
    _validate_nccl_routing,
    create_green_streams,
    nccl_debug_path,
)


logger = logging.getLogger(__name__)
TOKENS_PER_GPU = 4096
EXPERTS_PER_GPU = 16
HIDDEN_SIZE = 8192
FFN_HIDDEN_SIZE = 2048
TOP_K = 10
SEED = 2026
AG_KERNEL = "AllGather_STMC"
FUSED_PREPARE_DISPATCH_ENV = "NVTE_EP_FUSED_PREPARE_DISPATCH"
MOE_PHASES = ("dispatch", "experts", "combine")
OPERATIONS = {
    "moe-only": MOE_PHASES,
    "ag-dispatch": ("ag", *MOE_PHASES),
    "ag-combine": ("dispatch", "experts", "ag", "combine"),
    "rs-dispatch": ("rs", *MOE_PHASES),
    "rs-combine": ("dispatch", "experts", "rs", "combine"),
    "ag-rs-dispatch": ("ag", "rs", *MOE_PHASES),
    "ag-rs-combine": ("dispatch", "experts", "ag", "rs", "combine"),
}


class _MoELayer:
    def __init__(self, device: torch.device, *, stream: torch.cuda.Stream, cleanup: ExitStack) -> None:
        from transformer_engine.pytorch import ep

        self.ep = ep
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        num_experts = EXPERTS_PER_GPU * world_size
        capacity = TOKENS_PER_GPU * TOP_K * world_size
        self.stream = stream
        generator = torch.Generator(device=device).manual_seed(SEED + rank)
        self.tokens = torch.randn(
            (TOKENS_PER_GPU, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=generator
        )
        logits = torch.randn((TOKENS_PER_GPU, num_experts), dtype=torch.float32, device=device, generator=generator)
        scores, indices = logits.topk(TOP_K, dim=-1)
        self.indices = indices.to(dtype=torch.int32)
        self.probs = scores.softmax(dim=-1)

        local_counts = torch.bincount(indices.flatten(), minlength=num_experts).cpu()
        self.sent_assignments = local_counts.view(world_size, EXPERTS_PER_GPU).sum(dim=1).tolist()
        dist.all_reduce(local_counts)
        self.splits = local_counts[rank * EXPERTS_PER_GPU : (rank + 1) * EXPERTS_PER_GPU].contiguous()
        self.received_rows = int(self.splits.sum())
        self.offsets = self.splits.cumsum(dim=0, dtype=torch.int32).to(device)

        # The EP communicator is distinct from the registered AllGather communicator.
        group = dist.new_group(backend="nccl", device_id=device)
        cleanup.callback(dist.destroy_process_group, group)
        ep.ep_bootstrap(
            group,
            num_experts=num_experts,
            max_tokens_per_rank=TOKENS_PER_GPU,
            hidden_dim=HIDDEN_SIZE,
            num_topk=TOP_K,
            recv_capacity_per_rank=capacity,
        )
        cleanup.callback(ep.ep_finalize)
        self.buffer = ep.EpBuffer(
            top_k=TOP_K,
            max_tokens_per_rank=TOKENS_PER_GPU,
            hidden_dim=HIDDEN_SIZE,
            num_local_experts=EXPERTS_PER_GPU,
            recv_capacity_per_rank=capacity,
            alignment=0,
        )
        self.recv_tokens = torch.empty((capacity, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        self.recv_probs = torch.empty(capacity, dtype=torch.float32, device=device)
        self.expert_out = torch.zeros_like(self.recv_tokens)

        self.up_weight = (
            torch.empty((EXPERTS_PER_GPU, 2 * FFN_HIDDEN_SIZE, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            .normal_(std=0.023, generator=generator)
            .transpose(-2, -1)
        )
        self.down_weight = (
            torch.empty((EXPERTS_PER_GPU, HIDDEN_SIZE, FFN_HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            .normal_(std=0.023, generator=generator)
            .transpose(-2, -1)
        )

    def prepare(self) -> None:
        self.ep.ep_prepare(self.buffer, self.indices)

    def dispatch_prepared(self) -> None:
        self.ep._ep_dispatch_raw(self.buffer, self.indices, self.tokens, self.probs, self.recv_tokens, self.recv_probs)

    def dispatch(self) -> None:
        self.ep.ep_dispatch(
            self.buffer,
            self.tokens,
            self.indices,
            self.probs,
            recv_tokens=self.recv_tokens,
            recv_topk_weights=self.recv_probs,
        )

    def experts(self) -> None:
        # The BF16 grouped CUDA path submits both GEMMs to the current stream.
        projected = F.grouped_mm(self.recv_tokens[: self.received_rows], self.up_weight, offs=self.offsets)
        gate, up = projected.chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        hidden.mul_(self.recv_probs[: self.received_rows, None])
        self.expert_out[: self.received_rows].copy_(F.grouped_mm(hidden, self.down_weight, offs=self.offsets))

    def combine(self) -> None:
        self.output = self.ep.ep_combine(self.buffer, self.expert_out, num_local_tokens=TOKENS_PER_GPU)

    def validate(self) -> None:
        torch.testing.assert_close(self.buffer.tokens_per_expert.cpu(), self.splits, rtol=0, atol=0)
        if self.output.shape != self.tokens.shape or not torch.isfinite(self.output).all().item():
            raise RuntimeError(f"Rank {dist.get_rank()}: invalid NCCL-EP combine output")


def _run_round(
    collectives: dict[str, _SymmetricCollective],
    moe: _MoELayer,
    control: torch.cuda.Stream,
    *,
    case: str,
    round_index: int,
    gate: LaunchGate | None = None,
    wait: bool = False,
    ag_launch_event: torch.cuda.Event | None = None,
) -> dict[str, float]:
    streams = {name: collective.stream for name, collective in collectives.items()}
    launches = {name: collective.launch for name, collective in collectives.items()}
    launches.update(dispatch=moe.dispatch, experts=moe.experts, combine=moe.combine)
    operation_names = list(OPERATIONS[case])
    order_ag = wait and "ag" in operation_names
    if wait:
        # Implicit NCCL launch ordering requires submitting the EP AllGather
        # before the background AllGather that waits on it.
        launches.update(prepare=moe.prepare, dispatch_payload=moe.dispatch_prepared)
        dispatch_index = operation_names.index("dispatch")
        operation_names[dispatch_index] = "dispatch_payload"
        operation_names.insert(0 if order_ag else dispatch_index, "prepare")
    if order_ag:
        assert ag_launch_event is not None
        launches["ag"] = partial(launches["ag"], launch_completion=ag_launch_event)
    operations = [(name, streams.get(name, moe.stream), (launches[name],)) for name in operation_names]
    timing = _RoundTiming(operations, capture=False)
    at_combine = case.endswith("-combine")
    ready_events = {}
    if at_combine:
        ready_events.update(dict.fromkeys(collectives, timing.intervals["experts"][1]))
    elif order_ag:
        ready_events.update(dict.fromkeys(collectives, timing.intervals["prepare"][1]))
    if order_ag:
        ready_events["combine" if at_combine else "dispatch_payload"] = ag_launch_event
    rank = dist.get_rank()
    submissions = [("gate-arm", perf_counter())]
    if gate is not None:
        gate.arm(control)
    try:
        submissions.append(("origin-event", perf_counter()))
        timing.origin.record(control)
        for name, stream, (launch,) in operations:
            submissions.append((name, perf_counter()))
            start, end = timing.intervals[name]
            with torch.cuda.stream(stream):
                stream.wait_event(ready_events.get(name, timing.origin))
                start.record(stream)
                with nvtx.range(f"nvls-moe/{case}/{rank}/{round_index}/{name}"):
                    launch()
                end.record(stream)
        submissions.append(("join-streams", perf_counter()))
        for _, end in timing.intervals.values():
            control.wait_event(end)
        timing.done.record(control)
        if gate is not None:
            submissions.append(("gloo-barrier", perf_counter()))
            dist.barrier()
    finally:
        if gate is not None:
            submissions.append(("gate-release", perf_counter()))
            gate.release()
            submissions.append(("released", perf_counter()))
    timing.done.synchronize()
    if gate is None:
        dist.barrier()
    else:
        timed_out = gate.watchdog_fired()
        # This CPU collective also fences the round across ranks before reading its timings.
        timeout_rank = torch.tensor(rank if timed_out else -1, dtype=torch.int32, device="cpu")
        dist.all_reduce(timeout_rank, op=dist.ReduceOp.MAX)
        if (failed_rank := int(timeout_rank.item())) >= 0:
            submission_times = ", ".join(
                f"{name}={(end - start) * 1000:.1f} ms" for (name, start), (_, end) in pairwise(submissions)
            )
            logger.error(
                "Rank %d host submission times (case=%s, round=%d, local_watchdog_fired=%s) [%s]",
                rank,
                case,
                round_index,
                timed_out,
                submission_times,
            )
            raise RuntimeError(
                "CUDA launch gate timed out before the whole round was queued "
                f"(case={case}, round={round_index}, rank {failed_rank})"
            )

    sample = timing.read()
    if wait:
        prepare_begin = timing.intervals["prepare"][0]
        payload_end = timing.intervals["dispatch_payload"][1]
        sample["dispatch_ms"] = prepare_begin.elapsed_time(payload_end)
        sample["dispatch_completion_ms"] = sample["dispatch_payload_completion_ms"]
    active = tuple(name for name in collectives if name in timing.intervals)
    for phase in MOE_PHASES:
        interval = "dispatch_payload" if wait and phase == "dispatch" else phase
        for name in active:
            sample[f"{name}_{phase}_event_overlap_ms"] = _event_overlap_ms(sample, name, interval)
        if len(active) == 2:
            sample[f"ag_rs_{phase}_event_overlap_ms"] = _event_overlap_ms(sample, *active, interval)
    if len(active) == 2:
        sample["ag_rs_event_overlap_ms"] = _event_overlap_ms(sample, *active)
    return sample


def _event_overlap_ms(sample: dict[str, float], *operations: str) -> float:
    end = min(sample[f"{operation}_completion_ms"] for operation in operations)
    begin = max(sample[f"{operation}_completion_ms"] - sample[f"{operation}_ms"] for operation in operations)
    return max(0.0, end - begin)


def _summary(rank_timings: list[dict[str, list[dict[str, float]]]], rounds: int) -> dict[str, object]:
    cases = rank_timings[0]
    has_paired_baseline = "moe-only" in cases
    medians = {}
    for case in cases:
        operations = (*OPERATIONS[case], "makespan")
        if "prepare_ms" in cases[case][0]:
            operations += ("prepare", "dispatch_payload")
        medians[case] = {
            f"{operation}_ms": median(
                max(rank[case][i][f"{operation}_ms"] for rank in rank_timings) for i in range(rounds)
            )
            for operation in operations
        }
    comparisons = {}
    for case in cases:
        if case == "moe-only":
            continue
        phase = case.rsplit("-", 1)[1]
        phase_key = f"{phase}_ms"
        if phase == "dispatch" and "dispatch_payload_ms" in cases[case][0]:
            phase_key = "dispatch_payload_ms"
        overlap_key = case.replace("-", "_") + "_event_overlap_ms"
        ratios = []
        overlapping_rounds = 0
        overlapping_rank_rounds = 0
        for i in range(rounds):
            overlapping = [rank for rank in rank_timings if rank[case][i][overlap_key] > 0]
            overlapping_rounds += bool(overlapping)
            overlapping_rank_rounds += len(overlapping)
            if has_paired_baseline:
                ratios.extend(rank[case][i][phase_key] / rank["moe-only"][i][phase_key] for rank in overlapping)
        comparisons[case] = {
            "rounds_with_event_overlap": overlapping_rounds,
            "rank_rounds_with_event_overlap": overlapping_rank_rounds,
            "rank_round_pairs": len(ratios),
            "median_paired_slowdown": median(ratios) if ratios else None,
        }
    return {"median_max_rank_ms": medians, "ep_comparison": comparisons}


def _require_ag_launch_events() -> None:
    driver = ctypes.CDLL("libcuda.so.1")
    version = ctypes.c_int()
    status = driver.cuDriverGetVersion(ctypes.byref(version))
    if status != 0 or version.value < 12030:
        raise RuntimeError(
            f"--wait requires CUDA driver API 12.3 or newer for AllGather launch events "
            f"(cuDriverGetVersion status {status}, version code {version.value})"
        )


@torch.no_grad()
def _benchmark(
    args: argparse.Namespace,
    device: torch.device,
    *,
    min_compute_capability: tuple[int, int],
    nccl_ep_home: Path | None,
    cleanup: ExitStack,
) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
    cases = tuple(OPERATIONS) if args.case is None else (args.case,)
    collective_names = tuple(name for name in ("ag", "rs") if any(name in OPERATIONS[case] for case in cases))
    wait = args.ep_mode == "wait"
    order_ag = wait and "ag" in collective_names
    if order_ag:
        _require_ag_launch_events()
    nccl = _loaded_nccl()
    library = Path(nccl._name).resolve()
    if args.nccl_lib is not None and library != args.nccl_lib.resolve():
        raise RuntimeError(f"PyTorch loaded {library} instead of {args.nccl_lib}")
    version = ctypes.c_int()
    _check_nccl(nccl, nccl.ncclGetVersion(ctypes.byref(version)), "ncclGetVersion")
    if version.value < 23203:
        raise RuntimeError(f"NCCL 2.32.3 or newer is required, got version code {version.value}")
    ag_signature = nccl.ncclAllGather.argtypes
    nccl.ncclReduceScatter.argtypes = [*ag_signature[:4], ctypes.c_int, *ag_signature[4:]]
    low_priority, high_priority = torch.cuda.Stream.priority_range()
    size_bytes = args.size_mib * 2**20
    shard_bytes = size_bytes // world_size
    ag_kernel = TMA_AG_KERNEL if args.tma_ag else AG_KERNEL
    ag_transport = "ce-multicast" if args.copy_engine else ("tma-stmc" if args.tma_ag else "stmc")
    if "ag" in collective_names and (args.copy_engine or args.tma_ag):
        _check_nccl_env(shard_bytes if args.copy_engine else None, ag_kernel=ag_kernel)
    green_streams = {}
    partition_sms = {}
    auto_ctas = {}
    relaxed_coscheduling = False
    reserved = {name: sms for name, sms in (("ag", args.green_ag), ("rs", args.green_rs)) if sms != 0}
    if reserved:
        auto_ctas = {
            name: _default_green_ctas(
                name,
                world_size=world_size,
                shard_bytes=shard_bytes,
                min_compute_capability=min_compute_capability,
                compute_capability=torch.cuda.get_device_capability(device),
            )
            for name, sms in reserved.items()
            if sms is None
        }
        green_streams, partition_sms, relaxed_coscheduling = create_green_streams(
            device,
            library=args.green_lib,
            reserved_sms=reserved,
            auto_ctas=auto_ctas,
            priorities={"ag": high_priority, "rs": high_priority, "moe": low_priority},
            cleanup=cleanup,
        )
        logger.info("Rank %d Green Context SM partitions %s", rank, partition_sms)

    moe_stream = green_streams.get("moe")
    if moe_stream is None:
        moe_stream = torch.cuda.Stream(device=device, priority=low_priority)
    moe = _MoELayer(device, stream=moe_stream, cleanup=cleanup)
    ep_library, ep_version = require_loaded_nccl_ep(args.nccl_ep_version, home=nccl_ep_home)
    logger.info("Rank %d loaded NCCL-EP %s from %s", rank, ep_version, ep_library)

    collectives = {
        name: _SymmetricCollective(
            nccl,
            device,
            name=name,
            size_bytes=size_bytes,
            priority=high_priority,
            cleanup=cleanup,
            stream=green_streams.get(name),
            cta_count=auto_ctas.get(name),
            relaxed_coscheduling=relaxed_coscheduling,
        )
        for name in collective_names
    }
    nccl_log = None
    start_offset = 0
    if rank == 0 and collectives:
        # The EP bootstrap can log Ring collectives before the registered AG and RS launches.
        nccl_log = nccl_debug_path(os.environ["NCCL_DEBUG_FILE"], hostname=socket.gethostname(), pid=os.getpid())
        start_offset = nccl_log.stat().st_size if nccl_log.exists() else 0
    ag_launch_event = None
    if order_ag:
        ag_launch_event = torch.cuda.Event(enable_timing=False)
        # PyTorch materializes the native event on its first record.
        ag_launch_event.record(collectives["ag"].stream)
    for name, collective in collectives.items():
        if name == "ag" and ag_launch_event is not None:
            collective.launch(launch_completion=ag_launch_event)
        else:
            collective.launch()
        collective.stream.synchronize()
        collective.validate()
    routing_error: list[str | None] = [None]
    if nccl_log is not None:
        routes = {
            "ag": ("AllGather", COPY_ENGINE_NVLS_SYNC if args.copy_engine else f"Symmetric/{ag_kernel}"),
            "rs": ("ReduceScatter", f"Symmetric/{RS_KERNEL}"),
        }
        try:
            _validate_nccl_routing(
                nccl_log,
                expected=dict(routes[name] for name in collectives),
                shard_bytes=shard_bytes,
                start_offset=start_offset,
            )
        except (OSError, RuntimeError) as error:
            routing_error[0] = str(error)
    dist.broadcast_object_list(routing_error, src=0)
    if routing_error[0] is not None:
        raise RuntimeError(routing_error[0])

    control = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    run_round = partial(_run_round, collectives, moe, control, wait=wait, ag_launch_event=ag_launch_event)
    # Initialize the EP handle and GEMMs on the measured stream while the GPU can run.
    # The second pass also warms allocations with the previous combine output still live.
    if rank == 0:
        logger.info("Pre-running %s twice before arming the CUDA launch gate", cases[0])
    for _ in range(2):
        run_round(case=cases[0], round_index=-1)
    reference = None
    if "moe-only" in cases:
        moe.validate()
        reference = moe.output.clone()
        torch.cuda.synchronize(device)

    gate = LaunchGate(timeout_s=30.0)
    cleanup.callback(gate.close)
    for case in cases:
        for _ in range(WARMUP_ROUNDS):
            run_round(case=case, round_index=-1, gate=gate)
        moe.validate()
        if reference is not None:
            torch.testing.assert_close(moe.output, reference, rtol=0.02, atol=0.005)
    for collective in collectives.values():
        collective.validate()
    dist.barrier()

    samples: dict[str, list[dict[str, float]]] = {case: [] for case in cases}
    capture_owner = args.profile and device.index == 0
    if capture_owner:
        torch.cuda.profiler.start()
    try:
        dist.barrier()
        for i in range(args.rounds):
            offset = i % len(cases)
            for case in cases[offset:] + cases[:offset]:
                samples[case].append(run_round(case=case, round_index=i, gate=gate))
    finally:
        if capture_owner:
            torch.cuda.profiler.stop()

    metadata = {
        "case_id": args.case_id,
        "case": args.case or "all-cases",
        "ep_mode": args.ep_mode,
        "world_size": world_size,
        "nnodes": world_size // local_world_size,
        "gpus_per_host": local_world_size,
        "tokens_per_gpu": TOKENS_PER_GPU,
        "experts_per_gpu": EXPERTS_PER_GPU,
        "top_k": TOP_K,
        "hidden_size": HIDDEN_SIZE,
        "ffn_hidden_size": FFN_HIDDEN_SIZE,
        "seed": SEED,
        "ag_output_bytes_per_gpu": size_bytes if "ag" in collectives else 0,
        "rs_input_bytes_per_gpu": size_bytes if "rs" in collectives else 0,
        "ag_kernel": ag_kernel if "ag" in collectives and not args.copy_engine else None,
        "ag_transport": ag_transport if "ag" in collectives else None,
        "rs_kernel": RS_KERNEL if "rs" in collectives else None,
        "profiled": args.profile,
        "nccl_library": str(library),
        "nccl_version_code": version.value,
        "nccl_ep_home": str(nccl_ep_home) if nccl_ep_home is not None else None,
        "nccl_ep_library": str(ep_library),
        "nccl_ep_version": ep_version,
        "gpu_name": torch.cuda.get_device_name(device),
        "ag_stream_priority": high_priority,
        "rs_stream_priority": high_priority,
        "moe_stream_priority": low_priority,
        "green_ag": "auto" if args.green_ag is None else args.green_ag,
        "green_rs": "auto" if args.green_rs is None else args.green_rs,
        "green_partition_sms": partition_sms,
        "green_ag_auto_ctas": auto_ctas.get("ag"),
        "green_rs_auto_ctas": auto_ctas.get("rs"),
        "green_relaxed_coscheduling": relaxed_coscheduling,
    }
    rank_data = {
        **metadata,
        "rank": rank,
        "local_rank": device.index,
        "hostname": socket.gethostname(),
        "routed_assignments_per_destination_rank": moe.sent_assignments,
        "received_tokens_per_expert": moe.splits.tolist(),
        "rounds": samples,
    }
    (args.output_dir / f"timings.rank{rank:02d}.json").write_text(json.dumps(rank_data, indent=2) + "\n")
    all_samples = [{} for _ in range(world_size)] if rank == 0 else None
    dist.gather_object(samples, object_gather_list=all_samples, dst=0)
    if all_samples is not None:
        result = {**metadata, **_summary(all_samples, args.rounds)}
        (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        logger.info("EP comparison %s", result["ep_comparison"])


def main() -> None:
    """Run the matched experiment across ranks started by torch.distributed.run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, help="Verify the total number of ranks launched by torchrun")
    parser.add_argument("--size-mib", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--case", choices=tuple(OPERATIONS), help="Measure one case")
    parser.add_argument("--case-id", help="Case number assigned by the launcher")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fused", dest="ep_mode", action="store_const", const="fused", help="Enable TE fused EP dispatch"
    )
    mode.add_argument("--wait", dest="ep_mode", action="store_const", const="wait", help="Order AG after EP prepare")
    inherited_fusion = os.environ.get(FUSED_PREPARE_DISPATCH_ENV, "").startswith("1")
    parser.set_defaults(ep_mode="fused" if inherited_fusion else "default")
    parser.add_argument("--nccl-lib", type=Path)
    parser.add_argument("--nccl-ep-version", choices=EP_VERSIONS, required=True)
    parser.add_argument("--nccl-ep-home", type=Path)
    parser.add_argument("--profile", action="store_true")
    ag_mode = parser.add_mutually_exclusive_group()
    ag_mode.add_argument("--copy-engine", action="store_true", help="Use multicast Copy Engine AllGather")
    ag_mode.add_argument("--tma-ag", action="store_true", help="Use AllGather_TmaSTMC")
    parser.add_argument("--green-ag", type=int, nargs="?", default=0, const=None, metavar="SMS")
    parser.add_argument("--green-rs", type=int, nargs="?", default=0, const=None, metavar="SMS")
    parser.add_argument("--green-lib", type=Path)
    args = parser.parse_args()
    if args.size_mib <= 0 or args.rounds <= 0:
        parser.error("--size-mib and --rounds must be positive integers")
    measures_ag = args.case is None or "ag" in OPERATIONS[args.case]
    if args.ep_mode == "wait" and args.copy_engine and measures_ag:
        parser.error("--wait requires a kernel-based AllGather when the case includes AG")
    green_counts = (args.green_ag, args.green_rs)
    if any(count is not None and count < 0 for count in green_counts):
        parser.error("Green Context SM counts must be nonnegative")
    if args.copy_engine and args.green_ag != 0:
        parser.error("--green-ag needs the AllGather CUDA kernel path")
    if any(count != 0 for count in green_counts) and args.green_lib is None:
        parser.error("Run the launcher to build --green-lib")

    os.environ[FUSED_PREPARE_DISPATCH_ENV] = "1" if args.ep_mode == "fused" else "0"
    logging.basicConfig(level=logging.INFO)
    dist.init_process_group("gloo")
    try:
        device, min_compute_capability = _check_distributed_devices(args.gpus)
        world_size = dist.get_world_size()
        if world_size < 3:
            raise RuntimeError("NCCL multicast collectives require at least three GPUs")
        if measures_ag and (args.copy_engine or args.tma_ag) and min_compute_capability < (10, 0):
            flag = "--copy-engine" if args.copy_engine else "--tma-ag"
            raise RuntimeError(f"{flag} requires compute capability 10.0 or newer on every rank")
        if (args.size_mib * 2**20) % (2 * world_size) != 0:
            raise ValueError("Use a communication size divisible into equal BF16 shards across all ranks")
        # Hosts can install the same EP version in different local build prefixes.
        nccl_ep_home = configure_nccl_ep(args.nccl_ep_version, args.nccl_ep_home)
        torch.cuda.set_device(device)
        if torch.cuda.get_device_capability(device)[0] not in (9, 10):
            raise RuntimeError("This benchmark requires the device-side BF16 grouped GEMM path on SM90 or SM10x")
        with ExitStack() as cleanup:
            _benchmark(
                args, device, min_compute_capability=min_compute_capability, nccl_ep_home=nccl_ep_home, cleanup=cleanup
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
