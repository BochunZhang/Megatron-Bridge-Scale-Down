# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure NCCL-EP dispatch and combine with concurrent symmetric multicast AllGather."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import socket
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.cuda import nvtx
from transformer_engine.pytorch import ep


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nvls-collective-gemm-background"))

from benchmark import (  # noqa: E402
    DEFAULT_ROUNDS,
    WARMUP_ROUNDS,
    LaunchGate,
    _check_distributed_devices,
    _check_nccl,
    _default_green_ctas,
    _loaded_nccl,
    _RoundTiming,
    _SymmetricCollective,
    _validate_nccl_routing,
    create_green_streams,
    nccl_debug_path,
)


logger = logging.getLogger(__name__)
WORLD_SIZE = 4
TOKENS_PER_GPU = 4096
EXPERTS_PER_GPU = 16
HIDDEN_SIZE = 8192
FFN_HIDDEN_SIZE = 2048
TOP_K = 10
SEED = 2026
AG_KERNEL = "AllGather_STMC"
OPERATIONS = {
    "moe-only": ("dispatch", "experts", "combine"),
    "ag-dispatch": ("ag", "dispatch", "experts", "combine"),
    "ag-combine": ("dispatch", "experts", "ag", "combine"),
}


class _MoELayer:
    def __init__(self, device: torch.device, *, stream: torch.cuda.Stream, cleanup: ExitStack) -> None:
        rank = dist.get_rank()
        num_experts = EXPERTS_PER_GPU * WORLD_SIZE
        capacity = TOKENS_PER_GPU * TOP_K * WORLD_SIZE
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
        self.sent_assignments = local_counts.view(WORLD_SIZE, EXPERTS_PER_GPU).sum(dim=1).tolist()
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

    def dispatch(self) -> None:
        ep.ep_dispatch(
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
        self.output = ep.ep_combine(self.buffer, self.expert_out, num_local_tokens=TOKENS_PER_GPU)

    def validate(self) -> None:
        torch.testing.assert_close(self.buffer.tokens_per_expert.cpu(), self.splits, rtol=0, atol=0)
        if self.output.shape != self.tokens.shape or not torch.isfinite(self.output).all().item():
            raise RuntimeError(f"Rank {dist.get_rank()}: invalid NCCL-EP combine output")


def _run_round(
    ag: _SymmetricCollective,
    moe: _MoELayer,
    control: torch.cuda.Stream,
    *,
    case: str,
    round_index: int,
    gate: LaunchGate | None = None,
) -> dict[str, float]:
    launches = {"ag": ag.launch, "dispatch": moe.dispatch, "experts": moe.experts, "combine": moe.combine}
    operations = [(name, ag.stream if name == "ag" else moe.stream, (launches[name],)) for name in OPERATIONS[case]]
    timing = _RoundTiming(operations, capture=False)
    rank = dist.get_rank()
    if gate is not None:
        gate.arm(control)
    try:
        timing.origin.record(control)
        for name, stream, (launch,) in operations:
            ready = timing.intervals["experts"][1] if name == "ag" and case == "ag-combine" else timing.origin
            start, end = timing.intervals[name]
            with torch.cuda.stream(stream):
                stream.wait_event(ready)
                start.record(stream)
                with nvtx.range(f"nvls-moe/{case}/{rank}/{round_index}/{name}"):
                    launch()
                end.record(stream)
        for _, end in timing.intervals.values():
            control.wait_event(end)
        timing.done.record(control)
        if gate is not None:
            dist.barrier()
    finally:
        if gate is not None:
            gate.release()
    timing.done.synchronize()
    if gate is not None and gate.watchdog_fired():
        raise RuntimeError("CUDA launch gate timed out before the whole round was queued")
    dist.barrier()

    sample = timing.read()
    if "ag" in timing.intervals:
        ag_end = sample["ag_completion_ms"]
        ag_start = ag_end - sample["ag_ms"]
        for phase in ("dispatch", "experts", "combine"):
            phase_end = sample[f"{phase}_completion_ms"]
            phase_start = phase_end - sample[f"{phase}_ms"]
            sample[f"ag_{phase}_event_overlap_ms"] = max(0.0, min(ag_end, phase_end) - max(ag_start, phase_start))
    return sample


def _summary(rank_timings: list[dict[str, list[dict[str, float]]]], rounds: int) -> dict[str, object]:
    medians = {
        case: {
            key: median(max(rank[case][i][key] for rank in rank_timings) for i in range(rounds))
            for key in ("dispatch_ms", "experts_ms", "combine_ms", "makespan_ms")
        }
        for case in OPERATIONS
    }
    comparisons = {}
    for phase in ("dispatch", "combine"):
        case = f"ag-{phase}"
        ratios = []
        overlapping_rounds = 0
        for i in range(rounds):
            paired = [
                rank[case][i][f"{phase}_ms"] / rank["moe-only"][i][f"{phase}_ms"]
                for rank in rank_timings
                if rank[case][i][f"ag_{phase}_event_overlap_ms"] > 0
            ]
            overlapping_rounds += bool(paired)
            ratios.extend(paired)
        comparisons[phase] = {
            "rounds_with_event_overlap": overlapping_rounds,
            "rank_round_pairs": len(ratios),
            "median_paired_slowdown": median(ratios) if ratios else None,
        }
    return {"median_max_rank_ms": medians, "ep_comparison": comparisons}


@torch.no_grad()
def _benchmark(
    args: argparse.Namespace,
    device: torch.device,
    *,
    min_compute_capability: tuple[int, int],
    cleanup: ExitStack,
) -> None:
    rank = dist.get_rank()
    nccl = _loaded_nccl()
    library = Path(nccl._name).resolve()
    if args.nccl_lib is not None and library != args.nccl_lib.resolve():
        raise RuntimeError(f"PyTorch loaded {library} instead of {args.nccl_lib}")
    version = ctypes.c_int()
    _check_nccl(nccl, nccl.ncclGetVersion(ctypes.byref(version)), "ncclGetVersion")
    if version.value < 23203:
        raise RuntimeError(f"NCCL 2.32.3 or newer is required, got version code {version.value}")
    low_priority, high_priority = torch.cuda.Stream.priority_range()
    ag_bytes = args.size_mib * 2**20
    green_streams = {}
    partition_sms = {}
    auto_ctas = {}
    relaxed_coscheduling = False
    if args.green_ag != 0:
        if args.green_ag is None:
            auto_ctas["ag"] = _default_green_ctas(
                "ag",
                world_size=WORLD_SIZE,
                shard_bytes=ag_bytes // WORLD_SIZE,
                min_compute_capability=min_compute_capability,
                compute_capability=torch.cuda.get_device_capability(device),
            )
        green_streams, partition_sms, relaxed_coscheduling = create_green_streams(
            device,
            library=args.green_lib,
            reserved_sms={"ag": args.green_ag},
            auto_ctas=auto_ctas,
            priorities={"ag": high_priority, "moe": low_priority},
            cleanup=cleanup,
        )
        logger.info("Rank %d Green Context SM partitions %s", rank, partition_sms)
    ag = _SymmetricCollective(
        nccl,
        device,
        name="ag",
        size_bytes=ag_bytes,
        priority=high_priority,
        cleanup=cleanup,
        stream=green_streams.get("ag"),
        cta_count=auto_ctas.get("ag"),
        relaxed_coscheduling=relaxed_coscheduling,
    )
    ag.launch()
    ag.stream.synchronize()
    ag.validate()
    if rank == 0:
        # Verify the registered AG path before adding the EP communicator to the log.
        nccl_log = nccl_debug_path(os.environ["NCCL_DEBUG_FILE"], hostname=socket.gethostname(), pid=os.getpid())
        _validate_nccl_routing(
            nccl_log, expected={"AllGather": f"Symmetric/{AG_KERNEL}"}, shard_bytes=ag_bytes // WORLD_SIZE
        )
    dist.barrier()

    moe_stream = green_streams.get("moe")
    if moe_stream is None:
        moe_stream = torch.cuda.Stream(device=device, priority=low_priority)
    moe = _MoELayer(device, stream=moe_stream, cleanup=cleanup)
    control = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    _run_round(ag, moe, control, case="moe-only", round_index=-1)
    moe.validate()
    reference = moe.output.clone()
    torch.cuda.synchronize(device)

    gate = LaunchGate(timeout_s=30.0)
    cleanup.callback(gate.close)
    for case in OPERATIONS:
        for _ in range(WARMUP_ROUNDS):
            _run_round(ag, moe, control, case=case, round_index=-1, gate=gate)
        moe.validate()
        torch.testing.assert_close(moe.output, reference, rtol=0.02, atol=0.005)
    ag.validate()
    dist.barrier()

    cases = tuple(OPERATIONS)
    samples: dict[str, list[dict[str, float]]] = {case: [] for case in cases}
    capture_owner = args.profile and rank == 0
    if capture_owner:
        torch.cuda.profiler.start()
    try:
        dist.barrier()
        for i in range(args.rounds):
            offset = i % len(cases)
            for case in cases[offset:] + cases[:offset]:
                samples[case].append(_run_round(ag, moe, control, case=case, round_index=i, gate=gate))
    finally:
        if capture_owner:
            torch.cuda.profiler.stop()

    metadata = {
        "world_size": WORLD_SIZE,
        "tokens_per_gpu": TOKENS_PER_GPU,
        "experts_per_gpu": EXPERTS_PER_GPU,
        "top_k": TOP_K,
        "hidden_size": HIDDEN_SIZE,
        "ffn_hidden_size": FFN_HIDDEN_SIZE,
        "seed": SEED,
        "ag_output_bytes_per_gpu": ag_bytes,
        "ag_kernel": AG_KERNEL,
        "profiled": args.profile,
        "nccl_library": str(library),
        "nccl_version_code": version.value,
        "nccl_ep_home": os.environ.get("NCCL_EP_HOME"),
        "gpu_name": torch.cuda.get_device_name(device),
        "ag_stream_priority": high_priority,
        "moe_stream_priority": low_priority,
        "green_ag": "auto" if args.green_ag is None else args.green_ag,
        "green_partition_sms": partition_sms,
        "green_ag_auto_ctas": auto_ctas.get("ag"),
        "green_relaxed_coscheduling": relaxed_coscheduling,
    }
    rank_data = {
        **metadata,
        "rank": rank,
        "routed_assignments_per_destination_rank": moe.sent_assignments,
        "received_tokens_per_expert": moe.splits.tolist(),
        "rounds": samples,
    }
    (args.output_dir / f"timings.rank{rank:02d}.json").write_text(json.dumps(rank_data, indent=2) + "\n")
    all_samples = [{} for _ in range(WORLD_SIZE)] if rank == 0 else None
    dist.gather_object(samples, object_gather_list=all_samples, dst=0)
    if all_samples is not None:
        result = {**metadata, **_summary(all_samples, args.rounds)}
        (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        logger.info("EP comparison %s", result["ep_comparison"])


def main() -> None:
    """Run the matched four-rank experiment from torch.distributed.run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size-mib", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--nccl-lib", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--green-ag", type=int, nargs="?", default=0, const=None, metavar="SMS")
    parser.add_argument("--green-lib", type=Path)
    args = parser.parse_args()
    if args.size_mib <= 0 or args.rounds <= 0:
        parser.error("--size-mib and --rounds must be positive integers")
    if args.green_ag is not None and args.green_ag < 0:
        parser.error("--green-ag needs a nonnegative SM count")
    if args.green_ag != 0 and args.green_lib is None:
        parser.error("Run the launcher to build --green-lib for --green-ag")

    logging.basicConfig(level=logging.INFO)
    dist.init_process_group("gloo")
    try:
        device, min_compute_capability = _check_distributed_devices(WORLD_SIZE)
        if int(os.environ["LOCAL_WORLD_SIZE"]) != WORLD_SIZE:
            raise RuntimeError("Launch all four ranks on one host")
        torch.cuda.set_device(device)
        if torch.cuda.get_device_capability(device)[0] not in (9, 10):
            raise RuntimeError("This benchmark requires the device-side BF16 grouped GEMM path on SM90 or SM10x")
        with ExitStack() as cleanup:
            _benchmark(args, device, min_compute_capability=min_compute_capability, cleanup=cleanup)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
