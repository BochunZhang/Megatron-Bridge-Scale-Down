# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure symmetric AG and RS with a matched NCCL P2P push or pull workload."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
from torch.cuda import nvtx


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nvls-collective-gemm-background"))

from benchmark import (  # noqa: E402
    _NCCL_BFLOAT16,
    DEFAULT_ROUNDS,
    RS_KERNEL,
    WARMUP_ROUNDS,
    LaunchGate,
    _check_distributed_devices,
    _check_nccl,
    _loaded_nccl,
    _run_round,
    _SymmetricCollective,
    create_green_streams,
)
from nvls_collective_benchmark import (  # noqa: E402
    _P2P_CONNECT_LINE,
    NcclLog,
    check_p2p_connections,
    parse_tuning_line,
)


logger = logging.getLogger(__name__)
WORLD_SIZE = 4
COLLECTIVES = {"ag": ("AllGather", "AllGather_STMC"), "rs": ("ReduceScatter", RS_KERNEL)}
CASES = {
    "p2p-only": ("p2p",),
    "ag-only": ("ag",),
    "rs-only": ("rs",),
    "ag-rs": ("ag", "rs"),
    "ag-p2p": ("ag", "p2p"),
    "rs-p2p": ("rs", "p2p"),
    "ag-rs-p2p": ("ag", "rs", "p2p"),
}
COLLECTIVE_BASELINES = {"ag-p2p": "ag-only", "rs-p2p": "rs-only", "ag-rs-p2p": "ag-rs"}
LAUNCH_GRID = re.compile(r"\bnchannels (\d+) nthreads \d+ nWorks 1\b")


class _PeerExchange:
    def __init__(
        self,
        nccl: ctypes.CDLL,
        device: torch.device,
        *,
        stream: torch.cuda.Stream,
        bytes_per_peer: int,
        relaxed_coscheduling: bool,
        cleanup: ExitStack,
    ) -> None:
        self.nccl = nccl
        self.stream = stream
        self.rank = dist.get_rank()
        self.peers = tuple(peer for peer in range(WORLD_SIZE) if peer != self.rank)
        self.count = bytes_per_peer // 2
        options = dist.ProcessGroupNCCL.Options()
        options.config.blocking = 1
        if relaxed_coscheduling:
            options.config.cga_cluster_size = 0
        group = dist.new_group(backend="nccl", device_id=device, pg_options=options)
        cleanup.callback(dist.destroy_process_group, group)
        self.comm = group._get_backend(device)._comm_ptr()
        if not self.comm:
            raise RuntimeError("PyTorch did not initialize the P2P communicator")

        arguments = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        nccl.ncclSend.argtypes = arguments
        nccl.ncclRecv.argtypes = arguments
        nccl.ncclGroupStart.argtypes = []
        nccl.ncclGroupEnd.argtypes = []
        self.send = {
            peer: torch.full((self.count,), self.rank * WORLD_SIZE + peer + 1, dtype=torch.bfloat16, device=device)
            for peer in self.peers
        }
        self.recv = {peer: torch.zeros_like(buffer) for peer, buffer in self.send.items()}

    def launch(self) -> None:
        nccl = self.nccl
        _check_nccl(nccl, nccl.ncclGroupStart(), "ncclGroupStart")
        try:
            for peer in self.peers:
                args = (self.count, _NCCL_BFLOAT16, peer, self.comm, self.stream.cuda_stream)
                _check_nccl(nccl, nccl.ncclSend(self.send[peer].data_ptr(), *args), "ncclSend")
                _check_nccl(nccl, nccl.ncclRecv(self.recv[peer].data_ptr(), *args), "ncclRecv")
        finally:
            _check_nccl(nccl, nccl.ncclGroupEnd(), "ncclGroupEnd")

    def validate(self) -> None:
        for peer, buffer in self.recv.items():
            if not buffer.eq(peer * WORLD_SIZE + self.rank + 1).all().item():
                raise RuntimeError(f"Rank {self.rank}: incorrect P2P payload from rank {peer}")

    def validate_connections(self, lines: list[str], *, mode: str) -> list[str]:
        send_lines = []
        peers = set()
        for line in lines:
            match = _P2P_CONNECT_LINE.search(line)
            if match is not None and int(match[1]) == self.rank:
                send_lines.append(line)
                peers.add(int(match[2]))
        transports, errors = check_p2p_connections(send_lines, mode=mode)
        if peers != set(self.peers):
            errors.append(f"Expected outgoing connections to {self.peers}, found {sorted(peers)}")
        if any("CE" in transport.split("/") for transport in transports):
            errors.append(f"Expected SM-driven P2P, found {transports}")
        if errors:
            raise RuntimeError(f"Rank {self.rank}, P2P {mode}: " + ". ".join(errors))
        return transports


def _parse_collective_ctas(lines: list[str], shard_bytes: int) -> dict[str, int]:
    # NCCL 2.32.3 logs the populated channel count, which becomes CUDA grid.x.
    expected = {function: (name, f"Symmetric/{kernel}") for name, (function, kernel) in COLLECTIVES.items()}
    observed: dict[str, set[int]] = {name: set() for name in COLLECTIVES}
    for line in lines:
        tuning = parse_tuning_line(line)
        if tuning is None or tuning[0] not in expected:
            continue
        function, implementation, count_bytes = tuning
        name, want = expected[function]
        grid = LAUNCH_GRID.search(line)
        if implementation != want or count_bytes != shard_bytes or grid is None or int(grid[1]) == 0:
            raise RuntimeError(f"Unexpected {function} launch: {line.strip()}")
        observed[name].add(int(grid[1]))
    if any(len(counts) != 1 for counts in observed.values()):
        raise RuntimeError(f"Expected one observed CTA count per collective, found {observed}")
    return {name: counts.pop() for name, counts in observed.items()}


def _collective_ctas(log: NcclLog, shard_bytes: int) -> dict[str, int]:
    lines = log.consume()
    result: list[dict[str, int] | str | None] = [None]
    if dist.get_rank() == 0:
        try:
            result[0] = _parse_collective_ctas(lines, shard_bytes)
        except RuntimeError as error:
            result[0] = str(error)
    dist.broadcast_object_list(result, src=0)
    ctas = result[0]
    if isinstance(ctas, str):
        raise RuntimeError(ctas)
    assert ctas is not None
    return ctas


def _make_collectives(
    nccl: ctypes.CDLL,
    device: torch.device,
    size_bytes: int,
    *,
    priority: int,
    cleanup: ExitStack,
    streams: dict[str, torch.cuda.Stream],
    cta_counts: dict[str, int],
    relaxed_coscheduling: bool,
) -> dict[str, _SymmetricCollective]:
    collectives = {
        name: _SymmetricCollective(
            nccl,
            device,
            name=name,
            size_bytes=size_bytes,
            priority=priority,
            cleanup=cleanup,
            stream=streams.get(name),
            cta_count=cta_counts.get(name),
            relaxed_coscheduling=relaxed_coscheduling,
        )
        for name in COLLECTIVES
    }
    for collective in collectives.values():
        collective.launch()
        collective.stream.synchronize()
        collective.validate()
    dist.barrier()
    return collectives


def _overlap_ms(sample: dict[str, float], operations: tuple[str, ...]) -> float:
    start = max(sample[f"{name}_completion_ms"] - sample[f"{name}_ms"] for name in operations)
    end = min(sample[f"{name}_completion_ms"] for name in operations)
    return max(0.0, end - start)


def _summary(rank_samples: list[dict[str, list[dict[str, float]]]], rounds: int) -> dict[str, object]:
    medians = {
        case: {
            f"{operation}_ms": median(
                max(rank[case][i][f"{operation}_ms"] for rank in rank_samples) for i in range(rounds)
            )
            for operation in (*operations, "makespan")
        }
        for case, operations in CASES.items()
    }
    comparisons = {}
    for case, collective_baseline in COLLECTIVE_BASELINES.items():
        overlapping = [
            (rank, i) for rank in rank_samples for i in range(rounds) if rank[case][i]["event_overlap_ms"] > 0
        ]
        slowdown = {}
        for operation in CASES[case]:
            key = f"{operation}_ms"
            baseline = "p2p-only" if operation == "p2p" else collective_baseline
            ratios = [rank[case][i][key] / rank[baseline][i][key] for rank, i in overlapping]
            slowdown[operation] = median(ratios) if ratios else None
        comparisons[case] = {"rank_round_pairs": len(overlapping), "median_paired_slowdown": slowdown}
    return {"median_max_rank_ms": medians, "comparison": comparisons}


def _benchmark(args: argparse.Namespace, device: torch.device, cleanup: ExitStack) -> None:
    rank = dist.get_rank()
    nccl = _loaded_nccl()
    library = Path(nccl._name).resolve()
    if args.nccl_lib is not None and library != args.nccl_lib.resolve():
        raise RuntimeError(f"PyTorch loaded {library} instead of {args.nccl_lib}")
    version = ctypes.c_int()
    _check_nccl(nccl, nccl.ncclGetVersion(ctypes.byref(version)), "ncclGetVersion")
    if version.value != 23203:
        raise RuntimeError(f"Expected NCCL 2.32.3, got version code {version.value}")
    ag_arguments = nccl.ncclAllGather.argtypes
    nccl.ncclReduceScatter.argtypes = [*ag_arguments[:4], ctypes.c_int, *ag_arguments[4:]]

    size_bytes = args.size_mib * 2**20
    p2p_bytes_per_peer = args.p2p_size_mib * 2**20
    shard_bytes = size_bytes // WORLD_SIZE
    low_priority, high_priority = torch.cuda.Stream.priority_range()
    log = NcclLog()
    reserved = {name: None for name, enabled in (("ag", args.green_ag), ("rs", args.green_rs)) if enabled}
    green_streams = {}
    green_sms = {}
    pin_ctas = {}
    unpartitioned_ctas = None
    relaxed = False
    if reserved:
        with ExitStack() as calibration:
            calibration_collectives = _make_collectives(
                nccl,
                device,
                size_bytes,
                priority=high_priority,
                cleanup=calibration,
                streams={},
                cta_counts={},
                relaxed_coscheduling=False,
            )
            unpartitioned_ctas = _collective_ctas(log, shard_bytes)
        # Keep the window buffers alive until the calibration groups deregister them.
        del calibration_collectives
        pin_ctas = {name: unpartitioned_ctas[name] for name in reserved}
        green_streams, green_sms, relaxed = create_green_streams(
            device,
            library=args.green_lib,
            reserved_sms=reserved,
            auto_ctas=pin_ctas,
            priorities={"ag": high_priority, "rs": high_priority, "p2p": low_priority},
            cleanup=cleanup,
        )
        logger.info("Rank %d observed CTAs %s, Green Context SM partitions %s", rank, unpartitioned_ctas, green_sms)

    collectives = _make_collectives(
        nccl,
        device,
        size_bytes,
        priority=high_priority,
        cleanup=cleanup,
        streams=green_streams,
        cta_counts=pin_ctas,
        relaxed_coscheduling=relaxed,
    )
    measured_ctas = _collective_ctas(log, shard_bytes)
    if unpartitioned_ctas is not None and measured_ctas != unpartitioned_ctas:
        raise RuntimeError(f"Collective CTAs changed after partitioning: {unpartitioned_ctas} -> {measured_ctas}")

    p2p_stream = green_streams.get("p2p")
    if p2p_stream is None:
        p2p_stream = torch.cuda.Stream(device=device, priority=low_priority)
    peer = _PeerExchange(
        nccl,
        device,
        stream=p2p_stream,
        bytes_per_peer=p2p_bytes_per_peer,
        relaxed_coscheduling=relaxed,
        cleanup=cleanup,
    )
    torch.cuda.synchronize(device)
    peer.launch()
    peer.stream.synchronize()
    transports = peer.validate_connections(log.consume(), mode=args.workload)
    peer.validate()
    dist.barrier()

    streams = {name: collective.stream for name, collective in collectives.items()}
    launches = {name: collective.launch for name, collective in collectives.items()}
    streams["p2p"], launches["p2p"] = peer.stream, peer.launch
    cases = {
        case: [(name, streams[name], (launches[name],)) for name in operations] for case, operations in CASES.items()
    }
    control = torch.cuda.Stream(device=device)
    gate = LaunchGate(timeout_s=30.0)
    cleanup.callback(gate.close)
    for operations in cases.values():
        for _ in range(WARMUP_ROUNDS):
            _run_round(operations, control, gate, round_index=None)

    samples = {case: [] for case in cases}
    capture_owner = args.profile and rank == 0
    if capture_owner:
        torch.cuda.profiler.start()
    try:
        dist.barrier()
        names = tuple(cases)
        for i in range(args.rounds):
            offset = i % len(names)
            for case in names[offset:] + names[:offset]:
                with nvtx.range(f"nvls-p2p/{args.workload}/{case}"):
                    sample = _run_round(cases[case], control, gate, round_index=i)
                active = CASES[case]
                if len(active) > 1:
                    sample["event_overlap_ms"] = _overlap_ms(sample, active)
                if case == "ag-rs-p2p":
                    for name in ("ag", "rs"):
                        sample[f"{name}_p2p_event_overlap_ms"] = _overlap_ms(sample, (name, "p2p"))
                samples[case].append(sample)
    finally:
        if capture_owner:
            torch.cuda.profiler.stop()

    timed_ctas = _collective_ctas(log, shard_bytes)
    if timed_ctas != measured_ctas:
        raise RuntimeError(f"Collective CTAs changed during timing: {measured_ctas} -> {timed_ctas}")
    peer.validate()
    for collective in collectives.values():
        collective.validate()
    metadata = {
        "world_size": WORLD_SIZE,
        "workload": args.workload,
        "gpu_name": torch.cuda.get_device_name(device),
        "nccl_library": str(library),
        "nccl_version_code": version.value,
        "profiled": args.profile,
        "ag_output_bytes_per_gpu": size_bytes,
        "rs_input_bytes_per_gpu": size_bytes,
        "p2p_bytes_per_peer": p2p_bytes_per_peer,
        "p2p_send_payload_bytes_per_gpu": p2p_bytes_per_peer * (WORLD_SIZE - 1),
        "unpartitioned_collective_ctas": unpartitioned_ctas or measured_ctas,
        "collective_ctas": timed_ctas,
        "green_partition_sms": green_sms,
    }
    rank_data = {**metadata, "rank": rank, "p2p_transports": transports, "rounds": samples}
    (args.output_dir / f"timings.rank{rank:02d}.json").write_text(json.dumps(rank_data, indent=2) + "\n")
    all_samples = [{} for _ in range(WORLD_SIZE)] if rank == 0 else None
    dist.gather_object(samples, object_gather_list=all_samples, dst=0)
    if all_samples is not None:
        result = {**metadata, **_summary(all_samples, args.rounds)}
        (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        logger.info("%s comparison %s", args.workload, result["comparison"])


def main() -> None:
    """Run one transport direction with four local ranks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=("push", "pull"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size-mib", type=int, default=1024)
    parser.add_argument("--p2p-size-mib", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--nccl-lib", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--green-ag", action="store_true")
    parser.add_argument("--green-rs", action="store_true")
    parser.add_argument("--green-lib", type=Path)
    args = parser.parse_args()
    if min(args.size_mib, args.p2p_size_mib, args.rounds) <= 0:
        parser.error("Sizes and rounds must be positive integers")
    if (args.green_ag or args.green_rs) and args.green_lib is None:
        parser.error("Run the launcher to build the Green Context helper")
    expected_read = "1" if args.workload == "pull" else "0"
    if os.environ.get("NCCL_P2P_READ_ENABLE") != expected_read:
        parser.error(f"{args.workload} requires NCCL_P2P_READ_ENABLE={expected_read}")

    logging.basicConfig(level=logging.INFO)
    dist.init_process_group("gloo")
    try:
        device, _ = _check_distributed_devices(WORLD_SIZE)
        if int(os.environ["LOCAL_WORLD_SIZE"]) != WORLD_SIZE:
            raise RuntimeError("Launch all four ranks on one host")
        torch.cuda.set_device(device)
        with ExitStack() as cleanup:
            _benchmark(args, device, cleanup)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
