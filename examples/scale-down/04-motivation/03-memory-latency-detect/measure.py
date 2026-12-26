# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GB200 latency matrix using the workloads and Multimem graph capture from experiment 02."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import rmsnorm_hidden
import torch
import torch.distributed as dist
from sensor import MHZ, Sensor


_DIR = Path(__file__).resolve().parent
sys.path[:0] = [
    str(_DIR.parent / "02-comm-influence-on-kernels"),
    str(_DIR.parents[2] / "gb200/nvls-collective-gemm-background"),
]
import benchmark as base  # noqa: E402
from green_context import create_green_streams  # noqa: E402


_LOG = logging.getLogger(__name__)


def _serial_calls(calls, compute):
    """Put explicit graph event nodes only between adjacent compute launches."""
    steps = []
    for index, launch in enumerate(calls):
        if index:
            # Internal capture events can collapse into a direct kernel-to-kernel edge.
            completed = torch.cuda.Event(external=True)
            steps.append(partial(completed.record, compute))
            steps.append(partial(compute.wait_event, completed))
        steps.append(launch)
    return steps


def _run(args, device, cleanup):
    rank = dist.get_rank()
    props = torch.cuda.get_device_properties(device)
    if "GB200" not in props.name or props.multi_processor_count != 152:
        raise RuntimeError(f"Expected a 152-SM GB200, got {props}")
    uuid = str(props.uuid).removeprefix("GPU-")
    os.environ["CE_HBM_EXPECTED_NCCL_LIB"] = os.environ["FSDP3_PERSISTENT_NCCL_LIB"]
    lib = base._loaded_nccl()
    entry_bytes = base.bind_multimem_plan(lib, launch_first=True)
    widths = {"ag": args.ag_cta, "rs": args.rs_cta}
    margin = 2 + max(widths.values())
    gemm_margin = 2 + int(args.variant == "gemm_more_wave_with_margin")
    for env, expected in (
        ("NVTE_FWD_LAYERNORM_SM_MARGIN", margin),
        ("NVTE_BWD_LAYERNORM_SM_MARGIN", margin),
        ("NVTE_EXT_MARGIN_SM", gemm_margin),
    ):
        if os.getenv(env) != str(expected):
            raise ValueError(f"Expected {env}={expected} before TE import")
    streams, sms, relaxed = create_green_streams(
        device,
        library=args.out / "green_context.so",
        reserved_sms={"probe": 2},
        auto_ctas={},
        priorities={"probe": 0, "compute": 0, "background": -1, "placeholder": 0},
        cleanup=cleanup,
    )
    if sms != {"probe": 2, "remaining": 150}:
        raise RuntimeError(f"Unexpected green partition: {sms}")
    compute, background = streams["compute"], streams["background"]
    cases = [] if args.probe_off else [("idle", 0)]
    if args.rs_only:
        cases.extend(("rs_only", int(pause)) for pause in args.rs_pause.split(","))
    else:
        cases.extend([("solo", 0), ("placeholder", 0)])
        for direction, values in (("ag", args.ag_pause), ("rs", args.rs_pause)):
            for pause in map(int, values.split(",")):
                cases.extend([(direction + "_only", pause), (direction, pause)])
    cfg = dict(
        variant=args.variant,
        cases=cases,
        groups=args.groups,
        kernels=args.kernels,
        warmup=args.warmup,
        full_bytes=args.size_mib << 20,
        metric_hz=args.metric,
        world=dist.get_world_size(),
        ag_ctas=args.ag_cta,
        rs_ctas=args.rs_cta,
        rs_pause_position=args.rs_pause_position,
        rs_only=args.rs_only,
        rmsnorm_fwd_margin=margin,
        rmsnorm_bwd_executed=False,
        gemm_margin=gemm_margin,
        gemm_sm_target=152 - gemm_margin,
        sm_mhz=MHZ,
        partitions=sms,
        relaxed_coscheduling=relaxed,
        probe_capacity=args.probe_capacity,
        probe_enabled=not args.probe_off,
        torch=torch.__version__,
        te=base.transformer_engine.__version__,
        nccl=torch.cuda.nccl.version(),
        cuda=torch.version.cuda,
        plan_entry_bytes=entry_bytes,
        cuda_graph=True,
        launch_comm_first=True,
        compute_sync="external_event",
    )
    configs = [None] * cfg["world"]
    dist.all_gather_object(configs, cfg)
    if any(other != cfg for other in configs) or tuple(cfg["nccl"][:3]) != (2, 32, 3):
        raise RuntimeError(f"Expected consistent settings and NCCL 2.32.3: {configs}")

    options = dist.ProcessGroupNCCL.Options()
    options.config.blocking = 1
    group = dist.new_group(backend="nccl", device_id=device, pg_options=options)
    cleanup.callback(dist.destroy_process_group, group)
    comm, tasks = base._symmetric_tasks(group, device, cfg["full_bytes"], cleanup)
    placeholder = base.SMPlaceholder(1, device)
    # SMPlaceholder creates a regular stream. Capture its kernel on the work partition instead.
    placeholder.idle = streams["placeholder"]
    from megatron.core.full_cuda_graph import FullCudaGraphWrapper

    if FullCudaGraphWrapper.active_plan_storage is not None:
        raise RuntimeError("Cannot nest the benchmark inside a training capture")
    torch.manual_seed(2026 + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    token = torch.zeros(1, device=device)
    with torch.cuda.stream(compute):
        if args.variant == "rmsnorm_hidden":
            shape, calls, checks = rmsnorm_hidden.build(args.kernels, device, margin=margin)
        else:
            shape, calls, checks = base._workload(args.variant, args.kernels, device, rmsnorm_margin=margin)
        for step in _serial_calls(calls, compute):
            step()
    torch.cuda.synchronize()
    sensor = None if args.probe_off else Sensor(args.out, rank, args.probe_capacity, streams["probe"], cleanup)
    graphs = {}
    cleanup.callback(graphs.clear)
    for mode, pause in cases:
        if mode == "idle":
            graphs[mode, pause] = (None, None, ())
            continue
        direction = mode.removesuffix("_only")
        only = mode.endswith("_only")
        steps = [] if only else _serial_calls(calls, compute)
        graph, plan = base._capture(
            calls=steps,
            mode=direction,
            pause=pause,
            ctas=widths.get(direction, 1),
            placeholder=placeholder,
            lib=lib,
            entry_bytes=entry_bytes,
            group=group,
            comm=comm,
            tasks=tasks,
            compute=compute,
            background=background,
        )
        # The bound record/wait methods keep this graph's events alive until graph.reset().
        graphs[mode, pause] = graph, plan, steps
        cleanup.callback(graph.reset)
        if direction in tasks:
            tasks[direction].recv.fill_(-1)
        if not only:
            for output, _ in checks:
                output.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()
        with torch.cuda.stream(compute):
            for _ in range(args.warmup):
                graph.replay()
        torch.cuda.synchronize()
        if not only:
            for output, expected in checks:
                torch.testing.assert_close(output, expected, rtol=0.015, atol=0.02)
        if direction in tasks:
            base._check_collective(tasks[direction], group)

    cfg.update(
        rank=rank,
        uuid=uuid,
        shape=shape,
        sm_mhz_before=base._clock(uuid),
        probe_slots=sensor.slots if sensor else None,
    )
    manifest = args.out / f"rank{rank}.json"
    manifest.write_text(json.dumps(cfg, indent=2) + "\n")
    with (args.out / f"rank{rank}-index.jsonl").open("x", buffering=1) as index:
        dist.barrier()
        torch.cuda.profiler.start()
        try:
            dist.barrier()
            for (mode, pause), (graph, _, _) in graphs.items():
                for repeat in range(args.groups):
                    dist.all_reduce(token, group=group)
                    torch.cuda.current_stream().synchronize()
                    with torch.cuda.nvtx.range(f"latency/{rank}/{mode}/{pause}/{repeat}"):
                        if sensor:
                            meta = sensor.measure(graph, compute, (mode, pause, repeat))
                        else:
                            with torch.cuda.stream(compute):
                                graph.replay()
                            compute.synchronize()
                            meta = {}
                    index.write(json.dumps(dict(mode=mode, pause=pause, repeat=repeat, **meta)) + "\n")
                    if rank == 0:
                        _LOG.info("%s pause=%d replay=%d samples=%s", mode, pause, repeat, meta.get("counts", "off"))
            dist.barrier()
        finally:
            torch.cuda.profiler.stop()
    cfg["sm_mhz_after"] = base._clock(uuid)
    for direction in ("rs",) if args.rs_only else ("ag", "rs"):
        base._check_collective(tasks[direction], group)
    for output, expected in checks:
        torch.testing.assert_close(output, expected, rtol=0.015, atol=0.02)
    dist.barrier()
    manifest.write_text(json.dumps(cfg, indent=2) + "\n")


def main() -> None:
    """Run the per-rank GPU worker configured by suite.sh."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("variant", "ag-pause", "rs-pause"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("size-mib", "kernels", "groups", "warmup", "metric", "ag-cta", "rs-cta", "probe-capacity"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe-off", action="store_true")
    parser.add_argument("--rs-only", action="store_true")
    parser.add_argument("--rs-pause-position", choices=("before-stg", "after-stg"), required=True)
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
