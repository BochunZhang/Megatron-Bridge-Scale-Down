# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the GPU allocation across hosts before profiling starts."""

import argparse
import os
import socket
import subprocess
import sys
from datetime import datetime, timedelta

import torch
import torch.distributed as dist


def _visible_gpus() -> list[tuple[int, str, int]]:
    # Match CUDA's visible devices to the physical indices used by nvidia-smi and Nsight.
    visible = {}
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        visible[f"GPU-{props.uuid}".lower()] = props.major
    if not visible:
        return []
    inventory = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    )
    devices = []
    for line in inventory.stdout.splitlines():
        index, uuid = (field.strip() for field in line.split(","))
        major = visible.get(uuid.lower())
        if major is not None:
            devices.append((int(index), uuid, major))
    return sorted(devices)


def _check_devices(total_gpus: int, *, nnodes: int, node_rank: int) -> tuple[str, list[tuple[int, str, int]]]:
    if nnodes > 1:
        timeout = timedelta(minutes=int(os.environ.get("RUN_TIME_SYNC_TIMEOUT_MINUTES", "30")))
        dist.init_process_group("gloo", world_size=nnodes, rank=node_rank, timeout=timeout)
    try:
        try:
            devices, error = _visible_gpus(), None
        except (AssertionError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            devices, error = [], str(exc)

        report = (socket.gethostname(), total_gpus, devices, error)
        hosts = [report] * nnodes
        if nnodes > 1:
            dist.all_gather_object(hosts, report)

        counts = {count for _, count, _, _ in hosts}
        if len(counts) != 1:
            raise RuntimeError(f"Hosts disagree on --gpus: {sorted(counts)}")
        per_host = total_gpus // nnodes
        failures = []
        for rank, (host, _, found, error) in enumerate(hosts):
            if error is None and len(found) < per_host:
                error = f"{len(found)} visible GPUs, need {per_host}"
            if error is not None:
                failures.append(f"node {rank} ({host}): {error}")
        if failures:
            raise RuntimeError("GPU allocation check failed\n" + "\n".join(failures))
        if len({uuid.lower() for _, _, found, _ in hosts for _, uuid, _ in found[:per_host]}) != total_gpus:
            raise RuntimeError("GPU allocation includes duplicate devices across hosts")

        run_time = [os.environ.get("RUN_TIME") or datetime.now().strftime("%Y%m%d-%H%M%S")]
        if nnodes > 1:
            dist.broadcast_object_list(run_time, src=0)
        return run_time[0], devices[:per_host]
    finally:
        if nnodes > 1:
            dist.destroy_process_group()


def main() -> None:
    """Write the common timestamp and local GPU selection for the launcher."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--nnodes", type=int, required=True)
    parser.add_argument("--node-rank", type=int, required=True)
    args = parser.parse_args()
    try:
        run_time, devices = _check_devices(args.gpus, nnodes=args.nnodes, node_rank=args.node_rank)
    except RuntimeError as exc:
        sys.exit(str(exc))
    indices = ",".join(str(index) for index, _, _ in devices)
    uuids = ",".join(uuid for _, uuid, _ in devices)
    has_hopper = any(major == 9 for _, _, major in devices)
    sys.stdout.write(f"GPU_PREFLIGHT {run_time} {indices} {uuids} {str(has_hopper).lower()}\n")


if __name__ == "__main__":
    main()
