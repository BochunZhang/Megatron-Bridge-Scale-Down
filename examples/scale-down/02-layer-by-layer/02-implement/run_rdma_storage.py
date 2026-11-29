#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Run paired RDMA SSD services on a storage-only GB200 tray."""

import argparse
import json
import logging
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--megatron-lm",
        type=Path,
        default=os.environ.get("MEGATRON_LM_DIR") or None,
        help="Optional Megatron-LM source directory to prepend to PYTHONPATH",
    )
    parser.add_argument(
        "--rendezvous-dir", type=Path, required=True, help="Private path shared with the training tray"
    )
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--devices", default="0,1,2,3", help="Ordinals within the current CUDA_VISIBLE_DEVICES")
    parser.add_argument("--first-pair", type=int, default=0, help="First global training rank served by this tray")
    parser.add_argument("--host-bytes", type=int, default=200_000_000_000)
    parser.add_argument("--hbm-bytes", default="auto")
    parser.add_argument("--chunk-bytes", type=int, default=8 << 20)
    parser.add_argument("--write-gib-s", type=float, default=10.0)
    parser.add_argument("--read-gib-s", type=float, default=12.5)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _plans(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[dict]:
    rates = (args.write_gib_s, args.read_gib_s)
    if args.first_pair < 0 or args.host_bytes < 0 or args.chunk_bytes <= 0:
        parser.error("Provide a nonnegative first pair and host size, with a positive chunk size")
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        parser.error("Read and write rates must be finite and positive")
    try:
        hbm_bytes = None if args.hbm_bytes == "auto" else int(args.hbm_bytes)
        ordinals = [int(device) for device in args.devices.split(",")]
    except ValueError:
        parser.error("Provide comma-separated GPU ordinals and an integer HBM size or auto")
    if hbm_bytes is not None and (hbm_bytes < 0 or not args.host_bytes + hbm_bytes):
        parser.error("Provide nonnegative HBM capacity and positive total capacity")
    if min(ordinals) < 0 or len(set(ordinals)) != len(ordinals):
        parser.error("GPU ordinals must be distinct and nonnegative")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        devices = [str(index) for index in ordinals]
    else:
        available = [device.strip() for device in mask.split(",")]
        if max(ordinals) >= len(available):
            parser.error("A requested GPU ordinal is outside CUDA_VISIBLE_DEVICES")
        devices = [available[index] for index in ordinals]
        if any(device in {"", "-1"} for device in devices) or len(devices) != len(set(devices)):
            parser.error("The selected CUDA_VISIBLE_DEVICES entries must be distinct visible GPUs")

    return [
        {
            "pair": pair,
            "device": device,
            "log": str(args.log_dir.resolve() / f"pair-{pair}.log"),
            "command": [
                sys.executable,
                "-m",
                "megatron.core.pipeline_parallel.rdma_ssd",
                "serve",
                "--rendezvous-dir",
                str(args.rendezvous_dir.resolve()),
                "--pair",
                str(pair),
                "--device",
                "0",
                "--host-bytes",
                str(args.host_bytes),
                "--hbm-bytes",
                args.hbm_bytes,
                "--chunk-bytes",
                str(args.chunk_bytes),
                "--write-gib-s",
                str(args.write_gib_s),
                "--read-gib-s",
                str(args.read_gib_s),
            ],
        }
        for pair, device in enumerate(devices, start=args.first_pair)
    ]


def _check_host_capacity(required: int) -> None:
    cgroup = Path("/sys/fs/cgroup")
    try:
        limit = (cgroup / "memory.max").read_text().strip()
        used = (cgroup / "memory.current").read_text().strip()
    except FileNotFoundError:
        return
    if limit != "max" and required > int(limit) - int(used):
        raise RuntimeError(f"The storage tray cgroup has less than the {required} required host bytes")


def _terminate(processes: list[subprocess.Popen]) -> None:
    running = [process for process in processes if process.poll() is None]
    for process in running:
        _signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + 5
    for process in running:
        try:
            process.wait(timeout=max(deadline - time.monotonic(), 0))
        except subprocess.TimeoutExpired:
            _signal_group(process, signal.SIGKILL)
            process.wait()


def _signal_group(process: subprocess.Popen, signum: int) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def _run(args: argparse.Namespace, plans: list[dict]) -> int:
    _check_host_capacity(len(plans) * (args.host_bytes + args.chunk_bytes))
    child_env = os.environ.copy()
    if args.megatron_lm is not None:
        lm_source = str(args.megatron_lm.expanduser().resolve())
        python_path = child_env.get("PYTHONPATH")
        child_env["PYTHONPATH"] = os.pathsep.join((lm_source, python_path)) if python_path else lm_source
    args.rendezvous_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.rendezvous_dir.stat().st_mode & 0o077:
        raise ValueError("The rendezvous directory must be private (mode 0700)")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    for plan in plans:
        if any(args.rendezvous_dir.glob(f"{plan['pair']}.*.json")):
            raise ValueError(f"Existing rendezvous state for pair {plan['pair']}. Use a new directory.")
        if Path(plan["log"]).exists():
            raise ValueError(f"Existing storage log {plan['log']}. Use a new log directory.")

    stopped_by = None

    def stop(signum: int, _frame: object) -> None:
        nonlocal stopped_by
        stopped_by = signum

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, stop)

    processes = []
    try:
        for plan in plans:
            if stopped_by is not None:
                return 128 + stopped_by
            with Path(plan["log"]).open("xb") as stream:
                process = subprocess.Popen(
                    plan["command"],
                    env={**child_env, "CUDA_VISIBLE_DEVICES": plan["device"]},
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            processes.append(process)
            logger.info("Pair %d serves on GPU %s. Log at %s", plan["pair"], plan["device"], plan["log"])

        logger.info("Training rendezvous at %s", args.rendezvous_dir.resolve())
        while stopped_by is None:
            statuses = [process.poll() for process in processes]
            for plan, status in zip(plans, statuses, strict=True):
                if status not in (None, 0):
                    logger.error("Pair %d exited with status %d. See %s", plan["pair"], status, plan["log"])
                    return status if status > 0 else 128 - status
            if all(status == 0 for status in statuses):
                return 0
            time.sleep(0.2)
        return 128 + stopped_by
    finally:
        _terminate(processes)


def _main() -> int:
    parser = _parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    plans = _plans(args, parser)
    if args.dry_run:
        json.dump(plans, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    try:
        return _run(args, plans)
    except (OSError, RuntimeError, ValueError) as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    sys.exit(_main())
