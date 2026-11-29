# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Run and compare the layer-by-layer implementation cases on GB200."""

import argparse
import csv
import json
import logging
import math
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


_LOG = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[4]
_LAUNCH = Path(__file__).resolve().parents[1] / "run_pretrain_layer_by_layer.sh"
_LOSS = re.compile(r"iteration\s+(\d+)\s*/[^\r\n]*?\blm loss:\s*([\d.eE+-]+)")
_PREFIX = "LAYER_BY_LAYER_RESULT "
_CASES = {
    "gpu-reference": ("gpu", "gpu", "gpu", {}),
    "cpu-direct": ("cpu", "cpu", "gpu", {"copy_chunk_bytes": 0}),
    "cpu-lazy": ("cpu", "cpu", "gpu", {}),
    "cpu-greedy": ("cpu", "cpu", "gpu", {"activation_policy": "greedy"}),
    "cpu-attention": ("cpu", "cpu", "gpu", {"recompute": "attention"}),
    "cpu-mlp": ("cpu", "cpu", "gpu", {"recompute": "mlp"}),
    "cpu-attention-mlp": ("cpu", "cpu", "gpu", {"recompute": "attention-mlp"}),
    "cpu-grouped": ("cpu", "cpu", "gpu", {"recompute_group_size": 2}),
    "cpu-selective": ("cpu", "cpu", "gpu", {"recompute": "selective", "activation_policy": "greedy"}),
    "cpu-online": ("cpu", "cpu", "gpu", {"weight_cast": "online"}),
    "cpu-optimizer-torch": ("cpu", "cpu", "cpu", {"activation_policy": "greedy"}),
    "overlap-reference": ("cpu", "cpu", "cpu", {}),
    "cpu-overlap": ("cpu", "cpu", "cpu", {"activation_policy": "greedy", "weight_cast": "online"}),
    "nvme-activation": ("cpu", "nvme", "gpu", {"activation_policy": "greedy"}),
    "nvme-optimizer": ("cpu", "nvme", "nvme", {"activation_policy": "greedy"}),
    "nvme-overlap": ("cpu", "nvme", "nvme", {"activation_policy": "greedy", "weight_cast": "online"}),
    "rdma-activation": ("cpu", "nvme", "gpu", {"activation_policy": "greedy"}),
    "rdma-optimizer": ("cpu", "nvme", "nvme", {"activation_policy": "greedy", "fsdp_nvme_backend": "rdma"}),
}
_OVERLAP_CASES = {"cpu-overlap", "nvme-overlap"}
_DEFAULTS = {
    "activation_policy": "lazy",
    "recompute": "full",
    "recompute_group_size": 1,
    "weight_cast": "post_step",
    "copy_chunk_bytes": 4 * 1024**2,
    "fsdp_nvme_backend": "native",
}


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megatron-lm", type=Path, default=_ROOT.parent / "megatron-lm")
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--nvme-dir", type=Path, help="local direct-I/O test volume")
    parser.add_argument(
        "--case", choices=_CASES, action="append", help="default: cases applicable to supplied storage"
    )
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seq-length", type=int, default=256)
    parser.add_argument("--microbatches", type=int, default=4)
    parser.add_argument("--master-port", type=int, default=29541)
    parser.add_argument("--model-type", choices=("dense", "expert"), default="dense")
    parser.add_argument("--profile", choices=("nsys", "none"), default="nsys")
    rdma = parser.add_mutually_exclusive_group()
    rdma.add_argument("--with-rdma", action="store_true", help="launch four storage processes on local GPUs 4–7")
    rdma.add_argument("--rdma-rendezvous", type=Path, help="private shared directory of an external storage tray")
    parser.add_argument("--rdma-host-bytes", type=int, default=200_000_000_000)
    parser.add_argument("--rdma-hbm-bytes", default="auto")
    parser.add_argument("--loss-atol", type=float, default=0.002)
    parser.add_argument("--loss-rtol", type=float, default=0.001)
    parser.add_argument("--full-size", action="store_true", help="use the recipe's full width")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.layers < 3 or args.steps < 2 or args.microbatches < 2:
        parser.error("the matrix needs at least 3 layers, 2 steps and 2 microbatches")
    if not all(math.isfinite(value) and value >= 0 for value in (args.loss_atol, args.loss_rtol)):
        parser.error("loss tolerances must be finite and nonnegative")
    if args.rdma_rendezvous and args.case is None:
        parser.error("external RDMA requires selecting one RDMA case explicitly")
    if args.case is None:
        args.case = [
            case
            for case in _CASES
            if (not case.startswith("nvme-") or args.nvme_dir) and (not case.startswith("rdma-") or args.with_rdma)
        ]
    if any(case.startswith("nvme-") for case in args.case) and args.nvme_dir is None:
        parser.error("local NVMe cases require --nvme-dir")
    rdma_cases = {case for case in args.case if case.startswith("rdma-")}
    if rdma_cases and not (args.with_rdma or args.rdma_rendezvous):
        parser.error("RDMA cases require --with-rdma or --rdma-rendezvous")
    if args.rdma_rendezvous and len(rdma_cases) != 1:
        parser.error("an external storage tray serves exactly one selected RDMA case")
    # Each optimizer-overlap case compares against a reference with matched
    # gradient communication dtype and global optimizer features disabled.
    if _OVERLAP_CASES.intersection(args.case) or any(_CASES[case][2] == "nvme" for case in args.case):
        args.case.insert(0, "overlap-reference")
    args.case = list(dict.fromkeys(["gpu-reference", *args.case]))
    return args


def _selective_module(model_type):
    return "moe_act" if model_type == "expert" else "mlp_act"


def _command(args, case, out):
    parameter, activation, optimizer, overrides = _CASES[case]
    command = [
        "bash",
        str(_LAUNCH),
        "--single-case-layout",
        "--implementation-case",
        "--layers",
        str(args.layers),
        "--steps",
        str(args.steps),
        "--seq-length",
        str(args.seq_length),
        "--microbatches",
        str(args.microbatches),
        "--model-type",
        args.model_type,
        "--master-port",
        str(args.master_port),
        "--results-dir",
        str(out),
        "--parameter-tier",
        parameter,
        "--activation-tier",
        activation,
        "--optimizer-tier",
        optimizer,
        "--profile",
        args.profile,
        "--nsys-version",
        "2026.4.1",
    ]
    if not args.full_size:
        command.append("--tiny")
    if args.profile == "nsys":
        command.extend(("--profile-start", "1", "--profile-end", "2"))
    if max(args.loss_atol, args.loss_rtol) == 0:
        command.append("--deterministic")
    if overrides.get("recompute") == "selective":
        command.extend(
            (
                "--override",
                "model.recompute_granularity=selective",
                "--override",
                f"model.recompute_modules=[{_selective_module(args.model_type)}]",
            )
        )
    for name, value in {**_DEFAULTS, **overrides}.items():
        command.extend(("--override", f"layer_by_layer.{name}={value}"))
    if optimizer != "gpu":
        command.extend(("--cpu-optimizer", "torch" if case == "cpu-optimizer-torch" else "grace_adam"))
    if case in _OVERLAP_CASES or case == "overlap-reference" or optimizer == "nvme":
        if case in _OVERLAP_CASES:
            command.append("--overlap-cpu-optimizer")
        else:
            command.extend(
                (
                    "--override",
                    "optimizer.clip_grad=0.0",
                    "--override",
                    "optimizer.log_num_zeros_in_grad=false",
                )
            )
    if case.startswith("nvme-"):
        command.extend(("--nvme-dir", str(args.nvme_dir.resolve())))
    if args.dry_run:
        command.append("--dry-run")
    if case.startswith("rdma-"):
        command.extend(("--nvme-dir", "/tmp", "--activation-nvme-backend", "rdma"))
        if args.rdma_rendezvous is not None:
            return [
                "env",
                "-u",
                "MEGATRON_RDMA_SSD_PAIR",
                f"MEGATRON_RDMA_SSD_RENDEZVOUS={args.rdma_rendezvous.resolve()}",
                *command,
            ]
        prefix = [
            sys.executable,
            str(args.megatron_lm.resolve() / "megatron/core/pipeline_parallel/rdma_ssd.py"),
            "launch",
            "--train-devices",
            "0,1,2,3",
            "--storage-devices",
            "4,5,6,7",
            "--host-bytes",
            str(args.rdma_host_bytes),
            "--hbm-bytes",
            args.rdma_hbm_bytes,
            "--write-gib-s",
            "10",
            "--read-gib-s",
            "12.5",
            "--",
        ]
        command = prefix + command
    return command


def _read_case(case, path, *, steps, model_type):
    text = (path / "train.log").read_text(encoding="utf-8")
    records = [json.loads(line.split(_PREFIX, 1)[1]) for line in text.splitlines() if _PREFIX in line]
    if len(records) != 1:
        raise ValueError(f"expected one configuration record, found {len(records)}")
    _, _, _, overrides = _CASES[case]
    expected = {
        **_DEFAULTS,
        **overrides,
        "activation_nvme_backend": "rdma" if case.startswith("rdma-") else "native",
        "fsdp_nvme_optimizer_only": case in ("nvme-optimizer", "nvme-overlap", "rdma-optimizer"),
        "fsdp_layer_by_layer_overlap_cpu_optimizer": case in _OVERLAP_CASES,
    }
    if overrides.get("recompute") == "selective":
        expected["recompute_modules"] = [_selective_module(model_type)]
    wrong = {key: (records[0].get(key), value) for key, value in expected.items() if records[0].get(key) != value}
    if wrong:
        raise ValueError(f"runtime value and expected value differ: {wrong}")
    points = [(int(step), float(loss)) for step, loss in _LOSS.findall(text)]
    if [step for step, _ in points] != list(range(1, steps + 1)) or any(not math.isfinite(loss) for _, loss in points):
        raise ValueError(f"expected one finite loss per optimizer step, found {points}")
    return [loss for _, loss in points], records[0]["peak_allocated_bytes"]


def main():
    """Launch selected cases, check active settings, and compare loss step by step."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _arguments()
    now = datetime.now().astimezone().strftime("%y%m%d-%H%M%S")
    root = (args.results_dir or _ROOT / "results/02-layer-by-layer/02-implement" / now).resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        str(path) for path in (args.megatron_lm.resolve(), _ROOT / "src", env.get("PYTHONPATH")) if path
    )
    env["PYTHON"] = sys.executable
    if args.dry_run:
        for case in args.case:
            command = _command(args, case, root / case)
            _LOG.info("%s %s", case, shlex.join(command))
            training_command = (
                command[command.index("--") + 1 :] if case.startswith("rdma-") and args.with_rdma else command
            )
            result = subprocess.run(training_command, cwd=_ROOT, env=env, check=False)
            if result.returncode:
                return result.returncode
        return 0
    root.mkdir(parents=True, exist_ok=False)
    all_losses = {}
    failed = False
    with (root / "matrix.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("case", "status", "max_loss_delta", "peak_allocated_bytes", "detail"))
        for case in args.case:
            path = root / case
            wrapper_log = root / f"{case}.launcher.log"
            _LOG.info("Running %s (output in %s)", case, wrapper_log)
            try:
                with wrapper_log.open("w", encoding="utf-8") as log:
                    result = subprocess.run(
                        _command(args, case, path),
                        cwd=_ROOT,
                        env=env,
                        check=False,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                if result.returncode:
                    raise ValueError(f"launcher exited with status {result.returncode}, see {wrapper_log}")
                losses, peak = _read_case(case, path, steps=args.steps, model_type=args.model_type)
                all_losses[case] = losses
                optimizer = _CASES[case][2]
                base = "overlap-reference" if optimizer != "gpu" and case != "cpu-optimizer-torch" else "gpu-reference"
                ref = all_losses[base]
                delta = max(abs(lhs - rhs) for lhs, rhs in zip(losses, ref, strict=True))
                if any(
                    abs(lhs - rhs) > args.loss_atol + args.loss_rtol * abs(rhs)
                    for lhs, rhs in zip(losses, ref, strict=True)
                ):
                    raise ValueError(f"loss drift exceeds tolerance against {base}, maximum {delta:.6g}")
                writer.writerow((case, "passed", delta, peak, ""))
            except (OSError, ValueError, KeyError) as error:
                failed = True
                writer.writerow((case, "failed", "", "", str(error)))
                _LOG.error("%s %s", case, error)
            file.flush()
    _LOG.info("Results %s", root)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
