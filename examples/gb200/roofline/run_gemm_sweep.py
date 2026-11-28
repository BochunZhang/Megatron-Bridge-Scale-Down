# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture standalone FP32-output GEMMs on a GB200 GPU."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path


LOGGER = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NCU_DEFAULT = ROOT / "NVIDIA-Nsight-Compute-2026.4/ncu"
NSYS_DEFAULT = ROOT / "NsightSystems-2026.6.1/bin/nsys"
DTYPES = ("bf16", "mxfp8", "nvfp4")
SWEEP_VALUES = tuple(2**exponent for exponent in range(15))
NCU_METRICS = (
    "gpu__time_duration.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__bytes_read.sum.per_second",
    "dram__bytes_write.sum.per_second",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
)
REPORT_SUFFIXES = {"ncu": (".ncu-rep", ".ncu-repz"), "nsys": (".nsys-rep",)}
TRACE_GPU = 2


@dataclass(frozen=True)
class GemmCase:
    """One input dtype and logical shape in the K or M sweep."""

    dtype: str
    family: str
    value: int

    @property
    def mnk(self) -> tuple[int, int, int]:
        """Return the logical M, N, K dimensions."""
        if self.family == "k":
            return 5120, 6144, self.value
        return self.value, 7168, 8192

    def directory(self, output: Path) -> Path:
        """Locate this case within the sweep results."""
        m, n, k = self.mnk
        return output / self.dtype / f"{self.family}-sweep-m{m}-n{n}-k{k}"

    def metadata(self, *, args: argparse.Namespace, gpus: Sequence[int], gemm_gpu: int) -> dict[str, object]:
        """Record the logical workload and the padded GEMM issued to cuBLAS."""
        m, n, k = self.mnk
        # MXFP8 needs K blocks of 32 elements. Packed NVFP4 needs a 16-byte K stride.
        executed_k = k if self.dtype == "bf16" else max(32, k)
        return {
            "dtype": self.dtype,
            "output_dtype": "fp32",
            "family": self.family,
            "sweep_value": self.value,
            "logical_mnk": [m, n, k],
            "executed_mnk": [m, n, executed_k],
            "logical_flops": 2 * m * n * k,
            "executed_flops": 2 * m * n * executed_k,
            "gpus": list(gpus),
            "gemm_gpu": gemm_gpu,
            "warmup": args.warmup,
            "gemm_rounds": args.gemm_rounds,
        }


def positive_int(value: str) -> int:
    """Parse a positive count for argparse."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _sizes(value: str) -> tuple[int, ...]:
    sizes = tuple(int(item) for item in value.split(","))
    if not set(sizes).issubset(SWEEP_VALUES) or len(set(sizes)) != len(sizes):
        raise argparse.ArgumentTypeError("use distinct powers of two from 1 to 16384")
    return sizes


def add_sweep_options(parser: argparse.ArgumentParser) -> None:
    """Expose the same shape and repeat controls for standalone and overlap runs."""
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=DTYPES)
    parser.add_argument(
        "--sizes", type=_sizes, default=SWEEP_VALUES, help="Sweep values for both K and M, comma separated"
    )
    parser.add_argument("--warmup", type=positive_int, default=5, help="Warmup GEMMs per shape (default: 5)")
    parser.add_argument("--gemm-rounds", type=positive_int, help="GEMMs per shape (default: 1 for ncu, 8 for nsys)")
    parser.add_argument("--output-dir", type=Path, help="New results directory")
    parser.add_argument("--dry-run", action="store_true", help="Show the capture commands without starting jobs")


def gemm_cases(args: argparse.Namespace) -> Iterator[GemmCase]:
    """Enumerate the same dtype and shape matrix for both benchmarks."""
    for dtype, family, size in product(dict.fromkeys(args.dtypes), ("k", "m"), args.sizes):
        yield GemmCase(dtype, family, size)


def gpu_environment(gpus: Sequence[int]) -> list[str]:
    """Use the same PCI device order and CUDA launch settings in each capture."""
    return [
        f"CUDA_VISIBLE_DEVICES={','.join(map(str, gpus))}",
        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "CUDA_DEVICE_MAX_CONNECTIONS=8",
        "CUDA_LAUNCH_BLOCKING=0",
    ]


def nsys_command(nsys: str, case_dir: Path) -> list[str]:
    """Collect a single CUDA/NVTX timeline for the full worker process tree."""
    return [
        nsys,
        "profile",
        "--trace=cuda,nvtx",
        "--cuda-trace-scope=process-tree",
        "--cuda-trace-all-apis=true",
        "--sample=none",
        "--cpuctxsw=none",
        "--export=none",
        "--stats=false",
        f"--output={case_dir / 'trace'}",
    ]


def _ncu_command(ncu: str, case_dir: Path, *, rounds: int) -> list[str]:
    return [
        ncu,
        "--replay-mode=application",
        "--cache-control=none",
        "--clock-control=none",
        "--nvtx",
        *(f"--nvtx-include=gemm{index:02d}/" for index in range(rounds)),
        f"--metrics={','.join(NCU_METRICS)}",
        f"--export={case_dir / 'trace'}",
        "--",
    ]


def prepare_output(args: argparse.Namespace, *, group: str, profiler: str, binary: str) -> Path:
    """Create the results root and record the profiler version."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    output = (args.output_dir or ROOT / "results/gb200" / group / f"{stamp}-{profiler}").resolve()
    if not args.dry_run:
        version = subprocess.check_output([binary, "--version"], text=True, stderr=subprocess.STDOUT)
        output.mkdir(parents=True)
        (output / f"{profiler}-version.txt").write_text(version, encoding="utf-8")
    LOGGER.info("Results directory %s", output)
    return output


def capture_case(
    command: list[str], case_dir: Path, metadata: dict[str, object], *, profiler: str, dry_run: bool
) -> bool:
    """Save the config and raw report for one case."""
    command_line = shlex.join(command)
    if dry_run:
        LOGGER.info("%s", command_line)
        return True
    LOGGER.info("Capturing %s", case_dir)
    case_dir.mkdir(parents=True)
    (case_dir / "case.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (case_dir / "command.txt").write_text(command_line + "\n", encoding="utf-8")
    with (case_dir / "capture.log").open("w", encoding="utf-8") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    if status:
        LOGGER.error("Profiler exited with status %d. See %s/capture.log", status, case_dir)
        return False
    reports = (case_dir / f"trace{extension}" for extension in REPORT_SUFFIXES[profiler])
    if not any(report.is_file() and report.stat().st_size > 0 for report in reports):
        LOGGER.error("Missing profiler report in %s", case_dir)
        return False
    if not (case_dir / "gemm.json").is_file():
        LOGGER.error("Missing GEMM validation record. See %s/capture.log", case_dir)
        return False
    return True


def main() -> int:
    """Capture NCU counters or Nsight Systems timings for standalone GEMM."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiler", choices=("ncu", "nsys"))
    parser.add_argument("--gpu", type=int, default=TRACE_GPU, help="GPU index in PCI bus order (default: 2)")
    parser.add_argument("--ncu", default=os.environ.get("NCU_BIN") or str(NCU_DEFAULT))
    parser.add_argument("--nsys", default=os.environ.get("NSYS_BIN") or str(NSYS_DEFAULT))
    add_sweep_options(parser)
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    args.gemm_rounds = args.gemm_rounds or (1 if args.profiler == "ncu" else 8)
    binary = args.ncu if args.profiler == "ncu" else args.nsys
    try:
        output = prepare_output(args, group="roofline", profiler=args.profiler, binary=binary)
    except (OSError, subprocess.CalledProcessError) as exc:
        LOGGER.error("Could not start the sweep. %s", exc)
        return 1

    failed = False
    for case in gemm_cases(args):
        case_dir = case.directory(output)
        if args.profiler == "ncu":
            command = _ncu_command(binary, case_dir, rounds=args.gemm_rounds)
        else:
            command = nsys_command(binary, case_dir)
        command = [
            "env",
            *gpu_environment([args.gpu]),
            *command,
            sys.executable,
            str(HERE / "gemm_benchmark.py"),
            str(case_dir / "case.json"),
        ]
        metadata = case.metadata(args=args, gpus=[args.gpu], gemm_gpu=args.gpu)
        if not capture_case(command, case_dir, metadata, profiler=args.profiler, dry_run=args.dry_run):
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
