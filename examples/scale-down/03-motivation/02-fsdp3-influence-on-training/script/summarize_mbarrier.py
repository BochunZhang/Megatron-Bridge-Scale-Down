# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare Qwen 09 from a single raw or simplified dp*-cta*-09-* run."""

import argparse
import json
import logging
import math
import re
import shlex
import statistics
import subprocess
from pathlib import Path


_LOG = logging.getLogger(__name__)
_CASES = (
    "01-serial",
    "02-overlap",
    "warp-8-8",
    "mbarrier-8-8",
    "warp-6-6",
    "mbarrier-6-6",
    "warp-4-4",
    "mbarrier-4-4",
)
_STEPS = (5, 6, 10)  # Three warmups, capture, then omit the profile window and profiler shutdown.
_STEP = re.compile(r"\biteration\s+(\d+)/\s*10\s*\|.*?elapsed time per iteration \(ms\):\s*(\S+).*?lm loss:\s*(\S+)")


def _times(path: Path) -> list[float]:
    log = (path / "train.log").read_text(errors="replace")
    status = (path / "run_info.txt").read_text().splitlines()
    if "status=0" not in status or "CUDA graph capture done for training" not in log:
        raise ValueError(f"Missing successful training or graph capture in {path}")
    times: list[float] = []
    for line in log.splitlines():
        match = _STEP.search(line)
        if not match:
            continue
        step, ms, loss = match.groups()
        if int(step) != len(times) + 1 or not math.isfinite(float(loss)) or not 0 < float(ms) < math.inf:
            raise ValueError(f"Invalid training record at step {step} in {path}")
        if re.search(r"number of (?:skipped|nan) iterations:\s*[1-9]", line):
            raise ValueError(f"Skipped or NaN step in {path}")
        times.append(float(ms))
    if len(times) != 10:
        raise ValueError(f"Expected 10 iterations in {path}")
    return times


def _check_kernel(path: Path, nsys: str, *, paired: bool) -> None:
    (report,) = path.glob("*.nsys-rep")
    result = subprocess.run(
        [nsys, "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv", str(report)],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    kernels = set(re.findall(r"Persistent_Multimem_Kernel_warp_(mbarrier|specialization)", result.stdout))
    if kernels != {"mbarrier" if paired else "specialization"}:
        raise ValueError(f"Unexpected warp kernels in {report}: {kernels}")


def summarize(run: Path, *, nsys: str | None, no_sm_margin: bool = False) -> None:
    """Check matched cases and report median iteration time and relative throughput."""
    reference = None
    timings = {}
    # Original 09 archives have only the 8+8 pair. Reject partial sweeps.
    cases = _CASES if any((run / f"{c}-ag0-rs0").exists() for c in _CASES[4:]) else _CASES[:4]
    for case in cases:
        paths = list((run / f"{case}-ag0-rs0").glob("**/node0/launch.json"))
        if len(paths) != 1:
            raise ValueError(f"Expected one node0 launch for {case} in {run}")
        path = paths[0].parent
        meta = json.loads(paths[0].read_text())
        paired = case.startswith("mbarrier-")
        warps = int(case.split("-")[1]) if case in _CASES[2:] else 0
        ctas = int(meta["fsdp_persistent_ctas"])
        command = set(shlex.split((path / "command.txt").read_text()))
        fwd = 0 if no_sm_margin else ctas
        bwd = 2 * fwd if case == "02-overlap" else fwd
        required = {
            "ddp.fsdp3_launch_comm_first=true",
            "ddp.fsdp3_strong_sync=true",
            "model.cuda_graph_impl=full_iteration",
            "model.cuda_graph_warmup_steps=3",
            "profiling.profile_step_start=7",
            "profiling.profile_step_end=8",
            "NCCL_SYM_AG_STMC_PAUSE_CYCLES=0",
            "NCCL_SYM_RS_LDMC_PAUSE_CYCLES=0",
            f"NCCL_MULTIMEM_MBARRIER={int(paired)}",
            f"NVTE_FWD_LAYERNORM_SM_MARGIN={fwd}",
            f"NVTE_BWD_LAYERNORM_SM_MARGIN={bwd}",
        }
        if no_sm_margin:
            required.add("NVTE_EXT_MARGIN_SM=0")
        expected = {
            "fsdp3_ag_warps": warps,
            "fsdp3_rs_warps": warps,
            "fsdp3_warp_mbarrier": str(int(paired)),
            "fsdp3_ag_rs_overlap": case != "01-serial",
        }
        if not required <= command or not expected.items() <= meta.items():
            raise ValueError(f"Unexpected launch settings in {path}")
        common = {k: v for k, v in meta.items() if k not in (*expected, "run_date", "run_name")}
        common["libraries"] = sorted(arg for arg in command if arg.startswith("LD_PRELOAD="))
        if reference is not None and common != reference:
            raise ValueError(f"Unmatched run configuration in {path}")
        reference = common
        if nsys and warps:
            _check_kernel(path, nsys, paired=paired)
        # Multi-node Megatron logs iteration times on the last rank.
        last = path.parent / f"node{int(meta.get('nnodes', 1)) - 1}"
        timings[case] = _times(last if last.is_dir() else path)

    if not nsys:
        _LOG.warning("Log timings only. Pass --nsys PATH to verify the warp kernels in the traces.")
    medians = {case: statistics.median(times[i - 1] for i in _STEPS) for case, times in timings.items()}
    for case, ms in medians.items():
        _LOG.info("%s  steps 5/6/10 median %.1f ms  all steps (ms) %s", case, ms, timings[case])
    for baseline, paired in zip(cases[2::2], cases[3::2], strict=True):
        for case in (*cases[:2], baseline):
            ratio = medians[case] / medians[paired]
            _LOG.info(
                "%s vs %s  throughput %+.2f%%  time reduction %+.2f%%",
                paired,
                case,
                100 * (ratio - 1),
                100 * (1 - 1 / ratio),
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--nsys", help="Nsight Systems executable for the two node0 kernel checks")
    parser.add_argument("--no-sm-margin", action="store_true", help="Require zero RMSNorm and GEMM SM margins")
    args = parser.parse_args()
    summarize(args.run, nsys=args.nsys, no_sm_margin=args.no_sm_margin)
