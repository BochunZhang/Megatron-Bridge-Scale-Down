# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Verify one numbered case's runtime policy and per-step loss against its reference."""

import argparse
import json
import logging
import math
import re
import sys
from pathlib import Path
from statistics import median


_LOG = logging.getLogger(__name__)
_LOSS = re.compile(r"iteration\s+(\d+)\s*/[^\r\n]*?\blm loss:\s*([\d.eE+-]+)")
_TIMING = re.compile(r"iteration\s+(\d+)\s*/[^\r\n]*?elapsed time per iteration \(ms\):\s*([\d.eE+-]+)")
_HOST_PEAK = re.compile(r"LAYER_BY_LAYER_PEAK_RSS rank=(\d+) bytes=(\d+)")
_PREFIX = "LAYER_BY_LAYER_RESULT "
_POLICIES = {
    "activation_policy": "lazy",
    "recompute": "full",
    "recompute_group_size": 1,
    "weight_cast": "offline",
    "copy_chunk_bytes": 4 * 1024**2,
    "fsdp_nvme_backend": "native",
}
_EXPLICIT_POLICIES = {
    "copy_priority_backend": str,
    "gpu_optimizer_layers": int,
    "gpu_optimizer_embedding": lambda value: {"true": True, "false": False}[value],
    "prefetch_nvme_groups": lambda value: {"true": True, "false": False}[value],
}
_GEOMETRY = (
    "model_type",
    "num_layers",
    "seq_length",
    "micro_batch_size",
    "global_batch_size",
    "data_parallel_size",
    "train_iters",
    "tiny",
)
_GRAPH_MATCH = (
    "parameter_tier",
    "activation_tier",
    "activation_nvme_backend",
    "optimizer_tier",
    "optimizer_backend",
    "overlap_cpu_optimizer",
    "recipe_overrides",
)


def _expected_policies(launch):
    policies = {
        **_POLICIES,
        "activation_nvme_backend": launch["activation_nvme_backend"],
        "fsdp_nvme_optimizer_only": launch["optimizer_tier"] == "nvme" and launch["parameter_tier"] != "nvme",
        "fsdp_layer_by_layer_overlap_cpu_optimizer": launch["overlap_cpu_optimizer"],
    }
    for override in launch["recipe_overrides"]:
        key, _, value = override.partition("=")
        if key.startswith("layer_by_layer."):
            policy = key.removeprefix("layer_by_layer.")
            if policy in _POLICIES:
                policies[policy] = int(value) if isinstance(_POLICIES[policy], int) else value
            elif policy in _EXPLICIT_POLICIES:
                policies[policy] = _EXPLICIT_POLICIES[policy](value)
        elif key == "model.recompute_modules":
            policies["recompute_modules"] = [name.strip() for name in value.strip("[]").split(",")]
    if policies["weight_cast"] == "post_step":
        policies["weight_cast"] = "offline"
    return policies


def _case_losses(case, launch):
    name = case.parent.parent.name
    text = (case / "train.log").read_text(encoding="utf-8")
    records = [json.loads(line.split(_PREFIX, 1)[1]) for line in text.splitlines() if _PREFIX in line]
    if len(records) != 1:
        raise ValueError(f"{name}: expected one runtime result, found {len(records)}")
    actual = records[0]
    expected = _expected_policies(launch)
    wrong = {key: (actual.get(key), value) for key, value in expected.items() if actual.get(key) != value}
    if wrong:
        raise ValueError(f"{name}: observed and expected policies differ: {wrong}")
    points = [(int(step), float(loss)) for step, loss in _LOSS.findall(text)]
    if [step for step, _ in points] != list(range(1, launch["train_iters"] + 1)) or any(
        not math.isfinite(loss) for _, loss in points
    ):
        raise ValueError(f"{name}: expected one finite loss per optimizer step, found {points}")
    return [loss for _, loss in points]


def _launch(case):
    return json.loads((case / "launch.json").read_text(encoding="utf-8"))


def _write_throughput(case: Path, launch: dict) -> None:
    log = (case / "train.log").read_text(encoding="utf-8")
    timings = [(int(step), float(ms)) for step, ms in _TIMING.findall(log)]
    steps = launch["train_iters"]
    if [step for step, _ in timings] != list(range(1, steps + 1)) or any(
        not math.isfinite(ms) or ms <= 0 for _, ms in timings
    ):
        raise ValueError("Expected one positive training time per iteration.")
    warmup = 4 if launch["cuda_graph_level"] else min(3, steps - 1)
    measured = timings[warmup:]
    tokens = launch["global_batch_size"] * launch["seq_length"]
    median_ms = median(ms for _, ms in measured)
    throughput = tokens * 1000 / median_ms
    rank_peaks = {}
    for log_path in sorted(case.parent.glob("node*/train.log")):
        peaks = _HOST_PEAK.findall(log_path.read_text(encoding="utf-8"))
        if peaks:
            rank_peaks[log_path.parent.name] = {rank: int(size) for rank, size in peaks}
    evidence = {
        "samples_per_rank": launch["global_batch_size"] // launch["data_parallel_size"],
        "global_batch_size": launch["global_batch_size"],
        "tokens_per_step": tokens,
        "warmup_steps": warmup,
        "step_ms": dict(measured),
        "median_step_ms": median_ms,
        "median_tokens_per_second": throughput,
        "median_tokens_per_second_per_gpu": throughput / launch["data_parallel_size"],
        "best_step_tokens_per_second": tokens * 1000 / min(ms for _, ms in measured),
        "peak_rss_bytes_by_node_and_rank": rank_peaks,
    }
    (case / "throughput.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    _LOG.info("Steady-state median %.2f ms/step, %.0f tokens/s", median_ms, throughput)


def main():
    """Check configuration and write parity evidence on success."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--reference", required=True, help="sibling case name, or '-' for a reference itself")
    parser.add_argument("--reference-dir", type=Path, help="resolved reference result directory")
    parser.add_argument("--loss-atol", type=float, required=True)
    parser.add_argument("--loss-rtol", type=float, required=True)
    parser.add_argument("--measure-throughput", action="store_true")
    args = parser.parse_args()
    try:
        if any(not math.isfinite(value) or value < 0 for value in (args.loss_atol, args.loss_rtol)):
            raise ValueError("loss tolerances must be finite and nonnegative")
        launch = _launch(args.case)
        losses = _case_losses(args.case, launch)
        paired_losses = None
        delta = None
        if args.reference != "-":
            reference = args.reference_dir or args.case.parents[2] / args.reference / args.case.parent.name / args.case.name
            if not (reference / "case_passed").is_file():
                raise ValueError(f"reference is incomplete: {reference}")
            reference_launch = _launch(reference)
            if any(launch[key] != reference_launch[key] for key in _GEOMETRY):
                raise ValueError(f"reference workload differs: {reference}")
            if launch.get("cuda_graph_level") and (
                reference_launch.get("cuda_graph_level", 0)
                or any(launch[key] != reference_launch[key] for key in _GRAPH_MATCH)
            ):
                raise ValueError(f"CUDA Graph case requires a matched eager reference: {reference}")
            paired_losses = _case_losses(reference, reference_launch)
            differences = [abs(loss - ref) for loss, ref in zip(losses, paired_losses, strict=True)]
            delta = max(differences)
            for step, (difference, ref) in enumerate(zip(differences, paired_losses, strict=True), start=1):
                if difference > args.loss_atol + args.loss_rtol * abs(ref):
                    raise ValueError(f"loss differs from {args.reference} at step {step}; max delta {delta:.6g}")
        evidence = {
            "case": args.case.parent.parent.name,
            "reference": None if args.reference == "-" else args.reference,
            "max_abs_loss_delta": delta,
            "loss_atol": args.loss_atol,
            "loss_rtol": args.loss_rtol,
            "losses": losses,
            "reference_losses": paired_losses,
        }
        (args.case / "parity.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        if args.measure_throughput:
            if launch["profile"] != "none":
                raise ValueError("Throughput requires a run without profiling.")
            _write_throughput(args.case, launch)
    except (OSError, KeyError, ValueError) as error:
        _LOG.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
