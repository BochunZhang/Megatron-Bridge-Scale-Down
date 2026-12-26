# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared operator shapes and run identities for the rank 0 pause experiment."""

# GEMM uses M, N, K. RMSNorm uses rows, width, 0, as in experiment 02.
SHAPES = {
    "gemm": (4096, 17408, 5120),
    "gemm_with_margin": (4096, 17408, 5120),
    "gemm_more_wave": (4096, 6144, 5120),
    "gemm_more_wave_with_margin": (4096, 6144, 5120),
    "rmsnorm": (98304, 256, 0),
    "rmsnorm_hidden": (4096, 5120, 0),
}
NCCL_DIR = "nccl/nccl-2.32.3-persistent-multimem-ag-rs-v5-after-stg"
SM_COUNTS = {"gb200": 152, "h800": 132}
CE_GRANULARITY_BYTES = 1 << 20


def report_name(cfg: dict) -> str:
    """Return the Nsys filename for a validated experiment, including its base SM cycles."""
    platform = cfg.get("platform", "gb200")
    base = cfg["base_pause"]
    rank = cfg.get("pause_rank", 0)
    if type(base) is not int or not 0 <= base <= 0xFFFFFFFF or type(rank) is not int or rank < 0:
        raise ValueError("Invalid pause settings for Nsys report")
    suffix = f"-pause-rank-{rank}" if rank else ""
    if cfg.get("sync_only"):
        suffix += "-sync-only"
    workload = cfg["experiment"].removeprefix("rank0-")
    return f"{platform}-rank0-pause-{workload}-base-pause-{base}{suffix}.nsys-rep"


def experiment_identity(cfg: dict) -> tuple[str, tuple[str, ...]]:
    """Validate the report name against the operator, including legacy AG/RS GEMM runs."""
    if cfg.get("platform", "gb200") not in SM_COUNTS:
        raise ValueError("Unknown GPU platform")
    variant = cfg.get("variant", "gemm")
    if variant in SHAPES:
        for directions in (("ag",), ("rs",), ("ag", "rs")):
            if cfg.get("experiment") == f"rank0-{'-'.join(directions)}-{variant}":
                if "nsys_report" in cfg and cfg["nsys_report"] != report_name(cfg):
                    raise ValueError("Nsys report name disagrees with the experiment or pause settings")
                return variant, directions
    raise ValueError(f"Unexpected experiment {cfg.get('experiment')} for {variant}")


def gemm_margin(variant: str) -> str | None:
    """Return the TE environment value expected before importing Transformer Engine."""
    return "1" if variant in ("gemm_with_margin", "gemm_more_wave_with_margin") else None
