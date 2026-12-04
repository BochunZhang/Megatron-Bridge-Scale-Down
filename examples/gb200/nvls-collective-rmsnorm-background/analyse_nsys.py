# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize NCCL collective and RMSNorm overlap in an Nsight SQLite export."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    shared = Path(__file__).resolve().parent.with_name("nvls-collective-gemm-background")
    raise SystemExit(run_path(str(shared / "analyse_nsys.py"))["main"](compute="rmsnorm"))
