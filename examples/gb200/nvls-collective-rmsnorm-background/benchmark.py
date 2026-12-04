# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run symmetric NCCL collectives and BF16 RMSNorm in lockstep."""

import sys
from pathlib import Path


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nvls-collective-gemm-background"))
    from benchmark import main

    main(compute_name="rmsnorm")
