# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the H800 persistent bitmap probe's offline timing analysis."""

import runpy
from pathlib import Path


def test_resume_invariant_to_timer_origin() -> None:
    """Moving all device timers by a large common epoch must preserve sub-microsecond differences."""
    root = Path(__file__).resolve().parents[4]
    trial = runpy.run_path(str(root / "examples/scale-down/05-design/nccl-persistent-search/h800-bitmap/analyze.py"))[
        "trial"
    ]

    def sample(origin: int) -> dict:
        return trial(
            [
                dict(
                    rank=i // 16,
                    warp=i % 16,
                    mode="poll",
                    jitter=10000,
                    set_ns=origin,
                    set_return_ns=origin + 32,
                    all_ack_ns=origin + 1024,
                    clear_ns=origin + 27008,
                    clear_return_ns=origin + 27040,
                    first_ns=origin - 128,
                    last_ns=origin + 64,
                    seen_ns=origin + 512,
                    resume_ns=origin + 27136,
                    next_ns=origin + 27232 + (64 if i == 127 else 0),
                    pre_lo=0,
                    pre_hi=0,
                    post_lo=0,
                    post_hi=0,
                    checkpoint=4,
                    resumed_tile=4,
                    total=2048,
                    completed=2048,
                )
                for i in range(128)
            ]
        )

    assert sample(1024)["resume_ns"] == sample(1_800_000_000_000_000_000)["resume_ns"] == 288
