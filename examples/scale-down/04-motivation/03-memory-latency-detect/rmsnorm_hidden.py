# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5-27B residual-stream RMSNorm for the latency experiment."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import torch


SHAPE = (4096, 5120, 0)  # M, N, unused K in the 02 workload convention.


def build(
    count: int, device: torch.device, *, margin: int
) -> tuple[tuple[int, int, int], list[Callable], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Build independent BF16 forward calls and FP32 references before graph capture."""
    import torch
    import transformer_engine_torch as tex

    m, n, _ = SHAPE
    calls, checks = [], []
    for _ in range(count):
        x = torch.randn((m, n), dtype=torch.bfloat16, device=device)
        y = torch.empty_like(x)
        # As in Q RMSNorm, zero-centered gamma makes the effective scale 1.
        weight = torch.zeros(n, dtype=x.dtype, device=device)
        calls.append(partial(tex.rmsnorm_fwd, x, weight, 1e-6, y, None, tex.DType.kBFloat16, margin, True))
        rows = x[:8].float()
        ref = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + 1e-6)
        checks.append((y[:8], ref.to(y.dtype)))
    return SHAPE, calls, checks
