# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen 27B BF16 layer GEMMs for the H800 placeholder experiment."""

import inspect
import logging
from importlib import import_module

import torch
import triton
import triton.language as tl


@triton.jit
def _q27_tile_gemm(X, W, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                   XM: tl.constexpr, XK: tl.constexpr, WK: tl.constexpr, WN: tl.constexpr,
                   ADD: tl.constexpr):
    # Exactly one 128 x 128 output tile per CTA. Group rows for L2 reuse.
    pid = tl.program_id(0)
    group = 8 * (N // 128)
    first = pid // group * 8
    rows = min(M // 128 - first, 8)
    m = (first + pid % group % rows) * 128 + tl.arange(0, 128)
    n = (pid % group // rows) * 128 + tl.arange(0, 128)
    k = tl.arange(0, 64)
    acc = tl.zeros((128, 128), tl.float32)
    for i in range(K // 64):
        x = tl.load(X + m[:, None] * XM + (i * 64 + k[None, :]) * XK)
        w = tl.load(W + (i * 64 + k[:, None]) * WK + n[None, :] * WN)
        acc = tl.dot(x, w, acc)
    dest = Y + m[:, None] * N + n[None, :]
    if ADD:
        acc += tl.load(dest).to(tl.float32)
    tl.store(dest, acc)


def _run(x, w, y, add):
    m, k = x.shape
    n = w.shape[1]
    if k != w.shape[0] or m % 128 or n % 128 or k % 64 or y.shape != (m, n) or not y.is_contiguous():
        raise ValueError("Unsupported Qwen tile or output layout")
    _q27_tile_gemm[(m // 128 * (n // 128),)](
        x, w, y, m, n, k, *x.stride(), *w.stride(), add, num_warps=4, num_stages=3
    )


def install() -> None:
    """Replace only BF16 decoder projections on the TE linear paths."""
    for module_name in ("linear", "layernorm_linear"):
        module = import_module(f"transformer_engine.pytorch.module.{module_name}")
        module.general_gemm = _wrap(module.general_gemm)


def _wrap(original):
    signature = inspect.signature(original)
    checked = set()

    def gemm(*args, **kwargs):
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        p = call.arguments
        a, b = p["A"], p["B"]
        # Leave the vocabulary projection and any unrelated GEMMs unchanged.
        if max(*a.shape, *b.shape) > 34816:
            return original(*args, **kwargs)
        if any(p[key] is not None for key in ("quantization_params", "bias", "ub", "extra_output", "gelu_in")):
            raise ValueError("Unsupported fused GEMM")
        layout = p["layout"]
        if layout not in ("TN", "NN", "NT") or p["gelu"] or p["alpha"] != 1 or p["beta"] is not None:
            raise ValueError("Unexpected GEMM layout or scaling")
        if a.dtype != torch.bfloat16 or b.dtype != a.dtype:
            raise ValueError("Expected BF16 matrices")
        leading = b.shape[:-1]
        a = a.view(-1, a.shape[-1])
        b = b.view(-1, b.shape[-1])
        x = b.T if layout == "NT" else b
        w = a.T if layout == "TN" else a
        out = p["out"]
        if out is None:
            if p["accumulate"]:
                raise ValueError("Missing gradient destination")
            out = torch.empty((x.shape[0], w.shape[1]), device=a.device, dtype=p["out_dtype"] or a.dtype)
        if out.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Unexpected destination dtype")
        result = out
        out = out.view(-1, w.shape[1])
        key = (layout, tuple(x.shape), tuple(w.shape), out.dtype, p["accumulate"])
        # Validate a small output slice on the first warmup call for each shape.
        validate = key not in checked
        if validate:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Missing GEMM warmup")
            reference = x[:16].float() @ w[:, :16].float()
            if p["accumulate"]:
                reference += out[:16, :16].float()
        _run(x, w, out, p["accumulate"])
        if validate:
            # Queue the error check without synchronizing a live placeholder stream.
            actual = out[:16, :16].float()
            torch._assert_async(torch.isclose(actual, reference, atol=0.005, rtol=0.01).all(), str(key))
            checked.add(key)
            logging.getLogger(__name__).warning("Q27 tile GEMM check queued %s", key)
        if layout != "NT" and p["out"] is None:
            result = out.view(*leading, w.shape[1])
        return result, None, None, None

    return gemm
