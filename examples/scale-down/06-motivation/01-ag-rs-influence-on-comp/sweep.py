# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the GB200 STMC and LDMC experiment schedule without importing CUDA."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
OLD = ROOT / "examples/scale-down/04-motivation/02-comm-influence-on-kernels"
# v2.32.3-1, SM100, one large registered work, forced STMC / LDMC.
MODEL = {4: (4, 6), 8: (2, 4), 16: (1, 2), 32: (1, 1), 64: (1, 1)}
# Qwen3.5-27B full attention, MBS=TP=CP=1. Non-GEMM shapes give the
# flattened output matrix (rows, columns, 0), including both halves of dFC1.
TOKENS, HIDDEN, FFN = 4096, 5120, 17408
Q_HEADS, Q_GROUPS, HEAD_DIM = 24, 4, 256
Q_WIDTH = Q_HEADS * HEAD_DIM
POINTWISE = {
    "q_copy": (TOKENS, Q_WIDTH, 0),
    "attn_gate": (TOKENS, Q_WIDTH, 0),
    "residual_add": (TOKENS, HIDDEN, 0),
    "swiglu": (TOKENS, FFN, 0),
    "swiglu_bwd": (TOKENS, 2 * FFN, 0),
}
WORKLOADS = {
    "gemm": (TOKENS, FFN, HIDDEN),
    "gemm_dw": (HIDDEN, FFN, TOKENS),
    "gemm_sensitive": (TOKENS, Q_WIDTH, HIDDEN),
    "gemm_sensitive_margin": (TOKENS, Q_WIDTH, HIDDEN),
    "rmsnorm": (TOKENS * Q_HEADS, HEAD_DIM, 0),
    "rmsnorm_hidden": (TOKENS, HIDDEN, 0),
    **POINTWISE,
}
PASSIVE_VARIANTS = {f"{name}_recv_only": name for name in WORKLOADS}
SHAPES = {variant: shape for name, shape in WORKLOADS.items() for variant in (name, f"{name}_recv_only")}
# Exact suite_variants recorded before pointwise operators and before FC2 dW.
LEGACY_TWELVE = [
    variant
    for name in ("gemm", "gemm_dw", "gemm_sensitive", "gemm_sensitive_margin", "rmsnorm", "rmsnorm_hidden")
    for variant in (name, f"{name}_recv_only")
]
LEGACY_TEN = [v for v in LEGACY_TWELVE if not v.startswith("gemm_dw")]
LEGACY_SUITES = (LEGACY_TEN, LEGACY_TWELVE)
MARGIN_BASELINES = {
    "gemm_sensitive_margin": "gemm_sensitive",
    "gemm_sensitive_margin_recv_only": "gemm_sensitive_recv_only",
}
DEFAULT_WARPS = ",".join(map(str, range(16, 0, -1)))


def model_ctas(world: int, full_bytes: int) -> tuple[int, int]:
    """Return expected SM100 STMC and LDMC grid sizes for whole-MiB messages."""
    ag, rs = MODEL[world]
    # v2.32.3-1's 2.5% rule selects fewer LDMC CTAs at 1 MiB. The model
    # point runs NCCL's actual picker and fails capture on any mismatch.
    return ag, ag if full_bytes == 1 << 20 else rs


@dataclass(frozen=True)
class Point:
    """One graph. Warps always describes a single CTA."""

    op: str
    ctas: int
    warps: int
    model: bool

    @property
    def key(self) -> int:
        """Encode a unique integer for the shared Nsys replay reader."""
        return self.ctas * 100 + self.warps


def _numbers(value: str, limit: int) -> list[int]:
    values = [int(x) for x in value.split(",")]
    if len(set(values)) != len(values) or not all(1 <= v <= limit for v in values):
        raise ValueError(f"Expected distinct integers in 1..{limit}, got {value!r}")
    return values


def schedule(args: argparse.Namespace) -> list[Point]:
    """Include the model anchor once, even when the explicit grid contains it."""
    result = [Point("solo", 0, 0, False)]
    warps = _numbers(args.warps, 32)
    for op, default in zip(("ag", "rs"), model_ctas(args.gpu, args.size_mib << 20), strict=True):
        specific = args.ag_cta if op == "ag" else args.rs_cta
        selection = args.cta if specific is None else specific
        counts = [default] if selection == "model" else _numbers(selection, 64)
        if args.op not in ("both", op):
            continue
        if not args.no_model:
            result.append(Point(op, default, 16, True))
        for ctas in counts:
            for w in warps:
                if args.no_model or (ctas, w) != (default, 16):
                    result.append(Point(op, ctas, w, False))
    return result


def configuration(args: argparse.Namespace) -> dict:
    """Keep compute geometry and the margin request constant throughout a sweep."""
    points = schedule(args)
    reserve = max(p.ctas for p in points)
    margin = (args.gemm_margin or reserve) if args.variant in MARGIN_BASELINES else None
    return dict(
        world=args.gpu,
        variant=args.variant,
        suite_variants=list(SHAPES),
        shape=SHAPES[args.variant],
        recv_only=args.variant in PASSIVE_VARIANTS,
        compute_sync="external_event" if args.one_by_one else "back_to_back",
        gemm_margin=margin,
        gemm_sm_target=152 - margin if margin else None,
        rmsnorm_fwd_margin=reserve,
        rmsnorm_bwd_margin=reserve,
        rmsnorm_bwd_executed=False,
        full_bytes=args.size_mib << 20,
        metric_hz=args.metric,
        kernels=args.kernels,
        groups=args.groups,
        warmup=args.warmup,
        replay_timeout=args.replay_timeout,
        points=[asdict(p) for p in points],
        cases=[(p.op, p.key) for p in points],
    )


def arguments() -> argparse.Namespace:
    """Parse the same options at preview and worker startup."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--gpu", type=int, choices=MODEL, required=True)
    parser.add_argument("--variant", choices=SHAPES, required=True)
    parser.add_argument("--op", choices=("both", "ag", "rs"), default="both")
    parser.add_argument("--cta", default="model", help="CTA counts per GPU, default: NCCL model for each direction")
    parser.add_argument("--ag-cta", help="Override --cta for AG")
    parser.add_argument("--rs-cta", help="Override --cta for RS")
    parser.add_argument("--warps", default=DEFAULT_WARPS, help="Warps per CTA, default: 16,15,...,1")
    parser.add_argument("--one-by-one", action="store_true", help="Add external CUDA events between compute calls")
    parser.add_argument("--no-model", action="store_true", help="Only run the explicit grid and solo")
    parser.add_argument("--gemm-margin", type=int, help="SMs reserved in both gemm_sensitive_margin modes")
    parser.add_argument("--size-mib", type=int, default=8192)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--kernels", type=int, default=10)
    parser.add_argument("--metric", type=int, default=100000)
    parser.add_argument("--replay-timeout", type=int, default=120, help="Seconds per graph replay, 0 disables")
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.groups, args.warmup, args.kernels, args.size_mib) < 1 or not 10000 <= args.metric <= 200000:
        parser.error("Expected positive counts and --metric 10000..200000 Hz")
    if args.gemm_margin is not None and not 1 <= args.gemm_margin < 152:
        parser.error("Expected --gemm-margin 1..151")
    if args.replay_timeout < 0:
        parser.error("Expected a non-negative --replay-timeout")
    try:
        points = schedule(args)
    except ValueError as exc:
        parser.error(str(exc))
    # Require actual work in every requested CTA. The scheduler rounds up to 1 KiB cells.
    cells = (args.size_mib << 10) // args.gpu
    for point in points[1:]:
        n = point.ctas
        if (n - 1) * ((cells + n - 1) // n) >= cells:
            parser.error(f"Shard too small for {n} active CTAs. Increase --size-mib")
    return args


if __name__ == "__main__":
    if sys.argv[1:] == ["--list-variants"]:
        sys.stdout.write(" ".join(SHAPES) + "\n")
        sys.exit(0)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.getLogger(__name__)
    args = arguments()
    cfg = configuration(args)
    log.info(
        "DP%d %s %s solo + %d graphs  GEMM margin=%s  RMSNorm margin=%d  rank0 passive=%s  compute_sync=%s",
        args.gpu,
        args.variant,
        cfg["shape"],
        len(cfg["points"]) - 1,
        cfg["gemm_margin"],
        cfg["rmsnorm_fwd_margin"],
        cfg["recv_only"],
        cfg["compute_sync"],
    )
    for op in ("ag", "rs"):
        labels = [
            f"{p.ctas}x{p.warps}={p.ctas * p.warps}{'*' if p.model else ''}" for p in schedule(args) if p.op == op
        ]
        if labels:
            log.info("%s CTA x warps/CTA = total (* model)  %s", op.upper(), " ".join(labels))
