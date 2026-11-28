# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare and launch native BF16, MXFP8 and NVFP4 GEMMs with FP32 output."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from pathlib import Path

import torch


_FP4_VALUES = (0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6)


def _scaled_operand(
    *, rows: int, k: int, executed_k: int, dtype: str, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dtype == "mxfp8":
        data = torch.randn((rows, executed_k), dtype=torch.bfloat16, device=device)
        if k < executed_k:
            data[:, k:].zero_()
        packed = data.to(torch.float8_e4m3fn)
        sample = packed[-4:].float().cpu()
        block, one, scale_dtype = 32, 0x7F, torch.float8_e8m0fnu
    else:
        data = torch.randint(0, 256, (rows, executed_k // 2), dtype=torch.uint8, device=device)
        if k < executed_k:
            if k % 2:
                data[:, k // 2].bitwise_and_(0x0F)
            data[:, (k + 1) // 2 :].zero_()
        packed = data.view(torch.float4_e2m1fn_x2)
        sample_bytes = data[-4:].cpu()
        codes = torch.stack((sample_bytes & 0x0F, sample_bytes >> 4), dim=-1).flatten(1)
        sample = torch.tensor(_FP4_VALUES, dtype=torch.float32)[codes.long()]
        block, one, scale_dtype = 16, 0x38, torch.float8_e4m3fn

    # Store unit block scales in the cuBLASLt SWIZZLE_32_4_4 layout. Pad each
    # 128-row by 4-block tile with zero bytes beyond the executed matrix.
    blocks = executed_k // block
    row_tiles, col_tiles = (rows + 127) // 128, (blocks + 3) // 4
    scales = torch.zeros((row_tiles * 128, col_tiles * 4), device=device, dtype=torch.uint8)
    scales[:rows, :blocks].fill_(one)
    scales = scales.view(row_tiles, 4, 32, col_tiles, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)
    return packed, scales.view(scale_dtype), sample[:, :k].contiguous()


class Gemm:
    """Keep operands and an FP32 output allocated across warmup and capture."""

    def __init__(self, config: dict, device: torch.device) -> None:
        m, n, k = config["logical_mnk"]
        _, _, executed_k = config["executed_mnk"]
        dtype = config["dtype"]
        torch.manual_seed(0)
        self.output = torch.empty((m, n), dtype=torch.float32, device=device)
        self.device = device
        self._launch: Callable[[], torch.Tensor]
        if dtype == "bf16":
            torch.backends.cuda.preferred_blas_library("cublaslt")
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            a = torch.randn((m, k), dtype=torch.bfloat16, device=device)
            b_rows = torch.randn((n, k), dtype=torch.bfloat16, device=device)
            a_sample, b_sample = a[-4:].float().cpu(), b_rows[-4:].float().cpu()
            b = b_rows.t()

            def bf16() -> torch.Tensor:
                return torch.mm(a, b, out_dtype=torch.float32, out=self.output)

            self._launch = bf16
        else:
            from torch.nn.functional import ScalingType, SwizzleType

            a, a_scales, a_sample = _scaled_operand(rows=m, k=k, executed_k=executed_k, dtype=dtype, device=device)
            b_rows, b_scales, b_sample = _scaled_operand(
                rows=n, k=k, executed_k=executed_k, dtype=dtype, device=device
            )
            b = b_rows.t()
            scales_a, scales_b = [a_scales], [b_scales]
            recipe = [(ScalingType.BlockWise1x32 if dtype == "mxfp8" else ScalingType.BlockWise1x16).value]
            swizzle = [SwizzleType.SWIZZLE_32_4_4.value]

            def scaled() -> torch.Tensor:
                return torch.ops.aten._scaled_mm_v2.out(
                    a, b, scales_a, recipe, swizzle, scales_b, recipe, swizzle, None, torch.float32, out=self.output
                )

            self._launch = scaled

        self._reference = a_sample @ b_sample.t()

    def warmup(self, rounds: int) -> None:
        """Prime the GEMM on the current stream and invalidate its output."""
        for _ in range(rounds):
            self._launch()
        self.output[-4:, -4:].fill_(float("nan"))

    def enqueue(self, index: int) -> None:
        """Label one measured GEMM launch for profiler correlation."""
        with torch.cuda.nvtx.range(f"gemm{index:02d}"):
            self._launch()

    def validate(self) -> None:
        """Compare the sampled FP32 output with a CPU reference."""
        torch.testing.assert_close(self.output[-4:, -4:].cpu(), self._reference, rtol=1e-3, atol=0.05)

    def save_result(self, case_dir: Path, *, nccl_version: str | None = None) -> None:
        """Record the successful output check and actual runtime versions."""
        props = torch.cuda.get_device_properties(self.device)
        result = {
            "output_valid": True,
            "device_name": props.name,
            "device_uuid": str(getattr(props, "uuid", "")),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "nccl_version": nccl_version,
        }
        (case_dir / "gemm.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Run one standalone GEMM case inside the selected profiler."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    case_path = parser.parse_args().case
    config = json.loads(case_path.read_text(encoding="utf-8"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        gemm = Gemm(config, device)
        gemm.warmup(config["warmup"])
        torch.cuda.synchronize(device)
        for index in range(config["gemm_rounds"]):
            gemm.enqueue(index)
        gemm.validate()
    gemm.save_result(case_path.parent)


if __name__ == "__main__":
    main()
