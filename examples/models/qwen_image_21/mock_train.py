# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Single-GPU synthetic Qwen-Image 2.1 training without a pipeline snapshot."""

import argparse
import logging

import torch

from megatron.bridge.diffusion.conversion.qwen_image_21 import provider_from_config
from megatron.bridge.diffusion.data.qwen_image_21_mock import MOCK_DTYPES, QwenImage21MockDataset, mock_flow_loss
from megatron.bridge.training.model_load_save import temporary_distributed_context


logger = logging.getLogger(__name__)


def main() -> None:
    """Run a small number of full DiT forward, backward and SGD updates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--text-length", type=int, default=256)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--data-dtype", choices=MOCK_DTYPES, default="bf16")
    parser.add_argument("--model-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--layers", type=int, default=32, help="Reduce for a smaller smoke test")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    if min(args.steps, args.layers) <= 0 or args.lr <= 0:
        parser.error("steps, layers and learning rate must be positive")
    logging.basicConfig(level=logging.INFO)
    torch.manual_seed(args.seed)
    # Qwen/Qwen-Image-2.1 transformer/config.json, with optional depth reduction.
    cfg = dict(
        num_attention_heads=32,
        attention_head_dim=128,
        axes_dims_rope=[16, 56, 56],
        num_layers=args.layers,
        context_in_dim=4096,
        in_channels=64,
        out_channels=64,
        patch_size=1,
        mlp_ratio=3,
        eps=1e-6,
        causal_condition=True,
    )
    dataset = QwenImage21MockDataset(
        micro_batch_size=args.micro_batch_size,
        text_length=args.text_length,
        height=args.height,
        width=args.width,
        dtype=MOCK_DTYPES[args.data_dtype],
        seed=args.seed,
    )
    batches = iter(dataset.dataloader(pin_memory=True))
    logger.info(
        "text=%s image=%s data=%s model=%s layers=%d",
        dataset.text_shape,
        dataset.image_shape,
        args.data_dtype,
        args.model_dtype,
        args.layers,
    )
    with temporary_distributed_context(backend="nccl"):
        provider = provider_from_config(cfg, dtype=MOCK_DTYPES[args.model_dtype])
        provider.use_cpu_initialization = False
        provider.finalize()
        model = provider.provide().cuda().train()
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
        generator = torch.Generator(device="cuda").manual_seed(args.seed + 1)
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            loss = mock_flow_loss(model, next(batches), grid=dataset.grid, generator=generator)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            optimizer.step()
            logger.info("step=%d loss=%.6f", step + 1, loss.item())


if __name__ == "__main__":
    main()
