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

"""Synthetic pre-encoded text and clean image latents for DiT-only training."""

from collections.abc import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


MOCK_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class QwenImage21MockDataset(IterableDataset):
    """Infinite stream of already batched text features and image latents."""

    def __init__(
        self,
        *,
        micro_batch_size: int,
        text_length: int,
        height: int,
        width: int,
        dtype: torch.dtype = torch.bfloat16,
        seed: int = 1234,
        text_dim: int = 4096,
        latent_channels: int = 64,
    ):
        super().__init__()
        if min(micro_batch_size, text_length, height, width, text_dim, latent_channels) <= 0:
            raise ValueError("Batch size, sequence lengths and feature dimensions must be positive")
        if height % 32 or width % 32:
            raise ValueError("Image height and width must be multiples of 32 pixels")
        if dtype not in MOCK_DTYPES.values():
            raise ValueError("Mock tokens require BF16, FP16 or FP32")
        self.grid = (1, height // 16, width // 16)
        self.text_shape = (micro_batch_size, text_length, text_dim)
        self.image_shape = (micro_batch_size, self.grid[1] * self.grid[2], latent_channels)
        self.dtype = dtype
        self.seed = seed

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        """Use independent worker streams without touching the model RNG."""
        worker = get_worker_info()
        generator = torch.Generator().manual_seed(self.seed + (worker.id if worker else 0))
        while True:
            yield {
                "text": torch.randn(self.text_shape, dtype=self.dtype, generator=generator, device="cpu"),
                "image": torch.randn(self.image_shape, dtype=self.dtype, generator=generator, device="cpu"),
            }

    def dataloader(self, *, num_workers: int = 0, pin_memory: bool = False) -> DataLoader:
        """Avoid a second batch dimension and keep the iterator seed local."""
        return DataLoader(
            self,
            batch_size=None,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=torch.Generator().manual_seed(self.seed),
        )


def mock_flow_loss(
    model: nn.Module,
    batch: dict[str, Tensor],
    *,
    grid: tuple[int, int, int],
    generator: torch.Generator,
    model_dtype: torch.dtype | None = None,
) -> Tensor:
    """Compute FP32 velocity MSE over target tokens using uniform times and Gaussian noise."""
    dtype = model_dtype or next(model.parameters()).dtype
    clean = batch["image"].to(device=generator.device, dtype=torch.float32, non_blocking=True)
    text = batch["text"].to(device=generator.device, dtype=dtype, non_blocking=True)
    if clean.shape[1] != grid[1] * grid[2] or grid[0] != 1:
        raise ValueError("Latent sequence length must match the still-image grid")
    time = torch.rand(clean.size(0), device=generator.device, dtype=torch.float32, generator=generator)
    noise = torch.randn(clean.shape, device=generator.device, dtype=torch.float32, generator=generator)
    noisy = torch.lerp(clean, noise, time[:, None, None])
    prediction = model(
        hidden_states=noisy.to(dtype),
        encoder_hidden_states=text,
        timestep=time,
        img_shapes=[[grid] for _ in range(clean.size(0))],
    )
    return F.mse_loss(prediction[:, -clean.size(1) :].float(), noise - clean)
