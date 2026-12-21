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

"""Qwen-Image 2.1 training entry point for the shared FSDP3 launcher."""

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from megatron.core.tensor_parallel.random import get_all_rng_states, get_cuda_rng_tracker
from megatron.core.transformer.module import GraphableMegatronModule
from megatron.core.transformer.transformer_layer import TransformerLayer

from megatron.bridge.data.base import DatasetBuildContext, DatasetProvider
from megatron.bridge.diffusion.conversion.qwen_image_21 import provider_from_config
from megatron.bridge.diffusion.data.qwen_image_21_mock import QwenImage21MockDataset, mock_flow_loss
from megatron.bridge.recipes.common import _pretrain_common
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.config import TokenizerConfig
from megatron.bridge.training.losses import create_masked_next_token_loss_function
from megatron.bridge.training.mixed_precision import bf16_mixed


class _Unit(TransformerLayer):
    """Expose one whole DiT layer to MCore's TransformerLayer FSDP unit policy."""

    def __init__(self, config, number, block):
        GraphableMegatronModule.__init__(self, config)
        self.layer_number = number
        self.block = block

    def forward(self, x: torch.Tensor, modulation: tuple, freqs: torch.Tensor, plans: list) -> torch.Tensor:
        return self.block(x, modulation, freqs, plans)


def _wrap_layers(models):
    for model in models:
        blocks = model.transformer.transformer_blocks
        for i, (key, layer) in enumerate(list(blocks.named_children()), 1):
            if model.config.fp8:
                from megatron.core.fp8_utils import is_float8tensor

                weights = [p for p in layer.parameters() if p.ndim == 2]
                if not weights or not all(is_float8tensor(p) for p in weights):
                    raise RuntimeError(f"Expected FP8 linear weights for FSDP All-Gather in DiT layer {i}")
            blocks.add_module(key, _Unit(model.config, i, layer))
        if len(list(blocks.children())) != model.config.num_layers:
            raise RuntimeError("Unexpected FSDP layer count")
    return models


@dataclass(kw_only=True)
class _Data(DatasetProvider):
    resolution: int
    seq_length: int
    micro_batch_size: int
    dataloader_type: str = "external"

    def build_datasets(self, context: DatasetBuildContext) -> tuple:
        rank = torch.distributed.get_rank()
        dataset = QwenImage21MockDataset(
            micro_batch_size=self.micro_batch_size,
            text_length=256,
            height=self.resolution,
            width=self.resolution,
            seed=1234 + rank,
        )
        return iter(dataset.dataloader(pin_memory=True)), None, None


class _Step:
    def __init__(self, resolution, *, full_iteration: bool, rerun_config):
        self.full_iteration = full_iteration
        self.check_nan = rerun_config.check_for_nan_in_loss
        self.check_spiky = rerun_config.check_for_spiky_loss
        if full_iteration and (self.check_nan or self.check_spiky):
            raise ValueError("Qwen-Image full_iteration requires check_for_nan_in_loss and check_for_spiky_loss off")
        self.grid = (1, resolution // 16, resolution // 16)
        self.generator = None

    def __call__(self, data_iterator, model):
        if self.generator is None:
            seed = 9234 + torch.distributed.get_rank()
            if self.full_iteration:
                # FullCudaGraphWrapper registers tracked generators before capture.
                # Keep flow noise rank-local and advance it on every replay.
                name = "qwen-image-flow-noise"
                get_cuda_rng_tracker().add(name, seed)
                self.generator = get_all_rng_states()[name]
            else:
                self.generator = torch.Generator(device="cuda").manual_seed(seed)
        loss = mock_flow_loss(
            model, next(data_iterator), grid=self.grid, generator=self.generator, model_dtype=torch.bfloat16
        )
        # Rerun validation branches on a CUDA scalar, even when reruns are disabled.
        return loss, create_masked_next_token_loss_function(
            torch.ones_like(loss),
            check_for_nan_in_loss=self.check_nan,
            check_for_spiky_loss=self.check_spiky,
        )


def main() -> None:
    """Apply the common launcher's overrides to an image-specific Bridge recipe."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
    from recipe_runner import apply_cli_overrides, apply_runtime_environment, run_config

    logging.basicConfig(level=logging.INFO)
    size, layers, mbs = map(int, sys.argv[1:4])
    cfg = _pretrain_common()
    # Resolve the recipe name before OmegaConf applies nested FP8 overrides.
    cfg.mixed_precision = bf16_mixed()
    cfg.model = provider_from_config(
        dict(
            num_attention_heads=32,
            attention_head_dim=128,
            axes_dims_rope=[16, 56, 56],
            num_layers=layers,
            context_in_dim=4096,
            in_channels=64,
            out_channels=64,
            patch_size=1,
            mlp_ratio=3,
            eps=1e-6,
            causal_condition=True,
        ),
        dtype=torch.bfloat16,
    )
    cfg.model.use_cpu_initialization = False
    cfg.model.seq_length = 256 + (size // 16) ** 2
    cfg.dataset = _Data(resolution=size, seq_length=cfg.model.seq_length, micro_batch_size=mbs, num_workers=0)
    cfg.tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128)
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False)
    cfg = apply_runtime_environment(apply_cli_overrides(cfg, sys.argv[4:]))
    if not (
        cfg.ddp.fsdp3_persistent_kernel_rs_ag
        and cfg.ddp.megatron_fsdp_grad_comm_dtype == torch.bfloat16
        and cfg.ddp.use_megatron_fsdp
        and cfg.ddp.data_parallel_sharding_strategy == "optim_grads_params"
    ):
        raise ValueError("Expected persistent FSDP3 with BF16 RS")
    cfg.model.register_pre_wrap_hook(_wrap_layers)
    dry = os.getenv("QWEN_IMAGE_VALIDATE_ONLY") == "1"
    full_iteration = cfg.model.cuda_graph_impl == "full_iteration"
    if full_iteration and (cfg.model.cuda_graph_warmup_steps < 2 or not cfg.ddp.megatron_fsdp_cuda_graph_mode):
        raise ValueError("Persistent full_iteration needs FSDP graph mode and warmup after registration")
    run_config(
        config=cfg,
        mode="pretrain",
        step_func=_Step(size, full_iteration=full_iteration, rerun_config=cfg.rerun_state_machine),
        dryrun=dry,
        dryrun_world_size=int(os.environ.get("WORLD_SIZE", "4")) if dry else None,
    )


if __name__ == "__main__":
    main()
