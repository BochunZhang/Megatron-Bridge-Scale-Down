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

"""Megatron-Core Transformer Engine operators for the Qwen-Image DiT."""

from contextlib import AbstractContextManager
from copy import copy

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEDotProductAttention,
    TELinear,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig
from torch import Tensor, nn


class _Attention(TEDotProductAttention):
    def __init__(self, config, layer_number, mode):
        mask = AttnMaskType[mode]
        super().__init__(
            config=config,
            layer_number=layer_number,
            attn_mask_type=mask,
            attention_type="self" if mode == "causal" else "cross",
            attention_dropout=0.0,
        )
        self.mode = mask

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return super().forward(q, k, v, attention_mask=None, attn_mask_type=self.mode)


class QwenImage21TEOps:
    """Build TE operators using the current Megatron tensor-parallel process group."""

    def __init__(self, config: TransformerConfig):
        self.config = config

    def layer_context(self, index: int, *, is_init: bool) -> AbstractContextManager:
        """Quantize DiT weights and run each block with the configured DPA precision."""
        return get_fp8_context(self.config, index, is_init=is_init)

    def attention(self, layer_number: int, mode: str) -> nn.Module:
        """Keep a separate TE window configuration per mask type."""
        return _Attention(self.config, layer_number, mode)

    def linear(self, n: int, m: int) -> nn.Module:
        """Use replicated projections outside the TP transformer stack."""
        return TELinear(
            n,
            m,
            config=self.config,
            parallel_mode="duplicated",
            init_method=self.config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
        )

    def column(self, n: int, m: int) -> nn.Module:
        """Shard interleaved QKV by head."""
        return TEColumnParallelLinear(
            n,
            m,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="qkv",
        )

    def row(self, n: int, m: int) -> nn.Module:
        """Reduce the output projection across TP ranks."""
        return TERowParallelLinear(
            n,
            m,
            config=self.config,
            init_method=self.config.output_layer_init_method,
            input_is_parallel=True,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="proj",
        )

    def norm(self, dim: int, *, zero_centered: bool = False) -> nn.Module:
        """Only the encoder input stores gamma minus one."""
        cfg = copy(self.config)
        cfg.normalization = "RMSNorm"
        cfg.layernorm_zero_centered_gamma = zero_centered
        return TENorm(cfg, dim, eps=cfg.layernorm_epsilon)

    def mlp(self) -> nn.Module:
        """Let MCore handle gate/up sharding and checkpoint resharding."""
        return MLP(
            config=self.config,
            ffn_hidden_size=self.config.ffn_hidden_size,
            submodules=MLPSubmodules(linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear),
        )
