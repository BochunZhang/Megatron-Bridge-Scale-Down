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

"""Import Qwen-Image 2.1 Diffusers and Transformers components as separate Bridge checkpoints."""

from dataclasses import dataclass, field
from pathlib import Path

import torch
from megatron.core.enums import ModelType
from megatron.core.transformer.module import MegatronModule

from megatron.bridge.diffusion.conversion.qwen_image_21_weights import load_weights, read_config
from megatron.bridge.diffusion.models.qwen_image_21 import QwenImage21DiT
from megatron.bridge.diffusion.models.qwen_image_21_te import QwenImage21TEOps
from megatron.bridge.models.model_provider import ModelProviderMixin
from megatron.bridge.models.transformer_config import TransformerConfig
from megatron.bridge.training.model_load_save import save_megatron_model, temporary_distributed_context


class QwenImage21Model(MegatronModule):
    """Megatron DiT with TP-sharded attention and SwiGLU."""

    def __init__(self, config: "QwenImage21Provider"):
        super().__init__(config)
        self.model_type = ModelType.encoder_or_decoder
        self.pre_process = self.post_process = True
        self.share_embeddings_and_output_weights = False
        self.transformer = QwenImage21DiT(config.dit_config, QwenImage21TEOps(config))

    def set_input_tensor(self, input_tensor: torch.Tensor | list[torch.Tensor | None] | None) -> None:
        """Accept an empty single-stage input."""
        if input_tensor is not None and not (isinstance(input_tensor, list) and all(x is None for x in input_tensor)):
            raise ValueError("Pipeline parallelism is not implemented")

    def forward(self, *args, **kwargs) -> torch.Tensor:
        """Return predictions for the joint sequence."""
        return self.transformer(*args, **kwargs)


@dataclass
class QwenImage21Provider(TransformerConfig, ModelProviderMixin[QwenImage21Model]):
    """Construct the DiT from saved metadata or a Diffusers configuration dictionary."""

    dit_config: dict = field(default_factory=dict)
    seq_length: int | None = None
    vocab_size: int | None = None
    # Bridge's first-step memory report pads the NullTokenizer vocabulary.
    make_vocab_size_divisible_by: int = 1
    should_pad_vocab: bool = False
    share_embeddings_and_output_weights: bool = False

    def _get_num_floating_point_operations(self, batch_size: int) -> int:
        # Transformer matmuls for fixed 256-token prompts, including backward.
        s, h = self.seq_length, self.hidden_size
        pairs = 256 * 257 // 2 + (s - 256) * s
        return 6 * batch_size * self.num_layers * (s * (4 * h * h + 3 * h * self.ffn_hidden_size) + 2 * h * pairs)

    def provide(
        self, pre_process: bool | None = None, post_process: bool | None = None, vp_stage: int | None = None
    ) -> QwenImage21Model:
        """Build a native model using the active Megatron TP group."""
        if (
            self.pipeline_model_parallel_size != 1
            or self.context_parallel_size != 1
            or self.sequence_parallel
            or self.virtual_pipeline_model_parallel_size is not None
            or vp_stage is not None
        ):
            raise ValueError("Qwen-Image 2.1 requires PP=CP=1, SP off and no virtual pipeline")
        if (
            self.num_attention_heads % self.tensor_model_parallel_size
            or self.ffn_hidden_size % self.tensor_model_parallel_size
        ):
            raise ValueError("TP must divide both heads and FFN width")
        return QwenImage21Model(self)


def provider_from_config(cfg: dict, *, dtype: torch.dtype) -> QwenImage21Provider:
    """Build an unfinalized provider for random initialization or checkpoint import."""
    hidden = cfg["num_attention_heads"] * cfg["attention_head_dim"]
    return QwenImage21Provider(
        dit_config=cfg,
        num_layers=cfg["num_layers"],
        hidden_size=hidden,
        num_attention_heads=cfg["num_attention_heads"],
        kv_channels=cfg["attention_head_dim"],
        num_query_groups=cfg["num_attention_heads"],
        ffn_hidden_size=hidden * cfg["mlp_ratio"],
        layernorm_epsilon=cfg["eps"],
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        bias_activation_fusion=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        qk_layernorm=True,
        params_dtype=dtype,
        bf16=dtype == torch.bfloat16,
        use_cpu_initialization=True,
        gradient_accumulation_fusion=False,
    )


def import_transformer(source: Path, destination: Path, *, dtype: torch.dtype) -> None:
    """Save a single-rank checkpoint with MCore TP shard metadata."""
    provider = provider_from_config(read_config(source), dtype=dtype)
    provider.perform_initialization = False
    provider.finalize()
    with temporary_distributed_context():
        model = provider.provide()
        load_weights(model.transformer, source)
        save_megatron_model([model], destination, ckpt_format="torch_dist")


def import_text_encoder(source: Path, destination: Path) -> None:
    """Convert Qwen3-VL with tokenizer metadata from the pipeline's separate processor directory."""
    from megatron.bridge import AutoBridge

    bridge = AutoBridge.from_hf_pretrained(str(source / "text_encoder"))
    models = bridge.to_megatron_model(wrap_with_ddp=False, use_cpu_initialization=True)
    bridge.save_megatron_model(models, destination, hf_tokenizer_path=str(source / "processor"))
