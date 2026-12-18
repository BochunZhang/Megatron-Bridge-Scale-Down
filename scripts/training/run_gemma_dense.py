# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline, random-init Gemma text benchmarks with reduced decoder depth."""

import logging
import os
import sys

import torch
from megatron.core.transformer.enums import AttnBackend
from recipe_runner import apply_cli_overrides, apply_runtime_environment, load_forward_step, run_config

from megatron.bridge.models.gemma import Gemma3ModelProvider, Gemma4DenseProvider
from megatron.bridge.recipes.common import _pretrain_common
from megatron.bridge.recipes.utils.dataset_utils import build_dataset_config
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.config import TokenizerConfig
from megatron.bridge.training.mixed_precision import bf16_mixed


LOG = logging.getLogger(__name__)


def _provider(name):
    common = dict(
        num_layers=8,
        seq_length=4096,
        vocab_size=262144,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
        init_model_with_meta_device=False,
        use_cpu_initialization=False,
        gradient_accumulation_fusion=False,
        disable_parameter_transpose_cache=True,
        bias_activation_fusion=False,
        apply_rope_fusion=False,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="native",
    )
    if name == "gemma3-27b":
        return Gemma3ModelProvider(
            **common,
            # Allow TE to select cuDNN for sliding and global layers on hosts without flash-attn.
            attention_backend=AttnBackend.auto,
            use_te_rng_tracker=True,
            hidden_size=5376,
            ffn_hidden_size=21504,
            kv_channels=128,
            num_attention_heads=32,
            num_query_groups=16,
            window_size=1024,
            softmax_scale=(5376 / 32) ** -0.5,
            rope_scaling_factor=8.0,
        )
    # The first eight layers precede the E4B shared-KV tail. Keep the native
    # Gemma attention implementation (global dim 512), and use TE for GEMMs.
    common.update(
        num_kv_shared_layers=0, use_te_dense_linears=True, masked_softmax_fusion=False, attention_backend=None
    )
    if name == "gemma4-e4b":
        return Gemma4DenseProvider(**common, layer_local_ple=True)
    if name == "gemma4-31b":
        return Gemma4DenseProvider(
            **common,
            hidden_size=5376,
            ffn_hidden_size=21504,
            num_attention_heads=32,
            num_query_groups=16,
            num_global_query_groups=4,
            attention_k_eq_v=True,
            window_size=(1023, 0),
            per_layer_embed_dim=0,
            per_layer_embed_vocab_size=0,
        )
    raise ValueError(name)


def _check_units(models):
    for model in models:
        layers = model.decoder.layers
        if len(layers) != model.config.num_layers:
            raise RuntimeError(f"Expected {model.config.num_layers} decoder layers, got {len(layers)}")
        if getattr(model.config, "layer_local_ple", False):
            weights = [layer.per_layer_embedding.weight for layer in layers]
            if (
                getattr(model, "per_layer_embedding", None) is not None
                or len({id(w) for w in weights}) != len(layers)
                or any(w.shape != (262144, 256) or not w.requires_grad for w in weights)
            ):
                raise RuntimeError("Expected one unshared trainable PLE table per FSDP unit")
            LOG.info("Layer-local PLE: %d separate tables of shape %s", len(weights), weights[0].shape)
    return models


def main() -> None:
    """Launch mock LM pretraining without resolving a gated HF checkpoint."""
    logging.basicConfig(level=logging.INFO)
    cfg = _pretrain_common()
    cfg.mixed_precision = bf16_mixed()
    cfg.model = _provider(sys.argv[1])
    if sys.argv[1] == "gemma3-27b":
        cfg.rng.te_rng_tracker = True
    cfg.tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=cfg.model.vocab_size)
    cfg.dataset = build_dataset_config(cfg, "mock")
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False)
    cfg = apply_runtime_environment(apply_cli_overrides(cfg, sys.argv[2:]))
    if not (
        (cfg.model.num_layers == 8 or (sys.argv[1] == "gemma4-31b" and cfg.model.num_layers == 4))
        and cfg.model.seq_length == 4096
        and cfg.model.cuda_graph_impl == "full_iteration"
        and cfg.ddp.megatron_fsdp_cuda_graph_mode
        and cfg.ddp.use_megatron_fsdp
        and cfg.ddp.data_parallel_sharding_strategy == "optim_grads_params"
        and cfg.ddp.fsdp3_persistent_kernel_rs_ag
        and (not cfg.ddp.fsdp3_ag_rs_overlap or getattr(cfg.ddp, "fsdp3_ag_warps", 0) > 0)
        and cfg.ddp.megatron_fsdp_grad_comm_dtype == torch.bfloat16
    ):
        raise ValueError("Expected Gemma 8L or 31B 4L, 4K serial or warp-specialized persistent FSDP3, BF16 RS and full iteration graphs")
    if sys.argv[1] == "gemma3-27b" and not (cfg.model.use_te_rng_tracker and cfg.rng.te_rng_tracker):
        raise ValueError("Gemma 3 full iteration graphs require the TE RNG tracker")
    if cfg.model.num_layers == 4:
        # Retain one global layer (normally layer 6) so the memory probe exercises both attention paths.
        cfg.model.window_attn_skip_freq = 4
    cfg.model.register_pre_wrap_hook(_check_units)
    dry = os.getenv("GEMMA_VALIDATE_ONLY") == "1"
    run_config(
        config=cfg,
        mode="pretrain",
        step_func=load_forward_step("llm_step", mode="pretrain"),
        dryrun=dry,
        dryrun_world_size=int(os.environ.get("WORLD_SIZE", "4")) if dry else None,
    )


if __name__ == "__main__":
    main()
