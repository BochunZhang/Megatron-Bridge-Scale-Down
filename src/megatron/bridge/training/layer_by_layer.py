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

"""Configure and report Megatron-FSDP layer-by-layer training."""

import json
import logging
import math
import resource
import sys
from typing import Literal

import torch
from megatron.core.optimizer import MegatronOptimizer
from torch import distributed as dist

from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.training.config import ConfigContainer


logger = logging.getLogger(__name__)


def _normalize_tier(value: object, field_name: str, *, legacy_suffix: str = "") -> Literal["gpu", "cpu", "nvme"]:
    tier = value.removesuffix(legacy_suffix) if isinstance(value, str) else None
    if tier == "gpu" or tier == "cpu" or tier == "nvme":
        return tier
    raise ValueError(f"Layer-by-layer {field_name} must be gpu, cpu, or nvme, got {value!r}.")


def _canonical_weight_cast(value: str) -> str:
    return "offline" if value == "post_step" else value


def configure_layer_by_layer(config: ConfigContainer) -> None:
    """Enable the native schedule and configure Megatron-FSDP storage tiers."""
    offload = config.layer_by_layer
    assert offload is not None
    graph_level = offload.cuda_graph_level
    if type(graph_level) is not int or graph_level not in (0, 1, 2, 3):
        raise ValueError("Layer-by-layer CUDA graph level must be 0, 1, 2 or 3.")
    offload.parameter_tier = _normalize_tier(offload.parameter_tier, "parameter_tier", legacy_suffix="_param")
    offload.activation_tier = _normalize_tier(offload.activation_tier, "activation_tier", legacy_suffix="_act")
    offload.optimizer_tier = (
        offload.parameter_tier
        if offload.optimizer_tier is None
        else _normalize_tier(offload.optimizer_tier, "optimizer_tier")
    )
    nvme_parameters = offload.parameter_tier == "nvme"
    nvme_activations = offload.activation_tier == "nvme"
    nvme_optimizer = offload.optimizer_tier == "nvme"
    nvme_optimizer_only = nvme_optimizer and not nvme_parameters
    if nvme_parameters and offload.optimizer_tier == "gpu":
        raise ValueError("Layer-by-layer NVMe parameters require the CPU or NVMe optimizer tier.")
    if (nvme_parameters or nvme_activations or nvme_optimizer) and not offload.nvme_dir:
        raise ValueError("Layer-by-layer NVMe requires layer_by_layer.nvme_dir.")
    if offload.gradient_checkpoint_tier not in ("gpu", "cpu", "nvme"):
        raise ValueError("Layer-by-layer gradient_checkpoint_tier must be gpu, cpu, or nvme.")
    if offload.gradient_checkpoint_tier != "cpu" and not offload.grouped_training:
        raise ValueError("Changing the gradient checkpoint tier requires grouped layer-by-layer training.")
    nvme_gradient_checkpoints = offload.gradient_checkpoint_tier == "nvme"
    if nvme_gradient_checkpoints and not nvme_activations:
        raise ValueError("NVMe gradient checkpoints require NVMe activations.")
    if offload.activation_nvme_backend not in ("native", "deepspeed", "rdma"):
        raise ValueError("Layer-by-layer activation_nvme_backend must be native, deepspeed or rdma.")
    if offload.activation_nvme_backend != "native" and not nvme_activations:
        raise ValueError("Layer-by-layer SSD activation backends require activation_tier=nvme.")
    if offload.grouped_training and offload.activation_nvme_backend != "native":
        raise ValueError("Grouped layer-by-layer training requires native I/O for NVMe activations.")
    if offload.fsdp_nvme_backend not in ("native", "rdma") or (
        offload.fsdp_nvme_backend == "rdma" and not (nvme_parameters or nvme_optimizer)
    ):
        raise ValueError("Layer-by-layer RDMA FSDP swap requires NVMe weights or optimizer state.")
    if offload.activation_policy not in ("lazy", "greedy") or (
        offload.activation_policy == "greedy" and offload.activation_tier == "gpu"
    ):
        raise ValueError("Greedy activation offload requires a CPU or SSD activation tier.")
    if offload.recompute not in ("full", "attention", "mlp", "attention-mlp", "selective") or not (
        offload.recompute_group_size == 1 or (offload.recompute == "full" and offload.recompute_group_size > 1)
    ):
        raise ValueError("Grouped layer-by-layer recompute requires full recompute and a positive group size.")
    if offload.prefetch_nvme_groups and (
        not nvme_activations
        or offload.activation_nvme_backend != "native"
        or offload.recompute_group_size <= 1
        or graph_level not in (0, 2)
    ):
        raise ValueError("Checkpoint group read-ahead requires grouped recompute with native NVMe and Graph L0 or L2.")
    if offload.grouped_training and offload.prefetch_nvme_groups:
        raise ValueError("Grouped training uses per-microbatch activation prefetch. Disable prefetch_nvme_groups.")
    offload.weight_cast = _canonical_weight_cast(offload.weight_cast)
    if offload.weight_cast not in ("offline", "online") or offload.copy_chunk_bytes < 0:
        raise ValueError("Layer-by-layer requires a valid cast policy and non-negative copy chunk size.")
    if offload.copy_priority_backend not in (None, "cpu", "gpu"):
        raise ValueError("The layer-by-layer DMA priority backend must be cpu or gpu.")
    if offload.copy_priority_backend == "gpu" and (not offload.copy_chunk_bytes or graph_level == 1):
        raise ValueError("GPU DMA priority scheduling requires chunked copies outside Graph L1.")
    if offload.cpu_optimizer not in ("grace_adam", "torch") or offload.cpu_threads < 1:
        raise ValueError("Layer-by-layer requires a valid CPU optimizer and a positive CPU thread count.")
    if offload.grouped_training and (
        graph_level != 2
        or offload.recompute_group_size <= 1
        or offload.parameter_tier != "cpu"
        or offload.weight_cast != "online"
        or offload.optimizer_tier != "cpu"
        or offload.cpu_optimizer != "grace_adam"
        or not offload.overlap_cpu_optimizer
        or not offload.copy_chunk_bytes
    ):
        raise ValueError(
            "Grouped layer-by-layer training requires Graph L2, full recompute with group size greater than one, "
            "CPU weights with online casting, overlapped CPU GraceAdam, and chunked priority copies."
        )

    model = config.model
    if not isinstance(model, GPTModelProvider):
        raise ValueError("Layer-by-layer training requires a GPT model provider.")
    if not hasattr(model, "layer_by_layer_schedule"):
        raise ValueError("Layer-by-layer training requires the updated Megatron-LM layer-by-layer branch.")
    if graph_level and not hasattr(model, "layer_by_layer_cuda_graph_level"):
        raise ValueError("Layer-by-layer CUDA graphs require the updated Megatron-LM backend.")
    cpu_activations = offload.activation_tier == "cpu"
    if cpu_activations and not hasattr(model, "layer_by_layer_activation_offload"):
        raise ValueError(
            "Layer-by-layer CPU activation offload requires the updated Megatron-LM layer-by-layer branch."
        )
    if nvme_activations and not hasattr(model, "layer_by_layer_activation_nvme_path"):
        raise ValueError(
            "Layer-by-layer NVMe activation offload requires the updated Megatron-LM layer-by-layer branch."
        )
    if offload.activation_nvme_backend != "native" and not hasattr(model, "layer_by_layer_activation_nvme_backend"):
        raise ValueError("Layer-by-layer SSD activation backends require the updated Megatron-LM branch.")
    if (
        (
            model.tensor_model_parallel_size,
            model.pipeline_model_parallel_size,
            model.context_parallel_size,
        )
        != (1, 1, 1)
        or model.expert_tensor_parallel_size not in (None, 1)
        or model.virtual_pipeline_model_parallel_size is not None
        or model.pipeline_model_parallel_layout is not None
        or model.sequence_parallel
    ):
        raise ValueError("Layer-by-layer training requires TP=PP=CP=ETP=1 without sequence or virtual parallelism.")
    if model.position_embedding_type != "rope" or model.share_embeddings_and_output_weights:
        raise ValueError("Layer-by-layer training requires rotary embeddings and untied output weights.")
    if not model.bf16 or model.params_dtype != torch.bfloat16 or model.fp16 or model.fp8 or model.fp4:
        raise ValueError("Layer-by-layer training requires BF16 model parameters and compute.")
    if (
        config.peft is not None
        or config.dist.use_torch_fsdp2
        or config.dist.use_decentralized_pg
        or model.cuda_graph_impl != "none"
        or model.cuda_graph_scope
        or (config.ddp.megatron_fsdp_cuda_graph_mode and graph_level != 1)
        or config.optimizer.optimizer_cpu_offload
        or config.optimizer.optimizer_cuda_graph
        or model.cpu_offloading
        or model.fine_grained_activation_offloading
        or model.hybrid_context_parallel
        or model.overlap_moe_expert_parallel_comm
        or model.mtp_num_layers
    ):
        raise ValueError("Layer-by-layer training requires eager Megatron-FSDP and standard GPT layers.")
    if getattr(model, "moe_enable_routing_replay", False) or getattr(model, "moe_paged_stash", False):
        raise ValueError("Layer-by-layer training does not support MoE routing replay or paged stash.")
    if graph_level:
        if (
            model.num_moe_experts
            or model.attention_dropout
            or model.hidden_dropout
            or model.gradient_accumulation_fusion
            or model.delay_wgrad_compute
            or offload.recompute != "full"
            or (offload.recompute_group_size != 1 and graph_level != 2)
            or model.recompute_granularity is not None
        ):
            raise ValueError(
                "Layer-by-layer CUDA graphs require dense layers without dropout or fused/delayed wgrad "
                "and full recompute. Grouped checkpoints require level 2."
            )
        if graph_level == 1:
            if offload.optimizer_tier != "gpu" or offload.weight_cast != "offline":
                raise ValueError(
                    "Level 1 requires a GPU optimizer and offline casting for full-iteration FSDP capture. "
                    "Use level 2 or 3 for CPU/NVMe optimizers or online casting."
                )
            if nvme_activations and offload.activation_nvme_backend == "deepspeed":
                raise ValueError("Level 1 NVMe host callbacks require native or RDMA activation I/O.")
            if config.ddp.check_for_nan_in_grad or config.ddp.check_for_large_grads:
                raise ValueError("Level 1 requires host gradient checks to be disabled.")
            if (
                config.rerun_state_machine.check_for_nan_in_loss
                or config.rerun_state_machine.check_for_spiky_loss
                or config.rerun_state_machine.rerun_mode != "disabled"
            ):
                raise ValueError("Level 1 requires host loss checks and reruns to be disabled.")
    if offload.recompute == "selective":
        if model.recompute_granularity != "selective" or not model.recompute_modules:
            raise ValueError("Selective layer-by-layer recompute requires model.recompute_granularity and modules.")
    elif model.recompute_granularity is not None and (
        offload.recompute,
        model.recompute_granularity,
        model.recompute_method,
        model.recompute_num_layers,
    ) != ("full", "full", "uniform", 1):
        raise ValueError("Use layer_by_layer.recompute to choose the layer-major checkpoint policy.")

    ddp = config.ddp
    optimizer = config.optimizer
    nvme_weights_only = nvme_parameters and offload.optimizer_tier == "cpu"
    if nvme_weights_only and not hasattr(ddp, "fsdp_nvme_weights_only"):
        raise ValueError(
            "Layer-by-layer NVMe parameters with the CPU optimizer require the updated Megatron-LM backend."
        )
    if nvme_weights_only and offload.weight_cast == "online":
        raise ValueError("Online casting requires the FP32 storage tier and cannot use BF16 weight-only swap.")
    cpu_optimizer = offload.optimizer_tier != "gpu"
    layerwise_grace_adam = cpu_optimizer and offload.cpu_optimizer == "grace_adam"
    if hasattr(ddp, "fsdp_layer_by_layer_cpu_optimizer"):
        ddp.fsdp_layer_by_layer_cpu_optimizer = layerwise_grace_adam
    elif layerwise_grace_adam:
        raise ValueError("Layer-by-layer GraceAdam requires the updated Megatron-FSDP layer-by-layer backend.")
    if offload.gpu_optimizer_layers is not None or offload.gpu_optimizer_embedding:
        if (
            not layerwise_grace_adam
            or not hasattr(ddp, "fsdp_layer_by_layer_gpu_optimizer_layers")
            or not hasattr(ddp, "fsdp_layer_by_layer_gpu_optimizer_embedding")
        ):
            raise ValueError(
                "GPU placement of the backward tail requires the updated layer-by-layer GraceAdam backend."
            )
        if offload.gpu_optimizer_layers is not None:
            if (
                type(offload.gpu_optimizer_layers) is not int
                or not 0 <= offload.gpu_optimizer_layers <= model.num_layers
            ):
                raise ValueError("GPU optimizer layer count must be between zero and the decoder depth.")
            ddp.fsdp_layer_by_layer_gpu_optimizer_layers = offload.gpu_optimizer_layers
        ddp.fsdp_layer_by_layer_gpu_optimizer_embedding = offload.gpu_optimizer_embedding
    if offload.overlap_cpu_optimizer:
        if not layerwise_grace_adam or offload.parameter_tier == "gpu":
            raise ValueError("Layer-by-layer optimizer overlap requires CPU or NVMe weights and GraceAdam.")
        if not hasattr(ddp, "fsdp_layer_by_layer_overlap_cpu_optimizer"):
            raise ValueError("Layer-by-layer optimizer overlap requires the updated Megatron-FSDP backend.")
        if model.calculate_per_token_loss or model.qk_clip:
            raise ValueError(
                "Layer-by-layer optimizer overlap requires per-microbatch loss normalization and qk_clip=False."
            )

        optimizer.clip_grad = 0.0
        optimizer.log_num_zeros_in_grad = False
        optimizer.loss_scale = None
        optimizer.grad_norm_skip_threshold = float("inf")
        ddp.check_for_nan_in_grad = False
        ddp.check_for_large_grads = False
        config.rerun_state_machine.rerun_mode = "disabled"
    if hasattr(ddp, "fsdp_layer_by_layer_overlap_cpu_optimizer"):
        ddp.fsdp_layer_by_layer_overlap_cpu_optimizer = offload.overlap_cpu_optimizer
    components = []
    if offload.parameter_tier != "gpu":
        components.append("weight")
    if cpu_optimizer:
        if optimizer.optimizer != "adam" or not optimizer.decoupled_weight_decay:
            raise ValueError("Layer-by-layer CPU and NVMe optimizer tiers require AdamW.")
        components.extend(("gradient", "optimizer"))
        optimizer.use_precision_aware_optimizer = False
        ddp.megatron_fsdp_use_decoupled_grad = False
        if hasattr(optimizer, "fsdp_cpu_optimizer_backend"):
            optimizer.fsdp_cpu_optimizer_backend = offload.cpu_optimizer
        elif offload.cpu_optimizer == "grace_adam":
            raise ValueError("Layer-by-layer GraceAdam requires the native Megatron-FSDP GraceAdam backend.")
        torch.set_num_threads(offload.cpu_threads)

    config.dist.use_megatron_fsdp = True
    ddp.use_megatron_fsdp = True
    ddp.use_distributed_optimizer = True
    optimizer.use_distributed_optimizer = True
    ddp.data_parallel_sharding_strategy = "optim_grads_params"
    ddp.average_in_collective = False
    ddp.fsdp_double_buffer = True
    ddp.megatron_fsdp_max_pool_double_buffer = True
    if graph_level == 1:
        ddp.megatron_fsdp_cuda_graph_mode = True
        ddp.fsdp_all_gather_in_start_param_sync = False
        # The graph stages the batch before the GPT step discards unused fields.
        if getattr(config.dataset, "skip_getting_attention_mask_from_dataset", True) and hasattr(
            config.dataset, "create_attention_mask"
        ):
            config.dataset.create_attention_mask = False
    ddp.overlap_grad_reduce = True
    ddp.overlap_param_gather = True
    optimizer.overlap_param_gather = True
    ddp.megatron_fsdp_main_params_dtype = torch.float32
    ddp.megatron_fsdp_main_grads_dtype = torch.float32
    if layerwise_grace_adam:
        ddp.megatron_fsdp_grad_comm_dtype = torch.bfloat16
    ddp.fsdp_cpu_offload = tuple(components)
    ddp.fsdp_cpu_grad_accumulation = cpu_optimizer and not layerwise_grace_adam
    ddp.fsdp_cpu_optimizer = cpu_optimizer
    ddp.fsdp_nvme_path = offload.nvme_dir if nvme_parameters or nvme_optimizer else None
    # Older Megatron-LM baselines used post_step for the same offline path.
    weight_cast = offload.weight_cast
    if weight_cast == "offline" and getattr(type(ddp), "fsdp_layer_by_layer_weight_cast", None) == "post_step":
        weight_cast = "post_step"
    for name, value, requires_update in (
        ("fsdp_nvme_optimizer_only", nvme_optimizer_only, nvme_optimizer_only),
        ("fsdp_nvme_backend", offload.fsdp_nvme_backend, offload.fsdp_nvme_backend != "native"),
        ("fsdp_layer_by_layer_weight_cast", weight_cast, offload.weight_cast != "offline"),
        (
            "fsdp_layer_by_layer_group_size",
            offload.recompute_group_size if offload.grouped_training else 1,
            offload.grouped_training,
        ),
        (
            "fsdp_layer_by_layer_copy_chunk_bytes",
            0 if graph_level == 1 else offload.copy_chunk_bytes,
            graph_level == 1 or offload.copy_chunk_bytes != 4 * 1024**2,
        ),
    ):
        if hasattr(ddp, name):
            setattr(ddp, name, value)
        elif requires_update:
            raise ValueError(f"{name} requires the updated Megatron-LM layer-by-layer branch.")
    if offload.copy_priority_backend is not None:
        if hasattr(ddp, "fsdp_layer_by_layer_copy_priority_backend"):
            ddp.fsdp_layer_by_layer_copy_priority_backend = offload.copy_priority_backend
        elif offload.copy_priority_backend == "gpu":
            raise ValueError("GPU DMA priority scheduling requires a Megatron-LM build with GPU DMA priority support.")
    if hasattr(ddp, "fsdp_nvme_weights_only"):
        ddp.fsdp_nvme_weights_only = nvme_weights_only
    config.checkpoint.ckpt_format = "fsdp_dtensor"

    _apply_workload_geometry(model, tiny=offload.tiny)
    model.layer_by_layer_schedule = True
    if hasattr(model, "layer_by_layer_cuda_graph_level"):
        model.layer_by_layer_cuda_graph_level = graph_level
    if hasattr(model, "layer_by_layer_activation_offload"):
        model.layer_by_layer_activation_offload = cpu_activations
    if hasattr(model, "layer_by_layer_activation_nvme_path"):
        model.layer_by_layer_activation_nvme_path = offload.nvme_dir if nvme_activations else None
    if hasattr(model, "layer_by_layer_activation_nvme_backend"):
        model.layer_by_layer_activation_nvme_backend = offload.activation_nvme_backend
    for name, value, baseline in (
        ("layer_by_layer_activation_policy", offload.activation_policy, "lazy"),
        ("layer_by_layer_recompute", offload.recompute, "full"),
        ("layer_by_layer_recompute_group_size", offload.recompute_group_size, 1),
        ("layer_by_layer_grouped_training", offload.grouped_training, False),
        ("layer_by_layer_gradient_checkpoint_tier", offload.gradient_checkpoint_tier, "cpu"),
        (
            "layer_by_layer_gradient_checkpoint_nvme_path",
            offload.nvme_dir if nvme_gradient_checkpoints else None,
            None,
        ),
        ("layer_by_layer_prefetch_nvme_groups", offload.prefetch_nvme_groups, False),
    ):
        if hasattr(model, name):
            setattr(model, name, value)
        elif value != baseline:
            raise ValueError(f"{name} requires the updated Megatron-LM layer-by-layer branch.")
    if config.tokenizer.tokenizer_type == "NullTokenizer":
        config.tokenizer.vocab_size = model.vocab_size


def _apply_workload_geometry(model: GPTModelProvider, *, tiny: bool) -> None:
    from megatron.training.layer_by_layer_workload import (
        QWEN35_LAYER_BY_LAYER_TINY_VOCAB_SIZE,
        QWEN35_LAYER_BY_LAYER_VOCAB_SIZE,
        build_qwen35_layer_by_layer_config,
    )

    if tiny:
        tiny_model = build_qwen35_layer_by_layer_config(model.num_layers, tiny=True)
        for field in (
            "hidden_size",
            "ffn_hidden_size",
            "num_attention_heads",
            "num_query_groups",
            "kv_channels",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
        ):
            setattr(model, field, getattr(tiny_model, field))
        model.vocab_size = QWEN35_LAYER_BY_LAYER_TINY_VOCAB_SIZE
    elif model.vocab_size is None:
        model.vocab_size = QWEN35_LAYER_BY_LAYER_VOCAB_SIZE
    if isinstance(model.linear_attention_freq, list):
        model.linear_attention_freq = model.linear_attention_freq[: model.num_layers]


def log_layer_by_layer_result(
    config: ConfigContainer,
    optimizer: MegatronOptimizer,
    *,
    steps: int,
    loss: torch.Tensor | None,
    graphs=None,
) -> None:
    """Log completed optimizer steps, final loss, and maximum training peaks across ranks."""
    offload = config.layer_by_layer
    assert offload is not None
    device = torch.cuda.current_device()
    torch.cuda.synchronize(device)
    peaks = torch.tensor(
        [torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)],
        dtype=torch.int64,
        device=torch.device("cuda", device),
    )
    dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
    if offload.gpu_optimizer_layers is not None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_bytes = rss if sys.platform == "darwin" else rss * 1024
        logger.info("LAYER_BY_LAYER_PEAK_RSS rank=%d bytes=%d", dist.get_rank(), peak_rss_bytes)
    if dist.get_rank() != 0:
        return
    allocated, reserved = peaks.tolist()
    if offload.optimizer_tier == "gpu":
        optimizers = getattr(optimizer, "chained_optimizers", [optimizer])
        optimizer_backend = "+".join(sorted({type(opt.optimizer).__name__ for opt in optimizers}))
    else:
        optimizer_backend = offload.cpu_optimizer
    final_loss = loss.item() if loss is not None else None
    logger.info(
        "LAYER_BY_LAYER_RESULT %s",
        json.dumps(
            {
                "schedule": "layer_by_layer",
                "parameter_backend": "megatron_fsdp",
                "cuda_graph_level": offload.cuda_graph_level,
                "cuda_graph_warmup_steps": graphs.warmup_steps if graphs is not None else 0,
                "cuda_graph_replay_steps": graphs.replay_steps if graphs is not None else 0,
                "cuda_graph_replays": graphs.replays if graphs is not None else 0,
                "fsdp_strategy": config.ddp.data_parallel_sharding_strategy,
                "fsdp_cpu_offload": config.ddp.fsdp_cpu_offload,
                "fsdp_cpu_grad_accumulation": config.ddp.fsdp_cpu_grad_accumulation,
                "fsdp_nvme_weights_only": getattr(config.ddp, "fsdp_nvme_weights_only", False),
                "fsdp_nvme_optimizer_only": getattr(config.ddp, "fsdp_nvme_optimizer_only", False),
                "fsdp_nvme_backend": getattr(config.ddp, "fsdp_nvme_backend", "native"),
                "activation_policy": getattr(config.model, "layer_by_layer_activation_policy", "lazy"),
                "recompute": getattr(config.model, "layer_by_layer_recompute", "full"),
                "recompute_modules": config.model.recompute_modules,
                "recompute_group_size": getattr(config.model, "layer_by_layer_recompute_group_size", 1),
                "grouped_training": getattr(config.model, "layer_by_layer_grouped_training", False),
                "gradient_checkpoint_tier": getattr(config.model, "layer_by_layer_gradient_checkpoint_tier", "cpu"),
                "prefetch_nvme_groups": getattr(config.model, "layer_by_layer_prefetch_nvme_groups", False),
                "gpu_optimizer_layers": getattr(config.ddp, "fsdp_layer_by_layer_gpu_optimizer_layers", 1),
                "gpu_optimizer_embedding": getattr(config.ddp, "fsdp_layer_by_layer_gpu_optimizer_embedding", False),
                "weight_cast": _canonical_weight_cast(
                    getattr(config.ddp, "fsdp_layer_by_layer_weight_cast", "offline")
                ),
                "copy_chunk_bytes": getattr(config.ddp, "fsdp_layer_by_layer_copy_chunk_bytes", 0),
                "copy_priority_backend": (
                    getattr(config.ddp, "fsdp_layer_by_layer_copy_priority_backend", "cpu")
                    if getattr(config.ddp, "fsdp_layer_by_layer_copy_chunk_bytes", 0)
                    else "direct"
                ),
                "fsdp_layer_by_layer_cpu_optimizer": getattr(config.ddp, "fsdp_layer_by_layer_cpu_optimizer", False),
                "fsdp_layer_by_layer_overlap_cpu_optimizer": getattr(
                    config.ddp, "fsdp_layer_by_layer_overlap_cpu_optimizer", False
                ),
                "clip_grad": config.optimizer.clip_grad,
                "parameter_tier": offload.parameter_tier,
                "activation_tier": offload.activation_tier,
                "activation_nvme_backend": getattr(config.model, "layer_by_layer_activation_nvme_backend", "native"),
                "optimizer_tier": offload.optimizer_tier,
                "optimizer_backend": optimizer_backend,
                "steps": steps,
                "layers": config.model.num_layers,
                "num_moe_experts": config.model.num_moe_experts,
                "expert_model_parallel_size": config.model.expert_model_parallel_size,
                "moe_token_dispatcher_type": config.model.moe_token_dispatcher_type,
                "moe_flex_dispatcher_backend": config.model.moe_flex_dispatcher_backend,
                "loss": final_loss if final_loss is not None and math.isfinite(final_loss) else None,
                "peak_allocated_bytes": allocated,
                "peak_reserved_bytes": reserved,
                "world_size": dist.get_world_size(),
            },
            allow_nan=False,
        ),
    )
