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

"""Strict, streaming import of Qwen-Image 2.1 Diffusers safetensors."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn


def read_config(path: Path) -> dict:
    """Read a local transformer config without instantiating the HF model."""
    config = json.loads((path / "config.json").read_text())
    if config.get("_class_name") != "QwenImage21Transformer2DModel":
        raise ValueError("Expected QwenImage21Transformer2DModel in transformer/config.json")
    return {k: v for k, v in config.items() if not k.startswith("_")}


def _sources(name):
    direct = {
        "time_in": "time_text_embed.timestep_embedder.linear_1",
        "time_out": "time_text_embed.timestep_embedder.linear_2",
        "modulation": "modulation.1",
        "final_scale": "norm_out.linear",
    }
    if not name.startswith("transformer_blocks."):
        return [direct.get(name, name)]
    _, layer, suffix = name.split(".", 2)
    mapping = {
        "attn.linear_qkv": ["attn.to_q", "attn.to_k", "attn.to_v"],
        "attn.q_layernorm": ["attn.norm_q"],
        "attn.k_layernorm": ["attn.norm_k"],
        "attn.linear_proj": ["attn.to_out.0"],
        "img_mlp.linear_fc1": ["img_mlp.gate_layer", "img_mlp.proj"],
        "img_mlp.linear_fc2": ["img_mlp.out"],
    }
    return [f"transformer_blocks.{layer}.{key}" for key in mapping[suffix]]


@torch.no_grad()
def load_weights(model: nn.Module, source: Path) -> None:
    """Import full weights into a TP=1 DiT, preserving TE-owned extra state."""
    stem = "diffusion_pytorch_model.safetensors"
    index = source / (stem + ".index.json")
    shards = json.loads(index.read_text())["weight_map"] if index.exists() else None
    files = set(shards.values()) if shards is not None else {stem}
    locations = {}
    for filename in files:
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid shard filename {filename}")
        with safe_open(source / filename, framework="pt") as f:
            for key in f.keys():
                if key in locations:
                    raise ValueError(f"Duplicate weight {key}")
                locations[key] = filename
    if shards is not None and shards != locations:
        raise ValueError("Shard contents disagree with the safetensors index")
    mapping = {
        name: [k + ".weight" for k in _sources(name.removesuffix(".weight"))] for name, _ in model.named_parameters()
    }
    expected = {key for keys in mapping.values() for key in keys}
    if expected != locations.keys():
        raise ValueError(f"Missing {expected - locations.keys()}, unexpected {locations.keys() - expected}")

    def read(key):
        with safe_open(source / locations[key], framework="pt") as f:
            tensor = f.get_tensor(key)
            if not tensor.is_floating_point():
                raise ValueError(f"Unsupported dtype for {key}")
            return tensor

    for name, param in model.named_parameters():
        tensors = [read(key) for key in mapping[name]]
        if len(tensors) == 3:
            heads = model.cfg["num_attention_heads"]
            weight = torch.stack([t.unflatten(0, (heads, -1)) for t in tensors], dim=1).flatten(0, 2)
        elif len(tensors) == 2:
            if tensors[0].shape != tensors[1].shape:
                raise ValueError(f"Gate and up shapes disagree for {name}")
            weight = torch.cat(tensors, dim=0)
        else:
            weight = tensors[0]
        if param.shape != weight.shape:
            raise ValueError(f"Shape mismatch for {name}: {weight.shape} vs {param.shape}")
        param.copy_(weight)
