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

"""Qwen-Image 2.1 joint-sequence DiT. All attention inputs are sequence-major."""

import math
from contextlib import nullcontext
from itertools import groupby
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _Segment(NamedTuple):
    start: int
    end: int
    mode: str
    keys: Tensor | None = None


def _segments(blocks, valid, device):
    # Split a padded text run at validity changes. Padded queries can see prior
    # valid keys but never each other. Image queries see their entire image.
    plan = []
    start = 0
    for length, text in blocks:
        runs = groupby(valid[start : start + length]) if text and valid is not None else [(True, None)]
        for keep, run in runs:
            end = start + (sum(1 for _ in run) if run is not None else length)
            mode = "no_mask"
            if text and keep:
                mode = "causal" if start == 0 else "causal_bottom_right"
            keys = None
            if valid is not None and not all(valid[:end]):
                keys = torch.tensor([i for i in range(end) if valid[i]], device=device, dtype=torch.long)
            plan.append(_Segment(start, end, mode, keys))
            start = end
    return plan


class QwenImage21BlockCausalAttention(nn.Module):
    """Partition query rows and keep one softmax over every visible key per row."""

    def __init__(self, ops, layer_number: int):
        super().__init__()
        self.backends = nn.ModuleDict(
            {mode: ops.attention(layer_number, mode) for mode in ("causal", "causal_bottom_right", "no_mask")}
        )

    def _attend(self, q, k, v, plan):
        outputs = []
        for start, end, mode, keys in plan:
            query = q[start:end]
            if keys is None:
                key, value = k[:end], v[:end]
            elif keys.numel():
                key, value = k.index_select(0, keys), v.index_select(0, keys)
            else:
                outputs.append(torch.zeros_like(query.flatten(2)))
                continue
            outputs.append(self.backends[mode](query, key, value))
        return torch.cat(outputs, dim=0)

    def forward(self, q: Tensor, k: Tensor, v: Tensor, plans: list) -> Tensor:
        """Return [sequence, batch, local hidden] without materializing a square mask."""
        if len(plans) == 1:
            return self._attend(q, k, v, plans[0])
        return torch.cat(
            [self._attend(*(x[:, i : i + 1].contiguous() for x in (q, k, v)), plan) for i, plan in enumerate(plans)],
            dim=1,
        )


def _rope(positions, axes):
    angles = []
    for pos, dim in zip(positions.T, axes, strict=True):
        freq = 1 / (10000 ** (torch.arange(0, dim, 2, device=pos.device).float() / dim))
        angles.append(torch.outer(pos.float(), freq))
    phase = torch.cat(angles, dim=-1)
    return torch.polar(torch.ones_like(phase), phase)[:, None, None, :]


def _rotate(x, freqs):
    pairs = torch.view_as_complex(x.float().contiguous().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * freqs).flatten(-2).to(x.dtype)


class _Composite(nn.Module):
    """Keep child TE/MLP shard descriptors through custom containers."""

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None) -> dict:
        """Use Megatron's recursive traversal instead of treating TP weights as replicas."""
        from megatron.core.transformer.module import MegatronModule

        return MegatronModule.sharded_state_dict(self, prefix, sharded_offsets, metadata)


class QwenImage21SelfAttention(_Composite):
    """Project interleaved heads once and share normalized, rotated keys across segments."""

    def __init__(self, ops, number: int, dim: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.linear_qkv = ops.column(dim, 3 * dim)
        self.linear_proj = ops.row(dim, dim)
        self.q_layernorm = ops.norm(head_dim)
        self.k_layernorm = ops.norm(head_dim)
        self.core_attention = QwenImage21BlockCausalAttention(ops, number)

    def forward(self, x: Tensor, freqs: Tensor, plans: list) -> Tensor:
        """Apply QK RMSNorm per head before 3D RoPE."""
        packed, _ = self.linear_qkv(x)
        q, k, v = packed.unflatten(-1, (-1, 3, self.head_dim)).unbind(-2)
        q = _rotate(self.q_layernorm(q.contiguous()), freqs)
        k = _rotate(self.k_layernorm(k.contiguous()), freqs)
        context = self.core_attention(q, k, v.contiguous(), plans)
        return self.linear_proj(context)[0]


class QwenImage21TransformerLayer(_Composite):
    """Sequential attention and SwiGLU with independent tanh residual gates."""

    def __init__(self, ops, number: int, dim: int, cfg: dict):
        super().__init__()
        self.eps = cfg["eps"]
        self.attn = QwenImage21SelfAttention(ops, number, dim, cfg["attention_head_dim"])
        self.img_mlp = ops.mlp()

    def forward(self, x: Tensor, modulation: tuple, freqs: Tensor, plans: list) -> Tensor:
        """Apply shared timestep modulation to non-affine LayerNorm outputs."""
        scale, gate, mlp_scale, mlp_gate = modulation
        y = F.layer_norm(x, (x.size(-1),), eps=self.eps) * (1 + scale)
        x = x + gate * self.attn(y, freqs, plans)
        y = F.layer_norm(x, (x.size(-1),), eps=self.eps) * (1 + mlp_scale)
        return x + mlp_gate * self.img_mlp(y)[0]


def _joint_inputs(images, text, shapes, mask, text_mask, axes):
    batch, tokens = images.shape[:2]
    if not batch or text.size(0) != batch or (mask is not None and mask.size(0) != batch):
        raise ValueError("Expected matching nonempty image, text and mask batches")
    if not shapes or len(shapes) != batch or not shapes[0] or any(s != shapes[0] for s in shapes):
        raise ValueError("All samples must share a nonempty image layout")
    # The fixed-layout training path needs no GPU-to-host mask read.
    if mask is None:
        if len(shapes[0]) != 1:
            raise ValueError("Omitting img_mask requires one target image")
        layout = [False] * text.size(1) + [True] * (tokens // 4)
    else:
        rows = mask.bool().tolist()
        if any(row != rows[0] for row in rows):
            raise ValueError("All samples must share image slot positions")
        layout = rows[0]
    if text_mask is not None and text_mask.shape != text.shape[:2]:
        raise ValueError("encoder_hidden_states_mask must match prompt dimensions")
    valid = text_mask.bool().tolist() if text_mask is not None else []
    blocks, coords, parts = [], [], []
    joint_valid = [[] for _ in range(batch)] if text_mask is not None else []
    cursor = position = offset = 0
    for frame, h, w in shapes[0]:
        size = h * w
        if frame != 1 or min(h, w) < 1 or size % 4:
            raise ValueError("Expected still images with a multiple of four latent tokens")
        start = layout.index(True, cursor)
        if start > text.size(1) or layout[start : start + size // 4] != [True] * (size // 4):
            raise ValueError("Image slots do not match img_shapes")
        if start > cursor:
            blocks.append((start - cursor, True))
            parts.append(text[:, cursor:start])
            p = torch.arange(position, position + start - cursor, device=images.device)
            coords.append(p[:, None].expand(-1, 3))
            position += start - cursor
        for row, flags in zip(joint_valid, valid, strict=True):
            row.extend(flags[cursor:start])
            row.extend([True] * size)
        blocks.append((size, False))
        parts.append(images[:, offset : offset + size])
        indices = torch.arange(size, device=images.device)
        coords.append(
            torch.stack(
                (torch.full_like(indices, position), indices // w - (h + 1) // 2, indices % w - (w + 1) // 2), dim=1
            )
        )
        position += max(h, w)
        offset += size
        cursor = start + size // 4
    if cursor != len(layout) or start != text.size(1) or offset != images.size(1):
        raise ValueError("Expected all condition images before the final target slots")
    if joint_valid and all(row == joint_valid[0] for row in joint_valid):
        joint_valid = joint_valid[:1]
    plans = [_segments(blocks, row, images.device) for row in (joint_valid or [None])]
    return torch.cat(parts, dim=1).transpose(0, 1).contiguous(), _rope(torch.cat(coords), axes), plans, size


class QwenImage21DiT(_Composite):
    """Joint text/image transformer with a configurable Megatron operator factory."""

    def __init__(self, cfg: dict, ops):
        super().__init__()
        self.cfg = cfg
        d = cfg["num_attention_heads"] * cfg["attention_head_dim"]
        if (
            cfg["patch_size"] != 1
            or len(cfg["axes_dims_rope"]) != 3
            or sum(cfg["axes_dims_rope"]) != cfg["attention_head_dim"]
            or any(n % 2 for n in cfg["axes_dims_rope"])
        ):
            raise ValueError("Expected patch_size=1 and even RoPE axes covering a head")
        self.img_in = ops.linear(cfg["in_channels"], d)
        self.txt_in = _Composite()
        self.txt_in.text_norm = ops.norm(cfg["context_in_dim"], zero_centered=True)
        self.txt_in.in_layer = ops.linear(cfg["context_in_dim"], d)
        self.txt_in.out_layer = ops.linear(d, d)
        self.time_in = ops.linear(256, d)
        self.time_out = ops.linear(d, d)
        self.modulation = ops.linear(d, 4 * d)
        self.transformer_blocks = _Composite()
        # Keep the small timestep projections outside quantized initialization and compute.
        self._layer_context = getattr(ops, "layer_context", None)
        for i in range(cfg["num_layers"]):
            with self._layer_context(i, is_init=True) if self._layer_context else nullcontext():
                self.transformer_blocks.add_module(str(i), QwenImage21TransformerLayer(ops, i + 1, d, cfg))
        self.final_scale = ops.linear(d, d)
        self.proj_out = ops.linear(d, cfg["out_channels"])

    def forward(
        self,
        hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        timestep: Tensor,
        img_shapes: list,
        img_mask: Tensor | None = None,
        encoder_hidden_states_mask: Tensor | None = None,
    ) -> Tensor:
        """Consume packed latents and pre-final-norm encoder states, returning the joint prediction."""
        images = self.img_in(hidden_states)[0]
        text = self.txt_in.text_norm(encoder_hidden_states)
        text = self.txt_in.out_layer(F.gelu(self.txt_in.in_layer(text)[0], approximate="tanh"))[0]
        x, freqs, plans, target = _joint_inputs(
            images, text, img_shapes, img_mask, encoder_hidden_states_mask, self.cfg["axes_dims_rope"]
        )
        t = timestep.to(x.dtype).reshape(x.size(1))
        if self.cfg["causal_condition"]:
            t = torch.cat([t, t.new_zeros(1)])
        angles = (t.float() * 1000)[:, None] * torch.exp(
            -torch.arange(128, device=t.device).float() * (math.log(10000) / 128)
        )
        emb = torch.cat([angles.cos(), angles.sin()], dim=-1).to(x.dtype)
        emb = F.silu(self.time_out(F.silu(self.time_in(emb)[0]))[0])

        def expand(rows):
            if not self.cfg["causal_condition"]:
                return rows[None]
            return torch.cat([rows[-1:].expand(x.size(0) - target, x.size(1), -1), rows[:-1].expand(target, -1, -1)])

        scale, gate, mlp_scale, mlp_gate = self.modulation(emb)[0].chunk(4, dim=-1)
        modulation = tuple(expand(row) for row in (scale, gate.tanh(), mlp_scale, mlp_gate.tanh()))
        for i, layer in enumerate(self.transformer_blocks.children()):
            with self._layer_context(i, is_init=False) if self._layer_context else nullcontext():
                x = layer(x, modulation, freqs, plans)
        x = F.layer_norm(x, (x.size(-1),), eps=self.cfg["eps"]) * (1 + expand(self.final_scale(emb)[0]))
        return self.proj_out(x)[0].transpose(0, 1)
