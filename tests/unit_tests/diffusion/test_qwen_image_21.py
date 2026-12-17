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

"""CPU parity against the Diffusers implementation, without importing CUDA-only Megatron kernels."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F


def _load_module(name):
    path = Path(__file__).resolve().parents[3] / f"src/megatron/bridge/diffusion/{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dit = _load_module("models/qwen_image_21")
weights = _load_module("conversion/qwen_image_21_weights")


class _Linear(nn.Linear):
    def __init__(self, n, m):
        super().__init__(n, m, bias=False)

    def forward(self, x):
        return super().forward(x), None


class _Norm(nn.RMSNorm):
    def __init__(self, dim, zero_centered):
        super().__init__(dim, eps=1e-6)
        self.zero_centered = zero_centered

    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight + int(self.zero_centered), self.eps)


class _MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear_fc1 = _Linear(d, 6 * d)
        self.linear_fc2 = _Linear(3 * d, d)

    def forward(self, x):
        g, u = self.linear_fc1(x)[0].chunk(2, -1)
        return self.linear_fc2(F.silu(g) * u)


class _DPA(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, q, k, v):
        mask = None
        if self.mode != "no_mask":
            offset = k.size(0) - q.size(0) if self.mode == "causal_bottom_right" else 0
            mask = torch.ones(q.size(0), k.size(0), dtype=torch.bool).tril(offset)
        y = F.scaled_dot_product_attention(*(x.permute(1, 2, 0, 3) for x in (q, k, v)), attn_mask=mask)
        return y.permute(2, 0, 1, 3).flatten(2)


class _CPUOps:
    linear = column = row = _Linear

    def __init__(self, cfg):
        self.d = cfg["num_attention_heads"] * cfg["attention_head_dim"]

    def norm(self, dim, zero_centered=False):
        return _Norm(dim, zero_centered)

    def mlp(self):
        return _MLP(self.d)

    def attention(self, layer, mode):
        return _DPA(mode)


def _cpu(path, dtype=torch.float32):
    cfg = weights.read_config(path)
    model = dit.QwenImage21DiT(cfg, _CPUOps(cfg)).to(dtype)
    weights.load_weights(model, path)
    return model


def _tiny():
    diffusers = pytest.importorskip("diffusers", minversion="0.43.0")
    return diffusers.QwenImage21Transformer2DModel(
        num_layers=2,
        num_attention_heads=2,
        attention_head_dim=8,
        axes_dims_rope=(2, 2, 4),
        in_channels=4,
        out_channels=4,
        context_in_dim=12,
        mlp_ratio=3,
    )


@pytest.mark.parametrize("layout", ["0001", "0101", "01101", "0011"])
def test_parity(tmp_path, layout):
    torch.manual_seed(42)
    reference = _tiny()
    reference.save_pretrained(tmp_path, max_shard_size="10KB")
    model = _cpu(tmp_path)
    mask = [s == "1" for s in layout]
    shapes = [(1, 2, 2)] * sum(mask)
    x = torch.randn(2, 4 * sum(mask), 4, requires_grad=True)
    text = torch.randn(2, len(mask) - 1, 12, requires_grad=True)
    valid = torch.ones(text.shape[:2], dtype=torch.bool)
    valid[1, layout.rindex("0")] = False
    args = dict(
        encoder_hidden_states=text,
        timestep=torch.tensor([0.5, 0.3]),
        img_shapes=[shapes] * 2,
        img_mask=torch.tensor([mask] * 2),
        encoder_hidden_states_mask=valid,
    )
    expected = reference(x, **args).sample
    actual = model(x, **args)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)
    grad = torch.randn_like(expected)
    target = torch.autograd.grad(expected, (x, text, reference.transformer_blocks[0].attn.to_k.weight), grad)
    result = torch.autograd.grad(
        actual, (x, text, getattr(model.transformer_blocks, "0").attn.linear_qkv.weight), grad
    )
    for a, b in zip((*result[:2], result[2].view(2, 3, 8, 16)[:, 1].reshape(16, 16)), target, strict=True):
        torch.testing.assert_close(a, b, atol=4e-6, rtol=3e-5)


def test_official_layout():
    cfg = dict(
        num_attention_heads=32,
        attention_head_dim=128,
        num_layers=32,
        eps=1e-6,
        axes_dims_rope=[16, 56, 56],
        patch_size=1,
        in_channels=64,
        out_channels=64,
        context_in_dim=4096,
    )
    with torch.device("meta"):
        model = dit.QwenImage21DiT(cfg, _CPUOps(cfg))
    assert len(list(model.parameters())) == 201
    assert sum(p.numel() for p in model.parameters()) == 7_115_124_736


def test_wrong_model(tmp_path):
    (tmp_path / "config.json").write_text('{"_class_name":"QwenImageTransformer2DModel"}')
    with pytest.raises(ValueError, match="Expected QwenImage21"):
        weights.read_config(tmp_path)


def test_two_calls_and_gradient():
    plan = dit._segments([(3, True), (8, False)], [True] * 11, "cpu")
    assert [(s.start, s.end, s.mode) for s in plan] == [(0, 3, "causal"), (3, 11, "no_mask")]
    layer = dit.QwenImage21BlockCausalAttention(_CPUOps({"num_attention_heads": 2, "attention_head_dim": 8}), 1)
    inputs = [torch.randn(11, 2, 2, 8, dtype=torch.double, requires_grad=True) for _ in range(3)]
    actual = layer(*inputs, [plan])
    mask = torch.ones(11, 11, dtype=torch.bool).tril()
    mask[3:] = True
    expected = (
        F.scaled_dot_product_attention(*(x.permute(1, 2, 0, 3) for x in inputs), attn_mask=mask)
        .permute(2, 0, 1, 3)
        .flatten(2)
    )
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad))


def test_missing_weight(tmp_path):
    from safetensors.torch import load_file, save_file

    _tiny().save_pretrained(tmp_path)
    path = tmp_path / "diffusion_pytorch_model.safetensors"
    state = load_file(path)
    del state["transformer_blocks.0.attn.to_q.weight"]
    save_file(state, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="to_q.weight"):
        _cpu(tmp_path)


def test_bf16_layout(tmp_path):
    reference = _tiny().bfloat16()
    reference.save_pretrained(tmp_path)
    original = reference.transformer_blocks[0]
    block = getattr(_cpu(tmp_path, torch.bfloat16).transformer_blocks, "0")
    qkv = block.attn.linear_qkv.weight.view(2, 3, 8, 16)
    for index, projection in enumerate((original.attn.to_q, original.attn.to_k, original.attn.to_v)):
        torch.testing.assert_close(qkv[:, index].reshape(16, 16), projection.weight, rtol=0, atol=0)
    gate, up = block.img_mlp.linear_fc1.weight.chunk(2)
    torch.testing.assert_close(gate, original.img_mlp.gate_layer.weight, rtol=0, atol=0)
    torch.testing.assert_close(up, original.img_mlp.proj.weight, rtol=0, atol=0)


def test_mixed_layout_rejected():
    with pytest.raises(ValueError, match="slot positions"):
        dit._joint_inputs(
            torch.zeros(2, 4, 16),
            torch.zeros(2, 1, 16),
            [[(1, 2, 2)]] * 2,
            torch.tensor([[False, True], [True, False]]),
            None,
            (2, 2, 4),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Transformer Engine")
def test_te_checkpoint_forward_backward(tmp_path):
    """Exercise the actual TP=1 TE path including Bridge save and reload."""
    diffusers = pytest.importorskip("diffusers", minversion="0.43.0")
    from megatron.bridge.diffusion.conversion.qwen_image_21 import import_transformer
    from megatron.bridge.training.model_load_save import load_megatron_model, temporary_distributed_context

    torch.manual_seed(42)
    reference = diffusers.QwenImage21Transformer2DModel(
        num_layers=2,
        num_attention_heads=2,
        attention_head_dim=64,
        axes_dims_rope=(8, 28, 28),
        in_channels=64,
        out_channels=64,
        context_in_dim=128,
        mlp_ratio=3,
    ).bfloat16()
    reference.save_pretrained(tmp_path / "hf")
    import_transformer(tmp_path / "hf", tmp_path / "mg", dtype=torch.bfloat16)
    reference.cuda()
    with temporary_distributed_context(backend="nccl"):
        model = load_megatron_model(str(tmp_path / "mg" / "iter_0000000"))[0]
        x = torch.randn(1, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        text = torch.randn(1, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        args = dict(
            hidden_states=x,
            encoder_hidden_states=text,
            timestep=torch.tensor([0.5], device="cuda"),
            img_shapes=[[(1, 8, 8)]],
            img_mask=torch.tensor([[False] * 16 + [True] * 16], device="cuda"),
        )
        expected = reference(**args).sample.float()
        actual = model(**args).float()
        torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (x, text), grad),
            torch.autograd.grad(expected, (x, text), grad),
            atol=0.04,
            rtol=0.04,
        )


def test_fixed_layout_without_mask(tmp_path):
    reference = _tiny()
    reference.save_pretrained(tmp_path)
    model = _cpu(tmp_path)
    x = torch.randn(2, 8, 4)
    text = torch.randn(2, 3, 12)
    t = torch.tensor([0.1, 0.9])
    shapes = [[(1, 2, 4)]] * 2
    mask = torch.tensor([[False] * 3 + [True] * 2] * 2)
    expected = reference(x, text, t, shapes, mask).sample
    torch.testing.assert_close(model(x, text, t, shapes), expected)


mock_data = _load_module("data/qwen_image_21_mock")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_mock_tokens(dtype):
    dataset = mock_data.QwenImage21MockDataset(
        micro_batch_size=2, text_length=256, height=1024, width=1024, dtype=dtype
    )
    state = torch.get_rng_state()
    batches = iter(dataset.dataloader())
    batch = next(batches)
    assert set(batch) == {"text", "image"}
    assert batch["text"].shape == (2, 256, 4096)
    assert batch["image"].shape == (2, 4096, 64)
    assert all(t.dtype == dtype for t in batch.values())
    assert dataset.grid == (1, 64, 64)
    assert not torch.equal(next(batches)["image"], batch["image"])
    torch.testing.assert_close(next(iter(dataset.dataloader())), batch)
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_mock_training_step(dtype):
    cfg = dict(
        num_attention_heads=2,
        attention_head_dim=8,
        axes_dims_rope=[2, 2, 4],
        num_layers=2,
        eps=1e-6,
        patch_size=1,
        in_channels=4,
        out_channels=4,
        context_in_dim=12,
        causal_condition=True,
    )
    model = dit.QwenImage21DiT(cfg, _CPUOps(cfg))
    dataset = mock_data.QwenImage21MockDataset(
        micro_batch_size=2, text_length=3, height=32, width=64, text_dim=12, latent_channels=4, dtype=dtype
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = model.proj_out.weight.detach().clone()
    loss = mock_data.mock_flow_loss(
        model, next(iter(dataset.dataloader())), grid=dataset.grid, generator=torch.Generator().manual_seed(22)
    )
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert not torch.equal(model.proj_out.weight, before)


def test_invalid_mock_inputs():
    args = dict(micro_batch_size=1, text_length=8, height=64, width=64)
    with pytest.raises(ValueError, match="BF16"):
        mock_data.QwenImage21MockDataset(**args, dtype=torch.int64)
    with pytest.raises(ValueError, match="multiples"):
        mock_data.QwenImage21MockDataset(**{**args, "width": 48})
