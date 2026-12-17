# Qwen-Image 2.1 DiT with Transformer Engine

Run from the Bridge root in a CUDA-enabled Megatron-Core and Transformer Engine environment.
Import the [official pipeline snapshot](https://huggingface.co/Qwen/Qwen-Image-2.1)
with its original directory names. Use one process for import.

```bash
uv run python examples/models/qwen_image_21/convert.py \
    --source /path/to/Qwen-Image-2.1 --output ./checkpoints/qwen-image-2.1 \
    --component transformer
```

The DiT importer reads `transformer/config.json` and either a single safetensors file
or the indexed shards. It packs QKV by head and stacks gate before up. The default
precision is BF16. Use `--dit-dtype float32` for an FP32 source. The destination
component must be absent. Reconvert any older wrapper checkpoint before using this model.

Use `--component text_encoder` to convert Qwen3-VL through AutoBridge with the
separate `processor/` directory. Omitting the component imports both. The VAE
and scheduler stay in the original snapshot.

## Load and run

Keep Megatron process groups alive while calling the model. The following
single-GPU example uses synthetic text features and noisy latents.

```python
import torch
from megatron.bridge.training.model_load_save import load_megatron_model, temporary_distributed_context

with temporary_distributed_context(backend="nccl"):
    model = load_megatron_model("checkpoints/qwen-image-2.1/transformer/iter_0000000")[0]
    x = torch.randn(1, 4096, 64, device="cuda", dtype=torch.bfloat16)
    text = torch.randn(1, 256, 4096, device="cuda", dtype=torch.bfloat16)
    prediction = model(
        hidden_states=x,
        encoder_hidden_states=text,
        timestep=torch.tensor([0.5], device="cuda"),
        img_shapes=[[(1, 64, 64)]],
    )
    target_prediction = prediction[:, -4096:]
```

For random initialization, call `provider_from_config(cfg, dtype=torch.bfloat16)`
from `megatron.bridge.diffusion.conversion.qwen_image_21` with the transformer
config dictionary. Set parallel options, call `provider.finalize()`, then
`provider.provide_distributed_model(wrap_with_ddp=False)` in a Megatron environment.

## Attention and inputs

Each layer uses one TE column-parallel QKV projection, TE per-head RMSNorm,
interleaved 3D RoPE, segmented TE dot-product attention, one TE row-parallel
output projection, and an MCore SwiGLU MLP with TE linears. The custom layer
uses non-affine PyTorch LayerNorm and timestep-dependent residual gates.
The model and DiT converter do not instantiate Diffusers.

For a single target with no padding, omit both masks. Text queries use causal
attention over text. Target queries use unmasked attention over all keys.
The joint output includes text positions. Compute the loss only on target tokens.

For editing, supply condition latents first and target latents last. Provide
one (1, height, width) latent grid per image in `img_shapes` for each sample.
Supply `img_mask` as a boolean [batch, prompt slots + target tokens / 4] tensor.
Each true slot expands to four image tokens. All samples must share the same
image layout. Use Qwen3-VL states before final RMSNorm. The optional
`encoder_hidden_states_mask` marks valid prompt positions. Padded keys are
excluded. Text after an image uses bottom-right causal alignment.
Explicit masks are read once on the host per forward. Different padding
patterns can require per-sample attention calls.

Import uses TP=1. The provider builds TP-sharded projections for compatible
head and FFN sizes. Multi-GPU resharding and training require GPU validation.
Use PP=CP=1 and disable SP and virtual pipelines. No inference KV cache or
full pretraining recipe is included.

## Tests

```bash
uv run --with diffusers==0.43.0 python -m pytest tests/unit_tests/diffusion/test_qwen_image_21.py -q
```

CPU tests substitute PyTorch operators and compare against Diffusers 0.43.0.
The CUDA test saves and reloads a tiny Bridge checkpoint and compares TE
predictions and input gradients with Diffusers.

## Mock backbone training

Run on one CUDA GPU with Megatron-Core and Transformer Engine. No HF files,
tokenizer, text encoder, VAE or image dataset are needed.

```bash
uv run python examples/models/qwen_image_21/mock_train.py \
    --micro-batch-size 1 --text-length 256 --height 1024 --width 1024 \
    --data-dtype bf16 --model-dtype bf16 --steps 3
```

Use `--layers 1` for a smaller smoke test. The default is the full 32-layer
randomly initialized DiT. This single-process example runs plain SGD without
optimizer state or FP32 master weights. It exercises the computation and
does not reproduce a production optimizer or the official training schedule.

Each CPU batch has exactly two tensors. The default shapes are:

| Key | Meaning | Shape |
| --- | --- | --- |
| `text` | Precomputed text features | `[1, 256, 4096]` |
| `image` | Clean latent tokens in raster order | `[1, 4096, 64]` |

Height and width are in pixels and must be multiples of 32. The latent grid
uses a factor of 16 in each axis. The loader accepts `bf16`, `fp16`, or `fp32`.
The step generates uniform timesteps and Gaussian noise on the model device,
interpolates in FP32, casts inputs to the model precision (BF16 or FP32),
and computes FP32 velocity MSE on the final image tokens. Fixed-length
text-to-image batches omit masks. The loader has its own RNG. Reuse the
iterator for successive steps, since recreating it restarts the seed.
