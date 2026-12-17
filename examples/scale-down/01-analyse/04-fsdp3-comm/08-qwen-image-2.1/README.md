# Qwen-Image 2.1 FSDP-3 baseline

Run on a single H800 or GB200 node with the persistent multimem NCCL build and
Nsight Systems 2026.6.1. From this directory run the following once for each DP size.

```bash
bash 01_baseline.sh --layer 8 --gpu 4
bash 01_baseline.sh --layer 8 --gpu 8
```

Use `--resolution 768` to run one case or `--dry-run` to inspect commands.
The default sweep covers 512, 768 and 1024 pixels per side with 256 text
tokens and 1024, 2304 and 4096 latent tokens respectively. Each job uses
BF16 mock inputs, BF16 DiT parameters, BF16 reduce-scatter and a shared
persistent AG/RS queue. Serial AG/RS still allows communication to overlap
with computation. With one sample per microbatch and four microbatches,
DP4 uses global batch 16 and DP8 uses 32.

The shared launcher routes `--model qwen-image-2.1 --resolution N --layer L`
to the Bridge training loop. It uses the distributed optimizer and wraps
each DiT layer as an MCore FSDP unit. Use the baseline options for BF16
serial persistent communication. Training initializes random weights and
requires no pretrained pipeline files.

Each resolution has its own node0 result directory. By default the only
profiling artifact is the raw `.nsys-rep` with 20 kHz NVLink metrics.
Run metadata, configuration and training logs are retained. Check
`run_info.txt` for `status=0`. Use `--postprocess` to also produce SQLite,
`nvlink-intervals.csv` and multimem task traces and annotations.

The launcher selects the persistent NCCL build and sets LD_PRELOAD for the
workers. Set FSDP3_PERSISTENT_NCCL_LIB only for a nonstandard library path.
The mock DiT requires no Diffusers model or additional Diffusers upgrade.

With postprocessing enabled, the following conventions apply.
The 20 kHz counters include user and protocol bytes in both requests and
responses. Each GPU's RX and TX GB/s use actual elapsed sample time, with
percentages relative to the per-direction peak of 200 GB/s on H800 or 900 GB/s on GB200.
Only status=ok intervals have usable values. For a time-weighted average
divide total valid bytes by total valid nanoseconds separately per direction.
The counters measure GPU-wide traffic and do not isolate individual collectives.
