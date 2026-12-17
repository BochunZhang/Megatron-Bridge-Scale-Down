# Qwen-Image 2.1 FSDP-3 AG/RS experiments

Run on one Hopper or GB200 node with the current HBM Plan NCCL build and
Nsight Systems 2026.6.1. The default DP size is the number of visible GPUs
on the node. The shared NCCL communicator needs at least three ranks in
one NVLink domain. Use `--gpu N` to select the first N visible devices.

```bash
bash 01_baseline.sh
bash 01_baseline.sh --layer 8 --gpu 4
bash 01_baseline.sh --layer 8 --gpu 8
bash 02_overlap_ag_rs.sh --gpu 8
bash 03_overlap_ag_rs_pause.sh --gpu 8
```

Use `--resolution 768` to run one case or `--dry-run` to inspect commands.
By default, `model.gradient_accumulation_fusion` follows `--cuda-graph` (on by default).
Use `--gradient-accumulation-fusion off` to profile the unfused baseline with graphs enabled,
or `--cuda-graph off --gradient-accumulation-fusion on` to test fusion in eager mode.

The default sweep covers 512, 768 and 1024 pixels per side with 256 text
tokens and 1024, 2304 and 4096 latent tokens respectively. Each job uses
BF16 mock inputs, BF16 DiT parameters, BF16 reduce-scatter and a shared
persistent AG/RS queue. Serial AG/RS still allows communication to overlap
with computation. With one sample per microbatch and four microbatches,
DP4 uses global batch 16 and DP8 uses 32.

01 runs serial AG/RS. 02 splits mixed batches into concurrent AG and RS
with zero pause. 03 repeats the overlap run with AG pauses from 0 through
8192 SM cycles in steps of 1024. RS pause stays at zero. The sweep includes
a separate zero control under `dpN/ag-0`. Each script uses a distinct
default output directory. The three scripts produce 3 + 3 + 27 reports per DP.

The shared launcher routes `--model qwen-image-2.1 --resolution N --layer L`
to the Bridge training loop. It uses the distributed optimizer and wraps
each DiT layer as an MCore FSDP unit. Training initializes random weights and
requires no pretrained pipeline files.

The default uses eight DiT layers, ten iterations and the profiler window
`[7, 8)`. After three warmup steps, `full_iteration` captures forward and
backward including the persistent communication kernels. The optimizer
is controlled separately. Flow noise uses a tracked generator per rank.
Both `CUDA_DEVICE_MAX_CONNECTIONS` and `CUDA_DEVICE_MAX_COPY_CONNECTIONS`
default to 32. Explicit environment settings take precedence.

## CTA selection

NCCL 2.32.3-1 (`12df1a11afad322be5a204a2db890161cbf8131d`) computes
a ceiling of `ceil(16 / DP)` on Hopper and `ceil(32 / DP)` on GB200 in
`src/tuning/sym_model/lsa.cc`. The LSA model can reduce the count if a
smaller configuration is within 2.5% of the maximum-CTA estimate.
The following reference uses the source model with one 16 MiB BF16
work per rank, default CTA bounds, STMC AG and LDMC RS. These are
modeled counts, not GPU measurements.

| GPU | DP | NCCL ceiling | AG | RS | Persistent CTAs per GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hopper | 4 | 4 | 4 | 4 | 4 |
| Hopper | 8 | 2 | 2 | 2 | 2 |
| GB200 | 4 | 8 | 4 | 6 | 6 |
| GB200 | 8 | 4 | 2 | 4 | 4 |
| GB200 | 16 | 2 | 1 | 2 | 2 |
| GB200 | 32 | 1 | 1 | 1 | 1 |
| GB200 | 72 | 1 | 1 | 1 | 1 |

For mixed overlap batches the grid uses AG + RS CTAs. Hopper DP4 uses
4 + 4 = 8 and DP8 uses 2 + 2 = 4. NCCL takes `NCCL_SYM_CTAS` **per
direction** and only doubles it for mixed batches. A single direction
uses one set. Hopper reserves the mixed width for the TE LayerNorm margin.
The current split API requires equal widths of 1, 2 or 4. For asymmetric
GB200 rows the scripts reject automatic overlap. Set `NCCL_SYM_CTAS`
explicitly to run an equal-width experiment instead.

The serial kernel reuses one cluster for both operations. GB200 DP4 uses
`max(4, 6) = 6` for every AG and RS, even in batches with only one direction.
Rebuild the current NCCL patch and update Megatron-LM before using six CTAs.
For other configurations the launcher retains the previous default, the
largest width from 1, 2, 4 and 8 within the ceiling. On GB200
at DP24 or above both modeled operations use one CTA, so use one.
Set `NCCL_SYM_CTAS` to override this choice. Only Hopper derives the TE
backward LayerNorm SM margin from this setting.

## Profiling

Each resolution has its own node0 result directory. By default the only
profiling artifact is the raw `.nsys-rep` with 20 kHz NVLink metrics.
Nsight uses `--cuda-graph-trace=node` to expose individual replayed CUDA
kernels including `ncclSymkDevKernel_Persistent_Multimem_Plan`.
Run metadata, configuration and training logs are retained. Check
`run_info.txt` for `status=0`. Use `--postprocess` to also produce SQLite,
and `nvlink-intervals.csv`. FIFO task annotations require
`--cuda-graph off --postprocess` (eager mode).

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
