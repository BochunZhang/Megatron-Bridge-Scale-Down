# Layer-by-layer implementation tests

Run from Megatron Bridge with the GB200 CUDA training environment active and the layer-by-layer build of Megatron installed. The launcher prefers that environment through `uv run --active --no-sync`. Set `PYTHON` to select a specific interpreter. For source development, `--megatron-lm DIR` or `MEGATRON_LM_DIR` explicitly selects a source tree. Each numbered Bash script declares the recipe overrides for one experiment. Both `01-baseline` and `02-implement` call `../run_pretrain_layer_by_layer.sh` to launch `scripts/training/run_recipe.py` with torch distributed and Nsight Systems.

```bash
case_dir=examples/scale-down/02-layer-by-layer/02-implement

bash "$case_dir/run_tests.sh" --list
bash "$case_dir/run_tests.sh" --case 03 --case 07 --dry-run

# Four-GPU training check. Runs the matching references first.
bash "$case_dir/run_tests.sh" --case 03 --case 07 --profile none

# Capture iteration 8 for the cast and prioritized DMA cases.
bash "$case_dir/run_tests.sh" --case 03 --case 05
```

The Bash launcher looks for `<Bridge root>/NsightSystems-2026.6.1/bin/nsys` for both the numbered cases and the baseline. Set `NSYS_BIN` to a specific executable path for a different installation of the required release. The launcher checks the version before training. Use `--profile none` for loss and policy validation without a trace.

| Cases | Coverage |
|---|---|
| 01–03 | GPU reference, offline cast, matched online cast with the FP32 masters on CPU |
| 04–05 | Direct copy and priority DMA, including main gradient and dx/dy |
| 06–07 | Lazy and greedy CPU activation offload with full-layer recompute |
| 08–12 | Attention, MLP, Attention+MLP, grouped layers, and selective Dense recompute |
| 13–14 | MoE reference and selective `moe_act` recompute with HybridEP |
| 15–16 | GraceAdam reference and overlapped CPU optimizer |
| 17–20 | Native NVMe activation, weight, optimizer and optimizer overlap |
| 21–22 | RDMA activation and optimizer swap |
| 23–26 | Matched eager and CUDA Graph levels 1–3 with native NVMe activations |
| 27 | Full-width CPU offload throughput with online cast and a GPU optimizer tail |
| 28 | Full-width grouped NVMe activation offload with CPU copy priority |
| 29 | Case 28's matched workload with GPU copy priority |

Cases 01–26 default to eight Transformer layers, a sequence length of 4096 tokens, one sample per microbatch, four microbatches per GPU and ten optimizer steps. Case 11 uses two layers per group. Use `--full-size` to run the recipe at full width. Nsight Systems captures just the eighth training iteration, using the same zero-based window `[7, 8)` as the FSDP3 communication study. Runs shorter than eight steps capture their last step by default. The runner includes base cases by default and adds local NVMe or RDMA cases when their corresponding options are supplied. `--case` accepts a number or script name and runs the required references in order. To invoke a numbered script directly, run its reference first.

Each numbered experiment writes to `results/02-layer-by-layer/02-implement/<NN-case>/model_<configuration>/node<N>/`. The model folder identifies the workload and profiling mode, and each node folder contains that node's run artifacts. For cases 01–26, the runner reuses a configuration when its `node0/run_info.txt` reports `status=0` and `node0/case_passed` exists. The marker is written after policy, per-step loss and selected trace checks succeed. In these cases failed or interrupted attempts are archived as `model_<configuration>-fail-YYMMDD-HHMMSS/node0/`, with a Hong Kong timestamp, launcher log and exit status. Cases 27–29 are explicit benchmarks with fresh result directories on every launch. Use `--output-dir DIR` to keep separate attempts and result sets for different builds or devices.

Each case records the command, resolved config, train and launcher logs, source hashes, and `parity.json`. The loss tolerance defaults to `0.002 + 0.001 * abs(reference)`. Use `--loss-atol 0 --loss-rtol 0` to request deterministic execution and equality at log precision.

## CUDA Graph levels

On GB200, activate the training environment with the updated Megatron-LM backend and set `NVME_PATH` to the native NVMe test volume. Case 23 is the eager reference. Cases 24, 25 and 26 run levels 1, 2 and 3, respectively. The runner launches case 23 automatically for any selected Graph case.

```bash
bash "$case_dir/run_tests.sh" --case 24 --case 25 --case 26 \
  --nvme-dir "$NVME_PATH" --profile none
```

The four cases use CPU weights, native NVMe activations, GPU AdamW, direct DMA and the same loss and gradient check settings. Graph cases warm up for three steps and require at least two replay steps. With the default 8 layers, 4 microbatches per rank and 10 steps, `summary.csv` must report 7, 112 and 448 total replays per rank in cases 24, 25 and 26. Each Graph case also compares per-step loss with case 23 and records it in `parity.json`. Use `--profile nsys` to capture the eighth step, and `--output-dir` for a fresh result set.

## Full-width Qwen3.8-27B offload throughput

Cases 27–29 use the full-width Qwen3.8-27B text geometry (mock data, BF16,
4,096 tokens, MBS 1, full attention on every decoder layer). They use the
Qwen3.5-shaped Bridge layer-by-layer recipe with the Qwen3.8 model ID and the
same sigmoid gate adaptation as the Qwen3.8 FSDP1 recipe. Use both updated
Bridge and Megatron-LM trees and the same SVE GraceAdam build described above.
`--megatron-lm DIR` selects the updated backend source in the training environment.

The 4-GPU Qwen3.8 BF16 FSDP1 trace under
`results/01-analyse/05-tflops/27b-fsdp1-261117-140951` gives **2.63 ms forward**
and **5.46 ms backward** per full-attention layer and 4K sample. These are
medians of matched GPU kernel sequences around FlashAttention (128 forward,
124 backward), excluding collectives. The corresponding sum with one
recompute forward is 10.72 ms. The full-width layer-by-layer traces under
`results/02-layer-by-layer/01-baseline` give the execution times used for
the offload estimates below.

| Layer-by-layer trace | Forward GPU ms/sample | Recompute + backward GPU ms/sample | GraceAdam ms/CPU layer |
|---|---:|---:|---:|
| CPU activations, DP4 on one tray | 3.28 | 10.70 | 71.1 median, 92.7 p95 |
| NVMe activations, DP4 across four trays, fast native trace | 2.35 | 7.51 | 10.6 median |

Each layer has about 372.26M parameters. The FP32 master, main gradient and
two Adam moments cost 5.55 GiB per unsharded CPU-updated layer. Each untied
vocabulary matrix costs 18.95 GiB. A BF16 boundary is 40 MiB/sample/rank.
Online cast uses the FP32 master as the reload source and casts to BF16
before all-gather. Each CPU layer reload is ~355 MiB/rank at DP4 or
~89 MiB/rank at DP16. The CPU copy trace measures ~0.21 ms H2D and ~0.23 ms
D2H for 40 MiB, implying ~1.9 ms and ~2.0 ms for these DP4 weight and
gradient shards before queue wait.

| Case | Samples/rank | Global batch | Decoder layers | GPU optimizer tail | Estimated CPU GiB/host |
|---|---:|---:|---:|---|---:|
| 27, four GPUs on one host | 16 | 64 | 8 | layer 0 and embedding | 95.3 |
| 28–29, one GPU on each of 16 hosts | 16 | 256 | 64 | layer 0 and embedding | 36.2 |
| 28–29, 16× samples | 256 | 4,096 | 64 | layer 0 and embedding | 83.0 |

For case 27, a CPU optimizer window is `(71.1 + 2.0) / 10.70 = 6.8`
samples. Rounding up to a power of two and doubling gives 16. One GPU
decoder layer then provides roughly 171 ms of backward compute, compared
with about 95 ms for the p95 CPU update and gradient transfer. The
embedding finishes after decoder layer 0 and its CPU update took about
240 ms in the one-tray trace, so the benchmark also gives it GPU
optimizer state. With `L` decoder layers and the first `N` on the GPU,
the host estimate is `5.55 × (L − N) + 18.95 + 2.5 × (L + 3) + 10 GiB`
at this batch. It includes saved layer boundaries, the output boundary,
two live boundary-gradient batches, and a 10 GiB allowance for runtime
memory. Under 100 GiB, the estimated maximum is 8 layers with `N=1` or
9 layers with `N=2`. With at least one decoder layer left on GraceAdam, the
same CPU-only formula tops out at `L=23, N=22`. Use
`--cpu-optimizer-embedding` to leave the input embedding on GraceAdam,
which adds 18.95 GiB per host in this case.

Cases 28 and 29 use eight layers per checkpoint group. In the archived
four-node Case 28 trace, eight adjacent forward graphs spanned 354–377 ms.
A 640 MiB decoder checkpoint drained in 266–340 ms from first D2H chunk
submission through the final NVMe write. The eight backward graphs alone
had 1.00–1.06 s of GPU work and the native read-ahead of one group took
183–195 ms. These measurements support using eight as the matched default.
The old sizing estimate at 2 GiB/s takes 312.5 ms to move 640 MiB, and
eight layers at 2.35 ms per sample per layer give 301 ms of forward
compute for 16 samples. The archived trace uses the previous nine-layer
schedule and DP4. Retest overlap on the requested topology, especially
forward writes, the cold backward read, and the output head. Raising batch improves amortization of
parameter collective startup. It scales NVMe bytes and layer compute together.
The local trace cannot measure DP16 network time. Starting from a 14.6 ms
median all-gather in one four-tray capture and about 0.5 ms of projected
DP16 weight H2D gives `(14.6 + 0.5) / 2.35 = 6.4` samples, rounded and
doubled to 16. The NVMe path queues forward writes and reads the next group
while the current group recomputes and backpropagates. The first group
still has a demand read. The CPU estimate is
`[5.55 × (L − N) + 18.95] / 16 + 5 × B × 40/1024 + 10 GiB`
for `B` samples per rank. It budgets two write-staging batches, a read-ahead
batch and two boundary-gradient batches. The CPU-only layer bounds are
248 at `B=16` and 112 at `B=256` for `N=1`. The NVMe benchmarks use depth 64. Disk space per host is about 5.63 GiB and 90 GiB respectively.
The 16× run can also hold about 80 GiB of reconstructed boundary inputs
for an eight-layer group on GPU, in addition to per-layer autograd state and
FSDP buffers. Its completion is an HBM as well as storage capacity test.

The GPU-compute model gives about 101k global tokens/s for case 27 and
82k for cases 28–29 at their default depths. It includes the vocabulary head,
embedding and grouped recompute work. The measured throughput includes
collectives, I/O, optimizer tail and scheduling. Run with `--profile none`
to measure steady-state throughput. The leader writes `node0/throughput.json`
with the median and fastest measured steps, tokens/s per GPU, and any
per-rank peak RSS recorded in the node logs.

All three benchmarks default to CUDA Graph L2 and Nsight Systems profiling.
They warm up for three steps and capture the CUDA graphs on iteration 4.
Nsight Systems captures iteration 8 by default, or the last iteration
for shorter runs. It uses `--cuda-graph-trace=node` to show individual
GPU graph operations and writes a `.nsys-rep` in each participating
node's result directory. A `--profile none` run measures throughput from
iteration 5. Use `--cuda-graph-level 0` for an eager comparison. Case 27
also accepts Graph L3 with one layer per checkpoint.

Cases 28 and 29 use eight-layer NVMe checkpoint groups with Graph L2. Disk writes,
read-ahead, DMA and optimizer scheduling run between the layer graphs. Each
decoder layer has a forward and a recompute/backward graph. Each non-final
layer in a checkpoint group also has a forward graph to reconstruct the next
layer's input during backward. The default depths give 16 replays per GPU per
step for case 27 and 184 for cases 28–29. At 10 steps, `summary.csv` must
report 112 and 1,288 replays, respectively.

Case 27 defaults to one host with four GPUs. Use `--nnodes N` to set the
host count and `--gpu-ids IDS` to select the GPUs on each host. The number
of list entries sets the GPUs per host. For example, `--nnodes 2 --gpu-ids 1,3`
uses four GPUs across two hosts. GPU IDs are zero-based ordinals in PCI bus
order when no device mask is set. When the job already has a
`CUDA_VISIBLE_DEVICES` mask, the ordinals index that list. For example, use
`--gpu-ids 0` if the scheduler has exposed only one GPU. The launcher
records the resulting mask in `launch.json`.

Use fresh output directories when repeating a configuration with different GPUs.
The global batch is the selected GPU count times `--microbatches` times
`--micro-batch-size`. The memory and overlap estimates above use the default
topologies.

```bash
case_dir=examples/scale-down/02-layer-by-layer/02-implement
bash "$case_dir/run_tests.sh" --case 27
bash "$case_dir/run_tests.sh" --case 27 --gpu-ids 1
bash "$case_dir/run_tests.sh" --case 27 --microbatches 8 --profile none
bash "$case_dir/run_tests.sh" --case 27 --profile none
bash "$case_dir/run_tests.sh" --case 27 --layers 9 --gpu-optimizer-layers 2 --profile none
```

Cases 28 and 29 default to **16 hosts and one GPU per host**. Set `--nnodes` to
change its total GPU count. Start the command on every participating host
with a unique `NODE_RANK` from 0 to `nnodes - 1`, the same `MASTER_ADDR`
for host 0, and the same `MASTER_PORT` (default 29500). Multi-host case 27
uses the same rendezvous settings. Cases 28 and 29 default to GPU ordinal 0 and
use `/tmp` for the selected GPU's NVMe file. Mount each host's own disk
there. The launcher saves filesystem and free-space evidence to
`host_info.txt`. Use the same GPU count, batch and depth on all hosts, and
wait for all hosts to finish between runs.

```bash
case_dir=examples/scale-down/02-layer-by-layer/02-implement
topology=(--nnodes 16 --gpu-ids 1)
bash "$case_dir/run_tests.sh" --case 28 "${topology[@]}" --megatron-lm "$MEGATRON_LM_CPU_PRIORITY_SOURCE"
bash "$case_dir/run_tests.sh" --case 29 "${topology[@]}" --megatron-lm "$MEGATRON_LM_GPU_PRIORITY_SOURCE"
bash "$case_dir/run_tests.sh" --case 28 "${topology[@]}" --profile none
bash "$case_dir/run_tests.sh" --case 28 "${topology[@]}" --microbatches 32 --profile none
bash "$case_dir/run_tests.sh" --case 28 "${topology[@]}" --microbatches 64 --profile none
bash "$case_dir/run_tests.sh" --case 28 "${topology[@]}" --microbatches 128 --profile none
bash "$case_dir/run_tests.sh" --case 28 "${topology[@]}" --sample-multiplier 16 --train-iters 5
```

Use Megatron-LM branch `layer-by-layer-1129` for Case 28 and
`codex/layer-by-layer-gpu-priority` for Case 29 on every tray. Case 28
selects `layer_by_layer.copy_priority_backend=cpu` and Case 29 selects
`gpu`. The CPU worker chooses the next ready chunk with one DMA chunk
in flight per direction. The GPU backend prequeues the copy commands in
per-priority FIFO streams and uses a GPU kernel to choose the highest
priority ready queue head. A `cuStreamWaitValue32` gates each copy and
a `cuStreamWriteValue32` reports its completion. Both use 4 MiB chunks and set
`CUDA_DEVICE_MAX_CONNECTIONS=32` and `CUDA_DEVICE_MAX_COPY_CONNECTIONS=32`
for matched CUDA queue settings. The GPU backend needs independent
queues so that a stream waiting for a grant can coexist with a stream
that can make progress. C2C, HBM and NCCL traffic shares hardware.
The GPU backend requires Triton and CUDA stream-memory operations. Its
forward progress with this workload remains to be checked on GB200.

Cases 28 and 29 collect CUDA API, NVTX ranges and CUDA Graph nodes.
CPU sampling and OS thread context-switch tracing are disabled.

Copy the original `.nsys-rep` files to the analysis machine. Open them in
Nsight Systems to inspect the graph nodes. To check copy placement and
online casting, export and analyze each report locally. Use the configured
`--copy-chunk-bytes` value if it differs from 4194304. The example below
checks the shared H2D stream of Case 28. Omit `--shared-h2d` for Case 29.

```bash
case_dir=examples/scale-down/02-layer-by-layer/02-implement
report=/path/to/downloaded/node0/report.nsys-rep
sqlite="$(dirname "$report")/trace.sqlite"
nsys export --type=sqlite --output="$sqlite" "$report"
python3 "$case_dir/analyse_copy_trace.py" "$sqlite" \
  --chunk-bytes 4194304 --weight-cast online --shared-h2d \
  --require activation.reload --require fsdp.weight.prefetch_h2d
```

## Cast and copy validation

Offline is the default. AdamW updates the FP32 master shard, then publishes a BF16 compute shard. Online keeps the FP32 master, copies that shard into HBM, converts it to BF16 in the local gather buffer and submits BF16 all-gather. `post_step` is a compatibility alias for offline. Cases 02 and 03 use the same CPU Torch Adam, weight placement and training geometry. With profiling enabled they export the trace, check the corresponding cast NVTX marker and require H2D activity. Case 05 checks the 64 KiB transfer bound, includes dx/dy and main-gradient DMA, and reports the copy activity in `trace.copy.csv`.

The copy queue issues one DMA chunk at a time per direction. Activation and boundary gradients can pass bulk work at chunk boundaries. Greedy activation release uses producer and consumer ordering and CUDA allocator stream tracking. With prioritized weight staging, a successor's H2D can start early. Measure the H2D and all-gather intervals separately.

## NVMe and RDMA

```bash
# Test local native NVMe I/O on the actual target volume.
bash "$case_dir/run_tests.sh" --nvme-dir "$NVME_PATH" --case 17 --case 19

# Eight visible GPUs on the same host, four for training and four for SSDs.
UCX_PROTO_INFO=y UCX_LOG_LEVEL=info \
  bash "$case_dir/run_tests.sh" --with-rdma --profile none --case 21 --case 22
```

For native NVMe, an installed `megatron_nvme_aio` built from Megatron-LM `526ad88a6` (package 0.1.1) provides the required `create_worker`, `submit` and `wait` APIs. If the extension needs to be built, set `MEGATRON_LM_SOURCE` to the source tree and use a Linux training environment with a C++17 compiler, libaio development headers and NVTX headers.

```bash
train_python="${PYTHON:-$(uv run --active --no-sync python -c 'import sys; sys.stdout.write(sys.executable)')}"
uv pip install --python "$train_python" --no-build-isolation --no-deps --reinstall \
  "$MEGATRON_LM_SOURCE/src/nvme/deepspeed"
```

GraceAdam variants require a compatible Linux AArch64 SVE DeepSpeed CPUAdam build. MoE cases require HybridEP. RDMA cases require NIXL with UCX and a visible RC/DC-capable RDMA NIC. Each storage GPU provides up to its available HBM minus the CUDA reserve plus 200 GB host RAM, with write and read limits of 10 and 12.5 GiB/s respectively.

### Separate training and storage trays

Use a fresh private shared rendezvous directory for each RDMA case. Start the first command on the storage tray, then run the second on the training tray. Keep the per-pair storage logs with the results.

```bash
UCX_PROTO_INFO=y UCX_LOG_LEVEL=info \
  uv run --active --no-sync python "$case_dir/run_rdma_storage.py" \
  --rendezvous-dir "$SSD_RENDEZVOUS" --log-dir "$SSD_LOGS"

UCX_PROTO_INFO=y UCX_LOG_LEVEL=info \
  bash "$case_dir/run_tests.sh" --case 22 --profile none --rdma-rendezvous "$SSD_RENDEZVOUS"
```

### Isolated queue and RDMA checks

The optional source-level checks take an explicit `MEGATRON_LM_SOURCE` directory.

```bash
uv run --active --no-sync python "$case_dir/test_copy_queue.py" --megatron-lm "$MEGATRON_LM_SOURCE"
uv run --active --no-sync python "$case_dir/test_storage_queue.py" "$MEGATRON_LM_SOURCE"
uv run --active --no-sync python "$case_dir/test_rdma_ssd_queue.py" --megatron-lm "$MEGATRON_LM_SOURCE"
MEGATRON_FSDP_TEST_NVME_PATH="$NVME_PATH" \
  uv run --active --no-sync python "$MEGATRON_LM_SOURCE/src/nvme/deepspeed/verify_aio.py"
```

The RDMA storage smoke uses the installed Megatron module.

```bash
# Force a byte round-trip across both the host and HBM regions.
train_python="${PYTHON:-$(uv run --active --no-sync python -c 'import sys; sys.stdout.write(sys.executable)')}"
UCX_PROTO_INFO=y UCX_LOG_LEVEL=info "$train_python" -m megatron.core.pipeline_parallel.rdma_ssd launch \
  --train-devices 0 --storage-devices 4 --host-bytes 16777216 --hbm-bytes 33554432 -- \
  "$train_python" -m megatron.core.pipeline_parallel.rdma_ssd smoke --bytes 37748736 --require-hbm
```

The storage smoke checks data, capacity reuse and rate caps. Use the UCX protocol output and NIC counters to verify the RDMA lane on the development host.

[HOCCL](https://arxiv.org/abs/2609.34334) · [CUDA stream memory operations](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html)
