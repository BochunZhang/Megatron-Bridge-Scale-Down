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

Each case defaults to eight Transformer layers, a sequence length of 4096 tokens, one sample per microbatch, four microbatches per GPU and ten optimizer steps. The grouped case uses two layers per group. Use `--full-size` to run the recipe at full width. Nsight Systems captures just the eighth training iteration, using the same zero-based window `[7, 8)` as the FSDP3 communication study. Runs shorter than eight steps capture their last step by default. The runner includes base cases by default and adds local NVMe or RDMA cases when their corresponding options are supplied. `--case` accepts a number or script name and runs the required references in order. To invoke a numbered script directly, run its reference first.

Each numbered experiment writes to `results/02-layer-by-layer/02-implement/<NN-case>/model_<configuration>/node0/`. As in `04-fsdp3-comm`, the model folder identifies the workload and profiling mode, and the node folder contains the run artifacts. The runner reuses a configuration when its `node0/run_info.txt` reports `status=0` and `node0/case_passed` exists. The marker is written after policy, per-step loss and selected trace checks succeed. Failed or interrupted attempts are archived under the same numbered experiment as `model_<configuration>-fail-YYMMDD-HHMMSS/node0/`, with a Hong Kong timestamp, launcher log and exit status. Rerunning the same command retries failed configurations. Use `--output-dir DIR` to keep separate result sets for different builds or devices.

Each case records the command, resolved config, train and launcher logs, source hashes, and `parity.json`. The loss tolerance defaults to `0.002 + 0.001 * abs(reference)`. Use `--loss-atol 0 --loss-rtol 0` to request deterministic execution and equality at log precision.

## CUDA Graph levels

On GB200, activate the training environment with the updated Megatron-LM backend and set `NVME_PATH` to the native NVMe test volume. Case 23 is the eager reference. Cases 24, 25 and 26 run levels 1, 2 and 3, respectively. The runner launches case 23 automatically for any selected Graph case.

```bash
bash "$case_dir/run_tests.sh" --case 24 --case 25 --case 26 \
  --nvme-dir "$NVME_PATH" --profile none
```

The four cases use CPU weights, native NVMe activations, GPU AdamW, direct DMA and the same loss and gradient check settings. Graph cases warm up for three steps and require at least two replay steps. With the default 8 layers, 4 microbatches per rank and 10 steps, `summary.csv` must report 7, 112 and 448 total replays per rank in cases 24, 25 and 26. Each Graph case also compares per-step loss with case 23 and records it in `parity.json`. Use `--profile nsys` to capture the eighth step, and `--output-dir` for a fresh result set.

## Cast and copy validation

Offline is the default. AdamW updates the FP32 master shard, then publishes a BF16 compute shard. Online keeps the FP32 master, copies that shard into HBM, converts it to BF16 in the local gather buffer and submits BF16 all-gather. `post_step` is a compatibility alias for offline. Cases 02 and 03 use the same CPU Torch Adam, weight placement and training geometry. With profiling enabled they export the trace, check the corresponding cast NVTX marker and require H2D activity. Case 05 checks the 64 KiB transfer bound, includes dx/dy and main-gradient DMA, and reports the copy activity in `trace.copy.csv`.

The copy queue issues one DMA chunk at a time per direction. Activation and boundary gradients can pass bulk work at chunk boundaries. Greedy activation release uses producer and consumer ordering and CUDA allocator stream tracking. With prioritized weight staging, a successor's H2D can start early and NCCL all-gather starts when that layer requests the weights. Measure the H2D and all-gather intervals separately.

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
