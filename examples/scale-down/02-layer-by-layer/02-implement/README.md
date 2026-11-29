# Layer-by-layer implementation tests

Run from Megatron Bridge with its CUDA training environment and the sibling Megatron-LM checkout on `layer-by-layer-1129`. The matrix pins the Megatron-LM import path, checks the runtime policy in the result record, and compares the loss at every optimizer step. The default geometry uses five small Qwen layers and four microbatches per GPU across four training GPUs. Five layers with a recompute group size of two exercises an incomplete final group. Results follow the `01-analyse` layout under `results/02-layer-by-layer/02-implement/<timestamp>/`, with per-case commands, logs, source hashes, Nsight reports, and a top-level `matrix.csv`.

## Training and profiling

```bash
case_dir=examples/scale-down/02-layer-by-layer/02-implement

# Resolve commands without launching workers.
uv run --no-sync python "$case_dir/run_matrix.py" --dry-run

# Test the four-GPU CPU/GPU cases.
uv run --no-sync python "$case_dir/run_matrix.py" --profile none

# Add local NVMe cases and capture CUDA and NVTX with Nsight Systems 2026.4.1.
NSYS_BIN=/path/to/NsightSystems-2026.4.1/bin/nsys \
  uv run --no-sync python "$case_dir/run_matrix.py" --nvme-dir "$NVME_DIR"

# Exercise an expert model with selective recompute and grouped replay.
uv run --no-sync python "$case_dir/run_matrix.py" --model-type expert --profile none \
  --case cpu-selective --case cpu-grouped

# Exercise both activation and optimizer I/O over RDMA with four training GPUs
# and four dedicated storage GPUs.
UCX_PROTO_INFO=y UCX_LOG_LEVEL=info \
  uv run --no-sync python "$case_dir/run_matrix.py" --with-rdma --profile none \
  --case rdma-activation --case rdma-optimizer
```

Use `--megatron-lm /path/to/megatron-lm` when the checkouts are in different locations. The profiler resolves `NSYS_BIN`, the repo-local installation, the NVIDIA Linux installation, and `PATH`, then checks the exact 2026.4.1 version. Native NVMe arbitrates between activation and optimizer I/O within each training rank. It requires the optional extension in Megatron-LM's `src/nvme/deepspeed` and a filesystem supporting direct I/O. GraceAdam cases require the existing Linux AArch64 SVE build of DeepSpeed. RDMA cases require NIXL with UCX and a visible RDMA NIC. The launcher pairs one storage process with each training rank. It defaults to 200 GB host memory and the available HBM minus the CUDA reserve on each storage GPU, with independent 10 GiB/s write and 12.5 GiB/s read caps. The service waits on an RDMA endpoint and the training collective still has four ranks.

The GPU reference uses full-layer recompute with all tiers resident. CPU cases cover direct copies, lazy and greedy offload, attention and MLP recompute individually and together, grouped recompute, selective recompute with activation offload, online FP32-to-BF16 conversion before all-gather, and Torch Adam and GraceAdam CPU optimizer paths. NVMe and RDMA optimizer cases use CPU weights and put FP32 masters and Adam moments on the selected backing tier. Their GraceAdam loss reference uses the same communication dtype and clipping setting. Use `--loss-atol 0 --loss-rtol 0` to request deterministic training and exact equality at the precision of the training log. The default tolerance is `0.002 + 0.001 * abs(reference)`.

The copy scheduler runs one pinned-host DMA chunk at a time in each direction. It uses CUDA-visible producer and completion events and host-side priority queues. Urgent activation and boundary gradient copies can pass unsubmitted weight or main-gradient chunks. Compatible contiguous or dense tensors use copy-engine DMA. A transfer already issued to the engine completes before the next chunk can be chosen. CUDA events and allocator ownership keep storage alive for every outstanding DMA. For greedy offload the actual D2H completion and any consumer use govern release. A separate release stream would add synchronization without reclaiming a tensor that autograd or a consumer still owns. Supported logic uses tensor references and tracks allocator stream use.

```bash
# After profiling cpu-overlap, export its .nsys-rep and verify the DMA paths.
"$NSYS_BIN" export --type sqlite --output /tmp/layer-copy.sqlite "$REPORT"
uv run --no-sync python "$case_dir/analyse_copy_trace.py" /tmp/layer-copy.sqlite \
  --require fsdp.weight.prefetch_h2d --require fsdp.cpu_grad.d2h \
  --require activation.offload.dx --require activation.reload.dy
```

The trace checker correlates NVTX submission ranges to CUPTI memcpy records, reports chunk sizes and measured DMA duration, and checks kernel launches under the same ranges. The duration column sums DMA work across streams. For overlap measurements, use a full-width case and compare distinct unprofiled runs. With chunking enabled, successor weights stage on H2D early and launch NCCL all-gather when the next layer requests the weights. Record H2D and all-gather separately when comparing the priority queue to the direct-copy path with `cpu-direct`.

## Separate training and storage trays

Use a fresh private shared rendezvous directory for each case. Run the first command on the four-GPU storage tray, then the second on the four-GPU training tray. Both processes must see the same directory contents. Preserve the storage tray's per-pair logs with the matrix results.

```bash
# Storage tray (four GPUs, one server process per GPU).
UCX_PROTO_INFO=y UCX_LOG_LEVEL=info \
  uv run --no-sync python "$case_dir/run_rdma_storage.py" \
  --megatron-lm ../megatron-lm --rendezvous-dir "$SSD_RENDEZVOUS" --log-dir "$SSD_LOGS"

# Training tray (four GPUs).
UCX_PROTO_INFO=y UCX_LOG_LEVEL=info \
  uv run --no-sync python "$case_dir/run_matrix.py" --profile none \
  --case rdma-optimizer --rdma-rendezvous "$SSD_RENDEZVOUS"
```

## Isolated storage verification

```bash
mlm=../megatron-lm

# Host-only priority ordering, dependencies and error tests.
uv run --no-sync python "$case_dir/test_copy_queue.py" --megatron-lm "$mlm"
uv run --no-sync python "$case_dir/test_storage_queue.py" "$mlm"
uv run --no-sync python "$case_dir/test_rdma_ssd_queue.py" --megatron-lm "$mlm"

# Native direct-I/O read/write and alignment on the actual volume.
MEGATRON_FSDP_TEST_NVME_PATH="$NVME_DIR" \
  uv run --no-sync python "$mlm/src/nvme/deepspeed/verify_aio.py"

# Round-trip bytes across DRAM and HBM on one RDMA-connected pair.
ssd="$mlm/megatron/core/pipeline_parallel/rdma_ssd.py"
UCX_PROTO_INFO=y UCX_LOG_LEVEL=info uv run --no-sync python "$ssd" launch \
  --train-devices 0 --storage-devices 4 --host-bytes 16777216 --hbm-bytes 33554432 -- \
  python "$ssd" smoke --bytes 37748736 --require-hbm
```

The RDMA smoke checks data, capacity, allocation reuse, and rate caps. Verify the RC/DC lane in the UCX protocol output and record NIC traffic to prove that the development host routes the paired ranks over RDMA.

[HOCCL](https://arxiv.org/abs/2609.34334) · [CUDA stream memory operations](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html) · [Nsight Systems 2026.4.1 release](https://forums.developer.nvidia.com/t/nsight-systems-2026-4-1-desktop-server-x86-64-arm-sbsa-release-announcement/378052)
