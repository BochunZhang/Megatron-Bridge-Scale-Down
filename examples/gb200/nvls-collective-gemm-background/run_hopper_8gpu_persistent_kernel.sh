#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# From a clean Bridge checkout, export BRIDGE_SHA, BRIDGE_BRANCH, NCCL_PREFIX
# (installed persistent NCCL), NCCL_SHA256, OUT and NSYS. Run build on CPU,
# then use "profile 4" or "profile 8" (default) on one H800 node.
# Use a fresh OUT per submission.
set -eo pipefail
source "/project/${SLURM_JOB_ACCOUNT:?}/software/cuda-13.0.3/env.sh"
set -u
root=$(git rev-parse --show-toplevel)
cd "$root"
test "$(git rev-parse HEAD)" = "${BRIDGE_SHA:?}"
git merge-base --is-ancestor "$BRIDGE_SHA" "origin/${BRIDGE_BRANCH:?}"
test -z "$(git status --porcelain --ignore-submodules)"
echo "Bridge $BRIDGE_BRANCH $BRIDGE_SHA"
echo "NCCL v2.32.3-1 12df1a11afad322be5a204a2db890161cbf8131d + persistent SDK $NCCL_PREFIX"
export LD_LIBRARY_PATH="$NCCL_PREFIX/lib:${LD_LIBRARY_PATH:-}"
echo "${NCCL_SHA256:?}  $NCCL_PREFIX/lib/libnccl.so.2" | sha256sum -c -
src=$root/examples/gb200/nvls-persistent-kernel/bench.cu
metrics=$root/examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/nvlink.config
cd "${OUT:?}"
case "${1:-}" in
  build)
    nvcc -std=c++17 -O3 -arch=sm_90 -I"$NCCL_PREFIX/include" "$src" -L"$NCCL_PREFIX/lib" -lnccl -o bench
    sha256sum bench "$src" "$metrics" "$NCCL_PREFIX"/include/nccl*.h "$NCCL_PREFIX/lib/libnccl.so.2" > build.sha256
    ;;
  profile)
    gpus=${2:-8}
    case "$gpus" in
      4) widths=(4 2 1) ;;
      8) widths=(2 1) ;;
      *) echo "Expected 4 or 8 GPUs" >&2; exit 2 ;;
    esac
    sha256sum -c build.sha256
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
    nvidia-smi topo -m
    "${NSYS:?}" --version
    export NCCL_DEBUG=WARN
    for i in "${!widths[@]}"; do
      c=${widths[i]}
      name="case$((i+1))-ag${c}-rs${c}-pause0"
      "$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --gpu-metrics-devices=cuda-visible --gpu-metrics-frequency=20000 \
        --gpu-metrics-set="file:$metrics" --output="$OUT/$name" \
        bash -c 'exec ./bench "$1" "$2" > "$3.stdout"' _ "$gpus" "$c" "$name"
      test -s "$name.nsys-rep"
      # NCCL may print its version before the benchmark's header.
      sed '/^NCCL version /d' "$name.stdout" > "$name.csv"
      test "$(head -n 1 "$name.csv")" = "n,cta,mode,round,rank,op,channel,sm,start,end"
      test "$(wc -l < "$name.csv")" -eq "$((1+gpus*35*2*c))"
    done
    sha256sum case*.csv case*.nsys-rep > results.sha256
    ;;
  *) echo "Usage: $0 build | profile [4|8]" >&2; exit 2 ;;
esac
