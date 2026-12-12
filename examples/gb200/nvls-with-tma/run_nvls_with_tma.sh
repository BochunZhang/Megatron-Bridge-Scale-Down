#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
nsys=${NSYS_BIN:-$root/NsightSystems-2026.6.1/bin/nsys}
metrics="$here/../nvls-collective-gemm-background/gb200-hbm-nvlink.config"
out="$root/results/gb200/nvls-with-tma/$(date +%Y%m%d-%H%M%S)"
gpus=0,1,2,3
mib=1024
iters=30
warmup=5
freq=50000
dry=false
while (( $# )); do
    case "$1" in
        --dry-run) dry=true; shift; continue ;;
        -h|--help)
            echo "run_nvls_with_tma.sh [--gpus 0,1,2,3] [--mib 1024] [--iters 30] [--warmup 5] [--nsys PATH] [--nsys-freq 50000] [--output-dir DIR] [--dry-run]"
            exit 0 ;;
        --gpus) gpus=$2 ;;
        --mib) mib=$2 ;;
        --iters) iters=$2 ;;
        --warmup) warmup=$2 ;;
        --nsys) nsys=$2 ;;
        --nsys-freq) freq=$2 ;;
        --output-dir) out=$2 ;;
        *) echo "Unknown argument $1" >&2; exit 1 ;;
    esac
    shift 2
done
[[ "$gpus" =~ ^[0-9]+(,[0-9]+){3}$ ]] || exit 1
for n in "$mib" "$iters" "$warmup" "$freq"; do [[ "$n" =~ ^[1-9][0-9]*$ ]] || exit 1; done
run() {
    printf '%q ' "$@"; echo
    if ! $dry; then "$@"; fi
}
python=(uv run --active --no-sync python)
if ! $dry; then
    version=$("$nsys" --version)
    [[ "$version" =~ (^|[^0-9.])2026\.6\.1([^0-9]|$) ]] || { echo "Expected nsys 2026.6.1, got $version"; exit 1; }
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    echo "$version" > "$out/version.txt"
fi
for mode in stock hybrid upstream; do
    lib="$root/nccl/nccl-2.32.3/build/lib/libnccl.so"
    ag=AllGather_STMC
    banner='NCCL version 2.32.3+cuda'
    if [[ "$mode" == hybrid ]]; then
        lib="$root/nccl/nccl-2.32.3-tma-ag-rs/build/lib/libnccl.so"
        banner='NCCL version 2.32.3-tma-ag-rs+cuda'
    elif [[ "$mode" == upstream ]]; then
        ag=AllGather_TmaSTMC
    fi
    if ! $dry; then
        grep -aqF "$banner" "$lib" || { echo "Expected $banner in $lib"; exit 1; }
        sha256sum "$lib" >> "$out/version.txt"
    fi
    for op in ag rs; do
        if [[ "$mode-$op" == upstream-rs ]]; then continue; fi
        stem="$out/$mode-$op"
        worker=(env -u NCCL_ALGO -u NCCL_PROTO -u NCCL_MIN_CTAS -u NCCL_MAX_CTAS -u NCCL_CTA_POLICY
            CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpus" GLOO_SOCKET_IFNAME=lo
            LD_PRELOAD="$lib${LD_PRELOAD:+:$LD_PRELOAD}" NCCL_NVLS_ENABLE=1 NCCL_WIN_ENABLE=1
            NCCL_SYM_CTAS=1 NCCL_SYM_TMA_ENABLE=1 NCCL_SYM_CE_THRESHOLD=9223372036854775807
            "NCCL_SYM_KERNEL=allgather:$ag;reducescatter:ReduceScatter_LDMC"
            "${python[@]}" -m torch.distributed.run --standalone --nproc_per_node=4
            "$here/benchmark.py" --op "$op" --mib "$mib" --iters "$iters" --warmup "$warmup" --lib "$lib")
        run "${worker[@]}" --output "$stem.json"
        run "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --stats=false \
            --gpu-metrics-devices="$gpus" --gpu-metrics-set="file:$metrics" --gpu-metrics-frequency="$freq" \
            --capture-range=cudaProfilerApi --capture-range-end=stop --output="$stem" \
            "${worker[@]}" --profile --output "$stem-profile.json"
        run "$nsys" export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep"
    done
done
run "${python[@]}" "$here/analyse_nsys.py" "$out" --frequency "$freq"
