#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
nsys=${NSYS_BIN:-$root/NsightSystems-2026.6.1/bin/nsys}
helpers="$here/../nvls-collective-gemm-background"
out="$root/results/gb200/nvls-with-tma/$(date +%Y%m%d-%H%M%S)"
gpus=4
per_node=
mib=1024
iters=5
warmup=5
freq=50000
dry=false
sweep=false
ws=false
smem=false
while (( $# )); do
    case "$1" in
        --stock-rs-smem) smem=true; shift; continue ;;
        --ws-sweep) ws=true; shift; continue ;;
        --rs-sweep) sweep=true; shift; continue ;;
        --dry-run) dry=true; shift; continue ;;
        -h|--help)
            echo "run_nvls_with_tma.sh [--gpus 4] [--gpus-per-node N] [--mib 1024] [--iters 5] [--warmup 5] [--nsys PATH] [--nsys-freq 50000] [--output-dir DIR] [--rs-sweep | --ws-sweep | --stock-rs-smem] [--dry-run]"
            exit 0 ;;
        --gpus) gpus=$2 ;;
        --gpus-per-node) per_node=$2 ;;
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
die() { echo "$*" >&2; exit 1; }
for n in "$gpus" "$mib" "$iters" "$warmup" "$freq"; do
    [[ "$n" =~ ^[1-9][0-9]*$ ]] || die "Expected positive counts, got $n"
done
if $ws && $sweep; then die "Select only one sweep"; fi
if $smem; then
    if $sweep || $ws; then die "Select only one sweep"; fi
    (( gpus == 4 )) || die "Stock RS SMEM control requires four H800s"
fi
if $ws && (( (mib * 32) % gpus != 0 )); then die "WS shards must contain whole 32 KiB tiles"; fi
if $dry && ! command -v nvidia-smi >/dev/null; then
    model=GB200
    if $smem; then model=H800; fi
    available=${per_node:-$gpus}
else
    inventory=$(bash "$root/scripts/scale-down/common/nvidia_gpu_info.sh")
    IFS=$'\t' read -r model available <<< "$inventory"
fi
per_node=${per_node:-$available}
[[ "$per_node" =~ ^[1-9][0-9]*$ ]] || die "Invalid --gpus-per-node"
(( gpus >= 2 && gpus <= 8 && gpus <= per_node && per_node <= available )) ||
    die "Single-node run needs 2 <= gpus ($gpus) <= gpus-per-node ($per_node) <= visible ($available), at most 8 GPUs"
(( (mib * 256) % gpus == 0 )) || die "Each shard must contain whole 4 KiB tiles"
modes=(stock hybrid)
case "$model" in
    *GB200*) build=build; metrics="$helpers/gb200-hbm-nvlink.config"; modes+=(upstream) ;;
    *H800*) build=build-sm_90; metrics="$helpers/hopper-hbm-nvlink.config" ;;
    *) die "Unsupported GPU: $model" ;;
esac
if $smem; then
    [[ "$model" == *H800* ]] || die "Stock RS SMEM control requires H800"
    modes=(stock smem-a1 smem-b1 smem-b2 smem-a2)
    smem_build=${STOCK_SMEM_NCCL:-$root/nccl/nccl-2.32.3-stock-rs-smem/$build}
fi
run() {
    printf '%q ' "$@"; echo
    if ! $dry; then "$@"; fi
}
python=(uv run --active --no-sync python)
if $dry; then
    indices=0
    for ((i=1; i<gpus; ++i)); do indices+=",$i"; done
    visible=$indices
else
    selection=$("${python[@]}" "$helpers/check_devices.py" --gpus "$gpus" --nnodes 1 --node-rank 0)
    read -r marker _ indices visible hopper <<< "$selection"
    [[ "$marker" == GPU_PREFLIGHT && -n "$visible" ]] || die "GPU selection failed"
    [[ "$hopper" == false && "$build" == build || "$hopper" == true && "$build" == build-sm_90 ]] ||
        die "CUDA and nvidia-smi disagree on GPU architecture"
    version=$("$nsys" --version)
    [[ "$version" =~ (^|[^0-9.])2026\.6\.1([^0-9]|$) ]] || { echo "Expected nsys 2026.6.1, got $version"; exit 1; }
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    echo "Results: $out"
    echo "$version" > "$out/version.txt"
fi
if $smem && ! $dry; then
    verify="$smem_build/ldmc-verification"
    (cd "$verify" && sha256sum --check sass.sha256 && cmp stock.words control.words)
    # Check the two libraries actually selected for this run against the SASS audit.
    sha256sum "${STOCK_NCCL:-$root/nccl/nccl-2.32.3/$build}/lib/libnccl.so" "$smem_build/lib/libnccl.so" |
        cut -d' ' -f1 > "$out/run-library-hashes.txt"
    cut -d' ' -f1 "$verify/libraries.sha256" | cmp - "$out/run-library-hashes.txt"
    cp "$verify"/{stock.words,control.words,sass.sha256,libraries.sha256} "$out/"
    printf '%s-rs\n' "${modes[@]}" > "$out/stock-smem-cases.txt"
fi
if $sweep; then
    modes=(stock)
    for w in 12 8 16; do
        modes+=("w$w-s0-direct")
        for depth in 2 4 1 3; do
            (( w * depth <= 56 )) || continue
            modes+=("w$w-s$depth-full" "w$w-s$depth-read")
        done
    done
    if ! $dry; then printf '%s-rs\n' "${modes[@]}" > "$out/rs-cases.txt"; fi
fi
if $ws; then
    modes=(stock hybrid)
    for depth in 2 4; do
        for layout in 1-4 1-16 1-32 2-16 4-16; do
            teams=${layout%-*}
            kib=${layout#*-}
            (( teams * kib * depth <= 224 )) || continue
            modes+=("ws-t$teams-k$kib-s$depth")
        done
    done
    if ! $dry; then
        printf '%s\n' "${modes[@]}" > "$out/ws-modes.txt"
    fi
fi
for mode in "${modes[@]}"; do
    params=(-u NCCL_TMA_RS_WARPS -u NCCL_TMA_RS_STAGES -u NCCL_TMA_RS_READ_WAIT)
    if [[ "$mode" =~ ^w([0-9]+)-s([0-9]+)-(direct|full|read)$ ]]; then
        warps=${BASH_REMATCH[1]}
        stages=${BASH_REMATCH[2]}
        read_wait=0
        if [[ "${BASH_REMATCH[3]}" == read ]]; then read_wait=1; fi
        params=(NCCL_TMA_RS_WARPS="$warps" NCCL_TMA_RS_STAGES="$stages" NCCL_TMA_RS_READ_WAIT="$read_wait")
    fi
    lib="${STOCK_NCCL:-$root/nccl/nccl-2.32.3/$build}/lib/libnccl.so"
    ag=AllGather_STMC
    banner='NCCL version 2.32.3+cuda'
    if [[ "$mode" == smem-* ]]; then
        lib="$smem_build/lib/libnccl.so"
        kib=0
        if [[ "$mode" == smem-b* ]]; then kib=227; fi
        params+=(NCCL_STOCK_RS_SMEM_KIB="$kib")
    elif [[ "$mode" =~ ^ws-t([124])-k(4|16|32)-s([24])$ ]]; then
        params+=(NCCL_WS_TEAMS="${BASH_REMATCH[1]}" NCCL_WS_KIB="${BASH_REMATCH[2]}" NCCL_WS_STAGES="${BASH_REMATCH[3]}")
        lib="${WS_NCCL:-$root/nccl/nccl-2.32.3-tma-ws/$build}/lib/libnccl.so"
        banner='NCCL version 2.32.3-tma-ws+cuda'
    elif [[ "$mode" == hybrid || "$mode" == w* ]]; then
        lib="${TMA_NCCL:-$root/nccl/nccl-2.32.3-tma-ag-rs/$build}/lib/libnccl.so"
        banner='NCCL version 2.32.3-tma-ag-rs+cuda'
    elif [[ "$mode" == upstream ]]; then
        ag=AllGather_TmaSTMC
    fi
    if ! $dry; then
        grep -aqF "$banner" "$lib" || { echo "Expected $banner in $lib"; exit 1; }
        if $sweep && [[ "$mode" != stock ]]; then
            grep -aqF NCCL_TMA_RS_STAGES "$lib" || die "Rebuild the pipeline-aware NCCL library"
        fi
        sha256sum "$lib" >> "$out/version.txt"
    fi
    for op in ag rs; do
        if [[ "$op" != rs ]] && { $sweep || $smem; }; then continue; fi
        if [[ "$mode-$op" == upstream-rs ]]; then continue; fi
        case_dir="$out/nvls-${gpus}gpu-${mib}MiB-bf16-$mode-$op"
        if ! $dry; then mkdir "$case_dir"; fi
        stem="$case_dir/$mode-$op"
        worker=(env -u NCCL_ALGO -u NCCL_PROTO -u NCCL_MIN_CTAS -u NCCL_MAX_CTAS -u NCCL_CTA_POLICY
            -u NCCL_STOCK_RS_SMEM_KIB -u NCCL_WS_TEAMS -u NCCL_WS_KIB -u NCCL_WS_STAGES
            "${params[@]}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$visible" GLOO_SOCKET_IFNAME=lo
            LD_PRELOAD="$lib${LD_PRELOAD:+:$LD_PRELOAD}" NCCL_NVLS_ENABLE=1 NCCL_WIN_ENABLE=1
            NCCL_SYM_CTAS=1 NCCL_SYM_TMA_ENABLE=1 NCCL_SYM_CE_THRESHOLD=9223372036854775807
            "NCCL_SYM_KERNEL=allgather:$ag;reducescatter:ReduceScatter_LDMC"
            "${python[@]}" -m torch.distributed.run --standalone --nproc_per_node="$gpus"
            "$here/benchmark.py" --op "$op" --mib "$mib" --iters "$iters" --warmup "$warmup" --lib "$lib")
        run "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --stats=false \
            --gpu-metrics-devices="$indices" --gpu-metrics-set="file:$metrics" --gpu-metrics-frequency="$freq" \
            --capture-range=cudaProfilerApi --capture-range-end=stop --output="$stem" \
            "${worker[@]}" --output "$stem-profile.json"
        run "$nsys" export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep"
    done
done
run "${python[@]}" "$here/analyse_nsys.py" "$out" --frequency "$freq"
