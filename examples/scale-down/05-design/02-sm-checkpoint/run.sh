#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../../.." && pwd -P)
case ${1:-latency} in
    latency) id=0 ;;
    01-local-pause) id=1 ;;
    02-global-pause) id=2 ;;
    03-sm-checkpoint) id=3 ;;
    *) echo "Unknown case: $1" >&2; exit 2 ;;
esac
case_name=${1:-latency}
gpus=${GPUS:-2}
repeats=${REPEATS:-30}
delay=${DELAY_NS:-20000}
arch=${ARCH:-sm_100}
variant=${VARIANT:-parallel8}
parallel=0
case "$variant" in
    base8) fast=0; unroll=8 ;;
    parallel[48]) fast=1; parallel=1; unroll=${variant#parallel} ;;
    fast[1248]) fast=1; unroll=${variant#fast} ;;
    *) echo "Invalid VARIANT" >&2; exit 2 ;;
esac
[[ $# -le 1 && $gpus =~ ^[2-8]$ && $repeats =~ ^[1-9][0-9]{0,5}$ && $delay =~ ^[1-9][0-9]{0,8}$ && $arch =~ ^sm_(90|100)a?$ ]] ||
    { echo "Invalid GPUS/REPEATS/DELAY_NS/ARCH or extra arguments" >&2; exit 2; }
sdk=${NCCL_HOME:-"$root/results/gb200-pause-01/sdk/build-bitmap-probe"}
echo "persistent-kernel-with-pause variant=$variant case=$case_name gpus=$gpus repeats=$repeats delay_ns=$delay arch=$arch sdk=$sdk"
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi
sdk=$(cd "$sdk" && pwd -P)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$sdk/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=32 CUDA_MODULE_LOADING=EAGER NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_DEBUG=WARN
unset CUDA_LAUNCH_BLOCKING
[[ -f $sdk/include/nccl_device.h && -f $sdk/lib/libnccl.so.2 ]] || { echo "Missing NCCL device SDK" >&2; exit 2; }
out=${OUT:-"$root/results/scale-down/05-design/02-sm-checkpoint/$case_name-$(date +%Y%m%d-%H%M%S)-$$"}
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "Results $out"
trap 'echo $? > "$out/exit.rc"' EXIT
{
    echo "$case_name $gpus $repeats $delay $arch $variant"
    nvcc --version
    nvidia-smi -L
    sha256sum "$here"/{benchmark.cu,experiment.cuh,run.sh} "$here"/../persistent-kernel-with-pause/*.{h,cuh} "$sdk/lib/libnccl.so.2"
} > "$out/inputs.txt"
nvcc -DPAUSE_PARALLEL="$parallel" -DPAUSE_FAST="$fast" -DPAUSE_UNROLL="$unroll" -std=c++17 -O3 -arch="$arch" -I"$sdk/include" "$here/benchmark.cu" -L"$sdk/lib" -lnccl -lcublas -o "$out/bench" 2>&1 | tee "$out/build.log"
ldd "$out/bench" > "$out/linked.txt"
grep -F "libnccl.so.2 => $sdk/lib/libnccl.so.2 " "$out/linked.txt"
"$out/bench" "$id" "$gpus" "$repeats" "$delay" "$out/cta.csv" 2> >(tee "$out/stderr.log" >&2) | tee "$out/stdout.log" | awk -F, '$1=="op" || $1=="ag" || $1=="rs"' | tee "$out/samples.csv"
awk -F, '$1=="ag" || $1=="rs" {print $1,$9}' "$out/samples.csv" | sort -k1,1 -k2,2n |
awk -v n="$repeats" '{v[$1,++k[$1]]=$2} END {
    for (op in k) {
        if (k[op]!=n) exit 1
        printf "%s signal_to_complete_ns n=%d p50=%d p95=%d max=%d\n",op,n,v[op,int((n+1)/2)],v[op,int((95*n+99)/100)],v[op,n]
    }
    if (!k["ag"] || !k["rs"]) exit 1
}' | tee "$out/summary.txt"
