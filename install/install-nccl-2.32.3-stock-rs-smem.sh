#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build the SM90 host-launch control separately from the stock NCCL checkout.
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
pin=12df1a11afad322be5a204a2db890161cbf8131d
patch="$here/patches/nccl-2.32.3-stock-rs-smem.patch"
dest="$here/../nccl/nccl-2.32.3-stock-rs-smem"
stock=${STOCK_NCCL:-$here/../nccl/nccl-2.32.3/build-sm_90}
jobs=${SLURM_CPUS_PER_TASK:-8}
cuda_home=${CUDA_HOME:-/usr/local/cuda}
check_only=false

die() { echo "ERROR: $*" >&2; exit 1; }
while (( $# )); do
    case "$1" in
        -h|--help)
            echo "Usage: $0 [--dest DIR] [--stock-home DIR] [--jobs N] [--cuda-home DIR] [--check-only]"
            exit 0 ;;
        --dest) dest=$2; shift 2 ;;
        --stock-home) stock=$2; shift 2 ;;
        --jobs) jobs=$2; shift 2 ;;
        --cuda-home) cuda_home=$2; shift 2 ;;
        --check-only) check_only=true; shift ;;
        *) die "Unknown argument: $1" ;;
    esac
done
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die "Expected positive --jobs"
stock_lib="$stock/lib/libnccl.so"
[[ -s "$stock_lib" ]] || die "Build the SM90 stock NCCL library first"
if [[ ! -e "$dest" ]] && ! $check_only; then
    mkdir -p "$(dirname "$dest")"
    git clone --depth 1 --branch v2.32.3-1 https://github.com/NVIDIA/nccl.git "$dest"
fi
dest=$(cd "$dest" && pwd -P)
build="$dest/build-sm_90"
lib="$build/lib/libnccl.so"
[[ ! "$lib" -ef "$stock_lib" ]] || die "Use a separate checkout for the launch control"
[[ "$(git -C "$dest" rev-parse HEAD)" == "$pin" ]] || die "Expected NCCL $pin"
if ! git -C "$dest" apply --reverse --check "$patch" 2>/dev/null; then
    $check_only && die "The host patch is missing"
    git -C "$dest" diff --quiet HEAD || die "Expected a clean NCCL checkout"
    git -C "$dest" apply "$patch"
fi
[[ "$(git -C "$dest" diff --name-only HEAD)" == src/scheduler/symmetric_sched.cc ]] ||
    die "Only the host scheduler may differ from stock"
if ! $check_only; then
    make -C "$dest" -j"$jobs" src.build CUDA_HOME="$cuda_home" BUILDDIR="$build" \
        NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90" > "$build.log" 2>&1 ||
        { tail -n 40 "$build.log" >&2; die "SM90 build failed"; }
fi
grep -aqF NCCL_STOCK_RS_SMEM_KIB "$lib" || die "Host smem control missing from $lib"
if grep -aqF NCCL_STOCK_RS_SMEM_KIB "$stock_lib"; then die "Invalid stock reference"; fi

# Keep the instruction bytes, including scheduling control bits, independent of file paths.
symbol=_Z45ncclSymkDevKernel_ReduceScatter_LDMC_sum_bf1621ncclSymkDevWorkArgs4K
verify="$build/ldmc-verification"
mkdir -p "$verify"
for arm in stock control; do
    file=$stock_lib
    if [[ "$arm" == control ]]; then file=$lib; fi
    "$cuda_home/bin/cuobjdump" --dump-sass --gpu-architecture sm_90 --function "$symbol" "$file" \
        >"$verify/$arm.sass" 2>"$verify/$arm.log"
    grep -Fq "Function : $symbol" "$verify/$arm.sass" || die "Missing $symbol"
    grep -Fq 'LDGMC.E.F32ADD.BF16x8' "$verify/$arm.sass" || die "Missing BF16 LDMC"
    grep -oE '/\* 0x[[:xdigit:]]{16} \*/' "$verify/$arm.sass" > "$verify/$arm.words"
done
cmp "$verify/stock.words" "$verify/control.words" || die "Stock and host-control device code differ"
(cd "$verify" && sha256sum stock.words control.words > sass.sha256)
sha256sum "$stock_lib" "$lib" > "$verify/libraries.sha256"
cat "$verify/sass.sha256"
echo "SM90 LDMC instruction bytes match. Set STOCK_SMEM_NCCL=$build"
