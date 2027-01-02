#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../../.." && pwd -P)
tool="$root/3rdparty/Megatron-LM/tools/fsdp_overlap"
out=${1:?build directory}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
mkdir -p "$out"
cd "$out"
key=$(sha256sum "$tool"/{build.sh,tool.cu,inject.cu,probe.cu} | sha256sum)
if [[ ! -f fsdp_overlap.so || ! -f nvbit.key || $(cat nvbit.key) != "$key" ]]; then
    echo "Building NVBit $(date -Is)"
    if [[ -z ${NVBIT_CORE:-} ]]; then
        archive=$(find "$root"/results/gb200* -name nvbit.tar.bz2 -print -quit 2>/dev/null || true)
        if [[ -z $archive ]]; then
            curl -fsSL https://github.com/NVlabs/NVBit/releases/download/v1.8.2/nvbit-Linux-aarch64-1.8.2.tar.bz2 -o nvbit.tar.bz2
            archive=$PWD/nvbit.tar.bz2
        fi
        echo "c8d2459f060540107425b54c8f9293c89110fa5f191ec5ecb2b604b2b9590e98  $archive" | sha256sum -c -
        tar xjf "$archive"
        export NVBIT_CORE="$PWD/nvbit_release_aarch64/core"
    fi
    bash "$tool/build.sh" sm_100
    echo "$key" > nvbit.key
fi
if [[ ! -f sdk/build/lib/libnccl.so.2 ]]; then
    echo "Building NCCL $(date -Is)"
    name=nccl-2.32.3-persistent-multimem-ag-rs
    patches="$root/install/patches/$name"
    src="$root/nccl/$name-mbarrier"
    if [[ ! -d $src/src ]]; then src="$root/results/gb200-pause-01/sdk"; fi
    # Only the private build tree receives the versioned patch set.
    mkdir -p sdk
    (cd "$src" && tar cf - Makefile makefiles src pkg docs/examples LICENSE.txt ThirdPartyNotices.txt) | tar xf - -C sdk
    cd sdk
    if grep -q 'ag-rs-search' makefiles/version.mk; then
        patch -R -p1 --batch < "$patches-search.patch"
        patch -p1 --batch < "$patches.patch"
        patch -p1 --batch < "$patches-mbarrier.patch"
    fi
    patch -p1 --batch < "$tool/nccl.patch"
    version="$PWD/build/obj/include/nccl_git_version.h"
    mkdir -p "$(dirname "$version")"
    cp "$here/nccl-version.h" "$version"
    make -C src -o "$version" -j"${JOBS:-24}" lib CUDA_HOME="$CUDA_HOME" BUILDDIR="$PWD/build" \
        NVCC_GENCODE='-gencode=arch=compute_100,code=sm_100' \
        PERSISTENT_GENCODE='-gencode=arch=compute_100a,code=sm_100a -DNCCL_PERSISTENT_FP8 -DNCCL_MULTIMEM_BF16_PLAN' \
        > ../make.log 2>&1 || { tail -50 ../make.log; exit 1; }
fi
