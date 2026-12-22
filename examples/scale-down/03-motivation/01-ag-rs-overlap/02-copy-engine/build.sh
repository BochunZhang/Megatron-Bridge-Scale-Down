#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
install="$here/../../../../../install"
out=${1:?build directory}
mkdir "$out"
out=$(realpath "$out")
bash "$install/build-persistent-ce-proxy.sh" "$out"
"${CUDA_HOME:?}/bin/nvcc" -O3 -std=c++17 -arch=sm_90 -I"${NCCL_PREFIX:?}/include" \
    "$here/benchmark.cu" -L"$out" -lnccl_ce_proxy -L"$NCCL_PREFIX/lib" -lnccl \
    -L"$CUDA_HOME/lib64/stubs" -lcuda --cudart shared -o "$out/benchmark"
sha256sum "$out"/{benchmark,libnccl_ce_proxy.so,nccl-ce-worker} \
    "$NCCL_PREFIX"/{lib/libnccl.so.2,include/nccl.h} > "$out/checksums"
