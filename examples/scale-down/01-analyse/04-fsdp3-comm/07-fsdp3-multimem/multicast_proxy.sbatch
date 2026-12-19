#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
source "$1"
set -u
read -r repo branch sha < sources.txt
echo "$repo $branch $sha"
test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
test -z "$(git -C "$repo" status --porcelain)"
sha256sum -c sdk.sha256
base="$repo/examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem"
export LD_LIBRARY_PATH="$NCCL_PREFIX/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
case "$2" in
    build)
        for name in creator proxy; do
            g++ -O2 -std=c++17 -Wall -Wextra -I"$CUDA_HOME/include" -I"$NCCL_PREFIX/include" \
                "$base/multicast_$name.cpp" -L"$CUDA_HOME/lib64/stubs" -L"$CUDA_HOME/lib64" \
                -L"$NCCL_PREFIX/lib" -lcuda -lcudart -lcublas -lnccl -o "$name"
        done
        sha256sum proxy creator > binaries.sha256 ;;
    eager|graph)
        sha256sum -c binaries.sha256
        test "$(realpath "$(ldd proxy | awk '/libnccl.so.2/ {print $3}')")" = "$(realpath "$NCCL_PREFIX/lib/libnccl.so.2")"
        nvidia-smi --query-gpu=index,name,driver_version --format=csv
        "$NSYS_BIN" --version
        CREATOR_UUIDS=$(./creator --uuids 4)
        export CREATOR_UUIDS NCCL_CE_MC_SELF_IMPORT=1 NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1
        export NCCL_DEBUG=INFO NCCL_DEBUG_FILE="$PWD/$2-nccl-%p.log" NCCL_DEBUG_SUBSYS=INIT,TUNING
        export CUDA_DEVICE_MAX_CONNECTIONS=32
        unset NCCL_CTA_POLICY NCCL_ALGO NCCL_PROTO NCCL_SYM_KERNEL
        echo "$CREATOR_UUIDS"
        "$NSYS_BIN" profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
            --output="$PWD/$2" ./proxy "$2" 2>&1 | tee "$2.log"
        test "$(grep -c '^verified role=' "$2.log")" -eq 5 ;;
    *) exit 2 ;;
esac
