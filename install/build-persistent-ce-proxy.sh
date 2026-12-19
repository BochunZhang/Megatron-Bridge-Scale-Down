#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?Pass a private build directory}
mkdir -p "$out"
prefix=${NCCL_PREFIX:?Select the persistent v4 build}
cuda=${CUDA_HOME:?Set CUDA_HOME}
flags=(-O2 -std=c++17 -I"$cuda/include" -I"$prefix/include"
    -I"$here/../examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem" "$here/persistent_ce_proxy.cpp"
    -L"$cuda/lib64/stubs" -L"$cuda/lib64" -L"$prefix/lib" -lcuda -lcudart -lnccl)
"${CXX:-g++}" -shared -fPIC "${flags[@]}" -o "$out/libnccl_ce_proxy.so"
"${CXX:-g++}" -DPROXY_SERVER "${flags[@]}" -o "$out/nccl-ce-worker"
