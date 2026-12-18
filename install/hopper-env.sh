#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Source from Bash to use the local Hopper build.
export BRIDGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export STACK="$BRIDGE_ROOT/.hopper-stack"
export UV_PROJECT_ENVIRONMENT="$BRIDGE_ROOT/.venv/python3.12-torch2.13-nccl2.32.3-engine2.21-hybird-ep"
export UV_PYTHON_INSTALL_DIR="$STACK/python" UV_CACHE_DIR="$STACK/uv-cache"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export CUDACXX="$CUDA_HOME/bin/nvcc" TORCH_CUDA_ARCH_LIST=9.0
export NCCL_HOME="$STACK/src/nccl-2.32.3/build-sm_90"
export LD_LIBRARY_PATH="$NCCL_HOME/lib:$CUDA_HOME/extras/CUPTI/lib64:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
if [[ -x "$BRIDGE_ROOT/NsightSystems-2026.6.1/bin/nsys" ]]; then
    export NSYS_BIN="$BRIDGE_ROOT/NsightSystems-2026.6.1/bin/nsys"
    export PATH="$(dirname "$NSYS_BIN"):$PATH"
fi
if [[ -f "$UV_PROJECT_ENVIRONMENT/bin/activate" ]]; then
    source "$UV_PROJECT_ENVIRONMENT/bin/activate"
fi
