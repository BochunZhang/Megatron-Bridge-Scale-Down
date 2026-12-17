#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Submit from a directory containing bridge/, mcore/, nccl/ and their pinned manifests.
set -eo pipefail
umask 077
job=$PWD
unset NCCL_PREFIX LD_PRELOAD NCCL_ALGO NCCL_PROTO NCCL_SYM_KERNEL NCCL_SYM_CTAS CUDA_DEVICE_MAX_CONNECTIONS CUDA_DEVICE_MAX_COPY_CONNECTIONS CUDA_LAUNCH_BLOCKING GEMMA_VALIDATE_ONLY
source "$1"
set -u
dp=$2
model=$3
precision=$4
layers=${5:-8}
out="$job/run-$SLURM_JOB_ID"
mkdir "$out"
cp sources.txt binaries.sha256 "$out/"
while read -r repo branch sha; do
    echo "$repo $branch $sha"
    test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
    if [[ $repo != nccl ]]; then
        test -z "$(git -C "$repo" status --porcelain)"
    fi
done < sources.txt
git -C nccl apply --reverse --check "$job/bridge/install/patches/nccl-2.32.3-persistent-multimem-ag-rs.patch"
sha256sum -c binaries.sha256
export MEGATRON_LM_DIR="$job/mcore" FSDP3_PERSISTENT_NCCL_LIB="$job/nccl/build-sm_90/lib/libnccl.so.2"
export PYTHONPATH="$job/mcore:$job/bridge/src" PYTHONDONTWRITEBYTECODE=1
export LIBRARY_PATH="$NCCL_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID MAX_JOBS=8
cd "$job/bridge"
uv run --no-sync python - <<'PY'
from importlib.util import find_spec
from pathlib import Path

for name, root in [("megatron.bridge", "bridge/src"), ("megatron.core", "mcore")]:
    path = Path(find_spec(name).origin).resolve()
    if not path.is_relative_to((Path.cwd().parent / root).resolve()):
        raise RuntimeError(path)
PY
nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv,noheader > "$out/inventory.csv"
bash examples/scale-down/01-analyse/04-fsdp3-comm/09-gemma/01_baseline.sh \
    --gpu "$dp" --model "$model" --precision "$precision" --layer "$layers" --output-dir "$out" 2>&1 | tee "$out/launch.log"
find "$out" -name '*.nsys-rep' -size +0c > "$out/reports.txt"
test "$(wc -l < "$out/reports.txt")" = 1
