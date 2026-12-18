#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Submit from a fresh job directory with clean bridge/ and mcore/ checkouts,
# sources.txt (repo branch SHA) and sdk.sha256 (persistent NCCL header and library).
# Export NCCL_PREFIX and SCALE_DOWN_ENV_NAME. Pass the stack env.sh as $1.
# Run "build" on CPU before submitting "profile DP CTAS" on H800.
# Append AG pause cycles to profile only those values, e.g. profile 4 1 3328 3584 3840.
set -eo pipefail
umask 077
job=$PWD
unset LD_PRELOAD NCCL_ALGO NCCL_PROTO NCCL_SYM_KERNEL NCCL_SYM_CTAS CUDA_LAUNCH_BLOCKING
prefix=$(realpath "${NCCL_PREFIX:?}")
source "$1"
set -u
while read -r repo branch sha; do
    echo "$repo $branch $sha"
    test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
    test -z "$(git -C "$repo" status --porcelain)"
done < sources.txt
sha256sum -c sdk.sha256
export MEGATRON_LM_DIR="$job/mcore" PYTHONPATH="$job/mcore:$job/bridge/src" PYTHONDONTWRITEBYTECODE=1
export FSDP3_PERSISTENT_NCCL_LIB="$prefix/lib/libnccl.so.2"
test -r "$prefix/include/nccl.h" && test -r "$prefix/lib/libnccl.so" || exit 1
# MCore load_inline compiles a C++ source including nccl.h and links -lnccl.
export CPATH="$prefix/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$prefix/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=9.0 CUDA_DEVICE_ORDER=PCI_BUS_ID MAX_JOBS=8
cd "$job/bridge"
core="$MEGATRON_LM_DIR/megatron/core"
if [[ $2 == build ]]; then
    make -C "$core/datasets" LIBEXT="$(uv run --no-sync python -c 'import sys, sysconfig; sys.stdout.write(sysconfig.get_config_var("EXT_SUFFIX"))')"
    for phase in build reuse; do
        LD_PRELOAD="$FSDP3_PERSISTENT_NCCL_LIB" uv run --no-sync python - <<'PY' 2>&1 | tee "$job/$phase-allocator.log"
import os
from pathlib import Path
from megatron.core import nccl_allocator

assert Path(nccl_allocator.__file__).resolve().is_relative_to(Path(os.environ["MEGATRON_LM_DIR"]))
nccl_allocator.init()
PY
    done
    grep -F 'ninja: no work to do.' "$job/reuse-allocator.log"
    sha256sum "$core/build/nccl_allocator.so" "$core"/datasets/helpers_cpp*.so > "$job/extensions.sha256"
    exit 0
fi
[[ $2 == profile ]] || exit 2
dp=$3
export NCCL_SYM_CTAS=$4
sha256sum -c "$job/extensions.sha256"
out="$job/run-$SLURM_JOB_ID"
mkdir "$out"
cp "$job"/{sources.txt,sdk.sha256,extensions.sha256} "$out/"
echo "dp=$dp cta_each=$4 nvlink_hz=20000" | tee "$out/settings.txt"
"$NSYS_BIN" --version
uv run --no-sync python - <<'PY'
from importlib.util import find_spec
from pathlib import Path

for name, root in [("megatron.bridge", "bridge/src"), ("megatron.core", "mcore")]:
    path = Path(find_spec(name).origin).resolve()
    if not path.is_relative_to((Path.cwd().parent / root).resolve()):
        raise RuntimeError(path)
PY
nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv,noheader > "$out/inventory.csv"
unset QI21_AG_PAUSES
modes=(01_baseline 02_overlap_ag_rs 03_overlap_ag_rs_pause)
expected=33
if (( $# > 4 )); then
    shift 4
    modes=(03_overlap_ag_rs_pause)
    export QI21_AG_PAUSES="$*"
    echo "ag_pause_cycles=$QI21_AG_PAUSES" | tee -a "$out/settings.txt"
    expected=$((3 * $#))
fi
for mode in "${modes[@]}"; do
    echo "BEGIN $mode $(date -Is)"
    bash examples/scale-down/01-analyse/04-fsdp3-comm/08-qwen-image-2.1/"$mode".sh \
        --gpu "$dp" --output-dir "$out/$mode" 2>&1 | tee "$out/$mode.log"
done
find "$out" -name "*.nsys-rep" -size +0c > "$out/reports.txt"
test "$(wc -l < "$out/reports.txt")" -eq "$expected"
