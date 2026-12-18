#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
# Submit build then profile with afterok, using one fresh mcore tree per pair.
unset NCCL_CTA_POLICY
core="$MEGATRON_LM_DIR/megatron/core"
[[ $(realpath "$core/build" -m) == "$job/mcore/megatron/core/build" ]]
trap 'if [[ -f "$core/build/build.ninja" ]]; then cp "$core/build/build.ninja" "$job/$SLURM_JOB_ID.ninja"; fi' EXIT
initialize() {
    LD_PRELOAD="$FSDP3_PERSISTENT_NCCL_LIB" uv run --no-sync python - <<'PY' 2>&1 | tee "$job/$SLURM_JOB_ID-$1.log"
import os
from pathlib import Path
from megatron.core import nccl_allocator
import megatron.bridge

root = Path(os.environ["MEGATRON_LM_DIR"]).resolve()
assert Path(nccl_allocator.__file__).resolve() == root / "megatron/core/nccl_allocator.py"
assert Path(megatron.bridge.__file__).resolve().is_relative_to(Path.cwd() / "src")
nccl_allocator.init()
libs = {Path(line.split()[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
        if "/libnccl.so" in line}
assert libs == {Path(os.environ["FSDP3_PERSISTENT_NCCL_LIB"]).resolve()}, libs
PY
}
check_reuse() {
    sha256sum -c "$job/extensions.sha256"
    initialize "$1"
    grep -F 'ninja: no work to do.' "$job/$SLURM_JOB_ID-$1.log"
    sha256sum -c "$job/extensions.sha256"
    sha256sum -c "$job/sdk.sha256"
}
if [[ $2 == build ]]; then
    make -C "$core/datasets" LIBEXT="$(uv run --no-sync python -c 'import sys,sysconfig;sys.stdout.write(sysconfig.get_config_var("EXT_SUFFIX"))')"
    initialize build
    sha256sum "$core/build/nccl_allocator.so" "$core"/datasets/helpers_cpp*.so > "$job/extensions.sha256"
    check_reuse reuse
    exit 0
fi
[[ $2 == profile ]]
out="$job/run-$SLURM_JOB_ID"
mkdir "$out"
cp "$job"/{sources.txt,sdk.sha256,extensions.sha256} "$out/"
"$NSYS_BIN" --version
nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv,noheader > "$out/inventory.csv"
export FSDP3_SERIAL_ONLY=1
for cta in 1 2; do
    for ce in 1 0; do
        export FSDP3_CE_AG=$ce RESULTS_ROOT="$out/ce-$ce"
        echo "RS CTA=$cta CE AG=$ce" | tee -a "$out/settings.txt"
        check_reuse "cta$cta-ce$ce"
        rc=0
        bash examples/scale-down/03-motivation/02-fsdp3-influence-on-training/02-qwen-27b/run_h800.sh 8 "$cta" || rc=$?
        sha256sum -c "$job/extensions.sha256"
        sha256sum -c "$job/sdk.sha256"
        (( rc == 0 )) || exit "$rc"
    done
done
find "$out" -name '*.nsys-rep' -size +0c > "$out/reports.txt"
test "$(wc -l < "$out/reports.txt")" -eq 4
