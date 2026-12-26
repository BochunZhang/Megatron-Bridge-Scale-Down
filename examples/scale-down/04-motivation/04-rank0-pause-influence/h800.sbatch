#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Submit from a fresh job directory with bridge/ and mcore/ worktrees, sources.txt
# and the checksums of the independently built V5 SDK. See README.md.
set -eo pipefail
umask 077
phase=${2:?Expected build, profile or profile-margin1}
variants=(gemm gemm_more_wave gemm_more_wave_with_margin rmsnorm rmsnorm_hidden)
options=(--gpu 8)
if [[ $phase == profile-margin1 ]]; then
    # B9 O dX has just one configuration when both GEMMs reserve one SM.
    variants=(gemm_with_margin gemm_more_wave_with_margin rmsnorm rmsnorm_hidden)
    options+=(--cta 1 --pause 0,4096,8192,16384 --all-rank-metrics)
fi
if [[ ${1:-} == --dry-run ]]; then
    [[ $phase == profile || $phase == profile-margin1 ]]
    for variant in "${variants[@]}"; do
        bash "$(dirname "$0")/run_h800_rank0_pause_influence_on_$variant.sh" "${options[@]}" --dry-run
    done
    exit 0
fi
job=$(pwd -P)
unset LD_PRELOAD CUDA_LAUNCH_BLOCKING NCCL_PLAN_TAIL_DIAGNOSTIC
source "${1:?Expected Hopper environment script}"
set -u
prefix=$(realpath "${NCCL_PREFIX:?Expected V5 build-sm_90 SDK}")
[[ $prefix == */build-sm_90 && $(realpath "$NCCL_HOME") == "$prefix" ]]
[[ $(wc -l < sources.txt) == 2 ]]
for repo in "$job/bridge" "$job/mcore"; do
    read -r path branch sha < <(awk -v p="$repo" '$1==p' sources.txt)
    echo "$path $branch $sha"
    [[ $path == "$repo" && $(git -C "$repo" rev-parse HEAD) == "$sha" ]]
    git -C "$repo" merge-base --is-ancestor "$sha" "origin/$branch"
    status=$(git -C "$repo" status --porcelain)
    [[ -z $status ]]
done
sha256sum -c sdk.sha256
for file in "$prefix/include/nccl.h" "$prefix/lib/libnccl.so.2"; do
    grep -Fx "$(sha256sum "$file")" sdk.sha256
done
export MEGATRON_LM_DIR="$job/mcore" PYTHONPATH="$job/mcore:$job/bridge/src" PYTHONDONTWRITEBYTECODE=1
export FSDP3_PERSISTENT_NCCL_LIB="$prefix/lib/libnccl.so.2"
LC_ALL=C grep -aqF 'NCCL version 2.32.3-persistent-multimem-ag-rs-v5-after-stg+cuda' "$FSDP3_PERSISTENT_NCCL_LIB"
export CPATH="$prefix/include${CPATH:+:$CPATH}" LIBRARY_PATH="$prefix/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=9.0 CUDA_DEVICE_ORDER=PCI_BUS_ID MAX_JOBS=8
export RANK0_EXTENSIONS_DIR="$job/torch-extensions" TORCH_EXTENSIONS_DIR="$job/torch-extensions"
build="$MEGATRON_LM_DIR/megatron/core/build"
[[ $(realpath -m "$build") == "$build" ]]
placeholder="$TORCH_EXTENSIONS_DIR/megatron_fsdp_sm_placeholder"
trap 'for dir in "$build" "$placeholder"; do if [[ -f $dir/build.ninja ]]; then cp "$dir/build.ninja" "$job/$SLURM_JOB_ID-${dir##*/}.ninja"; fi; done' EXIT
cd "$job/bridge"
suite=examples/scale-down/04-motivation/04-rank0-pause-influence
init_extensions() {
    LD_PRELOAD="$FSDP3_PERSISTENT_NCCL_LIB" uv run --no-sync python - <<'PY' 2>&1 | tee "$job/$SLURM_JOB_ID-$1.log"
import os
import sys
from importlib.util import find_spec
from pathlib import Path

from megatron.core import nccl_allocator

core = Path(os.environ["MEGATRON_LM_DIR"]) / "megatron/core"
assert Path(nccl_allocator.__file__).resolve() == core / "nccl_allocator.py"
assert Path(find_spec("megatron.bridge").origin).resolve().is_relative_to(Path.cwd() / "src")
assert Path(sys.prefix).resolve() == Path(os.environ["UV_PROJECT_ENVIRONMENT"]).resolve()
nccl_allocator.init()
sys.path.insert(0, str(core / "distributed/fsdp/src/megatron_fsdp"))
from sm_placeholder import load_placeholder_extension

load_placeholder_extension()
libs = {Path(line.split()[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
        if "/libnccl.so" in line}
assert libs == {Path(os.environ["FSDP3_PERSISTENT_NCCL_LIB"]).resolve()}, libs
PY
}
verify() {
    sha256sum -c "$job/sdk.sha256" "$job/extensions.sha256"
}
if [[ $phase == build ]]; then
    [[ $SLURM_JOB_PARTITION == cpu && ! -e $build/nccl_allocator.so && ! -e $placeholder ]]
    # Only the CPU loader needs a stand-in for the CUDA driver SONAME.
    mkdir "$job/stubs"
    ln -s "$CUDA_HOME/lib64/stubs/libcuda.so" "$job/stubs/libcuda.so.1"
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$job/stubs"
    init_extensions build
    sha256sum "$build/nccl_allocator.so" "$placeholder/megatron_fsdp_sm_placeholder.so" \
        "$build/.ninja_log" "$placeholder/.ninja_log" > "$job/extensions.sha256"
elif [[ $phase == profile || $phase == profile-margin1 ]]; then
    [[ $SLURM_JOB_PARTITION == normal && $SLURM_JOB_NUM_NODES == 1 ]]
else
    exit 2
fi
verify
init_extensions reuse
grep -Fx 'ninja: no work to do.' "$job/$SLURM_JOB_ID-reuse.log"
verify
if [[ $phase == build ]]; then exit 0; fi

export RESULTS_ROOT="$job/run-$SLURM_JOB_ID" NNODES=1 OMP_NUM_THREADS=1
mkdir "$RESULTS_ROOT"
cp "$job"/{sources.txt,sdk.sha256,extensions.sha256} "$RESULTS_ROOT/"
nvidia-smi -q > "$RESULTS_ROOT/inventory.txt"
for variant in "${variants[@]}"; do
    rc=0
    bash "$suite/run_h800_rank0_pause_influence_on_$variant.sh" "${options[@]}" || rc=$?
    verify
    (( rc == 0 )) || exit "$rc"
done
reports=("$RESULTS_ROOT"/h800/*/dp8-ag1-rs1-*/node0/*.nsys-rep)
[[ ${#reports[@]} == "${#variants[@]}" ]]
sha256sum "${reports[@]}" > "$RESULTS_ROOT/reports.sha256"
