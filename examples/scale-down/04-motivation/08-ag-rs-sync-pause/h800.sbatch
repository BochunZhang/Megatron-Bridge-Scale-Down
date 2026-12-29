#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
umask 077
job=$(pwd -P)
workdir=$job
phase=${2:?build or gpu}
suite=examples/scale-down/04-motivation/08-ag-rs-sync-pause
unset LD_PRELOAD NCCL_PREFIX NCCL_ALGO NCCL_PROTO CUDA_LAUNCH_BLOCKING NCCL_PLAN_TAIL_DIAGNOSTIC
sha256sum -c sources.sha256
read -r gpus env_name mode <experiment.txt
[[ $gpus == 4 && $env_name == "$SCALE_DOWN_ENV_NAME" && $mode == syncpause4 ]]
source "${1:?Hopper env}"
set -u
stage() { echo "STAGE $1 $(date -Is)" | tee -a "$job/stages-$SLURM_JOB_ID.log"; }
stage "$phase-start"
cat repositories.txt
while read -r dir ref pin; do
    test "$(realpath "$dir")" = "$dir"
    test "$(git -C "$dir" rev-parse HEAD)" = "$pin"
    test "$(git -C "$dir" rev-parse "$ref^{commit}")" = "$pin"
    test -z "$(git -C "$dir" status --porcelain)"
done <sources.txt
test "$(wc -l < sources.txt)" = 3
test "$SLURM_JOB_NUM_NODES" = 1
prefix=$(realpath "$NCCL_HOME")
test "$(git -C "$prefix/.." rev-parse HEAD)" = "$(git -C nccl rev-parse HEAD)"
test -z "$(git -C "$prefix/.." status --porcelain)"
sha256sum --quiet -c sdk.sha256
export MEGATRON_LM_DIR="$job/mcore" PYTHONPATH="$job/mcore:$job/bridge/src" PYTHONDONTWRITEBYTECODE=1
export TORCH_CUDA_ARCH_LIST=9.0 TORCH_EXTENSIONS_DIR="$job/torch-extensions" MAX_JOBS=8
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_MAX_CONNECTIONS=32
export NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_MULTIMEM_SPECIALIZE=1 NCCL_DEBUG=WARN
allocator="$job/mcore/megatron/core/build"
test "$(realpath -m "$allocator")" = "$allocator"
trap 'if [[ -f "$allocator/build.ninja" ]]; then cp "$allocator/build.ninja" "$job/$SLURM_JOB_ID-build.ninja"; fi' EXIT
nvcc --version
g++ --version
if [[ $phase == build ]]; then
    [[ $SLURM_JOB_PARTITION == cpu && ! -e $allocator/nccl_allocator.so ]]
    mkdir torch-extensions stubs
    ln -s "$CUDA_HOME/lib64/stubs/libcuda.so" "$job/stubs/libcuda.so.1"
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$job/stubs"
else
    [[ $phase == gpu && $SLURM_JOB_PARTITION == normal ]]
    sha256sum -c extensions.sha256
    nvidia-smi -q >inventory.txt
    nvidia-smi topo -m >topology.txt
fi
export NCCL_HOME="$prefix" NCCL_PREFIX="$prefix" FSDP3_PERSISTENT_NCCL_LIB="$prefix/lib/libnccl.so.2"
export CPATH="$prefix/include${CPATH:+:$CPATH}" LIBRARY_PATH="$prefix/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$prefix/lib:$LD_LIBRARY_PATH"
cd "$job/bridge"
init_allocator() {
    LD_PRELOAD="$FSDP3_PERSISTENT_NCCL_LIB" uv run --no-sync python - <<'PY' 2>&1 | tee "$job/$SLURM_JOB_ID-$1.log"
import os
import sys
from pathlib import Path
from megatron.core import nccl_allocator

core = Path(os.environ["MEGATRON_LM_DIR"]) / "megatron/core"
assert Path(nccl_allocator.__file__).resolve() == core / "nccl_allocator.py"
assert Path(sys.prefix).resolve() == Path(os.environ["UV_PROJECT_ENVIRONMENT"]).resolve()
nccl_allocator.init()
libs = {Path(line.split()[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines() if "/libnccl.so" in line}
assert libs == {Path(os.environ["FSDP3_PERSISTENT_NCCL_LIB"]).resolve()}, libs
PY
}
if [[ $phase == build ]]; then
    stage allocator-build
    init_allocator build
    sha256sum "$allocator/nccl_allocator.so" "$allocator/.ninja_log" >"$job/extensions.sha256"
fi
verify() { (cd "$workdir" && sha256sum --quiet -c sources.sha256 sdk.sha256 extensions.sha256); }
stage allocator-reuse
verify
init_allocator reuse
grep -Fx 'ninja: no work to do.' "$job/$SLURM_JOB_ID-reuse.log"
verify
if [[ $phase == build ]]; then
    stage compile
    nvcc -std=c++17 -O3 -arch=sm_90 -lineinfo -Xptxas=-v --cudart=shared -I"$prefix/include" \
        "$suite/pause.cu" -L"$prefix/lib" -Xlinker -rpath -Xlinker "$prefix/lib" -lnccl \
        -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$job/pause" 2>&1 | tee "$job/nvcc.log"
    cd "$job"
    cuobjdump --dump-sass pause >sass.txt
    grep -q LDGMC sass.txt
    grep -Eq "SYNCS|MBARRIER" sass.txt
    sha256sum pause sass.txt >binary.sha256
    verify
    stage build-complete
    exit 0
fi
cd "$job"
sha256sum -c binary.sha256
ldd ./pause | tee linked.txt
test "$(realpath "$(awk '/libnccl.so.2 =>/ {print $3}' linked.txt)")" = "$(realpath "$FSDP3_PERSISTENT_NCCL_LIB")"
stage measure
rc=0
./pause 2>&1 | tee time.log || rc=$?
verify
(( rc == 0 )) || exit "$rc"
grep -Fx PAUSE_OUTPUTS_VERIFIED time.log
grep -Fx 'PAUSE_LAYOUT ranks=4 ctas=4 workers=16 controllers=1 steps=1024' time.log
test "$(awk '$1=="DEVICE_UUID"{print $3}' time.log | sort -u | wc -l)" = 4
sha256sum events.csv warps.csv time.log >results.sha256
stage analyze
(cd "$workdir/bridge" && uv run --no-sync python "$suite/pause_report.py" "$workdir")
sha256sum -c binary.sha256 results.sha256
sha256sum summary.csv trials.csv latency.csv >analysis.sha256
verify
stage complete
