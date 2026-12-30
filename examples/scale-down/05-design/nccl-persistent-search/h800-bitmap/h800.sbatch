#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
umask 077
job=$(pwd -P)
phase=${2:?build or gpu}
suite=examples/scale-down/05-design/nccl-persistent-search/h800-bitmap
unset LD_PRELOAD NCCL_PREFIX NCCL_ALGO NCCL_PROTO CUDA_LAUNCH_BLOCKING NCCL_PLAN_TAIL_DIAGNOSTIC
sha256sum -c sources.sha256
read -r profile gpus <experiment.txt
[[ $profile == smoke && $gpus =~ ^(4|8)$ || $profile == full && $gpus == 8 ||
   $profile == flag-kernel && $gpus =~ ^(2|4|8)$ ||
   $profile =~ ^(cost|baseline|flag|fence|warp|t50|t50-wide|red|unroll)$ && $gpus == 4 ]]
echo "BITMAP_CONFIG profile=$profile gpus=$gpus"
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
experiment="$job/bridge/examples/scale-down/04-motivation/06-ag-rs-pause/$profile"
if [[ $profile == flag-kernel ]]; then
    experiment="$job/bridge/examples/scale-down/05-design/01-bitmap"
    export BITMAP_GPUS="$gpus" BITMAP_NODE=0 BITMAP_NODES=1
    EXPECTED_BRIDGE_SHA=$(git -C "$job/bridge" rev-parse HEAD)
    export EXPECTED_BRIDGE_SHA
fi
if [[ ( $profile == unroll || $profile == flag-kernel ) && $phase == post ]]; then
    [[ $SLURM_JOB_PARTITION == cpu ]]
    sha256sum --quiet -c sdk.sha256 extensions.sha256
    bash "$experiment/common.sh" h800 post "$job" "$job/$profile"
    sha256sum --quiet -c sources.sha256 sdk.sha256 extensions.sha256
    stage complete
    exit 0
fi
if [[ $phase == post ]]; then
    [[ ( $profile == t50 || $profile == t50-wide || $profile == red ) && $SLURM_JOB_PARTITION == cpu ]]
    sha256sum --quiet -c capture.sha256 sdk.sha256 extensions.sha256
    cd "$job/bridge"
    for report in "$job"/cta*/p*/metrics.nsys-rep; do
        nsys export --type sqlite --output "${report%.nsys-rep}.sqlite" \
          --tables='^StringIds$,^CUPTI_ACTIVITY_KIND_KERNEL$,^GPU_METRICS$,^TARGET_INFO_GPU_METRICS$,^TARGET_INFO_GPU$' "$report"
    done
    uv run --no-sync python "$suite/t50.py" "$job"
    cd "$job"
    sha256sum *.csv >results.sha256
    sha256sum -c results.sha256
    stage complete
    exit 0
fi
export MEGATRON_LM_DIR="$job/mcore" PYTHONPATH="$job/mcore:$job/bridge/src" PYTHONDONTWRITEBYTECODE=1
export TORCH_CUDA_ARCH_LIST=9.0 TORCH_EXTENSIONS_DIR="$job/torch-extensions" MAX_JOBS=8
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_MAX_CONNECTIONS=32
export NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_MULTIMEM_SPECIALIZE=1 NCCL_DEBUG=WARN
allocator="$job/mcore/megatron/core/build"
test "$(realpath -m "$allocator")" = "$allocator"
prefix="$job/sdk/build-sm_90-bitmap-probe"
patch="$job/bridge/install/patches/nccl-2.32.3-persistent-multimem-ag-rs-search.patch"
trap 'if [[ -f "$allocator/build.ninja" ]]; then cp "$allocator/build.ninja" "$job/$SLURM_JOB_ID-build.ninja"; fi' EXIT
nvcc --version
g++ --version
if [[ $phase == build ]]; then
    [[ $SLURM_JOB_PARTITION == cpu && ! -e $allocator/nccl_allocator.so && ! -e sdk ]]
    mkdir torch-extensions stubs
    ln -s "$CUDA_HOME/lib64/stubs/libcuda.so" "$job/stubs/libcuda.so.1"
    git clone -q --local --no-hardlinks nccl sdk
    test "$(git -C sdk rev-parse HEAD)" = "$(git -C nccl rev-parse HEAD)"
    stage nccl-build
    bash bridge/install/install-nccl-2.32.3-persistent-multimem-ag-rs-search.sh \
        --arch sm_90 --jobs 8 --bitmap-probe --dest "$job/sdk" --host-test
    stage probe-build
    sha256sum "$prefix/include/nccl.h" "$prefix/lib/libnccl.so.2" "$patch" >sdk.sha256
    if [[ $profile != flag-kernel ]]; then
        nvcc -std=c++17 -O3 -arch=sm_90 --cudart=shared -DBITMAP_GPUS="$gpus" -I"$prefix/include" -I"$job/sdk/src/include" \
            "$job/bridge/$suite/latency.cu" -L"$prefix/lib" -Xlinker -rpath -Xlinker "$prefix/lib" -lnccl \
            -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$job/latency"
        sha256sum "$job/latency" >>sdk.sha256
    fi
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$job/stubs"
else
    [[ $phase == gpu && $SLURM_JOB_PARTITION == normal ]]
    sha256sum -c sdk.sha256 extensions.sha256
    nvidia-smi -q >inventory.txt
fi
# The build tree is derived from the immutable tag and the exact pinned Git patch.
# Check it against a temporary index rather than accepting arbitrary local edits.
export GIT_INDEX_FILE="$job/expected-$SLURM_JOB_ID.index"
git -C sdk read-tree HEAD
git -C sdk apply --cached "$patch"
git -C sdk diff --exit-code -- src makefiles
test -z "$(git -C sdk ls-files --others --exclude-standard -- src makefiles)"
unset GIT_INDEX_FILE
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
verify() { (cd "$job" && sha256sum -c sources.sha256 sdk.sha256 extensions.sha256); }
stage allocator-reuse
verify
init_allocator reuse
grep -Fx 'ninja: no work to do.' "$job/$SLURM_JOB_ID-reuse.log"
verify
if [[ $profile == unroll || $profile == flag-kernel ]]; then
    stage "$profile-$phase"
    bash "$experiment/common.sh" h800 "$phase" "$job" "$job/$profile"
    verify
    stage "$phase-complete"
    exit 0
fi
if [[ $phase == build ]]; then stage build-complete; exit 0; fi
ldd "$job/latency" | tee "$job/linked.txt"
test "$(realpath "$(awk '/libnccl.so.2 =>/ {print $3}' "$job/linked.txt")")" = "$(realpath "$FSDP3_PERSISTENT_NCCL_LIB")"
stage benchmark-initialization
outputs=(warps.csv trials.csv summary.csv effects.csv)
latency_args=("$job/warps.csv")
analysis_args=("$job")
if [[ $profile == smoke ]]; then
    latency_args+=("$job/quiet.csv")
    analysis_args+=(--smoke-gpus "$gpus")
    outputs+=(quiet.csv)
elif [[ $profile == cost ]]; then
    latency_args=(--cost "$job/cost.csv")
    analysis_args=("$job" --cost)
    outputs=(cost.csv trials.csv summary.csv)
elif [[ $profile == baseline ]]; then
    latency_args=(--baseline "$job/events.csv")
    analysis_args=("$job" --baseline)
    outputs=(events.csv trials.csv summary.csv)
elif [[ $profile == flag ]]; then
    latency_args=(--flag "$job/flag.csv")
    analysis_args=("$job" --flag)
    outputs=(flag.csv trials.csv summary.csv)
elif [[ $profile == fence ]]; then
    latency_args=(--fence "$job")
    analysis_args=("$job" --fence)
    outputs=(events.csv trials.csv summary.csv)
    for v in v1 v2 v3 v4; do
        mkdir "$job/$v"
        outputs+=("$v/flag.csv" "$v/trials.csv" "$v/summary.csv")
    done
fi
rc=0
if [[ $profile == t50 || $profile == t50-wide || $profile == red ]]; then
    nsys --version
    metrics="$job/bridge/$suite/t50.config"
    for ctas in 1 2 3 4; do
        dir="$job/cta$ctas"
        mkdir "$dir"
        stage "quiet-$ctas"
        "$job/latency" "--$profile" "$dir" "$ctas" -1 || rc=$?
        verify
        (( rc == 0 )) || exit "$rc"
    done
    captures=8
    if [[ $profile == red ]]; then captures=4; fi
    for ctas in 1 2 3 4; do
        for ((rep=0; rep<captures; ++rep)); do
            dir="$job/cta$ctas/p$rep"
            mkdir "$dir"
            stage "nsys-$ctas-$rep"
            nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-event-trace=false \
              --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
              --gpu-metrics-devices=cuda-visible --gpu-metrics-set="file:$metrics" --gpu-metrics-frequency=200000 \
              --output="$dir/metrics" --export=none --stats=false \
              "$job/latency" "--$profile" "$dir" "$ctas" "$rep" 2>&1 | tee "$dir/profile.log" || rc=$?
            verify
            (( rc == 0 )) || exit "$rc"
            test -s "$dir/metrics.nsys-rep"
            grep -Fx BITMAP_OUTPUTS_VERIFIED "$dir/profile.log" >/dev/null
        done
    done
    cd "$job"
    sha256sum cta*/*.csv cta*/p*/{*.csv,*.nsys-rep,profile.log} >capture.sha256
    stage capture-complete
    exit 0
fi
if [[ $profile == warp ]]; then
    outputs=(trials.csv summary.csv)
    analysis_args=("$job" --warp)
    for ctas in 1 2 4 3; do
        stage "warp-cta-$ctas"
        mkdir "$job/cta$ctas"
        "$job/latency" --warp "$job/cta$ctas" "$ctas" || rc=$?
        verify
        (( rc == 0 )) || exit "$rc"
        outputs+=("cta$ctas/events.csv" "cta$ctas/flag.csv")
    done
else
    "$job/latency" "${latency_args[@]}" || rc=$?
fi
verify
(( rc == 0 )) || exit "$rc"
stage analysis
uv run --no-sync python "$suite/analyze.py" "${analysis_args[@]}"
cd "$job"
sha256sum "${outputs[@]}" >results.sha256
sha256sum -c results.sha256
stage complete
