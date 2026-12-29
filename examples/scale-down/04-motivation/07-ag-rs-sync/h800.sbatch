#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
umask 077
job=$(pwd -P)
workdir=$job
phase=${2:?build or gpu}
suite=examples/scale-down/04-motivation/07-ag-rs-sync
unset LD_PRELOAD NCCL_PREFIX NCCL_ALGO NCCL_PROTO CUDA_LAUNCH_BLOCKING NCCL_PLAN_TAIL_DIAGNOSTIC
sha256sum -c sources.sha256
read -r gpus env_name mode <experiment.txt
[[ $gpus =~ ^(4|8)$ && $env_name == "$SCALE_DOWN_ENV_NAME" ]]
[[ $mode == sync || $mode == sync4 || ( $mode =~ ^(native4|paired4)$ && $gpus == 4 ) ]]
ctas=1
if [[ $mode == sync4 || $mode == paired4 ]]; then ctas=4; fi
if [[ $mode == native4 ]]; then
    export NCCL_PREFIX="$(dirname "$(realpath "$1")")/src/nccl-2.32.2/build-sm_90"
fi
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
if [[ $phase == post ]]; then
    [[ $SLURM_JOB_PARTITION == cpu ]]
    export_profile() {
        sha256sum -c capture.sha256
        nsys export --type sqlite --output metrics.sqlite \
            --tables='^StringIds$,^CUPTI_ACTIVITY_KIND_KERNEL$,^GPU_METRICS$,^TARGET_INFO_GPU_METRICS$,^TARGET_INFO_GPU$' metrics.nsys-rep
    }
    if [[ $mode != native4 ]]; then
        sha256sum --quiet -c results.sha256
        export_profile
        cd "$workdir/bridge"
        uv run --no-sync python "$suite/traffic.py" "$workdir"
        uv run --no-sync python "$suite/analyze.py" "$workdir"
        cd "$workdir"
        sha256sum traffic.csv >traffic.sha256
        sha256sum summary.csv trials.csv >analysis.sha256
    fi
    if [[ $mode == native4 || $mode == paired4 ]]; then
        native=$workdir
        if [[ $mode == paired4 ]]; then native=$workdir/native4; fi
        cd "$native"
        sha256sum --quiet -c time.sha256 profile.sha256
        export_profile
        cd "$workdir/bridge"
        uv run --no-sync python "$suite/native4/report.py" "$native"
        cd "$native"
        sha256sum trials.csv summary.csv kernels.csv traffic.csv >analysis.sha256
    fi
    stage complete
    exit 0
fi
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
if [[ $mode == native4 ]]; then
    source "$suite/native4/run.sh"
    exit 0
fi
paired_native() (
    cd "$workdir/bridge"
    job="$workdir/native4"
    source "$suite/native4/run.sh"
)
if [[ $phase == build ]]; then
    if [[ $mode == paired4 ]]; then
        mkdir "$job/native4"
        paired_native
    fi
    stage compile
    nvcc -std=c++17 -O3 -arch=sm_90 -lineinfo -Xptxas=-v --cudart=shared -I"$prefix/include" \
        -DAGRS_SYNC_CTAS="$ctas" "$suite/sync.cu" -L"$prefix/lib" -Xlinker -rpath -Xlinker "$prefix/lib" -lnccl \
        -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$job/sync" 2>&1 | tee "$job/nvcc.log"
    cd "$job"
    cuobjdump --dump-sass sync >sass.txt
    grep -q LDGMC sass.txt
    grep -Eq "SYNCS|MBARRIER" sass.txt
    sha256sum sync sass.txt >binary.sha256
    verify
    stage build-complete
    exit 0
fi
cd "$job"
sha256sum -c binary.sha256
ldd ./sync | tee linked.txt
test "$(realpath "$(awk '/libnccl.so.2 =>/ {print $3}' linked.txt)")" = "$(realpath "$FSDP3_PERSISTENT_NCCL_LIB")"
stage measure
rc=0
./sync "$gpus" time 2>&1 | tee time.log || rc=$?
verify
(( rc == 0 )) || exit "$rc"
grep -Fx SYNC_OUTPUTS_VERIFIED time.log
grep -Fx "SYNC_LAYOUT ctas=$ctas threads=512 steps=$((4096 / ctas))" time.log
sha256sum events.csv progress.csv time.log >results.sha256
stage profile
metrics="$job/bridge/examples/scale-down/05-design/nccl-persistent-search/h800-bitmap/t50.config"
nsys --version
nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-event-trace=false \
    --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    --gpu-metrics-devices=cuda-visible --gpu-metrics-set="file:$metrics" --gpu-metrics-frequency=200000 \
    --output="$job/metrics" --export=none --stats=false \
    ./sync "$gpus" profile 2>&1 | tee profile.log || rc=$?
verify
(( rc == 0 )) || exit "$rc"
grep -Fx SYNC_OUTPUTS_VERIFIED profile.log
grep -Fx "SYNC_LAYOUT ctas=$ctas threads=512 steps=$((4096 / ctas))" profile.log
test -s metrics.nsys-rep
sha256sum -c binary.sha256 results.sha256
sha256sum metrics.nsys-rep profile.log profile.csv >capture.sha256
if [[ $mode == paired4 ]]; then
    paired_native
    for run in time profile; do
        awk '$1=="DEVICE_UUID" {print $2, $3}' "$run.log" | sort >"$run.devices"
        awk '$1=="DEVICE" {print $2, $4}' "native4/$run.log" | sort >"native4/$run.devices"
        test "$(cut -d ' ' -f2 "$run.devices" | sort -u | wc -l)" = 4
        cmp time.devices "$run.devices"
        cmp time.devices "native4/$run.devices"
    done
    sha256sum time.devices profile.devices native4/{time,profile}.devices >>capture.sha256
    verify
fi
stage complete
