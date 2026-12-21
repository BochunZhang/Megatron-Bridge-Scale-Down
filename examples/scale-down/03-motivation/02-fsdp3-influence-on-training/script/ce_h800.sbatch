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
if [[ $2 == build-proxy ]]; then
    bash install/build-persistent-ce-proxy.sh "$job/proxy"
    sha256sum "$job/proxy/"{libnccl_ce_proxy.so,nccl-ce-worker} > "$job/proxy.sha256"
fi
if [[ $2 == build || $2 == build-proxy ]]; then
    make -C "$core/datasets" LIBEXT="$(uv run --no-sync python -c 'import sys,sysconfig;sys.stdout.write(sysconfig.get_config_var("EXT_SUFFIX"))')"
    initialize build
    sha256sum "$core/build/nccl_allocator.so" "$core"/datasets/helpers_cpp*.so > "$job/extensions.sha256"
    check_reuse reuse
    exit 0
fi
[[ $2 == profile-fair || $2 == profile || $2 == profile-v4 || $2 == profile-proxy ]]
out="$job/run-$SLURM_JOB_ID"
mkdir "$out"
cp "$job"/{sources.txt,sdk.sha256,extensions.sha256} "$out/"
"$NSYS_BIN" --version
nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv,noheader > "$out/inventory.csv"
if [[ $2 == profile-fair || $2 == profile-v4 || $2 == profile-proxy ]]; then
    dp=$3
    [[ $dp == 4 || $dp == 8 ]] || exit 2
    base=examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem
    inventory=$(bash scripts/scale-down/common/nvidia_gpu_info.sh)
    IFS=$'\t' read -r model visible <<< "$inventory"
    [[ $model == *H800* && $visible == "$dp" ]] || exit 2
    unset FSDP3_CE_AG NCCL_SYM_AG_STMC_PAUSE_CYCLES NCCL_SYM_RS_LDMC_PAUSE_CYCLES
    export NCCL_SYM_CTAS=$((16 / dp)) NCCL_CE_MC_SELF_IMPORT=1
    export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,TUNING
    modes=(whole chunk32)
    if [[ $2 == profile-proxy || $2 == profile-fair ]]; then
        sha256sum -c "$job/proxy.sha256"
        cp "$job/proxy.sha256" "$out/"
        modes=(whole chunk32 direct-whole direct-chunk32)
    fi
    if [[ $2 == profile-fair ]]; then
        export CE_PROFILE_MICROBATCHES=2
        modes=(serial-whole parallel-whole serial-small parallel-small)
        if [[ ${CE_PAIR_TIMING:-0} == 1 ]]; then
            modes+=(parallel-256KiB parallel-512KiB)
        fi
        echo "microbatches=$CE_PROFILE_MICROBATCHES chunk=${CE_CHUNK:-32KiB}" | tee "$out/settings.txt"
    fi
    if [[ ${CE_PROGRESS_SWEEP:-0} == 1 ]]; then
        [[ $2 == profile-fair && ${CE_PAIR_TIMING:-0} == 1 ]] || exit 2
        modes=(parallel-512KiB parallel-256KiB)
        echo "RS first-data gate=${FSDP3_RS_FIRST_DATA:?}" >> "$out/settings.txt"
    fi
    for mode in "${modes[@]}"; do
        export FSDP3_CE_STREAM_OVERLAP=0
        if [[ $mode == parallel-* ]]; then export FSDP3_CE_STREAM_OVERLAP=1; fi
        unset FSDP3_CE_PROXY_DIR
        export FSDP3_CE_BACKEND=auto
        if [[ $mode == direct-* ]]; then export FSDP3_CE_BACKEND=direct; fi
        if [[ ( $2 == profile-proxy || $2 == profile-fair ) && $mode != direct-* ]]; then
            export FSDP3_CE_PROXY_DIR="$job/proxy"
        fi
        flags=(--fsdp3-enable-copy-engine-multimem-allgather)
        if [[ $mode == *-small ]]; then
            flags+=(--fsdp3-enable-copy-engine-multimem-allgather-granularity "${CE_CHUNK:-32KiB}")
        fi
        if [[ $mode == *chunk32 ]]; then
            flags+=(--fsdp3-enable-copy-engine-multimem-allgather-granularity 32MiB)
        fi
        if [[ $mode == parallel-*KiB ]]; then
            flags+=(--fsdp3-enable-copy-engine-multimem-allgather-granularity "${mode#parallel-}")
        fi
        mkdir "$out/$mode"
        if [[ ${CE_PAIR_TIMING:-0} == 1 ]]; then export FSDP3_CE_TIMING_DIR="$out/$mode"; fi
        export NCCL_DEBUG_FILE="$out/$mode/nccl-%p.log"
        echo "DP=$dp RS_CTAs=$NCCL_SYM_CTAS mode=$mode backend=$FSDP3_CE_BACKEND" | tee -a "$out/settings.txt"
        check_reuse "$mode"
        rc=0
        bash "$base/01_baseline.sh" --model 27b --bf16-rs-only --cuda-graph on --nvlink-only \
            --output-dir "$out/$mode" "${flags[@]}" || rc=$?
        sha256sum -c "$job/extensions.sha256"
        sha256sum -c "$job/sdk.sha256"
        if [[ $2 == profile-proxy || $2 == profile-fair ]]; then sha256sum -c "$job/proxy.sha256"; fi
        (( rc == 0 )) || exit "$rc"
        train_logs=("$out/$mode/"*/node0/train.log)
        [[ ${#train_logs[@]} == 1 ]]
        grep -Eq 'iteration +10/ +10 .*number of skipped iterations: +0 .*number of nan iterations: +0' "${train_logs[0]}"
        if [[ ( $2 == profile-proxy || $2 == profile-fair ) && $mode != direct-* ]]; then
            grep -F 'CE_PROXY owned output' "${train_logs[0]}"
            grep -F 'CE_PROXY graph=' "${train_logs[0]}"
        elif [[ $mode == direct-* ]] && grep -q CE_PROXY "${train_logs[0]}"; then
            echo "Unexpected proxy in direct control" >&2
            exit 1
        fi
        if [[ ${CE_PAIR_TIMING:-0} == 1 ]]; then
            for ((rank=0; rank<dp; rank++)); do
                for step in 4 5 6; do
                    test "$(wc -l < "$out/$mode/pairs-$rank-$step.csv")" -gt 1
                done
            done
        fi
        reports=("$out/$mode/"*/node0/*.nsys-rep)
        [[ ${#reports[@]} == 1 && -s ${reports[0]} ]]
        sha256sum "${reports[0]}" >> "$out/reports.sha256"
    done
    exit 0
fi
export FSDP3_SERIAL_ONLY=1
for cta in 1 2; do
    export FSDP3_CE_AG=1 RESULTS_ROOT="$out/ce-1"
    echo "RS CTA=$cta CE AG=1" | tee -a "$out/settings.txt"
    check_reuse "cta$cta-ce1"
    rc=0
    bash examples/scale-down/03-motivation/02-fsdp3-influence-on-training/02-qwen-27b/run_h800.sh 8 "$cta" || rc=$?
    sha256sum -c "$job/extensions.sha256"
    sha256sum -c "$job/sdk.sha256"
    (( rc == 0 )) || exit "$rc"
done
find "$out" -name '*.nsys-rep' -size +0c > "$out/reports.txt"
test "$(wc -l < "$out/reports.txt")" -eq 2
# Audit both reports after collection so a fallback never passes as CE timing.
for cta in 1 2; do
    reports=("$out/ce-1/dp8-cta$cta/serial/"*/node0/*.nsys-rep)
    test "${#reports[@]}" -eq 1
    db="$out/cta$cta.sqlite"
    "$NSYS_BIN" export --type=sqlite --output="$db" \
        '--tables=^CUPTI_ACTIVITY_KIND_KERNEL$,^CUPTI_ACTIVITY_KIND_MEMCPY$,^StringIds$' "${reports[0]}"
    uv run --no-sync python - "$db" "$cta" <<'PY'
import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])
for gpu in range(8):
    kernels = db.execute(
        "SELECT start, end, gridX, value FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id "
        "WHERE deviceId=? AND (value LIKE '%Persistent%' OR value LIKE '%AllGather%') ORDER BY start",
        (gpu,),
    ).fetchall()
    if any("AllGather" in name for _, _, _, name in kernels):
        raise SystemExit(f"GPU {gpu}: found AllGather kernel instead of CE")
    # Four microbatches, each with output RS and eight layer RS launches.
    if len(kernels) != 36 or any(grid != int(sys.argv[2]) for _, _, grid, _ in kernels):
        raise SystemExit(f"GPU {gpu}: unexpected persistent RS count or CTA grid")
    copies = db.execute(
        "SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=? AND bytes >= 1048576",
        (gpu,),
    ).fetchall()
    for mb in range(4):
        for index in range(9 * mb + 1, 9 * mb + 7):
            end_rs = kernels[index][1]
            next_rs = kernels[index + 1][0]
            if not any(end_rs <= start < end <= next_rs for start, end in copies):
                raise SystemExit(f"GPU {gpu}: missing CE data copy after RS {index}")
PY
    echo "Verified persistent RS then CE copies for CTA=$cta" | tee -a "$out/settings.txt"
done
