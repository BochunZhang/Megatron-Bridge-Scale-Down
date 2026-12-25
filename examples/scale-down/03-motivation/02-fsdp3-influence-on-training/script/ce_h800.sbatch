#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
umask 077
job=$PWD
unset LD_PRELOAD NCCL_ALGO NCCL_PROTO NCCL_SYM_KERNEL NCCL_SYM_CTAS CUDA_LAUNCH_BLOCKING
prefix=$(realpath "${NCCL_PREFIX:?}")
# Pair build-qwen with profile-qwen. The default venv may lack Apex CUDA extensions.
if [[ $2 == build-qwen || $2 == profile-qwen ]]; then
    : "${SCALE_DOWN_ENV_NAME:?Select the Qwen environment with fused weight-gradient support}"
    export CHECK_QWEN_WGRAD=1
fi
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
import sys
from pathlib import Path
from megatron.core import nccl_allocator
import megatron.bridge

root = Path(os.environ["MEGATRON_LM_DIR"]).resolve()
assert Path(nccl_allocator.__file__).resolve() == root / "megatron/core/nccl_allocator.py"
assert Path(megatron.bridge.__file__).resolve().is_relative_to(Path.cwd() / "src")
if os.environ.get("CHECK_QWEN_WGRAD") == "1":
    import fused_weight_gradient_mlp_cuda as wgrad
    from megatron.core.tensor_parallel import layers

    env = Path(os.environ["UV_PROJECT_ENVIRONMENT"]).resolve()
    extension = Path(wgrad.__file__).resolve()
    if Path(sys.prefix).resolve() != env or not extension.is_relative_to(env):
        raise RuntimeError(f"Unexpected Qwen environment {sys.prefix}, extension {extension}")
    if not layers._grad_accum_fusion_available or not callable(wgrad.wgrad_gemm_accum_fp32):
        raise RuntimeError("MCore cannot use fused FP32 weight-gradient accumulation")
    sys.stderr.write(f"Qwen fused wgrad verified: {extension}\n")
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
if [[ $2 == build || $2 == build-proxy || $2 == build-qwen ]]; then
    make -C "$core/datasets" LIBEXT="$(uv run --no-sync python -c 'import sys,sysconfig;sys.stdout.write(sysconfig.get_config_var("EXT_SUFFIX"))')"
    initialize build
    sha256sum "$core/build/nccl_allocator.so" "$core"/datasets/helpers_cpp*.so > "$job/extensions.sha256"
    check_reuse reuse
    exit 0
fi
[[ $2 == profile || $2 == profile-v4 || $2 == profile-proxy || $2 == profile-qwen ]]
out="$job/run-$SLURM_JOB_ID"
mkdir "$out"
cp "$job"/{sources.txt,sdk.sha256,extensions.sha256} "$out/"
"$NSYS_BIN" --version
nvidia-smi -q > "$out/inventory.txt"
if [[ $2 == profile-qwen ]]; then
    dp=$3
    shift 3
    [[ $dp == 4 || $dp == 8 ]] && (( $# > 0 )) || exit 2
    base=examples/scale-down/03-motivation/02-fsdp3-influence-on-training/02-qwen-27b
    unset FSDP3_CE_AG FSDP3_SERIAL_ONLY NCCL_SYM_AG_STMC_PAUSE_CYCLES NCCL_SYM_RS_LDMC_PAUSE_CYCLES
    spec_index=0
    for spec in "$@"; do
        spec_index=$((spec_index + 1))
        mode=${spec%%:*}
        cta=${spec#*:}
        args=(--gpu "$dp" --results-root "$out")
        case $mode in
            matched)
                [[ $dp == 8 && $spec == matched && $# == 1 ]] || exit 2
                entry=run_h800.sh
                args=(--matched "${args[@]}") ;;
            e2e|e2e-sync)
                [[ $cta =~ ^0[0-8]$ ]] || exit 2
                if [[ $mode == e2e-sync ]]; then args+=(--sync); fi
                entries=("$base"/../05-qwen-27b-end-to-end/run_h800_"${cta}"_*.sh)
                [[ ${#entries[@]} == 1 && -f ${entries[0]} ]] || exit 2
                entry="../05-qwen-27b-end-to-end/${entries[0]##*/}" ;;
            sweep)
                # A short ordered list allows interleaving candidates with zero controls.
                if [[ $cta == *:* ]]; then
                    [[ $cta =~ ^(01|03|05:(fwd|bwd)|06:(4|6|8)):[0-9]+(,[0-9]+)*$ ]] || exit 2
                    args+=(--pause "${cta##*:}")
                    selection=${cta%:*}
                    cta=${cta%%:*}
                    if [[ $cta == 05 ]]; then args+=(--phase "${selection#*:}"); fi
                    if [[ $cta == 06 ]]; then args+=(--ag-warps "${selection#*:}"); fi
                fi
                [[ $cta =~ ^0[1356]$ ]] || exit 2
                entries=("$base"/../04-qwen-27b-pause-sweep/run_h800_"${cta}"_*.sh)
                [[ ${#entries[@]} == 1 && -f ${entries[0]} ]] || exit 2
                entry="../04-qwen-27b-pause-sweep/${entries[0]##*/}" ;;
            triton)
                [[ $cta == 00 ]] || exit 2
                args+=(--gemm-backend triton)
                entry=../03-qwen-27b/run_h800_00_fsdp_no_overlap_baseline.sh ;;
            cluster)
                [[ $cta == 2 ]] || exit 2
                args+=(--gemm-margin 2 --compare-clusters)
                entry=../03-qwen-27b/run_h800_00_fsdp_no_overlap_baseline.sh ;;
            margin)
                [[ $cta == 1 || $cta == 2 ]] || exit 2
                args+=(--gemm-margin "$cta")
                entry=../03-qwen-27b/run_h800_00_fsdp_no_overlap_baseline.sh ;;
            suite|suite-kv128)
                [[ $cta =~ ^0[0-7]$ ]] || exit 2
                if [[ $mode == suite-kv128 ]]; then
                    [[ $cta == 07 ]] || exit 2
                    args+=(--kv-channels 128)
                fi
                entries=("$base"/../03-qwen-27b/run_h800_"${cta}"_*.sh)
                [[ ${#entries[@]} == 1 && -f ${entries[0]} ]] || exit 2
                entry="../03-qwen-27b/${entries[0]##*/}" ;;
            ddp) entry=run_h800_ddp.sh ;;
            pause) entry=run_h800_pause.sh; args+=(--cta "$cta") ;;
            compare) entry=run_h800_no_overlap.sh; args+=(--cta "$cta" --compare) ;;
            [0-5]) entry=run_h800.sh; args+=(--cta "$cta" --case "$mode") ;;
            *) exit 2 ;;
        esac
        echo "DP=$dp spec=$spec" | tee -a "$out/settings.txt"
        if [[ $mode == sweep ]]; then
            check_reuse "$mode-$cta-$spec_index"
        else
            check_reuse "$mode-$cta"
        fi
        rc=0
        bash "$base/$entry" "${args[@]}" || rc=$?
        sha256sum -c "$job/extensions.sha256"
        sha256sum -c "$job/sdk.sha256"
        (( rc == 0 )) || exit "$rc"
    done
    shopt -s nullglob
    nodes=("$out"/*-simplify/*/node0 "$out"/h800/*_simplify/*/*/node0
        "$out"/05-qwen-27b-end-to-end*/h800/*_simplify/*/*/node0)
    shopt -u nullglob
    (( ${#nodes[@]} > 0 )) || exit 1
    if [[ $mode == matched ]]; then
        planned=$(wc -l < "$out"/dp8-matched-*/plan.txt)
        [[ ${#nodes[@]} == "$planned" ]] || exit 1
    fi
    reports=()
    for node in "${nodes[@]}"; do
        reports+=("$node"/*.nsys-rep)
        log="$node/train.log"
        grep -Eq 'iteration +10/ +10 .*number of skipped iterations: +0 .*number of nan iterations: +0' "$log"
    done
    sha256sum "${reports[@]}" > "$out/reports.sha256"
    exit 0
fi
if [[ $2 == profile-v4 || $2 == profile-proxy ]]; then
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
    if [[ $2 == profile-proxy ]]; then
        sha256sum -c "$job/proxy.sha256"
        cp "$job/proxy.sha256" "$out/"
        modes=(whole chunk32 direct-whole direct-chunk32)
    fi
    for mode in "${modes[@]}"; do
        unset FSDP3_CE_PROXY_DIR
        export FSDP3_CE_BACKEND=auto
        if [[ $mode == direct-* ]]; then export FSDP3_CE_BACKEND=direct; fi
        if [[ $2 == profile-proxy && $mode != direct-* ]]; then
            export FSDP3_CE_PROXY_DIR="$job/proxy"
        fi
        flags=(--fsdp3-enable-copy-engine-multimem-allgather)
        if [[ $mode == *chunk32 ]]; then
            flags+=(--fsdp3-enable-copy-engine-multimem-allgather-granularity 32MiB)
        fi
        mkdir "$out/$mode"
        export NCCL_DEBUG_FILE="$out/$mode/nccl-%p.log"
        echo "DP=$dp RS_CTAs=$NCCL_SYM_CTAS mode=$mode backend=$FSDP3_CE_BACKEND" | tee -a "$out/settings.txt"
        check_reuse "$mode"
        rc=0
        bash "$base/01_baseline.sh" --model 27b --bf16-rs-only --cuda-graph on --nvlink-only --no-postprocess \
            --output-dir "$out/$mode" "${flags[@]}" || rc=$?
        sha256sum -c "$job/extensions.sha256"
        sha256sum -c "$job/sdk.sha256"
        if [[ $2 == profile-proxy ]]; then sha256sum -c "$job/proxy.sha256"; fi
        (( rc == 0 )) || exit "$rc"
        train_logs=("$out/$mode/"*/node0/train.log)
        [[ ${#train_logs[@]} == 1 ]]
        grep -Eq 'iteration +10/ +10 .*number of skipped iterations: +0 .*number of nan iterations: +0' "${train_logs[0]}"
        if [[ $2 == profile-proxy && $mode != direct-* ]]; then
            grep -F 'CE_PROXY owned output' "${train_logs[0]}"
            grep -F 'CE_PROXY graph=' "${train_logs[0]}"
        elif [[ $mode == direct-* ]] && grep -q CE_PROXY "${train_logs[0]}"; then
            echo "Unexpected proxy in direct control" >&2
            exit 1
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
    bash examples/scale-down/03-motivation/02-fsdp3-influence-on-training/02-qwen-27b/run_h800.sh 8 "$cta" --no-launch-comm-first || rc=$?
    sha256sum -c "$job/extensions.sha256"
    sha256sum -c "$job/sdk.sha256"
    (( rc == 0 )) || exit "$rc"
done
find "$out" -name '*.nsys-rep' -size +0c > "$out/reports.txt"
test "$(wc -l < "$out/reports.txt")" -eq 2
# Preserve raw evidence for offline CE verification. Collection alone does not validate CE.
for cta in 1 2; do
    reports=("$out/ce-1/dp8-cta$cta/serial/"*/node0/*.nsys-rep)
    [[ ${#reports[@]} == 1 && -s ${reports[0]} ]]
    sha256sum "${reports[0]}" >> "$out/reports.sha256"
done
