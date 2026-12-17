#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# One allocation per world size. Only Case 4 enables TP QoS.
set -euo pipefail
dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "${1:-}" in
    4) cases=(01-dp4);;
    8) cases=(02-dp8 03-tp2-dp4 04-tp2-dp4-qos);;
    *) echo "Usage: $0 4|8 [--dry-run]" >&2; exit 2;;
esac
gpus=$1
shift
[[ $# == 0 || ( $# == 1 && "$1" == --dry-run ) ]] || exit 2
inventory=$(bash "$dir/../../../../../scripts/scale-down/common/nvidia_gpu_info.sh")
IFS=$'\t' read -r model visible <<< "$inventory"
[[ "$model" == *H800* && "$visible" == "$gpus" ]] || { echo "Expected $gpus visible H800 GPUs" >&2; exit 2; }
root="${RESULTS_ROOT:-$dir/../../../../../results/01-analyse-h800/04-fsdp3-comm/07-fsdp3-multimem/ag-rs-overlap/$(date +%y%m%d-%H%M%S)}"
unset NCCL_ALGO NCCL_PROTO NCCL_SYM_KERNEL NCCL_SYM_AG_STMC_CHANNELS NCCL_SYM_RS_LDMC_CHANNELS
unset NCCL_SYM_AG_STMC_PAUSE_CYCLES NCCL_SYM_RS_LDMC_PAUSE_CYCLES UB_SKIPMC
common=(--persistent --cuda-graph on --fsdp3-ag-rs-overlap --nvlink-only)
failed=0
run_case() {
    local label=$1
    shift
    local rc=0
    printf '%s START %s\n' "$(date +%FT%T%z)" "$label" >&2
    bash "$@" || rc=$?
    printf '%s EXIT %s rc=%d\n' "$(date +%FT%T%z)" "$label" "$rc" >&2
    if ((rc != 0)); then failed=1; fi
}
for label in "${cases[@]}"; do
    export RESULTS_ROOT="$root/$label"
    case "$label" in
        *tp2*)
            export NCCL_SYM_CTAS=4
            flags=(--fsdp3-tp-overlap-only)
            [[ "$label" != *-qos ]] || flags+=(--fsdp3-enable-qos-tensor-parallel-awareness)
            run_case "$label-bf16" "$dir/02_tp_with_fsdp3.sh" "${common[@]}" "${flags[@]}" --bf16 "$@"
            run_case "$label-fp8" "$dir/02_tp_with_fsdp3.sh" "${common[@]}" "${flags[@]}" "$@"
            ;;
        *)
            export NCCL_SYM_CTAS=$((16 / gpus))
            run_case "$label" "$dir/01_baseline.sh" "${common[@]}" --bf16-rs-only "$@"
            ;;
    esac
done
exit "$failed"
