# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sourced by run_h800.sh --matched via qwen27b.sh. One profile_fsdp3 loop,
# one allocation. Fields are mode, CTAs per direction, BWD/GEMM margin, AG pause.
publish_each_case=true
schedule=(serial:2:2:0 overlap:1:2:0 serial:2:4:0 overlap:2:4:0)
pause1=(3072 4096 5120 5632 6144 6656 7168 8192)
pause2=(6144 8960 10240 11264 11776 12288 13312 14336)
for i in "${!pause1[@]}"; do
    schedule+=("overlap:1:2:${pause1[i]}" "overlap:2:4:${pause2[i]}")
done
# Serial MCore cannot override forward width. Keep this reference separate.
schedule+=(serial:1:1:0)
matched_index=0
matched_devices=

configure_qwen_case() {
    local width fwd=2 current
    IFS=: read -r mode width margin cycles <<< "$1"
    flags=(--fsdp 3 --grad-comm-dtype bf16 --symmetric --multimem --persistent
        --launch-comm-first --fsdp3-strong-sync --fsdp3-ag-pause-cycles "$cycles" --fsdp3-rs-pause-cycles 0)
    unset MCORE_FSDP_FWD_CTAS MCORE_FSDP_FWD_AG_PAUSE_CYCLES MCORE_FSDP_BWD_AG_PAUSE_CYCLES
    if [[ $mode == overlap ]]; then
        flags+=(--fsdp3-ag-rs-overlap)
        export MCORE_FSDP_FWD_CTAS=$fwd MCORE_FSDP_FWD_AG_PAUSE_CYCLES=0
    else
        fwd=$width
    fi
    export NCCL_SYM_CTAS=$width NVTE_FWD_LAYERNORM_SM_MARGIN=$fwd
    export NVTE_BWD_LAYERNORM_SM_MARGIN=$margin NVTE_EXT_MARGIN_SM=$margin
    label="$mode-f$fwd-b$width-m$margin-ag$cycles-rs0"
    report="qwen35-27b-8L-full-bf16-fsdp3-persistent-H800-gpu8-cta$width-$label-seq4096-mbs1-gbs32-node0$stamp"

    matched_index=$((matched_index + 1))
    current=$(nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader)
    if (( matched_index == 1 )); then
        matched_devices=$current
        if [[ $dry == false ]]; then
            mkdir -p "$out"
            printf '%s\n' "$matched_devices" > "$out/devices.csv"
            printf '%s\n' "${schedule[@]}" > "$out/plan.txt"
        fi
    fi
    [[ $current == "$matched_devices" ]] || fail "GPU inventory changed during matched sweep"
    echo "Matched $matched_index/${#schedule[@]} start=$(date +%s) $label devices=${CUDA_VISIBLE_DEVICES:-all}"
}
