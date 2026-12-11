#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0.
set -euo pipefail

study_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_root="$(cd "${study_dir}/../../../.." && pwd)"
launcher="${repo_root}/examples/scale-down/01-analyse/04-fsdp3-comm/run_pretrain_fsdp3.sh"
study="$1"
shift
gpus=""
profile=nsys
grad_comm_dtype=bf16
dry_run=false
nccl_lib="${NCCL_LIB:-}"
pause_pairs=()

usage() {
    if [[ "${study}" == pause ]]; then
        printf '%s\n' 'Usage: 02_single_sm_with_pause_benefit.sh [--pause AG,RS] [options]'
        printf '%s\n' 'Repeat --pause for explicit pairs of SM cycles. Defaults to 0, 256, 1024, 2048, 4096 on both collectives.'
    else
        printf '%s\n' 'Usage: 01_single_sm_benefit.sh [options]'
    fi
    cat <<'USAGE'
  --gpus 4|8            GPUs on one node (GB200: default 4; Hopper: default 8)
  --profile none|nsys   Nsight Systems trace by default; use none for timing
  --grad-comm-dtype bf16|fp32
                        Gradient reduce-scatter dtype for all cases (default: bf16)
  --nccl-lib PATH       Preload this NCCL library (or set NCCL_LIB)
  --dry-run             Print the resolved cases
USAGE
}

die() { printf '%s\n' "$*" >&2; exit 2; }

while (( $# )); do
    case "$1" in
        --gpus)
            [[ "${2:-}" == 4 || "${2:-}" == 8 ]] || die "--gpus must be 4 or 8"
            gpus="$2"
            shift 2;;
        --profile)
            [[ "${2:-}" == none || "${2:-}" == nsys ]] || die "--profile must be none or nsys"
            profile="$2"
            shift 2;;
        --grad-comm-dtype)
            [[ "${2:-}" == bf16 || "${2:-}" == fp32 ]] || die "--grad-comm-dtype must be bf16 or fp32"
            grad_comm_dtype="$2"
            shift 2;;
        --nccl-lib)
            [[ -n "${2:-}" && "$2" != -* ]] || die "--nccl-lib needs a path"
            nccl_lib="$2"
            shift 2;;
        --pause)
            [[ "${study}" == pause ]] || die "--pause is available in experiment 02"
            [[ "${2:-}" =~ ^(0|[1-9][0-9]{0,9}),(0|[1-9][0-9]{0,9})$ ]] &&
                (( BASH_REMATCH[1] <= 4294967295 && BASH_REMATCH[2] <= 4294967295 )) ||
                die "--pause needs two nonnegative uint32 cycle counts (AG,RS)"
            pause_pairs+=("$2")
            shift 2;;
        --dry-run) dry_run=true; shift;;
        -h|--help) usage; exit 0;;
        *) die "Unknown option: $1";;
    esac
done

inventory="$(bash "${repo_root}/scripts/scale-down/common/nvidia_gpu_info.sh")"
IFS=$'\t' read -r gpu_model visible_gpus <<< "${inventory}"
case "${gpu_model}" in
    *GB200*) platform=gb200; default_gpus=4; nccl_build=build; rms_margin=8;;
    *H100*|*H200*|*H800*|*H20*) platform=hopper; default_gpus=8; nccl_build=build-sm_90; rms_margin=2;;
    *) die "Unsupported GPU model: ${gpu_model}";;
esac
gpus="${gpus:-${default_gpus}}"
(( gpus <= default_gpus )) || die "GB200 supports up to 4 GPUs on a single node"
(( gpus <= visible_gpus )) || die "Requested ${gpus} GPUs, found ${visible_gpus} visible ${gpu_model} GPUs"

# Match the largest default multicast CTA budget of the platform and DP size.
if [[ "${platform}" == hopper && "${gpus}" == 4 ]]; then rms_margin=4; fi
export NVTE_FWD_LAYERNORM_SM_MARGIN="${rms_margin}" NVTE_BWD_LAYERNORM_SM_MARGIN="${rms_margin}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"

run_date="$(date +%y%m%d-%H%M%S)"
results_root="${RESULTS_ROOT:-${repo_root}/results}"
results_root="${results_root%/}"
study_path="03-nccl-motivation/01-fsdp3-influnce-on-gemm"
if [[ "${study}" == pause ]]; then
    experiment_dir=02_single_sm_with_pause_benefit
    nccl_lib="${nccl_lib:-${repo_root}/nccl/nccl-2.32.3-multimem-ag-rs/${nccl_build}/lib/libnccl.so.2}"
else
    experiment_dir=01_single_sm_benefit
fi
case "/${results_root}/" in
    *"/${study_path}/${experiment_dir}/"*) ;;
    *"/${study_path}/"*) results_root+="/${experiment_dir}";;
    */03-nccl-motivation/) results_root+="/${study_path#*/}/${experiment_dir}";;
    *) results_root+="/${study_path}/${experiment_dir}";;
esac
output_dir="${results_root}/${platform}-${gpus}gpu/${run_date}-$$"
[[ -z "${nccl_lib}" || "${nccl_lib}" == /* ]] || nccl_lib="${PWD}/${nccl_lib}"
cd "${repo_root}"
printf '%s, DP=%s, RMSNorm SM margin=%s, profile=%s, results=%s\n' \
    "${gpu_model}" "${gpus}" "${rms_margin}" "${profile}" "${output_dir}" >&2
# Let the shared launcher select STMC/LDMC. Clear inherited CTA and pause settings.
unset NCCL_ALGO NCCL_PROTO NCCL_SYM_KERNEL NCCL_CTA_POLICY NCCL_MIN_CTAS NCCL_MAX_CTAS
unset NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS NCCL_MIN_NRINGS NCCL_MAX_NRINGS
export NCCL_COMM_SPLIT_SHARE_RESOURCES=0 NCCL_SYM_NOWIN_ENABLE=0
export NCCL_SYM_AG_STMC_CHANNELS=0 NCCL_SYM_RS_LDMC_CHANNELS=0
export NCCL_SYM_AG_STMC_PAUSE_CYCLES=0 NCCL_SYM_RS_LDMC_PAUSE_CYCLES=0 NCCL_SYM_AG_STMC_RS_PAUSE_CYCLES=0

common=(
    --model 27b --num-layers 8 --full --seq 4096 --precision bf16
    --tp 1 --cp 1 --ep 1 --gpus "${gpus}" --nproc-per-node "${gpus}" --nnodes 1 --node-rank 0
    --mbs 1 --gbs "$((4 * gpus))" --cuda-graph off --keep-gpu-clocks
    --symmetric --multimem --override 'dist.high_priority_stream_groups=[dp_cp,ep_dp]'
    --override model.kv_channels=128 --override dataset.create_attention_mask=false
    # Scale the gradients before SUM on the wire.
    --override ddp.gradient_reduce_div_fusion=false
    --train-iters 30 --profile "${profile}" --profile-start 12 --profile-end 13
    --results-root "${output_dir}" --run-date "${run_date}" --stable-result-dir
)
[[ "${profile}" != nsys ]] || common+=(--nsys-report-only)
[[ "${dry_run}" == false ]] || common+=(--dry-run)

fsdp=(
    --fsdp 3 --grad-comm-dtype "${grad_comm_dtype}"
    --override ddp.fsdp3_all_gather_after_previous_layer_gradient_accumulation=true
)
ddp_reduce_in_fp32=false
if [[ "${grad_comm_dtype}" == fp32 ]]; then
    ddp_reduce_in_fp32=true
fi
ddp=(
    --fsdp ddp --ddp-overlap
    # Bridge applies mixed precision settings to the DDP config at setup.
    --override "mixed_precision.grad_reduce_in_fp32=${ddp_reduce_in_fp32}"
    --override "ddp.grad_reduce_in_fp32=${ddp_reduce_in_fp32}"
    --override optimizer.overlap_param_gather_with_optimizer_step=false
    --override comm_overlap.overlap_param_gather_with_optimizer_step=false
)

launch=(bash "${launcher}")
if [[ -n "${nccl_lib}" ]]; then
    # Keep other user libraries and replace an NCCL already selected by the shell.
    nccl_preload="${nccl_lib}"
    IFS=': ' read -r -a preloads <<< "${LD_PRELOAD:-}"
    for lib in ${preloads[@]+"${preloads[@]}"}; do
        case "${lib##*/}" in
            ''|libnccl.so|libnccl.so.*) ;;
            *) nccl_preload+=":${lib}" ;;
        esac
    done
    printf 'NCCL library %s\n' "${nccl_lib}" >&2
    if [[ "${dry_run}" == false ]]; then
        [[ -r "${nccl_lib}" ]] || die "Cannot read NCCL library ${nccl_lib}"
        if [[ "${study}" == pause ]]; then
            grep -aFq 'NCCL version 2.32.3-multimem-ag-rs+cuda' "${nccl_lib}" ||
                die "Experiment 02 requires NCCL 2.32.3-multimem-ag-rs at ${nccl_lib}"
        fi
        nccl_probe="$(LD_PRELOAD="${nccl_preload}" bash "${repo_root}/install/probe-torch-nccl-version.sh")"
        loaded_nccl="$(awk '/^runtime.libnccl_realpath: / {sub(/^[^:]+: /, ""); print}' <<< "${nccl_probe}")"
        [[ "${loaded_nccl}" == "$(realpath -- "${nccl_lib}")" ]] ||
            die "Expected PyTorch to load only ${nccl_lib}, found ${loaded_nccl:-none}"
        mkdir -p "${output_dir}"
        printf '%s\n' "${nccl_probe}" > "${output_dir}/nccl-runtime.txt"
        launch=(env "LD_PRELOAD=${nccl_preload}" "${launch[@]}")
    fi
fi

if [[ "${study}" == pause ]]; then
    if (( ${#pause_pairs[@]} == 0 )); then
        pause_pairs=(0,0 256,256 1024,1024 2048,2048 4096,4096)
    fi
    for pair in "${pause_pairs[@]}"; do
        IFS=, read -r ag_cycles rs_cycles <<< "${pair}"
        NCCL_SYM_CTAS=0 NCCL_SYM_AG_STMC_CHANNELS=1 NCCL_SYM_RS_LDMC_CHANNELS=1 \
            NCCL_SYM_AG_STMC_PAUSE_CYCLES="${ag_cycles}" NCCL_SYM_RS_LDMC_PAUSE_CYCLES="${rs_cycles}" \
            "${launch[@]}" "${common[@]}" "${fsdp[@]}" --run-name "fsdp3-1cta-ag${ag_cycles}-rs${rs_cycles}"
    done
else
    NCCL_SYM_CTAS=0 "${launch[@]}" "${common[@]}" "${fsdp[@]}" --run-name fsdp3-default
    NCCL_SYM_CTAS=1 "${launch[@]}" "${common[@]}" "${fsdp[@]}" --run-name fsdp3-1cta
    if [[ "${platform}" == gb200 && "${gpus}" == 4 ]]; then
        NCCL_SYM_CTAS=2 "${launch[@]}" "${common[@]}" "${fsdp[@]}" --run-name fsdp3-2cta
    fi
    NCCL_SYM_CTAS=0 "${launch[@]}" "${common[@]}" "${ddp[@]}" --run-name ddp-forward-overlap
fi
