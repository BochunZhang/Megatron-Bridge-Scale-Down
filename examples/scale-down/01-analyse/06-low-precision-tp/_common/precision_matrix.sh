# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Licensed under the Apache License, Version 2.0.
# shellcheck shell=bash

precision_matrix_usage() {
    printf 'Usage: %s [options]\n\n' "${0##*/}"
    cat <<'USAGE'
Benchmark eight gated full-attention decoder layers at sequence length 4096
with the model recipe's layer dimensions, sequence parallelism, and CUDA graphs.

USAGE
    if [[ "$1" == 3 ]]; then
        cat <<'USAGE'
  --gpus N                      Total GPU count (default: 16)
  --tp N                        Tensor parallel size (default: 4)
  --fsdp N                      FSDP-3 group size (default: 4)
  --nproc-per-node N             GPUs per node (default: 4)

The total GPU count equals TP times the FSDP-3 group size. With two values
given, the third is inferred. A lone --fsdp uses TP=4 to set the GPU count.
For multi-node runs, set the same MASTER_ADDR, MASTER_PORT and RUN_DATE on
all nodes and set NODE_RANK on each node. The default ten cases use consecutive
ports starting at MASTER_PORT (default: 29501).

USAGE
    else
        printf 'DDP uses 4 GPUs on one node with TP=4 and DP=1.\n\n'
    fi
    cat <<'USAGE'
  --model qwen35-27b|qwen38-27b   Text-only mock-data recipe (default: qwen35-27b)
  --precision PRECISION[,PRECISION...]
                                 bf16, mxfp8, nvfp4, mxfp8-linear-fp8-dpa,
                                 nvfp4-linear-fp8-dpa (default: all five)
                                 Run each precision with TP overlap on and off.
  --profile none|nsys            Capture an .nsys-rep on node 0 (default: nsys)
  --results-root DIR             Store this run under DIR/$RUN_DATE
  --unlock                       Use automatic GPU clocks (default)
  --dry-run                      Print resolved commands without starting workers
  -h, --help                     Show this help
USAGE
}

precision_matrix_die() { printf '%s\n' "$*" >&2; exit 2; }

run_precision_matrix() {
    local fsdp_level="$1"
    shift

    local study_dir repo_root
    study_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    repo_root="$(cd "${study_dir}/../../../.." && pwd)"
    local runner="${study_dir}/../04-fsdp3-comm/run_pretrain_fsdp3.sh"
    local results_root="${RESULTS_ROOT:-${repo_root}/results/01-analyse/06-low-precision-tp}"
    local run_date="${RUN_DATE:-$(date +%y%m%d-%H%M%S)}"
    local master_port="${MASTER_PORT:-29501}"
    local gpus="" tp="" dp="" gpus_per_node=4
    local model=27b profile=nsys
    local -a precisions=(bf16 mxfp8 nvfp4 mxfp8-linear-fp8-dpa nvfp4-linear-fp8-dpa)
    local -a run_options=()

    while (( $# > 0 )); do
        case "$1" in
            --gpus|--tp|--fsdp|--nproc-per-node)
                [[ "${fsdp_level}" == 3 ]] || precision_matrix_die "$1 is available in the FSDP-3 launcher"
                [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || precision_matrix_die "$1 requires a positive integer"
                case "$1" in
                    --gpus) gpus="$2";;
                    --tp) tp="$2";;
                    --fsdp) dp="$2";;
                    --nproc-per-node) gpus_per_node="$2";;
                esac
                shift 2
                ;;
            --model|--precision|--profile|--results-root)
                [[ -n "${2:-}" && "$2" != -* ]] || precision_matrix_die "$1 requires a value"
                case "$1" in
                    --model)
                        case "$2" in
                            qwen35-27b) model=27b;;
                            qwen38-27b) model=qwen38-27b;;
                            *) precision_matrix_die "--model accepts qwen35-27b or qwen38-27b";;
                        esac
                        ;;
                    --precision)
                        [[ "$2" =~ ^[a-z0-9-]+(,[a-z0-9-]+)*$ ]] ||
                            precision_matrix_die "--precision requires comma-separated names"
                        IFS=, read -r -a precisions <<<"$2"
                        ;;
                    --profile) profile="$2";;
                    --results-root) results_root="$2";;
                esac
                shift 2
                ;;
            --unlock) shift;;  # Automatic GPU clocks are the default.
            --dry-run) run_options+=("$1"); shift;;
            -h|--help) precision_matrix_usage "${fsdp_level}"; return 0;;
            *) precision_matrix_die "Unknown option '$1'";;
        esac
    done

    if [[ "${fsdp_level}" == ddp ]]; then
        gpus=4
        tp=4
        dp=1
    else
        if [[ -z "${tp}" && -n "${gpus}" && -n "${dp}" ]]; then
            (( gpus % dp == 0 )) || precision_matrix_die "--gpus must be divisible by --fsdp to infer TP"
            tp=$((gpus / dp))
        fi
        tp="${tp:-4}"
        # TP must divide both the 24 query heads and the 4096-token sequence. TP overlap needs at least two ranks.
        (( tp > 1 && 24 % tp == 0 && 4096 % tp == 0 )) ||
            precision_matrix_die "--tp must be 2, 4 or 8 for this workload"
        if [[ -z "${gpus}" ]]; then
            gpus=16
            [[ -z "${dp}" ]] || gpus=$((tp * dp))
        fi
        (( gpus % tp == 0 )) || precision_matrix_die "--gpus must be divisible by --tp"
        dp="${dp:-$((gpus / tp))}"
        (( dp > 0 && gpus / tp == dp )) || precision_matrix_die "--gpus must equal --tp times --fsdp"
        (( gpus % gpus_per_node == 0 )) || precision_matrix_die "--nproc-per-node must divide --gpus"
        (( gpus_per_node % tp == 0 )) || precision_matrix_die "--nproc-per-node must be a multiple of --tp"
    fi

    [[ "${profile}" == none || "${profile}" == nsys ]] || precision_matrix_die "--profile accepts none or nsys"
    [[ "${master_port}" =~ ^[1-9][0-9]{0,4}$ ]] && (( master_port <= 65526 )) ||
        precision_matrix_die "MASTER_PORT must be between 1 and 65526"

    local precision offset port
    local -a ports=()
    for precision in "${precisions[@]}"; do
        case "${precision}" in
            bf16) offset=0;;
            mxfp8) offset=1;;
            nvfp4) offset=2;;
            mxfp8-linear-fp8-dpa) offset=3;;
            nvfp4-linear-fp8-dpa) offset=4;;
            *) precision_matrix_die "Unknown precision '${precision}'";;
        esac
        port=$((master_port + 2 * offset))
        [[ " ${ports[*]:-} " != *" ${port} "* ]] || precision_matrix_die "Duplicate precision '${precision}'"
        ports+=("${port}")
    done

    if [[ -z "${MEGATRON_LM_DIR:-}" && -d "${repo_root}/../megatron-lm/megatron/core" ]]; then
        export MEGATRON_LM_DIR="${repo_root}/../megatron-lm"
    fi

    local -a common=(
        --model "${model}" --gpus "${gpus}" --nproc-per-node "${gpus_per_node}" --nnodes "$((gpus / gpus_per_node))"
        --fsdp "${fsdp_level}" --tp "${tp}" --cp 1 --ep 1
        --seq 4096 --num-layers 8 --full --mtp-num-layers 0 --cuda-graph on
        --mbs 1 --gbs "${dp}" --train-iters 20 --label-dtype-and-dp
        --profile "${profile}" --profile-start 7 --profile-end 8 --nsys-report-only --unlock
        --results-root "${results_root}/${run_date}" --run-date "${run_date}" --stable-result-dir
        --override logger.log_throughput=true
    )

    local i overlap case_number=0
    local case_count=$((${#precisions[@]} * 2))
    local -a failed=() tp_options
    for i in "${!precisions[@]}"; do
        precision="${precisions[i]}"
        for overlap in on off; do
            port="${ports[i]}"
            tp_options=(--tp-comm-overlap)
            if [[ "${overlap}" == off ]]; then
                port=$((port + 1))
                tp_options=(--run-name tp-no-overlap --override comm_overlap.tp_comm_overlap=false)
            fi
            case_number=$((case_number + 1))
            printf '[%d/%d] %s, %s GPUs, TP=%s, DP=%s, %s, TP overlap=%s\n' \
                "${case_number}" "${case_count}" "${model}" "${gpus}" "${tp}" "${dp}" "${precision}" "${overlap}"
            if ! bash "${runner}" "${common[@]}" --precision "${precision}" --master-port "${port}" \
                "${tp_options[@]}" ${run_options[@]+"${run_options[@]}"}; then
                failed+=("${precision} (TP overlap=${overlap})")
            fi
        done
    done

    if (( ${#failed[@]} > 0 )); then
        printf 'Failed cases\n' >&2
        printf '  %s\n' "${failed[@]}" >&2
        return 1
    fi
}
