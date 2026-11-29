#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../../../.." && pwd)"
launcher="${script_dir}/../run_pretrain_layer_by_layer.sh"
case_name="$1" reference="$2" requirement="$3"
shift 3

# Metadata queries are independent of machine setup and do not create results.
case "${*: -1}" in
    --requirement) printf '%s\n' "${requirement}"; exit 0;;
    --reference) printf '%s\n' "${reference}"; exit 0;;
esac

layers=8 steps=10 seq_length=4096 microbatches=4 micro_batch_size=1 profile=nsys
model_type=dense num_experts=16
graph_level=0
profile_start="" profile_end=""
loss_atol=0.002 loss_rtol=0.001
output_dir="${OUTPUT_DIR:-${repo_root}/results/02-layer-by-layer/02-implement}"
lm_dir="${MEGATRON_LM_DIR:-}"
nvme_dir="${NVME_PATH:-}"
with_rdma=false rdma_rendezvous="" host_bytes=200000000000 hbm_bytes=auto
dry_run=false print_result_dir=false full_size=false deterministic=false
verify_copy=false verify_cast="" chunk_bytes=4194304
user_options=false
args=()

fail() { printf '%s\n' "$*" >&2; exit 2; }

while (( $# )); do
    case "$1" in
        --) user_options=true; shift;;
        --parameter-tier|--activation-tier|--optimizer-tier|--cpu-optimizer|--cpu-threads|\
        --model-type|--num-experts|--activation-nvme-backend|--learning-rate|--cuda-graph-level|--override)
            [[ "${user_options}" == false ]] || fail "$1 is fixed by the numbered case."
            [[ -n "${2:-}" && "$2" != --* ]] || fail "Missing value for $1"
            case "$1" in
                --model-type) model_type="$2";;
                --num-experts) num_experts="$2";;
                --cuda-graph-level)
                    [[ "$2" =~ ^[0-3]$ ]] || fail "--cuda-graph-level must be 0, 1, 2 or 3."
                    graph_level="$2";;
                --override)
                    case "$2" in
                        layer_by_layer.copy_chunk_bytes=*) chunk_bytes="${2#*=}";;
                    esac;;
            esac
            args+=("$1" "$2")
            shift 2;;
        --output-dir|--results-dir|--megatron-lm|--nvme|--nvme-dir|--nvme-path|--rdma-rendezvous|\
        --rdma-host-bytes|--rdma-hbm-bytes|--layers|--steps|--train-iters|--seq-length|--microbatches|\
        --micro-batch-size|--profile|--profile-start|--profile-end|--loss-atol|--loss-rtol|--verify-weight-cast)
            [[ -n "${2:-}" && "$2" != --* ]] || fail "Missing value for $1"
            case "$1" in
                --output-dir|--results-dir) output_dir="$2";;
                --megatron-lm) lm_dir="$2";;
                --nvme|--nvme-dir|--nvme-path) nvme_dir="$2";;
                --rdma-rendezvous) rdma_rendezvous="$2";;
                --rdma-host-bytes) host_bytes="$2";;
                --rdma-hbm-bytes) hbm_bytes="$2";;
                --layers) layers="$2";;
                --steps|--train-iters) steps="$2";;
                --seq-length) seq_length="$2";;
                --microbatches) microbatches="$2";;
                --micro-batch-size) micro_batch_size="$2";;
                --profile) profile="$2";;
                --profile-start) profile_start="$2";;
                --profile-end) profile_end="$2";;
                --loss-atol) loss_atol="$2";;
                --loss-rtol) loss_rtol="$2";;
                --verify-weight-cast)
                    [[ "${user_options}" == false ]] || fail "$1 is fixed by the numbered case."
                    verify_cast="$2";;
            esac
            shift 2;;
        --overlap-cpu-optimizer)
            [[ "${user_options}" == false ]] || fail "$1 is fixed by the numbered case."
            args+=("$1"); shift;;
        --with-rdma) with_rdma=true; shift;;
        --full-size) full_size=true; shift;;
        --deterministic) deterministic=true; shift;;
        --verify-priority-copy)
            [[ "${user_options}" == false ]] || fail "$1 is fixed by the numbered case."
            verify_copy=true; shift;;
        --dry-run) dry_run=true; shift;;
        --print-result-dir) print_result_dir=true; shift;;
        -h|--help)
            printf 'Run %s with 8 layers, 4096 tokens, and 10 optimizer steps by default.\n' "${case_name}"
            printf '%s\n' 'Nsight Systems 2026.6.1 captures step 7 (zero-based) by default.'
            printf '%s\n' 'Use --profile none for loss-only validation. Run run_tests.sh --help for the shared options.'
            exit 0;;
        *) fail "Unknown option $1";;
    esac
done

for value in "${layers}" "${steps}" "${seq_length}" "${microbatches}" "${micro_batch_size}"; do
    [[ "${value}" =~ ^[1-9][0-9]*$ ]] || fail "Training dimensions and step count must be positive integers."
done
(( layers >= 3 && steps >= 2 && microbatches >= 2 )) || fail "Use at least 3 layers, 2 steps and 2 microbatches."
(( graph_level == 0 || steps >= 5 )) || fail "Graph cases require at least 5 steps for warmup and repeated replay."
for value in "${loss_atol}" "${loss_rtol}"; do
    [[ "${value}" =~ ^([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$ ]] || fail "Invalid loss tolerance: ${value}"
done
if [[ "${loss_atol}" =~ ^0+(\.0+)?$ && "${loss_rtol}" =~ ^0+(\.0+)?$ ]]; then
    deterministic=true
fi
width=full
if [[ "${full_size}" == false ]]; then
    width=tiny
    args+=(--tiny)
fi
if [[ "${deterministic}" == true ]]; then
    args+=(--deterministic)
fi

expert_tag="" ep=1
case "${model_type}" in
    dense) model=27b;;
    expert) model=35b_a3b; expert_tag="-experts_${num_experts}"; ep=4;;
    *) fail "--model-type must be dense or expert";;
esac
gbs=$((micro_batch_size * microbatches * 4))
graph_tag=off
if (( graph_level > 0 )); then
    graph_tag="level${graph_level}"
fi
model_name="model_${model}-${width}-fsdp3-bf16-layers_${layers}-attn_full${expert_tag}-cg_${graph_tag}"
model_name+="-mbs_${micro_batch_size}-seq_${seq_length}-cp_1-ep_${ep}-gbs_${gbs}-gpus_4-iters_${steps}"
model_name+="-profile_${profile}-atol_${loss_atol}-rtol_${loss_rtol}"
if [[ "${deterministic}" == true ]]; then
    model_name+="-deterministic"
fi
case "${profile}" in
    none) ;;
    nsys)
        # Match the FSDP3 communication study's one-step window after warmup.
        profile_start="${profile_start:-$((steps < 8 ? steps - 1 : 7))}"
        [[ "${profile_start}" =~ ^(0|[1-9][0-9]*)$ ]] || fail "Invalid --profile-start"
        profile_end="${profile_end:-$((profile_start + 1))}"
        [[ "${profile_end}" =~ ^[1-9][0-9]*$ ]] && (( profile_start < profile_end && profile_end <= steps )) ||
            fail "Profile range must fit in the training step count."
        model_name+="-capture_${profile_start}_${profile_end}"
        args+=(--nsys-version 2026.6.1 --profile-start "${profile_start}" --profile-end "${profile_end}");;
    *) fail "--profile must be nsys or none";;
esac

[[ "${output_dir}" == /* ]] || output_dir="${PWD}/${output_dir}"
result_parent="${output_dir%/}"
result_dir="${result_parent}/${case_name}/${model_name}/node0"
if [[ "${print_result_dir}" == true ]]; then
    printf '%s\n' "${result_dir}"
    exit 0
fi

if [[ -n "${lm_dir}" && "${lm_dir}" != /* ]]; then
    lm_dir="${PWD}/${lm_dir}"
fi
python_command=(uv run --active --project "${repo_root}" --no-sync python)
if [[ -n "${PYTHON:-}" ]]; then
    python_command=("${PYTHON}")
fi
export PYTHONPATH="${lm_dir:+${lm_dir}:}${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"

command=(bash "${launcher}" --single-case-layout --implementation-case --results-dir "${result_dir}"
    --layers "${layers}" --steps "${steps}" --seq-length "${seq_length}" --microbatches "${microbatches}"
    --micro-batch-size "${micro_batch_size}" --profile "${profile}" "${args[@]}")
prefix=()
case "${requirement}" in
    base) ;;
    nvme)
        [[ -n "${nvme_dir}" ]] || fail "Set NVME_PATH or pass --nvme-dir for ${case_name}."
        command+=(--nvme-dir "${nvme_dir}");;
    rdma)
        command+=(--nvme-dir /tmp --activation-nvme-backend rdma)
        if [[ -n "${rdma_rendezvous}" ]]; then
            [[ "${with_rdma}" == false ]] || fail "Use one RDMA launch mode."
            [[ "${rdma_rendezvous}" == /* ]] || rdma_rendezvous="${PWD}/${rdma_rendezvous}"
            prefix=(env -u MEGATRON_RDMA_SSD_PAIR "MEGATRON_RDMA_SSD_RENDEZVOUS=${rdma_rendezvous}")
        else
            [[ "${with_rdma}" == true ]] || fail "Pass --with-rdma or --rdma-rendezvous for ${case_name}."
            prefix=("${python_command[@]}" -m megatron.core.pipeline_parallel.rdma_ssd launch
                --train-devices 0,1,2,3 --storage-devices 4,5,6,7
                --host-bytes "${host_bytes}" --hbm-bytes "${hbm_bytes}" --write-gib-s 10 --read-gib-s 12.5 --)
        fi;;
    *) fail "Unknown case requirement: ${requirement}";;
esac

if [[ "${dry_run}" == true ]]; then
    if (( ${#prefix[@]} )); then
        printf 'Storage launcher:' >&2
        printf ' %q' "${prefix[@]}" >&2
        printf '\n' >&2
    fi
    exec "${command[@]}" --dry-run
fi

verify_args=(--reference "${reference}" --loss-atol "${loss_atol}" --loss-rtol "${loss_rtol}")
if [[ "${reference}" != - ]]; then
    reference_model="${model_name/-cg_${graph_tag}-/-cg_off-}"
    reference_dir="${result_parent}/${reference}/${reference_model}/node0"
    [[ -f "${reference_dir}/case_passed" ]] ||
        fail "Run reference ${reference} first via run_tests.sh."
    verify_args+=(--reference-dir "${reference_dir}")
fi

# Under Bash 3, an empty array expanded with nounset requires the + form.
"${prefix[@]+"${prefix[@]}"}" "${command[@]}"
if [[ "${profile}" == nsys && ( "${verify_copy}" == true || -n "${verify_cast}" ) ]]; then
    nsys_bin="$(bash "${launcher}" --nsys-binary 2026.6.1)"
    reports=("${result_dir}"/*.nsys-rep)
    [[ "${#reports[@]}" == 1 && -s "${reports[0]}" ]] || fail "Expected exactly one Nsight Systems report."
    "${nsys_bin}" export --type=sqlite --output="${result_dir}/trace.sqlite" "${reports[0]}"
    trace_args=(--chunk-bytes "${chunk_bytes}")
    if [[ "${verify_copy}" == true ]]; then
        trace_args+=(--require activation.offload.dx --require activation.reload.dy
            --require fsdp.cpu_grad.d2h --require fsdp.weight.prefetch_h2d)
    fi
    if [[ -n "${verify_cast}" ]]; then
        trace_args+=(--weight-cast "${verify_cast}")
    fi
    "${python_command[@]}" "${script_dir}/analyse_copy_trace.py" "${result_dir}/trace.sqlite" "${trace_args[@]}"
fi
"${python_command[@]}" "${script_dir}/verify_case.py" "${result_dir}" \
    "${verify_args[@]}"
: > "${result_dir}/case_passed"
