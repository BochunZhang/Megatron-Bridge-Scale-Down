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
profile_start="" profile_end=""
loss_atol=0.002 loss_rtol=0.001
output_dir="${OUTPUT_DIR:-${repo_root}/results/02-layer-by-layer/02-implement}"
lm_dir="${MEGATRON_LM_DIR:-${repo_root}/../megatron-lm}"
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
        --model-type|--num-experts|--activation-nvme-backend|--learning-rate|--override)
            [[ "${user_options}" == false ]] || fail "$1 is fixed by the numbered case."
            [[ -n "${2:-}" && "$2" != --* ]] || fail "Missing value for $1"
            if [[ "$1" == --override ]]; then
                case "$2" in
                    layer_by_layer.copy_chunk_bytes=*) chunk_bytes="${2#*=}";;
                esac
            fi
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
            printf '%s\n' 'Nsight Systems 2026.4.1 captures step 7 (zero-based) by default.'
            printf '%s\n' 'Use --profile none for loss-only validation. Run run_tests.sh --help for the shared options.'
            exit 0;;
        *) fail "Unknown option $1";;
    esac
done

for value in "${layers}" "${steps}" "${seq_length}" "${microbatches}" "${micro_batch_size}"; do
    [[ "${value}" =~ ^[1-9][0-9]*$ ]] || fail "Training dimensions and step count must be positive integers."
done
(( layers >= 3 && steps >= 2 && microbatches >= 2 )) || fail "Use at least 3 layers, 2 steps and 2 microbatches."
for value in "${loss_atol}" "${loss_rtol}"; do
    [[ "${value}" =~ ^([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$ ]] || fail "Invalid loss tolerance: ${value}"
done
if [[ "${loss_atol}" =~ ^0+(\.0+)?$ && "${loss_rtol}" =~ ^0+(\.0+)?$ ]]; then
    deterministic=true
fi
width=tiny
if [[ "${full_size}" == true ]]; then
    width=full
else
    args+=(--tiny)
fi
if [[ "${deterministic}" == true ]]; then
    args+=(--deterministic)
fi

config="${width}-layers_${layers}-seq_${seq_length}-mbs_${micro_batch_size}-mb_${microbatches}-steps_${steps}"
config+="-profile_${profile}-atol_${loss_atol}-rtol_${loss_rtol}"
if [[ "${deterministic}" == true ]]; then
    config+="-deterministic"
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
        config+="-capture_${profile_start}_${profile_end}"
        args+=(--nsys-version 2026.4.1 --profile-start "${profile_start}" --profile-end "${profile_end}");;
    *) fail "--profile must be nsys or none";;
esac

[[ "${output_dir}" == /* ]] || output_dir="${PWD}/${output_dir}"
result_parent="${output_dir%/}/${config}"
result_dir="${result_parent}/${case_name}"
if [[ "${print_result_dir}" == true ]]; then
    printf '%s\n' "${result_dir}"
    exit 0
fi

[[ "${lm_dir}" == /* ]] || lm_dir="${PWD}/${lm_dir}"
python_command=(uv run --project "${repo_root}" --no-sync python)
if [[ -n "${PYTHON:-}" ]]; then
    python_command=("${PYTHON}")
fi
export PYTHONPATH="${lm_dir}:${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"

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
            prefix=("${python_command[@]}" "${lm_dir}/megatron/core/pipeline_parallel/rdma_ssd.py" launch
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

[[ -d "${lm_dir}/megatron/core" ]] || fail "Megatron-LM checkout missing at ${lm_dir}."
if [[ "${reference}" != - ]]; then
    [[ -f "${result_parent}/${reference}/case_passed" ]] || fail "Run reference ${reference} first via run_tests.sh."
fi

# Under Bash 3, an empty array expanded with nounset requires the + form.
"${prefix[@]+"${prefix[@]}"}" "${command[@]}"
if [[ "${profile}" == nsys && ( "${verify_copy}" == true || -n "${verify_cast}" ) ]]; then
    nsys_bin="$(bash "${launcher}" --nsys-binary 2026.4.1)"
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
    --reference "${reference}" --loss-atol "${loss_atol}" --loss-rtol "${loss_rtol}"
: > "${result_dir}/case_passed"
