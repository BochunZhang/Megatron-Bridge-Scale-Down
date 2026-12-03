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
activation_tier=gpu
cpu_threads=32
graph_level=0
profile_start="" profile_end=""
loss_atol=0.002 loss_rtol=0.001
output_dir="${OUTPUT_DIR:-${repo_root}/results/02-layer-by-layer/02-implement}"
lm_dir="${MEGATRON_LM_DIR:-}"
nvme_dir="${NVME_PATH:-}"
with_rdma=false rdma_rendezvous="" host_bytes=200000000000 hbm_bytes=auto
dry_run=false print_result_dir=false full_size=false deterministic=false
verify_copy=false verify_cast="" chunk_bytes=4194304
nnodes=1 gpu_ids="" node_rank="" master_addr="" master_port=""
gpu_optimizer_layers=1 gpu_optimizer_embedding=true recompute_group_size=1 sample_multiplier=1
gradient_checkpoint_tier=""
user_options=false
args=()

fail() { printf '%s\n' "$*" >&2; exit 2; }

while (( $# )); do
    case "$1" in
        --) user_options=true; shift;;
        --parameter-tier|--activation-tier|--optimizer-tier|--cpu-optimizer|--cpu-threads|\
        --model-type|--num-experts|--activation-nvme-backend|--learning-rate|--cuda-graph-level|--override)
            if [[ "${user_options}" == true ]]; then
                case "${requirement}:$1" in
                    benchmark:--cpu-threads|benchmark:--cuda-graph-level) ;;
                    benchmark:--activation-tier)
                        [[ "${case_name}" == 30-nvme-grouped-training-throughput ]] || fail "$1 is fixed by the numbered case.";;
                    *) fail "$1 is fixed by the numbered case.";;
                esac
            fi
            [[ -n "${2:-}" && "$2" != --* ]] || fail "Missing value for $1"
            case "$1" in
                --activation-tier)
                    activation_tier="$2"
                    if [[ "${case_name}" == 30-nvme-grouped-training-throughput ]]; then
                        shift 2; continue
                    fi;;
                --cpu-threads) cpu_threads="$2";;
                --model-type) model_type="$2";;
                --num-experts) num_experts="$2";;
                --cuda-graph-level)
                    [[ "$2" =~ ^[0-3]$ ]] || fail "--cuda-graph-level must be 0, 1, 2 or 3."
                    graph_level="$2"; shift 2; continue;;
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
        --nnodes|--gpu-ids|--node-rank|--master-addr|--master-port|--gpu-optimizer-layers|\
        --recompute-group-size|--sample-multiplier|--copy-chunk-bytes)
            [[ "${requirement}" == benchmark ]] || fail "$1 requires an offload benchmark."
            [[ -n "${2:-}" && "$2" != --* ]] || fail "Missing value for $1"
            case "$1" in
                --nnodes) nnodes="$2";;
                --gpu-ids) gpu_ids="$2";;
                --node-rank) node_rank="$2";;
                --master-addr) master_addr="$2";;
                --master-port) master_port="$2";;
                --gpu-optimizer-layers) gpu_optimizer_layers="$2";;
                --recompute-group-size) recompute_group_size="$2";;
                --sample-multiplier) sample_multiplier="$2";;
                --copy-chunk-bytes) chunk_bytes="$2";;
            esac
            shift 2;;
        --cpu-optimizer-embedding)
            [[ "${requirement}" == benchmark ]] || fail "$1 requires an offload benchmark."
            gpu_optimizer_embedding=false; shift;;
        --gradient-checkpoint-tier)
            [[ "${case_name}" == 30-nvme-grouped-training-throughput ]] || fail "$1 requires Case 30."
            [[ "${2:-}" == gpu || "${2:-}" == cpu || "${2:-}" == nvme ]] || fail "$1 must be gpu, cpu, or nvme."
            gradient_checkpoint_tier="$2"; shift 2;;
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
            if [[ "${requirement}" == benchmark ]]; then
                printf '%s\n' 'Full-width offload benchmark. Options include --layers, --microbatches,' \
                    '--gpu-optimizer-layers, --cpu-optimizer-embedding, --copy-chunk-bytes,' \
                    '--cpu-threads, --train-iters, --profile, --output-dir and --megatron-lm.' \
                    'CUDA Graph defaults to level 2. Use --cuda-graph-level 0 for eager.' \
                    'Level 3 requires one layer per checkpoint.' \
                    'Topology: --nnodes N, --gpu-ids IDS (comma-separated CUDA ordinals),' \
                    '--node-rank, --master-addr and --master-port.' \
                    'The NVMe benchmark uses one GPU per host and accepts --sample-multiplier.'
                if [[ "${case_name}" == 30-nvme-grouped-training-throughput ]]; then
                    printf '%s\n' 'Case 30 supports --activation-tier gpu|cpu|nvme (default nvme)' \
                        'and --gradient-checkpoint-tier gpu|cpu|nvme (default cpu).'
                fi
                exit 0
            fi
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
args+=(--cuda-graph-level "${graph_level}")
world_size=4
if [[ "${requirement}" == benchmark ]]; then
    for value in "${nnodes}" "${recompute_group_size}" "${sample_multiplier}" "${chunk_bytes}" "${cpu_threads}"; do
        [[ "${value}" =~ ^[1-9][0-9]*$ ]] || fail "Benchmark group, sample, copy and thread counts must be positive."
    done
    [[ "${gpu_ids}" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "--gpu-ids must be a comma-separated list of GPU ordinals."
    IFS=, read -r -a selected_gpus <<< "${gpu_ids}"
    if [[ "${activation_tier}" == nvme ]] && (( ${#selected_gpus[@]} != 1 )); then
        fail "The NVMe benchmark uses one GPU per host. Set --nnodes to change the total GPU count."
    fi
    world_size=$((nnodes * ${#selected_gpus[@]}))
    args+=(--nnodes "${nnodes}" --gpu-ids "${gpu_ids}")
    [[ "${gpu_optimizer_layers}" =~ ^(0|[1-9][0-9]*)$ ]] && (( gpu_optimizer_layers <= layers )) ||
        fail "--gpu-optimizer-layers must be between zero and the decoder depth."
    (( chunk_bytes >= 4 )) || fail "Copy chunks must fit an FP32 element."
    (( recompute_group_size <= layers )) || fail "--recompute-group-size cannot exceed the decoder depth."
    if [[ "${activation_tier}" == nvme ]] && (( recompute_group_size < 2 )); then
        fail "The NVMe benchmark requires at least two layers per checkpoint group."
    fi
    if (( graph_level > 0 )); then
        (( graph_level == 2 || (graph_level == 3 && recompute_group_size == 1) )) ||
            fail "CPU optimizer benchmarks support Graph L2, or L3 with one layer per checkpoint."
        args+=(--override model.cuda_graph_warmup_steps=3)
    fi
    if (( nnodes > 1 )); then
        node_rank="${node_rank:-${NODE_RANK:-${RANK:-}}}"
        master_addr="${master_addr:-${MASTER_ADDR:-${DLC_MASTER_ADDR:-}}}"
        master_port="${master_port:-${MASTER_PORT:-29500}}"
        if [[ "${dry_run}" == true || "${print_result_dir}" == true ]]; then
            node_rank="${node_rank:-0}"
            master_addr="${master_addr:-<rank0-host>}"
        fi
        [[ "${node_rank}" =~ ^(0|[1-9][0-9]*)$ ]] && (( node_rank < nnodes )) ||
            fail "Set --node-rank or NODE_RANK between 0 and $((nnodes - 1))."
        [[ -n "${master_addr}" ]] || fail "Set --master-addr or MASTER_ADDR to the address of node 0."
        args+=(--node-rank "${node_rank}" --master-addr "${master_addr}" --master-port "${master_port}")
    elif [[ -n "${node_rank}${master_addr}${master_port}" ]]; then
        fail "Rendezvous options require multiple nodes."
    fi
    microbatches=$((microbatches * sample_multiplier))
    args+=(--override "layer_by_layer.gpu_optimizer_layers=${gpu_optimizer_layers}"
        --override "layer_by_layer.gpu_optimizer_embedding=${gpu_optimizer_embedding}"
        --override "layer_by_layer.recompute_group_size=${recompute_group_size}"
        --override "layer_by_layer.copy_chunk_bytes=${chunk_bytes}")
    if [[ -n "${gradient_checkpoint_tier}" ]]; then
        [[ "${activation_tier}" == gpu || "${activation_tier}" == cpu || "${activation_tier}" == nvme ]] || \
            fail "--activation-tier must be gpu, cpu, or nvme."
        if [[ "${gradient_checkpoint_tier}" == nvme && "${activation_tier}" != nvme ]]; then
            fail "NVMe gradient checkpoints require --activation-tier nvme."
        fi
        args+=(--activation-tier "${activation_tier}"
            --override "layer_by_layer.gradient_checkpoint_tier=${gradient_checkpoint_tier}")
        if [[ "${activation_tier}" != gpu ]]; then
            args+=(--override layer_by_layer.activation_policy=greedy)
        fi
    fi
fi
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
if [[ "${requirement}" == benchmark ]]; then
    model=qwen38-27b
fi
gbs=$((micro_batch_size * microbatches * world_size))
graph_tag=off
if (( graph_level > 0 )); then
    graph_tag="level${graph_level}"
fi
if [[ "${case_name}" == 30-nvme-grouped-training-throughput ]]; then
    model_name="model_${model}-${width}-l${layers}-cg${graph_level}-mbs${micro_batch_size}-seq${seq_length}-gbs${gbs}"
    model_name+="-n${nnodes}-g${world_size}-i${steps}-gf${gpu_optimizer_layers}-ge${gpu_optimizer_embedding}"
    model_name+="-rg${recompute_group_size}-ch${chunk_bytes}-t${cpu_threads}"
    model_name+="-act_${activation_tier}-grad_ckpt_${gradient_checkpoint_tier}"
else
    model_name="model_${model}-${width}-fsdp3-bf16-layers_${layers}-attn_full${expert_tag}-cg_${graph_tag}"
    model_name+="-mbs_${micro_batch_size}-seq_${seq_length}-cp_1-ep_${ep}-gbs_${gbs}-gpus_${world_size}-iters_${steps}"
    if [[ "${requirement}" == benchmark ]]; then
        model_name+="-nodes_${nnodes}-gpufirst_${gpu_optimizer_layers}-gpuemb_${gpu_optimizer_embedding}"
        model_name+="-group_${recompute_group_size}-chunk_${chunk_bytes}-threads_${cpu_threads}"
    fi
fi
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
        args+=(--nsys-version 2026.6.1 --profile-start "${profile_start}" --profile-end "${profile_end}")
        if [[ "${requirement}" == benchmark ]]; then
            model_name+="-graph_trace_node"
            args+=(--nsys-cuda-graph-trace node)
        fi;;
    *) fail "--profile must be nsys or none";;
esac

# Leave room for filesystem and artifact suffixes even with long numeric options.
if [[ "${case_name}" == 30-nvme-grouped-training-throughput ]] && (( ${#model_name} > 200 )); then
    name_hash="$(printf '%s' "${model_name}" | git -C "${repo_root}" hash-object --stdin)"
    model_name="${model_name:0:179}-${name_hash:0:20}"
fi

[[ "${output_dir}" == /* ]] || output_dir="${PWD}/${output_dir}"
result_parent="${output_dir%/}"
result_dir="${result_parent}/${case_name}/${model_name}/node${node_rank:-0}"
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
    benchmark)
        if [[ "${activation_tier}" == nvme ]]; then
            command+=(--nvme-dir "${nvme_dir:-/tmp}")
        fi;;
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
if [[ "${requirement}" == benchmark ]]; then
    grep -qx 'status=0' "${result_dir}/run_info.txt" || fail "Training failed. See ${result_dir}."
    if [[ "${profile}" == none && "${node_rank:-0}" == 0 ]]; then
        verify_args+=(--measure-throughput)
    fi
fi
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
[[ "${node_rank:-0}" == 0 ]] || exit 0
"${python_command[@]}" "${script_dir}/verify_case.py" "${result_dir}" \
    "${verify_args[@]}"
: > "${result_dir}/case_passed"
